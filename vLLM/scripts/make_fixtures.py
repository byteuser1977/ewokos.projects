"""Tiny-fixture generator for the vLLM subset tests (pure stdlib).

Writes one seeded random-weight model (2 layers, embd 64, 4 heads /
2 kv heads, head_dim 16, ff 128, vocab 256, ctx 128) per architecture:

  npz/tiny.npz + npz/config.json     torch-subset npz + HF-style sidecar
  hf/config.json + model.safetensors + tokenizer.json
  gguf/tiny.gguf                     F32 GGUF + gpt2 byte-level tokenizer

The llama fixture lands at the top level; gemma / gemma2 / phi3 variants
land under arch/<name>/ with the same layout.  Storage conventions match
real checkpoints: gemma HF/GGUF norms carry (weight - 1) (the loader folds
the +1), gemma2 HF uses the upstream norm names, phi3 HF/GGUF store fused
qkv / gate_up tensors (the loader byte-splits them).  npz always stores
canonical folded/split weights.

The tokenizer in every format is the 256-token GPT-2 byte alphabet with
no merges and no BOS/EOS, so encode/decode is an exact byte round-trip
and all ids stay inside the 256-entry embedding.  No torch/_vllm needed:
the npz members are written in the same .npy v1.0 layout torch._io reads.
"""

import json
import os
import random
import struct
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(os.path.dirname(HERE), "tests", "fixtures")

CFG = {
    "n_layers": 2, "n_embd": 64, "n_head": 4, "n_head_kv": 2,
    "head_dim": 16, "n_ff": 128, "n_vocab": 256, "ctx_len": 128,
    "rope_theta": 10000.0, "rms_eps": 1e-5,
}

ARCHES = ("gemma", "gemma2", "phi3")

_ARCH_HF = {
    "llama": "LlamaForCausalLM",
    "gemma": "GemmaForCausalLM",
    "gemma2": "Gemma2ForCausalLM",
    "phi3": "Phi3ForCausalLM",
}

# gemma2 fixture extras (small values so the tanh caps actually bite)
_ARCH_EXTRA = {
    "gemma": {"final_logit_softcapping": 30.0},
    "gemma2": {"attn_logit_softcapping": 50.0,
               "final_logit_softcapping": 30.0,
               "query_pre_attn_scalar": 64.0,
               "sliding_window": 64},
}

# canonical -> HF gemma2 upstream names (inverse of the loader's rename)
_GEMMA2_HF_NAMES = {
    "post_attn_norm.weight": "post_attention_layernorm.weight",
    "post_attention_layernorm.weight": "pre_feedforward_layernorm.weight",
    "post_ffn_norm.weight": "post_feedforward_layernorm.weight",
}


def _is_norm(name):
    return name == "norm.weight" or name.endswith((
        "input_layernorm.weight", "post_attention_layernorm.weight",
        "post_attn_norm.weight", "post_ffn_norm.weight"))


def make_weights(arch="llama"):
    """Canonical HF-style names -> (shape, flat fp32 list)."""
    rng = random.Random(42)
    c = CFG
    E, H, KV, D, F, V = (c["n_embd"], c["n_head"], c["n_head_kv"],
                         c["head_dim"], c["n_ff"], c["n_vocab"])

    def mat(rows, cols, scale=0.08):
        return [rng.uniform(-scale, scale) for _ in range(rows * cols)]

    def norm(n):
        return [1.0 + rng.uniform(-0.05, 0.05) for _ in range(n)]

    w = {
        "embed_tokens.weight": ((V, E), mat(V, E)),
        "norm.weight": ((E,), norm(E)),
        "lm_head.weight": ((V, E), mat(V, E)),
    }
    for l in range(c["n_layers"]):
        p = "layers.%d." % l
        w[p + "input_layernorm.weight"] = ((E,), norm(E))
        w[p + "post_attention_layernorm.weight"] = ((E,), norm(E))
        a = p + "self_attn."
        w[a + "q_proj.weight"] = ((H * D, E), mat(H * D, E))
        w[a + "k_proj.weight"] = ((KV * D, E), mat(KV * D, E))
        w[a + "v_proj.weight"] = ((KV * D, E), mat(KV * D, E))
        w[a + "o_proj.weight"] = ((E, H * D), mat(E, H * D))
        m = p + "mlp."
        w[m + "gate_proj.weight"] = ((F, E), mat(F, E))
        w[m + "up_proj.weight"] = ((F, E), mat(F, E))
        w[m + "down_proj.weight"] = ((E, F), mat(E, F))
        if arch == "gemma2":
            w[p + "post_attn_norm.weight"] = ((E,), norm(E))
            w[p + "post_ffn_norm.weight"] = ((E,), norm(E))
    return w


def hf_config(arch="llama"):
    c = CFG
    j = {
        "architectures": [_ARCH_HF[arch]],
        "model_type": arch,
        "hidden_size": c["n_embd"],
        "num_attention_heads": c["n_head"],
        "num_key_value_heads": c["n_head_kv"],
        "head_dim": c["head_dim"],
        "num_hidden_layers": c["n_layers"],
        "intermediate_size": c["n_ff"],
        "vocab_size": c["n_vocab"],
        "max_position_embeddings": c["ctx_len"],
        "rope_theta": c["rope_theta"],
        "rms_norm_eps": c["rms_eps"],
        "tie_word_embeddings": False,
    }
    if arch in ("gemma", "gemma2"):
        j["hidden_act"] = "gelu_pytorch_tanh"
    if arch == "phi3":
        j["hidden_act"] = "silu"
        j["partial_rotary_factor"] = 1.0
    j.update(_ARCH_EXTRA.get(arch, {}))
    return j


def _storage_weights(weights, arch, style):
    """Canonical weights -> checkpoint-storage names/values: phi3 fusion,
    gemma2 HF norm renames, gemma (w-1) norms.  Identity for llama."""
    out = {}
    for name, (shape, vals) in weights.items():
        if arch == "phi3":
            if name.endswith(".self_attn.q_proj.weight"):
                pre = name.rsplit("self_attn.", 1)[0]
                parts = [weights[pre + "self_attn.%s_proj.weight" % p]
                         for p in ("q", "k", "v")]
                rows = sum(s[0] for s, _ in parts)
                fused = [v for _, vs in parts for v in vs]
                out[pre + "self_attn.qkv_proj.weight"] = ((rows, shape[1]),
                                                          fused)
                continue
            if name.endswith((".self_attn.k_proj.weight",
                              ".self_attn.v_proj.weight")):
                continue
            if name.endswith(".mlp.gate_proj.weight"):
                pre = name.rsplit("mlp.", 1)[0]
                g = weights[pre + "mlp.gate_proj.weight"]
                u = weights[pre + "mlp.up_proj.weight"]
                out[pre + "mlp.gate_up_proj.weight"] = (
                    (g[0][0] + u[0][0], shape[1]), g[1] + u[1])
                continue
            if name.endswith(".mlp.up_proj.weight"):
                continue
        is_norm = _is_norm(name)
        if arch == "gemma2" and style == "hf" and name.startswith("layers."):
            parts = name.split(".", 2)
            name = "layers.%s.%s" % (parts[1],
                                     _GEMMA2_HF_NAMES.get(parts[2], parts[2]))
        if arch in ("gemma", "gemma2") and is_norm:
            vals = [v - 1.0 for v in vals]
        out[name] = (shape, vals)
    return out


def bytes_to_unicode():
    """The standard GPT-2 byte <-> unicode table (same as vllm.tokenizer).
    Returns a 256-entry list INDEXED BY BYTE VALUE."""
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("\xa1"), ord("\xac") + 1)) +
          list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    enc = dict(zip(bs, [chr(c) for c in cs]))
    return [enc[b] for b in range(256)]


def f32_bytes(vals):
    return struct.pack("<%df" % len(vals), *vals)


# -- npz ---------------------------------------------------------------------

def npy_bytes(shape, vals):
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': %s, }" % (
        repr(tuple(shape)),)
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    return (b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", len(header))
            + header.encode("latin1") + f32_bytes(vals))


def write_npz(weights, outdir, arch="llama"):
    os.makedirs(outdir, exist_ok=True)
    with zipfile.ZipFile(os.path.join(outdir, "tiny.npz"), "w",
                         zipfile.ZIP_STORED) as z:
        for name, (shape, vals) in weights.items():
            # fixed timestamp: regenerated fixtures stay byte-identical
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            z.writestr(zi, npy_bytes(shape, vals))
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(hf_config(arch), f, indent=1)


# -- safetensors ---------------------------------------------------------------

def write_hf(weights, outdir, arch="llama"):
    os.makedirs(outdir, exist_ok=True)
    header = {}
    blob = bytearray()
    for name, (shape, vals) in _storage_weights(weights, arch, "hf").items():
        raw = f32_bytes(vals)
        header[name] = {"dtype": "F32", "shape": list(shape),
                        "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    hj = json.dumps(header).encode("utf-8")
    with open(os.path.join(outdir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(blob)
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(hf_config(arch), f, indent=1)
    alphabet = bytes_to_unicode()
    tj = {
        "version": "1.0",
        "added_tokens": [],
        "model": {
            "type": "BPE",
            "vocab": {ch: i for i, ch in enumerate(alphabet)},
            "merges": [],
        },
    }
    with open(os.path.join(outdir, "tokenizer.json"), "w") as f:
        json.dump(tj, f)


# -- GGUF ----------------------------------------------------------------------

_GGUF_NAMES = {
    "embed_tokens.weight": "token_embd.weight",
    "norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}


def gguf_name(canon, arch="llama"):
    if canon in _GGUF_NAMES:
        return _GGUF_NAMES[canon]
    parts = canon.split(".")
    l = parts[1]
    tail = ".".join(parts[2:])
    table = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "post_attn_norm.weight": "attn_post_norm.weight",
        "post_ffn_norm.weight": "ffn_post_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    if arch == "phi3":
        table["self_attn.qkv_proj.weight"] = "attn_qkv.weight"
        table["mlp.gate_up_proj.weight"] = "ffn_up.weight"
    return "blk.%s.%s" % (l, table[tail])


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, typ, payload):
    return _gstr(key) + struct.pack("<I", typ) + payload


def write_gguf(weights, path, arch="llama"):
    c = CFG
    kvs = []
    kvs.append(_kv("general.architecture", 8, _gstr(arch)))
    kvs.append(_kv("general.name", 8, _gstr("vllm-tiny-fixture")))
    u32 = lambda v: struct.pack("<I", v)
    u64 = lambda v: struct.pack("<Q", v)
    f32 = lambda v: struct.pack("<f", v)
    p = arch + "."
    kvs.append(_kv(p + "block_count", 4, u32(c["n_layers"])))
    kvs.append(_kv(p + "embedding_length", 4, u32(c["n_embd"])))
    kvs.append(_kv(p + "attention.head_count", 4, u32(c["n_head"])))
    kvs.append(_kv(p + "attention.head_count_kv", 4, u32(c["n_head_kv"])))
    kvs.append(_kv(p + "attention.key_length", 4, u32(c["head_dim"])))
    kvs.append(_kv(p + "feed_forward_length", 4, u32(c["n_ff"])))
    kvs.append(_kv(p + "context_length", 4, u32(c["ctx_len"])))
    kvs.append(_kv(p + "rope.freq_base", 6, f32(c["rope_theta"])))
    kvs.append(_kv(p + "attention.layer_norm_rms_epsilon", 6,
                   f32(c["rms_eps"])))
    for key, val in _ARCH_EXTRA.get(arch, {}).items():
        if key == "sliding_window":
            kvs.append(_kv(p + "attention." + key, 10, u64(int(val))))
        else:
            kvs.append(_kv(p + key, 6, f32(val)))
    # gpt2 byte-level tokenizer: 256 byte-alphabet tokens, no merges, no
    # BOS/EOS (ids would exceed the 256-entry embedding otherwise).
    kvs.append(_kv("tokenizer.ggml.model", 8, _gstr("gpt2")))
    alphabet = bytes_to_unicode()
    arr = struct.pack("<I", 8) + struct.pack("<Q", len(alphabet))
    for ch in alphabet:
        arr += _gstr(ch)
    kvs.append(_kv("tokenizer.ggml.tokens", 9, arr))
    arr = struct.pack("<I", 5) + struct.pack("<Q", len(alphabet))
    arr += struct.pack("<%di" % len(alphabet), *([1] * len(alphabet)))
    kvs.append(_kv("tokenizer.ggml.token_type", 9, arr))
    kvs.append(_kv("tokenizer.ggml.merges", 9,
                   struct.pack("<I", 8) + struct.pack("<Q", 0)))
    kv = b"".join(kvs)
    n_kv = len(kvs)

    # tensor directory: ggml ne order (dims reversed from torch shapes)
    tensors = []
    for canon, (shape, vals) in _storage_weights(weights, arch, "gguf").items():
        tensors.append((gguf_name(canon, arch), tuple(reversed(shape)), vals))
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), n_kv) + kv
    directory = b""
    offset = 0
    payloads = []
    for name, dims, vals in tensors:
        directory += _gstr(name)
        directory += struct.pack("<I", len(dims))
        directory += struct.pack("<%dQ" % len(dims), *dims)
        directory += struct.pack("<I", 0)          # GGML_TYPE_F32
        directory += struct.pack("<Q", offset)
        raw = f32_bytes(vals)
        payloads.append(raw)
        offset += (len(raw) + 31) & ~31            # 32-byte alignment
    pos = len(header) + len(directory)
    data_offset = (pos + 31) & ~31
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(directory)
        f.write(b"\x00" * (data_offset - pos))
        for raw in payloads:
            f.write(raw)
            f.write(b"\x00" * (((len(raw) + 31) & ~31) - len(raw)))


def main(outdir=None):
    outdir = outdir or FIXTURES
    weights = make_weights()
    write_npz(weights, os.path.join(outdir, "npz"))
    write_hf(weights, os.path.join(outdir, "hf"))
    write_gguf(weights, os.path.join(outdir, "gguf", "tiny.gguf"))
    for arch in ARCHES:
        w = make_weights(arch)
        d = os.path.join(outdir, "arch", arch)
        write_npz(w, os.path.join(d, "npz"), arch)
        write_hf(w, os.path.join(d, "hf"), arch)
        write_gguf(w, os.path.join(d, "gguf", "tiny.gguf"), arch)
    print("fixtures written to %s" % outdir)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)