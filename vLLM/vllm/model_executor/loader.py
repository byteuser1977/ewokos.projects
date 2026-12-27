"""Model loaders: GGUF, HuggingFace safetensors + config.json, npz.

GGUF parsing/dequantization/tokenization reuse the board-verified
projects/llm C libraries through the _vllm extension.  HF
safetensors and config.json/tokenizer.json are read in pure Python
(F32/F16/BF16 -> fp32; the torch subset computes in fp32 only).

Canonical weight names are HF-style (layers.N.self_attn.q_proj.weight,
...); GGUF names are mapped on load.  GGUF dims are ggml ne order
(dims[0] = row length) and get reversed into torch row-major shapes.

Deviations from upstream naming: gemma2's extra norms use arch-agnostic
canonical names (post_attn_norm / post_ffn_norm); HF gemma2 names are
renamed on load.  phi3 fused qkv / gate_up tensors are byte-split into
canonical q/k/v and gate/up at load (raw Q4_K/Q6_K blocks stay quantized).
gemma (1+w) norms are folded to plain RMSNorm weights at load.
"""

import array
import json
import math
import os
import struct

import torch

from ..config import ModelConfig

# arch -> traits, mirroring projects/llm's arch_def table.  Defaults:
# neox rope, no bias/qk-norm, silu SwiGLU, no fusion/extra norms/caps.
_ARCH_TRAITS = {
    "llama": {"rope": "pair"},
    "mistral": {"rope": "pair"},
    "qwen2": {"qkv_bias": True},
    "qwen3": {"qk_norm": True},
    "gemma": {"act": "gelu", "norm_plus_one": True, "embd_scale": True,
              "softcaps": True},
    "gemma2": {"act": "gelu", "norm_plus_one": True, "embd_scale": True,
               "softcaps": True, "post_norms": True},
    "phi3": {"fused_qkv": True, "fused_gate_up": True},
}

_TRAIT_DEFAULTS = {"rope": "neox", "qkv_bias": False, "qk_norm": False,
                   "fused_qkv": False, "fused_gate_up": False,
                   "norm_plus_one": False, "embd_scale": False,
                   "post_norms": False, "softcaps": False, "act": "silu"}

_SUPPORTED = "llama/mistral/qwen2/qwen3/gemma/gemma2/phi3"


def _traits(arch):
    t = dict(_TRAIT_DEFAULTS)
    t.update(_ARCH_TRAITS[arch])
    return t


_HF_ARCH = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "mistral",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "GemmaForCausalLM": "gemma",
    "Gemma2ForCausalLM": "gemma2",
    "Phi3ForCausalLM": "phi3",
}


def detect_format(path):
    if os.path.isdir(path):
        if os.path.exists(os.path.join(path, "config.json")):
            return "hf"
        raise ValueError("no config.json in model directory %r" % path)
    if path.endswith(".gguf"):
        return "gguf"
    if path.endswith(".npz"):
        return "npz"
    raise ValueError("unrecognized model format: %r" % path)


# -- GGUF ------------------------------------------------------------------

def _gguf_name_map(name):
    """GGUF tensor name -> canonical HF-style name (None = skip)."""
    if name == "token_embd.weight":
        return "embed_tokens.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "output_norm.weight":
        return "norm.weight"
    if not name.startswith("blk."):
        return None
    parts = name.split(".")
    if len(parts) < 4:
        return None
    l = parts[1]
    tail = ".".join(parts[2:])
    pre = "layers.%s." % l
    table = {
        "attn_norm.weight": pre + "input_layernorm.weight",
        "ffn_norm.weight": pre + "post_attention_layernorm.weight",
        "attn_q.weight": pre + "self_attn.q_proj.weight",
        "attn_k.weight": pre + "self_attn.k_proj.weight",
        "attn_v.weight": pre + "self_attn.v_proj.weight",
        "attn_o.weight": pre + "self_attn.o_proj.weight",
        # llama.cpp's standard GGUF spelling (llm.c binds this one)
        "attn_output.weight": pre + "self_attn.o_proj.weight",
        "attn_q.bias": pre + "self_attn.q_proj.bias",
        "attn_k.bias": pre + "self_attn.k_proj.bias",
        "attn_v.bias": pre + "self_attn.v_proj.bias",
        "attn_q_norm.weight": pre + "self_attn.q_norm.weight",
        "attn_k_norm.weight": pre + "self_attn.k_norm.weight",
        "attn_post_norm.weight": pre + "post_attn_norm.weight",
        "ffn_post_norm.weight": pre + "post_ffn_norm.weight",
        "ffn_gate.weight": pre + "mlp.gate_proj.weight",
        "ffn_up.weight": pre + "mlp.up_proj.weight",
        "ffn_down.weight": pre + "mlp.down_proj.weight",
    }
    return table.get(tail)


# ggml quantized type ids the torch subset can keep as raw blocks
_GGML_Q4_K = 12
_GGML_Q6_K = 14
_QUANT_DTYPE = {_GGML_Q4_K: "q4_k", _GGML_Q6_K: "q6_k"}


def _keep_quantized(canon, shape, ttype):
    """Quantized convergence: layer projection weights whose row length is
    a multiple of 256 stay as raw Q4_K/Q6_K blocks (linear dispatches to the
    q4k/q6k gemv kernels).  Norms, embeddings and lm_head expand to fp32."""
    if ttype not in _QUANT_DTYPE:
        return False
    return (canon.startswith("layers.") and canon.endswith(".weight")
            and len(shape) == 2 and shape[1] % 256 == 0)


def _is_kuda(device):
    if isinstance(device, str):
        return device in ("kuda", "cuda")
    return getattr(device, "type", None) == "kuda"


def _keep_quant_device(canon, shape, ttype):
    """KUDA load: keep every large 2-D weight (projections AND the embedding
    / lm_head tables) as raw quantized blocks uploaded device-resident, so
    the host heap never holds the model.  Norms stay fp32 host (tiny)."""
    if ttype not in _QUANT_DTYPE:
        return False
    if len(shape) != 2 or shape[1] % 256 != 0:
        return False
    if canon.startswith("layers.") and canon.endswith(".weight"):
        return True
    return canon in ("embed_tokens.weight", "lm_head.weight")


# rows per chunk during device upload; bounds the host staging buffer
_DEVICE_CHUNK_ROWS = 2048


def _device_quant(g, src_name, shape, ttype, row0=0):
    """Stream a quantized [N, K] weight (or a row slice of a fused tensor)
    into a device-resident tensor.  Reads raw blocks one chunk at a time and
    uploads each to KUDA device memory, freeing the host buffer immediately;
    the returned tensor owns the device buffer and holds no host copy."""
    import _vllm
    n_rows, cols = shape
    row_bytes = _row_bytes(ttype, cols)
    total = n_rows * row_bytes
    dt = getattr(torch, _QUANT_DTYPE[ttype])
    dptr = torch._kuda_alloc(total)
    try:
        for r0 in range(0, n_rows, _DEVICE_CHUNK_ROWS):
            rc = min(_DEVICE_CHUNK_ROWS, n_rows - r0)
            raw = _vllm.gguf_read_raw_rows(g, src_name, row0 + r0, rc)
            torch._kuda_upload_at(dptr, r0 * row_bytes, raw)
            del raw
    except BaseException:
        torch._kuda_free(dptr)
        raise
    return torch.from_device(dt, shape, dptr, total)


def _row_bytes(ttype, cols):
    """Bytes per row: raw Q4_K/Q6_K super-blocks, else dequantized fp32."""
    if ttype == _GGML_Q4_K:
        return (cols // 256) * 144
    if ttype == _GGML_Q6_K:
        return (cols // 256) * 210
    return cols * 4


def _fused_parts(pre, kind, cfg, cols, raw, stride):
    """Byte-split a fused row-major tensor into canonical (name, shape,
    bytes) parts: phi3 attn_qkv -> q/k/v, ffn gate_up -> gate/up."""
    if kind == "qkv":
        qd = cfg.n_head * cfg.head_dim
        kd = cfg.n_head_kv * cfg.head_dim
        names = [pre + "self_attn.%s_proj.weight" % p for p in ("q", "k", "v")]
        cuts = [qd, kd, kd]
    else:
        names = [pre + "mlp.gate_proj.weight", pre + "mlp.up_proj.weight"]
        cuts = [cfg.n_ff, cfg.n_ff]
    parts = []
    row0 = 0
    for name, rows in zip(names, cuts):
        parts.append((name, (rows, cols),
                      raw[row0 * stride:(row0 + rows) * stride]))
        row0 += rows
    return parts


# gemma checkpoints store (weight - 1); fold the +1 at load (llm.c does
# this at upload time) so the executor always sees plain RMSNorm weights.
_NORM_SUFFIXES = ("input_layernorm.weight", "post_attention_layernorm.weight",
                  "post_attn_norm.weight", "post_ffn_norm.weight")


def _fold_norm_plus_one(weights):
    for name in list(weights):
        if name == "norm.weight" or name.endswith(_NORM_SUFFIXES):
            weights[name] = weights[name] + 1.0


def _trait_config(arch, m, n_embd):
    """Trait-derived ModelConfig fields shared by the GGUF and HF paths.
    m(key, default) reads arch-prefixed metadata."""
    tr = _traits(arch)
    attn_scale = None
    qpas = float(m("attention.query_pre_attn_scalar",
                   m("query_pre_attn_scalar", 0)) or 0)
    if qpas > 0:
        # gemma2 scales by 1/sqrt(query_pre_attn_scalar), not 1/sqrt(hd)
        attn_scale = 1.0 / math.sqrt(qpas)
    attn_cap = final_cap = 0.0
    if tr["softcaps"]:
        final_cap = float(m("final_logit_softcapping", 0) or 0)
        attn_cap = float(m("attention.attn_logit_softcapping",
                           m("attn_logit_softcapping", 0)) or 0)
    window = int(m("attention.sliding_window", m("sliding_window", 0)) or 0)
    return tr, dict(
        mlp_act=tr["act"],
        embd_scale=math.sqrt(n_embd) if tr["embd_scale"] else 1.0,
        post_norms=tr["post_norms"],
        attn_softcap=attn_cap, final_softcap=final_cap,
        attn_scale=attn_scale, sliding_window=window)


def load_gguf(path, device="cpu"):
    import _vllm
    g = _vllm.gguf_open(path)
    meta = _vllm.gguf_meta(g)
    arch = meta.get("general.architecture")
    if arch not in _ARCH_TRAITS:
        raise ValueError("unsupported GGUF architecture %r (subset covers "
                         "%s)" % (arch, _SUPPORTED))
    p = arch + "."

    def m(key, default=None):
        return meta.get(p + key, default)

    n_embd = int(m("embedding_length"))
    n_head = int(m("attention.head_count"))
    head_dim = int(m("attention.key_length", n_embd // n_head))
    tr, extra = _trait_config(arch, m, n_embd)
    tensors = _vllm.gguf_tensors(g)
    shapes = {t["name"]: tuple(reversed(t["dims"])) for t in tensors}
    n_vocab = shapes["token_embd.weight"][0]
    ctx_len = int(m("context_length", 2048))
    if extra["sliding_window"] > 0:
        # llm.c-style deviation: cap the context at the sliding window
        # instead of masking per layer (mistral / gemma2)
        ctx_len = min(ctx_len, extra["sliding_window"])
    cfg = ModelConfig(
        arch=arch,
        n_layers=int(m("block_count")),
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=int(m("attention.head_count_kv", n_head)),
        head_dim=head_dim,
        n_ff=int(m("feed_forward_length")),
        n_vocab=n_vocab,
        ctx_len=ctx_len,
        rope_theta=float(m("rope.freq_base", 10000.0)),
        rms_eps=float(m("attention.layer_norm_rms_epsilon", 1e-5)),
        rope_style=tr["rope"], qkv_bias=tr["qkv_bias"], qk_norm=tr["qk_norm"],
        tie_embeddings="output.weight" not in shapes,
        model_path=path, **extra)
    weights = {}
    dev_kuda = _is_kuda(device)
    for t in tensors:
        name = t["name"]
        shape = shapes[name]
        tail = name.split(".", 2)[2] if name.startswith("blk.") else None
        fused = None
        if tr["fused_qkv"] and tail == "attn_qkv.weight":
            fused = "qkv"
        elif tr["fused_gate_up"] and tail == "ffn_up.weight":
            fused = "gate_up"
        if fused:
            pre = "layers.%s." % name.split(".")[1]
            if dev_kuda and _keep_quant_device(
                    pre + "self_attn.q_proj.weight",
                    (shape[0], shape[1]), t["type"]):
                # upload each canonical part as its own device buffer from
                # the fused tensor's row range (offset 0 per part)
                if fused == "qkv":
                    qd = cfg.n_head * cfg.head_dim
                    kd = cfg.n_head_kv * cfg.head_dim
                    names = [pre + "self_attn.%s_proj.weight" % p
                             for p in ("q", "k", "v")]
                    cuts = [qd, kd, kd]
                else:
                    names = [pre + "mlp.gate_proj.weight",
                             pre + "mlp.up_proj.weight"]
                    cuts = [cfg.n_ff, cfg.n_ff]
                row0 = 0
                for canon, rows in zip(names, cuts):
                    weights[canon] = _device_quant(
                        g, name, (rows, shape[1]), t["type"], row0)
                    row0 += rows
                continue
            keep = _keep_quantized(pre + "self_attn.q_proj.weight",
                                   (shape[0], shape[1]), t["type"])
            if keep:
                raw = _vllm.gguf_read_raw(g, name)
                dt = getattr(torch, _QUANT_DTYPE[t["type"]])
                stride = _row_bytes(t["type"], shape[1])
            else:
                raw = _vllm.gguf_read_f32(g, name)
                dt = torch.float32
                stride = _row_bytes(0, shape[1])
            for canon, part_shape, part in _fused_parts(
                    pre, fused, cfg, shape[1], raw, stride):
                weights[canon] = torch.frombuffer(part, dt).reshape(part_shape)
            continue
        canon = _gguf_name_map(name)
        if canon is None:
            continue
        if dev_kuda and _keep_quant_device(canon, shape, t["type"]):
            weights[canon] = _device_quant(g, name, shape, t["type"])
        elif _keep_quantized(canon, shape, t["type"]):
            raw = _vllm.gguf_read_raw(g, name)
            dt = getattr(torch, _QUANT_DTYPE[t["type"]])
            weights[canon] = torch.frombuffer(raw, dt).reshape(shape)
        else:
            data = _vllm.gguf_read_f32(g, name)
            weights[canon] = torch.frombuffer(data, torch.float32) \
                .reshape(shape)
    if tr["norm_plus_one"]:
        _fold_norm_plus_one(weights)
    return cfg, weights


# -- HuggingFace safetensors ------------------------------------------------

def _st_to_f32(dtype, raw):
    if dtype == "F32":
        return raw
    if dtype == "F16":
        return array.array("f", (v for (v,) in
                                 struct.iter_unpack("<e", raw))).tobytes()
    if dtype == "BF16":
        out = array.array("f")
        for (h,) in struct.iter_unpack("<H", raw):
            out.append(struct.unpack("<f", struct.pack("<I", h << 16))[0])
        return out.tobytes()
    raise ValueError("unsupported safetensors dtype %r (F32/F16/BF16)"
                     % dtype)


def _st_read(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data = f.read()
    return header, data


def load_safetensors(path):
    header, data = _st_read(path)
    weights = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = _st_to_f32(info["dtype"], data[start:end])
        weights[name] = torch.frombuffer(raw, torch.float32) \
            .reshape(tuple(info["shape"]))
    return weights


def _hf_config(j, path):
    archs = j.get("architectures") or []
    arch = _HF_ARCH.get(archs[0] if archs else "")
    if arch is None:
        raise ValueError("unsupported HF architecture %r (subset covers %s)"
                         % (archs, _SUPPORTED))
    if arch == "phi3" and float(j.get("partial_rotary_factor", 1.0)) != 1.0:
        raise ValueError("phi3 partial_rotary_factor != 1.0 unsupported "
                         "(subset applies full neox rope)")
    n_embd = j["hidden_size"]
    n_head = j["num_attention_heads"]
    tr = _traits(arch)

    def m(key, default=None):
        # HF config.json carries bare key names (no arch prefix)
        return j.get(key, default)

    _, extra = _trait_config(arch, m, n_embd)
    ctx_len = j.get("max_position_embeddings", 2048)
    if extra["sliding_window"] > 0:
        ctx_len = min(ctx_len, extra["sliding_window"])
    return ModelConfig(
        arch=arch,
        n_layers=j["num_hidden_layers"],
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=j.get("num_key_value_heads", n_head),
        head_dim=j.get("head_dim", n_embd // n_head),
        n_ff=j["intermediate_size"],
        n_vocab=j["vocab_size"],
        ctx_len=ctx_len,
        rope_theta=j.get("rope_theta", 10000.0),
        rms_eps=j.get("rms_norm_eps", 1e-5),
        rope_style="neox", qkv_bias=tr["qkv_bias"], qk_norm=tr["qk_norm"],
        tie_embeddings=j.get("tie_word_embeddings", False),
        model_path=path, **extra)


# HF gemma2 names -> arch-agnostic canonical names (see module docstring)
_GEMMA2_HF_RENAME = {
    "post_attention_layernorm.weight": "post_attn_norm.weight",
    "pre_feedforward_layernorm.weight": "post_attention_layernorm.weight",
    "post_feedforward_layernorm.weight": "post_ffn_norm.weight",
}


def _hf_parts(cfg, name, shape, raw):
    """Canonical (name, shape, bytes) parts for one safetensors tensor."""
    if cfg.arch == "gemma2" and name.startswith("layers."):
        parts = name.split(".", 2)
        name = "layers.%s.%s" % (parts[1],
                                 _GEMMA2_HF_RENAME.get(parts[2], parts[2]))
    if cfg.arch == "phi3" and name.endswith(".self_attn.qkv_proj.weight"):
        pre = name.rsplit("self_attn.", 1)[0]
        return _fused_parts(pre, "qkv", cfg, shape[1], raw, shape[1] * 4)
    if cfg.arch == "phi3" and name.endswith(".mlp.gate_up_proj.weight"):
        pre = name.rsplit("mlp.", 1)[0]
        return _fused_parts(pre, "gate_up", cfg, shape[1], raw, shape[1] * 4)
    return [(name, shape, raw)]


def load_hf(path):
    with open(os.path.join(path, "config.json")) as f:
        j = json.load(f)
    cfg = _hf_config(j, path)
    st = os.path.join(path, "model.safetensors")
    if not os.path.exists(st):
        raise ValueError("expected model.safetensors in %r" % path)
    header, data = _st_read(st)
    weights = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = _st_to_f32(info["dtype"], data[start:end])
        for canon, shape, part in _hf_parts(cfg, name, tuple(info["shape"]),
                                            raw):
            weights[canon] = torch.frombuffer(part, torch.float32) \
                .reshape(shape)
    if _traits(cfg.arch)["norm_plus_one"]:
        _fold_norm_plus_one(weights)
    return cfg, weights


# -- npz fixture format -------------------------------------------------------

def load_npz(path):
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                            "config.json")
    with open(cfg_path) as f:
        j = json.load(f)
    cfg = _hf_config(j, path)
    weights = torch.load(path)
    return cfg, weights


def load_model(path, device="cpu"):
    fmt = detect_format(path)
    if fmt == "gguf":
        return load_gguf(path, device)
    if fmt == "hf":
        return load_hf(path)
    return load_npz(path)