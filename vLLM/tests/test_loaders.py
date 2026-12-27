"""Loader round-trips: npz / HF safetensors / GGUF carry identical weights;
tokenizers round-trip text exactly in all three formats."""

import unittest

import helpers

from vllm.model_executor.loader import (detect_format, load_model,
                                        load_safetensors)
from vllm.tokenizer import get_tokenizer


class TestLoaders(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def test_detect_format(self):
        self.assertEqual(detect_format(helpers.NPZ), "npz")
        self.assertEqual(detect_format(helpers.HF), "hf")
        self.assertEqual(detect_format(helpers.GGUF), "gguf")
        with self.assertRaises(ValueError):
            detect_format("/no/such/model.bin")

    def test_gguf_name_map_o_proj_spellings(self):
        # llama.cpp's standard GGUF spells it attn_output.weight; older
        # conversions use attn_o.weight - both must reach o_proj
        from vllm.model_executor.loader import _gguf_name_map
        for tail in ("attn_o.weight", "attn_output.weight"):
            self.assertEqual(_gguf_name_map("blk.3." + tail),
                             "layers.3.self_attn.o_proj.weight")

    def test_configs_match(self):
        cfgs = [load_model(p)[0]
                for p in (helpers.NPZ, helpers.HF, helpers.GGUF)]
        for cfg in cfgs:
            self.assertEqual(cfg.arch, "llama")
            self.assertEqual(cfg.n_layers, 2)
            self.assertEqual(cfg.n_embd, 64)
            self.assertEqual(cfg.n_head, 4)
            self.assertEqual(cfg.n_head_kv, 2)
            self.assertEqual(cfg.head_dim, 16)
            self.assertEqual(cfg.n_ff, 128)
            self.assertEqual(cfg.n_vocab, 256)
            self.assertEqual(cfg.ctx_len, 128)
        # rope layout is format-dependent: GGUF llama interleaved pairs,
        # HF llama half-split (real conversions permute q/k weights)
        self.assertEqual(cfgs[0].rope_style, "neox")
        self.assertEqual(cfgs[1].rope_style, "neox")
        self.assertEqual(cfgs[2].rope_style, "pair")

    def test_weights_identical_across_formats(self):
        ref = helpers.make_fixtures.make_weights()
        for path in (helpers.NPZ, helpers.HF, helpers.GGUF):
            _, weights = load_model(path)
            self.assertEqual(set(weights), set(ref), path)
            for name, (shape, vals) in ref.items():
                t = weights[name]
                self.assertEqual(tuple(t.shape), shape, (path, name))
                got = t.reshape(-1).tolist()
                for a, b in zip(got, vals):
                    self.assertAlmostEqual(a, b, places=6,
                                           msg=(path, name))

    def test_safetensors_f16_bf16(self):
        import os
        import struct
        # one F16 and one BF16 tensor, hand-encoded
        f16 = struct.pack("<e", 1.5)
        bf16 = struct.pack("<I", struct.unpack("<I",
                             struct.pack("<f", 2.25))[0] >> 16)
        header = {
            "a": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
            "b": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
        }
        import json
        hj = json.dumps(header).encode()
        path = os.path.join(helpers.FIXTURES, "dtype_probe.safetensors")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hj)) + hj + f16 + bf16)
        w = load_safetensors(path)
        self.assertAlmostEqual(w["a"].tolist()[0], 1.5, places=6)
        self.assertAlmostEqual(w["b"].tolist()[0], 2.25, places=6)
        os.remove(path)

    def test_unsupported_arch_rejected(self):
        import json
        import os
        d = os.path.join(helpers.FIXTURES, "bad_arch")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"architectures": ["MixtralForCausalLM"]}, f)
        with self.assertRaises(ValueError):
            load_model(d)


class TestTokenizers(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        helpers.ensure_fixtures()

    def test_byte_roundtrip_all_formats(self):
        text = "Hello, world! 123\n"
        want = list(text.encode("utf-8"))
        for path, arch in ((helpers.NPZ, "llama"), (helpers.HF, "llama"),
                           (helpers.GGUF, "llama")):
            tok = get_tokenizer(path, arch)
            ids = tok.encode(text)
            self.assertEqual(ids, want, path)
            self.assertEqual(tok.decode(ids), text, path)

    def test_gguf_chat_template(self):
        tok = get_tokenizer(helpers.GGUF, "llama")
        prompt = tok.chat([{"role": "user", "content": "hi"}])
        # llama3 style (arch llama)
        self.assertIn("<|start_header_id|>user<|end_header_id|>", prompt)
        self.assertTrue(prompt.endswith(
            "<|start_header_id|>assistant<|end_header_id|>\n\n"))

    def test_hf_chat_chatml_fallback(self):
        tok = get_tokenizer(helpers.HF, "llama")
        prompt = tok.chat([{"role": "user", "content": "hi"}])
        self.assertIn("<|im_start|>user\nhi<|im_end|>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))


if __name__ == "__main__":
    unittest.main()