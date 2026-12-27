"""Device-resident (device-only) storage for large-model loads.

The KUDA load path uploads quantized weights chunk-by-chunk into device
memory and keeps no host copy (mirrors projects/llm's w_host_kind 0).
Under the CPU sim backend device memory is host malloc, so these tests
exercise the exact same C paths on the host: alloc/upload_at/from_device/
download_rows, device-only quantized linear + embedding gather against
the host-master reference, and load_gguf(device="kuda") keeping the
embedding / lm_head tables quantized device-resident while the CPU load
stays host-master.
"""

import os
import struct
import unittest

import torch
from torch import functional as F

import _vllm

import helpers
from test_quant import _pack_f32, _weights, _q6_block, _gstr, _kv, N, K
from vllm.model_executor.loader import load_gguf
from vllm.model_executor.layers import gather_rows

VOCAB = 2304          # > _DEVICE_CHUNK_ROWS (2048): forces 2 upload chunks
EMB = 256


def _write_device_gguf(path):
    """llama GGUF (embd 256) with Q4_K token_embd + output (vocab 2304)
    and Q4_K attn_q / Q6_K ffn_gate projections - every large table is
    256-divisible, so the KUDA load keeps them all device-resident."""
    emb_vals = [((i * 7) % 89) / 44.0 - 1.0 for i in range(VOCAB * EMB)]
    emb_q4 = _vllm.quantize_q4_k(_pack_f32(emb_vals))
    head_q4 = _vllm.quantize_q4_k(_pack_f32(
        [((i * 5) % 83) / 41.0 - 1.0 for i in range(VOCAB * EMB)]))
    q4 = _vllm.quantize_q4_k(_pack_f32(_weights()))
    q6 = _q6_block([(i % 64) - 32 for i in range(256)], [1] * 16, 0.5) * N
    kvs = [
        _kv("general.architecture", 8, _gstr("llama")),
        _kv("llama.block_count", 4, struct.pack("<I", 1)),
        _kv("llama.embedding_length", 4, struct.pack("<I", EMB)),
        _kv("llama.attention.head_count", 4, struct.pack("<I", 4)),
        _kv("llama.feed_forward_length", 4, struct.pack("<I", EMB)),
        _kv("llama.context_length", 4, struct.pack("<I", 32)),
    ]
    kv = b"".join(kvs)
    tensors = [
        ("token_embd.weight", (EMB, VOCAB), 12, emb_q4),
        ("output.weight", (EMB, VOCAB), 12, head_q4),
        ("blk.0.attn_q.weight", (EMB, N), 12, q4),
        ("blk.0.ffn_gate.weight", (EMB, N), 14, q6),
    ]
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)) + kv
    directory = b""
    offset = 0
    for name, dims, typ, raw in tensors:
        directory += _gstr(name)
        directory += struct.pack("<I", len(dims))
        directory += struct.pack("<%dQ" % len(dims), *dims)
        directory += struct.pack("<I", typ)
        directory += struct.pack("<Q", offset)
        offset += (len(raw) + 31) & ~31
    pos = len(header) + len(directory)
    data_offset = (pos + 31) & ~31
    with open(path, "wb") as f:
        f.write(header)
        f.write(directory)
        f.write(b"\x00" * (data_offset - pos))
        for _, _, _, raw in tensors:
            f.write(raw)
            f.write(b"\x00" * (((len(raw) + 31) & ~31) - len(raw)))
    return emb_q4


def _flat(t):
    return [v for row in t.tolist() for v in row]


class TestDeviceStorage(unittest.TestCase):
    """Raw device-buffer primitives + device-only tensor semantics."""

    def test_alloc_upload_from_device_download_rows(self):
        raw = _vllm.quantize_q4_k(_pack_f32(_weights()))   # N x 256 Q4_K
        host = torch.frombuffer(raw, torch.q4_k).reshape(N, K)
        d = torch._kuda_alloc(len(raw))
        try:
            self.assertNotEqual(d, 0)
            # two chunks at different offsets exercise upload_at
            half = len(raw) // 2
            torch._kuda_upload_at(d, 0, raw[:half])
            torch._kuda_upload_at(d, half, raw[half:])
            t = torch.from_device(torch.q4_k, (N, K), d, len(raw))
            self.assertTrue(torch._is_device_only(t))
            self.assertEqual(torch._tensor_dptr(t), d)
            self.assertEqual(t.dtype, torch.q4_k)
            self.assertEqual(tuple(t.shape), (N, K))
            self.assertEqual(t.device, torch.device("kuda"))
            # .to(kuda) on an already-device tensor is a retain no-op
            self.assertEqual(torch._tensor_dptr(t.to("kuda")), d)
            # row download + dequant matches the host-master expansion
            ids = [2, 0]
            buf = torch._kuda_download_rows(d, 144, ids, torch.q4_k, K)
            got = torch.frombuffer(buf, torch.float32).reshape(len(ids), K)
            ref = host.dequantize()
            for r, i in enumerate(ids):
                for a, b in zip(got.tolist()[r], ref.tolist()[i]):
                    self.assertEqual(a, b)
        finally:
            torch._kuda_free(d)

    def test_device_quant_linear_matches_host_master(self):
        raw = _vllm.quantize_q4_k(_pack_f32(_weights()))
        host = torch.frombuffer(raw, torch.q4_k).reshape(N, K).to("kuda")
        d = torch._kuda_alloc(len(raw))
        try:
            torch._kuda_upload_at(d, 0, raw)
            dev = torch.from_device(torch.q4_k, (N, K), d, len(raw))
            x = torch.tensor([[((i % 7) - 3) * 0.1 for i in range(K)]
                              for _ in range(2)], device="kuda")
            bias = torch.tensor([0.5, -0.25, 1.0], device="kuda")
            # same kernel + same weight bytes -> bit-identical results
            self.assertEqual(_flat(F.linear(x, dev)),
                             _flat(F.linear(x, host)))
            self.assertEqual(_flat(F.linear(x, dev, bias)),
                             _flat(F.linear(x, host, bias)))
        finally:
            torch._kuda_free(d)

    def test_device_q6_linear_and_clone_expand(self):
        raw = _q6_block([(i % 64) - 32 for i in range(256)], [1] * 16, 0.5) * N
        host = torch.frombuffer(raw, torch.q6_k).reshape(N, K).to("kuda")
        d = torch._kuda_alloc(len(raw))
        try:
            torch._kuda_upload_at(d, 0, raw)
            dev = torch.from_device(torch.q6_k, (N, K), d, len(raw))
            x = torch.tensor([[0.1] * K], device="kuda")
            self.assertEqual(_flat(F.linear(x, dev)),
                             _flat(F.linear(x, host)))
            # clone downloads the raw blocks back to a host-master copy
            c = dev.clone()
            self.assertFalse(torch._is_device_only(c))
            self.assertEqual(_flat(c.dequantize()),
                             _flat(host.dequantize()))
            # fp32 expansion downloads + dequantizes on demand
            self.assertEqual(_flat(dev.to(torch.float32)),
                             _flat(host.dequantize()))
        finally:
            torch._kuda_free(d)


class TestDeviceLoader(unittest.TestCase):
    """load_gguf(device=...) keeps large tables device-resident on KUDA
    and stays host-master on CPU; gather/linear match across paths."""

    @classmethod
    def setUpClass(cls):
        cls.path = os.path.join(helpers.FIXTURES, "gguf",
                                "device-probe.gguf")
        cls.emb_raw = _write_device_gguf(cls.path)
        cls.cfg_cpu, cls.w_cpu = load_gguf(cls.path)
        cls.cfg_dev, cls.w_dev = load_gguf(cls.path, device="kuda")

    @classmethod
    def tearDownClass(cls):
        os.remove(cls.path)

    def test_cpu_load_stays_host_master(self):
        for name in ("embed_tokens.weight", "lm_head.weight"):
            t = self.w_cpu[name]
            self.assertEqual(t.dtype, torch.float32)
            self.assertFalse(torch._is_device_only(t))
        q = self.w_cpu["layers.0.self_attn.q_proj.weight"]
        self.assertEqual(q.dtype, torch.q4_k)
        self.assertFalse(torch._is_device_only(q))

    def test_kuda_load_is_device_resident(self):
        for name in ("embed_tokens.weight", "lm_head.weight",
                     "layers.0.self_attn.q_proj.weight"):
            t = self.w_dev[name]
            self.assertTrue(torch._is_device_only(t), name)
            self.assertEqual(t.dtype, torch.q4_k)
            self.assertEqual(t.device, torch.device("kuda"))
        g = self.w_dev["layers.0.mlp.gate_proj.weight"]
        self.assertTrue(torch._is_device_only(g))
        self.assertEqual(g.dtype, torch.q6_k)
        self.assertEqual(tuple(self.w_dev["embed_tokens.weight"].shape),
                         (VOCAB, EMB))

    def test_gguf_read_raw_rows_partial(self):
        g = _vllm.gguf_open(self.path)
        # tail chunk crosses the 2048-row upload boundary
        part = _vllm.gguf_read_raw_rows(g, "token_embd.weight", 2048,
                                        VOCAB - 2048)
        self.assertEqual(part, self.emb_raw[2048 * 144:])
        one = _vllm.gguf_read_raw_rows(g, "token_embd.weight", 7, 1)
        self.assertEqual(one, self.emb_raw[7 * 144:8 * 144])

    def test_embedding_gather_matches_cpu(self):
        ids = [5, VOCAB - 1, 0, 2048]
        got = gather_rows(self.w_dev["embed_tokens.weight"], ids)
        self.assertEqual(tuple(got.shape), (len(ids), EMB))
        self.assertEqual(got.device, torch.device("kuda"))
        ref = gather_rows(self.w_cpu["embed_tokens.weight"], ids)
        for a, b in zip(_flat(got), _flat(ref)):
            self.assertAlmostEqual(a, b, places=4)

    def test_lm_head_linear_matches_cpu(self):
        x = torch.tensor([[((i % 11) - 5) * 0.05 for i in range(EMB)]],
                         device="kuda")
        got = F.linear(x, self.w_dev["lm_head.weight"])
        ref = F.linear(x.to("cpu"), self.w_cpu["lm_head.weight"])
        self.assertEqual(tuple(got.shape), (1, VOCAB))
        for a, b in zip(_flat(got), _flat(ref)):
            self.assertAlmostEqual(a, b, places=3)


class TestDeviceKV(unittest.TestCase):
    """Device-resident fp32 KV pools + RoPE tables: the paged-attention
    access pattern (offset-view writes, block cat, strided head reads,
    COW block copies) must match a host-master pool value-for-value."""

    NB, BS, KVH, HD = 4, 8, 2, 16

    def _pool_vals(self, bid, off, kvh):
        return [((bid * 31 + off * 7 + kvh * 3 + j) % 23) / 11.0 - 1.0
                for j in range(self.HD)]

    def _fill_pool(self, pool):
        for bid in range(self.NB):
            for off in range(self.BS):
                row = torch.tensor([self._pool_vals(bid, off, kvh)
                                    for kvh in range(self.KVH)])
                pool.select(0, bid).select(0, off).copy_(row)

    def test_zeros_device_and_offset_write(self):
        from vllm.model_executor.layers import zeros_device
        pool = zeros_device((self.NB, self.BS, self.KVH, self.HD))
        self.assertTrue(torch._is_device_only(pool))
        self.assertEqual(pool.device, torch.device("kuda"))
        self.assertEqual(pool.tolist()[1][3][0], [0.0] * self.HD)
        # KV write pattern: contiguous device view with nonzero offset
        row = torch.tensor([self._pool_vals(1, 3, kvh)
                            for kvh in range(self.KVH)])
        pool.select(0, 1).select(0, 3).copy_(row)
        self.assertEqual(pool.select(0, 1).select(0, 3).tolist(),
                         row.tolist())
        # untouched slots stay zero
        self.assertEqual(pool.select(0, 1).select(0, 4).tolist(),
                         [[0.0] * self.HD for _ in range(self.KVH)])

    def test_strided_head_read_and_block_cat(self):
        from vllm.model_executor.layers import zeros_device
        pool = zeros_device((self.NB, self.BS, self.KVH, self.HD))
        ref = torch.zeros(self.NB, self.BS, self.KVH, self.HD)
        self._fill_pool(pool)
        self._fill_pool(ref)
        # strided head view [BS, HD] out of a device block: clone downloads
        kh = pool.select(0, 2).select(1, 1)
        self.assertEqual(kh.tolist(), ref.select(0, 2).select(1, 1).tolist())
        self.assertFalse(torch._is_device_only(kh.contiguous()))
        # paged gather: cat of block views stays device-resident
        kc = torch.cat([pool.select(0, 0), pool.select(0, 2)], 0)
        self.assertTrue(torch._is_device_only(kc))
        self.assertEqual(tuple(kc.shape), (2 * self.BS, self.KVH, self.HD))
        rc = torch.cat([ref.select(0, 0), ref.select(0, 2)], 0)
        self.assertEqual(kc.tolist(), rc.tolist())
        # slice + head select + matmul on the gathered device blocks
        k = kc[:5].select(1, 0)
        q = torch.tensor([self._pool_vals(0, 1, 0)], device="kuda")
        got = torch.matmul(k, q.reshape(self.HD))
        want = torch.matmul(rc[:5].select(1, 0), q.reshape(self.HD))
        for a, b in zip(got.tolist(), want.tolist()):
            self.assertAlmostEqual(a, b, places=5)

    def test_cow_block_copy_dtod(self):
        from vllm.model_executor.layers import zeros_device
        pool = zeros_device((self.NB, self.BS, self.KVH, self.HD))
        self._fill_pool(pool)
        # COW: dst block <- src block, both device views (bulk DtoD)
        pool.select(0, 3).copy_(pool.select(0, 1))
        self.assertEqual(pool.select(0, 3).tolist(),
                         pool.select(0, 1).tolist())
        self.assertNotEqual(pool.select(0, 3).tolist(),
                            pool.select(0, 0).tolist())

    def test_fill_and_zero_device(self):
        from vllm.model_executor.layers import zeros_device
        t = zeros_device((3, 5))
        t.fill_(2.5)
        self.assertEqual(t.tolist(), [[2.5] * 5 for _ in range(3)])
        t.zero_()
        self.assertEqual(t.tolist(), [[0.0] * 5 for _ in range(3)])
        # broadcast copy from a host row into every device row
        row = torch.tensor([[1.0, -2.0, 3.0, -4.0, 5.0]])
        t.copy_(row)
        self.assertEqual(t.tolist(), [row.tolist()[0] for _ in range(3)])

    def test_ops_on_device_only_operands(self):
        from vllm.model_executor.layers import zeros_device
        a = zeros_device((2, 4))
        b = zeros_device((2, 4))
        av = [[(i + j) * 0.25 - 0.5 for j in range(4)] for i in range(2)]
        bv = [[(i - j) * 0.125 for j in range(4)] for i in range(2)]
        a.copy_(torch.tensor(av))
        b.copy_(torch.tensor(bv))
        ha, hb = torch.tensor(av), torch.tensor(bv)
        # contiguous device-only operands reach gemm/vec kernels and the
        # CPU twins: both must materialize host data, never read NULL
        self.assertEqual(torch.matmul(a, b.t()).tolist(),
                         torch.matmul(ha, hb.t()).tolist())
        self.assertEqual((a + b).tolist(), (ha + hb).tolist())
        self.assertEqual((a * b).tolist(), (ha * hb).tolist())
        self.assertEqual(torch.softmax(a, -1).tolist(),
                         torch.softmax(ha, -1).tolist())
        self.assertEqual(a.sum().item(), ha.sum().item())
        self.assertEqual(a.argmax().item(), ha.argmax().item())
        self.assertEqual(a.select(0, 1).tolist(), ha.select(0, 1).tolist())

    def test_rope_tables_device_and_gather(self):
        from vllm.model_executor.layers import (rope_tables, gather_rows,
                                                apply_rope)
        cd, sd = rope_tables(16, self.HD, 10000.0, "kuda")
        cc, sc = rope_tables(16, self.HD, 10000.0, "cpu")
        self.assertTrue(torch._is_device_only(cd))
        self.assertTrue(torch._is_device_only(sd))
        ids = [0, 5, 15]
        gd = gather_rows(cd, ids)
        gc = gather_rows(cc, ids)
        self.assertEqual(gd.device, torch.device("kuda"))
        for a, b in zip(_flat(gd), _flat(gc)):
            self.assertAlmostEqual(a, b, places=6)
        # full rope application with device tables matches the cpu tables
        x = torch.tensor([[[((t * 3 + h * 5 + j) % 17) / 8.0 - 1.0
                            for j in range(self.HD)]
                           for h in range(2)] for t in range(3)],
                         device="kuda")
        pos = [1, 4, 9]
        got = apply_rope(x, pos, cd, sd, "pair")
        want = apply_rope(x.to("cpu"), pos, cc, sc, "pair")
        for a, b in zip(_flat(got), _flat(want)):
            self.assertAlmostEqual(a, b, places=5)


if __name__ == "__main__":
    unittest.main()