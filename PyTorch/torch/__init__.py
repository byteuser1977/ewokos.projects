"""PyTorch-compatible subset for EwokOS (inference only).

Backed by the static ``_torch`` C extension (libtorch.a): covered ops
dispatch to KUDA, everything else runs in portable C.  See
projects/PyTorch/README.md for the full promise/deviation table.

Deviations from upstream torch worth knowing up front:
- dtype: float32 and int64 compute; weights-only q4_k/q6_k quantized blobs
  (linear + dequantize only); no dtype inference (default float32).
- device: "cpu" and "kuda" ("cuda" is an alias for kuda).
- no autograd: backward() raises RuntimeError.
- single-threaded; set_num_threads() is accepted but ignored.
- save/load use an npz subset, not the PyTorch pickle format.
"""

import builtins

import _torch
from ._io import save, load

__version__ = "0.1.0+ewokos"

Tensor = _torch.Tensor
float32 = _torch.float32
float = float32          # alias; float64 is NOT supported
int64 = _torch.int64
long = int64
# weights-only quantized dtypes (raw ggml Q4_K / Q6_K super-blocks); opaque
# to elementwise ops, consumed by linear() and expanded by dequantize().
q4_k = _torch.q4_k
q6_k = _torch.q6_k

device = _torch.device


def _norm_shape(size):
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        return tuple(size[0])
    return tuple(size)


def tensor(data, dtype=None, device=None):
    """Build a tensor from (possibly nested) sequences or a scalar."""
    shape = []
    node = data
    while isinstance(node, (list, tuple)):
        shape.append(len(node))
        if len(node) == 0:
            break
        node = node[0]
    flat = []

    def walk(node, depth):
        if depth == len(shape):
            if isinstance(node, (list, tuple)):
                raise ValueError("inhomogeneous nested sequence")
            flat.append(node)
            return
        if not isinstance(node, (list, tuple)) or len(node) != shape[depth]:
            raise ValueError("inhomogeneous nested sequence")
        for item in node:
            walk(item, depth + 1)

    walk(data, 0)
    return _torch._from_flat(flat, shape, dtype, device)


def zeros(*size, dtype=None, device=None):
    return _torch.zeros(_norm_shape(size), dtype, device)


def ones(*size, dtype=None, device=None):
    return _torch.ones(_norm_shape(size), dtype, device)


def empty(*size, dtype=None, device=None):
    """Deviation: empty() is zero-filled in this subset."""
    return _torch.empty(_norm_shape(size), dtype, device)


def full(size, fill_value, dtype=None, device=None):
    if isinstance(size, int):
        size = (size,)
    return _torch.full(tuple(size), dtype=dtype, device=device,
                       fill_value=builtins.float(fill_value))


def arange(start, end=None, step=1, device=None):
    if end is None:
        if device is None:
            return _torch.arange(builtins.float(start))
        return _torch.arange(builtins.float(start), device)
    return _torch.arange(builtins.float(start), builtins.float(end),
                         builtins.float(step), device)


def randn(*size, device=None):
    """Standard normal samples (xorshift64* + Box-Muller, not MT19937)."""
    return _torch.randn(_norm_shape(size), device)


manual_seed = _torch.manual_seed
frombuffer = _torch.frombuffer


# -- device-resident weights (large-model load path) -------------------------
# A device-only tensor keeps its canonical bytes in KUDA device memory and
# never occupies the host heap.  The vLLM loader streams quantized weights
# into such tensors so a model is bounded by device memory, not the x86 heap.
_kuda_alloc = _torch._kuda_alloc
_kuda_upload_at = _torch._kuda_upload_at
_kuda_free = _torch._kuda_free
_kuda_memset = _torch._kuda_memset
_kuda_download_rows = _torch._kuda_download_rows
_is_device_only = _torch._is_device_only
_tensor_dptr = _torch._tensor_dptr


def from_device(dtype, shape, dptr, nbytes):
    """Wrap an existing KUDA device buffer as a tensor (no host copy)."""
    return _torch._from_device(dtype, tuple(shape), dptr, nbytes)


def cat(tensors, dim=0):
    return _torch.cat(tensors, dim)


matmul = _torch.matmul
mm = _torch.mm
dot = _torch.dot
add = _torch.add
sub = _torch.sub
mul = _torch.mul
div = _torch.div
eq = _torch.eq
ne = _torch.ne
lt = _torch.lt
le = _torch.le
gt = _torch.gt
ge = _torch.ge
is_tensor = _torch.is_tensor
set_num_threads = _torch.set_num_threads
get_num_threads = _torch.get_num_threads


def sum(input, dim=None, keepdim=False):
    return input.sum(dim=dim, keepdim=keepdim)


def mean(input, dim=None, keepdim=False):
    return input.mean(dim=dim, keepdim=keepdim)


def max(input, dim=None, keepdim=False):
    """Deviation: with dim, returns values only (no indices tuple)."""
    return input.max(dim=dim, keepdim=keepdim)


def min(input, dim=None, keepdim=False):
    """Deviation: with dim, returns values only (no indices tuple)."""
    return input.min(dim=dim, keepdim=keepdim)


def argmax(input, dim=None, keepdim=False):
    return input.argmax(dim=dim, keepdim=keepdim)


def softmax(input, dim=-1):
    return _torch.softmax(input, dim)


def exp(input):
    return input.exp()


def log(input):
    return input.log()


def sqrt(input):
    return input.sqrt()


def abs(input):
    return input.abs()


def neg(input):
    return input.neg()


def tanh(input):
    return input.tanh()


def sigmoid(input):
    return input.sigmoid()


def relu(input):
    return input.relu()


def equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool((a == b).min().item())


class _NoGrad:
    """no_grad() is a no-op here: autograd never records anything."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __call__(self, fn):
        return fn


def no_grad():
    return _NoGrad()


def is_grad_enabled():
    return False


class _KudaShim:
    """torch.cuda surface mapped onto KUDA."""

    @staticmethod
    def is_available():
        return _torch._kuda_available()

    @staticmethod
    def device_count():
        return 1 if _torch._kuda_available() else 0

    @staticmethod
    def get_device_name(idx=0):
        return _torch._kuda_device_name()


cuda = _KudaShim()
kuda = cuda

from . import functional
from . import nn