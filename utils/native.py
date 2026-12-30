"""FP64 native kernels. Array owners remain live for the entire C call."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

Int = ct.c_int
Ptr = ct.c_void_p
Buffers = Ptr * 9


@lru_cache(None)
def library(gpu):
    lib = ct.CDLL(str(Path(__file__).with_name("cuda.so" if gpu else "cpu.so")))
    lib.xtda.argtypes = [Ptr, Ptr, Int, Int, Int, Int, Int, Buffers, Int]
    lib.xtda.restype = ct.c_char_p
    if hasattr(lib, "xtda_fock"):
        lib.xtda_fock.argtypes = [Ptr, Ptr, Int, Int, Int, Int, Buffers]
        lib.xtda_fock.restype = ct.c_char_p
    if hasattr(lib, "pair_response"):
        lib.pair_response.argtypes = [Ptr] + [Int]*6 + [Buffers]
        lib.pair_response.restype = ct.c_char_p
    if not gpu:
        if hasattr(lib, "df_weights"):
            lib.df_weights.argtypes = [Int, Int, Int, Buffers]
            lib.df_weights.restype = None
        lib.ri_k.argtypes = [Int, Int, Int, Int, Int, Buffers]
        lib.ri_k.restype = ct.c_char_p
        if hasattr(lib, "ri_k_parallel"):
            lib.ri_k_parallel.argtypes = [*lib.ri_k.argtypes, Int]
            lib.ri_k_parallel.restype = ct.c_char_p
        for name in ("mo_gga", "uks_gga", "sf_grid"):
            if hasattr(lib, name):
                getattr(lib, name).argtypes = [Int] * 7 + [Buffers]
                getattr(lib, name).restype = ct.c_char_p
        if hasattr(lib, "mo_exchange"):
            lib.mo_exchange.argtypes = [Int, Int, Int, Int, ct.c_double, Int, Buffers]
            lib.mo_exchange.restype = None
    return lib


def optional_library(gpu, info=None):
    """Only loading is optional. Never hide a kernel or ABI error."""
    try:
        return library(gpu)
    except OSError:
        if info is not None:
            info.update(k="reference", fallback="native_unavailable")
        return None


def context(xp):
    if xp is np:
        return None, None
    return xp.cuda.device.get_cublas_handle(), xp.cuda.get_current_stream().ptr


def location(xp):
    if xp is not np:
        return xp.cuda.runtime.getDevice(), xp.cuda.get_current_stream().ptr


def trials(xp, rows, width, device):
    if device and isinstance(rows, xp.ndarray) and rows.device.id != device[0]:
        raise ValueError("Trials must be on the current device")
    x = xp.ascontiguousarray(rows)
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != width or not x.size or x.dtype != np.float64:
        raise ValueError(f"Expected nonempty float64 trials of width {width}")
    if x.size >= 2**31:
        raise OverflowError("Response batch exceeds 32-bit indexing")
    return x


def buffers(*arrays, xp=np, host=0):
    def address(x, module):
        if x is None:
            return None
        if not isinstance(x, module.ndarray) or x.dtype != np.float64 or not x.flags.c_contiguous:
            raise ValueError("Expected contiguous float64 data")
        if module is np:
            if not x.flags.aligned:
                raise ValueError("Unaligned host array")
            return x.ctypes.data
        if x.device.id != xp.cuda.runtime.getDevice() or x.data.ptr % 8:
            raise ValueError("Wrong device or unaligned GPU array")
        return x.data.ptr
    return Buffers(*(address(a, np if i >= len(arrays)-host else xp)
                     for i, a in enumerate(arrays)))


def check(error):
    if error:
        raise RuntimeError(error.decode())


def exchange(xp, eri, weights, x, core, opened, workers):
    batch, ni, na = x.shape
    if (not batch or not ni or not na or batch*ni*na >= 2**31 or batch > 4*65535
            or eri.shape != (ni*(ni+1)//2, na*(na+1)//2) or weights.shape != (4, 4)
            or not 0 <= core <= ni or not 0 <= opened <= na):
        raise ValueError("Invalid packed exchange dimensions")
    y = xp.empty_like(x)
    work = np.empty_like(x) if xp is np else None
    check(library(xp is not np).pair_response(
        context(xp)[1], ni, na, core, opened, batch, workers,
        buffers(eri, weights, x, y, work, xp=xp)))
    return y
