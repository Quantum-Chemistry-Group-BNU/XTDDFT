"""Operator-local CPU caches for real molecular XTDA."""

from contextvars import ContextVar
from functools import partial
from time import perf_counter

import numpy as np
from pyscf import lib
from pyscf.dft import numint

from .hxc_part import _add_spin_conserving_jk, _xc_response_params, gen_response_tda
from . import native, ri_response as ri


def _workers():
    return lib.num_threads() if hasattr(native.library(False), "ri_k_parallel") else 1


def _apply_pairs(pairs, c, o, v, hyb, workers, x, y):
    work = np.empty((c+o+workers, o+v))
    native.library(False).mo_exchange(c, o, v, len(x), -hyb, workers, native.buffers(pairs, x, y, work))


def _pair_exchange(td, coeff, fitting, budget, info):
    c, o, v = td.nc, td.no, td.nv
    ni, na = c+o, o+v
    ij, ab = ni*(ni+1)//2, na*(na+1)//2
    size = 8*ij*ab
    # DF.ao2mo holds two Fortran MO copies and two packed blocks while building.
    front, per_aux = 8*td.nao*(ni+na), 8*(ij+ab)
    block = min(fitting.blockdim, len(fitting._cderi), (budget-size-front)//per_aux)
    workers = min(_workers(), ni+c, (budget-size)//(8*na)-ni)
    work = max(front+block*per_aux, 8*(ni+workers)*na)
    if (not c or not v or block < 1 or workers < 1 or ij*ab >= 2**31
            or not hasattr(native.library(False), "mo_exchange")):
        return None, None
    start = perf_counter()
    fit = fitting.copy()
    fit.blockdim = block
    occ, vir = coeff[:, :ni], coeff[:, c:]
    pairs = fit.ao2mo((occ, occ, vir, vir), compact=True)
    info.update(k="pairs", k_bytes=pairs.nbytes, k_work=work, block=block, k_workers=workers,
                k_build_s=perf_counter()-start)

    def skip_ao_k(mol, dm, hermi):
        # This private view contributes J and XC only. Add -hyb K in MO space.
        if hermi or dm.ndim != 3 or dm.shape[1:] != (td.nao, td.nao):
            raise ValueError("Expected a batch of nonsymmetric transition densities")
        return np.broadcast_to(0., dm.shape)

    return skip_ao_k, partial(_apply_pairs, pairs, c, o, v, td.hyb, workers)


def _exchange(td, coeff, factors, info):
    occ = coeff[:, :td.nc+td.no]
    mf, n, rank = td.mf, td.nao, occ.shape[1]
    fitting = getattr(mf, "with_df", None)
    packed = ri.cpu_factors(fitting, n)
    if (packed is None or not td.hyb or td.omega or getattr(mf, "only_dfj", True)
            or "get_k" in vars(mf) or "get_jk" in vars(mf)):
        return None, None

    budget = int(td.ri_k_mib * 2**20)
    if td.ri_k_pairs:
        return _pair_exchange(td, coeff, fitting, budget, info)

    # Reserve the occupied transform first, then one scratch block per call.
    plane, half = 8*n*n, 8*n*rank
    size = len(packed)*half
    full = budget >= size + len(packed)*plane + half
    if full:
        size += len(packed)*plane
    scratch = half if full else half + plane
    block = min(40, len(packed), (budget-size)//scratch)
    if block < 1 or block*n >= 2**31:
        return None, None

    start = perf_counter()
    cache = []
    for i in range(0, len(packed), block):
        part = packed[i:i+block]
        b = lib.unpack_tril(part)
        # (B_P C_occ)^T, with beta occupied columns a prefix of alpha.
        right = (occ.T @ b.reshape(-1, n).T).reshape(rank, len(part), n)
        cache.append((b if full else part, right))
        del b
    info.update(k="full" if full else "half", k_bytes=size, k_work=block*scratch,
                block=block, k_build_s=perf_counter()-start)
    cpu = native.library(False)
    # The unpacked integral block is shared. Each concurrent GEMM needs its own work array.
    slots = 1 + (budget-size-block*scratch) // (block*half)
    threads = min(_workers(), slots)
    beta = td.nc

    def get_k(mol, dm, hermi):
        a, b = factors.get()
        batch = len(a)
        if hermi or dm.shape != (2*batch, n, n):
            return mf.get_k(mol, dm, hermi=hermi)
        out = np.zeros(dm.shape)
        workers = min(threads, 2*batch)
        work = np.empty((workers, rank, block, n))
        buf = None if full else np.empty((block, n, n))
        info["k_work"] = max(info["k_work"], work.nbytes + (0 if full else buf.nbytes))
        info["k_workers"] = max(info.get("k_workers", 0), workers)
        for data, right in cache:
            eri = data if full else lib.unpack_tril(data, out=buf)
            args = (n, rank, beta, batch, len(eri), native.buffers(a, b, eri, right, work, out))
            native.check(cpu.ri_k(*args) if workers == 1 else cpu.ri_k_parallel(*args, workers))
        return out

    return get_k, None


def _apply_gga(apply, mo, kernel, c, o, v, workers, stride, x, y):
    work = np.empty((workers, stride))
    native.check(apply(c, o, v, len(x), len(mo), mo.shape[-1], workers,
                       native.buffers(mo, kernel, x, y, work)))


def _project_grid(mo, coeff, panels, n):
    """Project before PySCF reuses its AO buffer, including partial end blocks."""
    block, offset = mo.shape[-1], 0
    for ao, mask, weights, coords in panels:
        j = 0
        panel = ao if ao.ndim == 3 else ao[None]
        while j < len(coords):
            index, shift = divmod(offset+j, block)
            count = min(block-shift, len(coords)-j)
            target = mo[index, :, :, shift:shift+count]
            for s in range(mo.shape[2]):
                np.matmul(coeff.T, panel[s, j:j+count].T, out=target[:, s])
            j += count
        offset += len(coords)
        yield ao, mask, weights, coords
    if offset != n:
        raise ValueError("Unexpected grid size")


def spin_grid(coeff, i, a, d, n, kernel, panels, info, budget, build, label):
    block = 4*numint.BLKSIZE
    blocks = (n+block-1)//block
    size = 8*blocks*block*d*(i+a+d)
    stride = i*a + (i+2)*d*block
    workers = min(blocks, (budget-size)//(8*stride), _workers())
    if (workers < 1 or size+build > budget or max(blocks, stride, (i+a)*d*block) >= 2**31
            or not hasattr(native.library(False), "sf_grid")):
        return None
    mo = np.zeros((blocks, i+a, d, block))
    for _ in _project_grid(mo, coeff, panels, n):
        pass
    f = np.zeros((d, d, blocks*block))
    f[:, :, :n] = kernel.reshape(d, d, n).swapaxes(0, 1)
    info.update(grid_workers=workers, pair_work=max(info["pair_work"],
                size+max(build, 8*workers*stride)))
    info[label] = size

    def apply(x):
        if x.ndim != 3 or x.shape[1:] != (i, a) or len(x) >= 2**31:
            raise ValueError("Expected a batch of transverse amplitudes")
        x = np.ascontiguousarray(x)
        work = np.empty((workers, stride))
        y = np.zeros(x.shape)
        native.check(native.library(False).sf_grid(i, a, d, len(x), blocks, block, workers,
                     native.buffers(mo, f, x, y, work)))
        return y

    return apply


def _mo_grid(td, coeff, info, budget=None):
    mf = td.mf
    ni, grids = mf._numint, mf.grids
    cpu = native.library(False)
    c, o, v = td.nc, td.no, td.nv
    apply = getattr(cpu, "uks_gga" if td.type_u else "mo_gga", None)
    if (type(ni) is not numint.NumInt or td.xctype != "GGA" or td.omega or not c or not v
            or apply is None or coeff.shape[1] != (1+int(td.type_u))*(c+o+v)
            or {"nr_uks_fxc", "cache_xc_kernel", "block_loop", "eval_ao"} & vars(ni).keys()):
        return None
    n, m = len(grids.weights), coeff.shape[1]
    block = 4*numint.BLKSIZE
    blocks = (n+block-1)//block
    size = 8*blocks*block*(4*m+64)
    stride = (c+o)*v + c*(o+v) + (c+o+4)*4*block
    if budget is None:
        budget = int(td.ao_cache_mib*2**20)
    slots = (budget-size)//(8*stride)
    workers = min(blocks, slots, _workers())
    if workers < 1 or max(blocks, stride, m*4*block) >= 2**31:
        return None

    start = perf_counter()
    mo = np.zeros((blocks, m, 4, block))
    def block_loop(*args, **kwargs):
        return _project_grid(mo, coeff, ni.block_loop(*args, **kwargs), n)

    cached = ni.copy()
    cached.block_loop = block_loop
    ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    _, _, fxc = cached.cache_xc_kernel(mf.mol, grids, mf.xc, td.ctx.mo_coeff, td.ctx.mo_occ, 1)
    kernel = np.zeros((2, 4, 2, 4, blocks*block))
    np.multiply(fxc, grids.weights, out=kernel[..., :n])
    info.update(mo_bytes=size, mo_work=8*stride*workers, mo_workers=workers,
                mo_build_s=perf_counter()-start)
    return partial(_apply_gga, apply, mo, kernel, c, o, v, workers, stride)


def _grid(td, info):
    grids, ni = td.mf.grids, td.mf._numint
    if type(ni) is not numint.NumInt or td.xctype not in ("LDA", "GGA"):
        return ni
    budget = int(td.ao_cache_mib * 2**20)
    per_point = 8 * td.nao * (1 if td.xctype == "LDA" else 4)
    unit = numint.BLKSIZE
    points = budget // per_point
    if points < min(4*unit, len(grids.coords)):
        return ni
    cache = {}

    def eval_ao(mol, coords, *, deriv, non0tab, cutoff, out):
        key = (coords.ctypes.data, len(coords), deriv)
        if key in cache:
            info["ao_hits"] += 1
            return cache[key]
        kwargs = dict(deriv=deriv, non0tab=non0tab, cutoff=cutoff)
        if (deriv != int(td.xctype == "GGA") or not np.shares_memory(coords, grids.coords)
                or info["ao_bytes"] + len(coords)*per_point > budget):
            return ni.eval_ao(mol, coords, out=out, **kwargs)
        # PySCF overwrites its block buffer on the next iteration. Own this block.
        start = perf_counter()
        try:
            ao = ni.eval_ao(mol, coords, **kwargs)
        except MemoryError:
            return ni.eval_ao(mol, coords, out=out, **kwargs)
        cache[key] = ao
        info["ao_bytes"] += ao.nbytes
        info["ao_build_s"] += perf_counter()-start
        return ao

    cached = ni.copy()
    cached.eval_ao = eval_ao
    if points < len(grids.coords):
        # Keep PySCF's screen indices aligned at partial-cache boundaries.
        result = ni.copy()
        result.block_loop = partial(cached.block_loop, blksize=min(points//unit, 1200)*unit)
        return result
    return cached


def response(td, coeff):
    """Only the private SCF view used by gen_response_tda sees the overrides."""
    mf = td.mf.copy()
    info = td.cache_info
    factors = ContextVar("transition_factors")
    project_k = None
    if td.ri_k_mib:
        try:
            exchange, project_k = _exchange(td, coeff, factors, info)
        except MemoryError:
            exchange = None
        if exchange is not None:
            mf.get_k = exchange
    project_xc = None
    if td.ao_cache_mib and td.mfxctype:
        if td.mo_grid:
            try:
                project_xc = _mo_grid(td, coeff, info)
            except MemoryError:
                pass
        if project_xc is None:
            mf._numint = _grid(td, info)
    if project_xc is None:
        hxc = gen_response_tda(mf, hermi=0, ctx=td.ctx)
    else:
        _, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)

        def hxc(dm):
            return _add_spin_conserving_jk(mf, np.broadcast_to(0., dm.shape), dm,
                                            hybrid and project_k is None, hyb, omega, alpha, 0)

    def apply(dm, a, b):
        token = factors.set((a, b))
        try:
            return td._apply_response_in_batches(hxc, dm)
        finally:
            factors.reset(token)

    return apply, tuple(fn for fn in (project_k, project_xc) if fn is not None)
