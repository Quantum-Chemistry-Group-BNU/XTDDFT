"""RI projection, per-request memory limits and three-center recovery."""

import gc
from copy import copy
from functools import wraps
from numbers import Real
from time import perf_counter

import numpy as np
import psutil
from pyscf import df, lib
from ..XTDDFT.base import _get_hcore, _get_mo_fock, _gpu_oom, _make_spin_dm
from ..XTDDFT.grad._backend import gpu_available_memory
from .backend import backend

from . import native


def check_budget(value):
    if not ((isinstance(value, str) and value == "auto")
            or (isinstance(value, Real) and 0 <= value < np.inf)):
        raise ValueError("Expected 'auto' or a finite nonnegative budget in MiB")


def budget_bytes(td, attr="derivative_mib"):
    """One snapshot per request. Leave a third for library workspaces."""
    mib = getattr(td, attr, 0)
    if mib != "auto":
        return int(mib * 2**20)
    try:
        if backend.is_gpu:
            # Includes reusable CuPy blocks and respects the active device's pool limit.
            free = gpu_available_memory()
        else:
            remaining = getattr(td.mf, 'max_memory', 0) * 1e6 - psutil.Process().memory_info().rss
            free = min(remaining, psutil.virtual_memory().available)
    except (OSError, psutil.Error, RuntimeError):
        return 0
    return max(0, int(free)) * 2 // 3


def memory_error(err):
    return (isinstance(err, MemoryError) or _gpu_oom(err) or
            backend.is_gpu and str(err) in (
                "out of memory", "cuBLAS status 3", "CUBLAS_STATUS_ALLOC_FAILED",
                "CUSOLVER_STATUS_ALLOC_FAILED", "Insufficient memory for storing intermediates"))


def release():
    # Call outside the except block so the traceback no longer owns the cache.
    gc.collect()
    backend.xp.get_default_memory_pool().free_all_blocks()


def blocked(td):
    """Use GPU4PySCF's three-center J/K on a private DF object, including for Delta A."""
    mf = td.mf.copy()
    fit = mf.with_df = td.mf.with_df.copy()
    size = td.nao

    def get_blksize(extra=0, nao=None, mem_fraction=.3):
        # Reserve space for both density factors, XC and the active solver.
        words = gpu_available_memory() // 8
        return max(1, min(64, int(words * min(mem_fraction, .125)) // ((nao or size)**2 + extra)))

    fit.get_blksize = get_blksize
    options = dict(mf=mf, pair_mib=0)
    # XSF's preconditioner passes an explicit width to DF.loop.
    if hasattr(td, "delta_a_diag_df_aux_batch_size"):
        options["delta_a_diag_df_aux_batch_size"] = min(td.delta_a_diag_df_aux_batch_size or 64,
                                                       get_blksize())
    return options


def operator(build):
    """Keep the original Davidson iteration and replay only the failed trial batch."""
    @wraps(build)
    def generate(td, *args, **kwargs):
        td.cache_info = {}

        def fallback():
            release()
            view = copy(td)
            vars(view).update(blocked(td), cache_info={})
            result = build(view, *args, **kwargs)
            if hasattr(view, "vects"):
                td.vects = view.vects
            td.cache_info = view.cache_info
            td.cache_info.update(k="three_center", fallback="gpu_oom")
            return result

        try:
            active, diag = build(td, *args, **kwargs)
        except (MemoryError, RuntimeError) as err:
            if not (backend.is_gpu and td.pair_mib and memory_error(err) and available(td)):
                raise
            active = None
        if active is None:
            return fallback()
        if not td.cache_info.get("pair_bytes"):
            return active, diag
        if not backend.is_gpu:
            return td._batched_vind(active), diag
        recovered = False

        def apply(rows):
            nonlocal active, recovered
            if not recovered:
                try:
                    return active(rows)
                except (MemoryError, RuntimeError) as err:
                    if not memory_error(err):
                        raise
                active = None
                recovered = True
            if active is None:
                active, _ = fallback()
            return active(rows)

        return td._batched_vind(apply), diag
    return generate


def solver(run):
    """Workspace allocation outside a matvec needs a fresh reference solve."""
    @wraps(run)
    def solve(td, *args, **kwargs):
        try:
            return run(td, *args, **kwargs)
        except (MemoryError, RuntimeError) as err:
            if not (backend.is_gpu and td.davidson and td.pair_mib and td.e is None
                    and memory_error(err) and available(td)):
                raise
        release()
        with lib.temporary_env(td, **blocked(td)):
            result = run(td, *args, **kwargs)
        td.cache_info.update(k="three_center", fallback="gpu_oom")
        return result
    return solve


def zero_k(mol, dm, hermi):
    """J or K is already included in the projected response."""
    if hermi or dm.ndim != 3:
        raise ValueError("Expected a batch of nonsymmetric transition densities")
    return backend.xp.broadcast_to(backend.xp.asarray(0.), dm.shape)


def restricted(td):
    """Closed, open, virtual in that order, with one common orbital basis."""
    if td.mf.mo_coeff.ndim != 2 or td.mo_coeff.shape != (2, td.nao, td.nao):
        return False
    xp = backend.xp
    count = xp.asarray([td.nc+td.no, td.nc])
    return (xp.array_equal(td.mo_occ, xp.arange(td.nao) < count[:, None])
            and xp.array_equal(td.mo_coeff[0], td.mo_coeff[1]))


def cpu_factors(fit, nao):
    """The packed CPU contractions require an in-memory FP64 lower triangle."""
    raw = getattr(fit, "_cderi", None)
    if (type(fit) is df.DF and isinstance(raw, np.ndarray) and raw.dtype == np.float64
            and raw.ndim == 2 and raw.shape[1] == nao*(nao+1)//2 and raw.flags.c_contiguous and len(raw)):
        return raw
    return None


def available(td, info=None):
    mf = td.mf
    fit = getattr(mf, "with_df", None)
    if (not td.accelerate or td.ctx.cell is not None or td.omega or getattr(mf, "only_dfj", True)
            or td.mo_coeff.dtype != np.float64 or {"get_k", "get_j", "get_jk"} & vars(mf).keys()
            or (td.accelerate is True and
                not hasattr(native.optional_library(backend.is_gpu, info), "pair_response"))):
        return False
    if backend.is_gpu:
        raw = getattr(fit, "_cderi", None)
        from gpu4pyscf.df.df import DF
        xp = backend.xp
        # Older GPU4PySCF layouts sort AO indices inside DF.loop.
        return (type(fit) is DF and xp.cuda.runtime.getDeviceCount() == 1
                and getattr(fit, "_cderi_idx", None) is not None and fit.nao == td.nao
                and isinstance(raw, (list, tuple, dict)) and len(raw) == 1
                and (not isinstance(raw, dict) or 0 in raw) and isinstance(raw[0], xp.ndarray)
                and raw[0].dtype == np.float64 and raw[0].shape[0] == fit.naux)
    return cpu_factors(fit, td.nao) is not None


def _reference(td, dm, j, k):
    """Give the unmodified DFT driver its J/K, and keep the unscaled K for Delta A."""
    xp, ref = backend.xp, td.mf
    k[0] += k[1]
    view = ref.copy()
    core = _get_hcore(ref)
    view.get_hcore = lambda mol=None: core

    def get_jk(mol, d, hermi=1, *args, **kwargs):
        if mol is ref.mol and hermi == 1 and not args and not kwargs and xp.array_equal(dm, d):
            td.cache_info["reused_jk"] = True
            return j, k.copy()
        return ref.get_jk(mol, d, hermi, *args, **kwargs)

    view.get_jk = get_jk
    td._fock_mo = _get_mo_fock(view, td.mo_coeff, td.mo_occ)
    c = td.mo_coeff[0]
    td._hf_fock_mo = tuple(c.T @ v @ c for v in core+j.sum(0)-k)


def _transform(fit, occ, vir, block, q, ij, ab, td=None):
    xp = backend.xp
    if isinstance(q, tuple):
        co, ov = q
        c, o = co.shape[1:]
        q = None
    else:
        o = 0
    if xp is np:
        fit = fit.copy()
        fit.blockdim = block
        g = fit.ao2mo((occ, occ, vir, vir), compact=True)
        if q is not None or o:
            start = 0
            for packed in fit.loop():
                stop = start + len(packed)
                b = lib.unpack_tril(packed)
                if o:
                    left = occ[:, c:].T @ b
                    np.matmul(occ[:, :c].T, left.swapaxes(1, 2), out=co[start:stop])
                    np.matmul(left, vir[:, o:], out=ov[start:stop])
                    del left
                else:
                    np.matmul(occ.T @ b, vir, out=q[start:stop])
                del b
                start = stop
        return g

    from gpu4pyscf.lib.cupy_helper import contract
    ii, jj = xp.tril_indices(occ.shape[1])
    aa, bb = xp.tril_indices(vir.shape[1])
    g = xp.empty((ij, ab))
    if td is not None:
        dm = _make_spin_dm(td.mo_coeff, td.mo_occ)
        j, k = xp.zeros((2, *dm.shape))
        core = td.nc
    start = 0
    for b, _ in fit.loop(blksize=block):
        stop = start + len(b)
        left = contract("Luv,ui->Liv", b, occ)
        if td is not None:
            # The open-shell increment suffices for K_alpha - K_beta.
            flat = b.reshape(len(b), -1)
            j += (dm.reshape(2, -1) @ flat.T @ flat).reshape(dm.shape)
            closed = left[:, :core].reshape(-1, td.nao)
            opened = (left[:, core:] if occ.shape[1] > core
                      else td.ctx.orbo_a[:, core:].T @ b).reshape(-1, td.nao)
            k[1] += closed.T @ closed
            k[0] += opened.T @ opened
            del closed, opened, flat
        if q is not None:
            contract("Liv,va->Lia", left, vir, out=q[start:stop])
        # In restricted XSF, the C-O and O-V Coulomb factors are already in
        # the occupied and virtual exchange panels. Never form the full C-V array.
        oo = left @ occ
        if o:
            co[start:stop] = oo[:, :c, c:]
        loo = oo[:, ii, jj]
        del left, oo
        right = contract("Luv,ua->Lav", b, vir)
        vv = right @ vir
        if o:
            ov[start:stop] = vv[:, :o, o:]
        lvv = vv[:, aa, bb]
        del vv
        contract("Li,La->ia", loo, lvv, beta=float(start != 0), out=g)
        del right, loo, lvv
        start = stop
    if start != fit.naux:
        raise ValueError("Incomplete single-device RI integral blocks")
    if td is not None:
        _reference(td, dm, j, k)
    return g


def build(td, occ, vir, budget, stats, *, coulomb=False, opened=0):
    """Use physical AO order and bound the extra cache and transformation arrays."""
    xp = backend.xp
    n, ni, na = td.nao, occ.shape[1], vir.shape[1]
    fit = td.mf.with_df
    aux = fit.naux if backend.is_gpu else len(fit._cderi)
    ij, ab = ni*(ni+1)//2, na*(na+1)//2
    charge = ni*na if coulomb else opened*(ni+na-2*opened)
    size = 8 * (ij*ab + aux*charge)
    fixed = 8*(2*n*(ni+na) + 2*(ij+ab) + n*n)
    if td.accelerate == "python":
        # One occupied row of exchange integrals and its spin weights.
        fixed += 8 * (2*ni*na*na + ni*ni + na*na)
    reference = (backend.is_gpu and td.pair_mib == "auto" and restricted(td)
                 and td._fock_mo is None and td.xctype == "GGA" and td.no > 0
                 and "get_veff" not in vars(td.mf) and getattr(td.mf, "second_grids", None) is None)
    if reference:
        fixed += 8*24*n*n
    per_aux = 8*(2*n*n + n*max(ni, na) + max(ni, na)**2 + ij+ab)
    block = min(256, aux, (budget-size-fixed)//per_aux)
    if block < 1 or min(ni, na) < 1 or max(ij, ab, ni*na) >= 2**31:
        return None
    start = perf_counter()
    try:
        if opened:
            q = xp.empty((aux, ni-opened, opened)), xp.empty((aux, opened, na-opened))
        else:
            q = xp.empty((aux, ni, na)) if coulomb else None
        g = _transform(fit, xp.ascontiguousarray(occ), xp.ascontiguousarray(vir),
                       block, q, ij, ab, td if reference else None)
    except MemoryError:
        if backend.is_gpu:
            raise
        return None
    if g.shape != (ij, ab) or g.dtype != np.float64 or not g.flags.c_contiguous:
        raise ValueError("Unexpected packed MO integrals")
    stats.update(pair_bytes=stats.get("pair_bytes", 0)+size,
                 pair_work=max(stats.get("pair_work", 0), fixed+block*per_aux),
                 pair_build_s=stats.get("pair_build_s", 0.)+perf_counter()-start)
    return g, q


def _array_exchange(xp, eri, weights, x, core, opened):
    """Contract packed (ij|ab) without expanding the full response matrix."""
    def triangle(index):
        hi = xp.maximum(index[:, None], index)
        return hi*(hi+1)//2 + xp.minimum(index[:, None], index)

    batch, ni, na = x.shape
    i, a = xp.arange(ni), xp.arange(na)
    ij, ab = triangle(i), triangle(a)
    group = 2*(i[:, None] >= core) + (a < opened)
    x = x.astype(np.result_type(x.dtype, np.float64), copy=False)
    y = xp.empty_like(x)
    for row in range(ni):
        panel = eri[ij[row, :, None, None], ab]
        panel *= weights[group[row, :, None], group[:, None, :]]
        y[:, row] = xp.einsum("jab,sjb->sa", panel, x)
    return y


def exchange(eri, weights, core, opened, *, use_native=True):
    xp = backend.xp
    location = native.location(xp)
    w = xp.asarray(weights, dtype=np.float64, order="C")
    workers = 1 if backend.is_gpu else lib.num_threads()

    def apply(x):
        if backend.xp is not xp or native.location(xp) != location:
            raise RuntimeError("Backend, device or stream changed after RI setup")
        if not use_native:
            return _array_exchange(xp, eri, w, x, core, opened)
        return native.exchange(xp, eri, w, xp.ascontiguousarray(x), core, opened, workers)

    return apply


def spin_flip(td, occ, vir, opened=0):
    if not td.pair_mib or not available(td, td.cache_info):
        return None
    budget = budget_bytes(td, "pair_mib")
    data = build(td, occ, vir, budget, td.cache_info, opened=opened)
    if data is not None:
        td.cache_info["pair_budget"] = budget
    return data


def spin_conserving(td):
    """J couples both spin densities. K acts separately on each spin."""
    if not td.pair_mib or not td.hyb or not available(td, td.cache_info):
        return None
    xp = backend.xp
    ctx = td.ctx
    weights = np.full((4, 4), -td.hyb)
    budget = budget_bytes(td, "pair_mib")
    info = dict(pair_budget=budget)
    if td.type_u:
        factors = []
        for occ, vir in ((ctx.orbo_a, ctx.orbv_a), (ctx.orbo_b, ctx.orbv_b)):
            data = build(td, occ, vir, budget//2, info, coulomb=True)
            if data is None:
                return None
            g, q = data
            k = exchange(g, weights, occ.shape[1], 0, use_native=td.accelerate is True)
            factors.append((k, q.reshape(len(q), -1)))
        (ka, qa), (kb, qb) = factors

        def add(x, y):
            a, b = td._split_vectors(x, ctx)
            ya, yb = td._split_vectors(y, ctx)
            charge = a.reshape(len(x), -1) @ qa.T + b.reshape(len(x), -1) @ qb.T
            ya += ka(a) + (charge @ qa).reshape(a.shape)
            yb += kb(b) + (charge @ qb).reshape(b.shape)
    else:
        c, o, v = ctx.nc, ctx.no, ctx.nv
        data = build(td, ctx.orbo_a, ctx.orbv_b, budget, info, coulomb=True)
        if data is None:
            return None
        g, q = data
        q = q.reshape(len(q), -1)
        k = exchange(g, weights, c, o, use_native=td.accelerate is True)

        def add(x, y):
            n = len(x)
            padded = xp.zeros((2*n, c+o, o+v), dtype=np.result_type(x.dtype, np.float64))
            padded[:n, :, o:], padded[n:, :c] = td._split_vectors(x, ctx)
            charge = (padded[:n]+padded[n:]).reshape(n, -1) @ q.T
            j = (charge @ q).reshape(n, c+o, o+v)
            vk = k(padded)
            ya, yb = td._split_vectors(y, ctx)
            ya += vk[:n, :, o:] + j[:, :, o:]
            yb += vk[n:, :c] + j[:, :c]

    td.cache_info.update(info, k="projected")
    return add
