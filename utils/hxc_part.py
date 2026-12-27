"""Exchange-correlation kernels (ALDA0, COL, MCOL) and response contractions."""

import numpy as np
import functools
import itertools
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pyscf.dft import libxc, numint, xc_deriv
from pyscf import lib
from pyscf.dft import numint2c
from pyscf.grad import rks as rks_grad
from pyscf.dft.gen_grid import NBINS
from pyscf.dft.numint import _dot_ao_ao_sparse,_scale_ao_sparse,_tau_dot_sparse
from pyscf.pbc.dft import numint as pbc_numint
from pyscf.pbc.dft import numint2c as pbc_numint2c

from ..XTDDFT.grad._backend import gpu_sf_block_loop, retry_xc
from ..XTDDFT.base import (
    _response_batches,
    _get_gamma_kpt,
    _ensure_gamma_df,
    _as_cpu_mf,
    _gpu_ri_jk,
    _get_j,
    _get_jk,
    _get_k,
    _is_gpu_mf,
    _is_pbc_mf,
    _iter_ao_blocks,
    _iter_block_data,
    _make_reference_dm,
    mf_info,
    _system,
    _is_ks_mf,
    _response_max_memory,
)
from .backend import (
    _asarray, _asnumpy, backend, contract, get_array_module, require_cupy,
    set_backend, xp,
)

try:
    from loguru import logger
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

def _xc_ao_deriv(xctype, with_lapl=False):
    if xctype == "GGA":
        return 1
    if xctype == "MGGA":
        return 2 if with_lapl else 1
    return 0


def cpu_tda_gga_eval_mat(mol, matrix, ao, field, mask, shls_slice, ao_loc, *,
                         with_value=True, with_derivative=True):
    """Accumulate GGA AO values and one-sided electronic derivatives."""
    field[0] *= 0.5
    weighted_ao = numint._scale_ao(ao[:4], field[:4])
    if with_value:
        value = numint._dot_ao_ao(mol, ao[0], weighted_ao, mask, shls_slice, ao_loc)
        matrix[0] += value + value.T
    if with_derivative:
        rks_grad._d1_dot_(matrix[1:], mol, ao[1:4], weighted_ao, mask, ao_loc, True)
        weighted_derivative = rks_grad._make_dR_dao_w(ao, field[:4])
        rks_grad._d1_dot_(matrix[1:], mol, weighted_derivative, ao[0], mask, ao_loc, True)

def _alda0_rho_and_denom(array_api, rho_a, rho_b, xctype):
    if xctype == "LDA":
        return array_api.stack([rho_a, rho_b]), rho_a - rho_b
    rha = array_api.zeros_like(rho_a)
    rhb = array_api.zeros_like(rho_b)
    rha[0] = rho_a[0]
    rhb[0] = rho_b[0]
    return array_api.stack([rha, rhb]), rho_a[0] - rho_b[0]


_ALDA0_GL_NODES, _ALDA0_GL_WEIGHTS = (
    lambda x, w: (
        tuple(float(v) for v in (0.5 * (x + 1.0))),
        tuple(float(v) for v in (0.5 * w)),
    )
)(*np.polynomial.legendre.leggauss(4))


def _gpu_alda0_gga(fun, rho, with_kxc):
    """在零梯度处直接投影 LibXC 的自旋密度导数，保留原 GGA 泛函。"""
    def evaluate(density, deriv):
        inp = dict(rho=density, sigma=xp.zeros((len(density), 3), dtype=density.dtype))
        return fun.compute(inp, do_fxc=deriv >= 2, do_kxc=deriv == 3)

    n = rho[0] + rho[1]
    m = rho[0] - rho[1]
    # 整块求值后逐点选择，避免布尔索引的扫描和主机同步。小磁化点不参与除法。
    small = xp.abs(m) <= xp.maximum(1e-2 * xp.abs(n), 1e-15)
    denom = xp.where(small, 1., m)
    values = evaluate(xp.ascontiguousarray(rho.T), 2 if with_kxc else 1)
    va, vb = values["vrho"].T
    f = (va - vb) / denom

    # 固定 n 沿 t*m 做四点求积。LibXC 按 aa、ab、bb 存储二阶密度导数。
    t = xp.asarray(_ALDA0_GL_NODES)[:, None]
    w = xp.asarray(_ALDA0_GL_WEIGHTS)[:, None]
    tm = t * m
    spin = xp.stack((n + tm, n - tm), axis=-1).reshape(-1, 2) * .5
    quad = evaluate(spin, 3 if with_kxc else 2)
    aa, ab, bb = quad["v2rho2"].T
    g = .5 * (aa - ab - ab + bb).reshape(len(t), -1)
    kernel = xp.where(small, (w * g).sum(axis=0), f)
    if not with_kxc:
        return kernel, None, None

    aa, ab, bb = values["v2rho2"].T
    da = (aa - ab) / denom - f / denom
    db = (ab - bb) / denom + f / denom
    # 前两个指标沿 (1,-1) 投影，第三个指标按采样密度对原密度的链式法则求导。
    aaa, aab, abb, bbb = quad["v3rho3"].T
    ga = .5 * (aaa - aab - aab + abb).reshape(g.shape)
    gb = .5 * (aab - abb - abb + bbb).reshape(g.shape)
    qa = (w * (.5 * (1 + t) * ga + .5 * (1 - t) * gb)).sum(axis=0)
    qb = (w * (.5 * (1 - t) * ga + .5 * (1 + t) * gb)).sum(axis=0)
    return kernel, xp.where(small, qa, da), xp.where(small, qb, db)


def alda0_kernel_values(ni, xc_code, rho, xctype, *, omega=None, with_kxc=False,
                        array_api=np):
    """Evaluate the ALDA0 kernel and optional density derivatives.

    For small spin polarization ``m = rho_alpha - rho_beta``, direct evaluation
    of ``(vxc_alpha - vxc_beta) / m`` suffers cancellation and divides by zero
    at ``m = 0``. On that regime we evaluate the exact fundamental-theorem
    integral ``integral_0^1 du(n, t*m)/d(t*m) dt`` at fixed ``n = rho_alpha +
    rho_beta`` using 4-point Gauss-Legendre quadrature and differentiate the
    same quadrature formula for ``df_alpha`` and ``df_beta``.
    """
    # 分子 GPU 路径只传两行自旋密度。组合泛函仍由 NumInt 处理各分量及权重。
    if xctype == "GGA" and rho.ndim == 2:
        if rho.dtype == np.double and hasattr(ni, "_init_xcfuns"):
            funs = ni._init_xcfuns(xc_code, 1, omega)
            if len(funs) == 1 and funs[0][1] == 1 and funs[0][0].on_gpu:
                return _gpu_alda0_gga(funs[0][0], rho, with_kxc)
        full = array_api.zeros((2, 4, rho.shape[-1]), dtype=rho.dtype)
        full[:, 0] = rho
        rho = full

    rho_a = rho[0] if xctype == "LDA" else rho[0, 0]
    rho_b = rho[1] if xctype == "LDA" else rho[1, 0]
    total = rho_a + rho_b
    denom = rho_a - rho_b
    omega_kw = {"omega": omega} if omega is not None else {}

    small = array_api.abs(denom) <= array_api.maximum(1e-2 * array_api.abs(total), 1e-15)
    if not bool(array_api.any(small)):
        deriv = 2 if with_kxc else 1
        ev = ni.eval_xc_eff(xc_code, rho, deriv=deriv, xctype=xctype, spin=1, **omega_kw)
        return alda0_kernel_and_density_derivative(ev[1], ev[2] if with_kxc else None, denom)

    kernel = array_api.zeros_like(denom)
    df_alpha = array_api.zeros_like(denom) if with_kxc else None
    df_beta = array_api.zeros_like(denom) if with_kxc else None

    polarized = ~small
    if bool(array_api.any(polarized)):
        rho_pol = rho[:, polarized] if xctype == "LDA" else rho[:, :, polarized]
        deriv = 2 if with_kxc else 1
        ev_pol = ni.eval_xc_eff(
            xc_code, rho_pol, deriv=deriv, xctype=xctype, spin=1, **omega_kw,
        )
        k_pol, dfa_pol, dfb_pol = alda0_kernel_and_density_derivative(
            ev_pol[1], ev_pol[2] if with_kxc else None, denom[polarized],
        )
        kernel[polarized] = array_api.asarray(k_pol)
        if with_kxc:
            df_alpha[polarized] = array_api.asarray(dfa_pol)
            df_beta[polarized] = array_api.asarray(dfb_pol)

    n_small = total[small]
    m_small = denom[small]
    ns = int(n_small.shape[0])
    nq = len(_ALDA0_GL_NODES)
    ra_q = array_api.concatenate([0.5 * (n_small + t * m_small) for t in _ALDA0_GL_NODES])
    rb_q = array_api.concatenate([0.5 * (n_small - t * m_small) for t in _ALDA0_GL_NODES])
    if xctype == "LDA":
        rho_quad = array_api.stack((ra_q, rb_q))
    else:
        rho_quad = array_api.zeros((2, int(rho.shape[1]), nq * ns), dtype=rho.dtype)
        rho_quad[0, 0] = ra_q
        rho_quad[1, 0] = rb_q

    def eval_quad(deriv):
        return ni.eval_xc_eff(xc_code, rho_quad, deriv=deriv, xctype=xctype, spin=1, **omega_kw)

    ev_q = eval_quad(3 if with_kxc else 2)
    # CPU Libxc 按最高阶选取不同算式，低密度下舍入误差被放大。Fxc 与构造 A 时用同一条路径。
    fxc_q = eval_quad(2)[2] if with_kxc and isinstance(rho_quad, np.ndarray) else ev_q[2]
    fxc_q = array_api.asarray(fxc_q)
    g_q = 0.5 * (
        fxc_q[0, 0, 0, 0] - fxc_q[0, 0, 1, 0] - fxc_q[1, 0, 0, 0] + fxc_q[1, 0, 1, 0]
    ).reshape(nq, ns)
    weights = array_api.asarray(_ALDA0_GL_WEIGHTS, dtype=g_q.dtype)[:, None]
    kernel[small] = (weights * g_q).sum(axis=0)
    if with_kxc:
        kxc_q = array_api.asarray(ev_q[3])
        dga_q = 0.5 * (
            kxc_q[0, 0, 0, 0, 0, 0]
            - kxc_q[0, 0, 1, 0, 0, 0]
            - kxc_q[1, 0, 0, 0, 0, 0]
            + kxc_q[1, 0, 1, 0, 0, 0]
        ).reshape(nq, ns)
        dgb_q = 0.5 * (
            kxc_q[0, 0, 0, 0, 1, 0]
            - kxc_q[0, 0, 1, 0, 1, 0]
            - kxc_q[1, 0, 0, 0, 1, 0]
            + kxc_q[1, 0, 1, 0, 1, 0]
        ).reshape(nq, ns)
        nodes = array_api.asarray(_ALDA0_GL_NODES, dtype=g_q.dtype)[:, None]
        df_alpha[small] = (
            weights * (0.5 * (1.0 + nodes) * dga_q + 0.5 * (1.0 - nodes) * dgb_q)
        ).sum(axis=0)
        df_beta[small] = (
            weights * (0.5 * (1.0 - nodes) * dga_q + 0.5 * (1.0 + nodes) * dgb_q)
        ).sum(axis=0)
    return kernel, df_alpha, df_beta


def AldA0(ni, mf, rho, weight, xctype, omega=None):
    rho_arr = np.stack(rho) if not isinstance(rho, np.ndarray) else np.asarray(rho)
    kernel = alda0_kernel_values(
        ni, mf.xc, rho_arr, xctype, omega=omega, with_kxc=False, array_api=np,
    )[0]
    return kernel * weight


def alda0_kernel_and_density_derivative(vxc, fxc, denom):
    """Bare ALDA0 kernel and its ground-state density derivatives.

    ``vxc`` and ``fxc`` are the spin-polarized tensors returned by
    ``eval_xc_eff`` for the density-only projection used by ``AldA0``.
    ``denom`` is ``rho_alpha - rho_beta`` on the same grid. ``fxc`` may be
    ``None`` when only the kernel value is required.

    The excitation contribution is ``∫ n_t^2 f dr`` with
    ``f = (v_alpha - v_beta) / (rho_alpha - rho_beta)``. Differentiating
    that quotient with respect to the spin densities gives ``df_alpha`` and
    ``df_beta``.
    """
    kernel = (vxc[0, 0] - vxc[1, 0]) / denom
    if fxc is None:
        return kernel, None, None
    du_alpha = fxc[0, 0, 0, 0] - fxc[1, 0, 0, 0]
    du_beta = fxc[0, 0, 1, 0] - fxc[1, 0, 1, 0]
    df_alpha = du_alpha / denom - kernel / denom
    df_beta = du_beta / denom + kernel / denom
    return kernel, df_alpha, df_beta


def _alda0_potential_components(array_api, values, weight, xctype):
    """Density-only quadrature potential consumed by the gradient ``fmat_``."""
    if xctype == "LDA":
        ncomp = 1
    elif xctype == "MGGA":
        ncomp = 5
    else:
        ncomp = 4
    wv = array_api.zeros((ncomp, weight.shape[0]), dtype=values.dtype)
    wv[0] = values * weight
    return wv


def alda0_weighted_potentials(ni, xc_code, rho, rho1, weight, xctype,
                              with_kxc, array_api, *, density_only=False):
    """ALDA0 potentials for one XC grid block.

    Returns the weighted transition potential ``f n_t`` and, when requested,
    the pair of weighted ground-state potentials ``n_t^2 df/drho_sigma``.
    Gradient and kinetic-energy components stay zero: ALDA0 evaluates the
    functional on the density and contracts only that component.
    """
    rho_alda, _ = _alda0_rho_and_denom(array_api, rho[0], rho[1], xctype)
    kernel, df_alpha, df_beta = alda0_kernel_values(
        ni, xc_code, rho_alda, xctype, with_kxc=with_kxc, array_api=array_api,
    )
    kernel = array_api.asarray(kernel)
    transition = rho1 if density_only or xctype == "LDA" else rho1[0]
    ao_xctype = "LDA" if density_only else xctype
    wv = _alda0_potential_components(array_api, kernel * transition, weight, ao_xctype)
    if not with_kxc:
        return wv, None
    df_alpha = array_api.asarray(df_alpha)
    df_beta = array_api.asarray(df_beta)
    density = transition * transition
    wv_alpha = _alda0_potential_components(
        array_api, density * df_alpha, weight, ao_xctype,
    )
    wv_beta = _alda0_potential_components(
        array_api, density * df_beta, weight, ao_xctype,
    )
    return wv, array_api.stack((wv_alpha, wv_beta))


def normalize_grad_shift(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite non-negative float")
    shift = float(value)
    if not np.isfinite(shift) or shift < 0.0:
        raise ValueError(f"{name} must be a finite non-negative float")
    return shift


def normalize_mcol_grad_shift(mcol_grad_shift=0.0):
    """Validate and convert the MCOL gradient regularization shift ``mcol_grad_shift``.

    Parameters
    ----------
    mcol_grad_shift : float, default=0.0
        Finite non-negative shift :math:`\\eta` regularizing GGA/MGGA gradient
        invariants in the multicollinear spin-flip kernel.

    Returns
    -------
    float
        Validated non-negative float value.
    """
    return normalize_grad_shift(mcol_grad_shift, "mcol_grad_shift")


@functools.lru_cache(maxsize=16)
def _mcol_pure_indices(xctype, max_order):
    _, xlen = xc_deriv._XC_NVAR[xctype, 1]
    non_sigma = {0, 1} if xctype == "GGA" else {0, 1, 5, 6}
    idx = [0]
    offset = 1
    for order in range(1, max_order + 1):
        combos = list(itertools.combinations_with_replacement(range(xlen), order))
        for k, comb in enumerate(combos):
            if set(comb).issubset(non_sigma):
                idx.append(offset + k)
        offset += len(combos)
    return np.asarray(idx, dtype=int)


def _b88_delta(rho, eta, deriv):
    """Libxc derivatives of e(p, sqrt(g²+η²)) - e(p, η) + e(p, 0) - e(p, g)."""
    # B88 exchange is spin separable. Only the pure density derivatives
    # receive the two constant-gradient compensation terms.
    pure = _mcol_pure_indices("GGA", deriv)
    shifted = np.zeros_like(rho)
    shifted[:, 0] = rho[:, 0]
    zero = libxc.eval_xc1("B88,", shifted, 1, deriv)[pure]
    shifted[:, 1] = eta
    base = libxc.eval_xc1("B88,", shifted, 1, deriv)[pure]
    shifted[:, 1] = np.sqrt(np.sum(rho[:, 1:] ** 2, axis=1) + eta ** 2)
    delta = libxc.eval_xc1("B88,", shifted, 1, deriv)
    delta[pure] = (delta[pure] - base) + zero
    delta -= libxc.eval_xc1("B88,", rho, 1, deriv)
    # d(g²+η²)/d∇p = 2∇p. The original vector gives both Hessian projections.
    v = xc_deriv.transform_xc(rho, delta, "GGA", 1, 1)
    f = xc_deriv.transform_xc(rho, delta, "GGA", 1, 2) if deriv == 2 else None
    return v, f


def b88_excitation_fock(td, fock, t_ao=None):
    """Excitation Fock and optional one-sided ΔV derivatives and Δf[T] matrices.

    T is the unrelaxed hole/particle weight. The SCF Fock and its response
    to orbital relaxation must remain unshifted.
    """
    eta = getattr(td, "fock_grad_shift", 0.0)
    if not eta:
        return fock, None, None
    mf = td.mf
    mol, ni = mf.mol, mf._numint
    if td.xctype != "GGA" or ni.libxc is not libxc:
        raise ValueError("fock_grad_shift requires a Libxc GGA with B88 exchange")
    components = dict(libxc.parse_xc(mf.xc)[1])
    factor = components.get(libxc.XC_CODES["GGA_X_B88"], 0.0)
    if not factor:
        raise ValueError("fock_grad_shift requires explicit B88 exchange, e.g. BLYP")
    coeff, occ = td.mo_coeff, td.mo_occ
    with_deriv = t_ao is not None
    order = 2 if with_deriv else 1
    dv = np.zeros((2, 4 if with_deriv else 1, mol.nao, mol.nao))
    df = np.zeros_like(dv) if with_deriv else None
    shls_slice, ao_loc = (0, mol.nbas), mol.ao_loc_nr()
    for ao, mask, weight, _ in ni.block_loop(
            mol, mf.grids, mol.nao, order, _response_max_memory(mf, None)):
        rho = np.stack([ni.eval_rho2(mol, ao, c, n, mask, "GGA") for c, n in zip(coeff, occ)])
        v, f = _b88_delta(rho, eta, order)
        weight = weight * factor
        if with_deriv:
            t = np.stack([ni.eval_rho(mol, ao, dm, mask, "GGA", hermi=1) for dm in t_ao])
            ft = np.einsum("axbyg,byg->axg", f, t)
        for s in range(2):
            cpu_tda_gga_eval_mat(mol, dv[s], ao, v[s] * weight, mask, shls_slice, ao_loc,
                                 with_derivative=with_deriv)
            if with_deriv:
                cpu_tda_gga_eval_mat(mol, df[s], ao, ft[s] * weight, mask, shls_slice, ao_loc)
    exc_fock = fock + mf.mo_coeff.T @ dv[:, 0] @ mf.mo_coeff
    if not with_deriv:
        return exc_fock, None, None
    df[:, 1:] *= -1
    return exc_fock, -dv[:, 1:], df


def __mcfun_fn_eval_xc(ni, xc_code, xctype, rho, deriv, mcol_grad_shift=0.0):
    if mcol_grad_shift == 0.0 or xctype not in ("GGA", "MGGA"):
        evfk = ni.eval_xc_eff(xc_code, rho, deriv=deriv, xctype=xctype)
        for order in range(1, deriv + 1):
            if evfk[order] is not None:
                evfk[order] = xc_deriv.ud2ts(evfk[order])
        return evfk

    eta = normalize_mcol_grad_shift(mcol_grad_shift)
    d = eta * eta
    n, s = rho
    r = np.stack(((n + s) * 0.5, (n - s) * 0.5))
    if xctype == "MGGA" and r.shape[1] == 6:
        r = np.asarray(r[:, [0, 1, 2, 3, 5], :], order="C")
    u, v = r[:, 1:4]
    ua = (u * u).sum(axis=0)
    ub = (v * v).sum(axis=0)
    c = (u * v).sum(axis=0)
    cross = np.cross(u, v, axis=0)
    cross_sq = (cross * cross).sum(axis=0)
    x = np.zeros_like(r)
    x[:, 0] = r[:, 0]
    if xctype == "MGGA":
        x[:, 4] = r[:, 4]
    x[0, 1] = np.sqrt(ua + d)
    x[1, 1] = c / x[0, 1]
    x[1, 2] = np.sqrt(np.maximum(0.0, cross_sq + d * (ua + ub + d)) / (ua + d))
    omega = getattr(ni, "omega", None)
    out = ni.libxc.eval_xc1(xc_code, x, 1, deriv, omega)
    idx = _mcol_pure_indices(xctype, deriv)
    x[:, 1:4] = 0.0
    zero = ni.libxc.eval_xc1(xc_code, x, 1, deriv, omega)[idx]
    x[0, 1] = eta
    x[1, 2] = eta
    base = ni.libxc.eval_xc1(xc_code, x, 1, deriv, omega)[idx]
    out[idx] = (out[idx] - base) + zero
    evfk = [out[0]]
    for order in range(1, deriv + 1):
        evfk.append(xc_deriv.transform_xc(r, out, xctype, 1, order))
    if deriv < 3:
        evfk.extend([None] * (3 - deriv))
    for order in range(1, deriv + 1):
        if evfk[order] is not None:
            evfk[order] = xc_deriv.ud2ts(evfk[order])
    return evfk

def _blas_single_threaded():
    blas = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
    if sys.platform == "darwin":
        blas += ("VECLIB_MAXIMUM_THREADS",)
    return all(os.environ.get(v) == "1" for v in blas)


def _mcol_xc_workers():
    available = max(1, lib.num_threads())
    requested = os.environ.get("XTDDFT_MCOL_WORKERS")
    if requested is not None:
        if not requested.isdecimal() or int(requested) < 1:
            raise ValueError("XTDDFT_MCOL_WORKERS must be a positive integer")
        return min(available, int(requested))
    # Auto-enable only for launchers that explicitly keep BLAS single-threaded.
    return min(available, 8) if _blas_single_threaded() else 1


def mcfun_eval_xc_adapter_sf(ni, xc_code, *, parallel=False, mcol_grad_shift=0.0):
    shift = normalize_mcol_grad_shift(mcol_grad_shift)
    try:
        import mcfun
    except ImportError:
        raise ImportError(
            "This feature requires mcfun library.\n"
            "Try install mcfun with `pip install mcfun`"
        )

    xctype = ni._xc_type(xc_code)
    fn_eval_xc = functools.partial(
        __mcfun_fn_eval_xc, ni, xc_code, xctype, mcol_grad_shift=shift,
    )
    workers = _mcol_xc_workers() if parallel else 1
    worker_state = threading.local() if workers > 1 else None

    def evaluate_in_worker(rho, deriv):
        # Set the OpenMP limit on the worker, not on the caller's thread.
        if not getattr(worker_state, "configured", False):
            lib.num_threads(1)
            worker_state.configured = True
        return fn_eval_xc(rho, deriv)

    def eval_xc_eff(xc_code, rho, deriv=1, omega=None, xctype=None, verbose=None):
        del xc_code, omega, xctype, verbose
        nworkers = workers if deriv in (2, 3) and rho.shape[-1] >= 4096 else 1
        return mcfun.eval_xc_eff_sf(
            evaluate_in_worker if nworkers > 1 else fn_eval_xc, rho, deriv,
            collinear_samples=ni.collinear_samples,
            workers=nworkers,
        )
    return eval_xc_eff

def _xc_response_params(mf, ni, xc_code=None):
    xc_code = mf.xc if xc_code is None else xc_code
    xctype = ni._xc_type(xc_code)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc_code, _system(mf).spin)
    hybrid = bool(hyb or alpha) if xctype == "HF" else ni.libxc.is_hybrid_xc(xc_code)
    return xctype, hybrid, omega, alpha, hyb

def _use_short_range_k(omega, alpha, hyb):
    return abs(omega) > 1e-10 and abs(alpha) < 1e-12 and abs(hyb) > 1e-12


def _hybrid_k(mf, dm1, hyb, omega, alpha, hermi):
    if _use_short_range_k(omega, alpha, hyb):
        return _get_k(mf, dm1, hermi=hermi, omega=-omega) * hyb
    vk = _get_k(mf, dm1, hermi=hermi) * hyb
    if abs(omega) > 1e-10:
        vk += _get_k(mf, dm1, hermi=hermi, omega=omega) * (alpha - hyb)
    return vk


def _add_hybrid_k(mf, v1, dm1, hybrid, hyb, omega, alpha, hermi):
    if not hybrid:
        return v1
    return v1 - _hybrid_k(mf, dm1, hyb, omega, alpha, hermi)

def _add_spin_conserving_jk(mf, v1, dm1, hybrid, hyb, omega, alpha, hermi, with_j=True):
    # GPU4PySCF 的 RI 纯 J 只接收二维或三维密度，在下方先将两自旋求和。
    if (hybrid and with_j and hermi == 0 and not omega and _gpu_ri_jk(mf)
            and hasattr(dm1, "mo1") and dm1.ndim == 4 and dm1.dtype == np.double):
        from gpu4pyscf.lib.cupy_helper import tag_array

        # XTDA 的 Dσ = (Cσ_vir Xσᵀ) Cσ_occᵀ。两自旋占据数可不同，仅在因子末尾补零。
        rank = max(c.shape[1] for c in dm1.occ_coeff)
        left = xp.zeros((*dm1.shape[:3], rank))
        right = xp.zeros((2, dm1.shape[2], rank))
        for spin, (mo1, occ) in enumerate(zip(dm1.mo1, dm1.occ_coeff)):
            left[spin, :, :, :occ.shape[1]] = mo1
            right[spin, :, :occ.shape[1]] = occ
        dm = tag_array(dm1, factor_l=left, factor_r=right)
        vj, vk = mf.get_jk(dm=dm, hermi=0, with_k=True)
        # J 对两自旋求和，K 保留各自非对称的跃迁密度。
        v1 = v1 + vj.sum(axis=0)
        return v1 - hyb * vk

    dm1 = _asarray(dm1)
    if dm1.ndim == 4 and dm1.shape[0] == 2:
        nset = int(dm1.shape[1])
        if with_j:
            vj = _asarray(_get_j(mf, dm1[0] + dm1[1], hermi=hermi))
            if vj.ndim == 2:
                vj = vj.reshape(1, *vj.shape)
            coul = vj.reshape(nset, *dm1.shape[-2:])
        else:
            coul = 0

        if hybrid:
            flat_dm = dm1.reshape(2 * nset, *dm1.shape[-2:])
            vk = _asarray(_hybrid_k(mf, flat_dm, hyb, omega, alpha, hermi))
            if vk.ndim == 2:
                vk = vk.reshape(1, *vk.shape)
            vk = vk.reshape(2, nset, *dm1.shape[-2:])
        else:
            vk = 0
        return v1 + coul[None] - vk

    if not with_j:
        return _add_hybrid_k(mf, v1, dm1, hybrid, hyb, omega, alpha, hermi)

    if hybrid:
        if _use_short_range_k(omega, alpha, hyb):
            vj = _get_j(mf, dm1, hermi=hermi)
            vk = _hybrid_k(mf, dm1, hyb, omega, alpha, hermi)
        else:
            vj, vk = _get_jk(mf, dm1, hermi=hermi)
            vk = _asarray(vk) * hyb
            if abs(omega) > 1e-10:
                vk += _get_k(mf, dm1, hermi=hermi, omega=omega) * (alpha - hyb)
    else:
        vj = _get_j(mf, dm1, hermi=hermi)
        vk = 0

    vj = _asarray(vj)
    coul = vj if vj.ndim == 2 else vj[0] + vj[1]
    return v1 + coul - vk

def _make_gpu_response_vind(mf, xctype, hybrid, omega, alpha, hyb, hermi, apply_xc,
                            with_xc=True):
    cp = require_cupy()

    def vind(dm1):
        # cp.asarray 会移除 CuPy 子类的标签。给 RI-K 保留原密度及因子，XC 单独取数组。
        if not isinstance(dm1, cp.ndarray):
            dm1 = cp.asarray(dm1)
        v1 = cp.zeros_like(dm1) if xctype == "HF" or not with_xc else apply_xc(dm1)
        return _add_hybrid_k(mf, v1, dm1, hybrid, hyb, omega, alpha, hermi)

    return vind

def _make_rho_evaluator(ni, mf, dms, hermi, grids):
    if _is_pbc_mf(mf):
        return ni._gen_rho_evaluator(_system(mf), dms, hermi, False)[:2]
    return ni._gen_rho_evaluator(_system(mf), dms, hermi, False, grids)[:2]

def _cpu_xc_weighted_density(xctype, rho1sf, kernel_block, weight, method):
    if method == "alda0":
        if xctype == "LDA":
            return rho1sf * kernel_block
        rhosf = np.zeros_like(rho1sf)
        rhosf[0] += rho1sf[0]
        return rhosf * kernel_block
    if xctype == "LDA":  # 这个是为MCOL准备的
        return rho1sf * kernel_block[0, 0] * 2.0 * weight
    return contract("bg,abg->ag", rho1sf, kernel_block * 2.0) * weight

def _alda0_density_only(mf, xctype, dtype):
    # 构造参考核和施加响应要使用一致的密度布局。仅分子 CPU 的实双精度分支
    # 已与全导数公式逐项核对，周期及 GPU 路径仍按各自的 AO 排列和权重约定处理。
    return (xctype in ("GGA", "MGGA") and dtype == np.double
            and not _is_pbc_mf(mf) and not _is_gpu_mf(mf))


def cache_xc_kernel_sf(mf, mo_coeff, mo_occ, spin=1, max_memory=2000):
    """Build the grid-weighted ALDA0 kernel for spin-flip response."""
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    if mo_coeff is None or mo_occ is None:
        _, mo_occ, mo_coeff = mf_info(mf)

    if mo_coeff[0].ndim != 2:
        raise ValueError("mo_coeff spin blocks must be two-dimensional")
    if spin != 1:
        raise ValueError("spin must be 1 for the spin-flip XC kernel")

    dm0 = _make_reference_dm(mf, mo_occ)
    make_rho = ni._gen_rho_evaluator(_system(mf), dm0, hermi=0, with_lapl=False)[0]
    scalar = _alda0_density_only(mf, xctype, np.asarray(dm0).dtype)
    ao_deriv = 0 if scalar else _xc_ao_deriv(xctype)
    fxc_abs = []
    for ao, mask, weight, coords in _iter_block_data(mf, ni, ao_deriv, max_memory):
        if scalar:
            # ALDA0 将密度梯度和动能密度置零，算出 AO 导数再丢弃没有收益。
            # "LDA" 仅指定如何取 ρ，求核仍用原泛函，所以要保留 GGA 的 4 行或 MGGA 的 5 行。
            rho = np.zeros((2, _rks_fxc_ncomp(xctype), weight.size))
            rho[0, 0] = make_rho(0, ao, mask, "LDA")
            rho[1, 0] = make_rho(1, ao, mask, "LDA")
        else:
            rhoa = make_rho(0, ao, mask, xctype)
            rhob = make_rho(1, ao, mask, xctype)
            rho, _ = _alda0_rho_and_denom(np, rhoa, rhob, xctype)
        # 按网格顺序保留整块，避免逐点创建 Python 对象。响应端按格点偏移切片，
        # 因此即使两次遍历的块大小不同，权重仍与原格点一一对应。
        fxc_abs.append(AldA0(ni, mf, rho, weight, xctype))
    return np.concatenate(fxc_abs) if fxc_abs else np.empty(0)


def cache_xc_kernel_sf_mc(self, mf, mol, grids, xc_code, mo_coeff, mo_occ, deriv=2,
                           spin=1, max_memory=2000, *, parallel=False, mcol_grad_shift=0.0):
    '''Compute the fxc_sf, which can be used in SF-TDDFT/TDA
    '''
    mcol_grad_shift = normalize_mcol_grad_shift(mcol_grad_shift)
    MGGA_DENSITY_LAPL = False
    xctype = self._xc_type(xc_code)
    ao_deriv = _xc_ao_deriv(xctype, MGGA_DENSITY_LAPL)
    with_lapl = MGGA_DENSITY_LAPL

    if mo_coeff[0].ndim != 2:
        raise ValueError("mo_coeff spin blocks must be two-dimensional")
    if spin != 1:
        raise ValueError("spin must be 1 for the multicollinear XC kernel")

    nao = mo_coeff[0].shape[0]
    rhoa = []
    rhob = []

    ni_eval = pbc_numint.NumInt() if _is_pbc_mf(mf) else numint.NumInt()
    ni_block = self if _is_pbc_mf(mf) else ni_eval
    for ao, mask, weight, coords in _iter_block_data(mf, ni_block, ao_deriv, max_memory):
        rhoa.append(ni_eval.eval_rho2(mol, ao, mo_coeff[0], mo_occ[0], mask, xctype, with_lapl))
        rhob.append(ni_eval.eval_rho2(mol, ao, mo_coeff[1], mo_occ[1], mask, xctype, with_lapl))
    alpha, beta = np.hstack(rhoa), np.hstack(rhob)
    rho_tmz = np.stack((alpha + beta, alpha - beta))
    eval_xc = mcfun_eval_xc_adapter_sf(
        self, xc_code, parallel=parallel, mcol_grad_shift=mcol_grad_shift,
    )
    fxc_sf = eval_xc(xc_code, rho_tmz, deriv=2, xctype=xctype)
    return fxc_sf

def _rks_fxc_ncomp(xctype):
    """Density components for ALDA0 and GPU ``nr_rks_fxc``, without Laplacian."""
    # 此处 with_lapl=False，MGGA 的第五个分量是 τ，不能额外插入拉普拉斯分量。
    return {"LDA": 1, "HF": 1, "GGA": 4, "MGGA": 5}.get(xctype, 4)


def embed_alda0_rks_kernel(kernel, xctype, ngrids=None):
    """ALDA0 kernel as the ``(ncomp, ncomp, ngrids)`` tensor ``nr_rks_fxc`` multiplies.

    ``nr_rks_fxc`` does ``cupy.multiply(fxc[:,:,p0:p1], weights, out=fxc_w)``
    with ``fxc_w`` shaped ``(ncomp, ncomp, block)``. ``ncomp`` is 1, 4, or 5
    for LDA, GGA, and MGGA. Padding every functional to 4x4 makes that
    product disagree with ``fxc_w`` for LDA and MGGA. A packed grid axis
    shorter than ``grids.coords`` does the same once a slice runs past it.
    Only the density-density entry is stored: ALDA0 does not couple density
    gradients or tau. ``kernel`` is already the half-strength value consumed
    by the ``2 * fxc`` spin-flip convention.
    """
    array_api = get_array_module(kernel)
    values = array_api.ravel(array_api.asarray(kernel))
    ncomp = _rks_fxc_ncomp(xctype)
    if ngrids is None:
        ngrids = int(values.size)
    ngrids = int(ngrids)
    if int(values.size) != ngrids:
        full = array_api.zeros(ngrids, dtype=values.dtype)
        count = min(int(values.size), ngrids)
        if count:
            full[:count] = values[:count]
        values = full
    fxc = array_api.zeros((ncomp, ncomp, ngrids), dtype=values.dtype)
    fxc[0, 0] = values
    return fxc


@retry_xc
def _cache_xc_kernel_sf_gpu_mol(mf, mo_coeff, mo_occ, max_memory=2000):
    del max_memory
    cp = require_cupy()
    from gpu4pyscf.dft.numint import eval_rho2

    ni = mf._numint
    mol = mf.mol
    xctype = ni._xc_type(mf.xc)
    if xctype == "HF":
        return None
    if xctype not in ("LDA", "GGA", "MGGA"):
        raise NotImplementedError(f"GPU ALDA0 response is not implemented for {xctype}.")
    # 只用 LDA 的 AO 求值方式，横向核仍按原 GGA 泛函计算。
    rho_type = "LDA" if xctype == "GGA" else xctype
    ao_deriv = _xc_ao_deriv(rho_type)

    mo_coeff = cp.asarray(mo_coeff)
    mo_occ = cp.asarray(mo_occ)
    opt = getattr(ni, "gdftopt", None)
    if opt is None or mol not in [opt.mol, getattr(opt, "_sorted_mol", None)]:
        ni.build(mol, mf.grids.coords)
        opt = ni.gdftopt
    sorted_mol = opt._sorted_mol
    mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])

    rhoa = []
    rhob = []
    for ao, idx, _, _ in gpu_sf_block_loop(ni, sorted_mol, mf.grids, mol.nao_nr(), ao_deriv):
        rhoa.append(eval_rho2(sorted_mol, ao, mo_coeff[0, idx, :], mo_occ[0], None, rho_type, False))
        rhob.append(eval_rho2(sorted_mol, ao, mo_coeff[1, idx, :], mo_occ[1], None, rho_type, False))

    rho_a = cp.hstack(rhoa)
    rho_b = cp.hstack(rhob)
    rho, _ = _alda0_rho_and_denom(cp, rho_a, rho_b, rho_type)
    if xctype == "GGA":
        from ..XTDDFT.grad._backend import gpu_available_memory, mcol_block_size

        # 和显式导数共用格点预算，避免同时存放全网格的四套 LibXC 导数。
        size = mcol_block_size(gpu_available_memory(), mol.nao, len(_ALDA0_GL_NODES))

        def evaluate(i, j):
            return alda0_kernel_values(ni, mf.xc, rho[:, i:j], xctype, array_api=cp)[0]

        kernel = _response_batches(evaluate, rho.shape[-1], rho.itemsize, size)
    else:
        kernel = alda0_kernel_values(ni, mf.xc, rho, xctype, array_api=cp)[0]
    # Half of the response kernel. The nr_rks_fxc fallback multiplies by 2,
    # which is the same factor gpu4pyscf applies to its multicollinear kernel.
    fxc_ab = 0.5 * kernel
    ngrids = int(cp.asarray(mf.grids.weights).size) if mf.grids.weights is not None else None
    return embed_alda0_rks_kernel(fxc_ab, xctype, ngrids)

def _mcol_gga_projection(s, weights):
    """将 LibXC 的自旋导数变换和 MCOL 求积合并为每种对称导数的投影矩阵。"""
    def symmetric(matrix, order):
        # LibXC 只存对称导数的上三角，变换时要累加所有等价排列。
        if not order:
            return np.ones((1, 1)), np.zeros(1, dtype=int)
        axes = range(len(matrix))
        indices = list(itertools.combinations_with_replacement(axes, order))
        columns = np.array(indices).T
        transform = np.zeros((len(indices), len(indices)))
        for row in itertools.product(axes, repeat=order):
            values = np.prod(matrix[np.array(row)[:, None], columns], axis=0)
            transform[indices.index(tuple(sorted(row)))] += values
        return transform, columns.sum(axis=0)

    # 从 n,m 及其三个梯度内积变换到 α,β 及 σαα, σαβ, σββ。
    spin = np.array([[1, 1], [1, -1]]) * .5
    sigma = np.array([[1, 2, 1], [1, 0, -1], [1, -2, 1]]) * .25

    def projection(nrho, nsigma):
        a, i = symmetric(spin, nrho)
        b, j = symmetric(sigma, nsigma)
        p = np.kron(a, b)
        # m→s m。前两次横向求导对采样后的 m 进行，故只保留其余 m 的 s 因子。
        degree = (i[:, None] + j).ravel()
        w = weights[:, None] * .5 * s[:, None] ** np.maximum(degree - 2, 0)
        w[:, degree < 2] = 0
        return xp.asarray((p * w[:, None, :]).reshape(-1, len(degree)))

    return [projection(0, 1), projection(2, 0), projection(1, 1), projection(0, 2),
            projection(3, 0), projection(2, 1), projection(1, 2), projection(0, 3)]


def _gpu_mcol_gga(ni, xc, samples, *, with_kxc=True):
    # 与 GPU4PySCF 的主轴积分相同。各格点块共用 [0,1] 上的节点和权重。
    nodes, weights = np.polynomial.legendre.leggauss(samples)
    nodes = (nodes + 1) * .5
    s = xp.asarray(nodes)

    # 单个 GPU GGA 泛函可直接取得 LibXC 的压缩导数。混合表达式仍由 NumInt 组合。
    funs = ni._init_xcfuns(xc, 1, ni.omega)
    fun = funs[0][0] if len(funs) == 1 and funs[0][0].on_gpu else None
    if fun is not None:
        from gpu4pyscf.dft import xc_deriv
        from gpu4pyscf.lib.cupy_helper import batched_vec_dot, batched_vec_norm2

        mats = _mcol_gga_projection(nodes, weights)
        labels = ("vsigma", "v2rho2", "v2rhosigma", "v2sigma2",
                  "v3rho3", "v3rho2sigma", "v3rhosigma2", "v3sigma3")
        if not with_kxc:
            labels = labels[:4]
    elif not with_kxc:
        return None
    else:
        w = xp.asarray(weights * .5)

    def mm(tensor):
        # 只需前两个自旋指标的 m,m 投影，避免变换、存储其余三组分量。
        diff = tensor[0] - tensor[1]
        return (diff[:, 0] - diff[:, 1]) * .25

    def evaluate(rho):
        n, m = rho[..., None]
        ms = m * s
        spin = xp.stack((n + ms, n - ms)).reshape(2, 4, -1) * .5
        if fun is not None:
            a, b = spin[:, 1:].transpose(0, 2, 1)
            sigma = xp.stack((batched_vec_norm2(a), batched_vec_dot(a, b), batched_vec_norm2(b)), axis=1)
            raw = fun.compute(dict(rho=xp.ascontiguousarray(spin[:, 0].T), sigma=sigma),
                              do_fxc=True, do_kxc=with_kxc)
            # 先在 LibXC 压缩表示下沿采样轴求和，笛卡尔变换只对原格点做一次。
            values = [raw[key].reshape(rho.shape[-1], -1) @ mat for key, mat in zip(labels, mats)]
            # 投影后的两个分量是 n、m，取两个 m 指标得到横向核，第三个指标留给导数。
            f = xc_deriv.transform_fxc(rho, (None, values[0]), values[1:4], "GGA", spin=1)
            if not with_kxc:
                return f[1, :, 1]
            k = xc_deriv.transform_kxc(rho, values[1:4], values[4:], "GGA", spin=1)
            return f[1, :, 1], k[1, :, 1]

        _, _, f, k = ni.eval_xc_eff(xc, spin, deriv=3, xctype="GGA", spin=1)
        f = mm(f).reshape(4, 4, -1, samples).dot(w)
        k = mm(k).reshape(4, 4, 2, 4, -1, samples)
        # 对 m 求导须额外乘投影因子 s，对 n 求导则不需要。
        a, b = k[:, :, 0], k[:, :, 1]
        return f, xp.stack(((a + b).dot(w), (a - b).dot(w * s)), axis=2) * .5

    return evaluate


def _mcol_derivatives(ni, xc, samples, xctype, deriv, shift, *, gpu, parallel=True):
    """独立梯度、NAC 和联合积分共用同一横向核及自旋采样。"""
    if gpu:
        if shift and xctype in ("GGA", "MGGA"):
            raise NotImplementedError("mcol_grad_shift is not implemented for GPU molecular MCOL")
        if xctype == "GGA" and deriv == 3 and samples > 0:
            return _gpu_mcol_gga(ni, xc, samples)
        from gpu4pyscf.tdscf._uhf_resp_sf import mcfun_eval_xc_adapter_sf as gpu_mcfun
        evaluate = gpu_mcfun(ni, xc, samples)
    else:
        nimc = numint2c.NumInt2C()
        nimc.collinear = "mcol"
        nimc.collinear_samples = samples
        evaluate = mcfun_eval_xc_adapter_sf(nimc, xc, parallel=parallel, mcol_grad_shift=shift)
    return lambda rho: evaluate(xc, rho, deriv=deriv, xctype=xctype)[2:4]


@retry_xc
def _cache_xc_kernel_sf_mc_gpu_mol(mf, mo_coeff, mo_occ, collinear_samples, max_memory=2000,
                                   mcol_grad_shift=0.0):
    shift = normalize_mcol_grad_shift(mcol_grad_shift)
    ni = mf._numint
    xctype = ni._xc_type(mf.xc) if hasattr(mf, "xc") else "HF"
    if shift > 0.0 and xctype in ("GGA", "MGGA"):
        raise NotImplementedError("mcol_grad_shift is not implemented for GPU molecular MCOL")
    del max_memory
    cp = require_cupy()
    from gpu4pyscf.dft.numint import eval_rho2
    from gpu4pyscf.tdscf._uhf_resp_sf import mcfun_eval_xc_adapter_sf

    mol = mf.mol
    ao_deriv = _xc_ao_deriv(xctype)

    mo_coeff = cp.asarray(mo_coeff)
    mo_occ = cp.asarray(mo_occ)
    opt = getattr(ni, "gdftopt", None)
    if opt is None or mol not in [opt.mol, getattr(opt, "_sorted_mol", None)]:
        ni.build(mol, mf.grids.coords)
        opt = ni.gdftopt
    sorted_mol = opt._sorted_mol
    mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])

    rhoa = []
    rhob = []
    for ao, idx, _, _ in gpu_sf_block_loop(ni, sorted_mol, mf.grids, mol.nao_nr(), ao_deriv):
        rhoa.append(eval_rho2(sorted_mol, ao, mo_coeff[0, idx, :], mo_occ[0], None, xctype, False))
        rhob.append(eval_rho2(sorted_mol, ao, mo_coeff[1, idx, :], mo_occ[1], None, xctype, False))

    rho_ab = (cp.hstack(rhoa), cp.hstack(rhob))
    rho_z = cp.asarray([rho_ab[0] + rho_ab[1], rho_ab[0] - rho_ab[1]])
    if xctype == "GGA" and collinear_samples > 0 and rho_z.dtype == np.double:
        from ..XTDDFT.grad._backend import gpu_available_memory, mcol_block_size

        evaluate = _gpu_mcol_gga(ni, mf.xc, collinear_samples, with_kxc=False)
        if evaluate is not None:
            # 与联合导数共用压缩投影，只生成 Davidson 需要的二阶横向核。
            size = mcol_block_size(gpu_available_memory(), mol.nao, collinear_samples)
            return _response_batches(lambda i, j: evaluate(rho_z[..., i:j]),
                                     rho_z.shape[-1], 16 * rho_z.itemsize, size, axis=-1)
    eval_xc_eff = mcfun_eval_xc_adapter_sf(ni, mf.xc, collinear_samples)
    return eval_xc_eff(mf.xc, rho_z, deriv=2, xctype=xctype)[2]

def _cache_xc_kernel_sf_gpu_pbc(mf, mo_coeff, mo_occ, max_memory=2000):
    del max_memory
    cp = require_cupy()
    _ensure_gamma_df(mf)
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    if xctype == "HF":
        return None
    if xctype not in ("LDA", "GGA", "MGGA"):
        raise NotImplementedError(f"GPU Gamma PBC ALDA0 response is not implemented for {xctype}.")
    ao_deriv = _xc_ao_deriv(xctype)

    dm = cp.asarray([
        (mo_coeff[s] * mo_occ[s]) @ mo_coeff[s].conj().T
        for s in range(2)
    ])
    fxc_abs = []
    for block in _iter_ao_blocks(mf, ni, ao_deriv):
        rho_a = ni.eval_rho(mf.cell, block.ao_ks, dm[0][None], xctype=xctype, hermi=0)
        rho_b = ni.eval_rho(mf.cell, block.ao_ks, dm[1][None], xctype=xctype, hermi=0)
        rho, _ = _alda0_rho_and_denom(cp, rho_a, rho_b, xctype)
        kernel = alda0_kernel_values(
            ni, mf.xc, rho, xctype, with_kxc=False, array_api=cp,
        )[0]
        fxc_abs.append(kernel * block.weight)
    return cp.hstack(fxc_abs) if fxc_abs else cp.asarray([])

def _cache_xc_kernel_sf_mc_gpu_pbc(mf, mo_coeff, mo_occ, collinear_samples, max_memory=2000,
                                   mcol_grad_shift=0.0):
    shift = normalize_mcol_grad_shift(mcol_grad_shift)
    del max_memory
    cp = require_cupy()
    _ensure_gamma_df(mf)

    ni = mf._numint
    ni_mc = pbc_numint2c.NumInt2C()
    ni_mc.collinear = "mcol"
    ni_mc.collinear_samples = collinear_samples
    ni_mc.libxc.test_deriv_order(mf.xc, 2, raise_error=True)

    xctype = ni_mc._xc_type(mf.xc)
    ao_deriv = _xc_ao_deriv(xctype)

    mo_coeff = cp.asarray(mo_coeff)
    mo_occ = cp.asarray(mo_occ)
    dm = cp.asarray([
        (mo_coeff[s] * mo_occ[s]) @ mo_coeff[s].conj().T
        for s in range(2)
    ])

    rhoa = []
    rhob = []
    for block in _iter_ao_blocks(mf, ni, ao_deriv):
        rhoa.append(_asnumpy(ni.eval_rho(mf.cell, block.ao_ks, dm[0][None], xctype=xctype, hermi=0)))
        rhob.append(_asnumpy(ni.eval_rho(mf.cell, block.ao_ks, dm[1][None], xctype=xctype, hermi=0)))

    alpha, beta = np.hstack(rhoa), np.hstack(rhob)
    rho_z = np.stack((alpha + beta, alpha - beta))
    eval_xc = mcfun_eval_xc_adapter_sf(
        ni_mc, mf.xc, mcol_grad_shift=shift,
    )
    return eval_xc(mf.xc, rho_z, deriv=2, xctype=xctype)[2]

def _nr_uks_fxc_sf_tda_cpu_common(ni, mf, grids, xc_code, dms, hermi=0,
                                  kernel=None, method="alda0", max_memory=2000):
    if isinstance(dms, np.ndarray):
        dtype = dms.dtype
    else:
        dtype = np.result_type(*dms)
    if hermi != 1 and dtype != np.double:
        raise NotImplementedError('complex density matrix')

    xctype = ni._xc_type(xc_code)
    if method == "alda0" and _alda0_density_only(mf, xctype, dtype):
        # 此时核已由原泛函算好并含一次网格权重。只收缩标量跃迁密度，
        # AO 乘积本身已对称，无需 GGA 的半权重与转置相加，也没有 MGGA 的 τ 项。
        xctype = "LDA"

    nao = dms.shape[-1]
    make_rhosf, nset = _make_rho_evaluator(ni, mf, dms, hermi, grids)

    def block_loop(ao_deriv):
        p1 = 0
        for ao, mask, weight, coords in _iter_block_data(mf, ni, ao_deriv, max_memory):
            p0, p1 = p1, p1 + weight.size
            kernel_block = kernel[p0:p1] if method == "alda0" else kernel[..., p0:p1]
            for i in range(nset):
                rho1sf = make_rhosf(i, ao, mask, xctype)
                wv = _cpu_xc_weighted_density(xctype, rho1sf, kernel_block, weight, method)
                yield i, ao, mask, wv

    ao_loc = _system(mf).ao_loc_nr()
    cutoff = grids.cutoff * 1e2
    nbins = NBINS * 2 - int(NBINS * np.log(cutoff) / np.log(grids.cutoff))
    pair_mask = _system(mf).get_overlap_cond() < -np.log(ni.cutoff)
    vmat = np.zeros((nset,nao,nao))
    aow = None
    if xctype == 'LDA':
        ao_deriv = 0
        for i, ao, mask, wv in block_loop(ao_deriv):
            _dot_ao_ao_sparse(ao, ao, wv, nbins, mask, pair_mask, ao_loc,
                              hermi, vmat[i])
    elif xctype == 'GGA':
        ao_deriv = 1
        for i, ao, mask, wv in block_loop(ao_deriv):
            wv[0] *= .5
            aow = _scale_ao_sparse(ao, wv, mask, ao_loc, out=aow)
            _dot_ao_ao_sparse(ao[0], aow, None, nbins, mask, pair_mask, ao_loc,
                              hermi=0, out=vmat[i])

        # [(\nabla mu) nu + mu (\nabla nu)] * fxc_jb = ((\nabla mu) nu f_jb) + h.c.
        vmat = lib.hermi_sum(vmat.reshape(-1,nao,nao), axes=(0,2,1)).reshape(nset,nao,nao)

    elif xctype == 'MGGA':
        # assert not MGGA_DENSITY_LAPL
        ao_deriv = 1
        v1 = np.zeros_like(vmat)
        for i, ao, mask, wv in block_loop(ao_deriv):
            wv[0] *= .5
            wv[4] *= .5
            aow = _scale_ao_sparse(ao[:4], wv[:4], mask, ao_loc, out=aow)
            _dot_ao_ao_sparse(ao[0], aow, None, nbins, mask, pair_mask, ao_loc,
                              hermi=0, out=vmat[i])
            _tau_dot_sparse(ao, ao, wv[4], nbins, mask, pair_mask, ao_loc, out=v1[i])

        vmat = lib.hermi_sum(vmat.reshape(-1,nao,nao), axes=(0,2,1)).reshape(nset,nao,nao)
        vmat += v1

    if isinstance(dms, np.ndarray) and dms.ndim == 2:
        vmat = vmat[:,0]
    if vmat.dtype != dtype:
        vmat = np.asarray(vmat, dtype=dtype)
    return vmat

def nr_uks_fxc_sf_tda(ni, mf, grids, xc_code, dm0, dms, relativity=0, hermi=0,
                      vxc=None, extype=0, max_memory=2000, verbose=None):
    del dm0, relativity, extype, verbose
    return _nr_uks_fxc_sf_tda_cpu_common(
        ni, mf, grids, xc_code, dms, hermi=hermi,
        kernel=vxc, method="alda0", max_memory=max_memory,
    )

def nr_uks_fxc_sf_tda_mc(ni, mf, grids, xc_code, dm0, dms, relativity=0, hermi=0,
                         rho0=None, vxc=None, fxc=None, extype=0,
                         max_memory=2000, verbose=None):
    del dm0, relativity, rho0, vxc, extype, verbose
    return _nr_uks_fxc_sf_tda_cpu_common(
        ni, mf, grids, xc_code, dms, hermi=hermi,
        kernel=fxc, method="mcol", max_memory=max_memory,
    )

def _make_response_vxc(ni, mf, dm1, hermi, vxc, max_memory):
    return nr_uks_fxc_sf_tda(
        ni, mf, mf.grids, mf.xc, None, dm1, 0, hermi,
        vxc=vxc, max_memory=max_memory
    )

def _cache_xc_kernel_tda_gpu_pbc(mf, mo_coeff, mo_occ, max_memory=2000):
    del max_memory
    cp = require_cupy()
    _ensure_gamma_df(mf)
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    if xctype == "HF":
        return None
    if xctype not in ("LDA", "GGA", "MGGA"):
        raise NotImplementedError(f"GPU Gamma PBC TDA response is not implemented for {xctype}.")

    ao_deriv = _xc_ao_deriv(xctype)
    mo_coeff = cp.asarray(mo_coeff)
    mo_occ = cp.asarray(mo_occ)
    dm = cp.asarray([
        (mo_coeff[s] * mo_occ[s]) @ mo_coeff[s].conj().T
        for s in range(2)
    ])

    rhoa = []
    rhob = []
    for block in _iter_ao_blocks(mf, ni, ao_deriv):
        rhoa.append(ni.eval_rho(mf.cell, block.ao_ks, dm[0][None], xctype=xctype, hermi=1))
        rhob.append(ni.eval_rho(mf.cell, block.ao_ks, dm[1][None], xctype=xctype, hermi=1))

    rho = cp.stack([cp.hstack(rhoa), cp.hstack(rhob)], axis=0)
    return ni.eval_xc_eff(mf.xc, rho, deriv=2, xctype=xctype)[2]


def _gpu_pbc_tda_weighted_density(xctype, rho1a, rho1b, fxc_block, weight):
    if xctype == "LDA":
        rho1a = rho1a.reshape(1, -1)
        rho1b = rho1b.reshape(1, -1)
        wv = rho1a * fxc_block[0, 0] + rho1b * fxc_block[1, 0]
    else:
        wv = contract("xg,xbyg->byg", rho1a, fxc_block[0])
        wv += contract("xg,xbyg->byg", rho1b, fxc_block[1])
    return wv * weight


def _nr_uks_fxc_tda_gpu_pbc(ni, mf, dm1, hermi=0, fxc=None):
    cp = require_cupy()
    from gpu4pyscf.pbc.dft.numint import _scale_ao, _tau_dot

    _ensure_gamma_df(mf)
    xctype = ni._xc_type(mf.xc)
    if xctype not in ("LDA", "GGA", "MGGA"):
        raise NotImplementedError(f"GPU Gamma PBC TDA response is not implemented for {xctype}.")
    ao_deriv = _xc_ao_deriv(xctype)

    dm1 = cp.asarray(dm1)
    dma, dmb = dm1
    single = dma.ndim == 2
    if single:
        dma = dma.reshape(1, dma.shape[-2], dma.shape[-1])
        dmb = dmb.reshape(1, dmb.shape[-2], dmb.shape[-1])

    nset = int(dma.shape[0])
    nao = int(dma.shape[-1])
    dtype = dm1.dtype
    vmat = cp.zeros((2, nset, nao, nao), dtype=dtype)
    vtau = cp.zeros_like(vmat) if xctype == "MGGA" else None

    p0 = p1 = 0
    for block in _iter_ao_blocks(mf, ni, ao_deriv):
        weight = cp.asarray(block.weight)
        p0, p1 = p1, p1 + int(weight.size)
        fxc_block = cp.asarray(fxc[..., p0:p1])

        for i in range(nset):
            rho1a = ni.eval_rho(mf.cell, block.ao_ks, dma[i][None], xctype=xctype, hermi=hermi)
            rho1b = ni.eval_rho(mf.cell, block.ao_ks, dmb[i][None], xctype=xctype, hermi=hermi)
            wv = _gpu_pbc_tda_weighted_density(xctype, rho1a, rho1b, fxc_block, weight)

            if xctype == "LDA":
                aow = _scale_ao(block.ao, wv[0, 0])
                vmat[0, i] += block.ao.conj().T.dot(aow)
                aow = _scale_ao(block.ao, wv[1, 0])
                vmat[1, i] += block.ao.conj().T.dot(aow)
            elif xctype == "GGA":
                wv[:, 0] *= .5
                aow = _scale_ao(block.ao[:4], wv[0, :4])
                vmat[0, i] += block.ao[0].conj().T.dot(aow)
                aow = _scale_ao(block.ao[:4], wv[1, :4])
                vmat[1, i] += block.ao[0].conj().T.dot(aow)
            elif xctype == "MGGA":
                wv[:, [0, 4]] *= .5
                aow = _scale_ao(block.ao[:4], wv[0, :4])
                vmat[0, i] += block.ao[0].conj().T.dot(aow)
                vtau[0, i] += _tau_dot(block.ao, block.ao, wv[0, 4])
                aow = _scale_ao(block.ao[:4], wv[1, :4])
                vmat[1, i] += block.ao[0].conj().T.dot(aow)
                vtau[1, i] += _tau_dot(block.ao, block.ao, wv[1, 4])

    if xctype in ("GGA", "MGGA"):
        vmat = vmat + vmat.conj().swapaxes(-2, -1)
    if vtau is not None:
        vmat += vtau
    return vmat[:, 0] if single else vmat


def _gen_response_tda_gpu_pbc(mf, mo_coeff, mo_occ, hermi=0,
                              max_memory=None, with_j=True):
    cp = require_cupy()
    _ensure_gamma_df(mf)
    ni = mf._numint if _is_ks_mf(mf) else None
    max_memory = _response_max_memory(mf, max_memory)

    if _is_ks_mf(mf):
        xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, ni)
        fxc = None if xctype == "HF" else _cache_xc_kernel_tda_gpu_pbc(
            mf, mo_coeff, mo_occ, max_memory
        )

        def vind(dm1):
            dm1 = cp.asarray(dm1)
            v1 = cp.zeros_like(dm1) if xctype == "HF" else _nr_uks_fxc_tda_gpu_pbc(
                ni, mf, dm1, hermi=hermi, fxc=fxc
            )
            return _add_spin_conserving_jk(
                mf, v1, dm1, hybrid, hyb, omega, alpha, hermi,
                with_j=with_j,
            )
        return vind

    def vind(dm1):
        dm1 = cp.asarray(dm1)
        v1 = cp.zeros_like(dm1)
        return _add_spin_conserving_jk(
            mf, v1, dm1, True, 1.0, 0.0, 0.0, hermi,
            with_j=with_j,
        )
    return vind

def gen_response_sf(mf,hermi=0,max_memory=None,ctx=None,with_xc=True):
    if ctx is None:
        _, mo_occ, mo_coeff = mf_info(mf)
    else:
        mo_occ, mo_coeff = ctx.mo_occ, ctx.mo_coeff
    if _is_gpu_mf(mf):
        return _gen_response_sf_gpu(mf, mo_coeff, mo_occ, hermi=hermi,
                                    max_memory=max_memory, with_xc=with_xc)

    if _is_ks_mf(mf):
        ni = mf._numint
        ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
        xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, ni)
        max_memory = _response_max_memory(mf, max_memory)
        vxc = (
            cache_xc_kernel_sf(mf, mo_coeff, mo_occ, 1, max_memory)
            if with_xc and xctype != "HF" else None
        )

        def vind(dm1):
            v1 = (
                _make_response_vxc(ni, mf, dm1, hermi, vxc, max_memory)
                if with_xc and xctype != "HF" else np.zeros_like(dm1)
            )
            return _add_hybrid_k(mf, v1, dm1, hybrid, hyb, omega, alpha, hermi)
    else: # in HF case
        def vind(dm1):
            return -_get_k(mf, dm1, hermi=hermi)
    return vind

def gen_response_tda(mf, mo_coeff=None, mo_occ=None, hermi=0,
                     max_memory=None, with_j=True, ctx=None):
    """Spin-conserving UKS/ROKS TDA response for molecules and Gamma PBC."""
    if ctx is not None:
        mo_coeff, mo_occ = ctx.mo_coeff, ctx.mo_occ
    elif mo_coeff is None or mo_occ is None:
        _, mo_occ, mo_coeff = mf_info(mf)

    if _is_gpu_mf(mf) and _is_pbc_mf(mf):
        return _gen_response_tda_gpu_pbc(
            mf, mo_coeff, mo_occ, hermi=hermi,
            max_memory=max_memory, with_j=with_j,
        )

    if _is_ks_mf(mf):
        ni = mf._numint
        ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
        xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, ni)
        max_memory = _response_max_memory(mf, max_memory)

        if xctype == "HF":
            def vind(dm1):
                v1 = xp.zeros_like(_asarray(dm1))
                return _add_spin_conserving_jk(
                    mf, v1, dm1, hybrid, hyb, omega, alpha, hermi,
                    with_j=with_j,
                )
            return vind

        system = _system(mf)
        if _is_pbc_mf(mf):
            kpt = _get_gamma_kpt(mf)
            kpts = np.asarray([kpt])
            rho0, vxc, fxc = ni.cache_xc_kernel(
                system, mf.grids, mf.xc, mo_coeff, mo_occ, 1,
                kpt=kpt, max_memory=max_memory,
            )
        else:
            rho0, vxc, fxc = ni.cache_xc_kernel(
                system, mf.grids, mf.xc, mo_coeff, mo_occ, 1,
            )
        dm0 = None
        batch = (xctype == "GGA" and hermi == 0 and _is_gpu_mf(mf) and not _is_pbc_mf(mf)
                 and xp.cuda.runtime.getDeviceCount() == 1)

        def vind(dm1):
            dm = _asarray(dm1)
            if _is_pbc_mf(mf):
                v1 = ni.nr_uks_fxc(
                    system, mf.grids, mf.xc, dm0, dm, 0, hermi,
                    rho0, vxc, fxc, kpts=kpts,
                    max_memory=max_memory,
                )
            elif (batch and dm.ndim == 4 and dm.shape[0] == 2 and ni.gdftopt is not None
                  and fxc is not None and _gpu_gga_fits(dm, mf.grids)):
                # 纵向格点密度只取对称部分，J/K 仍用带原始轨道因子的 dm1。
                v1 = _gpu_gga_response(ni, mf.grids, (dm + dm.swapaxes(-1, -2)) * .5, fxc)
            else:
                v1 = ni.nr_uks_fxc(
                    system, mf.grids, mf.xc, dm0, dm, 0, hermi,
                    rho0, vxc, fxc, max_memory=max_memory,
                )
            return _add_spin_conserving_jk(
                mf, v1, dm1, hybrid, hyb, omega, alpha, hermi,
                with_j=with_j,
            )
        return vind

    if with_j:
        def vind(dm1):
            v1 = xp.zeros_like(_asarray(dm1))
            return _add_spin_conserving_jk(
                mf, v1, dm1, True, 1.0, 0.0, 0.0, hermi,
                with_j=True,
            )
        return vind

    def vind(dm1):
        dm1 = _asarray(dm1)
        return -_get_k(mf, dm1, hermi=hermi)
    return vind


def _gpu_gga_fits(dms, grids):
    from gpu4pyscf.dft import numint
    from ..XTDDFT.grad._backend import gpu_available_memory

    # 为重排的密度、势和整批 AO 格点临时量预留空间。
    size = getattr(numint, "MIN_BLK_SIZE", grids.size)
    work = 4 * dms.nbytes + 4 * dms.size // dms.shape[-1] * size * dms.itemsize
    return dms.dtype == np.double and hasattr(numint, "_scale_ao") and work < gpu_available_memory() // 2


@retry_xc
def _gpu_gga_response(ni, grids, dms, fxc):
    """批量收缩 ALDA0、MCOL 的横向响应或联合 Z 的两自旋纵向响应。"""
    from gpu4pyscf.dft.numint import _scale_ao
    from gpu4pyscf.lib.cupy_helper import add_sparse, contract, take_last2d

    opt = ni.gdftopt
    # ALDA0 只传 fxc[0,0,:]，MCOL 传完整横向核。联合 Z 的密度另有自旋轴。
    density_only = fxc.ndim == 1
    transverse = dms.ndim == 3
    nao = dms.shape[-1]
    dm = opt.sort_orbitals(dms.reshape(-1, nao, nao), axis=[1, 2])
    if transverse and not density_only:
        # AO 乘积只取对称部分，省去的 1/2 与横向核的因子 2 抵消。交换仍用原密度。
        dm = dm + dm.swapaxes(1, 2)
    dm = xp.ascontiguousarray(dm)
    v = xp.zeros_like(dm)
    start = 0
    for ao, mask, weight, _ in gpu_sf_block_loop(ni, opt._sorted_mol, grids, nao, 0 if density_only else 1):
        stop = start + len(weight)
        n = len(mask)
        if not n:
            start = stop
            continue
        # 同一格点块的各右端共用 AO，把批次并入行指标做一次矩阵乘法。
        sub = take_last2d(dm, mask)
        ao0 = ao if density_only else ao[0]
        prod = (sub.reshape(-1, n) @ ao0).reshape(len(dm), n, len(weight))
        if density_only:
            # ALDA0 只需 χ D χ。末尾补转置正好恢复横向核的因子 2。
            rho = contract("nig,ig->ng", prod, ao0)
            rho *= weight * fxc[start:stop]
            xp.multiply(rho[:, None, :], ao0, out=prod)
        else:
            rho = contract("nig,xig->nxg", prod, ao)
            rho[:, 1:] *= 2
            if transverse:
                field = contract("nyg,xyg->nxg", rho, fxc[..., start:stop])
            else:
                field = contract("snyg,sytxg->tnxg", rho.reshape(2, -1, 4, len(weight)),
                                 fxc[..., start:stop]).reshape(rho.shape)
            field *= weight
            # 势在格点循环结束后补转置，密度分量先减半。
            field[:, 0] *= .5
            # GPU4PySCF 的 GGA 专用核直接写回已用完的 D χ 缓冲区。
            for w, out in zip(field, prod):
                _scale_ao(ao, w, out=out)
        block = prod.reshape(-1, len(weight)) @ ao0.T
        add_sparse(v, block.reshape(len(dm), n, n), mask)
        start = stop
    v = opt.unsort_orbitals(v, axis=[1, 2])
    return (v + v.swapaxes(1, 2)).reshape(dms.shape)


def _gen_response_sf_mc_gpu_mol(mf, mo_coeff, mo_occ, hermi=0, collinear_samples=60, max_memory=None,
                               mcol_grad_shift=0.0):
    shift = normalize_mcol_grad_shift(mcol_grad_shift)
    ni = mf._numint
    xctype = ni._xc_type(mf.xc) if hasattr(mf, "xc") else "HF"
    if shift > 0.0 and xctype in ("GGA", "MGGA"):
        raise NotImplementedError("mcol_grad_shift is not implemented for GPU molecular MCOL")
    from gpu4pyscf.tdscf import _uhf_resp_sf

    max_memory = _response_max_memory(mf, max_memory)
    xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, ni)
    fxc = None if xctype == "HF" else _cache_xc_kernel_sf_mc_gpu_mol(
        mf, mo_coeff, mo_occ, collinear_samples, max_memory,
        mcol_grad_shift=shift,
    )

    # TODO(WHB): Unified version
    if hasattr(_uhf_resp_sf, "nr_uks_fxc_sf"):
        def apply_xc(dm1):
            return _uhf_resp_sf.nr_uks_fxc_sf(
                ni, mf.mol, mf.grids, mf.xc, None, dm1,
                0, hermi, None, None, fxc,
            )
    else:
        batch = xctype == "GGA" and hermi == 0 and xp.cuda.runtime.getDeviceCount() == 1

        def apply_xc(dm1):
            if (batch and dm1.ndim == 3 and ni.gdftopt is not None
                    and _gpu_gga_fits(dm1, mf.grids)):
                return _gpu_gga_response(ni, mf.grids, dm1, fxc)
            return ni.nr_rks_fxc(
                mf.mol, mf.grids, mf.xc, None, dm1,
                0, hermi, None, None, 2.0 * fxc,
            )

    return _make_gpu_response_vind(mf, xctype, hybrid, omega, alpha, hyb, hermi, apply_xc)


def _gpu_pbc_xc_weighted_density(xctype, rho1sf, kernel_block, weight, method):
    if method == "alda0":
        if xctype == "LDA":
            return rho1sf * kernel_block
        rhosf = rho1sf * 0
        rhosf[0] = rho1sf[0]
        return rhosf * kernel_block
    if xctype == "LDA":
        return rho1sf * kernel_block[0, 0] * (2.0 * weight)
    return contract("bg,abg->ag", rho1sf, kernel_block * 2.0) * weight


def _nr_uks_fxc_sf_tda_gpu_pbc_common(ni, mf, dm1, hermi=0, kernel=None, method="alda0"):
    cp = require_cupy()
    from gpu4pyscf.pbc.dft.numint import _scale_ao, _tau_dot

    _ensure_gamma_df(mf)
    xctype = ni._xc_type(mf.xc)
    if xctype not in ("LDA", "GGA", "MGGA"):
        raise NotImplementedError(f"GPU Gamma PBC {method} response is not implemented for {xctype}.")
    ao_deriv = _xc_ao_deriv(xctype)

    dm1 = cp.asarray(dm1)
    single = dm1.ndim == 2
    dms = dm1.reshape(1, dm1.shape[-2], dm1.shape[-1]) if single else dm1
    vmat = cp.zeros_like(dms)
    vtau = cp.zeros_like(dms) if xctype == "MGGA" else None
    p0 = p1 = 0
    for block in _iter_ao_blocks(mf, ni, ao_deriv):
        weight = cp.asarray(block.weight)
        p0, p1 = p1, p1 + int(weight.size)
        kernel_block = cp.asarray(
            kernel[p0:p1] if method == "alda0" else kernel[..., p0:p1]
        )
        for i in range(int(dms.shape[0])):
            rho1sf = ni.eval_rho(mf.cell, block.ao_ks, dms[i][None], xctype=xctype, hermi=hermi)
            wv = _gpu_pbc_xc_weighted_density(xctype, rho1sf, kernel_block, weight, method)
            if xctype == "LDA":
                aow = _scale_ao(block.ao, wv)
                vmat[i] += block.ao.conj().T.dot(aow)
            elif xctype == "GGA":
                wv[0] *= .5
                aow = _scale_ao(block.ao[:4], wv[:4])
                vmat[i] += block.ao[0].conj().T.dot(aow)
            elif xctype == "MGGA":
                wv[[0, 4]] *= .5
                aow = _scale_ao(block.ao[:4], wv[:4])
                vmat[i] += block.ao[0].conj().T.dot(aow)
                vtau[i] += _tau_dot(block.ao, block.ao, wv[4])

    if xctype in ("GGA", "MGGA"):
        vmat = vmat + vmat.conj().swapaxes(-2, -1)
    if vtau is not None:
        vmat += vtau
    return vmat[0] if single else vmat


def _nr_uks_fxc_sf_tda_mc_gpu_pbc(ni, mf, dm1, hermi=0, fxc=None):
    return _nr_uks_fxc_sf_tda_gpu_pbc_common(
        ni, mf, dm1, hermi=hermi, kernel=fxc, method="mcol"
    )


def _gen_response_sf_mc_gpu_pbc(mf, mo_coeff, mo_occ, hermi=0, collinear_samples=60, max_memory=None,
                               mcol_grad_shift=0.0):
    shift = normalize_mcol_grad_shift(mcol_grad_shift)
    _ensure_gamma_df(mf)

    ni = mf._numint
    max_memory = _response_max_memory(mf, max_memory)
    xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, ni)
    if xctype != "HF":
        fxc = _cache_xc_kernel_sf_mc_gpu_pbc(
            mf, mo_coeff, mo_occ, collinear_samples, max_memory,
            mcol_grad_shift=shift,
        )
    else:
        fxc = None

    def apply_xc(dm1):
        return _nr_uks_fxc_sf_tda_mc_gpu_pbc(ni, mf, dm1, hermi=hermi, fxc=fxc)

    return _make_gpu_response_vind(mf, xctype, hybrid, omega, alpha, hyb, hermi, apply_xc)


def _nr_uks_fxc_sf_tda_gpu_pbc(ni, mf, dm1, hermi=0, vxc=None):
    return _nr_uks_fxc_sf_tda_gpu_pbc_common(
        ni, mf, dm1, hermi=hermi, kernel=vxc, method="alda0"
    )


def _gen_response_sf_gpu(mf, mo_coeff, mo_occ, hermi=0, max_memory=None,
                         with_xc=True):
    ni = mf._numint if _is_ks_mf(mf) else None
    max_memory = _response_max_memory(mf, max_memory)

    if _is_ks_mf(mf):
        xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, ni)
        if with_xc and xctype != "HF":
            vxc = (
                _cache_xc_kernel_sf_gpu_pbc(mf, mo_coeff, mo_occ, max_memory)
                if _is_pbc_mf(mf)
                else _cache_xc_kernel_sf_gpu_mol(mf, mo_coeff, mo_occ, max_memory)
            )
        else:
            vxc = None

        if _is_pbc_mf(mf):
            def apply_xc(dm1):
                return _nr_uks_fxc_sf_tda_gpu_pbc(ni, mf, dm1, hermi=hermi, vxc=vxc)
        else:
            # TODO(WHB): Unified version
            from gpu4pyscf.tdscf import _uhf_resp_sf
            if hasattr(_uhf_resp_sf, "nr_uks_fxc_sf"):
                def apply_xc(dm1):
                    return _uhf_resp_sf.nr_uks_fxc_sf(ni, mf.mol, mf.grids, mf.xc, None, dm1, 0, hermi, None, None, vxc,)
            else:
                cp = require_cupy()
                batch = xctype == "GGA" and hermi == 0 and cp.cuda.runtime.getDeviceCount() == 1

                def apply_xc(dm1):
                    dm1 = cp.asarray(dm1)
                    if dm1.ndim == 2:
                        dm1 = dm1.reshape(1, *dm1.shape)
                    if (batch and dm1.ndim == 3 and ni.gdftopt is not None
                            and _gpu_gga_fits(dm1, mf.grids)):
                        # 仅横向响应省去 AO 梯度。保留原核的形状供低显存回退使用。
                        return _gpu_gga_response(ni, mf.grids, dm1, vxc[0, 0])
                    return ni.nr_rks_fxc(mf.mol, mf.grids, mf.xc, None, dm1, 0, hermi, None, None, 2.0 * vxc,)
                
        return _make_gpu_response_vind(
            mf, xctype, hybrid, omega, alpha, hyb, hermi, apply_xc,
            with_xc=with_xc,
        )
    else:
        cp = require_cupy()

        def vind(dm1):
            return -_get_k(mf, cp.asarray(dm1), hermi=hermi)

        return vind

# code from pyscf-forge to construct multicollinear functional
def gen_response_sf_mc(mf, mo_coeff=None, mo_occ=None, hermi=0,
                       collinear_samples=60, max_memory=None, ctx=None, *, parallel=False,
                       mcol_grad_shift=0.0):
    '''Generate a function to compute the product of Spin Flip UKS response function
    and UKS density matrices.
    '''
    if ctx is not None:
        mo_coeff, mo_occ = ctx.mo_coeff, ctx.mo_occ
    elif mo_coeff is None or mo_occ is None:
        _, mo_occ, mo_coeff = mf_info(mf)
    shift = normalize_mcol_grad_shift(mcol_grad_shift)
    if _is_gpu_mf(mf):
        if _is_pbc_mf(mf):
            return _gen_response_sf_mc_gpu_pbc(
                mf, mo_coeff, mo_occ, hermi=hermi,
                collinear_samples=collinear_samples, max_memory=max_memory,
                mcol_grad_shift=shift,
            )
        return _gen_response_sf_mc_gpu_mol(
            mf, mo_coeff, mo_occ, hermi=hermi,
            collinear_samples=collinear_samples, max_memory=max_memory,
            mcol_grad_shift=shift,
        )
    #assert isinstance(mf, (uhf.UHF))
    #if mo_coeff is None: mo_coeff = mf.mo_coeff
    #if mo_occ is None: mo_occ = mf.mo_occ
    ni = pbc_numint2c.NumInt2C() if _is_pbc_mf(mf) else numint2c.NumInt2C()
    ni.collinear = 'mcol'
    ni.collinear_samples = collinear_samples
    ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    if mf.nlc or ni.libxc.is_nlc(mf.xc):
        logger.warning(mf, 'NLC functional found in DFT object.  Its second '
                    'deriviative is not available. Its contribution is '
                    'not included in the response function.')
    xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, ni)

    # mf can be pbc.dft.UKS object with multigrid
    if (not hybrid and
        'MultiGridFFTDF' == getattr(mf, 'with_df', None).__class__.__name__):
        raise NotImplementedError("Spin Flip TDDFT doesn't support pbc calculations.")

    fxc = cache_xc_kernel_sf_mc(
        ni, mf, _system(mf), mf.grids, mf.xc, mo_coeff, mo_occ, spin=1, parallel=parallel,
        mcol_grad_shift=shift,
    )[2]
    #print('fxs')
    #print(fxc)
    dm0 = None

    max_memory = _response_max_memory(mf, max_memory)

    def vind(dm1):
        in2 = pbc_numint.NumInt() if _is_pbc_mf(mf) else numint.NumInt()
        v1 = nr_uks_fxc_sf_tda_mc(in2, mf, mf.grids, mf.xc, dm0, dm1, 0, hermi,
                               None, None, fxc, max_memory=max_memory)
        return _add_hybrid_k(mf, v1, dm1, hybrid, hyb, omega, alpha, hermi)
    return vind


# Dense XC contractions for molecular TDA response matrices

def can_tile(mf, *arrays):
    return (not _is_pbc_mf(mf) and not _is_gpu_mf(mf)
            and all(x.dtype == np.float64 for x in arrays))


def _pair_product(w, p, symmetric):
    """Contract real (grid,channel) rows into a dense orbital-pair matrix."""
    dim = p.shape[1]
    if not symmetric or dim <= 320:
        return w.T @ p
    out = np.empty((dim, dim))
    for j in range(0, dim, 320):
        end = min(j + 320, dim)
        np.matmul(w[:, j:end].T, p[:, :end], out=out[j:end, :end])
        out[:j, j:end] = out[j:end, :j].T
    return out


def _accumulate_pair_tiles(out, n, per_point, max_memory, tile):
    """Bound live partial matrices and reduce them in grid order on the caller."""
    if not out.size or not n:
        return
    # Reserve half the response budget for other live arrays. Each worker
    # needs one partial matrix, two pair arrays and MO values.
    budget = int(max_memory * 1e6 / 2 / 8)
    size = min(1680, n, max(1, (budget - out.size) // per_point))
    # XTDA、ALDA0 和 MCOL 共用格点线程池配置。四核示例，在启动 Python 前设置
    # OMP_NUM_THREADS=4 XTDDFT_MCOL_WORKERS=4
    # OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
    # macOS 还需 VECLIB_MAXIMUM_THREADS=1。若未明确限制 BLAS 为单线程，
    # 外层按顺序处理格点块，避免嵌套并行争用 CPU。这里不改进程的线程设置。
    workers = _mcol_xc_workers() if _blas_single_threaded() else 1
    workers = min(workers, math.ceil(n / size),
                  max(1, budget // (out.size + size * per_point)))

    if workers == 1:
        for i in range(0, n, size):
            out += tile(slice(i, i + size)).reshape(out.shape)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, n, workers * size):
            starts = range(i, min(n, i + workers * size), size)
            for part in pool.map(tile, (slice(j, j + size) for j in starts)):
                out += part.reshape(out.shape)
            del part  # Release the last partial matrix before submitting the next batch.


def _pairs(ao, occ, vir, ncomp):
    """Return contiguous (grid, component, pair) values and MO factors."""
    if ncomp == 1:
        o, v = ao @ occ, ao @ vir
        return (o[:, :, None] * v[:, None, :]).reshape(len(o), 1, -1), o, v

    o = np.ascontiguousarray(ao @ occ)
    v = np.ascontiguousarray(ao @ vir)
    m = o.shape[1]
    p = np.empty((m, ncomp, occ.shape[1], vir.shape[1]))
    for k in range(4):
        np.multiply(o[k, :, :, None], v[0, :, None, :], out=p[:, k])
        if k:
            p[:, k] += o[0, :, :, None] * v[k, :, None, :]
    if ncomp == 5:
        p[:, 4] = 0.5 * np.einsum('xri,xra->ria', o[1:4], v[1:4])
    return p.reshape(m, ncomp, -1), o, v


def _can_mirror(f, o, v, ngrids):
    # Bound each entry of P.T (F - F.T) P. Raw kernels can be asymmetric
    # in the density tail where orbital products are negligible.
    asymmetry = abs(f - f.swapaxes(0, 1))
    if not asymmetry.any():
        return True
    a = np.max(np.abs(o), axis=2)
    b = np.max(np.abs(v), axis=2)
    cap = a * b[0]
    cap[1:] += a[0] * b[1:]
    if len(f) == 5:
        cap = np.vstack((cap, 0.5 * (a[1:] * b[1:]).sum(axis=0)))
    bound = np.einsum('ijr,ir,jr->', asymmetry, cap, cap)
    return bound <= 1e-12 * f.shape[-1] / ngrids


def add_xc_block(out, ao, occ, vir, weighted, max_memory, *, ngrids=None, right=None):
    """Accumulate P_left.T F P_right for an already weighted XC kernel."""
    if weighted.ndim == 1:
        weighted = weighted[None, None, :]
    ncomp, _, n = weighted.shape
    no, nv, no_r, nv_r = out.shape
    left_dim, right_dim = no * nv, no_r * nv_r

    def tile(s):
        grid = ao[..., s, :]
        p, o, v = _pairs(grid, occ, vir, ncomp)
        f = weighted[..., s]
        # 标量核即使含负权重也满足轨道对交换对称性，无需分子点群对称性。
        mirror = right is None and (ncomp == 1 or _can_mirror(f, o, v, ngrids))
        q = p if right is None else _pairs(grid, *right, ncomp)[0]
        w = p * f[0, 0, :, None, None] if ncomp == 1 else f.transpose(2, 1, 0).copy() @ p
        return _pair_product(w.reshape(-1, left_dim), q.reshape(-1, right_dim), mirror)

    per_point = ncomp * (2 * left_dim + ncomp + no + nv)
    if right is not None:
        per_point += ncomp * (right_dim + no_r + nv_r)
    _accumulate_pair_tiles(out, n, per_point, max_memory, tile)


def add_mcol_blocks(out, mf, blocks, occ, vir, fxc, max_memory):
    start = 0
    for ao, _, weight, _ in blocks:
        end = start + len(weight)
        f = fxc[..., start:end] * weight
        f *= 2.0
        start = end
        if can_tile(mf, ao, occ, vir, f):
            add_xc_block(out, ao, occ, vir, f, max_memory, ngrids=fxc.shape[-1])
        elif ao.ndim == 2:
            o = contract('rp,pi->ri', ao, occ)
            v = contract('rp,pa->ra', ao, vir)
            p = contract('ri,ra->ria', o, v)
            w = contract('ria,r->ria', p, f[0, 0])
            out += contract('ria,rjb->iajb', p, w)
        else:
            o = contract('xrp,pi->xri', ao, occ)
            v = contract('xrp,pa->xra', ao, vir)
            p = contract('xri,ra->xria', o, v[0])
            p[1:4] += contract('ri,xra->xria', o[0], v[1:4])
            if f.shape[0] == 5:
                tau = 0.5 * contract('xri,xra->ria', o[1:4], v[1:4])
                p = np.vstack((p, tau[None]))
            w = contract('xyr,xria->yria', f, p)
            out += contract('yria,yrjb->iajb', w, p)
