"""Single-ended Minimum Energy Conical Intersection (MECI) optimizer.

Implements a two-stage hybrid single-ended MECI strategy for XTDDFT:
  1. Far-seam approach (``Delta_E > switch_gap``): Levine-Coe-Martinez (2008)
     smoothed penalty objective with a covalent model-Hessian damped BFGS to
     enter the low-energy seam basin without overshooting into repulsive walls.
  2. Near-seam refinement (``Delta_E <= switch_gap``): Sicilia-Blancafort-
     Bearpark-Robb (2008) / Bearpark-Robb-Schlegel (1994) composed-step
     gradient projection solving the joint linearized branching-plane system
     (``g_diff . s = -gap``, ``h_int . s = 0``) alongside a seam-space
     Lagrangian damped-BFGS step. Falls back to Maeda-Ohno-Morokuma (2010)
     updated branching plane (BPU) when analytic NACs are unavailable for a
     route (e.g. SA != 0 or remove=True XSF-down) or when the gap drops below
     ``nac_gap_tol``.
"""

import copy
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from pyscf import gto, lib, scf
from pyscf.lib import logger

from ..base import _check_solution, _is_gpu_mf, _is_pbc_mf
from ..grad import _reference_family
from ..sf_tda_up import SF_TDA_up
from ..xsf_tda_down import XSF_TDA_down
from ..xtda import XTDA
from ...utils.backend import _asnumpy
from ...utils.unit import bohr, ha2eV


_COV_RADII_BOHR = {
    "H": 0.60, "He": 0.53,
    "Li": 2.42, "Be": 1.81, "B": 1.59, "C": 1.44, "N": 1.34, "O": 1.25, "F": 1.08,
    "Na": 3.14, "Mg": 2.66, "Al": 2.29, "Si": 2.10, "P": 2.02, "S": 1.98, "Cl": 1.93,
    "Br": 2.27, "I": 2.63,
}


def _analytic_nac_driver(td):
    """Return the matching AnalyticNAC class or None if unavailable for this route."""
    mf = td.mf
    is_uks = isinstance(mf, scf.uhf.UHF)
    if isinstance(td, XTDA):
        from .nac_uks_sc import AnalyticNAC as UKSNAC
        from .nac_roks_sc import AnalyticNAC as ROKSNAC
        return UKSNAC if is_uks else ROKSNAC

    if is_uks:
        if (
            (getattr(mf, "with_df", None) is not None and getattr(mf, "only_dfj", False))
            or (hasattr(mf, "do_nlc") and mf.do_nlc())
            or (isinstance(td, XSF_TDA_down) and (td.SA != 0 or td.re))
        ):
            return None
        from .nac_uks_sf import AnalyticNAC
        return AnalyticNAC

    if isinstance(td, XSF_TDA_down):
        if td.SA > 0 and not td.re:
            return None
        from .nac_roks_xsf import AnalyticNAC
        return AnalyticNAC

    from .nac_roks_sfu import AnalyticNAC
    return AnalyticNAC


def _build_solver_copy(reference_td, mf, nstates):
    """Construct a fresh TDA solver on ``mf`` inheriting all reference options."""
    option_names = (
        "method", "davidson", "davidson_backend", "davidson_method",
        "davidson_verbose", "davidson_matvec_batch_size",
    )
    kernel_options = {"nstates": nstates}
    if isinstance(reference_td, XTDA):
        solver = XTDA
        option_names += (
            "so2st", "dense_batch_size", "jk_batch_size", "jk_block_split", "use_delta_a",
        )
    elif isinstance(reference_td, SF_TDA_up):
        solver = SF_TDA_up
        option_names += ("collinear_samples", "mcol_grad_shift")
    else:
        solver = XSF_TDA_down
        option_names += (
            "SA", "collinear_samples", "delta_a_jk_batch_size",
            "delta_a_diag_j_batch_size", "delta_a_diag_method",
            "delta_a_diag_df_aux_batch_size", "delta_a_diag_df_backend",
            "mcol_grad_shift", "fock_grad_shift",
        )
        kernel_options.update(
            remove=reference_td.re,
            foo=reference_td.foo,
            fglobal=reference_td.fglobal,
        )
    new_td = solver(
        mf,
        df_cache=reference_td.df_cache_config,
        **{name: getattr(reference_td, name) for name in option_names},
    )
    return new_td, kernel_options


def _state_energy(td, state):
    if state == 0:
        return float(td.mf.e_tot)
    return float(td.mf.e_tot) + float(_asnumpy(td.e)[state - 1])


def _state_gradient(td, state):
    if state == 0:
        grad_obj = td.mf.nuc_grad_method()
        if getattr(td.mf, "with_df", None) is not None:
            grad_obj.auxbasis_response = True
        return np.asarray(_asnumpy(grad_obj.kernel()), dtype=float)
    return np.asarray(_asnumpy(td.nuc_grad_method(state=state).kernel()), dtype=float)


@contextmanager
def _gradient_pair_scope(td, states, *, xc_stats=None, reuse_xc=True):
    # 同一构型的两个激发态共享参考密度。只有自旋守恒和正采样 MCOL
    # 这两条分子 CPU 路径在此处提供可复用的参考 XC 导数。
    spin_conserving = isinstance(td, XTDA) and td.method == 0
    mcol = (isinstance(td, (SF_TDA_up, XSF_TDA_down))
            and td.method == 1 and td.collinear_samples > 0)
    if (not reuse_xc or not (spin_conserving or mcol)
            or min(states) <= 0 or _is_gpu_mf(td.mf) or _is_pbc_mf(td.mf)):
        yield tuple(_state_gradient(td, s) for s in states)
        return

    # 缓存会与轨道响应及 NAC 的临时数组同时驻留，预算最多取剩余内存的四分之一。
    free = max(0, td.mf.max_memory - lib.current_memory()[0])
    cache = dict(blocks={}, hits=0, misses=0, bytes=0, budget=free * 1e6 / 4)
    # 嵌套调用也必须恢复进入本构型前的绑定，避免异常或回退时串用格点。
    missing = object()
    previous = getattr(td, "_meci_xc_blocks", missing)
    td._meci_xc_blocks = cache
    try:
        gradients = tuple(_state_gradient(td, s) for s in states)
        # 受限参考的梯度和 NAC 采用相同的参考核布局。在 try 内 yield，
        # 使调用者计算 NAC 时仍能读到缓存。UKS 在 finally 清理后才交回梯度。
        if isinstance(td.mf, scf.rohf.ROHF):
            yield gradients
            return
    finally:
        if previous is missing:
            del td._meci_xc_blocks
        else:
            td._meci_xc_blocks = previous
        cache["blocks"].clear()
        if xc_stats is not None:
            xc_stats.update((k, cache[k]) for k in ("hits", "misses", "bytes"))
    yield gradients


def _state_gradient_pair(td, states, *, xc_stats=None, reuse_xc=True):
    # 单独请求梯度时保持原来的缓存范围和统计接口。
    with _gradient_pair_scope(td, states, xc_stats=xc_stats, reuse_xc=reuse_xc) as pair:
        return pair


def _state_ds2(td, state):
    if state == 0:
        return float(td.mf.spin_square()[0])
    if not hasattr(td, "deltaS2"):
        return np.nan
    if getattr(td, "dS2", None) is None:
        td.dS2 = _asnumpy(td.deltaS2())
    return float(td.dS2[state - 1])


def _cross_mo_overlaps(prev_mf, curr_mf):
    """Return cross-geometry MO overlap matrices (alpha, beta) or spatial."""
    s_ao = gto.intor_cross("int1e_ovlp", prev_mf.mol, curr_mf.mol)
    prev_c = _asnumpy(prev_mf.mo_coeff)
    curr_c = _asnumpy(curr_mf.mo_coeff)
    if prev_c.ndim == 3:
        return prev_c[0].T @ s_ao @ curr_c[0], prev_c[1].T @ s_ao @ curr_c[1]
    return prev_c.T @ s_ao @ curr_c


def _extract_state_blocks(td, root_idx):
    """Extract full-block hole-particle matrices and MO index slices."""
    ctx = td.ctx
    if isinstance(td, XTDA):
        if td.type_u:
            xa, xb = td._unrestricted_ground_amplitudes(root_idx)
            return (
                (xa, 0, _asnumpy(ctx.occidx_a), _asnumpy(ctx.viridx_a)),
                (xb, 1, _asnumpy(ctx.occidx_b), _asnumpy(ctx.viridx_b)),
            )
        cv0, co0, ov0, cv1 = [b[0] for b in td._state_blocks(root_idx)]
        nc, no, nv = td.nc, td.no, td.nv
        xa = np.zeros((nc + no, nv))
        xb = np.zeros((nc, no + nv))
        xa[:nc, :] = (cv0 - cv1) / np.sqrt(2.0)
        xa[nc:, :] = ov0
        xb[:, :no] = co0
        xb[:, no:] = (cv0 + cv1) / np.sqrt(2.0)
        return (
            (xa, None, np.arange(nc + no), np.arange(nc + no, nc + no + nv)),
            (xb, None, np.arange(nc), np.arange(nc, nc + no + nv)),
        )

    if isinstance(td, XSF_TDA_down):
        if td.type_u:
            amp = td._spinflip_amplitude_matrix_u(root_idx)
            return ((amp, (0, 1), _asnumpy(ctx.occidx_a), _asnumpy(ctx.viridx_b)),)
        # Reconstruct full (nc + no) x (no + nv) matrix so cross-block overlaps
        # (CV <-> OV, CO <-> OO) are captured across geometry steps.
        cv, co, ov, oo = td._state_analysis_blocks(root_idx)
        nc, no, nv = td.nc, td.no, td.nv
        full = np.zeros((nc + no, no + nv))
        full[:nc, no:] = cv
        full[:nc, :no] = co
        full[nc:, no:] = ov
        full[nc:, :no] = oo
        return ((full, None, np.arange(nc + no), np.arange(nc, nc + no + nv)),)

    amp = td._state_amplitude(root_idx)
    if np.asarray(_asnumpy(td.mf.mo_coeff)).ndim == 3:
        return ((amp, (1, 0), _asnumpy(ctx.occidx_b), _asnumpy(ctx.viridx_a)),)
    return ((amp, None, _asnumpy(ctx.occidx_b), _asnumpy(ctx.viridx_a)),)


def _excited_overlap_matrix(prev_td, curr_td):
    """Approximate <Psi_I(prev) | Psi_J(curr)> using MO-transformed amplitudes."""
    s_mo = _cross_mo_overlaps(prev_td.mf, curr_td.mf)
    n_prev = int(_asnumpy(prev_td.v).shape[1])
    n_curr = int(_asnumpy(curr_td.v).shape[1])
    overlap = np.zeros((n_prev, n_curr))

    prev_blocks = [_extract_state_blocks(prev_td, r) for r in range(n_prev)]
    curr_blocks = [_extract_state_blocks(curr_td, r) for r in range(n_curr)]

    for i in range(n_prev):
        for j in range(n_curr):
            val = 0.0
            for (ap, spin_p, hp, pp), (ac, spin_c, hc, pc) in zip(prev_blocks[i], curr_blocks[j]):
                if ap.size == 0 or ac.size == 0:
                    continue
                if spin_p is None:
                    s_h, s_p = s_mo[np.ix_(hp, hc)], s_mo[np.ix_(pp, pc)]
                elif isinstance(spin_p, tuple):
                    sh, sp = spin_p
                    s_h, s_p = s_mo[sh][np.ix_(hp, hc)], s_mo[sp][np.ix_(pp, pc)]
                else:
                    s_h, s_p = s_mo[spin_p][np.ix_(hp, hc)], s_mo[spin_p][np.ix_(pp, pc)]
                val += float(np.sum(ap * (s_h @ ac @ s_p.T)))
            overlap[i, j] = val
    return overlap


def _select_tracked_states(prev_td, prev_pair, curr_td):
    """Select the states in ``curr_td`` with maximal full-rank overlap with ``prev_pair``."""
    ov = _excited_overlap_matrix(prev_td, curr_td)
    i_prev, j_prev = prev_pair
    if i_prev == 0 or j_prev == 0:
        exc_prev = j_prev if i_prev == 0 else i_prev
        best_exc = int(np.argmax(np.abs(ov[exc_prev - 1]))) + 1
        return (0, best_exc) if i_prev == 0 else (best_exc, 0)

    n_curr = ov.shape[1]
    rows = [i_prev - 1, j_prev - 1]
    best_pair = None
    best_score = (-1.0, -1.0)
    for a in range(n_curr):
        for b in range(a + 1, n_curr):
            svals = np.linalg.svd(ov[np.ix_(rows, [a, b])], compute_uv=False)
            score = (float(svals[-1]), float(np.sum(svals ** 2)))
            if score > best_score:
                best_score = score
                best_pair = (a + 1, b + 1)
    return best_pair


def _tr_projector(coords_bohr):
    """Build internal-space projector ``P_int = I - Q_TR Q_TR^T`` and its rank."""
    natm = coords_bohr.shape[0]
    ndim = 3 * natm
    centered = coords_bohr - coords_bohr.mean(axis=0, keepdims=True)
    scaled = centered / max(float(np.linalg.norm(centered)), 1.0)

    modes = []
    for axis in range(3):
        t = np.zeros((natm, 3))
        t[:, axis] = 1.0 / np.sqrt(natm)
        modes.append(t.ravel())
    x, y, z = scaled[:, 0], scaled[:, 1], scaled[:, 2]
    modes.append(np.column_stack((np.zeros(natm), -z, y)).ravel())
    modes.append(np.column_stack((z, np.zeros(natm), -x)).ravel())
    modes.append(np.column_stack((-y, x, np.zeros(natm))).ravel())

    u, s, _ = np.linalg.svd(np.column_stack(modes), full_matrices=False)
    q_tr = u[:, s > 1e-6]
    P_int = np.eye(ndim) - q_tr @ q_tr.T
    return 0.5 * (P_int + P_int.T), ndim - q_tr.shape[1]


def _initial_model_hessian(mol, coords_bohr):
    """Smooth covalent stretch-weighted initial Hessian (Eh/bohr^2)."""
    natm = mol.natm
    coords = coords_bohr.reshape(natm, 3)
    radii = [_COV_RADII_BOHR.get(mol.atom_pure_symbol(a), 1.60) for a in range(natm)]
    H = 0.06 * np.eye(3 * natm)
    for a in range(natm):
        for b in range(a + 1, natm):
            vec = coords[a] - coords[b]
            dist = float(np.linalg.norm(vec))
            r0 = radii[a] + radii[b]
            ratio = dist / r0
            bond_weight = 1.0 / (1.0 + np.exp(8.0 * (ratio - 1.35)))
            k = (
                bond_weight * (0.45 * np.exp(-1.5 * (ratio - 1.0)))
                + (1.0 - bond_weight) * (0.05 * np.exp(-1.0 * max(ratio - 1.35, 0.0)))
            )
            u = vec / dist
            block = k * np.outer(u, u)
            sa, sb = slice(3 * a, 3 * a + 3), slice(3 * b, 3 * b + 3)
            H[sa, sa] += block
            H[sb, sb] += block
            H[sa, sb] -= block
            H[sb, sa] -= block
    return 0.5 * (H + H.T)


def _branching_plane_basis(g_diff_int, h_int, P_int, x_tol=1e-12, y_tol=1e-8):
    """Return orthonormal BP vectors (x_hat, y_hat), Q_BP, P_IS, and BP rank."""
    g_norm = float(np.linalg.norm(g_diff_int))
    basis = []
    x_hat = None
    y_hat = None
    if g_norm > x_tol:
        x_hat = g_diff_int / g_norm
        basis.append(x_hat)
        if h_int is not None and np.isfinite(h_int).all():
            h_perp = h_int - float(np.dot(x_hat, h_int)) * x_hat
            h_norm = float(np.linalg.norm(h_perp))
            if h_norm > y_tol:
                y_hat = h_perp / h_norm
                basis.append(y_hat)
    elif h_int is not None and np.isfinite(h_int).all():
        h_norm = float(np.linalg.norm(h_int))
        if h_norm > x_tol:
            y_hat = h_int / h_norm
            basis.append(y_hat)

    if basis:
        q_bp = np.column_stack(basis)
        P_IS = P_int - q_bp @ q_bp.T
    else:
        q_bp = np.zeros((P_int.shape[0], 0))
        P_IS = P_int.copy()
    return x_hat, y_hat, q_bp, 0.5 * (P_IS + P_IS.T), len(basis)


def _bpu_update(g_diff_int, prev_x, prev_y):
    """Maeda-Ohno-Morokuma (2010) Updated Branching Plane estimate for h_perp."""
    g_norm = float(np.linalg.norm(g_diff_int))
    if g_norm <= 1e-12 or prev_x is None:
        return None
    v = g_diff_int / g_norm
    if prev_y is None:
        cand = prev_x - float(np.dot(prev_x, v)) * v
    else:
        cand = float(np.dot(prev_x, v)) * prev_y - float(np.dot(prev_y, v)) * prev_x
        if float(np.linalg.norm(cand)) <= 1e-8:
            cand = prev_x - float(np.dot(prev_x, v)) * v
        if float(np.linalg.norm(cand)) <= 1e-8:
            cand = prev_y - float(np.dot(prev_y, v)) * v
    cand_norm = float(np.linalg.norm(cand))
    return None if cand_norm <= 1e-8 else cand / cand_norm


def _damped_bfgs_update(B, s, y):
    """Powell's damped BFGS update preserving positive definiteness."""
    if float(np.linalg.norm(s)) < 1e-10:
        return B
    Bs = B @ s
    sBs = float(np.dot(s, Bs))
    if sBs <= 1e-14:
        return B
    sy = float(np.dot(s, y))
    if sy < 0.2 * sBs:
        theta = 0.8 * sBs / (sBs - sy)
        y = theta * y + (1.0 - theta) * Bs
        sy = float(np.dot(s, y))
    if sy <= 1e-14:
        return B
    return B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / sy


def _subspace_newton_step(P_sub, B, grad):
    """Solve ``(V^T B V) p = -V^T grad`` in the active subspace of ``P_sub``."""
    eigvals, eigvecs = np.linalg.eigh(P_sub)
    V = eigvecs[:, eigvals > 0.5]
    if V.shape[1] == 0:
        return np.zeros_like(grad)
    g_r = V.T @ grad
    B_r = V.T @ B @ V
    evals, evecs = np.linalg.eigh(0.5 * (B_r + B_r.T))
    p_r = -(evecs @ ((evecs.T @ g_r) / np.maximum(evals, 1e-3)))
    return V @ p_r


def _cap_step(step, trust_radius):
    """Enforce both L2 trust radius and max per-atom Cartesian displacement (Bohr)."""
    norm = float(np.linalg.norm(step))
    if norm > trust_radius and norm > 0:
        step = step * (trust_radius / norm)
    max_atom = float(np.linalg.norm(step.reshape(-1, 3), axis=1).max())
    if max_atom > trust_radius and max_atom > 0:
        step = step * (trust_radius / max_atom)
    return step


def _lagrange_multipliers(g_diff_int, h_int, g_mean_int, use_h=True):
    """Least-squares Lagrange multipliers ``lambda`` for ``g_mean + J^T lambda ~ 0``."""
    rows = []
    if float(np.linalg.norm(g_diff_int)) > 1e-12:
        rows.append(g_diff_int)
    if use_h and h_int is not None and np.isfinite(h_int).all() and float(np.linalg.norm(h_int)) > 1e-8:
        rows.append(h_int)
    if not rows:
        return np.zeros(0)
    J = np.vstack(rows)
    lam, *_ = np.linalg.lstsq(J.T, -g_mean_int, rcond=1e-6)
    return lam


def _branching_plane_newton_step(delta_e, g_diff_int, h_int, bp_rank, use_joint_bp):
    """Solve the linearized branching-plane system for the minimum-norm gap step."""
    g_norm = float(np.linalg.norm(g_diff_int))
    if delta_e <= 0.0 or g_norm <= 1e-10:
        return np.zeros_like(g_diff_int)

    if use_joint_bp and bp_rank == 2 and h_int is not None and np.isfinite(h_int).all():
        J = np.vstack((g_diff_int, h_int))
        svals = np.linalg.svd(J, compute_uv=False)
        if svals[1] > 1e-4 * svals[0]:
            coeffs = np.linalg.solve(J @ J.T, np.array([-delta_e, 0.0]))
            return J.T @ coeffs
    return -(delta_e / (g_norm ** 2)) * g_diff_int


def _composed_gp_step(
    delta_e, g_diff_int, h_int, g_mean_int, bp_rank, use_joint_bp, P_IS, B, trust_radius,
):
    """Sicilia et al. (2008) / Bearpark-Robb (1994) composed step in Bohr."""
    step_is = _subspace_newton_step(P_IS, B, g_mean_int)
    raw_bp = _branching_plane_newton_step(delta_e, g_diff_int, h_int, bp_rank, use_joint_bp)
    bp_norm_raw = float(np.linalg.norm(raw_bp))
    if bp_norm_raw > 0.0:
        bp_cap = trust_radius if float(np.linalg.norm(step_is)) < 1e-8 else 0.75 * trust_radius
        step_bp = raw_bp * min(1.0, bp_cap / bp_norm_raw)
    else:
        step_bp = np.zeros_like(g_mean_int)

    is_budget = np.sqrt(max(0.0, trust_radius ** 2 - float(np.linalg.norm(step_bp)) ** 2))
    is_norm = float(np.linalg.norm(step_is))
    if is_norm > is_budget and is_norm > 0:
        step_is = step_is * (is_budget / is_norm)
    return _cap_step(step_bp + step_is, trust_radius)


def _step_norms(step_vec, natm):
    if step_vec is None:
        return np.inf, np.inf
    rms = float(np.sqrt(np.mean(step_vec ** 2)))
    max_disp = float(np.linalg.norm(step_vec.reshape(natm, 3), axis=1).max())
    return rms, max_disp


@dataclass
class MECIState:
    """Snapshot of energies, gradients, and branching-plane diagnostics at one MECI step."""

    step: int
    coords_bohr: np.ndarray
    states: tuple
    e_low: float
    e_high: float
    gap: float
    e_mean: float
    g_low: np.ndarray
    g_high: np.ndarray
    g_diff: np.ndarray
    g_mean: np.ndarray
    h_vec: np.ndarray | None
    g_seam_rms: float
    g_seam_max: float
    step_rms: float
    step_max: float
    ds2_low: float = np.nan
    ds2_high: float = np.nan
    phase: str = ""
    bp_source: str = ""
    bp_rank: int = 0
    int_rank: int = 0
    has_analytic_h: bool = False


def _project_geometry(solver, td, rec, P_int, prev_x, prev_y, *, force_gp):
    """在同一已接受构型上重建分支平面，保留原有能量、跟踪顺序与投影梯度。"""
    # 正常接受和原地切换 GP 共用投影逻辑，保证两条路径在小能隙或
    # 缺少解析 NAC 时采用相同的降秩和分支平面更新规则。
    s_low, s_high = rec.states
    gap, e_mean = rec.gap, rec.e_mean
    g_diff_int, g_mean_int = rec.g_diff, rec.g_mean
    near_seam = force_gp or (gap <= solver.switch_gap)
    rec.phase = "gp" if near_seam else "approach"
    h_vec = None
    has_analytic_h = False
    bp_source = "penalty"

    if near_seam:
        if s_low == 0 or s_high == 0:
            bp_source = "rank1-ref"
        else:
            # 分支平面使用能隙加权的 NAC (ΔE·d)。能隙过小时求 d 本身就要除以小量，
            # 此时跳过解析计算，优先用相邻步的方向更新分支平面。
            if solver._nac_cls is not None and gap >= solver.nac_gap_tol:
                try:
                    d_vec = solver._nac_cls(td, pairs=[(s_low, s_high)]).kernel()[s_low, s_high]
                    cand_h = P_int @ (gap * np.asarray(d_vec, dtype=float)).ravel()
                    if np.isfinite(cand_h).all():
                        # 去掉沿梯度差的分量后仍有独立方向，才能得到秩为 2 的分支平面。
                        g_norm = float(np.linalg.norm(g_diff_int))
                        h_perp = (
                            cand_h - float(np.dot(g_diff_int / g_norm, cand_h)) * (g_diff_int / g_norm)
                            if g_norm > 1e-12
                            else cand_h
                        )
                        if float(np.linalg.norm(h_perp)) > 1e-8:
                            h_vec = cand_h
                            has_analytic_h = True
                            bp_source = "analytic"
                except (ValueError, NotImplementedError):
                    h_vec = None
            if h_vec is None:
                h_bpu = _bpu_update(g_diff_int, prev_x, prev_y)
                if h_bpu is None and prev_y is not None and float(np.linalg.norm(g_diff_int)) > 1e-12:
                    x_tmp = g_diff_int / float(np.linalg.norm(g_diff_int))
                    cand = prev_y - float(np.dot(x_tmp, prev_y)) * x_tmp
                    if float(np.linalg.norm(cand)) > 1e-8:
                        h_bpu = cand / float(np.linalg.norm(cand))
                h_vec = h_bpu
                bp_source = "bpu" if h_vec is not None else "gdv-only"

    h_int = (P_int @ h_vec) if h_vec is not None else None
    x_hat, y_hat, _, P_IS, bp_rank = _branching_plane_basis(g_diff_int, h_int, P_int)

    # 原地切换也要重新计算收敛指标，approach 的惩罚梯度不能替代 GP 的接缝梯度。
    if near_seam:
        g_seam = P_IS @ g_mean_int
    else:
        _, g_pen = solver._approach_value_grad(e_mean, gap, g_mean_int, g_diff_int)
        g_seam = P_int @ g_pen

    rec.g_seam_rms = float(np.sqrt(np.mean(g_seam ** 2)))
    rec.g_seam_max = float(np.linalg.norm(g_seam.reshape(-1, 3), axis=1).max())

    rec.h_vec = h_int
    rec.bp_source = bp_source
    rec.bp_rank = bp_rank
    rec.has_analytic_h = has_analytic_h
    return td, rec, x_hat, y_hat, P_int, P_IS


class MECI(lib.StreamObject):
    """Single-ended Minimum Energy Conical Intersection (MECI) optimizer.

    Uses a two-stage strategy: Levine-Coe-Martinez penalty optimization when
    the energy gap exceeds ``switch_gap``, followed by composed-step gradient
    projection in the branching plane using native analytic NACs (with
    automatic BPU fallback when analytic NACs are unavailable).

    Parameters
    ----------
    td : XTDA or SF_TDA_up or XSF_TDA_down
        Completed molecular CPU response solver after calling ``td.kernel()``.
    states : tuple of int, default=(1, 2)
        Pair of distinct physical state labels ``(i, j)`` whose crossing seam
        is optimized. Spin-flip solvers require excited roots ``>= 1``.
    track_states : bool, default=True
        Track target roots across steps using wavefunction overlap.
    buffer_states : int, default=2
        Extra roots solved above ``max(states)`` to prevent root-flipping loss.
    max_steps : int, default=60
        Maximum number of optimization iterations.
    max_step : float, default=0.15
        Trust-radius step cap in Bohr.
    switch_gap : float, default=0.02
        Energy gap threshold in Hartree for switching from penalty approach
        to near-seam gradient projection.
    conv_gap : float, default=1e-4
        Convergence threshold on ``|E_high - E_low|`` in Hartree.
    conv_grms : float, default=3e-4
        Convergence threshold on seam-space RMS gradient (Hartree/Bohr).
    conv_gmax : float, default=4.5e-4
        Convergence threshold on seam-space maximum gradient (Hartree/Bohr).
    conv_drms : float, default=2.5e-3
        Convergence threshold on RMS step displacement (Bohr).
    conv_dmax : float, default=4.0e-3
        Convergence threshold on maximum atomic displacement (Bohr).
    reuse_scf_guess : bool, default=True
        Reuse the previous step's SCF density matrix for small steps.
    scf_guess_max_step : float, default=0.25
        Maximum step norm (Bohr) for reusing the prior SCF density guess.
    nac_gap_tol : float, default=1e-9
        Minimum gap (Hartree) below which near-seam updates switch to BPU.
    approach_alpha : float, default=0.02
        Smoothing parameter :math:`\\alpha` (Hartree) in the penalty objective.
    approach_sigma : float, default=3.5
        Penalty weight :math:`\\sigma` in the far-seam objective.
    trajectory_file : str or pathlib.Path, optional
        Optional XYZ file path to record optimization geometries.
    """

    def __init__(
        self,
        td,
        states=(1, 2),
        *,
        track_states=True,
        buffer_states=2,
        max_steps=60,
        max_step=0.15,
        switch_gap=0.02,
        conv_gap=1e-4,
        conv_grms=3e-4,
        conv_gmax=4.5e-4,
        conv_drms=2.5e-3,
        conv_dmax=4.0e-3,
        reuse_scf_guess=True,
        scf_guess_max_step=0.25,
        nac_gap_tol=1e-9,
        approach_alpha=0.02,
        approach_sigma=3.5,
        trajectory_file=None,
    ):
        mf = td.mf
        if _is_pbc_mf(mf) or _is_gpu_mf(mf):
            raise NotImplementedError("MECI currently supports molecular CPU references only")
        ref_family = _reference_family(mf)
        i, j = int(states[0]), int(states[1])
        if i == j or min(i, j) < 0:
            raise ValueError("states must contain two distinct non-negative labels")
        if isinstance(td, (SF_TDA_up, XSF_TDA_down)) and min(i, j) == 0:
            raise ValueError("Spin-flip MECI requires excited-state roots >= 1")
        if td.e is None or td.v is None:
            raise RuntimeError("Run td.kernel() before constructing MECI(td)")
        if getattr(mf, "with_df", None) is not None and getattr(mf, "only_dfj", False):
            raise NotImplementedError(
                "MECI requires RI-JK (only_dfj=False) for DF references, not RI-J"
            )
        if np.iscomplexobj(_asnumpy(mf.mo_coeff)) or np.iscomplexobj(_asnumpy(td.v)):
            raise NotImplementedError("MECI currently requires real orbitals and amplitudes")

        _check_solution(td, max(i, j))
        self.base = td
        self.mol = mf.mol
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.states = (i, j)
        self.track_states = bool(track_states)
        self.buffer_states = int(buffer_states)
        self.max_steps = int(max_steps)
        self.max_step = float(max_step)
        self.switch_gap = float(switch_gap)
        self.conv_gap = float(conv_gap)
        self.conv_grms = float(conv_grms)
        self.conv_gmax = float(conv_gmax)
        self.conv_drms = float(conv_drms)
        self.conv_dmax = float(conv_dmax)
        self.reuse_scf_guess = bool(reuse_scf_guess)
        self.scf_guess_max_step = float(scf_guess_max_step)
        self.nac_gap_tol = float(nac_gap_tol)
        self.approach_alpha = float(approach_alpha)
        self.approach_sigma = float(approach_sigma)
        self.trajectory_file = Path(trajectory_file) if trajectory_file is not None else None

        self._ref_family = ref_family
        self._nac_cls = _analytic_nac_driver(td)
        self.converged = False
        self.mol_opt = None
        self.td_opt = None
        self.history = []

    def _emit_route_diagnostics(self):
        if isinstance(self.base, XTDA) and self._ref_family == "uks":
            logger.warn(
                self,
                "UTDA (UKS XTDA) can exhibit spin contamination and symmetry-breaking "
                "artifacts near conical intersections.",
            )
        if isinstance(self.base, XTDA) and 0 in self.states:
            logger.warn(
                self,
                "Single-reference TDA reference/excited crossings (state 0 with %d) "
                "have a 1D branching space (h_0J -> 0 as gap -> 0) rather than a true 2D cone.",
                max(self.states),
            )
        if self._nac_cls is None:
            logger.info(
                self,
                "Analytic NAC unavailable for this %s route; near-seam refinement will use BPU.",
                type(self.base).__name__,
            )

    def _needed_nstates(self, pair):
        return max(max(pair) + max(0, self.buffer_states), getattr(self.base, "nstates", 0) or 0)

    def _solve_at_coords(self, coords_bohr, prev_dm, prev_pair, step_max):
        mol = self.mol.copy()
        mol.set_geom_(coords_bohr.reshape(-1, 3), unit="Bohr")
        mf = copy.deepcopy(self.base.mf).reset(mol)
        mf.chkfile = None
        mf.direct_scf = False
        mf.converged = False

        if (
            self.reuse_scf_guess
            and prev_dm is not None
            and np.isfinite(step_max)
            and step_max <= self.scf_guess_max_step
        ):
            mf.kernel(dm0=prev_dm)
        if not mf.converged:
            mf.kernel(dm0=mf.get_init_guess(mol))
        if not mf.converged:
            raise RuntimeError("SCF did not converge during MECI step")

        td, kernel_opts = _build_solver_copy(self.base, mf, self._needed_nstates(prev_pair))
        td.kernel(**kernel_opts)
        _check_solution(td, max(prev_pair))
        return td

    def _evaluate_geometry(
        self,
        step,
        coords_bohr,
        prev_td,
        prev_dm,
        prev_pair,
        prev_x,
        prev_y,
        last_step_vec=None,
        *,
        force_gp=False,
        accept_trial=None,
    ):
        natm = coords_bohr.size // 3
        step_rms, step_max = _step_norms(last_step_vec, natm)

        if step == 0:
            have = int(_asnumpy(self.base.v).shape[1])
            if not self.track_states or have >= self._needed_nstates(self.states):
                td = self.base
                pair = self.states
            else:
                td = self._solve_at_coords(coords_bohr, None, self.states, np.inf)
                pair = _select_tracked_states(self.base, self.states, td)
        else:
            td = self._solve_at_coords(coords_bohr, prev_dm, prev_pair, step_max)
            pair = _select_tracked_states(prev_td, prev_pair, td) if self.track_states else prev_pair

        e_a, e_b = _state_energy(td, pair[0]), _state_energy(td, pair[1])
        if e_a <= e_b:
            s_low, s_high, e_low, e_high = pair[0], pair[1], e_a, e_b
        else:
            s_low, s_high, e_low, e_high = pair[1], pair[0], e_b, e_a

        gap = e_high - e_low
        e_mean = 0.5 * (e_low + e_high)
        # 回溯只按能量判定是否接受，拒绝的试探点无需计算梯度或创建参考核缓存。
        if accept_trial is not None and not accept_trial(e_mean, gap):
            return None
        with _gradient_pair_scope(td, (s_low, s_high)) as pair:
            g_low, g_high = (g.ravel() for g in pair)
            g_diff = g_high - g_low
            g_mean = 0.5 * (g_low + g_high)

            P_int, int_rank = _tr_projector(coords_bohr.reshape(natm, 3))
            g_diff_int = P_int @ g_diff
            g_mean_int = P_int @ g_mean

            rec = MECIState(
                step=step,
                coords_bohr=coords_bohr.copy(),
                states=(s_low, s_high),
                e_low=e_low,
                e_high=e_high,
                gap=gap,
                e_mean=e_mean,
                g_low=g_low,
                g_high=g_high,
                g_diff=g_diff_int,
                g_mean=g_mean_int,
                h_vec=None,
                g_seam_rms=np.nan,
                g_seam_max=np.nan,
                step_rms=step_rms,
                step_max=step_max,
                ds2_low=_state_ds2(td, s_low),
                ds2_high=_state_ds2(td, s_high),
                int_rank=int_rank,
            )
            # 投影可能触发解析 NAC，须在退出双梯度的缓存作用域之前完成。
            return _project_geometry(self, td, rec, P_int, prev_x, prev_y, force_gp=force_gp)

    def _approach_value(self, e_mean, gap, sigma):
        return e_mean + sigma * (gap ** 2) / (gap + self.approach_alpha)

    def _approach_value_grad(self, e_mean, gap, g_mean_int, g_diff_int, sigma=None):
        alpha = self.approach_alpha
        sigma = self.approach_sigma if sigma is None else sigma
        denom = gap + alpha
        val = self._approach_value(e_mean, gap, sigma)
        factor = sigma * (gap ** 2 + 2.0 * alpha * gap) / (denom ** 2)
        return val, g_mean_int + factor * g_diff_int

    def _is_converged(self, rec):
        if rec.phase != "gp":
            return False
        gap_ok = rec.gap <= self.conv_gap
        grms_ok = rec.g_seam_rms <= self.conv_grms
        gmax_ok = rec.g_seam_max <= self.conv_gmax
        drms_ok = rec.step_rms <= self.conv_drms
        dmax_ok = rec.step_max <= self.conv_dmax
        ultra_tight = (
            rec.gap <= 0.2 * self.conv_gap
            and rec.g_seam_rms <= 0.25 * self.conv_grms
            and rec.g_seam_max <= 0.25 * self.conv_gmax
        )
        return (gap_ok and grms_ok and gmax_ok and drms_ok and dmax_ok) or ultra_tight

    def _write_xyz(self, coords_bohr, rec):
        if self.trajectory_file is None:
            return
        coords_ang = coords_bohr.reshape(-1, 3) * bohr
        mode = "w" if rec.step == 0 else "a"
        with self.trajectory_file.open(mode, encoding="utf-8") as fh:
            fh.write(f"{self.mol.natm}\n")
            fh.write(
                f"step={rec.step} phase={rec.phase}/{rec.bp_source} states={rec.states} "
                f"E_mean={rec.e_mean:.10f} dE={rec.gap:.8e} Ha ({rec.gap * ha2eV:.6f} eV)\n"
            )
            for ia, (x, y, z) in enumerate(coords_ang):
                fh.write(f"{self.mol.atom_pure_symbol(ia):<3s} {x:16.10f} {y:16.10f} {z:16.10f}\n")

    def _log_step(self, rec, trust_radius):
        gap_ok = rec.gap <= self.conv_gap
        grms_ok = rec.g_seam_rms <= self.conv_grms
        gmax_ok = rec.g_seam_max <= self.conv_gmax
        drms_ok = rec.step_rms <= self.conv_drms
        dmax_ok = rec.step_max <= self.conv_dmax
        drms_str = f"{rec.step_rms:14.6e}" if np.isfinite(rec.step_rms) else "           n/a"
        dmax_str = f"{rec.step_max:14.6e}" if np.isfinite(rec.step_max) else "           n/a"
        force_label = "Seam Force" if rec.phase == "gp" else "Approach Grad"
        spin_line = ""
        if np.isfinite(rec.ds2_low) or np.isfinite(rec.ds2_high):
            spin_line = (
                f"\n Spin diagnostics: d<S^2>_low={rec.ds2_low:8.4f}  "
                f"d<S^2>_high={rec.ds2_high:8.4f}"
            )

        logger.note(
            self,
            "\n================ MECI Step %3d [%s/%s] ================\n"
            " States: %s  |  E_low = %.10f Ha  |  E_high = %.10f Ha\n"
            " E_mean = %.10f Ha  |  Delta_E = %.6e Ha (%.6f eV)  |  Trust = %.4f Bohr%s\n"
            "         Item                 Value          Threshold     Converged?\n"
            " --------------------------------------------------------------------\n"
            " Energy Gap (Ha)         %14.6e  %14.6e     %s\n"
            " RMS %-18s  %14.6e  %14.6e     %s\n"
            " Max %-18s  %14.6e  %14.6e     %s\n"
            " RMS Displacement (Bohr) %s  %14.6e     %s\n"
            " Max Displacement (Bohr) %s  %14.6e     %s\n"
            "=====================================================================",
            rec.step,
            rec.phase,
            rec.bp_source,
            rec.states,
            rec.e_low,
            rec.e_high,
            rec.e_mean,
            rec.gap,
            rec.gap * ha2eV,
            trust_radius,
            spin_line,
            rec.gap,
            self.conv_gap,
            "YES" if gap_ok else "NO",
            force_label,
            rec.g_seam_rms,
            self.conv_grms,
            "YES" if grms_ok else "NO",
            force_label,
            rec.g_seam_max,
            self.conv_gmax,
            "YES" if gmax_ok else "NO",
            drms_str,
            self.conv_drms,
            "YES" if drms_ok else "NO",
            dmax_str,
            self.conv_dmax,
            "YES" if dmax_ok else "NO",
        )
        self.stdout.flush()

    def _accept_gp_trial(self, prev_rec, trial_energy, trial_gap):
        if trial_gap <= 0.85 * prev_rec.gap and trial_energy <= prev_rec.e_mean + 0.025:
            return True
        if prev_rec.g_seam_rms <= 2.0 * self.conv_grms and trial_gap > max(self.conv_gap, 0.85 * prev_rec.gap):
            return False
        if trial_energy < prev_rec.e_mean and trial_gap <= max(15.0 * self.conv_gap, 1.5 * prev_rec.gap):
            return True
        merit_prev = prev_rec.e_mean + 2.0 * prev_rec.gap
        merit_cand = trial_energy + 2.0 * trial_gap
        return merit_cand <= merit_prev + 1e-6

    def kernel(self):
        """Run single-ended MECI optimization and return the optimized ``mol``."""
        self.converged = False
        self.history = []
        _check_solution(self.base, max(self.states))
        self._emit_route_diagnostics()

        coords = np.asarray(self.mol.atom_coords(unit="Bohr"), dtype=float).ravel()
        B = _initial_model_hessian(self.mol, coords)
        trust_radius = self.max_step
        min_trust = min(1e-4, 0.05 * self.max_step)
        sigma = self.approach_sigma
        force_gp = False

        td, rec, x_hat, y_hat, P_int, P_IS = self._evaluate_geometry(
            0, coords, None, None, self.states, None, None, None, force_gp=force_gp,
        )
        self.history.append(rec)
        self._write_xyz(coords, rec)
        self._log_step(rec, trust_radius)

        if self._is_converged(rec):
            self.converged = True
            self.mol_opt = td.mf.mol.copy()
            self.td_opt = td
            return self.mol_opt

        prev_td, prev_rec = td, rec
        prev_x, prev_y = x_hat, y_hat
        prev_P_IS = P_IS
        prev_dm = _asnumpy(td.mf.make_rdm1())

        for step in range(1, self.max_steps + 1):
            in_gp = prev_rec.phase == "gp"
            if in_gp:
                trial_step = _composed_gp_step(
                    prev_rec.gap,
                    prev_rec.g_diff,
                    prev_rec.h_vec,
                    prev_rec.g_mean,
                    prev_rec.bp_rank,
                    prev_rec.has_analytic_h,
                    prev_P_IS,
                    B,
                    trust_radius,
                )
            else:
                f_prev, g_prev = self._approach_value_grad(
                    prev_rec.e_mean, prev_rec.gap, prev_rec.g_mean, prev_rec.g_diff, sigma=sigma,
                )
                trial_step = _cap_step(_subspace_newton_step(P_int, B, g_prev), trust_radius)

            def accept_trial(e_mean, gap):
                if in_gp:
                    return self._accept_gp_trial(prev_rec, e_mean, gap)
                return self._approach_value(e_mean, gap, sigma) <= f_prev + 1e-7

            accepted = False
            step_trust = trust_radius
            accepted_bundle = None

            for bt in range(6):
                cand_coords = coords + trial_step
                try:
                    candidate = self._evaluate_geometry(
                        step,
                        cand_coords,
                        prev_td,
                        prev_dm,
                        prev_rec.states,
                        prev_x,
                        prev_y,
                        trial_step,
                        force_gp=force_gp,
                        accept_trial=accept_trial,
                    )
                except RuntimeError as err:
                    logger.debug(self, "MECI trial %d at step %d failed (%s); halving step", bt, step, err)
                    step_trust *= 0.5
                    trial_step = 0.5 * trial_step
                    continue

                if candidate is not None:
                    cand_td, cand_rec, cand_x, cand_y, cand_P_int, cand_P_IS = candidate
                    accepted = True
                    accepted_bundle = (
                        cand_coords,
                        trial_step,
                        cand_td,
                        cand_rec,
                        cand_x,
                        cand_y,
                        cand_P_int,
                        cand_P_IS,
                    )
                    trust_radius = (
                        min(self.max_step, 1.25 * trust_radius)
                        if bt == 0
                        else max(min_trust, step_trust)
                    )
                    break

                logger.debug(self, "MECI rejected trial %d at step %d before gradients/NAC", bt, step)
                step_trust *= 0.5
                trial_step = 0.5 * trial_step

            if not accepted:
                trust_radius *= 0.25
                if not in_gp and sigma < 28.0:
                    sigma *= 2.0
                    B = _initial_model_hessian(self.mol, coords)
                    trust_radius = self.max_step
                    logger.info(self, "Approach stalled; increasing penalty sigma to %.2f", sigma)
                    continue
                if not in_gp:
                    force_gp = True
                    logger.note(self, "Switching stalled approach phase to GP at step %d", step)
                    # 六次试探都被拒绝，当前坐标、态序和双梯度仍属于上一个接受点。
                    # 投影会写回收敛指标，需复制记录以保留历史。沿用无位移时的步长标记。
                    stalled = replace(prev_rec, step=step - 1, step_rms=np.inf, step_max=np.inf)
                    _, prev_rec, prev_x, prev_y, P_int, prev_P_IS = _project_geometry(
                        self, prev_td, stalled, P_int, prev_x, prev_y, force_gp=True,
                    )
                    B = _initial_model_hessian(self.mol, coords)
                    trust_radius = self.max_step
                    continue
                if trust_radius < min_trust:
                    logger.warn(self, "MECI optimization stalled at step %d (all trials rejected)", step)
                    break
                continue

            coords, used_step, td, rec, x_hat, y_hat, P_int, P_IS = accepted_bundle

            rank_changed = (rec.int_rank != prev_rec.int_rank) or (rec.bp_rank != prev_rec.bp_rank)
            if prev_rec.phase != rec.phase or rank_changed:
                if prev_rec.phase == "approach" and rec.phase == "gp":
                    logger.note(
                        self,
                        "Switching from far-seam approach to exact branching-plane GP at step %d (dE=%.3e Ha)",
                        step,
                        rec.gap,
                    )
                B = _initial_model_hessian(self.mol, coords)
                trust_radius = self.max_step
            elif rec.phase == "gp":
                s_is = P_IS @ used_step
                s_int_norm = float(np.linalg.norm(P_int @ used_step))
                if float(np.linalg.norm(s_is)) > 0.2 * s_int_norm:
                    lam = _lagrange_multipliers(
                        rec.g_diff, rec.h_vec, rec.g_mean, use_h=rec.has_analytic_h,
                    )
                    rows_curr = [rec.g_diff] + ([rec.h_vec] if (rec.has_analytic_h and rec.h_vec is not None) else [])
                    rows_prev = [prev_rec.g_diff] + ([prev_rec.h_vec] if (prev_rec.has_analytic_h and prev_rec.h_vec is not None) else [])
                    if lam.size and len(rows_curr) == len(rows_prev) == lam.size:
                        g_lag_curr = rec.g_mean + np.vstack(rows_curr).T @ lam
                        g_lag_prev = prev_rec.g_mean + np.vstack(rows_prev).T @ lam
                        y_is = P_IS @ (g_lag_curr - g_lag_prev)
                    else:
                        y_is = P_IS @ (rec.g_mean - prev_rec.g_mean)
                    B = _damped_bfgs_update(B, s_is, y_is)
            else:
                _, g_curr = self._approach_value_grad(
                    rec.e_mean, rec.gap, rec.g_mean, rec.g_diff, sigma=sigma,
                )
                _, g_old = self._approach_value_grad(
                    prev_rec.e_mean, prev_rec.gap, prev_rec.g_mean, prev_rec.g_diff, sigma=sigma,
                )
                B = _damped_bfgs_update(B, P_int @ used_step, P_int @ (g_curr - g_old))
                if rec.g_seam_rms <= 2.5 * self.conv_grms and rec.gap > self.switch_gap:
                    if sigma < 28.0:
                        sigma *= 2.0
                        B = _initial_model_hessian(self.mol, coords)
                    else:
                        force_gp = True
                        B = _initial_model_hessian(self.mol, coords)

            self.history.append(rec)
            self._write_xyz(coords, rec)
            self._log_step(rec, trust_radius)

            if self._is_converged(rec):
                self.converged = True
                break

            prev_td, prev_rec = td, rec
            prev_x, prev_y = x_hat, y_hat
            prev_P_IS = P_IS
            prev_dm = _asnumpy(td.mf.make_rdm1())

        self.mol_opt = td.mf.mol.copy()
        self.td_opt = td
        if self.converged:
            logger.note(self, "MECI converged in %d steps (dE = %.3e Ha)", rec.step, rec.gap)
        else:
            logger.warn(self, "MECI did not converge in %d steps (dE = %.3e Ha)", self.max_steps, rec.gap)
        self.stdout.flush()
        return self.mol_opt
