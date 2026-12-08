"""Analytic unrestricted SF-TDA couplings for molecular CPU UKS/UHF references.

式号沿用 sftda_up_analytic_nac.pdf 与 xsftda_analytic_nac.pdf。
"""

from contextlib import contextmanager

import numpy as np
from pyscf import lib, scf

from ..base import _get_mo_fock, _is_gpu_mf, _is_ks_mf, _is_pbc_mf, mf_info
from ..sf_tda_up import SF_TDA_up
from ..xsf_tda_down import XSF_TDA_down
from ...utils.backend import _asnumpy
from ...utils.nac_tools import (
    _NACXCCache, _contract_eri_terms, _contract_mixed_sf_xc, _contract_one_electron,
    _contract_xc_derivative, _nac_exchange_params, _nac_reference_response, _nac_xc_kernel,
    _uks_multipliers, _sym, _transition_potential,
)
from .nac import _check_solution, _state_pairs


@contextmanager
def _forge_nac(td, energies, *, reuse_transition_k=False):
    """Adapt the solved TDA states to Forge and share XC data across pairs."""
    from pyscf.nac.gradient_nac_cache import GradientNACCacheManager
    from pyscf.nac.tduks_sf import NonAdiabaticCouplings
    from pyscf.sftda.uks_sf import TDA_SF

    spin_down = isinstance(td, XSF_TDA_down)
    if spin_down and (td.SA != 0 or td.re):
        raise NotImplementedError("Unrestricted SF-down NAC requires SA=0 and remove=False")

    mf = td.mf
    # Forge uses the UKS interface for XC and response, including pure HF.
    reference = mf if _is_ks_mf(mf) else mf.to_ks(xc="HF")
    if reference.do_nlc():
        raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {reference.xc}")
    if reference._numint._xc_type(reference.xc) == "HF" or td.method == 2:
        samples = -1
    elif td.method == 1 and td.collinear_samples:
        samples = td.collinear_samples
    else:
        raise NotImplementedError("Analytic SF-TDA NAC supports MCOL (method=1) and COL (method=2)")

    upstream = TDA_SF(reference, extype=int(spin_down), collinear_samples=samples)
    upstream.e = energies
    amplitude = td._spinflip_amplitude_matrix_u if spin_down else td._state_amplitude
    upstream.xy = [(amplitude(state), 0) for state in range(len(energies))]
    nac = NonAdiabaticCouplings(upstream)

    # Full-range K derivatives depend on an individual transition density.
    transition_k = {}
    available = max(0, (reference.max_memory - lib.current_memory()[0]) * 1e6)
    transition_k_budget = min(16 * 1024**2, available / 4) if reuse_transition_k else 0

    class ReferenceXCCache(GradientNACCacheManager):
        def cached_jk_call(self, target, method_name, dm, kwargs, compute_fn):
            if not transition_k_budget or target is not nac or method_name != "get_k" or kwargs:
                return compute_fn()
            dms = np.asarray(dm)
            if dms.ndim != 3 or dms.dtype != np.double or 4 * dms.nbytes > transition_k_budget:
                return compute_fn()

            keys = [density.tobytes() for density in dms]
            missing = {key: density for key, density in zip(keys, dms) if key not in transition_k}
            result = {}
            if missing:
                values = target.get_k(target.mol, np.stack(tuple(missing.values())))
                for key, value in zip(missing, values):
                    result[key] = value
                    if len(transition_k) < transition_k_budget // (len(key) + value.nbytes):
                        transition_k[key] = value.copy()
            return np.stack([transition_k[key] if key in transition_k else result[key] for key in keys])

    with ReferenceXCCache(nac):
        yield nac


def _has_forge():
    """Return whether the optional Forge SF-TDA NAC implementation is importable."""
    try:
        from pyscf.nac.gradient_nac_cache import GradientNACCacheManager  # noqa: F401
        from pyscf.nac.tduks_sf import NonAdiabaticCouplings  # noqa: F401
    except ImportError:
        return False
    return True


def _use_native(td):
    """Select the native response path for ALDA0, DF, and missing Forge."""
    return (
        td.method == 0
        or getattr(td.mf, "with_df", None) is not None
        or not _has_forge()
    )


def _spin_amplitudes(td, state, occidx, viridx, hole_spin, part_spin, nmo):
    """Embed one SF-TDA amplitude matrix into the hole-particle MO block."""
    spin_down = isinstance(td, XSF_TDA_down)
    amplitude = (
        td._spinflip_amplitude_matrix_u(state - 1)
        if spin_down else td._state_amplitude(state - 1)
    )
    matrix = np.zeros((nmo, nmo), dtype=np.result_type(amplitude))
    matrix[np.ix_(occidx[hole_spin], viridx[part_spin])] = amplitude
    return matrix


def _forge_couplings(td, pairs, energies):
    """Return Forge couplings for the requested active state pairs."""
    results = {}
    distinct = {(min(i, j), max(i, j)) for i, j in pairs if i > 0 and j > 0 and i != j}
    with _forge_nac(td, energies, reuse_transition_k=len(distinct) > 1) as nac:
        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            if i == 0 or i == j:
                results[i, j] = np.zeros((td.mf.mol.natm, 3))
                continue

            # Forge returns the energy-weighted coupling below this threshold.
            if abs(energies[j - 1] - energies[i - 1]) < 1e-10:
                raise ValueError(f"Analytic NAC requires a resolved energy gap for states {(i, j)}")
            nac.reset_phase()
            results[i, j] = nac.kernel(state_I=i, state_J=j, ediff=True, use_etfs=False)
    return results


def _native_couplings(driver, td, pairs, energies):
    """Assemble fixed-grid UKS/UHF SF-TDA NACs from analytic density responses."""
    mf, mol = td.mf, td.mol
    spin_down = isinstance(td, XSF_TDA_down)
    if spin_down and (td.SA != 0 or td.re):
        raise NotImplementedError("Unrestricted SF-down NAC requires SA=0 and remove=False")
    hole_spin, part_spin = (0, 1) if spin_down else (1, 0)

    results = {}
    has_active_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
    if not has_active_pair:
        return {
            (min(int(i), int(j)), max(int(i), int(j))): np.zeros((mol.natm, 3))
            for i, j in pairs
        }

    _, occ, coeff = mf_info(mf)
    coeff = np.asarray(coeff)
    if coeff.shape[1] != coeff.shape[2]:
        raise NotImplementedError(
            "Analytic NAC requires full-rank AO/MO spaces without linear-dependency truncation"
        )
    coeff_t = coeff.swapaxes(-1, -2)
    nmo = coeff.shape[2]
    occidx = tuple(np.flatnonzero(spin_occ > 0) for spin_occ in occ)
    viridx = tuple(np.flatnonzero(spin_occ == 0) for spin_occ in occ)
    # α、β 轨道独立变分，两个自旋都保留 VO 响应块。
    blocks = (np.ix_(viridx[0], occidx[0]), np.ix_(viridx[1], occidx[1]))
    fock = np.asarray(_get_mo_fock(mf, coeff, occ))

    mf_grad = mf.nuc_grad_method()
    # 固定 MO 系数。hcore_deriv 求 h 的完整核偏导，s1 只对左 AO 中心求导。
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)
    rows_by_atom = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]

    # 式 (12) 的 D^σ = C n^σ C^T，Hartree 项使用总电荷 D^α + D^β。
    reference_spin_density = (coeff * occ[:, None, :]) @ coeff_t
    reference_charge = reference_spin_density.sum(axis=0)
    response, tdro, (xctype, hybrid, omega, alpha, hyb) = _nac_reference_response(
        driver, mf, coeff, occ,
    )
    xc_cache = _NACXCCache(mf, pairs)
    # 参考态与跃迁项分别沿用 Fock 和 A 的交换积分。
    reference_exchange, transition_exchange = _nac_exchange_params(
        omega, alpha, hyb, davidson=td.davidson, dense_omega_tol=1e-10,
    )
    same_exchange = reference_exchange == transition_exchange

    for pair_i, pair_j in pairs:
        i, j = sorted((int(pair_i), int(pair_j)))
        if (i, j) in results:
            continue
        # 参考态与 SF 态的自旋投影不同，实归一态的对角耦合也为零。
        if i == 0 or i == j:
            results[i, j] = np.zeros((mol.natm, 3))
            continue

        gap = energies[j - 1] - energies[i - 1]
        if abs(gap) < 1e-10:
            raise ValueError(f"Analytic NAC requires a resolved energy gap for states {(i, j)}")
        gamma = td.transition_density_matrix(state_f=i, state_i=j)
        # 式 (3) 的 γ^σ 按 α|β 分块，轨道连接权重为 Q^σ[p,q] = γ^σ[q,p]。
        gamma_spin = np.stack((gamma[:nmo, :nmo], gamma[nmo:, nmo:]))
        gamma_t = gamma_spin.swapaxes(-1, -2)
        q = gamma_t.copy()
        # 振幅按空穴行、粒子列存放。自旋翻转只连接一个空穴和一个粒子自旋。
        left = _spin_amplitudes(td, i, occidx, viridx, hole_spin, part_spin, nmo)
        right = _spin_amplitudes(td, j, occidx, viridx, hole_spin, part_spin, nmo)
        left_ao = coeff[hole_spin] @ left @ coeff[part_spin].T
        right_ao = coeff[hole_spin] @ right @ coeff[part_spin].T
        # 式 (10) 的 T^σ = sym(γ^σ)，T_AO^σ = C T^σ C^T。
        t = _sym(gamma_spin)
        t_ao = coeff @ t @ coeff_t

        # 式 (17)–(18) 的横向 XC 权重。fl、fr 由左右跃迁密度生成，
        # kxc[:, 0] 为 𝒥_⊥^σ，[:, 1:] 为核导数所需的单侧 AO 中心导数。
        fl, fr, kxc = _contract_mixed_sf_xc(
            td, coeff, occ, left_ao, right_ao, xctype, xc_cache, parallel=True,
        )
        # 式 (36) 的 V_X = C^T (𝒜_X - K_hyb[D_X]) C，按空穴/粒子自旋投影。
        vl, vr = (
            coeff[hole_spin].T @ _transition_potential(
                mf, fx[0], dm, transition_exchange if hybrid else None,
            ) @ coeff[part_spin]
            for fx, dm in ((fl, left_ao), (fr, right_ao))
        )
        # 式 (38) 的 𝓜_A 基础部分。第一行先按自旋算 T^σ F^σ
        #   + n^σ [C^T (𝒢^σ[T_AO] + 𝒥_⊥^σ) C]，再用 2 合并两侧导数。
        matrix_q = 2 * (
            t @ fock
            + occ[:, :, None] * (coeff_t @ (response(t_ao) + kxc[:, 0]) @ coeff)
        )
        # 对 D_L、D_R 的两个轨道系数分别求导，空穴和粒子自旋各取对应的两项。
        matrix_q[hole_spin] += left @ vr.T + right @ vl.T
        matrix_q[part_spin] += left.T @ vr + right.T @ vl
        # 式 (23) 的 Q^{IJ,orb}_{pq} = γ^{IJ}_{qp} + 𝒬_pq / Δ_IJ。
        q += matrix_q / gap

        # 式 (26) 联立 α、β 的 VO 响应方程，回代得到 W^σ。
        z_ao, w = _uks_multipliers(q, coeff, occ, fock, response, blocks)
        # 式 (27) 的弛豫密度还包含 Fock 权重 T_AO^σ / Δ_IJ。
        relaxed = z_ao + t_ao / gap
        # 式 (30) 的 γ^T 用右侧重叠导数，2W 合并正交约束的左右两侧。
        metric = (coeff @ (gamma_t - 2 * w) @ coeff_t).sum(axis=0)

        # 式 (52)–(54) 对参考 XC 势的 AO 积和格点权重求核偏导。
        f_rel, vxc = _nac_xc_kernel(tdro, mf, relaxed, xc_cache)
        density_xc = f_rel[:, 1:] + kxc[:, 1:] / gap

        relaxed_charge = relaxed.sum(axis=0)
        j_left, j_right = reference_charge[None], relaxed_charge[None]
        k_left, k_right = reference_spin_density, relaxed
        # 式 (46) 的 J 项使用总电荷。翻转自旋的跃迁电荷迹为零。
        eri_terms = [(j_left, j_right, None, 1.0)]
        if hybrid:
            # 式 (47) 扣除参考交换及跃迁交换，两组对使用各自的积分度量。
            transition_left, transition_right = left_ao[None] / gap, right_ao[None]
            if same_exchange:
                k_left = np.concatenate((k_left, transition_left))
                k_right = np.concatenate((k_right, transition_right))
            eri_terms.append((k_left, k_right, reference_exchange, -1.0))
            if not same_exchange:
                eri_terms.append(
                    (transition_left, transition_right, transition_exchange, -1.0),
                )

        # 式 (55) 加入 d_h、d_S 及参考 XC 势和参考密度的格点收缩。
        de = _contract_eri_terms(mf_grad, rows_by_atom, eri_terms)
        de += _contract_one_electron(
            hcore_deriv, s1, rows_by_atom, metric, reference_spin_density,
            relaxed, vxc, density_xc,
        )
        # 式 (54) 的横向 XC 项，微分 ρ_L 配 fr，微分 ρ_R 配 fl。
        left_sym, right_sym = _sym(left_ao)[None], _sym(right_ao)[None]
        de += (
            _contract_xc_derivative(fl[None, 1:], right_sym, rows_by_atom)
            + _contract_xc_derivative(fr[None, 1:], left_sym, rows_by_atom)
        ) / gap
        results[i, j] = de

    return results


class AnalyticNAC(lib.StreamObject):
    """Analytic NACs in bohr^-1 for molecular CPU UKS/UHF SF-TDA.

    Run td.kernel() before constructing AnalyticNAC(td, pairs). State 0
    denotes the reference. Positive labels select the converged SF roots
    starting at 1. ALDA0, DF, and missing-Forge references use the native
    density-response path; conventional MCOL/COL references keep Forge.
    """

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        if (
            not isinstance(td, (SF_TDA_up, XSF_TDA_down))
            or _is_gpu_mf(mf)
            or _is_pbc_mf(mf)
            or not isinstance(mf, scf.uhf.UHF)
        ):
            raise NotImplementedError("Analytic NAC requires molecular CPU UKS/UHF SF-TDA")
        if getattr(mf, "with_df", None) is not None and getattr(mf, "only_dfj", False):
            raise NotImplementedError(
                "DF NACs require RI-JK (only_dfj=False), not RI-J"
            )
        self.base = td
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.pairs = _state_pairs(pairs)
        self.de = None

    def kernel(self):
        """Return {(state_i, state_j): array(natm, 3)} for the requested pairs."""
        self.de = None
        td = self.base
        pairs = _state_pairs(self.pairs)
        _check_solution(td, int(pairs.max()))
        energies, vectors = _asnumpy(td.e), _asnumpy(td.v)
        if np.iscomplexobj(vectors) or np.iscomplexobj(td.mf.mo_coeff):
            raise NotImplementedError("Analytic NAC requires real orbitals and amplitudes")

        has_active_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
        use_forge = has_active_pair and not _use_native(td)
        results = (
            _forge_couplings(td, pairs, energies)
            if use_forge else _native_couplings(self, td, pairs, energies)
        )
        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
