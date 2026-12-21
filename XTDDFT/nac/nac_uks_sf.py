"""Analytic nonadiabatic couplings for molecular CPU UKS/UHF SF-TDA.

式号沿用 sftda_up_analytic_nac.pdf 与 xsftda_analytic_nac.pdf。
ξ = R[A,k] 是原子 A 的第 k 个笛卡尔坐标。核导数在参考构型求值，固定
轨道系数、振幅、AO 密度矩阵权重以及积分格点及其权重。ALDA0、MCOL、
COL、纯 HF 与 DF 参考态均直接使用本模块的原生解析实现。
"""

import numpy as np
from pyscf import lib, scf

from ..base import _get_mo_fock, _is_gpu_mf, mf_info
from ..grad._backend import validate_gradient_backend
from ..sf_tda_up import SF_TDA_up
from ..xsf_tda_down import XSF_TDA_down
from ...utils.backend import _asnumpy
from ...utils.nac_tools import (
    _NACXCCache, _contract_eri_terms, _contract_mixed_sf_xc, _contract_one_electron,
    _contract_xc_derivative, _nac_exchange_params, _nac_reference_response, _nac_xc_kernel,
    _uks_multipliers, _sym, _transition_potential,
)
from .nac import _check_solution, _state_pairs


def _spin_amplitudes(td, occidx, viridx, hole_spin, part_spin, nmo, i, j):
    """把第 i、j 个 SF-TDA 根的振幅嵌入左右两个 MO 方阵。

    SF-up 的空穴位于 β、粒子位于 α；XSF-down 的空穴位于 α、粒子位于 β。
    振幅按空穴行、粒子列存放，只填入 (occidx[hole_spin], viridx[part_spin]) 块，
    其余块保持为零。
    """
    spin_down = isinstance(td, XSF_TDA_down)
    left_amplitude = (
        td._spinflip_amplitude_matrix_u(i - 1) if spin_down else td._state_amplitude(i - 1)
    )
    right_amplitude = (
        td._spinflip_amplitude_matrix_u(j - 1) if spin_down else td._state_amplitude(j - 1)
    )
    left = np.zeros((nmo, nmo), dtype=np.result_type(left_amplitude))
    right = np.zeros((nmo, nmo), dtype=np.result_type(right_amplitude))
    block = np.ix_(occidx[hole_spin], viridx[part_spin])
    left[block] = left_amplitude
    right[block] = right_amplitude
    return left, right


class AnalyticNAC(lib.StreamObject):
    """Fixed-grid UKS/UHF SF-TDA derivative couplings in bohr^-1.

    After td.kernel(), call AnalyticNAC(td, pairs).kernel(). State 0 denotes
    the reference. Positive labels select the converged SF-TDA roots starting
    at 1. Reference-to-SF couplings vanish by spin selection. ALDA0, MCOL,
    COL, pure HF and DF references all use the native density-response path.
    """

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        # DF-UHF 与 DF-UKS 共用同一套 RI-JK 积分导数；共享校验的 _reference_family
        # 仅按 KS 类名识别 UKS，故对纯分子 HF 的 DF 参考态转经 HF/UKS 视图复核后端限制。
        pure_hf_df = (
            getattr(mf, "cell", None) is None
            and getattr(mf, "with_df", None) is not None
            and isinstance(mf, scf.uhf.UHF)
            and not hasattr(mf, "xc")
        )
        validate_gradient_backend(mf.to_ks(xc="HF") if pure_hf_df else mf)
        if (
            not isinstance(td, (SF_TDA_up, XSF_TDA_down))
            or _is_gpu_mf(mf)
            or not isinstance(mf, scf.uhf.UHF)
        ):
            raise NotImplementedError("Analytic NAC requires molecular CPU UKS/UHF SF-TDA")
        if isinstance(td, XSF_TDA_down) and (td.SA != 0 or td.re):
            raise NotImplementedError("Unrestricted SF-down NAC requires SA=0 and remove=False")
        self.base = td
        self.mol = mf.mol
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.pairs = _state_pairs(pairs)
        self.de = None

    def kernel(self, *, use_etfs=False):
        """Return {(state_i, state_j): array(natm, 3)} for the requested pairs.

        Set use_etfs=True to apply electron translation factors for this call.
        """
        self.de = None
        td, mol = self.base, self.mol
        mf = td.mf
        pairs = _state_pairs(self.pairs)
        _check_solution(td, int(pairs.max()))
        energies, vectors = _asnumpy(td.e), _asnumpy(td.v)
        if np.iscomplexobj(vectors) or np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("NAC currently requires real orbitals and amplitudes")
        spin_down = isinstance(td, XSF_TDA_down)
        # SF-up 去掉一个 β 电子、加入一个 α 电子；XSF-down 方向相反。
        hole_spin, part_spin = (0, 1) if spin_down else (1, 0)

        has_active_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
        if has_active_pair:
            _, occ, spin_coeff = mf_info(mf)
            spin_coeff = np.asarray(spin_coeff)
            if spin_coeff.shape[1] != spin_coeff.shape[2]:
                raise NotImplementedError(
                    "Analytic NAC requires full-rank AO/MO spaces without linear-dependency truncation"
                )
            spin_coeff_t = spin_coeff.swapaxes(-1, -2)
            nmo = spin_coeff.shape[2]
            occidx = tuple(np.flatnonzero(spin_occ > 0) for spin_occ in occ)
            viridx = tuple(np.flatnonzero(spin_occ == 0) for spin_occ in occ)
            # α、β 轨道独立变分，两个自旋都保留 VO 响应块。
            blocks = (np.ix_(viridx[0], occidx[0]), np.ix_(viridx[1], occidx[1]))
            # 式 (11)–(13) 中 F^σ = (C^σ)^T F_AO^σ C^σ。
            fock = np.asarray(_get_mo_fock(mf, spin_coeff, occ))

            mf_grad = mf.nuc_grad_method()
            # hcore_deriv(A)[k,μ,ν] 含 AO 与核势中心的导数，对应式 (45) 的 ḣ。
            # s1[k,μ,ν] 只微分左 AO，对应 §4.1 的 s^L，按 AO 行选择原子 A。
            hcore_deriv = mf_grad.hcore_generator(mol)
            s1 = mf_grad.get_ovlp(mol)
            rows_by_atom = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]

            # 式 (12) 的 D^σ_{μν} = Σ_p C^σ_{μp} n_p^σ C^σ_{νp}，D^ch = D^α + D^β。
            reference_spin_density = (spin_coeff * occ[:, None, :]) @ spin_coeff_t
            reference_charge = reference_spin_density.sum(axis=0)
            # 式 (29) 的 𝒢^σ[Y] 以分自旋 AO 矩阵 Y 为输入。
            # 返回 J_0[Y^α + Y^β] - K_hyb[Y^σ] 加上纵向 XC 核对 Y 的收缩。
            response, tdro, (xctype, hybrid, omega, alpha, hyb) = _nac_reference_response(
                self, mf, spin_coeff, occ,
            )
            xc_cache = _NACXCCache(mf, pairs)
            # 参考态和跃迁项分别沿用 Fock 和 A 的交换积分。
            reference_exchange, transition_exchange = _nac_exchange_params(
                omega, alpha, hyb, davidson=td.davidson, dense_omega_tol=1e-10,
            )
            same_exchange = reference_exchange == transition_exchange

        results = {}
        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            # 参考态与 SF 态的自旋投影不同；实归一态的对角耦合也为零。
            if i == 0 or i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            # 式 (2) 的 Δ_IJ = ω_J - ω_I。与 PySCF 一致，分辨能量差的状态对。
            gap = energies[j - 1] - energies[i - 1]
            if abs(gap) < 1e-10:
                raise ValueError(f"Analytic NAC requires a resolved energy gap for states {(i, j)}")
            transition = td.transition_density_matrix(state_f=i, state_i=j)
            # 式 (3) 的 γ^σ 按 α|β 分块，轨道连接权重为 Q^σ[p,q] = γ^σ[q,p]。
            gamma_spin = np.stack((transition[:nmo, :nmo], transition[nmo:, nmo:]))
            gamma_t = gamma_spin.swapaxes(-1, -2)
            q = gamma_t.copy()
            # 振幅按空穴行、粒子列存放。自旋翻转只连接一个空穴和一个粒子自旋。
            left, right = _spin_amplitudes(
                td, occidx, viridx, hole_spin, part_spin, nmo, i, j,
            )
            left_t, right_t = left.T, right.T
            left_ao = spin_coeff[hole_spin] @ left @ spin_coeff[part_spin].T
            right_ao = spin_coeff[hole_spin] @ right @ spin_coeff[part_spin].T
            # 式 (10) 的 T^σ = sym(γ^σ)，T_AO^σ = C T^σ C^T。
            t = _sym(gamma_spin)
            t_ao = spin_coeff @ t @ spin_coeff_t

            # 式 (17)–(18) 的横向 XC 权重。fl、fr 由左右跃迁密度生成，
            # kxc[:, 0] 为 𝒥_⊥^σ，[:, 1:] 为核导数所需的单侧 AO 中心导数。
            fl, fr, kxc = _contract_mixed_sf_xc(
                td, spin_coeff, occ, left_ao, right_ao, xctype, xc_cache, parallel=True,
            )
            # 式 (36) 的 V_X = C^T (𝒜_X - K_hyb[D_X]) C，按空穴/粒子自旋投影。
            vl, vr = (
                spin_coeff[hole_spin].T @ _transition_potential(
                    mf, fx[0], dm, transition_exchange if hybrid else None,
                ) @ spin_coeff[part_spin]
                for fx, dm in ((fl, left_ao), (fr, right_ao))
            )
            # 式 (38) 的 𝓜_A 基础部分。第一行先按自旋算 T^σ F^σ
            #   + n^σ [C^T (𝒢^σ[T_AO] + 𝒥_⊥^σ) C]，再用 2 合并两侧导数。
            matrix_q = 2 * (
                t @ fock
                + occ[:, :, None] * (spin_coeff_t @ (response(t_ao) + kxc[:, 0]) @ spin_coeff)
            )
            # 对 D_L、D_R 的两个轨道系数分别求导，空穴和粒子自旋各取对应的两项。
            matrix_q[hole_spin] += left @ vr.T + right @ vl.T
            matrix_q[part_spin] += left_t @ vr + right_t @ vl
            # 式 (23) 的 Q^{IJ,orb}_{pq} = γ^{IJ}_{qp} + 𝒬_pq / Δ_IJ。
            q += matrix_q / gap

            # 式 (26) 联立 α、β 的 VO 响应方程，回代得到 W^σ。
            z_ao, w = _uks_multipliers(q, spin_coeff, occ, fock, response, blocks)
            # 式 (27) 的弛豫密度还包含 Fock 权重 T_AO^σ / Δ_IJ。
            relaxed = z_ao + t_ao / gap
            # 式 (49) 求参考 XC 势矩阵元对核坐标的显式偏导，固定 D^σ、P_rel^σ 与格点。
            f_rel, vxc = _nac_xc_kernel(tdro, mf, relaxed, xc_cache)
            # 式 (53) 合并两种乘参考密度导数的权重：𝓕_rel^L + 𝒥_⊥^L / Δ_IJ。
            density_xc = f_rel[:, 1:] + kxc[:, 1:] / gap
            # 式 (44) 中 γ^T 用右侧重叠导数，2W 合并正交约束的左右两侧。
            metric = (spin_coeff @ (gamma_t - 2 * w) @ spin_coeff_t).sum(axis=0)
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
                relaxed, vxc, density_xc, use_etfs=use_etfs,
            )
            # 式 (54) 的横向 XC 项，微分 ρ_L 配 fr，微分 ρ_R 配 fl。
            left_sym, right_sym = _sym(left_ao)[None], _sym(right_ao)[None]
            de += (
                _contract_xc_derivative(fl[None, 1:], right_sym, rows_by_atom)
                + _contract_xc_derivative(fr[None, 1:], left_sym, rows_by_atom)
            ) / gap
            # 式 (55) 的完整 d_IJ^ξ，按 (natm, 3) 保存，单位为 bohr^-1。
            results[i, j] = de

        # 按请求的态对返回。实正交态满足 d_JI^ξ = -d_IJ^ξ。
        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
