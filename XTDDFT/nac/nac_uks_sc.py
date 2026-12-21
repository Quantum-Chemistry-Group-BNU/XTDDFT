"""Analytic nonadiabatic couplings for molecular CPU UKS/UHF XTDA.

Equation numbers in the comments refer to utda_analytic_nac.pdf.
"""

import numpy as np
from pyscf import lib, scf

from ..base import _get_mo_fock, _is_gpu_mf, mf_info
from ..grad._backend import validate_gradient_backend
from ..xtda import XTDA
from ...utils.backend import _asnumpy
from ...utils.nac_tools import (
    _NACXCCache, _contract_eri_terms, _contract_mixed_xc_kernel, _contract_one_electron,
    _contract_xc_derivative,
    _nac_exchange_params, _nac_reference_response, _nac_xc_kernel, _uks_multipliers,
    _sym, _transition_potential,
)
from .nac import _check_solution, _state_pairs


def _spin_amplitudes(td, blocks, nmo, i, j):
    """把式 (1) 的振幅转置并填入 VO 块，返回 (左右态, 自旋, MO, MO)。"""
    x = np.zeros((2, 2, nmo, nmo))
    for state, matrix in zip((i, j), x):
        for spin, amplitude in enumerate(td._unrestricted_ground_amplitudes(state - 1)):
            matrix[spin][blocks[spin]] = amplitude.T
    return x


class AnalyticNAC(lib.StreamObject):
    """Fixed-grid UKS/UHF XTDA derivative couplings in bohr^-1.

    After td.kernel(), call AnalyticNAC(td, pairs).kernel(). State 0 denotes
    the reference. Positive labels select the converged XTDA roots
    starting at 1. The reference and each root conserve the α and β
    electron counts.
    """

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        validate_gradient_backend(mf)
        if not isinstance(td, XTDA) or _is_gpu_mf(mf) or not isinstance(mf, scf.uhf.UHF):
            raise NotImplementedError("Analytic NAC requires molecular CPU UKS/UHF XTDA")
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

        has_active_pair = any(i != j for i, j in pairs)
        if has_active_pair:
            _, occ, coeff = mf_info(mf)
            coeff_t = coeff.swapaxes(-1, -2)
            nmo = coeff.shape[2]
            ctx = td.ctx
            # 振幅的两个 VO 块沿用求解 A 时的轨道索引和顺序。
            blocks = (np.ix_(ctx.viridx_a, ctx.occidx_a), np.ix_(ctx.viridx_b, ctx.occidx_b))
            fock = np.asarray(_get_mo_fock(mf, coeff, occ))

            mf_grad = mf.nuc_grad_method()
            # 固定 MO 系数。hcore_deriv 求 h 的完整核偏导，s1 只对左 AO 中心求导。
            hcore_deriv = mf_grad.hcore_generator(mol)
            s1 = mf_grad.get_ovlp(mol)
            rows_by_atom = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]

            reference_spin_density = (coeff * occ[:, None, :]) @ coeff_t
            reference_charge = reference_spin_density.sum(axis=0)
            response, tdro, (xctype, hybrid, omega, alpha, hyb) = _nac_reference_response(
                self, mf, coeff, occ,
            )
            xc_cache = _NACXCCache(mf, pairs)
            # 参考态和跃迁项分别沿用 Fock 和 A 的交换积分。
            reference_exchange, transition_exchange = _nac_exchange_params(
                omega, alpha, hyb, davidson=td.davidson,
            )
            same_exchange = reference_exchange == transition_exchange

        results = {}
        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            if i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            gamma = td.transition_density_matrix(state_f=i, state_i=j)
            # 式 (4)、(16)。gamma 按 α|β 返回，轨道连接给 Q^σ[p,q] = γ^σ[q,p]。
            gamma_spin = np.stack((gamma[:nmo, :nmo], gamma[nmo:, nmo:]))
            gamma_t = gamma_spin.swapaxes(-1, -2)
            q = gamma_t.copy()
            # 基态到激发态的 Q 只有轨道重叠项。
            if i:
                gap = energies[j - 1] - energies[i - 1]
                if gap == 0:
                    raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
                left, right = _spin_amplitudes(td, blocks, nmo, i, j)
                left_t, right_t = left.swapaxes(-1, -2), right.swapaxes(-1, -2)
                left_ao, right_ao = coeff @ left @ coeff_t, coeff @ right @ coeff_t
                # 式 (10)。T^σ 是 Fock 权重，虚轨道项为正，占据轨道项为负。
                t = _sym(left @ right_t - left_t @ right)
                t_ao = coeff @ t @ coeff_t

                # 式 (14)、(21)、(40)。fl、fr 是二阶 XC 核对 D_L、D_R 的收缩。
                # vxc 来自参考态 XC 势，mixed_xc 是三阶 XC 核的矩阵值。
                # fock_xc 合并 T_ao 和混合核的三个单侧 AO 中心导数。
                fl, fr, fock_xc, vxc, mixed_xc = _contract_mixed_xc_kernel(
                    mf, coeff, occ, left_ao, right_ao, t_ao, xctype, xc_cache,
                )
                # 式 (22)。对 S = L、R，给 f_xc[D_S] 加总电荷 J，减同自旋 K_hyb。
                # V_S^sigma = (C^sigma)^T (f_xc[D_S]^sigma + J[D_S^alpha + D_S^beta]
                #                         - K_hyb[D_S^sigma]) C，供 Q 的左右轨道偏导使用。
                vl, vr = (
                    coeff_t @ _transition_potential(
                        mf, fx[:, 0], dm, transition_exchange if hybrid else None, with_j=True,
                    ) @ coeff
                    for fx, dm in ((fl, left_ao), (fr, right_ao))
                )
                # 式 (24)。固定核、格点及振幅，对 C^σ 的列 p 沿同自旋列 q 求导。
                # Fock 给出 T F 和 n C^T G[T_ao] C，XC 核随参考密度变化给出 n C^T K_xc C。
                matrix_q = t @ fock + occ[:, :, None] * (
                    coeff_t @ (response(t_ao) + mixed_xc) @ coeff
                )
                matrix_q *= 2
                # 对 D_L = C L C^T 的两个 C 求偏导，得到 (L V_R^T + L^T V_R)[p,q]。
                matrix_q += left @ vr.swapaxes(-1, -2) + left_t @ vr
                # 对 D_R = C R C^T 的两个 C 求偏导，得到 (R V_L^T + R^T V_L)[p,q]。
                matrix_q += right @ vl.swapaxes(-1, -2) + right_t @ vl
                # α、β 轨道独立变分，各自保留 Q^σ。
                q += matrix_q / gap

            # 式 (26)。两个自旋的 VO 方程通过 J 和 XC 核联立求解，再回代 W^σ。
            z_ao, w = _uks_multipliers(q, coeff, occ, fock, response, blocks)
            # 式 (27)。激发态对的弛豫密度还包含 Fock 权重 T_ao / gap。
            relaxed = z_ao if i == 0 else z_ao + t_ao / gap
            # 式 (14)、(40)。u_Z[τ,y,g] = w_g Σ_{σ,z} ρ_Z[σ,z,g] f[σ,z,τ,y,g]。
            # fz[:,1:] 只对 B 的第一个 AO 中心求导。
            fz, ground_xc = _nac_xc_kernel(tdro, mf, z_ao, xc_cache, with_vxc=not i)
            if i:
                density_xc = fz[:, 1:] + fock_xc / gap
            else:
                density_xc, vxc = fz[:, 1:], ground_xc

            # 式 (30)。get_ovlp 给出左侧导数。gamma 用右侧导数，W 用左右两侧之和。
            # 两套轨道变换到同一 AO 基后，自旋求和给重叠积分的总权重。
            metric = (coeff @ (gamma_t - 2 * w) @ coeff_t).sum(axis=0)
            relaxed_charge = relaxed.sum(axis=0)
            j_left, j_right = reference_charge[None], relaxed_charge[None]
            k_left, k_right = reference_spin_density, relaxed
            if i:
                j_left = np.stack((reference_charge, left_ao.sum(axis=0) / gap))
                j_right = np.stack((relaxed_charge, right_ao.sum(axis=0)))

            # 式 (32)–(35)。固定各密度对的 AO 矩阵元，只对两电子积分求核导数。
            # d_J = J^xi(P_ch, P_rel_ch) + J^xi(D_L_ch / gap, D_R_ch)，后项只在 i > 0 时加入。
            eri_terms = [(j_left, j_right, None, 1.0)]
            if hybrid:
                # SC 的跃迁交换对两个同自旋块分别收缩，基态态对只含参考态项。
                if i:
                    transition_left, transition_right = left_ao / gap, right_ao
                    if same_exchange:
                        k_left = np.concatenate((k_left, transition_left))
                        k_right = np.concatenate((k_right, transition_right))
                eri_terms.append((k_left, k_right, reference_exchange, -1.0))
                if i and not same_exchange:
                    eri_terms.append(
                        (transition_left, transition_right, transition_exchange, -1.0),
                    )

            # 式 (30)、(31)、(41)。收缩重叠、核芯及参考 XC 势和参考密度的核偏导。
            de = _contract_eri_terms(mf_grad, rows_by_atom, eri_terms)
            de += _contract_one_electron(
                hcore_deriv, s1, rows_by_atom, metric, reference_spin_density,
                relaxed, vxc, density_xc, use_etfs=use_etfs,
            )
            if i:
                # 式 (41) 的其余两项只对左右跃迁密度的 AO 积求导，固定 XC 核。
                left_sym, right_sym = _sym(left_ao), _sym(right_ao)
                de += (
                    _contract_xc_derivative(fl[:, 1:], right_sym, rows_by_atom)
                    + _contract_xc_derivative(fr[:, 1:], left_sym, rows_by_atom)
                ) / gap
            results[i, j] = de

        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
