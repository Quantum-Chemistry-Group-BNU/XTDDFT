"""Analytic nonadiabatic couplings for molecular ROKS/ROHF XTDA."""

import numpy as np

from ..base import mf_info
from ..grad._backend import df_occupied
from ..xtda import XTDA
from ...utils.backend import _asnumpy, xp
from ...utils.nac_tools import (
    _AnalyticNAC, _NACXCCache, _contract_eri_terms, _contract_mixed_xc_kernel, _contract_one_electron,
    _contract_xc_derivative, _nac_integrals, _nac_scf,
    _nac_exchange_params, _nac_reference_response, _nac_xc_kernel, _roks_multipliers,
    _sc_exchange_dm, _sc_exchange_terms, _sym, _transition_potential,
)
from .nac import _check_solution, _state_pairs


def _spin_amplitudes(td, vectors, i, j):
    """Embed two ST vectors as spin-resolved virtual-by-occupied matrices."""
    nc, no, nv = td.nc, td.no, td.nv
    ni = nc + no
    alpha, beta = td._full_spin_conserving_amplitudes(vectors[:, [i - 1, j - 1]])
    x = np.zeros((2, 2, ni + nv, ni + nv))
    x[:, 0, ni:, :ni] = alpha.transpose(0, 2, 1)
    x[:, 1, nc:, :nc] = beta.transpose(0, 2, 1)
    return xp.asarray(x)


def _delta_weight(left, right, core, virtual, spin):
    """Fock weight of the full-range spin correction in the spatial MO basis."""
    a, b = left[:, virtual, core]
    c, d = right[:, virtual, core]
    s = spin / 2
    c1 = 1 - np.sqrt((s + 1) / s) + 1 / (2 * s)
    c2 = -1 + np.sqrt((s + 1) / s) + 1 / (2 * s)
    c3 = -1 / (2 * s)
    weight = xp.zeros_like(left[0])
    weight[core, core] = _sym(c2 * (a.T @ c) + c1 * (b.T @ d) + c3 * (a.T @ d + b.T @ c))
    weight[virtual, virtual] = _sym(c1 * (a @ c.T) + c2 * (b @ d.T) + c3 * (a @ d.T + b @ c.T))
    return weight


class AnalyticNAC(_AnalyticNAC):
    """Fixed-grid ROKS/ROHF XTDA derivative couplings in bohr^-1.

    After td.kernel(), call AnalyticNAC(td, pairs).kernel(). State 0 denotes
    the reference. Positive labels select the converged XTDA roots
    starting at 1. Set use_delta_a before td.kernel() to control the Delta A
    correction in both the excitation matrix and its derivative.
    """

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        scf = _nac_scf(mf)
        if not isinstance(td, XTDA) or not isinstance(mf, scf.rohf.ROHF):
            raise NotImplementedError("Analytic NAC requires molecular ROKS/ROHF XTDA")
        self.base = td
        self.mol = mf.mol
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.pairs = _state_pairs(pairs)
        self.de = None

    def _kernel(self, use_etfs, joint=None, *, integrals=_nac_integrals,
                contract_eri=_contract_eri_terms, multipliers=_roks_multipliers):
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
            _, occ, spin_coeff = mf_info(mf)
            coeff = spin_coeff[0]
            nc, no = td.nc, td.no
            fock = xp.asarray(td._get_fock_mo())

            mf_grad, hcore_overlap, rows_by_atom = integrals(mf)

            reference_spin_density = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)
            reference_charge = reference_spin_density.sum(axis=0)
            response, tdro, (xctype, hybrid, omega, alpha, hyb) = _nac_reference_response(
                self, mf, spin_coeff, occ,
            )
            xc_cache = _NACXCCache(mf, pairs)
            # 参考态和跃迁项分别沿用 Fock 和 A 的交换积分。
            reference_exchange, transition_exchange = _nac_exchange_params(
                omega, alpha, hyb, davidson=td.davidson,
            )
            # 与解析梯度共用 XTDA 的开关，使矩阵求解和导数使用同一设置。
            has_excited_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
            delta_a = has_excited_pair and td._should_use_delta_a(
                mf, td.ctx, enabled=td.use_delta_a,
            )
            if delta_a:
                core, opened, virtual = slice(nc), slice(nc, nc + no), slice(nc + no, None)
                co = coeff[:, opened] * np.sqrt(0.5)
                open_dm = df_occupied(mf, co @ co.T, co)
                spin_fock = coeff.T @ mf.get_k(mol, open_dm) @ coeff

        results = {}
        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            if i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            gamma = xp.asarray(td.transition_density_matrix(state_f=i, state_i=j))
            # 轨道重叠项对 Q[p,q] 的贡献为 gamma[q,p]。
            q = gamma.T.copy()
            # 基态到激发态的 Q 只有轨道重叠项。
            if i:
                gap = energies[j - 1] - energies[i - 1]
                if gap == 0:
                    raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
                left, right = _spin_amplitudes(td, vectors, i, j)
                left_t, right_t = left.swapaxes(-1, -2), right.swapaxes(-1, -2)
                left_ao, right_ao = coeff @ left @ coeff.T, coeff @ right @ coeff.T
                # 虚轨道 Fock 项为正，占据轨道 Fock 项为负。
                t = _sym(left @ right_t - left_t @ right)
                t_ao = coeff @ t @ coeff.T

                # fl、fr 分别是二阶 XC 核对 D_L、D_R 的收缩。
                # vxc 来自参考态 XC 势，mixed_xc 是三阶 XC 核的矩阵值。
                # fock_xc 合并 T_ao 和混合核的三个单侧 AO 中心导数。
                fl, fr, fock_xc, vxc, mixed_xc = _contract_mixed_xc_kernel(
                    mf, spin_coeff, occ, left_ao, right_ao, t_ao, xctype, xc_cache, joint=joint,
                    # 同一 MECI 构型的三阶参考核与态对无关。传入该缓存后，仍用本态对
                    # 的 left_ao、right_ao 和 t_ao 收缩，避免复用其他态的响应。
                    reference_cache=getattr(td, "_meci_xc_blocks", None),
                )
                # 对 S = L、R，给 f_xc[D_S] 的 AO 矩阵值加总电荷 J，减同自旋 K_hyb。
                # V_S^sigma = C^T (f_xc[D_S]^sigma + J[D_S^alpha + D_S^beta]
                #                         - K_hyb[D_S^sigma]) C，供 Q 的左右轨道偏导使用。
                if hybrid and not omega:
                    left_ao = _sc_exchange_dm(td, spin_coeff, left, left_ao)
                    right_ao = _sc_exchange_dm(td, spin_coeff, right, right_ao)
                vl, vr = (
                    coeff.T @ _transition_potential(
                        mf, fx[:, 0], dm, transition_exchange if hybrid else None, with_j=True,
                    ) @ coeff
                    for fx, dm in ((fl, left_ao), (fr, right_ao))
                )
                # Q[p,q] 对轨道列 p 沿轨道列 q 的方向求导。
                # Fock 项来自轨道变换 T F 和密度响应 n C^T (G[T_ao] + K_xc) C。
                matrix_q = t @ fock + occ[:, :, None] * (
                    coeff.T @ (response(t_ao) + mixed_xc) @ coeff
                )
                matrix_q *= 2
                # 对 D_L = C L C^T 的两个 C 求偏导，得到 (L V_R^T + L^T V_R)[p,q]。
                matrix_q += left @ vr.swapaxes(-1, -2) + left_t @ vr
                # 对 D_R = C R C^T 的两个 C 求偏导，得到 (R V_L^T + R^T V_L)[p,q]。
                matrix_q += right @ vl.swapaxes(-1, -2) + right_t @ vl
                # Q[p,q] += sum_sigma matrix_q[sigma,p,q] / (omega_j - omega_i)。
                q += matrix_q.sum(axis=0) / gap
                if delta_a:
                    delta = _delta_weight(left, right, core, virtual, mol.spin) / gap
                    delta_dm = coeff @ delta @ coeff.T
                    q += 2 * delta @ spin_fock
                    # 除外侧轨道外，单占轨道也进入修正项的全程交换密度。
                    q[opened] += (coeff.T @ mf.get_k(mol, delta_dm) @ coeff)[opened]

            # 重叠和矩阵项已合进同一个 Q，每个态对只求解一次轨道响应。
            z_ao, w = multipliers(q, coeff, occ, fock, response, nc, no, mf=mf, joint=joint)
            # 两个不同的激发态之间，弛豫密度还包含 Fock 权重 T_ao / gap。
            relaxed = z_ao if i == 0 else z_ao + t_ao / gap
            # \mathrm{fz}[\tau,0,\mu,\nu]=\sum_{g,y}u_Z^{\tau y}(g)B_{\mu\nu}^y(g).
            # \mathrm{fz}[\tau,k+1,\mu,\nu]=\sum_{g,y}u_Z^{\tau y}(g)\, \partial_k^{(1)}B_{\mu\nu}^y(g).
            # u_Z^{\tau y}(g)=w_g\sum_{\sigma,x}B_Z^{\sigma x}(g)f_{xy}^{\sigma\tau}(g)，
            # B_Z^{\sigma x}(g)=\sum_{\lambda\eta}(Z_{\mathrm{AO}}^\sigma)_{\lambda\eta}B_{\lambda\eta}^x(g).
            fz, ground_xc = _nac_xc_kernel(tdro, mf, z_ao, xc_cache, with_vxc=not i, joint=joint)
            if i:
                density_xc = fz[:, 1:] + fock_xc / gap
            else:
                density_xc, vxc = fz[:, 1:], ground_xc

            # get_ovlp 给出左侧导数。gamma 用右侧导数，W 用左右两侧之和。
            metric = coeff @ (gamma.T - 2 * w) @ coeff.T
            relaxed_charge = relaxed.sum(axis=0)
            j_left, j_right = reference_charge[None], relaxed_charge[None]
            if i:
                j_left = xp.stack((reference_charge, left_ao.sum(axis=0) / gap))
                j_right = xp.stack((relaxed_charge, right_ao.sum(axis=0)))

            # 固定各密度对的 AO 矩阵元，只对两电子积分求核导数。
            # d_J = J^xi(P_ch, P_rel_ch) + J^xi(D_L_ch / gap, D_R_ch)，后项只在 i > 0 时加入。
            eri_terms = [(j_left, j_right, None, 1.0)]
            if hybrid:
                if i:
                    eri_terms.extend(_sc_exchange_terms(
                        td, spin_coeff, reference_spin_density, relaxed, reference_exchange, transition_exchange,
                        left_ao, right_ao, gap))
                else:
                    eri_terms.append((reference_spin_density, relaxed, reference_exchange, -1.))
            if i and delta_a:
                # 加上 ΔA 的全程交换积分导数 K_full^xi(D_O, D_delta)，D_delta 已包含 1/gap。
                open_batch = [open_dm] if hasattr(open_dm, "factor_l") else open_dm[None]
                eri_terms.append((open_batch, delta_dm[None], (0, 1, 1), 1.0))

            de = contract_eri(mf_grad, rows_by_atom, eri_terms)
            de += _contract_one_electron(
                hcore_overlap, rows_by_atom, metric, reference_spin_density,
                relaxed, vxc, density_xc, use_etfs=use_etfs,
            )
            if i:
                # 格点密度只取 D_sym = (D + D^T) / 2。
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
