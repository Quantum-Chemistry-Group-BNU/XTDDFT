"""Analytic nonadiabatic couplings for molecular CPU ROKS XTDA."""

import numpy as np
from pyscf import lib

from ..base import _get_mo_fock, _is_gpu_mf, mf_info
from ..grad import _reference_family
from ..grad._backend import validate_gradient_backend
from ..grad.gradient_roks_sc import _RO2U, _contract_xc_kernel
from ..xtda import XTDA, _st2so
from ...utils.backend import _asnumpy
from ...utils.hxc_part import _xc_response_params
from ...utils.nac_tools import (
    _contract_eri, _contract_one_electron, _contract_xc_derivative,
    _nac_exchange_params, _roks_multipliers, _sym, _transition_potential, _xc_grid_blocks,
)
from .nac import _check_solution, _state_pairs


def _spin_amplitudes(td, vectors, i, j):
    """Embed two ST vectors as spin-resolved virtual-by-occupied matrices."""
    nc, no, nv = td.nc, td.no, td.nv
    ni = nc + no
    so = _st2so(vectors[:, [i - 1, j - 1]], nc, no, nv).T
    # _split_vectors 接收工作顺序，beta 的 CO/CV 按占据轨道交错。
    alpha, beta = td._split_vectors(so[:, np.argsort(td.order)], td.ctx)
    x = np.zeros((2, 2, ni + nv, ni + nv))
    x[:, 0, ni:, :ni] = alpha.transpose(0, 2, 1)
    x[:, 1, nc:, :nc] = beta.transpose(0, 2, 1)
    return x


def _contract_mixed_xc_kernel(mf, spin_coeff, occ, left, right, fock_density, xctype):
    """Return the AO tensors fl, fr, ft, vxc and mixed kxc in one grid pass."""
    mol, ni = mf.mol, mf._numint
    nao = spin_coeff.shape[1]
    result = tuple(np.zeros((2, 4, nao, nao)) for _ in range(5))
    if xctype == "HF":
        return result

    densities = (_sym(left), _sym(right), fock_density)
    for ao_value, mask, weight, rho, integrate in _xc_grid_blocks(mf, spin_coeff, occ):
        # 固定核坐标和格点，kxc = ∂fxc[sigma,x,tau,y] / ∂rho[kappa,z]。
        # ∂fxc/∂C[lambda,p] = sum_{kappa,z} kxc * ∂rho[kappa,z]/∂C[lambda,p]。
        # ∂rho[kappa,z]/∂C[lambda,p] = 2 n[kappa,p] sum_nu B[lambda,nu,z] C[nu,p]。
        vxc, fxc, kxc = ni.eval_xc_eff(mf.xc, rho, deriv=3, xctype=xctype)[1:]
        # 每个格点上 B_S[sigma,x] = sum_{mu,nu} B[mu,nu,x] D_S[sigma,mu,nu]。
        # S = L、R 或 T，B[mu,nu,rho] = chi_mu * chi_nu，其他 x 对应密度导数等分量。
        rho_left, rho_right, rho_fock = (
            np.asarray([
                ni.eval_rho(mol, ao_value, dm, mask, xctype, hermi=1, with_lapl=False)
                for dm in spin_density
            ]).reshape(2, -1, weight.size)
            for spin_density in densities
        )
        fields = [
            np.einsum("axg,axbyg,g->byg", rho_dm, fxc, weight)
            for rho_dm in (rho_left, rho_right, rho_fock)
        ]
        fields.append(vxc * weight)
        # field[kappa,z,g] = w_g sum_{sigma,x,tau,y} B_L[sigma,x] * kxc * B_R[tau,y]。
        fields.append(np.einsum("axg,byg,axbyczg,g->czg", rho_left, rho_right, kxc, weight))
        # 三阶核对应的 AO 矩阵值 K_xc[kappa,mu,nu] = sum_{g,z} B[mu,nu,z] field[kappa,z,g]。
        for matrices, field in zip(result, fields):
            for spin in range(2):
                integrate(matrices[spin], field[spin])

    # AO 空间导数乘负号后得到基函数中心的导数。
    for matrices in result:
        matrices[:, 1:] *= -1
    return result


def _delta_weight(left, right, core, virtual, spin):
    """Fock weight of the full-range spin correction in the spatial MO basis."""
    a, b = left[:, virtual, core]
    c, d = right[:, virtual, core]
    s = spin / 2
    c1 = 1 - np.sqrt((s + 1) / s) + 1 / (2 * s)
    c2 = -1 + np.sqrt((s + 1) / s) + 1 / (2 * s)
    c3 = -1 / (2 * s)
    weight = np.zeros_like(left[0])
    weight[core, core] = _sym(c2 * (a.T @ c) + c1 * (b.T @ d) + c3 * (a.T @ d + b.T @ c))
    weight[virtual, virtual] = _sym(c1 * (a @ c.T) + c2 * (b @ d.T) + c3 * (a @ d.T + b @ c.T))
    return weight


class AnalyticNAC(lib.StreamObject):
    """Fixed-grid ROKS XTDA derivative couplings in bohr^-1.

    After td.kernel(), call AnalyticNAC(td, pairs).kernel(). State 0 denotes
    the ROKS reference. Positive labels select the converged XTDA roots
    starting at 1. Set use_delta_a before td.kernel() to control the Delta A
    correction in both the excitation matrix and its derivative.
    """

    def __init__(self, td, pairs=(0, 1)):
        validate_gradient_backend(td.mf)
        if (
            not isinstance(td, XTDA)
            or _is_gpu_mf(td.mf)
            or _reference_family(td.mf) != "roks"
        ):
            raise NotImplementedError("Analytic NAC requires molecular CPU ROKS/XTDA")
        self.base = td
        self.mol = td.mf.mol
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.pairs = _state_pairs(pairs)
        self.de = None

    def kernel(self):
        """Return {(state_i, state_j): array(natm, 3)} for the requested pairs."""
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
            fock = np.asarray(_get_mo_fock(mf, spin_coeff, occ))

            mf_grad = mf.nuc_grad_method()
            hcore_deriv = mf_grad.hcore_generator(mol)
            s1 = mf_grad.get_ovlp(mol)
            rows_by_atom = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]

            reference_spin_density = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)
            reference_charge = reference_spin_density.sum(axis=0)
            # 保持 second_grids 为 None，使轨道响应和 XC 导数共用 mf.grids。
            response = mf.gen_response(spin_coeff, occ, hermi=1)
            tdro = _RO2U(self, mf)

            xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)
            hybrid = hybrid and (hyb != 0 or alpha != 0)
            # 参考态和跃迁项分别沿用 Fock 和 A 的交换积分。
            reference_exchange, transition_exchange = _nac_exchange_params(
                omega, alpha, hyb, davidson=td.davidson,
            )
            same_exchange = reference_exchange == transition_exchange
            # 与解析梯度共用 XTDA 的开关，使矩阵求解和导数使用同一设置。
            has_excited_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
            delta_a = has_excited_pair and td._should_use_delta_a(
                mf, td.ctx, enabled=td.use_delta_a,
            )
            if delta_a:
                core, opened, virtual = slice(nc), slice(nc, nc + no), slice(nc + no, None)
                open_dm = coeff[:, opened] @ coeff[:, opened].T * 0.5
                spin_fock = coeff.T @ mf.get_k(mol, open_dm) @ coeff

        results = {}
        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            if i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            gamma = td.transition_density_matrix(state_f=i, state_i=j)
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

                # fl、fr、ft 分别是二阶 XC 核对 D_L、D_R、T_ao 的收缩。
                # vxc 来自参考态 XC 势，kxc 是三阶 XC 核与 D_L、D_R 的混合收缩。
                # 各 AO 数组的 [:, 0] 存矩阵值，[:, 1:] 存三个方向的单侧 AO 中心导数。
                fl, fr, ft, vxc, kxc = _contract_mixed_xc_kernel(
                    mf, spin_coeff, occ, left_ao, right_ao, t_ao, xctype,
                )
                # 对 S = L、R，给 f_xc[D_S] 的 AO 矩阵值加总电荷 J，减同自旋 K_hyb。
                # V_S^sigma = C^T (f_xc[D_S]^sigma + J[D_S^alpha + D_S^beta]
                #                         - K_hyb[D_S^sigma]) C，供 Q 的左右轨道偏导使用。
                vl, vr = (
                    coeff.T @ _transition_potential(
                        mf, fx[:, 0], dm, transition_exchange if hybrid else None, with_j=True,
                    ) @ coeff
                    for fx, dm in ((fl, left_ao), (fr, right_ao))
                )
                # Q[p,q] 对轨道列 p 沿轨道列 q 的方向求导。
                # Fock 项来自轨道变换 T F 和密度响应 n C^T (G[T_ao] + K_xc) C。
                matrix_q = t @ fock + occ[:, :, None] * (
                    coeff.T @ (response(t_ao) + kxc[:, 0]) @ coeff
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
            z_ao, w = _roks_multipliers(q, coeff, occ, fock, response, nc, no)
            # 两个不同的激发态之间，弛豫密度还包含 Fock 权重 T_ao / gap。
            relaxed = z_ao if i == 0 else z_ao + t_ao / gap
            # \mathrm{fz}[\tau,0,\mu,\nu]=\sum_{g,y}u_Z^{\tau y}(g)B_{\mu\nu}^y(g).
            # \mathrm{fz}[\tau,k+1,\mu,\nu]=\sum_{g,y}u_Z^{\tau y}(g)\, \partial_k^{(1)}B_{\mu\nu}^y(g).
            # u_Z^{\tau y}(g)=w_g\sum_{\sigma,x}B_Z^{\sigma x}(g)f_{xy}^{\sigma\tau}(g)，
            # B_Z^{\sigma x}(g)=\sum_{\lambda\eta}(Z_{\mathrm{AO}}^\sigma)_{\lambda\eta}B_{\lambda\eta}^x(g).
            fz, _, ground_xc, _ = _contract_xc_kernel(
                tdro, mf.xc, z_ao, with_vxc=not i, with_kxc=False,
                max_memory=mf.max_memory,
            )
            if i:
                density_xc = fz[:, 1:] + (ft[:, 1:] + kxc[:, 1:]) / gap
            else:
                density_xc, vxc = fz[:, 1:], ground_xc

            # get_ovlp 给出左侧导数。gamma 用右侧导数，W 用左右两侧之和。
            metric = coeff @ (gamma.T - 2 * w) @ coeff.T
            relaxed_charge = relaxed.sum(axis=0)
            j_left, j_right = reference_charge[None], relaxed_charge[None]
            k_left, k_right = reference_spin_density, relaxed
            if i:
                j_left = np.stack((reference_charge, left_ao.sum(axis=0) / gap))
                j_right = np.stack((relaxed_charge, right_ao.sum(axis=0)))

            # 固定各密度对的 AO 矩阵元，只对两电子积分求核导数。
            # d_J = J^xi(P_ch, P_rel_ch) + J^xi(D_L_ch / gap, D_R_ch)，后项只在 i > 0 时加入。
            de = _contract_eri(mf_grad, rows_by_atom, j_left, j_right)
            if hybrid:
                # SC 的跃迁交换对两个同自旋块分别收缩，基态态对只含参考态项。
                if i:
                    transition_left, transition_right = left_ao / gap, right_ao
                    if same_exchange:
                        k_left = np.concatenate((k_left, transition_left))
                        k_right = np.concatenate((k_right, transition_right))
                de -= _contract_eri(mf_grad, rows_by_atom, k_left, k_right, reference_exchange)
                if i and not same_exchange:
                    de -= _contract_eri(
                        mf_grad, rows_by_atom, transition_left, transition_right, transition_exchange,
                    )
            if i and delta_a:
                # 加上 ΔA 的全程交换积分导数 K_full^xi(D_O, D_delta)，D_delta 已包含 1/gap。
                de += _contract_eri(mf_grad, rows_by_atom, open_dm[None], delta_dm[None], (0, 1, 1))

            de += _contract_one_electron(
                hcore_deriv, s1, rows_by_atom, metric, reference_spin_density,
                relaxed, vxc, density_xc,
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
