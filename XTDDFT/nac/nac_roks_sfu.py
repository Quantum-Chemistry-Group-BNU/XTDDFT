"""Analytic nonadiabatic couplings for molecular CPU ROKS SF-TDA-up."""

import numpy as np
from pyscf import lib

from ..base import _get_mo_fock, _is_gpu_mf, mf_info
from ..grad import _reference_family
from ..grad._backend import validate_gradient_backend
from ..grad.gradient_roks_sc import _RO2U, _contract_xc_kernel
from ..sf_tda_up import SF_TDA_up
from ...utils.backend import _asnumpy
from ...utils.hxc_part import _xc_response_params
from ...utils.nac_tools import (
    _contract_eri, _contract_mixed_sf_xc, _contract_one_electron,
    _contract_xc_derivative, _nac_exchange_params, _roks_multipliers, _sym, _transition_potential,
)
from .nac import _check_solution, _state_pairs


def _spin_amplitudes(td, vectors, i, j):
    """将 PDF 的 L_{ai}、R_{ai} 按源码的 (i,a) 顺序嵌入 MO 方阵。

    i 表示 β 空穴，a 表示 α 粒子。式 (17) 前的 D_X = C X̂ C^T
    在 PDF 中把粒子放在行上，源码的 left_ao、right_ao 对应 D_X^T。
    """
    nc, no, nv = td.nc, td.no, td.nv
    nmo = nc + no + nv
    core, virtual = slice(nc), slice(nc + no, None)
    left, right = np.zeros((2, nmo, nmo))
    left[core, virtual] = vectors[:, i - 1].reshape(nc, nv)
    right[core, virtual] = vectors[:, j - 1].reshape(nc, nv)
    return left, right


class AnalyticNAC(lib.StreamObject):
    """Fixed-grid ROKS SF-TDA-up derivative couplings in bohr^-1.

    After td.kernel(), call AnalyticNAC(td, pairs).kernel(). State 0 denotes
    the ROKS reference. Positive labels select the converged SF-up roots
    starting at 1. Reference-to-SF-up couplings vanish by spin selection.
    """

    def __init__(self, td, pairs=(0, 1)):
        validate_gradient_backend(td.mf)
        if (
            not isinstance(td, SF_TDA_up)
            or _is_gpu_mf(td.mf)
            or _reference_family(td.mf) != "roks"
        ):
            raise NotImplementedError("Analytic NAC requires molecular CPU ROKS/SF-TDA-up")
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

        has_active_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
        if has_active_pair and mf.do_nlc():
            raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")
        if has_active_pair:
            _, occ, spin_coeff = mf_info(mf)
            coeff = spin_coeff[0]
            nc, no = td.nc, td.no
            # 式 (11)–(13) 中 F^σ = C^T F_AO^σ C，α、β 共用 C。
            fock = np.asarray(_get_mo_fock(mf, spin_coeff, occ))

            mf_grad = mf.nuc_grad_method()
            # hcore_deriv(A)[k,μ,ν] 含 AO 与核势中心的导数，对应式 (45) 的 ḣ。
            # s1[k,μ,ν] 只微分左 AO，对应 §4.1 的 s^L，按 AO 行选择原子 A。
            hcore_deriv = mf_grad.hcore_generator(mol)
            s1 = mf_grad.get_ovlp(mol)
            rows_by_atom = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]

            # 式 (12) 的 D^σ_{μν} = Σ_p C_{μp} n_p^σ C_{νp}，D^ch = D^α + D^β。
            reference_spin_density = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)
            reference_charge = reference_spin_density.sum(axis=0)
            # 式 (29) 的 𝒢^σ[Y] 以分自旋 AO 矩阵 Y 为输入。
            # 返回 J_0[Y^α + Y^β] - K_hyb[Y^σ] 加上纵向 XC 核对 Y 的收缩。
            # 保持 second_grids 为 None，使轨道响应和 XC 导数共用 mf.grids。
            response = mf.gen_response(spin_coeff, occ, hermi=1)
            tdro = _RO2U(self, mf)

            xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)
            hybrid = hybrid and (hyb != 0 or alpha != 0)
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
            # 自旋选择定则使参考态与 SF-up 态的耦合为零。
            if i == 0 or i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            transition = td.transition_density_matrix(state_f=i, state_i=j)
            nmo = coeff.shape[1]
            # 式 (3) 的 γ^α[V,V] = L R^T，γ^β[C,C] = -R^T L，此处 L、R 按 PDF 的 (a,i) 排列。
            gamma_spin = np.stack((transition[:nmo, :nmo], transition[nmo:, nmo:]))
            gamma = gamma_spin.sum(axis=0)
            # 轨道重叠项对 Q[p,q] 的贡献为 gamma[q,p]。
            q = gamma.T

            gap = energies[j - 1] - energies[i - 1]
            if gap == 0:
                raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
            left, right = _spin_amplitudes(td, vectors, i, j)
            left_t, right_t = left.swapaxes(-1, -2), right.swapaxes(-1, -2)
            left_ao, right_ao = coeff @ left @ coeff.T, coeff @ right @ coeff.T
            # §2.4 的 T^σ = sym(γ^σ)，与 F^σ 分别收缩。α 取粒子块，β 取空穴块。
            t = _sym(gamma_spin)
            # T_AO^σ = C T^σ C^T，前面的自旋轴保持为 2。
            t_ao = coeff @ t @ coeff.T

            # 推导 PDF 式 (36) 的横向 XC 势和式 (37) 前的参考密度权重。
            # fl[0, μ, ν] = Σ_{g,z,z'} w_g B^z_{μν} 𝒦_{zz'} ρ_{L,z'}
            # fr[0, μ, ν] = Σ_{g,z,z'} w_g B^z_{μν} 𝒦_{zz'} ρ_{R,z'}
            # kxc[σ, 0, μ, ν] = (𝒥^σ_⊥)_{μν}
            #                  = Σ_{g,z,z',y} w_g ρ_{L,z} ρ_{R,z'} 𝒦'_{zz',σy} B^y_{μν}
            # 𝒦'_{zz',σy} = ∂𝒦_{zz'}/∂ρ^σ_y，所有格点量在 g 处取值。
            # 按式 (48) 用单侧 AO 中心导数 b 替换 B，1:4 槽供式 (52)–(54) 收缩。
            # fl 由左跃迁密度生成，乘右侧导数。fr 由右跃迁密度生成，乘左侧导数。
            fl, fr, kxc = _contract_mixed_sf_xc(
                td, spin_coeff, occ, left_ao, right_ao, xctype,
            )
            # PDF 式 (36) 对 X = L, R 先在 AO 基中组合横向 XC 和交换。
            # (𝒱_X)_{μν} = Σ_{g,z,z'} w_g B^z_{μν} 𝒦_{zz'} ρ_{X,z'} - K_hyb[D_X]_{μν}
            # 再投影到 MO 基得到 V_X = C^T 𝒱_X C。
            # 源码的跃迁矩阵采用空穴在行、粒子在列，因此 vl、vr 存 V_L^T、V_R^T。
            vl, vr = (
                coeff.T @ _transition_potential(
                    mf, fx[0], dm, transition_exchange if hybrid else None,
                ) @ coeff
                for fx, dm in ((fl, left_ao), (fr, right_ao))
            )
            # PDF 式 (38) 的 matrix_q[p,q] = 𝒬_pq = 𝒟_pq 𝓜_A。
            # 𝒟_pq 对轨道列 p 求导，并沿轨道列 q 投影。
            # 第一行先按自旋 σ 算 (T^σ F^σ)_{pq}
            #   + n^σ_p [C^T (𝒢^σ[T_AO] + 𝒥^σ_⊥) C]_{pq}。
            # response(t_ao) 给出 𝒢^σ[T_AO]，kxc[:, 0] 给出 𝒥^σ_⊥。
            matrix_q = t @ fock + occ[:, :, None] * (
                coeff.T @ (response(t_ao) + kxc[:, 0]) @ coeff
            )
            # 两侧轨道系数各贡献一次，对应式 (38) 第一行的 2Σ_σ。
            matrix_q = 2 * matrix_q.sum(axis=0)
            # 式 (38) 第二行来自对 D_L 和 D_R 各自的两个轨道系数求导。
            # 对 D_L 求导乘 V_R，对 D_R 求导乘 V_L。
            # 源码把振幅和势同时转置存放，同一侧的两项在和式中互换。
            matrix_q += (
                left @ vr.swapaxes(-1, -2) + left_t @ vr
                + right @ vl.swapaxes(-1, -2) + right_t @ vl
            )
            # PDF 式 (23) 给出 Q^{IJ,orb}_{pq} = γ^{IJ}_{qp} + 𝒬_pq / Δ_IJ。
            q = q + matrix_q / gap

            # PDF 式 (41)–(42) 在 VC、VO、OC 三块上解 HZ = (q - q^T)。
            # (HZ)_{pq} = G_{qp}[Z] - G_{pq}[Z]，相减消去对称的 W。
            # z_ao 存分自旋的对称 AO 权重 Z^{S,σ}，w 由式 (40) 对称回代。
            # W = sym(q + G[Z]) / 2，同一态对的 Z、W 用于所有核坐标。
            z_ao, w = _roks_multipliers(q, coeff, occ, fock, response, nc, no)
            # 式 (44) 合并两项 Fock 导数权重，P_rel^σ = Z^{S,σ} + T_AO^σ / Δ_IJ。
            relaxed = z_ao + t_ao / gap

            # 式 (49) 求参考 XC 势矩阵元 V^σ_{μν} 对核坐标 R[A,k] 的显式偏导。
            # 固定 D^σ、P_rel^σ、格点坐标和权重。AO 中心移动使 B 和格点参考密度变化。
            # 式 (50) 分别收缩外侧 AO 积的导数 v·Ḃ 和核位移经参考密度传给格点势的变化 B·f·ρ̇。
            # ρ^σ_{rel,z} = Σ_{μν} (P_rel^σ)_{μν} B^z_{μν}，
            # u^τ_{rel,y} = w_g Σ_{σ,z} ρ^σ_{rel,z} f^{στ}_{zy}。v、f 在参考密度处求值。
            # vxc[σ,k,μ,ν] = Σ_{g,z} w_g v_z^σ b^{z,k}_{μν}，随后与 P_rel^σ 收缩。
            # f_rel[τ,k,μ,ν] = Σ_{g,y} u^τ_{rel,y} b^{y,k}_{μν}，随后与 D^τ 收缩。
            # 上述 k=1,2,3 对应 x、y、z。式 (51) 按原子选 AO 行并合并两侧。
            f_rel, _, vxc, _ = _contract_xc_kernel(
                tdro, mf.xc, relaxed, with_vxc=True, with_kxc=False,
                max_memory=mf.max_memory,
            )
            # 式 (52) 第三项也乘参考密度导数，按式 (53) 合并两个权重。
            # density_xc = 𝓕_rel^L + 𝒥_⊥^L / Δ_IJ，后续只与 D^σ 收缩一次。
            density_xc = f_rel[:, 1:] + kxc[:, 1:] / gap

            # 式 (43a) 的 d_S^ξ 用 s1 的原子 AO 行与 M_S^AO = C(γ^T - 2W)C^T 收缩。
            # s1 是左侧导数，γ 转置对应其右侧导数，2W 合并正交约束的左右两侧。
            metric = coeff @ (gamma.T - 2 * w) @ coeff.T
            # 式 (44) 的 P_rel^ch = Σ_σ P_rel^σ。J 用总电荷，参考交换保留自旋。
            relaxed_charge = relaxed.sum(axis=0)
            j_left, j_right = reference_charge[None], relaxed_charge[None]
            k_left, k_right = reference_spin_density, relaxed

            # 式 (46) 的 d_J^ξ = Σ_{μν} (P_rel^ch)_{μν} J^ξ[D^ch]_{μν}，用式 (47a) 计算。
            # 固定 AO 密度矩阵，对两电子积分求核导数。翻转自旋的跃迁电荷迹为零。
            de = _contract_eri(mf_grad, rows_by_atom, j_left, j_right)
            if hybrid:
                # 式 (47) 依次扣除参考交换 (D^σ, P_rel^σ) 和跃迁交换 (D_L/Δ_IJ, D_R)。
                # 式 (47b) 用 U、V 及其转置归并四个 AO 导数位置。
                # 两组密度对使用同一交换算符时可合批，否则分别收缩。
                transition_left, transition_right = left_ao[None] / gap, right_ao[None]
                if same_exchange:
                    k_left = np.concatenate((k_left, transition_left))
                    k_right = np.concatenate((k_right, transition_right))
                de -= _contract_eri(mf_grad, rows_by_atom, k_left, k_right, reference_exchange)
                if not same_exchange:
                    de -= _contract_eri(
                        mf_grad, rows_by_atom, transition_left, transition_right, transition_exchange,
                    )

            # 按式 (55) 加入 d_h^ξ、d_S^ξ 及两个格点收缩。
            # 格点项为 2Σ_{σ,μ∈A,ν} [(P_rel^σ)_{μν} vxc[σ,k,μ,ν]
            #                         + D^σ_{μν} density_xc[σ,k-1,μ,ν]]，k=1,2,3。
            de += _contract_one_electron(
                hcore_deriv, s1, rows_by_atom, metric, reference_spin_density,
                relaxed, vxc, density_xc,
            )
            # 式 (54) 收缩式 (52) 的前两项。微分 ρ_L 配 fr，微分 ρ_R 配 fl。
            # d_{⊥,LR}^ξ = (2/Δ_IJ) Σ_{μ∈A,ν} [sym(D_R)_{μν} fl[k,μ,ν]
            #                                  + sym(D_L)_{μν} fr[k,μ,ν]]。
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
