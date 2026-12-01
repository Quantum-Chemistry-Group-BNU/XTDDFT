"""Analytic derivative couplings for molecular CPU ROKS/ROHF XSF-TDA-down.

注释中的式号对应 xsftda_analytic_nac.pdf。ξ = R[A,k] 是原子 A 的第 k 个笛卡尔坐标。
"""

import numpy as np
from pyscf import lib, scf

from ..base import _get_hf_mo_fock, _get_jk, _get_mo_fock, _is_gpu_mf, mf_info
from ..grad._backend import validate_gradient_backend
from ..grad.gradient_roks_sc import _RO2U, _contract_xc_kernel
from ..xsf_tda_down import XSF_TDA_down
from ...utils.hxc_part import _xc_response_params
from ...utils.nac_tools import (
    _contract_eri, _contract_mixed_sf_xc, _contract_one_electron,
    _contract_xc_derivative, _nac_exchange_params, _roks_multipliers, _sym, _transition_potential,
)
from .nac import _check_solution, _state_pairs


_FULL_EXCHANGE = (0.0, 1.0, 1.0)


def _hf_response(mf, density):
    """式 (34) 的 𝒢_HF^σ[Y] = J_0[Y^α + Y^β] - K_0[Y^σ]，输入为两自旋 AO 矩阵。"""
    j, k = _get_jk(mf, density, hermi=1, batch=True)
    return np.asarray(j).sum(axis=0) - np.asarray(k)


def _delta_weights(td, left, right):
    """用固定的左右振幅收缩有限自旋表，得到式 (16) 的 U^σ、j_BD、k_BD。

    振幅按空穴行、粒子列存放。U^σ 乘全程 HF Fock，j、k 是按 CV、CO、OV、OO
    排列的 4×4 有符号积分系数。f^s = (f^β - f^α)/2 的权重按 ±1/2 分给两自旋。
    """
    j, k = np.zeros((2, 4, 4))
    weights = np.zeros((2, td.nc + td.no + td.nv, td.nc + td.no + td.nv))
    if td.fglobal == 0 or (td.SA == 0 and td.davidson):
        return weights, j, k

    # The dense solver retains the diagonal-block correction with Si=1e10 for SA=0.
    spin = td.no / 2 if td.SA else 1e10
    denominator = 2 * spin - 1
    core, opened, virtual = slice(td.nc), slice(td.nc, td.nc + td.no), slice(td.nc + td.no, None)
    lcv, lco, lov, loo = left
    rcv, rco, rov, roo = right
    alpha, beta = weights
    fs = np.zeros_like(alpha)
    fs[core, core] = rcv @ lcv.T / spin + 2 * (rco @ lco.T) / denominator
    fs[virtual, virtual] = lcv.T @ rcv / spin + 2 * (lov.T @ rov) / denominator
    cv, co, ov, oo = range(4)
    # CO and OV diagonal-block ERIs put each excitation into one Coulomb pair.
    j[co, co] = j[ov, ov] = -1 / denominator

    if td.SA > 1:
        b = np.sqrt((2 * spin + 1) / (2 * spin)) - 1
        beta[virtual, opened] = b * (lcv.T @ rco + rcv.T @ lco)
        alpha[opened, core] = -b * (rov @ lcv.T + lov @ rcv.T)
        j[co, ov] = j[ov, co] = 1 / denominator
        k[cv, co] = k[co, cv] = k[cv, ov] = k[ov, cv] = -b
        k[co, ov] = k[ov, co] = -1 / denominator

    if td.SA > 2 and td.foo != 0:
        c = np.sqrt((2 * spin + 1) / denominator)
        e = np.sqrt(2 * spin / denominator) - 1
        d = 1 / np.sqrt(2 * spin * denominator)
        # These trace terms vanish for the traceless OO embedding, up to roundoff.
        tr_l, tr_r = np.trace(loo), np.trace(roo)
        fs[core, virtual] = td.foo * c / spin * (lcv * tr_r + rcv * tr_l)
        alpha[core, opened] = -td.foo * e * (lco @ roo.T + rco @ loo.T)
        beta[core, opened] = td.foo * d * (lco * tr_r + rco * tr_l)
        beta[virtual, opened] += td.foo * e * (lov.T @ roo + rov.T @ loo)
        alpha[virtual, opened] = -td.foo * d * (lov.T * tr_r + rov.T * tr_l)
        k[cv, oo] = k[oo, cv] = -td.foo * (c - 1)
        k[co, oo] = k[oo, co] = k[ov, oo] = k[oo, ov] = -td.foo * e

    alpha -= fs / 2
    beta += fs / 2
    return td.fglobal * _sym(weights), td.fglobal * j, td.fglobal * k


def _block_amplitudes(td, state, nmo):
    """按式 (2) 展开求解空间的列向量，返回四块振幅和补零后的四个 MO 方阵。"""
    blocks = td._state_analysis_blocks(state - 1)
    core, opened, virtual = slice(td.nc), slice(td.nc, td.nc + td.no), slice(td.nc + td.no, None)
    matrices = np.zeros((4, nmo, nmo))
    for matrix, amplitude, (holes, particles) in zip(
        matrices, blocks, ((core, virtual), (core, opened), (opened, virtual), (opened, opened))
    ):
        matrix[holes, particles] = amplitude
    return blocks, matrices


def _delta_q(mf, coeff, occ, hf_fock, hf_weight, hf_ao, j, k, left, right, left_ao, right_ao):
    """式 (34) 的 𝒬^ΔA[p,q] = 𝒟_pq 𝓜_Δ，对 MO 列 p 求导并投影到列 q。

    固定几何、占据、左右振幅和修正系数。第一部分微分全程 HF Fock，第二部分
    微分独立 ERI 的四个 MO 系数。vl、vr 是转置存放的分块势：
    𝒰_X,B = Σ_D (j_BD J_0[D_X,D] + k_BD K_0[D_X,D])，再由 AO 投影到 MO。
    """
    q = 2 * (hf_weight @ hf_fock + occ[:, :, None] * (
        coeff.T @ _hf_response(mf, hf_ao) @ coeff
    )).sum(axis=0)
    density = np.concatenate((left_ao, right_ao))
    vj, vk = _get_jk(mf, density, hermi=0, batch=True)
    potential = np.einsum("uv,vij->uij", j, vj[:4]) + np.einsum("uv,vij->uij", k, vk[:4])
    vl = coeff.T @ potential @ coeff
    potential = np.einsum("uv,vij->uij", j, vj[4:]) + np.einsum("uv,vij->uij", k, vk[4:])
    vr = coeff.T @ potential @ coeff
    q += (left @ vr.transpose(0, 2, 1) + left.transpose(0, 2, 1) @ vr
          + right @ vl.transpose(0, 2, 1) + right.transpose(0, 2, 1) @ vl).sum(axis=0)
    return q


class AnalyticNAC(lib.StreamObject):
    """Fixed-grid spin-flip-down derivative couplings in bohr^-1.

    Run td.kernel() before constructing AnalyticNAC(td, pairs). State
    labels start at 1 for XSF-TDA roots and 0 denotes the reference.
    Supported references are real molecular CPU ROKS and conventional
    ROHF. Finite-spin roots use the traceless OO projection.
    """

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        validate_gradient_backend(mf)
        if not isinstance(td, XSF_TDA_down) or _is_gpu_mf(mf) or not isinstance(mf, scf.rohf.ROHF):
            raise NotImplementedError("Analytic NAC requires molecular CPU ROKS/ROHF XSF-TDA-down")
        self.base = td
        self.mol = mf.mol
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
        energies, vectors = np.asarray(td.e), np.asarray(td.v)
        if np.iscomplexobj(vectors) or np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("NAC requires real orbitals and amplitudes")

        has_active_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
        if has_active_pair:
            expected = (td.nc + td.no) * (td.no + td.nv) - int(td.re)
            if vectors.shape[0] != expected:
                raise NotImplementedError("XSF-TDA NAC requires an untruncated excitation space")
            if td.SA > 0 and not td.re:
                raise NotImplementedError("Finite-spin XSF-TDA NAC requires td.kernel(remove=True)")

            _, occ, spin_coeff = mf_info(mf)
            coeff = spin_coeff[0]
            nc, no = td.nc, td.no
            expected_occ = np.arange(coeff.shape[1]) < np.array([nc + no, nc])[:, None]
            if not np.array_equal(occ, expected_occ):
                raise ValueError("XSF-TDA NAC requires MOs ordered as closed, open, virtual")

            # 式 (10) 的参考 Fock 按 F^σ = C^T F_AO^σ C 回到 MO 基，两自旋共用 C。
            fock = np.asarray(_get_mo_fock(mf, spin_coeff, occ))
            mf_grad = mf.nuc_grad_method()
            # 式 (46) 的 ḣ 含 AO 和核势中心的位移，式 (44) 的 s1 只微分左侧 AO。
            hcore_deriv = mf_grad.hcore_generator(mol)
            s1 = mf_grad.get_ovlp(mol)
            rows_by_atom = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]

            # 式 (9) 的 D^σ = C n^σ C^T；Hartree 用 D^ch = D^α + D^β。
            reference_spin_density = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)
            reference_charge = reference_spin_density.sum(axis=0)
            if hasattr(mf, "_numint"):
                if mf.do_nlc():
                    raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")
                xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)
                # 式 (25) 的 𝒢[Y] 对参考密度求 Fock 响应。与 XC 核导数共用 mf.grids。
                # 配置 second_grids 时显式选回参考格点。
                grid_options = {"grids": mf.grids} if getattr(mf, "second_grids", None) is not None else {}
                response = mf.gen_response(spin_coeff, occ, hermi=1, **grid_options)
                tdro = _RO2U(self, mf)
            else:
                xctype, hybrid, (omega, alpha, hyb) = "HF", True, _FULL_EXCHANGE

                def response(density):
                    return _hf_response(mf, density)

            # §6.3 分别沿用参考 Fock 和激发矩阵 A 的交换积分表示，保留各自的 RI 度量。
            reference_exchange, transition_exchange = _nac_exchange_params(
                omega, alpha, hyb, davidson=td.davidson, dense_omega_tol=1e-10,
            )
            hf_fock = None
            if td.fglobal and (td.SA or not td.davidson):
                # 式 (16) 的有限自旋权重乘同组轨道上的全程 HF Fock f^σ。
                hf_fock = np.asarray(_get_hf_mo_fock(mf, spin_coeff, occ))

        results = {}
        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            # 参考态与 SF-down 态的自旋投影不同。实归一态的对角耦合也为零。
            if i == 0 or i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            # 式 (2) 的 Δ_IJ = ω_J - ω_I，式 (7) 的 γ 求和了两自旋。
            gap = energies[j - 1] - energies[i - 1]
            if gap == 0:
                raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
            gamma = td.transition_density_matrix(state_f=i, state_i=j)
            # 式 (21) 的第一项为轨道连接权重 γ[q,p]。
            q = gamma.T

            nmo = coeff.shape[1]
            left_blocks, left_by_block = _block_amplitudes(td, i, nmo)
            right_blocks, right_by_block = _block_amplitudes(td, j, nmo)
            left, right = left_by_block.sum(axis=0), right_by_block.sum(axis=0)
            left_t, right_t = left.T, right.T
            left_ao_by_block = coeff @ left_by_block @ coeff.T
            right_ao_by_block = coeff @ right_by_block @ coeff.T
            left_ao, right_ao = left_ao_by_block.sum(axis=0), right_ao_by_block.sum(axis=0)
            # 式 (14) 的基础 Fock 权重由未加自旋适配系数的 L、R 构造，α 为空穴，β 为粒子。
            # T_AO^σ = C T^σ C^T，形状从 (2,nmo,nmo) 变为 (2,nao,nao)。
            t = _sym(np.stack((-right @ left_t, left_t @ right)))
            t_ao = coeff @ t @ coeff.T

            # 式 (35) 固定格点与 AO 积，分别对跃迁密度和参考密度求横向 XC 偏导。
            # fl[0]、fr[0] 为 𝒜_X[μ,ν] = Σ_g,z,z′ w_g B^z[μ,ν] 𝒦_zz′ ρ_X,z′，X=L,R。
            # kxc[σ,0] = 𝒥_⊥^σ = Σ_g,z,z′,y w_g ρ_L,z ρ_R,z′ 𝒦′_zz′,σy B^y。
            # 𝒦′_zz′,σy = ∂𝒦_zz′/∂ρ_y^σ。式 (56) 的 1:4 槽用单侧 AO 中心导数 b 替换 B。
            fl, fr, kxc = _contract_mixed_sf_xc(td, spin_coeff, occ, left_ao, right_ao, xctype)
            # 式 (36) 的 V_X = C^T (𝒜_X - K_hyb[D_X]) C。源码的跃迁矩阵按空穴行存放，
            # 所以 vl、vr 存 V_L^T、V_R^T。对 D_L 求导乘 V_R，对 D_R 求导乘 V_L。
            vl, vr = (
                coeff.T @ _transition_potential(
                    mf, fx[0], dm, transition_exchange if hybrid else None,
                ) @ coeff
                for fx, dm in ((fl, left_ao), (fr, right_ao))
            )
            # 式 (38) 求 𝓜_A 的基础部分对 MO 列 p 的偏导并投影到列 q。
            # 第一行求 (T^σ F^σ)_pq + n_p^σ [C^T (𝒢^σ[T_AO] + 𝒥_⊥^σ) C]_pq。
            matrix_q = t @ fock + occ[:, :, None] * (
                coeff.T @ (response(t_ao) + kxc[:, 0]) @ coeff
            )
            # 两侧轨道系数各贡献一次。第二行对 D_L、D_R 各自的两个 MO 系数求导。
            matrix_q = 2 * matrix_q.sum(axis=0)
            matrix_q += left @ vr.T + left_t @ vr + right @ vl.T + right_t @ vl
            # 式 (34) 的有限自旋轨道偏导加到基础项上，复用 U、j、k 计算显式核导数。
            if hf_fock is not None:
                hf_weight, j_weights, k_weights = _delta_weights(td, left_blocks, right_blocks)
                hf_ao = coeff @ hf_weight @ coeff.T
                matrix_q += _delta_q(
                    mf, coeff, occ, hf_fock, hf_weight, hf_ao, j_weights, k_weights,
                    left_by_block, right_by_block, left_ao_by_block, right_ao_by_block,
                )
            # 式 (21) 的 Q[p,q] = γ[q,p] + (𝒬^0 + 𝒬^ΔA)[p,q] / Δ_IJ。
            q = q + matrix_q / gap
            # 式 (40)–(42) 在 VC、VO、OC 块解 HZ = (Q - Q^T)，再对称回代 W。
            # 同一态对的分自旋 AO 权重 Z^{S,σ} 和 MO 乘子 W 用于全部核坐标。
            z_ao, w = _roks_multipliers(q, coeff, occ, fock, response, nc, no)
            # 式 (45) 的 P_rel^σ = Z^{S,σ} + T_AO^σ / Δ_IJ。
            relaxed = z_ao + t_ao / gap

            # 式 (52) 对参考 XC 势矩阵元 V^σ[μ,ν] 求 ∂_ξ，固定 D^σ、P_rel 和格点。
            # 式 (53)–(54) 展开 AO 积与格点势的乘积法则：
            # vxc[σ,k,μ,ν] = Σ_g,z w_g v_z^σ b^{z,k}_{μν}，和 P_rel^σ 收缩；
            # f_rel[τ,k,μ,ν] = Σ_g,y u_rel,y^τ b^{y,k}_{μν}，和 D^τ 收缩。
            # u_rel,y^τ = w_g Σ_σ,z ρ_rel,z^σ f_zy^{στ}，ρ_rel,z^σ = Σ_μν P_rel^σ[μ,ν] B^z_{μν}。
            # v、f 在参考密度处求值，k=1,2,3 对应 x、y、z。ROHF 的两项均为零。
            if xctype == "HF":
                f_rel = vxc = np.zeros_like(kxc)
            else:
                f_rel, _, vxc, _ = _contract_xc_kernel(
                    tdro, mf.xc, relaxed, with_vxc=True, with_kxc=False,
                    max_memory=mf.max_memory,
                )
            # 式 (58) 合并两种乘参考密度导数的权重：𝓕_den^L = 𝓕_rel^L + 𝒥_⊥^L / Δ_IJ。
            density_xc = f_rel[:, 1:] + kxc[:, 1:] / gap

            # 式 (44) 中 γ^T 把右侧重叠导数换成 s1，2W 合并正交约束的两侧。
            metric = coeff @ (gamma.T - 2 * w) @ coeff.T
            relaxed_charge = relaxed.sum(axis=0)
            j_left, j_right = reference_charge[None], relaxed_charge[None]
            k_left, k_right = reference_spin_density, relaxed
            # 式 (59) 的 d_J 和 d_K 对 AO 积分求 ∂_ξ，固定参考、弛豫和跃迁密度。
            # J 用总电荷，参考交换分自旋，跃迁交换乘 1/Δ_IJ。主基的四侧见式 (49)。
            de = _contract_eri(mf_grad, rows_by_atom, j_left, j_right)
            if hybrid:
                transition_left, transition_right = left_ao[None] / gap, right_ao[None]
                de -= _contract_eri(mf_grad, rows_by_atom, k_left, k_right, reference_exchange)
                de -= _contract_eri(
                    mf_grad, rows_by_atom, transition_left, transition_right, transition_exchange,
                )

            # 式 (60) 加入 d_h、d_S 及两个格点收缩。
            # 2Σ_{σ,μ∈A,ν} [P_rel^σ[μ,ν] vxc[σ,k,μ,ν] + D^σ[μ,ν] 𝓕_den^L[σ,k,μ,ν]]。
            # 式 (50)–(51) 中 B 是未求导的 AO 积，b 只微分左 AO 中心，2 合并左右两侧。
            de += _contract_one_electron(
                hcore_deriv, s1, rows_by_atom, metric, reference_spin_density,
                relaxed, vxc, density_xc,
            )
            # 式 (57) 收缩式 (55) 的前两项，核位移微分 ρ_L 配 fr，微分 ρ_R 配 fl。
            # d_⊥,LR = (2 / Δ_IJ) Σ_{μ∈A,ν} [sym(D_R)[μ,ν] fl[k,μ,ν] + sym(D_L)[μ,ν] fr[k,μ,ν]]。
            left_sym, right_sym = _sym(left_ao)[None], _sym(right_ao)[None]
            de += (
                _contract_xc_derivative(fl[None, 1:], right_sym, rows_by_atom)
                + _contract_xc_derivative(fr[None, 1:], left_sym, rows_by_atom)
            ) / gap

            # 固定 C、振幅和表系数，只对修正项 h、J_0、K_0 的 AO 积分求 ∂_ξ。
            # 式 (59) 以 P_f^σ = U_AO^σ / Δ_IJ 乘全程 HF Fock 的核导数。
            if hf_fock is not None:
                hf_charge = hf_ao.sum(axis=0)
                de += np.asarray([np.einsum("xpq,pq->x", hcore_deriv(a), hf_charge)
                                  for a in range(mol.natm)]) / gap
                de += _contract_eri(mf_grad, rows_by_atom, reference_charge[None], hf_charge[None] / gap)
                de -= _contract_eri(mf_grad, rows_by_atom, reference_spin_density, hf_ao / gap, _FULL_EXCHANGE)
                # 式 (48) 的独立 ERI 项以 j_BD、k_BD 的非零分块系数乘全程积分导数。
                for weights, exchange in ((j_weights, None), (k_weights, _FULL_EXCHANGE)):
                    x, y = np.nonzero(weights)
                    if x.size:
                        de += _contract_eri(
                            mf_grad, rows_by_atom,
                            left_ao_by_block[x] * (weights[x, y] / gap)[:, None, None],
                            right_ao_by_block[y], exchange,
                        )
            # 式 (60) 的完整 NAC，形状为 (natm, 3)，单位为 bohr^-1。
            results[i, j] = de

        # 实正交态满足 d_JI = -d_IJ，按请求的态对返回。
        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
