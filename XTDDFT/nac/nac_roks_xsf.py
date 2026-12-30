"""Analytic derivative couplings for molecular ROKS/ROHF XSF-TDA-down.

注释中的式号对应 xsftda_analytic_nac.pdf。ξ = R[A,k] 是原子 A 的第 k 个笛卡尔坐标。
"""

import numpy as np

from ..base import _get_jk, mf_info
from ..xsf_tda_down import XSF_TDA_down
from ..grad._backend import df_transition, is_gpu_mf
from ...utils.backend import _asnumpy, xp
from ...utils.hxc_part import b88_excitation_fock
from ...utils.nac_tools import (
    _AnalyticNAC, _NACXCCache, _contract_eri_terms, _contract_mixed_sf_xc, _contract_one_electron,
    _contract_xc_derivative, _df_response_dm, _nac_integrals, _nac_scf,
    _nac_exchange_params, _nac_reference_response, _nac_xc_kernel,
    _roks_multipliers, _sf_exchange_dms, _sf_exchange_terms, _sym, _transition_potential,
)
from .nac import _check_solution, _state_pairs


_FULL_EXCHANGE = (0.0, 1.0, 1.0)


def _hf_response(mf, density):
    """式 (34) 的 𝒢_HF^σ[Y] = J_0[Y^α + Y^β] - K_0[Y^σ]，输入为两自旋 AO 矩阵。"""
    j, k = _get_jk(mf, _df_response_dm(mf, density), hermi=1, batch=True)
    return j.sum(axis=0) - k


def _delta_weights(td, left, right):
    """用固定的左右振幅收缩有限自旋表，得到式 (16) 的 U^σ、j_BD、k_BD。

    振幅按空穴行、粒子列存放。U^σ 乘全程 HF Fock，j、k 是按 CV、CO、OV、OO
    排列的 4×4 有符号积分系数。f^s = (f^β - f^α)/2 的权重按 ±1/2 分给两自旋。
    """
    j, k = np.zeros((2, 4, 4))
    weights = np.zeros((2, td.nc + td.no + td.nv, td.nc + td.no + td.nv))
    if td.fglobal == 0 or td.SA == 0:
        return weights, j, k

    spin = td.no / 2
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


def _block_slices(td):
    core, opened, virtual = slice(td.nc), slice(td.nc, td.nc + td.no), slice(td.nc + td.no, None)
    return (core, virtual), (core, opened), (opened, virtual), (opened, opened)


def _block_amplitudes(td, state, nmo):
    """按式 (2) 展开求解空间的列向量，返回四块振幅和补零后的四个 MO 方阵。"""
    blocks = td._state_analysis_blocks(state - 1)
    matrices = np.zeros((4, nmo, nmo))
    for matrix, amplitude, (holes, particles) in zip(matrices, blocks, _block_slices(td)):
        matrix[holes, particles] = amplitude
    return blocks, xp.asarray(matrices)


def _delta_q(mf, coeff, occ, hf_fock, hf_weight, hf_ao, j, k, left, right, left_ao, right_ao):
    """式 (34) 的 𝒬^ΔA[p,q] = 𝒟_pq 𝓜_Δ，对 MO 列 p 求导并投影到列 q。

    固定几何、占据、左右振幅和修正系数。第一部分微分全程 HF Fock，第二部分
    微分独立 ERI 的四个 MO 系数。vl、vr 是转置存放的分块势：
    𝒰_X,B = Σ_D (j_BD J_0[D_X,D] + k_BD K_0[D_X,D])，再由 AO 投影到 MO。
    """
    q = 2 * (hf_weight @ hf_fock + occ[:, :, None] * (
        coeff.T @ _hf_response(mf, hf_ao) @ coeff
    )).sum(axis=0)
    density = xp.concatenate((left_ao, right_ao))
    vj, vk = _get_jk(mf, density, hermi=0, batch=True)
    j, k = xp.asarray(j), xp.asarray(k)
    potential = xp.einsum("uv,vij->uij", j, vj[:4]) + xp.einsum("uv,vij->uij", k, vk[:4])
    vl = coeff.T @ potential @ coeff
    potential = xp.einsum("uv,vij->uij", j, vj[4:]) + xp.einsum("uv,vij->uij", k, vk[4:])
    vr = coeff.T @ potential @ coeff
    q += (left @ vr.transpose(0, 2, 1) + left.transpose(0, 2, 1) @ vr
          + right @ vl.transpose(0, 2, 1) + right.transpose(0, 2, 1) @ vl).sum(axis=0)
    return q


class AnalyticNAC(_AnalyticNAC):
    """Fixed-grid spin-flip-down derivative couplings in bohr^-1.

    Run td.kernel() before constructing AnalyticNAC(td, pairs). State
    labels start at 1 for XSF-TDA roots and 0 denotes the reference.
    Supported references are real molecular ROKS and conventional
    ROHF. Finite-spin roots use the traceless OO projection.
    """

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        scf = _nac_scf(mf)
        if not isinstance(td, XSF_TDA_down) or not isinstance(mf, scf.rohf.ROHF):
            raise NotImplementedError("Analytic NAC requires molecular ROKS/ROHF XSF-TDA-down")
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

            # 式 (10) 的参考 Fock 按 F^σ = C^T F_AO^σ C 回到 MO 基，两自旋共用 C。
            direct = is_gpu_mf(mf) and getattr(mf, "with_df", None) is None
            fock = xp.asarray(td._get_fock_mo())

            mf_grad, hcore_overlap, rows_by_atom = integrals(mf)

            # 式 (9) 的 D^σ = C n^σ C^T；Hartree 用 D^ch = D^α + D^β。
            reference_spin_density = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)
            reference_charge = reference_spin_density.sum(axis=0)
            # 式 (25) 的 𝒢[Y] 对参考密度求 Fock 响应。
            response, tdro, (xctype, hybrid, omega, alpha, hyb) = _nac_reference_response(
                self, mf, spin_coeff, occ,
            )
            xc_cache = _NACXCCache(mf, pairs)

            # §6.3 分别沿用参考 Fock 和激发矩阵 A 的交换积分表示，保留各自的 RI 度量。
            reference_exchange, transition_exchange = _nac_exchange_params(
                omega, alpha, hyb, davidson=td.davidson, dense_omega_tol=1e-10,
            )
            hf_fock = None
            if td.fglobal and td.SA:
                # 式 (16) 的有限自旋权重乘同组轨道上的全程 HF Fock f^σ。
                hf_fock = xp.asarray(td._get_hf_fock_mo())

        results = {}
        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            # 参考态与 SF-down 态的自旋投影不同。实归一态的对角耦合也为零。
            if i == 0 or i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            gamma = xp.asarray(td.transition_density_matrix(state_f=i, state_i=j))
            # 式 (21) 的第一项为轨道连接权重 γ[q,p]。
            q = gamma.T
            nmo = coeff.shape[1]

            # 式 (2) 的 Δ_IJ = ω_J - ω_I，式 (7) 的 γ 求和了两自旋。
            gap = energies[j - 1] - energies[i - 1]
            if gap == 0:
                raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
            left_blocks, left_by_block = _block_amplitudes(td, i, nmo)
            right_blocks, right_by_block = _block_amplitudes(td, j, nmo)
            left, right = left_by_block.sum(axis=0), right_by_block.sum(axis=0)
            left_t, right_t = left.T, right.T
            left_ao_by_block = coeff @ left_by_block @ coeff.T
            right_ao_by_block = coeff @ right_by_block @ coeff.T
            left_ao, right_ao = left_ao_by_block.sum(axis=0), right_ao_by_block.sum(axis=0)
            # 式 (14) 的基础 Fock 权重由未加自旋适配系数的 L、R 构造，α 为空穴，β 为粒子。
            # T_AO^σ = C T^σ C^T，形状从 (2,nmo,nmo) 变为 (2,nao,nao)。
            t = _sym(xp.stack((-right @ left_t, left_t @ right)))
            t_ao = coeff @ t @ coeff.T

            # 式 (30a) 把式 (35) 的三个横向 XC 密度偏导积成 AO 权重。
            # fl[0]、fr[0] 为 𝒜_X[μ,ν] = Σ_g,z,z′ w_g B^z[μ,ν] 𝒦_zz′ ρ_X,z′，X=L,R。
            # kxc[σ,0] = 𝒥_⊥^σ = Σ_g,z,z′,y w_g ρ_L,z ρ_R,z′ 𝒦′_zz′,σy B^y。
            # 𝒦′_zz′,σy = ∂𝒦_zz′/∂ρ_y^σ。式 (56) 的 1:4 槽用单侧 AO 中心导数 b 替换 B。
            fl, fr, kxc = _contract_mixed_sf_xc(
                td, spin_coeff, occ, left_ao, right_ao, xctype, xc_cache, parallel=True, joint=joint,
            )
            # 式 (36) 的 V_X = C^T (𝒜_X - K_hyb[D_X]) C。源码的跃迁矩阵按空穴行存放，
            # 所以 vl、vr 存 V_L^T、V_R^T。对 D_L 求导乘 V_R，对 D_R 求导乘 V_L。
            k_reference = reference_spin_density
            if hybrid and not omega:
                k_reference, left_ao, right_ao = _sf_exchange_dms(
                    td, coeff, reference_spin_density, left, right, left_ao, right_ao,
                )
            vl, vr = (
                coeff.T @ _transition_potential(
                    mf, fx[0], dm, transition_exchange if hybrid else None,
                ) @ coeff
                for fx, dm in ((fl, left_ao), (fr, right_ao))
            )
            # 式 (38) 求 𝓜_A 的基础部分对 MO 列 p 的偏导并投影到列 q。
            # 基础 Fock 取式 (26a)，横向 XC 的参考密度项取式 (30b) 第二行。
            # 第一行求 (T^σ F^σ)_pq + n_p^σ [C^T (𝒢^σ[T_AO] + 𝒥_⊥^σ) C]_pq。
            # Δf[T] 与横向核的密度导数共用收缩，Z 方程左端仍用原参考态。
            exc_fock, delta_v1, delta_ft = b88_excitation_fock(td, fock, t_ao)
            if delta_ft is not None:
                kxc = kxc + delta_ft
            matrix_q = t @ exc_fock + occ[:, :, None] * (
                coeff.T @ (response(t_ao) + kxc[:, 0]) @ coeff
            )
            # 乘 2 合并对称权重下参考密度与 Fock 变换各自的两侧导数。
            matrix_q = 2 * matrix_q.sum(axis=0)
            # 式 (30b) 的四个跃迁项使用含交换的 V_L、V_R 后并入式 (38)。
            matrix_q += left @ vr.T + left_t @ vr + right @ vl.T + right_t @ vl
            # 式 (34) 的有限自旋轨道偏导加到基础项上，复用 U、j、k 计算显式核导数。
            if hf_fock is not None:
                hf_weight, j_weights, k_weights = _delta_weights(td, left_blocks, right_blocks)
                hf_weight = xp.asarray(hf_weight)
                hf_ao = coeff @ hf_weight @ coeff.T
                matrix_q += _delta_q(
                    mf, coeff, occ, hf_fock, hf_weight, hf_ao, j_weights, k_weights,
                    left_by_block, right_by_block, left_ao_by_block, right_ao_by_block,
                )
            # 式 (21) 的 Q[p,q] = γ[q,p] + (𝒬^0 + 𝒬^ΔA)[p,q] / Δ_IJ。
            q = q + matrix_q / gap
            # 式 (40)–(42) 在 VC、VO、OC 块解 HZ = (Q - Q^T)，再对称回代 W。
            # 同一态对的分自旋 AO 权重 Z^{S,σ} 和 MO 乘子 W 用于全部核坐标。
            z_ao, w = multipliers(q, coeff, occ, fock, response, nc, no, mf=mf, joint=joint)
            # 式 (45) 的 P_rel^σ = Z^{S,σ} + T_AO^σ / Δ_IJ。
            relaxed = z_ao + t_ao / gap

            # 式 (52) 对参考 XC 势矩阵元 V^σ[μ,ν] 求 ∂_ξ，固定 D^σ、P_rel 和格点。
            # 式 (53)–(54) 展开 AO 积与格点势的乘积法则：
            # vxc[σ,k,μ,ν] = Σ_g,z w_g v_z^σ b^{z,k}_{μν}，和 P_rel^σ 收缩；
            # f_rel[τ,k,μ,ν] = Σ_g,y u_rel,y^τ b^{y,k}_{μν}，和 D^τ 收缩。
            # u_rel,y^τ = w_g Σ_σ,z ρ_rel,z^σ f_zy^{στ}，ρ_rel,z^σ = Σ_μν P_rel^σ[μ,ν] B^z_{μν}。
            # v、f 在参考密度处求值，k=1,2,3 对应 x、y、z。ROHF 的两项均为零。
            f_rel, vxc = _nac_xc_kernel(tdro, mf, relaxed, xc_cache, joint=joint)
            # 式 (58) 合并两种乘参考密度导数的权重：𝓕_den^L = 𝓕_rel^L + 𝒥_⊥^L / Δ_IJ。
            density_xc = f_rel[:, 1:] + kxc[:, 1:] / gap

            # 式 (44) 中 γ^T 把右侧重叠导数换成 s1，2W 合并正交约束的两侧。
            metric = coeff @ (gamma.T - 2 * w) @ coeff.T
            relaxed_charge = relaxed.sum(axis=0)
            j_left, j_right = reference_charge[None], relaxed_charge[None]
            # 式 (59) 的 d_J 和 d_K 对 AO 积分求 ∂_ξ，固定参考、弛豫和跃迁密度。
            # J 用总电荷，参考交换分自旋，跃迁交换乘 1/Δ_IJ。主基的四侧见式 (49)。
            eri_terms = [(j_left, j_right, None, 1.0)]
            if hybrid:
                eri_terms.extend(_sf_exchange_terms(
                    k_reference, relaxed, left_ao, right_ao, gap, reference_exchange, transition_exchange,
                ))

            # 式 (60) 加入 d_h、d_S 及两个格点收缩。
            # 2Σ_{σ,μ∈A,ν} [P_rel^σ[μ,ν] vxc[σ,k,μ,ν] + D^σ[μ,ν] 𝓕_den^L[σ,k,μ,ν]]。
            # 式 (50)–(51) 中 B 是未求导的 AO 积，b 只微分左 AO 中心，2 合并左右两侧。
            # 同一态对的两项对 ḣ 都是线性收缩，合并权重后每个原子只生成一次 ḣ。
            # 单独构造 hcore_charge，避免把这项修正带入上面已组装的 J 项或分自旋 XC 项。
            hcore_charge = relaxed_charge
            if hf_fock is not None:
                hf_charge = hf_ao.sum(axis=0) / gap
                hcore_charge = relaxed_charge + hf_charge
            de = _contract_one_electron(
                hcore_overlap, rows_by_atom, metric, reference_spin_density,
                relaxed, vxc, density_xc, use_etfs=use_etfs, hcore_charge=hcore_charge,
            )
            if delta_v1 is not None:
                de += _contract_xc_derivative(delta_v1, t_ao, rows_by_atom) / gap
            # 式 (57) 收缩式 (55) 的前两项，核位移微分 ρ_L 配 fr，微分 ρ_R 配 fl。
            # d_⊥,LR = (2 / Δ_IJ) Σ_{μ∈A,ν} [sym(D_R)[μ,ν] fl[k,μ,ν] + sym(D_L)[μ,ν] fr[k,μ,ν]]。
            left_sym, right_sym = _sym(left_ao)[None], _sym(right_ao)[None]
            de += (
                _contract_xc_derivative(fl[None, 1:], right_sym, rows_by_atom)
                + _contract_xc_derivative(fr[None, 1:], left_sym, rows_by_atom)
            ) / gap

            # 式 (59) 中的 ḣ 已在上方计入。J_0 用已除过一次 Δ_IJ 的总电荷，
            # K_0 只在同自旋间交换，仍需保留 U_AO^σ / Δ_IJ 的两个自旋分量。
            if hf_fock is not None:
                eri_terms.append((reference_charge[None], hf_charge[None], None, 1.0))
                eri_terms.append((k_reference, hf_ao / gap, _FULL_EXCHANGE, -1.0))
                # 式 (48) 的独立 ERI 项以 j_BD、k_BD 的非零分块系数乘全程积分导数。
                for weights, exchange in ((j_weights, None), (k_weights, _FULL_EXCHANGE)):
                    x, y = np.nonzero(weights)
                    if not x.size:
                        continue
                    if direct:
                        # 固定左块后先线性合并右块，避免为同一左块重复求四中心积分导数。
                        rows = np.unique(x)
                        rhs = xp.asarray(weights[rows]) @ right_ao_by_block.reshape(4, -1)
                        eri_terms.append((left_ao_by_block[rows], rhs.reshape(-1, *left_ao.shape),
                                          exchange, 1.0 / gap))
                        continue
                    if (exchange and is_gpu_mf(mf) and getattr(mf, "with_df", None) is not None
                            and nc and no and td.nv and coeff.dtype == np.double):
                        # 先给 CV、CO、OV、OO 各块附上因子，再按非零权重选取。
                        # 列表保留每块各自的因子和列数，重复的 K 交叉项可直接复用。
                        def factors(ao, mo, indices):
                            blocks = [df_transition(d, coeff[:, h], m[h, p], coeff[:, p])
                                      for d, m, (h, p) in zip(ao, mo, _block_slices(td))]
                            return [blocks[u] for u in indices]

                        lhs = factors(left_ao_by_block, left_by_block, x)
                        rhs = factors(right_ao_by_block, right_by_block, y)
                    else:
                        lhs, rhs = left_ao_by_block[x], right_ao_by_block[y]
                    eri_terms.append((lhs, rhs, exchange, weights[x, y] / gap))
            de += contract_eri(mf_grad, rows_by_atom, eri_terms)
            # 式 (60) 的完整 NAC，形状为 (natm, 3)，单位为 bohr^-1。
            results[i, j] = de

        # 实正交态满足 d_JI = -d_IJ，按请求的态对返回。
        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
