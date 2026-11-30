"""Analytic nonadiabatic couplings for molecular CPU ROKS XTDA."""

import numpy as np
from pyscf import lib
from pyscf.grad import tdrks as tdrks_grad
from scipy.sparse.linalg import LinearOperator, gmres

from ..base import _get_mo_fock, _is_gpu_mf, mf_info
from ..grad import _reference_family
from ..grad._backend import cpu_df_get_jk, validate_gradient_backend
from ..grad.gradient_roks_sc import SC_gradient, _RO2U, _contract_xc_kernel
from ..xtda import XTDA, _st2so
from ...utils.hxc_part import _add_spin_conserving_jk
from .nac import _check_solution, _state_pairs


def _sym(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) * 0.5


def _spin_amplitudes(td, i, j):
    """Embed two ST vectors as spin-resolved virtual-by-occupied matrices."""
    nc, no, nv = td.nc, td.no, td.nv
    ni = nc + no
    so = _st2so(td.v[:, [i - 1, j - 1]], nc, no, nv).T
    # _split_vectors 接收工作顺序，beta 的 CO/CV 按占据轨道交错。
    alpha, beta = td._split_vectors(so[:, np.argsort(td.order)], td.ctx)
    x = np.zeros((2, 2, ni + nv, ni + nv))
    x[:, 0, ni:, :ni] = alpha.transpose(0, 2, 1)
    x[:, 1, nc:, :nc] = beta.transpose(0, 2, 1)
    return x


def _contract_mixed_xc_kernel(mf, spin_coeff, occ, left, right, fock_density):
    """Return the AO tensors fl, fr, ft, vxc and mixed kxc in one grid pass."""
    mol, ni = mf.mol, mf._numint
    xctype = ni._xc_type(mf.xc)
    nao = spin_coeff.shape[1]
    result = tuple(np.zeros((2, 4, nao, nao)) for _ in range(5))
    if xctype == "HF":
        return result

    eval_mat = {
        "LDA": tdrks_grad._lda_eval_mat_,
        "GGA": tdrks_grad._gga_eval_mat_,
        "MGGA": tdrks_grad._mgga_eval_mat_,
    }.get(xctype)
    if eval_mat is None or mf.do_nlc():
        raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")

    # 与 ROKS 梯度一致，先取跃迁密度的对称部分，再计算格点密度。
    densities = (_sym(left), _sym(right), fock_density)
    shls_slice, ao_loc = (0, mol.nbas), mol.ao_loc_nr()
    ao_deriv = 1 if xctype == "LDA" else 2
    for ao, mask, weight, _ in ni.block_loop(mol, mf.grids, nao, ao_deriv, mf.max_memory):
        ao_value = ao[0] if xctype == "LDA" else ao
        rho = np.asarray([
            ni.eval_rho2(mol, ao_value, coeff, occupation, mask, xctype, with_lapl=False)
            for coeff, occupation in zip(spin_coeff, occ)
        ])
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
                eval_mat(mol, matrices[spin], ao, field[spin], mask, shls_slice, ao_loc)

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


def _contract_eri(mf_grad, rows_by_atom, left, right, exchange=None):
    r"""固定 AO 矩阵系数，求库仑或交换积分收缩的核坐标导数。

    left[n] 和 right[n] 是第 n 对 AO 矩阵 U_n、V_n。
    两个输入的形状均为 (n_pair, nao, nao)，输出 result[A, k] 为所有
    密度对在核坐标 xi = R[A,k] 上的贡献之和，形状为 (natm, 3)。

    exchange=None 时，库仑分支计算
    \sum_{n,\mu\nu\lambda\eta} (U_n)_{\mu\nu}(V_n)_{\lambda\eta}
        \partial_\xi (\mu\nu|\lambda\eta)_{\mathrm{full}}。
    传入 (omega, alpha, hyb) 时，交换分支改用积分排列
    (\mu\lambda|\nu\eta)，全程项乘 hyb，程分离项乘 alpha - hyb。
    程分离项在 omega 非零时加入。偏导只作用于积分。

    get_j 和 get_k 返回积分中第一个 AO 的中心导数，rows_by_atom[A]
    选出属于原子 A 的 AO 行。J 分支先将 U_n、V_n 对称化，因而每对
    积分指标内的两个 AO 导数可以合并为两倍的单侧导数。get_j 按
    [left, right] 计算，J'[U_n] 与 V_n 收缩，J'[V_n] 与 U_n 收缩，
    所以权重按 [2*right, 2*left] 排列。K 分支用原矩阵与转置矩阵
    分别收缩，计入四个 AO 中心的导数。密度拟合时再加辅助基响应。
    """
    fitted = getattr(mf_grad.base, "with_df", None) is not None
    if fitted:
        mf_grad.auxbasis_response = True
    count = len(left)
    indices = np.arange(count)
    if exchange is None:
        left, right = _sym(left), _sym(right)
        derivative = mf_grad.get_j(dm=np.concatenate((left, right)), hermi=0)
        weights = np.concatenate((right, left)) * 2
        aux_left = indices
    else:
        left_t, right_t = left.swapaxes(-1, -2), right.swapaxes(-1, -2)
        dm = np.concatenate((left, right, left_t, right_t))
        omega, alpha, hyb = exchange
        if fitted:
            derivative = cpu_df_get_jk(mf_grad, dm, hyb, alpha, omega, with_j=False)[1]
        else:
            derivative = hyb * mf_grad.get_k(dm=dm, hermi=0)
            if omega != 0 and alpha != hyb:
                derivative += (alpha - hyb) * mf_grad.get_k(dm=dm, hermi=0, omega=omega)
        weights = np.concatenate((right, left, right_t, left_t))
        # DF exchange weights contract the first density in trace order.
        aux_left = indices + 2 * count

    result = np.asarray([
        np.einsum("sxpq,spq->x", derivative[:, :, rows], weights[:, rows])
        for rows in rows_by_atom
    ])
    if fitted:
        aux_right = indices + count
        result += (derivative.aux[aux_left, aux_right]
                   + derivative.aux[aux_right, aux_left]).sum(axis=0)
    return result


def _roks_multipliers(q, coeff, occ, fock, response, nc, no):
    """Solve the VC/VO/OC equation and back-substitute the symmetric W."""
    ni = nc + no
    core, opened, virtual = slice(nc), slice(nc, ni), slice(ni, None)
    blocks = ((virtual, core), (virtual, opened), (opened, core))
    nv = coeff.shape[1] - ni

    def pack(matrix):
        return np.concatenate([matrix[r, c].ravel() for r, c in blocks])

    def projected_fock(vector):
        vc, vo, oc = np.split(vector, [nv * nc, nv * ni])
        z = np.zeros_like(fock)
        z[:, virtual, core] = vc.reshape(nv, nc)
        z[0, virtual, opened] = vo.reshape(nv, no)
        z[1, opened, core] = oc.reshape(no, nc)
        z = _sym(z)
        z_ao = coeff @ z @ coeff.T
        z_q = 2 * (z @ fock + occ[:, :, None] * (coeff.T @ response(z_ao) @ coeff))
        return z_ao, z_q.sum(axis=0)

    def matvec(vector):
        _, z_q = projected_fock(vector)
        # 用 qp 方程减去 pq 方程，消去对称的 W。
        return pack(z_q.T - z_q)

    rhs = pack(q - q.T)
    if not rhs.size or not np.any(rhs):
        return np.zeros((2, coeff.shape[0], coeff.shape[0])), _sym(q) * 0.5

    energies = fock.diagonal(axis1=1, axis2=2)
    gaps = energies[:, :, None] - energies[:, None, :]
    occupations = occ[:, None, :] - occ[:, :, None]
    diagonal = pack((gaps * occupations).sum(axis=0))
    diagonal = np.where(abs(diagonal) < 1e-8, np.copysign(1e-8, diagonal), diagonal)
    shape = (rhs.size, rhs.size)
    z, info = gmres(
        LinearOperator(shape, matvec=matvec, dtype=rhs.dtype), rhs,
        M=LinearOperator(shape, matvec=lambda v: v / diagonal, dtype=rhs.dtype),
        rtol=SC_gradient.cphf_conv_tol, maxiter=SC_gradient.cphf_max_cycle,
    )
    if info != 0:
        raise RuntimeError(f"Z-vector GMRES failed: info={info}")
    z_ao, z_q = projected_fock(z)
    return z_ao, _sym(q + z_q) * 0.5


class AnalyticNAC(lib.StreamObject):
    """ROKS XTDA derivative couplings in bohr^-1.

    After td.kernel(), call AnalyticNAC(td, pairs).kernel(). State 0 denotes
    the reference determinant. XC derivatives follow the fixed-grid ROKS
    gradient convention. Set use_delta_a on XTDA before td.kernel() to control
    the Delta A correction in both the excitation matrix and its derivative.
    """

    def __init__(self, td, pairs=(0, 1)):
        validate_gradient_backend(td.mf)
        if not isinstance(td, XTDA) or _is_gpu_mf(td.mf) or _reference_family(td.mf) != "roks":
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
        if np.iscomplexobj(td.v) or np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("NAC currently requires real orbitals and amplitudes")
        _, occ, spin_coeff = mf_info(mf)
        coeff = spin_coeff[0]
        nc, no = td.nc, td.no
        core, opened, virtual = slice(nc), slice(nc, nc + no), slice(nc + no, None)
        fock = np.asarray(_get_mo_fock(mf, spin_coeff, occ))
        # \(\partial h_{\mu\nu}/\partial R_{A,k}\)
        mf_grad = mf.nuc_grad_method()
        hcore_deriv = mf_grad.hcore_generator(mol)
        s1 = mf_grad.get_ovlp(mol)
        # 每个原子对应哪些 AO 行
        rows_by_atom = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]
        reference_spin_density = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)  # 参考态 AO 自旋分辨密度
        response = mf.gen_response(spin_coeff, occ, hermi=1)
        tdro = _RO2U(self, mf)
        xc_options = dict(max_memory=mf.max_memory)
        omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, mol.spin)
        hybrid = hyb != 0 or alpha != 0
        has_excited_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
        # 与解析梯度共用 XTDA 的开关，使矩阵求解和导数使用同一设置。
        delta_a = has_excited_pair and td._should_use_delta_a(
            mf, td.ctx, enabled=td.use_delta_a,
        )
        if delta_a:
            open_dm = coeff[:, opened] @ coeff[:, opened].T * 0.5
            # F_S
            spin_fock = coeff.T @ mf.get_k(mol, open_dm) @ coeff
        results = {}

        for pair_i, pair_j in pairs:
            i, j = sorted((int(pair_i), int(pair_j)))
            if (i, j) in results:
                continue
            if i == j:
                results[i, j] = np.zeros((mol.natm, 3))
                continue

            gamma = td.transition_density_matrix(i, j)
            # 基态到激发态的 Q 只来自轨道重叠项，指标顺序是 gamma[q,p]。
            q = gamma.T.copy()
            if i:
                # 求Q部分的导数
                gap = td.e[j - 1] - td.e[i - 1]
                if gap == 0:
                    raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
                left, right = _spin_amplitudes(td, i, j)
                left_t, right_t = left.swapaxes(-1, -2), right.swapaxes(-1, -2)
                # 虚轨道 Fock 项为正，占据轨道 Fock 项为负。
                t = _sym(left @ right_t - left_t @ right)
                left_ao, right_ao = coeff @ left @ coeff.T, coeff @ right @ coeff.T
                t_ao = coeff @ t @ coeff.T
                # fl、fr、ft 分别是二阶 XC 核对 D_L、D_R、T_ao 的收缩。
                # vxc 来自参考态 XC 势，kxc 是三阶 XC 核与 D_L、D_R 的混合收缩。
                # 各 AO 数组的 [:, 0] 存矩阵值，[:, 1:] 存三个方向的单侧 AO 中心导数。
                fl, fr, ft, vxc, kxc = _contract_mixed_xc_kernel(
                    mf, spin_coeff, occ, left_ao, right_ao, t_ao,
                )
                # 对 S = L、R，给 f_xc[D_S] 的 AO 矩阵值加总电荷 J，减同自旋 K_hyb。
                # V_S^sigma = C^T (f_xc[D_S]^sigma + J[D_S^alpha + D_S^beta]
                #                         - K_hyb[D_S^sigma]) C，供 Q 的左右轨道偏导使用。
                vl, vr = (
                    coeff.T @ _add_spin_conserving_jk(
                        mf, fx[:, 0], dm, hybrid, hyb, omega, alpha, 0,
                    ) @ coeff
                    for fx, dm in ((fl, left_ao), (fr, right_ao))
                )
                # D_pq = sum_mu C[mu,q] * partial/partial C[mu,p]，以下按自旋保留偏导。
                # Fock 的 AO 到 MO 变换给出 2 (T F)[p,q]，其中 T_ao = C T C^T。
                # 参考密度项为 2 n[p] (C^T (G[T_ao] + K_xc) C)[p,q]。
                # G[T_ao] 是 Fock 的密度响应，K_xc = k_xc[D_L, D_R] 是混合三阶核收缩。
                matrix_q = 2 * (t @ fock + occ[:, :, None] * (
                    coeff.T @ (response(t_ao) + kxc[:, 0]) @ coeff
                ))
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
                # B[mu,nu,x] = B[nu,mu,x]，格点密度只取 D_sym = (D + D^T) / 2。
                left_sym, right_sym = _sym(left_ao), _sym(right_ao)

            # 重叠和矩阵项已合进同一个 Q，每个态对只求解一次轨道响应。
            z_ao, w = _roks_multipliers(q, coeff, occ, fock, response, nc, no)
            # 两个不同的激发态之间，弛豫密度还包含 Fock 权重 T_ao / gap。
            relaxed = z_ao if i == 0 else z_ao + t_ao / gap
            # \mathrm{fz}[\tau,0,\mu,\nu]=\sum_{g,y}u_Z^{\tau y}(g)B_{\mu\nu}^y(g).
            # \mathrm{fz}[\tau,k+1,\mu,\nu]=\sum_{g,y}u_Z^{\tau y}(g)\, \partial_k^{(1)}B_{\mu\nu}^y(g).
            # u_Z^{\tau y}(g)=w_g\sum_{\sigma,x}B_Z^{\sigma x}(g)f_{xy}^{\sigma\tau}(g)，
            # B_Z^{\sigma x}(g)=\sum_{\lambda\eta}(Z_{\mathrm{AO}}^\sigma)_{\lambda\eta}B_{\lambda\eta}^x(g).
            fz, _, ground_xc, _ = _contract_xc_kernel(
                tdro, mf.xc, z_ao, with_vxc=not i, with_kxc=False, **xc_options,
            )
            if i:
                density_xc = fz[:, 1:] + (ft[:, 1:] + kxc[:, 1:]) / gap
            else:
                density_xc, vxc = fz[:, 1:], ground_xc

            # get_ovlp 给出左侧导数。gamma 用右侧导数，W 用左右两侧之和。
            metric = coeff @ (gamma.T - 2 * w) @ coeff.T
            relaxed_charge = relaxed.sum(axis=0)
            j_left, j_right = [reference_spin_density.sum(axis=0)], [relaxed_charge]
            k_left, k_right = list(reference_spin_density), list(relaxed)
            if i:
                j_left.append(left_ao.sum(axis=0) / gap)
                j_right.append(right_ao.sum(axis=0))
                k_left.extend(left_ao / gap)
                k_right.extend(right_ao)

            # 固定各密度对的 AO 矩阵元，只对两电子积分求核导数。
            # d_J = J^xi(P_ch, P_rel_ch) + J^xi(D_L_ch / gap, D_R_ch)，后项只在 i > 0 时加入。
            de = _contract_eri(mf_grad, rows_by_atom, np.asarray(j_left), np.asarray(j_right))
            if hybrid:
                # 扣除同自旋的混合交换导数，各密度对按 (omega, alpha, hyb) 加权。
                # d_K = sum_sigma [K_hyb^xi(P^sigma, P_rel^sigma)
                #                         + K_hyb^xi(D_L^sigma / gap, D_R^sigma)]。
                de -= _contract_eri(mf_grad, rows_by_atom, np.asarray(k_left),
                                    np.asarray(k_right), (omega, alpha, hyb))
            if i and delta_a:
                # 加上 ΔA 的全程交换积分导数 K_full^xi(D_O, D_delta)，D_delta 已包含 1/gap。
                de += _contract_eri(mf_grad, rows_by_atom, open_dm[None], delta_dm[None], (0, 1, 1))

            # 单侧 AO 导数只取当前原子的 AO 行，einsum 中 x 是笛卡尔方向。
            for atom, rows in enumerate(rows_by_atom):
                # d_h = sum_{mu,nu} h^xi[mu,nu] P_rel_ch[mu,nu]，hcore_deriv 已给出完整导数。
                de[atom] += np.einsum("xpq,pq->x", hcore_deriv(atom), relaxed_charge)
                # d_S 用左侧 AO 重叠导数乘 metric = C (gamma^T - 2 W) C^T。
                de[atom] += np.einsum("xpq,pq->x", s1[:, rows], metric[rows])
                # d_xc,outer 对 XC 势矩阵外侧的 AO 求导，权重为 relaxed = P_rel。
                # vxc[sigma,k+1,mu,nu] = sum_{g,y} w_g v_y^sigma(g) ∂_k^(1) B[mu,nu,y](g)。
                # P_rel 对称，单侧 AO 导数乘 2 就计入两侧。
                de[atom] += 2 * np.einsum("sxpq,spq->x", vxc[:, 1:, rows], relaxed[:, rows])
                # d_xc,rho 来自参考格点密度的变化，density_xc 已合并相应的单侧导数通道。
                # 激发态对用 fz[:, 1:] + (ft[:, 1:] + kxc[:, 1:]) / gap。
                # 它乘参考态 AO 密度 P，因子 2 合并 P 所乘的两个 AO 的导数。
                de[atom] += 2 * np.einsum("sxpq,spq->x", density_xc[:, :, rows], reference_spin_density[:, rows])
                if i:
                    # d_xc,LR 来自 M_xc/gap 中对 B_L 和 B_R 分别求导。
                    # fl 配 right_sym，对右侧 B_R 求导。fr 配 left_sym，对左侧 B_L 求导。
                    # 交换 mu、nu 后，sum D * ∂B = 2 sum D_sym * ∂_left B，故乘 2 / gap。
                    de[atom] += 2 / gap * (
                        np.einsum("sxpq,spq->x", fl[:, 1:, rows], right_sym[:, rows])
                        + np.einsum("sxpq,spq->x", fr[:, 1:, rows], left_sym[:, rows])
                    )
            results[i, j] = de

        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
