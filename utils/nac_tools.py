"""分子解析 NAC 共用的响应、AO 收缩和乘子求解。

下文式号沿用 sftda_up_analytic_nac.pdf。XSF-TDA 的对应推导见
xsftda_analytic_nac.pdf 式 (35)–(42) 和 (44)–(60)。
UTDA 的分自旋乘子及 AO 收缩见 utda_analytic_nac.pdf 式 (25)–(41)。
p,q 表示 MO，μ,ν,λ,η 表示 AO，
σ,τ 依次表示 α、β，ξ = R[A,k] 表示原子 A 的第 k 个笛卡尔坐标。
核导数在参考构型求值，固定轨道系数、AO 密度权重和积分格点及其权重。
"""

from types import SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.dft import numint2c
from pyscf.grad import rhf as rhf_grad, tdrks as tdrks_grad
from scipy.sparse.linalg import LinearOperator, gmres

from ..XTDDFT.base import _get_j, _get_jk, _get_k, _is_ks_mf
from ..XTDDFT.grad._backend import (
    cpu_df_get_jk, cpu_full_range_jk_derivatives, supports_cpu_full_range_jk_derivatives,
    reference_xc_derivatives,
)
from ..XTDDFT.grad.gradient_roks_sc import SC_gradient, _RO2U, _contract_xc_kernel
from .hxc_part import (
    _alda0_rho_and_denom, _use_short_range_k, _xc_response_params,
    alda0_kernel_values, cpu_tda_gga_eval_mat, gen_response_tda,
    mcfun_eval_xc_adapter_sf, normalize_mcol_grad_shift,
)


def _nac_reference_response(driver, mf, spin_coeff, occ):
    """返回参考 Fock 的密度响应、纵向 XC 所用的视图和泛函参数。"""
    if not _is_ks_mf(mf):
        response = gen_response_tda(mf, spin_coeff, occ, hermi=1)
        return response, None, ("HF", True, 0.0, 0.0, 1.0)

    if mf.do_nlc():
        raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")
    xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)
    hybrid = hybrid and (hyb != 0 or alpha != 0)
    # 参考 Fock 响应和 XC 核导数共用 mf.grids。
    grid_options = {"grids": mf.grids} if getattr(mf, "second_grids", None) is not None else {}
    response = mf.gen_response(spin_coeff, occ, hermi=1, **grid_options)
    tdro = None
    if xctype != "HF":
        if mf.mo_coeff.ndim == 3:
            # UKS 的两套轨道已在参考对象上，XC 核直接使用它们。
            tdro = SimpleNamespace(
                mol=driver.mol, verbose=driver.verbose, stdout=driver.stdout,
                base=SimpleNamespace(_scf=mf),
            )
        else:
            tdro = _RO2U(driver, mf)
    return response, tdro, (xctype, hybrid, omega, alpha, hyb)


class _NACXCCache:
    """复用一次 NAC 计算中固定参考密度处的 XC 导数。"""

    def __init__(self, mf, pairs):
        self.blocks = {}
        distinct = {(min(i, j), max(i, j)) for i, j in pairs if i != j}
        # 只占用一部分剩余内存，给 AO 积分和轨道响应留出空间。
        free_bytes = max(0, int((mf.max_memory - lib.current_memory()[0]) * 1e6))
        self.remaining = free_bytes // 4 if len(distinct) > 1 else 0

    def get(self, key, evaluate):
        if key in self.blocks:
            return self.blocks[key]
        values = evaluate()
        if self.remaining:
            size = sum(value.nbytes for value in values if value is not None)
            if size <= self.remaining:
                self.blocks[key] = values
                self.remaining -= size
        return values


def _nac_xc_kernel(tdro, mf, density, xc_cache, *, with_vxc=True):
    """返回纵向 XC 核与密度的收缩及可选 XC 势，纯 HF 时贡献为零。"""
    if tdro is None:
        fxc = np.zeros((2, 4, *density.shape[-2:]), dtype=density.dtype)
        vxc = np.zeros_like(fxc) if with_vxc else None
        return fxc, vxc
    fxc, _, vxc, _ = _contract_xc_kernel(
        tdro, mf.xc, density, with_vxc=with_vxc, with_kxc=False, max_memory=mf.max_memory,
        xc_cache=xc_cache, with_value=False,
    )
    return fxc, vxc


def _sym(matrix):
    """对末尾两个轨道轴取 sym(M) = (M + M^T) / 2。"""
    return (matrix + matrix.swapaxes(-1, -2)) * 0.5


def _contract_mixed_xc_kernel(mf, spin_coeff, occ, left, right, fock_density, xctype, xc_cache,
                              *, reference_cache=None):
    """在同一次格点循环构造 SC 的 fl、fr、ft、vxc 和 kxc。

    对 Y = D_L、D_R、T_AO，二阶核的收缩权重为
    u_Y[τ,y,g] = w_g Σ_{σ,z} ρ_Y[σ,z,g] f[σ,z,τ,y,g]。
    势使用 w_g v，混合三阶核使用 w_g Σ ρ_L f' ρ_R，f' 对参考密度求偏导。
    fl、fr、vxc 使用四个 AO 槽。只返回 T 和混合核之和的三个导数槽，
    以及混合核的 AO 矩阵值供轨道响应使用。
    见 utda_analytic_nac.pdf 式 (14)、(21)、(40)。
    """
    nao = spin_coeff.shape[1]
    fl, fr, fock_xc, vxc_ao, mixed = (np.zeros((2, 4, nao, nao)) for _ in range(5))
    if xctype == "HF":
        return fl, fr, fock_xc[:, 1:], vxc_ao, mixed[:, 0]

    mol, ni = mf.mol, mf._numint

    def evaluate(rho, block, coords):
        # 与 SC 梯度一样，跳过能量项并按 vxc、fxc、kxc 的顺序取未加权导数。
        # 只有这些参考量可共享，后续收缩用的左右跃迁密度随态对改变。
        key = ("longitudinal", block, mf.xc, xctype, 3)
        return reference_xc_derivatives(
            reference_cache, key, rho,
            lambda: ni.eval_xc_eff(mf.xc, rho, deriv=3, xctype=xctype)[1:], coords=coords,
        )

    densities = (_sym(left), _sym(right), fock_density)
    blocks = _xc_grid_blocks(mf, spin_coeff, occ, xc_cache, "spin_conserving", evaluate)
    for ao_value, mask, weight, (vxc, fxc, kxc), integrate in blocks:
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
        # 对 T 和混合核的单侧中心导数使用相同的 AO 算符。
        fields.append(np.einsum("axg,byg,axbyczg,g->czg", rho_left, rho_right, kxc, weight))
        if xctype == "GGA":
            fields[2] += fields[4]
            for spin in range(2):
                integrate(fock_xc[spin], fields[2][spin], with_value=False)
                integrate(mixed[spin], fields[4][spin], with_derivative=False)
        else:
            for spin in range(2):
                integrate(fock_xc[spin], fields[2][spin])
                integrate(mixed[spin], fields[4][spin])
        for matrix, field in zip((fl, fr, vxc_ao), (fields[0], fields[1], fields[3])):
            for spin in range(2):
                integrate(matrix[spin], field[spin])

    if xctype != "GGA":
        fock_xc[:, 1:] += mixed[:, 1:]
    for matrix in (fl, fr, fock_xc, vxc_ao):
        matrix[:, 1:] *= -1
    return fl, fr, fock_xc[:, 1:], vxc_ao, mixed[:, 0]


def _nac_exchange_params(omega, alpha, hyb, *, davidson, dense_omega_tol=0.0):
    """选择参考态 Fock 和激发态矩阵 A 各自使用的交换积分参数。

    每组 (omega, alpha, hyb) 表示 hyb * K_full + (alpha - hyb) * K_omega。
    omega 为正时 K_omega 取长程积分，为负时取短程积分。
    纯短程形式 (-omega, hyb, 0) 只留下 hyb * K_SR。
    reference_exchange 用于参考态密度与弛豫密度的交换导数。
    transition_exchange 用于左右跃迁势及跃迁密度对的交换导数。
    """
    exchange = (omega, alpha, hyb)
    short_range = (-omega, hyb, 0.0)
    # PySCF 构造参考 Fock 时，对只有短程交换的泛函直接使用短程积分。
    reference_exchange = short_range if omega and alpha == 0 else exchange
    # 只有短程 HF 交换时，dense 用全程减长程，Davidson 直接算短程。
    # 两种写法的 DF 拟合度量不同，求导需沿用构造 A 或计算 A @ X 时的积分。
    omega_tol = 1e-10 if davidson else dense_omega_tol
    transition_exchange = (omega if abs(omega) > omega_tol else 0.0, alpha, hyb)
    if davidson and _use_short_range_k(omega, alpha, hyb):
        transition_exchange = short_range
    return reference_exchange, transition_exchange


def _contract_eri(mf_grad, rows_by_atom, left, right, exchange=None, *, pair_weights=None):
    """展开式 (46)–(47) 中两组固定 AO 矩阵的积分导数收缩。

    left[n] = U、right[n] = V 是第 n 对 AO 矩阵。两输入均为
    (n_pair, nao, nao)。以下给出单对的式子，返回值 (natm, 3) 对 n 求和。

    E_J^ξ(U,V) = Σ_{μνλη} U_{μν} V_{λη} ∂_ξ(μν|λη)_0
    E_K^ξ(U,V) = Σ_{μνλη} U_{μν} V_{λη} ∂_ξ(μλ|νη)_hyb

    exchange=None 取 E_J^ξ，否则取 E_K^ξ。式 (47) 中的交换负号由调用处加。
    记 ⟨M,N⟩_A = Σ_{μ∈A,ν} M_{μν} N_{μν}。get_j、get_k 返回的
    J_k^L[Y]、K_k^L[Y] 由 AO 积分第一个基函数的中心导数构造。
    以 ḋμ 记 -∂_kχ_μ，原子选择由 ⟨·,·⟩_A 中的 μ∈A 完成。

    J_k^L[Y]_{μν} = Σ_{λη} (ḋμ ν|λη)_0 Y_{ηλ}
    K_k^L[Y]_{μν} = Σ_{λη} (ḋμ λ|ην)_hyb Y_{λη}

    J 分支先令 U、V 各自对称化，再用同一积分对内的置换合并两个 AO 导数。
    式 (47a) 的主基贡献为 2⟨V,J_k^L[U]⟩_A + 2⟨U,J_k^L[V]⟩_A。
    K 分支保留矩阵方向，将其余三个导数位置通过积分置换移到第一个 AO。
    式 (47b) 的主基贡献为 ⟨V,K_k^L[U]⟩_A + ⟨U,K_k^L[V]⟩_A
                        + ⟨V^T,K_k^L[U^T]⟩_A + ⟨U^T,K_k^L[V^T]⟩_A。

    DF 使用 B V_DF^(-1) B^T。其中 B_{μν,P} = (μν|P)，V_DF[P,Q] = (P|Q)。
    式 (47c) 对它求导得到 Ḃ V_DF^(-1) B^T + B V_DF^(-1) Ḃ^T
                        - B V_DF^(-1) V̇_DF V_DF^(-1) B^T。
    主基中心导数来自 get_j/get_k 的矩阵值，辅助基与度量导数来自 .aux。
    aux[i,j,A,k] 和 aux[j,i,A,k] 对应辅助基的两侧贡献，都要计入。
    """
    fitted = getattr(mf_grad.base, "with_df", None) is not None
    if fitted:
        mf_grad.auxbasis_response = True
    count = len(left)
    indices = np.arange(count)
    dm, weights = _eri_density_pairs(left, right, exchange is None)
    inputs, inverse = _unique_eri_densities(dm) if fitted or pair_weights is not None else (dm, slice(None))
    if exchange is None:
        derivative = mf_grad.get_j(dm=inputs, hermi=0)
        aux_left = indices
    else:
        omega, alpha, hyb = exchange
        if omega and alpha and hyb == 0:
            # 单一程分离算符只计算对应的导数，并用同一系数缩放辅助基响应。
            vk = mf_grad.get_k(dm=inputs, hermi=0, omega=omega)
            derivative = alpha * np.asarray(vk)
            if fitted:
                derivative = lib.tag_array(derivative, aux=alpha * vk.aux)
        elif fitted:
            derivative = cpu_df_get_jk(mf_grad, inputs, hyb, alpha, omega, with_j=False)[1]
        else:
            derivative = hyb * mf_grad.get_k(dm=inputs, hermi=0)
            if omega != 0 and alpha != hyb:
                derivative += (alpha - hyb) * mf_grad.get_k(dm=inputs, hermi=0, omega=omega)
        # DF 的 .aux 按迹收缩。⟨U,K[V]⟩ = Tr(U^T K[V])，取 (U^T,V) 的批次索引。
        aux_left = indices + 2 * count

    if pair_weights is not None:
        scales = np.asarray(pair_weights)
        weights *= np.tile(scales, len(weights) // count)[:, None, None]
    result = _contract_eri_rows(rows_by_atom, derivative[inverse], weights)
    if fitted:
        aux_right = indices + count
        if not isinstance(inverse, slice):
            # The auxiliary tensor is indexed by pairs of unique input densities.
            indices = np.asarray(inverse)
            aux_left, aux_right = indices[aux_left], indices[aux_right]
        result += (derivative.aux[aux_left, aux_right]
                   + derivative.aux[aux_right, aux_left]).sum(axis=0)
    return result


def _eri_density_pairs(left, right, coulomb):
    if coulomb:
        left, right = _sym(left), _sym(right)
        return np.concatenate((left, right)), 2 * np.concatenate((right, left))
    left_t, right_t = left.swapaxes(-1, -2), right.swapaxes(-1, -2)
    return np.concatenate((left, right, left_t, right_t)), np.concatenate((right, left, right_t, left_t))


def _contract_eri_rows(rows_by_atom, derivative, weights):
    return np.asarray([
        np.einsum("sxpq,spq->x", derivative[:, :, rows], weights[:, rows])
        for rows in rows_by_atom
    ])


def _full_range_eri_terms(mol, rows_by_atom, j_parts, k_parts):
    def pack(parts, coulomb):
        left, right, scale = map(np.concatenate, zip(*parts))
        dm, weights = _eri_density_pairs(left, right, coulomb)
        unique, inverse = _unique_eri_densities(dm)
        weights *= np.tile(scale, 2 if coulomb else 4)[:, None, None]
        return unique, inverse, weights

    j_dm, j_index, j_weights = pack(j_parts, True)
    k_dm, k_index, k_weights = pack(k_parts, False)
    j, k = cpu_full_range_jk_derivatives(mol, j_dm, k_dm)
    return (_contract_eri_rows(rows_by_atom, j[j_index], j_weights)
            + _contract_eri_rows(rows_by_atom, k[k_index], k_weights))


def _unique_eri_densities(dm):
    if dm.nbytes > 16 * 1024**2:
        return dm, slice(None)
    keys, keep, inverse = {}, [], []
    for i, density in enumerate(dm):
        key = density.tobytes()
        if key not in keys:
            keys[key] = len(keep)
            keep.append(i)
        inverse.append(keys[key])
    return (dm[keep], inverse) if len(keep) < len(dm) else (dm, slice(None))


def _contract_eri_terms(mf_grad, rows_by_atom, terms):
    # Batch weighted AO pairs by integral operator on the conventional path.
    mf = mf_grad.base
    # Keep DF aux response and large conventional batches on the original path.
    available = max(0, (mf.max_memory - lib.current_memory()[0]) * 1e6)
    budget = min(128 * 1024**2, available / 4)
    required = 8 * sum((2 if exchange is None else 4) * left.nbytes
                       for left, _, exchange, _ in terms)
    if getattr(mf, "with_df", None) is not None or required > budget:
        def term(left, right, exchange, scale):
            if np.ndim(scale) == 0:
                return scale * _contract_eri(mf_grad, rows_by_atom, left, right, exchange)
            return _contract_eri(mf_grad, rows_by_atom, left * scale[:, None, None], right, exchange)
        return sum(term(*args) for args in terms)

    groups = {}
    for left, right, exchange, scale in terms:
        scale = np.broadcast_to(scale, (len(left),))
        if exchange is not None and exchange[0] == 0:
            scale = scale * exchange[2]
            exchange = (0., 1., 1.)
        groups.setdefault(exchange, []).append((left, right, scale))
    full_exchange = (0., 1., 1.)
    if (groups.keys() == {None, full_exchange}
            and supports_cpu_full_range_jk_derivatives()
            and getattr(mf_grad.get_j, "__func__", None) is rhf_grad.GradientsBase.get_j
            and getattr(mf_grad.get_k, "__func__", None) is rhf_grad.GradientsBase.get_k):
        return _full_range_eri_terms(mf_grad.mol, rows_by_atom, groups[None], groups[full_exchange])

    result = np.zeros((len(rows_by_atom), 3))
    for exchange, parts in groups.items():
        left, right, scale = zip(*parts)
        result += _contract_eri(
            mf_grad, rows_by_atom, np.concatenate(left), np.concatenate(right), exchange,
            pair_weights=np.concatenate(scale),
        )
    return result


def _roks_multipliers(q, coeff, occ, fock, response, nc, no):
    """按式 (39)–(42) 解 VC、VO、OC 的 Z，再回代 W。

    q[p,q] 存 Q^{IJ,orb}_{pq}，形状为 (nmo, nmo)。occ[σ,p] 存 n_p^σ，
    fock[σ,p,q] 存 F^σ_{pq}。coeff[μ,p] 是两自旋共用的空间 MO 展开系数 C。
    response(Y) 返回参考 Fock 对分自旋 AO 密度变化 Y 的线性响应 𝒢[Y]。

    试探向量依次展开为 Z_VC(a,i)、Z_VO(a,t)、Z_OC(t,i)。
    α、β 共用 Z_VC，α 另取 Z_VO，β 另取 Z_OC。
    各自嵌入 MO 方阵 Z_MO^σ，取 Z_MO^{S,σ} = sym(Z_MO^σ)，再变换为
    Z_AO^{S,σ} = C Z_MO^{S,σ} C^T。式 (39) 的两个外侧 Fock 项相加给出
    Σ_r (Z_MO^σ[p,r] + Z_MO^σ[r,p]) F^σ_{rq} = 2(Z_MO^{S,σ} F^σ)_{pq}。
    式 (27) 中 𝒟_pq D^σ_{μν} = n_p^σ(C_{μq} C_{νp} + C_{μp} C_{νq})，
    与对称的 𝒢^σ[Z_AO^S] 收缩时，两项相同。因此
    G_{pq}[Z] = 2 Σ_σ [(Z_MO^{S,σ} F^σ)_{pq}
                      + n_p^σ [C^T 𝒢^σ[Z_AO^S] C]_{pq}]。

    HZ = pack(G[Z]^T - G[Z])，右端为 pack(Q^{IJ,orb} - (Q^{IJ,orb})^T)。
    pack 依次取 VC、VO、OC 元素。求解后返回 Z_AO^S (2, nao, nao)
    和 W = sym(Q^{IJ,orb} + G[Z]) / 2 (nmo, nmo)。
    """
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
        # 零右端取 Z = 0，式 (40) 回代得到 W = sym(q) / 2。
        return np.zeros((2, coeff.shape[0], coeff.shape[0])), _sym(q) * 0.5

    # 取 H 的 Fock 对角近似 Σ_σ (F^σ_pp - F^σ_qq)(n^σ_q - n^σ_p) 作预条件。
    # 小分母只在预条件器中截断，GMRES 的 HZ 仍由 matvec 给出。
    energies = fock.diagonal(axis1=1, axis2=2)
    gaps = energies[:, :, None] - energies[:, None, :]
    occupations = occ[:, None, :] - occ[:, :, None]
    diagonal = pack((gaps * occupations).sum(axis=0))
    z_ao, z_q = projected_fock(_solve_z_vector(matvec, rhs, diagonal))
    return z_ao, _sym(q + z_q) * 0.5


def _uks_multipliers(q, coeff, occ, fock, response, blocks):
    """解两自旋的占据–虚轨道响应并回代 W，见 UTDA 推导式 (25)–(26)。

    每个 blocks[σ] 是该自旋的 (虚轨道, 占据轨道) 索引。对试探向量 Z，
    G^σ = 2 [sym(Z^σ) F^σ + n^σ C^{σT} 𝒢^σ[Z_AO] C^σ]。
    方程在两个自旋上分别投影 G^T - G，参考 Fock 响应 𝒢 同时依赖两自旋。
    """
    coeff_t = coeff.swapaxes(-1, -2)
    split = blocks[0][0].size * blocks[0][1].size

    def pack(matrix):
        return np.concatenate([matrix[spin][indices].ravel() for spin, indices in enumerate(blocks)])

    def projected_fock(vector):
        z = np.zeros_like(fock)
        for spin, (indices, part) in enumerate(zip(blocks, np.split(vector, [split]))):
            z[spin][indices] = part.reshape(indices[0].size, indices[1].size)
        z = _sym(z)
        z_ao = coeff @ z @ coeff_t
        z_q = 2 * (z @ fock + occ[:, :, None] * (coeff_t @ response(z_ao) @ coeff))
        return z_ao, z_q

    def matvec(vector):
        _, z_q = projected_fock(vector)
        return pack(z_q.swapaxes(-1, -2) - z_q)

    rhs = pack(q - q.swapaxes(-1, -2))
    if not np.any(rhs):
        nao = coeff.shape[1]
        return np.zeros((2, nao, nao)), _sym(q) * 0.5

    # 独立的自旋轨道能隙 F_aa^σ - F_ii^σ 用于 GMRES 预条件。
    energies = fock.diagonal(axis1=1, axis2=2)
    diagonal = pack(energies[:, :, None] - energies[:, None, :])
    z_ao, z_q = projected_fock(_solve_z_vector(matvec, rhs, diagonal))
    return z_ao, _sym(q + z_q) * 0.5


def _solve_z_vector(matvec, rhs, diagonal):
    """求解 H Z = rhs。只截断预条件器中的小能隙。"""
    diagonal = np.where(abs(diagonal) < 1e-8, np.copysign(1e-8, diagonal), diagonal)
    shape = (rhs.size, rhs.size)
    z, info = gmres(
        LinearOperator(shape, matvec=matvec, dtype=rhs.dtype), rhs,
        M=LinearOperator(shape, matvec=lambda v: v / diagonal, dtype=rhs.dtype),
        rtol=SC_gradient.cphf_conv_tol, maxiter=SC_gradient.cphf_max_cycle,
    )
    if info != 0:
        raise RuntimeError(f"Z-vector GMRES failed: info={info}")
    return z


def _xc_grid_blocks(mf, spin_coeff, occ, xc_cache, channel, evaluate, *, density_only=False):
    """按式 (15) 在固定格点上生成参考 XC 导数及 AO 积分器。

    D^σ_{μν} = Σ_p C_{μp} n_p^σ C_{νp}，rho 存 ρ_z^σ(g) = Σ_{μν} D^σ_{μν} B^z_{μν}(g)。
    B^0_{μν} = χ_μ χ_ν，B^j_{μν} = (∂_jχ_μ)χ_ν + χ_μ(∂_jχ_ν)，
    B^kin_{μν} = (1/2) Σ_j (∂_jχ_μ)(∂_jχ_ν)。
    rho 的轴为 (spin, component, grid)，LDA 仅有密度分量并省去 component 轴。

    integrate(matrix, field) 接收含求积权重的 field[z,g]，逐块累加
    matrix[0,μ,ν] += Σ_{g,z} field[z,g] B^z_{μν}(g)。
    matrix[1:4] 在同样的格点收缩中只对第一个 AO 做电子坐标导数。
    调用处对 1:4 取负，得到式 (48) 使用的单侧 AO 中心导数。

    b^{0,k}_{μν} = -(∂_kχ_μ)χ_ν
    b^{j,k}_{μν} = -(∂_k∂_jχ_μ)χ_ν - (∂_kχ_μ)(∂_jχ_ν)
    b^{kin,k}_{μν} = -(1/2) Σ_j (∂_k∂_jχ_μ)(∂_jχ_ν)
    此处 k 是原子位移方向，j 是密度梯度分量。原子 A 的选择在最终收缩时做。
    """
    mol, ni = mf.mol, mf._numint
    xctype = "LDA" if density_only else ni._xc_type(mf.xc)
    eval_mat = {
        "LDA": tdrks_grad._lda_eval_mat_,
        "GGA": cpu_tda_gga_eval_mat,
        "MGGA": tdrks_grad._mgga_eval_mat_,
    }.get(xctype)
    if eval_mat is None or mf.do_nlc():
        raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")

    nao = spin_coeff.shape[1]
    shls_slice, ao_loc = (0, mol.nbas), mol.ao_loc_nr()
    ao_deriv = 1 if xctype == "LDA" else 2
    blocks = ni.block_loop(mol, mf.grids, nao, ao_deriv, mf.max_memory)
    # 梯度和 NAC 各自划分网格。传入实际坐标，防止两个同编号的块对应不同格点。
    for block, (ao, mask, weight, coords) in enumerate(blocks):
        ao_value = ao[0] if xctype == "LDA" else ao

        def reference_xc():
            rho = np.asarray([
                ni.eval_rho2(mol, ao_value, coeff, occupation, mask, xctype, with_lapl=False)
                for coeff, occupation in zip(spin_coeff, occ)
            ])
            return evaluate(rho, block, coords)

        # 先查同一次 NAC 的多态对缓存。命中时连参考密度都无需重算，
        # 未命中才由 evaluate 核对同构型梯度留下的参考块。
        xc = xc_cache.get((channel, block), reference_xc)

        def integrate(matrix, field, **kwargs):
            eval_mat(mol, matrix, ao, field, mask, shls_slice, ao_loc, **kwargs)

        yield ao_value, mask, weight, xc, integrate


def _contract_xc_derivative(xc, density, rows_by_atom):
    """把式 (48) 的单侧 AO 导数收缩成每个原子的完整核导数。

    xc[s,k,μ,ν] 是已做格点求和的单侧中心导数，形状为 (nchannel, 3, nao, nao)。
    density[s,μ,ν] 是相应的对称 AO 矩阵 M^s。s 可为一个跃迁通道或 α、β 两通道。
    ξ = R[A,k]，固定格点与权重。对 B^z_{μν} 的左右 AO 因子分别求导：
    ∂_ξ B^z_{μν} = 1_{μ∈A} b^{z,k}_{μν} + 1_{ν∈A} b^{z,k}_{νμ}。
    第二项交换 μ、ν 后与第一项相同，因为 M^s 对称。
    result[A,k] = 2 Σ_{s,μ∈A,ν} xc[s,k,μ,ν] M^s_{μν}。
    此处的 2 合并两个 AO 中心的导数。
    """
    return 2 * np.asarray([
        np.einsum("sxpq,spq->x", xc[:, :, rows], density[:, rows])
        for rows in rows_by_atom
    ])


def _contract_one_electron(hcore_deriv, s1, rows_by_atom, metric, reference, relaxed,
                          vxc, density_xc, *, use_etfs=False, hcore_charge=None):
    """汇总式 (43a)、(45) 及式 (55) 括号内的两项 XC 收缩。

    relaxed = P_rel^σ，reference = D^σ，metric = C((γ^{IJ})^T - 2W)C^T。
    d_h^ξ = Σ_{μν} ḣ_{μν}(P_rel^ch)_{μν}，默认 P_rel^ch = Σ_σ P_rel^σ，XSF 可传入含修正的 hcore_charge。
    d_S^ξ = Σ_{μ∈A,ν} s^L_{k,μν} metric[μ,ν]，其中 s1[k,μ,ν] = s^L_{k,μν}。

    写 ρ^σ_{rel,z} = Σ_{μν} (P_rel^σ)_{μν} B^z_{μν}。纵向 XC 的两类格点权重为
    w_g v_z^σ 和 u^τ_y(g) = w_g Σ_{σ,z} ρ^σ_{rel,z}(g) f^{στ}_{zy}(g)。
    式 (50) 的 vxc[:,1:] 用第一类权重收缩单侧 AO 导数，结果与 P_rel^σ 配对。
    density_xc 用 u^τ_y 及调用处已合入的混合核导数权重收缩单侧 AO 导数，
    结果与 D^τ 配对。SF-TDA 与 XSF-TDA 均把横向 XC 的参考密度项除以 Δ_IJ
    后合入，分别见 SF-up 的式 (53) 和 XSF-TDA 的式 (58)。
    返回 d_h^ξ + d_S^ξ 和以上两项 XC 贡献，形状为 (natm, 3)。
    """
    if use_etfs:
        # W 已对称，ETF 只去掉显式 AO 重叠项中 γ 的反对称部分，保留轨道响应。
        metric = _sym(metric)
    # 仅 ḣ 使用 XSF 合并后的电荷。XC 仍按自旋收缩 relaxed，ETF 仍作用于 metric，
    # 所以不能把额外的 HF 权重直接加到 relaxed 上。
    charge = relaxed.sum(axis=0) if hcore_charge is None else hcore_charge
    result = np.asarray([
        np.einsum("xpq,pq->x", hcore_deriv(atom), charge)
        + np.einsum("xpq,pq->x", s1[:, rows], metric[rows])
        for atom, rows in enumerate(rows_by_atom)
    ])
    result += _contract_xc_derivative(vxc[:, 1:], relaxed, rows_by_atom)
    result += _contract_xc_derivative(density_xc, reference, rows_by_atom)
    return result


def _contract_mixed_sf_xc(td, spin_coeff, occ, left, right, xctype, xc_cache, *, parallel=False):
    """把式 (18) 的横向 XC 项 𝓜_⊥ 对左右跃迁及参考密度求偏导。

    left、right 是两个 (nao, nao) 的有向跃迁矩阵。式 (17) 的
    ρ_{X,z}(g) = Σ_{μν} (D_X)_{μν} B^z_{μν}(g)，X = L,R。
    B^z_{μν} = B^z_{νμ}，故格点密度只依赖 sym(D_X)。

    在各格点对式 (18) 的 ρ_L 𝒦 ρ_R 收缩，得到下列含 w_g 的权重。
    A_{X,z}(g) = w_g Σ_{z'} 𝒦_{zz'}(g) ρ_{X,z'}(g)
    A^σ_y(g) = w_g Σ_{zz'} ρ_{L,z}(g) ρ_{R,z'}(g) 𝒦'_{zz',σy}(g)
    𝒦'_{zz',σy} = ∂𝒦_{zz'}/∂ρ_y^σ，求偏导时固定两侧跃迁密度。

    fl、fr 的形状为 (4, nao, nao)，其第 0 槽为式 (36) 的
    Σ_{g,z} A_{X,z}(g) B^z_{μν}(g)。左侧生成的 fl 配对右侧导数，反之亦然。
    kxc 的形状为 (2, 4, nao, nao)，其 [:,0] 为式 (37) 前的
    𝒥_⊥^σ = Σ_{g,y} A^σ_y(g) B^y(g)，按参考态的 α、β 排列。
    为计算式 (52) 的核导数，第 1:4 槽按式 (48) 将 B 换成单侧 AO 中心导数 b。
    这些槽随后用于式 (53) 的参考密度权重和式 (54) 的左右跃迁密度收缩。
    """
    mf = td.mf
    nao = spin_coeff.shape[1]
    fl, fr = (np.zeros((4, nao, nao)) for _ in range(2))
    kxc = np.zeros((2, 4, nao, nao))
    if xctype == "HF" or td.method == 2:
        return fl, fr, kxc
    # 沿用 dense 构造 A 时实际包含的横向核分量。
    if (
        td.method == 0 and not td.davidson
        and (xctype not in ("LDA", "GGA") or getattr(td, "collinear", False))
    ):
        return fl, fr, kxc
    if td.method == 1 and not td.davidson and td.collinear_samples < 0:
        return fl, fr, kxc

    ni, mol = mf._numint, mf.mol
    density_only = td.method == 0 and xctype == "GGA"
    if td.method == 0:
        def evaluate(rho, block, coords):
            # ALDA0 的梯度和动能密度分量置零，与 MCOL 的三阶核不同，不能共用其缓存。
            if density_only:
                rho_alda = np.zeros((2, 4, rho.shape[-1]), dtype=rho.dtype)
                rho_alda[:, 0] = rho
            else:
                rho_alda, _ = _alda0_rho_and_denom(np, *rho, xctype)
            return alda0_kernel_values(
                ni, mf.xc, rho_alda, xctype, with_kxc=True, array_api=np,
            )
    else:
        ni_mc = numint2c.NumInt2C()
        ni_mc.collinear = "mcol"
        ni_mc.collinear_samples = td.collinear_samples
        shift = normalize_mcol_grad_shift(getattr(td, "mcol_grad_shift", 0.0))
        eval_mc = mcfun_eval_xc_adapter_sf(
            ni_mc, mf.xc, parallel=parallel, mcol_grad_shift=shift,
        )

        def evaluate(rho, block, coords):
            # 梯度用总密度和磁化密度求 MCOL 横向核，须先把 (ρα, ρβ) 转到同一表示。
            # 只复用未加权的 fxc、kxc，跃迁密度和格点权重在本态对的收缩中再引入。
            rho_tmz = np.stack((rho[0] + rho[1], rho[0] - rho[1]))
            key = ("spin_flip", block, mf.xc, xctype, 3, td.collinear_samples, shift)
            return reference_xc_derivatives(
                getattr(td, "_meci_xc_blocks", None), key, rho_tmz,
                lambda: eval_mc(mf.xc, rho_tmz, deriv=3, xctype=xctype)[2:4], coords=coords,
            )

    left, right = _sym(left), _sym(right)
    transition_xctype = "LDA" if density_only else xctype
    blocks = _xc_grid_blocks(
        mf, spin_coeff, occ, xc_cache, "spin_flip", evaluate, density_only=density_only,
    )
    for ao_value, mask, weight, xc, integrate in blocks:
        # tl[z,g] 和 tr[z,g] 分别是式 (17) 的 ρ_{L,z}(g)、ρ_{R,z}(g)。
        tl, tr = (
            ni.eval_rho(mol, ao_value, dm, mask, transition_xctype, hermi=1, with_lapl=False)
            .reshape(-1, weight.size)
            for dm in (left, right)
        )
        if td.method == 0:
            # 式 (35) 仅含 z=z'=y=0。令 m = ρ_0^α - ρ_0^β。
            # 𝒦_00 = (v̄_0^α - v̄_0^β) / m。
            # da、db 是 (f̄_00^{ασ} - f̄_00^{βσ} - ζ_σ 𝒦_00) / m，
            # 其中 ζ_α=+1、ζ_β=-1，横杠表示把梯度和动能密度分量置零。
            kernel, da, db = xc
            # 四行依次存 A_L、A_R、A^α、A^β，ALDA0 只写入密度分量 0。
            fields = np.zeros((4, *tl.shape))
            fields[:, 0] = weight * np.stack((
                kernel * tl[0], kernel * tr[0], da * tl[0] * tr[0], db * tl[0] * tr[0],
            ))
        else:
            # §3.3.3 的 MCOL 用 n=ρ^α+ρ^β、m=ρ^α-ρ^β。
            # kernel[z,z',g] = f_sf^MC，derivative[z,z',s,y,g] = ∂f_sf^MC/∂s_y，
            # s 依次取 n、m。𝒦=2 f_sf^MC，下面把这个 2 乘到格点权重里。
            kernel, derivative = xc
            fl_field, fr_field = np.einsum("xyg,lyg,g->lxg", kernel, (tl, tr), 2 * weight)
            dn, dm = np.einsum("xg,yg,xyszg,g->szg", tl, tr, derivative, 2 * weight)
            # ∂/∂ρ^α_y = ∂/∂n_y + ∂/∂m_y，∂/∂ρ^β_y = ∂/∂n_y - ∂/∂m_y。
            fields = (fl_field, fr_field, dn + dm, dn - dm)

        for matrix, field in zip((fl, fr, *kxc), fields):
            integrate(matrix, field)

    # 只对 1:4 槽取负，把电子坐标导数换成 AO 中心导数。
    fl[1:] *= -1
    fr[1:] *= -1
    kxc[:, 1:] *= -1
    return fl, fr, kxc


def _transition_potential(mf, xc, density, exchange, *, with_j=False):
    """在 AO 基组装激发矩阵的跃迁势 𝒱_X。

    SF-up 对应式 (36) 的 𝒱_X = xc - K_hyb[D_X]。
    with_j=True 时 density[σ,μ,ν] 保留两个同自旋块，SC 中使用
    𝒱_X^σ = xc^σ + J_0[D_X^α + D_X^β] - K_hyb[D_X^σ]。
    J_0[Y]_{μν} = Σ_{λη} (μν|λη)_0 Y_{λη}，
    K_hyb[Y]_{μν} = Σ_{λη} (μλ|νη)_hyb Y_{λη}。
    exchange=None 表示零精确交换。K 收缩以 hermi=0 保留 D_X 的方向。
    """
    if exchange is None:
        return xc + _get_j(mf, density, hermi=0).sum(axis=0) if with_j else xc

    omega, alpha, hyb = exchange
    if with_j and hyb:
        vj, vk = _get_jk(mf, density, hermi=0)
        xc = xc + vj.sum(axis=0)
        vk = hyb * vk
    else:
        if with_j:
            xc = xc + _get_j(mf, density, hermi=0).sum(axis=0)
        vk = hyb * _get_k(mf, density, hermi=0) if hyb else 0
    if omega and alpha != hyb:
        vk += (alpha - hyb) * _get_k(mf, density, hermi=0, omega=omega)
    return xc - vk
