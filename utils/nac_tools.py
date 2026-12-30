"""分子解析 NAC 共用的响应、AO 收缩和乘子求解。

下文式号沿用 sftda_up_analytic_nac.pdf。XSF-TDA 的对应推导见
xsftda_analytic_nac.pdf 式 (35)–(42) 和 (44)–(60)。
UTDA 的分自旋乘子及 AO 收缩见 utda_analytic_nac.pdf 式 (25)–(41)。
p,q 表示 MO，μ,ν,λ,η 表示 AO，
σ,τ 依次表示 α、β，ξ = R[A,k] 表示原子 A 的第 k 个笛卡尔坐标。
核导数在参考构型求值，固定轨道系数、AO 密度权重和积分格点及其权重。
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.grad import rhf as rhf_grad, tdrks as tdrks_grad
from scipy.sparse.linalg import LinearOperator, gmres

from ..XTDDFT.base import _get_j, _get_jk, _get_k, _gpu_oom, _gpu_ri_jk, _is_ks_mf, _response_batches, mf_info
from ..XTDDFT.grad._backend import (
    cpu_df_get_jk, cpu_full_range_jk_derivatives, supports_cpu_full_range_jk_derivatives,
    gpu_available_memory, gpu_hcore_energy, gpu_sf_block_loop, is_gpu_mf, nuclear_gradient,
    reference_xc_derivatives, retry_xc,
    _df_response_dm, _transition_factors, df_occupied, df_reference_exchange, df_spin_batch,
    df_jk_energies_per_atom, df_transition, df_transpose, validate_gradient_backend, xc_cache_budget,
)
from ..XTDDFT.grad.gradient_roks_sc import SC_gradient, _RO2U, _contract_xc_kernel, jk_energies_per_atom
from .backend import _asnumpy, backend, xp
from .hxc_part import (
    _ALDA0_GL_NODES, _alda0_rho_and_denom, _gpu_gga_fits, _gpu_gga_response,
    _use_short_range_k, _xc_response_params,
    alda0_kernel_values, cpu_tda_gga_eval_mat, gen_response_tda,
    _mcol_derivatives, normalize_mcol_grad_shift,
)


def _nac_scf(mf, *, allow_df_uhf=False):
    """校验积分后端并返回实际参考态所属的 SCF 模块。"""
    gpu = is_gpu_mf(mf)
    if gpu != backend.is_gpu:
        raise ValueError("NAC backend must match the SCF reference")
    if gpu:
        from gpu4pyscf import scf
    else:
        from pyscf import scf
    # CPU DF-UHF 与 DF-UKS 共用 RI-JK 导数。
    if (allow_df_uhf and not gpu and getattr(mf, "with_df", None) is not None
            and isinstance(mf, scf.uhf.UHF) and not _is_ks_mf(mf)):
        mf = mf.to_ks(xc="HF")
    validate_gradient_backend(mf)
    return scf


def _nac_integrals(mf):
    mol = mf.mol
    rows = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]
    if is_gpu_mf(mf):
        from gpu4pyscf.grad.rhf import Gradients
        grad = Gradients(mf)

        def hcore_overlap(charge, metric):
            # GPU4PySCF 的重叠项为 -2 Tr(S^L D)，γ 非对称时必须转置。
            return gpu_hcore_energy(grad, charge, -0.5 * metric.T)
    else:
        grad = mf.nuc_grad_method()
        hcore_deriv = grad.hcore_generator(mol)
        s1 = grad.get_ovlp(mol)

        def hcore_overlap(charge, metric):
            return np.asarray([
                np.einsum("xpq,pq->x", hcore_deriv(atom), charge)
                + np.einsum("xpq,pq->x", s1[:, block], metric[block])
                for atom, block in enumerate(rows)
            ])
    return grad, hcore_overlap, rows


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
    gpu = is_gpu_mf(mf)
    direct = gpu and hybrid and getattr(mf, "with_df", None) is None
    batch_gga = gpu and xctype == "GGA" and xp.cuda.runtime.getDeviceCount() == 1
    ref = mf.copy() if direct or batch_gga else mf
    if batch_gga:
        ni = mf._numint
        # 只替换本次响应的格点收缩，保留 gen_response 对 J/K、泛函和参考核的处理。
        ref._numint = ni.copy()

        def batch(mol, grids, xc_code, dm0, dms, relativity=0, hermi=0, rho0=None,
                  vxc=None, fxc=None, **kwargs):
            # mo1 标识联合 Z 批次。批量 XC 直接收缩完整的对称密度，逐项复核仍走原接口。
            if (hermi == 1 and dms.ndim == 4 and hasattr(dms, "mo1")
                    and ni.gdftopt is not None and fxc is not None and _gpu_gga_fits(dms, grids)):
                return _gpu_gga_response(ni, grids, dms, fxc)
            return ni.nr_uks_fxc(mol, grids, xc_code, dm0, dms, relativity, hermi,
                                 rho0, vxc, fxc, **kwargs)

        ref._numint.nr_uks_fxc = batch
    response = ref.gen_response(spin_coeff, occ, hermi=1, **grid_options)
    if direct:
        # 常规 J/K 按批内密度最大值筛选。分块后小能隙会放大筛选差异，
        # 仅对拆开的联合响应收紧筛选，独立缓存不影响 SCF 和逐项复核。
        original = response
        screening = {}

        def response(dm):
            if getattr(dm, "z_split", False):
                with lib.temporary_env(ref, direct_scf_tol=min(mf.direct_scf_tol, 1e-16),
                                       _opt_gpu=screening):
                    return original(dm)
            return original(dm)
    elif hybrid and _gpu_ri_jk(mf):
        # 态间差分密度也可能有低于 SVD 截断的分量。Z 批次已有显式因子。
        original = response

        def response(dm):
            return original(_df_response_dm(mf, dm))

    tdro = None
    if xctype != "HF" and driver is not None:
        if mf.mo_coeff.ndim == 3:
            # UKS 的两套轨道已在参考对象上，XC 核直接使用它们。
            tdro = SimpleNamespace(
                mol=driver.mol, verbose=driver.verbose, stdout=driver.stdout,
                base=SimpleNamespace(_scf=mf, _meci_xc_blocks=getattr(driver.base, "_meci_xc_blocks", None)),
            )
        else:
            tdro = _RO2U(driver, mf)
    return response, tdro, (xctype, hybrid, omega, alpha, hyb)


class _AnalyticNAC(lib.StreamObject):
    """分子解析 NAC 的独立和联合计算入口。"""

    def kernel(self, *, use_etfs=False):
        """Return the requested couplings, optionally with electron translation factors."""
        return self._dispatch(use_etfs, joint=False)

    def kernel_with_gradients(self, *, use_etfs=False):
        """Return (gradient_i, gradient_j, d_ij) for one excited-state pair."""
        return self._dispatch(use_etfs, joint=True)

    def _dispatch(self, use_etfs, joint):
        if getattr(self.base, "accelerate", False):
            from ..XTDDFT.grad.df_response import nac
            return nac(self, use_etfs=use_etfs, joint=joint)
        return self._evaluate(use_etfs=use_etfs, joint=joint)

    def _evaluate(self, *, use_etfs, joint, request=None, **hooks):
        if not joint:
            return self._kernel(use_etfs, **hooks)
        td = self.base
        if (len(self.pairs) != 1 or not hasattr(td.mf, "xc")
                or getattr(td.mf, "second_grids", None) is not None):
            raise NotImplementedError("Joint Z requires one ROKS or UKS pair on a single grid")
        i, j = map(int, self.pairs[0])
        if min(i, j) <= 0 or i == j:
            raise ValueError("Joint Z requires two distinct excited states")
        # NAC 按态编号升序收缩 LR，梯度的 LL、RR 必须与之对应。
        joint = _GradientPair(td, sorted((i, j)), request)
        self._kernel(use_etfs, joint, **hooks)
        gn = nuclear_gradient(td.mf)
        grads = [_asnumpy(g + gn) for g in joint.advance(joint.solutions)]
        if i > j:
            grads.reverse()
        return grads[0], grads[1], self.de[i, j]


class _GradientPair:
    """一次联合调用中的两个梯度。依次交换格点密度、Z 右端和回代结果。"""

    def __init__(self, td, states, request=None):
        from ..XTDDFT.xtda import XTDA

        self.td = td
        mf = td.mf
        merge = (isinstance(td, XTDA)
                 or (td.method == 0 and (td.davidson or not getattr(td, "collinear", False)))
                 or (td.method == 1 and td.collinear_samples > 0))
        merge = merge and mf._numint._xc_type(mf.xc) in ("LDA", "GGA")
        if merge and is_gpu_mf(mf):
            # 跳过单态 XC 入口时仍需拦截 LibXC 的 CPU 回退。
            if not all(xc.on_gpu for xc, _ in mf._numint._init_xcfuns(mf.xc, spin=1)):
                raise NotImplementedError("GPU analytic gradients require GPU-native LibXC components")
        drivers = [td.nuc_grad_method(state=k) for k in states]
        # CPU、GPU 联合解都要满足独立 NAC 的精度，避免小能隙放大残差。
        self.tol = min(SC_gradient.cphf_conv_tol, 1e-11, *(d.cphf_conv_tol for d in drivers))
        self.steps = []
        for driver in drivers:
            steps = driver._gradient_steps if request is None else partial(request.steps(driver), driver)
            self.steps.append(steps(joint=True, joint_xc=merge))
        initial = tuple(next(step) for step in self.steps)
        self.dms = initial if merge else ()
        self.rhs = () if merge else initial

    def advance(self, values):
        return tuple(step.send(value) for step, value in zip(self.steps, values))

    def solve(self, projected_fock, pack, rhs, diagonal, *, precond=None):
        # 分别归一化，避免小能隙下较大的 NAC 右端掩盖梯度残差。
        b = xp.stack((*self.rhs, rhs))
        scale = xp.linalg.norm(b, axis=1, keepdims=True)
        scale = xp.where(scale == 0, 1., scale)
        # 三行归一化后整体范数为 √3。收紧批量容差，避免单行残差超标后再做 J/K。
        tol = self.tol / np.sqrt(len(b)) if precond is not None else self.tol
        x, _ = _solve_z_vector(
            lambda v: projected_fock(v, ngrad=2), lambda g: xp.concatenate([pack(row) for row in g]),
            (b / scale).ravel(), xp.tile(diagonal, 3), restart=40, tol=tol, precond=precond)
        # 批量与逐项 J/K 的筛选可能不同。按各自原尺度验残差，超差才续迭代。
        guesses = _asnumpy(x * scale)
        self.solutions = [
            _solve_z_vector(lambda v: projected_fock(v, ngrad=1), pack, r, diagonal,
                            x0=x0, tol=self.tol)[0]
            for r, x0 in zip(self.rhs, guesses[:2])
        ]
        return _solve_z_vector(projected_fock, pack, rhs, diagonal, x0=guesses[2], tol=self.tol)


class _NACXCCache:
    """复用一次 NAC 计算中固定参考密度处的 XC 导数。"""

    def __init__(self, mf, pairs):
        self.blocks = {}
        distinct = {(min(i, j), max(i, j)) for i, j in pairs if i != j}
        # 只占用一部分剩余内存，给 AO 积分和轨道响应留出空间。
        self.remaining = xc_cache_budget(mf) if len(distinct) > 1 else 0
        if self.remaining and is_gpu_mf(mf):
            self.remaining = min(self.remaining, xp.cuda.runtime.memGetInfo()[0] // 4)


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


def _nac_xc_kernel(tdro, mf, density, xc_cache, *, with_vxc=True, joint=None):
    """返回纵向 XC 核与密度的收缩及可选 XC 势，纯 HF 时贡献为零。"""
    if joint is not None and joint.dms:
        # 第二轮格点合并两个梯度 Z 和 NAC 密度，参考势只积一次。
        _, occ, coeff = mf_info(mf)
        z_dm = joint.advance(joint.solutions)
        fx, vxc = _joint_relaxed_xc(joint.td, coeff, occ, (*z_dm, density), xc_cache, with_vxc)
        if not with_vxc:
            vxc = joint.vxc
        joint.solutions = [(f, vxc) for f in fx[:2]]
        return fx[2], vxc
    if tdro is None:
        fxc = xp.zeros((2, 4, *density.shape[-2:]), dtype=density.dtype)
        vxc = xp.zeros_like(fxc) if with_vxc else None
        return fxc, vxc
    fxc, _, vxc, _ = _contract_xc_kernel(
        tdro, mf.xc, density, with_vxc=with_vxc, with_kxc=False, max_memory=mf.max_memory,
        xc_cache=xc_cache, with_value=False,
    )
    return fxc, vxc


def _sym(matrix):
    """对末尾两个轨道轴取 sym(M) = (M + M^T) / 2。"""
    return (matrix + matrix.swapaxes(-1, -2)) * 0.5


@retry_xc
def _contract_mixed_xc_kernel(mf, spin_coeff, occ, left, right, fock_density, xctype, xc_cache,
                              *, reference_cache=None, joint=None, diagonal_dms=None):
    """在同一次格点循环构造 SC 的 fl、fr、ft、vxc 和 kxc。

    对 Y = D_L、D_R、T_AO，二阶核的收缩权重为
    u_Y[τ,y,g] = w_g Σ_{σ,z} ρ_Y[σ,z,g] f[σ,z,τ,y,g]。
    势使用 w_g v，混合三阶核使用 w_g Σ ρ_L f' ρ_R，f' 对参考密度求偏导。
    fl、fr、vxc 使用四个 AO 槽。只返回 T 和混合核之和的三个导数槽，
    以及混合核的 AO 矩阵值供轨道响应使用。
    见 utda_analytic_nac.pdf 式 (14)、(21)、(40)。
    """
    nao = spin_coeff.shape[1]
    fl, fr, fock_xc, vxc_ao = (xp.zeros((2, 4, nao, nao)) for _ in range(4))
    if diagonal_dms is None:
        mixed = xp.zeros_like(fock_xc)
    if xctype == "HF":
        if diagonal_dms is not None:
            return (fl, fr), xp.zeros((len(diagonal_dms) + 1, *fl.shape)), vxc_ao
        return fl, fr, fock_xc[:, 1:], vxc_ao, mixed[:, 0]

    ni = mf._numint

    def evaluate(rho, block, coords):
        # 与 SC 梯度一样，跳过能量项并按 vxc、fxc、kxc 的顺序取未加权导数。
        # 只有这些参考量可共享，后续收缩用的左右跃迁密度随态对改变。
        key = ("longitudinal", block, mf.xc, xctype, 3)
        return reference_xc_derivatives(
            reference_cache, key, rho,
            lambda: ni.eval_xc_eff(mf.xc, rho, deriv=3, xctype=xctype)[1:], coords=coords,
        )

    combine_fock = xctype == "GGA" and not is_gpu_mf(mf) and diagonal_dms is None
    gradient_dms = joint.dms if joint is not None else diagonal_dms
    if gradient_dms:
        grad = xp.zeros((len(gradient_dms), *fl.shape))
    densities = (_sym(left), _sym(right), fock_density)
    # 自旋守恒的导数每点只求一次三阶核，复用 GPU 显式导数的分块和显存预算。
    samples = 1 if xctype == "GGA" and is_gpu_mf(mf) else 0
    blocks = _xc_grid_blocks(mf, spin_coeff, occ, xc_cache, "spin_conserving", evaluate,
                             samples=samples)
    for density, weight, (vxc, fxc, kxc), integrate in blocks:
        # 每个格点上 B_S[sigma,x] = sum_{mu,nu} B[mu,nu,x] D_S[sigma,mu,nu]。
        # S = L、R 或 T，B[mu,nu,rho] = chi_mu * chi_nu，其他 x 对应密度导数等分量。
        rho_left, rho_right, rho_fock = (
            xp.stack([density(dm) for dm in spin_density]).reshape(2, -1, weight.size)
            for spin_density in densities
        )
        fields = [
            xp.einsum("axg,axbyg,g->byg", rho_dm, fxc, weight)
            for rho_dm in (rho_left, rho_right, rho_fock)
        ]
        if gradient_dms:
            # 同一三阶核同时收缩两个对角项和 NAC 的交叉项。
            for out, t, pair in zip(grad, (rho_left, rho_right), gradient_dms):
                wv = _longitudinal_field(density, pair, fxc, weight)
                wv += xp.einsum("axg,byg,axbyczg,g->czg", t, t, kxc, weight)
                for matrix, field in zip(out, wv):
                    integrate(matrix, field)
        fields.append(vxc * weight)
        # 对 T 和混合核的单侧中心导数使用相同的 AO 算符。
        fields.append(xp.einsum("axg,byg,axbyczg,g->czg", rho_left, rho_right, kxc, weight))
        if diagonal_dms is not None:
            # AD 的轨道项和积分导数都需要 f[T] + k[L,R]，可先在格点上相加。
            for matrix, field in zip(fock_xc, fields[2] + fields[4]):
                integrate(matrix, field)
        elif combine_fock:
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

    if diagonal_dms is None and not combine_fock:
        fock_xc[:, 1:] += mixed[:, 1:]
    for matrix in (fl, fr, fock_xc, vxc_ao):
        matrix[:, 1:] *= -1
    if gradient_dms:
        grad[:, :, 1:] *= -1
    if diagonal_dms is not None:
        # 单态只需 LL，态对需要 LL、RR、LR 三个伴随方程。
        values = xp.concatenate((grad, fock_xc[None])) if diagonal_dms else fock_xc[None]
        return (fl, fr), values, vxc_ao
    if gradient_dms:
        joint.vxc = vxc_ao
        joint.rhs = joint.advance(zip((fl, fr), grad))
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


def _sc_exchange_dm(td, coeff, amplitude, dm):
    if not (_gpu_ri_jk(td.mf) and coeff.dtype == np.double):
        return dm
    factors = []
    for spin, n in enumerate((td.nc + td.no, td.nc)):
        factors.append(_transition_factors(coeff[spin, :, n:], amplitude[spin, n:, :n], coeff[spin, :, :n]))
    return df_spin_batch(dm, factors)


def _sc_exchange_terms(td, coeff, reference, relaxed, ref_exchange, trans_exchange,
                       left_ao, right_ao, gap):
    if hasattr(left_ao, "factor_l"):
        from gpu4pyscf.lib.cupy_helper import tag_array

        lhs, rhs = [], []
        occupied = coeff[0, :, :td.nc + td.no], coeff[1, :, :td.nc]
        refs = df_reference_exchange(td.mf, reference, relaxed, occupied)
        for spin, n in enumerate((td.nc + td.no, td.nc)):
            ref, density, c = refs[spin]
            if c.size:
                lhs.append(df_occupied(td.mf, ref, c))
                rhs.append(density)
            # 去掉批量势的补零列，1/Δ 只乘左态的一个因子。
            rank = min(n, coeff.shape[-1] - n)
            if rank:
                idx = (spin, slice(None), slice(rank))
                lhs.append(tag_array(left_ao[spin] / gap, factor_l=left_ao.factor_l[idx] / gap,
                                     factor_r=left_ao.factor_r[idx]))
                rhs.append(tag_array(right_ao[spin], factor_l=right_ao.factor_l[idx],
                                     factor_r=right_ao.factor_r[idx]))
        return [(lhs, rhs, ref_exchange, -1.)]
    if ref_exchange != trans_exchange:
        return [(reference, relaxed, ref_exchange, -1.), (left_ao / gap, right_ao, trans_exchange, -1.)]
    return [(xp.concatenate((reference, left_ao / gap)),
             xp.concatenate((relaxed, right_ao)), ref_exchange, -1.)]


def _sf_exchange_dms(td, coeff, reference, left, right, left_ao, right_ao):
    # SF 的振幅按空穴行、粒子列存放，UKS 的两个自旋使用不同的轨道。
    nc, ni = td.nc, td.nc + td.no
    h, p = (nc, ni) if td.isf == 1 else (ni, nc)
    if not (_gpu_ri_jk(td.mf) and coeff.dtype == np.double and h and p < coeff.shape[-1]):
        return reference, left_ao, right_ao
    ca, cb = (coeff, coeff) if coeff.ndim == 2 else coeff
    ref = [df_occupied(td.mf, reference[0], ca[:, :ni]), df_occupied(td.mf, reference[1], cb[:, :nc])]
    ch, cp = (cb, ca) if td.isf == 1 else (ca, cb)
    holes, particles = ch[:, :h], cp[:, p:]
    return (ref, df_transition(left_ao, holes, left[:h, p:], particles),
            df_transition(right_ao, holes, right[:h, p:], particles))


def _sf_exchange_terms(reference, relaxed, left, right, gap, ref_exchange, trans_exchange):
    if ref_exchange != trans_exchange:
        return [(reference, relaxed, ref_exchange, -1.0),
                (left[None] / gap, right[None], trans_exchange, -1.0)]
    if hasattr(left, "factor_l"):
        from gpu4pyscf.lib.cupy_helper import tag_array

        # 1/Δ 只乘一个因子。用列表保留各密度的列数，右侧转置由 _gpu_eri_terms 处理。
        scaled = tag_array(left / gap, factor_l=left.factor_l / gap, factor_r=left.factor_r)
        return [([*reference, scaled], [*relaxed, right], ref_exchange, -1.0)]
    return [(xp.concatenate((reference, left[None] / gap)),
             xp.concatenate((relaxed, right[None])), ref_exchange, -1.0)]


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
    if fitted and exchange is not None:
        # PySCF drops singular values below 1e-8 in DF-K. Normalize each side
        # by a power of two so this is below 1e-14 relative to its largest entry.
        el, er = (21 - int(np.frexp(np.max(np.abs(d), initial=0.))[1]) for d in (left, right))
        left, right = np.ldexp(left, el), np.ldexp(right, er)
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
        if exchange is not None:
            result = np.ldexp(result, -el - er)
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


def _gpu_eri_terms(mf, terms, *, df_opt=None, df_jk=df_jk_energies_per_atom):
    # GPU4PySCF 的密度对约定为 J/2 和 -K/4，K 按迹收缩。
    if terms and all(op is None or not op[0] for _, _, op, _ in terms):
        # 合并全程交换与 ΔA。DF 后端将纯 J 对另分一批，不生成交换中间量。
        fitted = _gpu_ri_jk(mf)
        pairs, jf, kf = [], [], []
        for left, right, exchange, scale in terms:
            factors = np.broadcast_to(scale, (len(left),))
            if fitted and exchange:
                pairs.extend([_df_response_dm(mf, u), _df_response_dm(mf, df_transpose(v))]
                             for u, v in zip(left, right))
            else:
                pairs.extend([u, v.T] for u, v in zip(left, right))
            jf.extend(2 * factors if exchange is None else np.zeros(len(left)))
            kf.extend(-4 * exchange[2] * factors if exchange else np.zeros(len(left)))
        if df_opt is not None:
            return df_jk(mf, pairs, jf, kf, sum_results=True, opt=df_opt)
        return jk_energies_per_atom(mf, pairs, jf, kf, sum_results=True)

    result = np.zeros((mf.mol.natm, 3))
    for left, right, exchange, scale in terms:
        factors = np.broadcast_to(scale, (len(left),))
        pairs = [[_df_response_dm(mf, u), _df_response_dm(mf, df_transpose(v))]
                 for u, v in zip(left, right)]
        if exchange is None:
            result += jk_energies_per_atom(mf, pairs, j_factor=2 * factors, sum_results=True)
        else:
            omega, alpha, hyb = exchange
            for op, weight in ((None, hyb), (omega, alpha - hyb if omega else 0)):
                if weight:
                    result += jk_energies_per_atom(
                        mf, pairs, k_factor=-4 * weight * factors, omega=op, sum_results=True,
                    )
    return result


def _contract_eri_terms(mf_grad, rows_by_atom, terms, *, df_opt=None):
    # Batch weighted AO pairs by integral operator on the conventional path.
    mf = mf_grad.base
    if is_gpu_mf(mf):
        return _gpu_eri_terms(mf, terms, df_opt=df_opt)
    # Keep DF aux response and large conventional batches on the original path.
    available = max(0, (mf.max_memory - lib.current_memory()[0]) * 1e6)
    budget = min(128 * 1024**2, available / 4)
    required = 8 * sum((2 if exchange is None else 4) * left.nbytes
                       for left, _, exchange, _ in terms)
    if getattr(mf, "with_df", None) is not None or required > budget:
        def term(left, right, exchange, scale):
            # PySCF 为所有输入两两构建辅助基响应。按密度对分开，只保留本对及转置的交叉项。
            if exchange is not None and getattr(mf, "with_df", None) is not None and len(left) > 1:
                return sum(w * _contract_eri(mf_grad, rows_by_atom, u[None], v[None], exchange)
                           for u, v, w in zip(left, right, np.broadcast_to(scale, (len(left),))))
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


def _z_precond(mf, coeff, diagonal, *, nc=None, no=None, blocks=None):
    """用最小辅助基近似 Z 的库仑耦合，不改变实际 J/K 响应。"""
    if backend.is_gpu and xp.cuda.runtime.getDeviceCount() != 1:
        return None
    from pyscf.df.addons import make_auxmol
    from pyscf.lib.exceptions import BasisNotFoundError
    from scipy.linalg import cho_factor, cho_solve

    d = _asnumpy(diagonal)
    if not np.all(d > 1e-8) or coeff.dtype != np.float64:
        return None
    try:
        aux = make_auxmol(mf.mol, "sto-3g")
        naux = aux.nao
        budget = xc_cache_budget(mf)
        required = (2 * d.size + 3 * naux) * naux * 8
        if naux >= d.size or required > budget:
            return None

        def project(eri):
            if blocks is None:
                # ROKS 的 VC 在两个自旋中各出现一次，VO、OC 只出现一次。
                b = coeff[:, nc:].T @ eri @ coeff[:, :nc + no]
                parts = (2 * b[:, no:, :nc], b[:, no:, nc:], b[:, :no, :nc])
            else:
                # UKS 按 pack 顺序拼接 α、β 轨道对，保留两自旋之间的库仑耦合。
                parts = [c[:, a.ravel()].T @ eri @ c[:, i.ravel()]
                         for c, (a, i) in zip(coeff, blocks)]
            return _asnumpy(xp.concatenate([a.reshape(len(eri), -1) for a in parts], axis=1))

        mol = mf.mol
        if backend.is_gpu:
            from gpu4pyscf.df.int3c2e import get_int3c2e

            if 4 * naux * mol.nao**2 * 8 > gpu_available_memory():
                return None
            u = project(get_int3c2e(mol, aux).transpose(2, 0, 1))
        else:
            from pyscf.ao2mo.outcore import balance_partition
            from pyscf.df.incore import aux_e2

            # 按辅助壳层分块，只常驻压缩后的轨道对，给 AO 积分和投影留出工作区。
            loc = aux.ao_loc_nr()
            size = (budget - required) // (4 * mol.nao**2 * 8)
            if size < np.diff(loc).max():
                return None
            u = np.empty((naux, d.size))
            for i, j, _ in balance_partition(loc, size):
                shells = (0, mol.nbas, 0, mol.nbas, i, j)
                u[loc[i]:loc[j]] = project(aux_e2(mol, aux, shls_slice=shells).transpose(2, 0, 1))
        # Woodbury 公式求 (D + 2 Uᵀ V⁻¹ U)⁻¹，仅分解辅助基维度的矩阵。
        q = u / d
        factor = cho_factor(0.5 * aux.intor("int2c2e") + q @ u.T)
    except (ImportError, BasisNotFoundError, MemoryError, np.linalg.LinAlgError):
        return None
    except RuntimeError as err:
        if not _gpu_oom(err):
            raise
        return None

    def apply(v):
        r = v.reshape(-1, d.size)
        return (r / d - cho_solve(factor, q @ r.T).T @ q).ravel()

    return apply


def _z_response(response, dm, left, right, *, batched=False):
    from gpu4pyscf.lib.cupy_helper import tag_array

    if dm.shape[1] == 1 and not batched:
        # 逐项残差复核仍走单密度 XC，只向 RI-K 传递已知的分解。
        part = tag_array(dm[:, 0], factor_l=left[:, 0], factor_r=right, symmetrize=1)
        return response(part)[:, None]

    def apply(i, j):
        # 静态伴随即使只有一个右端也保留批次轴，两个自旋共用一次 GGA 格点收缩。
        part = left[:, i:j]
        density = tag_array(dm[:, i:j], mo1=part, occ_coeff=right, factor_l=part,
                            factor_r=right, symmetrize=1, z_split=j - i < dm.shape[1])
        return response(density)

    return _response_batches(apply, dm.shape[1], 16 * dm.shape[-1]**2 * dm.itemsize, axis=1)


def _roks_multipliers(q, coeff, occ, fock, response, nc, no, *, mf, joint=None, gradient=None,
                      preconditioner=None):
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
        return xp.concatenate([matrix[r, c].ravel() for r, c in blocks])

    batched = q.ndim == 3
    fitted = backend.is_gpu and _gpu_ri_jk(mf)
    if fitted or ((batched or joint is not None) and backend.is_gpu):
        right = xp.stack((coeff[:, :ni], coeff[:, :ni]))

    def projected_fock(vector, ngrad=0):
        # 前 ngrad 行为梯度。联合迭代的末行及单独计算的 NAC 都使用完整投影。
        x = vector.reshape(-1, rhs.shape[-1])
        vc, vo, oc = xp.split(x, [nv * nc, nv * ni], axis=1)
        vc = vc.reshape(len(x), nv, nc)
        z = xp.zeros((2, len(x), *fock.shape[1:]), dtype=fock.dtype)
        z[:, :, virtual, core] = vc
        z[0, :, virtual, opened] = vo.reshape(len(x), nv, no)
        z[1, :, opened, core] = oc.reshape(len(x), no, nc)
        z = _sym(z)
        dm = coeff @ z @ coeff.T
        if backend.is_gpu and (len(x) > 1 or fitted):
            # z 已对称化，L 取其单侧非零块，β 的开壳层占据列为零。
            # RI-K 按 symmetrize=1 恢复 D = L Rᵀ + R Lᵀ，不再除以 2。
            left = coeff[:, nc:] @ z[:, :, nc:, :ni]
            v = _z_response(response, dm, left, right, batched=batched)
        else:
            v = response(dm) if len(x) > 1 else response(dm[:, 0])[:, None]
        g = 2 * (z @ fock[:, None] + occ[:, None, :, None] * (coeff.T @ v @ coeff)).sum(axis=0)
        if batched:
            return dm.swapaxes(0, 1), g
        if ngrad:
            # 梯度方程消去了驻点条件下为零的 Fβ_CO、Fα_OV，NAC 保留完整的式 (39)。
            a = vc[:ngrad]
            g[:ngrad, opened, virtual] += (a @ fock[1, core, opened]).swapaxes(-1, -2)
            g[:ngrad, core, opened] -= (fock[0, opened, virtual] @ a).swapaxes(-1, -2)
            if len(x) > 1:
                return x, g
            return (vector, v[:, 0]), g[0]
        return dm[:, 0], g[0]

    if batched:
        rhs = xp.stack([pack(row - row.T) for row in q])
    else:
        rhs = q if gradient is not None else pack(q - q.T)
    if not batched and gradient is None and joint is None and (not rhs.size or not xp.any(rhs)):
        # 零右端取 Z = 0，式 (40) 回代得到 W = sym(q) / 2。
        return xp.zeros((2, coeff.shape[0], coeff.shape[0])), _sym(q) * 0.5

    # 取 H 的 Fock 对角近似 Σ_σ (F^σ_pp - F^σ_qq)(n^σ_q - n^σ_p) 作预条件。
    # 小分母只在预条件器中截断，GMRES 的 HZ 仍由 matvec 给出。
    energies = fock.diagonal(axis1=1, axis2=2)
    gaps = energies[:, :, None] - energies[:, None, :]
    occupations = occ[:, None, :] - occ[:, :, None]
    diagonal = pack((gaps * occupations).sum(axis=0))
    return _solve_multipliers(projected_fock, pack, rhs, diagonal, q, mf, coeff,
                              joint, gradient, nc=nc, no=no, preconditioner=preconditioner)


def _uks_multipliers(q, coeff, occ, fock, response, blocks, *, mf, joint=None, gradient=None):
    """解两自旋的占据–虚轨道响应并回代 W，见 UTDA 推导式 (25)–(26)。

    每个 blocks[σ] 是该自旋的 (虚轨道, 占据轨道) 索引。对试探向量 Z，
    G^σ = 2 [sym(Z^σ) F^σ + n^σ C^{σT} 𝒢^σ[Z_AO] C^σ]。
    方程在两个自旋上分别投影 G^T - G，参考 Fock 响应 𝒢 同时依赖两自旋。
    """
    coeff_t = coeff.swapaxes(-1, -2)
    split = blocks[0][0].size * blocks[0][1].size

    def pack(matrix):
        return xp.concatenate([matrix[spin][indices].ravel() for spin, indices in enumerate(blocks)])

    batched = q.ndim == 4
    if batched:
        rhs = xp.stack([pack(row - row.swapaxes(-1, -2)) for row in q])
    else:
        rhs = q if gradient is not None else pack(q - q.swapaxes(-1, -2))
    fitted = backend.is_gpu and _gpu_ri_jk(mf)
    if gradient is not None or joint is not None:
        mo_energy = xp.asarray(mf.mo_energy)
    if fitted or ((batched or joint is not None) and backend.is_gpu):
        # 两自旋占据数可不同。仅为批量响应补零，轨道顺序由 blocks 决定。
        rank = max(i.size for a, i in blocks)
        right = xp.zeros((*coeff.shape[:2], rank), dtype=coeff.dtype)
        for spin, (_, i) in enumerate(blocks):
            right[spin, :, :i.size] = coeff[spin][:, i.ravel()]

    def projected_fock(vector, ngrad=0):
        x = vector.reshape(-1, rhs.shape[-1])
        z = xp.zeros((len(x), *fock.shape), dtype=fock.dtype)
        for spin, ((a, i), part) in enumerate(zip(blocks, xp.split(x, [split], axis=1))):
            z[:, spin][:, a, i] = part.reshape(len(x), a.size, i.size)
        z = _sym(z)
        dm = coeff @ z @ coeff_t
        # PySCF 按自旋在前的顺序批量响应。梯度沿用正则轨道能量，NAC 保留完整 Fock。
        if len(x) > 1 or fitted:
            spin_dm = dm.swapaxes(0, 1)
            if backend.is_gpu:
                left = xp.zeros((2, len(x), *right.shape[1:]), dtype=coeff.dtype)
                for spin, (a, i) in enumerate(blocks):
                    left[spin, :, :, :i.size] = coeff[spin][:, a.ravel()] @ z[:, spin][:, a, i]
                v = _z_response(response, spin_dm, left, right, batched=batched)
            else:
                v = response(spin_dm)
            v = v.swapaxes(0, 1)
        else:
            v = response(dm[0])[None]
        g = z @ fock
        if ngrad:
            g[:ngrad] = z[:ngrad] * mo_energy[:, None, :]
        g = 2 * (g + occ[:, :, None] * (coeff_t @ v @ coeff))
        if batched:
            return dm, g
        if len(x) > 1:
            return x, g
        return ((vector, v[0]) if ngrad else dm[0]), g[0]

    if not batched and gradient is None and joint is None and not xp.any(rhs):
        nao = coeff.shape[1]
        return xp.zeros((2, nao, nao)), _sym(q) * 0.5

    # 独立的自旋轨道能隙 F_aa^σ - F_ii^σ 用于 GMRES 预条件。
    energies = fock.diagonal(axis1=1, axis2=2)
    diagonal = pack(energies[:, :, None] - energies[:, None, :])
    return _solve_multipliers(projected_fock, pack, rhs, diagonal, q, mf, coeff,
                              joint, gradient, blocks=blocks)


def _solve_multipliers(projected_fock, pack, rhs, diagonal, q, mf, coeff, joint, gradient,
                       *, preconditioner=None, **blocks):
    if preconditioner is None:
        preconditioner = _z_precond
    precond = preconditioner(mf, coeff, diagonal, **blocks)
    if rhs.ndim == 2 and gradient is None:
        # 同一个 H 同时作用于 LL、RR、LR。各行独立归一化，避免小能隙支配容差。
        scale = xp.linalg.norm(rhs, axis=1)
        scale = xp.where(scale > 0, scale, 1.)
        z, g = _solve_z_vector(
            projected_fock, lambda mat: xp.concatenate([pack(row) for row in mat]),
            (rhs / scale[:, None]).ravel(), xp.tile(diagonal, len(q)),
            precond=precond, tol=min(SC_gradient.cphf_conv_tol, 1e-11) / np.sqrt(len(q)), restart=40)
        return z * scale[:, None, None, None], _sym(q + g * scale.reshape((-1,) + (1,) * (q.ndim-1))) * 0.5
    if gradient is not None:
        # 单态复用联合梯度的投影和回代，收敛条件取自当前梯度对象。
        calls = 0

        def project(v):
            nonlocal calls
            calls += 1
            return projected_fock(v, ngrad=1)

        tol = gradient.cphf_conv_tol
        if isinstance(gradient, SC_gradient):
            # ROKS XTDA 的梯度对 Z 残差较敏感，保留用户指定的更紧容差。
            tol = min(tol, 1e-10)
        result, _ = _solve_z_vector(project, pack, rhs, diagonal, precond=precond,
                                     tol=tol, max_cycle=gradient.cphf_max_cycle)
        logger.info(gradient, "Z-vector GMRES matvec calls: %d", calls)
        return result

    if joint is None:
        # 小能隙会放大 Z 残差对 NAC 的影响。收紧求解容差，保留更严的用户设置。
        tol = min(SC_gradient.cphf_conv_tol, 1e-11)
        z_ao, z_q = _solve_z_vector(projected_fock, pack, rhs, diagonal, precond=precond, tol=tol)
    else:
        z_ao, z_q = joint.solve(projected_fock, pack, rhs, diagonal, precond=precond)
    return z_ao, _sym(q + z_q) * 0.5


def _solve_z_vector(projected_fock, pack, rhs, diagonal, *, x0=None, restart=None, tol=None,
                    precond=None, max_cycle=None):
    """求解 H Z = rhs。只截断预条件器中的小能隙。"""
    # SciPy 只处理压缩的轨道旋转向量，AO 响应和投影留在原后端。
    last_z = last_response = None

    def matvec(v):
        nonlocal last_z, last_response
        last_response = None  # 计算下一次响应前释放上一次的 AO 和 MO 矩阵。
        last_z = v.copy()
        last_response = projected_fock(xp.asarray(v))
        q = last_response[1]
        return _asnumpy(pack(q.swapaxes(-1, -2) - q))

    rhs, diagonal = _asnumpy(rhs), _asnumpy(diagonal)
    diagonal = np.where(abs(diagonal) < 1e-8, np.copysign(1e-8, diagonal), diagonal)
    shape = (rhs.size, rhs.size)
    z, info = gmres(
        LinearOperator(shape, matvec=matvec, dtype=rhs.dtype), rhs,
        M=LinearOperator(shape, matvec=precond if precond is not None else lambda v: v / diagonal, dtype=rhs.dtype),
        rtol=SC_gradient.cphf_conv_tol if tol is None else tol, x0=x0, restart=restart,
        maxiter=SC_gradient.cphf_max_cycle if max_cycle is None else max_cycle,
    )
    if info != 0:
        raise RuntimeError(f"Z-vector GMRES failed: info={info}")
    # GMRES 通常以最终解检查真实残差。仅当向量完全相同时复用该次响应来回代 W。
    if np.array_equal(z, last_z):
        return last_response
    return projected_fock(xp.asarray(z))


def _xc_grid_blocks(mf, spin_coeff, occ, xc_cache, channel, evaluate, *, density_only=False,
                    samples=0, cache=None):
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
    gpu = is_gpu_mf(mf)
    if gpu:
        from gpu4pyscf.grad import tdrks
        if ni.gdftopt is None:
            ni.build(mol, mf.grids.coords)
        mol = ni.gdftopt._sorted_mol
        ao_order = ni.gdftopt.sort_orbitals(xp.arange(nao, dtype=xp.int32), axis=[0])
        eval_mat = tdrks._lda_eval_mat_ if xctype == "LDA" else tdrks._gga_eval_mat_
        blocks = gpu_sf_block_loop(ni, mol, mf.grids, nao, ao_deriv, samples, cache)
    else:
        blocks = ni.block_loop(mol, mf.grids, nao, ao_deriv, mf.max_memory)
    # 梯度和 NAC 各自划分网格。传入实际坐标，防止两个同编号的块对应不同格点。
    start = 0
    for block, (ao, mask, weight, coords) in enumerate(blocks):
        ao_value = ao[0] if xctype == "LDA" else ao
        if gpu:
            # 将筛选后的 AO 映回原顺序，取密度子块和写回积分用同一组下标。
            mask = ao_order[mask]

        def density(dm):
            if gpu:
                dm = dm[mask[:, None], mask]
            return ni.eval_rho(mol, ao_value, dm, mask, xctype, hermi=1, with_lapl=False)

        def reference_xc():
            coeffs = spin_coeff[:, mask] if gpu else spin_coeff
            rho = xp.asarray([
                ni.eval_rho2(mol, ao_value, coeff, occupation, mask, xctype, with_lapl=False)
                for coeff, occupation in zip(coeffs, occ)
            ])
            return evaluate(rho, block, coords)

        # 先查同一次 NAC 的多态对缓存。命中时连参考密度都无需重算，
        # 未命中才由 evaluate 核对同构型梯度留下的参考块。
        # 多态对间可用显存可能变化，按格点区间而非块号复用。
        xc = xc_cache.get((channel, start, weight.size), reference_xc)
        start += weight.size

        def integrate(matrix, field, **kwargs):
            eval_mat(mol, matrix, ao, field, mask, shls_slice, ao_loc, **kwargs)

        yield density, weight, xc, integrate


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
    # 一次收缩所有 AO 行，避免每个原子单独启动一次 GPU 收缩。
    rows = _asnumpy(xp.einsum("sxpq,spq->px", xc, density))
    return 2 * np.asarray([rows[block].sum(axis=0) for block in rows_by_atom])


def _contract_one_electron(hcore_overlap, rows_by_atom, metric, reference, relaxed,
                          vxc, density_xc, *, use_etfs=False, hcore_charge=None,
                          xc_derivative=_contract_xc_derivative):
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
    result = hcore_overlap(charge, metric)
    result += xc_derivative(vxc[:, 1:], relaxed, rows_by_atom)
    result += xc_derivative(density_xc, reference, rows_by_atom)
    return result


@retry_xc
def _joint_relaxed_xc(td, spin_coeff, occ, densities, xc_cache, with_vxc):
    """解出 Z 后，两个梯度的 Z 和 NAC 的松弛密度共享纵向核与参考势。"""
    mf = td.mf

    def evaluate(rho, block, coords):
        return mf._numint.eval_xc_eff(mf.xc, rho, deriv=2, spin=1)[1:3]

    shape = (2, 4, *densities[0].shape[-2:])
    vxc = xp.zeros(shape) if with_vxc else None
    fxc = xp.zeros((len(densities), *shape))
    # Z 回代只计算纵向 GGA 核，MCOL 的自旋采样已在第一轮完成。
    samples = getattr(td, "collinear_samples", 0) if td.method == 1 else 0
    if is_gpu_mf(mf) and mf._numint._xc_type(mf.xc) == "GGA":
        samples = 1
    blocks = _xc_grid_blocks(mf, spin_coeff, occ, xc_cache, "longitudinal", evaluate,
                             samples=samples)
    for density, weight, (v, f), integrate in blocks:
        # 自旋守恒的第一轮已得到参考势。
        if with_vxc:
            for matrix, field in zip(vxc, v * weight):
                integrate(matrix, field)
        for out, dm in zip(fxc, densities):
            for matrix, field in zip(out, _longitudinal_field(density, dm, f, weight)):
                integrate(matrix, field)
    if with_vxc:
        vxc[:, 1:] *= -1
    fxc[:, :, 1:] *= -1
    return fxc, vxc


def _longitudinal_field(density, dm, fxc, weight):
    if backend.is_gpu:
        from gpu4pyscf.lib.cupy_helper import contract
    else:
        contract = np.einsum
    rho = xp.stack([density(d).reshape(-1, weight.size) for d in dm])
    return contract("axg,axbyg->byg", rho, fxc) * weight


@retry_xc
def _contract_mixed_sf_xc(td, spin_coeff, occ, left, right, xctype, xc_cache, *,
                          parallel=False, joint=None, adjoint_dms=None):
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
    联合求解时，由两个态的 T 同时构造各自的 f[T]+k[X,X]。
    """
    mf = td.mf
    nao = spin_coeff.shape[1]
    adjoint = adjoint_dms is not None
    gradient_dms = joint.dms if joint is not None else ()
    if adjoint:
        # 单态只有最后一项，双态按 LL、RR、LR 排列。
        gradient_dms = tuple(adjoint_dms[:-1])
    longitudinal = bool(gradient_dms) or adjoint
    fl, fr = (xp.zeros((4, nao, nao)) for _ in range(2))
    shape = ((len(adjoint_dms),) if adjoint else ()) + (2, 4, nao, nao)
    skip = xctype == "HF" or td.method == 2
    if not skip and not td.davidson:
        if td.method == 0:
            skip = xctype not in ("LDA", "GGA", "MGGA") or getattr(td, "collinear", False)
        elif td.method == 1:
            skip = td.collinear_samples < 0
    if skip:
        if adjoint and xctype != "HF":
            return fl, fr, _joint_relaxed_xc(td, spin_coeff, occ, adjoint_dms, xc_cache, False)[0]
        return fl, fr, xp.zeros(shape)
    kxc = xp.zeros(shape)
    cross = kxc[-1] if adjoint else kxc

    ni = mf._numint
    density_only = td.method == 0 and xctype == "GGA" and not longitudinal
    if td.method == 0:
        def evaluate(rho, block, coords):
            # ALDA0 的梯度和动能密度分量置零，与 MCOL 的三阶核不同，不能共用其缓存。
            if xctype == "GGA" and is_gpu_mf(mf):
                # 仅将横向核的自旋密度传给 LibXC，保留 rho 的梯度供纵向响应使用。
                rho_alda = rho if density_only else rho[:, 0]
            elif density_only:
                rho_alda = xp.zeros((2, 4, rho.shape[-1]), dtype=rho.dtype)
                rho_alda[:, 0] = rho
            else:
                rho_alda, _ = _alda0_rho_and_denom(xp, *rho, xctype)
            sf = alda0_kernel_values(
                ni, mf.xc, rho_alda, xctype, with_kxc=True, array_api=xp,
            )
            if longitudinal:
                # 只有横向核投影到密度分量，纵向 f[T] 仍需完整的 GGA 密度梯度。
                return (*sf, ni.eval_xc_eff(mf.xc, rho, deriv=2, spin=1)[2])
            return sf
    else:
        shift = normalize_mcol_grad_shift(getattr(td, "mcol_grad_shift", 0.0))
        transverse = _mcol_derivatives(ni, mf.xc, td.collinear_samples, xctype, 3, shift,
                                       gpu=is_gpu_mf(mf), parallel=parallel)

        def evaluate(rho, block, coords):
            # 梯度用总密度和磁化密度求 MCOL 横向核，须先把 (ρα, ρβ) 转到同一表示。
            # 只复用未加权的 fxc、kxc，跃迁密度和格点权重在本态对的收缩中再引入。
            rho_tmz = xp.stack((rho[0] + rho[1], rho[0] - rho[1]))
            key = ("spin_flip", block, mf.xc, xctype, 3, td.collinear_samples, shift)
            if longitudinal:
                # 联合路径只用本块一次，不缓存整套三阶核。纵向核仍按 α、β 求值。
                return (*transverse(rho_tmz), ni.eval_xc_eff(mf.xc, rho, deriv=2, spin=1)[2])
            return reference_xc_derivatives(
                getattr(td, "_meci_xc_blocks", None), key, rho_tmz,
                lambda: transverse(rho_tmz), coords=coords,
            )

    if gradient_dms:
        grad = kxc[:-1] if adjoint else xp.zeros((2, *kxc.shape))
    left, right = _sym(left), _sym(right)
    samples = td.collinear_samples if td.method == 1 else 0
    if td.method == 0 and longitudinal and xctype == "GGA" and is_gpu_mf(mf):
        # 按小磁化极限的求积点数估算块长，纵向 f[T] 仍用完整 GGA。
        samples = len(_ALDA0_GL_NODES)
    blocks = _xc_grid_blocks(
        mf, spin_coeff, occ, xc_cache, "spin_flip", evaluate, density_only=density_only,
        samples=samples,
        cache=None if longitudinal else getattr(td, "_meci_xc_blocks", None),
    )
    for density, weight, xc, integrate in blocks:
        # tl[z,g] 和 tr[z,g] 分别是式 (17) 的 ρ_{L,z}(g)、ρ_{R,z}(g)。
        tl, tr = (density(dm).reshape(-1, weight.size) for dm in (left, right))
        if td.method == 0:
            # 式 (35) 仅含 z=z'=y=0。令 m = ρ_0^α - ρ_0^β。
            # 𝒦_00 = (v̄_0^α - v̄_0^β) / m。
            # da、db 是 (f̄_00^{ασ} - f̄_00^{βσ} - ζ_σ 𝒦_00) / m，
            # 其中 ζ_α=+1、ζ_β=-1，横杠表示把梯度和动能密度分量置零。
            kernel, da, db = xc[:3]
            # 四行依次存 A_L、A_R、A^α、A^β，ALDA0 只写入密度分量 0。
            fields = xp.zeros((4, *tl.shape))
            fields[:, 0] = weight * xp.stack((
                kernel * tl[0], kernel * tr[0], da * tl[0] * tr[0], db * tl[0] * tr[0],
            ))
        else:
            # §3.3.3 的 MCOL 用 n=ρ^α+ρ^β、m=ρ^α-ρ^β。
            # kernel[z,z',g] = f_sf^MC，derivative[z,z',s,y,g] = ∂f_sf^MC/∂s_y，
            # s 依次取 n、m。𝒦=2 f_sf^MC，下面把这个 2 乘到格点权重里。
            kernel, derivative = xc[:2]
            fl_field, fr_field = xp.einsum("xyg,lyg,g->lxg", kernel, xp.stack((tl, tr)), 2 * weight)
            dn, dm = xp.einsum("xg,yg,xyszg,g->szg", tl, tr, derivative, 2 * weight)
            # ∂/∂ρ^α_y = ∂/∂n_y + ∂/∂m_y，∂/∂ρ^β_y = ∂/∂n_y - ∂/∂m_y。
            fields = (fl_field, fr_field, dn + dm, dn - dm)

        if gradient_dms:
            # 同一对跃迁密度给出梯度 LL、RR 和 NAC 的 LR，fl、fr 也各只积一次。
            for i, t in enumerate((tl, tr)):
                out = grad[i]
                wv = _longitudinal_field(density, gradient_dms[i], xc[-1], weight)
                if td.method == 0:
                    wv[:, 0] += xp.stack((da, db)) * (weight * t[0]**2)
                else:
                    dn, dm = xp.einsum("xg,yg,xyszg,g->szg", t, t, derivative, 2 * weight)
                    wv[0] += dn + dm
                    wv[1] += dn - dm
                for matrix, field in zip(out, wv):
                    integrate(matrix, field)

        if adjoint:
            wv = _longitudinal_field(density, adjoint_dms[-1], xc[-1], weight)
            fields = (fields[0], fields[1], fields[2] + wv[0], fields[3] + wv[1])
        for matrix, field in zip((fl, fr, *cross), fields):
            integrate(matrix, field)

    # 只对 1:4 槽取负，把电子坐标导数换成 AO 中心导数。
    fl[1:] *= -1
    fr[1:] *= -1
    kxc[..., 1:, :, :] *= -1
    if gradient_dms and not adjoint:
        grad[:, :, 1:] *= -1
        joint.rhs = joint.advance(zip((fl, fr), grad))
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
        if hasattr(density, "factor_l"):
            vj, vk = mf.get_jk(mf.mol, density, hermi=0)
        else:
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
