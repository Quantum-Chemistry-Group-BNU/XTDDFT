"""Backend dispatch and shared integral-derivative utilities for excited-state gradients."""

from contextvars import ContextVar
from functools import wraps
from types import ModuleType, SimpleNamespace

import numpy as np
import psutil
from pyscf import lib
from pyscf.grad import rhf as rhf_grad
from pyscf.grad.rhf import grad_nuc
from pyscf.scf import _vhf, jk as scf_jk

from ...utils.backend import get_array_module, require_cupy
from ..base import _gpu_oom, _gpu_ri_jk, _is_pbc_mf, _response_batches


def is_gpu_mf(mf) -> bool:
    return any(cls.__module__.startswith("gpu4pyscf") for cls in type(mf).__mro__)


def array_module(mf) -> ModuleType:
    return require_cupy() if is_gpu_mf(mf) else np


def asarray(mf, value):
    return array_module(mf).asarray(value)


def validate_gradient_backend(mf) -> None:
    if _is_pbc_mf(mf):
        raise NotImplementedError("Analytic gradients support molecular calculations only")
    if getattr(mf, "with_df", None) is not None:
        from . import _reference_family

        family = _reference_family(mf)
        if family not in ("uks", "roks"):
            raise NotImplementedError(
                "Density fitting analytic gradients support UKS and ROKS references"
            )
        if getattr(mf, "only_dfj", False):
            raise NotImplementedError(
                "DF gradients require RI-JK (only_dfj=False), not RI-J"
            )
    if is_gpu_mf(mf) and hasattr(mf, "xc"):
        if mf._numint._xc_type(mf.xc).upper() == "MGGA":
            raise NotImplementedError("GPU analytic gradients do not support MGGA")


def gpu_hcore_energy(grad, dm, dme):
    """Core and overlap derivatives, including a directional overlap weight for NAC."""
    if hasattr(grad, "_hcore_energy"):
        return grad._hcore_energy(dm, dme)
    # Older GPU4PySCF versions expose the nuclear attraction term separately.
    from gpu4pyscf.df import int3c2e
    from gpu4pyscf.grad import rhf
    mol, xp = grad.mol, require_cupy()
    return (rhf.contract_h1e_dm(mol, xp.asarray(grad.get_hcore(mol)), dm, hermi=1)
            + int3c2e.get_dh1e(mol, dm).get()
            - rhf.contract_h1e_dm(mol, xp.asarray(grad.get_ovlp(mol)), dme, hermi=1))


def df_occupied(mf, dm, occupied):
    # 参考态的单自旋密度为 C_occ C_occᵀ，直接复用轨道，不分解 AO 密度。
    if _gpu_ri_jk(mf) and dm.dtype == np.double and occupied.size:
        from gpu4pyscf.lib.cupy_helper import tag_array
        return tag_array(dm, factor_l=occupied, factor_r=occupied)
    return dm


def _transition_factors(left, amplitude, right):
    """为 D = L X Rᵀ 保留较窄的一侧，避免导数接口重新分解 AO 密度。"""
    # X 乘到较宽的一侧，使两个因子的列数均为 min(X.shape)，不截断奇异值。
    if amplitude.shape[0] <= amplitude.shape[1]:
        right = right @ amplitude.T
    else:
        left = left @ amplitude
    return left, right


def df_transition(dm, left, amplitude, right):
    from gpu4pyscf.lib.cupy_helper import tag_array

    left, right = _transition_factors(left, amplitude, right)
    return tag_array(dm, factor_l=left, factor_r=right)


def df_transpose(dm):
    # 实跃迁密度满足 Dᵀ = R Lᵀ。CuPy 转置只交换数组轴，因子需手动交换。
    if hasattr(dm, "factor_l"):
        from gpu4pyscf.lib.cupy_helper import tag_array
        return tag_array(dm.T, factor_l=dm.factor_r, factor_r=dm.factor_l)
    return dm.T


def sf_transition_pair(mf, dm, left, amplitude, right):
    # 交换积分导数需要 D 和 Dᵀ。两者只需构造一次因子，翻转方向由调用方的轨道顺序决定。
    if _gpu_ri_jk(mf) and dm.dtype == np.double and amplitude.size:
        dm = df_transition(dm, left, amplitude, right)
    return [dm, df_transpose(dm)]


def df_spin_batch(dm, factors):
    """只在因子末尾补零，保留两自旋原有的密度和 J/K 批次。"""
    from gpu4pyscf.lib.cupy_helper import tag_array

    rank = max(left.shape[1] for left, _ in factors)
    left, right = require_cupy().zeros((2, *dm.shape[:2], rank))
    for i, (a, b) in enumerate(factors):
        left[i, :, :a.shape[1]] = a
        right[i, :, :b.shape[1]] = b
    return tag_array(dm, factor_l=left, factor_r=right)


def sc_q_dm(dm, transition, doo, dvv):
    # X = L C_occᵀ，T = L Lᵀ + C_occ T_oo C_occᵀ。保留原来的 (Tα,Tβ,Xα,Xβ)。
    xp = require_cupy()
    factors = []
    for (x, _), oo, vv in zip(transition, doo, dvv):
        if not hasattr(x, "factor_l"):
            return dm
        left, right = x.factor_l, x.factor_r
        if oo.shape[0] < vv.shape[0]:
            factors.append((xp.hstack((left, right @ oo)), xp.hstack((left, right))))
        else:
            # 虚轨道更少时 L = C_vir，T = L T_vv Lᵀ - R Rᵀ。
            factors.append((xp.hstack((left @ vv, -right)), xp.hstack((left, right))))
    factors.extend((x.factor_l, x.factor_r) for x, _ in transition)
    return df_spin_batch(dm, factors)


def _df_response_dm(mf, dm):
    """Preserve small NAC response densities in GPU RI-JK and its derivatives."""
    if not _gpu_ri_jk(mf) or hasattr(dm, "factor_l") or hasattr(dm, "mo_coeff"):
        return dm
    # GPU4PySCF 1.9.4 drops singular values below 1e-8, sometimes every column.
    # Retain existing low-rank factors above. For a dense response use D = D Iᵀ.
    from gpu4pyscf.lib.cupy_helper import tag_array
    xp = require_cupy()
    eye = xp.eye(dm.shape[-1], dtype=dm.dtype)
    # 三维批次共享同一右因子，RI-K 每个辅助基分块只需变换 I 一次。
    right = eye if dm.ndim == 3 else xp.broadcast_to(eye, dm.shape)
    return tag_array(dm, factor_l=dm, factor_r=right)


def df_reference_exchange(mf, reference, relaxed, occupied):
    """Factor the occupied side of the two reference exchange contributions."""
    a, b = reference
    ra, rb = relaxed
    ca, cb = occupied
    if getattr(mf.mo_coeff, "ndim", None) == 2:
        # The RO closed shell is shared. Only alpha has the open-shell columns.
        return ((a - b, ra, ca[:, cb.shape[1]:]), (b, ra + rb, cb))
    return ((a, ra, ca), (b, rb, cb))


def _df_derivative_opt(mol, auxmol, omega):
    from gpu4pyscf.df.grad.rhf import Int3c2eOpt

    # 积分核显式传 omega。GPU4PySCF 1.9.4 另据 mol.omega 选择度量分解。
    # 长程与 SCF 一样先尝试 Cholesky，避免提前丢弃小的正特征值。
    with mol.with_range_coulomb(min(omega, 0.)), auxmol.with_range_coulomb(omega):
        return Int3c2eOpt(mol, auxmol).build()


def sc_jk_derivatives(td, reference, relaxed, transition, hyb, alpha, omega, delta=None,
                      *, occupied=None, gpu_jk=None):
    """XTDA、UTDA 的积分导数。常规积分的全程 J/K 与 ΔA 共用一次遍历。"""
    if gpu_jk is None:
        gpu_jk = jk_energies_per_atom
    mf = td.base._scf
    xp = array_module(mf)
    fitted = getattr(mf, "with_df", None) is not None
    # 对称与反对称跃迁的平方差对应 (X,Xᵀ)。J 只取总电荷，K 分自旋。
    xa, xb = transition
    x = xa[0] + xb[0]
    pairs, jf, kf = [[x, x.T]], [2.], [0.]
    de = 0
    # RI-JK 直接收缩 (2D+R,R)，第二侧用占据轨道作精确因子。
    # 大体系若单对交换中间量也放不下，仍走原来的主机分块路径。
    paired = (fitted and occupied is not None and td.auxbasis_response and _gpu_ri_jk(mf)
              and 2 * mf.with_df.auxmol.nao * mf.mol.nao * occupied[0].shape[1] * 8
              <= gpu_available_memory() // 4)
    if fitted and not paired:
        from gpu4pyscf.df.grad.uhf import _jk_energy_per_atom
        from ._df_host_oo import jk_energy_per_atom_host_oo, should_use_host_oo
        # RI 的密度分解有筛选阈值，保留原来两次分解的顺序和辅助基响应。
        z = xp.stack([.5 * (d + d.T) for d in relaxed])
        total = z + xp.stack(reference)

        def get_veff_df(dm, j, k, op):
            auxmol = mf.with_df.auxmol
            int3c2e_opt = _df_derivative_opt(mf.mol, auxmol, op)
            fn = (jk_energy_per_atom_host_oo
                  if should_use_host_oo(int3c2e_opt.mol, auxmol, dm, hermi=1)
                  else _jk_energy_per_atom)
            return fn(int3c2e_opt, dm, j, k, hermi=1,
                      auxbasis_response=td.auxbasis_response,
                      verbose=td.verbose, omega=op) * .5

        def reference_term(j, k, op):
            return 2 * (get_veff_df(total, j, k, op) - get_veff_df(z, j, k, op))

        de = reference_term(1., hyb, 0.)
        if omega:
            de += reference_term(0., alpha - hyb, omega)
    else:
        # E(D+R)-E(D) = E(2D+R,R)，D 是弛豫密度的对称部分。
        a, b = reference
        ra, rb = (d + d.T + r for d, r in zip(relaxed, reference))
        pairs.append([ra + rb, a + b])
        jf.append(1.)
        kf.append(0.)
    if hyb or omega:
        exchange = [xa, xb]
        weights = [4., 4.]
        if paired:
            for r, d, c in df_reference_exchange(mf, reference, (ra, rb), occupied):
                if c.size:
                    exchange.append([_df_response_dm(mf, d), df_occupied(mf, r, c)])
                    weights.append(2.)
        elif not fitted:
            exchange.extend(([ra, a], [rb, b]))
            weights.extend((2., 2.))
        pairs.extend(exchange)
        jf.extend([0.] * len(exchange))
        kf.extend(hyb * w for w in weights)
        if omega:
            de += gpu_jk(mf, exchange, k_factor=[(alpha - hyb) * w for w in weights],
                                      omega=omega, sum_results=True)
    if delta is not None:
        spin, corr = delta
        # ΔA 密度可能小于 DF 分解阈值，将尺度移入 K 系数。
        scale = float(abs(corr).max()) if fitted else 1.
        if scale:
            pairs.append([spin, corr / scale])
            jf.append(0.)
            kf.append(-4 * scale)
    return de + gpu_jk(mf, pairs, jf, kf, sum_results=True)


def _df_pair_work(mf, pair, exchange):
    # 两侧 AO 密度和两个 naux × rank1 × rank2 交换张量。未知秩按满秩预留。
    work = 2 * mf.mol.nao**2
    if exchange:
        a, b = (getattr(dm, "factor_l", dm).shape[1] for dm in pair)
        work += 2 * mf.with_df.auxmol.nao * a * b
    return work * np.dtype(np.double).itemsize


def jk_energies_per_atom(
        mf, dm_list, j_factor=None, k_factor=None,
        omega=None, lr_factor=None, sr_factor=None,
        hermi=0, sum_results=False, verbose=None
    ):
    """
    Computes a set of first-order derivatives of J/K contributions for each
    element (density matrix or a pair of density matrices) in dm_pairs.

    This function supports evaluating multiple sets of energy derivatives in a
    single call. Additionally, for each set, the two density matrices for the
    four-index Coulomb integrals can be different.

    Args:
        dm_list :
            A list of density-matrix-pairs [[dm, dm], [dm, dm], ...].
            Each element corresponds to one set of energy derivative.
        j_factor :
            A list of factors for Coulomb (J) term
        k_factor :
            A list of factors for Coulomb (K) term
        hermi :
            No effects
        sum_results : bool
            If True, aggregate all sets of derivatives into a single result.

    Returns:
        An array of shape ``(*, Natm, 3)`` if ``sum_results`` is ``False``; otherwise,
        an array of shape ``(Natm, 3)``.
    """
    if getattr(mf, "with_df", None) is not None:
        validate_gradient_backend(mf)
        if lr_factor is not None or sr_factor is not None:
            raise NotImplementedError(
                "DF derivatives use separate full-range and long-range calls"
            )
        return df_jk_energies_per_atom(
            mf, dm_list, j_factor, k_factor, omega=omega, hermi=hermi,
            sum_results=sum_results, verbose=verbose,
        )
    from gpu4pyscf.grad.tdrhf import _jk_energies_per_atom
    xp = array_module(mf)
    vhfopt = mf._opt_gpu.get(omega)
    if vhfopt is None:
        from gpu4pyscf.scf.jk import _VHFOpt
        # For LDA and GGA, only mf._opt_jengine is initialized
        mol = mf.mol
        with mol.with_range_coulomb(omega):
            vhfopt = mf._opt_gpu[omega] = _VHFOpt(mol, mf.direct_scf_tol).build()
    if isinstance(dm_list, xp.ndarray) and dm_list.ndim == 2:
        dm_list = dm_list[None]
    n = len(dm_list)
    if any(f is not None and len(f) != n for f in (j_factor, k_factor)):
        raise ValueError("J/K factor counts must match the density-pair count")

    def apply(i, j):
        jf = None if j_factor is None else j_factor[i:j]
        kf = None if k_factor is None else k_factor[i:j]
        return _jk_energies_per_atom(
            vhfopt, dm_list[i:j], jf, kf, omega=omega, lr_factor=lr_factor,
            sr_factor=sr_factor, sum_results=sum_results, verbose=verbose,
        )

    if not sum_results:
        return apply(0, n)
    # 两侧密度都要转换到排序后的 AO 基，按每对八个方阵给转换工作区留余量。
    work = 8 * vhfopt.sorted_mol.nao**2 * np.dtype(np.double).itemsize
    return _response_batches(apply, n, work, axis=None)


def df_jk_energies_per_atom(mf, dm_list, j_factor=None, k_factor=None,
                           omega=None, hermi=0, sum_results=False, verbose=None, *, opt=None):
    """GPU4PySCF's density-pair derivative, including auxiliary-basis response.

    Use the same interface as gpu4pyscf.df.grad.tduks_sf (1.8.1). Preserve
    nonsymmetric transition densities: in particular, [X, X.T] is not [X, X].
    The backend includes both three-center and metric derivatives.
    """
    from gpu4pyscf.df.grad.tdrhf import Gradients

    grad = SimpleNamespace(base=SimpleNamespace(_scf=mf), auxbasis_response=True)
    if isinstance(dm_list, (list, tuple)):
        n = len(dm_list)
        if any(f is not None and len(f) != n for f in (j_factor, k_factor)):
            raise ValueError("J/K factor counts must match the density-pair count")
        if omega and omega > 0 and k_factor is not None and (j_factor is None or not any(j_factor)):
            from gpu4pyscf.df.grad.tdrhf import _jk_energies_per_atom
            auxmol = mf.with_df.auxmol
            mf.with_df.reset()
            opt = _df_derivative_opt(mf.mol, auxmol, omega)
            return _jk_energies_per_atom(opt, dm_list, None, k_factor, sum_results,
                                         verbose=verbose, omega=omega)
    if isinstance(dm_list, (list, tuple)) and (len(dm_list) > 1 or opt is not None):
        if (sum_results and not omega and isinstance(hermi, int) and is_gpu_mf(mf)
                and all(isinstance(p, (tuple, list)) and len(p) == 2 for p in dm_list)):
            # 纯 J 对单独成批，避免生成交换中间量。保留列表语义和辅助基响应。
            total = 0
            j_only, with_k = [], []
            for i in range(n):
                group = with_k if k_factor is not None and k_factor[i] != 0 else j_only
                group.append(i)
            for ids, factors in ((j_only, None), (with_k, k_factor)):
                if not ids:
                    continue

                def apply(start, stop):
                    batch = ids[start:stop]
                    jf = [j_factor[i] for i in batch] if j_factor is not None else None
                    kf = [factors[i] for i in batch] if factors is not None else None
                    pairs = [dm_list[i] for i in batch]
                    jf = jf if jf and any(jf) else None
                    if opt is not None:
                        from gpu4pyscf.df.grad.tdrhf import _jk_energies_per_atom
                        return _jk_energies_per_atom(opt, pairs, jf, kf, True, verbose=verbose, omega=0.)
                    return Gradients.jk_energies_per_atom(
                        grad, pairs, jf, kf,
                        omega=0., hermi=hermi, sum_results=True, verbose=verbose)

                work = max(_df_pair_work(mf, dm_list[i], factors is not None) for i in ids)
                total += _response_batches(apply, len(ids), work, axis=None)
            return total
        # 逐对路径保留输出顺序、长程算符及各对的对称性。
        results = []
        total = None
        for i, pair in enumerate(dm_list):
            jf = None if j_factor is None else j_factor[i:i+1]
            kf = None if k_factor is None else k_factor[i:i+1]
            if jf is not None and jf[0] == 0 and kf is not None and kf[0] != 0:
                jf = None
            result = Gradients.jk_energies_per_atom(
                grad, [pair], jf, kf,
                omega=0.0 if omega is None else omega,
                hermi=hermi if isinstance(hermi, int) else hermi[i:i+1],
                sum_results=sum_results, verbose=verbose,
            )
            if sum_results:
                if total is None:
                    total = result
                else:
                    total += result
            else:
                results.append(result)
        return total if sum_results else np.concatenate(results, axis=0)
    return Gradients.jk_energies_per_atom(
        grad, dm_list, j_factor, k_factor,
        omega=0.0 if omega is None else omega, hermi=hermi,
        sum_results=sum_results, verbose=verbose,
    )


def nuclear_gradient(mf, atmlst=None):
    return asarray(mf, grad_nuc(mf.mol, atmlst))


def cpu_df_get_jk(mf_grad, dm, hyb, alpha, omega, hermi=0, with_j=True):
    """DF AO derivatives with hybrid-scaled exchange and its auxiliary response.

    NumPy arithmetic does not scale PySCF's .aux metadata automatically.
    Scale it explicitly before combining full- and long-range exchange.
    """
    from pyscf import lib

    mf_grad.auxbasis_response = True
    with_k = hyb != 0 or alpha != 0
    vj, vk = mf_grad.get_jk(dm=dm, hermi=hermi, with_j=with_j, with_k=with_k)
    if with_k:
        kaux = vk.aux * hyb
        vk = np.asarray(vk) * hyb
        if omega != 0:
            vk_lr = mf_grad.get_jk(dm=dm, hermi=hermi, with_j=False, omega=omega)[1]
            vk += np.asarray(vk_lr) * (alpha - hyb)
            kaux += vk_lr.aux * (alpha - hyb)
        vk = lib.tag_array(vk, aux=kaux)
    return vj, vk


def cpu_df_td_aux(vj, vk, response_scale):
    """Auxiliary-center derivatives for the existing spin-resolved density ordering.

    Per spin: [P, D] for SF; [P, D, X, X.T] for SC.
    D is the response density stored by the caller (normalization differs).
    response_scale converts the stored response density to the relaxed one.
    PySCF .aux[i,j] differentiates one auxiliary side; cross terms need both.
    """
    nblock = len(vj) // 2
    ground = np.array([0, nblock])
    response = ground + 1
    ja = vj.aux
    aux = ja[np.ix_(ground, ground)].sum(axis=(0, 1))
    aux += response_scale * (ja[np.ix_(ground, response)].sum(axis=(0, 1))
                             + ja[np.ix_(response, ground)].sum(axis=(0, 1)))
    if vk is not None:
        ka = vk.aux
        aux -= ka[ground, ground].sum(axis=0)
        aux -= response_scale * (ka[ground, response] + ka[response, ground]).sum(axis=0)
    if nblock == 4:
        x, xt = ground + 2, ground + 3
        # X = Xa + Xb enters J(X, X) once. Each .aux term differentiates one side.
        aux += 2 * ja[np.ix_(x, x)].sum(axis=(0, 1))
        if vk is not None:
            aux -= (ka[x, xt] + ka[xt, x]).sum(axis=0)
    return aux


def supports_cpu_full_range_jk_derivatives():
    return hasattr(_vhf, "_VHFOpt") and hasattr(rhf_grad, "_calc_q_cond")


def cpu_full_range_jk_derivatives(mol, j_dms, k_dms):
    # Same screened int2e_ip1 and AO symmetry as PySCF's RHF gradient.
    opt = _vhf._VHFOpt(mol, "int2e_ip1", "CVHFgrad_jk_prescreen",
                       dmcondname="CVHFnr_dm_cond1")
    opt.q_cond = rhf_grad._calc_q_cond(mol, opt)
    scripts = ("ijkl,lk->s1ij",) * len(j_dms) + ("ijkl,jk->s1il",) * len(k_dms)
    result = -np.asarray(scf_jk.get_jk(
        mol, (*j_dms, *k_dms), scripts, intor="int2e_ip1", aosym="s2kl", comp=3, vhfopt=opt,
    ))
    return result[:len(j_dms)], result[len(j_dms):]


def cpu_td_full_range_jk_derivatives(mol, dm, extra_k=()):
    """Build the spin-summed J and directional K for a CPU TDA gradient."""
    spin_dm = dm.reshape(2, -1, *dm.shape[-2:])
    charge = spin_dm[0] + spin_dm[1]
    # Both SC transition directions give the same J.
    j_inputs = charge[:3] if len(charge) == 4 else charge
    j, k = cpu_full_range_jk_derivatives(mol, j_inputs, (*dm, *extra_k))
    if len(charge) == 4:
        j = j[[0, 1, 2, 2]]
    return j, k[:len(dm)], k[len(dm):]


def xc_cache_budget(mf):
    # 以 PySCF 剩余预算和系统可用内存中较小者为准，留出 AO 和响应工作区。
    free = max(0, int((mf.max_memory - lib.current_memory()[0]) * 1e6))
    return min(free, psutil.virtual_memory().available) // 4


def gpu_available_memory():
    from gpu4pyscf.lib.cupy_helper import get_avail_mem

    # 包括 CuPy 池内可复用的空闲块，但不能超过用户设置的显存池上限。
    pool = require_cupy().get_default_memory_pool()
    free = get_avail_mem()
    limit = pool.get_limit()
    return min(free, max(0, limit - pool.used_bytes())) if limit else free


def mcol_block_size(free, nao, samples):
    # GGA 三阶核的临时张量随格点数和采样数线性增长。按 A100 实测预留
    # 每点每采样 16 KiB，另计 AO 导数和工作区，只使用一半可用显存。
    per_grid = 16384 * samples + 20 * nao * 8
    # 以 512 点为步长，避免显存稍低于阈值时整块减半。
    size = int(free // (2 * per_grid))
    return min(16384, max(256, size // 512 * 512))


# 每次积分独立记录块长，嵌套的 Z 响应不能改变外层网格。
_xc_block = ContextVar("xc_block", default=None)


def retry_xc(integrate):
    @wraps(integrate)
    def run(*args, **kwargs):
        token = _xc_block.set(0)
        try:
            while True:
                try:
                    return integrate(*args, **kwargs)
                except (MemoryError, RuntimeError) as err:
                    size = _xc_block.get()
                    if size <= 256 or not _gpu_oom(err):
                        raise
                    # 一块可能已写入部分 AO 矩阵，减半后从空累加器重新积分。
                    _xc_block.set(max(256, size // 2))
        finally:
            _xc_block.reset(token)
    return run


def gpu_sf_block_loop(ni, mol, grids, nao, deriv, samples=0, cache=None):
    from gpu4pyscf.dft import numint

    if not hasattr(grids, "get_non0ao_idx") or not hasattr(numint, "_sparse_index"):
        yield from ni.block_loop(mol, grids, nao, deriv)
        return

    size = numint.MIN_BLK_SIZE
    if samples > 0:
        size = mcol_block_size(gpu_available_memory(), mol.nao, samples)
        if cache is not None:
            size = min(size, cache["blksize"])
    limit = _xc_block.get()
    size = min(size, limit or size, grids.size)
    if limit is not None:
        _xc_block.set(size)
    if size == numint.MIN_BLK_SIZE or grids.size <= min(size, numint.MIN_BLK_SIZE):
        yield from ni.block_loop(mol, grids, nao, deriv)
    else:
        yield from _gpu_grid_blocks(ni, mol, grids, deriv, size)
    # 循环结束后的回代不能触发重算，否则联合求解器会被推进两次。
    if limit is not None:
        _xc_block.set(0)


def _gpu_grid_blocks(ni, mol, grids, deriv, size):
    from gpu4pyscf.dft import numint

    # GPU4PySCF 1.9 的 block_loop 与筛选表共用全局块长，改用局部筛选。
    opt = ni.gdftopt
    ao_loc = mol.ao_loc_nr()
    for start in range(0, grids.size, size):
        coords = grids.coords[start:start + size]
        pad, idx, shells, offsets, loc = numint._sparse_index(
            mol, coords, opt.l_ctr_offsets, ao_loc, opt)
        ao = numint.eval_ao(mol, coords, deriv, gdftopt=opt, transpose=False,
                            screening_info=(len(idx), shells, loc, offsets))
        if pad:
            ao[..., -pad:, :] = 0
        yield ao, idx, grids.weights[start:start + size], coords


def reference_xc_derivatives(cache, key, rho, evaluate, *, coords=None):
    if cache is None:
        return evaluate()
    entry = cache["blocks"].get(key)
    # 梯度与 NAC 的内存预算可能不同，同一块号未必覆盖同一批格点。
    # 三阶核对密度敏感，坐标顺序、密度值和精度都一致时才能复用。
    if (entry is not None and rho.dtype == entry[0].dtype
            and get_array_module(rho).array_equal(rho, entry[0])
            and get_array_module(coords).array_equal(coords, entry[1])):
        cache["hits"] += 1
        return entry[2:]

    values = evaluate()
    cache["misses"] += 1
    # 格点循环可能复用输入缓冲区。为下次核对保留独立快照，并把快照也计入预算。
    size = rho.nbytes + sum(value.nbytes for value in values if value is not None)
    if coords is not None:
        size += coords.nbytes
    # 同一键下的格点或密度有变化时保留原条目。超预算时照常求值，跳过存储。
    if entry is None and cache["bytes"] + size <= cache.get("budget", 128 * 1024**2):
        # MCOL 横向核是完整自旋张量的切片。只保留投影，避免缓存占用超出预算。
        if not isinstance(rho, np.ndarray) and key[0] == "spin_flip":
            values = tuple(v.copy() if getattr(v, "base", None) is not None else v for v in values)
        cache["blocks"][key] = (rho.copy(), None if coords is None else coords.copy(), *values)
        cache["bytes"] += size
    return values
