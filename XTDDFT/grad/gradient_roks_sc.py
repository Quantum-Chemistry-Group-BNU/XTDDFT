#!/usr/bin/env python
"""Analytic excited-state nuclear gradients for molecular ROKS XTDA."""

import sys
import types
from functools import partial

from pyscf import lib, __config__
from pyscf.lib import logger
from pyscf.grad import uhf as uhf_grad
from pyscf.grad import rohf as rohf_grad
from pyscf.grad import tdrks as tdrks_grad

from ..xtda import _st2so
from ...utils.backend import asnumpy
from ...utils.hxc_part import cpu_tda_gga_eval_mat
from . import _validate_gradient_solution
from ._backend import (
    array_module, is_gpu_mf, nuclear_gradient, ucphf_module,
    cpu_df_get_jk, cpu_df_td_aux, validate_gradient_backend, df_jk_energies_per_atom,
    cpu_td_full_range_jk_derivatives, supports_cpu_full_range_jk_derivatives,
    reference_xc_derivatives,
)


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
    ejk = _jk_energies_per_atom(vhfopt, dm_list, j_factor, k_factor,
                                omega=omega, lr_factor=lr_factor, sr_factor=sr_factor,
                                sum_results=sum_results, verbose=verbose)
    return ejk


def _contract_xc_kernel(td_grad, xc_code, dmvo, dmoo=None, with_vxc=True,
                        with_kxc=True, max_memory=2000, *, xc_cache=None, with_value=True, combine_fock=False):
    """在固定格点上收缩参考态的纵向半局域 XC 势和核。

    参考密度 ρ_z^σ(g) 由 td_grad.base._scf 的轨道和占据数给出。
    v、f、k 均在该参考密度处求值。
    z 是密度、梯度或动能密度分量，σ 是自旋，g 是求积权重为 w_g 的格点。
    B^z_{μν}(g) 是该分量对应的 AO 积，例如 B^0_{μν} = χ_μ χ_ν。

    dmvo、dmoo 是形状为 (2, nao, nao) 的 AO 权重矩阵，依次存 α、β。
    dmvo 先取对称部分。可选的 dmoo 按对称矩阵传入。对任一输入 Y，定义
    ρ^σ_{Y,z}(g) = Σ_{μν} Y^σ_{μν} B^z_{μν}(g)。
    记 v_z^σ = ∂ε_XC/∂ρ_z^σ、f^{στ}_{zy} = ∂v_z^σ/∂ρ_y^τ，
    k^{στκ}_{zyl} = ∂f^{στ}_{zy}/∂ρ_l^κ。四个返回值各自使用以下格点权重 u。

    f1vo、f1oo
        u_y^τ[Y](g) = w_g Σ_{σ,z} ρ^σ_{Y,z}(g) f^{στ}_{zy}(g)。
        f1vo 取 Y=dmvo。f1oo 取 Y=dmoo，省略 dmoo 时返回 None。
    v1ao
        u_z^σ(g) = w_g v_z^σ(g)。with_vxc=False 时返回 None。
    k1ao
        u_l^κ[Y,Z](g) = w_g Σ_{σ,z,τ,y} ρ^σ_{Y,z}(g) ρ^τ_{Z,y}(g) k^{στκ}_{zyl}(g)。
        此处双线性收缩取 Y=Z=dmvo。with_kxc=False 时返回 None。

    每个启用的数组 M 的形状为 (2, 4, nao, nao)，第一轴是收缩后保留的输出自旋。
    M[τ,0,μ,ν] = Σ_{g,y} u_y^τ(g) B^y_{μν}(g)。
    M[τ,1:4,μ,ν] 按 x、y、z 存同一收缩对左侧 AO 中心的导数，
    即将 B^y_{μν} 换为单侧 b^y_{μν}。积分函数计算的是电子坐标导数，
    所以保存前对这三个槽取负。返回值供调用处按原子 AO 行收缩。

    对任意固定的 AO 权重 Y，势矩阵 V^σ_{μν} = Σ_{g,z} w_g v_z^σ B^z_{μν}
    的显式核导数满足
    Σ_{σ,μν} Y^σ_{μν} ∂_ξ V^σ_{μν}
        = Σ_{g,σ,z} w_g v_z^σ ∂_ξρ^σ_{Y,z} + Σ_{g,τ,y} u_y^τ[Y] ∂_ξρ_y^τ。
    第一项来自 AO 积的变化，第二项来自 XC 势随参考密度的变化。
    见 sftda_up_analytic_nac.pdf 式 (49)–(51) 的单侧矩阵及按原子收缩形式。

    LDA、GGA、MGGA 沿用 mf.grids 的坐标和权重。HF 的已启用数组为零，
    含非局域相关项的半局域路径会抛出 NotImplementedError。
    xc_cache 供解析 NAC 在固定参考态和格点分块下复用 v、f、k。
    CPU GGA 的 combine_fock 把 f(T)+k(X,X) 一起存入 f1oo。此时 k1ao 为零。
    with_value=False 时只累加 CPU GGA 的三个导数槽。
    """
    mol = td_grad.mol
    mf = td_grad.base._scf
    grids = mf.grids
    ni = mf._numint
    xctype = ni._xc_type(xc_code)
    gpu = is_gpu_mf(mf)
    xp = array_module(mf)
    mo_coeff = xp.asarray(mf.mo_coeff)
    mo_occ = xp.asarray(mf.mo_occ)
    nao = mo_coeff[0].shape[0]
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    dmvo = xp.asarray(((dmvo[0] + dmvo[0].T) * .5,
                       (dmvo[1] + dmvo[1].T) * .5))
    if dmoo is not None:
        dmoo = xp.asarray(dmoo)

    eval_mol = mol
    if gpu:
        if not all(xcfun.on_gpu
                   for xcfun, _ in ni._init_xcfuns(xc_code, spin=1)):
            raise NotImplementedError(
                f"GPU analytic gradients require GPU-native LibXC components; "
                f"{xc_code!r} would use a CPU fallback"
            )
        from gpu4pyscf.grad import tdrks as gpu_tdrks_grad
        from gpu4pyscf.lib.cupy_helper import contract as gpu_contract

        opt = getattr(ni, "gdftopt", None)
        if opt is None:
            ni.build(mol, grids.coords)
            opt = ni.gdftopt
        eval_mol = opt._sorted_mol
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])
        dmvo = opt.sort_orbitals(dmvo, axis=[1, 2])
        if dmoo is not None:
            dmoo = opt.sort_orbitals(dmoo, axis=[1, 2])

    f1vo = xp.zeros((2,4,nao,nao))
    deriv = 2
    if dmoo is not None:
        f1oo = xp.zeros((2,4,nao,nao))
    else:
        f1oo = None
    if with_vxc:
        v1ao = xp.zeros((2,4,nao,nao))
    else:
        v1ao = None
    if with_kxc:
        k1ao = xp.zeros((2,4,nao,nao))
        deriv = 3
    else:
        k1ao = None

    if xctype == 'HF':
        return f1vo, f1oo, v1ao, k1ao
    elif xctype == 'LDA':
        fmat_, ao_deriv = (
            (gpu_tdrks_grad._lda_eval_mat_ if gpu else tdrks_grad._lda_eval_mat_), 1
        )
    elif xctype == 'GGA':
        fmat_ = gpu_tdrks_grad._gga_eval_mat_ if gpu else partial(
            cpu_tda_gga_eval_mat, with_value=with_value,
        )
        ao_deriv = 2
    elif xctype == 'MGGA':
        fmat_, ao_deriv = (
            (gpu_tdrks_grad._mgga_eval_mat_ if gpu else tdrks_grad._mgga_eval_mat_), 2
        )
        logger.warn(td_grad, 'TDUKS-MGGA Gradients may be inaccurate due to grids response')
    else:
        raise NotImplementedError(f'td-uks for functional {xc_code}')

    if mf.do_nlc():
        raise NotImplementedError("TDDFT gradient with NLC contribution is not supported yet. "
                                  "Please set exclude_nlc field of tdscf object to True, "
                                  "which will turn off NLC contribution in the whole TDDFT calculation.")

    if gpu:
        block_loop = ni.block_loop(eval_mol, grids, nao, ao_deriv)
    else:
        block_loop = ni.block_loop(mol, grids, nao, ao_deriv, max_memory)

    combine_fock = combine_fock and not gpu and xctype == 'GGA' and dmoo is not None and with_kxc
    gradient_cache = None if gpu else getattr(td_grad.base, "_meci_xc_blocks", None)
    for block, (ao, mask, weight, coords) in enumerate(block_loop):
        if xctype == 'LDA':
            ao0 = ao[0]
        else:
            ao0 = ao
        if gpu:
            coeff_a = mo_coeff[0, mask]
            coeff_b = mo_coeff[1, mask]
            dmvo_a = dmvo[0, mask[:, None], mask]
            dmvo_b = dmvo[1, mask[:, None], mask]
        else:
            coeff_a, coeff_b = mo_coeff
            dmvo_a, dmvo_b = dmvo

        def reference_xc():
            rho = xp.asarray((
                ni.eval_rho2(eval_mol, ao0, coeff_a, mo_occ[0], mask, xctype, with_lapl=False),
                ni.eval_rho2(eval_mol, ao0, coeff_b, mo_occ[1], mask, xctype, with_lapl=False),
            ))
            # 纵向核按 (ρα, ρβ) 求值，不能和总密度、磁化密度表示的横向核混用。
            # 把导数阶数纳入键，避免 NAC 请求三阶核时误取只有二阶导数的结果。
            key = ("longitudinal", block, xc_code, xctype, deriv)
            return reference_xc_derivatives(
                gradient_cache, key, rho, lambda: ni.eval_xc_eff(xc_code, rho, deriv, xctype=xctype)[1:],
                coords=coords,
            )

        if xc_cache is None:
            vxc, fxc, kxc = reference_xc()
        else:
            vxc, fxc, kxc = xc_cache.get(("longitudinal", deriv, block), reference_xc)

        rho1 = xp.asarray((
            ni.eval_rho(eval_mol, ao0, dmvo_a, mask, xctype, hermi=1, with_lapl=False),
            ni.eval_rho(eval_mol, ao0, dmvo_b, mask, xctype, hermi=1, with_lapl=False),
        ))
        if xctype == 'LDA':
            rho1 = rho1[:,xp.newaxis].copy()
        if gpu:
            tmp = gpu_contract('axg,axbyg->byg', rho1, fxc)
            wv = gpu_contract('byg,g->byg', tmp, weight)
        else:
            wv = xp.einsum('axg,axbyg,g->byg', rho1, fxc, weight)
        fmat_(eval_mol, f1vo[0], ao, wv[0], mask, shls_slice, ao_loc)
        fmat_(eval_mol, f1vo[1], ao, wv[1], mask, shls_slice, ao_loc)

        if dmoo is not None:
            if gpu:
                dmoo_a = dmoo[0, mask[:, None], mask]
                dmoo_b = dmoo[1, mask[:, None], mask]
            else:
                dmoo_a, dmoo_b = dmoo
            rho2 = xp.asarray((
                ni.eval_rho(eval_mol, ao0, dmoo_a, mask, xctype, hermi=1, with_lapl=False),
                ni.eval_rho(eval_mol, ao0, dmoo_b, mask, xctype, hermi=1, with_lapl=False),
            ))
            if xctype == 'LDA':
                rho2 = rho2[:,xp.newaxis].copy()
            if gpu:
                tmp = gpu_contract('axg,axbyg->byg', rho2, fxc)
                wv = gpu_contract('byg,g->byg', tmp, weight)
            else:
                wv = xp.einsum('axg,axbyg,g->byg', rho2, fxc, weight)
            if combine_fock:
                fock_field = wv
            else:
                fmat_(eval_mol, f1oo[0], ao, wv[0], mask, shls_slice, ao_loc)
                fmat_(eval_mol, f1oo[1], ao, wv[1], mask, shls_slice, ao_loc)
        if with_vxc:
            wv = vxc * weight
            fmat_(eval_mol, v1ao[0], ao, wv[0], mask, shls_slice, ao_loc)
            fmat_(eval_mol, v1ao[1], ao, wv[1], mask, shls_slice, ao_loc)
        if with_kxc:
            if gpu:
                tmp = gpu_contract('axg,axbyczg->byczg', rho1, kxc)
                tmp = gpu_contract('byg,byczg->czg', rho1, tmp)
                wv = gpu_contract('czg,g->czg', tmp, weight)
            else:
                wv = xp.einsum(
                    'axg,byg,axbyczg,g->czg', rho1, rho1, kxc, weight
                )
            if combine_fock:
                wv += fock_field
                fmat_(eval_mol, f1oo[0], ao, wv[0], mask, shls_slice, ao_loc)
                fmat_(eval_mol, f1oo[1], ao, wv[1], mask, shls_slice, ao_loc)
            else:
                fmat_(eval_mol, k1ao[0], ao, wv[0], mask, shls_slice, ao_loc)
                fmat_(eval_mol, k1ao[1], ao, wv[1], mask, shls_slice, ao_loc)

    f1vo[:,1:] *= -1
    if gpu:
        f1vo = opt.unsort_orbitals(f1vo, axis=[2, 3])
    if f1oo is not None:
        f1oo[:,1:] *= -1
        if gpu:
            f1oo = opt.unsort_orbitals(f1oo, axis=[2, 3])
    if v1ao is not None:
        v1ao[:,1:] *= -1
        if gpu:
            v1ao = opt.unsort_orbitals(v1ao, axis=[2, 3])
    if k1ao is not None:
        k1ao[:,1:] *= -1
        if gpu:
            k1ao = opt.unsort_orbitals(k1ao, axis=[2, 3])
    return f1vo, f1oo, v1ao, k1ao



def grad_elec(td, atmlst=None, max_memory=2000,
              verbose=logger.INFO):
    """ROKS spin-conserving XTDA excitation-energy nuclear derivative."""
    # log = logger.new_logger(td, verbose)
    # time0 = logger.process_clock(), logger.perf_counter()

    mf = td.base._scf
    _validate_gradient_solution(td.base, td.state)
    mol = td.mol
    xp = array_module(mf)
    gpu = is_gpu_mf(mf)
    # suda is capital letter of should use delta a
    uda = td.base.use_delta_a
    if gpu:
        from gpu4pyscf.lib import logger
    else:
        from pyscf.lib import logger
    log = logger.new_logger(td, verbose=5)
    time0 = log.init_timer()
    time1 = time0

    restricted_energy = xp.asarray(mf.mo_energy)
    restricted_coeff = xp.asarray(mf.mo_coeff)
    restricted_occ = xp.asarray(mf.mo_occ)
    mo_energy = xp.stack((restricted_energy, restricted_energy))
    mo_coeff = xp.stack((restricted_coeff, restricted_coeff))
    mo_occ = xp.stack((restricted_occ >= 1, restricted_occ >= 2)).astype(float)
    nao, nmo = mo_coeff[0].shape
    occidx_a = xp.where(mo_occ[0] == 1)[0]
    viridx_a = xp.where(mo_occ[0] == 0)[0]
    occidx_b = xp.where(mo_occ[1] == 1)[0]
    viridx_b = xp.where(mo_occ[1] == 0)[0]
    nc = len(occidx_b)
    nv = len(viridx_a)
    no = len(occidx_a) - len(occidx_b)
    ni = nc+no  # convenient use, alpha occ
    orbv_a = mo_coeff[0][:, ni:]
    orbo_a = mo_coeff[0][:, :ni]
    orbv_b = mo_coeff[1][:, nc:]
    orbo_b = mo_coeff[1][:, :nc]
    # XTDA return spin tensor basis vector, gradient use spin orbital basis
    v = xp.asarray(_st2so(xp.asarray(td.v), nc, no, nv))
    v = v[:, td.state-1]
    v_cva = v[:nc*nv].reshape(nc, nv)
    v_ova = v[nc*nv:(nc+no)*nv].reshape(no, nv)
    v_cob = v[(nc+no)*nv:(nc+no)*nv+nc*no].reshape(nc, no)
    v_cvb = v[(nc+no)*nv+nc*no:].reshape(nc, nv)
    va = xp.vstack((v_cva, v_ova)).T
    vb = xp.hstack((v_cob, v_cvb)).T

    # 1. internel variable
    dvva = xp.einsum('ai,bi->ab', va, va)  # T_{ab}^{\alpha}
    dvvb = xp.einsum('ai,bi->ab', vb, vb)
    dooa = -xp.einsum('ai,aj->ij', va, va)  # T_{ij}^{\alpha}
    doob = -xp.einsum('ai,aj->ij', vb, vb)
    dmza = orbv_a @ dvva @ orbv_a.T + orbo_a @ dooa @ orbo_a.T  # T_{\mu\nu}^{\alpha}
    dmzb = orbv_b @ dvvb @ orbv_b.T + orbo_b @ doob @ orbo_b.T  # T_{\mu\nu}^{\beta}
    dmxa = orbv_a @ va @ orbo_a.T  # X_{\mu\nu}^{\alpha}
    dmxb = orbv_b @ vb @ orbo_b.T  # X_{\mu\nu}^{\beta}
    # correct coefficient
    s = mol.spin / 2
    c1 = 1 - xp.sqrt((s + 1) / s) + 1 / (2 * s)
    c2 = -1 + xp.sqrt((s + 1) / s) + 1 / (2 * s)
    c3 = -1 / (2 * s)
    # correct dmz
    va_cc = va[:, :nc]
    vb_cc = vb[no:, :]
    dmcc = xp.einsum('ai,aj->ij', va_cc, va_cc) * c2
    dmcc += xp.einsum('ai,aj->ij', va_cc, vb_cc) * c3
    dmcc += xp.einsum('ai,aj->ij', vb_cc, va_cc) * c3
    dmcc += xp.einsum('ai,aj->ij', vb_cc, vb_cc) * c1
    dmvv = xp.einsum('ai,bi->ab', va_cc, va_cc) * c1
    dmvv += xp.einsum('ai,bi->ab', va_cc, vb_cc) * c3
    dmvv += xp.einsum('ai,bi->ab', vb_cc, va_cc) * c3
    dmvv += xp.einsum('ai,bi->ab', vb_cc, vb_cc) * c2
    dmcorrao = orbo_b @ dmcc @ orbo_b.T + orbv_a @ dmvv @ orbv_a.T  # dm correct ao
    scorrao = orbo_a[:, nc:ni] @ (xp.eye(no)/2) @ orbo_a[:, nc:ni].T  # s correct ao
    # ROKS fock 
    dm = xp.asarray(mf.make_rdm1())
    vhf = xp.asarray(mf.get_veff(mol, dm))
    h1e = xp.asarray(mf.get_hcore())
    focka = h1e + vhf[0]
    fockb = h1e + vhf[1]
    fockamo = mo_coeff[0].T @ focka @ mo_coeff[0]
    fockbmo = mo_coeff[1].T @ fockb @ mo_coeff[1]
    # symmetrized Fock blocks, perpare for solve Z-vector equation
    fockacc = (fockamo[:nc, :nc] + fockamo[:nc, :nc].T) / 2
    fockaoc = (fockamo[nc:ni, :nc] + fockamo[:nc, nc:ni].T) / 2
    fockavc = (fockamo[ni:, :nc] + fockamo[:nc, ni:].T) / 2
    fockavv = (fockamo[ni:, ni:] + fockamo[ni:, ni:].T) / 2
    fockaoo = (fockamo[nc:ni, nc:ni] + fockamo[nc:ni, nc:ni].T) / 2
    fockbcc = (fockbmo[:nc, :nc] + fockbmo[:nc, :nc].T) / 2
    fockbvc = (fockbmo[ni:, :nc] + fockbmo[:nc, ni:].T) / 2
    fockbvv = (fockbmo[ni:, ni:] + fockbmo[ni:, ni:].T) / 2
    fockbvo = (fockbmo[ni:, nc:ni] + fockbmo[nc:ni, ni:].T) / 2
    fockboo = (fockbmo[nc:ni, nc:ni] + fockbmo[nc:ni, nc:ni].T) / 2
    time1 = log.timer("prepare stage", *time1)

    # 2. functional derivative, include derivative respect to mo_coeff and coordinate
    tdro = _RO2U(td, mf)
    ni_ = mf._numint
    ni_.libxc.test_deriv_order(mf.xc, 3, raise_error=True)
    omega, alpha, hyb = ni_.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    # f1vo: f^{xc}[X], f1oo: f^{xc}[T], vxc1: v^{xc}[\rho], k1ao: g^{xc}[X,X] 
    # and their derivative
    f1vo, f1oo, vxc1, k1ao = _contract_xc_kernel(
        tdro, mf.xc, (dmxa, dmxb), (dmza, dmzb), True, True, max_memory, combine_fock=True
    )
    time1 = log.timer("construct xc kernel", *time1)

    # 3.1 construct Q matrix
    with_k = ni_.libxc.is_hybrid_xc(mf.xc)
    if with_k:
        dm = xp.stack((dmza, dmzb, dmxa, dmxb))
        # TODO(WHB): dmza and dmzb is hermitian but dmxa and dmxb is not.
        #  how it influence time usage.
        vj, vk = mf.get_jk(mol, dm, hermi=0)  # g_{\mu\nu}^{\sigma}[T]
        vk *= hyb
        if omega != 0:
            vk += mf.get_k(mol, dm, hermi=0, omega=omega) * (alpha - hyb)
        veff0doo = vj[0] + vj[1] - vk[:2] + f1oo[:, 0] + k1ao[:, 0]
        wvoa = (orbv_a.T @ veff0doo[0] @ orbo_a) * 2
        wvob = (orbv_b.T @ veff0doo[1] @ orbo_b) * 2
        veff0moa = mo_coeff[0].T @ (vj[2] + vj[3] - vk[2] + f1vo[0, 0]) @ mo_coeff[0]
        veff0mob = mo_coeff[1].T @ (vj[2] + vj[3] - vk[3] + f1vo[1, 0]) @ mo_coeff[1]
        # TODO(WHB): check repeat calculate
        wvoa += xp.einsum('ba,bi->ai', veff0moa[ni:, ni:], va) * 2
        wvoa += xp.einsum('ij,aj->ai', dooa, fockamo[ni:, :ni]) * 2
        wvoa -= xp.einsum('ij,aj->ai', veff0moa[:ni, :ni], va) * 2
        wvoa -= xp.einsum('ab,ib->ai', dvva, fockamo[:ni, ni:]) * 2
        wvob += xp.einsum('ba,bi->ai', veff0mob[nc:, nc:], vb) * 2
        wvob += xp.einsum('ij,aj->ai', doob, fockbmo[nc:, :nc]) * 2
        wvob -= xp.einsum('ij,aj->ai', veff0mob[:nc, :nc], vb) * 2
        wvob -= xp.einsum('ab,ib->ai', dvvb, fockbmo[:nc, nc:]) * 2
    else:
        dm = xp.stack((dmza, dmzb, dmxa, dmxb))
        vj= mf.get_j(mol, dm, hermi=0)  # g_{\mu\nu}^{\sigma}[T]
        veff0doo = vj[0] + vj[1] + f1oo[:, 0] + k1ao[:, 0]
        wvoa = (orbv_a.T @ veff0doo[0] @ orbo_a) * 2
        wvob = (orbv_b.T @ veff0doo[1] @ orbo_b) * 2
        veff0moa = mo_coeff[0].T @ (vj[2] + vj[3] + f1vo[0, 0]) @ mo_coeff[0]
        veff0mob = mo_coeff[1].T @ (vj[2] + vj[3] + f1vo[1, 0]) @ mo_coeff[1]
        wvoa += xp.einsum('ba,bi->ai', veff0moa[ni:, ni:], va) * 2
        wvoa += xp.einsum('ij,aj->ai', dooa, fockamo[ni:, :ni]) * 2
        wvoa -= xp.einsum('ij,aj->ai', veff0moa[:ni, :ni], va) * 2
        wvoa -= xp.einsum('ab,ib->ai', dvva, fockamo[:ni, ni:]) * 2
        wvob += xp.einsum('ba,bi->ai', veff0mob[nc:, nc:], vb) * 2
        wvob += xp.einsum('ij,aj->ai', doob, fockbmo[nc:, :nc]) * 2
        wvob -= xp.einsum('ij,aj->ai', veff0mob[:nc, :nc], vb) * 2
        wvob -= xp.einsum('ab,ib->ai', dvvb, fockbmo[:nc, nc:]) * 2

    wvc = wvoa[:, :nc] + wvob[no:, :]  # (Q_{ia} - Q_{ai})
    wvo = wvoa[:, nc:]  # (Q_{ta} - Q_{at})
    woc = wvob[:no, :]  # (Q_{it} - Q_{ti})
    if uda:
        wcca = (orbo_a.T @ veff0doo[0] @ orbo_a) * 2
        wcca += xp.einsum('ik,jk->ij', dooa, fockamo[:ni, :ni]) * 2
        wcca += xp.einsum('aj,ai->ij', veff0moa[ni:, :ni], va) * 2
        wvvb = xp.einsum('ac,bc->ab', dvvb, fockbmo[nc:, nc:]) * 2
        wvvb += xp.einsum('bi,ai->ab', veff0mob[nc:, :nc], vb) * 2
        wvo -= (wvvb - wvvb.T)[no:, :no]  # (Q_{ta} - Q_{at})
        woc -= (wcca - wcca.T)[nc:, :nc]  # (Q_{it} - Q_{ti})

    # 3.2 add correct term
    if uda:
        if gpu:
            from gpu4pyscf.scf import rohf as gpu_rohf
            hfc = gpu_rohf.ROHF(mol)
        else:
            from pyscf import scf
            hfc = scf.ROHF(mol)
        # Full-range HF exchange at the supplied densities, with the same DF
        # approximation as Delta-A; no XC potential or hybrid scaling.
        if getattr(mf, "with_df", None) is not None:
            hfc = hfc.density_fit(with_df=mf.with_df)
        FSao = hfc.get_k(mol, xp.stack((scorrao, dmcorrao)), hermi=0)
        FSao = xp.asarray(FSao)
        FSmo = mo_coeff[0].T @ FSao @ mo_coeff[0]
        wvc += xp.einsum('ij,aj->ai', dmcc, FSmo[0, ni:, :nc]) * 2
        wvc -= xp.einsum('ab,ib->ai', dmvv, FSmo[0, :nc, ni:]) * 2
        wvo += FSmo[1, ni:, nc:ni]
        wvo -= xp.einsum('ab,tb->at', dmvv, FSmo[0, nc:ni, ni:]) * 2
        woc += xp.einsum('ij,tj->ti', dmcc, FSmo[0, nc:ni, :nc]) * 2
        woc -= FSmo[1, nc:ni, :nc]
    w = xp.hstack((wvc.ravel(), wvo.ravel(), woc.ravel()))
    time1 = log.timer("calculate Q", *time1)

    # 4. constuct G[Z^S] and solve Z-vector equation
    vresp = mf.gen_response(mo_coeff, mo_occ, hermi=1)  # invoke UKS function, same with upper
    z_matvecs = 0
    def matvec(x):  # ROHF VC/VO/OC orbital Hessian (same as down-rohf)
        nonlocal z_matvecs
        z_matvecs += 1
        xvc = x[:nv*nc].reshape(nv, nc)
        xvo = x[nv*nc:nv*nc+nv*no].reshape(nv, no)
        xoc = x[nv*nc+nv*no:].reshape(no, nc)
        xa = xp.hstack((xvc, xvo))
        xb = xp.vstack((xoc, xvc))
        dm1 = xp.zeros((2, nao, nao))
        dma = orbv_a @ xa @ orbo_a.T
        dmb = orbv_b @ xb @ orbo_b.T
        # dma = xp.einsum('ka,ai,il->kl', orbv_a, xa, orbo_a.T)
        # dmb = xp.einsum('ka,ai,il->kl', orbv_b, xb, orbo_b.T)
        dm1[0] += (dma + dma.T) / 2  # Z^{S,\alpha}
        dm1[1] += (dmb + dmb.T) / 2  # Z^{S,\beta}
        v1 = vresp(dm1)  # G_{\mu\nu}^{\sigma}[Z^S]
        v1a = orbv_a.T @ v1[0] @ orbo_a
        v1b = orbv_b.T @ v1[1] @ orbo_b
        # v1a = xp.einsum('ak,kl,li->ai', orbv_a.T, v1[0], orbo_a)
        # v1b = xp.einsum('ak,kl,li->ai', orbv_b.T, v1[1], orbo_b)
        vvc = (v1a[:, :nc] + v1b[no:, :])  # G_{a'i'}^{\alpha}[Z^S]+G_{a'i'}^{\beta}[Z^S]
        voc = v1b[:no, :]  # G_{t'i'}^{\beta}[Z^S]
        vvo = v1a[:, nc:]  # G_{a't'}^{\alpha}[Z^S]
        Fxvc = xp.zeros((nv, nc))
        Fxvc -= xp.einsum('bi,ab->ai', xvc, fockavv)
        Fxvc -= xp.einsum('bi,ab->ai', xvc, fockbvv)
        Fxvc += xp.einsum('aj,ji->ai', xvc, fockacc)
        Fxvc += xp.einsum('aj,ji->ai', xvc, fockbcc)
        Fxvc -= xp.einsum('ti,at->ai', xoc, fockbvo)
        Fxvc += xp.einsum('at,ti->ai', xvo, fockaoc)
        Fxvc -= vvc * 2
        Fxvo = xp.zeros((nv, no))
        Fxvo -= xp.einsum('ti,ai->at', xoc, fockbvc)
        Fxvo += xp.einsum('ai,ti->at', xvc, fockaoc)
        Fxvo -= xp.einsum('bt,ba->at', xvo, fockavv)
        Fxvo += xp.einsum('au,tu->at', xvo, fockaoo)
        Fxvo -= vvo * 2
        Fxoc = xp.zeros((no, nc))
        Fxoc -= xp.einsum('ui,tu->ti', xoc, fockboo)
        Fxoc += xp.einsum('tj,ij->ti', xoc, fockbcc)
        Fxoc -= xp.einsum('ai,at->ti', xvc, fockbvo)
        Fxoc += xp.einsum('at,ai->ti', xvo, fockavc)
        Fxoc -= voc * 2
        return xp.hstack((Fxvc.ravel(), Fxvo.ravel(), Fxoc.ravel()))


    # Z, instead of 1/2 Z
    if gpu:
        from cupyx.scipy.sparse.linalg import LinearOperator, gmres
    else:
        from scipy.sparse.linalg import LinearOperator, gmres
    # Fock-diagonal preconditioner
    dvc = (
        xp.diag(fockacc)[None, :] + xp.diag(fockbcc)[None, :]
        - xp.diag(fockavv)[:, None] - xp.diag(fockbvv)[:, None]
    )
    dvo = xp.diag(fockaoo)[None, :] - xp.diag(fockavv)[:, None]
    doc = xp.diag(fockbcc)[None, :] - xp.diag(fockboo)[:, None]
    diagonal = xp.hstack((dvc.ravel(), dvo.ravel(), doc.ravel()))
    floor = 1e-8
    diagonal = xp.where(
        xp.abs(diagonal) < floor,
        xp.where(diagonal < 0, -floor, floor),
        diagonal
    )
    inv_diagonal = 1.0 / diagonal

    operator = LinearOperator((w.size, w.size), matvec=matvec, dtype=w.dtype)
    precond = LinearOperator(
        operator.shape,
        matvec=lambda x: inv_diagonal * x.ravel(),
        dtype=w.dtype,
    )
    z_callbacks = 0

    def count_z_iteration(_):
        nonlocal z_callbacks
        z_callbacks += 1

    if gpu:
        # CuPy calls the x callback at every residual check, including the
        # initial/final check. Subtract these matvecs to count Arnoldi steps.
        z, info = gmres(operator, w, M=precond, tol=td.cphf_conv_tol,
                        maxiter=td.cphf_max_cycle,
                        callback=count_z_iteration, callback_type='x')
        z_iterations = z_matvecs - z_callbacks
    else:
        # Explicit pr_norm preserves maxiter's restart-cycle meaning in SciPy.
        z, info = gmres(operator, w, M=precond, rtol=td.cphf_conv_tol,
                        maxiter=td.cphf_max_cycle,
                        callback=count_z_iteration, callback_type='pr_norm')
        z_iterations = z_callbacks
    log.info("Z-vector iterations (GMRES inner): %d; matvec calls: %d",
             z_iterations, z_matvecs)
    if info != 0:
        raise RuntimeError(f"Z-vector GMRES failed: info={info}")

    zvc = z[:nv*nc].reshape(nv, nc)
    zvo = z[nv*nc:nv*nc+nv*no].reshape(nv, no)
    zoc = z[nv*nc+nv*no:].reshape(no, nc)
    z1a = xp.hstack((zvc, zvo))
    z1b = xp.vstack((zoc, zvc))
    time1 = log.timer('Z-vector equation solver', *time1)

    # 5.1 construct complete W matrix
    # correct term make Za not equal Zb need construct full W matrix
    z1ao = xp.empty((2, nao, nao))
    z1ao[0] = orbv_a @ z1a @ orbo_a.T
    z1ao[1] = orbv_b @ z1b @ orbo_b.T
    veff = vresp((z1ao + z1ao.transpose(0, 2, 1)) / 2)
    im0a = xp.zeros((nmo, nmo))
    im0b = xp.zeros((nmo, nmo))
    im0a[:ni, :ni] += fockamo[:ni, :ni]  # ground state
    im0b[:nc, :nc] += fockbmo[:nc, :nc]  # ground state
    im0a[:ni, :ni] += (orbo_a.T @ veff0doo[0] @ orbo_a)
    im0a[:ni, :ni] += xp.einsum('ik,jk->ij', dooa, fockamo[:ni, :ni])
    im0a[:ni, :ni] += xp.einsum('aj,ai->ij', veff0moa[ni:, :ni], va)
    im0a[ni:, ni:] = xp.einsum('ac,bc->ab', dvva, fockamo[ni:, ni:])
    im0a[ni:, ni:] += xp.einsum('bi,ai->ab', veff0moa[ni:, :ni], va)
    im0a[:ni, ni:] = (orbo_a.T @ veff0doo[0] @ orbv_a)
    im0a[:ni, ni:] += xp.einsum('ij,aj->ia', dooa, fockamo[ni:, :ni])
    im0a[:ni, ni:] += xp.einsum('ba,bi->ia', veff0moa[ni:, ni:], va)
    im0a[ni:, :ni] = xp.einsum('ab,ib->ai', dvva, fockamo[:ni, ni:])
    im0a[ni:, :ni] += xp.einsum('ij,aj->ai', veff0moa[:ni, :ni], va)
    im0b[:nc, :nc] += (orbo_b.T @ veff0doo[1] @ orbo_b)
    im0b[:nc, :nc] += xp.einsum('ik,jk->ij', doob, fockbmo[:nc, :nc])
    im0b[:nc, :nc] += xp.einsum('aj,ai->ij', veff0mob[nc:, :nc], vb)
    im0b[nc:, nc:] = xp.einsum('ac,bc->ab', dvvb, fockbmo[nc:, nc:])
    im0b[nc:, nc:] += xp.einsum('bi,ai->ab', veff0mob[nc:, :nc], vb)
    im0b[:nc, nc:] = (orbo_b.T @ veff0doo[1] @ orbv_b)
    im0b[:nc, nc:] += xp.einsum('ij,aj->ia', doob, fockbmo[nc:, :nc])
    im0b[:nc, nc:] += xp.einsum('ba,bi->ia', veff0mob[nc:, nc:], vb)
    im0b[nc:, :nc] = xp.einsum('ab,ib->ai', dvvb, fockbmo[:nc, nc:])
    im0b[nc:, :nc] += xp.einsum('ij,aj->ai', veff0mob[:nc, :nc], vb)
    im0 = im0a + im0b

    # 5.2 add Z
    im0[:ni, :] += (orbo_a.T @ veff[0] @ mo_coeff[0])
    im0[:nc, :] += (orbo_b.T @ veff[1] @ mo_coeff[1])
    im0[:nc, ni:] += xp.einsum('bi,ba->ia', z1a[:, :nc], fockamo[ni:, ni:]) / 2
    im0[ni:, :ni] += xp.einsum('aj,ij->ai', z1a, fockamo[:ni, :ni]) / 2
    im0[nc:ni, :nc] += xp.einsum('at,ai->ti', z1a[:, nc:], fockamo[ni:, :nc]) / 2
    im0[nc:ni, ni:] += xp.einsum('bt,ba->ta', z1a[:, nc:], fockamo[ni:, ni:]) / 2
    im0[ni:, :nc] += xp.einsum('aj,ij->ai', z1b[no:], fockbmo[:nc, :nc]) / 2
    im0[:nc, nc:] += xp.einsum('bi,ba->ia', z1b, fockbmo[nc:, nc:]) / 2
    im0[nc:ni, :nc] += xp.einsum('tj,ij->ti', z1b[:no], fockbmo[:nc, :nc]) / 2
    im0[nc:ni, ni:] += xp.einsum('ti,ai->ta', z1b[:no], fockbmo[ni:, :nc]) / 2

    # 5.3 add correct term
    if uda:
        scorrmo = xp.zeros((nmo, nmo))
        scorrmo[nc:ni, nc:ni] = xp.eye(no) / 2
        im0[:nc, :] += xp.einsum('ij,pj->ip', dmcc, FSmo[0, :, :nc])
        im0[ni:, :] += xp.einsum('ab,pb->ap', dmvv, FSmo[0, :, ni:])
        im0[nc:ni, :] += FSmo[1, nc:ni, :] / 2

    im0 = mo_coeff[0] @ im0 @ mo_coeff[0].T
    time1 = log.timer("calculate W", *time1)

    # 6. derivative of coordinate
    dmz1dvva = (z1ao[0] + z1ao[0].T) / 2 + dmza  # T_{\mu\nu}^{\alpha} + Z^{S,\alpha}
    dmz1doob = (z1ao[1] + z1ao[1].T) / 2 + dmzb  # T_{\mu\nu}^{\beta} + Z^{S,\beta}

    oo0a = orbo_a @ orbo_a.T
    oo0b = orbo_b @ orbo_b.T
    as_dm1 = oo0a + oo0b + dmz1dvva + dmz1doob  # follow CPU version naming convention
    as_dm1 = (as_dm1 + as_dm1.T) * 0.5
    fxcz1 = _contract_xc_kernel(
        tdro, mf.xc, z1ao, None, False, False, max_memory, with_value=False
    )[0]

    if gpu:
        from gpu4pyscf.grad import tduks as gpu_tduks_grad
        from gpu4pyscf.grad import rhf as gpu_rhf_grad

        mf_grad = gpu_rhf_grad.Gradients(mf)
        h1 = xp.asarray(mf_grad.get_hcore(mol))
        s1 = xp.asarray(mf_grad.get_ovlp(mol))
        dh_ground_and_td = gpu_rhf_grad.contract_h1e_dm(mol, h1, as_dm1, hermi=1)
        ds = gpu_rhf_grad.contract_h1e_dm(mol, s1, im0, hermi=0)
        dh1e_ground_and_td = gpu_rhf_grad.int3c2e.get_dh1e(mol, as_dm1)  # 1/r like terms

        if getattr(mf, "with_df", None) is not None:
            from gpu4pyscf.df.grad import tduks as df_tduks_grad
            get_veff = df_tduks_grad.Gradients.get_veff
        else:
            get_veff = gpu_tduks_grad.Gradients.get_veff
        k_factor = hyb if with_k else 0.0
        dvhf = get_veff(
            td, mol,
            xp.stack(((dmz1dvva + dmz1dvva.T) * .5 + oo0a,
                      (dmz1doob + dmz1doob.T) * .5 + oo0b)),
            1.0, k_factor, hermi=1,
        )
        dvhf -= get_veff(
            td, mol,
            xp.stack(((dmz1dvva + dmz1dvva.T) * .5,
                      (dmz1doob + dmz1doob.T) * .5)),
            1.0, k_factor, hermi=1,
        )
        dvhf += 2 * get_veff(
            td, mol,
            xp.stack(((dmxa + dmxa.T) * .5, (dmxb + dmxb.T) * .5)),
            1.0, k_factor, hermi=1,
        )
        dvhf -= 2 * get_veff(
            td, mol,
            xp.stack(((dmxa - dmxa.T) * .5, (dmxb - dmxb.T) * .5)),
            0.0, k_factor, hermi=2,
        )
        if with_k and omega != 0:
            j_factor = 0.0
            k_factor = alpha - hyb  # =beta

            dvhf += get_veff(td, mol,
                    xp.stack(((dmz1dvva + dmz1dvva.T) * 0.5 + oo0a,
                               (dmz1doob + dmz1doob.T) * 0.5 + oo0b)),
                    j_factor=0.0, k_factor = k_factor, omega=omega, hermi=1)
            dvhf -= get_veff(td, mol,
                    xp.stack(((dmz1dvva + dmz1dvva.T) * 0.5, (dmz1doob + dmz1doob.T) * 0.5)),
                    j_factor=0.0, k_factor = k_factor, omega=omega, hermi=1)
            dvhf += 2 * get_veff(td, mol,
                    xp.stack(((dmxa + dmxa.T) * 0.5, (dmxb + dmxb.T) * 0.5)),
                    j_factor=0.0, k_factor = k_factor, omega=omega, hermi=1)
            dvhf -= 2 * get_veff(td, mol,
                    xp.stack(((dmxa - dmxa.T) * 0.5, (dmxb - dmxb.T) * 0.5)),
                    j_factor=0.0, k_factor = k_factor, omega=omega, hermi=2)
        de = dh_ground_and_td + xp.asnumpy(dh1e_ground_and_td) - ds + 2 * dvhf

        dveff1_0 = gpu_rhf_grad.contract_h1e_dm(mol, vxc1[0, 1:], oo0a + dmz1dvva, hermi=0)
        dveff1_0 += gpu_rhf_grad.contract_h1e_dm(mol, vxc1[1, 1:], oo0b + dmz1doob, hermi=0)
        veff1_1 = f1oo[:, 1:] + fxcz1[:, 1:] + k1ao[:, 1:]
        dveff1_1 = gpu_rhf_grad.contract_h1e_dm(mol, veff1_1[0], oo0a, hermi=1)
        dveff1_1 += gpu_rhf_grad.contract_h1e_dm(mol, veff1_1[1], oo0b, hermi=1)
        dveff1_2 = gpu_rhf_grad.contract_h1e_dm(mol, f1vo[0, 1:] * 2, dmxa, hermi=0)
        dveff1_2 += gpu_rhf_grad.contract_h1e_dm(mol, f1vo[1, 1:] * 2, dmxb, hermi=0)

        # correct term
        if uda:
            # Pair backend contracts -k/4 Tr[A K(B)]; k=-4 gives
            # the full derivative of Tr[scorrao K(dmcorrao)]. The DF
            # spin-resolved get_veff cannot accept these 2-D densities.
            de += jk_energies_per_atom(
                mf, [[scorrao, dmcorrao]], j_factor=[0.0], k_factor=[-4.0],
                hermi=1, sum_results=True,
            )
        de += dveff1_0 + dveff1_1 + dveff1_2
        de = xp.asarray(de)
        if atmlst is not None:
            de = de[xp.asarray(tuple(atmlst), dtype=int)]
    else:
        mf_grad = td.base._scf.nuc_grad_method()
        hcore_deriv = mf_grad.hcore_generator(mol)
        s1 = mf_grad.get_ovlp(mol)
        as_dm1 = oo0a + oo0b + dmz1dvva + dmz1doob
        dm = xp.stack((oo0a, dmz1dvva+dmz1dvva.T, dmxa, dmxa.T,
                       oo0b, dmz1doob+dmz1doob.T, dmxb, dmxb.T))
        fitted = getattr(mf, "with_df", None) is not None
        fused = not fitted and with_k and omega == 0 and supports_cpu_full_range_jk_derivatives()
        if fitted:
            vj, vk = cpu_df_get_jk(mf_grad, dm, hyb, alpha, omega)
            de_aux = cpu_df_td_aux(vj, vk, response_scale=0.5)
            vj = vj.reshape(2, 4, 3, nao, nao)
            veff1 = xp.stack((vj[0] + vj[1], vj[0] + vj[1]))
            if with_k:
                veff1 = veff1 - vk.reshape(2, 4, 3, nao, nao)
        elif fused:
            extra_k = (scorrao, dmcorrao) if uda else ()
            j, k, vkc = cpu_td_full_range_jk_derivatives(mol, dm, extra_k)
            veff1 = j - k.reshape(2, 4, 3, nao, nao) * hyb
        elif with_k:
            vj, vk = td.get_jk(mol, dm)
            vj = vj.reshape(2,4,3,nao,nao)
            vk = vk.reshape(2,4,3,nao,nao) * hyb
            if omega != 0:
                vk += td.get_k(mol, dm, omega=omega).reshape(2,4,3,nao,nao) * (alpha-hyb)
            veff1 = vj[0] + vj[1] - vk
        else:
            vj = td.get_j(mol, dm).reshape(2,4,3,nao,nao)
            veff1 = vj[0] + vj[1]

        if uda:
            if fitted:
                _, vkc = cpu_df_get_jk(mf_grad, xp.stack((scorrao, dmcorrao)),
                                       1., 1., 0., with_j=False)
                de_aux += vkc.aux[0, 1] + vkc.aux[1, 0]
            elif not fused:
                vkc = td.get_k(mol, xp.stack((scorrao, dmcorrao)), hermi=0)
        veff1[:,0] += vxc1[:,1:]
        veff1[:,1] +=(f1oo[:,1:] + fxcz1[:,1:] + k1ao[:,1:]) * 2 # *2 for dmz1doo+dmz1oo.T
        veff1[:,2] += f1vo[:,1:]
        veff1[:,3] += f1vo[:,1:]
        veff1a, veff1b = veff1

        if atmlst is None:
            atmlst = range(mol.natm)
        offsetdic = mol.offset_nr_by_atom()
        de = xp.zeros((len(atmlst), 3))
        for k, ia in enumerate(atmlst):
            shl0, shl1, p0, p1 = offsetdic[ia]
            h1ao = hcore_deriv(ia)
            de[k] = xp.einsum('xpq,pq->x', h1ao, as_dm1)
            de[k] += xp.einsum('xpq,pq->x', veff1a[0,:,p0:p1], oo0a[p0:p1])
            de[k] += xp.einsum('xpq,pq->x', veff1b[0,:,p0:p1], oo0b[p0:p1])
            de[k] += xp.einsum('xpq,qp->x', veff1a[0,:,p0:p1], oo0a[:,p0:p1])
            de[k] += xp.einsum('xpq,qp->x', veff1b[0,:,p0:p1], oo0b[:,p0:p1])

            de[k] += xp.einsum('xpq,pq->x', veff1a[0,:,p0:p1], dmz1dvva[p0:p1])
            de[k] += xp.einsum('xpq,pq->x', veff1b[0,:,p0:p1], dmz1doob[p0:p1])
            de[k] += xp.einsum('xpq,qp->x', veff1a[0,:,p0:p1], dmz1dvva[:,p0:p1])
            de[k] += xp.einsum('xpq,qp->x', veff1b[0,:,p0:p1], dmz1doob[:,p0:p1])

            de[k] -= xp.einsum('xpq,pq->x', s1[:,p0:p1], im0[p0:p1])
            de[k] -= xp.einsum('xqp,pq->x', s1[:,p0:p1], im0[:,p0:p1])

            de[k] += xp.einsum('xij,ij->x', veff1a[1,:,p0:p1], oo0a[p0:p1])
            de[k] += xp.einsum('xij,ij->x', veff1b[1,:,p0:p1], oo0b[p0:p1])
            de[k] += xp.einsum('xij,ij->x', veff1a[2,:,p0:p1], dmxa[p0:p1,:])*2
            de[k] += xp.einsum('xij,ij->x', veff1b[2,:,p0:p1], dmxb[p0:p1,:])*2
            de[k] += xp.einsum('xji,ij->x', veff1a[3,:,p0:p1], dmxa[:,p0:p1])*2
            de[k] += xp.einsum('xji,ij->x', veff1b[3,:,p0:p1], dmxb[:,p0:p1])*2

            # add correct term
            if uda:
                de[k] += xp.einsum('xpq,pq->x', vkc[0, :, p0:p1], dmcorrao[p0:p1])
                de[k] += xp.einsum('xpq,qp->x', vkc[0, :, p0:p1], dmcorrao[:, p0:p1])
                de[k] += xp.einsum('xpq,pq->x', vkc[1, :, p0:p1], scorrao[p0:p1])
                de[k] += xp.einsum('xpq,qp->x', vkc[1, :, p0:p1], scorrao[:, p0:p1])

            # de[k] += td.extra_force(ia, locals())  # extension, here always zero
        if fitted:
            de += de_aux[xp.asarray(tuple(atmlst), dtype=int)]

    log.timer("Integral derivatives and assembly", *time1)
    log.timer("Total electronic gradient", *time0)
    return de


class _RO2U:
    '''Wrap ROKS mf, make mo_coeff and mo_occ have same dim with UKS'''
    def __init__(self, td_grad, mf):
        xp = array_module(mf)
        self.mol = td_grad.mol
        self.verbose = getattr(td_grad, 'verbose', logger.INFO)
        self.stdout = getattr(td_grad, 'stdout', sys.stdout)
        scf_view = mf.copy()
        restricted_occ = xp.asarray(mf.mo_occ)
        scf_view.mo_occ = xp.stack(
            (restricted_occ >= 1, restricted_occ >= 2)
        ).astype(float)
        restricted_coeff = xp.asarray(mf.mo_coeff)
        scf_view.mo_coeff = xp.stack((restricted_coeff, restricted_coeff))
        restricted_energy = xp.asarray(mf.mo_energy)
        scf_view.mo_energy = xp.stack((restricted_energy, restricted_energy))
        # The spin-conserving kernel reads the UKS SCF from td_grad.base._scf.
        self.base = types.SimpleNamespace(
            _scf=scf_view, _meci_xc_blocks=getattr(getattr(td_grad, "base", None), "_meci_xc_blocks", None),
        )


class SC_gradient(rohf_grad.Gradients):
    auxbasis_response = True
    cphf_max_cycle = getattr(__config__, 'grad_tdrhf_Gradients_cphf_max_cycle', 20) + 1000
    cphf_conv_tol = getattr(__config__, 'grad_tdrhf_Gradients_cphf_conv_tol', 1e-8)
    dsolve_lindep = getattr(__config__, 'lib_linalg_helper_dsolve_lindep', 1e-13)

    def __init__(self, td, state=1):
        self.base = td
        self.base._scf = td.mf
        self.mol = td.mol
        self.v = td.v
        self.state = state
        self.de = None  # gradient of molecule
        self.atmlst = None  # which atom will be calculate gradient
        self.verbose = 3
        
    def grad_elec(self, atmlst=None):
        return grad_elec(self, atmlst=atmlst)
    
    def kernel(self, atmlst=None):
        if atmlst is None:
            atmlst = self.atmlst
        else:
            self.atmlst = atmlst
        de = self.grad_elec(atmlst=atmlst)
        self.de = de + nuclear_gradient(self.base.mf, atmlst)
        self._finalize()
        return self.de

    def _finalize(self):
        logger.note(self,
            '--------- %s gradients for state %d ----------', 
            self.base.__class__.__name__,
            self.state
        )
        self._write(self.mol, asnumpy(self.de), self.atmlst)
        logger.note(self, '----------------------------------------------')
