#!/usr/bin/env python
"""Analytic excited-state nuclear gradients for molecular ROKS SF-TDA-up."""

import sys
import types
from pyscf import lib, __config__
from pyscf.lib import logger
from pyscf.dft import numint2c
from pyscf.grad import rohf as rohf_grad
from pyscf.grad import tdrks as tdrks_grad
from pyscf.grad import tduks as tduks_grad
# from pyscf.sftda.numint2c_sftd import mcfun_eval_xc_adapter_sf
from ...utils.hxc_part import (
    alda0_weighted_potentials, cpu_tda_gga_eval_mat, mcfun_eval_xc_adapter_sf,
    normalize_mcol_grad_shift,
)

from ...utils.backend import asnumpy
from . import _validate_gradient_solution
from ._zvector import roks_gradient_z
from ._backend import (
    array_module, gpu_hcore_energy, is_gpu_mf, nuclear_gradient,
    cpu_df_get_jk, cpu_df_td_aux, validate_gradient_backend, df_jk_energies_per_atom,
    cpu_td_full_range_jk_derivatives, supports_cpu_full_range_jk_derivatives,
    gpu_sf_block_loop, reference_xc_derivatives,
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


def _contract_xc_kernel(td_grad, xc_code, dmt, dmoo=None,
                          with_vxc=True, with_kxc=True, max_memory=2000):
    """Spin-flip XC-kernel contraction.

    Args:
        dmt : (nao, nao) transition-density AO matrix (b2a/a2b spin-flip block).
        td_grad : SF-TDA/TDDFT gradient object. Reads `.mol`, `.base._scf`
            (the UKS mean-field), and `.base.collinear_samples`.
        xc_code : XC functional string.
        dmoo : optional 2-tuple of (nao, nao) relaxed occ-occ densities.

    Returns:
        f1vo : (4, nao, nao)
        f1oo : (2, 4, nao, nao) or None
        v1ao : (2, 4, nao, nao) or None
        k1ao : (2, 4, nao, nao) or None, zero when merged into f1oo
    """
    mol = td_grad.mol
    mf = td_grad.base._scf
    grids = mf.grids

    ni = mf._numint
    xctype = ni._xc_type(xc_code)
    gpu = is_gpu_mf(mf)
    xp = array_module(mf)

    # Below two line have changed. For a ROKS reference mf.mo_coeff is 2-D 
    # (restricted); read the doubled pseudo-UKS arrays the SF_TDA_up solver
    # stores. For UKS these equal mf's.
    mo_coeff = xp.asarray(getattr(td_grad.base, 'mo_coeff', mf.mo_coeff))
    mo_occ = xp.asarray(getattr(td_grad.base, 'mo_occ', mf.mo_occ))
    nao = mo_coeff[0].shape[0]
    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    dmvo = xp.asarray((dmt + dmt.T) * 0.5)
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
        from gpu4pyscf.tdscf._uhf_resp_sf import (
            mcfun_eval_xc_adapter_sf as gpu_mcfun_eval_xc_adapter_sf,
        )

        opt = getattr(ni, "gdftopt", None)
        if opt is None:
            ni.build(mol, grids.coords)
            opt = ni.gdftopt
        eval_mol = opt._sorted_mol
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])
        dmvo = opt.sort_orbitals(dmvo, axis=[0, 1])
        if dmoo is not None:
            dmoo = opt.sort_orbitals(dmoo, axis=[1, 2])

    f1vo = xp.zeros((4, nao, nao))
    deriv = 2
    if dmoo is not None:
        f1oo = xp.zeros((2, 4, nao, nao))
    else:
        f1oo = None
    if with_vxc:
        v1ao = xp.zeros((2, 4, nao, nao))
    else:
        v1ao = None
    if with_kxc:
        k1ao = xp.zeros((2, 4, nao, nao))
        deriv = 3
    else:
        k1ao = None

    if td_grad.base.collinear_samples > 0:
        shift = normalize_mcol_grad_shift(getattr(td_grad.base, "mcol_grad_shift", 0.0))
        if gpu:
            if shift > 0.0 and xctype in ("GGA", "MGGA"):
                raise NotImplementedError(
                    "mcol_grad_shift is not implemented for GPU molecular MCOL"
                )
            eval_xc_eff = gpu_mcfun_eval_xc_adapter_sf(
                ni, xc_code, td_grad.base.collinear_samples
            )
        else:
            nimc = numint2c.NumInt2C()
            nimc.collinear = 'mcol'
            nimc.collinear_samples = td_grad.base.collinear_samples
            eval_xc_eff = mcfun_eval_xc_adapter_sf(
                nimc, xc_code, parallel=True, mcol_grad_shift=shift,
            )

    if xctype == 'HF':
        return f1vo, f1oo, v1ao, k1ao
    elif xctype == 'LDA':
        fmat_, ao_deriv = (
            (gpu_tdrks_grad._lda_eval_mat_ if gpu else tdrks_grad._lda_eval_mat_), 1
        )
    elif xctype == 'GGA':
        # gpu4pyscf v1.8.1
        fmat_, ao_deriv = (
            (gpu_tdrks_grad._gga_eval_mat_ if gpu else cpu_tda_gga_eval_mat), 2
        )
        # # gpu4pyscf v1.7.0
        # fmat_, ao_deriv = (
        #     (gpu_tduks_sf_grad._gga_eval_mat_ if gpu else tdrks_grad._gga_eval_mat_), 2
        # )
    elif xctype == 'MGGA':
        if gpu:
            raise NotImplementedError("GPU analytic gradients do not support MGGA")
        fmat_, ao_deriv = tdrks_grad._mgga_eval_mat_, 2
        logger.warn(td_grad, 'TDUKS-MGGA Gradients may be inaccurate due to grids response')
    else:
        raise NotImplementedError(f'td-uks for functional {xc_code}')

    cache = None if not with_kxc else getattr(td_grad.base, "_meci_xc_blocks", None)
    if gpu:
        block_loop = gpu_sf_block_loop(
            ni, eval_mol, grids, nao, ao_deriv, td_grad.base.collinear_samples, cache)
    else:
        block_loop = ni.block_loop(mol, grids, nao, ao_deriv, max_memory)

    combine_fock = not gpu and xctype == 'GGA' and dmoo is not None
    for block, (ao, mask, weight, coords) in enumerate(block_loop):
        k_field = None
        fmat_k = fmat_
        if xctype == 'LDA':
            ao0 = ao[0]
        else:
            ao0 = ao
        if gpu:
            coeff_a = mo_coeff[0, mask]
            coeff_b = mo_coeff[1, mask]
            dmvo_block = dmvo[mask[:, None], mask]
        else:
            coeff_a, coeff_b = mo_coeff
            dmvo_block = dmvo
        rho = (
            ni.eval_rho2(eval_mol, ao0, coeff_a, mo_occ[0], mask, xctype, with_lapl=False),
            ni.eval_rho2(eval_mol, ao0, coeff_b, mo_occ[1], mask, xctype, with_lapl=False),
        )
        if td_grad.base.collinear_samples > 0:
            rho_z = xp.asarray([rho[0] + rho[1], rho[0] - rho[1]])
            # SF-up 与 NAC 共用 (ρα+ρβ, ρα−ρβ) 的参考核。采样和正则化也会改变核值，
            # 而下方 rho1 依赖具体激发态，只能在各态的梯度中单独计算。
            key = ("spin_flip", block, xc_code, xctype, deriv, td_grad.base.collinear_samples, shift)
            fxc_sf, kxc_sf = reference_xc_derivatives(
                cache, key, rho_z, lambda: eval_xc_eff(xc_code, rho_z, deriv, xctype=xctype)[2:4],
                coords=coords,
            )
            rho1 = ni.eval_rho(eval_mol, ao0, dmvo_block, mask, xctype, hermi=1, with_lapl=False)
            if xctype == 'LDA':
                rho1 = rho1[xp.newaxis]
                if gpu:
                    tmp = gpu_contract('yg,xyg->xg', rho1, 2 * fxc_sf)
                    wv = gpu_contract('xg,g->xg', tmp, weight)
                else:
                    wv = xp.einsum('yg,xyg,g->xg', rho1, 2 * fxc_sf, weight)
            elif gpu:
                # # gpu4pyscf v1.7.0
                # wv = gpu_tduks_sf_grad.uks_sf_gga_wv1(rho1, fxc_sf, weight)

                # gpu4pyscf v1.7.0
                wv = xp.einsum('yg,xyg->xg', rho1, 2.0 * fxc_sf) * weight
            else:
                wv = xp.einsum('yg,xyg,g->xg', rho1, 2 * fxc_sf, weight)
            fmat_(eval_mol, f1vo, ao, wv, mask, shls_slice, ao_loc)

            if with_kxc:
                if gpu and xctype == 'GGA':
                    # # gpu4pyscf v1.7.0
                    # gv = gpu_tduks_sf_grad.uks_sf_gga_wv2_p(
                    #     rho1, kxc_sf, weight
                    # )

                    # gpu4pyscf v1.8.1
                    gv = xp.einsum('xg,yg,xyvzg->vzg', rho1, rho1, 2.0 * kxc_sf, optimize=True) * weight
                    wv = xp.stack((gv[0] + gv[1], gv[0] - gv[1]))
                else:
                    kxc_sf = xp.stack(
                        (kxc_sf[:, :, 0] + kxc_sf[:, :, 1],
                         kxc_sf[:, :, 0] - kxc_sf[:, :, 1]),
                        axis=2,
                    )
                    if gpu:
                        tmp = gpu_contract('xg,yg->xyg', rho1, rho1)
                        tmp = gpu_contract('xyg,xyczg->czg', tmp, 2 * kxc_sf)
                        wv = gpu_contract('czg,g->czg', tmp, weight)
                    else:
                        wv = xp.einsum(
                            'xg,yg,xyczg,g->czg', rho1, rho1,
                            2 * kxc_sf, weight,
                        )
                k_field = wv
        elif td_grad.base.collinear_samples == 0:
            # ALDA0 projects only the density component of the XC kernel.
            density_only = not gpu and xctype == 'GGA'
            rho1 = ni.eval_rho(
                eval_mol, ao[0] if density_only else ao0, dmvo_block, mask,
                'LDA' if density_only else xctype, hermi=1, with_lapl=False,
            )
            wv, wv_k = alda0_weighted_potentials(
                ni, xc_code, rho, rho1, weight, xctype, with_kxc, xp, density_only=density_only,
            )
            fmat_alda0 = tdrks_grad._lda_eval_mat_ if density_only else fmat_
            fmat_alda0(eval_mol, f1vo, ao, wv, mask, shls_slice, ao_loc)
            k_field, fmat_k = wv_k, fmat_alda0

        if k_field is not None and not combine_fock:
            fmat_k(eval_mol, k1ao[0], ao, k_field[0], mask, shls_slice, ao_loc)
            fmat_k(eval_mol, k1ao[1], ao, k_field[1], mask, shls_slice, ao_loc)
            k_field = None

        if dmoo is not None or with_vxc:
            vxc, fxc, kxc = ni.eval_xc_eff(
                xc_code, xp.asarray(rho) if gpu else rho, deriv=2, spin=1
            )[1:]

        if dmoo is not None:
            if gpu:
                dmoo_a = dmoo[0, mask[:, None], mask]
                dmoo_b = dmoo[1, mask[:, None], mask]
            else:
                dmoo_a, dmoo_b = dmoo
            rho2 = xp.asarray(
                (
                    ni.eval_rho(eval_mol, ao0, dmoo_a, mask, xctype, hermi=1, with_lapl=False),
                    ni.eval_rho(eval_mol, ao0, dmoo_b, mask, xctype, hermi=1, with_lapl=False),
                )
            )
            if xctype == 'LDA':
                rho2 = rho2[:, xp.newaxis]
            if gpu:
                tmp = gpu_contract('axg,axbyg->byg', rho2, fxc)
                wv = gpu_contract('byg,g->byg', tmp, weight)
                # # gpu4pyscf v1.7.0
                # if xctype == 'GGA':
                #     wv[:, 0] *= .5
            else:
                wv = xp.einsum('axg,axbyg,g->byg', rho2, fxc, weight)
            if k_field is not None:
                wv[:, :k_field.shape[1]] += k_field
            fmat_(eval_mol, f1oo[0], ao, wv[0], mask, shls_slice, ao_loc)
            fmat_(eval_mol, f1oo[1], ao, wv[1], mask, shls_slice, ao_loc)

        if with_vxc:
            wv = vxc * weight
            # # gpu4pyscf v1.7.0
            # if gpu and xctype == 'GGA':
            #     wv[:, 0] *= .5
            fmat_(eval_mol, v1ao[0], ao, wv[0], mask, shls_slice, ao_loc)
            fmat_(eval_mol, v1ao[1], ao, wv[1], mask, shls_slice, ao_loc)

    f1vo[1:] *= -1
    if gpu:
        f1vo = opt.unsort_orbitals(f1vo, axis=[1, 2])
    if f1oo is not None:
        f1oo[:, 1:] *= -1
        if gpu:
            f1oo = opt.unsort_orbitals(f1oo, axis=[2, 3])
    if v1ao is not None:
        v1ao[:, 1:] *= -1
        if gpu:
            v1ao = opt.unsort_orbitals(v1ao, axis=[2, 3])
    if k1ao is not None:
        k1ao[:, 1:] *= -1
        if gpu:
            k1ao = opt.unsort_orbitals(k1ao, axis=[2, 3])
    return f1vo, f1oo, v1ao, k1ao


def grad_elec(td, atmlst=None, max_memory=2000, verbose=logger.INFO):
    """electronic part of spin flip up TDA gradient in ROKS reference state"""
    return next(_gradient_steps(td, atmlst, max_memory, verbose))


def _gradient_steps(td, atmlst=None, max_memory=2000, verbose=logger.INFO,
                    *, joint=False, joint_xc=False):

    mol = td.mol
    mf = td.base._scf
    _validate_gradient_solution(td.base, td.state)
    sftda = td.base
    xp = array_module(mf)
    gpu = is_gpu_mf(mf)
    if gpu:
        from gpu4pyscf.lib import logger
    else:
        from pyscf.lib import logger
    log = logger.new_logger(td, verbose=5)
    time0 = log.init_timer()
    time1 = time0
    mo_occ = xp.asarray(sftda.mo_occ)
    mo_coeff = xp.asarray(sftda.mo_coeff)
    occidx_a = xp.where(mo_occ[0] == 1)[0]
    viridx_a = xp.where(mo_occ[0] == 0)[0]
    occidx_b = xp.where(mo_occ[1] == 1)[0]
    viridx_b = xp.where(mo_occ[1] == 0)[0]
    nc = len(occidx_b)
    nv = len(viridx_a)
    no = len(occidx_a) - len(occidx_b)
    nao, nmo = mo_coeff[0].shape
    orbv_a = mo_coeff[0][:, (nc+no):]
    orbo_a = mo_coeff[0][:, :(nc+no)]
    orbv_b = mo_coeff[1][:, nc:]
    orbo_b = mo_coeff[1][:, :nc]
    v = xp.asarray(td.v[:, td.state-1]).reshape(nc, nv)  # eigen vector of TDA

    # 1. internel variable
    dvva = xp.einsum('ia, ib->ab', v, v)  # T_{ab}
    doob = -xp.einsum('ia, ja->ij', v, v)  # T_{ij}
    dmzvva = orbv_a @ dvva @ orbv_a.T  # T_{\mu\nu}^{\alpha}
    dmzoob = orbo_b @ doob @ orbo_b.T  # T_{\mu\nu}^{\beta}
    dmt = orbo_b @ v @ orbv_a.T  # X_{\mu\nu}^{\beta\alpha}
    dm = xp.asarray(mf.make_rdm1())
    vhf = xp.asarray(mf.get_veff(mol, dm))
    h1e = xp.asarray(mf.get_hcore())
    focka = h1e + vhf[0]
    fockb = h1e + vhf[1]
    fockamo = mo_coeff[0].T @ focka @ mo_coeff[0]
    fockbmo = mo_coeff[1].T @ fockb @ mo_coeff[1]
    time1 = log.timer("prepare stage", *time1)

    # 2. functional derivate, include derivate respect to mo_coeff and coordinate
    ni = mf._numint
    # ALDA0 needs the second XC derivative. MCOL uses the third.
    xc_deriv_order = 2 if td.base.collinear_samples == 0 else 3
    ni.libxc.test_deriv_order(mf.xc, xc_deriv_order, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    # f1vo: f^{xc}[X], f1oo: f^{xc}[T], vxc1: v^{xc}[\rho], k1ao: g^{xc}[X,X]
    # and their derivative respect to coordinate
    if joint_xc:
        # 第一轮已将本态的二阶和三阶核贡献合并到 f1oo。
        f1vo, f1oo = yield (dmzvva, dmzoob)
        k1ao = xp.zeros_like(f1oo)
        time1 = log.init_timer()
    else:
        f1vo, f1oo, vxc1, k1ao = _contract_xc_kernel(
            td, mf.xc, dmt, (dmzvva, dmzoob), True, True, max_memory)
        time1 = log.timer("construct xc kernel", *time1)
    
    # 3. construct Q matrix, similar with UKS reference, only difference is add fock
    # i for alpha is nc+no, i for beta is nc, a for alpha is nv, a for beta is no+nv
    with_k = ni.libxc.is_hybrid_xc(mf.xc)
    if with_k:
        vj, vk = mf.get_jk(
            mol, xp.stack((dmzvva, dmzoob)), hermi=1
        )  # g_{\mu\nu}^{\sigma}[T]
        vj = xp.asarray(vj)
        vk = xp.asarray(vk) * hyb
        vk1 = xp.asarray(mf.get_k(mol, dmt, hermi=0)) * hyb  # c_x(\mu\lambda|\kappa\nu)
        if omega != 0:
            vk += xp.asarray(mf.get_k(mol, xp.stack((dmzvva, dmzoob)), hermi=1, omega=omega) * (alpha - hyb))
            vk1 += xp.asarray(mf.get_k(mol, dmt, hermi=0, omega=omega) * (alpha - hyb))
        # G_{\mu\nu}^{\sigma}[T] + g^{xc}[X,X]
        veff0doo = vj[0] + vj[1] - vk + f1oo[:, 0] + k1ao[:, 0]
        wvoa = orbv_a.T @ veff0doo[0] @ orbo_a  # 1/2 Q_{ia}^{\alpha}
        wvob = orbv_b.T @ veff0doo[1] @ orbo_b  # part of 1/2 Q_{ia}^{\beta}
        veff0mo = mo_coeff[1].T @ (f1vo[0] - vk1) @ mo_coeff[0]  # collinear f1vo[0]=0
        wvoa -= xp.einsum('jk,jc->ck', veff0mo[:nc, :(nc+no)], v)  # part of 1/2 Q_{ai}^{\alpha}
        wvoa -= xp.einsum('ac,ka->ck', dvva, fockamo[:(nc+no), (nc+no):])  # part of 1/2 Q_{ai}^{\alpha}
        wvob += xp.einsum('ac,ka->ck', veff0mo.T[(nc+no):, nc:], v)  # part of 1/2 Q_{ia}^{\beta}
        wvob += xp.einsum('jk,jc->ck', doob, fockbmo[:nc, nc:])  # part of 1/2 Q_{ia}^{\beta}

    else:
        vj = xp.asarray(
            mf.get_j(mol, xp.stack((dmzvva, dmzoob)), hermi=1)
        )  # (2, nao, nao)
        veff0doo = vj[0] + vj[1] + f1oo[:, 0] + k1ao[:, 0]
        wvoa = orbv_a.T @ veff0doo[0] @ orbo_a
        wvob = orbv_b.T @ veff0doo[1] @ orbo_b
        veff0mo = mo_coeff[1].T @ f1vo[0] @ mo_coeff[0]
        wvoa -= xp.einsum('jk,jc->ck', veff0mo[:nc, :(nc+no)], v)
        wvoa -= xp.einsum('ac,ka->ck', dvva, fockamo[:(nc+no), (nc+no):])
        wvob += xp.einsum('ac,ka->ck', veff0mo.T[(nc+no):, nc:], v)
        wvob += xp.einsum('jk,jc->ck', doob, fockbmo[:nc, nc:])

    wvc = wvoa[:, :nc] + wvob[no:, :]  # 1/2 (Q_{ia} - Q_{ai})
    wvo = wvoa[:, nc:]  # 1/2 (Q_{ta} - Q_{at})
    woc = wvob[:no, :]  # 1/2 (Q_{it} - Q_{ti})
    w = xp.hstack((wvc.ravel(), wvo.ravel(), woc.ravel())) * 2
    time1 = log.timer("calculate Q", *time1)

    # 4. 独立计算在此求解，联合计算将右端交给 NAC 并接收 Z 和响应。
    z1a, z1b, z1ao, veff = yield from roks_gradient_z(
        td, w, mo_coeff, mo_occ, fockamo, fockbmo, nc, no, log, joint=joint)
    time1 = log.init_timer() if joint else log.timer("Z-vector equation solver", *time1)

    # 5.1 construct W matrix
    im0a = xp.zeros((nmo, nmo))
    im0b = xp.zeros((nmo, nmo))
    im0a[:(nc+no), :(nc+no)] += fockamo[:(nc+no), :(nc+no)]  # ground state
    im0b[:nc, :nc] += fockbmo[:nc, :nc]  # ground state
    im0a[:(nc+no), :(nc+no)] += orbo_a.T @ (veff0doo[0] + veff[0]) @ orbo_a
    im0a[(nc+no):, (nc+no):] = xp.einsum('ac,bc->ab', dvva, fockamo[(nc+no):, (nc+no):])
    im0a[(nc+no):, (nc+no):] += xp.einsum('ia,ib->ab', v, veff0mo[:nc, (nc+no):])
    im0a[(nc+no):, :(nc+no)] = xp.einsum('aj,ij->ai', z1a, fockamo[:(nc+no), :(nc+no)])
    im0a[(nc+no):, :(nc+no)] += xp.einsum('ac,ic->ai', dvva, fockamo[:(nc+no), (nc+no):]) * 2  # ROKS particle term
    im0a[(nc+no):, :(nc+no)] += xp.einsum('ia,ij->aj', v, veff0mo[:nc, :(nc+no)]) * 2
    im0b[:nc, :nc] += orbo_b.T @ (veff0doo[1] + veff[1]) @ orbo_b
    im0b[:nc, :nc] += xp.einsum('ik,kj->ij', doob, fockbmo[:nc, :nc])
    im0b[:nc, :nc] += xp.einsum('ia,ja->ij', v, veff0mo[:nc, (nc+no):])
    im0b[nc:, :nc] = xp.einsum('aj,ij->ai', z1b, fockbmo[:nc, :nc])
    fockavc = (fockamo[nc+no:, :nc] + fockamo[:nc, nc+no:].T) * .5
    im0b[nc:nc+no, :nc] += xp.einsum('bt,bi->ti', z1a[:, nc:], fockavc)  # ROHF VO->OC coupling
    im0 = mo_coeff[0] @ (im0a+im0b) @ mo_coeff[0].T  # C^{\alpha}=C^{\beta}
    time1 = log.timer("calculate W", *time1)

    if joint_xc:
        # 交回对称 Z，与 NAC 共用第二轮格点。
        fxcz1, vxc1 = yield (z1ao + z1ao.transpose(0, 2, 1)) * .5
        time1 = log.init_timer()


    # 6. derivative of coordinate
    dmz1dvva = (z1ao[0] + z1ao[0].T) / 2 + dmzvva  # T_{\mu\nu}^{\alpha} + Z^{S,\alpha}
    dmz1doob = (z1ao[1] + z1ao[1].T) / 2 + dmzoob  # T_{\mu\nu}^{\beta} + Z^{S,\beta}

    oo0a = orbo_a @ orbo_a.T
    oo0b = orbo_b @ orbo_b.T
    as_dm1 = oo0a + oo0b + dmz1dvva + dmz1doob  # follow CPU version naming convention
    as_dm1 = (as_dm1 + as_dm1.T) * 0.5
    fxcz1_grad = _RO2U(td, mf, sftda)

    # because GPU4PYSCF and PYSCF API not consist 
    # and some function not implement, so divide them
    if gpu:
        from gpu4pyscf.grad import tduks as gpu_tduks_grad
        from gpu4pyscf.grad import rhf as gpu_rhf_grad

        mf_grad = gpu_rhf_grad.Gradients(mf)

        dmz1doo = dmz1dvva + dmz1doob
        oo0 = oo0a + oo0b
        if with_k:
            dmt_T = dmt.T
            dms = [[2 * dmz1doo + oo0, oo0],
                [2 * dmz1dvva + oo0a, oo0a],
                [2 * dmz1doob + oo0b, oo0b],
                [dmt, dmt_T]]
            j_factors = [0.5, 0, 0, 0]
            k_factors = [0, hyb, hyb, 2 * hyb]
            dvhf = jk_energies_per_atom(mf, dms, j_factors, k_factors, sum_results=True)
        else:
            dms = [[2 * dmz1doo + oo0, oo0]]
            j_factors = [0.5]
            k_factors = [0]
            dvhf = jk_energies_per_atom(mf, dms, j_factors, k_factors, sum_results=True)

        if with_k and omega != 0:
            j_factors = [0, 0, 0]
            k_factors = [alpha - hyb, alpha - hyb, 2 * (alpha - hyb)]
            dvhf += jk_energies_per_atom(mf, dms[1:], j_factors, k_factors, omega=omega, sum_results=True)

        if not joint_xc:
            z1ao = z1ao.view(xp.ndarray)
            fxcz1 = gpu_tduks_grad._contract_xc_kernel(
                fxcz1_grad, mf.xc, z1ao, None, False, False
            )[0]
        veff1_0 = vxc1[:, 1:]
        veff1_1 = f1oo[:, 1:] + fxcz1[:, 1:] + k1ao[:, 1:]
        veff1_0_a, veff1_0_b = veff1_0
        veff1_1_a, veff1_1_b = veff1_1

        de = gpu_hcore_energy(mf_grad, as_dm1, (im0 + im0.T) * 0.5) + 2 * dvhf
        dveff1_0 = gpu_rhf_grad.contract_h1e_dm(mol, veff1_0_a, oo0a + dmz1dvva, hermi=0)
        dveff1_0 += gpu_rhf_grad.contract_h1e_dm(mol, veff1_0_b, oo0b + dmz1doob, hermi=0)
        dveff1_1 = gpu_rhf_grad.contract_h1e_dm(mol, veff1_1_a, oo0a, hermi=1)
        dveff1_1 += gpu_rhf_grad.contract_h1e_dm(mol, veff1_1_b, oo0b, hermi=1)
        dveff1_2 = gpu_rhf_grad.contract_h1e_dm(mol, f1vo[1:], dmt, hermi=0) * 2
        de += dveff1_0 + dveff1_1 + dveff1_2
        de = xp.asarray(de)
        if atmlst is not None:
            de = de[xp.asarray(tuple(atmlst), dtype=int)]
    else:
        mf_grad = td.base._scf.nuc_grad_method()
        hcore_deriv = mf_grad.hcore_generator(mol)
        s1 = mf_grad.get_ovlp(mol)
        as_dm1 = oo0a + oo0b + dmz1dvva + dmz1doob

        dm = xp.stack((oo0a, dmz1dvva, oo0b, dmz1doob))
        fitted = getattr(mf, "with_df", None) is not None
        if fitted:
            vj, vk = cpu_df_get_jk(mf_grad, dm, hyb, alpha, omega, hermi=0)
            de_aux = cpu_df_td_aux(vj, vk, response_scale=1.0)
            vj = vj.reshape(2, 2, 3, nao, nao)
            if with_k:
                vk = vk.reshape(2, 2, 3, nao, nao)
                _, vk1 = cpu_df_get_jk(mf_grad, xp.stack((dmt, dmt.T)),
                                       hyb, alpha, omega, with_j=False)
                de_aux -= vk1.aux[0, 1] + vk1.aux[1, 0]
                vk1 = -xp.asarray(vk1)
                veff1 = vj[0] + vj[1] - vk
            else:
                veff1 = xp.stack((vj[0] + vj[1], vj[0] + vj[1]))
        elif with_k and omega == 0 and supports_cpu_full_range_jk_derivatives():
            j, k, k_transition = cpu_td_full_range_jk_derivatives(mol, dm, (dmt, dmt.T))
            veff1 = j - k.reshape(2, 2, 3, nao, nao) * hyb
            vk1 = -k_transition * hyb
        elif with_k:
            vj, vk = td.get_jk(mol, dm)
            vj = vj.reshape(2, 2, 3, nao, nao)
            vk = vk.reshape(2, 2, 3, nao, nao) * hyb
            vk1 = -td.get_k(mol, xp.stack((dmt, dmt.T))) * hyb
            if omega != 0:
                vk += td.get_k(mol, dm, omega=omega).reshape(2, 2, 3, nao, nao) * (alpha - hyb)
                vk1 += -td.get_k(mol, (dmt, dmt.T), omega=omega) * (alpha - hyb)
            veff1 = vj[0] + vj[1] - vk
        else:
            vj = td.get_j(mol, dm).reshape(2, 2, 3, nao, nao)
            veff1 = xp.stack((vj[0] + vj[1], vj[0] + vj[1]))

        if not joint_xc:
            fxcz1 = tduks_grad._contract_xc_kernel(
                fxcz1_grad, mf.xc, z1ao, None, False, False, max_memory
            )[0]
        veff1[:, 0] += vxc1[:, 1:]
        veff1[:, 1] += f1oo[:, 1:] + fxcz1[:, 1:] + k1ao[:, 1:]
        veff1a, veff1b = veff1

        if atmlst is None:
            atmlst = range(mol.natm)
        offsetdic = mol.offset_nr_by_atom()
        de = xp.zeros((len(atmlst), 3))
        for k, ia in enumerate(atmlst):
            shl0, shl1, p0, p1 = offsetdic[ia]
            h1ao = hcore_deriv(ia)
            de[k] = xp.einsum('xpq,pq->x', h1ao, as_dm1)
            de[k] += xp.einsum('xpq,pq->x', veff1a[0, :, p0:p1], oo0a[p0:p1]) * 2
            de[k] += xp.einsum('xpq,pq->x', veff1b[0, :, p0:p1], oo0b[p0:p1]) * 2
            de[k] += xp.einsum('xpq,pq->x', veff1a[0, :, p0:p1], dmz1dvva[p0:p1])
            de[k] += xp.einsum('xpq,pq->x', veff1b[0, :, p0:p1], dmz1doob[p0:p1])
            de[k] += xp.einsum('xpq,qp->x', veff1a[0, :, p0:p1], dmz1dvva[:, p0:p1])
            de[k] += xp.einsum('xpq,qp->x', veff1b[0, :, p0:p1], dmz1doob[:, p0:p1])
            de[k] += xp.einsum('xij,ij->x', veff1a[1, :, p0:p1], oo0a[p0:p1]) * 2
            de[k] += xp.einsum('xij,ij->x', veff1b[1, :, p0:p1], oo0b[p0:p1]) * 2
            if with_k:
                de[k] += xp.einsum('xpq,pq->x', vk1[0, :, p0:p1], dmt[p0:p1]) * 2
                de[k] += xp.einsum('xpq,pq->x', vk1[1, :, p0:p1], dmt.T[p0:p1]) * 2
            if td.base.collinear_samples >= 0:
                de[k] += xp.einsum('xpq,pq->x', f1vo[1:, p0:p1], dmt[p0:p1]) * 2
                de[k] += xp.einsum('xpq,pq->x', f1vo[1:, p0:p1], dmt.T[p0:p1]) * 2
            de[k] -= xp.einsum('xpq,pq->x', s1[:, p0:p1], im0[p0:p1])
            de[k] -= xp.einsum('xpq,qp->x', s1[:, p0:p1], im0[:, p0:p1])
        if fitted:
            de += de_aux[xp.asarray(tuple(atmlst), dtype=int)]

    log.timer("Integral derivatives and assembly", *time1)
    if not joint:
        log.timer("Total electronic gradient", *time0)
    yield de


class _RO2U:
    '''Wrap ROKS mf, make mo_coeff and mo_occ have same dim with UKS'''
    def __init__(self, td_grad, mf, sftda):
        xp = array_module(mf)
        self.mol = td_grad.mol
        self.verbose = getattr(td_grad, 'verbose', logger.INFO)
        self.stdout = getattr(td_grad, 'stdout', sys.stdout)
        scf_view = mf.copy()
        scf_view.mo_occ = xp.asarray(sftda.mo_occ)
        scf_view.mo_coeff = xp.asarray(sftda.mo_coeff)
        scf_view.mo_energy = xp.asarray(sftda.mo_energy)
        # Kernel callers read these on td_grad.base (mol/verbose/stdout stay here).
        self.base = types.SimpleNamespace(
            _scf=scf_view,
            collinear_samples=sftda.collinear_samples,
            mcol_grad_shift=normalize_mcol_grad_shift(
                getattr(sftda, "mcol_grad_shift", 0.0)
            ),
            exclude_nlc=True,
        )


class SFU_gradient(rohf_grad.Gradients):
    cphf_max_cycle = getattr(__config__, 'grad_tdrhf_Gradients_cphf_max_cycle', 20) + 1000
    cphf_conv_tol = getattr(__config__, 'grad_tdrhf_Gradients_cphf_conv_tol', 1e-8)
    dsolve_lindep = getattr(__config__, 'lib_linalg_helper_dsolve_lindep', 1e-13)

    def __init__(self, td, method=1, state=1):
        self.base = td
        self.base._scf = td.mf
        self.base.exclude_nlc = True
        self.mol = td.mol
        self.v = td.v
        self.state = state
        self.method = method
        self.de = None  # gradient of molecule
        self.atmlst = None  # which atom will be calculate gradient
        if method == 0:
            self.base.collinear_samples = 0
        elif method == 1:
            self.base.collinear_samples = td.collinear_samples
        elif method == 2:
            self.base.collinear_samples = -1
        else:
            raise NotImplementedError("Noncollinear kernel is not implemented")
        self.base.mcol_grad_shift = normalize_mcol_grad_shift(
            getattr(td, "mcol_grad_shift", 0.0)
        )
        
    _gradient_steps = _gradient_steps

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
