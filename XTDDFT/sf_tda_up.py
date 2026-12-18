"""Spin-flip-up TDA (SF-TDA-up) response solver."""

from numbers import Integral

import numpy as np
from pyscf import ao2mo
from pyscf.dft import numint2c
from pyscf.pbc.dft import numint2c as pbc_numint2c
from ..utils.hxc_part import (
    cache_xc_kernel_sf_mc,
    gen_response_sf,
    gen_response_sf_mc,
    normalize_mcol_grad_shift,
    AldA0,
) 
from .base import (
    XTDDFT_base,
    _build_initial_guess_from_gaps,
    _df_ao2mo_pbc,
    _get_gamma_kpt,
    _get_mo_fock,
    _get_ovlp,
    _is_pbc_mf,
    _iter_block_data,
    _make_spinflip_problem,
    _make_spinflip_vind,
    _molecular_dipole_integrals,
    _normalize_davidson_method,
    _prepare_davidson_init_space,
    _run_davidson,
    _spinflip_gaps,
    _as_cpu_mf,
    _as_cpu_ctx,
    _system,
    _make_reference_dm,
    _response_max_memory,
)
from ..utils.backend import _asnumpy, backend, contract, get_array_module, require_cupy, set_backend, xp
from ..utils.unit import ha2eV

try:
    from loguru import logger
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

def add_hf_a_b2a(a_b2a, mf, orbo_b, orbv_a, nc, nv, hyb=1, omega=None):
    # 考虑SF_TDA_UP时，仅有CV激发，因此，只需要考虑这个空间; K矩阵中含有的精确交换部分
    if abs(hyb) < 1e-14 or nc == 0 or nv == 0:
        return a_b2a

    if _is_pbc_mf(mf):
        eri_mo = _df_ao2mo_pbc(
            mf, [orbo_b, orbo_b, orbv_a, orbv_a],
            omega=omega, compact=False,
        )
    elif (getattr(mf, "with_df", None) is not None
          and not getattr(mf, "only_dfj", False)):
        # Dense SF must use the same RI-JK integrals as mf.get_k in Davidson.
        coeffs = [orbo_b, orbo_b, orbv_a, orbv_a]
        if omega is None or abs(omega) < 1e-14:
            eri_mo = mf.with_df.ao2mo(coeffs, compact=False)
        else:
            with mf.with_df.range_coulomb(omega) as rsh_df:
                eri_mo = rsh_df.ao2mo(coeffs, compact=False)
    else:
        if omega is not None and abs(omega) >= 1e-14:
            raise NotImplementedError("Range-separated molecular HF exchange is not implemented in SF_TDA_up.")
        eri_mo = ao2mo.general(mf.mol, [orbo_b, orbo_b, orbv_a, orbv_a], compact=False)

    eri_mo = np.asarray(eri_mo).reshape(nc, nc, nv, nv)
    a_b2a -= contract('ijba->iajb', eri_mo) * hyb
    # ao2mo omits the exchange G=0 correction included by get_k.
    if _is_pbc_mf(mf) and getattr(mf, "exxdiv", None) is not None:
        from pyscf.pbc.tools import pbc

        if mf.exxdiv != "ewald":
            raise NotImplementedError("Dense SF supports exxdiv=None or 'ewald'")
        exx_shift = hyb * pbc.madelung(mf.cell, _get_gamma_kpt(mf), omega=omega)
        overlap = np.asarray(_get_ovlp(mf))
        a_b2a -= exx_shift * contract(
            "ij,ab->iajb",
            orbo_b.conj().T @ overlap @ orbo_b,
            orbv_a.conj().T @ overlap @ orbv_a,
        )
    return a_b2a

def construct_xc_b2a(ao, orbo_b, orbv_a, fxc_ab):
    rho_v_a = contract('rp,pi->ri', ao, orbv_a)
    rho_o_b = contract('rp,pi->ri', ao, orbo_b)
    rho_ov_b2a = contract('ri,ra->ria', rho_o_b, rho_v_a)
    w_ov = contract('ria,r->ria', rho_ov_b2a, fxc_ab)
    iajb = contract('ria,rjb->iajb', rho_ov_b2a, w_ov)
    return iajb

def _pair_hessian_block_b2a(occ_fock_b, vir_fock_a, tensor_block):
    nocc_b = occ_fock_b.shape[0]
    nvir_a = vir_fock_a.shape[0]
    return (
        contract('ij,ab->iajb', np.eye(nocc_b), vir_fock_a)
        - contract('ji,ab->iajb', occ_fock_b, np.eye(nvir_a))
        + tensor_block.reshape(nocc_b, nvir_a, nocc_b, nvir_a)
    ).reshape(nocc_b * nvir_a, nocc_b * nvir_a)

class SF_TDA_up(XTDDFT_base): # just for ROKS
    """Spin-flip-up TDA solver (:math:`S_f = S_i + 1`, :math:`\\beta \\to \\alpha`).

    Supports molecular and Gamma-point PBC ROKS/ROHF and UKS/UHF references
    with ALDA0, multicollinear (MCOL), or collinear (COL) spin-flip kernels.

    Parameters
    ----------
    mf : pyscf.scf.hf.SCF
        Converged ROKS/ROHF or UKS/UHF reference object.
    method : {0, 1, 2}
        Spin-flip XC kernel: ``0`` for ALDA0, ``1`` for multicollinear (MCOL),
        and ``2`` for collinear (COL, omitting the transverse semilocal XC kernel).
    davidson : bool, default=True
        Use iterative eigensolver (``True``) or dense matrix diagonalization.
    davidson_backend : {'cpu', 'gpu', 'auto'}, default='cpu'
        Execution backend for the iterative eigensolver.
    davidson_method : {'davidson', 'krylov'}, default='davidson'
        Iterative solver implementation.
    collinear_samples : int, default=20
        Number of Gauss-Legendre quadrature points used by the MCOL spin-flip
        projection (``method=1`` via ``mcfun``).
    df_cache : DFCderiCacheConfig or dict or str, optional
        Optional CDERI cache configuration for density-fitted PBC calculations.
    davidson_matvec_batch_size : int, optional
        Maximum number of trial vectors contracted simultaneously per matvec.
    davidson_verbose : bool, default=True
        Print iterative solver diagnostics.
    mcol_grad_shift : float, default=0.0
        Non-negative gradient regularization shift :math:`\\eta` for MCOL GGA/MGGA kernels.
    """
    def __init__(self, mf, method, davidson=True, davidson_backend="cpu",
                 davidson_method="davidson",
                 collinear_samples=20, df_cache=None,
                 davidson_matvec_batch_size=None, *, davidson_verbose=True,
                 mcol_grad_shift=0.0):
        if method not in (0, 1, 2):
            raise ValueError("method must be 0 (ALDA0), 1 (multicollinear), or 2 (collinear)")
        davidson_backend = davidson_backend.lower()
        if davidson_backend not in ("cpu", "gpu", "auto"):
            raise ValueError("davidson_backend must be 'cpu', 'gpu', or 'auto'")
        davidson_method = _normalize_davidson_method(davidson_method)
        if method == 1 and (
            isinstance(collinear_samples, bool)
            or not isinstance(collinear_samples, Integral)
            or collinear_samples < 1
        ):
            raise ValueError("collinear_samples must be a positive integer for method=1")
        mcol_grad_shift = normalize_mcol_grad_shift(mcol_grad_shift)
        super().__init__(mf, method, davidson=davidson, df_cache=df_cache,
                         davidson_verbose=davidson_verbose)
        logger.info("SF_TDA_up method=0 ALDA0, method=1 multicollinear, method=2 collinear")
        self.isf = 1
        self.davidson_backend = "cpu" if davidson_backend == "auto" else davidson_backend
        self.davidson_method = davidson_method
        if davidson_matvec_batch_size is not None and davidson_matvec_batch_size < 1:
            raise ValueError("davidson_matvec_batch_size must be a positive integer or None")
        self.davidson_matvec_batch_size = davidson_matvec_batch_size
        self.type_u = True
        self.collinear_samples = int(collinear_samples) if method == 1 else collinear_samples
        self.mcol_grad_shift = mcol_grad_shift

    def _result_method_label(self):
        return {0: "ALDA0", 1: "MCOL", 2: "COL"}.get(self.method, f"method{self.method}")

    def _get_Amat_b2a(self, with_xc):
        # Dense Amat is always built with CPU PySCF/NumPy.
        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)

        mode = backend.mode
        set_backend("cpu")
        try:
            a_b2a = np.zeros((ctx.nc, ctx.nv, ctx.nc, ctx.nv))

            if self.mfxctype is not None:
                ni = mf._numint
                if self.hyb != 0:
                    a_b2a = add_hf_a_b2a(
                        a_b2a, mf, ctx.orbo_b, ctx.orbv_a, ctx.nc, ctx.nv, self.hyb
                    )
                if abs(self.omega) > 1e-10:
                    a_b2a = add_hf_a_b2a(
                        a_b2a, mf, ctx.orbo_b, ctx.orbv_a, ctx.nc, ctx.nv,
                        self.alpha - self.hyb, omega=self.omega
                    )

                if with_xc:
                    dm0 = _make_reference_dm(mf, ctx.mo_occ)
                    make_rho = ni._gen_rho_evaluator(
                        _system(mf), dm0, hermi=0, with_lapl=False
                    )[0]
                    max_memory = _response_max_memory(mf, None)

                if with_xc and self.xctype == 'LDA' and not getattr(self, "collinear", False):
                    ao_deriv = 0
                    for ao, mask, weight, coords in _iter_block_data(mf, ni, ao_deriv, max_memory, force_cpu=True):
                        rho0a = make_rho(0, ao, mask, self.xctype)
                        rho0b = make_rho(1, ao, mask, self.xctype)
                        rho = (rho0a, rho0b)
                        fxc_ab = AldA0(ni, mf, rho, weight, self.xctype)
                        a_b2a += construct_xc_b2a(ao, ctx.orbo_b, ctx.orbv_a, fxc_ab)

                elif with_xc and self.xctype in ('GGA', 'MGGA') and not getattr(self, "collinear", False):
                    ao_deriv = 0
                    ncomp = 5 if self.xctype == 'MGGA' else 4
                    for ao, mask, weight, coords in _iter_block_data(mf, ni, ao_deriv, max_memory, force_cpu=True):
                        # ALDA0 只保留密度，梯度和 MGGA 的动能密度均置零。
                        rho = np.zeros((2, ncomp, weight.size))
                        rho[0, 0] = make_rho(0, ao, mask, 'LDA')
                        rho[1, 0] = make_rho(1, ao, mask, 'LDA')
                        fxc_ab = AldA0(ni, mf, rho, weight, self.xctype)
                        a_b2a += construct_xc_b2a(ao, ctx.orbo_b, ctx.orbv_a, fxc_ab)

            else:
                a_b2a = add_hf_a_b2a(a_b2a, mf, ctx.orbo_b, ctx.orbv_a, ctx.nc, ctx.nv, hyb=1)

            focka_mo, fockb_mo = _get_mo_fock(mf, ctx.mo_coeff, ctx.mo_occ, force_cpu=True)
            amat = _pair_hessian_block_b2a(
                fockb_mo[:ctx.nc, :ctx.nc],
                focka_mo[ctx.nocc_a:, ctx.nocc_a:],
                a_b2a,
            )
        finally:
            set_backend(mode)

        self.A = np.asarray(amat)
        return self.A

    def get_Amat_ALDA0(self):
        return self._get_Amat_b2a(with_xc=True)

    def get_Amat_COL(self):
        """Build the method=2 collinear matrix without a transverse XC kernel."""
        return self._get_Amat_b2a(with_xc=False)
    
    def get_Amat_MCOL(self, collinear_samples=30):
        # Dense Amat is always built with CPU PySCF/NumPy.
        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)

        mode = backend.mode
        set_backend("cpu")
        try:
            a_b2a = np.zeros((ctx.nc, ctx.nv, ctx.nc, ctx.nv))

            if self.mfxctype is not None:
                ni0 = mf._numint
                ni = pbc_numint2c.NumInt2C() if _is_pbc_mf(mf) else numint2c.NumInt2C()
                ni.collinear = 'mcol'
                ni.collinear_samples = collinear_samples

                if self.hyb != 0:
                    a_b2a = add_hf_a_b2a(
                        a_b2a, mf, ctx.orbo_b, ctx.orbv_a, ctx.nc, ctx.nv, self.hyb
                    )
                if abs(self.omega) > 1e-10:
                    a_b2a = add_hf_a_b2a(
                        a_b2a, mf, ctx.orbo_b, ctx.orbv_a, ctx.nc, ctx.nv,
                        self.alpha - self.hyb, omega=self.omega
                    )

                max_memory = _response_max_memory(mf, None)

                if collinear_samples >= 0:
                    fxc = cache_xc_kernel_sf_mc(
                        ni, mf, _system(mf), mf.grids, mf.xc,
                        ctx.mo_coeff, ctx.mo_occ, deriv=2, spin=1,
                        max_memory=max_memory,
                        mcol_grad_shift=getattr(self, "mcol_grad_shift", 0.0),
                    )[2]
                    p0, p1 = 0, 0
                    if self.xctype == 'LDA':
                        ao_deriv = 0
                        for ao, mask, weight, coords in _iter_block_data(mf, ni0, ao_deriv, max_memory, force_cpu=True):
                            p0 = p1
                            p1 += weight.shape[0]
                            wfxc = fxc[0, 0][..., p0:p1] * weight
                            rho_o_b = contract('rp,pi->ri', ao, ctx.orbo_b)
                            rho_v_a = contract('rp,pi->ri', ao, ctx.orbv_a)
                            rho_ov_b2a = contract('ri,ra->ria', rho_o_b, rho_v_a)
                            w_ov = contract('ria,r->ria', rho_ov_b2a, wfxc * 2.0)
                            iajb = contract('ria,rjb->iajb', rho_ov_b2a, w_ov)
                            a_b2a += iajb
                    elif self.xctype == 'GGA':
                        ao_deriv = 1
                        for ao, mask, weight, coords in _iter_block_data(mf, ni, ao_deriv, max_memory, force_cpu=True):
                            p0 = p1
                            p1 += weight.shape[0]
                            wfxc = fxc[..., p0:p1] * weight
                            rho_o_b = contract('xrp,pi->xri', ao, ctx.orbo_b)
                            rho_v_a = contract('xrp,pi->xri', ao, ctx.orbv_a)
                            rho_ov_b2a = contract('xri,ra->xria', rho_o_b, rho_v_a[0])
                            rho_ov_b2a[1:4] += contract('ri,xra->xria', rho_o_b[0], rho_v_a[1:4])
                            w_ov = contract('xyr,xria->yria', wfxc * 2.0, rho_ov_b2a)
                            iajb = contract('xria,xrjb->iajb', w_ov, rho_ov_b2a)
                            a_b2a += iajb
                    elif self.xctype == 'MGGA':
                        ao_deriv = 1
                        for ao, mask, weight, coords in _iter_block_data(mf, ni, ao_deriv, max_memory, force_cpu=True):
                            p0 = p1
                            p1 += weight.shape[0]
                            wfxc = fxc[..., p0:p1] * weight
                            rho_ob = contract('xrp,pi->xri', ao, ctx.orbo_b)
                            rho_va = contract('xrp,pi->xri', ao, ctx.orbv_a)
                            rho_ov_b2a = contract('xri,ra->xria', rho_ob, rho_va[0])
                            rho_ov_b2a[1:4] += contract('ri,xra->xria', rho_ob[0], rho_va[1:4])
                            tau_ov_b2a = contract('xri,xra->ria', rho_ob[1:4], rho_va[1:4]) * 0.5
                            rho_ov_b2a = np.vstack([rho_ov_b2a, tau_ov_b2a[np.newaxis]])
                            w_ov = contract('xyr,xria->yria', wfxc * 2.0, rho_ov_b2a)
                            iajb = contract('xria,xrjb->iajb', w_ov, rho_ov_b2a)
                            a_b2a += iajb
                    elif self.xctype == 'HF':
                        pass
                    elif self.xctype == 'NLC':
                        raise NotImplementedError('NLC functional is not supported here.')
                    else:
                        raise NotImplementedError(f'Unsupported xctype: {self.xctype}')
            else:
                a_b2a = add_hf_a_b2a(a_b2a, mf, ctx.orbo_b, ctx.orbv_a, ctx.nc, ctx.nv, hyb=1)

            focka_mo, fockb_mo = _get_mo_fock(mf, ctx.mo_coeff, ctx.mo_occ, force_cpu=True)
            amat = _pair_hessian_block_b2a(
                fockb_mo[:ctx.nc, :ctx.nc],
                focka_mo[ctx.nocc_a:, ctx.nocc_a:],
                a_b2a,
            )
        finally:
            set_backend(mode)

        self.A = np.asarray(amat)
        return self.A
    
    def get_Amat(self):
        if self.method == 0:
            self.get_Amat_ALDA0()
        elif self.method == 1:
            self.get_Amat_MCOL(self.collinear_samples)
        elif self.method == 2:
            self.get_Amat_COL()
        else:
            raise NotImplementedError(f"Unsupported method={self.method!r}.")
        return self.A

    def _diagonalize_dense(self, amat, nstates):
        amat = np.asarray(_asnumpy(amat))
        if self.davidson_backend == "gpu":
            cp = require_cupy()
            e, v = cp.linalg.eigh(cp.asarray(amat))
            self.e = e[:nstates]
            self.v = v[:, :nstates]
        else:
            e, v = np.linalg.eigh(amat)
            self.e = e[:nstates]
            self.v = v[:, :nstates]
        return self.e, self.v
    
    def gen_tda_operation_sf(self):
        if self.method == 1:
            vresp = gen_response_sf_mc(
                self.mf,hermi=0,collinear_samples=self.collinear_samples,
                ctx=self.ctx,
                mcol_grad_shift=getattr(self, "mcol_grad_shift", 0.0),
            )
        else:
            vresp = gen_response_sf(
                self.mf, hermi=0, ctx=self.ctx, with_xc=self.method == 0
            )
        problem = _make_spinflip_problem(self.ctx, self._get_fock_mo(), self.isf)
        return _make_spinflip_vind(problem, vresp), problem.hdiag
    
    def _apply_davidson_matvec_batch(self, vind, zs, batch_size=None):
        if batch_size is None:
            batch_size = getattr(self, "davidson_matvec_batch_size", None)
        if batch_size is None or getattr(zs, "ndim", 1) == 1 or zs.shape[0] <= batch_size:
            return vind(zs)

        blocks = []
        for start in range(0, zs.shape[0], batch_size):
            blocks.append(vind(zs[start:start + batch_size]))
        return get_array_module(blocks[0]).concatenate(blocks, axis=0)

    def init_guess(self, nstates):
        return _build_initial_guess_from_gaps(_spinflip_gaps(self.ctx, self.isf), nstates)
    
    def davidson_process(self, nstates, init_space=None):
        vind, hdiag = self.gen_tda_operation_sf()
        matvec_batch_size = self.davidson_matvec_batch_size
        if matvec_batch_size is not None:
            base_vind = vind
            vind = lambda zs: self._apply_davidson_matvec_batch(
                base_vind, zs, matvec_batch_size
            )
        nroots = min(nstates, int(hdiag.size))
        x0 = _prepare_davidson_init_space(self.init_guess(nroots), init_space)

        converged, e, x1 = _run_davidson(
            self.mf, self.davidson_backend,
            vind, hdiag, x0, nroots,
            davidson_method=self.davidson_method,
            davidson_verbose=self.davidson_verbose,
        )
        self.converged = converged
        self.e = xp.asarray(e)
        self.v = xp.asarray(_asnumpy(x1)).T
        if self.davidson_verbose:
            logger.info('SF_TDA_up {} converged: {}', self.davidson_method, converged)
        return self.e, self.v

    def analyse(
        self,
        threshold=0.1,
        analyze_symmetry=False,
        point_group=None,
        symmetry_tol=1.0e-3,
        energy_tol=1.0e-5,
        projection_backend="auto",
        symmetry_kwargs=None,
    ):
        symmetry_labels = None
        if analyze_symmetry:
            from ..utils.symmetry import analyze_state_symmetry_labels

            kwargs = {} if symmetry_kwargs is None else dict(symmetry_kwargs)
            symmetry_labels, self.symmetry_report = analyze_state_symmetry_labels(
                self,
                point_group=point_group,
                symmetry_tol=symmetry_tol,
                energy_tol=energy_tol,
                projection_backend=projection_backend,
                active_roots=range(self.nstates),
                **kwargs,
            )
        for nstate in range(self.nstates):
            value = _asnumpy(self.v[:, nstate])
            x_cv = value[:self.nc * self.nv].reshape(self.nc, self.nv)
            irrep_text = ""
            if symmetry_labels is not None and nstate < len(symmetry_labels):
                irrep_text = f" irrep={symmetry_labels[nstate]}"
            print(
                f'Excited state {nstate+1} '
                f'{float(_asnumpy(self.e)[nstate])*ha2eV:10.5f} eV{irrep_text}'
            )
            for occ, vir in zip(*np.where(abs(x_cv) > threshold)):
                vir_label = vir + 1 + self.nc + self.no
                print(f'{100*x_cv[occ, vir]**2:3.0f}% CV(ab) '
                      f'{occ+1}a -> {vir_label}b {x_cv[occ, vir]:10.5f}')
            print(' ')

    def transition_dipole_matrix(self):
        """Excited-state to excited-state transition dipole matrix in a.u."""
        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)
        dip_ao = _molecular_dipole_integrals(mf)
        mo_coeff = _asnumpy(ctx.mo_coeff)
        ints_aa = contract("xpq,pi,qj->xij", dip_ao, mo_coeff[0].conj(), mo_coeff[0])
        ints_bb = contract("xpq,pi,qj->xij", dip_ao, mo_coeff[1].conj(), mo_coeff[1])
        vir_a = _asnumpy(ctx.viridx_a)
        occ_b = _asnumpy(ctx.occidx_b)
        r_vv_a = np.asarray(ints_aa[:, vir_a][:, :, vir_a])
        r_oo_b = np.asarray(ints_bb[:, occ_b][:, :, occ_b])

        vectors = _asnumpy(self.v)
        nstates = min(self.nstates, vectors.shape[1])
        amps = [
            vectors[:, istate].reshape(self.nc, self.nv)
            for istate in range(nstates)
        ]
        tdm = np.zeros((nstates, nstates, 3))
        for i, c0 in enumerate(amps):
            for j, c1 in enumerate(amps):
                tdm[i, j] = (
                    np.einsum("ia,xab,ib->x", c0, r_vv_a, c1, optimize=True)
                    - np.einsum("ia,xji,ja->x", c0, r_oo_b, c1, optimize=True)
                )
        return tdm

    def _checked_state_index(self, state):
        nstates = min(self.nstates, _asnumpy(self.v).shape[1])
        state = int(state)
        if state < 0:
            state += nstates
        if state < 0 or state >= nstates:
            raise IndexError(f"state index {state} out of range for {nstates} states")
        return state

    def _state_amplitude(self, state):
        state = self._checked_state_index(state)
        return _asnumpy(self.v[:, state]).reshape(self.nc, self.nv)

    def _empty_transition_density_matrix(self, dtype=float):
        ctx = self.ctx
        mo_coeff = _asnumpy(ctx.mo_coeff)
        nmo_a = int(mo_coeff[0].shape[1])
        nmo_b = int(mo_coeff[1].shape[1])
        return np.zeros((nmo_a + nmo_b, nmo_a + nmo_b), dtype=dtype)

    def transition_density_matrix(self, state_f=1, state_i=1):
        """Normal-ordered spin-MO transition density using physical state labels.

        State 0 is the reference determinant. Excited states start at 1.
        A reference-to-excited transition density is zero in either direction
        by spin selection. For identical excited states, return the density
        change relative to the reference.
        """
        if state_f is None or state_i is None:
            raise ValueError("use physical state 0 for the reference state")
        state_f, state_i = int(state_f), int(state_i)
        if min(state_f, state_i) < 0:
            raise ValueError("physical state labels must be nonnegative")
        if state_f == 0 and state_i == 0:
            raise ValueError("at least one state must be an excited state")
        if state_f == 0 or state_i == 0:
            self._checked_state_index(max(state_f, state_i) - 1)
            return self._empty_transition_density_matrix()

        amp_f = self._state_amplitude(state_f - 1)
        amp_i = self._state_amplitude(state_i - 1)
        gamma = self._empty_transition_density_matrix(dtype=np.result_type(amp_f, amp_i))
        ctx = self.ctx
        vir_a = _asnumpy(ctx.viridx_a).astype(int)
        occ_b = _asnumpy(ctx.occidx_b).astype(int)
        nmo_a = int(_asnumpy(ctx.mo_coeff)[0].shape[1])

        gamma[np.ix_(vir_a, vir_a)] += contract("ia,ib->ab", amp_f.conj(), amp_i)
        beta = nmo_a
        gamma[np.ix_(beta + occ_b, beta + occ_b)] -= contract("ia,ja->ji", amp_f.conj(), amp_i)
        return gamma

    def nto(self, state_f=1, state_i=1, nroots=None):
        """Natural transition orbitals using the transition density's physical labels."""
        gamma = self.transition_density_matrix(state_f=state_f, state_i=state_i)
        particles, singular_values, holes_h = np.linalg.svd(gamma, full_matrices=False)
        holes = holes_h.conj().T
        if nroots is not None:
            nroots = min(int(nroots), singular_values.size)
            singular_values = singular_values[:nroots]
            holes = holes[:, :nroots]
            particles = particles[:, :nroots]
        return singular_values, holes, particles

    def block_nto(self, state=0, nroots=None):
        """SVD channel of the spin-flip CV block for a zero-based root index."""
        amp = self._state_amplitude(state)
        particles_local, singular_values, holes_h = np.linalg.svd(amp.T, full_matrices=False)
        holes_local = holes_h.conj().T
        block_weight = float(np.real_if_close(np.sum(np.abs(singular_values) ** 2)))
        if nroots is not None:
            keep = min(int(nroots), singular_values.size)
            singular_values = singular_values[:keep]
            particles_local = particles_local[:, :keep]
            holes_local = holes_local[:, :keep]

        ctx = self.ctx
        mo_coeff = _asnumpy(ctx.mo_coeff)
        nmo_a = int(mo_coeff[0].shape[1])
        nmo_b = int(mo_coeff[1].shape[1])
        vir_a = _asnumpy(ctx.viridx_a).astype(int)
        occ_b = _asnumpy(ctx.occidx_b).astype(int)
        holes = np.zeros((nmo_a + nmo_b, singular_values.size), dtype=holes_local.dtype)
        particles = np.zeros((nmo_a + nmo_b, singular_values.size), dtype=particles_local.dtype)
        holes[nmo_a + occ_b, :] = holes_local
        particles[vir_a, :] = particles_local
        return {
            "CV": {
                "source": "beta_occ",
                "target": "alpha_vir",
                "singular_values": singular_values,
                "weights": np.abs(singular_values) ** 2,
                "block_weight": block_weight,
                "holes": holes,
                "particles": particles,
            }
        }

    def calculate_TDM(self):
        tdm = self.transition_dipole_matrix()
        energies = _asnumpy(self.e)[:tdm.shape[0]]
        osc = (2.0 / 3.0) * (
            (energies[:, None] - energies[None, :]) * np.einsum("ijx,ijx->ij", tdm, tdm)
        )
        print("Excited state to Excited state transition dipole moments(a.u.)")
        print("StateL StateR      X        Y        Z      f(L<-R)")
        for i in range(tdm.shape[0]):
            for j in range(tdm.shape[1]):
                print(
                    f" {i + 1:2d}     {j + 1:2d}    "
                    f"{tdm[i, j, 0]:>8.4f} {tdm[i, j, 1]:>8.4f} {tdm[i, j, 2]:>8.4f}  "
                    f"{osc[i, j]:>8.4f} "
                )
        return tdm, osc

    analyze_TDM = calculate_TDM

    def kernel(self, nstates=1, save=False, save_file=None, init_space=None):
        """Solve for the lowest ``nstates`` spin-flip-up excited states.

        Parameters
        ----------
        nstates : int, default=1
            Number of excited roots to compute.
        save : bool, default=False
            Whether to save results to a compressed ``.npz`` archive.
        save_file : str or pathlib.Path, optional
            Destination path when ``save=True``.
        init_space : array_like, optional
            Optional initial trial vectors for the iterative solver.

        Returns
        -------
        energies_ev : numpy.ndarray
            Vertical excitation energies in eV of shape ``(nroots,)`` where
            ``nroots = min(nstates, dim)``.
        vectors : ndarray
            Normalized excitation eigenvectors of shape ``(dim, nroots)``.
        """
        with self._solving(nstates, self.nocc_b * self.nvir_a) as nroots:
            if self.davidson:
                self.davidson_process(nroots, init_space=init_space)
            else:
                self._diagonalize_dense(self.get_Amat(), nroots)
        if save:
            self.save_results(save_file)
        return _asnumpy(self.e * ha2eV), self.v
