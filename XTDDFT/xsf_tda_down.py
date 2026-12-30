"""Spin-adapted spin-flip-down TDA (XSF-TDA-down) response solver."""

import math
from copy import copy
from functools import reduce
from operator import add
from numbers import Integral
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
from pyscf import ao2mo, df, lib, scf
from pyscf.dft import numint2c, roks
from pyscf.pbc.dft import numint2c as pbc_numint2c
from ..utils import hxc_part
from ..utils.hxc_part import (
    b88_excitation_fock,
    normalize_grad_shift,
    normalize_mcol_grad_shift,
    cache_xc_kernel_sf_mc,
    gen_response_sf,
    gen_response_sf_mc,
    AldA0
)
from .base import (
    XTDDFT_base,
    _ao2mo_full_gamma,
    _ao_response_batches,
    _build_initial_guess_from_gaps,
    _df_ao2mo_pbc,
    _ensure_gamma_df,
    _get_gamma_kpt,
    _get_hf_mo_fock,
    _get_j,
    _get_jk,
    _get_k,
    _get_mo_fock,
    _get_ovlp,
    _gpu_oom,
    _gpu_ri_jk,
    _is_gpu4pyscf_df,
    _is_gpu_mf,
    _is_pbc_mf,
    _iter_block_data,
    _make_rohf_reference_mf,
    _molecular_dipole_integrals,
    _normalize_davidson_method,
    _prepare_davidson_init_space,
    _response_batches,
    _run_davidson,
    _spinflip_gaps,
    _as_cpu_mf,
    _as_cpu_ctx,
    _system,
    _make_reference_dm,
    _response_max_memory,
)
from ..utils.backend import _asarray, _asnumpy, backend, contract, require_cupy, xp
from ..utils.unit import ha2eV
from ..utils import response_grid, transition_dipole
from ..utils import ri_response as ri

try:
    from loguru import logger
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

def add_hf_a_a2b(a_a2b, mf, orbo_a, orbv_b, nocc_a, nvir_b, hyb=1, omega=None):
    #K矩阵中含有的精确交换部分
    if abs(hyb) < 1e-14 or nocc_a == 0 or nvir_b == 0:
        return a_a2b

    if _is_pbc_mf(mf):
        eri_mo = _df_ao2mo_pbc(
            mf, [orbo_a, orbo_a, orbv_b, orbv_b],
            omega=omega, compact=False,
        )
    elif (getattr(mf, "with_df", None) is not None
          and not getattr(mf, "only_dfj", False)):
        # Dense SF must use the same RI-JK integrals as mf.get_k in Davidson.
        coeffs = [orbo_a, orbo_a, orbv_b, orbv_b]
        if omega is None or abs(omega) < 1e-14:
            eri_mo = mf.with_df.ao2mo(coeffs, compact=False)
        else:
            with mf.with_df.range_coulomb(omega) as rsh_df:
                eri_mo = rsh_df.ao2mo(coeffs, compact=False)
    else:
        with mf.mol.with_range_coulomb(omega):
            eri_mo = ao2mo.general(
                mf.mol, [orbo_a, orbo_a, orbv_b, orbv_b], compact=False,
            )

    eri_mo = np.asarray(eri_mo).reshape(nocc_a,nocc_a,nvir_b,nvir_b)
    a_a2b -= contract('ijba->iajb', eri_mo) * hyb
    # ao2mo omits the exchange G=0 correction included by get_k.
    if _is_pbc_mf(mf) and getattr(mf, "exxdiv", None) is not None:
        from pyscf.pbc.tools import pbc

        if mf.exxdiv != "ewald":
            raise NotImplementedError("Dense SF supports exxdiv=None or 'ewald'")
        exx_shift = hyb * pbc.madelung(mf.cell, _get_gamma_kpt(mf), omega=omega)
        overlap = np.asarray(_get_ovlp(mf))
        a_a2b -= exx_shift * contract(
            "ij,ab->iajb",
            orbo_a.conj().T @ overlap @ orbo_a,
            orbv_b.conj().T @ overlap @ orbv_b,
        )
    return a_a2b

def construct_xc_a2b(ao, orbo_a, orbv_b, fxc_ab):
    rho_o_a = contract('rp,pi->ri', ao, orbo_a)
    rho_v_b = contract('rp,pi->ri', ao, orbv_b)
    rho_ov_a2b = contract('ri,ra->ria', rho_o_a, rho_v_b)
    w_ov = contract('ria,r->ria', rho_ov_a2b, fxc_ab)
    iajb = contract('ria,rjb->iajb', rho_ov_a2b, w_ov)
    return iajb

def _pair_hessian_block_a2b(occ_fock_a, vir_fock_b, tensor_block):
    nocc_a = occ_fock_a.shape[0]
    nvir_b = vir_fock_b.shape[0]
    return (
        contract('ij,ab->iajb', np.eye(nocc_a), vir_fock_b)
        - contract('ji,ab->iajb', occ_fock_a, np.eye(nvir_b))
        + tensor_block.reshape(nocc_a, nvir_b, nocc_a, nvir_b)
    )

def _convert_a2b_to_cv_co_ov_oo(amat, nc, no, nv):
    """Convert flattened (C,O)x(O,V) a->b order to CV|CO|OV|OO order."""
    nvir_b = no + nv
    idx = []
    idx.extend(i * nvir_b + a for i in range(nc) for a in range(no, nvir_b))  # CV
    idx.extend(i * nvir_b + a for i in range(nc) for a in range(no))  # CO
    idx.extend(i * nvir_b + a for i in range(nc, nc + no) for a in range(no, nvir_b))   # OV
    idx.extend(i * nvir_b + a for i in range(nc, nc + no) for a in range(no))  # OO

    ordered = np.asarray(amat)[np.ix_(idx, idx)]
    return ordered


def _df_delta_a_response(mf, core, opened):
    with_df = getattr(mf, "with_df", None)
    if type(with_df) is not df.DF or getattr(mf, "only_dfj", False):
        return None
    cderi = with_df._cderi
    nao = core.shape[0]
    if (type(cderi) is not np.ndarray or cderi.dtype != np.double
            or cderi.ndim != 2 or cderi.shape[1] != nao * (nao + 1) // 2):
        return None

    left = (core, opened)
    rank = core.shape[1] + opened.shape[1]
    spare = max(0, (mf.max_memory - lib.current_memory()[0]) * 1e6)
    budget = min(128 * 1024**2, spare / 4)
    factor_bytes = len(cderi) * nao * rank * cderi.itemsize
    # Bound resident half-transformed integrals and the per-matvec work buffers.
    room = budget - factor_bytes
    aux_batch = 64
    factors = []

    def response(right, densities):
        nvec = right[0].shape[0]
        work_bytes = aux_batch * nao * (nao + 6 * nvec * rank) * cderi.itemsize
        if work_bytes > room or with_df._cderi is not cderi:
            return None

        # For D = L R^T, K[D] is the auxiliary sum of (B L) (B R)^T.
        groups = (0, 0, 1, 1)
        rhs = np.concatenate([r.transpose(1, 0, 2).reshape(nao, -1) for r in right], axis=1)
        split = (0, *np.cumsum([nvec * r.shape[2] for r in right]))
        vk = [np.zeros_like(dm) for dm in densities]
        for i, (start, stop) in enumerate(lib.prange(0, len(cderi), aux_batch)):
            b = lib.unpack_tril(cderi[start:stop])
            if i == len(factors):
                factors.append([np.ascontiguousarray((b @ c).transpose(0, 2, 1))
                                .reshape(-1, nao) for c in left])
            br = b.reshape(-1, nao) @ rhs
            for j, group in enumerate(groups):
                nocc = left[group].shape[1]
                block = br[:, split[j]:split[j + 1]].reshape(len(b), nao, nvec, nocc)
                block = block.transpose(2, 0, 3, 1).reshape(nvec, -1, nao)
                vk[j] += factors[i][group].T @ block

        j_co, j_ov = _get_j(mf, np.concatenate(densities[1:3]), hermi=0).reshape(2, nvec, nao, nao)
        return ((None, vk[0]), (j_co, vk[1]), (j_ov, vk[2]), (None, vk[3]))

    return response


def _validate_sa(sa):
    if isinstance(sa, bool) or not isinstance(sa, Integral) or sa not in (0, 1, 2, 3):
        raise ValueError("SA must be an integer in (0, 1, 2, 3)")


def _exchange_weights(hyb, sa, p, foo, fglobal):
    # Rows and columns in CV, CO, OV, OO order. Delta A is full exchange.
    w = np.full((4, 4), -hyb, dtype=float)
    if sa >= 2:
        w[0, 1:3] -= fglobal*(math.sqrt((p+1)/p)-1)
        w[1, 2] -= fglobal/(p-1)
    if sa == 3:
        w[0, 3] -= fglobal*foo*(math.sqrt((p+1)/(p-1))-1)
        w[1:3, 3] -= fglobal*foo*(math.sqrt(p/(p-1))-1)
    return np.triu(w)+np.triu(w, 1).T


def _delta_a_response(td, hf, qco, qov, foo, fglobal):
    xp = backend.xp
    c, o, v = td.nc, td.no, td.nv
    fa, fb = hf
    fs = (fb-fa)*.5
    cc, vv, cvf = fs[:c, :c], fs[c+o:, c+o:], fs[:c, c+o:]
    ac, bv = fa[:c, c:c+o], fb[c+o:, c:c+o]
    bc, av = fb[:c, c:c+o], fa[c+o:, c:c+o]
    eye = xp.eye(o)
    f1, f2 = math.sqrt((o+1)/o)-1, math.sqrt((o+1)/(o-1))
    f3, f4 = math.sqrt(o/(o-1))-1, 1/math.sqrt(o*(o-1))

    def add(y, cv, co, ov, oo):
        n = len(y)
        left = co.reshape(n, -1) @ qco.T
        right = ov.reshape(n, -1) @ qov.T
        if td.SA >= 2:
            left, right = left-right, right-left
        dcv = (cv @ vv.T + cc.T @ cv) * (2/o)
        dco = (2*cc.T @ co - (left @ qco).reshape(n, c, o))/(o-1)
        dov = (2*ov @ vv.T - (right @ qov).reshape(n, o, v))/(o-1)
        if td.SA >= 2:
            dcv += f1*(co @ bv.T - ac @ ov)
            dco += f1*(cv @ bv)
            dov -= f1*(ac.T @ cv)
        if td.SA == 3:
            tr = xp.trace(oo, axis1=1, axis2=2)[:, None, None]
            dcv += foo*(2*f2/o)*tr*cvf
            dco += foo*(-f3*(ac @ oo)+f4*tr*bc)
            dov += foo*(f3*(oo @ bv.T)-f4*tr*av.T)
            trace = (2*f2/o)*(cv*cvf).sum((1, 2)) + f4*((co*bc).sum((1, 2))-(ov*av.T).sum((1, 2)))
            y[:, c:, :o] += fglobal*foo*(trace[:, None, None]*eye + f3*(ov @ bv - ac.T @ co))
        y[:, :c, o:] += fglobal*dcv
        y[:, :c, :o] += fglobal*dco
        y[:, c:, o:] += fglobal*dov

    return add


class XSF_TDA_down(XTDDFT_base): # just for ROKS
    """Spin-adapted spin-flip-down TDA solver (:math:`S_f = S_i - 1`, :math:`\\alpha \\to \\beta`).

    Supports molecular and Gamma-point PBC ROKS/ROHF and UKS/UHF references
    with ALDA0, multicollinear (MCOL), or collinear (COL) spin-flip kernels
    and configurable spin-adaptation level ``SA``.

    Parameters
    ----------
    mf : pyscf.scf.hf.SCF
        Converged ROKS/ROHF or UKS/UHF reference object.
    method : {0, 1, 2}
        Spin-flip XC kernel: ``0`` for ALDA0, ``1`` for multicollinear (MCOL),
        and ``2`` for collinear (COL, omitting the transverse semilocal XC kernel).
    davidson : bool, default=True
        Use iterative eigensolver (``True``) or dense matrix diagonalization.
    SA : {0, 1, 2, 3}, optional
        Spin-adaptation correction level for restricted open-shell references
        with :math:`S_i \\ge 1`: ``0`` = conventional SF-TDA, ``1`` = diagonal
        :math:`\\Delta A` blocks only, ``2`` = all :math:`\\Delta A` blocks
        except OO, ``3`` = full :math:`\\Delta A`. Unrestricted references
        (UKS/UHF) always bypass :math:`\\Delta A` and default to ``0``;
        restricted references default to ``3`` (use ``SA=0`` for doublet or
        closed-shell references).
    davidson_backend : {'cpu', 'gpu', 'auto'}, default='cpu'
        Execution backend for the iterative eigensolver.
    davidson_method : {'davidson', 'krylov'}, default='davidson'
        Iterative solver implementation.
    collinear_samples : int, default=60
        Number of Gauss-Legendre quadrature points used by the MCOL spin-flip
        projection (``method=1`` via ``mcfun``).
    delta_a_jk_batch_size : int, optional
        Maximum densities per call for full-range :math:`\\Delta A` J/K contractions.
    delta_a_diag_j_batch_size : int, optional
        Maximum batch size for diagonal Coulomb contractions in :math:`\\Delta A`.
        The direct molecular projection batches open-shell densities.
    df_cache : DFCderiCacheConfig or dict or str, optional
        Optional CDERI cache configuration for density-fitted PBC calculations.
    delta_a_diag_method : {'response', 'df', 'pbc_df', 'auto'}, optional
        Defaults to auto for standard molecular CPU RI-JK and response otherwise.
        Algorithm used to build the diagonal preconditioner of :math:`\\Delta A`.
    delta_a_diag_df_aux_batch_size : int, default=256
        Maximum auxiliary-basis batch size when computing DF diagonal terms.
    delta_a_diag_df_backend : {'cpu', 'gpu', 'auto'}, default='auto'
        Backend for DF diagonal preconditioner evaluation.
    davidson_matvec_batch_size : int, optional
        Maximum number of trial vectors contracted simultaneously per matvec.
    davidson_verbose : bool, default=True
        Print iterative solver diagnostics.
    mcol_grad_shift : float, default=0.0
        Non-negative gradient regularization shift :math:`\\eta` for MCOL GGA/MGGA kernels.
    fock_grad_shift : float, default=0.0
        Non-negative B88 shift in bohr^-4 for the excitation Fock terms and
        their derivatives in molecular CPU ROKS with ALDA0 or MCOL.
        Independent of ``mcol_grad_shift``. Zero disables the shift.
    accelerate : bool or "python", default=True
        True selects supported optimizations automatically. "python" skips
        XTDDFT's native kernels. False uses the reference implementation.
    pair_mib, derivative_mib : float or "auto", optional
        Extra space for response and derivative caches in MiB. Zero disables
        that cache. The default estimates available memory for each request.
    """
    def __init__(self, mf, method, davidson=True, SA = None, davidson_backend="cpu",
                 davidson_method="davidson",
                 collinear_samples=60, delta_a_jk_batch_size=None,
                 delta_a_diag_j_batch_size=None, df_cache=None,
                 delta_a_diag_method=None, delta_a_diag_df_aux_batch_size=256,
                 delta_a_diag_df_backend="auto", davidson_matvec_batch_size=None,
                 *, davidson_verbose=True, mcol_grad_shift=0.0, fock_grad_shift=0.0,
                 accelerate=True, pair_mib="auto", derivative_mib="auto"):
        """SA=0: SF-TDA
           SA=1: only add diagonal block for dA
           SA=2: add all dA except for OO block
           SA=3: full dA
        """
        if SA is not None:
            _validate_sa(SA)
        if method not in (0, 1, 2):
            raise ValueError("method must be 0 (ALDA0), 1 (multicollinear), or 2 (collinear)")
        davidson_backend = davidson_backend.lower()
        if davidson_backend not in ("cpu", "gpu", "auto"):
            raise ValueError("davidson_backend must be 'cpu', 'gpu', or 'auto'")
        davidson_method = _normalize_davidson_method(davidson_method)
        mcol_grad_shift = normalize_mcol_grad_shift(mcol_grad_shift)
        super().__init__(mf, method, davidson=davidson, df_cache=df_cache,
                         davidson_verbose=davidson_verbose, accelerate=accelerate,
                         pair_mib=pair_mib, derivative_mib=derivative_mib)
        logger.info("XSF_TDA_down method=0 ALDA0, method=1 multicollinear, method=2 collinear")
        self.isf = -1
        # spin flip down
        self.type_u = _asnumpy(self.mf.mo_coeff).ndim == 3
        self.re = not self.type_u
        # whether to project OO and remove redundant states
        self.davidson_backend = "cpu" if davidson_backend == "auto" else davidson_backend
        self.davidson_method = davidson_method
        self.collinear_samples = collinear_samples
        self.mcol_grad_shift = mcol_grad_shift
        self.fock_grad_shift = normalize_grad_shift(fock_grad_shift, "fock_grad_shift")
        if self.fock_grad_shift:
            if method not in (0, 1):
                raise ValueError("fock_grad_shift requires method=0 (ALDA0) or method=1 (MCOL)")
            if (_is_gpu_mf(self.mf) or _is_pbc_mf(self.mf) or self.mfxctype is None
                    or not isinstance(self.mf, scf.rohf.ROHF) or np.iscomplexobj(self.mo_coeff)):
                raise NotImplementedError("fock_grad_shift requires real molecular CPU ROKS")
        if delta_a_jk_batch_size is not None and delta_a_jk_batch_size < 1:
            # construct the jk matrix according to the batch sizes
            raise ValueError("delta_a_jk_batch_size must be a positive integer or None")
        self.delta_a_jk_batch_size = delta_a_jk_batch_size
        if delta_a_diag_j_batch_size is not None and delta_a_diag_j_batch_size < 1:
            raise ValueError("delta_a_diag_j_batch_size must be a positive integer or None")
        self.delta_a_diag_j_batch_size = delta_a_diag_j_batch_size
        if delta_a_diag_method is None:
            # 只给标准分子 CPU RI-JK 启用半变换，显式选路和其他后端保持原约定。
            use_df = (not _is_gpu_mf(mf) and not _is_pbc_mf(mf)
                      and type(getattr(mf, "with_df", None)) is df.DF
                      and not getattr(mf, "only_dfj", False) and not self.type_u
                      and self.mo_coeff.dtype == np.double)
            delta_a_diag_method = "auto" if use_df else "response"
        delta_a_diag_method = delta_a_diag_method.lower()
        if delta_a_diag_method not in ("response", "df", "pbc_df", "auto"):
            raise ValueError("delta_a_diag_method must be 'response', 'df', 'pbc_df', or 'auto'")
        self.delta_a_diag_method = delta_a_diag_method
        if delta_a_diag_df_aux_batch_size is not None and delta_a_diag_df_aux_batch_size < 1:
            # Controls how many auxiliary functions are processed per batch along
            # the auxiliary-basis index \(L\) in the DF three-center integrals.
            raise ValueError("delta_a_diag_df_aux_batch_size must be a positive integer or None")
        self.delta_a_diag_df_aux_batch_size = delta_a_diag_df_aux_batch_size
        delta_a_diag_df_backend = delta_a_diag_df_backend.lower()
        if delta_a_diag_df_backend not in ("cpu", "gpu", "auto"):
            raise ValueError("delta_a_diag_df_backend must be 'cpu', 'gpu', or 'auto'")
        self.delta_a_diag_df_backend = delta_a_diag_df_backend
        if davidson_matvec_batch_size is not None and davidson_matvec_batch_size < 1:
            # perform matrix multiplication for several roots at a time
            raise ValueError("davidson_matvec_batch_size must be a positive integer or None")
        self.davidson_matvec_batch_size = davidson_matvec_batch_size
        # The SA=0 hdiag debug shortcut is disabled; keep the argument only for
        # compatibility with existing callers.
        # self.debug_sa0_hdiag = bool(debug_sa0_hdiag)
        self.SA = (0 if self.type_u else 3) if SA is None else SA
        self.re = not self.type_u and self.SA > 0
        spin_mf = _as_cpu_mf(mf)
        _,dsp1 = spin_mf.spin_square()
        self.ground_s = (dsp1-1)/2

    def _result_method_label(self):
        return {0: "ALDA0", 1: "MCOL", 2: "COL"}.get(self.method, f"method{self.method}")

    def _get_Amat_a2b(self, with_xc):
        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)
        ni = getattr(mf, "_numint", None)

        a_a2b = np.zeros((ctx.nocc_a, ctx.nvir_b, ctx.nocc_a, ctx.nvir_b))
        if self.mfxctype is not None:  # 构建K矩阵
            if ni is None:
                ni = self.ni
            if self.hyb != 0:
                a_a2b = add_hf_a_a2b(a_a2b, mf, ctx.orbo_a, ctx.orbv_b, ctx.nocc_a, ctx.nvir_b, self.hyb)
            # 范围分离泛函的处理
            if abs(self.omega) > 1e-10:
                a_a2b = add_hf_a_a2b(
                    a_a2b, mf, ctx.orbo_a, ctx.orbv_b, ctx.nocc_a, ctx.nvir_b,
                    self.alpha - self.hyb, omega=self.omega
                )
            if with_xc:
                dm0 = _make_reference_dm(mf, ctx.mo_occ)
                make_rho = ni._gen_rho_evaluator(
                    _system(mf), dm0, hermi=0, with_lapl=False
                )[0]
                max_memory = _response_max_memory(mf, None)

            if with_xc and self.xctype in ('LDA', 'GGA', 'MGGA'):
                for ao, mask, weight, coords in _iter_block_data(mf, ni, 0, max_memory, force_cpu=True):
                    rho = (make_rho(0, ao, mask, 'LDA'), make_rho(1, ao, mask, 'LDA'))
                    if self.xctype != 'LDA':
                        # ALDA0 只保留密度，梯度和 MGGA 的动能密度均置零。
                        ncomp = 5 if self.xctype == 'MGGA' else 4
                        density = np.zeros((2, ncomp, weight.size))
                        density[:, 0] = rho
                        rho = density
                    fxc_ab = AldA0(ni, mf, rho, weight, self.xctype)
                    # ALDA0 的核已含权重，不乘 MCOL 的因子 2。并行设置见 hxc_part._accumulate_pair_tiles。
                    if hxc_part.can_tile(self.mf, ao, ctx.orbo_a, ctx.orbv_b, fxc_ab):
                        hxc_part.add_xc_block(a_a2b, ao, ctx.orbo_a, ctx.orbv_b, fxc_ab, max_memory)
                    else:
                        a_a2b += construct_xc_a2b(ao, ctx.orbo_a, ctx.orbv_b, fxc_ab)

        else:
            a_a2b = add_hf_a_a2b(a_a2b, mf, ctx.orbo_a, ctx.orbv_b, ctx.nocc_a, ctx.nvir_b, hyb=1)

        fock = _get_mo_fock(mf, ctx.mo_coeff, ctx.mo_occ, force_cpu=True)
        if with_xc:
            fock, _, _ = b88_excitation_fock(self, fock)
        focka_mo, fockb_mo = fock

        nc = self.nc
        no = self.no
        nv = self.nv
        dim = (nc+no)*(nv+no)
        logger.info(f'The dims of A matrix: {dim}')
        amat = _pair_hessian_block_a2b(
            focka_mo[:ctx.nocc_a, :ctx.nocc_a],
            fockb_mo[ctx.nocc_b:, ctx.nocc_b:],
            a_a2b,
        ).reshape(dim, dim)
        Amat = _convert_a2b_to_cv_co_ov_oo(amat, nc, no, nv)
        del a_a2b
        self.sf_tda_A = np.asarray(Amat)
        return self.sf_tda_A

    def get_Amat_ALDA0(self):
        return self._get_Amat_a2b(with_xc=True)

    def get_Amat_COL(self):
        """Build the method=2 collinear base matrix without a transverse XC kernel."""
        return self._get_Amat_a2b(with_xc=False)

    def get_Amat_MCOL(self, collinear_samples=30):
        r'''A and B matrices for TDDFT response function.

        A[i,a,j,b] = \delta_{ab}\delta_{ij}(E_a - E_i) + (ia||bj)
        B[i,a,j,b] = (ia||jb)

        Spin symmetry is not considered in the returned A, B lists.
        List A has two items: (A_baba, A_abab).
        List B has two items: (B_baab, B_abba).
        '''
        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)

        a_a2b = np.zeros((ctx.nocc_a, ctx.nvir_b, ctx.nocc_a, ctx.nvir_b))

        if self.mfxctype is not None:
            ni0 = mf._numint
            ni = pbc_numint2c.NumInt2C() if _is_pbc_mf(mf) else numint2c.NumInt2C()
            ni.collinear = 'mcol'
            ni.collinear_samples = collinear_samples

            if self.hyb != 0:
                a_a2b = add_hf_a_a2b(a_a2b, mf, ctx.orbo_a, ctx.orbv_b, ctx.nocc_a, ctx.nvir_b, self.hyb)
            if abs(self.omega) > 1e-10:
                a_a2b = add_hf_a_a2b(a_a2b, mf, ctx.orbo_a, ctx.orbv_b, ctx.nocc_a, ctx.nvir_b,
                                     self.alpha - self.hyb, omega=self.omega)

            max_memory = _response_max_memory(mf, None)

            if collinear_samples >= 0:
                fxc = cache_xc_kernel_sf_mc(
                    ni, mf, _system(mf), mf.grids, mf.xc,
                    ctx.mo_coeff, ctx.mo_occ, deriv=2, spin=1,
                    max_memory=max_memory,
                    parallel=(isinstance(self.mf, roks.ROKS) and not _is_pbc_mf(mf)
                              and not _is_gpu_mf(self.mf)),
                    mcol_grad_shift=getattr(self, "mcol_grad_shift", 0.0),
                )[2]
                if self.xctype in ('LDA', 'GGA', 'MGGA'):
                    lda = self.xctype == 'LDA'
                    blocks = _iter_block_data(mf, ni0 if lda else ni, 0 if lda else 1,
                                              max_memory, force_cpu=True)
                    hxc_part.add_mcol_blocks(a_a2b, self.mf, blocks, ctx.orbo_a, ctx.orbv_b,
                                              fxc, max_memory)
                elif self.xctype == 'HF':
                    pass
                elif self.xctype == 'NLC':
                    raise NotImplementedError('NLC functional is not supported here.')
                else:
                    raise NotImplementedError(f'Unsupported xctype: {self.xctype}')
        else:
            a_a2b = add_hf_a_a2b(a_a2b, mf, ctx.orbo_a, ctx.orbv_b, ctx.nocc_a, ctx.nvir_b, hyb=1)

        fock = _get_mo_fock(mf, ctx.mo_coeff, ctx.mo_occ, force_cpu=True)
        (focka_mo, fockb_mo), _, _ = b88_excitation_fock(self, fock)
        dim = (self.nc + self.no) * (self.nv + self.no)
        amat = _pair_hessian_block_a2b(
            focka_mo[:ctx.nocc_a, :ctx.nocc_a],
            fockb_mo[ctx.nocc_b:, ctx.nocc_b:],
            a_a2b,
        ).reshape(dim, dim)
        Amat = _convert_a2b_to_cv_co_ov_oo(amat, self.nc, self.no, self.nv)
        self.sf_tda_A = np.asarray(Amat)
        return self.sf_tda_A

    def get_Amat(self, SA=None, foo=1.0, fglobal=1.0, d_lda=None, fit=True):
        if SA is None:
            SA = self.SA
        _validate_sa(SA)
        if self.method == 0:
            self.get_Amat_ALDA0()
        elif self.method == 1:
            self.get_Amat_MCOL(self.collinear_samples)
        elif self.method == 2:
            self.get_Amat_COL()
        else:
            raise NotImplementedError(f"Unsupported method={self.method!r}.")

        # Delta A is only defined for restricted open-shell references.
        if _asnumpy(self.mf.mo_coeff).ndim == 3:
            self.A = self.sf_tda_A
            return self.A
        if SA == 0:
            logger.info("Performing SF-TDA without finite-spin Delta A.")
            self.A = self.sf_tda_A.copy()
            return self.A

        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)

        nc, no, nv = ctx.nc, ctx.no, ctx.nv
        dim1 = nc * nv
        dim2 = dim1 + nc * no
        dim3 = dim2 + no * nv
        si = no / 2
        if abs(2 * si - 1) < 1e-12:
            raise ValueError(
                "Table-3 Delta A contains 2*S_i-1 denominators and is singular for S_i=1/2. "
                "Use SA=0 for doublet references."
            )

        Amat = np.zeros_like(_asnumpy(self.sf_tda_A))
        hf = _make_rohf_reference_mf(mf)
        fockA_hf, fockB_hf = _get_mo_fock(hf, ctx.mo_coeff, ctx.mo_occ, force_cpu=True)
        fockS = (fockB_hf - fockA_hf) * 0.5
        eri = _ao2mo_full_gamma(mf, ctx.mo_coeff[0])

        iden_C = np.identity(nc)
        iden_O = np.identity(no)
        iden_V = np.identity(nv)

        fockS_C = fockS[:nc, :nc]
        fockS_V = fockS[nc + no:, nc + no:]
        fockS_CV = fockS[:nc, nc + no:]

        # Delta A blocks follow Table 3 for spin-down excitations.
        # Matrix/block order: CV | CO | OV | OO.
        # CV(1)-CV(1)
        Amat[:dim1, :dim1] += (
            contract('ij,ab->iajb', iden_C, fockS_V).reshape(nc * nv, nc * nv)
            + contract('ji,ab->iajb', fockS_C, iden_V).reshape(nc * nv, nc * nv)
        ) / si
        # CO(1)-CO(1)
        Amat[dim1:dim2, dim1:dim2] += (
            2.0 * contract('ji,uv->iujv', fockS_C, iden_O)
            - contract('uijv->iujv', eri[nc:nc + no, :nc, :nc, nc:nc + no])
        ).reshape(nc * no, nc * no) / (2 * si - 1)
        # OV(1)-OV(1)
        Amat[dim2:dim3, dim2:dim3] += (
            2.0 * contract('uv,ab->uavb', iden_O, fockS_V)
            - contract('auvb->uavb', eri[nc + no:, nc:nc + no, nc:nc + no, nc + no:])
        ).reshape(no * nv, no * nv) / (2 * si - 1)

        if SA > 1:
            cv_scale = np.sqrt(1 + 1 / (2 * si)) - 1
            # CV(1)-CO(1); the transpose fills CO(1)-CV(1).
            tmp_CV_CO = cv_scale * (
                contract('ij,av->iajv', iden_C, fockB_hf[nc + no:, nc:nc + no])
                - contract('avji->iajv', eri[nc + no:, nc:nc + no, :nc, :nc])
            ).reshape(nc * nv, nc * no)
            Amat[:dim1, dim1:dim2] += tmp_CV_CO
            Amat[dim1:dim2, :dim1] += tmp_CV_CO.T

            # CV(1)-OV(1); the transpose fills OV(1)-CV(1).
            tmp_CV_OV = cv_scale * (
                -contract('vi,ab->iavb', fockA_hf[nc:nc + no, :nc], iden_V)
                - contract('abvi->iavb', eri[nc + no:, nc + no:, nc:nc + no, :nc])
            ).reshape(nc * nv, no * nv)
            Amat[:dim1, dim2:dim3] += tmp_CV_OV
            Amat[dim2:dim3, :dim1] += tmp_CV_OV.T

            # CO(1)-OV(1); the transpose fills OV(1)-CO(1).
            tmp_CO_OV = (
                contract('uivb->iuvb', eri[nc:nc + no, :nc, nc:nc + no, nc + no:])
                - contract('ubvi->iuvb', eri[nc:nc + no, nc + no:, nc:nc + no, :nc])
            ).reshape(nc * no, no * nv) / (2 * si - 1)
            Amat[dim1:dim2, dim2:dim3] += tmp_CO_OV
            Amat[dim2:dim3, dim1:dim2] += tmp_CO_OV.T

        if SA > 2:
            factor = np.sqrt((2 * si + 1) / (2 * si - 1))
            # OO(1)-OO(1) is zero in Delta A and needs no assignment.
            # CV(1)-OO(1); the transpose fills OO(1)-CV(1).
            tmp_CV_OO = (
                -(factor - 1) * contract(
                    'avwi->iawv', eri[nc + no:, nc:nc + no, nc:nc + no, :nc]
                ).reshape(nc * nv, no * no)
                + (factor / si) * contract('ia,wv->iawv', fockS_CV, iden_O).reshape(nc * nv, no * no)
            )
            Amat[:dim1, dim3:] += foo * tmp_CV_OO
            Amat[dim3:, :dim1] += foo * tmp_CV_OO.T

            # CO(1)-OO(1); the transpose fills OO(1)-CO(1).
            tmp_CO_OO = (
                (np.sqrt(2 * si / (2 * si - 1)) - 1) * (
                    -contract('iw,uv->iuwv', fockA_hf[:nc, nc:nc + no], iden_O).reshape(nc * no, no * no)
                    - contract('uvwi->iuwv', eri[nc:nc + no, nc:nc + no, nc:nc + no, :nc]).reshape(nc * no, no * no)
                )
                + contract('iu,wv->iuwv', fockB_hf[:nc, nc:nc + no], iden_O).reshape(nc * no, no * no)
                / np.sqrt(2 * si * (2 * si - 1))
            )
            Amat[dim1:dim2, dim3:] += foo * tmp_CO_OO
            Amat[dim3:, dim1:dim2] += foo * tmp_CO_OO.T

            # OV(1)-OO(1); the transpose fills OO(1)-OV(1).
            tmp_OV_OO = (
                (np.sqrt(2 * si / (2 * si - 1)) - 1) * (
                    contract('wu,av->uawv', iden_O, fockB_hf[nc + no:, nc:nc + no]).reshape(no * nv, no * no)
                    - contract('avwu->uawv', eri[nc + no:, nc:nc + no, nc:nc + no, nc:nc + no]).reshape(no * nv, no * no)
                )
                - contract('au,wv->uawv', fockA_hf[nc + no:, nc:nc + no], iden_O).reshape(no * nv, no * no)
                / np.sqrt(2 * si * (2 * si - 1))
            )
            Amat[dim2:dim3, dim3:] += foo * tmp_OV_OO
            Amat[dim3:, dim2:dim3] += foo * tmp_OV_OO.T

        A = _asnumpy(self.sf_tda_A) + fglobal * Amat

        self.A = np.asarray(A)
        return self.A

    def _default_fglobal(self, d_lda=0.3, fit=True):
        if abs(self.omega) < 1e-14:
            cx = self.hyb
        else:
            cx = self.hyb + (self.alpha - self.hyb) * math.erf(self.omega)
        fglobal = (1 - d_lda) * cx + d_lda
        if self.method == 1 and fit:
            fglobal *= 4 * (cx - 0.5) ** 2
        return fglobal

    def get_vect(self): # construct Vmat N*(N-1)
        tmp_v = np.zeros((self.no-1,self.no)) #(self.no-1,self.no)
        for i in range(1,self.no): # 1->v1 2->v2 3->v3 ...
            factor = 1/np.sqrt((self.no-i+1)*(self.no-i))
            tmp = [self.no-i] + [-1]*(self.no-i) #(N-i,-1,-1,-1 ...)
            tmp_v[i-1][i-1:] = np.array(tmp)*factor
        self.vect = tmp_v.T # N(N-1)
        #print('v ',v)
        vects = np.eye(self.no*self.no)
        vects = vects[:,:-1] # no*no*(no*no-1)
        index = [0]
        for i in range(1,self.no):
            index.append(i*(self.no+1))
        #print('index ',index)
        for i in range(self.vect.shape[1]):
            vects[0::self.no+1, index[i]] = self.vect[:,i]
        #print(vect)
        return vects

    def remove(self):
        # remove sf=si state
        dim3 = self.nc*self.nv + self.nc*self.no + self.no*self.nv
        A0 = _asnumpy(self.A)
        dim = A0.shape[0]
        self.vects = self.get_vect() # (no*no,no*no-1)
        A = np.zeros((dim-1,dim-1))
        A[:dim3,:dim3] = A0[:dim3,:dim3]
        A[:dim3,dim3:] = A0[:dim3,dim3:] @ self.vects
        A[dim3:,:dim3] = self.vects.T @ A0[dim3:,:dim3]
        A[dim3:,dim3:] = self.vects.T @ A0[dim3:,dim3:] @ self.vects
        return A

    def frozen_A(self, frozen):
        f = 1 if not isinstance(frozen, int) or frozen == 0 else frozen
        A = _asnumpy(self.A)
        minus_cv = A[f * self.nv:, f * self.nv:]
        dim = minus_cv.shape[0]
        kept = np.r_[0:(self.nc - f) * self.nv, (self.nc - f) * self.nv + f * self.no:dim]
        return minus_cv[np.ix_(kept, kept)]

    def _diagonalize_dense(self, amat, nstates):
        mat = xp.asarray(amat)
        e, v = xp.linalg.eigh(mat)
        self.e = xp.asarray(e[:nstates])
        self.v = xp.asarray(v[:, :nstates])
        return self.e, self.v

    def _prepare_dense_A(self, foo=1.0, fglobal=1.0, frozen=None):
        self.A = self.get_Amat(foo=foo, fglobal=fglobal)
        if self.re:
            logger.info(f"fglobal: {fglobal}")
            self.A = self.remove()
        elif frozen is not None:
            self.A = self.frozen_A(frozen)
        return self.A

    def _compress_removed_hdiag(self, hdiag):
        nc, no, nv = self.nc, self.no, self.nv
        dim1 = nc * nv
        dim2 = dim1 + nc * no
        dim3 = dim2 + no * nv
        oo = hdiag[dim3:]
        new_oo = contract("x,xy,xy->y", oo, self.vects.conj(), self.vects)
        new_hdiag = xp.zeros(int(hdiag.size) - 1, dtype=hdiag.dtype)
        new_hdiag[:dim3] = hdiag[:dim3]
        new_hdiag[dim3:] = new_oo
        return new_hdiag

    def _response_j_batch_size(self, total):
        """Choose the number of MO pairs per response-J diagonal batch.

        CPU and CUDA-query failures use a conservative batch of 64.  On a
        GPU, size the batch from 60% of the currently free memory and round
        large batches down to a multiple of 32.  This changes memory use and
        runtime only, not the resulting J diagonal.
        """
        if total <= 0:
            return 1
        if not backend.is_gpu:
            return min(64, total)
        try:
            free_mem, _ = xp.cuda.runtime.memGetInfo()
        except Exception:
            return min(64, total)

        nao = int(self.mo_coeff.shape[-2])
        itemsize = xp.dtype(self.mo_coeff.dtype).itemsize
        response_dim = max(1, int(self.nocc_a) * int(self.nvir_b))
        # Per pair: trial/response AO matrices plus one response-space vector.
        bytes_per_trial = itemsize * (2 * nao * nao + response_dim)
        # Keep space for the two response-space output vectors.
        fixed_bytes = itemsize * (2 * response_dim)
        budget = max(0, int(0.60 * free_mem) - fixed_bytes)
        raw = max(1, int(budget / max(bytes_per_trial, 1)))
        if raw >= 32:
            raw = max(32, (raw // 32) * 32)
        return min(total, raw)

    def _df_cderi_data(self, aux_batch_size=None):
        mo_coeff = _asnumpy(self.mo_coeff)
        nao = int(mo_coeff.shape[-2])
        with_df = getattr(self.mf, "with_df", None)
        if with_df is None:
            raise ValueError("mf.with_df is not available for DF diagonal J")

        if _is_pbc_mf(self.mf):
            _ensure_gamma_df(self.mf)
            cderi = getattr(with_df, "_cderi", None)
            cderi0 = cderi.get(0) if isinstance(cderi, dict) else cderi
            if cderi0 is None:
                raise ValueError("mf.with_df._cderi[0] is not available for DF diagonal J")
            cderi_idx = getattr(with_df, "_cderi_idx", None)
            if cderi_idx is None:
                if int(cderi0.shape[1]) != nao * nao:
                    raise ValueError("PBC DF cderi pair indices are missing")
                pair_idx = np.arange(nao * nao, dtype=np.int64)
            else:
                pair_idx = _asnumpy(cderi_idx[0], dtype=np.int64)
            if pair_idx.size != int(cderi0.shape[1]):
                raise ValueError("PBC DF cderi pair index length does not match cderi columns")
            if pair_idx.size and int(pair_idx.max()) >= nao * nao:
                raise ValueError("PBC DF cderi pair index is out of AO-pair range")
            naux = int(cderi0.shape[0])
            if aux_batch_size is None:
                aux_batch_size = naux

            # The real Gamma GDF pair map stores one orientation per AO
            # pair. Its native J contracts D[p,q] + D[q,p] off diagonal.
            # Without a pair map, a dense nao**2 block already has both.
            # A truncated 2D metric can also have a negative CDERI block.
            negative = None
            if getattr(self.mf.cell, "dimension", 3) == 2:
                cderip = getattr(with_df, "_cderip", None)
                negative = cderip.get(0) if isinstance(cderip, dict) else cderip
                if negative is not None and (negative.ndim != 2 or negative.shape[1] != pair_idx.size):
                    raise ValueError("PBC DF negative-metric block has incompatible AO pairs")

            def iter_blocks():
                for l0 in range(0, naux, aux_batch_size):
                    yield cderi0[l0:min(l0 + aux_batch_size, naux)], 1
                if negative is not None:
                    for l0 in range(0, negative.shape[0], aux_batch_size):
                        yield negative[l0:l0 + aux_batch_size], -1

            return SimpleNamespace(
                mo_coeff=mo_coeff,
                pair_p=pair_idx // nao,
                pair_q=pair_idx % nao,
                symmetric_pairs=cderi_idx is not None,
                iter_blocks=iter_blocks,
            )

        cderi0 = getattr(with_df, "_cderi", None)
        if cderi0 is None and hasattr(with_df, "build"):
            with_df.build()
            cderi0 = getattr(with_df, "_cderi", None)

        nao_pair = nao * (nao + 1) // 2
        tri_p, tri_q = np.tril_indices(nao)
        sparse_pair_p = sparse_pair_q = None
        intopt = getattr(with_df, "intopt", None)
        if (
            _is_gpu4pyscf_df(with_df)
            and intopt is not None
            and hasattr(intopt, "sort_orbitals")
        ):
            mo_coeff = _asnumpy(intopt.sort_orbitals(mo_coeff, axis=[1]))
        if (
            intopt is not None
            and hasattr(intopt, "cderi_row")
            and hasattr(intopt, "cderi_col")
        ):
            sparse_pair_p = _asnumpy(intopt.cderi_row, dtype=np.int64)
            sparse_pair_q = _asnumpy(intopt.cderi_col, dtype=np.int64)
        if hasattr(with_df, "loop"):
            def normalize_loop_block(block):
                if isinstance(block, (tuple, list)):
                    if len(block) == 2 and block[1] is not None:
                        block = block[1].T
                    elif len(block) == 1:
                        block = block[0]
                    else:
                        raise ValueError("Molecular DF loop did not return a CDERI block")
                return block

            # 半变换解包后每行需要 nao² 个元素，必须在后端读入前就能缩小批长。
            def iter_blocks(blksize=aux_batch_size):
                kwargs = {} if blksize is None else {"blksize": blksize}
                try:
                    blocks = with_df.loop(**kwargs, unpack=False)
                except TypeError:
                    blocks = with_df.loop(**kwargs)
                for block in blocks:
                    yield normalize_loop_block(block), 1
        elif cderi0 is not None:
            if int(cderi0.shape[1]) == nao * nao:
                pair_idx = np.arange(nao * nao, dtype=np.int64)
                tri_p, tri_q = pair_idx // nao, pair_idx % nao
                symmetric_pairs = False
            elif int(cderi0.shape[1]) == nao_pair:
                symmetric_pairs = True
            else:
                raise ValueError("Molecular DF cderi has unsupported AO-pair dimension")
            naux = int(cderi0.shape[0])
            if aux_batch_size is None:
                aux_batch_size = naux

            # 直接读取数组时也遵守同一批长，避免一次解包全部辅助行。
            def iter_blocks(blksize=aux_batch_size):
                for l0 in range(0, naux, blksize):
                    yield cderi0[l0:min(l0 + blksize, naux)], 1

            return SimpleNamespace(
                mo_coeff=mo_coeff,
                pair_p=tri_p.astype(np.int64, copy=False),
                pair_q=tri_q.astype(np.int64, copy=False),
                symmetric_pairs=symmetric_pairs,
                # 完整 AO² 布局已含两个方向，再按下三角镜像会重复计数。
                packed_tril=symmetric_pairs,
                iter_blocks=iter_blocks,
            )
        else:
            raise ValueError("Molecular DF cderi is not available; build mf.with_df first")

        pair_p = sparse_pair_p if sparse_pair_p is not None else tri_p
        pair_q = sparse_pair_q if sparse_pair_q is not None else tri_q
        return SimpleNamespace(
            mo_coeff=mo_coeff,
            pair_p=pair_p.astype(np.int64, copy=False),
            pair_q=pair_q.astype(np.int64, copy=False),
            symmetric_pairs=True,
            # 显式 AO 对表可能稀疏或乱序，即使列数碰巧相同也不能按标准下三角解包。
            packed_tril=sparse_pair_p is None,
            iter_blocks=iter_blocks,
        )

    def _packed_j_diagonals(self, data, core, open_a, open_b, virtual, pair_limit, aux_limit):
        # 每次至少投影一个 C 或 V 轨道对应的整组 O。更窄的限制交回原逐对算法。
        nao, no = open_a.shape
        if not no or (pair_limit is not None and pair_limit < no):
            return None
        width = max(self.nc, self.nv, 1)
        if pair_limit is not None:
            width = min(width, pair_limit // no)

        # 半变换只占部分剩余内存，给响应势和 Davidson 子空间留出余量。
        spare = max(0, getattr(self.mf, "max_memory", 0) - lib.current_memory()[0]) * 1e6
        budget = min(128 * 1024**2, spare / 4)
        # 每个辅助行按双精度估算，计入两份压缩行、解包矩阵及新旧半变换和投影的重叠开销。
        row_bytes = 8 * (nao * (nao + 1) + nao**2 + 2 * nao * no + 2 * width * no)
        blksize = min(aux_limit or 256, int(budget // row_bytes))
        if not blksize:
            return None

        co = np.zeros((self.nc, no))
        ov = np.zeros((no, self.nv))
        same_open = np.array_equal(open_a, open_b)
        for packed, sign in data.iter_blocks(blksize):
            if not isinstance(packed, np.ndarray) or packed.dtype != np.double:
                return None
            # 解包函数会从列数推断维数，必须先排除截断块或多余列。
            if packed.ndim != 2 or packed.shape[1] != nao * (nao + 1) // 2:
                raise ValueError("Unexpected packed molecular CDERI shape")
            # J 对角元只需沿 L 累加带度量符号的投影平方。先算 B_L Oβ，
            # 再算 Q_CO = Cαᵀ (B_L Oβ)，无需构造每个 MO 对的 AO 系数矩阵。
            b = lib.unpack_tril(packed)
            bo = b @ open_b
            for i in range(0, self.nc, width):
                q = core[:, i:i+width].T @ bo
                co[i:i+width] += sign * np.einsum("Liu,Liu->iu", q, q)
            # 实对称性给出 Q_OV = (B_L Oα)ᵀ Vβ。只有 Oα 与 Oβ 完全相同才能沿用上面的乘积。
            if not same_open:
                bo = b @ open_a
            for a in range(0, self.nv, width):
                q = bo.transpose(0, 2, 1) @ virtual[:, a:a+width]
                ov[:, a:a+width] += sign * np.einsum("Lua,Lua->ua", q, q)
            # 下一块解包时会先分配新矩阵，提前释放本块以免同时驻留两份 nao² 张量。
            del b, bo
        return co, ov

    def _gpu_df_j_diagonals(self, pair_limit, aux_limit, use_gpu):
        """Project single-device GPU4PySCF RI factors onto shared ROKS orbitals."""
        from .grad._backend import gpu_available_memory

        cp = require_cupy()
        df = self.mf.with_df
        buf = df._cderi[0]
        pairs = df._cderi_idx[0]
        nao, nmo = self.mo_coeff.shape[-2:]
        if df.nao != nao or buf.ndim != 2 or buf.shape[1] != len(pairs):
            raise ValueError("Unexpected GPU4PySCF molecular CDERI shape")

        def blocks(rows):
            if rows:
                # GPU4PySCF 负责筛选和对称展开。恢复底层 (i,j,L) 布局后再合并 j,L。
                for b, _ in df.loop(blksize=rows, unpack=True):
                    yield b.transpose(1, 2, 0)
                return
            # 显存不足时只取一个压缩行。两个方向都已存储的 AO 对只赋值，不重复累加。
            i, j = np.divmod(_asnumpy(pairs), nao)
            b = np.zeros((nao, nao, 1))
            for row in buf:
                b[i, j, 0] = b[j, i, 0] = _asnumpy(row)
                yield b

        def project(rows):
            # 每次重试都从头累加，避免失败前已完成的辅助行被重复计算。
            arr = cp if rows else np
            c, ia, ib = self.mo_coeff[0], self.occidx_a, self.viridx_b
            if not rows:
                c, ia, ib = _asnumpy(c), _asnumpy(ia), _asnumpy(ib)
            o = c[:, ia[self.nc:]]
            out = arr.zeros((self.no, nmo))
            # 同一组 O 同时用于 CO 和 OV。用户限制小于开壳层数时也要分批。
            nu = min(self.no, pair_limit or self.no)
            width = max(1, pair_limit // nu) if pair_limit else nmo
            for b in blocks(rows):
                n = b.shape[2]
                # 先做 Oᵀ B_L，再投影到全部空间轨道，沿辅助指标累加实数投影的平方。
                bo = o.T @ b.reshape(nao, -1)
                bo = bo.reshape(self.no, nao, n).swapaxes(1, 2)
                for u in range(0, self.no, nu):
                    for p in range(0, nmo, width):
                        q = bo[u:u+nu] @ c[:, p:p+width]
                        arr.square(q, out=q)
                        out[u:u+nu, p:p+width] += q.sum(axis=1)
                        del q
                del bo
            return out[:, ia[:self.nc]].T, out[:, ib[self.no:]]

        if use_gpu:
            # 给 Davidson 和池外分配留余量。末块 reshape 可能复制一份 AO 方阵，
            # 主存积分还需两个预取缓冲区和跨流分配的余量。
            free = min(gpu_available_memory(), cp.cuda.runtime.memGetInfo()[0])
            budget = free // 4
            fixed = 2 * 1024**2 + 8 * (10 * nao * self.no + 4 * nao)
            row_bytes = 8 * (2 * nao**2 + 6 * nao * self.no)
            if not isinstance(buf, cp.ndarray):
                budget = budget * 3 // 4
                row_bytes += 16 * len(pairs)
            rows = min(aux_limit or 256, len(buf), (budget - fixed) // row_bytes)
            if rows >= 32:
                rows = rows // 32 * 32
            while rows > 0:
                try:
                    return project(rows)
                except (MemoryError, RuntimeError) as err:
                    if not _gpu_oom(err):
                        raise
                    rows //= 2
            logger.warning("Insufficient GPU workspace for DF J diagonal, using CPU projection")
        co, ov = project(0)
        return xp.asarray(co), xp.asarray(ov)

    def _response_j_diagonals_from_df(
        self, mo_pair_batch_size=None, aux_batch_size=None, _single_device=False
    ):
        df_backend = getattr(self, "delta_a_diag_df_backend", "auto")
        use_gpu = df_backend == "gpu" or (df_backend == "auto" and backend.is_gpu)
        arr = require_cupy() if use_gpu else np

        with_df = getattr(self.mf, "with_df", None)
        # 新版分子 DF 使用原 AO 顺序的稀疏地址表，不能按旧版转置的下三角块读取。
        if (backend.is_gpu and _gpu_ri_jk(self.mf) and not self.type_u
                and self.no and self.mo_coeff.dtype == np.double):
            if getattr(with_df, "_cderi", None) is None:
                with_df.build()
            if (getattr(with_df, "_cderi_idx", None) is not None
                    and not hasattr(getattr(with_df, "intopt", None), "sort_orbitals")
                    and len(with_df._cderi) == 1 and with_df._cderi[0].dtype == np.double):
                return self._gpu_df_j_diagonals(mo_pair_batch_size, aux_batch_size, use_gpu)

        data = self._df_cderi_data(aux_batch_size=aux_batch_size)
        cderi = getattr(with_df, "_cderi", None)
        if (
            use_gpu
            and not _single_device
            and not _is_pbc_mf(self.mf)
            and _is_gpu4pyscf_df(with_df)
            and isinstance(cderi, (tuple, list))
        ):
            num_devices = min(len(cderi), arr.cuda.runtime.getDeviceCount())
            if num_devices > 1:
                def calculate(device_id):
                    with arr.cuda.Device(device_id):
                        part = self._response_j_diagonals_from_df(
                            mo_pair_batch_size=mo_pair_batch_size,
                            aux_batch_size=aux_batch_size,
                            _single_device=True,
                        )
                        return _asnumpy(part[0]), _asnumpy(part[1])

                with ThreadPoolExecutor(max_workers=num_devices) as executor:
                    partials = list(executor.map(calculate, range(num_devices)))
                co_j = np.add.reduce([part[0] for part in partials])
                ov_j = np.add.reduce([part[1] for part in partials])
                return xp.asarray(co_j), xp.asarray(ov_j)

        mo_coeff = arr.asarray(data.mo_coeff)
        nc, no, nv = self.nc, self.no, self.nv
        orbca = mo_coeff[0][:, _asnumpy(self.occidx_a[:nc], dtype=np.int64)]
        orboa_open = mo_coeff[0][:, _asnumpy(self.occidx_a[nc:nc + no], dtype=np.int64)]
        orbbo = mo_coeff[1][:, _asnumpy(self.viridx_b[:no], dtype=np.int64)]
        orbvv = mo_coeff[1][:, _asnumpy(self.viridx_b[no:], dtype=np.int64)]

        # 仅分子 CPU 的标准压缩下三角能直接解包。周期、稀疏、复数和多设备保留原布局。
        if (not use_gpu and not _is_gpu_mf(self.mf) and not _is_gpu4pyscf_df(with_df)
                and mo_coeff.dtype == np.double and getattr(data, "packed_tril", False)):
            result = self._packed_j_diagonals(
                data, orbca, orboa_open, orbbo, orbvv, mo_pair_batch_size, aux_batch_size,
            )
            if result is not None:
                return result

        total = nc * no + no * nv
        if mo_pair_batch_size is None:
            mo_pair_batch_size = self._response_j_batch_size(total)
        pair_p = arr.asarray(data.pair_p)
        pair_q = arr.asarray(data.pair_q)
        offdiag = pair_p != pair_q
        dtype = arr.result_type(mo_coeff.dtype, np.float64)

        def pair_coeff(orbo, orbv, row, col, ket=False):
            row = arr.asarray(row)
            col = arr.asarray(col)
            if ket:
                coeff = orbo[pair_p[:, None], row] * orbv[pair_q[:, None], col].conj()
            else:
                coeff = orbo[pair_p[:, None], row].conj() * orbv[pair_q[:, None], col]
            if data.symmetric_pairs:
                if ket:
                    coeff[offdiag] += orbo[pair_q[offdiag, None], row] * orbv[pair_p[offdiag, None], col].conj()
                else:
                    coeff[offdiag] += orbo[pair_q[offdiag, None], row].conj() * orbv[pair_p[offdiag, None], col]
            return coeff

        def diagonal_block(orbo, orbv):
            nrow, ncol = orbo.shape[1], orbv.shape[1]
            out = arr.zeros(nrow * ncol, dtype=dtype)
            for cblk, sign in data.iter_blocks():
                if isinstance(cblk, (tuple, list)):
                    if len(cblk) == 2 and cblk[1] is not None:
                        cblk = cblk[1].T
                    elif len(cblk) == 1:
                        cblk = cblk[0]
                    else:
                        raise ValueError("DF loop did not return a CDERI block")
                cblk = arr.asarray(cblk if use_gpu else _asnumpy(cblk))
                for p0 in range(0, out.size, mo_pair_batch_size):
                    p1 = min(p0 + mo_pair_batch_size, out.size)
                    idx = np.arange(p0, p1)
                    row = idx // ncol
                    col = idx % ncol
                    bra = pair_coeff(orbo, orbv, row, col, ket=False)
                    ket = pair_coeff(orbo, orbv, row, col, ket=True)
                    lbra = cblk @ bra
                    lket = cblk @ ket
                    out[p0:p1] += sign * arr.einsum("Lb,Lb->b", lbra, lket)
            return _asnumpy(out).reshape(nrow, ncol)

        co_j = diagonal_block(orbca, orbbo)
        ov_j = diagonal_block(orboa_open, orbvv)
        return xp.asarray(co_j), xp.asarray(ov_j)

    def _response_j_diagonals_from_pbc_df(self, mo_pair_batch_size=None, aux_batch_size=None):
        return self._response_j_diagonals_from_df(
            mo_pair_batch_size=mo_pair_batch_size,
            aux_batch_size=aux_batch_size,
        )

    def _response_j_diagonals(self, batch_size=None):
        method = getattr(self, "delta_a_diag_method", "response")
        if method in ("df", "pbc_df", "auto"):
            try:
                return self._response_j_diagonals_from_df(
                    mo_pair_batch_size=batch_size,
                    aux_batch_size=getattr(self, "delta_a_diag_df_aux_batch_size", 256),
                )
            except (NotImplementedError, ValueError, AttributeError) as err:
                # 只有 auto 允许换算法。显式指定 DF 时应让调用者看到积分缺失或布局错误。
                if method in ("df", "pbc_df"):
                    raise
                # 预先格式化异常，确保 loguru 和标准 logging 都能显示回退原因。
                logger.warning(f"Falling back to response-J diagonal path: {err}")

        mo_coeff = _asarray(self.mo_coeff)
        nc, no, nv = self.nc, self.no, self.nv
        if (getattr(self.mf, "with_df", None) is None and not _is_pbc_mf(self.mf)
                and no and not self.type_u and mo_coeff.dtype == np.double):
            # 虚轨道投影会放大 K 的筛选误差。单独构造积分缓存，避免改变 SCF 和响应的筛选阈值。
            if backend.is_gpu:
                from gpu4pyscf import scf as gpu_scf
                mf = gpu_scf.ROHF(self.mf.mol)
            else:
                mf = scf.ROHF(self.mf.mol)
                mf.max_memory = self.mf.max_memory
            mf.direct_scf_tol = min(self.mf.direct_scf_tol, 1e-16)
            c, ia, ib = mo_coeff[0], self.occidx_a, self.viridx_b

            def project(i, j):
                # 实数受限轨道满足 (pu|pu) = pᵀ K[u uᵀ] p。每个开壳层 u 只求一次全程 K，CO 和 OV 共用。
                u = c[:, ia[nc+i:nc+j]].T
                k = _get_k(mf, u[:, :, None] * u[:, None, :], hermi=1)
                return xp.sum(c * (k @ c), axis=1)

            work = 8 * c.shape[0]**2 * c.itemsize
            diag = _response_batches(project, no, work, batch_size)
            return diag[:, ia[:nc]].T, diag[:, ib[no:]]

        orbca = mo_coeff[0][:, self.occidx_a[:nc]]
        orboa_open = mo_coeff[0][:, self.occidx_a[nc:nc + no]]
        orbbo = mo_coeff[1][:, self.viridx_b[:no]]
        orbvv = mo_coeff[1][:, self.viridx_b[no:]]

        total_co = nc * no
        total_ov = no * nv
        total = total_co + total_ov
        if batch_size is None:
            batch_size = self._response_j_batch_size(total)

        if total and mo_coeff.dtype == np.double and _gpu_ri_jk(self.mf):
            from gpu4pyscf.lib.cupy_helper import tag_array

            def diagonal(left, right):
                # GPU4PySCF 1.9.4 的 DF get_jk 在判断是否求 K 之前就分解密度。
                # 每个轨道对的 D = l rᵀ 秩为 1，直接传入两列轨道即可跳过 SVD。
                ncol = right.shape[1]
                out = xp.empty(left.shape[1] * ncol, dtype=mo_coeff.dtype)
                for p0, p1 in lib.prange(0, out.size, batch_size):
                    idx = xp.arange(p0, p1)
                    lcol = left.T[idx // ncol, :, None]
                    rcol = right.T[idx % ncol, :, None]
                    dm = tag_array(lcol @ rcol.swapaxes(1, 2), factor_l=lcol, factor_r=rcol)
                    vj = self.mf.get_j(dm=dm, hermi=0)
                    out[p0:p1] = xp.sum(lcol * (vj @ rcol), axis=(1, 2))
                return out.reshape(left.shape[1], ncol)

            return diagonal(orbca, orbbo), diagonal(orboa_open, orbvv)

        co_j = xp.zeros(total_co, dtype=mo_coeff.dtype)
        ov_j = xp.zeros(total_ov, dtype=mo_coeff.dtype)

        def build_dm(indices, nrow, ncol, orbv, orbo):
            nb = indices.size
            trial = xp.zeros((nb, nrow * ncol), dtype=mo_coeff.dtype)
            trial[xp.arange(nb), indices] = 1
            trial = trial.reshape(nb, nrow, ncol)
            return contract("xov,qv,po->xpq", trial, orbv.conj(), orbo)

        for p0 in range(0, total, batch_size):
            p1 = min(p0 + batch_size, total)
            dms = []
            parts = []

            co0, co1 = p0, min(p1, total_co)
            if co0 < co1:
                idx = xp.arange(co0, co1)
                dms.append(build_dm(idx, nc, no, orbbo, orbca))
                parts.append(("co", idx, int(idx.size)))

            ov0, ov1 = max(p0, total_co), p1
            if ov0 < ov1:
                idx = xp.arange(ov0 - total_co, ov1 - total_co)
                dms.append(build_dm(idx, no, nv, orbvv, orboa_open))
                parts.append(("ov", idx, int(idx.size)))

            vj = _get_j(self.mf, xp.concatenate(dms, axis=0), hermi=0)
            q0 = 0
            for name, idx, nb in parts:
                vj_part = vj[q0:q0 + nb]
                q0 += nb
                if name == "co":
                    block = contract("xpq,pi,qu->xiu", vj_part, orbca.conj(), orbbo).reshape(nb, total_co)
                    co_j[idx] = block[xp.arange(nb), idx]
                else:
                    block = contract("xpq,pu,qa->xua", vj_part, orboa_open.conj(), orbvv).reshape(nb, total_ov)
                    ov_j[idx] = block[xp.arange(nb), idx]

        return co_j.reshape(nc, no), ov_j.reshape(no, nv)

    def _build_preconditioner_hdiag(self, fockA, fockB, fglobal=1.0,
                                    fockA_hf=None, fockB_hf=None):
        nc, no = self.nc, self.no
        si = no / 2.0
        diag_a = fockA.diagonal()
        diag_b = fockB.diagonal()
        hdiag = diag_b[self.nocc_b:, None].T - diag_a[:self.nocc_a, None]

        use_delta_a = (
            self.SA > 0
            # and not getattr(self, "debug_sa0_hdiag", False)
            and not self.type_u
            and fockA_hf is not None
            and fockB_hf is not None
        )
        # if self.SA > 0 and getattr(self, "debug_sa0_hdiag", False):
        #     logger.warning("Debug: using the SA=0 Davidson hdiag for SA=%s", self.SA)
        if use_delta_a:
            fockS = (fockB_hf - fockA_hf) * 0.5
            diag_s = fockS.diagonal()
            hdiag[:nc, no:] += fglobal * (
                diag_s[nc + no:] + diag_s[:nc, None]
            ) / si
            co_j, ov_j = self._response_j_diagonals(batch_size=self.delta_a_diag_j_batch_size)
            hdiag[:nc, :no] += fglobal * (
                2.0 * diag_s[:nc, None] - co_j
            ) / (2 * si - 1)
            hdiag[nc:, no:] += fglobal * (
                2.0 * diag_s[nc + no:] - ov_j
            ) / (2 * si - 1)

        return xp.hstack([
            hdiag[:nc, no:].reshape(-1),
            hdiag[:nc, :no].reshape(-1),
            hdiag[nc:, no:].reshape(-1),
            hdiag[nc:, :no].reshape(-1),
        ])

    def _split_block_vectors(self, data, expand_oo=True):
        data = xp.asarray(data)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        nc, no, nv = self.nc, self.no, self.nv
        dim1 = nc * nv
        dim2 = dim1 + nc * no
        dim3 = dim2 + no * nv

        cv = data[:, :dim1].reshape(data.shape[0], nc, nv)
        co = data[:, dim1:dim2].reshape(data.shape[0], nc, no)
        ov = data[:, dim2:dim3].reshape(data.shape[0], no, nv)
        oo = data[:, dim3:]
        if self.re and expand_oo:
            oo = contract("xy,ny->nx", self.vects, oo)
        oo = oo.reshape(data.shape[0], no, no)
        return cv, co, ov, oo

    def _join_block_vectors(self, cv, co, ov, oo, compress_oo=None):
        if compress_oo is None:
            compress_oo = self.re
        oo = oo.reshape(oo.shape[0], -1)
        if compress_oo:
            oo = contract("xy,nx->ny", self.vects, oo)
        return xp.hstack([
            cv.reshape(cv.shape[0], -1),
            co.reshape(co.shape[0], -1),
            ov.reshape(ov.shape[0], -1),
            oo,
        ])

    def _load_hdiag_file(self, filename, expected_size):
        if filename is None or not os.path.exists(filename):
            return None
        hdiag = np.asarray(np.load(filename))
        if hdiag.ndim != 1 or hdiag.size != int(expected_size):
            raise ValueError(
                f"Saved hdiag shape {hdiag.shape} does not match expected Davidson size {expected_size}"
            )
        logger.info("Loaded Davidson hdiag from {}", filename)
        return xp.asarray(hdiag)

    def _save_hdiag_file(self, filename, hdiag):
        if filename is None:
            return
        with open(filename, "wb") as handle:
            np.save(handle, _asnumpy(hdiag))
        logger.info("Saved Davidson hdiag to {}", filename)

    def gen_response_sf_delta_A(self, hermi=0, max_memory=None):
        del max_memory

        def response(dm):
            return _get_jk(self.mf, dm, hermi=hermi, batch=True)

        def vind(dm1):
            return _ao_response_batches(response, dm1) if dm1.ndim == 3 else response(dm1)

        return vind

    def _apply_delta_a_jk_response_blocks(self, dm_blocks):
        # ΔA 来自全程 HF，不能沿用基础响应中按泛函缩放或程分离的交换势。
        nvec = len(dm_blocks[0])
        limit = self.delta_a_jk_batch_size

        def apply(get_v, blocks):
            # 先决定密度数再打包，避免在显存不足时提前拼接全部来源块。
            def evaluate(start, stop):
                first, last = start // nvec, (stop - 1) // nvec
                if first == last:
                    dm = blocks[first][start % nvec:stop - first * nvec]
                else:
                    dm = xp.concatenate([blocks[k][max(0, start - k*nvec):stop - k*nvec]
                                         for k in range(first, last + 1)])
                return get_v(self.mf, dm, hermi=0)

            work = 8 * blocks[0].shape[-1]**2 * blocks[0].itemsize
            v = _response_batches(evaluate, len(blocks) * nvec, work, limit)
            return xp.split(v, len(blocks))

        # 来源顺序固定为 CV、CO、OV、OO。表 3 的 J 只用 CO 和 OV，
        # SA=1 无交换耦合，SA=2 也无需 OO 的交换势。保留空位让各级 SA 共用解包顺序。
        jco, jov = apply(_get_j, dm_blocks[1:3])
        kcv = kco = kov = koo = None
        if self.SA == 2:
            kcv, kco, kov = apply(_get_k, dm_blocks[:3])
        elif self.SA == 3:
            kcv, kco, kov, koo = apply(_get_k, dm_blocks)
        return ((None, kcv), (jco, kco), (jov, kov), (None, koo))

    def _get_hf_fock_mo(self):
        # ΔA 和联合导数使用同一参考态的全程交换，随本次求解的结果一起失效。
        if self._hf_fock_mo is None:
            self._hf_fock_mo = _get_hf_mo_fock(self.mf, self.mo_coeff, self.mo_occ)
        return self._hf_fock_mo

    def _projected_response(self, data, foo, fglobal, delta, project_oo):
        xp = backend.xp
        c, o, v = self.nc, self.no, self.nv
        occ, vir = self.ctx.orbo_a, self.ctx.orbv_b
        eri, q = data
        weights = _exchange_weights(self.hyb, self.SA if delta else 0, o, foo, fglobal)
        exchange = ri.exchange(eri, weights, c, o, use_native=self.accelerate is True)
        xc = response_grid.transverse(self, occ, vir)
        (fa, fb), _, _ = b88_excitation_fock(self, self._get_fock_mo())
        view = copy(self)
        hf = (None, None)
        if delta:
            hf = self._get_hf_fock_mo()
            qco, qov = (block.reshape(len(block), -1) for block in q)
            view._response_j_diagonals = lambda batch_size: (
                (qco*qco).sum(0).reshape(c, o), (qov*qov).sum(0).reshape(o, v))
            correct = _delta_a_response(self, hf, qco, qov, foo, fglobal)
        hdiag = view._build_preconditioner_hdiag(fa, fb, fglobal, *hf)
        if (self.re if project_oo is None else project_oo):
            self.vects = xp.asarray(self.get_vect())
            hdiag = self._compress_removed_hdiag(hdiag)

        def vind(rows):
            project = self.re if project_oo is None else project_oo
            if self.accelerate == "python":
                # Promote before expanding OO so packing the projected block cannot round it.
                rows = xp.asarray(rows)
                rows = rows.astype(np.result_type(rows.dtype, np.float64), copy=False)
            cv, co, ov, oo = self._split_block_vectors(rows, project)
            x = xp.empty((len(cv), c+o, o+v), dtype=cv.dtype)
            x[:, :c, o:], x[:, :c, :o], x[:, c:, o:], x[:, c:, :o] = cv, co, ov, oo
            y = exchange(x)
            if xc is not None:
                y += xc(x)
            y += x @ fb[c:, c:] - fa[:c+o, :c+o] @ x
            if delta:
                correct(y, cv, co, ov, oo)
            return self._join_block_vectors(y[:, :c, o:], y[:, :c, :o],
                                            y[:, c:, o:], y[:, c:, :o], compress_oo=project)

        return vind, hdiag

    @ri.operator
    def gen_tda_operation_sf(self, foo=1.0, fglobal=1.0, hdiag_file=None,
                             use_delta_a=None, project_oo=None):
        """构造 spin-flip-down TDA 的 Davidson 算子和预条件器对角元。

        Davidson 向量按 CV、CO、OV、OO 四个激发块排列。对于受限开壳层
        参考态，OO 块会投影到去除冗余态后的子空间。`vind` 先计算基础
        ALDA0/MCOL/COL 响应，再按 `SA` 加入 Table 3 的 Delta-A 修正。

        Parameters
        ----------
        foo : float
            缩放 SA=3 时与 OO 块耦合的 Delta-A 项。
        fglobal : float
            缩放全部 Delta-A 修正；不会缩放基础 TDA 响应。
        hdiag_file : str or None
            Davidson 预条件器对角元的可选缓存文件；存在时读取，否则计算并保存。
            旧版本生成的周期 DF 对角元须用新文件名重新计算。
        use_delta_a : bool or None
            Include the Delta-A correction. None follows ``self.SA`` on a
            restricted reference. False keeps the base A-minus response.
        project_oo : bool or None
            Project the OO block with ``get_vect()``. None follows ``self.re``
            at each matvec. False keeps the full CV|CO|OV|OO vector.

        Returns
        -------
        vind : callable
            对一条或一批 Davidson 试探向量执行 A @ x。
        hdiag : ndarray
            与 Davidson 向量采用相同块顺序的 A 矩阵近似对角元。
        """
        _validate_sa(self.SA)
        nc, no, nv = self.nc, self.no, self.nv
        if use_delta_a is None:
            use_delta_a = self.SA > 0 and _asnumpy(self.mf.mo_coeff).ndim != 3
        else:
            use_delta_a = bool(use_delta_a)
        if (self.accelerate and not self.type_u and nc and no and nv
                and (not use_delta_a or (no > 1 and self.SA)) and hdiag_file is None
                and not self.fock_grad_shift and self.delta_a_jk_batch_size is None
                and not (project_oo and not self.re)):
            data = ri.spin_flip(self, self.ctx.orbo_a, self.ctx.orbv_b, no if use_delta_a else 0)
            if data is not None:
                return self._projected_response(data, foo, fglobal, use_delta_a, project_oo)
        return self._reference_response(foo, fglobal, hdiag_file, use_delta_a, project_oo)

    def _reference_response(self, foo, fglobal, hdiag_file=None, use_delta_a=False, project_oo=None):
        """The static adjoint also evaluates this expression on symbolic tensors."""
        nc, no, nv = self.nc, self.no, self.nv
        si = no / 2.0
        # None tracks self.re when the matvec runs. An explicit flag is fixed
        # so an A-minus product does not inherit a later SA=3 / remove=True solve.
        project_oo_fixed = None if project_oo is None else bool(project_oo)
        project_now = bool(self.re) if project_oo_fixed is None else project_oo_fixed
        if use_delta_a and abs(2 * si - 1) < 1e-12:
            raise ValueError(
                "Table-3 Delta A contains 2*S_i-1 denominators and is singular for S_i=1/2. "
                "Use SA=0 for doublet references."
            )

        mo_coeff = _asarray(self.mo_coeff)
        orboa = mo_coeff[0][:, self.occidx_a]
        orbvb = mo_coeff[1][:, self.viridx_b]
        (fockA, fockB), _, _ = b88_excitation_fock(self, self._get_fock_mo())

        # 基础自旋翻转响应：method=0/1/2 分别对应 ALDA0/MCOL/COL。
        if self.method == 1:
            vresp = gen_response_sf_mc(
                self.mf, hermi=0, collinear_samples=self.collinear_samples,
                ctx=self.ctx,
                parallel=isinstance(self.mf, roks.ROKS) and not _is_pbc_mf(self.mf),
                mcol_grad_shift=getattr(self, "mcol_grad_shift", 0.0),
            )
        else:
            vresp = gen_response_sf(
                self.mf, hermi=0, ctx=self.ctx, with_xc=self.method == 0,
            )

        # Delta-A 只用于受限开壳层参考态；UHF/UKS 路径使用基础响应。
        # use_delta_a 已在上方按 self.SA 或调用参数确定，这里不能再覆盖。
        if use_delta_a:
            fockA_hf, fockB_hf = self._get_hf_fock_mo()
            fockS_hf = (fockB_hf - fockA_hf) * 0.5
            factor1 = xp.sqrt((2 * si + 1) / (2 * si)) - 1
            factor2 = xp.sqrt((2 * si + 1) / (2 * si - 1))
            factor3 = xp.sqrt((2 * si) / (2 * si - 1)) - 1
            factor4 = 1 / xp.sqrt(2 * si * (2 * si - 1))
            iden_O = xp.eye(no)
            fs_cc = fockS_hf[:nc, :nc]
            fs_vv = fockS_hf[nc + no:, nc + no:]
            fs_cv = fockS_hf[:nc, nc + no:]

        # 受限参考态的 OO 块含一个冗余态，Davidson 空间中将其投影掉。
        if project_now:
            self.vects = xp.asarray(self.get_vect())
        expected_hdiag_size = (nc + no) * (no + nv) - (1 if project_now else 0)
        hdiag = self._load_hdiag_file(hdiag_file, expected_hdiag_size)
        if hdiag is None:
            hdiag = self._build_preconditioner_hdiag(
                fockA, fockB, fglobal=fglobal,
                fockA_hf=fockA_hf if use_delta_a else None,
                fockB_hf=fockB_hf if use_delta_a else None,
            )
            if project_now:
                hdiag = self._compress_removed_hdiag(hdiag)
            self._save_hdiag_file(hdiag_file, hdiag)

        # 将轨道与 Fock 矩阵切分为 C（闭壳层）、O（开壳层）和 V（虚轨道）块。
        orbca = orboa[:, :nc]                    # C for alpha
        orboa_open = orboa[:, nc:nc + no]        # O for alpha
        orbbo = orbvb[:, :no]                    # O for beta
        orbvv = orbvb[:, no:]                    # v for beta
        fa_cc = fockA[:nc, :nc]
        fa_co = fockA[:nc, nc:nc + no]
        fa_oc = fockA[nc:nc + no, :nc]
        fa_oo = fockA[nc:nc + no, nc:nc + no]
        fb_oo = fockB[nc:nc + no, nc:nc + no]
        fb_ov = fockB[nc:nc + no, nc + no:]
        fb_vo = fockB[nc + no:, nc:nc + no]
        fb_vv = fockB[nc + no:, nc + no:]

        df_delta = None
        if (use_delta_a and self.SA == 3 and self.delta_a_jk_batch_size is None
                and self.omega == 0 and nc and mo_coeff.dtype == np.double
                and not _is_pbc_mf(self.mf)):
            if isinstance(self.mf, roks.ROKS) and not _is_gpu_mf(self.mf):
                df_delta = _df_delta_a_response(self.mf, orbca, orboa_open)
            elif nv and _gpu_ri_jk(self.mf):
                def df_delta(right, densities):
                    # 每块的试探向量共用 L，R 带批次轴。tag_array 在 D 的视图上附加因子，
                    # RI-K 直接用 L、R 收缩。D = L Rᵀ 非对称，只有 CO、OV 还需要 J。
                    left = (orbca, orbca, orboa_open, orboa_open)

                    def jk(dm):
                        return self.mf.get_jk(dm=dm, hermi=0)

                    def k(dm):
                        return self.mf.get_jk(dm=dm, hermi=0, with_j=False)

                    return tuple(_ao_response_batches(jk if i in (1, 2) else k,
                                                      tag_array(dm, factor_l=lhs, factor_r=rhs))
                                 for i, (dm, lhs, rhs) in enumerate(zip(densities, left, right)))

        ri_k = (_gpu_ri_jk(self.mf) and mo_coeff.dtype == np.double and self.omega == 0
                and (df_delta is not None or not use_delta_a))
        if ri_k:
            from gpu4pyscf.lib.cupy_helper import tag_array

        def project_response_blocks(v1ao):
            return (
                contract("xpq,pi,qa->xia", v1ao, orbca.conj(), orbvv),
                contract("xpq,pi,qu->xiu", v1ao, orbca.conj(), orbbo),
                contract("xpq,pu,qa->xua", v1ao, orboa_open.conj(), orbvv),
                contract("xpq,pu,qv->xuv", v1ao, orboa_open.conj(), orbbo),
            )

        def vind(zs0):
            zs0 = xp.asarray(zs0)
            project = bool(self.re) if project_oo_fixed is None else project_oo_fixed
            cv, co, ov, oo = self._split_block_vectors(zs0, project)

            # 试探向量从 MO 激发空间变换到 AO transition density。
            use_df_delta = df_delta is not None and zs0.dtype == np.double
            use_factors = ri_k and zs0.dtype == np.double
            if not (use_df_delta or use_factors):
                # 基础响应只需要密度之和，生成器可逐块释放。ΔA 还要按来源分别求 J/K，
                # 因此仅在启用修正时保留各块，避免第二次从 MO 变换到 AO。
                pairs = ((cv, orbca, orbvv), (co, orbca, orbbo),
                         (ov, orboa_open, orbvv), (oo, orboa_open, orbbo))
                densities = (contract("xia,qa,pi->xpq", z, right_mo.conj(), left_mo)
                             for z, left_mo, right_mo in pairs)
                if use_delta_a:
                    densities = tuple(densities)
            else:
                right = (orbvv @ cv.swapaxes(1, 2), orbbo @ co.swapaxes(1, 2),
                         orbvv @ ov.swapaxes(1, 2), orbbo @ oo.swapaxes(1, 2))
                if use_df_delta:
                    densities = (orbca @ right[0].swapaxes(1, 2), orbca @ right[1].swapaxes(1, 2),
                                 orboa_open @ right[2].swapaxes(1, 2), orboa_open @ right[3].swapaxes(1, 2))
            if use_factors:
                # CV 与 CO 共用 C，OV 与 OO 共用 O。无 ΔA 时只构造一次总 AO 密度。
                rhs = xp.concatenate((right[0] + right[1], right[2] + right[3]), axis=2)
                dmov = tag_array(orboa @ rhs.swapaxes(1, 2), factor_l=orboa, factor_r=rhs)
            else:
                dmov = reduce(add, densities)
            # 应用 Hartree-Fock/XC 响应势，并投影回四个 MO 激发块。
            v1ao = _ao_response_batches(vresp, dmov)
            vs_cv, vs_co, vs_ov, vs_oo = project_response_blocks(v1ao)
            # ΔA 打包前释放已投影的整批 AO 密度与势，降低同时驻留的内存。
            del dmov, v1ao
            # 加入左右作用的 Fock 项，完成基础 TDA 的 A @ x。
            vs_cv += (
                contract("xiu,ua->xia", co, fb_ov)
                + contract("xib,ba->xia", cv, fb_vv)
                - contract("ij,xja->xia", fa_cc, cv)
                - contract("iu,xua->xia", fa_co, ov)
            )
            vs_co += (
                contract("xiv,vu->xiu", co, fb_oo)
                + contract("xia,au->xiu", cv, fb_vo)
                - contract("ij,xju->xiu", fa_cc, co)
                - contract("iv,xvu->xiu", fa_co, oo)
            )
            vs_ov += (
                contract("xuv,va->xua", oo, fb_ov)
                + contract("xub,ba->xua", ov, fb_vv)
                - contract("ui,xia->xua", fa_oc, cv)
                - contract("uv,xva->xua", fa_oo, ov)
            )
            vs_oo += (
                contract("xuw,wv->xuv", oo, fb_oo)
                + contract("xua,av->xuv", ov, fb_vo)
                - contract("ui,xiv->xuv", fa_oc, co)
                - contract("uw,xwv->xuv", fa_oo, oo)
            )

            # 根据 SA 逐级加入 Table 3 的 Delta-A 块。
            if use_delta_a:
                dcv = xp.zeros_like(cv)
                dco = xp.zeros_like(co)
                dov = xp.zeros_like(ov)
                doo = xp.zeros_like(oo)

                # 低秩 DF 的工作区随向量数增长，积分被替换后原因子也会失效。
                # 两种情况都用已生成的密度走通用 J/K，避免重新变换或沿用旧积分。
                jk = df_delta(right, densities) if use_df_delta else None
                if jk is None:
                    jk = self._apply_delta_a_jk_response_blocks(densities)
                (_, kcv), (jco, kco), (jov, kov), (_, koo) = jk

                # SA=1 只读 J 的两个同块投影。高阶项按需取交叉块，复用相同的左投影。
                c_left, o_left = orbca.conj().T, orboa_open.conj().T
                co_co_j = c_left @ jco @ orbbo
                ov_ov_j = o_left @ jov @ orbvv

                dcv += (
                    contract("ab,xib->xia", fs_vv, cv)
                    + contract("ji,xja->xia", fs_cc, cv)
                ) / si
                dco += -co_co_j / (2 * si - 1) + (
                    2.0 * contract("ji,xju->xiu", fs_cc, co)
                ) / (2 * si - 1)
                dov += -ov_ov_j / (2 * si - 1) + (
                    2.0 * contract("ab,xub->xua", fs_vv, ov)
                ) / (2 * si - 1)

                if self.SA > 1:
                    # 名称按输出块、密度来源块排列。跃迁密度可非对称，反向耦合
                    # 不能直接转置得到，先保留 K 的左投影供不同右轨道复用。
                    co_ov_j = c_left @ jov @ orbbo
                    ov_co_j = o_left @ jco @ orbvv
                    o_cv, o_co, c_ov = o_left @ kcv, o_left @ kco, c_left @ kov
                    co_cv_k = c_left @ kcv @ orbbo
                    ov_cv_k = o_cv @ orbvv
                    cv_co_k = c_left @ kco @ orbvv
                    ov_co_k = o_co @ orbvv
                    cv_ov_k = c_ov @ orbvv
                    co_ov_k = c_ov @ orbbo
                    dcv += factor1 * (
                        -cv_co_k
                        + contract("av,xiv->xia", fockB_hf[nc + no:, nc:nc + no], co)
                    )
                    dco += factor1 * (
                        -co_cv_k
                        + contract("av,xja->xjv", fockB_hf[nc + no:, nc:nc + no], cv)
                    )
                    dcv += factor1 * (
                        -cv_ov_k
                        - contract("vi,xva->xia", fockA_hf[nc:nc + no, :nc], ov)
                    )
                    dov += factor1 * (
                        -ov_cv_k
                        - contract("vi,xib->xvb", fockA_hf[nc:nc + no, :nc], cv)
                    )
                    dco += (co_ov_j - co_ov_k) / (2 * si - 1)
                    dov += (ov_co_j - ov_co_k) / (2 * si - 1)

                if self.SA > 2:
                    # SA=3 才有 OO 双向耦合。由 OO 出发的项共用 K[OO]，
                    # 投影到 OO 的项则复用上面 K[CV]、K[CO] 的左投影。
                    c_oo = c_left @ koo
                    cv_oo_k = c_oo @ orbvv
                    co_oo_k = c_oo @ orbbo
                    ov_oo_k = o_left @ koo @ orbvv
                    oo_cv_k = o_cv @ orbbo
                    oo_co_k = o_co @ orbbo
                    oo_ov_k = o_left @ kov @ orbbo
                    dcv += foo * (
                        -(factor2 - 1) * cv_oo_k
                        + (factor2 / si) * contract("ia,xvv->xia", fs_cv, oo)
                    )
                    doo += foo * (
                        -(factor2 - 1) * oo_cv_k
                        + (factor2 / si) * contract("vw,ia,xia->xvw", iden_O, fs_cv, cv)
                    )
                    dco += foo * (
                        factor3 * (
                            -co_oo_k
                            - contract("iw,xwu->xiu", fockA_hf[:nc, nc:nc + no], oo)
                        )
                        + factor4 * contract("vw,iu,xvw->xiu", iden_O, fockB_hf[:nc, nc:nc + no], oo)
                    )
                    doo += foo * (
                        factor3 * (
                            -oo_co_k
                            - contract("iw,xiv->xwv", fockA_hf[:nc, nc:nc + no], co)
                        )
                        + factor4 * contract("vw,iu,xiu->xvw", iden_O, fockB_hf[:nc, nc:nc + no], co)
                    )
                    dov += foo * (
                        factor3 * (
                            -ov_oo_k
                            + contract("av,xuv->xua", fockB_hf[nc + no:, nc:nc + no], oo)
                        )
                        - factor4 * contract("vw,au,xvw->xua", iden_O, fockA_hf[nc + no:, nc:nc + no], oo)
                    )
                    doo += foo * (
                        factor3 * (
                            -oo_ov_k
                            + contract("av,xwa->xwv", fockB_hf[nc + no:, nc:nc + no], ov)
                        )
                        - factor4 * contract("vw,au,xua->xwv", iden_O, fockA_hf[nc + no:, nc:nc + no], ov)
                    )
                vs_cv += fglobal * dcv
                vs_co += fglobal * dco
                vs_ov += fglobal * dov
                vs_oo += fglobal * doo

            return self._join_block_vectors(
                vs_cv, vs_co, vs_ov, vs_oo, compress_oo=project,
            )

        return self._batched_vind(vind), hdiag

    def init_guess(self, nstates, hdiag=None):
        if hdiag is None:
            _, hdiag = self.gen_tda_operation_sf()
        return _build_initial_guess_from_gaps(hdiag, nstates)

    def davidson_process(self, nstates, foo=1.0, fglobal=1.0, init_space=None, hdiag_file=None):
        vind, hdiag = self.gen_tda_operation_sf(
            foo=foo, fglobal=fglobal, hdiag_file=hdiag_file
        )
        nroots = min(nstates, int(hdiag.size))
        x0 = _prepare_davidson_init_space(self.init_guess(nroots, hdiag=hdiag), init_space)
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
            logger.info(f'XSF_TDA_down {self.davidson_method} converged: {converged}\n')
        return self.e, self.v

    def _split_analysis_vectors(self, value):
        value = np.asarray(value)
        nc, no, nv = self.nc, self.no, self.nv
        dim1 = nc * nv
        dim2 = dim1 + nc * no
        dim3 = dim2 + no * nv
        x_cv = value[:dim1].reshape(nc, nv)
        x_co = value[dim1:dim2].reshape(nc, no)
        x_ov = value[dim2:dim3].reshape(no, nv)
        if self.re:
            if not hasattr(self, "vects"):
                self.vects = xp.asarray(self.get_vect())
            vects = np.asarray(_asnumpy(self.vects))
            x_oo = (vects @ value[dim3:].reshape(-1, 1)).reshape(no, no)
        else:
            x_oo = value[dim3:].reshape(no, no)
        return x_cv, x_co, x_ov, x_oo

    def _deltaS2_U_overlaps(self):
        r"""Build the cross-spin MO overlaps used by the UHF/UKS formula.

        S_ab[ij] = <phi_i^alpha|phi_j^beta>
                 = (C_occ^alpha)^dagger S_AO C_occ^beta
        S_ba[ai] = <phi_a^beta|phi_i^alpha>
                 = (C_vir^beta)^dagger S_AO C_occ^alpha
        """
        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)
        mo_coeff = _asnumpy(ctx.mo_coeff)
        occidx_a = _asnumpy(ctx.occidx_a)
        occidx_b = _asnumpy(ctx.occidx_b)
        viridx_b = _asnumpy(ctx.viridx_b)

        mooa = mo_coeff[0][:, occidx_a]
        moob = mo_coeff[1][:, occidx_b]
        movb = mo_coeff[1][:, viridx_b]
        ovlp = _asnumpy(_get_ovlp(mf))

        sab_oo = contract("pi,pq,qj->ij", mooa.conj(), ovlp, moob)
        sba_oo = sab_oo.conj().T
        sba_vo = contract("pa,pq,qi->ai", movb.conj(), ovlp, mooa)
        return sba_oo, sba_vo

    def _deltaS2_U_from_overlaps(self, nstate, sba_oo, sba_vo):
        x_cv, x_co, x_ov, x_oo = self._split_analysis_vectors(_asnumpy(self.v[:, nstate]))
        # X_ai is the full beta-virtual x alpha-occupied spin-flip amplitude:
        # X_ia = [[X_CO, X_CV], [X_OO, X_OV]].
        x_ba = np.concatenate([np.hstack([x_co, x_cv]), np.hstack([x_oo, x_ov])], axis=0).T
        # Q = sum_ai X_ai^* S_ba[ai].
        sba_vo_overlap = contract("ai,ai->", x_ba.conj(), sba_vo)
        # T1 = sum_aijk X_ai^* X_aj S_ab[jk] S_ba[ki]
        # T2 = sum_abik X_ai^* X_bi S_ab[kb] S_ba[ak]
        # The public deltaS2() adds 1 - (N_alpha - N_beta) to T1 - T2 + |Q|^2.
        ds2 = (
            contract("ai,aj,jk,ki", x_ba.conj(), x_ba, sba_oo.T.conj(), sba_oo)
            - contract("ai,bi,kb,ak", x_ba.conj(), x_ba, sba_vo.T.conj(), sba_vo)
            + abs(sba_vo_overlap) ** 2
        )
        return np.real_if_close(ds2)

    def deltaS2_U(self, nstate):
        return self._deltaS2_U_from_overlaps(nstate, *self._deltaS2_U_overlaps())

    def deltaS2(self):
        """
        # refer to 10.1063/1.3573374, Eq A12 & A13
        """
        ds2 = []
        if self.type_u:
            sba_oo, sba_vo = self._deltaS2_U_overlaps()
            for nstate in range(self.nstates):
                # Delta<S^2> = 1 - (N_alpha-N_beta) + T1 - T2 + |Q|^2,
                # with self.no = N_alpha - N_beta.
                ds2.append(self._deltaS2_U_from_overlaps(nstate, sba_oo, sba_vo) - self.no + 1.0)  # U
            return np.asarray(np.real_if_close(ds2), dtype=float)

        for nstate in range(self.nstates):
            value = _asnumpy(self.v[:, nstate])
            x_cv, _, _, x_oo = self._split_analysis_vectors(value)
            if self.SA == 0 and not self.type_u:
                # Delta<S^2> = 1 - 2*S_i + ||X_CV||^2 - ||X_OO||^2
                #              + (Tr X_OO)^2 for the real RO amplitudes used here.
                dp_ab = np.sum(x_cv * x_cv) - np.sum(x_oo * x_oo) + np.sum(np.diag(x_oo)) ** 2
                ds2.append(-2.0 * self.ground_s + 1.0 + dp_ab)  # RO
            else:
                ds2.append(np.nan)
        return np.asarray(np.real_if_close(ds2), dtype=float)

    def _dipole_mo_integrals(self):
        mf = _as_cpu_mf(self.mf)
        ctx = _as_cpu_ctx(mf, self.ctx)
        dip_ao = _molecular_dipole_integrals(mf)
        mo_coeff = _asnumpy(ctx.mo_coeff)
        if self.type_u:
            ints_aa = contract("xpq,pi,qj->xij", dip_ao, mo_coeff[0].conj(), mo_coeff[0])
            ints_bb = contract("xpq,pi,qj->xij", dip_ao, mo_coeff[1].conj(), mo_coeff[1])
            return np.asarray(ints_aa), np.asarray(ints_bb), ctx

        mo_order = np.concatenate([_asnumpy(ctx.occidx_a), _asnumpy(ctx.viridx_a)])
        mo = mo_coeff[0][:, mo_order]
        ints_mo = contract("xpq,pi,qj->xij", dip_ao, mo.conj(), mo)
        return np.asarray(ints_mo), ctx

    def _checked_state_index(self, state):
        nstates = min(self.nstates, _asnumpy(self.v).shape[1])
        state = int(state)
        if state < 0:
            state += nstates
        if state < 0 or state >= nstates:
            raise IndexError(f"state index {state} out of range for {nstates} states")
        return state

    def _state_analysis_blocks(self, state):
        state = self._checked_state_index(state)
        return self._split_analysis_vectors(_asnumpy(self.v[:, state]))

    def _spinflip_amplitude_matrix_u(self, state):
        cv, co, ov, oo = self._state_analysis_blocks(state)
        dtype = np.result_type(cv, co, ov, oo)
        amps = np.zeros((self.nc + self.no, self.no + self.nv), dtype=dtype)
        amps[:self.nc, self.no:] = cv
        amps[:self.nc, :self.no] = co
        amps[self.nc:, self.no:] = ov
        amps[self.nc:, :self.no] = oo
        return amps

    def _transition_density_matrix_u(self, state_f, state_i):
        # Already compared and verified against the NTO_XTDDFT.pdf  by Longfei Chang 26.09.09
        ctx = self.ctx
        occidx_a = _asnumpy(getattr(ctx, "occidx_a", np.arange(self.nc + self.no))).astype(int)
        viridx_b = _asnumpy(getattr(ctx, "viridx_b", np.arange(self.no + self.nv))).astype(int)
        mo_coeff = getattr(ctx, "mo_coeff", None)
        if mo_coeff is not None:
            mo_coeff = _asnumpy(mo_coeff)
            nmo_a = int(mo_coeff[0].shape[1])
            nmo_b = int(mo_coeff[1].shape[1])
        else:
            nmo_a = int(occidx_a.max() + 1) if occidx_a.size else self.nc + self.no
            nmo_b = int(viridx_b.max() + 1) if viridx_b.size else self.no + self.nv

        amp_f = self._spinflip_amplitude_matrix_u(state_f)
        amp_i = self._spinflip_amplitude_matrix_u(state_i)
        gamma = np.zeros((nmo_a + nmo_b, nmo_a + nmo_b), dtype=np.result_type(amp_f, amp_i))
        gamma[np.ix_(occidx_a, occidx_a)] -= contract("ia,ja->ji", amp_f.conj(), amp_i)
        beta = nmo_a
        gamma[np.ix_(beta + viridx_b, beta + viridx_b)] += contract("ia,ib->ab", amp_f.conj(), amp_i)
        return gamma

    def _transition_density_matrix_r(self, state_f, state_i):
        cv_f, co_f, ov_f, oo_f = self._state_analysis_blocks(state_f)
        cv_i, co_i, ov_i, oo_i = self._state_analysis_blocks(state_i)
        nmo = self.nc + self.no + self.nv
        gamma = np.zeros(
            (nmo, nmo),
            dtype=np.result_type(cv_f, co_f, ov_f, oo_f, cv_i, co_i, ov_i, oo_i),
        )
        c = slice(0, self.nc)
        o = slice(self.nc, self.nc + self.no)
        v = slice(self.nc + self.no, nmo)
        si = self.ground_s
        if self.SA == 0:
            factor1, factor2, factor3 = 1.0, 1.0, 0.0
        else:
            factor1 = math.sqrt((2 * si + 1) / (2 * si))
            factor2 = math.sqrt((2 * si) / (2 * si - 1))
            factor3 = 1.0 / math.sqrt(2 * si * (2 * si - 1))

        cv_f = cv_f.conj()
        co_f = co_f.conj()
        ov_f = ov_f.conj()
        oo_f = oo_f.conj()
        tr_oo_f = np.trace(oo_f)
        tr_oo_i = np.trace(oo_i)

        # Amplitudes are hole-first; gamma[m,n] = <F|E_mn|I>.
        gamma[v, v] += contract("ia,ib->ab", cv_f, cv_i)
        gamma[c, c] -= contract("ia,ja->ji", cv_f, cv_i)
        gamma[v, o] += factor1 * contract("ia,iv->av", cv_f, co_i)
        gamma[o, v] += factor1 * contract("iu,ib->ub", co_f, cv_i)
        gamma[o, c] -= factor1 * contract("ia,va->vi", cv_f, ov_i)
        gamma[c, o] -= factor1 * contract("ua,ja->ju", ov_f, cv_i)
        gamma[o, o] += contract("iu,iv->uv", co_f, co_i)
        gamma[c, c] -= contract("iu,ju->ji", co_f, co_i)
        # CO bra / OO ket removes a closed-shell electron: E_oi.
        gamma[o, c] -= factor2 * contract("iu,vu->vi", co_f, oo_i)
        gamma[o, c] += factor3 * co_f.T * tr_oo_i
        gamma[c, o] -= factor2 * contract("ut,jt->ju", oo_f, co_i)
        gamma[c, o] += factor3 * tr_oo_f * co_i
        gamma[v, v] += contract("ua,ub->ab", ov_f, ov_i)
        gamma[o, o] -= contract("ua,va->vu", ov_f, ov_i)
        gamma[v, o] += factor2 * contract("ua,uw->aw", ov_f, oo_i)
        gamma[v, o] -= factor3 * ov_f.T * tr_oo_i
        gamma[o, v] += factor2 * contract("ut,ub->tb", oo_f, ov_i)
        gamma[o, v] -= factor3 * tr_oo_f * ov_i
        gamma[o, o] += contract("ut,uv->tv", oo_f, oo_i)
        gamma[o, o] -= contract("ut,wt->wu", oo_f, oo_i)
        return gamma

    def _physical_excited_state_index(self, state):
        state = int(state)
        if state < 1:
            raise ValueError(
                "XSF-TDA transition densities require excited-state labels starting at 1"
            )
        return self._checked_state_index(state - 1)

    def transition_density_matrix(self, state_f=2, state_i=1):
        """Normal-ordered spin-free density for physical excited states.

        Labels 1, 2, ... denote XSF-TDA excited states. State 0 is the
        reference ground state and is outside this spin-free transition-density
        representation. Restricted references return C|O|V MO order;
        unrestricted references return alpha|beta spin-MO order.

        The reference occupation density is omitted. For distinct orthogonal
        states this is the full transition density; for identical labels it
        is the density change, not the full state 1-RDM. To recover that 1-RDM
        for a normalized state, add diag(2 I_C, I_O, 0 I_V) for restricted
        references, or the alpha/beta reference occupations for unrestricted
        references in the returned spin-MO order.
        """
        state_f = self._physical_excited_state_index(state_f)
        state_i = self._physical_excited_state_index(state_i)
        if self.type_u:
            return self._transition_density_matrix_u(state_f, state_i)
        return self._transition_density_matrix_r(state_f, state_i)

    def nto(self, state_f=2, state_i=1, nroots=None):
        """Natural transition orbitals using physical excited-state labels.

        Returns singular values, hole NTOs, and particle NTOs.  The columns of
        the NTO matrices are ordered by descending singular value.
        """
        gamma = self.transition_density_matrix(state_f, state_i)
        particles, singular_values, holes_h = np.linalg.svd(gamma, full_matrices=False)
        holes = holes_h.conj().T
        if nroots is not None:
            nroots = min(int(nroots), singular_values.size)
            singular_values = singular_values[:nroots]
            holes = holes[:, :nroots]
            particles = particles[:, :nroots]
        return singular_values, holes, particles

    def block_nto(self, state=0, nroots=None):
        """SVD channels of each restricted XSF-TDA spin-adapted block.

        The returned vectors are embedded in the restricted C|O|V MO order so
        they can be written as cube orbitals.  They are block-resolved
        contracted spin-adapted configurations, not ordinary reference-to-state
        NTOs. Hole-first amplitudes are transposed to particle-by-hole matrices
        before SVD, including the OO block.
        """
        if self.type_u:
            raise NotImplementedError("block_nto is implemented for restricted XSF-TDA blocks only")

        cv, co, ov, oo = self._state_analysis_blocks(state)
        nmo = self.nc + self.no + self.nv
        slices = {
            "C": slice(0, self.nc),
            "O": slice(self.nc, self.nc + self.no),
            "V": slice(self.nc + self.no, nmo),
        }
        specs = {
            "CV": (cv.T, "C", "V"),
            "CO": (co.T, "C", "O"),
            "OV": (ov.T, "O", "V"),
            "OO": (oo.T, "O", "O"),
        }

        result = {}
        for name, (matrix, source, target) in specs.items():
            matrix = np.asarray(matrix)
            particles_local, singular_values, holes_h = np.linalg.svd(matrix, full_matrices=False)
            holes_local = holes_h.conj().T
            block_weight = float(np.real_if_close(np.sum(np.abs(singular_values) ** 2)))
            if nroots is not None:
                keep = min(int(nroots), singular_values.size)
                singular_values = singular_values[:keep]
                particles_local = particles_local[:, :keep]
                holes_local = holes_local[:, :keep]

            holes = np.zeros((nmo, singular_values.size), dtype=holes_local.dtype)
            particles = np.zeros((nmo, singular_values.size), dtype=particles_local.dtype)
            holes[slices[source], :] = holes_local
            particles[slices[target], :] = particles_local
            block = {
                "source": source,
                "target": target,
                "singular_values": singular_values,
                "weights": np.abs(singular_values) ** 2,
                "block_weight": block_weight,
                "holes": holes,
                "particles": particles,
            }
            if name == "OO":
                block["trace_overlap"] = np.sum(holes_local.conj() * particles_local, axis=0)
            result[name] = block
        return result

    def _transition_dipole_matrix_u(self):
        # Already compared and verified against the NTO_XTDDFT.pdf  by Longfei Chang 26.09.09
        ints_aa, ints_bb, ctx = self._dipole_mo_integrals()
        occ_a = _asnumpy(ctx.occidx_a)
        vir_b = _asnumpy(ctx.viridx_b)
        r_oo_a = ints_aa[:, occ_a][:, :, occ_a]
        r_vv_b = ints_bb[:, vir_b][:, :, vir_b]

        nstates = min(self.nstates, _asnumpy(self.v).shape[1])
        amps = []
        for istate in range(nstates):
            cv, co, ov, oo = self._split_analysis_vectors(_asnumpy(self.v[:, istate]))
            c = np.zeros((self.nc + self.no, self.no + self.nv))
            c[:self.nc, self.no:] = cv
            c[:self.nc, :self.no] = co
            c[self.nc:, self.no:] = ov
            c[self.nc:, :self.no] = oo
            amps.append(c)

        tdm = np.zeros((nstates, nstates, 3))
        for i, c0 in enumerate(amps):
            for j, c1 in enumerate(amps):
                tdm[i, j] = (
                    contract("ia,xab,ib->x", c0, r_vv_b, c1)
                    - contract("ia,xij,ja->x", c0, r_oo_a, c1)
                )
        return tdm

    def _transition_dipole_matrix_r(self):
        # Already compared and verified against the NTO_XTDDFT.pdf & xtda+soc derivation.pdf  by Longfei Chang 26.09.09
        ints_mo, _ctx = self._dipole_mo_integrals()
        nc, no, nv = self.nc, self.no, self.nv
        c = slice(0, nc)
        o = slice(nc, nc + no)
        v = slice(nc + no, nc + no + nv)
        si = self.ground_s
        if self.SA == 0:
            factor1, factor2, factor3 = 1.0, 1.0, 0.0
        else:
            factor1 = math.sqrt((2 * si + 1) / (2 * si))
            factor2 = math.sqrt((2 * si) / (2 * si - 1))
            factor3 = 1.0 / math.sqrt(2 * si * (2 * si - 1))

        nstates = min(self.nstates, _asnumpy(self.v).shape[1])
        amps = [
            self._split_analysis_vectors(_asnumpy(self.v[:, istate]))
            for istate in range(nstates)
        ]
        tdm = np.zeros((nstates, nstates, 3))
        for i, (cv0, co0, ov0, oo0) in enumerate(amps):
            for j, (cv1, co1, ov1, oo1) in enumerate(amps):
                rij = np.zeros(3)
                rij += contract("ia,xab,ib->x", cv0, ints_mo[:, v, v], cv1)
                rij -= contract("ia,xij,ja->x", cv0, ints_mo[:, c, c], cv1)
                rij += factor1 * contract("ia,xav,iv->x", cv0, ints_mo[:, v, o], co1)
                rij += factor1 * contract("iu,xbu,ib->x", co0, ints_mo[:, v, o], cv1)
                rij -= factor1 * contract("ia,xiv,va->x", cv0, ints_mo[:, c, o], ov1)
                rij -= factor1 * contract("ua,xju,ja->x", ov0, ints_mo[:, c, o], cv1)
                rij += contract("iu,xuv,iv->x", co0, ints_mo[:, o, o], co1)
                rij -= contract("iu,xij,ju->x", co0, ints_mo[:, c, c], co1)
                rij -= factor2 * contract("iu,xiv,vu->x", co0, ints_mo[:, c, o], oo1)
                rij += factor3 * contract("iu,xiu,vv->x", co0, ints_mo[:, c, o], oo1)
                rij -= factor2 * contract("ut,xju,jt->x", oo0, ints_mo[:, c, o], co1)
                rij += factor3 * contract("uu,xjv,jv->x", oo0, ints_mo[:, c, o], co1)
                rij += contract("ua,xab,ub->x", ov0, ints_mo[:, v, v], ov1)
                rij -= contract("ua,xuv,va->x", ov0, ints_mo[:, o, o], ov1)
                rij += factor2 * contract("ua,xaw,uw->x", ov0, ints_mo[:, v, o], oo1)
                rij -= factor3 * contract("ua,xua,vv->x", ov0, ints_mo[:, o, v], oo1)
                rij += factor2 * contract("ut,xbt,ub->x", oo0, ints_mo[:, v, o], ov1)
                rij -= factor3 * contract("uu,xvb,vb->x", oo0, ints_mo[:, o, v], ov1)
                rij += contract("ut,xtv,uv->x", oo0, ints_mo[:, o, o], oo1)
                rij -= contract("ut,xwu,wt->x", oo0, ints_mo[:, o, o], oo1)
                tdm[i, j] = rij
        return tdm

    def transition_dipole_matrix(self):
        """Excited-state to excited-state transition dipole matrix in a.u."""
        if (self.accelerate and not self.type_u and self.ctx.cell is None
                and self.v.dtype == np.float64 and (not self.re or hasattr(self, "vects"))):
            return transition_dipole.down(self)
        return self._transition_dipole_matrix_u() if self.type_u else self._transition_dipole_matrix_r()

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

    def analyse(
        self,
        threshold=0.05,
        analyze_symmetry=False,
        point_group=None,
        symmetry_tol=1.0e-3,
        energy_tol=1.0e-5,
        projection_backend="auto",
        symmetry_kwargs=None,
    ):
        energies = _asnumpy(self.e) * ha2eV
        self.dS2 = self.deltaS2()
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
            x_cv, x_co, x_ov, x_oo = self._split_analysis_vectors(_asnumpy(self.v[:, nstate]))
            irrep_text = ""
            if symmetry_labels is not None and nstate < len(symmetry_labels):
                irrep_text = f" irrep={symmetry_labels[nstate]}"
            if np.isfinite(self.dS2[nstate]):
                print(
                    f"Excited state {nstate + 1} {energies[nstate]:10.5f} eV "
                    f"D<S^2>={self.dS2[nstate]:8.4f}{irrep_text}"
                )
            else:
                print(
                    f"Excited state {nstate + 1} {energies[nstate]:10.5f} eV "
                    f"D<S^2>=     n/a{irrep_text}"
                )

            for label, arr, occ_offset, vir_offset in (
                ("CV(1)", x_cv, 1, self.nc + self.no + 1),
                ("CO(1)", x_co, 1, self.nc + 1),
                ("OV(1)", x_ov, self.nc + 1, self.nc + self.no + 1),
                ("OO(1)", x_oo, self.nc + 1, self.nc + 1),
            ):
                for occ, vir in zip(*np.where(abs(arr) > threshold)):
                    amp = arr[occ, vir]
                    print(
                        f"{100 * amp**2:5.2f}% {label} "
                        f"{occ + occ_offset}a -> {vir + vir_offset}b {amp:10.5f}"
                    )
            print(
                f'CV(1):{100*((x_cv**2).sum()):6.3f}%, '
                f'CO(1):{100*((x_co**2).sum()):6.3f}%, '
                f'OV(1):{100*((x_ov**2).sum()):6.3f}%, '
                f'OO(1):{100*((x_oo**2).sum()):6.3f}%'
            )
            print("========================================")
        return self.dS2

    def _check_omega0_reference(self):
        """omega0 is the ROHF/ROKS intra-multiplet expectation, Eq. (12)."""
        if _asnumpy(self.mf.mo_coeff).ndim == 3:
            raise NotImplementedError(
                "omega0 is the restricted open-shell intra-multiplet expectation "
                "and is not implemented for UKS/UHF references."
            )
        no = int(self.no)
        if no < 1:
            raise ValueError(
                "omega0 needs at least one open-shell orbital "
                "(n_open = N_alpha - N_beta >= 1)."
            )
        nc, nv = int(self.nc), int(self.nv)
        occ_a = np.asarray(_asnumpy(self.occidx_a), dtype=int)
        vir_b = np.asarray(_asnumpy(self.viridx_b), dtype=int)
        if (
            not np.array_equal(occ_a, np.arange(nc + no))
            or not np.array_equal(vir_b, np.arange(nc, nc + no + nv))
        ):
            raise NotImplementedError(
                "omega0 assumes high-spin RO orbitals ordered closed, open, virtual."
            )

    def _intra_multiplet_vector(self):
        """Eq. (12) amplitude in the full unprojected CV|CO|OV|OO space.

        x(mα → nβ) = δ_mn / sqrt(2S), with 2S = n_open. CV, CO, OV, and
        off-diagonal OO entries are zero. This is the normalized sum of the
        open-shell spin flips, the same OO direction removed by ``get_vect()``.
        """
        self._check_omega0_reference()
        nc, no, nv = int(self.nc), int(self.no), int(self.nv)
        dim3 = nc * nv + nc * no + no * nv
        vector = np.zeros(dim3 + no * no)
        vector[dim3 + np.arange(no) * (no + 1)] = 1.0 / np.sqrt(no)
        return vector

    def _full_sf_dimension(self):
        return (int(self.nc) + int(self.no)) * (int(self.no) + int(self.nv))

    def _apply_a_minus(self, vector):
        """Apply A-minus once in the full space, without Delta A or OO projection."""
        vector = np.asarray(_asnumpy(vector), dtype=float).reshape(-1)
        full = self._full_sf_dimension()
        if vector.size != full:
            raise ValueError(
                f"A-minus expects a full-space vector of length {full}, got {vector.size}."
            )
        vind, _hdiag = self.gen_tda_operation_sf(use_delta_a=False, project_oo=False)
        product = np.asarray(_asnumpy(vind(vector)), dtype=float).reshape(-1)
        if product.size != full:
            raise RuntimeError(
                f"A-minus matvec returned length {product.size}, expected {full}."
            )
        return product

    def _evaluate_omega0(self):
        """Store omega0 = x^T [A-minus] x in Hartree.

        A-minus is the spin-flip-down matrix with no Delta A, on the full
        CV|CO|OV|OO space. A dense base matrix already built for this object
        (``sf_tda_A``) may be used; otherwise this is one response matvec.
        """
        amplitude = self._intra_multiplet_vector()
        matrix = getattr(self, "sf_tda_A", None)
        if (
            not self.davidson
            and matrix is not None
            and np.shape(matrix) == (amplitude.size, amplitude.size)
        ):
            ax = np.real(np.asarray(matrix) @ amplitude)
        else:
            ax = self._apply_a_minus(amplitude)
        self.omega0 = float(np.real(np.vdot(amplitude, ax)))
        self.omega0_ev = float(self.omega0 * ha2eV)
        print(f"omega0 = {self.omega0:.10f} Ha ({self.omega0_ev:.6f} eV)")
        logger.info(
            f"XSF_TDA_down omega0 = {self.omega0:.10f} Ha ({self.omega0_ev:.6f} eV)"
        )
        return self.omega0

    @ri.solver
    def kernel(self, nstates=1, remove=None, frozen=None, foo=1.0, d_lda=0.3,
               fglobal=None, fit=True, save=False, save_file=None, init_space=None,
               hdiag_file=None, omega0=False):
        """Solve for the lowest ``nstates`` spin-flip-down excited states.

        Parameters
        ----------
        nstates : int, default=1
            Number of excited roots to compute.
        remove : bool, optional
            Whether to project out the redundant :math:`S_-|\\Phi_0\\rangle`
            component in the OO block. Defaults to ``True`` for restricted
            references with ``SA > 0`` and ``False`` otherwise.
        frozen : int, optional
            Number of leading core orbitals to freeze in dense diagonalization
            when ``remove=False`` (ignored whenever ``remove=True``; unsupported
            when ``davidson=True``; passing ``0`` or a non-``int`` defaults to ``1``).
        foo : float, default=1.0
            Scaling factor for the OO block of :math:`\\Delta A`.
        d_lda : float, default=0.3
            LDA scaling parameter used when ``fglobal`` is inferred automatically.
        fglobal : float, optional
            Global scaling factor for :math:`\\Delta A`. Inferred automatically when ``None``.
        fit : bool, default=True
            Use fitted empirical scaling for ``fglobal`` when ``fglobal is None``.
        save : bool, default=False
            Whether to save results to a compressed ``.npz`` archive.
        save_file : str or pathlib.Path, optional
            Destination path when ``save=True``.
        init_space : array_like, optional
            Optional initial trial vectors for the iterative solver.
        hdiag_file : str or pathlib.Path, optional
            Optional path to cache/load the diagonal preconditioner.
        omega0 : bool, default=False
            Whether to compute and store ``omega0`` (in Hartree) and
            ``omega0_ev`` (in eV) for the intra-multiplet transition.

        Returns
        -------
        energies_ev : numpy.ndarray
            Vertical excitation energies in eV of shape ``(nroots,)`` where
            ``nroots = min(nstates, effective_dim)``.
        vectors : ndarray
            Normalized excitation eigenvectors of shape ``(effective_dim, nroots)``.
        """
        if omega0:
            self._check_omega0_reference()
        project = (not self.type_u and self.SA > 0) if remove is None else bool(remove)
        dimension = self.nocc_a * self.nvir_b - int(project)
        with self._solving(nstates, dimension) as nroots:
            self.foo = foo
            self.re = project
            if fglobal is None:
                fglobal = self._default_fglobal(d_lda=d_lda, fit=fit)
            self.fglobal = fglobal
            if self.davidson:
                if frozen is not None:
                    raise NotImplementedError("frozen orbital truncation is only implemented for dense XSF_TDA_down.")
                self.davidson_process(
                    nroots, foo=foo, fglobal=fglobal,
                    init_space=init_space, hdiag_file=hdiag_file,
                )
            else:
                self._prepare_dense_A(foo=foo, fglobal=fglobal, frozen=frozen)
                if not self.A.shape[0]:
                    raise ValueError("No excitation space remains after freezing orbitals")
                self._diagonalize_dense(self.A, min(nroots, self.A.shape[0]))
            if omega0:
                self._evaluate_omega0()

        if save:
            self.save_results(save_file)
        return _asnumpy(self.e * ha2eV), self.v
