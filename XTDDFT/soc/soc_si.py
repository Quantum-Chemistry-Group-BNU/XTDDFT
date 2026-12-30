"""High-level spin-orbit coupling state interaction (SOC-SI) driver.

Runs the selected spin blocks (``XSF_TDA_down`` for ``|S->``, ``XTDA`` for
``|So>``, and ``SF_TDA_up`` for ``|S+>``), builds the sf-X2C + SOMF spin-orbit
Hamiltonian ``Vso``, and diagonalizes the coupled state-interaction matrix with
:class:`~XTDDFT.XTDDFT.soc.si_driver.SI_driver`.
"""

from numbers import Integral

import numpy as np

from ..base import _is_pbc_mf, _normalize_acceleration, _normalize_davidson_method, _reject_k_method
from ..sf_tda_up import SF_TDA_up
from ...utils.backend import _asnumpy, require_cupy, resolve_backend
from ...utils.unit import BDF_c
from ..xtda import XTDA
from ..xsf_tda_down import XSF_TDA_down
from .si_driver import SI_driver
from .x2c_somf import get_soDKH1_somf, _one_center_blocks

try:
    from loguru import logger
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)


class SOCSI:
    """Spin-orbit coupling state interaction (SOC-SI) driver.

    Combines spin-adapted open-shell TDA roots across the :math:`|S-1\\rangle`,
    :math:`|S\\rangle`, and :math:`|S+1\\rangle` manifolds with an sf-X2C/BP
    spin-orbit mean-field (SOMF) operator to compute spin-orbit coupled states
    and transition oscillator strengths.

    Parameters
    ----------
    mf : pyscf.scf.hf.SCF
        Converged molecular open-shell ROHF/ROKS reference (:math:`S \\ge 1/2`),
        typically with ``scf.sfx2c`` enabled. PBC and UKS references are not
        supported.
    nstates : tuple of int, default=(20, 20, 20)
        Number of excited roots ``(n_sm, n_so, n_sp)`` requested in the
        ``|S->``, ``|So>``, and ``|S+>`` blocks. Setting an entry to ``0``
        skips that block. When ``S == 0.5``, ``n_sm`` is ignored.
    xsf_method : {0, 1, 2}, default=0
        XC kernel method forwarded to :class:`XSF_TDA_down`.
    sf_method : {0, 1, 2}, default=0
        XC kernel method forwarded to :class:`SF_TDA_up`.
    davidson : bool, default=True
        Use iterative diagonalization for the spin-free TDA blocks.
    davidson_backend : {'cpu', 'gpu'}, default='cpu'
        Backend for the iterative TDA eigensolver.
    davidson_method : {'davidson', 'krylov'}, default='davidson'
        Iterative eigensolver implementation.
    ngs : {0, 1}, default=1
        Include (``1``) or exclude (``0``) the reference ground state.
    cal_osc : bool, default=True
        Assemble and transform spin-orbit coupled transition dipoles on
        ``self.mysi.dmso`` (call ``self.mysi.summary_osc()`` to print
        oscillator strengths).
    iop : {'x2c', 'bp'}, default='x2c'
        Spin-orbit operator flavor passed to :func:`get_soDKH1_somf`.
    include_mf2e : bool, default=True
        Include two-electron spin-orbit mean-field (SOMF) terms.
    mf2e_impl : str, default='auto'
        Two-electron SOMF contraction implementation.
    nproc : int, default=1
        Number of worker processes for parallel SOMF two-electron evaluation.
    use_1c : bool, default=True
        Apply the one-center approximation to two-electron SOMF integrals.
    c : float, optional
        Speed of light in atomic units. Defaults to ``BDF_c`` (137.0359895).
    xsf_kwargs : dict, optional
        Extra keyword arguments forwarded to :class:`XSF_TDA_down`.
    xtda_kwargs : dict, optional
        Extra keyword arguments forwarded to :class:`XTDA`.
    sf_kwargs : dict, optional
        Extra keyword arguments forwarded to :class:`SF_TDA_up`.
    backend : {'auto', 'cpu', 'gpu'}, default='auto'
        Hardware backend used for ``Vso`` construction and SI contractions. The final diagonalization runs on CPU.
    davidson_verbose : bool, default=True
        Print iterative solver diagnostics for the spin-free TDA blocks.
    accelerate : bool or "python", default=True
        Pass the acceleration setting to each TDA block. "python" keeps
        Python optimizations and skips XTDDFT's native kernels.
    """

    def __init__(self, mf, nstates=(20, 20, 20), xsf_method=0, sf_method=0,
                 davidson=True, davidson_backend="cpu", davidson_method="davidson",
                 ngs=1, cal_osc=True,
                 iop="x2c", include_mf2e=True, mf2e_impl="auto", nproc=1,
                 use_1c=True, c=None, xsf_kwargs=None, xtda_kwargs=None,
                 sf_kwargs=None, backend="auto", *, davidson_verbose=True, accelerate=True):
        self.accelerate = _normalize_acceleration(accelerate)
        _reject_k_method(mf)
        if _is_pbc_mf(mf):
            raise NotImplementedError("SOC-SI 目前只支持分子体系")
        if mf.mo_coeff.ndim != 2:
            raise NotImplementedError("SOC-SI 需要 ROKS/RHF 参考态（mo_coeff 为二维）")
        self.mf = mf
        self.mol = mf.mol
        self.S = self.mol.spin / 2.0
        if self.S < 0.5:
            raise NotImplementedError("SOC-SI 需要开壳层参考态（S >= 1/2）")
        self.nstates = tuple(nstates)
        self.xsf_method = xsf_method
        self.sf_method = sf_method
        self.davidson = davidson
        self.davidson_backend = davidson_backend
        self.davidson_method = _normalize_davidson_method(davidson_method)
        self.davidson_verbose = davidson_verbose
        self.ngs = ngs
        self.cal_osc = bool(cal_osc)
        self.iop = iop
        self.include_mf2e = include_mf2e
        self.mf2e_impl = mf2e_impl
        self.nproc = nproc
        self.use_1c = use_1c
        self.c = c
        self.xsf_kwargs = xsf_kwargs or {}
        self.xtda_kwargs = xtda_kwargs or {}
        self.sf_kwargs = sf_kwargs or {}
        self.backend = resolve_backend(backend)
        self.xp = require_cupy() if self.backend == "gpu" else np

    def _asarray(self, array):
        # TD 和 SI 可独立选择后端。同在 GPU 时避免经由主存中转。
        return _asnumpy(array) if self.xp is np else self.xp.asarray(array)

    def _collect_states(self, n_sm, n_so, n_sp):
        """把三个方法类的本征向量组装成 SI_driver 的 state dict。"""
        states = {"|S->": [], "|So>": [], "|S+>": []}
        xp = self.xp
        for label, td, n in (("|S->", self.xsf, n_sm), ("|So>", self.xtda, n_so),
                             ("|S+>", self.sf, n_sp)):
            if not n:
                continue
            v = self._asarray(td.v[:, :n])
            if label == "|S->":
                # 一次展开所有根的 OO 块。SI 分开使用 O1O2 和 O1O1，
                # 因此先取出对角元，再将原位置清零，避免同一振幅计入两次。
                no = td.no
                dim3 = td.nc * td.nv + td.nc * no + no * td.nv
                xo = (self._asarray(td.vects) @ v[dim3:]).reshape(no, no, n)
                idx = xp.diag_indices(no)
                diag = xo[idx]
                xo[idx] = 0
                v = xp.vstack((v[:dim3], xo.reshape(no*no, n), diag))
            states[label] = [(float(e), v[:, i]) for i, e in enumerate(_asnumpy(td.e[:n]))]
        return states

    def _collect_tdm_blocks(self, n_sm, n_so, n_sp):
        """复用本地方法类的跃迁偶极矩阵，组装 SI_driver 需要的分块。"""
        if n_so:
            gs_so = self._asarray(self.xtda.transition_dipoles_ground())[:n_so]
            so = self._asarray(self.xtda.transition_dipole_matrix())[:n_so, :n_so]
        else:
            gs_so = self.xp.empty((0, 3))
            so = self.xp.empty((0, 0, 3))
        sm = None
        if n_sm:
            sm = self._asarray(self.xsf.transition_dipole_matrix())[:n_sm, :n_sm]
        if n_sp:
            sp = self._asarray(self.sf.transition_dipole_matrix())[:n_sp, :n_sp]
        else:
            sp = self.xp.empty((0, 0, 3))
        return {"gs_so": gs_so, "so": so, "sm": sm, "sp": sp}

    def soc_method(self, *, engine="manual"):
        """Return a driver for the complex spin-free SOC matrix after SOCSI.kernel()."""
        from ..properties import SOCProperty
        return SOCProperty(self, "soc", engine=engine)

    def soc_grad_method(self, *, engine="ad", grid_response=False):
        """Return a driver for the (N, 3, M, M) SOC matrix derivative."""
        from ..properties import SOCProperty
        return SOCProperty(self, "soc_gradient", engine=engine, grid_response=grid_response)

    def property_method(self, properties, *, states=None, pairs=None, engine="ad", grid_response=False):
        """Request SOC and/or TDA properties using the existing SOCSI spin sectors."""
        from ..properties import PropertyDriver
        return PropertyDriver(self, properties, states=states, pairs=pairs,
                              engine=engine, grid_response=grid_response)

    def analytic_derivatives(self, *, responses=None, program=None, grid_response=None):
        """Differentiate the complex SOC matrix after kernel(), in Ha/Bohr.

        With cal_osc=True, also return dipole derivatives in the spin-free
        basis and allow queries between isolated, zero-based SOC eigenstates.
        Set grid_response=True to include moving Becke grids and weights.
        """
        from ..ad_property.molecular import SOCGradient
        return SOCGradient(self, responses=responses, program=program, grid_response=grid_response)

    def kernel(self, printnum=40):
        """Run spin-free TDA blocks, construct ``Vso``, and solve the SOC-SI problem.

        Parameters
        ----------
        printnum : int, default=40
            Maximum number of spin-orbit coupled levels printed in the summary.

        Returns
        -------
        eso : numpy.ndarray
            Spin-orbit coupled state energies in Hartree relative to the reference.
        vso : numpy.ndarray
            Complex spin-orbit eigenvectors in the spin-free multiplet basis.
        """
        if len(self.nstates) != 3 or any(
            not isinstance(n, Integral) or n < 0 for n in self.nstates
        ):
            raise ValueError("nstates 必须包含三个非负整数 (n_sm, n_so, n_sp)")
        n_sm, n_so, n_sp = self.nstates
        if self.S == 0.5:
            n_sm = 0

        output_options = {"davidson_verbose": self.davidson_verbose, "accelerate": self.accelerate}
        self.xsf = self.xtda = self.sf = None
        if n_sm:
            self.xsf = XSF_TDA_down(
                self.mf, self.xsf_method, davidson=self.davidson,
                davidson_backend=self.davidson_backend,
                davidson_method=self.davidson_method, **{**output_options, **self.xsf_kwargs},
            )
            self.xsf.kernel(nstates=n_sm, remove=1)
            n_sm = self.xsf.v.shape[1]

        if n_so:
            self.xtda = XTDA(
                self.mf, davidson=self.davidson,
                davidson_backend=self.davidson_backend,
                davidson_method=self.davidson_method, **{**output_options, **self.xtda_kwargs},
            )
            self.xtda.kernel(nstates=n_so)
            n_so = self.xtda.v.shape[1]

        if n_sp:
            self.sf = SF_TDA_up(
                self.mf, self.sf_method, davidson=self.davidson,
                davidson_backend=self.davidson_backend,
                davidson_method=self.davidson_method, **{**output_options, **self.sf_kwargs},
            )
            self.sf.kernel(nstates=n_sp)
            n_sp = self.sf.v.shape[1]

        return self._assemble(n_sm, n_so, n_sp, printnum)

    def _assemble(self, n_sm, n_so, n_sp, printnum):
        """Build the SI operator from existing TDA roots, with no additional TDA solve."""
        self.states = self._collect_states(n_sm, n_so, n_sp)
        if not self.ngs and not any(self.states.values()):
            raise ValueError("SOC-SI 空间为空，请保留基态或至少一个激发态")

        c = self.c if self.c is not None else BDF_c
        self.Vso = get_soDKH1_somf(
            self.mf, self.mol, c, iop=self.iop,
            include_mf2e=self.include_mf2e, mf2e_impl=self.mf2e_impl,
            nproc=self.nproc, use_1c=self.use_1c, backend=self.backend,
            block_fn=_one_center_blocks if self.accelerate else None,
        )
        mf_states = next(
            (td.mf for td in (self.xtda, self.xsf, self.sf) if td is not None),
            self.mf,
        )
        mo = self._asarray(mf_states.mo_coeff)
        # 态间跃迁密度沿用 TD 的轨道顺序。用同一组 MO 系数分两次做 Cᵀ Vso C，
        # 让三个 SOC 分量共用矩阵乘法，截取部分轨道后也无需假设 C 是方阵。
        self.Vso_mo = mo.T @ (self.Vso @ mo)

        tdm_blocks = None
        if self.cal_osc:
            tdm_blocks = self._collect_tdm_blocks(n_sm, n_so, n_sp)

        self.mysi = SI_driver(
            mf=self.mf, S=self.S, Vso=self.Vso_mo, ngs=self.ngs,
            states=self.states, cal_osc=self.cal_osc, tdm_blocks=tdm_blocks,
            backend=self.backend,
        )
        self.eso, self.vso = self.mysi.kernel(printnum=printnum)
        return self.eso, self.vso
