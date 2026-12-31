"""Separable Coulomb and exchange for Gamma-point periodic response."""

from contextlib import contextmanager
from functools import partial
from numbers import Real
from types import MethodType, SimpleNamespace

import numpy as np
from pyscf.pbc import tools
from scipy.linalg.lapack import dpstrf

from .df_cderi_cache import _gamma_identity
from .streaming_pbc_df_jk import (
    _apply_ewald_exxdiv_for_gamma,
    _array_module,
    _gamma_ewald_terms,
    _is_gamma_kpts,
    _normalize_dm,
    _omega_key,
    _restore_shape,
)


def _select_points(ao, ratio):
    """Pivot the AO-product Gram matrix on a density-weighted grid subset."""
    ngrid, nao = ao.shape
    count = min(int(np.ceil(nao * ratio)), nao * (nao + 1) // 2, ngrid)
    weights = np.einsum("gi,gi->g", ao, ao)
    size = min(max(512, 2 * count), np.count_nonzero(weights))
    rng = np.random.default_rng(0)
    candidates = ao[rng.choice(ngrid, size, replace=False, p=weights / weights.sum())]
    # (phi_g x phi_g) . (phi_h x phi_h) = (phi_g . phi_h)^2.
    gram = candidates @ candidates.T
    np.square(gram, out=gram)
    # Stop before the sampled product space becomes numerically singular.
    _, pivots, rank, _ = dpstrf(
        gram.T, tol=gram.diagonal().max() * 1e-12, overwrite_a=1
    )
    if not rank:
        raise ValueError("No independent AO products on cell.mesh")
    return candidates[pivots[: min(rank, count)] - 1]


def _interaction(cell, ao, x, omega, xp):
    """Fit products on the uniform mesh and project the periodic Green function."""
    mesh = tuple(cell.mesh)
    ngrid = len(ao)
    npoints = len(x)
    # Least-squares interpolants Z = (XX^T)^(-1) X A^T, where X and A
    # denote *products*. Form only their two-index Gram matrices.
    if xp is np:
        from scipy.linalg import solve_triangular
    else:
        from cupyx.scipy.linalg import solve_triangular
    chol = xp.linalg.cholesky((x @ x.T) ** 2)
    solve = partial(
        solve_triangular, chol, lower=True, overwrite_b=True, check_finite=False
    )
    zeta = xp.empty((ngrid, npoints))
    block = max(1, (64 << 20) // (8 * npoints))
    for start in range(0, ngrid, block):
        rows = slice(start, start + block)
        values = xp.asarray(ao[rows]) @ x.T
        xp.square(values, out=values)
        zeta[rows] = solve(solve(values.T), trans="T").T

    # G=0 is omitted here for both J and K. PySCF's Ewald probe correction
    # uses the analytic overlap, independent of grid and interpolation errors.
    coul = xp.asarray(tools.get_coulG(cell, mesh=cell.mesh, omega=omega)).reshape(mesh)
    v = xp.empty((npoints, npoints))
    # Limit the complex FFT workspace, including on devices with little VRAM.
    block = max(1, (64 << 20) // (16 * ngrid))
    for start in range(0, npoints, block):
        rows = slice(start, start + block)
        batch = xp.ascontiguousarray(zeta[:, rows].T)
        freq = xp.fft.fftn(batch.reshape(-1, *mesh), axes=(1, 2, 3))
        freq *= coul
        potential = xp.fft.ifftn(freq, axes=(1, 2, 3)).real.reshape(-1, ngrid)
        v[rows] = xp.ascontiguousarray(potential) @ zeta
    return (v + v.T) * (0.5 * cell.vol / ngrid)


class _RIRS:
    """Gamma DF view. Keep one table of orbital values and one V per range."""

    is_gamma_point = True
    _cderi = None

    def __init__(self, df, ratio, use_gpu):
        self._df = df
        self.xp = _array_module(use_gpu)
        self.ratio = ratio
        self.kernels = {}
        self.ewald = {}
        self.identity = _gamma_identity(df, 0.0)
        self.x = None

    def __getattr__(self, name):
        # Retain the reference's one-electron integrals, e.g. get_pp.
        return getattr(self._df, name)

    @contextmanager
    def range_coulomb(self, omega):
        yield SimpleNamespace(get_jk=partial(self.get_jk, omega=omega))

    def build(self, omega=None):
        """Precompute a requested range. Otherwise build on first use."""
        if _gamma_identity(self._df, 0.0) != self.identity:
            raise ValueError("Cell changed. Reinstall RI-RS for the new cell.")
        key = _omega_key(omega)
        if key not in self.kernels:
            cell = self.cell
            ao = cell.eval_gto("PBCGTOval", cell.get_uniform_grids())
            if self.x is None:
                self.x = self.xp.asarray(_select_points(ao, self.ratio))
            self.kernels[key] = _interaction(cell, ao, self.x, key, self.xp)
        return self.kernels[key]

    def get_jk(
        self,
        dm,
        hermi=1,
        kpts=None,
        kpts_band=None,
        with_j=True,
        with_k=True,
        omega=None,
        exxdiv=None,
    ):
        if not _is_gamma_kpts(kpts) or not _is_gamma_kpts(kpts_band):
            raise NotImplementedError("RI-RS supports only the Gamma point")
        if with_k and exxdiv not in (None, "ewald"):
            raise NotImplementedError("RI-RS supports exxdiv=None or 'ewald'")
        if not (with_j or with_k):
            return None, None
        xp = self.xp
        dms, single = _normalize_dm(dm, xp)
        if dms.shape[1:] != (self.cell.nao, self.cell.nao):
            raise ValueError("Density matrix dimensions do not match the cell")
        key = _omega_key(self.cell.omega if omega is None else omega)
        v = self.build(key)
        x = self.x
        dtype = xp.result_type(dms.dtype, x.dtype)
        j = xp.empty(dms.shape, dtype=dtype) if with_j else None
        k = xp.empty(dms.shape, dtype=dtype) if with_k else None
        # A single point-pair buffer suffices even for a Davidson batch.
        for i, d in enumerate(dms):
            xd = x @ d
            if with_j:
                rho = (xd * x).sum(axis=1)
                j[i] = x.T @ (x * (v @ rho)[:, None])
            if with_k:
                # Transition densities are not symmetric. Do not transpose D.
                pair = xd @ x.T
                pair *= v
                k[i] = x.T @ (pair @ x)
                del pair
        if with_k and exxdiv == "ewald":
            if key not in self.ewald:
                self.ewald[key] = _gamma_ewald_terms(self, key, use_gpu=xp is not np)
            k = _apply_ewald_exxdiv_for_gamma(k, dms, *self.ewald[key], xp)
        return _restore_shape(j, single), _restore_shape(k, single)


def _mf_get_jk(
    mf,
    cell=None,
    dm=None,
    hermi=1,
    kpt=None,
    kpts_band=None,
    with_j=True,
    with_k=True,
    omega=None,
    **kwargs,
):
    # PySCF may otherwise build and retain four-index ERIs for small cells.
    if cell is not None and cell is not mf.cell:
        raise ValueError("RI-RS is tied to the reference cell")
    if dm is None:
        dm = mf.make_rdm1()
    return mf.with_df.get_jk(
        dm,
        hermi,
        mf.kpt if kpt is None else kpt,
        kpts_band,
        with_j,
        with_k,
        omega,
        mf.exxdiv,
    )


def install_pbc_rirs_jk(mf, *, ratio=24):
    """Install an in-memory Gamma RI-RS backend for iterative response.

    Set ``ratio`` to the maximum number of interpolation points per AO.
    The reference determines the device and ``cell.mesh`` the FFT quadrature.
    """
    if not isinstance(ratio, Real) or isinstance(ratio, bool) or not 0 < ratio < np.inf:
        raise ValueError("ratio must be finite and positive")
    if getattr(mf, "cell", None) is None or getattr(mf, "with_df", None) is None:
        raise ValueError("A periodic reference with mf.with_df is required")
    from XTDDFT.XTDDFT.base import _get_gamma_kpt

    _get_gamma_kpt(mf)
    if mf.cell.dimension != 3:
        raise NotImplementedError("RI-RS requires a 3D single Gamma-point reference")
    df = mf.with_df
    if isinstance(df, _RIRS):
        df = df._df
    use_gpu = type(mf).__module__.startswith("gpu4pyscf")
    mf.with_df = _RIRS(df, ratio, use_gpu)
    mf.get_jk = MethodType(_mf_get_jk, mf)
    return mf.with_df
