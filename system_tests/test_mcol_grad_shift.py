"""MCOL constant gradient-shift (mcol_grad_shift) regression tests."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto
from pyscf.dft import numint2c

ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = ROOT.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from XTDDFT.XTDDFT.optimize import _geometry
from XTDDFT.XTDDFT.nac.nac import NAC
from XTDDFT.XTDDFT.nac.nac_roks_sfu import AnalyticNAC as ROKS_SFU_NAC
from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC as ROKS_XSF_NAC
from XTDDFT.XTDDFT.nac.nac_uks_sf import AnalyticNAC as UKS_SF_NAC
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.utils import hxc_part
from XTDDFT.utils.hxc_part import (
    _mcol_pure_indices, mcfun_eval_xc_adapter_sf, normalize_mcol_grad_shift,
)
from XTDDFT.utils.unit import bohr


@pytest.fixture(scope="module")
def mcfun_module():
    return pytest.importorskip("mcfun")


class _FixedGrids(dft.gen_grid.Grids):
    def reset(self, mol=None):
        coords = getattr(self, "coords", None)
        weights = getattr(self, "weights", None)
        super().reset(mol)
        self.coords, self.weights = coords, weights
        return self


def _mcol_numint(samples=4):
    ni = numint2c.NumInt2C()
    ni.collinear = "mcol"
    ni.collinear_samples = samples
    return ni


def _valid_rho(xctype, ngrids=3, seed=0):
    """A positive GGA/MGGA density in (n, m) representation."""
    rng = np.random.default_rng(seed)
    nvar = 4 if xctype == "GGA" else 5
    alpha = np.zeros((nvar, ngrids))
    beta = np.zeros((nvar, ngrids))
    alpha[0] = rng.uniform(0.4, 0.8, ngrids)
    beta[0] = rng.uniform(0.2, 0.5, ngrids)
    alpha[1:4] = rng.normal(0, 0.05, (3, ngrids))
    beta[1:4] = rng.normal(0, 0.03, (3, ngrids))
    if nvar == 5:
        alpha[4] = (alpha[1:4] ** 2).sum(axis=0) / (4 * alpha[0]) + rng.uniform(0.2, 0.5, ngrids)
        beta[4] = (beta[1:4] ** 2).sum(axis=0) / (4 * beta[0]) + rng.uniform(0.2, 0.5, ngrids)
    return np.stack((alpha + beta, alpha - beta))


def test_mcol_grad_shift_zero_matches_default_and_is_finite_on_zero_density(mcfun_module):
    ni = _mcol_numint()
    for xc, xctype, nvar in (("BLYP", "GGA", 4), ("TPSS", "MGGA", 5)):
        rho = _valid_rho(xctype, ngrids=4, seed=7)
        rho[..., 0] = 0.0  # an all-zero density grid point
        eval_default = mcfun_eval_xc_adapter_sf(ni, xc, parallel=False)
        eval_zero = mcfun_eval_xc_adapter_sf(ni, xc, parallel=False, mcol_grad_shift=0.0)
        eval_shift = mcfun_eval_xc_adapter_sf(ni, xc, parallel=False, mcol_grad_shift=1e-9)
        out_default = eval_default(xc, rho, deriv=3, xctype=xctype)
        out_zero = eval_zero(xc, rho, deriv=3, xctype=xctype)
        out_shift = eval_shift(xc, rho, deriv=3, xctype=xctype)
        for a, b in zip(out_default, out_zero):
            assert (a is None and b is None) or np.array_equal(a, b)
        for a in out_shift:
            if a is not None:
                assert np.isfinite(a).all()


@pytest.mark.parametrize("xc, xctype", [("BLYP", "GGA"), ("TPSS", "MGGA")])
def test_mcfun_eval_xc_adapter_sf_derivative_consistency_and_spin_symmetry(xc, xctype):
    pytest.importorskip("mcfun")
    ni = _mcol_numint()
    rho = _valid_rho(xctype, ngrids=2, seed=11)
    eval_xc = mcfun_eval_xc_adapter_sf(ni, xc, parallel=False, mcol_grad_shift=1e-9)
    out = eval_xc(xc, rho, deriv=3, xctype=xctype)
    fxc, kxc = out[2], out[3]
    assert fxc.shape[:2] == (rho.shape[1], rho.shape[1])
    assert kxc.shape[:2] == (rho.shape[1], rho.shape[1])
    assert kxc.shape[2:4] == (2, rho.shape[1])

    # kxc is the finite-difference derivative of fxc with respect to the
    # total (s=0) and spin (s=1) density components.
    eps = 1e-5
    for spin in (0, 1):
        for comp in (0, 1):
            for grid in (0, 1):
                rp = rho.copy()
                rm = rho.copy()
                rp[spin, comp, grid] += eps
                rm[spin, comp, grid] -= eps
                fd = (
                    eval_xc(xc, rp, deriv=3, xctype=xctype)[2]
                    - eval_xc(xc, rm, deriv=3, xctype=xctype)[2]
                ) / (2 * eps)
                np.testing.assert_allclose(
                    fd[:, :, grid], kxc[:, :, spin, comp, grid],
                    atol=2e-6, rtol=2e-5,
                )

    # Spin exchange symmetry: f(n, M) = f(n, -M).
    rho_flip = np.stack((rho[0], -rho[1]))
    out_flip = eval_xc(xc, rho_flip, deriv=3, xctype=xctype)
    np.testing.assert_allclose(out_flip[2], fxc, atol=1e-12, rtol=0)
    np.testing.assert_allclose(out_flip[3][:, :, 0], kxc[:, :, 0], atol=1e-11, rtol=0)
    np.testing.assert_allclose(out_flip[3][:, :, 1], -kxc[:, :, 1], atol=1e-11, rtol=0)


def test_mcol_pure_indices_shape():
    assert np.array_equal(_mcol_pure_indices("GGA", 3), [0, 1, 2, 6, 7, 11, 21, 22, 26, 36])
    assert _mcol_pure_indices("MGGA", 1).tolist() == [0, 1, 2, 6, 7]


def _solver_mf(reference, xc="blyp", coords=None):
    coords = np.array(coords, dtype=float)
    mol = gto.M(
        atom=list(zip(["H"] * len(coords), coords)),
        basis="sto-3g", unit="Bohr", spin=2, verbose=0,
    )
    mf = dft.ROKS(mol, xc=xc) if reference == "ROKS" else dft.UKS(mol, xc=xc)
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.chkfile = None
    mf.direct_scf = False
    mf.kernel(dm0=mf.get_init_guess())
    assert mf.converged
    return mf


@pytest.mark.parametrize("reference", ["ROKS", "UKS"])
@pytest.mark.parametrize("solver, extra", [
    (SF_TDA_up, {}),
    (XSF_TDA_down, {"SA": 0}),
])
def test_shifted_mcol_dense_matches_davidson(reference, solver, extra):
    coords = np.array([
        [0, 0, 0], [0.1, 0.1, 1.25], [0.3, 0.7, 3.4],
        [0.5, -0.15, 5.4], [-1.05, 0.7, 6.6], [-0.4, 0.6, 8.7],
    ])
    mf = _solver_mf(reference, coords=coords)
    dense = solver(
        mf, method=1, collinear_samples=4, davidson=False,
        davidson_verbose=False, mcol_grad_shift=1e-9, **extra,
    )
    dense.kernel(nstates=3)
    davidson = solver(
        mf, method=1, collinear_samples=4, davidson=True,
        davidson_verbose=False, mcol_grad_shift=1e-9, **extra,
    )
    davidson.kernel(nstates=3)
    assert np.all(davidson.converged)
    np.testing.assert_allclose(dense.e, davidson.e, atol=2e-7, rtol=0)
    A = dense.A if dense.A is not None else dense.sf_tda_A
    residual = A @ np.asarray(davidson.v) - np.asarray(davidson.v) * np.asarray(davidson.e)
    assert np.max(np.abs(residual)) < 1e-5


def _displaced_atom(atom, step):
    result = [(symbol, np.array(coord, dtype=float)) for symbol, coord in atom]
    result[1][1][1] += step
    return result


def _solve_gradient(reference, solver, xc, atom, shift=1e-9, reference_mf=None):
    mol = gto.M(atom=atom, basis="sto-3g", unit="Angstrom", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc=xc) if reference == "ROKS" else dft.UKS(mol, xc=xc)
    mf.grids = _FixedGrids(mol)
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-11
    mf.chkfile = None
    mf.direct_scf = False
    if reference_mf is not None:
        mf.grids.coords = reference_mf.grids.coords.copy()
        mf.grids.weights = reference_mf.grids.weights.copy()
    mf.kernel(dm0=None if reference_mf is None else reference_mf.make_rdm1())
    assert mf.converged
    extra = {"SA": 0} if solver is XSF_TDA_down else {}
    td = solver(
        mf, method=1, collinear_samples=4, davidson=False,
        davidson_verbose=False, mcol_grad_shift=shift, **extra,
    )
    td.kernel(nstates=2)
    return td


@pytest.mark.parametrize("xc", ["blyp", "b3lyp"])
@pytest.mark.parametrize("reference", ["ROKS", "UKS"])
@pytest.mark.parametrize("solver", [SF_TDA_up, XSF_TDA_down])
def test_mcol_grad_shift_gradient_matches_fixed_grid_difference(xc, reference, solver):
    atom = (
        ("C", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.95, 0.15)),
        ("H", (0.1, -0.75, 0.65)),
    )
    td = _solve_gradient(reference, solver, xc, atom)
    analytic = np.asarray(td.nuc_grad_method(state=1).kernel())[1, 1]
    step = 1e-3
    plus = _solve_gradient(reference, solver, xc, _displaced_atom(atom, step), reference_mf=td.mf)
    minus = _solve_gradient(reference, solver, xc, _displaced_atom(atom, -step), reference_mf=td.mf)
    fd = (
        plus.mf.e_tot + plus.e[0] - minus.mf.e_tot - minus.e[0]
    ) / (2 * step / bohr)
    assert analytic == pytest.approx(fd, abs=5e-4, rel=5e-3)


@pytest.mark.parametrize("xc", ["blyp", "b3lyp"])
@pytest.mark.parametrize("reference", ["ROKS", "UKS"])
@pytest.mark.parametrize("solver", [SF_TDA_up, XSF_TDA_down])
def test_mcol_grad_shift_analytic_nac_matches_finite_difference(xc, reference, solver):
    pytest.importorskip("mcfun")
    coords = np.array([
        [0, 0, 0], [0.1, 0.1, 1.25], [0.3, 0.7, 3.4],
        [0.5, -0.15, 5.4], [-1.05, 0.7, 6.6], [-0.4, 0.6, 8.7],
    ])
    mf = _solver_mf(reference, xc=xc, coords=coords)
    extra = {"SA": 0} if solver is XSF_TDA_down else {}
    td = solver(
        mf, method=1, collinear_samples=4, davidson=False,
        davidson_verbose=False, mcol_grad_shift=1e-9, **extra,
    )
    td.kernel(nstates=4)
    if reference == "ROKS":
        driver = ROKS_SFU_NAC if solver is SF_TDA_up else ROKS_XSF_NAC
    else:
        driver = UKS_SF_NAC
    analytic = driver(td, [(1, 2)]).kernel()[1, 2]

    step = 2e-4
    # Rebuild the displaced solvers on the reference grid to isolate the
    # analytic derivative from quadrature-grid movement.
    def displaced(shift):
        c = coords.copy()
        c[2, 2] += shift
        mol = gto.M(atom=list(zip(["H"] * len(c), c)), basis="sto-3g",
                    unit="Bohr", spin=2, verbose=0)
        mf_p = dft.ROKS(mol, xc=xc) if reference == "ROKS" else dft.UKS(mol, xc=xc)
        mf_p.grids.level = 1
        mf_p.small_rho_cutoff = 0
        mf_p.conv_tol = 1e-13
        mf_p.conv_tol_grad = 1e-10
        mf_p.chkfile = None
        mf_p.direct_scf = False
        mf_p.grids.coords = mf.grids.coords
        mf_p.grids.weights = mf.grids.weights
        mf_p.kernel(dm0=mf.make_rdm1())
        assert mf_p.converged
        tdp = solver(
            mf_p, method=1, collinear_samples=4, davidson=False,
            davidson_verbose=False, mcol_grad_shift=1e-9, **extra,
        )
        tdp.kernel(nstates=4)
        return tdp

    plus, minus = displaced(step), displaced(-step)
    if reference == "ROKS":
        if solver is SF_TDA_up:
            from test_sfu_analytic_nac import _state_overlap as overlap
            fd = (overlap(td, plus) - overlap(td, minus)) / (2 * step)
            analytical, reference_value = analytic[2, 2], fd[0, 1]
        else:
            # XSF-down restricted reference: the coupling is already a fixed
            # grid finite-difference derivative, so compare with nac_method.
            from XTDDFT.utils.unit import bohr as _bohr
            fd = td.nac_method(pairs=[(1, 2)], step=step * _bohr).kernel()[(1, 2)]
            analytical, reference_value = analytic[2, 2], fd[2, 2]
    else:
        from test_unrestricted_sf_analytic_nac import _state_overlap as overlap
        fd = (overlap(td, plus) - overlap(td, minus)) / (2 * step)
        analytical, reference_value = analytic[2, 2], fd[0, 1]
    np.testing.assert_allclose(analytical, reference_value, atol=2e-4, rtol=0)


def test_mcol_grad_shift_propagation_helpers(monkeypatch):
    # _geometry._build_solver_copy
    coords = np.array([[0, 0, 0], [0, 0, 1.1], [0.1, 0.2, 3.2], [-0.1, 0.7, 5.7]])
    mf = _solver_mf("ROKS", coords=coords)
    for solver, extra in ((SF_TDA_up, {}), (XSF_TDA_down, {"SA": 0})):
        td = solver(
            mf, method=1, collinear_samples=4, davidson=False,
            davidson_verbose=False, mcol_grad_shift=1e-9, **extra,
        )
        td.kernel(nstates=2)
        copy_td, _ = _geometry._build_solver_copy(td, mf, 2)
        assert copy_td.mcol_grad_shift == 1e-9

    # NAC._solve_displaced
    td = SF_TDA_up(
        mf, method=1, collinear_samples=4, davidson=False,
        davidson_verbose=False, mcol_grad_shift=1e-9,
    )
    td.kernel(nstates=2)
    nac = NAC(td, pairs=[(1, 2)], step=1e-4)
    displaced_mol = mf.mol.copy()
    geom = mf.mol.atom_coords(unit="Angstrom").copy()
    geom[2, 2] += 1e-4
    displaced_mol.set_geom_(geom, unit="Angstrom")
    seen_shifts = []
    original_init = SF_TDA_up.__init__

    def record_init(instance, *args, **kwargs):
        seen_shifts.append(kwargs.get("mcol_grad_shift"))
        return original_init(instance, *args, **kwargs)

    monkeypatch.setattr(SF_TDA_up, "__init__", record_init)
    nac._solve_displaced(displaced_mol, np.asarray(td.v))
    monkeypatch.setattr(SF_TDA_up, "__init__", original_init)
    assert seen_shifts == [1e-9]

    # _RO2U SimpleNamespace and gradient base attribute
    from XTDDFT.XTDDFT.grad import gradient_roks_sfd, gradient_roks_sfu
    from XTDDFT.XTDDFT.grad.gradient_uks_sfd import SFD_gradient as UKS_SFD
    for module in (gradient_roks_sfd, gradient_roks_sfu):
        sftda = SimpleNamespace(
            mo_occ=mf.mo_occ, mo_coeff=np.asarray(mf.mo_coeff)[None] if np.asarray(mf.mo_coeff).ndim == 2 else mf.mo_coeff,
            mo_energy=mf.mo_energy, collinear_samples=4, mcol_grad_shift=1e-9,
        )
        ro2u = module._RO2U(SimpleNamespace(mol=mf.mol), mf, sftda)
        assert ro2u.base.mcol_grad_shift == 1e-9
    for module, cls_name in (
        (gradient_roks_sfd, "SFD_gradient"),
        (gradient_roks_sfu, "SFU_gradient"),
    ):
        grad = getattr(module, cls_name)(
            SimpleNamespace(mf=mf, mol=mf.mol, v=np.zeros((1, 1)),
                            collinear_samples=4, mcol_grad_shift=1e-9),
            method=1,
        )
        assert grad.base.mcol_grad_shift == 1e-9

    # reference_xc_derivatives cache key includes the shift.
    uk_mf = _solver_mf("UKS", coords=coords)
    import XTDDFT.XTDDFT.grad.gradient_uks_sfd as uks_sfd
    keys = []
    original = uks_sfd.reference_xc_derivatives

    def record(cache, key, rho, evaluate, *, coords):
        assert coords.shape[0] == rho.shape[-1]
        keys.append(key)
        return original(cache, key, rho, evaluate, coords=coords)

    monkeypatch.setattr(uks_sfd, "reference_xc_derivatives", record)
    from XTDDFT.XTDDFT.grad.gradient_uks_sfu import SFU_gradient as UKS_SFU
    for cls in (UKS_SFD, UKS_SFU):
        grad = cls(SimpleNamespace(
            mf=uk_mf, mol=uk_mf.mol, v=np.zeros((1, 1)),
            collinear_samples=4, mcol_grad_shift=1e-9,
        ), method=1)
        assert grad.base.mcol_grad_shift == 1e-9
    td = SF_TDA_up(
        uk_mf, method=1, collinear_samples=4, davidson=False,
        davidson_verbose=False, mcol_grad_shift=1e-9,
    )
    td.kernel(nstates=2)
    grad = UKS_SFD(SimpleNamespace(
        mf=uk_mf, mol=uk_mf.mol, v=np.asarray(td.v), collinear_samples=4,
        mcol_grad_shift=1e-9, mo_coeff=np.asarray(uk_mf.mo_coeff),
        mo_occ=np.asarray(uk_mf.mo_occ),
    ), method=1)
    uks_sfd._contract_xc_kernel(
        grad, uk_mf.xc, np.eye(uk_mf.mol.nao),
        with_vxc=False, with_kxc=False,
    )
    assert keys and all(key[0] == "spin_flip" and key[-1] == 1e-9 for key in keys)
