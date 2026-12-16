"""Regression against fixed-grid H4 spin-adapted determinant overlaps."""

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT import xsf_tda_down
from XTDDFT.XTDDFT.nac import nac_roks_xsf
from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


@pytest.fixture
def mol():
    return gto.M(
        atom=[("H", (0, 0, 0)), ("H", (0, 0, 1.1)),
              ("H", (0.1, 0.2, 3.2)), ("H", (-0.1, 0.7, 5.7))],
        unit="Bohr", basis="sto-3g", spin=2, verbose=0,
    )


def test_mcol_uses_unshifted_density_and_gradients(mol, monkeypatch):
    mcfun = pytest.importorskip("mcfun")
    mf = dft.ROKS(mol, xc="pbe")
    mf.grids.level = 0
    mf.run(conv_tol=1e-12)
    assert mf.converged
    ao = mf._numint.eval_ao(mol, mf.grids.coords, deriv=1)
    alpha, beta = [mf._numint.eval_rho(mol, ao, dm, xctype="GGA") for dm in mf.make_rdm1()]
    expected = np.stack((alpha + beta, alpha - beta))

    inputs = []
    evaluate = mcfun.eval_xc_eff_sf

    def record(fn, rho, *args, **kwargs):
        inputs.append(rho.copy())
        return evaluate(fn, rho, *args, **kwargs)

    def check_inputs():
        np.testing.assert_allclose(np.concatenate(inputs, axis=-1), expected, atol=1e-14, rtol=0)
        inputs.clear()

    monkeypatch.setattr(mcfun, "eval_xc_eff_sf", record)
    td = XSF_TDA_down(mf, method=1, SA=3, collinear_samples=4, davidson=False)
    td.kernel(nstates=3)
    check_inputs()
    td.nuc_grad_method().kernel()
    check_inputs()
    AnalyticNAC(td, (1, 2)).kernel()
    check_inputs()


@pytest.mark.parametrize("xc, method, expected", [
    ("lda,vwn", 0, (0.0872929643, 3.5014627089, 0.4613161094)),
    (None, 2, (0.1338951429, 0.7144728691, 0.2446569309)),
])
def test_xsf_analytic_nac_against_cross_geometry_overlaps(mol, xc, method, expected):
    if xc is None:
        mf = scf.ROHF(mol)
    else:
        mf = dft.ROKS(mol, xc=xc)
        mf.grids.level = 1
        mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged
    td = XSF_TDA_down(mf, method=method, SA=3, davidson=False, davidson_verbose=False)
    td.kernel(nstates=8, fglobal=0.79, foo=0.72)
    pairs = [(2, 3), (3, 4), (5, 6)]
    result = AnalyticNAC(td, pairs + [(0, 1), (1, 1), (4, 3)]).kernel()

    # The determinant-overlap references are phase-dependent, so compare magnitudes.
    actual = [abs(result[pair][2, 2]) for pair in pairs]
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(result[4, 3], -result[3, 4])
    np.testing.assert_array_equal(result[0, 1], np.zeros((mol.natm, 3)))
    np.testing.assert_array_equal(result[1, 1], np.zeros((mol.natm, 3)))


def test_xsf_sa0_skips_finite_spin_correction(mol, monkeypatch):
    mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged

    def unexpected_correction(*args, **kwargs):
        pytest.fail("SA=0 should skip finite-spin correction work")

    monkeypatch.setattr(xsf_tda_down, "_make_rohf_reference_mf", unexpected_correction)
    monkeypatch.setattr(xsf_tda_down, "_ao2mo_full_gamma", unexpected_correction)
    monkeypatch.setattr(xsf_tda_down, "_get_hf_mo_fock", unexpected_correction)
    monkeypatch.setattr(nac_roks_xsf, "_get_hf_mo_fock", unexpected_correction)
    td = XSF_TDA_down(mf, method=2, SA=0, davidson=False, davidson_verbose=False)
    td.kernel(nstates=6, fglobal=0.79)

    np.testing.assert_array_equal(td.A, td.sf_tda_A)
    vind, _ = td.gen_tda_operation_sf(fglobal=td.fglobal)
    np.testing.assert_allclose(vind(np.eye(len(td.A))), td.A.T, atol=1e-12, rtol=0)
    coupling = AnalyticNAC(td, (2, 3)).kernel()[2, 3]
    assert coupling.shape == (mol.natm, 3)
    assert np.isfinite(coupling).all()


@pytest.mark.parametrize("fitted", [False, True])
def test_xsf_davidson_alda0_density_only_matches_gga_response(mol, monkeypatch, fitted):
    from XTDDFT.utils import hxc_part

    mf = dft.ROKS(mol, xc="PBE0")
    if fitted:
        mf = mf.density_fit()
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    assert mf.converged
    td = XSF_TDA_down(mf, method=0, SA=3, davidson=True, davidson_verbose=False)
    vind, hdiag = td.gen_tda_operation_sf()
    trials = np.random.default_rng(73).normal(size=(3, hdiag.size))
    actual = vind(trials)
    monkeypatch.setattr(hxc_part.roks, "ROKS", type("UnusedROKS", (), {}))
    reference = vind(trials)
    np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=0)
    assert td.A is None


def test_xsf_davidson_df_low_rank_delta_a_matches_native_jk(mol, monkeypatch):
    mf = dft.ROKS(mol, xc="PBE0").density_fit()
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    assert mf.converged
    td = XSF_TDA_down(mf, method=0, SA=3, davidson=True, davidson_verbose=False)
    with monkeypatch.context() as patch:
        patch.setattr(xsf_tda_down, "_df_delta_a_response", lambda *args: None)
        native, hdiag = td.gen_tda_operation_sf()
        trials = np.random.default_rng(82).normal(size=(4, hdiag.size))
        reference = native(trials)

    with monkeypatch.context() as patch:
        patch.setattr(td, "_apply_delta_a_jk_response_blocks",
                      lambda *args: pytest.fail("DF Delta-A should use the occupied factors"))
        optimized, _ = td.gen_tda_operation_sf()
        np.testing.assert_allclose(optimized(trials), reference, atol=1e-10, rtol=0)

    td.delta_a_jk_batch_size = 2
    fallback, _ = td.gen_tda_operation_sf()
    np.testing.assert_allclose(fallback(trials), reference, atol=1e-10, rtol=0)
    assert td.A is None
