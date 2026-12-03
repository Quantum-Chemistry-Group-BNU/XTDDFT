"""Restricted HF limit of the three analytic NAC drivers."""

import numpy as np
import pytest
from pyscf import gto, scf

from XTDDFT.XTDDFT.nac import nac_roks_sc, nac_roks_sfu, nac_roks_xsf
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.fixture(scope="module")
def rohf():
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.1; H 0.1 0.2 3.2; H -0.1 0.3 5.7",
        unit="Bohr", basis="6-31g", spin=2, verbose=0,
    )
    mf = scf.ROHF(mol).run(conv_tol=1e-14, conv_tol_grad=1e-11, direct_scf=False)
    assert mf.converged
    return mf


@pytest.mark.parametrize("solver, analytic_nac, kernel_options", [
    (XTDA, nac_roks_sc.AnalyticNAC, {}),
    (SF_TDA_up, nac_roks_sfu.AnalyticNAC, {}),
    (XSF_TDA_down, nac_roks_xsf.AnalyticNAC, {"fglobal": 0.79}),
])
@pytest.mark.parametrize("davidson", [False, True])
def test_rohf_analytic_nac_matches_hf_functional(rohf, solver, analytic_nac, kernel_options, davidson):
    roks = rohf.to_ks(xc="HF")
    roks.converged = rohf.converged
    native, functional = (
        solver(mf, method=0, davidson=davidson, davidson_verbose=False)
        for mf in (rohf, roks)
    )
    for td in (native, functional):
        td.kernel(nstates=3, **kernel_options)

    pairs = [(0, 1), (1, 2)]
    native_nac = analytic_nac(native, pairs).kernel()
    functional_nac = analytic_nac(functional, pairs).kernel()
    overlap = np.sum(native.v * functional.v, axis=0)
    np.testing.assert_allclose(np.abs(overlap), 1, atol=1e-9, rtol=0)
    phases = np.r_[1, np.sign(overlap)]
    for i, j in pairs:
        native_nac[i, j] *= phases[i] * phases[j]
        np.testing.assert_allclose(native_nac[i, j], functional_nac[i, j], atol=1e-9, rtol=0)

    if not davidson:
        finite_difference = functional.nac_method(pairs=pairs, step=1e-4).kernel()
        for pair in pairs:
            np.testing.assert_allclose(native_nac[pair], finite_difference[pair], atol=2e-6, rtol=0)
