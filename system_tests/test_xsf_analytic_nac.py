"""Regression against fixed-grid H4 spin-adapted determinant overlaps."""

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


@pytest.mark.parametrize("xc, method, expected", [
    ("lda,vwn", 0, (0.0872929643, 3.5014627089, 0.4613161094)),
    (None, 2, (0.1338951429, 0.7144728691, 0.2446569309)),
])
def test_xsf_analytic_nac_against_cross_geometry_overlaps(xc, method, expected):
    mol = gto.M(
        atom=[("H", (0, 0, 0)), ("H", (0, 0, 1.1)),
              ("H", (0.1, 0.2, 3.2)), ("H", (-0.1, 0.7, 5.7))],
        unit="Bohr", basis="sto-3g", spin=2, verbose=0,
    )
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
