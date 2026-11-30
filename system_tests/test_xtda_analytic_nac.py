"""Regression for analytic molecular ROKS XTDA nonadiabatic couplings."""

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac.analytic_nac import AnalyticNAC
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.mark.parametrize("use_delta_a", [True, False])
def test_analytic_nac_matches_finite_difference(use_delta_a):
    mol = gto.M(
        atom="C 0.00 0.00 0.00; H 0.00 0.95 0.15; H 0.10 -0.75 0.65",
        basis="sto-3g",
        spin=2,
        verbose=0,
    )
    mf = dft.ROKS(mol, xc="b3lyp")
    mf.grids.level = 4
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-8
    # Avoid copying PySCF's direct-SCF optimizer into each displaced reference.
    mf.direct_scf = False
    mf.kernel()
    assert mf.converged

    td = XTDA(mf, davidson=False, use_delta_a=use_delta_a)
    td.kernel(nstates=3)
    pairs = [(0, 1), (2, 3)]
    analytic = AnalyticNAC(td, pairs=pairs + [(3, 2)]).kernel()
    finite_difference = td.nac_method(pairs=pairs, step=1e-4).kernel()

    for pair in pairs:
        assert analytic[pair].shape == (mol.natm, 3)
        # Analytic XC derivatives use a fixed grid, while displacements rebuild it.
        np.testing.assert_allclose(
            analytic[pair], finite_difference[pair], atol=1e-4, rtol=0.0,
            err_msg=f"NAC pair {pair}",
        )
    np.testing.assert_array_equal(analytic[3, 2], -analytic[2, 3])
