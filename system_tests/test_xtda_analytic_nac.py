"""Regression for analytic molecular ROKS XTDA nonadiabatic couplings."""

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac.nac_roks_sc import AnalyticNAC
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.fixture
def mol():
    return gto.M(
        atom="C 0.00 0.00 0.00; H 0.00 0.95 0.15; H 0.10 -0.75 0.65",
        basis="sto-3g",
        spin=2,
        verbose=0,
    )


@pytest.mark.parametrize("use_delta_a", [True, False])
def test_analytic_nac_matches_finite_difference(mol, use_delta_a):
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


class _FixedGrids(dft.gen_grid.Grids):
    def reset(self, mol=None):
        coords = getattr(self, "coords", None)
        weights = getattr(self, "weights", None)
        super().reset(mol)
        self.coords, self.weights = coords, weights
        return self


@pytest.mark.parametrize("davidson", [False, True])
def test_short_range_df_nac_matches_fixed_grid_difference(mol, davidson):
    # Keep the short-range HF parameters of HSE06 with a third-order XC kernel.
    xc = "0.25*SR_HF(0.11)+0.75*PBE,PBE"
    # A small auxiliary basis resolves the difference between the two fits.
    mf = dft.ROKS(mol, xc=xc).density_fit(auxbasis="sto-3g")
    mf.grids = _FixedGrids(mol)
    mf.grids.level = 1
    mf.small_rho_cutoff = 0.0
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.direct_scf = False
    mf.kernel()
    assert mf.converged

    td = XTDA(mf, davidson=davidson, davidson_verbose=False)
    td.kernel(nstates=3)
    pairs = [(0, 1), (1, 3)]
    analytic = AnalyticNAC(td, pairs=pairs).kernel()
    finite_difference = td.nac_method(pairs=pairs, step=2e-5).kernel()
    for pair in pairs:
        np.testing.assert_allclose(
            analytic[pair], finite_difference[pair], atol=5e-5, rtol=0.0,
            err_msg=f"NAC pair {pair}",
        )
