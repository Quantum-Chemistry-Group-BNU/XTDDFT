"""Electron translation factors for all five analytic NAC drivers."""

import numpy as np
import pytest
from pyscf import gto, scf

from XTDDFT.XTDDFT.nac import nac_roks_sc, nac_roks_sfu, nac_roks_xsf, nac_uks_sc, nac_uks_sf
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.mark.parametrize("reference, solver, driver", [
    (scf.ROHF, XTDA, nac_roks_sc),
    (scf.ROHF, SF_TDA_up, nac_roks_sfu),
    (scf.ROHF, XSF_TDA_down, nac_roks_xsf),
    (scf.UHF, XTDA, nac_uks_sc),
    (scf.UHF, SF_TDA_up, nac_uks_sf),
    (scf.UHF, XSF_TDA_down, nac_uks_sf),
])
def test_analytic_nac_etfs(reference, solver, driver):
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.1; H 0.1 0.2 3.2; H -0.1 0.3 5.7",
        unit="Bohr", basis="6-31g", spin=2, verbose=0,
    )
    mf = reference(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged
    td = solver(mf, method=0, davidson=False)
    td.kernel(nstates=3)
    nac = driver.AnalyticNAC(td, [(0, 1), (1, 2), (2, 1), (1, 1)])
    full = nac.kernel(use_etfs=False)
    etf = nac.kernel(use_etfs=True)
    default = nac.kernel()
    for pair in full:
        np.testing.assert_allclose(default[pair], full[pair], atol=1e-12, rtol=0)
        np.testing.assert_allclose(etf[pair].sum(axis=0), 0, atol=1e-10)
    np.testing.assert_array_equal(etf[2, 1], -etf[1, 2])
    np.testing.assert_array_equal(etf[1, 1], 0)
    active_pairs = [(1, 2)]
    if solver is XTDA:
        active_pairs.append((0, 1))
    else:
        np.testing.assert_array_equal(etf[0, 1], 0)

    # Check each atom independently using only the unrelaxed transition density.
    s1 = mf.nuc_grad_method().get_ovlp(mol)
    ca, cb = td.ctx.mo_coeff
    for i, j in active_pairs:
        gamma = td.transition_density_matrix(state_f=i, state_i=j)
        coeff = ca if gamma.shape[0] == ca.shape[1] else np.hstack((ca, cb))
        ao = coeff @ gamma @ coeff.T
        antisym = (ao - ao.T) * 0.5
        correction = [
            np.einsum("xpq,pq->x", s1[:, p:q], antisym[p:q])
            for p, q in mol.aoslice_by_atom()[:, 2:]
        ]
        assert np.linalg.norm(correction) > 1e-6
        np.testing.assert_allclose(etf[i, j] - full[i, j], correction, atol=1e-10, rtol=0)
