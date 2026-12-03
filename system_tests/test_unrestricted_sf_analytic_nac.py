"""USF-TDA NACs against signed cross-geometry determinant overlaps."""

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac.nac_uks_sf import AnalyticNAC
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


@pytest.mark.parametrize("solver, xc, method, expected", [
    (SF_TDA_up, "lda,vwn", 1, 0.1983379128),
    (XSF_TDA_down, "lda,vwn", 1, -0.0065227362),
    (SF_TDA_up, "pbe", 2, 0.1958397093),
    (XSF_TDA_down, "pbe", 2, 0.1052343750),
])
def test_analytic_nac_matches_overlap_difference(monkeypatch, solver, xc, method, expected):
    pytest.importorskip("pyscf.nac.tduks_sf")
    from pyscf.nac.gradient_nac_cache import GradientNACCacheManager

    get_xc_blocks = GradientNACCacheManager.get_xc_blocks
    cache_stats = []

    def record(cache, *args, **kwargs):
        blocks = get_xc_blocks(cache, *args, **kwargs)
        cache_stats.append(cache.get_stats())
        return blocks

    monkeypatch.setattr(GradientNACCacheManager, "get_xc_blocks", record)
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.1; H 0.1 0.2 3.2; H -0.1 0.3 5.7",
        basis="6-31g", unit="Bohr", spin=2, verbose=0,
    )
    mf = dft.UKS(mol, xc=xc)
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged
    td = solver(mf, method=method, collinear_samples=8, davidson=False)
    td.kernel(nstates=4)

    result = AnalyticNAC(td, [(1, 2), (2, 1), (2, 3), (0, 1), (1, 1)]).kernel()
    # Eigenvector signs can differ between LAPACK implementations. The reference
    # uses determinant overlaps at fixed grids and displacements of ±2e-4 bohr.
    np.testing.assert_allclose(abs(result[1, 2][2, 2]), abs(expected), atol=2e-6, rtol=0)
    np.testing.assert_array_equal(result[2, 1], -result[1, 2])
    np.testing.assert_array_equal(result[0, 1], np.zeros((mol.natm, 3)))
    np.testing.assert_array_equal(result[1, 1], np.zeros((mol.natm, 3)))
    assert cache_stats[-1]["xc_block_misses"] == 1
    assert cache_stats[-1]["xc_block_hits"] == 3
    assert cache_stats[-1]["jk_cache_size"] == 0
