"""Fixed-grid molecular ROKS spin-flip-up NAC regression."""

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac.nac_roks_sfu import AnalyticNAC
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up


_COORDS = np.array([
    [0, 0, 0], [0.1, 0.1, 1.25], [0.3, 0.7, 3.4],
    [0.5, -0.15, 5.4], [-1.05, 0.7, 6.6], [-0.4, 0.6, 8.7],
])


def _solve(xc, method, fitted, davidson, shift=0.0, ref=None):
    coords = _COORDS.copy()
    coords[2, 2] += shift
    mol = gto.M(atom=list(zip(["H"] * len(coords), coords)), unit="Bohr",
                basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc=xc)
    if fitted:
        mf = mf.density_fit()
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.small_rho_cutoff = 0.0
    if ref is None:
        mf.grids.level = 1
    else:
        mf.grids.coords = ref.grids.coords
        mf.grids.weights = ref.grids.weights
    mf.kernel(dm0=None if ref is None else ref.make_rdm1())
    assert mf.converged

    td = SF_TDA_up(mf, method=method, davidson=davidson, davidson_verbose=False)
    td.kernel(nstates=4)
    return td


def _configurations(td):
    """Spin-orbital order is all alpha orbitals followed by all beta orbitals."""
    no, nc, nv = td.no, td.nc, td.nv
    nmo = nc + no + nv
    ref_alpha = tuple(range(nc + no))
    ref_beta = tuple(range(nc))
    return [
        ((-1)**i, (*ref_alpha, a), tuple(j for j in ref_beta if j != i))
        for i in ref_beta for a in range(nmo - nv, nmo)
    ]


def _state_overlap(bra, ket):
    ao = gto.intor_cross("int1e_ovlp", bra.mol, ket.mol)
    mo = bra.mf.mo_coeff.T @ ao @ ket.mf.mo_coeff
    configs = _configurations(bra)
    ci_overlap = np.array([
        [phase_l * phase_r * np.linalg.det(mo[np.ix_(alpha_l, alpha_r)])
         * np.linalg.det(mo[np.ix_(beta_l, beta_r)])
         for phase_r, alpha_r, beta_r in configs]
        for phase_l, alpha_l, beta_l in configs
    ])
    overlap = bra.v.T @ ci_overlap @ ket.v
    # Full determinant overlaps account for phase changes of occupied MOs as well.
    assert np.min(np.abs(overlap.diagonal())) > 0.99
    return overlap * np.sign(overlap.diagonal())


@pytest.mark.parametrize("xc, method, fitted, davidson, step", [
    ("0.25*HF+0.75*SLATER,VWN", 0, False, False, 5e-4),
    ("m06-2x", 0, False, False, 1e-4),
    ("pbe0", 1, False, True, 5e-4),
    ("pbe0", 2, True, False, 5e-4),
    ("hse06", 2, True, False, 1e-4),
])
def test_analytic_nac_matches_state_overlap(xc, method, fitted, davidson, step):
    if method == 1:
        pytest.importorskip("mcfun")
    td = _solve(xc, method, fitted, davidson)
    pairs = [(i, j) for i in range(1, 5) for j in range(i + 1, 5)]
    result = AnalyticNAC(td, pairs + [(0, 1), (1, 1), (4, 3)]).kernel()
    plus = _solve(xc, method, fitted, davidson, step, td.mf)
    minus = _solve(xc, method, fitted, davidson, -step, td.mf)
    fd = (_state_overlap(td, plus) - _state_overlap(td, minus)) / (2 * step)

    for i, j in pairs:
        assert result[i, j].shape == (td.mol.natm, 3)
        np.testing.assert_allclose(result[i, j][2, 2], fd[i - 1, j - 1], atol=8e-6, rtol=0)
    np.testing.assert_array_equal(result[4, 3], -result[3, 4])
    np.testing.assert_array_equal(result[0, 1], np.zeros((td.mol.natm, 3)))
    np.testing.assert_array_equal(result[1, 1], np.zeros((td.mol.natm, 3)))
