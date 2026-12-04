"""Finite-difference spin-flip NACs through the public TDA entry point."""

from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, lib

from XTDDFT.XTDDFT.nac import nac as nac_module
from XTDDFT.XTDDFT.nac.nac_roks_sfu import AnalyticNAC as SFUAnalyticNAC
from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC as XSFAnalyticNAC
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


class _FixedGrids(dft.gen_grid.Grids):
    def reset(self, mol=None):
        coords = getattr(self, "coords", None)
        weights = getattr(self, "weights", None)
        super().reset(mol)
        self.coords, self.weights = coords, weights
        return self


@pytest.mark.parametrize("spin_up", [True, False], ids=["SF-up", "XSF-down"])
def test_spin_flip_finite_difference_nac_matches_analytic(spin_up, monkeypatch):
    if spin_up:
        coords = [
            (0, 0, 0), (0.1, 0.1, 1.25), (0.3, 0.7, 3.4),
            (0.5, -0.15, 5.4), (-1.05, 0.7, 6.6), (-0.4, 0.6, 8.7),
        ]
    else:
        coords = [(0, 0, 0), (0, 0, 1.1), (0.1, 0.2, 3.2), (-0.1, 0.7, 5.7)]
    mol = gto.M(atom=[("H", pos) for pos in coords], basis="sto-3g",
                unit="Bohr", spin=2, verbose=0)
    xc = "0.25*HF+0.75*SLATER,VWN" if spin_up else "lda,vwn"
    mf = dft.ROKS(mol, xc=xc)
    mf.grids = _FixedGrids(mol)
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    mf.chkfile = None
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged

    if spin_up:
        td = SF_TDA_up(mf, method=0, davidson=False)
        td.kernel(nstates=4)
        analytic_driver = SFUAnalyticNAC
        pair, tolerance = (1, 2), 5e-6
    else:
        td = XSF_TDA_down(mf, method=0, SA=3, davidson=False)
        td.kernel(nstates=6, remove=True, foo=0.72, fglobal=0.79)
        analytic_driver = XSFAnalyticNAC
        pair, tolerance = (3, 4), 3e-5

    # Emulate a signed root swap on the positive side of each central difference.
    diagonalize = type(td)._diagonalize_dense
    reference_coords = mol.atom_coords()

    def swap_displaced_roots(displaced, amat, nstates):
        diagonalize(displaced, amat, nstates)
        if np.max(displaced.mol.atom_coords() - reference_coords) < 1e-8:
            return displaced.e, displaced.v
        order = np.arange(nstates)
        left, right = np.asarray(pair) - 1
        order[[left, right]] = order[[right, left]]
        displaced.e = displaced.e[order]
        displaced.v = displaced.v[:, order]
        displaced.v[:, right] *= -1
        return displaced.e, displaced.v

    monkeypatch.setattr(type(td), "_diagonalize_dense", swap_displaced_roots)
    reverse = pair[::-1]
    zero_pairs = [(0, 1), (1, 0), (1, 1)]
    result = td.nac_method([reverse, pair, *zero_pairs], step=1e-5).kernel()
    reference = analytic_driver(td, [pair]).kernel()[pair]

    np.testing.assert_allclose(result[pair], reference, atol=tolerance, rtol=0)
    np.testing.assert_array_equal(result[reverse], -result[pair])
    for zero_pair in zero_pairs:
        np.testing.assert_array_equal(result[zero_pair], np.zeros((mol.natm, 3)))

    def unexpected_displacement(*args):
        pytest.fail("Zero spin-flip NACs do not require a displaced SCF")

    monkeypatch.setattr(nac_module.NAC, "_solve_displaced", unexpected_displacement)
    result = td.nac_method(zero_pairs).kernel()
    for zero_pair in zero_pairs:
        np.testing.assert_array_equal(result[zero_pair], np.zeros((mol.natm, 3)))


def test_align_mos_keeps_occupation_and_energy_tags(monkeypatch):
    occupations = np.array([2, 1, 0, 0])
    symmetries = np.arange(4)
    energies = np.array([-1.2, -0.45, 0.2, 0.4])
    order = [2, 3, 1, 0]
    coeff = np.eye(4)[:, order] * [-1, 1, -1, 1]
    reference = SimpleNamespace(mo_occ=occupations)
    displaced = dft.ROKS(gto.M(verbose=0))
    displaced.mo_occ = occupations[order]
    displaced.mo_coeff = lib.tag_array(coeff, orbsym=symmetries[order])
    displaced.mo_energy = lib.tag_array(
        energies[order], mo_ea=energies[order] + 0.1,
        mo_eb=energies[order] - 0.1, orbsym=symmetries[order],
    )
    monkeypatch.setattr(nac_module, "mo_overlap", lambda ref, moved: coeff)
    aligned = nac_module.align_mos(reference, displaced)
    assert aligned._opt is displaced._opt
    np.testing.assert_array_equal(aligned.mo_coeff, np.eye(4))
    np.testing.assert_array_equal(aligned.mo_occ, occupations)
    np.testing.assert_array_equal(aligned.mo_energy, energies)
    np.testing.assert_array_equal(aligned.mo_coeff.orbsym, symmetries)
    np.testing.assert_array_equal(aligned.mo_energy.orbsym, symmetries)
    np.testing.assert_array_equal(aligned.mo_energy.mo_ea, energies + 0.1)
    np.testing.assert_array_equal(aligned.mo_energy.mo_eb, energies - 0.1)
