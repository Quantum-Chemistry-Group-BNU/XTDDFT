"""Cross-geometry determinant overlaps and signed Cartesian NACs."""

import copy
from collections import defaultdict
from itertools import product
from math import sqrt

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.nac import nac, nac_roks_sc, nac_roks_sfu, nac_roks_xsf
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.overlap import determinant, wavefunction
from XTDDFT.utils.overlap.basis import _excite, xsf_tda_down_configurations


class _FixedGrids(dft.gen_grid.Grids):
    """Match the fixed-grid XC derivatives in the analytic drivers."""

    def reset(self, mol=None):
        coords, weights = getattr(self, "coords", None), getattr(self, "weights", None)
        super().reset(mol)
        self.coords, self.weights = coords, weights
        return self


@pytest.fixture(scope="module")
def triplet():
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.1; H 0.1 0.2 3.2; H -0.1 0.3 5.7",
        unit="Bohr", basis="6-31g", spin=2, verbose=0,
    )
    return scf.ROHF(mol).run(conv_tol=1e-14, conv_tol_grad=1e-11, direct_scf=False)


@pytest.fixture(scope="module")
def quartet():
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.1; H 0.1 0.2 3.2; H -0.1 0.3 5.7; H -1.05 0.7 7.8",
        unit="Bohr", basis="sto-3g", spin=3, verbose=0,
    )
    mf = dft.ROKS(mol, xc="b3lyp")
    mf.grids = _FixedGrids(mol)
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    return mf.run(conv_tol=1e-13, conv_tol_grad=1e-10, direct_scf=False)


def _solve(mf, solver, nstates=4):
    td = solver(mf, method=0, davidson=False, davidson_verbose=False)
    options = dict(fglobal=0.79, foo=0.72) if solver is XSF_TDA_down else {}
    td.kernel(nstates=nstates, **options)
    return td


def _excitation_ket(reference, operations):
    """Apply a^dag_particle a_hole pairs in order and return (mask, phase)."""
    mask, phase = reference, 1.0
    for hole, particle in operations:
        result = _excite(mask, hole, particle)
        if result is None:
            return None
        mask, step = result
        phase *= step
    return mask, phase


def _add_weighted(config, reference, weight, operations):
    ket = _excitation_ket(reference, operations)
    if ket is not None:
        mask, phase = ket
        config[mask] += weight * phase


def _assert_determinant_expansion(actual, expected):
    for determinant in set(actual) | set(expected):
        np.testing.assert_allclose(
            actual.get(determinant, 0.0),
            expected.get(determinant, 0.0),
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("n_open", [2, 3, 4])
def test_xsf_basis_matches_published_high_spin_expansions(n_open):
    """Compare XSF-TDA-down configurations with Table 1 of Zhao and Li."""
    nc, nv = 1, 1
    nmo = nc + n_open + nv
    nocc = nc + n_open
    core, opened, virtual = (
        range(nc), range(nc, nocc), range(nocc, nmo)
    )
    reference = ((1 << nocc) - 1) | (((1 << nc) - 1) << nmo)
    configs = list(
        xsf_tda_down_configurations(
            reference, nmo, core, opened, virtual, finite_spin=True
        )
    )

    hole_core, particle_virtual, hole_open = 0, nocc, nc
    n = n_open
    sqrt_ratio = sqrt((n - 1) / (n + 1))

    # CV(1): Table 1, including the double-spin-flip determinant.
    expected = defaultdict(float)
    _add_weighted(
        expected, reference, sqrt_ratio,
        [(hole_core, particle_virtual + nmo)],
    )
    for t in opened:
        _add_weighted(
            expected, reference, -sqrt_ratio / n,
            [(t, t + nmo), (hole_core, particle_virtual)],
        )
        _add_weighted(
            expected, reference, sqrt_ratio / n,
            [(t, t + nmo),
             (hole_core + nmo, particle_virtual + nmo)],
        )
    for t in opened:
        for w in opened:
            if t == w:
                continue
            _add_weighted(
                expected, reference,
                -1.0 / (n * sqrt((n + 1) * (n - 1))),
                [(t, t + nmo), (w, w + nmo),
                 (hole_core + nmo, particle_virtual)],
            )
    _assert_determinant_expansion(configs[0], expected)

    # CO(1): Table 1.
    expected = defaultdict(float)
    _add_weighted(
        expected, reference, sqrt((n - 1) / n),
        [(hole_core, hole_open + nmo)],
    )
    for t in opened:
        _add_weighted(
            expected, reference, 1.0 / sqrt(n * (n - 1)),
            [(t, t + nmo), (hole_core + nmo, hole_open + nmo)],
        )
    _assert_determinant_expansion(configs[nc * nv], expected)

    # OV(1): Table 1.
    expected = defaultdict(float)
    _add_weighted(
        expected, reference, sqrt((n - 1) / n),
        [(hole_open, particle_virtual + nmo)],
    )
    for t in opened:
        _add_weighted(
            expected, reference, -1.0 / sqrt(n * (n - 1)),
            [(t, t + nmo), (hole_open, particle_virtual)],
        )
    _assert_determinant_expansion(
        configs[nc * nv + nc * n], expected
    )

    # O1O2: one spin-flip determinant for each ordered pair (t, u).
    oo_start = nc * nv + nc * n + n * nv
    for offset, (hole, particle) in enumerate(product(opened, opened)):
        expected = defaultdict(float)
        _add_weighted(
            expected, reference, 1.0,
            [(hole, particle + nmo)],
        )
        _assert_determinant_expansion(
            configs[oo_start + offset], expected
        )

    # O1O1: the diagonal block of td.vects is Eq. (18) of the paper.
    dummy = type("DummyXSF", (), {})()
    dummy.no = n
    XSF_TDA_down.get_vect(dummy)
    paper_v = np.zeros((n, n - 1))
    for column in range(1, n):
        factor = 1.0 / sqrt((n - column + 1) * (n - column))
        paper_v[column - 1:, column - 1] = (
            [n - column] + [-1.0] * (n - column)
        )
        paper_v[column - 1:, column - 1] *= factor
    np.testing.assert_allclose(
        dummy.vect, paper_v, atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("solver", [XTDA, XSF_TDA_down, SF_TDA_up])
def test_cross_overlap_matches_direct_slater_minors(triplet, solver):
    left = _solve(triplet, solver)
    moved = nac.displaced_mol(triplet.mol, 2, 2, 0.04)
    right = _solve(scf.ROHF(moved).run(), solver, nstates=3)
    right.v = right.v[:, [2, 0, 1]] * [-1, 1, -1]
    overlap = left.overlap(right)
    np.testing.assert_allclose(left.overlap(left), np.eye(5), atol=2e-12, rtol=0)
    np.testing.assert_allclose(overlap, right.overlap(left).T, atol=2e-12, rtol=0)
    assert overlap.shape == (5, 4)

    mo = nac.mo_overlap(left.mf, right.mf)
    start = int(solver is not XTDA)
    block = overlap[start:, start:]
    direct = determinant._direct_overlap(
        mo, wavefunction._determinants(left, float), wavefunction._determinants(right, float),
        np.zeros_like(block),
    )
    np.testing.assert_allclose(block, direct, atol=2e-12, rtol=0)
    if start:
        np.testing.assert_array_equal(overlap[0, 1:], 0)
        np.testing.assert_array_equal(overlap[1:, 0], 0)


def test_closed_shell_xtda_self_overlap():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.75", basis="sto-3g", verbose=0)
    td = XTDA(scf.RHF(mol).run(), method=0, davidson=False)
    with pytest.raises(RuntimeError, match="kernel"):
        td.overlap(td)
    td.kernel(nstates=2)
    # Reference, triplet and singlet must all have unit norm.
    np.testing.assert_allclose(td.overlap(td), np.eye(3), atol=1e-12, rtol=0)


def test_virtual_rotation(triplet):
    td = _solve(triplet, SF_TDA_up)
    rotated = copy.copy(td)
    rotated.mf = triplet.copy()
    rotated.mf.mo_coeff = triplet.mo_coeff.copy()
    # This rotation has no unique signed MO permutation at threshold 0.5.
    rotation = np.eye(td.nv)
    rotation[:2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    rotated.mf.mo_coeff[:, -td.nv:] = triplet.mo_coeff[:, -td.nv:] @ rotation
    rotated.v = (rotation.T @ td.v.reshape(td.nc, td.nv, -1)).reshape(td.v.shape)
    np.testing.assert_allclose(td.overlap(rotated), np.eye(5), atol=2e-12, rtol=0)


def test_diagonal_phase_alignment_warns_without_reordering():
    overlap = np.array([[0.1, 0.99], [0.99, 0.2]])
    with pytest.warns(RuntimeWarning, match="diagonal overlap"):
        aligned = nac.diagonal_phase_alignment(overlap, "test", threshold=0.5)
    # Only columns are sign-flipped; rows/columns are never exchanged.
    np.testing.assert_allclose(aligned, overlap)

    signed = nac.diagonal_phase_alignment(
        np.diag([-0.9, 0.8]), "test", threshold=0.5
    )
    np.testing.assert_allclose(signed, np.diag([0.9, 0.8]))


@pytest.mark.parametrize("reference, solver, driver", [
    ("triplet", XTDA, nac_roks_sc),
    ("triplet", XSF_TDA_down, nac_roks_xsf),
    ("triplet", SF_TDA_up, nac_roks_sfu),
    ("quartet", XTDA, nac_roks_sc),
    ("quartet", XSF_TDA_down, nac_roks_xsf),
])
def test_overlap_nac(request, reference, solver, driver, monkeypatch):
    mf = request.getfixturevalue(reference)
    td = _solve(mf, solver)
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
    analytic = driver.AnalyticNAC(td, pairs).kernel()

    # Change only the arbitrary phases on one side of the central difference.
    # Adiabatic root order is kept unchanged; no permutation is allowed.
    diagonalize = solver._diagonalize_dense

    def flip_root_phases(displaced, matrix, nstates):
        diagonalize(displaced, matrix, nstates)
        if np.max(displaced.mol.atom_coords() - mf.mol.atom_coords()) > 1e-8:
            signs = np.ones(nstates)
            signs[::2] = -1.0
            displaced.v = displaced.v * signs
        return displaced.e, displaced.v

    monkeypatch.setattr(solver, "_diagonalize_dense", flip_root_phases)
    steps = [1e-3, 5e-4, 2.5e-4, 1e-4] if reference == "triplet" else [1e-4]
    errors = []
    for step in steps:
        result = td.nac_method(pairs + [(2, 1), (1, 1)], step=step, method="overlap").kernel()
        np.testing.assert_array_equal(result[2, 1], -result[1, 2])
        np.testing.assert_array_equal(result[1, 1], 0)
        errors.append(max(np.max(abs(result[p] - analytic[p])) for p in pairs))
        print(reference, solver.__name__, step, errors[-1])
    if reference == "triplet":
        np.testing.assert_allclose(np.array(errors[:2]) / errors[1:3], 4, rtol=0.1)
    assert errors[-1] < 5e-6


@pytest.mark.parametrize("solver", [XTDA, XSF_TDA_down, SF_TDA_up])
def test_grouped_overlap_reuses_only_unchanged_amplitudes(triplet, solver):
    left = _solve(triplet, solver)
    right = copy.copy(left)
    right.v = left.v[:, :2].astype(complex)
    right.v[:, 0] *= 1j
    left.accelerate = False
    expected = left.overlap(right)
    left.accelerate = "python"
    np.testing.assert_allclose(left.overlap(right), expected, atol=2e-12, rtol=0)
    saved = left._overlap_cache
    right.v[:, 0] *= -1
    expected[:, 1] *= -1
    np.testing.assert_allclose(left.overlap(right), expected, atol=2e-12, rtol=0)
    assert saved is left._overlap_cache
    left._reset_results()
    assert not hasattr(left, "_overlap_cache")


def test_overlap_fallbacks(triplet):
    from unittest.mock import patch

    td = _solve(triplet, XTDA)
    other = copy.copy(td)
    other.mf = td.mf.copy()
    other.mf.mo_coeff = td.mf.mo_coeff.copy()
    # Exchange one occupied and one virtual orbital to make the occupied block singular.
    other.mf.mo_coeff[:, [0, -1]] = other.mf.mo_coeff[:, [-1, 0]]
    with patch.object(determinant, "_direct_overlap", wraps=determinant._direct_overlap) as direct:
        result = td.overlap(other)
        direct.assert_called_once()
    td.accelerate = False
    np.testing.assert_allclose(result, td.overlap(other), atol=2e-12, rtol=0)
    td.accelerate = True
    with patch.object(wavefunction, "grouped_overlap", side_effect=MemoryError):
        np.testing.assert_allclose(td.overlap(td), np.eye(5), atol=2e-12, rtol=0)
        assert td._overlap_cache is None
    with patch.object(wavefunction, "grouped_overlap", side_effect=RuntimeError("bad shape")):
        with pytest.raises(RuntimeError, match="bad shape"):
            td.overlap(td)
    with pytest.raises(ValueError, match="method"):
        td.nac_method(method="overlap", engine="manual")


@pytest.mark.parametrize("solver,options", [
    (XTDA, {}), (SF_TDA_up, {}), (XSF_TDA_down, {"SA": 0}), (XSF_TDA_down, {"SA": 3}),
])
def test_different_virtual_spaces_and_complex_phases(solver, options, monkeypatch):
    from types import SimpleNamespace

    rng = np.random.default_rng(382)

    def solution(nv, nroots):
        td = solver.__new__(solver)
        td.nc, td.no, td.nv = 2, 3, nv
        occ = np.array([2, 2, 1, 1, 1] + [0]*nv)
        td.mf = SimpleNamespace(mol=None, mo_occ=occ, mo_coeff=np.eye(len(occ)))
        if solver is XTDA:
            size = 2*td.nc*nv + td.no*(td.nc+nv)
        elif solver is SF_TDA_up:
            size = td.nc*nv
        else:
            td.SA = options["SA"]
            td.re = td.SA > 0
            if td.re:
                td.vects = td.get_vect()
            size = (td.nc+td.no)*(td.no+nv)-int(td.re)
        v = rng.normal(size=(size, nroots)) + 1j*rng.normal(size=(size, nroots))
        td.v = np.linalg.qr(v)[0]
        td.accelerate = True
        return td

    left, right = solution(3, 2), solution(4, 3)
    cross = np.eye(8, 9) + 0.02*(rng.normal(size=(8, 9)) + 1j*rng.normal(size=(8, 9)))
    monkeypatch.setattr(gto, "intor_cross", lambda *args: cross)
    actual = left.overlap(right)
    right.accelerate = False
    np.testing.assert_allclose(actual, left.overlap(right), rtol=0, atol=2e-12)
