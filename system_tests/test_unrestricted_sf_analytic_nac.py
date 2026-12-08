"""USF-TDA NACs against signed cross-geometry determinant overlaps."""

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.nac import nac_uks_sf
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


@pytest.mark.parametrize("xc", ["HF", "LR_HF(0.33)", "SR_HF(0.33)", "0.25*HF"])
def test_pure_exchange_response_params_keep_rsh_coefficients(xc):
    from XTDDFT.utils.hxc_part import _xc_response_params

    mol = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
    mf = dft.UKS(mol, xc=xc)
    xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)
    assert xctype == "HF"
    assert hybrid is True
    assert (omega, alpha, hyb) == mf._numint.rsh_and_hybrid_coeff(xc, mol.spin)


_COORDS = np.array([
    [0.0, 0.0, 0.0], [0.0, 0.0, 1.1], [0.1, 0.2, 3.2], [-0.1, 0.3, 5.7],
])
_STEP = 2e-4


def _solve(solver, xc, method, davidson, fitted, shift=0.0, reference=None):
    """Solve one geometry on the reference grid for finite differences."""
    coords = _COORDS.copy()
    coords[2, 2] += shift
    mol = gto.M(
        atom=list(zip(["H"] * len(coords), coords)),
        basis="6-31g", unit="Bohr", spin=2, verbose=0,
    )
    mf = scf.UHF(mol) if xc is None else dft.UKS(mol, xc=xc)
    if fitted:
        mf = mf.density_fit(auxbasis="sto-3g")
    if xc is not None:
        mf.grids.level = 1
        if reference is not None:
            mf.grids.coords = reference.grids.coords.copy()
            mf.grids.weights = reference.grids.weights.copy()
        mf.small_rho_cutoff = 0
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    mf.max_cycle = 100
    mf.kernel(dm0=None if reference is None else reference.make_rdm1())
    assert mf.converged

    td = solver(
        mf, method=method, collinear_samples=8,
        davidson=davidson, davidson_verbose=False,
    )
    td.kernel(nstates=4)
    return td


def _configurations(td):
    """Spin-orbital configurations in the amplitude-matrix row-major order."""
    ctx = td.ctx
    occ_a = np.asarray(ctx.occidx_a).astype(int)
    occ_b = np.asarray(ctx.occidx_b).astype(int)
    vir_a = np.asarray(ctx.viridx_a).astype(int)
    vir_b = np.asarray(ctx.viridx_b).astype(int)
    if isinstance(td, XSF_TDA_down):
        # α 空穴先于 β 粒子，移除 α 占据 i 的相位为 (-1)^i。
        return [
            ((-1) ** hole, tuple(j for j in occ_a if j != i), (*occ_b, a))
            for hole, i in enumerate(occ_a) for a in vir_b
        ]
    # β 空穴先于 α 粒子，移除 β 占据 i 的相位为 (-1)^i。
    return [
        ((-1) ** hole, (*occ_a, a), tuple(j for j in occ_b if j != i))
        for hole, i in enumerate(occ_b) for a in vir_a
    ]


def _state_amplitudes(td):
    """Return SF amplitudes with one row per configuration and one column per root."""
    if isinstance(td, XSF_TDA_down):
        return np.stack([
            td._spinflip_amplitude_matrix_u(root).ravel() for root in range(len(td.e))
        ], axis=1)
    return np.stack([
        td._state_amplitude(root).ravel() for root in range(len(td.e))
    ], axis=1)


def _state_overlap(bra, ket):
    ao = gto.intor_cross("int1e_ovlp", bra.mol, ket.mol)
    mo = bra.mf.mo_coeff.swapaxes(-1, -2) @ ao @ ket.mf.mo_coeff
    configs = _configurations(bra)
    ci_overlap = np.array([
        [phase_l * phase_r * np.linalg.det(mo[0][np.ix_(alpha_l, alpha_r)])
         * np.linalg.det(mo[1][np.ix_(beta_l, beta_r)])
         for phase_r, alpha_r, beta_r in configs]
        for phase_l, alpha_l, beta_l in configs
    ])
    overlap = _state_amplitudes(bra).T @ ci_overlap @ _state_amplitudes(ket)
    # Full determinant overlaps account for phase changes of occupied MOs as well.
    assert np.min(np.abs(overlap.diagonal())) > 0.99
    return overlap * np.sign(overlap.diagonal())


@pytest.mark.parametrize("solver, xc, davidson, fitted", [
    (SF_TDA_up, "lda,vwn", False, False),
    (SF_TDA_up, "lda,vwn", True, False),
    (SF_TDA_up, "b3lyp", False, True),
    (SF_TDA_up, "b3lyp", True, False),
    (SF_TDA_up, None, False, False),
    (SF_TDA_up, "LR_HF(0.33)", False, True),
    (SF_TDA_up, "LR_HF(0.33)", True, True),
    (SF_TDA_up, None, False, True),
    (XSF_TDA_down, "lda,vwn", True, False),
    (XSF_TDA_down, "lda,vwn", False, True),
    (XSF_TDA_down, "b3lyp", True, True),
    (XSF_TDA_down, "b3lyp", False, False),
    (XSF_TDA_down, None, True, False),
    (XSF_TDA_down, "LR_HF(0.33)", True, True),
    (XSF_TDA_down, None, True, True),
])
def test_native_nac_matches_determinant_overlaps(solver, xc, davidson, fitted):
    td = _solve(solver, xc, method=0, davidson=davidson, fitted=fitted)
    plus = _solve(solver, xc, 0, davidson, fitted, _STEP, td.mf)
    minus = _solve(solver, xc, 0, davidson, fitted, -_STEP, td.mf)
    finite_difference = (_state_overlap(td, plus) - _state_overlap(td, minus)) / (2 * _STEP)

    pairs = [(1, 2), (1, 3), (2, 3), (3, 4)]
    result = AnalyticNAC(td, pairs + [(0, 1), (1, 1), (4, 3)]).kernel()
    # The ±2e-4 central difference retains a small O(step^2) truncation error.
    for i, j in pairs:
        np.testing.assert_allclose(
            result[i, j][2, 2], finite_difference[i - 1, j - 1], atol=5e-5, rtol=0,
        )
    np.testing.assert_array_equal(result[4, 3], -result[3, 4])
    np.testing.assert_array_equal(result[0, 1], np.zeros((td.mol.natm, 3)))
    np.testing.assert_array_equal(result[1, 1], np.zeros((td.mol.natm, 3)))


@pytest.mark.parametrize("solver, davidson", [
    (SF_TDA_up, False),
    (SF_TDA_up, True),
    (XSF_TDA_down, False),
    (XSF_TDA_down, True),
])
def test_native_mcol_gga_matches_determinant_overlaps(monkeypatch, solver, davidson):
    pytest.importorskip("mcfun")
    monkeypatch.setattr(nac_uks_sf, "_has_forge", lambda: False)
    xc = "b3lyp"
    td = _solve(solver, xc, method=1, davidson=davidson, fitted=False)
    plus = _solve(solver, xc, 1, davidson, False, _STEP, td.mf)
    minus = _solve(solver, xc, 1, davidson, False, -_STEP, td.mf)
    finite_difference = (_state_overlap(td, plus) - _state_overlap(td, minus)) / (2 * _STEP)

    pairs = [(1, 2), (1, 3), (2, 3), (3, 4)]
    result = AnalyticNAC(td, pairs + [(0, 1), (1, 1), (4, 3)]).kernel()
    for i, j in pairs:
        np.testing.assert_allclose(
            result[i, j][2, 2], finite_difference[i - 1, j - 1], atol=5e-5, rtol=0,
        )
    np.testing.assert_array_equal(result[4, 3], -result[3, 4])
    np.testing.assert_array_equal(result[0, 1], np.zeros((td.mol.natm, 3)))
    np.testing.assert_array_equal(result[1, 1], np.zeros((td.mol.natm, 3)))


def test_native_nac_rejects_linear_dependency_truncation(monkeypatch):
    td = _solve(SF_TDA_up, "lda,vwn", method=0, davidson=False, fitted=False)
    _, occ, coeff = nac_uks_sf.mf_info(td.mf)
    monkeypatch.setattr(
        nac_uks_sf, "mf_info", lambda mf: (None, occ, coeff[:, :, :-1]),
    )
    with pytest.raises(NotImplementedError, match="full-rank AO/MO spaces"):
        nac_uks_sf._native_couplings(None, td, np.array([[1, 2]]), td.e)


def test_analytic_nac_rejects_ri_j():
    td = _solve(SF_TDA_up, "b3lyp", method=0, davidson=False, fitted=True)
    td.mf.only_dfj = True
    with pytest.raises(NotImplementedError, match="RI-JK"):
        AnalyticNAC(td, [(1, 2)])


def test_forge_nac_reuses_directional_exchange_derivatives(monkeypatch):
    forge = pytest.importorskip("pyscf.nac.tduks_sf")
    td = _solve(SF_TDA_up, "PBE0", method=1, davidson=True, fitted=False)
    compute = forge.NonAdiabaticCouplings.get_k
    sizes = []

    def record(self, mol, dm, **kwargs):
        sizes.append(len(dm))
        return compute(self, mol, dm, **kwargs)

    monkeypatch.setattr(forge.NonAdiabaticCouplings, "get_k", record)
    pairs = [(1, 2), (1, 3), (2, 3)]
    batch = AnalyticNAC(td, pairs).kernel()
    batch_sizes = sizes.copy()
    sizes.clear()
    for pair in pairs:
        single = AnalyticNAC(td, pair).kernel()[pair]
        np.testing.assert_allclose(batch[pair], single, atol=1e-9, rtol=0)
    assert sum(batch_sizes) < sum(sizes)


@pytest.mark.parametrize("solver, xc, method", [
    (SF_TDA_up, "lda,vwn", 1),
    (XSF_TDA_down, "lda,vwn", 1),
    (SF_TDA_up, "pbe", 2),
    (XSF_TDA_down, "pbe", 2),
])
def test_native_path_matches_forge(monkeypatch, solver, xc, method):
    pytest.importorskip("pyscf.nac.tduks_sf")
    if method == 1:
        pytest.importorskip("mcfun")
    td = _solve(solver, xc, method, davidson=False, fitted=False)
    pairs = [(1, 2), (2, 1), (2, 3)]
    forge = AnalyticNAC(td, pairs).kernel()

    monkeypatch.setattr(nac_uks_sf, "_has_forge", lambda: False)
    native = AnalyticNAC(td, pairs).kernel()
    for pair in pairs:
        np.testing.assert_allclose(native[pair], forge[pair], atol=1e-8, rtol=0)
