"""Regression against fixed-grid H4 spin-adapted determinant overlaps."""

import numpy as np
import pytest
from pyscf import dft, gto, lib, scf

from XTDDFT.XTDDFT import xsf_tda_down
from XTDDFT.XTDDFT.nac import nac_roks_xsf
from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


@pytest.fixture
def mol():
    return gto.M(
        atom=[("H", (0, 0, 0)), ("H", (0, 0, 1.1)),
              ("H", (0.1, 0.2, 3.2)), ("H", (-0.1, 0.7, 5.7))],
        unit="Bohr", basis="sto-3g", spin=2, verbose=0,
    )


def test_b88_shift_small_gradient_hessian():
    from XTDDFT.utils.hxc_part import _b88_delta

    eta = 5e-9
    rho = np.zeros((2, 4, 2))
    rho[:, 0] = [[1.1e-9, 5.2e-10], [8e-10, 2.1e-10]]
    rho[:, 1, 1] = [0.7 * eta, -0.5 * eta]
    v, f = _b88_delta(rho, eta, 2)
    np.testing.assert_array_equal(v[..., 0], 0)
    # Density, parallel and perpendicular changes. At g=0 use p^(4/3) as the scale.
    for component in (0, 1, 2):
        step = np.zeros_like(rho)
        step[:, component] = rho[:, 0] if component == 0 else np.maximum(
            abs(rho[:, 1]), rho[:, 0] ** (4 / 3))
        step *= 1e-5
        diff = _b88_delta(rho + step, eta, 1)[0] - _b88_delta(rho - step, eta, 1)[0]
        np.testing.assert_allclose(diff / 2, np.einsum("axbyg,byg->axg", f, step),
                                   atol=2e-15, rtol=2e-7)


@pytest.fixture
def serial_fock():
    # The zero-shift checks require bitwise equality across repeated Fock builds.
    with lib.with_omp_threads(1):
        yield


def test_fock_grad_shift_default_and_davidson(mol, serial_fock):
    mf = dft.ROKS(mol, xc="BLYP")
    mf.grids.level = 0
    mf.run(conv_tol=1e-12)
    ref = XSF_TDA_down(mf, method=0, davidson=False)
    ref.kernel(nstates=3)
    assert ref.fock_grad_shift == ref.mcol_grad_shift == 0
    for eta in (0.0, 5e-10, 5e-9):
        td = XSF_TDA_down(mf, method=0, davidson=False, fock_grad_shift=eta)
        td.kernel(nstates=3)
        if eta == 0:
            np.testing.assert_array_equal(td.A, ref.A)
        else:
            assert np.max(abs(td.e - ref.e)) > 1e-9
        # Rebuilding the Davidson operator must not accumulate the Fock shift.
        for _ in range(2):
            vind, diag = td.gen_tda_operation_sf(fglobal=td.fglobal)
            np.testing.assert_allclose(vind(np.eye(diag.size)), td.A.T, atol=1e-11, rtol=0)
    for bad in (-1, np.nan, np.inf, True, "1"):
        with pytest.raises(ValueError, match="fock_grad_shift"):
            XSF_TDA_down(mf, method=0, fock_grad_shift=bad)
    with pytest.raises(ValueError, match="fock_grad_shift"):
        XSF_TDA_down(mf, method=2, fock_grad_shift=5e-9)


def test_mcol_and_fock_shifts_are_independent(mol, serial_fock):
    pytest.importorskip("mcfun")
    mf = dft.ROKS(mol, xc="BLYP")
    mf.grids.level = 0
    mf.run(conv_tol=1e-12)

    def matrix(method, **shifts):
        td = XSF_TDA_down(mf, method=method, SA=3, collinear_samples=4,
                          davidson=False, **shifts)
        td.kernel(nstates=3)
        vind, diag = td.gen_tda_operation_sf(fglobal=td.fglobal)
        np.testing.assert_allclose(vind(np.eye(diag.size)), td.A.T, atol=1e-11, rtol=0)
        return td.A

    fock, mcol = 5e-9, 5e-10
    base = matrix(1)
    np.testing.assert_array_equal(base, matrix(1, fock_grad_shift=0, mcol_grad_shift=0))
    kernel_only = matrix(1, mcol_grad_shift=mcol)
    fock_only = matrix(1, fock_grad_shift=fock)
    both = matrix(1, fock_grad_shift=fock, mcol_grad_shift=mcol)
    alda0_fock = matrix(0, fock_grad_shift=fock)
    np.testing.assert_array_equal(alda0_fock, matrix(0, fock_grad_shift=fock, mcol_grad_shift=mcol))
    delta = alda0_fock - matrix(0)
    assert np.max(abs(delta)) > 1e-9
    assert np.max(abs(kernel_only - base)) > 1e-9
    np.testing.assert_allclose(fock_only - base, delta, atol=1e-11, rtol=0)
    np.testing.assert_allclose(both - kernel_only, delta, atol=1e-11, rtol=0)


@pytest.mark.parametrize("method, sa, eta, mcol", [
    (0, 3, 5e-9, 0), (0, 3, 1e-3, 0), (0, 0, 1e-3, 0),
    (1, 3, 1e-3, 0), (1, 3, 1e-3, 2e-4),
])
def test_fock_grad_shift_fixed_grid_derivatives(mol, method, sa, eta, mcol):
    if method == 1:
        pytest.importorskip("mcfun")
    from XTDDFT.XTDDFT.optimize.MECI import _build_solver_copy
    from XTDDFT.XTDDFT.nac.nac import align_amplitudes, align_mos, mo_overlap

    # Amplify the shift on this compact basis so missing derivative terms stand out.
    mf = dft.ROKS(mol, xc="BLYP")
    mf.grids.level = 0
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    td = XSF_TDA_down(mf, method=method, SA=sa, davidson=False, collinear_samples=4,
                      fock_grad_shift=eta, mcol_grad_shift=mcol)
    td.kernel(nstates=4)
    gamma = td.transition_density_matrix(state_f=1, state_i=2)

    def displaced(h):
        xyz = mol.atom_coords()
        xyz[2, 2] += h
        moved = dft.ROKS(mol.set_geom_(xyz, unit="Bohr", inplace=False), xc=mf.xc)
        moved.small_rho_cutoff = 0
        moved.grids.coords, moved.grids.weights = mf.grids.coords, mf.grids.weights
        moved.run(dm0=mf.make_rdm1(), conv_tol=1e-14, conv_tol_grad=1e-11)
        assert moved.converged
        moved = align_mos(mf, moved)
        other, options = _build_solver_copy(td, moved, td.nstates)
        assert other.fock_grad_shift == eta
        assert other.mcol_grad_shift == mcol
        other.kernel(**options)
        v = align_amplitudes(td.v, other.v)
        overlap = np.sum(gamma * mo_overlap(mf, moved)) + td.v[:, 0] @ v[:, 1]
        return np.array([moved.e_tot + other.e[1], overlap])

    h = 1e-4
    fd = (displaced(h) - displaced(-h)) / (2 * h)
    gradient = td.nuc_grad_method(state=2).kernel()[2, 2]
    nac = AnalyticNAC(td, (1, 2)).kernel()[1, 2][2, 2]
    np.testing.assert_allclose([gradient, nac], fd, atol=2e-7, rtol=0)


def test_mcol_uses_unshifted_density_and_gradients(mol, monkeypatch):
    mcfun = pytest.importorskip("mcfun")
    mf = dft.ROKS(mol, xc="pbe")
    mf.grids.level = 0
    mf.run(conv_tol=1e-12)
    assert mf.converged
    ao = mf._numint.eval_ao(mol, mf.grids.coords, deriv=1)
    alpha, beta = [mf._numint.eval_rho(mol, ao, dm, xctype="GGA") for dm in mf.make_rdm1()]
    expected = np.stack((alpha + beta, alpha - beta))

    inputs = []
    evaluate = mcfun.eval_xc_eff_sf

    def record(fn, rho, *args, **kwargs):
        inputs.append(rho.copy())
        return evaluate(fn, rho, *args, **kwargs)

    def check_inputs():
        np.testing.assert_allclose(np.concatenate(inputs, axis=-1), expected, atol=1e-14, rtol=0)
        inputs.clear()

    monkeypatch.setattr(mcfun, "eval_xc_eff_sf", record)
    td = XSF_TDA_down(mf, method=1, SA=3, collinear_samples=4, davidson=False)
    td.kernel(nstates=3)
    check_inputs()
    td.nuc_grad_method().kernel()
    check_inputs()
    AnalyticNAC(td, (1, 2)).kernel()
    check_inputs()


@pytest.mark.parametrize("xc, method, expected", [
    ("lda,vwn", 0, (0.0872929643, 3.5014627089, 0.4613161094)),
    (None, 2, (0.1338951429, 0.7144728691, 0.2446569309)),
])
def test_xsf_analytic_nac_against_cross_geometry_overlaps(mol, xc, method, expected):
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


def test_xsf_sa0_skips_finite_spin_correction(mol, monkeypatch):
    mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert mf.converged

    def unexpected_correction(*args, **kwargs):
        pytest.fail("SA=0 should skip finite-spin correction work")

    monkeypatch.setattr(xsf_tda_down, "_make_rohf_reference_mf", unexpected_correction)
    monkeypatch.setattr(xsf_tda_down, "_ao2mo_full_gamma", unexpected_correction)
    monkeypatch.setattr(xsf_tda_down, "_get_hf_mo_fock", unexpected_correction)
    monkeypatch.setattr(xsf_tda_down.XSF_TDA_down, "_get_hf_fock_mo", unexpected_correction)
    td = XSF_TDA_down(mf, method=2, SA=0, davidson=False, davidson_verbose=False)
    td.kernel(nstates=6, fglobal=0.79)

    np.testing.assert_array_equal(td.A, td.sf_tda_A)
    vind, _ = td.gen_tda_operation_sf(fglobal=td.fglobal)
    np.testing.assert_allclose(vind(np.eye(len(td.A))), td.A.T, atol=1e-12, rtol=0)
    coupling = AnalyticNAC(td, (2, 3)).kernel()[2, 3]
    assert coupling.shape == (mol.natm, 3)
    assert np.isfinite(coupling).all()


def _full_ao_alda0_response(ni, mf, dms, hermi, vxc, max_memory):
    """使用原始 AO 导数独立构造参考核与响应，避免两次调用同一标量路径。"""
    from pyscf.dft import numint
    from XTDDFT.utils import hxc_part as hxc

    mol, grids = mf.mol, mf.grids
    xctype = ni._xc_type(mf.xc)
    dm0 = hxc._make_reference_dm(mf, hxc.mf_info(mf)[1])
    ground = ni._gen_rho_evaluator(mol, dm0, hermi=0, with_lapl=False)[0]
    trial = ni._gen_rho_evaluator(mol, dms, hermi, False, grids)[0]
    deriv = int(xctype != "LDA")
    ref = np.zeros_like(dms)
    start = 0
    for ao, mask, weight, _ in ni.block_loop(mol, grids, mol.nao, deriv, max_memory):
        ra, rb = (ground(i, ao, mask, xctype) for i in range(2))
        rho, _ = hxc._alda0_rho_and_denom(np, ra, rb, xctype)
        kernel = hxc.AldA0(ni, mf, rho, weight, xctype)
        # 省去 AO 导数可能改变网格分块，按全局格点偏移核对带权核，避免依赖块边界。
        np.testing.assert_allclose(vxc[start:start + weight.size], kernel, rtol=0, atol=1e-10)
        start += weight.size
        for i in range(len(dms)):
            tr = trial(i, ao, mask, xctype)
            if xctype == "LDA":
                ref[i] += ao.T @ numint._scale_ao(ao, tr * kernel)
            else:
                # 原 GGA/MGGA 公式对称化前取半权重，ALDA0 的梯度和 tau 权重为零。
                wv = np.zeros_like(tr)
                wv[0] = 0.5 * tr[0] * kernel
                mat = ao[0].T @ numint._scale_ao(ao, wv[:4])
                ref[i] += mat + mat.T
    assert start == vxc.size > 0
    return ref


@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
@pytest.mark.parametrize("xc", ["svwn", "pbe0", "tpss", "hse06"])
@pytest.mark.parametrize("fitted", [False, True])
def test_alda0_density_only_matches_full_ao(reference, xc, fitted):
    from unittest.mock import patch
    from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
    from XTDDFT.utils import hxc_part as hxc

    mol = gto.M(atom="C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65",
                spin=2, basis="sto-3g", verbose=0)
    mf = reference(mol, xc=xc)
    if fitted:
        mf = mf.density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    assert mf.converged
    for solver in (XSF_TDA_down, SF_TDA_up):
        td = solver(mf, method=0, davidson=True, davidson_verbose=False)
        with patch.object(hxc, "_iter_block_data", wraps=hxc._iter_block_data) as blocks:
            vind, hdiag = td.gen_tda_operation_sf()
            trials = np.random.default_rng(73).normal(size=(3, hdiag.size))
            actual = vind(trials)
        with patch.object(hxc, "_make_response_vxc", _full_ao_alda0_response):
            expected = vind(trials)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        # 数值相同无法证明省掉了求导，分别检查参考核与算符响应两次 AO 求值的阶数。
        assert [call.args[2] for call in blocks.call_args_list] == [0, 0]
        assert td.A is None


def test_xsf_davidson_df_low_rank_delta_a_matches_native_jk(mol, monkeypatch):
    mf = dft.ROKS(mol, xc="PBE0").density_fit()
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    assert mf.converged
    td = XSF_TDA_down(mf, method=0, SA=3, davidson=True, davidson_verbose=False)
    with monkeypatch.context() as patch:
        patch.setattr(xsf_tda_down, "_df_delta_a_response", lambda *args: None)
        native, hdiag = td.gen_tda_operation_sf()
        trials = np.random.default_rng(82).normal(size=(4, hdiag.size))
        reference = native(trials)

    with monkeypatch.context() as patch:
        patch.setattr(td, "_apply_delta_a_jk_response_blocks",
                      lambda *args: pytest.fail("DF Delta-A should use the occupied factors"))
        optimized, _ = td.gen_tda_operation_sf()
        np.testing.assert_allclose(optimized(trials), reference, atol=1e-10, rtol=0)

    td.delta_a_jk_batch_size = 2
    fallback, _ = td.gen_tda_operation_sf()
    np.testing.assert_allclose(fallback(trials), reference, atol=1e-10, rtol=0)
    assert td.A is None
