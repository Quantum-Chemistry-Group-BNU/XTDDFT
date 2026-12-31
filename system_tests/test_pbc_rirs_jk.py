"""Gamma-point separable J/K and iterative periodic response."""

import numpy as np
import pytest
from pyscf.pbc import dft, gto, tools
from XTDDFT.utils.pbc_rirs_jk import install_pbc_rirs_jk
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.fixture(scope="module")
def cell():
    return gto.M(
        a=np.eye(3) * 4,
        atom="C 0.3 0.4 0.2",
        spin=2,
        basis="gth-szv",
        pseudo="gth-pade",
        mesh=[25] * 3,
        verbose=0,
    )


@pytest.mark.parametrize("omega", [0.0, -0.11])
@pytest.mark.parametrize("hermi", [0, 1])
def test_batched_jk(cell, omega, hermi):
    mf = dft.ROKS(cell, xc="pbe0")
    dm = np.random.default_rng(31).normal(size=(3, cell.nao, cell.nao))
    if hermi:
        dm += dm.transpose(0, 2, 1).copy()
    j, k = mf.with_df.get_jk(dm, hermi=hermi, omega=omega, exxdiv=None)
    ri = install_pbc_rirs_jk(mf)
    vj, vk = ri.get_jk(dm, hermi=hermi, omega=omega)
    np.testing.assert_allclose(vj, j, atol=1e-10)
    np.testing.assert_allclose(vk, k, atol=1e-10)
    s = mf.get_ovlp()
    k += tools.pbc.madelung(cell, np.zeros((1, 3)), omega=omega) * (s @ dm @ s)
    np.testing.assert_allclose(mf.get_k(dm=dm, hermi=hermi, omega=omega), k, atol=1e-10)
    with ri.range_coulomb(omega) as view:
        j0, k0 = view.get_jk(dm[0], hermi=hermi, with_j=False, exxdiv="ewald")
    assert j0 is None
    np.testing.assert_allclose(k0, k[0], atol=1e-10)
    j0, k0 = ri.get_jk(dm[0], hermi=hermi, omega=omega, with_k=False)
    assert k0 is None
    np.testing.assert_allclose(j0, j[0], atol=1e-10)


def test_implicit_cell_range(cell):
    ri = install_pbc_rirs_jk(dft.ROKS(cell))
    dm = np.eye(cell.nao)
    full = ri.get_jk(dm, exxdiv="ewald")
    short = ri.get_jk(dm, omega=-0.11, exxdiv="ewald")
    assert not np.allclose(short[1], full[1])
    with cell.with_range_coulomb(-0.11):
        np.testing.assert_allclose(ri.get_jk(dm, exxdiv="ewald"), short)
        np.testing.assert_allclose(ri.get_jk(dm, omega=0.0, exxdiv="ewald"), full)
    np.testing.assert_allclose(ri.get_jk(dm, exxdiv="ewald"), full)


@pytest.mark.parametrize("omega", [0.0, -0.11])
def test_gdf(cell, omega):
    mf = dft.ROKS(cell, xc="hse06").density_fit()
    dm = np.random.default_rng(7).normal(size=(2, cell.nao, cell.nao))
    ref = mf.with_df.get_jk(dm, hermi=0, omega=omega, exxdiv="ewald")
    ri = install_pbc_rirs_jk(mf)
    for actual, expected in zip(
        ri.get_jk(dm, hermi=0, omega=omega, exxdiv="ewald"), ref
    ):
        np.testing.assert_allclose(actual, expected, atol=2e-4)


def test_truncated_fit():
    cell = gto.M(
        a=np.eye(3) * 4,
        atom="C 0 0 0; C 1.3 0.5 0.9",
        basis="gth-szv",
        pseudo="gth-pade",
        mesh=[13] * 3,
        verbose=0,
    )
    mf = dft.RKS(cell)
    dm = np.random.default_rng(13).normal(size=(cell.nao, cell.nao))
    ref = np.asarray(mf.with_df.get_jk(dm, hermi=0))
    errors = []
    for ratio in (2, 4):
        ri = install_pbc_rirs_jk(mf, ratio=ratio)
        jk = np.asarray(ri.get_jk(dm, hermi=0))
        assert len(ri.x) == ratio * cell.nao
        errors.append(np.max(abs(jk - ref), axis=(1, 2)))
    assert np.all(errors[1] < 0.1 * errors[0])


@pytest.mark.gpu
def test_gpu_jk(cell):
    cp = pytest.importorskip("cupy")
    pytest.importorskip("gpu4pyscf")
    if not cp.is_available():
        pytest.skip("Requires a CUDA device")
    mf = dft.UKS(cell, xc="hse06").density_fit()
    gpu = mf.to_gpu()
    cpu_df = install_pbc_rirs_jk(mf)
    gpu_df = install_pbc_rirs_jk(gpu)
    dm = np.random.default_rng(17).normal(size=(2, cell.nao, cell.nao))
    for omega in (0.0, -0.11):
        ref = cpu_df.get_jk(dm, hermi=0, omega=omega, exxdiv="ewald")
        jk = gpu_df.get_jk(cp.asarray(dm), hermi=0, omega=omega, exxdiv="ewald")
        for actual, expected in zip(jk, ref):
            np.testing.assert_allclose(actual.get(), expected, atol=1e-9)


@pytest.fixture(scope="module")
def reference(cell):
    mf = dft.ROKS(cell, xc="hse06")
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize("solver", [XTDA, SF_TDA_up, XSF_TDA_down])
def test_periodic_response(reference, solver, monkeypatch):
    mf = reference.copy()
    ref = solver(mf, method=0, davidson=True).kernel(nstates=1)[0]
    mf._eri = None

    def unexpected(*args, **kwargs):
        pytest.fail("Native J/K or AO integral build called")

    monkeypatch.setattr(mf.with_df, "get_ao_eri", unexpected)
    monkeypatch.setattr(mf.with_df, "get_jk", unexpected)
    ri = install_pbc_rirs_jk(mf)
    result = solver(mf, method=0, davidson=True).kernel(nstates=1)[0]
    np.testing.assert_allclose(result, ref, atol=1e-5)
    assert -0.11 in ri.kernels
    assert ri._cderi is None


def test_reinstall_and_invalid_inputs(cell):
    mf = dft.ROKS(cell.copy())
    dm = np.eye(cell.nao)
    original = mf.with_df
    with pytest.raises(ValueError, match="ratio"):
        install_pbc_rirs_jk(mf, ratio=0)
    assert mf.with_df is original
    sparse = install_pbc_rirs_jk(mf, ratio=1)
    sparse.build()
    assert len(sparse.x) == cell.nao
    ri = install_pbc_rirs_jk(mf)
    assert ri._df is original
    with pytest.raises(NotImplementedError, match="Gamma"):
        ri.get_jk(dm, kpts_band=np.ones(3))
    with pytest.raises(NotImplementedError, match="exxdiv"):
        ri.get_jk(dm, exxdiv="vcut_sph")
    with pytest.raises(ValueError, match="dimensions"):
        ri.get_jk(dm[:-1])
    mf.cell.mesh = [15] * 3
    with pytest.raises(ValueError, match="Cell changed"):
        ri.get_jk(dm)
