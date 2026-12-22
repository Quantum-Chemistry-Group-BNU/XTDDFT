"""Check GPU NACs against CPU results and central differences."""

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac import nac_roks_sc, nac_roks_sfu, nac_roks_xsf, nac_uks_sc, nac_uks_sf
from XTDDFT.XTDDFT.nac.MECI import MECI, _excited_overlap_matrix, _gradient_pair_scope
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.backend import asnumpy, backend, set_backend


pytestmark = pytest.mark.gpu
ATOM = "C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65"


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("No CUDA device")
    pytest.importorskip("gpu4pyscf")
    previous = backend.mode
    set_backend("gpu")
    try:
        yield cp
    finally:
        set_backend(previous)


def _cpu_reference(td, **options):
    # 固定参考轨道、积分网格与振幅相位，单独比较 CPU 和 GPU 的导数。
    cpu = td.mf.to_cpu()
    cpu.grids.coords = asnumpy(td.mf.grids.coords)
    cpu.grids.weights = asnumpy(td.mf.grids.weights)
    ref = type(td)(cpu, **options)
    ref.e, ref.v = asnumpy(td.e), asnumpy(td.v)
    ref.nstates, ref.converged = td.nstates, asnumpy(td.converged)
    if isinstance(td, XSF_TDA_down):
        ref.re, ref.foo, ref.fglobal = td.re, td.foo, td.fglobal
    return ref


@pytest.mark.parametrize("reference, solver, driver, method, xc", [
    (dft.ROKS, XTDA, nac_roks_sc, 0, "b3lyp"),
    (dft.ROKS, SF_TDA_up, nac_roks_sfu, 0, "pbe"),
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 1, "b3lyp"),
    (dft.UKS, XTDA, nac_uks_sc, 0, "cam-b3lyp"),
    (dft.UKS, SF_TDA_up, nac_uks_sf, 1, "pbe"),
    (dft.UKS, XSF_TDA_down, nac_uks_sf, 2, "lda,vwn"),
])
@pytest.mark.parametrize("fitted", [False, True], ids=["direct", "df"])
def test_gpu_analytic_nac(gpu, reference, solver, driver, method, xc, fitted):
    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc=xc).to_gpu()
    if fitted:
        mf = mf.density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    options = dict(method=method, davidson_verbose=False)
    if solver is not XTDA:
        options["collinear_samples"] = 12
    td = solver(mf, davidson_backend="gpu", **options)
    td.kernel(nstates=3)
    pairs = [(0, 1), (1, 2), (2, 1), (1, 1)]
    actual = driver.AnalyticNAC(td, pairs).kernel(use_etfs=fitted)
    np.testing.assert_array_equal(actual[2, 1], -actual[1, 2])
    np.testing.assert_array_equal(actual[1, 1], 0)

    set_backend("cpu")
    ref = _cpu_reference(td, **options)
    expected = driver.AnalyticNAC(ref, pairs[:2]).kernel(use_etfs=fitted)
    for pair, value in expected.items():
        np.testing.assert_allclose(actual[pair], value, atol=2e-7, rtol=2e-6)


def test_mcol_gpu_blocks(gpu):
    from gpu4pyscf.dft import numint

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0, max_memory=48000)
    mf = dft.ROKS(mol, xc="b3lyp").to_gpu()
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    td = XSF_TDA_down(mf, method=1, collinear_samples=12,
                      davidson_backend="gpu", davidson_verbose=False)
    td.kernel(nstates=3)
    pool = gpu.get_default_memory_pool()
    limit, default = pool.get_limit(), numint.MIN_BLK_SIZE
    results = []
    try:
        for mib, size in [(1840, 4096), (8192, 16384)]:
            # 仅限制本进程的池，不实际占满设备。
            budget = pool.used_bytes() + mib * 1024**2
            if (limit and limit < budget) or gpu.cuda.runtime.memGetInfo()[0] < 8 * 1024**3:
                pytest.skip("Requires 8 GiB of free GPU memory")
            pool.set_limit(size=budget)
            stats = {}
            with _gradient_pair_scope(td, (1, 2), xc_stats=stats) as gradients:
                assert td._meci_xc_blocks["blksize"] == size
                d = nac_roks_xsf.AnalyticNAC(td, [(1, 2)]).kernel()[1, 2]
                results.append(np.stack((*gradients, d)))
            assert stats["hits"] > 0 and numint.MIN_BLK_SIZE == default
    finally:
        pool.set_limit(size=limit)
    np.testing.assert_allclose(*results, atol=2e-8, rtol=2e-7)


@pytest.mark.slow
def test_gpu_nac_finite_difference(gpu):
    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="HF").to_gpu()
    mf.grids.level = 0
    mf.conv_tol_grad = 1e-8
    mf.run(conv_tol=1e-12, max_cycle=100)
    assert mf.converged
    td = XTDA(mf, davidson_backend="gpu", davidson_verbose=False)
    td.kernel(nstates=3)
    pairs = [(0, 1), (1, 2)]
    analytic = nac_roks_sc.AnalyticNAC(td, pairs).kernel()
    numeric = td.nac_method(pairs, step=1e-3).kernel()
    for pair in pairs:
        np.testing.assert_allclose(analytic[pair], numeric[pair], atol=5e-5, rtol=0)


@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
def test_gpu_meci(reference, gpu):
    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc="b3lyp").to_gpu().density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    td = XTDA(mf, davidson_backend="gpu", davidson_verbose=False)
    td.kernel(nstates=3)
    opt = MECI(td, buffer_states=1, switch_gap=1., max_steps=0)
    stats = {}
    with _gradient_pair_scope(td, (1, 2), xc_stats=stats) as gradients:
        coupling = opt._nac_cls(td, [(1, 2)]).kernel()[1, 2]
    assert stats["hits"] > 0 and not hasattr(td, "_meci_xc_blocks")

    set_backend("cpu")
    ref = _cpu_reference(td, davidson_verbose=False)
    with _gradient_pair_scope(ref, (1, 2), reuse_xc=False) as expected:
        np.testing.assert_allclose(gradients, expected, atol=2e-6, rtol=2e-6)
    driver = nac_roks_sc if reference is dft.ROKS else nac_uks_sc
    np.testing.assert_allclose(coupling, driver.AnalyticNAC(ref, [(1, 2)]).kernel()[1, 2],
                               atol=2e-7, rtol=2e-6)

    set_backend("gpu")
    opt.kernel()
    assert opt.history[0].bp_source == "analytic"
    coords = mol.atom_coords().ravel()
    coords[4] += 0.01
    moved = opt._solve_at_coords(coords, td.mf.make_rdm1(), (1, 2), 0.01)
    assert moved.mf._numint is not td.mf._numint
    assert np.all(abs(_excited_overlap_matrix(td, moved).diagonal()) > 0.95)


@pytest.mark.parametrize("reference, solver, driver, method, xc", [
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 0, "b3lyp"),
    (dft.UKS, XSF_TDA_down, nac_uks_sf, 0, "b3lyp"),
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 1, "b3lyp"),
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 1, "lda,vwn"),
    (dft.ROKS, SF_TDA_up, nac_roks_sfu, 1, "b3lyp"),
    (dft.UKS, SF_TDA_up, nac_uks_sf, 1, "b3lyp"),
    (dft.UKS, XSF_TDA_down, nac_uks_sf, 1, "b3lyp"),
    (dft.ROKS, XTDA, nac_roks_sc, 0, "b3lyp"),
    (dft.UKS, XTDA, nac_uks_sc, 0, "b3lyp"),
])
@pytest.mark.parametrize("fitted", [False, True], ids=["direct", "df"])
def test_gpu_joint_z(gpu, reference, solver, driver, method, xc, fitted, monkeypatch):
    from XTDDFT.utils import nac_tools

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc=xc).to_gpu()
    if fitted:
        mf = mf.density_fit()
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    options = {} if solver is XTDA else dict(collinear_samples=12 * method)
    td = solver(mf, method=method, davidson_backend="gpu", davidson_verbose=False, **options)
    td.kernel(nstates=3)
    driver = driver.AnalyticNAC
    with _gradient_pair_scope(td, (1, 2)) as gradients:
        d = driver(td, (1, 2)).kernel(use_etfs=bool(method))[1, 2]
    passes = []
    blocks = nac_tools._xc_grid_blocks

    def track(mf, coeff, occ, xc_cache, channel, *args, **kwargs):
        passes.append(channel)
        yield from blocks(mf, coeff, occ, xc_cache, channel, *args, **kwargs)

    monkeypatch.setattr(nac_tools, "_xc_grid_blocks", track)
    # 反序调用应交换两个梯度并反转 NAC 的符号。
    joint = driver(td, (2, 1)).kernel_with_gradients(use_etfs=bool(method))
    np.testing.assert_allclose(joint, (gradients[1], gradients[0], -d), atol=2e-8, rtol=2e-7)
    assert not hasattr(td, "_meci_xc_blocks")
    # 两个态的 LL、RR 与 NAC 的 LR 共用第一轮，三个 Z 共用第二轮。
    assert passes == ["spin_conserving" if solver is XTDA else "spin_flip", "longitudinal"]
    if solver is XSF_TDA_down and reference is dft.ROKS and method == 0:
        # 进入 GP 时应直接使用联合结果，不能再单独计算一次 NAC。
        monkeypatch.setattr(driver, "kernel", lambda self: pytest.fail("duplicate NAC"))
        opt = MECI(td, buffer_states=1, switch_gap=1., max_steps=0)
        opt.kernel()
        rec = opt.history[0]
        np.testing.assert_allclose([rec.g_low, rec.g_high], np.reshape(gradients, (2, -1)),
                                   atol=2e-8, rtol=2e-7)
        assert rec.bp_source == "analytic"
