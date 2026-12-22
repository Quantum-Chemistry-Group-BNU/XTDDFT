"""Single-GPU checks for blocked SOMF and spin-orbit state interaction."""

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.soc import SOCSI, x2c_somf as somf
from XTDDFT.utils.backend import asnumpy, backend, set_backend


pytestmark = pytest.mark.gpu


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("No CUDA device")
    pytest.importorskip("gpu4pyscf")
    previous = backend.mode
    try:
        yield cp
    finally:
        set_backend(previous)


@pytest.mark.parametrize("one_center", [True, False])
def test_gpu_somf_blocks(gpu, one_center):
    mol = gto.M(atom="O 0 0 0; H 0 0 1", basis="sto-3g", spin=1, verbose=0)
    x = rp = np.eye(mol.nao)
    dm = np.random.default_rng(12).normal(size=x.shape)
    p = somf.get_p(dm + dm.T, x, rp)
    k = somf.get_kint(mol)
    if one_center:
        ref = somf.get_fso2e_1c(k, mol, x, rp, *p)
    else:
        ref = somf.get_fso2e(k, x, rp, *p)
    # 小块强制把氧原子的 s、p 壳层拆开，检查同中心跨块累加。
    result = somf.get_fso2e_block_par(mol, x, rp, *map(gpu.asarray, p),
                                     nproc=1, max_block_ao=2, use_1c=one_center)
    np.testing.assert_allclose(result.get(), ref, atol=1e-12, rtol=0)


def test_gpu_soc_si(gpu):
    mol = gto.M(atom="N 0 0 0", spin=3, basis="6-31g", verbose=0)
    mf = scf.sfx2c(scf.ROHF(mol)).run()
    assert mf.converged
    # 固定无自旋轨道耦合的态和相位，直接比较矩阵元，避免简并本征矢的任意旋转。
    def solve(mode):
        si = SOCSI(mf, nstates=(2, 2, 2), davidson=False, backend=mode)
        si.kernel(printnum=0)
        return si

    set_backend("cpu")
    cpu, device = solve("cpu"), solve("gpu")
    for a, b in ((device.Vso_mo, cpu.Vso_mo), (device.mysi.heff, cpu.mysi.heff),
                 (device.mysi.dm, cpu.mysi.dm), (device.eso, cpu.eso)):
        np.testing.assert_allclose(asnumpy(a), b, atol=1e-12, rtol=0)


def test_gpu_soc_davidson(gpu):
    mol = gto.M(atom="C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65",
                spin=2, basis="sto-3g", verbose=0)
    set_backend("gpu")
    mf = dft.ROKS(mol, xc="HF").to_gpu()
    mf.grids.level = 0
    mf.run(conv_tol=1e-12)
    assert mf.converged
    options = dict(nstates=(2, 2, 2), davidson_verbose=False)
    device = SOCSI(mf, backend="gpu", davidson_backend="gpu", **options)
    device.kernel(printnum=0)
    set_backend("cpu")
    cpu = SOCSI(mf.to_cpu(), backend="cpu", **options)
    cpu.kernel(printnum=0)
    np.testing.assert_allclose(device.Vso.get(), cpu.Vso, atol=1e-12, rtol=0)
    np.testing.assert_allclose(device.eso, cpu.eso, atol=1e-7, rtol=0)
