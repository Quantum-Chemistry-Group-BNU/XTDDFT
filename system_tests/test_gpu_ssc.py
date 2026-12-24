"""Single-GPU SSC and ZFS checks against PySCF four-centre contractions."""

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.soc import SOCSI
from XTDDFT.XTDDFT.ssc import SSC, ZFS
from XTDDFT.XTDDFT.ssc.ssc import _make_rys, _quadratic, _r_action
from XTDDFT.XTDDFT.ssc.zfs import _eigh
from XTDDFT.utils.backend import backend, set_backend


pytestmark = pytest.mark.gpu


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip("Select one CUDA device")
    pytest.importorskip('gpu4pyscf')
    previous = backend.mode
    set_backend('cpu')
    try:
        yield cp
    finally:
        set_backend(previous)


def test_gpu_ssc_quadratic(gpu):
    mol = gto.M(atom='O 0 0 0; O .4 .7 1', basis='cc-pvdz', spin=2, verbose=0)
    rys = _make_rys(mol)
    x = np.random.default_rng(295).normal(size=(mol.nao, mol.nao))
    for dm in (x+x.T, x-x.T, x):
        expected = np.einsum('xij,ij->x', _r_action(mol, dm), dm).reshape(3, 3)
        actual = _quadratic(rys, gpu.asarray(dm))
        np.testing.assert_allclose(actual.get(), expected, atol=1e-8, rtol=1e-9)


def test_gpu_ssc_and_zfs(gpu):
    # 五重态参考的三个分支均有非零 SSC，固定同一组轨道和根来比较张量。
    xyz = [(0,0,0), (1.4,.1,0), (0,2,.1), (1.8,2.2,.4),
           (.3,.4,2), (2.2,0,2.2), (.1,2.2,2.2), (1.6,2,2.4)]
    mol = gto.M(atom=[('H', r) for r in xyz], basis='sto-3g', spin=4, verbose=0)
    mf = dft.ROKS(mol, xc='bhandhlyp')
    mf.grids.level = 1
    mf.kernel()
    assert mf.converged
    soc = SOCSI(mf, nstates=(2, 2, 2), davidson=False, cal_osc=False, backend='gpu')
    soc.kernel(printnum=0)
    host, device = ZFS(soc, backend='cpu'), ZFS(soc)
    assert device.backend == 'gpu'
    for z in (host, device):
        z.kernel(ssc='all')
    np.testing.assert_allclose(device.hss, host.hss, atol=1e-13, rtol=0)
    for block in ('|GS>', '|So>', '|S->', '|S+>'):
        np.testing.assert_allclose(device.project(block), host.project(block), atol=1e-8, rtol=0)

    set_backend('gpu')
    rng = np.random.default_rng(73)
    for td in (soc.xtda, soc.sf, soc.xsf):
        v = rng.normal(size=td.v.shape) + 1j*rng.normal(size=td.v.shape)
        td.v = gpu.asarray(v / np.linalg.norm(v, axis=0))
        driver = SSC(td)
        assert driver.backend == 'gpu'
        expected = SSC(td, backend='cpu').kernel(state=1)
        np.testing.assert_allclose(driver.kernel(state=1), expected, atol=2e-9, rtol=0)


def test_gpu_zfs_eigh(gpu):
    rng = np.random.default_rng(42)
    h = rng.normal(size=(300, 300)) + 1j*rng.normal(size=(300, 300))
    h += h.conj().T
    e, v = _eigh(h, 'gpu')
    assert isinstance(v, np.ndarray)
    assert np.linalg.norm(h@v - v*e) < 1e-9
