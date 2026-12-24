"""Check ZFS against explicit M-basis elements and an independent SI rotation."""

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from XTDDFT.XTDDFT.soc import SOCSI
from XTDDFT.XTDDFT.ssc import SSC, ZFS
from XTDDFT.XTDDFT.ssc.zfs import _project_tensor


def _spin_block(S, d):
    # 直接用 ΔM = 0, 1, 2 的解析矩阵元，独立检查升降算符方向和非对角因子。
    m = np.arange(-S, S+1)
    a = np.sqrt(S*(S+1)-m[:-1]*(m[:-1]+1))
    diag = (3*m*m-S*(S+1))*d[2,2]/2
    first = a*(2*m[:-1]+1)*(d[0,2]-1j*d[1,2])/2
    second = a[:-1]*a[1:]*(d[0,0]-d[1,1]-2j*d[0,1])/4
    lower = np.diag(first, -1)
    if S >= 1:
        lower += np.diag(second, -2)
    return np.diag(diag) + lower + lower.conj().T


@pytest.mark.parametrize('S', [1, 1.5, 2, 2.5, 3])
def test_zfs_complex_projection(S):
    d = np.array([[.3, -.18, .21], [-.18, -.1, .07], [.21, .07, -.2]])
    energies, v = np.linalg.eigh(_spin_block(S, d))
    # 投影非酉且各列带相位。极分解应去掉正定缩放，并保留简并子空间。
    v = np.linspace(.8, 1., len(v))[:, None] * v * np.exp(1j*np.arange(len(v)))
    tensor, residual = _project_tensor(S, energies+12., v)
    np.testing.assert_allclose(tensor, d, atol=1e-13, rtol=0)
    assert residual < 1e-12


def test_zfs_projection_limits():
    # S=2 的纯四阶项与单位阵、二阶项均正交，不能强行吸收到 D 中。
    fourth = np.array([1., -4., 6., -4., 1.])
    tensor, residual = _project_tensor(2, fourth, np.eye(5))
    np.testing.assert_allclose(tensor, 0., atol=1e-14)
    assert residual == pytest.approx(np.linalg.norm(fourth))
    with pytest.raises(ValueError, match='Singular'):
        _project_tensor(1, np.zeros(3), np.diag([1., 1., 0.]))
    with pytest.warns(RuntimeWarning, match='Strong mixing'):
        _project_tensor(1, np.zeros(3), np.diag([1., 1., .6]))


@pytest.fixture(scope='module')
def hydrogen():
    xyz = [(0,0,0), (1.4,.1,0), (0,2,.1), (1.8,2.2,.4),
           (.3,.4,2), (2.2,0,2.2), (.1,2.2,2.2), (1.6,2,2.4)]
    mol = gto.M(atom=[('H', r) for r in xyz], basis='sto-3g', spin=4, verbose=0)
    mf = dft.ROKS(mol, xc='bhandhlyp')
    mf.grids.level = 1
    mf.kernel()
    assert mf.converged
    soc = SOCSI(mf, nstates=(2, 2, 2), cal_osc=False, davidson=False, backend='cpu')
    soc.kernel(printnum=0)
    return soc


def test_zfs_all_blocks(hydrogen):
    soc = hydrogen
    si = soc.mysi
    saved = si.heff.copy()
    zfs = ZFS(soc)
    zfs.kernel(ssc='all', include_soc=False)
    expected = np.zeros_like(si.heff)
    for obj, gs in [(soc.mf, 1), (soc.xsf, 0), (soc.xtda, 0), (soc.sf, 0)]:
        driver = SSC(obj)
        tensors = driver.kernel()
        s = driver.S
        for root, d in enumerate(tensors):
            pos = [si.cal_hso_pos(s, m, root, gs, s, m, root, gs)[0]
                   for m in np.arange(-s, s+1)]
            expected[np.ix_(pos, pos)] = _spin_block(s, d)
            got = zfs.project(si.S2str[s, gs], int(driver.states[root]))
            np.testing.assert_allclose(got, d, atol=2e-9, rtol=0)
            np.testing.assert_allclose(zfs.weights, 1., atol=1e-10)
    np.testing.assert_allclose(zfs.hss*nist.HARTREE2WAVENUMBER, expected, atol=1e-13)
    zfs.kernel('|So>', state=2, ssc='all')
    mixed = np.diag(soc.eso) + soc.vso.conj().T @ zfs.hss @ soc.vso
    np.testing.assert_allclose(zfs.e, np.linalg.eigvalsh(mixed), atol=2e-14, rtol=0)
    np.testing.assert_allclose(zfs.heff, zfs.heff.conj().T, atol=1e-14)
    np.testing.assert_array_equal(si.heff, saved)
    assert zfs.S == 2 and zfs.levels.shape == (5,)
    assert zfs.project('|S+>', 2).shape == (3, 3)
    assert zfs.S == 3 and zfs.levels.shape == (7,)


def test_zfs_selected_state_and_validation(hydrogen):
    zfs = ZFS(hydrogen)
    with pytest.raises(RuntimeError, match='SOCSI.kernel'):
        ZFS(SOCSI(hydrogen.mf)).kernel()
    for label, td in [('|S->', hydrogen.xsf), ('|So>', hydrogen.xtda), ('|S+>', hydrogen.sf)]:
        tensor = zfs.kernel(label, 2, include_soc=False)
        np.testing.assert_allclose(tensor, SSC(td).kernel(state=2)[0], atol=2e-9)
        with pytest.raises(ValueError, match='another root'):
            zfs.project(label, 1)
    with pytest.raises(ValueError, match='Only 2'):
        zfs.kernel('|So>', 3)
    assert zfs.tensor is None and zfs.e is None
    with pytest.raises(ValueError, match='at least one'):
        zfs.kernel(include_soc=False, ssc=None)
    with pytest.raises(ValueError, match='state=0'):
        zfs.kernel(state=1)


def test_zfs_oxygen():
    # 斜放 O2 可检测 y 分量符号及 xz、yz 等非对角分量的相对相位。
    axis = np.array([1., 2., 2.])/3
    mol = gto.M(atom=[('O', (0,0,0)), ('O', 1.2*axis)], spin=2, basis='sto-3g', verbose=0)
    mf = scf.sfx2c(dft.ROKS(mol))
    mf.xc = 'bhandhlyp'
    mf.grids.level = 1
    mf.kernel()
    soc = SOCSI(mf, nstates=(8, 8, 4), cal_osc=False, davidson=False, backend='cpu')
    soc.kernel(printnum=0)
    zfs = ZFS(soc)
    zfs.kernel(ssc=None)
    np.testing.assert_array_equal(zfs.e, soc.eso)
    d_soc = zfs.D
    zfs.kernel()
    assert zfs.D > d_soc > 0 and abs(zfs.E) < 2e-5
    np.testing.assert_allclose(abs(zfs.axes[:, 2] @ axis), 1., atol=1e-8, rtol=0)
    np.testing.assert_allclose(zfs.levels, [0., zfs.D-abs(zfs.E), zfs.D+abs(zfs.E)], atol=1e-8)
    np.testing.assert_array_equal(zfs.kernel('|S->', state=1), np.zeros((3, 3)))
    assert zfs.S == 0 and np.isnan(zfs.axes).all()


def test_zfs_no_reference(hydrogen):
    soc = SOCSI(hydrogen.mf, nstates=(0, 1, 0), ngs=0, cal_osc=False, davidson=False)
    soc.kernel(printnum=0)
    zfs = ZFS(soc)
    with pytest.raises(ValueError, match='absent'):
        zfs.kernel()
    np.testing.assert_allclose(zfs.kernel('|So>'), SSC(soc.xtda).kernel()[0], atol=1e-9)


@pytest.fixture
def triplets(hydrogen):
    # 五重态参考向下翻转，三个三重态按 M 交错排列。
    soc = SOCSI(hydrogen.mf, nstates=(3, 0, 0), ngs=0, cal_osc=False,
                davidson=False, backend='cpu')
    soc.kernel(printnum=0)
    return soc


def test_zfs_uncoupled_degenerate_roots(triplets, monkeypatch):
    # 三个严格无耦合的根有相同的三条能级，每个本征向量应只属于其中一个根。
    triplets.xsf.e[:] = .1
    triplets.mysi.Omega = .1*np.eye(9)
    d = np.array([[-.3, -.08, -.72], [-.08, -.87, -.38], [-.72, -.38, 1.17]])

    def same_tensor(self, state=None):
        self.states = np.arange(1, 4)
        return np.repeat(d[None], 3, axis=0)

    monkeypatch.setattr(SSC, 'kernel', same_tensor)
    zfs = ZFS(triplets)
    zfs.kernel('|S->', ssc='all', include_soc=False)
    assert np.all(np.diff(zfs.e) >= 0)
    np.testing.assert_allclose(zfs.heff @ zfs.v, zfs.v*zfs.e, atol=1e-14, rtol=0)
    np.testing.assert_allclose(zfs.v.conj().T @ zfs.v, np.eye(9), atol=1e-13)
    root_weights = np.sum(abs(zfs.v.reshape(3, 3, 9))**2, axis=0)
    np.testing.assert_allclose(root_weights.max(axis=0), 1., atol=1e-13, rtol=0)
    for state in (1, 2, 3):
        np.testing.assert_allclose(zfs.project('|S->', state), d, atol=1e-10, rtol=0)
        np.testing.assert_allclose(zfs.weights, 1., atol=1e-13, rtol=0)

    # 联合对角化在 SOC 为零的极限也应恢复每个根的直接 SSC。
    triplets.mysi.heff = triplets.mysi.Omega.copy()
    zfs.kernel('|S->', ssc='all')
    for state in (1, 2, 3):
        np.testing.assert_allclose(zfs.project('|S->', state), d, atol=1e-10, rtol=0)
        np.testing.assert_allclose(zfs.weights, 1., atol=1e-13, rtol=0)


@pytest.mark.parametrize('rhombic', [0., .09])
def test_zfs_degenerate_si_basis(triplets, rhombic):
    # 在每个简并能级内独立变换电子根。按原始列权重排序会漏选磁子态。
    d = np.diag([-.2+rhombic, -.2-rhombic, .4])
    eig, vec = np.linalg.eigh(_spin_block(1, d))
    pair = np.array([[.8, .6j, 0], [.6j, .8, 0], [0, 0, 1]])
    rotations = [np.eye(3), pair, np.fft.fft(np.eye(3), norm='ortho')]
    v = np.hstack([np.kron(vec[:, i:i+1], u) for i, u in enumerate(rotations)])
    si = triplets.mysi
    si.eso = np.repeat(eig, 3)/nist.HARTREE2WAVENUMBER
    si.vso = v.copy()
    si.heff = (v*si.eso) @ v.conj().T
    zfs = ZFS(triplets)
    zfs.kernel('|S->', ssc=None)
    for state in (1, 2, 3, 1):
        np.testing.assert_allclose(zfs.project('|S->', state), d, atol=1e-13, rtol=0)
        np.testing.assert_allclose(zfs.levels, eig-eig[0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(zfs.weights, 1., atol=1e-13, rtol=0)
    np.testing.assert_array_equal(zfs.v, v)
    np.testing.assert_array_equal(si.vso, v)


def test_zfs_resolved_mixing(triplets):
    # 可分辨的两条近简并能级仍有真实混合，不能旋转成纯根或掩盖选态的不确定性。
    si = triplets.mysi
    si.eso = np.arange(9)*1e-9
    si.vso = np.eye(9, dtype=complex)
    a, b = np.sqrt([.5001, .4999])
    si.vso[:2, :2] = [[a, b], [-b, a]]
    si.heff = (si.vso*si.eso) @ si.vso.conj().T
    zfs = ZFS(triplets)
    with pytest.warns(RuntimeWarning, match='Strong mixing'):
        zfs.kernel('|S->', ssc=None)
    np.testing.assert_array_equal(zfs.indices, [0, 3, 6])
    np.testing.assert_allclose(zfs.weights, [.5001, 1., 1.], atol=1e-13, rtol=0)
