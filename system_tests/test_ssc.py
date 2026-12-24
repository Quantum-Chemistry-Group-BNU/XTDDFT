"""Independent spin-resolved two-particle-density checks for molecular SSC."""

from itertools import product
from math import comb

import numpy as np
import pytest
from pyscf import dft, fci, gto, scf
from pyscf.data import nist

from XTDDFT.XTDDFT.ssc import SSC
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.fixture(scope="module")
def reference():
    xyz = [(0,0,0), (1.4,.1,0), (0,2,.1), (1.8,2.2,.4),
           (.3,.4,2), (2.2,0,2.2), (.1,2.2,2.2), (1.6,2,2.4)]
    mol = gto.M(atom=[('H', r) for r in xyz], basis='sto-3g', spin=4, verbose=0)
    mf = dft.ROKS(mol, xc='bhandhlyp')
    mf.grids.level = 1
    mf.kernel()
    assert mf.converged
    return mf


def _fci_tensor(mf, td=None, root=0):
    """Build the projected state in PySCF FCI space without SSC block coefficients."""
    mo = mf.mo_coeff
    m = mo.shape[1]
    na, nb = mf.nelec
    n = na - nb
    c, o, v = range(nb), range(nb, na), range(na, m)
    ref = np.zeros((comb(m, na), comb(m, nb)))
    ref[0, 0] = 1.

    def excite(i, a, spin):
        des = (fci.addons.des_a, fci.addons.des_b)[spin[0]]
        cre = (fci.addons.cre_a, fci.addons.cre_b)[spin[1]]
        reduced = na - (spin[0] == 0), nb - (spin[0] == 1)
        return cre(des(ref, m, (na, nb), i), m, reduced, a)

    # 直接用 S² 的谱投影。对角 OO 必须先按无迹系数组合，不能逐项归一化。
    def project(x, s, higher):
        for j in higher:
            x = (j*(j+1)*x - fci.spin_op.contract_ss(x, m, nelec))/(j*(j+1)-s*(s+1))
        return x/np.linalg.norm(x)

    s = n/2
    nelec = na, nb
    if td is None:
        ci = ref
    elif isinstance(td, SF_TDA_up):
        s += 1
        nelec = na+1, nb-1
        ci = sum(x*excite(i,a,(1,0)) for x,(i,a) in zip(td.v[:,root], product(c,v)))
    elif isinstance(td, XTDA):
        z, co, ov, t = (b[0] for b in td._state_blocks(root))
        ci = np.zeros_like(ref)
        for i,a in product(c,v):
            alpha, beta = excite(i,a,(0,0)), excite(i,a,(1,1))
            ci += z[i,a-na]*(alpha+beta)/np.sqrt(2)
            ci += t[i,a-na]*project(beta-alpha, s, [s+1])
        for i,u in product(c,o):
            ci += co[i,u-nb]*excite(i,u,(1,1))
        for u,a in product(o,v):
            ci += ov[u-nb,a-na]*excite(u,a,(0,0))
    else:
        s -= 1
        nelec = na-1, nb+1
        ci = 0.
        for block, (holes, particles) in zip(td._state_analysis_blocks(root),
                                              [(c,v), (c,o), (o,v), (o,o)]):
            for x,(i,a) in zip(block.ravel(), product(holes, particles)):
                seed = excite(i,a,(0,1))
                ci += x*(seed if i == a else project(seed, s, [s+1, s+2]))
    np.testing.assert_allclose(np.linalg.norm(ci), 1., atol=1e-12)
    np.testing.assert_allclose(fci.spin_op.contract_ss(ci, m, nelec), s*(s+1)*ci, atol=1e-11)
    _, (aa, ab, bb) = fci.direct_spin1.make_rdm12s(ci, m, nelec)
    # F 的同自旋权重为 +1/2。异自旋同时计入直接项和交换翻转项。
    rho = (aa+bb)/4 - (ab-ab.transpose(0,3,2,1))/2
    ao = np.einsum('pqrs,ip,jq,kr,ls->ijkl', rho, mo, mo, mo, mo, optimize=True)
    ao += ao.swapaxes(0,1).copy()
    ao += ao.swapaxes(2,3).copy()
    raw = mf.mol.intor("int2e_ip1ip2", comp=9)
    w = np.einsum('xijkl,ijkl->x', raw, ao).reshape(3,3)
    w = (w+w.T)/2 - np.eye(3)*w.trace()/3
    return w*(nist.G_ELECTRON*nist.ALPHA/2)**2*nist.HARTREE2WAVENUMBER/(s*(2*s-1))


@pytest.mark.parametrize('solver', [None, XTDA, SF_TDA_up, XSF_TDA_down])
def test_ssc_against_fci(reference, solver):
    td = None
    if solver is not None:
        td = solver(reference, method=0, davidson=False)
        td.kernel(nstates=2)
    driver = SSC(reference if td is None else td)
    tensor = driver.kernel()
    np.testing.assert_array_equal(driver.states, [0] if td is None else [1, 2])
    for i, t in enumerate(tensor):
        mf = reference if td is None else td.mf
        np.testing.assert_allclose(t, _fci_tensor(mf, td, i), atol=1e-10, rtol=0)
        d, e, axes = driver.D[i], driver.E[i], driver.axes[i]
        np.testing.assert_allclose(np.linalg.det(axes), 1., atol=1e-12)
        np.testing.assert_allclose(axes.T @ t @ axes, np.diag([e-d/3, -e-d/3, 2*d/3]), atol=1e-12)
        assert abs(e) <= abs(d)/3 + 1e-12
    if td is not None:
        td.v = td.v.astype(complex)*np.exp(.7j)
        np.testing.assert_allclose(driver.kernel(state=2), tensor[1:], atol=1e-12)
        np.testing.assert_array_equal(driver.states, [2])
        with pytest.raises(ValueError):
            driver.kernel(state=0)


def test_ssc_projected_mixed_roots(reference):
    # 混合所有组态，覆盖 CV(1) 的相对相位及 XSF 共空穴、共粒子与对角 OO 的干涉。
    for solver in (XTDA, XSF_TDA_down):
        td = solver(reference, method=0, davidson=False)
        td.kernel(nstates=1)
        x = np.random.default_rng(73).normal(size=td.v.shape)
        td.v = x/np.linalg.norm(x)
        np.testing.assert_allclose(SSC(td).kernel()[0], _fci_tensor(td.mf, td), atol=1e-10, rtol=0)


@pytest.mark.parametrize('solver', [XTDA, XSF_TDA_down])
def test_ssc_half_integer_davidson(solver):
    mol = gto.M(atom=[('H', (i, .1*(i%2), .2*(i%3))) for i in range(7)],
                basis='sto-3g', spin=5, verbose=0)
    mf = scf.ROHF(mol).run()
    td = solver(mf, method=0, davidson=True, davidson_verbose=False)
    td.kernel(nstates=1)
    driver = SSC(td)
    np.testing.assert_allclose(driver.kernel()[0], _fci_tensor(td.mf, td), atol=1e-10, rtol=0)
    td.converged = np.array([False])
    with pytest.raises(RuntimeError, match="did not converge"):
        driver.kernel()
    assert driver.tensor is None


def test_ssc_axial_triplet():
    # 线性 O2 的主轴应沿分子轴。打乱 MO 次序后单占密度不变。
    mol = gto.M(atom='O 0 0 0; O 0 0 1.2', basis='sto-3g', spin=2, verbose=0)
    mf = scf.ROHF(mol).run()
    driver = SSC(mf)
    tensor = driver.kernel()
    assert abs(driver.D[0]) > 1e-4
    np.testing.assert_allclose(driver.E, 0., atol=1e-9)
    np.testing.assert_allclose(abs(driver.axes[0, :, 2]), [0., 0., 1.], atol=1e-9)
    mf.mo_coeff = mf.mo_coeff[:, ::-1]
    mf.mo_occ = mf.mo_occ[::-1]
    np.testing.assert_allclose(SSC(mf).kernel(state=0), tensor, atol=1e-12)


@pytest.mark.parametrize('atom, spin', [('O 0 0 0; O 0 0 1.2', 2), ('N 0 0 0', 3)])
def test_ssc_low_spin_and_validation(reference, monkeypatch, atom, spin):
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    mf = scf.ROHF(mol).run()
    td = XSF_TDA_down(mf, method=0, davidson=False)
    td.kernel(nstates=1)
    monkeypatch.setattr('XTDDFT.XTDDFT.ssc.ssc.jk.get_jk', lambda *a, **k: pytest.fail("unexpected JK"))
    driver = SSC(td)
    np.testing.assert_array_equal(driver.kernel(), np.zeros((1, 3, 3)))
    assert driver.S == spin/2-1 and np.isnan(driver.axes).all()
    td.re = False
    with pytest.raises(NotImplementedError, match="remove=True"):
        driver.kernel()
    with pytest.raises(RuntimeError, match="kernel"):
        SSC(XTDA(reference)).kernel()
    with pytest.raises(NotImplementedError, match="restricted"):
        SSC(reference.to_uks()).kernel()
