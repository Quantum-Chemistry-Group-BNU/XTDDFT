"""在同一组实本征向量上比较带符号的直接响应和拉格朗日 NAC。"""

import numpy as np
import pytest
from pyscf import dft, gto, scf, symm

from XTDDFT.experiment.nac import DirectNAC
from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC
from XTDDFT.XTDDFT.nac.nac_uks_sf import AnalyticNAC as UnrestrictedNAC
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


@pytest.mark.parametrize("xc,method,etfs", [
    (None, 2, False), ("BLYP", 1, False), ("B3LYP", 0, True),
])
def test_direct_response(xc, method, etfs):
    mol = gto.M(atom="H 0 0 0; H 0 0 1.1; H .1 .2 3.2; H -.1 .7 5.7",
                unit="Bohr", basis="sto-3g", spin=2, verbose=0)
    mf = scf.ROHF(mol) if xc is None else dft.ROKS(mol, xc=xc)
    if xc:
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    td = XSF_TDA_down(mf, method=method, SA=3, collinear_samples=6,
                      davidson=False, davidson_verbose=False)
    td.kernel(nstates=8, fglobal=0.79, foo=0.72, remove=True)
    pairs = [(2, 3), (3, 4), (5, 6), (4, 3), (0, 1), (1, 1)]
    direct = DirectNAC(td, pairs)
    actual = direct.kernel(use_etfs=etfs)
    expected = AnalyticNAC(td, pairs).kernel(use_etfs=etfs)
    for pair in pairs:
        np.testing.assert_allclose(actual[pair], expected[pair], atol=2e-8, rtol=0)
    np.testing.assert_array_equal(actual[4, 3], -actual[3, 4])
    # 独立检查轨道正交性的一阶条件 (C^T S C)' = 0，含两侧 AO 导数。
    c = mf.mo_coeff
    s1 = mf.nuc_grad_method().get_ovlp(mol)
    for atom, (_, _, p, q) in enumerate(mol.aoslice_by_atom()):
        overlap = c.T @ mf.get_ovlp() @ direct.mo1[atom] + c[p:q].T @ s1[:, p:q] @ c
        np.testing.assert_allclose(overlap + overlap.swapaxes(1, 2), 0, atol=1e-12)
    if xc is None:
        # 来自项目中跨构型行列式重叠的独立基准，态相位任意。
        np.testing.assert_allclose([abs(actual[p][2, 2]) for p in pairs[:3]],
                                   [0.1338951429, 0.7144728691, 0.2446569309], atol=2e-6)


@pytest.mark.parametrize("xc,method,etfs", [
    (None, 2, False), ("lda,vwn", 1, False), ("BLYP", 1, False), ("B3LYP", 0, True),
])
def test_usf_direct_response(xc, method, etfs):
    """UKS/UHF 两套轨道分别响应，直接法与 Z 向量法共用同一组实本征向量。"""
    mol = gto.M(atom="H 0 0 0; H 0 0 1.1; H .1 .2 3.2; H -.1 .3 5.7",
                unit="Bohr", basis="6-31g", spin=2, verbose=0)
    mf = scf.UHF(mol) if xc is None else dft.UKS(mol, xc=xc)
    if xc:
        mf.grids.level = 1
        mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    td = XSF_TDA_down(mf, method=method, SA=0, collinear_samples=8,
                      davidson=False, davidson_verbose=False)
    td.kernel(nstates=4, remove=False)
    pairs = [(1, 2), (1, 3), (3, 4), (4, 3), (0, 1), (1, 1)]
    expected = UnrestrictedNAC(td, pairs).kernel(use_etfs=etfs)
    if xc == "BLYP":
        # 模拟 PySCF 对称性 UKS 返回的轨道元组，驱动不应改写参考对象。
        mf.mo_coeff = tuple(mf.mo_coeff)
    coeff = mf.mo_coeff
    direct = DirectNAC(td, pairs)
    actual = direct.kernel(use_etfs=etfs)
    assert mf.mo_coeff is coeff
    for pair in pairs:
        np.testing.assert_allclose(actual[pair], expected[pair], atol=5e-8, rtol=0)
    if xc == "lda,vwn":
        # 固定格点的跨构型行列式重叠基准，见 test_unrestricted_sf_analytic_nac.py。
        np.testing.assert_allclose(abs(actual[1, 2][2, 2]), 0.0065227362, atol=2e-6)
    s1 = mf.nuc_grad_method().get_ovlp(mol)
    for spin, c in enumerate(mf.mo_coeff):
        for atom, (_, _, p, q) in enumerate(mol.aoslice_by_atom()):
            overlap = c.T @ mf.get_ovlp() @ direct.mo1[atom, :, spin] + c[p:q].T @ s1[:, p:q] @ c
            np.testing.assert_allclose(overlap + overlap.swapaxes(1, 2), 0, atol=1e-12)


def test_bh_sigma_mcol():
    """BH 1.5 bohr，14 个 σ 轨道，固定格点。只比较同一组根的轴向响应。"""
    mol = gto.M(atom="B 0 0 0; H 0 0 1.5", basis="aug-cc-pvdz", unit="Bohr",
                spin=2, symmetry="Coov", verbose=0)
    mf = dft.ROKS(mol, xc="BLYP")
    mf.irrep_nelec = {"A1": (4, 2)}
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    sigma = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff) == "A1"
    mf.mo_coeff = np.asarray(mf.mo_coeff[:, sigma])
    mf.mo_energy = mf.mo_energy[sigma]
    mf.mo_occ = mf.mo_occ[sigma]
    np.testing.assert_array_equal(mf.mo_occ, [2, 2, 1, 1] + [0] * 10)
    td = XSF_TDA_down(mf, method=1, SA=3, collinear_samples=16,
                      davidson=False, davidson_verbose=False)
    td.kernel(nstates=47, remove=True, fglobal=0.3)
    pairs = [(1, 2), (1, 3), (2, 3)]
    direct = DirectNAC(td, pairs).kernel()
    lagrange = AnalyticNAC(td, pairs).kernel()
    for pair in pairs:
        np.testing.assert_allclose(direct[pair][:, 2], lagrange[pair][:, 2], atol=5e-8, rtol=0)
