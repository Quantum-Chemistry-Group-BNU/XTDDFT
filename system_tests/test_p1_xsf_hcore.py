"""Count nuclear derivative builds for one distinct excited-state pair."""
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


@pytest.fixture(scope="module", params=[False, True])
def reference(request):
    mol = gto.M(atom="C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65",
                spin=2, basis="sto-3g", verbose=0)
    mf = dft.ROKS(mol, xc="PBE0")
    if request.param:
        mf = mf.density_fit(auxbasis="weigend")
    mf.grids.level = 0
    mf.chkfile = None
    mf.run(conv_tol=1e-11)
    assert mf.converged
    return mf


@pytest.mark.parametrize("sa,scale", [(0,0.68), (3,0.), (3,0.68)])
def test_xsf_single_hcore_pass(reference, sa, scale):
    td = XSF_TDA_down(reference, method=0, SA=sa, davidson=False)
    td.kernel(nstates=3, foo=0.4, fglobal=scale)
    driver = AnalyticNAC(td, [(1,2), (2,1), (0,1), (1,1)])
    grad = td.mf.nuc_grad_method()
    # 在入口统计真实生成的导数，反向态对和恒为零的态对都不应新增积分。
    hcore = grad.hcore_generator(td.mf.mol)
    for etf in (False, True):
        build = Mock(wraps=hcore)
        with patch.object(td.mf, "nuc_grad_method", return_value=grad), \
             patch.object(grad, "hcore_generator", return_value=build):
            result = driver.kernel(use_etfs=etf)
        # 同时核对原子序号，避免漏算一个原子又重复计算另一个时总次数碰巧正确。
        assert [c.args[0] for c in build.call_args_list] == list(range(td.mf.mol.natm))
        assert np.isfinite(result[1,2]).all()
        np.testing.assert_array_equal(result[2,1], -result[1,2])
        np.testing.assert_array_equal(result[0,1], 0)
        np.testing.assert_array_equal(result[1,1], 0)
        if not etf:
            plain = result[1,2]
    # 固定 DFT 格点不随核平移。按每个原子的显式重叠修正检验 ETF，避免混入格点误差。
    gamma = td.transition_density_matrix(state_f=1, state_i=2)
    c = td.mo_coeff[0]
    ao = c @ gamma @ c.T
    s1 = grad.get_ovlp(td.mf.mol)
    expected = [np.einsum("xpq,pq->x", s1[:,i:j], (ao - ao.T)[i:j] * 0.5)
                for i, j in td.mf.mol.aoslice_by_atom()[:,2:]]
    np.testing.assert_allclose(result[1,2] - plain, expected, atol=1e-10, rtol=0)
