"""P0-05 的数值参考和单次 Heff 构造内的 Wigner 求值次数。"""

from unittest.mock import patch

import numpy as np
import pytest
from pyscf import gto, scf

from XTDDFT.XTDDFT.soc import SOCSI, get_zeeman, si_driver
from XTDDFT.utils.unit import BDF_c


def _check(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


@pytest.fixture(scope="module", params=[
    ("O", 2, (2, 2, 0), 1, True),
    ("N", 3, (0, 2, 2), 0, False),
])
def soc(request):
    atom, spin, counts, ngs, cal_osc = request.param
    mol = gto.M(atom=f"{atom} 0 0 0", basis="6-31g", spin=spin, verbose=0)
    mf = scf.sfx2c(scf.ROHF(mol))
    mf.with_x2c.xuncontract = False
    mf.kernel()
    assert mf.converged
    # 去掉一个虚轨道并打乱次序，防止方阵或默认轨道排序掩盖变换错误。
    take = np.roll(np.arange(mf.mo_occ.size - 1), -1)
    mf.mo_coeff = mf.mo_coeff[:, take]
    mf.mo_occ = mf.mo_occ[take]
    mf.mo_energy = mf.mo_energy[take]
    td = SOCSI(mf, nstates=counts, ngs=ngs, cal_osc=cal_osc,
               davidson=False, include_mf2e=False, backend="cpu")
    td.kernel(printnum=0)
    return td


def test_soc_and_uncached_heff(soc):
    mo = soc.xtda.mf.mo_coeff
    assert mo.shape[0] > mo.shape[1]
    # 直接按 AO 指标求和，独立检查分步矩阵乘法有没有交换左右 MO 轴。
    _check(soc.Vso_mo, np.einsum("nij,ik,jl->nkl", soc.Vso, mo, mo))

    # 按矩阵位置反查态，逐元素直接求 w，独立检查缓存键、选择定则和上下三角。
    si = soc.mysi
    states = []
    for pos in range(si.dim_hso):
        spin, m, root, gs = si.cal_pos(pos)
        label = si.S2str[spin, gs]
        states.append((spin, m, (label, si.states[label][root])))
    ref = np.zeros((len(states), len(states)), dtype=complex)
    for i, (sl, ml, left) in enumerate(states):
        ref[i, i] = left[1][0]
        for j in range(i + 1, len(states)):
            sr, mr, right = states[j]
            if abs(mr - ml) <= 1 and abs(sr - sl) <= 1:
                h, _ = si.make_hso_local(sl, sr, left, right)
                ref[i, j] = h[int(mr - ml) + 1] * si_driver.w(sl, ml, sr, mr)
                ref[j, i] = ref[i, j].conjugate()
    assert np.linalg.norm(np.triu(ref, 1)) > 1e-12
    _check(si.heff, ref)


def test_wigner_cache_is_local(soc):
    # 多个激发根共享一组量子数。再次构造时必须重新求值，以排除跨调用缓存。
    si = soc.mysi
    expected = set()
    for i in range(si.dim_hso):
        sl, ml, _, _ = si.cal_pos(i)
        for j in range(i, si.dim_hso):
            sr, mr, _, _ = si.cal_pos(j)
            if abs(mr - ml) <= 1 and abs(sr - sl) <= 1:
                expected.add((sl, ml, sr, mr))
    for _ in range(2):
        with patch.object(si_driver, "w", wraps=si_driver.w) as counted:
            si.make_heff()
        # 只看次数会漏掉“重复一个键、遗漏另一个键”的情况，实际量子数组合也要核对。
        assert counted.call_count == len(expected)
        assert {call.args for call in counted.call_args_list} == expected


def test_zeeman_rectangular_contraction():
    mol = gto.M(atom="O 0 0 0; H 0 0 1", basis="6-31g", spin=1, verbose=0)
    mf = scf.sfx2c(scf.ROHF(mol))
    xmol, coeff = mf.with_x2c.get_xmol(mol)
    assert coeff.shape[0] > coeff.shape[1]
    origin = (0.4, 0.6, 0.8)
    h10, h11 = get_zeeman(mf, mol, BDF_c, origin, backend="cpu")
    # 在解收缩基组中用单位投影取出原始算符，随后按旧公式独立收缩。
    raw = scf.sfx2c(scf.ROHF(xmol))
    raw.with_x2c.xuncontract = False
    r10, r11 = get_zeeman(raw, xmol, BDF_c, origin, backend="cpu")
    _check(h10, np.einsum("pi,xpq,qj->xij", coeff, r10, coeff))
    _check(h11, np.einsum("pi,xypq,qj->xyij", coeff, r11, coeff))
