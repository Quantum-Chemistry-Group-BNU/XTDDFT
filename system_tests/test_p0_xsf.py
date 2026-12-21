"""XSF ΔA 的稠密对照、按 SA 选择的密度和 DF 工作区不足时的回退。"""

from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT import base, xsf_tda_down as xsf


@pytest.fixture(scope="module")
def mol():
    return gto.M(atom="C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65",
                 basis="sto-3g", spin=2, verbose=0)


@pytest.fixture(scope="module", params=["ROHF", "ROKS"])
def reference(mol, request):
    if request.param == "ROHF":
        mf = scf.ROHF(mol)
    else:
        mf = dft.ROKS(mol, xc="pbe0")
        mf.grids.level = 0
    mf.chkfile = None
    mf.run(conv_tol=1e-11)
    assert mf.converged
    return mf


@pytest.mark.parametrize("sa", range(4))
@pytest.mark.parametrize("limit", [None, 1, 2])
def test_xsf_delta_a(reference, sa, limit):
    options = dict(method=0, SA=sa, davidson_verbose=False)
    scale = dict(foo=0.4, fglobal=0.68)
    dense = xsf.XSF_TDA_down(reference, davidson=False, **options)
    a = dense._prepare_dense_A(**scale)
    td = xsf.XSF_TDA_down(reference, delta_a_jk_batch_size=limit, **options)
    vind, h = td.gen_tda_operation_sf(**scale)
    assert td.re == dense.re == (sa > 0)
    # 五个向量在批长为 2 时留下单向量尾批，可检出拼接时的遗漏或重排。
    z = np.random.default_rng(82).normal(size=(5, len(h)))
    np.testing.assert_allclose(vind(np.eye(len(h))).T, a, atol=1e-10, rtol=0)
    np.testing.assert_allclose(vind(z[0]), z[:1] @ a.T, atol=1e-10, rtol=0)

    # 只统计试探向量的 ΔA，排除初始化时构造 Fock 和预条件量的 J/K。
    apply = td._apply_delta_a_jk_response_blocks
    with patch.object(td, "_apply_delta_a_jk_response_blocks", wraps=apply) as entry, \
         patch.object(xsf, "_get_j", wraps=base._get_j) as j, \
         patch.object(xsf, "_get_k", wraps=base._get_k, create=True) as k:
        actual = vind(z)
    np.testing.assert_allclose(actual, z @ a.T, atol=1e-10, rtol=0)
    assert td.A is None
    if sa == 0:
        assert not (entry.called or j.called or k.called)
        return

    entry.assert_called_once()
    blocks = entry.call_args.args[-1]
    # 对照实际传给后端的密度序列，防止先算出所有 J/K 再丢弃未用块也能通过数值测试。
    for spy, expected in ((j, blocks[1:3]), (k, blocks[:sa + 1] if sa >= 2 else ())):
        if not expected:
            spy.assert_not_called()
            continue
        assert spy.called
        batches = [call.args[1] for call in spy.call_args_list]
        assert limit is None or max(map(len, batches)) <= limit
        np.testing.assert_array_equal(np.concatenate(batches), np.concatenate(expected))


def test_xsf_df_workspace_fallback(mol):
    mf = dft.ROKS(mol, xc="pbe0").density_fit()
    mf.grids.level = 0
    mf.chkfile = None
    mf.run(conv_tol=1e-11)
    assert mf.converged
    td = xsf.XSF_TDA_down(mf, method=0, SA=3)
    regular, h = td.gen_tda_operation_sf()
    z = np.random.default_rng(37).normal(size=(5, len(h)))
    expected = regular(z)
    build = xsf._df_delta_a_response

    def limited(mf, core, opened):
        # 只压缩低秩响应的预算，使它被选中后在 vind 中拒绝当前批次。
        with patch.object(mf, "max_memory", 0):
            response = build(mf, core, opened)
        assert response is not None
        return response

    with patch.object(xsf, "_df_delta_a_response", side_effect=limited) as factory:
        fallback, _ = td.gen_tda_operation_sf()
        factory.assert_called_once()
    apply = td._apply_delta_a_jk_response_blocks
    with patch.object(td, "_apply_delta_a_jk_response_blocks", wraps=apply) as entry:
        np.testing.assert_allclose(fallback(z), expected, atol=1e-10, rtol=0)
        entry.assert_called_once()
    assert td.A is None
