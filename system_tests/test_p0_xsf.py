"""XSF ΔA 的稠密对照、按 SA 选择的密度和 DF 工作区不足时的回退。"""

from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT import base, xsf_tda_down as xsf
from XTDDFT.utils import hxc_part


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("ncomp", [4, 5])
def test_mcol_block(symmetric, ncomp, monkeypatch, mol):
    # Cover both a partial grid tile and a partial orbital-pair stripe.
    rng = np.random.default_rng(42)
    n, no, nv = 1683, 7, 47
    ao = rng.normal(size=(4, 9, n)).transpose(0, 2, 1)
    occ, vir = (rng.normal(size=(9, k)) * 0.1 for k in (no, nv))
    f = rng.normal(size=(ncomp, ncomp, n)) / n
    weights = rng.normal(size=n)
    if symmetric:
        f = f + f.swapaxes(0, 1)
    o, v = ao @ occ, ao @ vir
    p = o[:, :, :, None] * v[0, :, None, :]
    p[1:] += o[0, :, :, None] * v[1:, :, None, :]
    if ncomp == 5:
        tau = (o[1:, :, :, None] * v[1:, :, None, :]).sum(axis=0) / 2
        p = np.concatenate((p, tau[None]))
    w = np.einsum('xyr,xria->yria', 2 * f * weights, p)
    expected = np.einsum('yria,yrjb->iajb', w, p, optimize=True)
    monkeypatch.setattr(hxc_part, "_mcol_xc_workers", lambda: 2)
    for single in (True, False):
        monkeypatch.setattr(hxc_part, "_blas_single_threaded", lambda: single)
        out = np.ones_like(expected)
        with patch.object(hxc_part, "_pair_product", wraps=hxc_part._pair_product) as mul:
            blocks = [(ao, None, weights, None)]
            hxc_part.add_mcol_blocks(out, mol, blocks, occ, vir, f, 256)
            assert mul.call_count == 2
            assert all(call.args[2] == symmetric for call in mul.call_args_list)
        np.testing.assert_allclose(out, 1 + expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("nv", [43, 47])
def test_mixed_spin_tiles(nv):
    # Equal dimensions do not imply symmetry for different spin channels.
    rng = np.random.default_rng(29)
    ao = rng.normal(size=(17, 9))
    occ, vir, occ_b, vir_b = (rng.normal(size=(9, n)) * .1 for n in (7, 47, 7, nv))
    weights = rng.normal(size=len(ao))
    p = np.einsum('ri,ra->ria', ao @ occ, ao @ vir)
    q = np.einsum('ri,ra->ria', ao @ occ_b, ao @ vir_b)
    expected = np.einsum('ria,r,rjb->iajb', p, weights, q, optimize=True)
    out = np.zeros_like(expected)
    hxc_part.add_xc_block(out, ao, occ, vir, weights, 256, right=(occ_b, vir_b))
    np.testing.assert_allclose(out, expected, atol=1e-13, rtol=0)


def test_alda0_pair_tiles(monkeypatch):
    rng = np.random.default_rng(73)
    ao = rng.normal(size=(11, 1687)).T
    occ, vir = (rng.normal(size=(11, n)) * .1 for n in (7, 47))
    weights = rng.normal(size=len(ao)) / len(ao)
    weights[::19] = 0
    expected = xsf.construct_xc_a2b(ao, occ, vir, weights)
    monkeypatch.setattr(hxc_part, "_mcol_xc_workers", lambda: 2)
    monkeypatch.setattr(hxc_part, "_blas_single_threaded", lambda: True)
    for memory in (4, 256):
        out = np.ones_like(expected)
        hxc_part.add_xc_block(out, ao, occ, vir, weights, memory)
        np.testing.assert_allclose(out, 1 + expected, atol=1e-13, rtol=0)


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
