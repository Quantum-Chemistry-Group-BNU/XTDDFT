"""A single accepted MECI geometry shares only reference derivatives."""
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.grad import _backend
from XTDDFT.XTDDFT.grad._backend import mcol_block_size, reference_xc_derivatives
from XTDDFT.utils import nac_tools

mod = import_module("XTDDFT.XTDDFT.optimize.MECI")


@pytest.fixture(scope="module")
def reference():
    mol = gto.M(atom="H 0 0 0; H 0 0 0.87; H 0.15 0.26 1.65; H -0.18 0.38 2.91",
                basis="6-31g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="PBE0")
    mf.grids.level = 0
    mf.chkfile = None
    mf.run(conv_tol=1e-12)
    assert mf.converged
    return mf


@pytest.fixture
def separate(monkeypatch):
    # 明确走独立梯度和 NAC 的回退路径，以检查跨调用的缓存及其清理。
    monkeypatch.delattr(nac_tools._AnalyticNAC, "kernel_with_gradients")


@pytest.mark.parametrize("ref", [dft.ROKS, dft.UKS])
@pytest.mark.parametrize("cls, method, xc", [
    (mod.XSF_TDA_down, 0, "b3lyp"),
    (mod.SF_TDA_up, 0, "lda,vwn"),
    (mod.XSF_TDA_down, 1, "b3lyp"),
    (mod.SF_TDA_up, 1, "pbe"),
    (mod.XTDA, 0, "b3lyp"),
    (mod.XTDA, 0, "lda,vwn"),
])
@pytest.mark.parametrize("fitted", [False, True], ids=["direct", "df"])
def test_joint_derivatives(reference, ref, cls, method, xc, fitted):
    mf = ref(reference.mol, xc=xc)
    if fitted:
        mf = mf.density_fit()
    mf.grids.level = 0
    mf.chkfile = None
    mf.run(conv_tol=1e-12)
    assert mf.converged
    options = {} if cls is mod.XTDA else dict(collinear_samples=6 * method)
    td = cls(mf, method=method, davidson=False, **options)
    td.kernel(nstates=3)
    solver = mod.MECI(td, buffer_states=1)
    g1, g2 = mod._state_gradient_pair(td, (1, 2), reuse_xc=False)
    d = solver._nac_cls(td, (1, 2)).kernel()[1, 2]
    # 通过 MECI 反序请求两个态。若退回独立求解，coupling 会为空。
    with patch.object(nac_tools, "_xc_grid_blocks", wraps=nac_tools._xc_grid_blocks) as blocks:
        with mod._geometry_derivatives(solver, td, (2, 1), td.e[1]-td.e[0], True) as (grads, coupling):
            assert coupling is not None
            np.testing.assert_allclose((*grads, coupling), (g2, g1, -d), atol=2e-8, rtol=2e-7)
    first = "spin_conserving" if cls is mod.XTDA else "spin_flip"
    assert [call.args[4] for call in blocks.call_args_list] == [first, "longitudinal"]
    assert not hasattr(td, "_meci_xc_blocks")


def test_host_cache_budget(reference, monkeypatch):
    from types import SimpleNamespace

    td = mod.XSF_TDA_down(reference, method=1, collinear_samples=60)
    monkeypatch.setattr(reference, "max_memory", 4000)
    monkeypatch.setattr(mod.lib, "current_memory", lambda: (800, 0))
    for available in (0, 600_000_000, 8_000_000_000):
        monkeypatch.setattr(_backend.psutil, "virtual_memory", lambda: SimpleNamespace(available=available))
        expected = min(available, 3_200_000_000) // 4
        with mod._reference_xc_scope(td, (1, 2)):
            assert td._meci_xc_blocks["budget"] == expected
        assert nac_tools._NACXCCache(reference, [(1, 2), (1, 3)]).remaining == expected


@pytest.mark.parametrize("cls", [mod.XTDA, mod.XSF_TDA_down, mod.SF_TDA_up])
def test_shared_third_derivatives(reference, cls, separate):
    obj, attr = ((reference._numint, "eval_xc_eff") if cls is mod.XTDA
                 else (pytest.importorskip("mcfun"), "eval_xc_eff_sf"))
    options = dict(method=0) if cls is mod.XTDA else dict(
        method=1, collinear_samples=4, mcol_grad_shift=1e-9)
    td = cls(reference, davidson=False, **options)
    td.kernel(nstates=3)
    solver = mod.MECI(td, states=(1, 2), buffer_states=1)
    coords = td.mol.atom_coords().ravel()
    nac = solver._nac_cls(td, pairs=[(1, 2)])
    # 分开求双梯度和 NAC，使参考结果不经过两者之间新增的缓存共享路径。
    before = mod._state_gradient_pair(td, (1, 2))
    expected = nac.kernel()[1, 2]
    expected = (td.e[1]-td.e[0])*expected.ravel()
    # 反复接受构型，不能从上轮缓存读取。每轮只有一个格点块。
    for _ in range(2):
        with patch.object(obj, attr, wraps=getattr(obj, attr)) as calls:
            _, rec, _, _, pint, _ = solver._evaluate_geometry(
                0, coords, None, None, (1, 2), None, None, force_gp=True)
        assert not hasattr(td, "_meci_xc_blocks")
        assert sum(c.args[2] == 3 if len(c.args) > 2 else c.kwargs.get("deriv") == 3
                   for c in calls.call_args_list) == 1
        np.testing.assert_allclose((rec.g_low, rec.g_high), np.reshape(before, (2, -1)),
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(rec.h_vec, pint @ expected, atol=1e-10, rtol=0)


def test_mcol_memory_budget(reference, monkeypatch):
    td = mod.XSF_TDA_down(reference, method=1, collinear_samples=60)
    monkeypatch.setattr(mod, "is_gpu_mf", lambda mf: True)
    monkeypatch.setattr(mod, "_state_gradient", lambda td, state: None)
    monkeypatch.setattr(mod, "xc_cache_budget", lambda mf: 12_000_000_000)
    for gib, size in [(40, 16384), (16, 7168), (8, 3584), (2, 512)]:
        free = gib * 1024**3
        monkeypatch.setattr(mod, "gpu_available_memory", lambda: free)
        with mod._gradient_pair_scope(td, (1, 2)):
            cache = td._meci_xc_blocks
            assert cache["blksize"] == size
            assert cache["budget"] == free // 8
        assert not hasattr(td, "_meci_xc_blocks")
    assert mcol_block_size(16 * 1024**3, 256, 120) == 4096


def test_reference_cache_isolation():
    cache = dict(blocks={}, hits=0, misses=0, bytes=0)
    rho = np.arange(24., dtype=float).reshape(2, 4, 3)
    xyz = np.arange(9., dtype=float).reshape(3, 3)
    key = ("spin_flip", 0, "PBE0", "GGA", 3, 4, 1e-9)

    def evaluate(k=key, density=rho, coords=xyz):
        return reference_xc_derivatives(cache, k, density, lambda: (density.copy(),), coords=coords)

    first, = evaluate()
    # 逐项改变密度、格点次序或缓存键，防止只靠块号和数组形状判定命中。
    assert evaluate()[0] is first
    assert evaluate(density=rho+1)[0] is not first
    assert evaluate(coords=xyz[::-1])[0] is not first
    for index, altered in enumerate(("longitudinal", 1, "PBE", "LDA", 2, 6, 0.)):
        assert evaluate(key[:index]+(altered,)+key[index+1:])[0] is not first
    cache["blocks"].clear()
    cache["budget"] = 0
    evaluate()
    assert not cache["blocks"]


def test_cache_cleanup(reference, monkeypatch, separate):
    td = mod.XTDA(reference, davidson=False)
    td.kernel(nstates=2)
    solver = mod.MECI(td, states=(1, 2), buffer_states=0)
    previous = object()
    td._meci_xc_blocks = previous

    def fail(*args, **kwargs):
        assert td._meci_xc_blocks is not previous
        raise RuntimeError("injected failure")

    # 分别在交回梯度之前和之后抛出异常，两种退出路径都必须恢复外层的缓存绑定。
    for obj, name in ((mod, "_state_gradient"), (solver, "_nac_cls")):
        with patch.object(obj, name, fail), pytest.raises(RuntimeError, match="injected"):
            solver._evaluate_geometry(0, td.mol.atom_coords().ravel(), None, None,
                                      (1, 2), None, None, force_gp=True)
        assert td._meci_xc_blocks is previous
    del td._meci_xc_blocks
    with patch.object(solver, "_nac_cls", side_effect=NotImplementedError):
        _, rec, *_ = solver._evaluate_geometry(
            0, td.mol.atom_coords().ravel(), None, None, (1, 2), None, None, force_gp=True)
        assert rec.bp_source == "gdv-only" and not hasattr(td, "_meci_xc_blocks")
    monkeypatch.setattr(td.mf, "max_memory", 0.)
    stats = {}
    mod._state_gradient_pair(td, (1, 2), xc_stats=stats)
    assert stats["bytes"] == stats["hits"] == 0
    assert stats["misses"] > 0 and not hasattr(td, "_meci_xc_blocks")


def test_geometry_cache_lifetime(reference, separate):
    td = mod.XTDA(reference, davidson=False)
    td.kernel(nstates=2)
    solver = mod.MECI(td, states=(1, 2), buffer_states=0)
    coords = td.mol.atom_coords().ravel()
    step = np.zeros_like(coords)
    step[0] = 1e-3
    seen = []
    project = mod._project_geometry

    def check(solver, active_td, *args, **kwargs):
        # 暂存缓存对象本身，才能在下一构型核对旧块已清空且新旧对象彼此独立。
        cache = active_td._meci_xc_blocks
        assert cache["blocks"]
        seen.append(cache)
        return project(solver, active_td, *args, **kwargs)

    with patch.object(mod, "_project_geometry", check):
        _, rec, x, y, *_ = solver._evaluate_geometry(
            0, coords, None, None, (1, 2), None, None, force_gp=True)
        next_td, *_ = solver._evaluate_geometry(
            1, coords+step, td, td.mf.make_rdm1(), rec.states, x, y, step, force_gp=True)
    assert seen[0] is not seen[1] and all(not cache["blocks"] for cache in seen)
    assert not any(hasattr(s, "_meci_xc_blocks") for s in (td, next_td))
