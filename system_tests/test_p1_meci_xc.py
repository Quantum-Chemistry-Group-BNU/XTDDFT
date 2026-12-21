"""A single accepted MECI geometry shares only reference derivatives."""
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.grad._backend import reference_xc_derivatives

mod = import_module("XTDDFT.XTDDFT.nac.MECI")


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


@pytest.mark.parametrize("cls", [mod.XTDA, mod.XSF_TDA_down, mod.SF_TDA_up])
def test_shared_third_derivatives(reference, cls):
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


def test_cache_cleanup(reference, monkeypatch):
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


def test_geometry_cache_lifetime(reference):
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
