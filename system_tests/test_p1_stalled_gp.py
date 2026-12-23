"""Check the accepted-state reuse across a forced approach → GP switch."""
from dataclasses import replace
from importlib import import_module
from unittest.mock import patch

import numpy as np
from pyscf import dft, gto

mod = import_module("XTDDFT.XTDDFT.optimize.MECI")


def test_stalled_gp_keeps_accepted_geometry(monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 0.87; H 0.15 0.26 1.65; H -0.18 0.38 2.91",
                basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="HF").run(conv_tol=1e-13, conv_tol_grad=1e-10)
    td = mod.XSF_TDA_down(mf, method=2, SA=3, davidson=False)
    td.kernel(nstates=3)
    solver = mod.MECI(td, states=(1, 2), buffer_states=1, max_steps=3,
                      max_step=0.01, approach_sigma=28, switch_gap=0.)
    # 固定第 1 步接受，第 2 步六次拒绝，第 3 步 GP 接受，其余用真实求解。
    evaluate = solver._evaluate_geometry

    def force_trials(step, *args, **kwargs):
        if "accept_trial" in kwargs:
            kwargs["accept_trial"] = lambda *energies: step != 2
        return evaluate(step, *args, **kwargs)

    monkeypatch.setattr(solver, "_evaluate_geometry", force_trials)
    nac = solver._nac_cls
    project = mod._project_geometry
    with patch.object(solver, "_solve_at_coords", wraps=solver._solve_at_coords) as solve, \
         patch.object(mod, "_select_tracked_states", wraps=mod._select_tracked_states) as track, \
         patch.object(mod, "_state_gradient", wraps=mod._state_gradient) as grad, \
         patch.object(solver, "_nac_cls", wraps=nac) as coupling, \
         patch.object(mod, "_project_geometry", wraps=project) as projections:
        solver.kernel()
        # 1+6+1 个位移均需重算，切换本身只增加一次 NAC。
        assert (solve.call_count, track.call_count, grad.call_count, coupling.call_count) == (8, 8, 4, 2)
        initial, first, switch, following = projections.call_args_list
        # 前两个构型各自独立求两次梯度，GP 新构型只调用一次联合梯度和 NAC。
        assert following.kwargs["coupling"] is not None
        assert first.args[1] is switch.args[1] and first.args[3] is switch.args[3]
        assert following.args[1] is not switch.args[1]
    original, switched = solver.history[1], switch.args[2]
    assert original.phase == "approach" and switched.phase == "gp" and switched.step == 1
    assert switched.states == original.states and switched.gap == original.gap
    assert switched.g_diff is original.g_diff and switched.g_mean is original.g_mean
    assert switched.bp_source == "analytic" and switched.bp_rank == 2
    # 同一构型的独立重算作为参考，比较完整投影和 GP 的下一步。
    _, ref, _, _, _, p = solver._evaluate_geometry(
        1, original.coords_bohr, first.args[1], first.args[1].mf.make_rdm1(),
        original.states, *switch.args[-2:], force_gp=True)
    gp, _ = mod._branching_plane_basis(switched.g_diff, switched.h_vec, switch.args[3])[-2:]
    np.testing.assert_allclose(gp, p, rtol=0, atol=1e-10)
    np.testing.assert_allclose(gp @ switched.g_mean, p @ ref.g_mean, rtol=0, atol=1e-10)
    step = mod._composed_gp_step(ref.gap, ref.g_diff, ref.h_vec, ref.g_mean,
                                ref.bp_rank, ref.has_analytic_h, p,
                                mod._initial_model_hessian(mol, ref.coords_bohr), solver.max_step)
    np.testing.assert_allclose(solver.history[-1].coords_bohr - original.coords_bohr,
                               step, rtol=0, atol=1e-10)

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected NAC")

    solver._nac_cls = forbidden
    # 含参考态或能隙过小时应跳过解析 NAC。缺少第二个方向时只保留梯度差方向。
    for states, gap, source in (((0, 1), 0.1, "rank1-ref"), ((1, 2), 1e-13, "gdv-only")):
        rec = replace(original, states=states, gap=gap)
        project(solver, td, rec, switch.args[3], None, None, force_gp=True)
        assert rec.bp_source == source and rec.bp_rank == 1
    solver._nac_cls = None
    # 用上一步独立于梯度差的方向检查 BPU 能否在没有解析 NAC 时恢复二维分支平面。
    rec = replace(original)
    project(solver, td, rec, switch.args[3], switched.h_vec, None, force_gp=True)
    assert rec.bp_source == "bpu" and rec.bp_rank == 2
