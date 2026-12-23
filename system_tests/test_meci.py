"""Tests for the single-ended MECI optimizer across XSF, USF, XTDA, and UTDA."""

import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_DYNAMIC", "False")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from importlib import import_module
from io import StringIO
from types import SimpleNamespace

import numpy as np
from pyscf import dft, gto, lib

import conftest  # noqa: F401
from XTDDFT.XTDDFT.optimize.MECI import (
    MECI,
    _analytic_nac_driver,
    _branching_plane_newton_step,
    _select_tracked_states,
    _tr_projector,
)
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.backend import set_backend
from XTDDFT.utils.unit import ha2eV


class _TeeStream:
    """Mirror MECI logs to both stdout (real-time) and an in-memory buffer."""

    def __init__(self, primary, mirror):
        self.primary = primary
        self.mirror = mirror

    def write(self, data):
        self.primary.write(data)
        self.mirror.write(data)

    def flush(self):
        self.primary.flush()
        self.mirror.flush()


def _hch_angle_deg(mol):
    c, h1, h2 = mol.atom_coords(unit="Angstrom")[:3]
    v1, v2 = h1 - c, h2 - c
    cos_theta = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def test_unit_helpers():
    g = np.array([1.0, 0.0, 0.0])
    h = np.array([8.0, 1.0, 0.0])
    step = _branching_plane_newton_step(0.001, g, h, bp_rank=2, use_joint_bp=True)
    np.testing.assert_allclose(step, np.array([-0.001, 0.008, 0.0]), atol=1e-12)

    ov = np.array([[0.7, 0.7, 0.0], [0.0, 0.0, 0.6]])
    meci_mod = import_module("XTDDFT.XTDDFT.optimize.MECI")
    orig = meci_mod._excited_overlap_matrix
    try:
        meci_mod._excited_overlap_matrix = lambda *_: ov
        pair = _select_tracked_states(None, (1, 2), None)
        assert pair in ((1, 3), (2, 3))
    finally:
        meci_mod._excited_overlap_matrix = orig

    lin = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])
    _, rank_lin = _tr_projector(lin)
    _, rank_tiny = _tr_projector(lin + np.array([[0.0, 1e-10, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    _, rank_bent = _tr_projector(lin + np.array([[0.0, 0.05, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert rank_lin == 4
    assert rank_tiny == 4
    assert rank_bent == 3

    class FakeMF:
        converged = True
        calls = 0

        def reset(self, mol):
            self.mol = mol
            return self

        def get_init_guess(self, mol):
            return np.zeros((2, 2))

        def kernel(self, dm0=None):
            self.calls += 1
            self.converged = True
            return -1.0

    mol_tmp = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", spin=0, verbose=0)
    fake_td = SimpleNamespace(
        mf=FakeMF(), method=0, davidson=False, davidson_backend="cpu",
        davidson_method="davidson", davidson_verbose=False,
        davidson_matvec_batch_size=None, so2st=True, dense_batch_size=64,
        jk_batch_size=None, jk_block_split=False, use_delta_a=True, df_cache_config=None,
    )
    fake_td.mf.mol = mol_tmp
    from XTDDFT.XTDDFT.optimize import _geometry
    meci_stub = MECI.__new__(MECI)
    meci_stub.mol, meci_stub.base = mol_tmp, fake_td
    meci_stub.reuse_scf_guess = meci_stub.track_states = False
    meci_stub._needed_nstates = lambda pair: 2
    orig_builder = _geometry._build_solver_copy
    try:
        class DummyTD:
            davidson = False
            mf = SimpleNamespace(converged=True, e_tot=-1.)
            converged = np.ones(2, dtype=bool)
            e = np.array([0.1, 0.2])
            v = np.eye(2)

            def kernel(self, **kw):
                pass

        _geometry._build_solver_copy = lambda ref, mf, n: (DummyTD(), {})
        solved, _ = meci_stub._solve_at_coords(mol_tmp.atom_coords(), np.eye(2), (1, 2), 0.1, fake_td)
        assert fake_td.mf.calls == 0
        assert solved.e.shape == (2,)
    finally:
        _geometry._build_solver_copy = orig_builder

    # UKS SF-down analytic NAC gating: all native methods and RI-JK DF are
    # accepted; NLC, RI-J DF, and unsupported SF-down options are rejected.
    mf_uks = dft.UKS(mol_tmp)
    td_uks = object.__new__(XSF_TDA_down)
    td_uks.mf = mf_uks
    td_uks.SA = 0
    td_uks.re = False
    for method in (0, 1, 2):
        td_uks.method = method
        assert _analytic_nac_driver(td_uks) is not None
    mf_uks.with_df = SimpleNamespace()
    mf_uks.only_dfj = False
    assert _analytic_nac_driver(td_uks) is not None
    mf_uks.only_dfj = True
    assert _analytic_nac_driver(td_uks) is None
    del mf_uks.with_df
    mf_uks.do_nlc = lambda: True
    assert _analytic_nac_driver(td_uks) is None
    del mf_uks.do_nlc
    td_uks.SA = 1
    assert _analytic_nac_driver(td_uks) is None
    td_uks.SA = 0
    td_uks.re = True
    assert _analytic_nac_driver(td_uks) is None
    td_uks.re = False

    # __init__ must reject RI-J DF references and complex amplitudes early.
    td_init = object.__new__(XSF_TDA_down)
    td_init.mf = mf_uks
    td_init.e = np.array([0.0, 0.1])
    td_init.v = np.eye(2)
    mf_uks.with_df = SimpleNamespace()
    mf_uks.only_dfj = True
    try:
        MECI(td_init, states=(1, 2))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("MECI should reject RI-J DF references")
    mf_uks.only_dfj = False
    del mf_uks.with_df
    td_init.v = np.eye(2, dtype=complex)
    try:
        MECI(td_init, states=(1, 2))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("MECI should reject complex amplitudes")

    # A NotImplementedError from an analytic NAC backend mid-run must degrade
    # to BPU instead of aborting the optimization (no SCF/gradients involved).
    fallback_stub = SimpleNamespace(
        base=SimpleNamespace(v=np.zeros((2, 2)), e=np.array([0.0, 0.25])),
        states=(1, 2),
        track_states=False,
        nac_gap_tol=1e-9,
        switch_gap=1.0,
    )

    def _unsupported_nac(*args, **kwargs):
        raise NotImplementedError("unsupported analytic NAC")

    fallback_stub._nac_cls = _unsupported_nac
    orig_energy, orig_gradient = meci_mod._state_energy, meci_mod._state_gradient
    orig_ds2, orig_projector = meci_mod._state_ds2, meci_mod._tr_projector
    try:
        meci_mod._state_energy = lambda td, state: float(td.e[state - 1])
        meci_mod._state_gradient = (
            lambda td, state: np.array([0.0, 0.0, 0.0])
            if state == 1
            else np.array([1.0, 0.0, 0.0])
        )
        meci_mod._state_ds2 = lambda td, state: np.nan
        meci_mod._tr_projector = lambda coords: (np.eye(coords.size), coords.size)
        _, rec, _, _, _, _ = MECI._evaluate_geometry(
            fallback_stub,
            0,
            np.zeros((1, 3)),
            None,
            None,
            (1, 2),
            np.array([0.0, 1.0, 0.0]),
            None,
            force_gp=True,
        )
    finally:
        meci_mod._state_energy = orig_energy
        meci_mod._state_gradient = orig_gradient
        meci_mod._state_ds2 = orig_ds2
        meci_mod._tr_projector = orig_projector
    assert rec.bp_source == "bpu"
    assert rec.h_vec is not None
    assert not rec.has_analytic_h

    print("[UNIT] All helper checks passed.", flush=True)


def _run_case(
    label,
    mol,
    mf_cls,
    solver_cls,
    solver_kw,
    states,
    nstates,
    *,
    max_steps=40,
    reuse_scf_guess=True,
    xc="bhhlyp",
    conv_gap=1e-4,
):
    print(f"\n>>> Running {label} (PySCF threads={lib.num_threads()}) ...", flush=True)
    mf = mf_cls(mol, xc=xc)
    mf.conv_tol = 1e-10
    mf.grids.level = 3
    mf.kernel()
    assert mf.converged, f"{label}: initial SCF failed"

    td = solver_cls(mf, **solver_kw)
    td.kernel(nstates=nstates)

    buf = StringIO()
    tee = _TeeStream(sys.stdout, buf)
    mol_log = mol.copy()
    mol_log.stdout = tee
    mol_log.verbose = 4
    td.mf.mol = mol_log

    meci = MECI(
        td,
        states=states,
        max_steps=max_steps,
        conv_gap=conv_gap,
        reuse_scf_guess=reuse_scf_guess,
        scf_guess_max_step=0.25,
    )
    mol_opt = meci.kernel()
    log_text = buf.getvalue()
    assert "Energy Gap (Ha)" in log_text
    assert "Converged?" in log_text

    last = meci.history[-1]
    print(
        f"[{label}] converged={meci.converged} steps={last.step} "
        f"phase={last.phase}/{last.bp_source} states={last.states} "
        f"E_low={last.e_low:.8f} dE={last.gap:.3e} Ha ({last.gap * ha2eV:.5f} eV) "
        f"g_rms={last.g_seam_rms:.3e} g_max={last.g_seam_max:.3e} "
        f"dS2=({last.ds2_low:.3f}, {last.ds2_high:.3f})",
        flush=True,
    )
    assert np.isfinite(mol_opt.atom_coords()).all()
    return meci, mol_opt, log_text


def test_rejected_meci_trial_skips_derivatives():
    from unittest.mock import patch
    mod = import_module("XTDDFT.XTDDFT.optimize.MECI")

    solver = MECI.__new__(MECI)
    solver.track_states = False
    solver.approach_alpha = 0.02
    solver.approach_sigma = 3.5
    solver.conv_gap = 1e-4
    solver.conv_grms = 1e-3
    td = SimpleNamespace(mf=SimpleNamespace(e_tot=-1.), e=np.array([0.1, 0.12]))
    solver._solve_at_coords = lambda *args: (td, None)
    prev = SimpleNamespace(e_mean=-0.9, gap=0.01, g_seam_rms=1e-4)
    expected = [(0.5 * (-0.9 - 0.88), -0.88 - (-0.9))]
    for rule in (
        lambda e_mean, gap: solver._accept_gp_trial(prev, e_mean, gap),
        lambda e_mean, gap: solver._approach_value(e_mean, gap, 3.5) <= -0.89 + 1e-7,
    ):
        evaluated = []
        def accept(e_mean, gap):
            evaluated.append((e_mean, gap))
            return rule(e_mean, gap)
        # 直接检查单态梯度入口，这样即使双梯度由缓存上下文触发，也能发现拒绝步的多余计算。
        with patch.object(mod, "_state_gradient", side_effect=AssertionError("unexpected gradients")):
            got = solver._evaluate_geometry(
                1, np.zeros(6), None, None, (1, 2), None, None, accept_trial=accept,
            )
        assert got is None
        np.testing.assert_allclose(evaluated, expected, atol=1e-15, rtol=0)
    assert solver._accept_gp_trial(prev, -0.901, 0.005)
    val, _ = solver._approach_value_grad(-0.9, 0.02, np.zeros(3), np.zeros(3))
    assert val == solver._approach_value(-0.9, 0.02, solver.approach_sigma)


def test_sfd_gradient_fused_integrals_match_separate_jk():
    from pyscf.grad import rhf as rhf_grad
    from XTDDFT.XTDDFT.grad.gradient_roks_sfd import _cpu_full_range_jk_derivatives

    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="6-31g", unit="Bohr", verbose=0)
    dms = np.random.default_rng(31).normal(size=(20, mol.nao, mol.nao))
    with lib.with_omp_threads(2):
        j, k, kt, jc, kc = _cpu_full_range_jk_derivatives(
            mol, dms[:4], (dms[4], dms[4].T), dms[5:],
        )
        j0, k0 = rhf_grad.get_jk(mol, dms[:4])
        kt0 = rhf_grad.get_k(mol, (dms[4], dms[4].T))
        jc0, kc0 = rhf_grad.get_jk(mol, dms[5:])
    j_used = [2, 3, 5, 6, 10]
    k_used = [i for i in range(15) if i != 10]
    for actual, expected in ((j, j0), (k, k0), (kt, kt0),
                             (jc[j_used], jc0[j_used]), (kc[k_used], kc0[k_used])):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_nac_eri_batch_matches_separate_contractions():
    from unittest.mock import patch
    from pyscf import scf
    from XTDDFT.utils import nac_tools
    from XTDDFT.utils.nac_tools import _contract_eri, _contract_eri_terms

    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="6-31g", unit="Bohr", verbose=0)
    rows = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]
    rng = np.random.default_rng(7)
    a, b, c = rng.normal(size=(3, mol.nao, mol.nao))
    terms = [
        (np.stack((a, b)), np.stack((b, c)), None, np.array([2., -1.])),
        (a[None], b[None], None, -1.),
        (np.stack((a, b)), np.stack((b, a)), (0., 0.25, 0.25), 1.),
        (a[None], c[None], (0., 1., 1.), -2.),
        (b[None], c[None], (0.3, 0.6, 0.2), 1.5),
        (a[None], b[None], (0.3, 0.4, 0.), -0.4),
    ]
    with lib.with_omp_threads(2):
        for mf in (scf.RHF(mol), scf.RHF(mol).density_fit(auxbasis="weigend")):
            grad = mf.nuc_grad_method()
            expected = sum(_contract_eri(
                grad, rows, l * np.broadcast_to(s, (len(l),))[:, None, None], r, x,
            ) for l, r, x, s in terms)
            np.testing.assert_allclose(
                _contract_eri_terms(grad, rows, terms), expected, atol=2e-10, rtol=0,
            )
        mf = scf.RHF(mol)
        grad = mf.nuc_grad_method()
        full_range = terms[:4]
        expected = sum(_contract_eri(
            grad, rows, l * np.broadcast_to(s, (len(l),))[:, None, None], r, x,
        ) for l, r, x, s in full_range)
        with patch.object(nac_tools, "cpu_full_range_jk_derivatives",
                          wraps=nac_tools.cpu_full_range_jk_derivatives) as build:
            np.testing.assert_allclose(
                _contract_eri_terms(grad, rows, full_range), expected, atol=2e-10, rtol=0,
            )
        if nac_tools.supports_cpu_full_range_jk_derivatives():
            build.assert_called_once()
        original = _contract_eri_terms(grad, rows, terms)
        mf.max_memory = 0
        np.testing.assert_allclose(
            _contract_eri_terms(grad, rows, terms), original, atol=2e-10, rtol=0,
        )


def test_mcol_gradient_pair_reuses_reference_kernel():
    try:
        import mcfun  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("mcfun is required for the mcol gradient")
    from unittest.mock import patch
    from XTDDFT.XTDDFT.optimize.MECI import _state_gradient_pair

    mol = gto.M(
        atom=[("H", (0, 0, 0)), ("H", (0, 0, 1.1)),
              ("H", (0.1, 0.2, 3.2)), ("H", (-0.1, 0.7, 5.7))],
        unit="Bohr", basis="sto-3g", spin=2, verbose=0,
    )
    mf = dft.ROKS(mol, xc="PBE0")
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    assert mf.converged
    td = XSF_TDA_down(mf, method=1, SA=3, davidson=False, collinear_samples=6)
    td.kernel(nstates=3)
    stats = {}
    with lib.with_omp_threads(2):
        workers = min(lib.num_threads(), 2)
        with patch.dict(os.environ, {"XTDDFT_MCOL_WORKERS": "1"}):
            baseline = _state_gradient_pair(td, (1, 2), reuse_xc=False)
        with (patch.dict(os.environ, {"XTDDFT_MCOL_WORKERS": "2"}),
              patch.object(mcfun, "eval_xc_eff_sf", wraps=mcfun.eval_xc_eff_sf) as evaluate):
            actual = _state_gradient_pair(td, (1, 2), xc_stats=stats)
        assert len(evaluate.call_args_list) == stats["misses"]
        assert any(call.kwargs["workers"] == workers for call in evaluate.call_args_list)
        assert lib.num_threads() == workers
        from XTDDFT.XTDDFT.nac.nac_roks_xsf import AnalyticNAC

        def tda_nac(davidson):
            solver = XSF_TDA_down(mf, method=1, SA=3, davidson=davidson, collinear_samples=6)
            solver.kernel(nstates=3)
            if davidson:
                assert np.all(solver.converged) and solver.A is None
            gap = solver.e[1] - solver.e[0]
            return solver.e.copy(), solver.v[:, :2].copy(), gap * AnalyticNAC(
                solver, pairs=(1, 2)
            ).kernel()[(1, 2)]

        for davidson in (False, True):
            with patch.dict(os.environ, {"XTDDFT_MCOL_WORKERS": "1"}):
                e1, v1, h1 = tda_nac(davidson)
            with (patch.dict(os.environ, {"XTDDFT_MCOL_WORKERS": "2"}),
                  patch.object(mcfun, "eval_xc_eff_sf", wraps=mcfun.eval_xc_eff_sf) as evaluate):
                e2, v2, h2 = tda_nac(davidson)
            for deriv in (2, 3):
                assert any(call.args[2] == deriv and call.kwargs["workers"] == workers
                           for call in evaluate.call_args_list)
            overlap = np.sum(v1 * v2, axis=0)
            np.testing.assert_allclose(abs(overlap), 1, atol=1e-9, rtol=0)
            np.testing.assert_allclose(e1, e2, atol=1e-11, rtol=0)
            np.testing.assert_allclose(h1, h2 * np.prod(np.sign(overlap)), atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual, baseline, atol=1e-10, rtol=0)
    assert stats["hits"] == stats["misses"] > 0
    assert not hasattr(td, "_meci_xc_blocks")


def test_carbene_all_four_methods():
    set_backend("cpu")
    theta = np.deg2rad(67.5)
    r = 1.08
    mol_ch2 = gto.M(
        atom=[
            ("C", (0.0, 0.0, 0.0)),
            ("H", (r * np.sin(theta), 0.0, r * np.cos(theta))),
            ("H", (-r * np.sin(theta), 0.0, r * np.cos(theta))),
        ],
        basis="6-31g",
        spin=2,
        verbose=0,
    )

    meci_xsf, mol_xsf, _ = _run_case(
        "CH2-XSF", mol_ch2, dft.ROKS, XSF_TDA_down,
        dict(method=0, davidson=False, davidson_verbose=False),
        states=(1, 2), nstates=4,
    )
    print(f"[CH2-XSF] final H-C-H angle = {_hch_angle_deg(mol_xsf):.2f} deg", flush=True)
    assert meci_xsf.converged

    meci_usf, mol_usf, _ = _run_case(
        "CH2-USF", mol_ch2, dft.UKS, XSF_TDA_down,
        dict(method=0, davidson=False, davidson_verbose=False),
        states=(2, 3), nstates=5,
    )
    print(f"[CH2-USF] final H-C-H angle = {_hch_angle_deg(mol_usf):.2f} deg", flush=True)
    assert meci_usf.converged

    meci_xtda, mol_xtda, _ = _run_case(
        "CH2-XTDA", mol_ch2, dft.ROKS, XTDA,
        dict(davidson=False, davidson_verbose=False),
        states=(1, 2), nstates=4,
    )
    print(f"[CH2-XTDA] final H-C-H angle = {_hch_angle_deg(mol_xtda):.2f} deg", flush=True)
    assert meci_xtda.converged

    meci_utda, mol_utda, utda_log = _run_case(
        "CH2-UTDA", mol_ch2, dft.UKS, XTDA,
        dict(davidson=False, davidson_verbose=False),
        states=(1, 2), nstates=4,
    )
    print(f"[CH2-UTDA] final H-C-H angle = {_hch_angle_deg(mol_utda):.2f} deg", flush=True)
    assert "spin contamination" in utda_log
    assert meci_utda.converged

    meci_sfu, mol_sfu, _ = _run_case(
        "CH2-ROKS-SFup", mol_ch2, dft.ROKS, SF_TDA_up,
        dict(method=2, davidson=False, davidson_verbose=False),
        states=(1, 2), nstates=4, reuse_scf_guess=True,
    )
    print(f"[CH2-ROKS-SFup] final H-C-H angle = {_hch_angle_deg(mol_sfu):.2f} deg", flush=True)
    assert meci_sfu.history[-1].gap < 5e-4


if __name__ == "__main__":
    test_unit_helpers()
    test_carbene_all_four_methods()
    print("ALL MECI TESTS PASSED", flush=True)
