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

from io import StringIO
from types import SimpleNamespace

import numpy as np
from pyscf import dft, gto, lib

import conftest  # noqa: F401
from XTDDFT.XTDDFT.nac.MECI import (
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
    import XTDDFT.XTDDFT.nac.MECI as meci_mod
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
    meci_stub = SimpleNamespace(
        mol=mol_tmp, base=fake_td, reuse_scf_guess=False,
        scf_guess_max_step=0.25, _needed_nstates=lambda pair: 2,
    )
    orig_builder = meci_mod._build_solver_copy
    try:
        class DummyTD:
            converged = True
            e = np.array([0.1, 0.2])
            v = np.eye(2)

            def kernel(self, **kw):
                pass

        meci_mod._build_solver_copy = lambda ref, mf, n: (DummyTD(), {})
        solved = MECI._solve_at_coords(meci_stub, mol_tmp.atom_coords(), np.eye(2), (1, 2), 0.1)
        assert fake_td.mf.calls == 0
        assert solved.e.shape == (2,)
    finally:
        meci_mod._build_solver_copy = orig_builder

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
    lib.num_threads(8)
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
