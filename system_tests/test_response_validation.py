"""Regression checks for SCF, orbital, and finite-spin inputs to response properties."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.base import mf_info
from XTDDFT.XTDDFT.grad.gradient_roks_sfd import SFD_gradient
from XTDDFT.XTDDFT.optimize.MECI import MECI
from XTDDFT.XTDDFT.nac.nac import _check_solution
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.fixture(scope="module")
def mol():
    return gto.M(atom="C 0 0 0; H 0 .95 .15; H .1 -.75 .65", basis="sto-3g",
                 spin=2, verbose=0)


@pytest.fixture
def td(mol):
    mf = dft.ROKS(mol, xc="HF").run()
    assert mf.converged
    solver = XTDA(mf, davidson=True, davidson_verbose=False)
    solver.kernel(nstates=3)
    assert np.all(solver.converged)
    return solver


@pytest.mark.parametrize("solver", [XTDA, SF_TDA_up, XSF_TDA_down])
def test_unconverged_scf_cannot_produce_response(mol, solver):
    mf = dft.ROKS(mol, xc="HF").run(max_cycle=1)
    assert not mf.converged
    with pytest.raises(RuntimeError, match="SCF did not converge"):
        solver(mf, method=0, davidson=False).kernel()


@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
@pytest.mark.parametrize("solver", [XTDA, SF_TDA_up, XSF_TDA_down])
def test_gradient_rechecks_reference_when_used(mol, reference, solver):
    mf = reference(mol, xc="HF").run()
    td = solver(mf, method=0, davidson=False)
    td.kernel()
    assert td.converged is None
    grad = td.nuc_grad_method()
    td.mf.converged = False
    with pytest.raises(RuntimeError, match="SCF did not converge"):
        td.nuc_grad_method()
    with pytest.raises(RuntimeError, match="SCF did not converge"):
        grad.kernel()


def test_gradient_checks_only_selected_root(td):
    grad = td.nuc_grad_method(2)
    td.converged[1] = False
    assert np.isfinite(td.nuc_grad_method(1).kernel()).all()
    with pytest.raises(RuntimeError, match="did not converge"):
        td.nuc_grad_method(2)
    with pytest.raises(RuntimeError, match="did not converge"):
        grad.kernel()
    with pytest.raises(RuntimeError, match="did not converge"):
        _check_solution(td, 1)  # NAC needs all candidates for tracking.


@pytest.mark.parametrize("field", ["e", "v", "e_tot", "missing_flags", "short_flags", "invalid_flags"])
def test_incomplete_solution_rejected(td, field):
    if field == "e":
        td.e[1] = np.nan
    elif field == "v":
        td.v[0, 1] = np.inf
    elif field == "e_tot":
        td.mf.e_tot = np.nan
    elif field == "invalid_flags":
        td.converged = np.array([1., np.nan, 1.])
    else:
        td.converged = None if field == "missing_flags" else td.converged[:1]
    with pytest.raises(RuntimeError, match="finite|convergence|did not converge"):
        td.nuc_grad_method(2)


@pytest.mark.parametrize("track,buffer", [(False, 0), (True, 0), (True, 2)])
@pytest.mark.parametrize("failure", ["scf", "root"])
def test_meci_rejects_failed_initial_solution_before_step_zero(td, tmp_path, track, buffer, failure):
    path = tmp_path / "trajectory.xyz"
    opt = MECI(td, states=(1, 2), max_steps=0, switch_gap=0, track_states=track,
               buffer_states=buffer, trajectory_file=path)
    if failure == "scf":
        td.mf.converged = False
    else:
        td.converged[1] = False
    with pytest.raises(RuntimeError, match="did not converge"):
        opt.kernel()
    assert not opt.history and not path.exists()
    with pytest.raises(RuntimeError, match="did not converge"):
        MECI(td, states=(1, 2))


@pytest.mark.parametrize("reference", [scf.ROHF, dft.ROKS, scf.UHF, dft.UKS])
def test_occupations_validate_before_partitioning(mol, reference):
    mf = reference(mol)
    if hasattr(mf, "xc"):
        mf.xc = "HF"
    mf.kernel()
    assert mf.converged
    occ = mf.mo_occ.copy()
    np.testing.assert_array_equal(mf_info(mf)[1].sum(axis=1), mol.nelec)
    for invalid in ("fractional", "count", "spin", "nan", "range", "shape"):
        mf.mo_occ = occ.copy()
        a = mf.mo_occ if occ.ndim == 1 else mf.mo_occ[0]
        if invalid == "fractional":
            a[0] -= .1
            a[-1] += .1
        elif invalid == "count":
            a[0] -= 1
        elif invalid == "spin":
            if occ.ndim == 1:
                a[3:5] = [2, 0]  # Two singles become a double and a vacancy.
            else:
                a[4], mf.mo_occ[1, 3] = 0, 1
        elif invalid == "nan":
            a[0] = np.nan
        elif invalid == "range":
            a[0] += 1
            a[-1] = -1
        else:
            mf.mo_occ = mf.mo_occ[..., :-1]
        original = mf.mo_occ.copy()
        for build in (mf_info, XTDA):
            with pytest.raises(ValueError, match="occupation|electron"):
                build(mf)
            np.testing.assert_array_equal(mf.mo_occ, original)


@pytest.mark.parametrize("sa", [-1, 4, True, False, 1.0, 1.5])
def test_invalid_sa_is_rejected_for_solver_and_matrix(td, sa):
    with pytest.raises(ValueError, match="SA"):
        XSF_TDA_down(td.mf, method=2, SA=sa)
    down = XSF_TDA_down(td.mf, method=2, SA=np.int64(3))
    with pytest.raises(ValueError, match="SA"):
        down.get_Amat(SA=sa)


@pytest.mark.parametrize("sa", [1, 2])
def test_partial_sa_energy_but_no_restricted_gradient(td, sa):
    down = XSF_TDA_down(td.mf, method=2, SA=sa, davidson=False)
    down.kernel()
    assert np.isfinite(down.e).all()
    with pytest.raises(NotImplementedError, match="SA"):
        down.nuc_grad_method()
    with pytest.raises(NotImplementedError, match="SA"):
        SFD_gradient(down, method=2).kernel()


def test_optimized_python_keeps_sa_guards():
    code = """
import conftest
from pyscf import dft, gto
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.grad.gradient_roks_sfd import SFD_gradient
mol = gto.M(atom="C 0 0 0; H 0 .95 .15; H .1 -.75 .65", basis="sto-3g", spin=2, verbose=0)
mf = dft.ROKS(mol, xc="HF").run()
for sa in (1, 2):
    td = XSF_TDA_down(mf, method=2, SA=sa, davidson=False)
    td.kernel()
    for call in (td.nuc_grad_method, SFD_gradient(td, method=2).kernel):
        try:
            call()
        except NotImplementedError as exc:
            if "SA" not in str(exc):
                raise
        else:
            raise RuntimeError("unsupported gradient was accepted")
"""
    subprocess.run([sys.executable, "-O", "-c", code], cwd=Path(__file__).resolve().parents[1],
                   check=True)


@pytest.mark.parametrize("sa", [1, 2])
def test_unrestricted_sa_keeps_conventional_gradient(mol, sa):
    mf = dft.UKS(mol, xc="HF").run()
    values = []
    for level in (0, sa):
        td = XSF_TDA_down(mf, method=2, SA=level, davidson=False)
        td.kernel()
        values.append(td.nuc_grad_method().kernel())
    np.testing.assert_allclose(*values, atol=1e-9, rtol=0)


def test_meci_checks_tracking_pool_and_dense_solution(td):
    td.converged[2] = False
    with pytest.raises(RuntimeError, match="did not converge"):
        MECI(td, states=(1, 2), track_states=True, buffer_states=1)
    dense = XTDA(td.mf, davidson=False)
    dense.kernel(nstates=2)
    opt = MECI(dense, states=(0, 1), buffer_states=0, max_steps=0)
    opt.kernel()
    assert len(opt.history) == 1


@pytest.fixture(scope="module")
def reference_mf(mol):
    return dft.ROKS(mol, xc="HF").run(conv_tol=1e-12)


@pytest.mark.parametrize("solver,dim", [(XTDA, 22), (SF_TDA_up, 6), (XSF_TDA_down, 19)])
@pytest.mark.parametrize("mode", ["dense", "davidson", "krylov"])
def test_response_root_counts(reference_mf, solver, dim, mode, tmp_path):
    td = solver(reference_mf, method=0, davidson=mode != "dense", davidson_verbose=False,
                davidson_method="krylov" if mode == "krylov" else "davidson")
    path = tmp_path / "roots.npz"
    for n in (np.int64(1), dim, dim + 1):
        e, v = td.kernel(nstates=n, save=True, save_file=path)
        count = min(n, dim)
        assert td.nstates == len(e) == len(td.e) == count
        assert v.shape == td.v.shape == (dim, count)
        with np.load(path, allow_pickle=False) as saved:
            assert saved["nstates"] == count
            assert saved["vectors"].shape == v.shape
            np.testing.assert_allclose(saved["e_ev"], saved["e_ha"] * 27.2113834, atol=1e-12, rtol=0)
            np.testing.assert_allclose(saved["e_ev"], e, atol=1e-12, rtol=0)
            if td.davidson:
                assert saved["converged"].shape == e.shape
                if solver is XTDA:
                    np.testing.assert_array_equal(saved["raw_vectors"], td._raw_v)
            if solver is XSF_TDA_down:
                assert saved["remove"] and saved["fglobal"] == td.fglobal
    for invalid in (-1, 0, True, np.bool_(True), 1.5):
        with pytest.raises(ValueError, match="nstates"):
            td.kernel(nstates=invalid)
        assert td.e is td.v is td.nstates is td.result_file is None
        with pytest.raises(ValueError, match="kernel"):
            td.save_results(path)


@pytest.mark.parametrize("solver", [XTDA, SF_TDA_up, XSF_TDA_down])
def test_reuse_and_failed_solve(reference_mf, solver, tmp_path):
    td = solver(reference_mf, method=0, davidson_verbose=False)
    td.kernel(nstates=3, save=True, save_file=tmp_path / "iter.npz")
    td.dS2 = np.zeros(3)
    td.symmetry_report = {"old": True}
    td.davidson = False
    dense, _ = td.kernel(nstates=1)
    assert td.result_file is td.converged is td.dS2 is None
    assert getattr(td, "symmetry_report", None) is None
    path = td.save_results(tmp_path / "dense", note="test")
    assert path == td.result_file and Path(path) == tmp_path / "dense.npz"
    with np.load(path, allow_pickle=False) as saved:
        assert "raw_vectors" not in saved and "converged" not in saved
        assert saved["note"] == "test" and saved["nstates"] == 1
        np.testing.assert_array_equal(saved["vectors"], td.v)
    td.davidson = True
    td.davidson_method = "krylov"
    roots, _ = td.kernel(nstates=3)
    fresh = solver(reference_mf, method=0, davidson=False)
    expected, _ = fresh.kernel(nstates=3)
    np.testing.assert_allclose(dense, expected[:1], atol=1e-9, rtol=0)
    np.testing.assert_allclose(roots, expected, atol=1e-7, rtol=0)
    assert td.A is td.result_file is getattr(td, "sf_tda_A", None) is None
    assert td.converged.shape == (3,)
    trial = td._raw_v if solver is XTDA else td.v
    td.kernel(nstates=1, init_space=trial[:, 0])
    np.testing.assert_allclose(td.e, fresh.e[:1], atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match="init_space"):
        td.kernel(init_space=np.ones((1, 50)))
    with pytest.raises(ValueError, match="kernel"):
        td.save_results(path)


def test_archive_rejects_conflicts_and_malformed_results(reference_mf, tmp_path):
    td = XTDA(reference_mf, davidson=False)
    td.kernel(nstates=2)
    path = str(tmp_path / "roots")
    for key in ("e_ha", "e_ev", "vectors", "class_name", "method", "method_label", "nstates",
                "converged", "raw_vectors", "SA", "remove", "fglobal"):
        with pytest.raises(ValueError, match=key):
            td.save_results(path, **{key: -999})
    for field, bad in (("nstates", 1), ("e", td.e[:1]), ("v", td.v[:, :1]),
                       ("converged", [True]), ("_raw_v", td.v[:, :1])):
        original = getattr(td, field)
        setattr(td, field, bad)
        with pytest.raises(ValueError, match="root"):
            td.save_results(path)
        setattr(td, field, original)
    assert not list(tmp_path.iterdir())
    assert td.save_results(path) == path + ".npz"


def test_frozen_and_empty_spaces(reference_mf):
    down = XSF_TDA_down(reference_mf, method=0, SA=0, davidson=False)
    e, v = down.kernel(nstates=100, frozen=1)
    assert len(e) == v.shape[1] == down.nstates == 16
    mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", spin=2, verbose=0)
    mf = scf.ROHF(mol).run()
    for solver in (XTDA, SF_TDA_up):
        for iterative in (False, True):
            with pytest.raises(ValueError, match="excitation space"):
                solver(mf, method=0, davidson=iterative).kernel()


def test_finite_difference_state_bounds(reference_mf):
    from XTDDFT.XTDDFT.grad.finite_difference import excited_energy

    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="state"):
            excited_energy(None, {}, invalid, "xsc")
    spec = dict(basis="sto-3g", spin=2)
    ref = XTDA(reference_mf, davidson=False)
    ref.kernel(nstates=22)
    for state in (np.int64(1), 22):
        energy = excited_energy(reference_mf.mol.atom, spec, state, "xsc", xc="HF", davidson_verbose=False)
        assert abs(energy - reference_mf.e_tot - ref.e[state - 1]) < 1e-8
    with pytest.raises(ValueError, match="23"):
        excited_energy(reference_mf.mol.atom, spec, 23, "xsc", xc="HF", davidson_verbose=False)


def test_single_excitation_keeps_vector_axis():
    mol = gto.M(atom="H 0 0 0; H 0 0 .9", charge=1, spin=1, basis="sto-3g", verbose=0)
    mf = dft.ROKS(mol, xc="HF").run()
    td = XTDA(mf, davidson=False, davidson_verbose=False)
    dense, v = td.kernel(nstates=2)
    assert td.nstates == 1 and v.shape == (1, 1)
    td.davidson = True
    for method in ("davidson", "krylov"):
        td.davidson_method = method
        e, v = td.kernel(nstates=2)
        assert td.nstates == 1 and v.shape == (1, 1)
        np.testing.assert_allclose(e, dense, atol=1e-9, rtol=0)
