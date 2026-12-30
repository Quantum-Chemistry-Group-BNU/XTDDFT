"""Cross-geometry response guesses and accepted-state tracking."""

from io import StringIO
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.optimize import GeometryOptimizer, MECI, _geometry
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA


def _response(ref=dft.ROKS, solver=XSF_TDA_down, nstates=3):
    mol = gto.M(atom="C 0 0 0; H .9 0 .6; H -.9 0 .6", spin=2, basis="6-31g", verbose=0)
    mf = ref(mol, xc="HF").run(conv_tol=1e-11)
    td = solver(mf, method=0 if solver is XTDA else 2, davidson_verbose=False)
    td.kernel(nstates=nstates)
    return td


@pytest.mark.parametrize("ref", [dft.ROKS, dft.UKS])
@pytest.mark.parametrize("solver", [XTDA, SF_TDA_up, XSF_TDA_down])
def test_projected_initial_space(ref, solver):
    td = _response(ref, solver)
    projected = _geometry._project_amplitudes(td, td)
    guess = _geometry._initial_space(td, projected)
    expected = td._raw_v if solver is XTDA else td.v
    np.testing.assert_allclose(guess, expected.T, atol=1e-10)
    np.testing.assert_allclose(_geometry._excited_overlap_matrix(td, td), np.eye(3), atol=1e-10)
    coords = td.mol.atom_coords().ravel()
    coords[3] += 0.005
    opt = MECI(td, buffer_states=1, reuse_td_guess=True)
    warm, ov = opt._solve_at_coords(coords, td.mf.make_rdm1(), (1, 2), .005, td)
    opt.reuse_td_guess = False
    cold, cold_ov = opt._solve_at_coords(coords, td.mf.make_rdm1(), (1, 2), .005, td)
    if ref is dft.ROKS:
        for trial, actual in ((warm, ov), (cold, cold_ov)):
            np.testing.assert_allclose(actual, td.overlap(trial)[1:, 1:], rtol=0, atol=2e-12)
    else:
        projected = _geometry._project_amplitudes(td, warm)
        expected = sum(a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
                       for a, b in zip(projected, _geometry._amplitudes(warm)))
        np.testing.assert_allclose(ov, expected, rtol=0, atol=2e-12)
    np.testing.assert_allclose(warm.e, cold.e, rtol=0, atol=2e-7)
    assert np.all(np.max(abs(ov), axis=1) > .95)


def test_guess_fallback_and_cutoff(monkeypatch):
    td = _response()
    opt = GeometryOptimizer(td)
    calls = []
    original = XSF_TDA_down.kernel

    def solve(self, **kwargs):
        calls.append("init_space" in kwargs)
        original(self, **kwargs)
        if calls[-1]:
            self.converged[-1] = False

    monkeypatch.setattr(XSF_TDA_down, "kernel", solve)
    with patch.object(_geometry.gto, "intor_cross", wraps=gto.intor_cross) as cross:
        trial, ov = opt._solve_response(td.mf, td, (1,), .01)
        cross.assert_called_once()
    np.testing.assert_allclose(ov, td.overlap(trial)[1:, 1:], rtol=0, atol=2e-12)
    opt._solve_response(td.mf, td, (1,), .26)
    assert calls == [True, False, False]


def test_geometry_convergence(tmp_path):
    pytest.importorskip("geometric")
    from XTDDFT.XTDDFT.nac.MECI import MECI as legacy
    assert legacy is MECI
    td = _response(nstates=1)
    initial = td.mol.atom_coords().copy()
    xyz = tmp_path / "opt.xyz"
    opt = GeometryOptimizer(td, trajectory_file=xyz)
    opt.stdout = StringIO()
    opt.verbose = 4
    mol = opt.kernel()
    assert opt.converged and len(opt.history) > 1
    assert "Converged?" in opt.stdout.getvalue() and "RMS displacement" in opt.stdout.getvalue()
    assert xyz.read_text().count("step=") == len(opt.history)
    assert opt.td_opt.nstates >= 3 and td.nstates == 1
    np.testing.assert_array_equal(initial, td.mol.atom_coords())
    np.testing.assert_allclose(mol.atom_coords().ravel(), opt.history[-1].coords_bohr)
    assert opt.history[-1].energy == _geometry._state_energy(opt.td_opt, opt.history[-1].state)


@pytest.mark.parametrize("disp", ["d3zero", "d3bj"])
def test_dispersion_energy_and_gradient(disp):
    pytest.importorskip("geometric")
    dftd3 = pytest.importorskip("pyscf.dispersion.dftd3")
    mol = gto.M(atom="C 0 0 0; H .9 0 .6; H -.9 0 .6", spin=2, basis="6-31g", verbose=0)
    mf = dft.ROKS(mol, xc="pbe0").density_fit()
    mf.grids.level = 0
    mf.disp = disp
    mf.run(conv_tol=1e-11)
    td = XTDA(mf, davidson_verbose=False)
    td.kernel(nstates=3)
    opt = GeometryOptimizer(td, max_steps=1)
    opt.kernel()
    assert len(opt.history) == 2
    for step, solution in zip(opt.history, (td, opt.td_opt)):
        mf = solution.mf
        d3 = dftd3.DFTD3Dispersion(mf.mol, xc="pbe0", version=disp).get_dispersion(grad=True)
        bare = mf.energy_elec()[0] + mf.energy_nuc() + solution.e[step.state - 1]
        assert step.energy - bare == pytest.approx(float(d3["energy"]), abs=1e-9)
        grad = _geometry._state_gradient(solution, step.state) + d3["gradient"]
        assert step.grms == pytest.approx(np.linalg.norm(grad) / np.sqrt(mol.natm), abs=1e-10)


def test_dispersion_requires_consistent_scf():
    pytest.importorskip("geometric")
    td = _response()
    td.mf.disp = "d3bj"
    with pytest.raises(ValueError, match="before SCF"):
        GeometryOptimizer(td, max_steps=0).kernel()


def test_frozen_atoms(tmp_path):
    pytest.importorskip("geometric")
    td = _response()
    initial = td.mol.atom_coords()
    path = tmp_path / "constraints.txt"
    path.write_text("$freeze\nxyz 2-3\n$end\n")
    opt = GeometryOptimizer(td, constraints=path)
    opt.stdout = StringIO()
    opt.verbose = 4
    mol = opt.kernel()
    assert opt.converged and "Max constraint" in opt.stdout.getvalue()
    for step in opt.history:
        np.testing.assert_allclose(step.coords_bohr.reshape(-1, 3)[1:], initial[1:], rtol=0, atol=1e-6)
        assert step.cmax < 1e-6
    assert np.linalg.norm(mol.atom_coords()[0] - initial[0]) > 1e-3
    grad = _geometry._state_gradient(opt.td_opt, opt.history[-1].state)
    # Only carbon can move, so its full gradient must match the projected maximum.
    assert opt.history[-1].gmax == pytest.approx(np.linalg.norm(grad[0]), abs=1e-8)


def test_set_distance(tmp_path):
    pytest.importorskip("geometric")
    path = tmp_path / "constraints.txt"
    path.write_text("$set\ndistance 1 2 1.12\n$end\n")
    opt = GeometryOptimizer(_response(), constraints=str(path))
    coords = opt.kernel().atom_coords(unit="Angstrom")
    assert opt.converged and opt.history[0].cmax > 0.01
    assert np.linalg.norm(coords[0] - coords[1]) == pytest.approx(1.12, abs=1e-6)


@pytest.mark.parametrize("text", ["$freeze\n$end", "$scan\ndistance 1 2 1.0 1.1 2\n$end"])
def test_invalid_constraints(tmp_path, text):
    pytest.importorskip("geometric")
    path = tmp_path / "constraints.txt"
    path.write_text(text)
    opt = GeometryOptimizer(_response(), constraints=path)
    with pytest.raises(ValueError, match="No constraints|Unsupported section"):
        opt.kernel()
    assert not opt.history


def test_rejected_step_does_not_change_root_or_guess(monkeypatch):
    pytest.importorskip("geometric")

    td = _response()
    opt = GeometryOptimizer(td, max_steps=2)
    original = opt._solve_at_coords
    origins = []

    def swapped(coords, dm, states, step_max, prev_td):
        origins.append((states, prev_td))
        trial, ov = original(coords, dm, states, step_max, prev_td)
        trial.e = trial.e[[1, 0, 2]]
        trial.v = -trial.v[:, [1, 0, 2]]
        if len(origins) == 1:
            trial.e[1] += 1.  # Force geomeTRIC to reject the first trial.
        return trial, -ov[:, [1, 0, 2]]

    monkeypatch.setattr(opt, "_solve_at_coords", swapped)
    with patch("XTDDFT.XTDDFT.optimize.opt_geometry._state_gradient",
               wraps=_geometry._state_gradient) as gradient:
        opt.kernel()
    assert not opt.converged and origins == [((1,), td), ((1,), td)]
    assert [(r.step, r.state) for r in opt.history] == [(0, 1), (2, 2)]
    assert [call.args[1] for call in gradient.call_args_list] == [1, 2, 2]
    assert opt.history[-1].energy == _geometry._state_energy(opt.td_opt, 2)


def test_fixed_root_without_tracking(tmp_path):
    pytest.importorskip("geometric")
    td = _response()
    opt = GeometryOptimizer(td, state=2, track_states=False, reuse_td_guess=False,
                            max_steps=1, trajectory_file=tmp_path / "fixed.xyz")
    with patch.object(_geometry, "_project_amplitudes", side_effect=AssertionError):
        opt.kernel()
    assert not opt.converged and len(opt.history) == 2
    assert all(rec.state == 2 and np.isnan(rec.overlap) for rec in opt.history)
    assert opt.history[-1].energy == _geometry._state_energy(opt.td_opt, 2)
