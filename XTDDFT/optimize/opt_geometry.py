"""Single-state molecular optimization with analytic gradients and geomeTRIC."""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from ..grad import _validate_gradient_solution
from ..grad._backend import is_gpu_mf
from ._geometry import _GeometrySolver, _state_energy, _state_gradient
from ..base import _check_solution, _positive_integer
from ...utils.backend import backend


@dataclass
class GeometryStep:
    """Accepted geometry. Energies in Ha, gradients in Ha/Bohr, displacements in Å."""

    step: int
    coords_bohr: np.ndarray
    state: int
    overlap: float
    energy: float
    delta_e: float
    grms: float
    gmax: float
    drms: float
    dmax: float


class GeometryOptimizer(_GeometrySolver):
    """Minimize one root of a completed molecular TDA calculation.

    The initial state is one-based. With tracking, select the largest absolute
    amplitude overlap with the last accepted root among the computed roots.
    Otherwise follow a fixed energy index. Both guesses use the maximum atomic
    displacement cutoff in Bohr. Displacement convergence thresholds are in Å.
    """

    def __init__(self, td, state=1, *, track_states=True, buffer_states=2,
                 max_steps=50, conv_energy=1e-6, conv_grms=3e-4, conv_gmax=4.5e-4,
                 conv_drms=1.2e-3, conv_dmax=1.8e-3, reuse_scf_guess=True,
                 reuse_td_guess=True, scf_guess_max_step=0.25, trajectory_file=None):
        self.state = _positive_integer(state, "state")
        _validate_gradient_solution(td, self.state)
        _check_solution(td, self.state)
        if is_gpu_mf(td.mf) != backend.is_gpu:
            raise ValueError("Geometry optimization backend must match the SCF reference")
        if np.iscomplexobj(td.mf.mo_coeff) or np.iscomplexobj(td.v):
            raise NotImplementedError("Geometry optimization requires real orbitals and amplitudes")
        for name, value in (("max_steps", max_steps), ("buffer_states", buffer_states)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        self.base = td
        self.mol = td.mf.mol
        self.verbose, self.stdout = self.mol.verbose, self.mol.stdout
        self.track_states = track_states
        self.buffer_states = buffer_states
        self.max_steps = max_steps
        self.reuse_scf_guess = reuse_scf_guess
        self.reuse_td_guess = reuse_td_guess
        self.scf_guess_max_step = scf_guess_max_step
        self.trajectory_file = Path(trajectory_file) if trajectory_file is not None else None
        self.thresholds = dict(energy=conv_energy, grms=conv_grms, gmax=conv_gmax,
                               drms=conv_drms, dmax=conv_dmax)
        if any(not np.isfinite(x) or x <= 0 for x in self.thresholds.values()):
            raise ValueError("Convergence thresholds must be finite and positive")
        if not np.isfinite(scf_guess_max_step) or scf_guess_max_step < 0:
            raise ValueError("scf_guess_max_step must be finite and non-negative")
        self.converged = False
        self.history = []
        self.td_opt = self.mol_opt = None

    def _evaluate(self, coords):
        state, overlap = self.state, np.nan
        if not self.history:
            td = self.base
            if not self.track_states or td.nstates >= self._needed_nstates((state,)):
                ov = None
            else:
                td, ov = self._solve_response(td.mf, td, (state,), 0.)
        else:
            state = self.history[-1].state
            delta = coords - self.history[-1].coords_bohr
            step_max = np.linalg.norm(delta.reshape(-1, 3), axis=1).max()
            start = perf_counter()
            dm = self.td_opt.mf.make_rdm1() if self.reuse_scf_guess else None
            td, ov = self._solve_at_coords(coords, dm, (state,), step_max, self.td_opt)
            self.timings["scf"].append(self._scf_seconds)
            self.timings["excitation"].append(perf_counter() - start - self._scf_seconds)
        if ov is not None:
            scores = np.abs(ov[state - 1])
            state = int(scores.argmax()) + 1
            overlap = float(scores[state - 1])
            if not np.isfinite(overlap) or overlap < 1e-12:
                raise RuntimeError("Target root lost. Increase buffer_states or reduce the step.")
            if overlap < 0.5:
                logger.warn(self, "Weak root overlap %.4f, check the target state", overlap)
        start = perf_counter()
        grad = _state_gradient(td, state)
        self.timings["gradient"].append(perf_counter() - start)
        if grad.shape != (self.mol.natm, 3) or not np.isfinite(grad).all():
            raise RuntimeError("Invalid excited-state gradient")
        return td, state, overlap, grad

    def _record(self, opt, trial):
        from geometric.step import calc_drms_dmax

        td, state, overlap = trial
        de = drms = dmax = np.nan
        if self.history:
            de = opt.E - self.history[-1].energy
            drms, dmax = calc_drms_dmax(opt.X, opt.Xprev)
        grms, gmax = opt.calcGradNorm()
        rec = GeometryStep(opt.Iteration, opt.X.copy(), state, overlap, opt.E,
                           de, grms, gmax, drms, dmax)
        self.history.append(rec)
        self.td_opt = td
        self.mol_opt = td.mf.mol.copy()
        if self.trajectory_file is not None:
            with self.trajectory_file.open("a" if rec.step else "w", encoding="utf-8") as stream:
                stream.write(f"{self.mol.natm}\nstep={rec.step} root={state} E={rec.energy:.12f} Ha\n")
                for i, (x, y, z) in enumerate(self.mol_opt.atom_coords(unit="Angstrom")):
                    stream.write(f"{self.mol.atom_pure_symbol(i):3s} {x:16.10f} {y:16.10f} {z:16.10f}\n")
        score = f"{overlap:.5f}" if np.isfinite(overlap) else "n/a"
        rows = [f"\n===== Geometry Step {rec.step}   Root {state}   |Overlap| {score}   E {opt.E:.12f} Ha =====",
                f" E(SCF)={float(td.mf.e_tot):.12f} Ha    omega[{state}]={float(td.e[state - 1]):.12f} Ha",
                " Item                           Value      Threshold     Converged?"]
        labels = ("|Energy change| (Ha)", "RMS gradient (Ha/Bohr)", "Max gradient (Ha/Bohr)",
                  "RMS displacement (Å)", "Max displacement (Å)")
        for label, value, limit in zip(labels, (abs(de), grms, gmax, drms, dmax), self.thresholds.values()):
            if np.isfinite(value):
                rows.append(f" {label:24s} {value:13.6e}  {limit:13.6e}     {'YES' if value < limit else 'NO'}")
            else:
                rows.append(f" {label:24s} {'n/a':>13}  {limit:13.6e}     n/a")
        logger.note(self, "%s", "\n".join(rows))
        self.stdout.flush()

    def kernel(self):
        """Return the last accepted molecule. Check converged before using its energy."""
        from pyscf.geomopt.geometric_solver import PySCFEngine
        from geometric.internal import DelocalizedInternalCoordinates
        from geometric.optimize import Optimizer, OPT_STATE
        from geometric.params import OptParams

        self.converged = False
        self.history = []
        self.td_opt = self.mol_opt = None
        self.timings = {"scf": [], "excitation": [], "gradient": []}
        _check_solution(self.base, self.state)

        class Engine(PySCFEngine):
            # Equal coordinates can have different tracked roots. Bypass the coordinate-only cache.
            def calc(engine, coords, dirname, read_data=False):
                td, state, overlap, grad = self._evaluate(coords)
                engine.trial = td, state, overlap
                return dict(energy=_state_energy(td, state), gradient=grad.ravel())

        engine = Engine(self)
        engine.M.build_topology()
        ic = DelocalizedInternalCoordinates(engine.M, build=True, connect=False, addcart=False)
        # geomeTRIC checks maxiter before rejection. Let the last trial finish its acceptance test.
        params = OptParams(maxiter=self.max_steps + 1,
                           **{"convergence_" + k: v for k, v in self.thresholds.items()})
        with TemporaryDirectory(dir=lib.param.TMPDIR) as work:
            opt = Optimizer(self.mol.atom_coords().ravel(), engine.M, ic, engine, work,
                            params, print_info=False)
            opt.calcEnergyForce()
            opt.prepareFirstStep()
            self._record(opt, engine.trial)
            while opt.Iteration < self.max_steps:
                opt.step()
                if opt.state == OPT_STATE.SKIP_EVALUATION:
                    continue
                opt.calcEnergyForce()
                trial_coords = opt.X.copy()
                opt.evaluateStep()
                if not np.array_equal(trial_coords, opt.X):
                    logger.note(self, "Geometry step %d rejected, retaining root %d",
                                opt.Iteration, self.history[-1].state)
                    continue
                self._record(opt, engine.trial)
                if opt.state == OPT_STATE.CONVERGED:
                    self.converged = True
                    break
                if opt.state == OPT_STATE.FAILED:
                    break
        if self.converged:
            logger.note(self, "Geometry optimization converged in %d steps", opt.Iteration)
        else:
            logger.warn(self, "Geometry optimization did not converge in %d steps", opt.Iteration)
        return self.mol_opt
