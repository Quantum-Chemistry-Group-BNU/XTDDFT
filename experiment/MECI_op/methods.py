"""Alternative / baseline single-ended MECI optimizers kept for comparison.

Contains:
  - ``PenaltyMECI``: Levine-Coe-Martinez (2008) sequential smoothed penalty.
  - ``BPUMECI``: Maeda-Ohno-Morokuma (2010) gradient-only updated branching plane.
  - ``PureGPMECI``: Single-stage composed-step GP without the far-seam approach phase.
"""

import numpy as np
from pyscf.lib import logger

from XTDDFT.XTDDFT.optimize.MECI import (
    MECI,
    _cap_step,
    _damped_bfgs_update,
    _initial_model_hessian,
    _subspace_newton_step,
)
from XTDDFT.utils.backend import _asnumpy


class PenaltyMECI(MECI):
    """Levine-Coe-Martinez (2008) sequential smoothed penalty MECI optimizer."""

    def __init__(self, td, states=(1, 2), *, penalty_alpha=0.02, penalty_sigma=3.5, **kwargs):
        super().__init__(
            td,
            states=states,
            switch_gap=-1.0,
            approach_alpha=penalty_alpha,
            approach_sigma=penalty_sigma,
            **kwargs,
        )

    def _is_converged(self, rec):
        gap_ok = rec.gap <= self.conv_gap
        grms_ok = rec.g_seam_rms <= self.conv_grms
        gmax_ok = rec.g_seam_max <= self.conv_gmax
        drms_ok = rec.step_rms <= self.conv_drms
        dmax_ok = rec.step_max <= self.conv_dmax
        return gap_ok and grms_ok and gmax_ok and drms_ok and dmax_ok

    def kernel(self):
        self.converged = False
        self.history = []
        self._emit_route_diagnostics()

        coords = np.asarray(self.mol.atom_coords(unit="Bohr"), dtype=float).ravel()
        B = _initial_model_hessian(self.mol, coords)
        trust_radius = self.max_step
        min_trust = min(1e-4, 0.05 * self.max_step)
        sigma = self.approach_sigma

        td, rec, _, _, P_int, _ = self._evaluate_geometry(
            0, coords, None, None, self.states, None, None, None,
        )
        self.history.append(rec)
        self._write_xyz(coords, rec)
        self._log_step(rec, trust_radius)

        if self._is_converged(rec):
            self.converged = True
            self.mol_opt = td.mf.mol.copy()
            self.td_opt = td
            return self.mol_opt

        prev_td, prev_rec = td, rec
        prev_dm = _asnumpy(td.mf.make_rdm1())

        for step in range(1, self.max_steps + 1):
            self.approach_sigma = sigma
            f_prev, g_prev = self._approach_value_grad(
                prev_rec.e_mean, prev_rec.gap, prev_rec.g_mean, prev_rec.g_diff, sigma=sigma,
            )
            trial_step = _cap_step(_subspace_newton_step(P_int, B, g_prev), trust_radius)
            accepted = False
            accepted_bundle = None
            step_trust = trust_radius

            for bt in range(6):
                cand_coords = coords + trial_step
                try:
                    cand_td, cand_rec, cand_x, cand_y, cand_P_int, _ = (
                        self._evaluate_geometry(
                            step, cand_coords, prev_td, prev_dm, prev_rec.states, None, None, trial_step,
                        )
                    )
                except RuntimeError:
                    step_trust *= 0.5
                    trial_step = 0.5 * trial_step
                    continue
                f_cand, _ = self._approach_value_grad(
                    cand_rec.e_mean, cand_rec.gap, cand_rec.g_mean, cand_rec.g_diff, sigma=sigma,
                )
                if f_cand <= f_prev + 1e-7:
                    accepted = True
                    accepted_bundle = (cand_coords, trial_step, cand_td, cand_rec, cand_P_int)
                    trust_radius = min(self.max_step, 1.25 * trust_radius) if bt == 0 else max(min_trust, step_trust)
                    break
                step_trust *= 0.5
                trial_step = 0.5 * trial_step

            if not accepted:
                trust_radius *= 0.25
                if trust_radius < min_trust:
                    logger.warn(self, "PenaltyMECI stalled at step %d", step)
                    break
                continue

            coords, used_step, td, rec, P_int = accepted_bundle
            _, g_curr = self._approach_value_grad(rec.e_mean, rec.gap, rec.g_mean, rec.g_diff, sigma=sigma)
            _, g_old = self._approach_value_grad(prev_rec.e_mean, prev_rec.gap, prev_rec.g_mean, prev_rec.g_diff, sigma=sigma)
            if rec.int_rank != prev_rec.int_rank:
                B = _initial_model_hessian(self.mol, coords)
            else:
                B = _damped_bfgs_update(B, P_int @ used_step, P_int @ (g_curr - g_old))
            if rec.gap > self.conv_gap and rec.g_seam_rms <= 3.0 * self.conv_grms:
                sigma *= 2.0
                B = _initial_model_hessian(self.mol, coords)
                logger.info(self, "Increasing penalty sigma to %.2f", sigma)

            self.history.append(rec)
            self._write_xyz(coords, rec)
            self._log_step(rec, trust_radius)
            if self._is_converged(rec):
                self.converged = True
                break
            prev_td, prev_rec = td, rec
            prev_dm = _asnumpy(td.mf.make_rdm1())

        self.mol_opt = td.mf.mol.copy()
        self.td_opt = td
        return self.mol_opt


class BPUMECI(MECI):
    """Gradient-only Maeda-Ohno-Morokuma (2010) Updated Branching Plane MECI."""

    def __init__(self, td, states=(1, 2), **kwargs):
        kwargs.setdefault("switch_gap", np.inf)
        super().__init__(td, states=states, **kwargs)
        self._nac_cls = None


class PureGPMECI(MECI):
    """Single-stage composed-step GP without the far-seam approach stage."""

    def __init__(self, td, states=(1, 2), **kwargs):
        kwargs.setdefault("switch_gap", np.inf)
        super().__init__(td, states=states, **kwargs)
