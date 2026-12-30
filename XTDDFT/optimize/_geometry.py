"""Electronic steps shared by single-state geometry optimization and MECI."""

from time import perf_counter

import numpy as np
from pyscf import gto, lib
from pyscf.lib import logger

from ..base import _check_solution
from ..nac.nac import _build_solver_copy, _displaced_scf
from ..xsf_tda_down import XSF_TDA_down
from ..xtda import XTDA
from ...utils.backend import _asnumpy, xp
from ...utils.overlap import wavefunction_overlap


def _state_energy(td, state):
    if state == 0:
        return float(td.mf.e_tot)
    return float(td.mf.e_tot) + float(td.e[state - 1])


def _state_gradient(td, state):
    if state == 0:
        grad_obj = td.mf.nuc_grad_method()
        if getattr(td.mf, "with_df", None) is not None:
            grad_obj.auxbasis_response = True
        return np.asarray(_asnumpy(grad_obj.kernel()), dtype=float)
    return np.asarray(_asnumpy(td.nuc_grad_method(state=state).kernel()), dtype=float)


def _orbitals(td):
    ctx = td.ctx
    if isinstance(td, XTDA):
        return ((ctx.orbo_a, ctx.orbv_a), (ctx.orbo_b, ctx.orbv_b))
    if isinstance(td, XSF_TDA_down):
        return ((ctx.orbo_a, ctx.orbv_b),)
    return ((ctx.orbo_b, ctx.orbv_a),)


def _amplitudes(td):
    v = xp.asarray(td.v)
    if isinstance(td, XTDA):
        return td._full_spin_conserving_amplitudes(v)
    if isinstance(td, XSF_TDA_down):
        cv, co, ov, oo = td._split_block_vectors(v.T)
        return (xp.concatenate((xp.concatenate((co, cv), axis=2),
                                xp.concatenate((oo, ov), axis=2)), axis=1),)
    return (v.T.reshape(-1, td.nc, td.nv),)


def _project_amplitudes(prev_td, td, ao_overlap=None):
    """Rotate each hole/particle block into the trial MOs, including phase changes."""
    if ao_overlap is None:
        ao_overlap = gto.intor_cross("int1e_ovlp", prev_td.mf.mol, td.mf.mol)
    s = xp.asarray(ao_overlap)
    return tuple((hp.T @ s @ h).T @ a @ (pp.T @ s @ p)
                 for a, (hp, pp), (h, p) in zip(
                     _amplitudes(prev_td), _orbitals(prev_td), _orbitals(td)))


def _initial_space(prev_td, projected):
    if isinstance(prev_td, XSF_TDA_down):
        # The OO projector depends only on the open-shell count and remove flag.
        x, nc, no = projected[0], prev_td.nc, prev_td.no
        return prev_td._join_block_vectors(x[:, :nc, no:], x[:, :nc, :no],
                                           x[:, nc:, no:], x[:, nc:, :no])
    # XTDA Davidson consumes PySCF alpha|beta order, not the public tensor order.
    return xp.hstack([a.reshape(len(a), -1) for a in projected])


def _excited_overlap_matrix(prev_td, curr_td, projected=None, ao_overlap=None):
    """Compare excited roots only. State 0 remains the SCF reference."""
    if all(td.mf.mo_coeff.ndim == 2 and
           (not isinstance(td, XSF_TDA_down) or not td.SA or (td.re and td.no >= 2))
           for td in (prev_td, curr_td)):
        overlap = wavefunction_overlap(prev_td, curr_td, ao_overlap=ao_overlap)[1:, 1:]
    else:
        # Unrestricted orbitals and unprojected finite-spin XSF lack a V3 basis.
        if projected is None:
            projected = _project_amplitudes(prev_td, curr_td, ao_overlap)
        overlap = sum(a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
                      for a, b in zip(projected, _amplitudes(curr_td)))
        overlap = _asnumpy(overlap)
    if not np.isfinite(overlap).all():
        raise RuntimeError("Non-finite overlap during state tracking")
    return overlap


class _GeometrySolver(lib.StreamObject):
    def _needed_nstates(self, states):
        return max(max(states) + max(0, self.buffer_states), self.base.nstates)

    def _solve_response(self, mf, prev_td, states, step_max):
        td, opts = _build_solver_copy(self.base, mf, self._needed_nstates(states))
        warm = td.davidson and self.reuse_td_guess and step_max <= self.scf_guess_max_step
        projected = ao_overlap = None
        if warm:
            # The Davidson guess and state tracking use the same cross-geometry AO integral.
            ao_overlap = gto.intor_cross("int1e_ovlp", prev_td.mf.mol, td.mf.mol)
            projected = _project_amplitudes(prev_td, td, ao_overlap)
            opts["init_space"] = _initial_space(prev_td, projected)
        try:
            td.kernel(**opts)
            _check_solution(td, max(states))
        except RuntimeError:
            if "init_space" not in opts:
                raise
            logger.warn(self, "Retrying response with default Davidson guesses")
            del opts["init_space"]
            td.kernel(**opts)
            _check_solution(td, max(states))
        ov = None
        if self.track_states:
            ov = _excited_overlap_matrix(prev_td, td, projected, ao_overlap)
        return td, ov

    def _solve_at_coords(self, coords_bohr, prev_dm, states, step_max, prev_td):
        start = perf_counter()
        mol = self.mol.copy()
        mol.set_geom_(coords_bohr.reshape(-1, 3), unit="Bohr")
        mf = _displaced_scf(self.base.mf, mol)
        mf.direct_scf = False
        mf.converged = False
        if self.reuse_scf_guess and prev_dm is not None and step_max <= self.scf_guess_max_step:
            mf.kernel(dm0=prev_dm)
        if not mf.converged:
            mf.kernel(dm0=mf.get_init_guess(mol))
        if not mf.converged:
            raise RuntimeError("SCF did not converge during geometry optimization")
        self._scf_seconds = perf_counter() - start
        return self._solve_response(mf, prev_td, states, step_max)
