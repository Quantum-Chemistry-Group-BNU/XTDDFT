"""Electronic steps shared by single-state geometry optimization and MECI."""

from time import perf_counter

import numpy as np
from pyscf import gto, lib
from pyscf.lib import logger

from ..base import _check_solution
from ..nac.nac import _displaced_scf
from ..sf_tda_up import SF_TDA_up
from ..xsf_tda_down import XSF_TDA_down
from ..xtda import XTDA
from ...utils.backend import _asnumpy, xp


def _build_solver_copy(reference_td, mf, nstates):
    """Construct a fresh TDA solver on ``mf`` inheriting all reference options."""
    option_names = (
        "method", "davidson", "davidson_backend", "davidson_method",
        "davidson_verbose", "davidson_matvec_batch_size",
    )
    kernel_options = {"nstates": nstates}
    if isinstance(reference_td, XTDA):
        solver = XTDA
        option_names += (
            "so2st", "dense_batch_size", "jk_batch_size", "jk_block_split", "use_delta_a",
        )
    elif isinstance(reference_td, SF_TDA_up):
        solver = SF_TDA_up
        option_names += ("collinear_samples", "mcol_grad_shift")
    else:
        solver = XSF_TDA_down
        option_names += (
            "SA", "collinear_samples", "delta_a_jk_batch_size",
            "delta_a_diag_j_batch_size", "delta_a_diag_method",
            "delta_a_diag_df_aux_batch_size", "delta_a_diag_df_backend",
            "mcol_grad_shift", "fock_grad_shift",
        )
        kernel_options.update(
            remove=reference_td.re,
            foo=reference_td.foo,
            fglobal=reference_td.fglobal,
        )
    new_td = solver(
        mf,
        df_cache=reference_td.df_cache_config,
        **{name: getattr(reference_td, name) for name in option_names},
    )
    return new_td, kernel_options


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


def _project_amplitudes(prev_td, td):
    """Rotate each hole/particle block into the trial MOs, including phase changes."""
    s = xp.asarray(gto.intor_cross("int1e_ovlp", prev_td.mf.mol, td.mf.mol))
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


def _excited_overlap_matrix(prev_td, curr_td, projected=None):
    """Approximate state overlaps in the common trial MO basis."""
    if projected is None:
        projected = _project_amplitudes(prev_td, curr_td)
    overlap = sum(a.reshape(len(a), -1) @ b.reshape(len(b), -1).T
                  for a, b in zip(projected, _amplitudes(curr_td)))
    return _asnumpy(overlap)


class _GeometrySolver(lib.StreamObject):
    def _needed_nstates(self, states):
        return max(max(states) + max(0, self.buffer_states), self.base.nstates)

    def _solve_response(self, mf, prev_td, states, step_max):
        td, opts = _build_solver_copy(self.base, mf, self._needed_nstates(states))
        warm = td.davidson and self.reuse_td_guess and step_max <= self.scf_guess_max_step
        projected = _project_amplitudes(prev_td, td) if self.track_states or warm else None
        if warm:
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
        ov = _excited_overlap_matrix(prev_td, td, projected) if self.track_states else None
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
