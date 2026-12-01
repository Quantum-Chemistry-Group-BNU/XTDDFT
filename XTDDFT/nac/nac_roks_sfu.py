"""Analytic nonadiabatic couplings for molecular CPU ROKS SF-TDA-up."""

import numpy as np
from pyscf import lib

from ..base import _get_mo_fock, _is_gpu_mf, mf_info
from ..grad import _reference_family
from ..grad._backend import validate_gradient_backend
from ..grad.gradient_roks_sc import _RO2U, _contract_xc_kernel
from ..sf_tda_up import SF_TDA_up
from ...utils.backend import _asnumpy
from ...utils.hxc_part import _use_short_range_k, _xc_response_params
from ...utils.nac_tools import (
    _contract_eri, _contract_one_electron, _contract_xc_derivative,
    _contract_mixed_sf_xc, _roks_multipliers, _sym, _transition_exchange_potential,
)
from .nac import _check_solution, _state_pairs


class AnalyticNAC(lib.StreamObject):
    """Fixed-grid ROKS SF-TDA-up derivative couplings in bohr^-1.

    After td.kernel(), call AnalyticNAC(td, pairs).kernel(). State 0 denotes
    the ROKS reference. Positive labels select the converged SF-up roots
    starting at 1. Reference-to-SF-up couplings vanish by spin selection.
    """

    def __init__(self, td, pairs=(0, 1)):
        validate_gradient_backend(td.mf)
        if not isinstance(td, SF_TDA_up) or _is_gpu_mf(td.mf) or _reference_family(td.mf) != "roks":
            raise NotImplementedError("Analytic NAC requires molecular CPU ROKS/SF-TDA-up")
        self.base = td
        self.mol = td.mf.mol
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.pairs = _state_pairs(pairs)
        self.de = None

    def kernel(self):
        """Return {(state_i, state_j): array(natm, 3)} for the requested pairs."""
        self.de = None
        td, mol = self.base, self.mol
        mf = td.mf
        pairs = _state_pairs(self.pairs)
        _check_solution(td, int(pairs.max()))
        energies, vectors = _asnumpy(td.e), _asnumpy(td.v)
        if np.iscomplexobj(vectors) or np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("NAC currently requires real orbitals and amplitudes")

        unique_pairs = {tuple(sorted((int(i), int(j)))) for i, j in pairs}
        excited_pairs = {(i, j) for i, j in unique_pairs if 0 < i < j}
        results = {
            pair: np.zeros((mol.natm, 3)) for pair in unique_pairs - excited_pairs
        }
        if excited_pairs:
            if mf.do_nlc():
                raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")
            _, occ, spin_coeff = mf_info(mf)
            coeff = spin_coeff[0]
            nmo = coeff.shape[1]
            fock = np.asarray(_get_mo_fock(mf, spin_coeff, occ))
            grid_options = {"grids": mf.grids} if getattr(mf, "second_grids", None) is not None else {}
            response = mf.gen_response(spin_coeff, occ, hermi=1, **grid_options)
            reference = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)
            reference_charge = reference.sum(axis=0)
            mf_grad = mf.nuc_grad_method()
            hcore_deriv = mf_grad.hcore_generator(mol)
            s1 = mf_grad.get_ovlp(mol)
            rows = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]
            tdro = _RO2U(self, mf)
            xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)
            exchange = (omega, alpha, hyb)
            # RI short-range exchange must use the metric of the actual energy path.
            reference_exchange = (-omega, hyb, 0.0) if omega and alpha == 0 else exchange
            transition_exchange = (omega if abs(omega) > 1e-10 else 0.0, alpha, hyb)
            if td.davidson and _use_short_range_k(omega, alpha, hyb):
                transition_exchange = (-omega, hyb, 0.0)
            core = slice(td.nc)
            virtual = slice(td.nc + td.no, None)

            for i, j in sorted(excited_pairs):
                gap = energies[j - 1] - energies[i - 1]
                if gap == 0:
                    raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
                left, right = np.zeros((2, nmo, nmo))
                left[core, virtual] = vectors[:, i - 1].reshape(td.nc, td.nv)
                right[core, virtual] = vectors[:, j - 1].reshape(td.nc, td.nv)
                left_ao, right_ao = (coeff @ x @ coeff.T for x in (left, right))
                transition = td.transition_density_matrix(state_f=i, state_i=j)
                gamma_spin = np.stack((transition[:nmo, :nmo], transition[nmo:, nmo:]))
                gamma = gamma_spin.sum(axis=0)
                t = _sym(gamma_spin)
                t_ao = coeff @ t @ coeff.T

                fl, fr, kxc = _contract_mixed_sf_xc(td, spin_coeff, occ, left_ao, right_ao, xctype)
                vl, vr = (
                    coeff.T @ (
                        fx[0] - _transition_exchange_potential(mf, dm, transition_exchange)
                        if hybrid else fx[0]
                    ) @ coeff
                    for fx, dm in ((fl, left_ao), (fr, right_ao))
                )
                # Q[p,q] differentiates column p in the direction of column q.
                matrix_q = 2 * (t @ fock + occ[:, :, None] * (
                    coeff.T @ (response(t_ao) + kxc[:, 0]) @ coeff
                )).sum(axis=0)
                matrix_q += left @ vr.T + left.T @ vr + right @ vl.T + right.T @ vl
                q = gamma.T + matrix_q / gap
                z_ao, w = _roks_multipliers(q, coeff, occ, fock, response, td.nc, td.no)
                relaxed = z_ao + t_ao / gap

                f_rel, _, vxc, _ = _contract_xc_kernel(
                    tdro, mf.xc, relaxed, with_vxc=True, with_kxc=False,
                    max_memory=mf.max_memory,
                )
                density_xc = f_rel[:, 1:] + kxc[:, 1:] / gap
                metric = coeff @ (gamma.T - 2 * w) @ coeff.T
                de = _contract_eri(mf_grad, rows, reference_charge[None], relaxed.sum(axis=0)[None])
                if hybrid and reference_exchange == transition_exchange:
                    de -= _contract_eri(
                        mf_grad, rows, np.concatenate((reference, left_ao[None] / gap)),
                        np.concatenate((relaxed, right_ao[None])), reference_exchange,
                    )
                elif hybrid:
                    de -= _contract_eri(mf_grad, rows, reference, relaxed, reference_exchange)
                    de -= _contract_eri(
                        mf_grad, rows, left_ao[None] / gap, right_ao[None], transition_exchange,
                    )
                de += _contract_one_electron(
                    hcore_deriv, s1, rows, metric, reference, relaxed, vxc, density_xc,
                )
                de += (
                    _contract_xc_derivative(fl[None, 1:], _sym(right_ao)[None], rows)
                    + _contract_xc_derivative(fr[None, 1:], _sym(left_ao)[None], rows)
                ) / gap
                results[i, j] = de

        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
