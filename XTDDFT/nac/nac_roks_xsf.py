"""Analytic derivative couplings for molecular CPU ROKS/ROHF XSF-TDA-down."""

import numpy as np
from pyscf import lib, scf

from ..base import _get_hf_mo_fock, _get_jk, _get_mo_fock, _is_gpu_mf, mf_info
from ..grad._backend import validate_gradient_backend
from ..grad.gradient_roks_sc import _RO2U, _contract_xc_kernel
from ..xsf_tda_down import XSF_TDA_down
from ...utils.hxc_part import _use_short_range_k, _xc_response_params
from ...utils.nac_tools import (
    _contract_eri, _contract_mixed_sf_xc, _contract_one_electron,
    _contract_xc_derivative, _roks_multipliers, _sym, _transition_exchange_potential,
)
from .nac import _check_solution, _state_pairs


_FULL_EXCHANGE = (0.0, 1.0, 1.0)


def _hf_response(mf, density):
    j, k = _get_jk(mf, density, hermi=1, batch=True)
    return np.asarray(j).sum(axis=0) - np.asarray(k)


def _delta_weights(td, left, right):
    """Contract the finite-spin table against one pair in code's hole-first order.

    Return MO weights for the two full-range HF Focks and coefficient
    matrices for the independent J/K contractions between CV, CO, OV, OO.
    """
    j, k = np.zeros((2, 4, 4))
    weights = np.zeros((2, td.nc + td.no + td.nv, td.nc + td.no + td.nv))
    if td.fglobal == 0 or (td.SA == 0 and td.davidson):
        return weights, j, k

    # The dense solver retains the diagonal-block correction with Si=1e10 for SA=0.
    spin = td.no / 2 if td.SA else 1e10
    denominator = 2 * spin - 1
    core, opened, virtual = slice(td.nc), slice(td.nc, td.nc + td.no), slice(td.nc + td.no, None)
    lcv, lco, lov, loo = left
    rcv, rco, rov, roo = right
    alpha, beta = weights
    fs = np.zeros_like(alpha)
    fs[core, core] = rcv @ lcv.T / spin + 2 * (rco @ lco.T) / denominator
    fs[virtual, virtual] = lcv.T @ rcv / spin + 2 * (lov.T @ rov) / denominator
    cv, co, ov, oo = range(4)
    # CO and OV diagonal-block ERIs put each excitation into one Coulomb pair.
    j[co, co] = j[ov, ov] = -1 / denominator

    if td.SA > 1:
        b = np.sqrt((2 * spin + 1) / (2 * spin)) - 1
        beta[virtual, opened] = b * (lcv.T @ rco + rcv.T @ lco)
        alpha[opened, core] = -b * (rov @ lcv.T + lov @ rcv.T)
        j[co, ov] = j[ov, co] = 1 / denominator
        k[cv, co] = k[co, cv] = k[cv, ov] = k[ov, cv] = -b
        k[co, ov] = k[ov, co] = -1 / denominator

    if td.SA > 2 and td.foo != 0:
        c = np.sqrt((2 * spin + 1) / denominator)
        e = np.sqrt(2 * spin / denominator) - 1
        d = 1 / np.sqrt(2 * spin * denominator)
        # These trace terms vanish for the traceless OO embedding, up to roundoff.
        tr_l, tr_r = np.trace(loo), np.trace(roo)
        fs[core, virtual] = td.foo * c / spin * (lcv * tr_r + rcv * tr_l)
        alpha[core, opened] = -td.foo * e * (lco @ roo.T + rco @ loo.T)
        beta[core, opened] = td.foo * d * (lco * tr_r + rco * tr_l)
        beta[virtual, opened] += td.foo * e * (lov.T @ roo + rov.T @ loo)
        alpha[virtual, opened] = -td.foo * d * (lov.T * tr_r + rov.T * tr_l)
        k[cv, oo] = k[oo, cv] = -td.foo * (c - 1)
        k[co, oo] = k[oo, co] = k[ov, oo] = k[oo, ov] = -td.foo * e

    alpha -= fs / 2
    beta += fs / 2
    return td.fglobal * _sym(weights), td.fglobal * j, td.fglobal * k


def _block_amplitudes(td, state, nmo):
    blocks = td._state_analysis_blocks(state - 1)
    core, opened, virtual = slice(td.nc), slice(td.nc, td.nc + td.no), slice(td.nc + td.no, None)
    matrices = np.zeros((4, nmo, nmo))
    for matrix, amplitude, (holes, particles) in zip(
        matrices, blocks, ((core, virtual), (core, opened), (opened, virtual), (opened, opened))
    ):
        matrix[holes, particles] = amplitude
    return blocks, matrices


def _delta_q(mf, coeff, occ, hf_fock, hf_weight, hf_ao, j, k, left, right, left_ao, right_ao):
    """Orbital derivative of the finite-spin Fock and independent ERI terms."""
    q = 2 * (hf_weight @ hf_fock + occ[:, :, None] * (
        coeff.T @ _hf_response(mf, hf_ao) @ coeff
    )).sum(axis=0)
    density = np.concatenate((left_ao, right_ao))
    vj, vk = _get_jk(mf, density, hermi=0, batch=True)
    potential = np.einsum("uv,vij->uij", j, vj[:4]) + np.einsum("uv,vij->uij", k, vk[:4])
    vl = coeff.T @ potential @ coeff
    potential = np.einsum("uv,vij->uij", j, vj[4:]) + np.einsum("uv,vij->uij", k, vk[4:])
    vr = coeff.T @ potential @ coeff
    q += (left @ vr.transpose(0, 2, 1) + left.transpose(0, 2, 1) @ vr
          + right @ vl.transpose(0, 2, 1) + right.transpose(0, 2, 1) @ vl).sum(axis=0)
    return q


class AnalyticNAC(lib.StreamObject):
    """Fixed-grid spin-flip-down derivative couplings in bohr^-1.

    Run td.kernel() before constructing AnalyticNAC(td, pairs). State
    labels start at 1 for XSF-TDA roots and 0 denotes the reference.
    Supported references are real molecular CPU ROKS and conventional
    ROHF. Finite-spin roots use the traceless OO projection.
    """

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        validate_gradient_backend(mf)
        if not isinstance(td, XSF_TDA_down) or _is_gpu_mf(mf) or not isinstance(mf, scf.rohf.ROHF):
            raise NotImplementedError("Analytic NAC requires molecular CPU ROKS/ROHF XSF-TDA-down")
        self.base = td
        self.mol = mf.mol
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
        energies, vectors = np.asarray(td.e), np.asarray(td.v)
        if np.iscomplexobj(vectors) or np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("NAC requires real orbitals and amplitudes")

        unique_pairs = {tuple(sorted((int(i), int(j)))) for i, j in pairs}
        excited_pairs = {(i, j) for i, j in unique_pairs if 0 < i < j}
        results = {pair: np.zeros((mol.natm, 3)) for pair in unique_pairs - excited_pairs}
        if excited_pairs:
            results.update(self._excited_pairs(energies, vectors, excited_pairs))

        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de

    def _excited_pairs(self, energies, vectors, pairs):
        td, mol, mf = self.base, self.mol, self.base.mf
        expected = (td.nc + td.no) * (td.no + td.nv) - int(td.re)
        if vectors.shape[0] != expected:
            raise NotImplementedError("XSF-TDA NAC requires an untruncated excitation space")
        if td.SA > 0 and not td.re:
            raise NotImplementedError("Finite-spin XSF-TDA NAC requires td.kernel(remove=True)")

        _, occ, spin_coeff = mf_info(mf)
        coeff = spin_coeff[0]
        expected_occ = np.arange(coeff.shape[1]) < np.array([td.nc + td.no, td.nc])[:, None]
        if not np.array_equal(occ, expected_occ):
            raise ValueError("XSF-TDA NAC requires MOs ordered as closed, open, virtual")

        fock = np.asarray(_get_mo_fock(mf, spin_coeff, occ))
        reference = (spin_coeff * occ[:, None, :]) @ spin_coeff.transpose(0, 2, 1)
        reference_charge = reference.sum(axis=0)
        mf_grad = mf.nuc_grad_method()
        hcore_deriv, s1 = mf_grad.hcore_generator(mol), mf_grad.get_ovlp(mol)
        rows = [slice(p0, p1) for p0, p1 in mol.aoslice_by_atom()[:, 2:]]
        if hasattr(mf, "_numint"):
            if mf.do_nlc():
                raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")
            xctype, hybrid, omega, alpha, hyb = _xc_response_params(mf, mf._numint)
            grid_options = {"grids": mf.grids} if getattr(mf, "second_grids", None) is not None else {}
            response = mf.gen_response(spin_coeff, occ, hermi=1, **grid_options)
            tdro = _RO2U(self, mf)
        else:
            xctype, hybrid, (omega, alpha, hyb) = "HF", True, _FULL_EXCHANGE

            def response(density):
                return _hf_response(mf, density)

        reference_exchange = (-omega, hyb, 0.0) if omega and alpha == 0 else (omega, alpha, hyb)
        transition_exchange = (omega if abs(omega) > 1e-10 else 0.0, alpha, hyb)
        if td.davidson and _use_short_range_k(omega, alpha, hyb):
            transition_exchange = (-omega, hyb, 0.0)
        hf_fock = None
        if td.fglobal and (td.SA or not td.davidson):
            hf_fock = np.asarray(_get_hf_mo_fock(mf, spin_coeff, occ))

        results = {}
        for i, j in sorted(pairs):
            gap = energies[j - 1] - energies[i - 1]
            if gap == 0:
                raise ValueError(f"Analytic NAC requires a nonzero gap for states {(i, j)}")
            left_blocks, left = _block_amplitudes(td, i, coeff.shape[1])
            right_blocks, right = _block_amplitudes(td, j, coeff.shape[1])
            l, r = left.sum(axis=0), right.sum(axis=0)
            left_ao, right_ao = coeff @ left @ coeff.T, coeff @ right @ coeff.T
            l_ao, r_ao = left_ao.sum(axis=0), right_ao.sum(axis=0)
            gamma = td.transition_density_matrix(state_f=i, state_i=j)
            t = _sym(np.stack((-r @ l.T, l.T @ r)))
            t_ao = coeff @ t @ coeff.T

            fl, fr, kxc = _contract_mixed_sf_xc(td, spin_coeff, occ, l_ao, r_ao, xctype)
            vl, vr = (
                coeff.T @ (fx[0] - _transition_exchange_potential(mf, dm, transition_exchange)
                           if hybrid else fx[0]) @ coeff
                for fx, dm in ((fl, l_ao), (fr, r_ao))
            )
            matrix_q = 2 * (t @ fock + occ[:, :, None] * (
                coeff.T @ (response(t_ao) + kxc[:, 0]) @ coeff
            )).sum(axis=0)
            matrix_q += l @ vr.T + l.T @ vr + r @ vl.T + r.T @ vl
            if hf_fock is not None:
                hf_weight, j_weights, k_weights = _delta_weights(td, left_blocks, right_blocks)
                hf_ao = coeff @ hf_weight @ coeff.T
                matrix_q += _delta_q(
                    mf, coeff, occ, hf_fock, hf_weight, hf_ao, j_weights, k_weights,
                    left, right, left_ao, right_ao,
                )
            q = gamma.T + matrix_q / gap
            z_ao, w = _roks_multipliers(q, coeff, occ, fock, response, td.nc, td.no)
            relaxed = z_ao + t_ao / gap
            metric = coeff @ (gamma.T - 2 * w) @ coeff.T

            if xctype == "HF":
                f_rel = vxc = np.zeros_like(kxc)
            else:
                f_rel, _, vxc, _ = _contract_xc_kernel(
                    tdro, mf.xc, relaxed, with_vxc=True, with_kxc=False,
                    max_memory=mf.max_memory,
                )
            density_xc = f_rel[:, 1:] + kxc[:, 1:] / gap
            de = _contract_eri(mf_grad, rows, reference_charge[None], relaxed.sum(axis=0)[None])
            if hybrid:
                de -= _contract_eri(mf_grad, rows, reference, relaxed, reference_exchange)
                de -= _contract_eri(mf_grad, rows, l_ao[None] / gap, r_ao[None], transition_exchange)
            de += _contract_one_electron(
                hcore_deriv, s1, rows, metric, reference, relaxed, vxc, density_xc,
            )
            de += (
                _contract_xc_derivative(fl[None, 1:], _sym(r_ao)[None], rows)
                + _contract_xc_derivative(fr[None, 1:], _sym(l_ao)[None], rows)
            ) / gap
            if hf_fock is not None:
                hf_charge = hf_ao.sum(axis=0)
                de += np.asarray([np.einsum("xpq,pq->x", hcore_deriv(a), hf_charge)
                                  for a in range(mol.natm)]) / gap
                de += _contract_eri(mf_grad, rows, reference_charge[None], hf_charge[None] / gap)
                de -= _contract_eri(mf_grad, rows, reference, hf_ao / gap, _FULL_EXCHANGE)
                for weights, exchange in ((j_weights, None), (k_weights, _FULL_EXCHANGE)):
                    x, y = np.nonzero(weights)
                    if x.size:
                        de += _contract_eri(
                            mf_grad, rows, left_ao[x] * (weights[x, y] / gap)[:, None, None],
                            right_ao[y], exchange,
                        )
            results[i, j] = de
        return results
