#!/usr/bin/env python
"""Numerical finite-difference excited-state gradient helpers."""

import numpy as np
from typing import List
from pyscf import gto, dft, __config__

from XTDDFT.XTDDFT.base import _check_solution, _positive_integer
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils import unit
from XTDDFT.utils.backend import asnumpy


def excited_energy(atom, spec, state, mk, xc='b3lyp', method=1, cs=20, *,
                   use_gpu=False, with_df=False, auxbasis=None,
                   return_solver=False, davidson_verbose=True, mcol_grad_shift=0.0):
    """excited energy = mf.e_tot + td.e[state-1], unit of td.e is Hartree"""
    state = _positive_integer(state, "state")
    kind = mk.lower()
    if kind not in ("usf_up", "usf_down", "usc", "xsf_up", "xsf_down", "xsc"):
        raise ValueError("method_kind must be 'usf_up', 'usf_down'," \
        " 'usc', 'xsf_up', 'xsf_down', 'xsc'")
    
    mol = gto.M(atom=atom, verbose=3, **spec)
    if kind[0] == 'u':
        mf = dft.UKS(mol)
    else:
        mf = dft.ROKS(mol)
    if with_df:
        mf = mf.density_fit(auxbasis=auxbasis, only_dfj=False)
    mf.xc = xc
    mf.conv_tol = 1e-12
    mf.max_cycle = 200
    mf.grids.level = 5
    if use_gpu:
        mf = mf.to_gpu()
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("Finite-difference reference SCF did not converge")

    solver_options = dict(davidson=True, davidson_verbose=davidson_verbose)
    if 'sf_down' in mk.lower():
        td = XSF_TDA_down(mf, method=method, collinear_samples=cs,
                          mcol_grad_shift=mcol_grad_shift, **solver_options)
    elif 'sf_up' in mk.lower():
        td = SF_TDA_up(mf, method=method, collinear_samples=cs,
                       mcol_grad_shift=mcol_grad_shift, **solver_options)
    elif 'sc' in mk.lower():
        td = XTDA(mf, **solver_options)
    else:
        raise ValueError
    # Extra roots stabilize Davidson. Only the requested root enters this energy.
    td.kernel(nstates=state + 2)
    _check_solution(td, state, single_root=True)
    energy = float(mf.e_tot + asnumpy(td.e)[state-1])
    return (energy, td) if return_solver else energy


def fd_gradient(atoms, state, mk, xc='b3lyp', charge=0, spin=2,
                 basis='6-31g', h=1e-5, method=1, cs=20, *, davidson_verbose=True,
                 mcol_grad_shift=0.0):
    """Second-order central finite-difference gradient ``(E(+h) - E(-h)) / (2h)`` with ``h`` in Angstrom."""
    assert isinstance(atoms, List) and (len(atoms[0]) == 2)
    print('***** The molecular coordinates of the finite difference input are in angstroms *****')
    print('finite difference gradient is an standalone program,' \
    ' the parameter need change in XTDDFT/grad/finite_difference.py')
    natm = len(atoms)
    spec = dict(charge=charge, spin=spin, basis=basis)
    g = np.zeros((natm, 3))
    h_au = h / unit.bohr

    for i in range(natm):
        for d in range(3):
            atoms_ph = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_ph[i][1][d] += h
            Eph = excited_energy(atoms_ph, spec, state, mk, xc, method, cs,
                                 davidson_verbose=davidson_verbose,
                                 mcol_grad_shift=mcol_grad_shift)
            atoms_mh = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_mh[i][1][d] -= h
            Emh = excited_energy(atoms_mh, spec, state, mk, xc, method, cs,
                                 davidson_verbose=davidson_verbose,
                                 mcol_grad_shift=mcol_grad_shift)
            g[i, d] = (Eph - Emh) / (2*h_au)  # energy unit is Hartree/bohr
    return g


def fd_gradient_forth(atoms, state, mk, xc='b3lyp', charge=0, spin=2,
                       basis='6-31g', h=1e-5, method=1, cs=20, *, davidson_verbose=True,
                       mcol_grad_shift=0.0):
    """Fourth-order central finite-difference gradient ``(E(-2h) - 8E(-h) + 8E(+h) - E(+2h)) / (12h)`` with ``h`` in Angstrom."""
    assert isinstance(atoms, List) and (len(atoms[0]) == 2)
    print('***** The molecular coordinates of the finite difference input are in angstroms *****')
    print('finite difference gradient is an standalone program,' \
    ' the parameter need change in XTDDFT/grad/finite_difference.py')
    natm = len(atoms)
    spec = dict(charge=charge, spin=spin, basis=basis)
    g = np.zeros((natm, 3))
    h_au = h / unit.bohr

    for i in range(natm):
        for d in range(3):
            atoms_mh = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_mh[i][1][d] -= h
            Emh = excited_energy(atoms_mh, spec, state, mk, xc, method, cs,
                                 davidson_verbose=davidson_verbose,
                                 mcol_grad_shift=mcol_grad_shift)
            atoms_m2h = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_m2h[i][1][d] -= 2 * h
            Emhh = excited_energy(atoms_m2h, spec, state, mk, xc, method, cs,
                                  davidson_verbose=davidson_verbose,
                                  mcol_grad_shift=mcol_grad_shift)
            atoms_ph = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_ph[i][1][d] += h
            Eph = excited_energy(atoms_ph, spec, state, mk, xc, method, cs,
                                 davidson_verbose=davidson_verbose,
                                 mcol_grad_shift=mcol_grad_shift)
            atoms_p2h = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_p2h[i][1][d] += 2 * h
            Ephh = excited_energy(atoms_p2h, spec, state, mk, xc, method, cs,
                                  davidson_verbose=davidson_verbose,
                                  mcol_grad_shift=mcol_grad_shift)
            g[i, d] = (Emhh - 8*Emh + 8*Eph - Ephh) / (12*h_au)  # energy unit is Hartree/bohr
    return g


def forward_difference(atoms, state, mk, xc='b3lyp', charge=0, spin=2,
                        basis='6-31g', h=1e-5, method=1, cs=20, *, davidson_verbose=True):
    """Second-order forward finite-difference gradient ``(-3E(0) + 4E(+h) - E(+2h)) / (2h)`` with ``h`` in Angstrom."""
    assert isinstance(atoms, List) and (len(atoms[0]) == 2)
    print('***** The molecular coordinates of the finite difference input are in angstroms *****')
    print('finite difference gradient is an standalone program,' \
    ' the parameter need change in XTDDFT/grad/finite_difference.py')
    natm = len(atoms)
    spec = dict(charge=charge, spin=spin, basis=basis)
    g = np.zeros((natm, 3))
    h_au = h / unit.bohr

    E0 = excited_energy(atoms, spec, state, mk, xc, method, cs,
                        davidson_verbose=davidson_verbose)
    for i in range(natm):
        for d in range(3):
            atoms_h = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_h[i][1][d] += h
            Eh = excited_energy(atoms_h, spec, state, mk, xc, method, cs,
                                davidson_verbose=davidson_verbose)
            atoms_2h = [(atom, coord.copy()) for atom, coord in atoms]
            atoms_2h[i][1][d] += 2 * h
            Ehh = excited_energy(atoms_2h, spec, state, mk, xc, method, cs,
                                 davidson_verbose=davidson_verbose)
            g[i, d] = (-3*E0 + 4*Eh - Ehh) / (2*h_au)  # energy unit is Hartree/bohr
    return g

