#!/usr/bin/env python
"""Optimize an excited-state geometry with one of six analytic gradients."""
import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OMP_DYNAMIC"] = "False"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import time
from pathlib import Path

import numpy as np
from pyscf import gto, lib, scf
from pyscf.geomopt import as_pyscf_method, geometric_solver

from XTDDFT.XTDDFT.optimize import GeometryOptimizer
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.backend import asnumpy, get_array_module, set_backend
from XTDDFT.utils.unit import ha2eV


SUPPORTED_METHODS = (
    "xsc",
    "usc",
    "xsf_up",
    "usf_up",
    "xsf_down",
    "usf_down",
)

# ===== Manually edit these parameters on the server =====
method_kind = "xsf_down"
use_gpu = False
with_df = True  # RI-JK density fitting for SCF, response and gradients
auxbasis = None  # None: PySCF default; or an explicit JK-fitting basis
xc = "b3lyp"
basis = "cc-pvdz"
spin = 2
charge = 0
state = 1  # one-based initial response root
track_states = True
buffer_states = 2
sf_method = 1  # 1 for multicollinear, 2 for collinear
collinear_samples = 20
verbose = 4
conv_tol = 1e-10
max_cycle = 200
grids_level = 5
maxsteps = 50
trajectory_file = Path(f"ch2o_{method_kind}_opt_traj.xyz")
atom = """
    H   0.000000   0.934473  -0.588078
    H   0.000000  -0.934473  -0.588078
    C   0.000000   0.000000   0.000000
    O   0.000000   0.000000   1.221104
"""
conv_params = {
    "conv_energy": 1e-6,  # energy, Eh
    "conv_grms": 3e-4,  # root mean square gradient, Eh/bohr
    "conv_gmax": 4.5e-4,  # max gradient, Eh/bohr
    "conv_drms": 1.2e-3,  # root mean square displace, Angstrom
    "conv_dmax": 1.8e-3,  # max displace, Angstrom
}
# ========================================================


def _check_method_kind(kind):
    kind = kind.lower()
    if kind not in SUPPORTED_METHODS:
        raise ValueError(f"method_kind must be one of {SUPPORTED_METHODS}")
    return kind


def build_reference(mol, kind=None, use_gpu=False):
    """Build the ROKS/UKS reference selected by method_kind."""
    kind = method_kind if kind is None else kind
    kind = _check_method_kind(kind)
    mf = scf.UKS(mol) if kind.startswith("u") else scf.ROKS(mol)
    if with_df:
        mf = mf.density_fit(auxbasis=auxbasis, only_dfj=False)
    mf.xc = xc
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.grids.level = grids_level
    return mf.to_gpu() if use_gpu else mf


def build_response(mf, kind=None):
    """Build the response solver selected by method_kind."""
    kind = method_kind if kind is None else kind
    kind = _check_method_kind(kind)
    if kind.endswith("sc"):
        return XTDA(mf, davidson=True)
    kwargs = {
        "method": sf_method,
        "davidson": True,
        "collinear_samples": collinear_samples,
    }
    if kind.endswith("sf_up"):
        return SF_TDA_up(mf, **kwargs)
    return XSF_TDA_down(mf, **kwargs)


def reference_gradient(mf):
    """Use native gradients, or GPU UKS derivatives at fixed ROKS orbitals."""
    if callable(mf.nuc_grad_method):
        return mf.nuc_grad_method().kernel()

    # GPU scanners have a pyscf.* module name: GPU4PySCF 58f79f0's
    # to_cpu then returns early, leaving ROKS.to_cpu's output empty.
    if isinstance(mf, lib.SinglePointScanner):
        mf = mf.undo_scanner()

    # GPU4PySCF ROKS has no native gradient. Retain its restricted orbitals
    # and use the ROHF energy-weighted density (pyscf.grad.rohf.make_rdm1e).
    if mf.mo_coeff.ndim != 2 or not callable(getattr(mf, "to_cpu", None)):
        raise NotImplementedError("Reference has no supported nuclear gradient")
    xp = get_array_module(mf.mo_coeff)
    fock = mf.get_fock(dm=mf.make_rdm1())
    occupied = (mf.mo_coeff[:, mf.mo_occ > 0],
                mf.mo_coeff[:, mf.mo_occ == 2])
    dme = xp.stack([
        c @ (c.conj().T @ f @ c) @ c.conj().T
        for c, f in zip(occupied, (fock.focka, fock.fockb))
    ])
    # Conversion transfers orbital data only; do not run a UKS SCF.
    uks_view = mf.copy().to_cpu().to_uks().to_gpu()
    if getattr(mf, "with_df", None) is not None:
        if (getattr(uks_view, "with_df", None) is None
                or uks_view.with_df.auxbasis != mf.with_df.auxbasis
                or uks_view.only_dfj != mf.only_dfj):
            raise RuntimeError("ROKS conversion changed density-fitting settings")
    if (uks_view.mo_energy is None or uks_view.mo_coeff is None
            or uks_view.mo_occ is None):
        raise RuntimeError("ROKS conversion lost orbitals; refusing automatic UKS SCF")
    if (not xp.array_equal(uks_view.mo_coeff, xp.stack([mf.mo_coeff] * 2))
            or not xp.array_equal(uks_view.mo_occ,
                                  xp.stack([mf.mo_occ > 0, mf.mo_occ == 2]))
            or uks_view.grids.level != mf.grids.level):
        raise RuntimeError("ROKS conversion changed orbitals, occupations or grid level")
    grad = uks_view.nuc_grad_method()
    if getattr(uks_view, "with_df", None) is not None:
        grad.auxbasis_response = True
    grad.make_rdm1e = lambda *args, **kwargs: dme
    return grad.kernel()


def main():
    _check_method_kind(method_kind)
    set_backend("gpu" if use_gpu else "cpu")
    mol = gto.M(
        atom=atom,
        spin=spin,
        charge=charge,
        basis=basis,
        verbose=verbose,
    )

    reference = build_reference(mol, use_gpu=use_gpu)
    reference.kernel()
    if not reference.converged:
        raise RuntimeError("Reference-state SCF did not converge")
    reference_scanner = reference.as_scanner()

    def reference_energy_gradient(current_mol):
        energy = reference_scanner(current_mol)
        if not reference_scanner.converged:
            raise RuntimeError("Reference-state SCF did not converge")
        gradient = reference_gradient(reference_scanner)
        return float(energy), asnumpy(gradient)

    reference_method = as_pyscf_method(mol, reference_energy_gradient)
    reference_ok, mol_reference = geometric_solver.kernel(
        reference_method, maxsteps=maxsteps,
        **{k.replace("conv_", "convergence_"): v for k, v in conv_params.items()},
    )
    if not reference_ok:
        raise RuntimeError("Reference geometry did not converge")

    # Both optimizations start at the input geometry with independent SCF caches.
    mf = build_reference(mol, use_gpu=use_gpu)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    td = build_response(mf)
    td.kernel(nstates=state + buffer_states)
    opt = GeometryOptimizer(
        td, state=state, track_states=track_states, buffer_states=buffer_states,
        max_steps=maxsteps, trajectory_file=trajectory_file, **conv_params,
    )
    start = time.perf_counter()
    mol_excited = opt.kernel()
    elapsed = time.perf_counter() - start
    if not opt.converged:
        raise RuntimeError("Excited-state geometry did not converge")
    for label, times in opt.timings.items():
        if times:
            print(f"{label} average use {np.mean(times):10.2f} s")
    print(f"each evaluation average use {elapsed / len(opt.timings['gradient']):10.2f} s")
    print("Reference geometry (Bohr)")
    print(mol_reference.atom_coords())
    print("Excited-state geometry (Bohr)")
    print(mol_excited.atom_coords())

    final_reference = build_reference(mol_reference, use_gpu=use_gpu)
    final_reference.kernel()
    if not final_reference.converged:
        raise RuntimeError("Final reference-state SCF did not converge")
    final = opt.history[-1]
    excited_energy = final.energy
    opt.td_opt.analyse()

    reference_energy = final_reference.e_tot
    print(
        f"reference energy at reference geometry: {reference_energy:16.6f} Ha "
        f"{reference_energy * ha2eV:16.6f} eV"
    )
    print(
        f"tracked root {final.state} energy at excited geometry: {excited_energy:16.6f} Ha "
        f"{excited_energy * ha2eV:16.6f} eV"
    )
    print(
        f"adiabatic excitation energy: {excited_energy - reference_energy:16.6f} Ha "
        f"{(excited_energy - reference_energy) * ha2eV:16.6f} eV"
    )


if __name__ == "__main__":
    main()
