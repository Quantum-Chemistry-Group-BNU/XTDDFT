#!/usr/bin/env python3
"""Two-root GPU responses for three spin sectors of a triplet ROKS reference."""

import time
from pathlib import Path

import cupy as cp
import numpy as np
from gpu4pyscf import dft
from pyscf import gto
from pyscf.data.nist import HARTREE2EV as HA2EV
from pyscf.data.nist import HARTREE2WAVENUMBER as HA2CM
from pyscf.scf import chkfile

from XTDDFT.XTDDFT.properties import PropertyDriver
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.backend import asnumpy, set_backend

# ===== Input =====
xyz_file = "geometry.xyz"
out_dir = "out"
basis, xc = "def2-svp", "pbe0"
charge, spin = 0, 2
grid_level = 1
conv_tol, conv_tol_grad, max_cycle = 1e-12, 1e-10, 180
nstates = 3  # Root 3 checks isolation of root 2.
fglobal = 0.1584
analyse_threshold = 0.1
# =================

set_backend("gpu")
if cp.cuda.runtime.getDeviceCount() != 1:
    raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES")
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
t0 = time.monotonic()

print("=" * 72)
print(" XTDDFT JOB : ROKS")
print(f" Geometry   : {xyz_file}")
print(f" Method     : ROKS {xc}/{basis}  RI-JK  grid={grid_level}  backend=gpu")
print(f" System     : charge={charge}  spin={spin} (2S)")
print("=" * 72, flush=True)
mol = gto.M(atom=xyz_file, unit="Angstrom", charge=charge, spin=spin, basis=basis, verbose=4)
mf = dft.ROKS(mol, xc=xc).density_fit()
mf.verbose = 4
mf.grids.level = grid_level
mf.conv_tol = conv_tol
mf.conv_tol_grad = conv_tol_grad
mf.direct_scf_tol = 1e-16
mf.max_cycle = max_cycle
mf.chkfile = str(out / "ROKS.chk")
mf.kernel()
if not mf.converged:
    raise RuntimeError("ROKS SCF did not converge")
occ, mo_e, mo_coeff = map(asnumpy, (mf.mo_occ, mf.mo_energy, mf.mo_coeff))
nocc_a = int(np.count_nonzero(occ > 0))
nocc_b = int(np.count_nonzero(occ > 1))
chkfile.dump_scf(mol, mf.chkfile, float(mf.e_tot), mo_e, mo_coeff, occ)

print("\n" + "-" * 72)
print(" SUMMARY : ROKS")
print("-" * 72)
print(f" Converged  : {mf.converged}")
print(f" Total E    : {mf.e_tot:.10f} Ha")
print(f" Atoms / AO : {mol.natm} / {mol.nao}")
print(f" Occ (a/b)  : {nocc_a} / {nocc_b}")
print(f" HOMO-b     : {mo_e[nocc_b - 1] * HA2EV:+.4f} eV  (MO {nocc_b})")
print(f" SOMO-1     : {mo_e[nocc_b] * HA2EV:+.4f} eV  (MO {nocc_b + 1})")
print(f" SOMO-2     : {mo_e[nocc_a - 1] * HA2EV:+.4f} eV  (MO {nocc_a})")
print(f" LUMO-a     : {mo_e[nocc_a] * HA2EV:+.4f} eV  (MO {nocc_a + 1})")
print(f" Saved      : {mf.chkfile}")
print(f" Elapsed    : {time.monotonic() - t0:.1f} s")
print("=" * 72, flush=True)

xtda = XTDA(mf, davidson=True, davidson_backend="gpu")
sf = SF_TDA_up(mf, method=0, davidson=True, davidson_backend="gpu")
xsf = XSF_TDA_down(mf, method=0, SA=3, delta_a_diag_method="df",
                   davidson=True, davidson_backend="gpu")
xtda.kernel(nstates=nstates)
sf.kernel(nstates=nstates)
xsf.kernel(nstates=nstates, remove=True, fglobal=fglobal)

for name, td in (("XTDA", xtda), ("SF_TDA", sf), ("XSF_TDA", xsf)):
    converged = asnumpy(td.converged)
    if not np.all(converged):
        raise RuntimeError(f"{name} did not converge")
    print("\n" + "-" * 72)
    print(f" {name} ANALYSIS  |  Ref E(T0) = {mf.e_tot:.10f} Ha")
    print("-" * 72)
    td.analyse(threshold=analyse_threshold)
    e, v = asnumpy(td.e), asnumpy(td.v)
    if td is xtda:
        tdm = asnumpy(td.transition_dipoles_ground())
        fosc = (2.0 / 3.0) * e * np.sum(tdm**2, axis=1)
        print(" XTDA TRANSITION DIPOLE MOMENTS (T0 -> Tk, a.u.)")
        print(" Trans      E(eV)      nm          f         mu_x         mu_y         mu_z")
        for k, (ev, mu, f) in enumerate(zip(e * HA2EV, tdm, fosc), 1):
            print(f" T0->T{k} {ev:9.4f} {1239.84198 / ev:8.2f} {f:10.6f}"
                  f" {mu[0]:12.6f} {mu[1]:12.6f} {mu[2]:12.6f}")
    else:
        print(f" {name} TRANSITION DIPOLE MOMENTS (a.u.)")
        tdm, fosc = map(asnumpy, td.calculate_TDM())
    np.savez(out / f"{name}.npz", e=e, v=v, tdm=tdm, fosc=fosc, converged=converged)

print("\n XTDDFT JOB : ANALYTIC DERIVATIVES | roots 1, 2 | X2C one-center SOMF")
t1 = time.monotonic()
states = (1, 2)
pair = (1, 2)
properties = ("gradient", "hessian", "nac", "nac_gradient", "transition_dipole", "dipole_gradient",
              "soc", "soc_gradient")
result = PropertyDriver([xtda, sf, xsf], properties, states=states, pairs=pair, engine="ad").kernel()
cp.cuda.runtime.deviceSynchronize()
print(f" Derivatives elapsed : {time.monotonic() - t1:.2f} s")

omega = {}
for name, td in (("xtda", xtda), ("sf", sf), ("xsf", xsf)):
    r = result[name]
    omega[name] = asnumpy(td.e[:2])
    arrays = {"omega": omega[name]}
    for field in ("gradient", "hessian"):
        arrays[field] = np.stack([asnumpy(r[field][i]) for i in states])
    for field in ("nac", "nac_gradient", "transition_dipole", "dipole_gradient"):
        arrays[field] = asnumpy(r[field][pair])
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ArithmeticError(f"Non-finite properties for {name}")
    np.savez(out / f"{name}_ad.npz", **arrays)
    for k, g in enumerate(arrays["gradient"], 1):
        print(f" {name} GRADIENT {k} (Ha/bohr)  |  grms={np.sqrt(np.mean(g**2)):.6e}"
              f"  gmax={np.max(abs(g)):.6e}")
        print(" Atom             dE/dx          dE/dy          dE/dz           |g|")
        for i, (x, y, z) in enumerate(g):
            print(f" {mol.atom_symbol(i)}{i+1:<5} {x:15.8f} {y:15.8f} {z:15.8f} {np.linalg.norm(g[i]):13.8f}")
    d = arrays["nac"]
    print(f" {name} NAC 1 -> 2 (bohr^-1)  |  ||d||={np.linalg.norm(d):.6f}"
          f"  max_atom={np.max(np.linalg.norm(d, axis=1)):.6f}")
    print(" Atom                dx             dy             dz           |d|")
    for i, (x, y, z) in enumerate(d):
        print(f" {mol.atom_symbol(i)}{i+1:<5} {x:15.8f} {y:15.8f} {z:15.8f} {np.linalg.norm(d[i]):13.8f}")
    for field, value in arrays.items():
        print(f" {name}.{field:<20} {str(value.shape):20}  max|value|={np.max(abs(value)):.8e}")

# The spin-free SI basis contains two singlets, the triplet reference,
# two excited triplets and two quintets, with all spin projections.
hso = asnumpy(result["soc"])
dsoc = asnumpy(result["soc_gradient"])
energy = np.r_[omega["xsf"], np.zeros(3), np.tile(omega["xtda"], 3), np.tile(omega["sf"], 5)]
np.testing.assert_allclose(hso, hso.T.conj(), rtol=0, atol=1e-11)
np.testing.assert_allclose(dsoc, dsoc.swapaxes(-1, -2).conj(), rtol=0, atol=1e-11)
np.savez(out / "si.npz", hso=hso, energy=energy, dSOC=dsoc)
print("\n" + "-" * 72)
print(f" BARE SOCME NORM (cm^-1)  |  SI dim={len(hso)}")
for i in range(2):
    for j, idx in enumerate(([2, 3, 4], [5, 7, 9], [6, 8, 10])):
        print(f" S{i}/T{j} {np.linalg.norm(hso[i, idx]) * HA2CM:18.6f}")
print(f" hso {hso.shape} Ha  |  dSOC {dsoc.shape} Ha/bohr")
print(f" DONE  |  Saved: {out}  |  Elapsed: {time.monotonic() - t0:.1f} s", flush=True)
