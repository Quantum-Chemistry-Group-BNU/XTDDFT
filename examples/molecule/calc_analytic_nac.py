#!/usr/bin/env python
"""Calculate molecular ROKS XTDA nonadiabatic couplings on the CPU."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

from pyscf import dft, gto

from XTDDFT.XTDDFT.nac.analytic_nac import AnalyticNAC
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.backend import set_backend


# ===== User parameters =====
atom = """
    C  0.00  0.00  0.00
    H  0.00  0.95  0.15
    H  0.10 -0.75  0.65
"""
basis = "sto-3g"
xc = "b3lyp"
charge = 0
spin = 2  # N_alpha - N_beta
use_delta_a = True  # Include the Delta A correction in XTDA and analytic NAC.
pairs = [(0, 1), (2, 3)]  # State 0 is the ROKS reference.
# ===========================


def main():
    set_backend("cpu")
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=spin, unit="Angstrom")
    mf = dft.ROKS(mol, xc=xc)
    mf.conv_tol = 1e-11
    mf.grids.level = 4
    mf.kernel()

    td = XTDA(mf, davidson=False, use_delta_a=use_delta_a)
    td.kernel(nstates=max(max(pair) for pair in pairs))
    couplings = AnalyticNAC(td, pairs=pairs).kernel()

    for (i, j), vector in couplings.items():
        print(f"\nNAC S{i} -> S{j} (bohr^-1)")
        print("Atom             x              y              z")
        for index, (x, y, z) in enumerate(vector):
            print(f"{mol.atom_symbol(index)}{index + 1:<5} {x:14.8f} {y:14.8f} {z:14.8f}")


if __name__ == "__main__":
    main()
