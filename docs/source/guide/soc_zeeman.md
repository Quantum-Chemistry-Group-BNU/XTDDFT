# Spin-Orbit Coupling & Zeeman Operators

XTDDFT implements relativistic spin-orbit coupling state interaction (**SOC-SI**) combining spin-adapted open-shell TDA manifolds with spin-free exact two-component (**sf-X2C**) and spin-orbit mean-field (**SOMF**) operators, as well as spin-separated X2C Zeeman operators for magnetic-property studies.

## Theory Overview

In the state-interaction framework for open-shell TD-DFT ([Li, Suo, Zhang, Xiao & Liu, 2013](../development/citation.md)), spin-free eigenstates are first obtained separately in up to three spin manifolds built on a common open-shell ROKS/ROHF reference ($S \ge 1/2$):

- $|S - 1\rangle$ from `XSF_TDA_down` (omitted automatically when $S = 1/2$),
- $|S\rangle$ from `XTDA` plus optionally the reference ground state $|GS\rangle$ (`ngs=1`),
- $|S + 1\rangle$ from `SF_TDA_up`.

Because the effective one-electron spin-orbit operator $\hat{H}_{\mathrm{SO}}$ is a rank-1 tensor in spin space ($\Delta S = 0, \pm 1$; $\Delta M_S = 0, \pm 1$), it couples magnetic sublevels $|S, M_S\rangle$ obeying $|\Delta S| \le 1$ and $|\Delta M_S| \le 1$ via Wigner-Eckart reduced matrix elements (direct coupling between $|S-1\rangle$ and $|S+1\rangle$ vanishes by selection rules). Diagonalizing the Hermitian effective Hamiltonian

$$
\mathbf{H}_{\mathrm{eff}} = \mathbf{H}_0^{\mathrm{SF}} + \mathbf{H}_{\mathrm{SO}}
$$

yields spin-orbit split energy levels, spin-mixed eigenvectors, and (when `cal_osc=True`) transformed spin-orbit coupled transition dipoles stored on `soc.mysi.dmso` (call `soc.mysi.summary_osc()` or `soc.mysi.print_osc_local(i, j)` to evaluate and print oscillator strengths).

- **Relativistic SOC operator (`get_soDKH1_somf`)**: Supports both `iop="x2c"` (spin-free X2C picture-change transformed 1e + 2e SOMF) and `iop="bp"` (Breit-Pauli), with optional one-center 2e SOMF (`use_1c=True`), configurable contraction engines (`mf2e_impl`), and parallel CPU evaluation (`nproc`). For CPU one-center SOMF, `mf2e_impl="auto"` uses per-atom blocks to avoid building the full molecular integral tensor. It falls back to `direct` under memory pressure and raises `MemoryError` if neither fits. An unknown memory budget selects blocks. Set `mf2e_impl="full"` explicitly for a reference calculation. With `backend="gpu"`, PySCF evaluates four-center integrals in AO blocks on the CPU. GPU4PySCF contracts all three SOC components of each block on one GPU. This path ignores the CPU settings `mf2e_impl` and `nproc` and returns a CuPy array. Note that `get_soDKH1_somf` returns `Vso` in the **AO basis**, whereas `SI_driver` expects `Vso` transformed into the **MO basis** (handled automatically by `SOCSI`).
- **Spin-separated X2C Zeeman (`get_zeeman`)**: Constructs the picture-change transformed orbital (spin-free, antisymmetric `h10`) and spin-dependent (symmetric `h11`) Zeeman matrices relative to a chosen gauge origin.

## High-Level `SOCSI` Workflow

```python
from pyscf import dft, gto, scf
from XTDDFT.utils.backend import set_backend
from XTDDFT.XTDDFT.soc import SOCSI

set_backend("cpu")
mol = gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0)
mf = scf.sfx2c(dft.ROKS(mol, xc="bhandhlyp"))
mf.kernel()

soc = SOCSI(
    mf,
    nstates=(2, 2, 2),      # (|S->, |So>, |S+>) roots
    xsf_method=0,           # 0: ALDA0, 1: MCOL, 2: COL
    sf_method=0,
    ngs=1,                  # include reference ground state
    cal_osc=True,           # build coupled transition dipoles on soc.mysi.dmso
    iop="x2c",              # "x2c" or "bp"
    include_mf2e=True,
    use_1c=True,
    backend="cpu",          # "auto", "cpu", or "gpu"
    davidson_verbose=False,
)
eso, vso = soc.kernel(printnum=20)
# Detailed matrices are stored on soc.mysi (SI_driver):
# soc.mysi.hso, soc.mysi.heff, soc.mysi.dmso
# soc.mysi.summary_osc(printnum=20, unit="eV")
```

### GPU execution

Use `SOCSI(mf, backend="gpu")` to run the SOMF contractions, AO-to-MO transformation and state-interaction contractions on one GPU. Each spin block combines all roots before applying the magnetic quantum number factors. SciPy diagonalizes the final effective Hamiltonian on the CPU.

The spin-free TDA solvers use a separate backend. For GPU Davidson, select `set_backend("gpu")` before constructing a GPU4PySCF reference, then pass both `backend="gpu"` and `davidson_backend="gpu"` to `SOCSI`. Small systems can run faster on the CPU.

## Standalone `get_soDKH1_somf` and `get_zeeman`

```python
import numpy as np
from pyscf import gto, scf
from XTDDFT.XTDDFT.soc import get_soDKH1_somf, get_zeeman
from XTDDFT.utils.unit import BDF_c

mol = gto.M(atom="C 0 0 0", basis="sto-3g", spin=0, verbose=0)
mf = scf.sfx2c(scf.RHF(mol))
charges = mol.atom_charges()
origin = np.einsum("z,zx->x", charges, mol.atom_coords()) / charges.sum()

# One-electron X2C Zeeman operators (no SCF required for RHF operator check)
h10, h11 = get_zeeman(mf, mol, c=BDF_c, origin=origin, backend="cpu")
```

## Support Matrix

| Feature | Reference | CPU / GPU | Molecular / PBC |
| --- | --- | :---: | :---: |
| `SOCSI` / `SI_driver` | Open-shell ROKS/ROHF ($S \ge 1/2$, `mo_coeff.ndim == 2`) | CPU / GPU (`backend="gpu"`) | Molecular only |
| `get_soDKH1_somf` | RHF/ROHF/RKS/ROKS (recommended with `scf.sfx2c`) | CPU / GPU (`backend="gpu"`) | Molecular only |
| `get_zeeman` | RHF/ROHF/RKS/ROKS (`scf.sfx2c`) | CPU / GPU (`backend="gpu"`) | Molecular only |
