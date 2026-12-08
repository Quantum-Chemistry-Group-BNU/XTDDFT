<div align="left">
  <img src="./docs/logo/logo-xtddft.jpg" height="80px"/>
</div>

# XTDDFT

Spin-adapted time-dependent density functional theory for open-shell systems.
The current development code is on the `main` branch. Response classes are
in `XTDDFT/`, shared numerical helpers are in `utils/`, and runnable
examples are in `examples/`.

## Installation

The package requires Python 3.9 or newer. For a CPU installation:

```bash
pip install -e .
pip install -e ".[test]"       # optional: pytest
```

GPU calculations use CuPy and GPU4PySCF. Select the extra matching the
installed CUDA runtime:

```bash
pip install -e ".[gpu-cuda11x]"
# or
pip install -e ".[gpu-cuda12x]"
```

The CUDA version of CuPy, GPU4PySCF, cuTENSOR, and the GPU4PySCF LibXC
extension must be mutually compatible. If the CUDA LibXC wheel is unavailable
for the chosen runtime, install the matching GPU4PySCF LibXC extension from
the GPU4PySCF source tree.

## Backend selection

Select the numerical backend before constructing a reference or response
object:

```python
from XTDDFT.utils.backend import set_backend

set_backend("cpu")       # NumPy/PySCF
# set_backend("gpu")     # CuPy/GPU4PySCF
```

Response constructors also accept `davidson_backend="cpu"` or
`davidson_backend="gpu"`. Set `davidson_method="krylov"` to use the
`pyscf-forge` Krylov eigensolver instead of the default Davidson solver. The
GPU option requires a GPU4PySCF reference
object and a working CUDA runtime. The repository pytest configuration forces
tests to use the CPU backend for reproducible local and GitHub Actions runs.

`XTDA`, `SF_TDA_up`, and `XSF_TDA_down` print eigensolver diagnostics by
default (`davidson_verbose=True`). Pass `davidson_verbose=False` to silence
the Davidson or Krylov solver log. The same option is available on `SOCSI`
and the finite-difference gradient and NAC helpers. Displaced NAC solves
inherit the setting from the reference XTDA solver.

## Response methods

All three solvers accept a converged PySCF ROKS or UKS reference. Their
`kernel(nstates=...)` method returns excitation energies in eV and the
corresponding eigenvectors.

### XTDA: spin-conserving response

```python
from XTDDFT.XTDDFT.xtda import XTDA

td = XTDA(mf, method=0, davidson=True, davidson_backend="cpu",
          davidson_method="krylov")
energies_ev, vectors = td.kernel(nstates=3)
td.analyse()
```

XTDA uses `method=0` and supports Davidson or dense diagonalization for
spin-conserving excitations ($S_f=S_i$). `save=True` or
`td.save_results("xtda.npz")` writes compressed excitation results.

### SF_TDA_up: spin-flip-up response

```python
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up

td = SF_TDA_up(mf, method=1, collinear_samples=20)
energies_ev, vectors = td.kernel(nstates=3)
```

`method=0` selects ALDA0 and `method=1` selects the multicollinear
approximation (MCOL). These are spin-flip-up excitations
($S_f=S_i+1$).

### XSF_TDA_down: spin-flip-down response

```python
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

td = XSF_TDA_down(mf, method=2, SA=3, collinear_samples=60)
energies_ev, vectors = td.kernel(nstates=3)
```

`method=0`, `1`, and `2` select ALDA0, MCOL, and the collinear
approximation (COL). `SA` controls the spin-adaptation correction: 0 keeps
the SF-TDA block, while 1--3 add progressively more $\Delta A$ terms.
These are spin-flip-down excitations ($S_f=S_i-1$).
With `remove=None`, restricted `SA=0` calculations retain the full
conventional SF-TDA space; restricted `SA>0` calculations project out the
$S_-|\Phi_0\rangle$ reference component. Pass `remove=True` or `False`
to override this default.

## Transition densities, dipoles, and NTOs

XTDA uses physical state labels: state 0 is the reference ground state and
excited states are 1, 2, ...:

```python
gamma_10 = td.transition_density_matrix(state_f=1, state_i=0)
mu_0n = td.transition_dipoles_ground()
mu_mn = td.transition_dipole_matrix()
singular_values, holes, particles = td.nto(state_f=1, state_i=0)
blocks = td.block_nto(state=0)
```

`transition_density_matrix` and `nto` also use physical state labels on
the spin-flip solvers. SF-TDA-up returns a zero reference-to-excited
transition density for pairs containing state 0 and an excited state.
XSF-TDA-down accepts excited states only. SF-TDA-up returns matrices in
alpha|beta spin-MO order. XSF-TDA-down uses C|O|V order for restricted
references and alpha|beta spin-MO order for unrestricted references.
`block_nto(state=0)` selects the first excited root by its zero-based
array index on both spin-flip solvers. Both also provide
`transition_dipole_matrix()` in excited-root array order.

## Excited-state gradients

Analytic nuclear gradients are available for molecular CPU calculations:

```python
gradient = td.nuc_grad_method(state=1).kernel()
```

The state number is one-based and refers to an excited state. Implemented
routes are XTDA `method=0` and SF-TDA / XSF-TDA `method=0` (ALDA0), `1`
(multicollinear), or `2` (collinear). Periodic and GPU references are not
supported by the analytic gradient driver.

Molecular CPU MECI shares reference XC derivatives between the two
excited-state gradients at one geometry for XTDA, UTDA, and MCOL
spin-flip gradients. The cache uses exact reference densities and is
limited to 128 MiB. Grid parallelism also covers the XSF-TDA kernel in
Davidson and dense mode and its analytic NAC. The molecular CPU ROKS
ALDA0 response for GGA evaluates
only the transition density component in each Davidson matvec. Set
`XTDDFT_MCOL_WORKERS=8` to parallelize large XC grid blocks across up to
eight workers, each using one PySCF OpenMP thread. Set the BLAS thread
limits before launching Python (`OPENBLAS_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`, and on macOS
`VECLIB_MAXIMUM_THREADS=1`). If those limits are already set,
up to eight workers are selected automatically within PySCF's
thread budget. `XTDDFT_MCOL_WORKERS=1` restores single-worker mode.

For molecular CPU ROKS with `SA=3` and in-memory RI-JK, Davidson can apply
the full-range Delta-A exchange using occupied-orbital factors. It reuses
the half-transformed integrals within each solve. It uses the native J/K
calls if the factors and work buffers exceed the memory budget, or when
`delta_a_jk_batch_size` is set explicitly.

Molecular CPU XSF-TDA-down, SF-TDA-up (including USF-TDA), and XTDA
(including UTDA) share the screened full-range J/K derivative traversal
on conventional hybrid paths. Native analytic NACs use this traversal
when the batch fits the memory budget. CPU DF NACs reuse identical
density inputs and preserve both auxiliary derivative indices. Native
MCOL spin-flip gradients and NACs use the XC grid workers described
above. For an ALDA0 GGA functional, their transverse AO contractions
use only the density component while retaining the GGA functional in
the XC evaluation.

## Non-adiabatic couplings

The finite-difference NAC driver supports molecular CPU ROKS with XTDA
(`method=0`), SF-TDA-up, and XSF-TDA-down. State 0 is the reference determinant.
Its couplings to spin-flip states vanish by spin selection. All atoms are included.

```python
td = XTDA(mf, method=0, davidson_backend="cpu")
td.kernel(nstates=3)

nac = td.nac_method(
    pairs=[(0, 1), (1, 2)],
    step=1.0e-4,             # displacement in Angstrom
)
vectors = nac.kernel()
coupling_01 = vectors[(0, 1)]  # shape: (mol.natm, 3), unit: bohr^-1
```

The driver aligns molecular orbitals and excited-state amplitudes at displaced
geometries before applying the central finite difference. Excited-state labels
refer to the original `td.kernel()` solution. Finite-spin XSF-TDA requires the
untruncated excitation space with the traceless OO projection (`remove=True`).

### Analytic unrestricted SF-TDA

The separate driver supports molecular CPU UKS/UHF with conventional integrals
for SF-TDA-up and XSF-TDA-down (`SA=0`, `remove=False`). It supports MCOL
(`method=1`), COL (`method=2`), and pure HF. Install a PySCF-forge revision
that includes [PR #210](https://github.com/pyscf/pyscf-forge/pull/210).

```bash
pip install 'pyscf-forge @ git+https://github.com/pyscf/pyscf-forge.git@808ec98dd591e3b10a0959a6d0702efe6bae4d76'
```

```python
from XTDDFT.XTDDFT.nac.nac_uks_sf import AnalyticNAC

# td is an unrestricted SF-TDA object after td.kernel()
vectors = AnalyticNAC(td, pairs=[(1, 2)]).kernel()
coupling_12 = vectors[(1, 2)]  # bohr^-1
```

## Periodic calculations

The response solvers support molecular systems and the Gamma-point periodic
paths implemented in the corresponding class. NACs and analytic excited-state
gradients currently support molecular systems only.

## Minimal complete example

```python
from pyscf import dft, gto
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.backend import set_backend

set_backend("cpu")
mol = gto.M(
    atom="C 0 0 0; O 0 0 1.2; H 0 1.0 -0.5; H 0 -1.0 -0.5",
    basis="6-31g",
    spin=2,
)
mf = dft.ROKS(mol, xc="b3lyp")
mf.kernel()
td = XTDA(mf, method=0)
energies_ev, vectors = td.kernel(nstates=3, save=True, save_file="xtda.npz")
td.analyse()
```

## How to cite

When using XTDDFT, please cite

```bash

@article{li2010spin,
  title={Spin-adapted open-shell random phase approximation and time-dependent density functional theory. I. Theory},
  author={Li, Zhendong and Liu, Wenjian},
  journal={The Journal of chemical physics},
  volume={133},
  number={6},
  year={2010},
  publisher={AIP Publishing}
}

@article{zhao2026spin,
  title={Spin-adapted open-shell time-dependent density functional theory: towards a simple and accurate method for spin-flip-down excitations},
  author={Zhao, Hewang and Li, Zhendong},
  journal={Molecular Physics},
  pages={e2631735},
  year={2026},
  publisher={Taylor \& Francis}
}

@article{li2013combining,
  title={Combining spin-adapted open-shell TD-DFT with spin--orbit coupling},
  author={Li, Zhendong and Suo, Bingbing and Zhang, Yong and Xiao, Yunlong and Liu, Wenjian},
  journal={Molecular Physics},
  volume={111},
  number={24},
  pages={3741--3755},
  year={2013},
  publisher={Taylor \& Francis}
}
```

## License

[Apache License 2.0](LICENSE)
