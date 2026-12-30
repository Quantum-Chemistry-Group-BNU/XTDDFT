<div align="left">
  <img src="./docs/source/_static/logo-xtddft.jpg" height="80px"/>
</div>

# XTDDFT

Spin-adapted time-dependent density functional theory for open-shell systems.
The current development code is on the `main` branch. Response classes are
in `XTDDFT/`, shared numerical helpers are in `utils/`, and runnable
examples are in `examples/`.

[User guide](docs/source/index.md) · [Examples](docs/source/examples/index.md)

## Installation

The package requires Python 3.9 or newer.

Install the CPU version from the repository root.

```bash
pip install -e .
pip install -e ".[test]"       # optional: pytest and geomeTRIC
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
inherit the setting from the reference solver.

## Automatic molecular acceleration

The standard solvers select the available FP64 kernels for each calculation.
For example, `XTDA(mf)` handles both restricted and unrestricted orbitals.
The original imports, Davidson defaults and energy units are unchanged.

The native kernels are optional. To enable them, run the command for your
backend from the root of an editable checkout.

```bash
make cpu                       # C++20 and BLAS
make cuda ARCH=sm_80           # set ARCH for your CUDA device
```

All three TDA solvers and `SOCSI` accept the same `accelerate` option.

| Setting | Behavior |
| --- | --- |
| `True` (default) | Select supported optimizations automatically and fall back when needed. |
| `"python"` | Keep Python optimizations and skip XTDDFT's C++ and CUDA kernels, even after building them. |
| `False` | Use the reference implementation on the same backend. |

For example, `td = XTDA(mf, accelerate="python")` still uses NumPy or CuPy.
Use `engine` on the gradient or NAC driver to select a derivative method.
Changing `accelerate` leaves the device and derivative method unchanged.
See [memory limits and recovery](docs/source/guide/performance.md#optional-molecular-acceleration).

## Response methods

Start from a converged ROKS/ROHF or UKS/UHF reference with integer
occupations and a finite SCF energy. Use `td.mf` for orbital indices after
the solver groups orbitals by occupation.

Pass a positive integer to `kernel(nstates=...)`. The solver returns energies
in eV and one eigenvector per column. `td.e` stores energies in Hartree.
Use `td.nstates` for the actual root count and check `td.converged` for
iterative solves. See [saving and restarting](docs/source/guide/properties_analysis.md).

For Davidson or Krylov, pass extra trial vectors
as rows of `init_space`. The solver combines them with its default guesses
and keeps the linearly independent directions.

### XTDA: spin-conserving response

```python
from XTDDFT.XTDDFT.xtda import XTDA

td = XTDA(mf, method=0, davidson=True, davidson_backend="cpu",
          davidson_method="krylov")
energies_ev, vectors = td.kernel(nstates=3)
td.analyse()
```

XTDA uses `method=0` and supports Davidson, Krylov, and dense diagonalization
for spin-conserving excitations ($S_f=S_i$ on restricted references).
When `nv=0`, XTDA can still solve core-to-open excitations if the CO block
is nonempty. Use `save=True` or `td.save_results("xtda.npz")` to write
compressed excitation results.

### SF_TDA_up: spin-flip-up response

```python
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up

td = SF_TDA_up(mf, method=1, collinear_samples=20)
energies_ev, vectors = td.kernel(nstates=3)
```

`method=0` selects ALDA0, `method=1` the multicollinear approximation (MCOL),
and `method=2` the collinear approximation (COL). These are spin-flip-up excitations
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

## Direct spin-spin contribution to zero-field splitting

Use a converged molecular ROHF/ROKS reference or a completed restricted
`XTDA`, `SF_TDA_up`, or `XSF_TDA_down` calculation. For XSF use `SA=3` and
`remove=True`. See [the four-branch example](examples/molecule/run_ssc.py).

```python
from XTDDFT.XTDDFT.ssc import SSC

ground = SSC(mf)
ground.kernel()
excited = SSC(td)
tensor = excited.kernel()  # use kernel(state=1) to select the first excited root
print(excited.states, excited.D, excited.E, excited.axes)
```

`SSC(obj)` follows the project backend. Pass `backend="cpu"` or
`backend="gpu"` to override it. The GPU path uses four-centre Rys
derivatives from GPU4PySCF (tested with 1.7.0 and 1.9.4) and requires one visible
CUDA device. Both paths return NumPy arrays.

Each root retains all configuration interference terms. The calculation
uses real spatial orbitals and excludes SOC and coupling
between electronic roots. The Cartesian tensor has shape `(nroots, 3, 3)`,
including for the reference (state 0). Tensor elements and D, E are in
cm⁻¹. Columns of `axes` form a right-handed frame ordered by increasing
absolute principal value. With this choice, D = 3Z/2 and E = (X − Y)/2.
For S below 1 the tensor vanishes and axes are undefined (NaN).

## Zero-field splitting from SOC and SSC

Use a completed molecular `SOCSI` calculation. The default includes the
target root's direct SSC and all SOC couplings in the retained SI space.
See the [O₂ example](examples/molecule/run_zfs.py) for separate SOC and SSC runs.

```python
from XTDDFT.XTDDFT.soc import SOCSI
from XTDDFT.XTDDFT.ssc import ZFS

soc = SOCSI(mf, nstates=(8, 8, 4), cal_osc=False)
soc.kernel(printnum=0)
zfs = ZFS(soc)
tensor = zfs.kernel()                  # reference, state 0
print(zfs.D, zfs.E, zfs.axes, zfs.levels)
tensor = zfs.kernel("|So>", state=1)   # first XTDA root
```

`ZFS(soc)` inherits the backend of `SOCSI`. For example, use
`ZFS(soc, backend="cpu")` to compute SSC and solve the joint matrix on
the CPU with existing GPU SOC results. The GPU path uses CuPy for joint
matrices of dimension 256 or larger. Projection stays on the CPU.
Run the single-GPU example with
`CUDA_VISIBLE_DEVICES=0 XTDDFT_BACKEND=gpu python examples/molecule/run_zfs.py`.

The excited blocks are `|S->` (XSF), `|So>` (XTDA) and `|S+>` (UP).
For several targets, use `zfs.kernel(ssc="all")` to include each root's
own SSC block, then `zfs.project("|So>", state=1)` to reuse the eigensystem.
Direct SSC between different roots is excluded. Use `ssc=None` for SOC
alone or `include_soc=False` for SSC alone.

The full SI spectrum `e` is in Hartree. For the selected multiplet,
`levels` gives the relative splittings in cm⁻¹. The 3×3 tensor, D and E
are in cm⁻¹ and use the SSC axis convention. Check `weights` for mixing
with other roots and `residual` for splitting beyond the rank-two fit.
Compare increasing root counts to check convergence.

## Transition densities, dipoles, and NTOs

For a completed `XTDA` calculation, state 0 denotes the reference and
positive state labels select excited roots.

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

Analytic nuclear gradients support molecular ROKS and UKS references on CPU
and GPU with conventional integrals or RI-JK density fitting (`only_dfj=False`).

```python
gradient = td.nuc_grad_method(state=1).kernel()
```

The state number is one-based and refers to an excited state. Implemented
routes are XTDA `method=0` and SF-TDA / XSF-TDA `method=0` (ALDA0), `1`
(multicollinear), or `2` (collinear). Restricted XSF-TDA-down gradients
require `SA=0` or `SA=3`. GPU gradients exclude MGGA functionals and
positive `mcol_grad_shift` values. See the [gradient guide](docs/source/guide/gradients_meci.md)
for derivative requirements at small spin polarization.

Import `GeometryOptimizer` and `MECI` from `XTDDFT.XTDDFT.optimize`.
Single-state optimization requires `pip install geometric`. The
[geometry optimization example](examples/molecule/opt_geometry.py) follows
one root by overlap and checks convergence before reporting its energy.

On CPU and GPU, molecular MECI uses a [joint calculation](docs/source/guide/nac.md#two-gradients-and-one-nac-on-cpu-or-gpu)
when a projection step needs two excited-state gradients and their analytic NAC.
Separate XTDA, UTDA, and MCOL spin-flip gradients can share reference XC blocks
at one geometry. The cache budget adapts to available RAM, the remaining PySCF
memory budget, and available device memory on GPU.

Grid parallelism also covers the XSF-TDA kernel in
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

Dense molecular CPU XTDA/UTDA and both spin-flip directions use these
workers for real double-precision LDA, GGA and MGGA grid contractions.
Spin-flip solvers support both ALDA0 and MCOL. For 16 cores, set
`OMP_NUM_THREADS=16` and `XTDDFT_MCOL_WORKERS=16` before launching Python
and keep the BLAS limits above at one. The contraction limits concurrency
by the PySCF thread count, available tiles and estimated workspace.
Without explicit single-thread BLAS limits it processes one tile at a
time. Same-space scalar kernels can reuse transposed orbital-pair blocks
even for signed weights. For multicomponent kernels this requires the
estimated error from kernel asymmetry to stay within the tile's share of
1e-12 Ha. XTDA always computes the full mixed-spin block. No molecular
point-group symmetry is required.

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

## Analytic molecular properties

Run `td.kernel()` first. XTDA, SF-TDA-up and XSF-TDA-down use the same
[property drivers](XTDDFT/properties.py) on CPU and GPU. Select
`engine="manual"` for hand-written gradients or NACs and `engine="ad"`
for static automatic differentiation. The numbers below are physical state
labels. The reference is 0 and excited roots start at 1.

```python
pair = (1, 2)
g1 = td.nuc_grad_method(state=1, engine="manual").kernel()
g1_ad = td.nuc_grad_method(state=1, engine="ad").kernel()
d12 = td.nac_method(pairs=pair, engine="ad").kernel()[pair]
h1 = td.hessian_method(state=1).kernel()
jac12 = td.nac_grad_method(pairs=pair).kernel()[pair]
mu12 = td.transition_dipole_method(pairs=pair).kernel()[pair]
dmu12 = td.transition_dipole_grad_method(pairs=pair).kernel()[pair]
```

When several properties are needed, share the response in one call.

```python
r = td.property_method(
    ("gradient", "hessian", "nac", "nac_gradient", "transition_dipole", "dipole_gradient"),
    states=(1, 2), pairs=(1, 2), engine="ad",
).kernel()
g1, h2, d12 = r["gradient"][1], r["hessian"][2], r["nac"][1, 2]

# After soc.kernel() on a SOCSI instance
hso = soc.soc_method().kernel()
dhso = soc.soc_grad_method().kernel()
```

The joint driver defaults to AD. Hessians and the nuclear derivatives of
NACs, complex SOC matrices and transition dipoles require AD. Fixed grids
are the default. Set `grid_response=True` for moving atom-centered Becke
grids. Existing `analytic_*` methods remain available. The
[CH₂ example](examples/molecule/CH2/ad_property/README.md) demonstrates
`PropertyDriver([xtda, sf, xsf], ...).kernel()` for shared orbital response
and [two-root GPU calculations](examples/molecule/CH2/ad_property/run.py).

## Cross-geometry wavefunction overlaps

After solving two molecular geometries with the same restricted model
(`XTDA`, `SF_TDA_up` or `XSF_TDA_down`), use

```python
W = left.overlap(right)
w12 = W[1, 2]  # left root 1 against right root 2
```

The NumPy matrix includes reference state 0 and preserves root order and
phase. Both `accelerate=True` and `accelerate="python"` group virtual orbitals
and reuse unchanged determinant coefficients. Set `accelerate=False` on either
solver for the original V3 contraction on the CPU. Both geometry optimization
and MECI use these overlaps for state tracking on supported references.
They use projected amplitudes for Davidson guesses and for tracking when
V3 is unavailable, including UKS.
The [NAC guide](docs/source/guide/nac.md#wavefunction-overlaps)
describes the restrictions, fallback and phase convention.

## Non-adiabatic couplings

[Molecular NACs](docs/source/guide/nac.md) run on CPU and GPU. Set the backend
before building the reference. The original `td.nac_method()` call defaults to
`engine="fd"`. Specify `engine="manual"` or `engine="ad"` for analytic NACs.
The original manual NAC driver returns NumPy arrays on both backends. AD
and joint drivers return arrays on the selected backend.

The finite-difference NAC driver supports molecular ROKS with XTDA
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

The default `method="amplitude"` aligns molecular orbitals and excited-state
amplitudes at displaced geometries before applying the central finite difference. Excited-state labels
refer to the original `td.kernel()` solution. Finite-spin XSF-TDA requires the
untruncated excitation space with the traceless OO projection (`remove=True`).

For real molecular ROKS or ROHF, `td.nac_method(pairs=[(1, 2)], method="overlap").kernel()`
uses central differences of phase-aligned many-electron overlaps, keeping the
root order at each displacement. This option only applies to `engine="fd"`.

### Analytic unrestricted SF-TDA

The native analytic NAC driver supports molecular UKS/UHF references
with conventional integrals and RI-JK UKS references. CPU also supports DF-UHF. It covers SF-TDA-up
and XSF-TDA-down (`SA=0`, `remove=False`) with ALDA0, MCOL, COL, or pure HF.
The standard `pyscf-forge` dependency is sufficient.

```python
# td is an unrestricted SF-TDA object after td.kernel()
vectors = td.nac_method(pairs=[(1, 2)], engine="manual").kernel()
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
