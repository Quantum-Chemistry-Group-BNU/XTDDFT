# Excited-State Properties & Analysis

All three solvers support transition density matrices, natural transition orbitals (NTOs) and result archives. Ground-to-excited transition dipoles and oscillator strengths are available through `XTDA`. The table below gives the state labels for each method.

:::{important}
**State Indexing & Matrix Ordering Conventions (Verify Before Calling!)**

XTDDFT uses **physical state labels** for transition properties (`0` = reference ground state; `1, 2, ...` = excited roots), while **array-indexed helpers** use **0-based root indices** (`0` = first excited root):

| Method | Indexing Convention | Matrix / Orbital Basis Order |
| --- | --- | --- |
| `td.transition_density_matrix(state_f, state_i)` | Physical: `0` = ground (`XTDA` / `SF_TDA_up`), `1, 2, ...` = excited (`XSF_TDA_down` accepts excited states `>= 1` only) | `XTDA` ROKS & `XSF_TDA_down` ROKS: spatial `C\|O\|V`; `SF_TDA_up` & UKS solvers: spin-MO `alpha\|beta` |
| `td.nto(state_f, state_i, nroots=...)` | Same physical state labels as `transition_density_matrix` | Same MO/spin-MO basis as `transition_density_matrix` |
| `td.block_nto(state=0, nroots=...)` | **0-based excited-root index** (`0` = first excited state) | Restricted `C\|O\|V` (`XTDA` / `XSF_TDA_down`); spin-MO `alpha\|beta` (`SF_TDA_up`) |
| `td.transition_dipoles_ground()` (`XTDA`) | Array row `0` = first excited state (`1 <- 0`) | Shape `(nstates, 3)` in atomic units (length gauge, nuclear charge center) |
| `td.transition_dipole_matrix()` | **0-based excited-root array order** (`[i, j]` = excited root `i+1` vs `j+1`) | Shape `(nstates, nstates, 3)` in atomic units |
| `td.nuc_grad_method(state=1).kernel()` | **1-based excited-state index** (`1` = lowest excited root) | Driver `.kernel()` returns shape `(natm, 3)` in Hartree/Bohr |
:::

## Transition Densities, Dipoles, and Oscillator Strengths

```python
# XTDA: state 0 is the reference ground state; states 1, 2, ... are excited states
gamma_10 = td.transition_density_matrix(state_f=1, state_i=0)
mu_0n = td.transition_dipoles_ground()          # shape (nstates, 3), a.u.
osc_0n = td.osc_str()                           # dimensionless oscillator strengths
mu_mn = td.transition_dipole_matrix(include_ground_dipole=False)  # shape (nstates, nstates, 3)

# Print formatted tables and return dict (XTDA) or (tdm, osc) tuple (SF solvers)
tdm_summary = td.calculate_TDM()
```

Notes for spin-flip solvers:

- **`SF_TDA_up`**: Reference-to-excited transition densities (`state_f=0` or `state_i=0`) vanish identically by spin selection and return a zero matrix; excited-to-excited pairs (`state_f >= 1`, `state_i >= 1`) return the spin-MO transition density in `alpha|beta` order.
- **`XSF_TDA_down`**: `transition_density_matrix(state_f, state_i)` and `nto(state_f, state_i)` accept excited-state labels (`>= 1`) only. For `state_f == state_i`, the matrix represents the state density difference relative to the reference.
- Length-gauge transition dipole moments use the nuclear charge center as the common origin and are implemented for **molecular systems only**.

## NTOs, Block-NTOs, and Cube Export

```python
from XTDDFT.utils.visualize import write_nto_cubes

# Standard NTO SVD of the transition density matrix (physical labels)
singular_values, holes, particles = td.nto(state_f=1, state_i=0, nroots=2)

# Block-resolved SVD channels (0-based excited-root index!)
blocks = td.block_nto(state=0, nroots=2)
for name, info in blocks.items():
    print(name, "weight =", f"{info['block_weight']:.4f}")

# Export hole/particle orbitals as PySCF .cube files
cube_info = write_nto_cubes(td, state_f=1, state_i=0, nroots=2, outdir="nto_cubes")
```

- On `XSF_TDA_down`, `block_nto` is implemented for **restricted** (`ROKS`/`ROHF`) references and returns four blocks: `"CV"`, `"CO"`, `"OV"`, and `"OO"` (with `"trace_overlap"` reported on `"OO"`).
- On `SF_TDA_up`, `block_nto` returns the single `"CV"` block (`beta_occ -> alpha_vir`).
- For unrestricted references, `write_nto_cubes` writes separate `*_alpha.cube` and `*_beta.cube` files rather than merging orthogonal spin channels.
- Note that `write_nto_cubes` defaults to `(state_f=1, state_i=0)`, which is designed for `XTDA`. For `XSF_TDA_down` (which rejects `0`), pass excited-state labels (`state_f=2, state_i=1`); for `SF_TDA_up`, reference-to-excited pairs `(1, 0)` have a zero transition density.

## Symmetry Analysis

Excited-state irreducible representations can be computed directly inside `td.analyse(...)` or programmatically via `XTDDFT.utils.symmetry`:

```python
from XTDDFT.utils.symmetry import analyze_excited_state_symmetry

# Inline during analyse()
td.analyse(threshold=0.1, analyze_symmetry=True, point_group=None, symmetry_tol=1e-3)

# Programmatic report (projection_backend: "auto", "ao_permutation", or "spglib_ao_permutation")
report = analyze_excited_state_symmetry(
    td, energy_tol=1e-5, symmetry_tol=1e-5, projection_backend="auto",
)
print(report.format_text())
```

Molecular geometry symmetry detection (`detect_geometry_symmetry`) requires `libmsym` (Linux/Windows), even when an explicit `point_group` is supplied; periodic cells use `spglib` via `detect_pbc_spglib_symmetry`. Symmetry analysis expects CPU NumPy arrays on `td.e` and `td.v` (transfer GPU arrays to CPU before calling).

## Saving & Reloading Results (`.npz` and Molden)

Passing `save=True` to `td.kernel(...)` or calling `td.save_results("results.npz")` writes a compressed `.npz` archive containing `e_ha`, `e_ev`, `vectors`, `class_name`, `method`, `method_label`, `nstates`, and (when available) `converged`, `SA`, `raw_vectors`, `fglobal`, and `remove`.

`td.save_results` returns the actual filename and records it in `td.result_file`. It appends `.npz` when needed and rejects metadata that would overwrite result fields. Each new solve clears the previous results, so save them before reusing the solver.

To restart an iterative `XTDA` calculation on the same reference, use the raw trial vectors in the original orbital basis. The following example continues the calculation in the minimal example. Dense archives omit `raw_vectors`.

```python
import numpy as np

path = td.save_results("restart", label="initial run")
with np.load(path, allow_pickle=False) as data:
    if not data["converged"].all():
        raise RuntimeError("Check unconverged roots before restarting")
    initial = data["raw_vectors"].T
    count = int(data["nstates"])

actual, vectors = td.kernel(nstates=count, init_space=initial)
```

For older archives, compare `nstates` with the number of energies, vector columns and convergence flags (when present). Check that `e_ev` agrees with `e_ha * 27.2113834`. If the fields disagree, regenerate the archive before post-processing.

Helper scripts in `examples/molecule/mol_chk_to_molden.py` and `examples/pbc/pbc_chk_to_molden.py` export PySCF checkpoints to `.molden` files for external viewers (e.g., Multiwfn, VMD, Avogadro).

## Support Matrix

| Analysis Feature | `XTDA` | `SF_TDA_up` | `XSF_TDA_down` | Molecular / PBC |
| --- | :---: | :---: | :---: | :---: |
| `analyse()` & $\Delta\langle S^2\rangle$ | Yes | Amplitudes only (no $\Delta\langle S^2\rangle$) | Yes (`SA=0` / UKS; `NaN` for restricted `SA>0`) | Both |
| `transition_density_matrix` & `nto` | `0` & `>=1` | `0` (zero) & `>=1` | `>=1` only | Both |
| `block_nto` | Yes | Yes (`CV`) | ROKS only | Both |
| `transition_dipoles_ground` / `osc_str` | Yes | N/A | N/A | Molecular only |
| `transition_dipole_matrix` / `calculate_TDM` | Yes | Yes | Yes | Molecular only |
| `write_nto_cubes` | Yes (default `1, 0`) | Yes (use `>=1, >=1`) | Yes (use `>=1, >=1`) | Both |
| `analyze_excited_state_symmetry` | Yes | Yes | Yes | Both (CPU; `libmsym` / `spglib`) |
