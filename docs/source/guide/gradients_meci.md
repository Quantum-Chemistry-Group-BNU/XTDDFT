# Gradients, Geometry Optimization & MECI

XTDDFT provides analytic excited-state nuclear gradients for molecular ROKS and UKS references across all three response solvers, finite-difference verification helpers, geometry optimization via PySCF/geomeTRIC, and a standalone single-ended Minimum Energy Conical Intersection (MECI) optimizer.

## Theory Overview

Analytic excited-state gradients are formulated via the **Lagrangian / Z-vector (coupled-perturbed Kohn-Sham)** method: the excited-state total energy $E_I = E_0 + \omega_I$ (where $\omega_I$ is the excitation energy) is made stationary with respect to orbital rotations $\mathbf{Z}$ by solving a single linear response equation per excited state, avoiding explicit calculation of $3N_{\mathrm{atom}}$ perturbed MO coefficients.

- **Spin adaptation.** Restricted `XTDA` with `use_delta_a=True` and restricted `XSF_TDA_down` with `SA=3` include the nuclear derivatives of $\Delta A$ and its orbital response. Restricted `XSF_TDA_down` gradients support `SA=0` and `SA=3`. The gradient driver raises `NotImplementedError` for `SA=1` or `SA=2`.
- **Transverse XC derivatives.** MCOL (`method=1`) requires third derivatives. ALDA0 (`method=0`) normally uses second derivatives for gradients, but its small-spin quadrature also requests third derivatives. COL (`method=2`) omits the transverse semilocal kernel.
- **Two-stage single-ended MECI optimization**: `MECI` implements a hybrid algorithm:
  1. **Far-seam approach** ($\Delta E > \text{switch\_gap}$): Levine-Coe-Martinez (2008) smoothed penalty objective with a covalent model-Hessian damped BFGS step.
  2. **Near-seam refinement** ($\Delta E \le \text{switch\_gap}$): Sicilia-Blancafort-Bearpark-Robb (2008) / Bearpark-Robb-Schlegel (1994) composed-step gradient projection in the branching plane $(\mathbf{g}_{\mathrm{diff}}, \mathbf{h})$. Depending on the route and geometry, the near-seam branching plane selects native analytic NACs (`analytic`), rank-1 reference-state intersection handling (`rank1-ref`), Maeda-Ohno-Morokuma (2010) branching-plane updating (`bpu`), or gradient-difference-only (`gdv-only`) when the perpendicular coupling is negligible or BPU is not yet initialized. (See references in [How to Cite](../development/citation.md).)

## Analytic Excited-State Nuclear Gradients

Call `td.nuc_grad_method(state=...)` after `td.kernel()` with a **1-based** excited-state index:

```python
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

td = XSF_TDA_down(mf, method=1, SA=3, collinear_samples=20)
td.kernel(nstates=3)

# state=1 selects the lowest excited root (1-based!)
grad_driver = td.nuc_grad_method(state=1)
grad = grad_driver.kernel()   # shape: (mol.natm, 3), unit: Hartree / Bohr
```

The default `engine="manual"` retains the hand-written gradient driver.
Choose `engine="ad"` to use static automatic differentiation on the same
solver. The Hessian is the total energy Hessian in Hartree/bohr² with
shape `(3N, 3N)`. To include grid and Becke weight derivatives, set
`grid_response=True` on the AD driver.

```python
gradient = td.nuc_grad_method(state=1, engine="ad").kernel()
hessian = td.hessian_method(state=1, engine="ad").kernel()

# Share the response when both are needed
r = td.property_method(("gradient", "hessian"), states=(1, 2), engine="ad").kernel()
g1, h2 = r["gradient"][1], r["hessian"][2]
```

:::{warning}
A successful energy calculation does not guarantee that LibXC provides the derivatives needed for gradients. For example, if `pyscf.dft.libxc.max_deriv_order('hse06')` returns 2, a restricted ALDA0 spin-flip gradient can fail at weakly polarized grid points. Switching to COL changes the response model.
:::

Implemented analytic routes (`XTDDFT/grad/__init__.py`):

- `XTDA` (`method=0`) on molecular **ROKS** or **UKS** (conventional or RI-JK DF with `only_dfj=False`).
- `SF_TDA_up` (`method` in `{0, 1, 2}`) on molecular **ROKS** or **UKS** (conventional or RI-JK DF).
- `XSF_TDA_down` (`method` in `{0, 1, 2}`) on molecular **ROKS** (`SA=0` or `SA=3` only) or **UKS** (`SA=0`), conventional or RI-JK DF.
- Periodic (PBC) systems and RI-J (`only_dfj=True`) are not supported; GPU analytic gradients do not support MGGA functionals or `mcol_grad_shift > 0`.

Both analytic and finite-difference gradients count excited states from 1. They check the selected root for convergence and finite energies and amplitudes. `excited_energy` requests two extra roots to stabilize iteration and raises `ValueError` if the requested state is unavailable.

## Finite-Difference Gradients

For verifying new functionals or custom setups, `XTDDFT.XTDDFT.grad.finite_difference` provides second-order (`fd_gradient`), fourth-order (`fd_gradient_forth`), and forward-difference (`forward_difference`) numerical gradient helpers:

```python
from XTDDFT.XTDDFT.grad.finite_difference import fd_gradient

atoms = [("C", [0.0, 0.0, 0.0]), ("H", [0.0, 0.95, 0.15]), ("H", [0.10, -0.75, 0.65])]
g_num = fd_gradient(
    atoms, state=1, mk="xsf_down", xc="b3lyp",
    spin=2, basis="6-31g", h=1e-4, method=1, cs=20,
    davidson_verbose=False,
)
```

Supported `mk` labels: `"xsc"`, `"usc"`, `"xsf_up"`, `"usf_up"`, `"xsf_down"`, `"usf_down"`.

## Excited-State Geometry Optimization

Run the molecular response calculation first. Install geomeTRIC with `pip install geometric` for single-state optimization. See `examples/molecule/opt_geometry.py` for the full example.

```python
from XTDDFT.XTDDFT.optimize import GeometryOptimizer

opt = GeometryOptimizer(td, state=1, track_states=True, buffer_states=2,
                        max_steps=50, trajectory_file="excited.xyz")
mol_opt = opt.kernel()
if not opt.converged:
    raise RuntimeError("Excited-state optimization did not converge")
print(opt.history[-1].state, opt.history[-1].energy)
```

Both optimizers use V3 many-electron overlaps for supported restricted references. UKS and finite-spin XSF without the traceless OO projection use projected amplitudes. Single-state optimization selects the largest absolute overlap with the last accepted root. MECI compares the two-state subspaces for a pair of excited roots. Set `track_states=False` to follow a fixed energy index. Inspect the overlap near degeneracies, where a single root can be ambiguous.

Only accepted geometries enter the XYZ file and `history`. The step table reports the root, overlap, energy change (Ha), RMS and maximum gradients (Ha/Bohr), and aligned RMS and maximum displacements (Å). Check `converged` before using the last energy. Use `td_opt` and `history[-1].state` for final properties.

Both optimizers reuse the last accepted SCF density by default. Set `reuse_td_guess=True` to augment the default Davidson guesses with projected amplitudes. This is enabled by default for single-state optimization and optional for MECI. The extra vectors can increase work per iteration. Both guesses are skipped above `scf_guess_max_step` (default maximum atomic displacement of 0.25 Bohr). If a reused guess fails to converge, the solver retries with its standard guess.

### Constrained optimization

Pass `constraints="constraints.txt"` to `GeometryOptimizer` to use a [geomeTRIC constraint file](https://geometric.readthedocs.io/en/latest/constraints.html). Atom numbers start at 1 in the input geometry. For example, if atoms 1–30 are the active region and 31–120 are the surrounding matrix, freeze the matrix at its initial coordinates with this file.

```text
$freeze
xyz 31-120
$end
```

Use `$set` with a target value to constrain a distance (Å), angle or dihedral (degrees). For example, `distance 1 2 1.12` under `$set` targets 1.12 Å. The single-state optimizer accepts one set of targets per run and rejects `$scan` and `$options`. Omit `constraints` for an unconstrained run.

Constrained steps report projected gradients and the maximum absolute constraint error (`step.cmax`, Å or degrees). geomeTRIC enforces constraints precisely once all errors are within 0.1 Bohr or radians. Check the final error and `opt.converged` before using the geometry.

### D3 dispersion in single-state optimization

Install `pyscf-dispersion` and set `mf.disp` before the first SCF calculation. Use `"d3zero"` for D3(0) or `"d3bj"` for D3(BJ). Match the damping model to the reference calculation. Both work with the same constraint files.

```python
mf = dft.ROKS(mol, xc="pbe0").density_fit()  # build mol with basis="def2-tzvp"
mf.disp = "d3zero"
mf.kernel()
assert mf.converged
td = XTDA(mf)
td.kernel(nstates=3)
opt = GeometryOptimizer(td, state=1, constraints="constraints.txt")
mol_opt = opt.kernel()
assert opt.converged
```

At each geometry, PySCF includes the state-independent dispersion energy in `mf.e_tot`. The log lists this contribution as `E(disp)`. The total energy is `mf.e_tot + td.e[state - 1]`. The single-state optimizer adds the dispersion derivative to the XTDDFT gradient before constraint projection. A standalone `td.nuc_grad_method(...).kernel()` still returns the gradient without D3.

## Single-Ended MECI Optimization

`XTDDFT.XTDDFT.optimize.MECI.MECI` optimizes Minimum Energy Conical Intersections directly from a completed molecular CPU or GPU response object (inheriting the analytic gradient `SA=0` or `SA=3` restriction for restricted `XSF_TDA_down`):

```python
from XTDDFT.XTDDFT.optimize import MECI

# td is a completed molecular XTDA, SF_TDA_up, or XSF_TDA_down solver
meci = MECI(
    td,
    states=(1, 2),          # distinct physical states (>= 1 for spin-flip solvers)
    track_states=True,      # overlap-based root tracking
    buffer_states=2,        # extra roots solved to avoid root flipping
    max_steps=60,
    switch_gap=0.02,        # Hartree threshold for penalty -> gradient projection
    conv_gap=1e-4,          # Hartree gap convergence
    trajectory_file="meci_traj.xyz",
)
mol_opt = meci.kernel()
print("Converged:", meci.converged, "Final gap (Ha):", meci.history[-1].gap)
```

For a GPU calculation, call `set_backend("gpu")` before building the GPU4PySCF reference and keep that backend active through `meci.kernel()`. Set `davidson_backend="gpu"` on the TDA solver to run Davidson on the same device. MECI inherits the solver settings at each geometry. The GPU handles the electronic gradients, analytic NACs and batched V3 contractions. The CPU handles occupied-space minors, root selection and geometry updates. The small-gap cutoff and branching-plane fallback are unchanged.

MECI checks the full pool of candidate roots for convergence and finite values before tracking. If a buffer root fails, reconverge the response before starting the optimization. State 0 remains the reference for spin-conserving intersections.

When a projection step needs the analytic NAC between two excited states, MECI
uses [joint gradients and NAC](nac.md#two-gradients-and-one-nac-on-cpu-or-gpu)
on supported molecular ROKS and UKS paths. The approach phase and steps below
the NAC gap threshold still compute only the required gradients.

When gradients run separately, spin-conserving and MCOL spin-flip calculations
can reuse matching reference XC blocks at one geometry. The cache uses up to
a quarter of the smaller of available system RAM and the unused PySCF memory
budget. GPU calculations also respect the available device memory.

## Support Matrix

| Feature | CPU (ROKS / UKS) | GPU (ROKS / UKS) | Conventional / RI-JK DF | Molecular / PBC |
| --- | :---: | :---: | :---: | :---: |
| Analytic gradients (`XTDA`, `SF_TDA_up`, `XSF_TDA_down`) | Yes / Yes (`XSF_TDA_down` ROKS: `SA=0, 3`) | Yes / Yes (no MGGA; no `mcol_grad_shift>0`) | Yes / Yes (`only_dfj=False`) | Molecular only |
| Finite-difference wrappers (`fd_gradient*`) | Yes / Yes | No (`excited_energy` only) | Conventional only (`excited_energy` accepts `with_df`) | Molecular only |
| Single-ended `MECI` optimizer | Yes / Yes (`XSF_TDA_down` ROKS: `SA=0, 3`) | Yes / Yes (same limits as gradients and NACs) | Yes / Yes (`only_dfj=False`) | Molecular only |
