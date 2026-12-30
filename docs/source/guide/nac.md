# Non-Adiabatic Couplings (NAC)

Non-adiabatic derivative coupling vectors

$$
\mathbf{d}_{IJ}(\mathbf{R}) = \langle \Psi_I(\mathbf{R}) \mid \nabla_{\mathbf{R}} \Psi_J(\mathbf{R}) \rangle
$$

govern radiationless transitions and conical-intersection branching planes. XTDDFT provides both **native analytic NAC drivers** (for molecular ROKS and UKS calculations) and a **central finite-difference NAC driver** with orbital and amplitude alignment. All returned coupling vectors have shape `(mol.natm, 3)` in units of $\mathrm{bohr}^{-1}$.

## Theory Overview

Under the fixed-grid molecular approximation (holding quadrature grid coordinates and weights fixed at the reference geometry while differentiating AO basis functions, core Hamiltonians, ERIs, and XC kernels), analytic derivative couplings between TDA states $I$ and $J$ decompose into an **explicit orbital-overlap (metric) contribution** constructed from the transition density $\boldsymbol{\gamma}^{IJ}$ and an **amplitude-response / Lagrangian contribution** solved via a single adjoint Z-vector equation per state pair:

$$
\mathbf{d}_{IJ} = \sum_{pq} \gamma_{pq}^{IJ} \langle \phi_p \mid \nabla_{\mathbf{R}} \phi_q \rangle + \mathbf{d}_{IJ}^{\mathrm{CI/resp}},
$$

where for **excited–excited** pairs ($I, J \ge 1$) the amplitude-response term $\mathbf{d}_{IJ}^{\mathrm{CI/resp}}$ scales inversely with the energy gap $(E_J - E_I)^{-1}$ and contracts the nuclear derivatives of the response matrix $\mathbf{A}$ (including $\Delta A$ when active), while for **reference–excited** pairs ($0 \leftrightarrow J$ in `XTDA`) the coupling reduces to the corresponding transition-density / Z-vector response without a separate excited-pair gap denominator.

- **Spin selection**: Physical state `0` denotes the reference ground determinant, and positive integers `1, 2, ...` denote excited roots. Couplings between the reference state `0` and spin-flip states (`SF_TDA_up` or `XSF_TDA_down`) vanish identically by spin selection ($\Delta M_S \neq 0$).
- **Spin-adapted $\Delta A$ derivatives**: `nac_roks_sc.AnalyticNAC` respects `td.use_delta_a`, and `nac_roks_xsf.AnalyticNAC` includes the full nuclear derivative of the finite-spin $\Delta A$ tensor for `SA` in `{0, 1, 2, 3}` (requiring real amplitudes, an untruncated excitation space, and the traceless $\mathrm{OO}$ projection `remove=True` whenever `SA > 0`).
- **Native UKS SF-TDA NAC**: `nac_uks_sf.AnalyticNAC` implements native density-response analytic couplings for UKS/UHF `SF_TDA_up` and `XSF_TDA_down` (`SA=0`, `remove=False`) across ALDA0, MCOL, COL, pure HF, and RI-JK DF references without external `pyscf-forge` dispatch.
- **XC functional scope**: Nonlocal correlation (NLC) functionals are rejected by the analytic NAC drivers.

## Native Analytic NAC Drivers

After `td.kernel()`, select the analytic implementation with `engine`.
The hand-written driver is selected from the reference and the TDA solver.
The existing `AnalyticNAC(td, pairs)` imports below still work. Omitting
`engine` in `td.nac_method()` retains central differences.

```python
from XTDDFT.XTDDFT.xtda import XTDA

td = XTDA(mf, method=0, davidson=False, use_delta_a=True)
td.kernel(nstates=3)
pairs = [(0, 1), (1, 2)]
manual = td.nac_method(pairs=pairs, engine="manual").kernel()
ad = td.nac_method(pairs=pairs, engine="ad").kernel()
jac = td.nac_grad_method(pairs=pairs, engine="ad").kernel()
d01 = ad[0, 1]
jac12 = jac[1, 2]
```

A vector has shape `(N, 3)` in bohr⁻¹. Its Jacobian has shape `(3N, 3N)`
in bohr⁻², with the NAC component on the first axis and the differentiation
coordinate on the second. State 0 is the SCF reference. Positive labels
start at 1. The AD drivers accept `grid_response=True` for moving grids.

All five analytic drivers accept `kernel(use_etfs=True)` to apply electron translation factors (ETFs) for that call. This removes the antisymmetric AO overlap contribution and preserves the orbital response. Keep the default `use_etfs=False` when comparing with finite differences.

### Analytic NAC Route Table

| Module | Reference | Response Solver | Specific Requirements |
| --- | --- | --- | --- |
| `XTDDFT.XTDDFT.nac.nac_roks_sc` | Molecular ROKS/ROHF | `XTDA` | Respects `td.use_delta_a`; real orbitals/amplitudes |
| `XTDDFT.XTDDFT.nac.nac_uks_sc` | Molecular UKS/UHF | `XTDA` (UTDA) | Real orbitals/amplitudes |
| `XTDDFT.XTDDFT.nac.nac_roks_sfu` | Molecular ROKS/ROHF | `SF_TDA_up` | `method` in `{0, 1, 2}`; state `0` couplings vanish |
| `XTDDFT.XTDDFT.nac.nac_roks_xsf` | Molecular ROKS/ROHF | `XSF_TDA_down` | Requires real amplitudes, untruncated space, and `remove=True` whenever `SA > 0`; state `0` couplings vanish |
| `XTDDFT.XTDDFT.nac.nac_uks_sf` | Molecular UKS/UHF | `SF_TDA_up`, `XSF_TDA_down` | Native implementation (ALDA0/MCOL/COL/HF/DF-HF/DF-UKS); `XSF_TDA_down` requires `SA=0` and `remove=False` |

All native analytic NAC drivers support conventional integrals and RI-JK density fitting (`only_dfj=False`; note that DF validation checks ROKS/UKS reference families, with explicit DF-UHF support in `nac_uks_sf`) and automatically share cached XC derivatives via `_NACXCCache` when multiple distinct off-diagonal state pairs are requested within the memory budget.

### GPU execution

Select `set_backend("gpu")` before building the reference and keep it active through the NAC call.
For a molecular ROKS reference, use the same driver and state labels as on CPU.

```python
from pyscf import dft
from XTDDFT.utils.backend import set_backend
from XTDDFT.XTDDFT.xtda import XTDA

set_backend("gpu")
mf = dft.ROKS(mol, xc="pbe").to_gpu().density_fit(auxbasis="weigend").run()
td = XTDA(mf, davidson_backend="gpu")
td.kernel(nstates=3)
vectors = td.nac_method(pairs=[(0, 1), (1, 2)], engine="manual").kernel()
```

The GPU evaluates the AO response, XC contractions and integral derivatives. SciPy runs GMRES on the packed orbital rotations. The Z-vector back-substitution reuses the last AO response when the residual check used the exact solution returned by GMRES. The manual NAC driver returns NumPy arrays. AD and joint property drivers return CuPy arrays on GPU. Use conventional integrals or RI-JK for ROKS and UKS. Hand-written GPU NACs exclude meta-GGAs, NLC and nonzero GGA gradient shifts. Molecular [MECI](gradients_meci.md) uses the same GPU gradient and NAC drivers.

## Two gradients and one NAC on CPU or GPU

Use the analytic driver for your solver and reference from the table above.
After `td.kernel()`, request a single pair of distinct excited states on a
single molecular grid. The joint driver supports ROKS and UKS with conventional
integrals or RI-JK (`mf.density_fit()`, `only_dfj=False`). The restrictions on
both the gradient and the NAC apply. This example uses ROKS `XSF_TDA_down`.

```python
g1, g2, d12 = td.nac_method((1, 2), engine="manual").kernel_with_gradients()

# The same request with static AD
r = td.property_method(("gradient", "nac"), states=(1, 2), pairs=(1, 2), engine="ad").kernel()
g1, g2, d12 = r["gradient"][1], r["gradient"][2], r["nac"][1, 2]
```

The total gradients (Hartree/bohr) follow the requested order. The NAC
(bohr⁻¹) follows the same sign and `use_etfs` conventions as `kernel()`.
For fixed-grid excited-state pairs, the three Z equations share batched Fock responses. ROKS uses the shared
VC, VO and OC rotations. UKS uses separate alpha and beta VO rotations.
The ROKS GPU path shares low-rank factors between XC and RI-K. GMRES checks each
residual again at its original scale and continues only where needed.
This solves for Lagrange multipliers without forming nuclear derivatives
of the orbital coefficients. MECI uses this path automatically when a
projection step needs the analytic coupling. Independent calls to the
gradient and NAC drivers retain their separate solves.

For spin-conserving TDA, ALDA0 (`method=0`) and MCOL spin flips (`method=1`, positive
`collinear_samples`), the joint LDA/GGA driver makes two explicit XC grid
passes. Before the Z solve, each block
supplies both state gradients and the mixed NAC term. The driver releases
the third derivatives after contracting that block. After the solve, the
two gradient Z densities and the NAC response density share a second pass.
For ALDA0, only the transverse kernel uses the density component alone.
The longitudinal GGA response retains the density gradients on the same grid.
The Fock responses inside GMRES still evaluate their own grid contributions.

## Wavefunction overlaps

Call `left.overlap(right)` after both solves. Rows and columns index the left and right states, including reference state 0. The NumPy result preserves phases and root order. The two solvers must use the same restricted molecular model and the same closed and open shell counts. Their root counts may differ. For spin flips the reference-to-excited blocks vanish. Finite-spin XSF requires at least two open shells, the full excitation space and `remove=True`.

V3 evaluates Slater determinant overlaps using the Schur complement and complementary minors. The grouped implementation batches virtuals on NumPy or CuPy, retains small occupied-space operations on the CPU and checks amplitudes before cache reuse. If either solver disables acceleration or the grouped workspace runs out of memory, the original CPU implementation takes over. A smallest singular value below `1e-2` in the occupied MO block triggers direct minors. Geometry optimization and MECI use the excited-state block for tracking when V3 is supported.

For real ROKS or ROHF wavefunctions, `td.nac_method(pairs=[(1, 2)], method="overlap").kernel()` aligns each displaced column by the sign of its diagonal overlap, then antisymmetrizes the central difference. A diagonal magnitude below `align_threshold` issues a warning. Inspect possible root exchanges before using the result. Only `engine="fd"` accepts this option. The default `method="amplitude"` follows the orbital alignment procedure below.

## Finite-Difference NAC Driver

For cross-checking analytic NACs or handling routes without an analytic driver, call `td.nac_method(...)`:

```python
td = XTDA(mf, method=0, davidson_backend="cpu")
td.kernel(nstates=3)

nac = td.nac_method(
    pairs=[(0, 1), (1, 2)],
    step=1.0e-4,          # Cartesian displacement in Angstrom
    align_threshold=0.5,  # minimum overlap for signed-permutation alignment
)
vectors = nac.kernel()
d01 = vectors[(0, 1)]     # shape: (mol.natm, 3), unit: bohr^-1
```

At each displaced geometry $\mathbf{R}_0 \pm h\hat{\mathbf{e}}_{A\alpha}$, `NAC` computes the cross-geometry AO overlap $\mathbf{S}_{\mathrm{AO}}(\mathbf{R}_0, \mathbf{R})$, aligns displaced MOs and excited-state amplitudes via `signed_permutation`, and evaluates central finite differences in atomic units ($h / a_0$). If a degenerate subspace rotation violates unique signed-permutation matching above `align_threshold`, `NAC` raises a `ValueError` rather than returning silently corrupted phases.

:::{note}
Finite-spin `XSF_TDA_down` finite-difference NACs require an untruncated excitation space (`frozen=None`) and the traceless $\mathrm{OO}$ projection (`remove=True` when `SA > 0`).
:::

## Support Matrix

| NAC Path | ROKS/ROHF | UKS/UHF | CPU / GPU | Molecular / PBC |
| --- | :---: | :---: | :---: | :---: |
| Native `AnalyticNAC` (`XTDA`, `SF_TDA_up`, `XSF_TDA_down`) | Yes (`SA>0` needs `remove=True`) | Yes (`XSF_TDA_down` needs `SA=0, remove=False`) | CPU and GPU | Molecular only |
| Finite-difference `td.nac_method(...)` | ROKS, also ROHF with `method="overlap"` | No (restricted references only) | CPU and GPU | Molecular only |
