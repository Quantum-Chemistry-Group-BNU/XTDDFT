# Non-Adiabatic Couplings (NAC)

Non-adiabatic derivative coupling vectors

$$
\mathbf{d}_{IJ}(\mathbf{R}) = \langle \Psi_I(\mathbf{R}) \mid \nabla_{\mathbf{R}} \Psi_J(\mathbf{R}) \rangle
$$

govern radiationless transitions and conical-intersection branching planes. XTDDFT provides both **native analytic NAC drivers** (for molecular CPU ROKS and UKS calculations) and a **central finite-difference NAC driver** with orbital and amplitude alignment. All returned coupling vectors have shape `(mol.natm, 3)` in units of $\mathrm{bohr}^{-1}$.

## Theory Overview

Under the fixed-grid molecular CPU approximation (holding quadrature grid coordinates and weights fixed at the reference geometry while differentiating AO basis functions, core Hamiltonians, ERIs, and XC kernels), analytic derivative couplings between TDA states $I$ and $J$ decompose into an **explicit orbital-overlap (metric) contribution** constructed from the transition density $\boldsymbol{\gamma}^{IJ}$ and an **amplitude-response / Lagrangian contribution** solved via a single CPHF/CPKS Z-vector equation per state pair:

$$
\mathbf{d}_{IJ} = \sum_{pq} \gamma_{pq}^{IJ} \langle \phi_p \mid \nabla_{\mathbf{R}} \phi_q \rangle + \mathbf{d}_{IJ}^{\mathrm{CI/resp}},
$$

where for **excited–excited** pairs ($I, J \ge 1$) the amplitude-response term $\mathbf{d}_{IJ}^{\mathrm{CI/resp}}$ scales inversely with the energy gap $(E_J - E_I)^{-1}$ and contracts the nuclear derivatives of the response matrix $\mathbf{A}$ (including $\Delta A$ when active), while for **reference–excited** pairs ($0 \leftrightarrow J$ in `XTDA`) the coupling reduces to the corresponding transition-density / Z-vector response without a separate excited-pair gap denominator.

- **Spin selection**: Physical state `0` denotes the reference ground determinant, and positive integers `1, 2, ...` denote excited roots. Couplings between the reference state `0` and spin-flip states (`SF_TDA_up` or `XSF_TDA_down`) vanish identically by spin selection ($\Delta M_S \neq 0$).
- **Spin-adapted $\Delta A$ derivatives**: `nac_roks_sc.AnalyticNAC` respects `td.use_delta_a`, and `nac_roks_xsf.AnalyticNAC` includes the full nuclear derivative of the finite-spin $\Delta A$ tensor for `SA` in `{0, 1, 2, 3}` (requiring real amplitudes, an untruncated excitation space, and the traceless $\mathrm{OO}$ projection `remove=True` whenever `SA > 0`).
- **Native UKS SF-TDA NAC**: `nac_uks_sf.AnalyticNAC` implements native density-response analytic couplings for UKS/UHF `SF_TDA_up` and `XSF_TDA_down` (`SA=0`, `remove=False`) across ALDA0, MCOL, COL, pure HF, and RI-JK DF references without external `pyscf-forge` dispatch.
- **XC functional scope**: Nonlocal correlation (NLC) functionals are rejected by the analytic NAC drivers.

## Native Analytic NAC Drivers

Import the driver matching your reference (`roks` vs `uks`) and response family (`sc`, `sfu`, `xsf`, `sf`), construct `AnalyticNAC(td, pairs=...)` after `td.kernel()`, and call `.kernel()`:

```python
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.XTDDFT.nac.nac_roks_sc import AnalyticNAC

td = XTDA(mf, method=0, davidson=False, use_delta_a=True)
td.kernel(nstates=3)

# State 0 is the reference ground state; 1, 2, 3 are excited roots
couplings = AnalyticNAC(td, pairs=[(0, 1), (1, 2)]).kernel()
d01 = couplings[(0, 1)]  # shape: (mol.natm, 3), unit: bohr^-1
```

All five analytic drivers accept `kernel(use_etfs=True)` to apply electron translation factors (ETFs) for that call. This removes the antisymmetric AO overlap contribution and preserves the orbital response. Keep the default `use_etfs=False` when comparing with finite differences.

### Analytic NAC Route Table

| Module | Reference | Response Solver | Specific Requirements |
| --- | --- | --- | --- |
| `XTDDFT.XTDDFT.nac.nac_roks_sc` | Molecular CPU ROKS/ROHF | `XTDA` | Respects `td.use_delta_a`; real orbitals/amplitudes |
| `XTDDFT.XTDDFT.nac.nac_uks_sc` | Molecular CPU UKS/UHF | `XTDA` (UTDA) | Real orbitals/amplitudes |
| `XTDDFT.XTDDFT.nac.nac_roks_sfu` | Molecular CPU ROKS/ROHF | `SF_TDA_up` | `method` in `{0, 1, 2}`; state `0` couplings vanish |
| `XTDDFT.XTDDFT.nac.nac_roks_xsf` | Molecular CPU ROKS/ROHF | `XSF_TDA_down` | Requires real amplitudes, untruncated space, and `remove=True` whenever `SA > 0`; state `0` couplings vanish |
| `XTDDFT.XTDDFT.nac.nac_uks_sf` | Molecular CPU UKS/UHF | `SF_TDA_up`, `XSF_TDA_down` | Native implementation (ALDA0/MCOL/COL/HF/DF-HF/DF-UKS); `XSF_TDA_down` requires `SA=0` and `remove=False` |

All native analytic NAC drivers support conventional integrals and RI-JK density fitting (`only_dfj=False`; note that DF validation checks ROKS/UKS reference families, with explicit DF-UHF support in `nac_uks_sf`) and automatically share cached XC derivatives via `_NACXCCache` when multiple distinct off-diagonal state pairs are requested within the memory budget.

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
| Native `AnalyticNAC` (`XTDA`, `SF_TDA_up`, `XSF_TDA_down`) | Yes (`SA>0` needs `remove=True`) | Yes (`XSF_TDA_down` needs `SA=0, remove=False`) | CPU only | Molecular only |
| Finite-difference `td.nac_method(...)` | ROKS only (rejects pure ROHF via `_reference_family`) | No (ROKS driver) | CPU only | Molecular only |
