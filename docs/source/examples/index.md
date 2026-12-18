# Examples Gallery

Interactive Jupyter notebook tutorials covering XTDDFT's core workflows. Notebooks **01–06** are executed on CPU with real saved outputs and plots; notebook **07** documents GPU4PySCF and Gamma-point periodic (PBC) workflows.

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} Example 01: Open-Shell XTDA Excitations
:link: 01_xtda_open_shell
:link-type: doc

Triplet formaldehyde ($\mathrm{CH_2O}$) ROKS `XTDA` calculation, $\Delta\langle S^2\rangle$ spin-adaptation check (`use_delta_a=True` vs `False`), and stick absorption spectrum.
:::

:::{grid-item-card} Example 02: Spin-Flip-Down XSF-TDA & `SA` Levels
:link: 02_xsf_tda_down_sa
:link-type: doc

Compare ALDA0 / MCOL / COL options and spin-adaptation levels `SA=0, 1, 2, 3` on triplet $\mathrm{CH_2O}$ with real CPU excitation spectra.
:::

:::{grid-item-card} Example 03: Transition Dipoles, NTOs & Symmetry
:link: 03_nto_tdm_analysis
:link-type: doc

Compute transition densities, oscillator strengths, NTO singular values, `block_nto` channels, cube / `.npz` export, and symmetry analysis.
:::

:::{grid-item-card} Example 04: Analytic Gradients & MECI Search
:link: 04_gradients_and_meci
:link-type: doc

Cross-check analytic excited-state gradients against finite differences and run a live single-ended `MECI` conical-intersection optimization on $\mathrm{CH_2}$.
:::

:::{grid-item-card} Example 05: Native Analytic & Finite-Difference NACs
:link: 05_analytic_nac
:link-type: doc

Compute ROKS `XTDA` and UKS `SF_TDA` native analytic non-adiabatic couplings in $\mathrm{bohr}^{-1}$ and cross-check against central finite differences.
:::

:::{grid-item-card} Example 06: Spin-Orbit Coupling (SOC-SI) & Zeeman
:link: 06_soc_si_and_zeeman
:link-type: doc

Compute sf-X2C SOMF spin-orbit splitting for the quartet nitrogen atom ($S=3/2$) across $|S-\rangle, |S_0\rangle, |S+\rangle$ and construct X2C Zeeman operators for carbon.
:::

:::{grid-item-card} Example 07: GPU4PySCF & Gamma-Point PBC Workflows
:link: 07_gpu_and_pbc_workflows
:link-type: doc

*Static workflow guide*: GPU4PySCF molecular response & analytic gradients, Gamma-point PBC checkpoint loading with Becke grid reuse, and streaming HDF5 DF-JK.
:::
::::

```{toctree}
:maxdepth: 1
:hidden:

01_xtda_open_shell
02_xsf_tda_down_sa
03_nto_tdm_analysis
04_gradients_and_meci
05_analytic_nac
06_soc_si_and_zeeman
07_gpu_and_pbc_workflows
```
