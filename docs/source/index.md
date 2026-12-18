# XTDDFT

```{image} _static/logo-xtddft.jpg
:alt: XTDDFT logo
:width: 170px
:class: xtddft-logo
```

**Spin-adapted time-dependent density functional theory for open-shell systems**, built on top of [PySCF](https://pyscf.org/) and [GPU4PySCF](https://github.com/pyscf/gpu4pyscf).

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Spin-Adapted Excitations
:link: guide/response_methods
:link-type: doc

Spin-conserving and spin-flip excited-state calculations for open-shell systems, reducing spin contamination across multiple spin manifolds.
:::

:::{grid-item-card} Properties & Analysis
:link: guide/properties_analysis
:link-type: doc

Transition densities, dipoles, oscillator strengths, natural transition orbitals (NTOs), symmetry labels, and orbital cube/Molden export.
:::

:::{grid-item-card} Gradients & Conical Intersections
:link: guide/gradients_meci
:link-type: doc

Analytic and numerical excited-state nuclear gradients for geometry optimization and minimum-energy conical intersection (MECI) searches.
:::

:::{grid-item-card} Non-Adiabatic Couplings
:link: guide/nac
:link-type: doc

Analytic and finite-difference non-adiabatic derivative couplings for studying radiationless transitions and excited-state dynamics.
:::

:::{grid-item-card} Spin-Orbit Coupling & Zeeman
:link: guide/soc_zeeman
:link-type: doc

Relativistic spin-orbit coupling state interaction across neighboring spin manifolds, plus spin-separated Zeeman operators.
:::

:::{grid-item-card} GPU & Periodic Systems
:link: guide/pbc
:link-type: doc

GPU acceleration via GPU4PySCF alongside Gamma-point periodic boundary condition support for large molecules and solid-state defects.
:::
::::

## Minimal Example

```python
from pyscf import dft, gto
from XTDDFT.utils.backend import set_backend
from XTDDFT.XTDDFT.xtda import XTDA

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

## How to Cite

If you use **XTDDFT** in published research, please cite the foundational spin-adapted open-shell TD-DFT and SOC papers listed in {doc}`development/citation`.

```{toctree}
:maxdepth: 2
:caption: User Guide
:hidden:

guide/installation
guide/response_methods
guide/properties_analysis
guide/gradients_meci
guide/nac
guide/soc_zeeman
guide/pbc
guide/performance
```

```{toctree}
:maxdepth: 2
:caption: Examples Gallery
:hidden:

examples/index
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

api_overview
autoapi/XTDDFT/index
```

```{toctree}
:maxdepth: 2
:caption: Development & Citation
:hidden:

development/contributing
development/citation
```
