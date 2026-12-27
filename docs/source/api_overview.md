# API Overview

XTDDFT exposes its public Python API under the top-level installed package `XTDDFT`, organized into two main subpackages:

- **`XTDDFT.XTDDFT`**: Response solvers (`XTDA`, `SF_TDA_up`, `XSF_TDA_down`), nuclear gradients (`grad`), non-adiabatic couplings (`nac`), geometry and MECI optimization (`optimize`), and spin-orbit coupling / Zeeman modules (`soc`).
- **`XTDDFT.utils`**: Hardware backend management (`backend`), exchange-correlation kernels (`hxc_part`), excited-state symmetry (`symmetry`), NTO cube export (`visualize`), Davidson eigensolver (`Davidson`), physical constants (`unit`), and density-fitting / periodic CDERI helpers (`df_cderi_cache`, `pbc_cderi_outcore`, `streaming_pbc_df_jk`).

:::{note}
In the auto-generated {doc}`API Reference <autoapi/XTDDFT/index>`, all public symbols are indexed under their exact installed import paths (`XTDDFT.XTDDFT.*` and `XTDDFT.utils.*`):

```python
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.optimize import GeometryOptimizer, MECI
from XTDDFT.XTDDFT.properties import PropertyDriver
from XTDDFT.XTDDFT.soc import SOCSI, get_soDKH1_somf, get_zeeman
from XTDDFT.utils.backend import set_backend, backend_info
from XTDDFT.utils.symmetry import analyze_excited_state_symmetry
from XTDDFT.utils.visualize import write_nto_cubes
```

Modules under `experiment/` are excluded from the public API reference because their interfaces are experimental and subject to change.
:::

## Quick Module Map

| Task | Module (Installed Import Path) | Key Entry Points |
| --- | --- | --- |
| Spin-conserving response | `XTDDFT.XTDDFT.xtda` | `XTDA` |
| Spin-flip-up response | `XTDDFT.XTDDFT.sf_tda_up` | `SF_TDA_up` |
| Spin-flip-down response | `XTDDFT.XTDDFT.xsf_tda_down` | `XSF_TDA_down` |
| Joint molecular properties | `XTDDFT.XTDDFT.properties` | `td.property_method`, `soc.property_method`, `PropertyDriver` |
| Single molecular properties | Converged TDA or SOCSI solver | `td.hessian_method`, `td.nac_grad_method`, `td.transition_dipole_method`, `td.transition_dipole_grad_method`, `soc.soc_method`, `soc.soc_grad_method` |
| Analytic gradients | `XTDDFT.XTDDFT.grad` | `nuc_grad_method`, `td.nuc_grad_method(state=...)` |
| Molecular derivatives | `XTDDFT.XTDDFT.ad_property.molecular` | `td.analytic_gradient`, `td.analytic_nac`, `td.analytic_pair`, `td.analytic_derivatives`, `soc.analytic_derivatives` |
| Static tensor differentiation and two-root GPU response | `XTDDFT.XTDDFT.ad_property` | `jvp`, `vjp`, `gpu_derivatives` |
| Finite-difference gradients | `XTDDFT.XTDDFT.grad.finite_difference` | `excited_energy`, `fd_gradient`, `fd_gradient_forth` |
| Analytic NACs | `XTDDFT.XTDDFT.nac.nac_*` | `td.nac_method(engine="manual")`, `td.nac_method(engine="ad")`, `AnalyticNAC` |
| Finite-difference NACs | `XTDDFT.XTDDFT.nac` | `NAC`, `td.nac_method(engine="fd")`, `finite_difference_nac` |
| Excited-state geometry optimization | `XTDDFT.XTDDFT.optimize.opt_geometry` | `GeometryOptimizer`, `GeometryStep` |
| MECI optimization | `XTDDFT.XTDDFT.optimize.MECI` | `MECI`, `MECIState` |
| Spin-orbit & Zeeman | `XTDDFT.XTDDFT.soc` | `SOCSI`, `SI_driver`, `get_soDKH1_somf`, `get_zeeman` |
| Backend control | `XTDDFT.utils.backend` | `set_backend`, `backend_info`, `to_cpu`, `to_gpu` |
| Symmetry & visualization | `XTDDFT.utils.symmetry`, `XTDDFT.utils.visualize` | `analyze_excited_state_symmetry`, `write_nto_cubes` |
| PBC DF / streaming JK | `XTDDFT.utils.df_cderi_cache`, `XTDDFT.utils.streaming_pbc_df_jk` | `DFCderiCacheConfig`, `install_streaming_df_jk` |

Browse the full auto-generated module and symbol index in {doc}`autoapi/XTDDFT/index`.
