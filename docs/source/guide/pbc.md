# Periodic Systems (Gamma-Point PBC)

XTDDFT supports **$\Gamma$-point periodic boundary condition (PBC)** excited-state calculations for `XTDA`, `SF_TDA_up`, and `XSF_TDA_down` on both CPU (PySCF PBC) and GPU (GPU4PySCF PBC) references.

:::{warning}
**Scope & Limitations of Periodic Support**

- Only **$\Gamma$-point** single-k-point PBC references (`RKS`/`ROKS`/`UKS` on a `pyscf.pbc.gto.Cell`) are supported. Multi-k-point (`KRKS`/`KROKS`/`KUKS`) methods raise `NotImplementedError`, and non-hybrid `MultiGridFFTDF` paths are rejected in response evaluation.
- **Analytic excited-state gradients**, **NACs**, **MECI**, **SOC-SI**, and **length-gauge transition dipole moments** currently support **molecular systems only**.
- NTO cube export (`write_nto_cubes`) and crystal symmetry detection (`detect_pbc_spglib_symmetry` via `spglib`, using CPU NumPy arrays) are available for periodic cells.
:::

## Recommended Gamma-Point Checkpoint Workflow

For solid-state defects and supercells, save a PySCF PBC checkpoint (`.chk`) and optionally the Becke grids (`.npz`). The following example uses a Gamma-point ROKS checkpoint.

Match the cell, functional and density-fitting settings to the checkpoint. The response solver requires a finite `e_tot` and a converged reference. If the checkpoint lacks a convergence flag, the example resumes SCF from the saved density. A checkpoint alone does not establish convergence.

```python
import cupy as cp
from pyscf.pbc import dft as pbcdft
from pyscf.pbc.scf import chkfile as pbc_chkfile
from XTDDFT.utils.backend import set_backend
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

set_backend("gpu")
cell, scf_rec = pbc_chkfile.load_scf("defect_roks.chk")
cell.build()

mf = pbcdft.ROKS(cell, xc="pbe0").density_fit().to_gpu()
mf.mo_energy = cp.asarray(scf_rec["mo_energy"])
mf.mo_coeff = cp.asarray(scf_rec["mo_coeff"])
mf.mo_occ = cp.asarray(scf_rec["mo_occ"])
mf.e_tot = float(scf_rec["e_tot"])
mf.converged = bool(scf_rec.get("converged", False))

# Ensure Gamma-point real GDF path before CDERI build
if getattr(mf, "with_df", None) is not None and hasattr(mf.with_df, "is_gamma_point"):
    mf.with_df.is_gamma_point = True

if not mf.converged:
    mf.kernel(dm0=mf.make_rdm1())

xsf = XSF_TDA_down(mf, method=1, SA=3, davidson=True, davidson_backend="gpu")
energies_ev, vectors = xsf.kernel(nstates=6, save=True, save_file="pbc_xsf.npz")
```

For a **CPU** PBC run, use `set_backend("cpu")`, omit `.to_gpu()` and `cp.asarray(...)`, and pass `davidson_backend="cpu"`.

## Out-of-Core CDERI Caching & Streaming DF-JK

Large periodic cells with Gaussian density fitting (GDF) can exceed RAM or GPU VRAM if three-center integrals are held entirely in memory. XTDDFT provides three utilities in `XTDDFT.utils`:

1. **`DFCderiCacheConfig` (`XTDDFT.utils.df_cderi_cache`)**: Configure persistent HDF5 CDERI caches and pass `df_cache=...` to `XTDA`, `SF_TDA_up`, or `XSF_TDA_down` (automatic periodic cache preparation in `XTDDFT_base` activates for GPU4PySCF DF objects and is skipped for ordinary CPU PySCF PBC DF objects).
2. **`build_pbc_gamma_cderi_cache_outcore` (`XTDDFT.utils.pbc_cderi_outcore`)**: Builds Gamma-point GDF CDERI HDF5 caches out-of-core block by block using `gpu4pyscf.pbc.df.rsdf_builder` (requires GPU4PySCF).
3. **`install_streaming_df_jk` (`XTDDFT.utils.streaming_pbc_df_jk`)**: Patches `mf.with_df.get_jk` (before calling `td.kernel(...)`) to stream HDF5 CDERI blocks on GPU or CPU (`aux_block_size`, `omegas=(0.0, -0.11)` for range-separated hybrids like HSE06). Reading and contracting an *already-built* HDF5 cache via `streaming_jk_from_h5(..., use_gpu=False)` works on CPU without GPU4PySCF, whereas building new out-of-core caches (`build_cache=True`) requires GPU4PySCF:

```python
from XTDDFT.utils.streaming_pbc_df_jk import install_streaming_df_jk

install_streaming_df_jk(
    mf,
    cache_dir="./cderi_cache",
    tag="uks_hse06_ccpvdz",
    omegas=(0.0, -0.11),
    aux_block_size=None,
    build_cache=True,
    use_gpu=True,
)
```

Use `aux_block_size=None` to size each call from the density batch, available host memory and, on GPU, free device memory. The estimate reserves half the available bytes for scratch space and copies. Unknown capacity selects one row. If a single row exceeds a known budget, reduce the density batch. The default remains one row. Positive integers select a fixed block size. HSE06 short-range exchange uses the `-0.11` file when installed. Missing ranges use the native backend. Ewald overlap and Madelung values are reused only after the current file passes validation.

Cache reuse checks the cell geometry, lattice, basis sets, fitting parameters and signed `omega`. Matching filenames or matrix dimensions alone are insufficient. Pass the following configuration as `df_cache=cache` when constructing a GPU response solver.

```python
cache = dict(mode="auto", cache_dir="./cderi_cache", tag="defect_roks")
```

Use `load` to require an existing compatible cache, `auto` to rebuild missing or incompatible caches, `build` to force a fresh build, or `off` to disable automatic caching. Older files without an identity record need a rebuild.

Custom Gamma-point writers must cover every AO-pair column exactly once. Blocks may arrive out of order but must share one dtype. Overlaps, gaps and mixed dtypes abort the write. Both Gamma-point and molecular CDERI builders validate the new file before replacing the previous cache.

## Real-Space Separable J/K

For iterative `XTDA`, `SF_TDA_up` and `XSF_TDA_down` on a three-dimensional Gamma-point cell, RI-RS (ISDF) fits AO products on the periodic FFT grid. It builds no three-center CDERI and writes no HDF5 cache. Install it after SCF or checkpoint loading, on the device used for response.

```python
from XTDDFT.utils.pbc_rirs_jk import install_pbc_rirs_jk

response_mf = mf.copy()
install_pbc_rirs_jk(response_mf, ratio=24)
xsf = XSF_TDA_down(response_mf, method=0, SA=3, davidson=True, davidson_backend="gpu")
energies_ev, vectors = xsf.kernel(nstates=6)
```

`ratio` (default 24) caps the number of interpolation points per AO. Converge `cell.mesh` first, then increase `ratio` and compare the roots of interest. A small ratio can split degeneracies or introduce spurious roots. The backend builds each Coulomb range on first use, including full-range exchange and HSE06 short-range exchange. It supports `exxdiv="ewald"` and `None`.

With $P$ points, the fit retains $P \times N_\mathrm{AO}$ orbital values and a $P \times P$ interaction matrix per range. Construction also needs a temporary $N_\mathrm{grid} \times P$ interpolation table. Start from a fresh checkpoint reference to avoid retaining SCF integrals. Leave `df_cache` off and reinstall after changing the cell.

## Periodic Support Matrix

| PBC Capability | CPU (PySCF PBC) | GPU (GPU4PySCF PBC) | Notes |
| --- | :---: | :---: | --- |
| `XTDA` / `SF_TDA_up` / `XSF_TDA_down` ($\Gamma$-point) | Yes | Yes | `with_df.is_gamma_point = True` |
| Multi-$k$ (`KROKS` / `KUKS`) | No | No | Raises `NotImplementedError` |
| Out-of-core CDERI cache build (`pbc_cderi_outcore`) | No (requires GPU4PySCF) | Yes | Uses `gpu4pyscf.pbc.df.rsdf_builder` |
| Streaming JK from existing HDF5 cache | Yes (`use_gpu=False`) | Yes (`use_gpu=True`) | Patches `mf.with_df.get_jk` |
| RI-RS J/K | Yes | Yes | 3D Gamma-point Davidson response |
| Symmetry analysis (`spglib`) & NTO cubes | Yes | Partial (cast `td.e`/`td.v` to CPU for symmetry) | `pbc_chk_to_molden.py` also provided |
| Analytic gradients / NAC / MECI / SOC-SI | No | No | Molecular systems only |
