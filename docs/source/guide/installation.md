# Installation & Backends

XTDDFT declares `requires-python >= 3.9` in `pyproject.toml`, while **Python 3.10 or newer is required** if you use `XTDDFT.XTDDFT.nac.MECI` (which uses PEP 604 `X | None` type annotations at import time). XTDDFT builds directly on PySCF (CPU) and optionally CuPy + GPU4PySCF (NVIDIA CUDA GPUs).

## CPU Installation

Clone the repository and install in editable mode:

```bash
git clone https://github.com/Quantum-Chemistry-Group-BNU/XTDDFT.git
cd XTDDFT
pip install -e .
```

Optional dependency groups in `pyproject.toml`:

```bash
pip install -e ".[test]"   # pytest test runner
pip install -e ".[docs]"   # Sphinx + Furo + MyST-NB bilingual documentation stack
```

Core Python dependencies installed automatically include `numpy`, `scipy`, `pandas`, `pyscf`, `pyscf-forge`, `mcfun`, `h5py`, `joblib`, `opt_einsum`, `psutil`, `spglib`, and `sympy`.

## GPU Installation (CuPy & GPU4PySCF)

Select the extra matching your installed CUDA runtime:

```bash
pip install -e ".[gpu-cuda11x]"
# or
pip install -e ".[gpu-cuda12x]"
```

:::{warning}
The `gpu-cuda11x` / `gpu-cuda12x` extras select versioned CuPy wheels together with generic `gpu4pyscf`; they do **not** automatically pin CUDA-specific GPU4PySCF or cuTENSOR wheels. Follow the [GPU4PySCF installation guide](https://github.com/pyscf/gpu4pyscf#installation) to ensure **CuPy**, **GPU4PySCF**, **cuTENSOR**, and the **GPU4PySCF LibXC extension** match your installed CUDA runtime.
:::

:::{tip}
**Running scripts from the repository root**: Because the repository root contains a subfolder also named `XTDDFT/`, invoking `python` directly from the checkout root can shadow the installed top-level package `XTDDFT`. Run user scripts from outside the checkout root (or see how `conftest.py` loads the top-level package for local pytest runs).
:::

## Platform & Optional Dependency Notes

- **Excited-state geometry optimization (`geometric`)**: The optional `examples/molecule/opt_geometry.py` script uses PySCF's `geometric_solver`, which requires installing `geometric` separately (`pip install geometric`).

- **Molecular point-group symmetry (`libmsym`)**: `libmsym` is declared only for Linux and Windows (`platform_system == 'Linux' or platform_system == 'Windows'`). On macOS, core excited-state, gradient, NAC, MECI, NTO, and SOC calculations run normally, while molecular `detect_geometry_symmetry` / `analyze_excited_state_symmetry` require `libmsym`. Periodic crystal symmetry uses `spglib` on all platforms.
- **Krylov eigensolver (`pyscf-forge`)**: Passing `davidson_method="krylov"` uses `pyscf-forge`'s `pyscf.tdscf._krylov_tools.krylov_solver` (both legacy `restart_iter` and newer `restart_subspace` APIs are supported automatically).
- **Analytic UKS SF-TDA NACs**: Native analytic derivative couplings for UKS/UHF `SF_TDA_up` and `XSF_TDA_down` (`SA=0`, `remove=False`) are implemented natively in `XTDDFT.XTDDFT.nac.nac_uks_sf` and do **not** require custom `pyscf-forge` patches.

## Backend Selection

Always select the numerical backend **before** constructing reference or response objects:

```python
from XTDDFT.utils.backend import backend_info, set_backend

set_backend("cpu")    # Force NumPy / PySCF
# set_backend("gpu")  # Force CuPy / GPU4PySCF (requires CUDA)
# set_backend("auto") # Default: GPU if CuPy + CUDA are available, else CPU

print(backend_info())
```

Response constructors additionally accept:

- `davidson_backend="cpu"`, `"gpu"`, or `"auto"` (note: `"auto"` resolves to `"cpu"` independently of global `set_backend`; `"gpu"` requires a GPU4PySCF reference object and a working CUDA runtime).
- `davidson_method="davidson"` (default) or `"krylov"`.
- `davidson_verbose=True` (default) or `False` to silence iterative eigensolver logs across `XTDA`, `SF_TDA_up`, `XSF_TDA_down`, `SOCSI`, and displaced NAC/gradient helpers.

## Threading & Grid Worker Environment Variables

For reproducible CPU performance and optimal multicollinear (MCOL) grid parallelism, set BLAS thread limits **before launching Python**:

```bash
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1   # macOS Accelerate
export XTDDFT_MCOL_WORKERS=8      # 1 restores single-worker mode
```

When BLAS thread limits are already fixed to `1`, XTDDFT automatically selects up to 8 MCOL grid workers within PySCF's thread budget; setting `XTDDFT_MCOL_WORKERS=1` explicitly disables multi-worker grid evaluation.

## Backend Capability Matrix

| Capability | CPU (PySCF) | GPU (GPU4PySCF) | Molecular | Gamma-Point PBC |
| --- | :---: | :---: | :---: | :---: |
| `XTDA` / `SF_TDA_up` / `XSF_TDA_down` | Yes | Yes | Yes | Yes |
| Transition densities, dipoles, NTOs | Yes | Yes (cast to CPU) | Yes | Partial (NTO cubes yes; length-gauge dipoles molecular only) |
| Analytic excited-state gradients | Yes (ROKS `XSF_TDA_down`: `SA=0` or `3`) | Yes (no MGGA; no `mcol_grad_shift>0`) | Yes | No |
| Finite-difference gradients | Yes | Partial (`excited_energy`) | Yes | No |
| [Analytic and finite-difference NACs](nac.md) | Yes | Yes (finite differences require ROKS) | Yes | No |
| Single-ended `MECI` optimizer | Yes | Yes | Yes | No |
| `SOCSI` & X2C Zeeman (`soc`) | Yes | Yes (`backend="gpu"`) | Yes | No |
