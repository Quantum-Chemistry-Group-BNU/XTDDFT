# Performance & Architecture

This page summarizes XTDDFT's internal backend dispatch, CPU/GPU parallelism, integral batching, and memory-budget controls so you can tune large calculations reliably.

## Backend Architecture (`XTDDFT.utils.backend`)

`Backend` wraps only the minimal NumPy/CuPy array abstraction (`xp`, `asarray`, `asnumpy`, `contract`, `to_cpu`, `to_gpu`, `cast`):

- Call `set_backend("cpu")` or `set_backend("gpu")` **before** instantiating SCF or response solvers.
- The default mode `"auto"` selects GPU whenever CuPy and a working CUDA runtime are detected, and CPU otherwise.
- The solver groups orbitals by descending occupation, preserving the original order within each group. ROKS/ROHF uses a single C, O, V ordering. UKS/UHF sorts the two spin channels independently. If a permutation is needed, the solver copies the reference and reorders coefficients, energies, occupations and attached labels (`orbsym`, `mo_ea`, `mo_eb`) together.

## Multicollinear (MCOL) Grid Parallelism

For molecular CPU calculations, large XC grid blocks in:

- `XSF_TDA_down` (Davidson and dense modes),
- native analytic MCOL spin-flip gradients, and
- native analytic MCOL spin-flip NACs

can be evaluated in parallel across multiple worker threads (each using one PySCF OpenMP thread; automatic selection caps at 8 workers, while an explicit `XTDDFT_MCOL_WORKERS` value may exceed 8):

```bash
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1   # macOS
export XTDDFT_MCOL_WORKERS=8      # set to 1 to disable worker pool
```

If BLAS thread limits are already set to `1` before Python starts, XTDDFT automatically picks up to 8 workers within PySCF's thread budget.

## ALDA0 & MCOL Kernel Optimizations

- **ALDA0 small-spin limit**: When $|\rho_\alpha - \rho_\beta| \le \max(10^{-2}|\rho_\alpha + \rho_\beta|, 10^{-15})$, `alda0_kernel_values` switches smoothly to 4-point Gauss-Legendre quadrature of the exact integral identity, preventing cancellation and division-by-zero noise in both excitation energies and analytic derivatives.
- **Dense ALDA0** supports LDA, GGA and MGGA spin-flip response. The GGA and MGGA paths keep the requested functional and use the density component for the transverse contraction. Dense and iterative paths pass the same range-separation parameter for screened hybrids such as HSE06.
- **Iterative ALDA0** uses only AO values to build GGA and MGGA spin-flip kernels and responses in real double-precision molecular calculations on CPU. It preserves the chosen functional. Analytic gradients and NACs still evaluate the required AO derivatives.
- **MCOL gradient regularization (`mcol_grad_shift`)**: Pass `mcol_grad_shift > 0` (e.g., `1e-6`) to `SF_TDA_up` or `XSF_TDA_down` on **CPU** paths to regularize vanishing GGA/MGGA density-gradient invariants when stabilizing finite-difference or analytic derivative comparisons (GPU MCOL responses and gradients reject `mcol_grad_shift > 0`).

## RI-JK, $\Delta A$, and XC Derivative Caching

| Optimization | Trigger Conditions | Controls / Budget |
| --- | --- | --- |
| Occupied-factor RI-JK $\Delta A$ exchange | Molecular CPU ROKS `XSF_TDA_down(SA=3)` with in-memory `df.DF` (`only_dfj=False`), double precision, and zero range separation (`omega == 0`) | Capped at $\min(128\,\mathrm{MiB}, \text{spare}/4)$; overridden if `delta_a_jk_batch_size` is set explicitly |
| Screened full-range J/K derivative traversal | Molecular CPU conventional hybrid gradients & native analytic NACs | Automatically used when the density batch fits memory budget |
| [Joint Z and XC integration](nac.md#two-gradients-and-one-nac-on-cpu-or-gpu) | Molecular ROKS and UKS on CPU and GPU | Request `kernel_with_gradients()` for two excited states. Spin-conserving, ALDA0 and MCOL LDA/GGA calculations share two explicit grid passes. |
| MECI reference XC block cache | Separate spin-conserving and MCOL spin-flip gradients | Up to 25% of available RAM or remaining PySCF memory, whichever is smaller. GPU MCOL also caps the cache at 1/8 of available device memory, other GPU paths at 1/4. |
| Analytic NAC XC cache (`_NACXCCache`) | Multi-pair native analytic NAC calls | Reuses reference XC blocks across state pairs |
| Davidson matvec & J/K batching | Large molecular or PBC Davidson solves | `davidson_matvec_batch_size`, `jk_batch_size`, `jk_block_split`, `delta_a_diag_method`, `delta_a_diag_df_aux_batch_size` |
| Open-shell DF half-transformation | Molecular CPU `XSF_TDA_down` with real double-precision DF integrals in packed lower-triangular form | `delta_a_diag_method="df"` or `"auto"` can build the CO and OV Coulomb diagonals in one pass when memory permits. The default remains `"response"`. |
| Streaming DF J/K | Gamma-point HDF5 integral caches | With `aux_block_size=None`, each call selects a block size based on the density batch, available RAM and, on GPU, free device memory. The default is one auxiliary row. |

GPU MCOL gradients and analytic NACs estimate the grid block size from the AO count, spin samples and available device memory, including reusable CuPy pool space within its limit. The paired calculation reserves cache space first. Smaller blocks can be used if available memory drops. GPU4PySCF installations without the required AO screening helpers use their native grid loop.

CPU one-center SOMF uses per-atom blocks in `auto` mode and falls back to `direct` if the blocks exceed the memory budget.
