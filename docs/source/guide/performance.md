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
- **Molecular GPU ALDA0** builds the GGA transverse kernel from AO values alone. It evaluates the selected GGA at zero gradient. For a single unit-weight GPU LibXC component in double precision, TD initialization and explicit spin-flip NAC derivatives use compressed density derivatives directly. This includes the joint gradient and NAC calculation. Other GGA combinations use NumInt with zero gradients. The longitudinal response retains all GGA components.
- **MCOL gradient regularization (`mcol_grad_shift`)**: Pass `mcol_grad_shift > 0` (e.g., `1e-6`) to `SF_TDA_up` or `XSF_TDA_down` on **CPU** paths to regularize vanishing GGA/MGGA density-gradient invariants when stabilizing finite-difference or analytic derivative comparisons (GPU MCOL responses and gradients reject `mcol_grad_shift > 0`).

## RI-JK, $\Delta A$, and XC Derivative Caching

| Optimization | Trigger Conditions | Controls / Budget |
| --- | --- | --- |
| GPU RI-JK for SF-up and spin-conserving TDA | Real double-precision molecular GPU4PySCF RI-JK | SF-up uses the occupied orbitals as a shared left factor. XTDA and UTDA at zero range separation batch both spins in one J/K call. Different occupied dimensions are zero-padded in the factors only. |
| Low-rank GPU RI-JK | Molecular XSF with full GPU4PySCF RI-JK and real double precision | The response J diagonal uses rank-one orbital pairs and respects `delta_a_diag_j_batch_size`. For ROKS with `SA=3` and `omega == 0`, $\Delta A$ supplies transition factors that the spin-flip exchange response also reuses. Setting `delta_a_jk_batch_size` selects the general batched response for this term. Without ΔA, the zero-range-separation response combines the factors before forming the total AO transition density. |
| Occupied-factor RI-JK $\Delta A$ exchange | Molecular CPU ROKS `XSF_TDA_down(SA=3)` with in-memory `df.DF` (`only_dfj=False`), double precision, and zero range separation (`omega == 0`) | Capped at $\min(128\,\mathrm{MiB}, \text{spare}/4)$; overridden if `delta_a_jk_batch_size` is set explicitly |
| GPU RI-JK integral derivatives | Molecular GPU density-fitting gradients and NACs | For summed full-range derivatives, pure J pairs and pairs requiring K use separate GPU4PySCF batches. Individual outputs, range-separated calls and large batches retain the pairwise path. |
| CPU RI-K derivatives in analytic NACs | Molecular CPU density fitting with multiple exchange pairs | Each PySCF call keeps one pair and its transposes together. This bounds the number of cross terms stored for the auxiliary basis response. |
| Screened full-range J/K derivative traversal | Molecular CPU conventional hybrid gradients & native analytic NACs | Automatically used when the density batch fits memory budget |
| [Joint Z and XC integration](nac.md#two-gradients-and-one-nac-on-cpu-or-gpu) | Molecular ROKS and UKS on CPU and GPU | Request `kernel_with_gradients()` for two excited states. Spin-conserving, ALDA0 and MCOL LDA/GGA calculations share two explicit grid passes. |
| MECI reference XC block cache | Separate spin-conserving and MCOL spin-flip gradients and the subsequent NAC | Up to 25% of available RAM or remaining PySCF memory, whichever is smaller. GPU MCOL also caps the cache at 1/8 of available device memory, other GPU paths at 1/4. |
| Analytic NAC XC cache (`_NACXCCache`) | Multi-pair native analytic NAC calls | Reuses reference XC blocks across state pairs |
| Davidson matvec & J/K batching | Large molecular or PBC Davidson solves | `davidson_matvec_batch_size`, `jk_batch_size`, `jk_block_split`, `delta_a_diag_method`, `delta_a_diag_df_aux_batch_size` |
| Open-shell DF half-transformation | Molecular CPU `XSF_TDA_down` with real double-precision DF integrals in packed lower-triangular form | `delta_a_diag_method="df"` or `"auto"` can build the CO and OV Coulomb diagonals in one pass when memory permits. Standard molecular ROKS with full PySCF `df.DF` and real double-precision orbitals defaults to `"auto"`. Set `"response"` to use explicit response densities. |
| Direct CPU and GPU preconditioner | Molecular restricted open-shell `XSF_TDA_down` in real double precision without density fitting | The default `"response"` path projects one full-range exchange matrix per open orbital $u$ onto both closed and virtual orbitals $p$ using $(pu\mid pu)=p^\mathsf{T}K[u u^\mathsf{T}]p$. The adaptive batch size counts open orbitals and respects `delta_a_diag_j_batch_size`. The projection uses a separate PySCF or GPU4PySCF integral cache with `direct_scf_tol` at most `1e-16`. SCF and response screening stay unchanged. |
| GPU DF preconditioner | Single-device molecular ROKS `XSF_TDA_down` with real double-precision RI-JK and GPU4PySCF AO pair addresses in the original AO order | `delta_a_diag_method="df"` or `"auto"` projects the CO and OV diagonals in one pass through `df.loop`. The default remains `"response"`. The auxiliary and MO pair batch sizes are upper bounds. |
| Streaming DF J/K | Gamma-point HDF5 integral caches | With `aux_block_size=None`, each call selects a block size based on the density batch, available RAM and, on GPU, free device memory. The default is one auxiliary row. |

The batch estimate includes two AO matrices per density pair and two auxiliary tensors per exchange pair. The tensor dimensions use the supplied ranks or the full AO count for untagged densities. XTDDFT processes one pair at a time if this estimate reaches one quarter of available GPU memory. GPU4PySCF handles three-center and metric derivatives in both paths.

On GPU, `SF_TDA_up`, `XTDA` and `XSF_TDA_down` split trial vectors before building AO densities and can split the response again before J/K evaluation. Each estimate uses one quarter of the smaller of free device memory and available CuPy pool headroom. It allows 16 AO matrices per trial vector for the full matrix-vector product and 8 per density for the response. The two spins of an XTDA trial stay together. A sliced RI-JK density keeps the matching orbital factors.

`davidson_matvec_batch_size`, `jk_batch_size` (XTDA) and `delta_a_jk_batch_size` (XSF) remain upper bounds. On a CuPy allocation failure the solver halves the failed batch, keeps completed slices and retries from the same vector. If one density fails, the outer matrix-vector product can still reduce its batch. Failure at the smallest batch propagates to the caller. The estimate covers temporary response arrays. It does not limit the Davidson subspace, resident integrals or XC kernels.

The GPU DF preconditioner uses 25% of the smaller of free device memory and available CuPy pool headroom to size each block. It reserves extra space for prefetching host-resident integrals. Set `delta_a_diag_df_aux_batch_size` to limit auxiliary rows and `delta_a_diag_j_batch_size` to limit orbital pairs. If CuPy runs out of memory during projection, XTDDFT discards the partial sum and retries with half as many rows. If no row fits, it logs a warning and projects one row at a time on the CPU, even for `delta_a_diag_df_backend="gpu"`. This budget covers projection workspace only. Stored integrals and the rest of the calculation still need their own memory.

For real double-precision ROKS XSF, the GPU RI-JK gradient passes occupied orbitals and transition factors directly to GPU4PySCF. Both the gradient and NAC reuse the CV, CO, OV and OO factors across exchange terms. Transposing a transition density swaps its two factors.

GPU MCOL gradients and analytic NACs estimate the grid block size from the AO count, spin samples and available device memory, including reusable CuPy pool space within its limit. The paired calculation reserves cache space first. Smaller blocks can be used if available memory drops. GPU4PySCF installations without the required AO screening helpers use their native grid loop.

On GPU4PySCF versions with local AO screening, XTDDFT retries molecular XC integration after a CuPy pool allocation failure or CUDA memory allocation error. It halves the grid block down to 256 points and restarts the affected pass with empty matrices, since a partial block can already have updated several outputs. Grid coordinates, quadrature weights and spin sampling stay fixed. Independent slices of the ALDA0 and MCOL GGA response kernels retry only the unfinished slice. Errors at the minimum size propagate. Large GPU4PySCF allocations may bypass the CuPy pool, so measure process memory as well as pool usage.

When MECI evaluates two excited-state gradients and an independent NAC in the same scope on CPU or GPU, ROKS and UKS reuse reference XC derivatives for spin-conserving TDA and positive-sample MCOL. The grid coordinates and reference density must match for each block. MCOL stores only the projected transverse slices to avoid retaining the full spin tensors. The cache is released on leaving the scope. Separate calls outside this scope do not share blocks.

For joint GPU ALDA0 GGA gradients and NACs, grid blocks use the same memory budget and screening helpers. The first pass allows for the four small-spin quadrature nodes. The second pass evaluates one longitudinal kernel per grid point. Both passes retain all required longitudinal GGA derivatives and the original quadrature grid.

The second joint GGA pass after the Z solve sizes its grid blocks for one longitudinal kernel per point, including MCOL. The transverse spin samples only enter the first pass.

For both individual and joint GPU MCOL GGA derivatives with positive `collinear_samples`, the first grid pass projects only the transverse components of the second and third XC derivatives. It keeps all requested spin samples and evaluates the longitudinal GGA kernel separately.

When GPU4PySCF resolves the GGA to a single GPU LibXC component, XTDDFT sums the spin samples in LibXC's compressed density and gradient-invariant representation. GPU4PySCF then converts the result to Cartesian derivatives once per grid point. Molecular MCOL TD initialization reuses this projection for the second derivative alone. For multiple components, NumInt combines the functional contributions before spin projection.

For molecular XTDA and UTDA with one visible GPU, the real double-precision GGA response contracts both spins and all Davidson vectors in each grid block. Only the XC term uses the symmetric part of the transition density. Exchange retains the original density. The existing batch memory check selects the NumInt fallback. The joint gradient and NAC passes use the same adaptive GPU grid blocks, with one longitudinal kernel per point. These paths preserve the spin-conserving correction for restricted open shells.

GPU RI-JK spin-flip gradients reuse transition factors for both density orientations in the exchange derivative. This applies to SF-up with restricted or unrestricted references and to unrestricted SF-down, in addition to the restricted XSF path.

For molecular ROKS and UKS spin-flip calculations with real double-precision GPU RI-JK, the gradients and NACs reuse occupied orbitals as factors of each reference spin density. At zero range separation the transition exchange potential and the exchange derivative share the same factors. The NAC contraction applies the inverse energy gap to one factor of the left transition only. This avoids repeated density decompositions without changing the auxiliary basis or the treatment of the XSF correction.

For molecular CPU and GPU calculations, individual and joint derivatives reuse the reference MO Fock matrices from Davidson. ROKS shares these matrices between both gradients and the NAC. UKS uses them for the NAC and keeps orbital energies for the gradients. Starting a new solve clears the cache. An XTDA operator built with a different reference or orbital context bypasses it. For restricted XSF-down with $\Delta A$, Davidson and the derivatives also share one full-range HF Fock matrix per spin. Both caches are cleared on a new solve or a failed solve. This applies to conventional integrals and RI-JK.

XTDA and UTDA gradients batch full-range four-center J/K derivatives by density pair, including the XTDA $\Delta A$ term. The RI-JK path batches transition pairs but keeps the two reference contributions separate to preserve GPU4PySCF density screening and auxiliary-basis response. Both methods reuse real double-precision transition factors in RI-K derivatives. Range-separated exchange uses its own integral operator.

For real double-precision molecular GPU RI-JK at zero range separation, XTDA and UTDA gradients supply orbital factors for both difference and transition densities in the same four-density J/K call. The NAC transition potentials share their factors with the corresponding exchange derivatives. Only the batched factors are zero-padded to a common rank. The explicit factors retain small components that a numerical SVD of the AO density may discard.

Summed direct derivatives use the same quarter-memory budget and allocation retry as response batches, with eight sorted AO matrices per density pair. A failed slice is halved before retrying. Density screening can change slightly with the batch composition.

Summed full-range RI-JK derivatives group pure J pairs separately from pairs with exchange. The largest estimated pair in each group sets the batch size. The estimate includes both AO densities and the two exchange tensors, using the actual ranks when factors are available. Per-pair outputs and range-separated terms retain their original order.

Joint Z batches keep both spins of a right-hand side together. A slice carries the matching XC and exchange factors. Each RI-JK residual check reuses the orbital factors with the original single-density XC response. Both the grouped RI-JK derivatives and the joint Z response use the same quarter-memory budget and allocation retry as Davidson. A CuPy allocation failure on a single pair or right-hand side propagates to the caller.

For direct hybrid calculations, density screening depends on the largest density in the batch. A small energy gap can amplify a change in screening in the NAC. Split Z responses use a separate integral cache with a screening tolerance of at most 1e-16. SCF, unsplit batches and individual residual checks keep the original settings.

On CPU or one visible GPU, the molecular ROKS and UKS Z solver for joint derivatives, individual gradients and standalone NACs augments the Fock diagonal with an approximate Coulomb response. It uses STO-3G only as an auxiliary basis for preconditioning. On CPU, PySCF builds three-center integrals in auxiliary shell blocks sized to the available host memory. Both backends project the integrals onto the orbital pairs. UKS keeps the coupling between the two independent spin blocks. In a joint calculation, a Woodbury solve shares one auxiliary-space Cholesky factorization across the two gradients and the NAC. The orbital basis, four-center or RI-JK response, XC kernel and individual residual checks are unchanged. The batch tolerance is divided by the square root of three to account for normalization of the three right-hand sides.

Individual gradients reuse the joint solver’s orbital projections, with the convergence tolerance and iteration limit of each gradient object. For standalone ROKS XTDA gradients, the relative tolerance is at most 1e-10 to control sensitivity to the Z residual. On GPU, both individual gradients and individual NACs pass the known orbital factors to RI-K for the Z response. For standalone NACs and CPU joint solves, the Z relative tolerance is at most 1e-11, including when the solver falls back to the diagonal. A small energy gap can amplify the residual in the derivative coupling. Tighter user tolerances take precedence. The solver falls back to the diagonal when the auxiliary basis is unavailable or too large, denominators are nonpositive or near zero, estimated device or host workspace is insufficient, or allocation or Cholesky factorization fails. The three-center tensor is temporary and the compressed orbital-pair factors are released after the solve.

With one visible GPU, the ROKS and UKS GGA joint Z solve contracts both spins and up to three right-hand sides together on each grid block. Molecular ALDA0 and MCOL GGA also batch real double-precision Davidson vectors when GPU4PySCF lacks a dedicated spin-flip response. ALDA0 contracts just the density component with AO values. The final transpose sum restores the factor of two for the stored half kernel. Both paths reuse the density product buffer for weighted AOs. GPU4PySCF still evaluates J/K with the original densities. The original response handles individual Z residual checks and batches whose estimated workspace would use at least half the available device memory.

CPU one-center SOMF uses per-atom blocks in `auto` mode and falls back to `direct` if the blocks exceed the memory budget.

## Optional molecular acceleration

### Build and select a solver

Install the checkout in editable mode with the test dependencies. Build only the library for the backend you plan to use. The portable wheel includes the kernel source and excludes machine-specific binaries.

```bash
python -m pip install -e ".[test]"
make cpu
make cuda ARCH=sm_80
```

The CPU build uses a C++20 compiler and BLAS. On macOS it selects Accelerate. Override `BLAS` to select a different provider and `OMPFLAGS` to enable OpenMP. The CUDA build uses NVCC and cuBLAS. Set `ARCH` to the target device. Rebuild with `make -B cpu` or `make -B cuda` after changing compiler options.

Select the backend before constructing the reference. Given a converged molecular high-spin ROKS reference with real orbitals and RI-JK, compute three roots, the first excited-state gradient and one non-adiabatic coupling.

```python
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.properties import PropertyDriver

td = XTDA(mf)
energies_eV, vectors = td.kernel(nstates=3)
print(td.cache_info)
gradient = td.analytic_gradient(1)
coupling = td.analytic_nac(1, 2)
print(td.derivative_info)
```

Use `XTDA(uks)` for separate alpha and beta orbitals (UTDA). Use `SF_TDA_up(mf, method=0)` and `XSF_TDA_down(mf, method=0, SA=3)` for the two ALDA0 spin-flip sectors. The reference is state 0. Excited roots start at 1. The solver returns eV and stores Hartree in `td.e`. Gradient and NAC units are Hartree/bohr and inverse bohr.

For two gradients and the coupling on the same signed eigenvectors, call `td.analytic_pair(1, 2)`. For several sectors sharing one SCF, use `PropertyDriver([td, sf, xsf], ("gradient", "nac"), pairs=(1, 2)).kernel()`. Joint GPU acceleration requires supported restricted references. It does not extend to unrestricted orbitals or periodic cells.

All three solvers and `SOCSI` select optimizations automatically by default (`accelerate=True`). Set `accelerate="python"` to skip XTDDFT's C++ and CUDA kernels while keeping eligible Python optimizations such as RI projection, derivative caches and batched transition dipoles. NumPy, CuPy and the underlying libraries still run on the selected backend. Use `accelerate=False` for the reference implementation. Geometry optimization and finite-difference NACs carry the setting to displaced geometries.

The derivative `engine` is independent. Gradients support `"manual"` (default) and `"ad"`. NACs also support `"fd"` (default). These choices leave the Davidson backend unchanged. Geometry optimization and MECI retain their manual analytic derivatives in every acceleration mode.

### Budgets and recovery

`pair_mib` controls the response projection. `derivative_mib` controls derivative workspaces. Each accepts a positive MiB limit, zero to disable the corresponding cache, or `"auto"` to plan each request using two thirds of available memory. The limits cover additional arrays. They do not cap the entire process. For the older XTDA CPU caches, set `ri_k_mib` or `ao_cache_mib` and omit `pair_mib`. Use `batch_size` or `davidson_matvec_batch_size` for the same Davidson batch setting.

A missing library selects the original response on the same device. The next request tries loading it again. Check `td.cache_info` for `native_unavailable`. Invalid shapes, missing required symbols and unrelated kernel errors propagate. Call `XTDDFT.utils.native.library(False)` for CPU or `library(True)` for CUDA to diagnose a load failure.

When an eligible single-GPU RI-JK request runs out of memory, the solver releases the failed cache and retries with blocked three-center integrals. A matvec replays the affected batch. A solver workspace failure restarts the solve once. A gradient or NAC restarts the request. Check `cache_info` or `derivative_info` for `gpu_oom`. Subsequent requests plan again. Allocation failure at the minimum workspace still raises an error.

The specialized first-order GPU adjoint requires GPU4PySCF 1.9.4, real full-rank RI-JK factors and a supported fixed-grid hybrid GGA reference. Other cases retain the applicable general path. The Python and native operators use FP64. The original Davidson convergence settings remain in effect.

### Source map and regression tests

The operator selection is in `XTDDFT/xtda.py`, `sf_tda_up.py` and `xsf_tda_down.py`. The shared modules in `utils/` handle RI projection and retries (`ri_response.py`), grid work (`response_grid.py`), CPU contractions (`cpu_response.py`) and the FP64 library (`native.py`, `response_kernels.cpp`).

Follow gradients and NACs from `XTDDFT/grad/df_response.py` to `df_integrals.py`. The GPU adjoint and shared property calculations live in `XTDDFT/ad_property/gpu/`. The original SOCSI, SSC and ZFS classes select the corresponding magnetic contractions.

Wavefunction overlaps use `utils/overlap/wavefunction.py` to group amplitudes, `utils/overlap/basis.py` for spin coefficients and `utils/overlap/determinant.py` for the contraction. The [NAC guide](nac.md#wavefunction-overlaps) explains the phase convention and fallback to direct minors.

Run `make check` for synthetic data and `make test` to build and require a working CPU library. Neither command performs SCF calculations. The synthetic comparison sets the same residual tolerance on both sides for the duration of the test. It checks the response, excitation energies, residuals and subspace overlap for near-degenerate roots.

Python-only molecular cases run without a compiled XTDDFT library. Build the matching library for native cases. The CPU cases use diethylcarbene. The GPU cases require one visible CUDA device and include DNC memory recovery. The DNC test allows an extra 1 GiB before projection and 3 GiB after derivative planning.

```bash
python -m pytest -q system_tests/test_acceleration_molecular.py -m "not gpu"
python -m pytest -q system_tests/test_acceleration_molecular.py -m gpu
```
