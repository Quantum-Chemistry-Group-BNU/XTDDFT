# Response Methods

XTDDFT provides three open-shell Tamm-Dancoff Approximation (TDA) response solvers starting from a converged PySCF (or GPU4PySCF) **ROKS/ROHF** or **UKS/UHF** reference with spin projection $M_S = (N_\alpha - N_\beta)/2$ (total spin $S_i = M_S$ for a spin-pure restricted high-spin reference):

- **`XTDA`**: Spin-conserving excitations ($\Delta M_S = 0$; target spin manifold $S_f = S_i$ on restricted references).
- **`SF_TDA_up`**: Spin-flip-up excitations ($\Delta M_S = +1$, $\beta \to \alpha$; target manifold $S_f = S_i + 1$).
- **`XSF_TDA_down`**: Spin-flip-down excitations ($\Delta M_S = -1$, $\alpha \to \beta$; spin-adapted $S_f = S_i - 1$ on restricted references with $S_i \ge 1$, or conventional unrestricted SF-TDA with `SA=0` on UKS/UHF).

## Reference and root checks

Check that SCF converged and `mf.e_tot` is finite. ROKS/ROHF occupations must be 2, 1 or 0. UKS/UHF occupations must be 1 or 0 in each spin channel. Fractional occupations and inconsistent electron counts raise `ValueError`. When orbitals are reordered, use `td.mf` to interpret the orbital indices in the results.

Pass a positive integer to `kernel(nstates=...)`. The solver caps the request at the available dimension after projection or freezing. Use `td.nstates` for the actual root count. The return value `energies_ev` is in eV, `td.e` is in Hartree, and column `i` of `td.v` corresponds to `td.e[i]`.

For Davidson and Krylov, inspect `td.converged` for each root. Dense diagonalization sets it to `None`. If the lowest roots are important, compare with a larger trial space or a dense solution on a small system. A small residual alone cannot establish that every lower root was found.

## Theory Overview

Standard unrestricted TD-DFT / TDA on open-shell references often suffers from spin contamination because single-excitation determinants are generally not eigenstates of $\hat{S}^2$. In spin-adapted open-shell TD-DFT (X-TDDFT / X-TDA; [Li & Liu, 2010](../development/citation.md)) and its spin-flip-down extension (XSF-TDA; [Zhao & Li, 2026](../development/citation.md)), excitations from a restricted open-shell reference are formulated in a spin-adapted basis across core ($C$), open-shell ($O$), and virtual ($V$) orbitals, with the missing spin-coupling contributions folded into an effective **spin-adaptation correction** $\Delta A$:

$$
\mathbf{A}^{\mathrm{X}} = \mathbf{A}^{\mathrm{TDA}} + \Delta\mathbf{A}.
$$

- **Spin-conserving (`XTDA`)**: Adds the $\Delta A$ correction on restricted open-shell references to suppress spin contamination ([Li & Liu, 2010](../development/citation.md)); unrestricted references run conventional spin-conserving TDA (`UTDA`).
- **Spin-flip-down (`XSF_TDA_down`)**: Starting from a high-spin restricted reference ($S_i \ge 1$), $\alpha \to \beta$ excitations span $\mathrm{CV}$, $\mathrm{CO}$, $\mathrm{OV}$, and $\mathrm{OO}$ blocks. `SA` selects the spin-adaptation level ([Zhao & Li, 2026](../development/citation.md)), while `remove=True` projects out the redundant $S_-|\Phi_0\rangle$ component to isolate physical $S_f = S_i - 1$ states. Unrestricted, doublet, and closed-shell references use conventional SF-TDA (`SA=0`).
- **Spin-flip XC kernel options (`method`)**:
  - **`method=0` (ALDA0)**: Local transverse kernel $f_{\mathrm{xc}}^{\alpha\beta} = (v_{\mathrm{xc}}^\alpha - v_{\mathrm{xc}}^\beta) / (\rho_\alpha - \rho_\beta)$ with smooth quadrature regularization in the small-spin limit.
  - **`method=1` (MCOL — Multicollinear)**: Non-collinear spin-flip kernel evaluated by Gauss-Legendre angular projection (`collinear_samples`), capturing GGA and MGGA gradient contributions rotationally invariantly.
  - **`method=2` (COL — Collinear)**: Collinear approximation omitting the transverse semilocal XC kernel, retaining orbital, exact-exchange, and applicable $\Delta A$ contributions.

## `XTDA`: Spin-Conserving Response ($S_f = S_i$)

```python
from XTDDFT.XTDDFT.xtda import XTDA

td = XTDA(
    mf,
    davidson=True,
    davidson_backend="cpu",
    davidson_method="davidson",   # or "krylov"
    use_delta_a=True,
    davidson_verbose=False,
)
energies_ev, vectors = td.kernel(nstates=5, save=True, save_file="xtda.npz")
td.analyse(threshold=0.1, compute_s2=True)
```

Key options:

- `use_delta_a=True` (default) enables the $\Delta A$ spin-adaptation correction on ROKS/ROHF references; set `use_delta_a=False` to compare against unadapted spin-conserving TDA.
- Stored eigenvectors use the spin-tensor basis (`CV(0)|CO(0)|OV(0)|CV(1)`) for ROKS/ROHF and the spin-orbital basis (`CVa|OVa|COb|CVb`) for UKS/UHF (`UTDA`).
- Optional batching parameters (`jk_batch_size`, `jk_block_split`, `dense_batch_size`, `davidson_matvec_batch_size`) help control memory usage for large systems.

## `SF_TDA_up`: Spin-Flip-Up Response ($S_f = S_i + 1$)

```python
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up

td = SF_TDA_up(
    mf,
    method=1,                # 0: ALDA0, 1: MCOL, 2: COL (no transverse XC)
    collinear_samples=20,    # Gauss-Legendre quadrature points for MCOL
    mcol_grad_shift=0.0,     # optional CPU GGA/MGGA gradient regularization
    davidson=True,
    davidson_backend="cpu",
)
energies_ev, vectors = td.kernel(nstates=3)
td.analyse()
```

Because spin-flip-up excitations promote a $\beta$-occupied orbital to an $\alpha$-virtual orbital ($C \to V$), they form a single $\mathrm{CV}$ excitation block and yield spin-pure $S_f = S_i + 1$ states on a spin-pure restricted open-shell (ROKS/ROHF) reference.

## `XSF_TDA_down`: Spin-Flip-Down Response ($S_f = S_i - 1$)

```python
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

td = XSF_TDA_down(
    mf,
    method=1,                # 0: ALDA0, 1: MCOL, 2: COL
    SA=3,                    # default: 3 for ROKS, 0 for UKS
    collinear_samples=60,
    fock_grad_shift=0.0,     # B88 excitation Fock, ALDA0 or MCOL
    mcol_grad_shift=0.0,     # MCOL transverse kernel
    davidson=True,
    davidson_backend="cpu",
)
energies_ev, vectors = td.kernel(
    nstates=5,
    remove=None,             # True for ROKS with SA>0; False otherwise
    foo=1.0,
    fglobal=None,            # auto-inferred when None
)
td.analyse()
```

### Independent Fock and MCOL gradient shifts

Both shifts default to zero and use units of bohr$^{-4}$. Set either one independently or use both with MCOL.

- `fock_grad_shift` regularizes the B88 exchange contribution to the excitation Fock matrix for ALDA0 (`method=0`) and MCOL (`method=1`). It requires real molecular CPU ROKS and a Libxc GGA with an explicit B88 exchange component, such as BLYP.
- `mcol_grad_shift` regularizes the projected GGA or MGGA kernel for MCOL only. It has no effect on ALDA0.

```python
alda0 = XSF_TDA_down(mf, method=0, SA=3, fock_grad_shift=5e-9)
mcol = XSF_TDA_down(mf, method=1, SA=3, fock_grad_shift=5e-9, mcol_grad_shift=5e-9)
```

For each spin density $p=\rho_\sigma$ and $g=|\nabla p|$, the Fock shift $\eta$ gives

$$
e_\eta(p,g)=e_{\rm B88}(p,\sqrt{g^2+\eta^2})-e_{\rm B88}(p,\eta)+e_{\rm B88}(p,0).
$$

Dense and Davidson solvers use the same correction. Gradients and NACs differentiate all three terms. The Fock shift leaves the ROKS reference and its orbital response, Libxc density thresholds, correlation, transverse spin kernel and spin-adaptation terms unchanged.

The intended regime has small $g$ and large $g/p^{4/3}$, with the component of $K_{\nabla,\nabla}$ perpendicular to $\nabla p$ dominating the parallel component. The shift acts smoothly on all grid points. Check energies and derivatives against $\eta=0$ over the full geometry range, especially near dissociation. Use a separate `hdiag_file` for each shift if caching the Davidson diagonal.

### Spin-Adaptation Levels (`SA`), `remove`, and `frozen`

| `SA` | Restricted Open-Shell ($S_i \ge 1$) Meaning | Default `remove` (ROKS) | Unrestricted (UKS/UHF) Behavior |
| :---: | --- | :---: | --- |
| `0` | Conventional SF-TDA (no $\Delta A$) | `False` | Default (`SA=0`, `remove=False`) |
| `1` | Add diagonal $\Delta A$ blocks only | `True` | $\Delta A$ is bypassed on UKS/UHF |
| `2` | Add all $\Delta A$ blocks except $\mathrm{OO}$ | `True` | $\Delta A$ is bypassed on UKS/UHF |
| `3` | Full $\Delta A$ spin-adaptation correction (ROKS default) | `True` | $\Delta A$ is bypassed on UKS/UHF |

- Pass `remove=True` or `remove=False` explicitly in `td.kernel(...)` to override the automatic default.
- For restricted doublet ($S_i = 1/2$) or closed-shell ($S_i = 0$) references, use `SA=0`.
- To freeze core orbitals, use `davidson=False` and `remove=False` with a positive integer `frozen`. Use `frozen=None` for the full space. The current implementation treats `frozen=0` as one frozen orbital, ignores `frozen` with dense projection, and rejects it in iterative solves.

:::{warning}
Use frozen-space results for energies only. Transition densities and gradients expect full amplitudes, and MECI does not carry the frozen orbital mapping to the next geometry. Rerun with `frozen=None` before these calculations.
:::

## Iterative vs. Dense Eigensolvers

- **`davidson=True`** (default): Matrix-free iterative diagonalization. Choose `davidson_method="davidson"` (PySCF Davidson / GPU4PySCF `_lr_eig`) or `davidson_method="krylov"` (`pyscf-forge` Krylov solver).
- **`davidson=False`**: Explicitly builds the full response matrix `td.A` and diagonalizes it densely (useful for small molecules, debugging, or checking all roots).

For Davidson and Krylov, pass extra trial vectors as rows of `init_space` in the solver's internal basis. The solver combines them with its default guesses and uses pivoted QR to retain independent directions even when a vector is repeated. For an iterative `XTDA` restart from a saved archive, use `raw_vectors.T`.

When `nv=0`, restricted `XTDA` skips the CV correction and solves the remaining core-to-open (CO) excitations. If the entire excitation space is empty, `kernel()` raises `ValueError`.

## Support Matrix

| Feature | `XTDA` | `SF_TDA_up` | `XSF_TDA_down` |
| --- | :---: | :---: | :---: |
| References | ROKS/ROHF, UKS/UHF | ROKS/ROHF, UKS/UHF | ROKS/ROHF, UKS/UHF |
| Spin-flip kernel (`method`) | — | `0` (ALDA0), `1` (MCOL), `2` (COL) | `0` (ALDA0), `1` (MCOL), `2` (COL) |
| Spin adaptation | `use_delta_a` (ROKS/ROHF only) | Spin-pure on ROKS/ROHF | `SA` in `{0, 1, 2, 3}` on ROKS ($S_i \ge 1$); `SA=0` on UKS |
| CPU / GPU | Yes / Yes | Yes / Yes | Yes / Yes |
| Molecular / Gamma-PBC | Yes / Yes | Yes / Yes | Yes / Yes |
