"""Analytic unrestricted SF-TDA couplings using PySCF-forge PR #210."""

from contextlib import contextmanager, nullcontext

import numpy as np
from pyscf import lib, scf

from ..base import _is_gpu_mf, _is_ks_mf, _is_pbc_mf
from ..sf_tda_up import SF_TDA_up
from ..xsf_tda_down import XSF_TDA_down
from ...utils.backend import _asnumpy
from .nac import _check_solution, _state_pairs


@contextmanager
def _forge_nac(td, energies):
    """Adapt the solved TDA states to Forge and share XC data across pairs."""
    from pyscf.nac.gradient_nac_cache import GradientNACCacheManager
    from pyscf.nac.tduks_sf import NonAdiabaticCouplings
    from pyscf.sftda.uks_sf import TDA_SF

    spin_down = isinstance(td, XSF_TDA_down)
    if spin_down and (td.SA != 0 or td.re):
        raise NotImplementedError("Unrestricted SF-down NAC requires SA=0 and remove=False")

    mf = td.mf
    # Forge uses the UKS interface for XC and response, including pure HF.
    reference = mf if _is_ks_mf(mf) else mf.to_ks(xc="HF")
    if reference.do_nlc():
        raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {reference.xc}")
    if reference._numint._xc_type(reference.xc) == "HF" or td.method == 2:
        samples = -1
    elif td.method == 1 and td.collinear_samples:
        samples = td.collinear_samples
    else:
        raise NotImplementedError("Analytic SF-TDA NAC supports MCOL (method=1) and COL (method=2)")

    upstream = TDA_SF(reference, extype=int(spin_down), collinear_samples=samples)
    upstream.e = energies
    amplitude = td._spinflip_amplitude_matrix_u if spin_down else td._state_amplitude
    upstream.xy = [(amplitude(state), 0) for state in range(len(energies))]
    nac = NonAdiabaticCouplings(upstream)

    class ReferenceXCCache(GradientNACCacheManager):
        def cached_jk_call(self, target, method_name, dm, kwargs, compute_fn):
            # Avoid accumulating density-dependent AO matrices over the batch.
            return compute_fn()

    with ReferenceXCCache(nac):
        yield nac


class AnalyticNAC(lib.StreamObject):
    """Analytic NACs in bohr^-1 for molecular CPU UKS/UHF SF-TDA."""

    def __init__(self, td, pairs=(0, 1)):
        mf = td.mf
        if (
            not isinstance(td, (SF_TDA_up, XSF_TDA_down))
            or _is_gpu_mf(mf)
            or _is_pbc_mf(mf)
            or not isinstance(mf, scf.uhf.UHF)
            or getattr(mf, "with_df", None) is not None
        ):
            raise NotImplementedError("Analytic NAC requires molecular CPU UKS/UHF SF-TDA with conventional integrals")
        self.base = td
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.pairs = _state_pairs(pairs)
        self.de = None

    def kernel(self):
        """Return {(state_i, state_j): array(natm, 3)} for the requested pairs."""
        self.de = None
        td = self.base
        pairs = _state_pairs(self.pairs)
        _check_solution(td, int(pairs.max()))
        energies, vectors = _asnumpy(td.e), _asnumpy(td.v)
        if np.iscomplexobj(vectors) or np.iscomplexobj(td.mf.mo_coeff):
            raise NotImplementedError("Analytic NAC requires real orbitals and amplitudes")

        has_active_pair = any(i > 0 and j > 0 and i != j for i, j in pairs)
        context = _forge_nac(td, energies) if has_active_pair else nullcontext()
        results = {}
        with context as nac:
            for pair_i, pair_j in pairs:
                i, j = sorted((int(pair_i), int(pair_j)))
                if (i, j) in results:
                    continue
                if i == 0 or i == j:
                    results[i, j] = np.zeros((self.mol.natm, 3))
                    continue

                # Forge returns the energy-weighted coupling below this threshold.
                if abs(energies[j - 1] - energies[i - 1]) < 1e-10:
                    raise ValueError(f"Analytic NAC requires a resolved energy gap for states {(i, j)}")
                nac.reset_phase()
                results[i, j] = nac.kernel(state_I=i, state_J=j, ediff=True, use_etfs=False)

        self.de = {
            (int(i), int(j)): results[int(i), int(j)] if i <= j else -results[int(j), int(i)]
            for i, j in pairs
        }
        return self.de
