"""Reference XC derivatives are reusable across restricted NAC state pairs."""

from collections import Counter

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac import nac_roks_sc, nac_roks_sfu, nac_roks_xsf
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.nac_tools import _NACXCCache


@pytest.mark.parametrize("solver, driver, kernel_options, channel", [
    (XTDA, nac_roks_sc.AnalyticNAC, {}, "spin_conserving"),
    (SF_TDA_up, nac_roks_sfu.AnalyticNAC, {}, "spin_flip"),
    (XSF_TDA_down, nac_roks_xsf.AnalyticNAC, {"fglobal": 0.79}, "spin_flip"),
])
def test_restricted_nac_reuses_reference_xc(monkeypatch, solver, driver, kernel_options, channel):
    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.1; H 0.1 0.2 3.2; H -0.1 0.3 5.7",
        basis="6-31g", unit="Bohr", spin=2, verbose=0,
    )
    mf = dft.ROKS(mol, xc="pbe0")
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    assert mf.converged
    td = solver(mf, method=0, davidson=False)
    td.kernel(nstates=3, **kernel_options)
    calc = driver(td, [(1, 2), (2, 3), (2, 1)])

    get = _NACXCCache.get
    evaluations = Counter()

    def count(cache, key, evaluate):
        def counted():
            evaluations[key[0]] += 1
            return evaluate()
        return get(cache, key, counted)

    monkeypatch.setattr(_NACXCCache, "get", count)
    cached = calc.kernel()
    cached_counts = evaluations.copy()
    evaluations.clear()

    def uncached(cache, key, evaluate):
        evaluations[key[0]] += 1
        return evaluate()

    monkeypatch.setattr(_NACXCCache, "get", uncached)
    original = calc.kernel()
    for pair in cached:
        np.testing.assert_allclose(cached[pair], original[pair], atol=1e-10, rtol=0)
    for name in (channel, "longitudinal"):
        assert 0 < cached_counts[name] * 2 == evaluations[name]
