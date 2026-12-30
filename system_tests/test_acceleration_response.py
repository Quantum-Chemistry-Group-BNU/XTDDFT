"""Compare the two operators on small synthetic RI tensors. No molecule or SCF."""
from copy import copy
from functools import partial
from importlib import import_module
from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pyscf import df, lib

from XTDDFT.XTDDFT.ad_property.molecular import pair
from XTDDFT.utils import nac_tools
from XTDDFT.XTDDFT.optimize import _geometry
from XTDDFT.XTDDFT.optimize.MECI import _geometry_derivatives
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.XTDDFT.grad import df_response as derivatives
from XTDDFT.utils import native, ri_response as ri
from XTDDFT.XTDDFT import properties
from XTDDFT.utils import transition_dipole as moments


def min_overlap(energy_ev, overlap):
    # The singular values are invariant to rotations within a degenerate group.
    groups = np.split(np.arange(len(energy_ev)), np.where(np.diff(energy_ev) > 1e-5)[0]+1)
    return min(np.linalg.svd(overlap[np.ix_(g, g)], compute_uv=False).min() for g in groups)


def test_overlap():
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., -1.]])
    assert min_overlap([1., 1.000001, 2.], rotation) == 1.
    assert min_overlap([1., 1.01, 2.], rotation) == 0.


class SyntheticROHF:
    only_dfj = False
    converged = True
    e_tot = 0.
    max_memory = 4000
    mol = SimpleNamespace(spin=2, nelec=(4, 2), nao=6)

    def __init__(self, unrestricted=False):
        rng = np.random.default_rng(38)
        self.mo_coeff = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        self.mo_occ = np.array([2., 2., 1., 1., 0., 0.])
        self.mo_energy = np.array([-2., -1.1, -.6, -.4, .2, 1.])
        self.core = (self.mo_coeff * self.mo_energy) @ self.mo_coeff.T
        if unrestricted:
            self.mo_coeff = np.stack((self.mo_coeff, np.roll(self.mo_coeff, 1, axis=1)))
            self.mo_occ = np.stack((self.mo_occ > 0, self.mo_occ == 2)).astype(float)
            self.mo_energy = np.stack((self.mo_energy, np.roll(self.mo_energy, 1)))
        self.with_df = df.DF.__new__(df.DF)
        self.with_df._cderi = rng.normal(scale=.02, size=(9, 21))
        self.factors = lib.unpack_tril(self.with_df._cderi)

    def copy(self):
        return copy(self)

    def spin_square(self):
        return 2., 3.

    def get_hcore(self, mol):
        return self.core

    def get_j(self, mol, dm, hermi):
        return np.einsum("pij,...ij,pkl->...kl", self.factors, dm, self.factors)

    def get_k(self, mol, dm, hermi):
        return np.einsum("pij,...jk,pkl->...il", self.factors, dm, self.factors)

    def get_jk(self, mol, dm, hermi):
        return self.get_j(mol, dm, hermi), self.get_k(mol, dm, hermi)

    def get_veff(self, mol, dm):
        j, k = self.get_jk(mol, dm, 1)
        return j.sum(axis=0) - k


@pytest.mark.parametrize("cls,unrestricted,options", [
    (XTDA, False, {}), pytest.param(XTDA, True, {}, id="UTDA"),
    (SF_TDA_up, False, dict(method=0)),
    (XSF_TDA_down, False, dict(method=0, SA=3, delta_a_diag_method="response")),
])
def test_synthetic_response(cls, unrestricted, options):
    mf = SyntheticROHF(unrestricted)
    ref = cls(mf, accelerate=False, davidson_verbose=False, **options)
    td = cls(mf, davidson_verbose=False, **options)
    method = "gen_tda_operation" if cls is XTDA else "gen_tda_operation_sf"
    kw = dict(foo=.8, fglobal=.1584) if cls is XSF_TDA_down else {}
    op, diag = getattr(ref, method)(**kw)
    rows = np.random.default_rng(12).normal(size=(5, diag.size))
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    expected = op(rows)
    with patch.object(native, "library", side_effect=AssertionError("native kernel requested")):
        py = cls(mf, accelerate="python", **options)
        apply, d = getattr(py, method)(**kw)
        assert py.cache_info["pair_bytes"] > 0
        np.testing.assert_allclose(d, diag, rtol=0, atol=1e-10)
        np.testing.assert_allclose(apply(rows), expected, rtol=0, atol=1e-10)
        for trial in (rows.astype(np.float32), np.eye(2, diag.size, dtype=np.int32)):
            result = apply(trial)
            assert result.dtype == np.float64
            np.testing.assert_allclose(result, op(trial.astype(np.float64)), rtol=0, atol=1e-10)
        py.pair_mib = 0
        fallback, d = getattr(py, method)(**kw)
        np.testing.assert_allclose(fallback(rows), expected, rtol=0, atol=1e-10)
    with patch.object(native, "library", side_effect=OSError()):
        fallback, d = getattr(td, method)(**kw)
        assert td.cache_info == dict(k="reference", fallback="native_unavailable")
        np.testing.assert_allclose(fallback(rows), expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(d, diag, rtol=0, atol=1e-10)
        with patch.object(pair, "analytic_pair") as ad:
            td.analytic_gradient(1)
            ad.assert_called_once_with(td, 1, program=None)
            td.analytic_nac(2, 1, use_etfs=True)
            ad.assert_called_with(td, 2, 1, program=None, use_etfs=True, nac_only=True)
            assert not td.derivative_info and td.derivative_mib == td.pair_mib == "auto"
    td.davidson_matvec_batch_size = 2
    apply, d = getattr(td, method)(**kw)
    if native.optional_library(False) is not None:
        assert td.cache_info["pair_bytes"] > 0 and "fallback" not in td.cache_info
    np.testing.assert_allclose(d, diag, rtol=0, atol=1e-10)
    result = apply(rows[::-1])
    np.testing.assert_allclose(result, expected[::-1], rtol=0, atol=1e-10)
    # Compare both operators at the same residual tolerance, only in this test.
    with patch.object(lib, "davidson1", partial(lib.davidson1, tol_residual=1e-7)):
        energies, vectors = ref.kernel(3, **kw)
        actual, v = td.kernel(3, **kw)
    assert np.all(ref.converged) and np.all(td.converged)
    x = td._raw_v if td._raw_v is not None else v
    residual = np.linalg.norm(op(x.T) - td.e[:, None]*x.T, axis=1).max()
    overlap = min_overlap(energies, vectors.T @ v)
    print(f"{cls.__name__} response_Ha={abs(result-expected[::-1]).max():.4e} "
          f"energy_eV={abs(actual-energies).max():.4e} residual_Ha={residual:.4e} overlap={overlap:.12f}")
    assert abs(actual-energies).max() <= 1e-6 and residual <= 1e-7 and overlap > .99999

    # Compare in the same signed state basis with identical synthetic AO dipoles.
    ref.__dict__.update(vars(td))
    ref.accelerate = False
    ao = np.random.default_rng(7).normal(size=(3, 6, 6))
    ao += ao.swapaxes(1, 2)
    with (patch(f"{cls.__module__}._molecular_dipole_integrals", return_value=ao),
          patch.object(moments, "_molecular_dipole_integrals", return_value=ao)):
        np.testing.assert_allclose(td.transition_dipole_matrix(), ref.transition_dipole_matrix(), rtol=0, atol=1e-10)
        if cls is XTDA:
            np.testing.assert_allclose(td.transition_dipoles_ground(), ref.transition_dipoles_ground(), rtol=0, atol=1e-10)
            np.testing.assert_allclose(td.osc_str(), ref.osc_str(), rtol=0, atol=1e-10)

    # A new geometry carries settings but cannot share the previous solve's caches.
    td.pair_mib, td.derivative_mib = 12, 37
    td.accelerate = "python"
    new, args = _geometry._build_solver_copy(td, mf.copy(), 3)
    assert new.accelerate == "python"
    assert type(new) is cls and new.mf is not mf and args["nstates"] == 3
    assert new.pair_mib == 12 and new.derivative_mib == 37 and new.davidson_matvec_batch_size == 2
    assert not new.cache_info and not new.derivative_info and new.e is None


def test_xtda_cpu_budgets():
    if native.optional_library(False) is None:
        pytest.skip("make cpu for the CPU cache comparisons")
    mf = SyntheticROHF()
    op, d = XTDA(mf, accelerate=False).gen_tda_operation(use_delta_a=False)
    x = np.eye(len(d))[::3]
    y = op(x)
    for options, mode in ((dict(pair_mib=0), "library"), (dict(pair_mib=1), "projected"),
                          (dict(ri_k_mib=.002), "library"), (dict(ri_k_mib=.003), "half"),
                          (dict(ri_k_mib=1), "full"), (dict(ri_k_mib=1, ri_k_pairs=True), "pairs")):
        td = XTDA(mf, batch_size=2, **options)
        apply, diag = td.gen_tda_operation(use_delta_a=False)
        assert td.cache_info["k"] == mode
        if "ri_k_mib" in options:
            assert td.pair_mib == 0
            assert td.cache_info["k_bytes"] + td.cache_info["k_work"] <= td.ri_k_mib*2**20
        np.testing.assert_allclose(diag, d, rtol=0, atol=1e-10)
        np.testing.assert_allclose(apply(x), y, rtol=0, atol=1e-10)


def test_cpu_factors():
    fit = SyntheticROHF().with_df
    raw = fit._cderi
    assert ri.cpu_factors(fit, 6) is raw
    for invalid in (raw[:0], raw[:, :-1].copy(), raw[::-1], raw.astype(np.float32), None):
        fit._cderi = invalid
        assert ri.cpu_factors(fit, 6) is None


def test_joint_replay():
    """Fail after one sector. Discard its partial results and replay the full request."""
    mf = SyntheticROHF()
    mf.with_df.naux = len(mf.with_df._cderi)
    solvers = [SF_TDA_up(mf, 0), XTDA(mf), XSF_TDA_down(mf, 0, SA=3)]
    for td in solvers:
        td.e, td.v, td.converged = np.arange(3.), np.eye(3), np.ones(3, dtype=bool)
        td.derivative_info["budget_bytes"] = 4096
    driver = properties.PropertyDriver(solvers, ("gradient", "nac"), pairs=(2, 1))
    calls = []

    def first(request, fn, plan, td, i, j, *, use_etfs):
        assert request.td is solvers[1] and (i, j, use_etfs) == (2, 1, True)
        calls.append(td)
        if len(calls) == 2:
            raise MemoryError
        return 0., 0., 0.

    def retry(td, handler, fn, target, i, j, *, use_etfs):
        assert td is target and handler is derivatives._Request.ad and use_etfs
        calls.append(td)
        return float(i), float(j), -1.

    with (patch.object(properties, "backend", is_gpu=True),
          patch.object(derivatives, "_work", return_value=(10, False)),
          patch.object(derivatives, "_first_plan", return_value=(10, 20, 30)) as plan,
          patch.object(derivatives._Request, "first_ad", first), patch.object(derivatives, "_uncached", retry),
          patch.object(ri, "release") as release):
        result = driver.kernel(use_etfs=True)
    release.assert_called_once()
    assert plan.call_count == 3 and calls == solvers[:2] + solvers and driver.cache_bytes == 0
    for key, td in zip(("sf", "xtda", "xsf"), solvers):
        assert result[key]["gradient"][2] == 2 and result[key]["nac"][2, 1] == -1
        assert td.derivative_info == dict(streamed=True, fallback="gpu_oom")
        assert td.mf is mf and "analytic_pair" not in vars(td)


def test_geometry_options_and_derivatives():
    mf = SyntheticROHF()
    td = XTDA(mf, ri_k_mib=7, ao_cache_mib=3, mo_grid=True, ri_k_pairs=True, reuse_fock=True,
              davidson_matvec_batch_size=2, jk_batch_size=3, so2st=False)
    new, _ = _geometry._build_solver_copy(td, mf.copy(), 2)
    for name in (*td._geometry_options, "jk_batch_size", "so2st", "davidson_matvec_batch_size"):
        assert getattr(new, name) == getattr(td, name)
    with pytest.raises(ValueError, match="batch_size"):
        XTDA(mf, batch_size=2, davidson_matvec_batch_size=4)

    gradients = np.arange(12.).reshape(2, 2, 3)
    coupling = np.ones((2, 3))
    solver = SimpleNamespace(switch_gap=.1, nac_gap_tol=1e-8, _nac_cls=Mock())
    joint = solver._nac_cls.return_value.kernel_with_gradients
    joint.return_value = (*gradients, coupling)
    with (patch.object(ri, "available", return_value=True),
          patch.object(td, "analytic_pair", side_effect=AssertionError("unexpected AD pair")),
          patch.object(td, "analytic_gradient", side_effect=AssertionError("unexpected AD gradient")),
          patch.object(td, "nuc_grad_method") as manual):
        manual.return_value.kernel.return_value = gradients[0]
        for td.accelerate in (True, "python", False):
            np.testing.assert_array_equal(_geometry._state_gradient(td, 1), gradients[0])
            manual.assert_called_with(state=1)
            with _geometry_derivatives(solver, td, (2, 1), .01, False) as (pair, d):
                np.testing.assert_array_equal(pair, gradients)
                np.testing.assert_array_equal(d, coupling)
            solver._nac_cls.assert_called_with(td, pairs=[(2, 1)])
        assert manual.call_count == joint.call_count == 3


def test_original_interface():
    mf = SyntheticROHF()
    assert XTDA(mf).accelerate is True
    for invalid in (1, "false", None):
        with pytest.raises(TypeError, match="accelerate"):
            XTDA(mf, accelerate=invalid)
    td = XTDA(mf, 0, True, "cpu", accelerate=False)
    assert not td.type_u and XTDA(SyntheticROHF(True)).type_u
    assert td.davidson_verbose and td.davidson_backend == "cpu"
    with patch.object(native, "library", side_effect=AssertionError("unexpected native load")):
        expected, diag = td.gen_tda_operation()
        auto = XTDA(mf)
        actual, other = auto.gen_tda_operation(mf=mf, ctx=td.ctx)
        np.testing.assert_array_equal(diag, other)
        np.testing.assert_array_equal(expected(np.eye(len(diag))), actual(np.eye(len(diag))))
        assert not auto.cache_info
        new, _ = _geometry._build_solver_copy(td, mf.copy(), 2)
        assert not new.accelerate


@pytest.mark.parametrize("cls, grad_module, nac_module", [
    (XTDA, "roks_sc", "roks_sc"),
    (XTDA, "uks_sc", "uks_sc"),
    (SF_TDA_up, "roks_sfu", "roks_sfu"),
    (XSF_TDA_down, "roks_sfd", "roks_xsf"),
])
def test_derivative_callbacks(cls, grad_module, nac_module):
    td = cls(SyntheticROHF(grad_module == "uks_sc"), method=0)
    # The symbolic compiler needs the tensor expression, without the retry wrapper.
    assert callable(pair.compile_pair(td).orbital)
    req = derivatives._Request(td, 1, False)
    grad = import_module("XTDDFT.XTDDFT.grad.gradient_" + grad_module)
    nac = import_module("XTDDFT.XTDDFT.nac.nac_" + nac_module)
    steps = grad._gradient_steps
    driver = type("Gradient", (), {"_gradient_steps": steps})()
    cpu = req.steps(driver)
    gpu = derivatives._gpu_gradient(steps, req.integrate, req._one)
    for run in (cpu, gpu):
        signature(steps).bind(driver, joint=True, **run.keywords)
    assert cpu.keywords["cpu_jk"] == req._cpu
    signature(nac.AnalyticNAC._kernel).bind(
        None, False, integrals=req._one, contract_eri=req.integrate, multipliers=req._multipliers(True)
    )

    # The active contraction belongs only to this request. The next call has clean defaults.
    fn = Mock()
    req.ad(fn, td, 1)
    kernels = fn.call_args.kwargs["kernels"]
    assert kernels.contract_eri == req.integrate and kernels.df_optimizer(None) is None
    with (patch.object(req, "z_reference", return_value=td.mf) as build,
          patch.object(nac_tools, "_nac_reference_response") as response):
        kernels.reference_response(None, td.mf, td.mo_coeff, td.mo_occ)
        build.assert_called_once_with(td.mo_coeff, True)
        response.assert_called_once_with(None, td.mf, td.mo_coeff, td.mo_occ)
    assert pair.PairKernels().contract_eri is nac_tools._contract_eri_terms
    assert pair.PairKernels().df_optimizer is pair._df_optimizer


def test_projected_z_response_only_in_multiplier_solve():
    td = XTDA(SyntheticROHF())
    req = derivatives._Request(td, 1, False)
    full, projected = object(), object()
    with (patch.object(req, "z_reference", return_value=td.mf) as build,
          patch.object(nac_tools, "_nac_reference_response", return_value=(projected, None, None)),
          patch.object(nac_tools, "_roks_multipliers") as solve):
        multipliers = req._multipliers(True)
        for _ in range(2):
            multipliers(None, td.mo_coeff, td.mo_occ, None, full, td.nc, td.no, mf=td.mf)
            assert solve.call_args.args[4] is projected
        assert build.call_count == 1
