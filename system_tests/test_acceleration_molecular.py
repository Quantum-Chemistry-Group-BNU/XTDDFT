"""Opt-in molecular regressions. CPU uses diethylcarbene. DNC runs only on a GPU."""

from copy import copy
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import gto, lib
from pyscf.data.nist import HARTREE2EV
from test_acceleration_response import min_overlap

from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.XTDDFT.grad import df_response as derivatives
from XTDDFT.utils import native, ri_response as ri
from XTDDFT.utils.backend import asnumpy, backend, set_backend


pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def gpu():
    cp = pytest.importorskip("cupy")
    pytest.importorskip("gpu4pyscf")
    if not cp.is_available() or cp.cuda.runtime.getDeviceCount() != 1:
        pytest.skip("Select one CUDA device")
    previous = backend.mode
    set_backend("gpu")
    try:
        yield cp
    finally:
        set_backend(previous)


def _dft():
    if backend.is_gpu:
        from gpu4pyscf import dft
    else:
        from pyscf import dft
    return dft


def _require_native():
    if not Path(native.__file__).with_name("cuda.so" if backend.is_gpu else "cpu.so").is_file():
        pytest.skip("Build the native response kernels for the selected backend")
    native.library(backend.is_gpu)


def _scf(name):
    assert name != "DNC" or backend.is_gpu
    path = Path(__file__).with_name(name + ".xyz")
    mol = gto.M(atom=str(path), unit="Angstrom", basis="def2-svp", spin=2, verbose=0)
    mf = _dft().ROKS(mol, xc="pbe0").density_fit()
    mf.grids.level = int(name == "DNC")
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 4e-9, 200
    if name == "DNC":
        mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol = 1e-12, 1e-10, 1e-16
    mf.kernel()
    assert mf.converged
    return mf


def _unrestricted(mf):
    u = _dft().UKS(mf.mol, xc=mf.xc).density_fit()
    u.grids.level = mf.grids.level
    u.conv_tol, u.conv_tol_grad, u.max_cycle = mf.conv_tol, mf.conv_tol_grad, mf.max_cycle
    u.kernel(dm0=mf.make_rdm1())
    assert u.converged and u.mo_coeff.ndim == 3
    return u


def _operator(td):
    if isinstance(td, XSF_TDA_down):
        return td.gen_tda_operation_sf(foo=td.foo, fglobal=td.fglobal)
    if isinstance(td, SF_TDA_up):
        return td.gen_tda_operation_sf()
    return td.gen_tda_operation()


def _assert_close(actual, expected, tol):
    a, b = asnumpy(actual), asnumpy(expected)
    assert a.dtype == b.dtype == np.float64 and a.shape == b.shape
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def _compare_roots(cls, mf, accelerate=True):
    options = dict(method=0, davidson_backend="gpu" if backend.is_gpu else "cpu", davidson_verbose=False)
    args = {}
    if cls is XSF_TDA_down:
        options.update(SA=3, delta_a_diag_method="df")
        args.update(remove=True, fglobal=.1584)
    ref = cls(mf, accelerate=False, **options)
    td = cls(mf, accelerate=accelerate, **options)
    tolerance = nullcontext() if backend.is_gpu else patch.object(
        lib, "davidson1", partial(lib.davidson1, tol_residual=1e-7))
    with tolerance:
        ref.kernel(3, **args)
        td.kernel(3, **args)
    assert np.all(asnumpy(ref.converged)) and np.all(asnumpy(td.converged))
    _assert_close(td.e * HARTREE2EV, ref.e * HARTREE2EV, 1e-6)
    assert min_overlap(asnumpy(ref.e) * HARTREE2EV, asnumpy(ref.v.T @ td.v)) > .99999
    op, diag = _operator(ref)
    apply, d = _operator(td)
    assert td.cache_info["pair_bytes"] > 0
    x = backend.xp.asarray(np.random.default_rng(14).normal(size=(5, len(d))))
    x /= backend.xp.linalg.norm(x, axis=1)[:, None]
    _assert_close(d, diag, 1e-10)
    actual, expected = apply(x), op(x)
    _assert_close(actual, expected, 1e-10)
    v = td._raw_v if td._raw_v is not None else td.v
    residual = np.linalg.norm(asnumpy(op(v.T) - td.e[:, None] * v.T), axis=1).max()
    print(f"response_Ha={float(abs(actual-expected).max()):.4e} "
          f"energy_eV={float(abs(td.e-ref.e).max())*HARTREE2EV:.4e} residual_Ha={residual:.4e}")
    assert residual <= 1e-7
    return td


def _reference(td):
    # Identical signed vectors for all derivatives. A DF reset cannot affect the next request.
    ref = copy(td)
    ref.accelerate = False
    ref.mf = ref._scf = td.mf.copy()
    ref.mf.with_df = td.mf.with_df.copy()
    ref.mf._numint = td.mf._numint.copy()
    return ref


def _first_order(td):
    gradient, _, nac = _reference(td).analytic_pair(1, 2)
    _assert_close(td.analytic_gradient(1), gradient, 1e-9)
    assert td.derivative_info["work_bytes"] <= td.derivative_info["budget_bytes"]
    _assert_close(td.analytic_nac(1, 2), nac, 1e-8)
    _assert_close(td.analytic_nac(2, 1), -nac, 1e-8)
    _assert_close(td.nuc_grad_method(1).kernel(), _reference(td).nuc_grad_method(1).kernel(), 1e-9)
    result = td.nac_method([(1, 2)], engine="manual").kernel()
    expected = _reference(td).nac_method([(1, 2)], engine="manual").kernel()
    _assert_close(result[1, 2], expected[1, 2], 1e-8)


@pytest.fixture(scope="module", params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def carbene(request):
    if request.param == "gpu":
        request.getfixturevalue("gpu")
    previous = backend.mode
    set_backend(request.param)
    try:
        yield _scf("diethylcarbene")
    finally:
        set_backend(previous)


@pytest.mark.parametrize("cls,unrestricted", [
    (XTDA, False), pytest.param(XTDA, True, id="UTDA"),
    (SF_TDA_up, False), (XSF_TDA_down, False),
])
@pytest.mark.parametrize("accelerate", [True, "python"])
def test_carbene(carbene, cls, unrestricted, accelerate):
    if accelerate is True:
        _require_native()
    mf = _unrestricted(carbene) if unrestricted else carbene
    guard = nullcontext() if accelerate is True else patch.object(
        native, "library", side_effect=AssertionError("native kernel requested"))
    with guard:
        td = _compare_roots(cls, mf, accelerate)
        _first_order(td)
    if backend.is_gpu:
        # Simulate a failed matvec after projection, then retry on a fresh request.
        direct, diag = _operator(td)
        x = backend.xp.eye(3, len(diag))
        target = direct(x)
        del direct
        target_kernel = (native, "exchange") if accelerate is True else (ri, "_array_exchange")
        with patch.object(*target_kernel, side_effect=MemoryError):
            op, _ = _operator(td)
            _assert_close(op(x), target, 1e-10)
            assert td.cache_info["fallback"] == "gpu_oom"
        op, _ = _operator(td)
        _assert_close(op(x), target, 1e-10)
        assert td.cache_info["pair_bytes"] > 0 and "fallback" not in td.cache_info


@contextmanager
def _memory_limit(cp, extra_mib, *, after_plan=False):
    pool = cp.get_default_memory_pool()
    previous = pool.get_limit()
    build = derivatives._gpu_ao

    def limit():
        pool.free_all_blocks()
        cap = pool.used_bytes() + (extra_mib << 20)
        pool.set_limit(size=min(previous or cap, cap))

    def limited(fit):
        limit()
        return build(fit)

    try:
        if not after_plan:
            limit()
        with cp.cuda.using_allocator(pool.malloc), patch.object(derivatives, "_gpu_ao", limited):
            yield
        assert pool.total_bytes() <= pool.get_limit()
    finally:
        pool.set_limit(size=previous)


@pytest.mark.gpu
def test_dnc_memory_recovery(gpu):
    _require_native()
    mf = _scf("DNC")
    assert (mf.mol.natm, mf.mol.nao, mf.with_df.auxmol.nao) == (35, 364, 1827)
    td = _compare_roots(XTDA, mf)
    fit, factors = td.mf.with_df, td.mf.with_df._cderi
    ri.release()
    with _memory_limit(gpu, 1024):
        op, _ = _operator(td)
        assert "pair_bytes" not in td.cache_info
        v = td._raw_v.T
        assert np.linalg.norm(asnumpy(op(v) - td.e[:, None] * v), axis=1).max() <= 1e-7
    del op
    gradient, _, nac = _reference(td).analytic_pair(1, 2)
    for run, expected, tol in ((partial(td.analytic_gradient, 1), gradient, 1e-9),
                               (partial(td.analytic_nac, 1, 2), nac, 1e-8)):
        ri.release()
        with _memory_limit(gpu, 3072, after_plan=True):
            _assert_close(run(), expected, tol)
        assert td.derivative_info == dict(streamed=True, fallback="gpu_oom")
        assert td.mf.with_df is fit and fit._cderi is factors
    _assert_close(td.analytic_gradient(1), gradient, 1e-9)
    assert "fallback" not in td.derivative_info


@pytest.fixture(scope="module")
def gpu_sectors(gpu):
    """Use the same signed roots in the reference and optimized property drivers."""
    _require_native()
    mf = _scf("diethylcarbene")
    solvers = [cls(mf, method=0, davidson_backend="gpu", davidson_verbose=False)
               for cls in (XTDA, XSF_TDA_down, SF_TDA_up)]
    for td in solvers:
        td.kernel(3)
        assert np.all(asnumpy(td.converged))
    return solvers


def _reference_sectors(solvers):
    views = [_reference(td) for td in solvers]
    for view in views[1:]:
        view.mf = view._scf = views[0].mf
    return views


@pytest.mark.gpu
@pytest.mark.parametrize("higher,oom", [(False, False), (True, False), (True, True)])
def test_shared_properties(gpu_sectors, higher, oom):
    from XTDDFT.XTDDFT.properties import PropertyDriver

    names = ["gradient", "nac"]
    if higher:
        pytest.importorskip("gpu4pyscf.dft.libxc4")
        names += ["hessian", "nac_gradient", "transition_dipole", "dipole_gradient",
                  "soc", "soc_gradient"]
    reference = PropertyDriver(_reference_sectors(gpu_sectors), names, pairs=(1, 2)).kernel()
    mf = gpu_sectors[0].mf
    factors, grid = mf.with_df._cderi, mf._numint.gdftopt
    driver = PropertyDriver(gpu_sectors, names, pairs=(1, 2))
    if oom:
        from XTDDFT.XTDDFT.ad_property.gpu import shared
        with patch.object(shared, "_solve", side_effect=MemoryError) as failed:
            result = driver.kernel()
        failed.assert_called_once()
        assert driver.cache_bytes == 0
    else:
        result = driver.kernel()
        assert driver.cache_bytes > 0
    assert result.keys() == reference.keys()
    assert mf.with_df._cderi is factors and mf._numint.gdftopt is grid
    for key, data in reference.items():
        if key in ("soc", "soc_gradient"):
            np.testing.assert_allclose(asnumpy(result[key]), asnumpy(data), rtol=0, atol=1e-10, equal_nan=False)
            continue
        assert result[key].keys() == data.keys()
        for prop, values in data.items():
            assert result[key][prop].keys() == values.keys()
            for state, expected in values.items():
                _assert_close(result[key][prop][state], expected, 1e-9)


@pytest.mark.gpu
def test_magnetic_properties(gpu_sectors):
    from XTDDFT.XTDDFT.soc import SOCSI
    from XTDDFT.XTDDFT.ssc import ZFS

    def evaluate(solvers, accelerate):
        si = SOCSI(solvers[0].mf, nstates=(3, 3, 3), backend="gpu", mf2e_impl="block-par",
                   accelerate=accelerate)
        si.xtda, si.xsf, si.sf = solvers
        si._assemble(3, 3, 3, printnum=0)
        zfs = ZFS(si, backend="gpu")
        zfs.kernel(ssc="all")
        return si.Vso, si.mysi.hso, si.mysi.dm, zfs.hss, zfs.e

    expected = evaluate(_reference_sectors(gpu_sectors), False)
    actual = evaluate(gpu_sectors, True)
    for value, ref, tol in zip(actual, expected, (1e-12, 1e-12, 1e-10, 1e-12, 1e-12)):
        np.testing.assert_allclose(asnumpy(value), asnumpy(ref), atol=tol, rtol=0, equal_nan=False)


@pytest.mark.gpu
def test_joint_manual(gpu_sectors):
    for td in gpu_sectors:
        expected = _reference(td).nac_method([(1, 2)], engine="manual").kernel_with_gradients()
        actual = td.nac_method([(1, 2)], engine="manual").kernel_with_gradients()
        for value, ref, tol in zip(actual, expected, (1e-9, 1e-9, 1e-8)):
            _assert_close(value, ref, tol)
