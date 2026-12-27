from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = ROOT.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from XTDDFT.XTDDFT import sf_tda_up, xtda
from XTDDFT.XTDDFT.base import XTDDFT_base


def test_xc_derivative_by_atom():
    from XTDDFT.utils.nac_tools import _contract_xc_derivative

    rng = np.random.default_rng(64)
    slices = [slice(0, 2), slice(2, 2), slice(2, 8), slice(8, 9)]
    for spin in (1, 2):
        xc = rng.normal(size=(spin, 4, 9, 9))[:, 1:]
        dm = rng.normal(size=(spin, 9, 9))
        expected = [np.einsum("sxpq,spq->x", xc[:, :, s], dm[:, s]) for s in slices]
        np.testing.assert_allclose(_contract_xc_derivative(xc, dm, slices), 2 * np.array(expected),
                                   atol=1e-13, rtol=0)


def test_gradient_module_imports_preserve_thread_environment():
    keys = (
        "OMP_NUM_THREADS",
        "OMP_DYNAMIC",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    modules = (
        "gradient_roks_sc",
        "gradient_uks_sc",
        "gradient_roks_sfu",
        "gradient_uks_sfu",
        "gradient_roks_sfd",
        "gradient_uks_sfd",
    )
    code = (
        "import importlib, importlib.util, os, sys; "
        f"spec=importlib.util.spec_from_file_location('XTDDFT', {str(ROOT / '__init__.py')!r}, "
        f"submodule_search_locations=[{str(ROOT)!r}]); "
        "package=importlib.util.module_from_spec(spec); "
        "sys.modules['XTDDFT']=package; spec.loader.exec_module(package); "
        f"keys={keys!r}; modules={modules!r}; "
        "[importlib.import_module('XTDDFT.XTDDFT.grad.' + name) for name in modules]; "
        "assert all(os.environ[key] == 'sentinel' for key in keys)"
    )
    env = os.environ.copy()
    env.update({key: "sentinel" for key in keys})

    subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_PARENT,
        env=env,
        check=True,
    )


def test_st2so_restores_spin_orbital_block_order():
    nc, no, nv = 2, 1, 3
    cva = np.arange(1, 7, dtype=float)[:, None]
    ova = np.arange(11, 14, dtype=float)[:, None]
    cob = np.arange(21, 23, dtype=float)[:, None]
    cvb = np.arange(31, 37, dtype=float)[:, None]
    spin_orbital = np.vstack((cva, ova, cob, cvb))
    spin_tensor = np.vstack(
        ((cva + cvb) / np.sqrt(2), cob, ova, (cvb - cva) / np.sqrt(2))
    )

    np.testing.assert_allclose(xtda._so2st(spin_orbital, nc, no, nv), spin_tensor)
    actual = xtda._st2so(spin_tensor, nc, no, nv)

    np.testing.assert_allclose(actual, spin_orbital)


def test_dense_mcol_uses_solver_collinear_samples():
    td = sf_tda_up.SF_TDA_up.__new__(sf_tda_up.SF_TDA_up)
    td.method = 1
    td.collinear_samples = 24
    td.A = None
    seen = []
    td.get_Amat_MCOL = lambda samples=30: seen.append(samples)

    td.get_Amat()

    assert seen == [24]


def test_davidson_mcol_uses_solver_collinear_samples(monkeypatch):
    td = sf_tda_up.SF_TDA_up.__new__(sf_tda_up.SF_TDA_up)
    td.method = 1
    td.collinear_samples = 24
    td.mf = object()
    td.ctx = object()
    td.isf = 1
    td._get_fock_mo = lambda: object()
    seen = []

    def fake_response(_mf, **kwargs):
        seen.append(kwargs["collinear_samples"])
        return object()

    monkeypatch.setattr(sf_tda_up, "gen_response_sf_mc", fake_response)
    monkeypatch.setattr(
        sf_tda_up,
        "_make_spinflip_problem",
        lambda *_args: SimpleNamespace(hdiag=np.zeros(1)),
    )
    monkeypatch.setattr(sf_tda_up, "_make_spinflip_vind", lambda *_args: object())

    td.gen_tda_operation_sf()

    assert seen == [24]


@pytest.mark.parametrize("samples", [0, -1, 1.5, True, None])
def test_mcol_rejects_invalid_collinear_samples(monkeypatch, samples):
    monkeypatch.setattr(XTDDFT_base, "__init__", lambda *_args, **_kwargs: None)

    with pytest.raises(ValueError, match="positive integer"):
        sf_tda_up.SF_TDA_up(object(), method=1, collinear_samples=samples)


def _gradient_reference(reference="UKS", gpu=True, density_fit=True, only_dfj=False):
    """No CUDA needed: only the reference type and DF configuration are inspected."""
    cls = type(reference, (), {"__module__": "gpu4pyscf.dft" if gpu else "pyscf.dft"})
    mf = cls()
    mf.with_df = object() if density_fit else None
    mf.only_dfj = only_dfj
    mf.xc = "b3lyp"
    mf._numint = SimpleNamespace(_xc_type=lambda _xc: "GGA")
    return mf


@pytest.mark.parametrize("reference", ["UKS", "ROKS"])
def test_gpu_df_gradient_is_accepted(reference):
    from XTDDFT.XTDDFT.grad._backend import validate_gradient_backend

    validate_gradient_backend(_gradient_reference(reference=reference))


@pytest.mark.parametrize("kwargs", [
    {"only_dfj": True},
    {"gpu": False, "only_dfj": True},
])
def test_unsupported_df_gradient_is_rejected(kwargs):
    from XTDDFT.XTDDFT.grad._backend import validate_gradient_backend

    with pytest.raises(NotImplementedError, match="density fitting|DF|RI-J"):
        validate_gradient_backend(_gradient_reference(**kwargs))


@pytest.mark.parametrize("module_name,class_name", [
    ("gradient_uks_sfd", "SFD_gradient"),
    ("gradient_uks_sfu", "SFU_gradient"),
    ("gradient_roks_sfd", "SFD_gradient"),
    ("gradient_roks_sfu", "SFU_gradient"),
])
def test_alda0_gradient_selects_density_kernel(module_name, class_name):
    from importlib import import_module

    cls = getattr(import_module("XTDDFT.XTDDFT.grad." + module_name), class_name)
    reference = "ROKS" if "roks" in module_name else "UKS"
    td = SimpleNamespace(mf=_gradient_reference(reference=reference, gpu=False, density_fit=False),
                         mol=None, v=np.zeros((1, 1)), collinear_samples=24)
    gradient = cls(td, method=0)
    assert gradient.method == 0
    assert gradient.base.collinear_samples == 0


@pytest.mark.parametrize("module_name,class_name", [
    ("gradient_uks_sfd", "SFD_gradient"),
    ("gradient_uks_sfu", "SFU_gradient"),
])
def test_uks_sf_gradient_keeps_excitation_sampling(module_name, class_name):
    from importlib import import_module

    cls = getattr(import_module("XTDDFT.XTDDFT.grad." + module_name), class_name)
    td = SimpleNamespace(mf=_gradient_reference(density_fit=False), mol=None,
                         v=np.zeros((1, 1)), collinear_samples=24)
    gradient = cls(td, method=1)
    assert gradient.base.collinear_samples == 24
    assert td.collinear_samples == 24


@pytest.mark.parametrize("module_name", ["gradient_uks_sfd", "gradient_uks_sfu",
                                         "gradient_roks_sfd", "gradient_roks_sfu",
                                         "gradient_roks_sc"])
@pytest.mark.parametrize("omega", [None, 0.3])
def test_sf_df_derivative_dispatch_preserves_nonsymmetric_pairs(monkeypatch, module_name, omega):
    """Catches accidental direct-integral routing or transpose/symmetry loss without CUDA."""
    from importlib import import_module
    from types import ModuleType

    module = import_module("XTDDFT.XTDDFT.grad." + module_name)
    mf = _gradient_reference(reference="ROKS" if "roks" in module_name else "UKS")
    transition = np.array([[0., 2.], [-1., 0.]])
    pairs = [[transition, transition.T]]
    expected = np.array([[1., -2., 3.]])

    from pyscf.gto import Mole
    mf.mol = Mole()
    mf.with_df = SimpleNamespace(auxmol=Mole(), reset=lambda: None)

    def int3c(mol, auxmol):
        assert mol is mf.mol and mol.omega == 0.
        assert auxmol is mf.with_df.auxmol and auxmol.omega == omega
        return SimpleNamespace(build=lambda: opt)

    opt = object()

    def df_derivative(grad, dm_list, j_factor, k_factor, sum_results, **kwargs):
        if omega is None:
            assert grad.base._scf is mf
            assert grad.auxbasis_response is True
            assert j_factor == [0.]
        else:
            assert grad is opt and j_factor is None
        np.testing.assert_array_equal(dm_list[0][0], transition)
        np.testing.assert_array_equal(dm_list[0][1], transition.T)
        assert k_factor == [0.4]
        assert kwargs["omega"] == (0. if omega is None else omega)
        assert sum_results is True
        return expected.copy()

    # Only the CUDA boundary is replaced. The production dispatch runs unchanged.
    for name in ("gpu4pyscf", "gpu4pyscf.df", "gpu4pyscf.df.grad",
                 "gpu4pyscf.df.grad.tdrhf", "gpu4pyscf.df.grad.rhf"):
        stub = ModuleType(name)
        stub.__path__ = []
        monkeypatch.setitem(sys.modules, name, stub)
    sys.modules["gpu4pyscf.df.grad.rhf"].Int3c2eOpt = int3c
    sys.modules["gpu4pyscf.df.grad.tdrhf"]._jk_energies_per_atom = df_derivative
    sys.modules["gpu4pyscf.df.grad.tdrhf"].Gradients = SimpleNamespace(
        jk_energies_per_atom=df_derivative)
    actual = module.jk_energies_per_atom(
        mf, pairs, [0.], [0.4], omega=omega, sum_results=True)
    assert mf.mol.omega == mf.with_df.auxmol.omega == 0.
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("reference", ["UKS", "ROKS"])
def test_cpu_df_gradient_is_accepted(reference):
    from XTDDFT.XTDDFT.grad._backend import validate_gradient_backend
    validate_gradient_backend(_gradient_reference(gpu=False, reference=reference))


def test_normalize_mcol_grad_shift_validates_and_normalizes():
    from XTDDFT.utils.hxc_part import normalize_mcol_grad_shift

    assert normalize_mcol_grad_shift() == 0.0
    assert normalize_mcol_grad_shift(0) == 0.0
    assert normalize_mcol_grad_shift(1) == 1.0
    assert normalize_mcol_grad_shift(np.float64(1e-9)) == 1e-9
    for value in (-1.0, float("nan"), float("inf"), float("-inf"), True, False, "1", None):
        with pytest.raises(ValueError, match="finite non-negative float"):
            normalize_mcol_grad_shift(value)




@pytest.mark.parametrize("module_name", ["sf_tda_up", "xsf_tda_down"])
def test_solver_propagates_mcol_grad_shift(monkeypatch, module_name):
    from types import SimpleNamespace

    module = __import__(f"XTDDFT.XTDDFT.{module_name}", fromlist=["module"])
    seen = {"response": []}

    def fake_response(*args, **kwargs):
        seen["response"].append(kwargs.get("mcol_grad_shift"))
        return lambda dm: np.zeros_like(dm)

    monkeypatch.setattr(module, "gen_response_sf_mc", fake_response)
    if module_name == "sf_tda_up":
        td = module.SF_TDA_up.__new__(module.SF_TDA_up)
        td.method = 1
        td.collinear_samples = 24
        td.mcol_grad_shift = 1e-9
        td.mf = object()
        td.ctx = object()
        td.isf = 1
        td._get_fock_mo = lambda: (np.zeros((2, 2)), np.zeros((2, 2)))
        monkeypatch.setattr(
            module, "_make_spinflip_problem", lambda *_args: SimpleNamespace(hdiag=np.zeros(1)),
        )
        monkeypatch.setattr(module, "_make_spinflip_vind", lambda *_args: object())
        td.gen_tda_operation_sf()
    else:
        td = module.XSF_TDA_down.__new__(module.XSF_TDA_down)
        td.method = 1
        td.collinear_samples = 24
        td.mcol_grad_shift = 1e-9
        td.mf = SimpleNamespace(mo_coeff=np.zeros((2, 2, 2)), nlc=None)
        td.ctx = object()
        td.nc, td.no, td.nv = 0, 1, 1
        td.SA = 0
        td.re = False
        td.occidx_a = np.array([0])
        td.viridx_b = np.array([1])
        td.mo_coeff = np.zeros((2, 2, 2))
        td.mo_occ = np.zeros((2, 2))
        td._get_fock_mo = lambda: (np.zeros((2, 2)), np.zeros((2, 2)))
        with pytest.raises(Exception):
            td.gen_tda_operation_sf()
    assert seen["response"] == [1e-9]


def test_solver_dense_mcol_propagates_grad_shift(monkeypatch):
    from types import SimpleNamespace

    from XTDDFT.XTDDFT import sf_tda_up, xsf_tda_down

    calls = []

    def fake_cache(*args, **kwargs):
        calls.append(kwargs.get("mcol_grad_shift"))
        return (None, None, np.zeros((1, 1, 1)))

    # SF_TDA_up dense path
    monkeypatch.setattr(sf_tda_up, "cache_xc_kernel_sf_mc", fake_cache)
    monkeypatch.setattr(sf_tda_up, "_as_cpu_mf", lambda mf: mf)
    monkeypatch.setattr(sf_tda_up, "_as_cpu_ctx", lambda mf, ctx: ctx)
    monkeypatch.setattr(sf_tda_up, "pbc_numint2c", SimpleNamespace(NumInt2C=lambda: SimpleNamespace()))
    monkeypatch.setattr(sf_tda_up, "numint2c", SimpleNamespace(NumInt2C=lambda: SimpleNamespace()))
    monkeypatch.setattr(sf_tda_up, "_is_pbc_mf", lambda mf: False)
    monkeypatch.setattr(sf_tda_up, "_system", lambda mf: None)
    monkeypatch.setattr(sf_tda_up, "_iter_block_data", lambda *args, **kwargs: [])
    monkeypatch.setattr(sf_tda_up, "_response_max_memory", lambda *args: 1000)
    monkeypatch.setattr(sf_tda_up, "_get_mo_fock", lambda *_args, **_kwargs: (np.zeros((2, 2)), np.zeros((2, 2))))
    monkeypatch.setattr(sf_tda_up, "contract", lambda *args, **kwargs: np.zeros((1, 1, 1, 1)))
    monkeypatch.setattr(sf_tda_up, "_pair_hessian_block_b2a", lambda *args: np.zeros((1, 1)))
    td = sf_tda_up.SF_TDA_up.__new__(sf_tda_up.SF_TDA_up)
    td.method = 1
    td.collinear_samples = 24
    td.mcol_grad_shift = 1e-9
    td.mf = SimpleNamespace(_numint=SimpleNamespace(), grids=None, xc="LDA")
    td.mfxctype = object()
    td.hyb = 0.0
    td.alpha = 0.0
    td.omega = 0.0
    td.xctype = "LDA"
    td.ctx = SimpleNamespace(
        nc=1, nv=1, nocc_a=1, orbo_b=np.zeros((1, 1)), orbv_a=np.zeros((1, 1)),
        mo_coeff=np.zeros((2, 1, 1)), mo_occ=np.zeros((2, 1)),
    )
    td.get_Amat_MCOL(24)
    assert calls == [1e-9]

    calls.clear()
    monkeypatch.setattr(xsf_tda_down, "cache_xc_kernel_sf_mc", fake_cache)
    monkeypatch.setattr(xsf_tda_down, "_as_cpu_mf", lambda mf: mf)
    monkeypatch.setattr(xsf_tda_down, "_as_cpu_ctx", lambda mf, ctx: ctx)
    monkeypatch.setattr(xsf_tda_down, "pbc_numint2c", SimpleNamespace(NumInt2C=lambda: SimpleNamespace()))
    monkeypatch.setattr(xsf_tda_down, "numint2c", SimpleNamespace(NumInt2C=lambda: SimpleNamespace()))
    monkeypatch.setattr(xsf_tda_down, "_is_pbc_mf", lambda mf: False)
    monkeypatch.setattr(xsf_tda_down, "_is_gpu_mf", lambda mf: False)
    monkeypatch.setattr(xsf_tda_down, "_system", lambda mf: None)
    monkeypatch.setattr(xsf_tda_down, "_iter_block_data", lambda *args, **kwargs: [])
    monkeypatch.setattr(xsf_tda_down, "_response_max_memory", lambda *args: 1000)
    monkeypatch.setattr(xsf_tda_down, "_get_mo_fock", lambda *_args, **_kwargs: (np.zeros((2, 2)), np.zeros((2, 2))))
    monkeypatch.setattr(xsf_tda_down, "contract", lambda *args, **kwargs: np.zeros((1, 1, 1, 1)))
    monkeypatch.setattr(xsf_tda_down, "_pair_hessian_block_a2b", lambda *args: np.zeros((2, 2)))
    monkeypatch.setattr(xsf_tda_down, "_convert_a2b_to_cv_co_ov_oo", lambda *args: np.zeros((2, 2)))
    td = xsf_tda_down.XSF_TDA_down.__new__(xsf_tda_down.XSF_TDA_down)
    td.nc, td.no, td.nv = 0, 1, 1
    td.method = 1
    td.collinear_samples = 24
    td.mcol_grad_shift = 1e-9
    td.mf = SimpleNamespace(_numint=SimpleNamespace(), grids=None, xc="LDA")
    td.mfxctype = object()
    td.hyb = 0.0
    td.alpha = 0.0
    td.omega = 0.0
    td.xctype = "LDA"
    td.ctx = SimpleNamespace(
        nc=1, no=1, nocc_a=1, nocc_b=1, nvir_b=1,
        orbo_a=np.zeros((1, 1)), orbv_b=np.zeros((1, 1)),
        mo_coeff=np.zeros((2, 1, 1)), mo_occ=np.zeros((2, 1)),
    )
    td.get_Amat_MCOL(24)
    assert calls == [1e-9]


def test_gpu_molecular_mcol_rejects_grad_shift(monkeypatch):
    import sys
    from importlib import import_module
    from XTDDFT.utils.hxc_part import (
        _cache_xc_kernel_sf_mc_gpu_mol, _gen_response_sf_mc_gpu_mol,
    )

    mf = SimpleNamespace(
        xc="blyp",
        _numint=SimpleNamespace(_xc_type=lambda _xc: "GGA"),
    )
    with pytest.raises(NotImplementedError, match="GPU molecular MCOL"):
        _cache_xc_kernel_sf_mc_gpu_mol(mf, None, None, 4, 1000, mcol_grad_shift=1e-9)
    with pytest.raises(NotImplementedError, match="GPU molecular MCOL"):
        _gen_response_sf_mc_gpu_mol(mf, None, None, 0, 4, 1000, mcol_grad_shift=1e-9)

    dummy_uhf_sf = SimpleNamespace(mcfun_eval_xc_adapter_sf=lambda *args, **kwargs: None)
    dummy_tdrks = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "gpu4pyscf", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "gpu4pyscf.grad", SimpleNamespace(tdrks=dummy_tdrks))
    monkeypatch.setitem(sys.modules, "gpu4pyscf.grad.tdrks", dummy_tdrks)
    monkeypatch.setitem(sys.modules, "gpu4pyscf.lib", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "gpu4pyscf.lib.cupy_helper", SimpleNamespace(contract=None))
    monkeypatch.setitem(sys.modules, "gpu4pyscf.tdscf", SimpleNamespace(_uhf_resp_sf=dummy_uhf_sf))
    monkeypatch.setitem(sys.modules, "gpu4pyscf.tdscf._uhf_resp_sf", dummy_uhf_sf)

    dummy_opt = SimpleNamespace(
        _sorted_mol=SimpleNamespace(ao_loc_nr=lambda: np.array([0, 1]), nbas=1),
        sort_orbitals=lambda arr, axis=None: arr,
    )
    for module_name in (
        "gradient_roks_sfd", "gradient_roks_sfu", "gradient_uks_sfd", "gradient_uks_sfu",
    ):
        mod = import_module("XTDDFT.XTDDFT.grad." + module_name)
        monkeypatch.setattr(mod, "is_gpu_mf", lambda _mf: True)
        monkeypatch.setattr(mod, "array_module", lambda _mf: np)
        coeffs = np.zeros((2, 1, 1))
        occs = np.zeros((2, 1))
        td_grad = SimpleNamespace(
            mol=dummy_opt._sorted_mol,
            base=SimpleNamespace(
                _scf=SimpleNamespace(
                    grids=None,
                    mo_coeff=coeffs,
                    mo_occ=occs,
                    _numint=SimpleNamespace(
                        _xc_type=lambda _xc: "GGA",
                        _init_xcfuns=lambda _xc, spin=1: [],
                        gdftopt=dummy_opt,
                    ),
                ),
                mo_coeff=coeffs,
                mo_occ=occs,
                collinear_samples=4,
                mcol_grad_shift=1e-9,
            ),
        )
        with pytest.raises(NotImplementedError, match="GPU molecular MCOL"):
            mod._contract_xc_kernel(td_grad, "blyp", np.zeros((1, 1)), with_vxc=False, with_kxc=False)
