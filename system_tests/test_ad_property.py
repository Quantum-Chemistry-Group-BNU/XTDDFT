"""Regression tests for the static tensor compiler and molecular property API."""

import runpy
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto
from XTDDFT.XTDDFT import ad_property
from XTDDFT.XTDDFT.ad_property import (
    Accumulator,
    Tensor,
    autodiff,
    einsum,
    gpu_derivatives,
    hf,
    jvp,
    variable,
    vjp,
    zeros,
)
from XTDDFT.XTDDFT.ad_property.autodiff.emit import HEADER, function
from XTDDFT.XTDDFT.ad_property.molecular import (
    compile_hf,
    compile_pair,
    compile_program,
    hf_derivatives,
)
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down


def test_public_exports_share_implementations():
    """Existing callers and the new subpackages must use the same tensor types and solvers."""
    for name in autodiff.__all__:
        assert getattr(ad_property, name) is getattr(autodiff, name)
    assert compile_hf is hf.compile_hf
    assert hf_derivatives is hf.hf_derivatives


def test_errors_and_dead_code():
    a = variable("a", (3, 2))
    b = variable("b", (2,))
    with pytest.raises(ValueError):
        a @ variable("x", (1,))
    with pytest.raises(TypeError):
        bool(a == b)
    with pytest.raises(TypeError):
        bool(Accumulator(a))
    with pytest.raises(ValueError):
        function("contract", (a,), {"a": a})
    with pytest.raises(ValueError):
        einsum("ii->", a)
    with pytest.raises(NotImplementedError):
        a[[1, 2]]
    with pytest.raises(NotImplementedError):
        a[:, 0] = 2
    with pytest.raises(TypeError):
        np.asarray(a)
    with pytest.raises(ValueError):
        vjp(a, (a,), b)
    with pytest.raises(NotImplementedError):
        jvp((Tensor("unknown", a.shape, (a,)),), {a: a})
    with pytest.raises(NotImplementedError):
        a.dot(variable("tensor", (1, 2, 3)))
    y = a.dot(b) + (a @ b) + zeros((3,))
    src = HEADER + function("f", (a, b), {"y": y})
    assert src.count("contract(") == 1
    namespace = {}
    exec(src, namespace)
    with pytest.raises(ValueError):
        namespace["f"](np.zeros((3, 2), dtype=complex), np.ones(2))
    with pytest.raises(ValueError):
        namespace["f"](np.zeros((2, 3)), np.ones(2))


def test_compiled_hf_and_molecular_derivatives(tmp_path, monkeypatch):
    """An exported program must reproduce both the full Hessian and its action."""
    mol = gto.M(atom="C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65", basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="HF").run(conv_tol=1e-13, conv_tol_grad=1e-11, max_cycle=200)
    td = XSF_TDA_down(mf, method=2, SA=3, davidson=False)
    td.kernel(nstates=3, remove=True, foo=0.4, fglobal=0.68)
    monkeypatch.chdir(tmp_path)
    ops = compile_hf(td)
    dense = td.analytic_derivatives(2, program=compile_program(td, 2))
    assert not list(tmp_path.iterdir())
    gradient, hessian = hf_derivatives(td, ops, states=(1, 2))
    np.testing.assert_allclose(gradient, dense.gradient, atol=1e-9, rtol=0)
    np.testing.assert_allclose(hessian, dense.hessian, atol=1e-9, rtol=0)
    direction = np.arange(9, dtype=float)
    _, hv = hf_derivatives(td, ops, states=(2, 1), vector=direction)
    np.testing.assert_allclose(hv, hessian[::-1] @ direction, atol=1e-9, rtol=0)
    compile_pair(td, "pair.py")
    program = SimpleNamespace(**runpy.run_path("pair.py"))
    np.testing.assert_allclose(td.analytic_nac(1, 2, program=program), dense.nac(1, 2)[0], atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match="GPU backend"):
        gpu_derivatives(td)
    with pytest.raises(ValueError, match="HVP"):
        hf_derivatives(td, ops, vector=direction[:-1])
