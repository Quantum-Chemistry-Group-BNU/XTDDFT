"""Projected XSF-TDA-down derivatives for the Hartree–Fock limit."""

from ..autodiff.emit import compile_module
from .response import derivatives as hf_derivatives

__all__ = ["compile_hf", "hf_derivatives"]


def compile_hf(td, filename=None):
    """Compile the XSF Hartree-Fock Lagrangian, including Hessian-vector products."""
    from ..molecular.layout import layout
    from .generate import source

    kind, nc, no, nv, sa, remove = layout(td)
    if kind != "down" or sa != 3:
        raise ValueError("Expected XSF_TDA_down with SA=3")
    return compile_module(source(nc, no, nv, remove), filename)
