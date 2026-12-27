"""Second derivatives at a fixed grid, sharing the requested state-pair contractions."""

import cupy as cp

from ....utils.ad_tools import check_residual, pairwise_dot, transpose
from . import ri_derivatives, xc_derivatives
from .adjoint import relaxed


def frozen(op, pairs, gamma_gap, *, last):
    """Contract the Lagrangians at fixed TDA amplitudes. Diagonal pairs come first."""
    r = op.r
    weights, metric = relaxed(op, pairs, gamma_gap)
    charge = cp.stack([w.charge for w in weights])
    h = r.ao.second(r.u, charge, metric, sum(w.diagonal for w in weights))
    h += xc_derivatives.curvature(op, cp.stack([w.t for w in weights]), pairs)
    if last:
        del op.rho, op.drho
    h += ri_derivatives.curvature(r, weights)
    check_residual(h - transpose(h), 1e-9, "fixed-amplitude curvature symmetry")
    return h


def curvature(op, roots, gamma_gap, pair_batch):
    """Return the requested energy Hessians and the derivative of X₁ᵀ A' X₂."""
    diagonal = tuple((i, i) for i in roots)
    off_diagonal = ((0, 1),) if gamma_gap is not None else ()
    groups = (diagonal + off_diagonal,)
    if not pair_batch and diagonal and off_diagonal:
        groups = (diagonal, off_diagonal)

    hessian = numerator = None
    for pairs in groups:
        correction = gamma_gap if (0, 1) in pairs else None
        fixed = frozen(op, pairs, correction, last=pairs == groups[-1])
        for value, (i, j) in zip(fixed, pairs):
            if i == j:
                value += 2 * pairwise_dot(op.ax[:, i], op.dx[:, i])
            else:
                value += pairwise_dot(op.ax[:, i], op.dx[:, j]) + pairwise_dot(op.ax[:, j], op.dx[:, i])
                numerator = value
        if diagonal and pairs != off_diagonal:
            hessian = fixed[:len(roots)]
            check_residual(hessian - transpose(hessian), 1e-9, "Hessian symmetry")
    return hessian, numerator


def nac(op, d, gamma, dgamma, use_etfs):
    """Separate the MO connection from the amplitude term and its energy denominator."""
    gap = d.omega[1] - d.omega[0]
    connection, derivative = op.r.ao.connection(op.r.u, gamma, dgamma, use_etfs)
    amplitude = d.t[:, 0, 1] / gap
    value = (connection + amplitude).reshape(-1, 3)
    if derivative is not None:
        derivative -= amplitude[:, None] * (d.dw[1] - d.dw[0]) / gap
    return value, derivative
