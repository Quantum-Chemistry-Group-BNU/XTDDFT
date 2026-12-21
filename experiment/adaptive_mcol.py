"""Fixed-size local spin quadrature for unregularized GGA spin-flip MCOL.

The template targets B88/LYP. Each spatial point gets its own segment
boundaries, with 70 Gauss-Legendre panels including zero-width padding.
This CPU experiment is opt-in and does not change the XTDDFT solver.
"""

from functools import lru_cache
from numbers import Integral

import numpy as np


@lru_cache(maxsize=8)
def _unit_rule(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


def spin_grid(a, b, order=16, *, paired=False):
    """Return t and weights of shape (ngrids, 70*order), normalized per row.

    Each row contains density followed by Cartesian gradient components.
    Put the lower density in b. For a single B88 channel integrate
    b + t*(a-b) on [0,1]. For a spin-symmetric kernel that evaluates both
    channels together, use paired=True to integrate on [0,1/2] with measure
    2 dt. Discard zero-weight padding before evaluating singular kernels.
    """
    if isinstance(order, bool) or not isinstance(order, Integral) or order < 1:
        raise ValueError("order must be a positive integer")
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] < 2:
        raise ValueError("expected two (ngrids, 1+ndim) arrays")
    if not (np.isfinite(a).all() and np.isfinite(b).all()
            and (a[:, 0] >= b[:, 0]).all() and (b[:, 0] >= 0).all()):
        raise ValueError("require finite fields with rho_a >= rho_b >= 0")

    dg = a[:, 1:] - b[:, 1:]
    d2 = (dg * dg).sum(axis=1)
    dot = (b[:, 1:] * dg).sum(axis=1)
    t0 = np.divide(-dot, d2, out=np.zeros_like(dot), where=d2 > 0).clip(0, 1)
    p = b[:, 0] + t0 * (a[:, 0] - b[:, 0])
    q = np.linalg.norm(b[:, 1:] + t0[:, None] * dg, axis=1)
    width = np.maximum(np.maximum(q, p ** (4/3)), 1e-30)
    h = np.divide(width, np.sqrt(d2), out=np.ones_like(q), where=d2 > 0)

    # shortcut: for h below 5**(-23), check convergence with additional shells.
    offset = np.minimum(h, 1)[:, None] * 5.0 ** np.arange(24)
    base = np.r_[0., .5, 1., 10.0 ** -np.arange(1, 17)]
    drho = a[:, :1] - b[:, :1]
    cut = np.divide(np.array([1e-18, 1e-14]) - b[:, :1], drho,
                    out=np.zeros((len(a), 2)), where=drho > 0)
    center = t0[:, None]
    edges = np.concatenate((np.broadcast_to(base, (len(a), len(base))),
                            cut, 1 - cut[:, 1:], center,
                            center - offset, center + offset), axis=1).clip(0, 1)
    if paired:
        # Reflect boundaries before quadrature so both channels resolve the peak.
        edges = np.minimum(edges, 1 - edges)
    edges.sort(axis=1)
    x, w = _unit_rule(order)
    length = np.diff(edges, axis=1)[:, :, None]
    nodes = edges[:, :-1, None] + length * x
    weights = length * (2 * w if paired else w)
    return nodes.reshape(len(a), 70 * order), weights.reshape(len(a), 70 * order)


def eval_xc_eff_sf(xc_code, rho, deriv=3, *, order=16, block_size=16):
    """Evaluate the transverse GGA kernel with the mcfun spin-flip conventions.

    rho has shape (2,4,ngrids) in total/spin coordinates (n, m_z).
    Returns (None, None, fxc, kxc), with shapes (4,4,N) and (4,4,2,4,N).
    For deriv=2 the last slot is zero, as in mcfun.eval_xc_eff_sf.
    The installed PySCF Libxc density thresholds are left unchanged.
    """
    from pyscf.dft import numint, xc_deriv

    if deriv not in (2, 3):
        raise ValueError("deriv must be 2 or 3")
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    rho = np.asarray(rho)
    if rho.ndim != 3 or rho.shape[:2] != (2, 4) or np.iscomplexobj(rho):
        raise ValueError("expected real (n, m_z) fields of shape (2, 4, ngrids)")
    ni = numint.NumInt()
    if ni._xc_type(xc_code) != "GGA":
        raise ValueError("only GGA functionals are supported")
    size = rho.shape[-1]
    fxc = np.zeros((4, 4, size))
    kxc = np.zeros((4, 4, 2, 4, size))
    for start in range(0, size, block_size):
        n, m = rho[:, :, start:start + block_size].astype(float, copy=False)
        sign = np.where(m[0] < 0, -1., 1.)
        delta = (sign * m).T
        a, b = (n.T + delta) / 2, (n.T - delta) / 2
        t, w = spin_grid(a, b, order, paired=True)
        row, col = np.nonzero(w)
        u = t[row, col]
        weight = w[row, col]
        shift = u[:, None] * delta[row]
        ab = np.stack((a[row] - shift, b[row] + shift)).transpose(0, 2, 1)
        values = ni.eval_xc_eff(xc_code, ab, deriv=deriv, xctype="GGA", spin=1)
        first = np.r_[0, np.cumsum(np.count_nonzero(w, axis=1))[:-1]]
        target = slice(start, start + len(first))
        f = xc_deriv.ud2ts(values[2])[1, :, 1]
        fxc[..., target] = np.add.reduceat(f * weight, first, axis=-1)
        if deriv == 3:
            # Differentiate at fixed projection s. Only the m_z leg carries s.
            s = sign[row] * (1 - 2 * u)
            k = xc_deriv.ud2ts(values[3])[1, :, 1]
            k[:, :, 1] *= s
            kxc[..., target] = np.add.reduceat(k * weight, first, axis=-1)
    return None, None, fxc, kxc
