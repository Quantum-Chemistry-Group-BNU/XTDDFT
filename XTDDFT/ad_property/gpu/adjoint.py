"""Frozen-amplitude Lagrangians for two diagonal and one off-diagonal response."""

import cupy as cp

from ....utils.ad_tools import blocks, check_residual, sym, transpose
from .ri import flat, reduce_k
from .xc_derivatives import potential


class Weights:
    """A pair of matrices denotes a scalar J or K contraction in the moving MO basis."""

    def __init__(self, op, a, b):
        self.r = op.r
        r = op.r
        self.diagonal = int(a == b)
        self.t, h, l, v, *parts = op.pair.weights(op.x[a : a + 1], op.x[b : b + 1], *op.settings)
        self.h = cp.stack((-0.5 * h, 0.5 * h)) if op.sc else h
        self.j = []
        self.k = []
        if op.sc:
            l, v = transpose(l), transpose(v)
            self.j.append((l.sum(0), v.sum(0)))
        else:
            l, v = l[None], v[None]
        check_residual(l - op.dm[a], 1.0e-12, "left transition")
        check_residual(v - op.dm[b], 1.0e-12, "right transition")
        self.k.extend((-r.hyb * m, n) for m, n in zip(l, v))
        if parts:
            j, k = parts
            self.j.extend(zip(j[::2], j[1::2]))
            self.k.extend(zip(k[::2], k[1::2]))
        # ΔA 的四个子块在 K 的反向收缩中都只用到空穴行。
        for m, n in self.k:
            check_residual(m[r.o :], 1.0e-13, "exchange hole support")
            check_residual(n[r.o :], 1.0e-13, "exchange hole support")
        self.j = [(0.5 * sym(m), 0.5 * sym(n)) for m, n in self.j]
        self.k = [(m[: r.o], n[: r.o]) for m, n in self.k]
        self.transition = (op.vxc[a] @ (0.5 * sym(v)) + op.vxc[b] @ (0.5 * sym(l))).sum(0)

    @property
    def charge(self):
        return (self.diagonal * self.r.dmo + self.t + self.h).sum(0)

    def terms(self):
        d = self.r.dmo
        w = self.t + 0.5 * self.diagonal * d
        j = [(d.sum(0), (w + self.h).sum(0)), *self.j]
        return j, -self.r.hyb * w - self.h

    def aux_weight(self, t):
        """W = dL/dB at fixed metric, also used for dL/dV = -W T^T/2."""
        js, ks = self.terms()
        r = self.r
        o = r.o
        g = cp.zeros_like(t)
        for x, y in js:
            fg = flat(g)
            fg += (flat(t) @ x.ravel())[:, None] * y.ravel()
            fg += (flat(t) @ y.ravel())[:, None] * x.ravel()
        for nocc, y in zip((o, r.nc), ks):
            k = t[:, :nocc] @ y
            g[:, :nocc] += k
            g[:, :, :nocc] += transpose(k)
        for x, y in self.k:
            g[:, :o, :o] += 0.5 * sym(x @ t @ y.T)
            g += 0.5 * sym(x.T @ t[:, :o, :o] @ y)
        return g

    def q(self, pot):
        r = self.r
        q = r.ao.hm @ self.charge + self.transition
        q += (r.xc.f @ (self.t + self.diagonal * r.dmo) + pot @ r.dmo).sum(0)
        for sl in blocks(r.ri.k, 96):
            q += reduce_k(r.ri.b[sl], self.aux_weight(r.ri.t[sl]))
        return 2 * q


def relaxed(op, pairs, gamma_gap):
    r = op.r
    weights = [Weights(op, i, j) for i, j in pairs]

    def gradient():
        t = cp.stack([x.t for x in weights])
        pot = potential(op, t, pairs)
        q = cp.stack([x.q(v) for x, v in zip(weights, pot)])
        if gamma_gap is not None:
            q[pairs.index((0, 1))] += gamma_gap
        skew = q[:, r.hole, r.part] - q[:, r.part, r.hole]
        return skew, q

    rhs, q = gradient()
    z = r.jacobian(rhs)
    for item, row in zip(weights, z):
        zz = 0.5 * row * r.wspin.T
        item.t[:, r.hole, r.part] += zz
        item.t[:, r.part, r.hole] += zz
    err, q = gradient()
    check_residual(err, 1.0e-9, "relaxed orbital derivative")
    return weights, -0.25 * sym(q)
