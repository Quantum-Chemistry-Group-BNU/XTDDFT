"""Second local curvature as a Gram matrix of first density responses."""

import cupy as cp

from ....utils.ad_tools import pairwise_dot, sym
from .one_electron import grouped, pull_one
from .transition import local_kernels
from .xc import (
    density,
    expand_left,
    first_density,
    mul,
    part,
    prod_basis,
    project,
    transform,
)


def transverse_d(rho):
    return rho[..., ::4, :]


def reduce_features(op, sl, order, pairs, values=None):
    t = op.rho[:, :, sl]
    k, dk, *dd = values if values is not None else local_kernels(op, sl, order)
    left = cp.einsum("ijag,rig->rjag", dk, t)
    d = cp.stack([cp.einsum("jag,jg->ag", left[i], t[j]) for i, j in pairs])
    f = None
    if dd:
        p = cp.einsum("ijabg,rig->rjabg", dd[0], t)
        f = cp.stack([cp.einsum("jabg,jg->abg", p[i], t[j]) for i, j in pairs])
    return k, left, d, f


def potential(op, t, pairs):
    """Potential from the two transition densities and the Fock adjoint."""
    r = op.r
    grid = r.xc
    dm = r.c @ t @ r.c.T
    result = cp.zeros_like(dm)
    for sl, ao in grid.loop(1, 4096):
        rho = density(ao, dm).reshape(len(pairs), 8, -1)
        v = mul(grid.k[:, :, sl], rho)
        d = reduce_features(op, sl, 1, pairs)[2]
        if op.sc:
            v += d
        else:
            v[:, ::4] += d
        result += project(ao, v.reshape(len(pairs), 2, 4, -1))
    return r.c.T @ result @ r.c


class Basis:
    """Integrals weighted by the adjoints of rho, t and both transition densities."""

    def __init__(self, r, count):
        self.r = r
        self.v = cp.zeros((count, r.n, r.n))
        self.d = cp.zeros((count, 3, r.n, r.n))
        self.aa = cp.zeros((count, 3, 3, r.n, r.n))
        self.ab = cp.zeros_like(self.aa)

    def add(self, ao, w):
        n = self.r.n

        # 把密度及其三个梯度分量并入求和指标。
        def weighted(x):
            return prod_basis(x, w).reshape(len(w), -1, n)

        value = weighted(ao)
        self.v += ao[:4].reshape(-1, n).T @ value
        der = [part(ao, a) for a in range(3)]
        for j, right in enumerate(der):
            self.d[:, j] -= right.reshape(-1, n).T @ value
            grad = weighted(right)
            for i in range(j + 1):
                self.aa[:, i, j] += part(ao, i, j).reshape(-1, n).T @ value
                self.ab[:, i, j] += der[i].reshape(-1, n).T @ grad
            del grad

    def contract(self, dms):
        # 交换两个核中心时，AO 对的导数也要转置。
        for j in range(3):
            for i in range(j):
                self.aa[:, j, i] = self.aa[:, i, j]
                self.ab[:, j, i] = self.ab[:, i, j].swapaxes(-1, -2)
        c, u, mask = self.r.c, self.r.u, self.r.ao.mask
        z = cp.zeros((len(dms), self.r.p, self.r.p))
        for k in range(len(self.v)):
            weights = cp.stack([row[k] for row in dms])
            w = c @ weights @ c.T
            z += grouped(self.aa[k], self.ab[k], w, mask)
            dm = c.T @ expand_left(self.d[k], mask) @ c
            z += pull_one(u, c.T @ self.v[k] @ c, dm, weights)
        return z


def curvature(op, t, pairs):
    """Energy and NAC Lagrangian. Contract the fourth derivative at each grid block."""
    r = op.r
    g = r.xc
    c, u = r.c, r.u
    ns = 2 if op.sc else 1
    nb = len(pairs)
    base = Basis(r, nb * 2 + 2 + 2 * ns)
    mats = [transform(a, u, c) for a in t.reshape(-1, r.n, r.n)]
    z = cp.zeros((nb, r.p, r.p))
    for sl, ao in g.loop(3, 1536):
        v = g.v[:, sl]
        k = g.k[:, :, sl]
        if op.sc:
            kernels = g.evaluate(g.rho[:, sl], 4)
            k3 = kernels[3] * g.w[sl]
            tk, ld, d, f = reduce_features(op, sl, 2, pairs, [k, k3, kernels[4] * g.w[sl]])
        else:
            k3 = g.evaluate(g.rho[:, sl], 3)[3] * g.w[sl]
            tk, ld, d, f = reduce_features(op, sl, 2, pairs)
        rho1 = g.r1[:, :, sl]
        r1 = rho1 if op.sc else transverse_d(rho1)
        a = op.rho[:, :, sl]
        da = op.drho[:, :, :, sl]
        trho = density(ao, cp.stack([m for m, _ in mats])).reshape(nb, 8, -1)
        dt = cp.stack([first_density(ao, m, m1, g.mask) for m, m1 in mats], 1).reshape(r.p, nb, 8, -1)
        vr = mul(k, trho)
        vr[: sum(i == j for i, j in pairs)] += v
        vr[:, :: 1 if op.sc else 4] += d
        vt = mul(tk, a)
        if not op.sc:
            vt = cp.pad(vt, ((0, 0), (0, 3), (0, 0)))
        w = cp.concatenate((vr.reshape(nb * 2, 4, -1), v.reshape(2, 4, -1), vt.reshape(2 * ns, 4, -1)))
        base.add(ao, w)
        kr = mul(k, rho1)
        left = cp.einsum("rjag,pag->prjg", ld, r1)
        for m, (i, j) in enumerate(pairs):
            frr = cp.einsum("ijtG,tG->ijG", k3, trho[m])
            if i == j:
                frr += k
            step = 1 if op.sc else 4
            frr[::step, ::step] += f[m]
            z[m] += pairwise_dot(rho1, mul(frr, rho1))
            h = pairwise_dot(dt[:, m], kr)
            h += pairwise_dot(da[:, i], mul(tk, da[:, j]) + left[:, j])
            h += pairwise_dot(da[:, j], left[:, i])
            z[m] += sym(h)
    dm = 0.5 * sym(op.dm)
    dms = []
    for m, (i, j) in enumerate(pairs):
        row = [cp.zeros_like(c)] * (nb * 2)
        row[2 * m : 2 * m + 2] = r.dmo
        row.extend(t[m])
        row.extend([(int(l == i) * dm[j, s] + int(l == j) * dm[i, s]) for l in range(2) for s in range(ns)])
        dms.append(row)
    z += base.contract(dms)
    return z
