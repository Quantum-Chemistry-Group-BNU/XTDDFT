"""MO RI-JK and first response. The metric and all auxiliary centers move."""

import cupy as cp
import cupyx
from gpu4pyscf.df import int3c2e_bdiv

from ....utils.ad_tools import blocks, sym, transpose
from ..molecular.integrals import centers


def flat(x):
    return x.reshape(len(x), -1)


def reduce_k(left, right):
    # sum_P left[P,i,j] right[P,j,k]
    return flat(transpose(left).transpose(2, 0, 1)).dot(right.reshape(-1, right.shape[-1]))


def fields(b, t, occ):
    n = b.shape[-1]
    j = ((t.diagonal(axis1=-2, axis2=-1) @ occ.sum(0)) @ flat(b)).reshape(n, n)
    k = cp.stack([reduce_k(b[:, :, :o], t[:, :o]) for o in map(int, occ.sum(1).get())])
    return j, k


def release():
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


class RI:
    aux_e2 = staticmethod(int3c2e_bdiv.aux_e2)
    mixed_block_size = 24
    transition_block_size = 160

    def __init__(self, r):
        m, aux = r.mf.mol, r.mf.with_df.auxmol
        self.n = m.nao
        self.k = aux.nao
        self.o = r.o
        self.occ = r.occ
        self.c = r.c
        self.ao = r.ao.mask
        self.aux = cp.eye(m.natm)[:, centers(aux)]
        self.centers = [
            (slice(i, j), slice(a, b))
            for (_, _, i, j), (_, _, a, b) in zip(m.aoslice_by_atom(), aux.aoslice_by_atom())
        ]
        self.primary = m
        self.mol = aux
        self.v1 = int3c2e_bdiv.int2c2e_ip1(aux)
        with cupyx.errstate(linalg="raise"):
            self.whiten = cp.linalg.inv(cp.linalg.cholesky(int3c2e_bdiv.int2c2e(aux)))
        b = self.aux_e2(m, aux).transpose(2, 0, 1)
        b = r.c.T @ b @ r.c
        self.b = b = cp.ascontiguousarray(b)
        bt = self.whiten @ flat(b)
        self.t = (self.whiten.T @ bt).reshape(b.shape)

    @property
    def triangle(self):
        from .int3c2e import setup

        return setup(self, True)

    def first_integral(self, axis, *, overwrite=False):
        """The caller may whiten the AO derivative in place only with overwrite=True."""
        from .int3c2e import first

        return first(self, axis)

    def curvature(self, ref, weights):
        from .ri_derivatives import curvature

        return curvature(ref, weights)

    def axis(self, axis):
        """AO-row derivative E and the auxiliary-center term G for one Cartesian axis."""
        e = self.first_integral(axis)
        g = (self.v1[axis] @ flat(self.t)).reshape(self.t.shape)
        for s in blocks(self.k, 96):
            g[s] += sym(self.c.T @ e[s])
        return e, g

    def first_fock(self, u, occupied=False):
        """Split V' across both legs. Only the occupied rows of the exchange leg are needed."""
        o, n = self.o, self.n
        b, t, c = self.b, self.t, self.c
        p = len(u)
        rows = slice(o if occupied else n)
        j = cp.empty((p, o if occupied else n, n))
        k = cp.empty((p, 2, o if occupied else n, n))
        occ = self.occ.sum(0)[:o]
        nc = int(self.occ[1].sum())
        to = cp.ascontiguousarray(t[:, :o])
        jt = to.diagonal(axis1=1, axis2=2) @ occ
        j0 = (jt @ flat(b)).reshape(n, n)
        for axis in range(3):
            e, g = self.axis(axis)
            je = (jt @ flat(e)).reshape(n, n)
            for atom, (i, q) in enumerate(self.centers):
                a = 3 * atom + axis
                ua = u[a]
                # X = B' + M_A V_ip T. Then d(B.T V^-1 B) = X.T T + T.T X.
                x = ua[:, :o].T @ b
                x += b[:, :o] @ ua
                x -= c[i, :o].T @ e[:, i]
                x -= transpose(c[i].T @ e[:, i, :o])
                x[q] += g[q, :o]
                charge = x.diagonal(axis1=1, axis2=2) @ occ
                jc = charge @ flat(t) + jt[q] @ flat(g[q])
                j[a] = (jc.reshape(n, n) + sym(j0 @ ua - c[i].T @ je[i]))[rows]
                ka = sym(reduce_k(transpose(x), to))
                ko = sym(reduce_k(transpose(x[:, nc:]), to[:, nc:]))
                k[a, 0] = ka[rows]
                k[a, 1] = (ka - ko)[rows]
                del x
            del e, g
        return j, k

    def rect(self, i, j, start):
        """J(ia,jb), K(ia,jb) and the permuted exchange K(ia,bj)."""
        b, t = self.b, self.t
        nv = self.n - start
        lhs = b[:, i, start:]
        rhs = t[:, j, start:]
        shape = (lhs.shape[1], nv, rhs.shape[1], nv)
        eri = (flat(lhs).T @ flat(rhs)).reshape(shape)
        exchange = flat(b[:, i, j]).T @ flat(t[:, start:, start:])
        k = exchange.reshape(shape[0], shape[2], nv, nv).transpose(0, 2, 1, 3)
        return eri, k, eri.transpose(0, 3, 2, 1)

    def rotation(self, r, out):
        """Projected orbital Hessian. Columns are (occupied,particle) pairs."""
        c = r.nc
        length = r.n - c
        rows = r.hole * length + r.part - c
        w = r.wspin
        for sl in blocks(r.o, 4):
            pos = cp.flatnonzero((r.hole >= sl.start) & (r.hole < sl.stop))
            left = rows[pos] - sl.start * length
            j, k, kt = self.rect(sl, slice(r.o), c)

            def take(x, left=left):
                return x.reshape(-1, r.o * length)[left[:, None], rows]

            t = 2 * w[pos].sum(1)[:, None] * w.sum(1) * take(j)
            t -= r.hyb * (w[pos] @ w.T) * (take(k) + take(kt))
            i, a = r.hole[pos, None], r.part[pos, None]
            h, b = r.hole, r.part
            for s, f in enumerate(r.f):
                v = f[a, b] * (i == h) - f[a, h] * (i == b) - f[h, i] * (a == b) + f[b, i] * (a == h)
                t += v * w[pos, s, None]
            out[pos] += t
            del j, k, kt, t
        return out
