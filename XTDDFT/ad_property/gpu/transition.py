"""First derivatives of the AO response fields at fixed eigenvectors."""

import cupy as cp

from ....utils.ad_tools import blocks, sym, transpose
from ..molecular.grid import _orbitals
from .linalg import addmm
from .ri import flat, release
from .xc import center, density, expand_left, first_density, mul, project, transform


def transition_dms(op, x):
    r = op.r
    identity = cp.broadcast_to(cp.eye(r.n), (2, r.n, r.n))
    return cp.stack([h @ z @ p.T for z, h, p in _orbitals(op.td, identity, x)], axis=1)


def local_kernels(op, sl, order):
    grid = op.r.xc
    if op.sc:
        kg = grid.evaluate(grid.rho[:, sl], 2 + order)[2:]
        return [g * grid.w[sl] for g in kg]
    return grid.alda(sl, order)


def xc_first(op, save_curvature):
    r = op.r
    g = r.xc
    p, n, c = r.p, r.n, r.c
    ns = 2 if op.sc else 1
    nf = 4 * ns if op.sc else 1
    components = nf // ns
    dm = 0.5 * sym(op.dm.reshape(-1, n, n))
    mats = [transform(d, r.u, c) for d in dm]
    f = cp.zeros_like(dm)
    df = cp.zeros((p, *dm.shape))
    dc = cp.zeros((len(dm), 3, n, n))
    # 二阶求导只需保留目标根的跃迁密度及其导数。
    if save_curvature:
        op.rho = cp.empty((2, nf, g.ng))
        op.drho = cp.empty((p, 2, nf, g.ng))
    for sl, ao in g.loop(2):
        k, dk = local_kernels(op, sl, 1)
        t = density(ao[:components], cp.stack([d for d, _ in mats])).reshape(2, nf, -1)
        dt = cp.stack([first_density(ao, d, dd, g.mask, components) for d, dd in mats], axis=1).reshape(
            p, 2, nf, -1
        )
        if save_curvature:
            op.rho[:, :, sl] = t
            op.drho[:, :, :, sl] = dt
        s1 = g.r1[:, :, sl] if op.sc else g.r1[:, ::4, sl]
        v = mul(k, t)
        dv = mul(k, dt)
        z = cp.einsum("ijtg,rjg->ritg", dk, t)
        dv += cp.einsum("ritg,atg->arig", z, s1)
        if not op.sc:
            v = cp.pad(v, ((0, 0), (0, 3), (0, 0)))
        v = v.reshape(len(dm), 4, -1)
        f += project(ao, v)
        dc += center(ao, v)
        dv = dv.reshape(p, len(dm), components, -1)
        for s in blocks(p, 8):
            df[s] += project(ao, dv[s])
    del mats, ao, dt, dv, z
    release()
    f = c.T @ f @ c
    for atoms in blocks(len(g.mask), 4):
        s = slice(3 * atoms.start, 3 * atoms.stop)
        df[s] += expand_left(dc, g.mask[atoms]).swapaxes(0, 1)
        df[s] = c.T @ df[s] @ c + sym(f @ r.u[s, None])
    return f.reshape(op.dm.shape), df.reshape(p, *op.dm.shape)


def channels(op):
    """Exchange and Coulomb density blocks in the order used by the generated program."""
    r = op.r
    c, o = r.nc, r.o
    d = op.dm[:, :, :o, c:]
    if op.sc:
        return d.swapaxes(0, 1), d.sum(1)[None]
    if not op.down:
        return d.swapaxes(0, 1), None
    k = cp.zeros((4, *d[:, 0].shape))
    k[0, :, :c, o - c :] = d[:, 0, :c, o - c :]
    k[1, :, :c, : o - c] = d[:, 0, :c, : o - c]
    k[2, :, c:, o - c :] = d[:, 0, c:, o - c :]
    k[3, :, c:, : o - c] = d[:, 0, c:, : o - c]
    return k, k[1:3]


def transition_ri(op, axis):
    """Precontract the unchanged exchange leg with all transitions in one panel."""
    r = op.r
    ri, o, c = r.ri, r.o, r.nc
    v = r.n - c
    dk, dj = channels(op)
    m = 2 * len(dk)
    ks = cp.zeros((len(ri.centers), *dk.shape))
    js = cp.zeros((len(ri.centers), *dj.shape)) if dj is not None else None
    ip = ri.first_integral(axis)
    for s in blocks(ri.k, ri.transition_block_size):
        t = ri.t[s]
        b = len(t)
        # P = T_oo D, Q = D T_vv. Each derivative is a pair of rectangular GEMMs.
        left = t[:, :o, :o] @ dk.reshape(m, o, v).swapaxes(0, 1).reshape(o, m * v)
        left = left.reshape(b, o, m, v).transpose(2, 1, 0, 3).reshape(m * o, b * v)
        right = dk.reshape(m * o, v) @ t[:, c:, c:]
        right = right.reshape(b, m, o, v).transpose(0, 2, 1, 3).reshape(b * o, m * v)
        if dj is not None:
            ti = cp.ascontiguousarray(flat(t[:, :o, c:]))
            j0 = dj.reshape(-1, o * v) @ ti.T
        e = ip[s]
        g = sym(r.c.T @ e)
        g += (ri.v1[axis, s] @ flat(ri.t)).reshape(g.shape)
        # 合并第一个 MO 指标和辅助基指标，每个原子只需一次矩阵乘法。
        panel = ri.b[s].swapaxes(0, 1).reshape(-1, r.n)
        ipanel = flat(e.swapaxes(0, 1))
        for atom, (i, aux) in enumerate(ri.centers):
            a = 3 * atom + axis
            y = (panel @ r.u[a]).reshape(r.n, b, r.n)
            addmm(flat(y), -r.c[i].T, ipanel[i])
            low, high = max(s.start, aux.start), min(s.stop, aux.stop)
            if high > low:
                q = slice(low - s.start, high - s.start)
                y[:, q] += 0.5 * g[q].swapaxes(0, 1)
            xo = flat(y[:o, :, :o] + y.T[:o, :, :o])
            xv = flat(y[c:, :, c:] + y.T[c:, :, c:])
            z = (left @ xv.T).reshape(m, o, v)
            z += (xo @ right).reshape(o, m, v).swapaxes(0, 1)
            ks[atom] += z.reshape(dk.shape)
            if dj is not None:
                xi = flat(y[:o, :, c:].swapaxes(0, 1) + y.T[:o, :, c:].swapaxes(0, 1))
                dw = dj.reshape(-1, o * v) @ xi.T
                js[atom] += (j0 @ xi + dw @ ti).reshape(dj.shape)
                del xi
            del y, xo, xv, z
        del left, right, e, g, panel, ipanel
    return ks, js


def operator_first(op, *, save_curvature):
    r = op.r
    op.dm = transition_dms(op, op.x)
    # 先完成 RI 分块收缩，再保存格点上的密度响应。
    tiles = []
    for axis in range(3):
        tiles.append(transition_ri(op, axis))
    release()
    op.vxc, dv = xc_first(op, save_curvature)
    release()
    out = cp.empty((r.p, 2, op.dim))
    for axis, (ks, js) in enumerate(tiles):
        for atom, k in enumerate(ks):
            a = 3 * atom + axis
            v = dv[a].swapaxes(0, 1)
            extra = ()
            if op.sc:
                v[:, :, : r.o, r.nc :] += js[atom] - r.hyb * k
                v = transpose(v)
            else:
                v = v[0]
                v[:, : r.o, r.nc :] -= r.hyb * k.sum(0)
                if op.down:
                    fields = cp.zeros((6, 2, r.n, r.n))
                    fields[:2, :, : r.o, r.nc :] = js[atom]
                    fields[2:, :, : r.o, r.nc :] = k
                    extra = tuple(fields)
            out[a] = op.apply(op.x, r.f1[a], r.hf1[a], v, *op.settings, *extra)[0]
    return out
