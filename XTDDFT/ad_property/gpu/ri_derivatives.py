"""Stream the whitened RI response in auxiliary blocks. No direction-sized host arrays."""

import cupy as cp

from ....utils.ad_tools import blocks, pairwise_dot, sym, transpose
from .int3c2e import second
from .one_electron import grouped
from .ri import flat, reduce_k, release


def explicit(ri, weights):
    """Second AO and metric integrals, plus the coefficient of the first AO integral."""
    c2 = []
    derivatives = []
    vv = cp.empty((9, ri.k, ri.k))
    for lo, hi, i, j in ri.mol.aoslice_by_atom():
        shells = (lo, hi, 0, ri.mol.nbas)
        vv[:, i:j] = cp.asarray(ri.mol.intor("int2c2e_ipip1", shls_slice=shells))
    vv = vv.reshape(3, 3, ri.k, ri.k)
    for item in weights:
        w = cp.empty_like(ri.b)
        for s in blocks(ri.k, 96):
            w[s] = item.aux_weight(ri.t[s])
        g = -0.25 * sym(flat(w) @ flat(ri.t).T)
        e = second(ri, w)
        e += grouped(vv, -vv, g[None], ri.aux)[0]
        c2.append(e)
        derivatives.append(w)
    return cp.stack(c2), derivatives


def moving_orbitals(r, w):
    """Contract [explicit B' + B U/2] W prior to forming any nuclear pairs."""
    ri, n, p, c = r.ri, r.n, r.p, r.c
    h = cp.zeros((len(w), p, n, n))
    for s in blocks(ri.k, 128):
        b = cp.ascontiguousarray(ri.b[s].swapaxes(0, 1))
        for sl in blocks(p, 4):
            bu = (b.reshape(-1, n) @ r.u[sl]).reshape(-1, n, b.size // n)
            for m, g in enumerate(w):
                h[m, sl] += 0.5 * (bu @ g[s].reshape(-1, n))
            del bu
        del b
    release()
    for axis in range(3):
        e = ri.first_integral(axis)
        for m, g in enumerate(w):
            ew = sum(reduce_k(e[s], g[s]) for s in blocks(ri.k, 128))
            for atom, (i, q) in enumerate(ri.centers):
                # 分别累积辅助基中心和两个 AO 中心的贡献。
                f = reduce_k(sym(c.T @ e[q]), g[q])
                f -= c[i].T @ ew[i]
                f -= reduce_k(transpose(e[:, i]), c[i] @ g)
                h[m, 3 * atom + axis] += f
        del e
    return cp.stack([sym(2 * pairwise_dot(x, r.u)) for x in h])


def mixed(r, weights):
    """For Z = L^-1(B' - V' T), retain occupied rows, transition pairs and J scalars."""
    ri, n, p, o, c = r.ri, r.n, r.p, r.o, r.c
    w = ri.whiten
    terms = [g.terms() for g in weights]
    js = cp.stack([d.ravel() for j, _ in terms for pair in j for d in pair])
    nc = r.nc
    nrow = o * n
    length = nrow + len(weights) * o * o + len(js)
    # XSF 的四个右侧分块之和为完整跃迁密度，可合并公共交换系数并跳过结构零。
    products = []
    for item in weights:
        if len(item.k) == 5:
            (common, right), *pairs = item.k
            if not cp.array_equal(right, sum(b for _, b in pairs)):
                raise RuntimeError("XSF exchange blocks do not reconstruct the transition density")
            sub = [
                (slice(nc), slice(o, n)),
                (slice(nc), slice(nc, o)),
                (slice(nc, o), slice(o, n)),
                (slice(nc, o), slice(nc, o)),
            ]
            for (_, b), (rows, cols) in zip(pairs, sub):
                if int(cp.count_nonzero(b)) != int(cp.count_nonzero(b[rows, cols])):
                    raise RuntimeError("Unexpected entries outside the XSF exchange block")
            terms_k = [(a + common, b, rows, cols) for (a, b), (rows, cols) in zip(pairs, sub)]
        else:
            terms_k = [(a, b, slice(o), slice(nc, n)) for a, b in item.k]
        if any(cp.any(a[:, :nc]) or cp.any(b[:, :nc]) for a, b, _, _ in terms_k):
            raise RuntimeError("Exchange terms have support in the closed-orbital columns")
        products.append(
            [
                (
                    cp.ascontiguousarray(a[:, nc:]),
                    cp.ascontiguousarray(b[rows, cols]),
                    rows,
                    cols,
                )
                for a, b, rows, cols in terms_k
            ]
        )

    def project(x):
        x = x.reshape(-1, n, n)
        z = cp.empty((len(x), length))
        z[:, :nrow] = flat(x[:, :o])
        for m, parts in enumerate(products):
            i = nrow + m * o * o
            target = z[:, i : i + o * o].reshape(-1, o, o)
            target.fill(0)
            for a, b, rows, cols in parts:
                sub = x[:, nc:, cols]
                target[:, :, rows] += a @ (sub @ b.T) if len(b) <= o - nc else (a @ sub) @ b.T
        z[:, -len(js) :] = flat(x) @ js.T
        return z

    # AO 梯度的中心标记只作用于第一个 MO 指标。
    # Y_a = sym(B U_a - C_A.T E_A) + M_A G - V_ip M_A T, M_A selects auxiliary A.
    tp = cp.empty((ri.k, length))
    for s in blocks(ri.k, 128):
        tp[s] = project(ri.t[s])
    gp = cp.empty((3, ri.k, length))
    we = []
    for axis in range(3):
        e = ri.first_integral(axis, overwrite=True)
        for s in blocks(ri.k, 128):
            g = sym(c.T @ e[s])
            g += (ri.v1[axis, s] @ flat(ri.t)).reshape(g.shape)
            gp[axis, s] = project(g)
            del g
        # W 是下三角阵，自底向上覆盖输入以保留尚未使用的行。
        for s in reversed(list(blocks(ri.k, 128))):
            flat(e)[s] = w[s, : s.stop] @ flat(e[: s.stop])
        we.append(e)
        del e
    wv = w @ ri.v1
    release()
    h = cp.zeros((len(weights), p, p))
    for s in blocks(ri.k, ri.mixed_block_size):
        b = (w[s] @ flat(ri.b)).reshape(-1, n, n)
        k = len(b)
        z = cp.empty((p, k, length))
        for atom, (i, q) in enumerate(ri.centers):
            u = slice(3 * atom, 3 * atom + 3)
            f = b @ r.u[u, None]
            f -= c[i].T @ cp.stack([x[s, i] for x in we])
            z[u] = project(sym(f)).reshape(3, k, length)
            z[u] += w[s, q] @ gp[:, q]
            z[u] -= wv[:, s, q] @ tp[q]
            del f
        a = z[:, :, :nrow].reshape(p, k, o, n)
        occ = cp.ascontiguousarray(a[:, :, :, :o])
        j0 = length - len(js)
        for m, (j, wt) in enumerate(terms):
            # 先取闭壳层公共行，再取仅含 α 电子的开壳层行。
            for row, mat in ((slice(nc), wt.sum(0)), (slice(nc, o), wt[0])):
                t = cp.ascontiguousarray(a[:, :, row])
                h[m] += pairwise_dot((t.reshape(-1, n) @ mat).reshape(t.shape), t)
                del t
            off = nrow + m * o * o
            h[m] += pairwise_dot(occ, z[:, :, off : off + o * o])
            q = z[:, :, j0 : j0 + 2 * len(j)]
            h[m] += pairwise_dot(q[:, :, 0::2], q[:, :, 1::2])
            j0 += 2 * len(j)
        del z, a, occ, b, q
    if not cp.isfinite(h).all():
        raise RuntimeError("Non-finite RI curvature")
    return sym(h)


def curvature(r, weights):
    release()
    z, w = explicit(r.ri, weights)
    z += moving_orbitals(r, w)
    del w
    release()
    z += mixed(r, weights)
    return z
