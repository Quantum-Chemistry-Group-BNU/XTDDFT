"""PBE0 fixed-grid derivatives. Contract the density variables before AO projection."""

from itertools import combinations_with_replacement as combos

import cupy as cp
import numpy as np
from gpu4pyscf.dft import numint

from ....utils.ad_tools import blocks, sym
from ..molecular.grid import Grid, _transverse
from .linalg import Panels, addmm, max_skew

idx = {ax: i for i, ax in enumerate(t for k in range(4) for t in combos(range(3), k))}


def part(ao, *axes):
    return ao[[idx[tuple(sorted(axes + t))] for t in ((), (0,), (1,), (2,))]]


def density(ao, dm):
    """Symmetric AO matrices to local density and gradient."""
    g, n = ao[0].shape
    prod = (ao[0] @ dm).reshape(-1, g, n)
    v = (ao[:4].swapaxes(0, 1) @ prod.transpose(1, 2, 0)).T
    v[..., 1:, :] *= 2
    return v.reshape(*dm.shape[:-2], -1, g)


def first_density(ao, m, dm, mask, nf=4):
    """All AO basis derivatives are reduced to atom labels before adding the MO response."""
    g = ao.shape[1]
    x = ao[:nf] @ m
    explicit = cp.empty((len(mask), 3, nf, g))
    for a in range(3):
        if nf == 1:
            row = ao[a + 1 : a + 2] * x
        else:
            row = part(ao, a) * x[0]
            row[1:] += ao[a + 1] * x[1:]
        explicit[:, a] = -2 * (row @ mask.T).transpose(2, 0, 1)
    out = explicit.reshape(-1, nf, g)
    for sl in blocks(len(dm), 16):
        out[sl] += density(ao[:nf], dm[sl])
    return out


def prod_basis(ao, w):
    """GGA bilinear form projected on its right leg."""
    v = w[..., None] * ao[0]
    v[..., 0, :, :] += sum(w[..., i, :, None] * ao[i] for i in range(1, 4))
    return v


def project(ao, w):
    """Project general local weights (batches,4,points) to AO matrices."""
    nf, g = w.shape[-2:]
    n = ao.shape[-1]
    weights = w.reshape(-1, nf, g).copy()
    weights[:, 0] *= 0.5
    v = weights.transpose(2, 0, 1) @ ao[:nf].swapaxes(0, 1)
    h = (ao[0].T @ v.reshape(g, -1)).reshape(n, -1, n)
    return sym(h.swapaxes(0, 1)).reshape(*w.shape[:-2], n, n)


def center(ao, w):
    n = ao.shape[-1]
    v = prod_basis(ao, w).reshape(*w.shape[:-2], -1, n)
    return -cp.stack([part(ao, a).reshape(-1, n).T @ v for a in range(3)], axis=-3)


def expand_left(d, mask):
    return sym((d[..., None, :, :, :] * mask[:, None, :, None]).reshape(*d.shape[:-3], -1, *d.shape[-2:]))


def transform(dm, u, c):
    return c @ dm @ c.T, c @ sym(u @ dm) @ c.T


def mul(kernel, v):
    return cp.einsum("ijg,...jg->...ig", kernel, v)


class XC:
    evaluate = Grid.evaluate
    nf = 4
    omega = None

    def __init__(self, r):
        try:
            from gpu4pyscf.dft.libxc4 import evaluate
        except ImportError as exc:
            raise ImportError(
                "gpu_derivatives requires GPU4PySCF with the CUDA Libxc fourth-order extension"
            ) from exc

        self._device_xc = evaluate
        mf = r.mf
        self.mol = mf.mol
        self.xc = mf.xc
        self.c = r.c
        self.mask = r.ao.mask
        self.opt = numint._GDFTOpt.from_mol(mf.mol)
        self.coords = cp.asarray(mf.grids.coords)
        self.w = cp.asarray(mf.grids.weights)
        self.ng = len(self.w)
        self.dm = r.c @ r.dmo @ r.c.T
        self.p = r.p
        self.rho = cp.empty((8, self.ng))
        self.v = cp.empty_like(self.rho)
        self.k = cp.empty((8, 8, self.ng))
        self.energy = cp.zeros(())
        self.f = cp.zeros_like(self.dm)
        self.center = cp.zeros((2, 3, r.n, r.n))
        for sl, ao in self.loop(2, 4096):
            rho = density(ao, self.dm).reshape(8, -1)
            self.rho[:, sl] = rho
            e, v, k = self.evaluate(rho, 2)
            w = self.w[sl]
            self.energy += (w * e * (rho[0] + rho[4])).sum()
            self.v[:, sl] = w * v
            self.k[:, :, sl] = w * k
            wv = (w * v).reshape(2, 4, -1)
            self.f += project(ao, wv)
            self.center += center(ao, wv)
        self.f = r.c.T @ self.f @ r.c

    def loop(self, order, size=2048):
        for sl in blocks(self.ng, size):
            a = numint.eval_ao(self.mol, self.coords[sl], deriv=order, gdftopt=self.opt)
            yield sl, cp.ascontiguousarray(a)

    def first(self, u, save=False):
        p, c = self.p, self.c
        f = expand_left(self.center, self.mask).swapaxes(0, 1)
        de = cp.zeros(p)
        # 占据数在随核移动的 MO 基底中固定。
        mo = cp.eye(len(c))
        occ = self.mol.nelec
        dm1 = [c @ sym(u @ (mo * (cp.arange(len(c)) < k))) @ c.T for k in occ]
        if save:
            self.r1 = cp.empty((p, 8, self.ng))
        for sl, ao in self.loop(2):
            r1 = cp.concatenate(
                [first_density(ao, d, ds, self.mask) for d, ds in zip(self.dm, dm1)],
                axis=1,
            )
            if save:
                self.r1[:, :, sl] = r1
            de += cp.einsum("aig,ig->a", r1, self.v[:, sl])
            v1 = mul(self.k[:, :, sl], r1).reshape(p, 2, 4, -1)
            for s in blocks(p, 12):
                f[s] += project(ao, v1[s])
        return de, sym(self.f @ u[:, None]) + c.T @ f @ c

    def alda(self, sl, order):
        return [self.w[sl] * t for t in _transverse(self, self.rho[:, sl], order, 0, 0.0)]

    def action(self, r, step):
        m = cp.zeros_like(r.dmo)
        m[:, r.hole, r.part] = step * r.wspin.T
        dm = self.c @ sym(m) @ self.c.T
        v = cp.zeros_like(dm)
        for sl, ao in self.loop(1, 8192):
            x = density(ao, dm).reshape(8, -1)
            v += project(ao, mul(self.k[:, :, sl], x).reshape(2, 4, -1))
        return r.pack(self.c.T @ v @ self.c)

    beta = None

    def save_spin(self, gram):
        """The RO orbital grid term is twice the sum of the active spin blocks."""
        o, c = self.mol.nelec
        v = len(self.c) - o
        cv = cp.arange(c * v).reshape(c, v)
        co = c * v + cp.arange(c * (o - c)).reshape(c, o - c)
        indices = cp.concatenate((co, cv), 1).ravel()
        self.beta = Panels(len(indices), [(None, len(indices))])
        for i, b in self.beta.data.items():
            b[:] = 0.5 * gram[indices[i : i + len(b), None], indices[i:]]

    def restore_spin(self, out):
        """Subtract the aa, ab and ba blocks from the saved RO sum to obtain bb."""
        o, c = self.mol.nelec
        v = len(self.c) - o
        n = o * v
        # 补回 αβ 块的下三角，再将 CO/CV 排回 MO 顺序。
        co = c * (o - c)
        cv = c * v
        order = cp.concatenate((cp.arange(co).reshape(c, -1), co + cp.arange(cv).reshape(c, -1)), 1).ravel()
        alpha = [(i, a) for i, a in out.data.items() if i < n]
        for i, a in alpha:
            j = i + len(a)
            if j <= cv:
                for p, b in alpha:
                    if p >= i:
                        break
                    a[:, n + co - i + p : n + co - i + p + len(b)] += b[:, n + co - p + i : n + co - p + j].T
        for i, a in alpha:
            a[:, n - i :] = a[:, n - i + order]
        # 只有 CV 跃迁同时出现在两个自旋分区。
        link = np.arange(c * (o - c + v)).reshape(c, -1)[:, o - c :].ravel()
        pos = cp.asarray(link)
        for first, block in self.beta.data.items():
            end = first + len(block)
            ib, ie = np.searchsorted(link, [first, end])
            for i, a in out.data.items():
                if i >= len(link):
                    break
                lo, hi = max(i, ib), min(i + len(a), len(link))
                if hi <= lo:
                    continue
                cols = pos[lo:hi] - first
                block[:, cols] -= a[lo - i : hi - i, n + first - i : n + end - i].T
                j = min(hi, ie)
                if j > lo:
                    rows = pos[lo:j] - first
                    block[rows] -= a[lo - i : j - i, n + first - i :]
                    block[rows[:, None], pos[None, lo:] - first] -= a[lo - i : j - i, lo - i : len(link) - i]
            diag = block[:, : len(block)]
            diag[:] = cp.triu(diag) + cp.triu(diag, 1).T
        self.beta = None

    def spin_block(self, out, phi, sl, na):
        """PBE0 has a symmetric mixed gradient block. Only rho-gradient terms give a skew part."""
        split = phi.shape[-1]
        cv = out.n - split
        ab = self.k[:4, 4:, sl].transpose(2, 0, 1)
        z = cp.empty_like(phi)
        z[:, :, :na] = self.k[:4, :4, sl].transpose(2, 0, 1) @ phi[:, :, :na]
        z[:, :, na:] = ab @ phi[:, :, na:]
        common = phi[:, :, :cv]
        cross = (ab @ common).reshape(-1, cv)
        d = ab[:, 0, 1:] - ab[:, 1:, 0]
        r = (d[:, None, :] @ common[:, 1:])[:, 0]
        rho = common[:, 0]
        x = cp.concatenate((rho, r))
        y = cp.concatenate((r, -rho))
        left = phi.reshape(-1, split)
        right = z.reshape(-1, split)
        for i, a in out.data.items():
            if i >= na:
                break
            j = i + len(a)
            addmm(a[:, : split - i], left[:, i:j].T, right[:, i:])
            k = i if j <= cv else 0
            addmm(a[:, split - i + k :], left[:, i:j].T, cross[:, k:])
            if k:
                addmm(a[:, split - i : split], x[:, i:j].T, y[:, :i])

    def kernel(self, out, i, a, counts, sf=False, scale=1.0, projector=None):
        """Add the orbital/product Gram matrix in contiguous spin sectors."""
        n = len(i)
        if n != len(a) or sum(v for _, v in counts) != n:
            raise RuntimeError("Inconsistent XC response dimensions")
        size = 2048 if sf else 640
        packed = isinstance(out, Panels)
        if not packed:
            if not max_skew(out) < 1.0e-9:
                raise RuntimeError("Asymmetric input to the XC response")
        width = Panels.width

        def upper(x, y, left):
            for start in range(left.start, left.stop, width):
                rows = slice(start, min(start + width, left.stop))
                a = out.data[start] if packed else out[rows, start:]
                addmm(a, x[:, rows].T, y[:, start:])

        kernels = None
        if sf:
            kernels = cp.concatenate([self.alda(sl, 0)[0].ravel() for sl in blocks(self.ng, 16384)])
        slices = []
        off = 0
        for w, count in counts:
            if count:
                slices.append((cp.asarray(w, dtype=float), slice(off, off + count)))
            off += count
        restore = packed and not sf and self.beta is not None
        size_phi = n
        ranges = []
        if not sf:
            # 每个空穴和粒子分块按行优先的直积顺序排列。
            for _, sector in slices:
                first, last = sector.start, sector.stop - 1
                lo, hi, beg, end = map(int, (i[first], i[last], a[first], a[last]))
                if (hi - lo + 1) * (end - beg + 1) != last - first + 1:
                    raise RuntimeError("XC requires a complete rectangular orbital sector")
                ranges.append((sector, slice(lo, hi + 1), slice(beg, end + 1)))
            if restore:
                o, c = self.mol.nelec
                na = o * (len(self.c) - o)
                size_phi = na + c * (o - c)
                if scale != 1.0 or ranges[0][0].stop != na:
                    raise RuntimeError("The cached XC spin blocks have a different layout")
                ranges[1] = (slice(na, size_phi), slice(c), slice(c, o))
                h = self.k[1:4, 5:]
                if not cp.allclose(h, h.swapaxes(0, 1), rtol=1.0e-12, atol=1.0e-13):
                    raise RuntimeError("Expected a symmetric PBE0 mixed spin-gradient block")
        for sl, ao in self.loop(0 if sf else 1, size):
            if sf:
                mo = ao @ self.c
                rho = mo[:, i] * mo[:, a]
                if projector is not None:
                    m = len(projector)
                    rho = cp.hstack((rho[:, :-m], rho[:, -m:] @ projector))
                upper(rho, rho * kernels[sl, None], slice(0, out.n))
                del rho, mo
            else:
                mo = (ao @ self.c).swapaxes(0, 1)
                phi = cp.empty((len(mo), 4, size_phi))
                for sector, holes, parts in ranges:
                    x, y = mo[:, :, holes], mo[:, :, parts]
                    z = phi[:, :, sector].reshape(len(mo), 4, x.shape[-1], y.shape[-1])
                    cp.multiply(x[..., None], y[:, :1, None, :], out=z)
                    z[:, 1:] += x[:, :1, :, None] * y[:, 1:, None, :]
                del x, y, z, mo
                if restore:
                    self.spin_block(out, phi, sl, na)
                else:
                    z = cp.empty_like(phi)
                    k = self.k[:, :, sl].reshape(2, 4, 2, 4, -1)
                    for l, left in slices:
                        for r, right in slices:
                            if right.stop <= left.start:
                                continue
                            h = cp.einsum("s,siujg,u->gij", l, k, r) * scale
                            z[:, :, right] = h @ phi[:, :, right]
                        upper(phi.reshape(-1, n), z.reshape(-1, n), left)
                    del z
                del phi
        if restore:
            self.restore_spin(out)
        if packed:
            return
        for _, left in slices:
            for start in range(left.start, min(len(out), left.stop), width):
                end = min(start + width, left.stop, len(out))
                out[end:, start:end] = out[start:end, end:].T
