"""固定格点和随核运动的 Becke 格点。Libxc 只负责局部泛函的偏导。"""

import os
from itertools import combinations_with_replacement

import numpy as np
from pyscf.dft import libxc, numint, xc_deriv

from ....utils.ad_tools import transpose
from ....utils.backend import asnumpy, contract, is_cupy_array, xp
from ....utils.hxc_part import __mcfun_fn_eval_xc as shifted_xc
from .ground import transform1, transform2
from .integrals import centers
from .layout import layout


def _product(a, b, nf):
    """AO 乘积对密度、密度梯度以及 τ 的贡献。"""

    def mul(i, j):
        return a[..., i, :, :, None] * b[..., j, :, None, :]

    parts = [mul(0, 0)]
    if nf > 1:
        parts.extend(mul(i, 0) + mul(0, i) for i in range(1, 4))
    if nf == 5:
        parts.append(0.5 * sum(mul(i, i) for i in range(1, 4)))
    return xp.stack(parts, axis=-4)


def _basis(mol, coords, nf, mask, order, owner=None):
    """格点随母原子移动时，AO 相对格点的位移系数为 δ(A,AO)−δ(A,母原子)。"""
    if owner is not None:
        mask = mask.copy()
        mask[owner] -= 1
    highest = order + int(nf > 1)
    ao = xp.asarray(numint.eval_ao(mol, coords, deriv=highest))
    if not highest:
        ao = ao[None]
    indices = {
        key: i
        for i, key in enumerate(
            k for j in range(highest + 1) for k in combinations_with_replacement(range(3), j)
        )
    }
    components = [()] if nf == 1 else [(), (0,), (1,), (2,)]

    def part(*axes):
        return ao[[indices[tuple(sorted(axes + k))] for k in components]]

    def flat(x):
        return x.reshape(*x.shape[:-2], -1)

    v = part()
    b = flat(_product(v, v, nf))
    if order == 0:
        return b, None, None
    r = xp.stack([part(i) for i in range(3)])
    t = -mask[:, None, None, None, :, None] * _product(r, v, nf)
    d = flat(t + transpose(t)).reshape(-1, *b.shape)
    if order == 1:
        return b, d, None
    v2 = xp.empty((len(d) * (len(d) + 1) // 2, *b.shape))
    # 同一 AO 两次求导的系数是两个相对位移系数的乘积。
    same = {(i, j): _product(part(i, j), v, nf) for i in range(3) for j in range(i, 3)}
    split = {(i, j): _product(r[i], r[j], nf) for i in range(3) for j in range(3)}
    for q, (a, c) in enumerate(combinations_with_replacement(range(len(d)), 2)):
        i, j = a % 3, c % 3
        side = split[i, j] * mask[c // 3]
        if owner is not None:
            side += same[min(i, j), max(i, j)] * mask[c // 3, :, None]
        elif a // 3 == c // 3:
            side += same[i, j]
        side *= mask[a // 3, :, None]
        v2[q] = flat(side + transpose(side))
    return b, d, v2


def _rho(b, d):
    """批量 B·D。最后两维为自旋与分量合并、格点。"""
    f, g, n = b.shape[-3:]
    z = d.reshape(*d.shape[:-2], n) @ transpose(b.reshape(*b.shape[:-3], f * g, n))
    return z.reshape(*z.shape[:-2], -1, g)


def _project(b, v):
    f, g, n = b.shape[-3:]
    return v.reshape(*v.shape[:-2], 2, f * g) @ b.reshape(*b.shape[:-3], f * g, n)


def _features(b, d, d1, a, c, d2=None):
    """ρ_a 与 ρ_ab。求 SCF 二阶右端时暂缺 D_ab，求激发核时补入。"""
    v, dv, ddv = b
    r1 = _rho(dv, d) + _rho(v, d1)
    if ddv is None:
        return r1, None
    r2 = _rho(ddv, d) + _rho(dv[a], d1[c]) + _rho(dv[c], d1[a])
    if d2 is not None:
        r2 += _rho(v, d2)
    return r1, r2


def _first(k, r):
    return contract("...ig,aig->a...g", k, r)


def _mixed(k, l, r1, r2, a, c):
    return _first(k, r2) + contract("q...ig,qig->q...g", _first(l, r1)[a], r1[c])


def _weighted(terms, weights, r1, r2=None, a=None, b=None):
    """权重乘局域势或核的全导数。保留 w_ab T 和 w_a T_b + w_b T_a，允许 w=0。"""
    w, dw, d2w = weights
    v, k = terms[:2]
    wk = w * k
    f1 = _first(wk, r1)
    f2 = _mixed(wk, w * terms[2], r1, r2, a, b) if r2 is not None else None
    if dw is not None:
        shape = (-1,) + (1,) * (v.ndim - 1) + (len(w),)
        dw = dw.reshape(shape)
        f1 += dw * v
        if f2 is not None:
            t = _first(k, r1)
            f2 += d2w.reshape(shape) * v + dw[a] * t[b] + dw[b] * t[a]
    return w * v, f1, f2


def device_evaluator():
    """Use host Libxc when the optional CUDA extension is absent or disabled."""
    if os.getenv("XTDDFT_CUDA_XC4") == "":
        return None
    try:
        from gpu4pyscf.dft.libxc4 import evaluate
    except (ModuleNotFoundError, OSError):
        return None
    return evaluate


class Grid:
    def __init__(self, m, mf, d, grid_response=False):
        self.moving = mf.grids if grid_response else None
        self.mol, self.d, self.ni = m.mol, d, m._numint
        self.xc, self.omega = mf.xc, getattr(m._numint, "omega", None)
        self._device_xc = None
        if is_cupy_array(d) and not self.omega and not libxc.parse_xc(self.xc)[0][2]:
            self._device_xc = device_evaluator()
        self.xctype = libxc.xc_type(self.xc)
        self.nf = {"LDA": 1, "GGA": 4, "MGGA": 5}[self.xctype]
        self.coords = asnumpy(mf.grids.coords)
        self.weights = asnumpy(mf.grids.weights)
        if self.coords.shape != (self.weights.size, 3):
            raise ValueError("Expected a built molecular grid")
        self.mask = xp.eye(m.mol.natm)[:, centers(m.mol)]
        n = d.shape[-1]
        p = m.mol.natm * 3
        self.e = xp.zeros(())
        self.e1 = xp.zeros(p)
        self.f = xp.zeros((2, n * n))
        self.f1 = xp.zeros((p, 2, n * n))
        self.fx = xp.zeros((2, n * n, 2, n * n))
        for weights, (b, db, _), rho in self.blocks(1):
            w, dw, _ = weights
            exc, v, k = self.evaluate(rho, 2)
            energy = exc * (rho[0] + rho[self.nf])
            self.e += (w * energy).sum()
            dr = _rho(db, d)
            v, dv, _ = _weighted((v, k), weights, dr)
            k = w * k
            self.f += _project(b, v)
            self.e1 += contract("ig,aig->a", v, dr)
            if dw is not None:
                self.e1 += dw @ energy
            self.f1 += _project(db, v) + _project(b, dv)
            # f_xc 对转动所致密度响应的线性映射。复用于 Z、一次和二次响应。
            q = k.reshape(2, self.nf, 2, self.nf, -1)
            self.fx += contract("fgi,sftlg,lgj->sitj", b, q, b)
        self.f = self.f.reshape(2, n, n)
        self.f1 = self.f1.reshape(p, 2, n, n)
        self.fx = self.fx.reshape(2 * n * n, 2 * n * n)

    def blocks(self, order):
        # 格点分块限制四阶核及 AO 二阶导的峰值。
        n, p = self.mol.nao, 3 * self.mol.natm
        size = max(8, min(512, 6_000_000 // max((2 * self.nf) ** 4, n * n * self.nf * (p + 1) ** order)))
        if self.moving is not None and order:
            from .becke import moving_blocks

            parts = moving_blocks(self.mol, self.moving, self.coords, self.weights, order, size)
        else:
            parts = ((None, slice(i, i + size), None, None) for i in range(0, len(self.coords), size))
        for owner, sl, dw, d2w in parts:
            vals = _basis(self.mol, self.coords[sl], self.nf, self.mask, order, owner)
            weights = tuple(None if t is None else xp.asarray(t) for t in (self.weights[sl], dw, d2w))
            yield weights, vals, _rho(vals[0], self.d)

    def evaluate(self, rho, order, shift=0.0, code=None, *, density_only=False):
        xc = code or self.xc
        n = self.nf
        if not shift and self._device_xc is not None:
            tensors = self._device_xc(xc, rho.reshape(2, n, -1), order, spin=1, density_only=density_only)
            size = 2 if density_only else 2 * n
            return [t.reshape((size,) * k + (-1,)) for k, t in enumerate(tensors)]
        if libxc.max_deriv_order(xc) < order:
            raise NotImplementedError(
                f"{xc} requires Libxc order {order}. "
                "Use a build with MAXORDER=4 and a functional supporting this order."
            )
        r = np.ascontiguousarray(asnumpy(rho).reshape(2, n, -1))
        if shift and n > 1:
            # 原 MCOL 正则化函数返回 n,m 导数。本模块的显式自旋变量是 α,β。
            ts = np.stack((r[0] + r[1], r[0] - r[1]))
            t = shifted_xc(self.ni, xc, self.xctype, ts, order, shift)
            return [xp.asarray(t[0])] + [
                xp.asarray(xc_deriv.ts2ud(t[k]).reshape((2 * n,) * k + (-1,))) for k in range(1, order + 1)
            ]
        raw = libxc.eval_xc1(xc, r, spin=1, deriv=order, omega=self.omega)
        vals = [xp.asarray(raw[0])]
        for k in range(1, order + 1):
            t = xc_deriv.transform_xc(r, raw, self.xctype, 1, k)
            t = t.reshape((2 * n,) * k + (-1,))
            vals.append(xp.asarray(t[(slice(None, None, n),) * k] if density_only else t))
        return vals

    def kernel(self, d):
        return (d.reshape(-1, len(self.fx)) @ self.fx.T).reshape(d.shape)

    def second(self, d1, pairs):
        a, c = (xp.asarray(i) for i in zip(*pairs))
        e = xp.zeros(len(a))
        f = xp.zeros((len(a), 2, self.mol.nao**2))
        for weights, b, rho in self.blocks(2):
            exc, v0, k, l = self.evaluate(rho, 3)
            r1, r2 = _features(b, self.d, d1, a, c)
            v, v1, v2 = _weighted((v0, k, l), weights, r1, r2, a, c)
            e += contract("ig,qig->q", v, r2) + contract("qig,qig->q", v1[a], r1[c])
            _, dw, d2w = weights
            if dw is not None:
                e += d2w @ (exc * (rho[0] + rho[self.nf]))
                e += contract("qg,ig,qig->q", dw[c], v0, r1[a])
            f += _project(b[2], v) + _project(b[0], v2)
            f += _project(b[1][a], v1[c]) + _project(b[1][c], v1[a])
        return e, f.reshape(len(a), *self.d.shape)


def _rotate(t, axis, u, v):
    """ρ'_α=u ρ_α+v ρ_β，ρ'_β=v ρ_α+u ρ_β。回传一个自旋指标。"""
    a, b = xp.split(t, 2, axis=axis)
    return xp.concatenate((u * a + v * b, v * a + u * b), axis=axis)


def _transverse(grid, rho, order, samples, shift):
    """横向核 2 f_mm(n,t m)，以及对实际 α、β 密度的一、二阶偏导。"""
    from ....utils.hxc_part import _ALDA0_GL_NODES, _ALDA0_GL_WEIGHTS

    nf = grid.nf
    size = nf if samples else 1
    out = [xp.zeros((size, size) + (2 * size,) * i + (rho.shape[-1],)) for i in range(order + 1)]
    if samples:
        nodes, weights = np.polynomial.legendre.leggauss(samples)
        nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights
        use = slice(None)
    else:
        # ALDA0 使用原方法的分段表达式，低极化时对同一求积求导。
        nodes, weights = _ALDA0_GL_NODES, _ALDA0_GL_WEIGHTS
        r = xp.zeros_like(rho)
        r[::nf] = rho[::nf]
        rho = r
        m = r[0] - r[nf]
        use = abs(m) <= xp.maximum(1e-2 * abs(r[0] + r[nf]), 1e-15)
        pol = ~use
        if bool(pol.any()):
            values = grid.evaluate(r[:, pol], 1 + order, density_only=True)
            den = m[pol]
            out[0][0, 0, pol] = ratio = (values[1][0] - values[1][1]) / den
            if order:
                dm = xp.asarray([1.0, -1.0])[:, None]
                t = values[2]
                out[1][0, 0][:, pol] = dr = (t[0] - t[1] - dm * ratio) / den
                if order == 2:
                    t = values[3]
                    out[2][0, 0][:, :, pol] = (t[0] - t[1] - dr[:, None] * dm - dm[:, None] * dr) / den
        if not bool(use.any()):
            return out
    ra, rb = xp.split(rho[:, use], 2)
    for node, weight in zip(nodes, weights):
        u, v = 0.5 * (1 + node), 0.5 * (1 - node)
        rs = xp.concatenate((u * ra + v * rb, v * ra + u * rb))
        values = grid.evaluate(rs, 2 + order, shift if samples else 0.0, density_only=not samples)
        for i, t in enumerate(values[2:]):
            h = t[:size] - t[size:]
            q = 0.5 * (h[:, :size] - h[:, size:])
            for j in range(i):
                q = _rotate(q, j + 2, u, v)
            out[i][..., use] += weight * q
    return out


def _orbitals(td, c, x):
    """振幅（行）与空穴、粒子 MO 块。自旋守恒取 α、β 两个通道。"""
    kind, nc, no, nv, *_ = layout(td)
    na = nc + no
    if kind == "sc":
        a, b = td._split_vectors(x, td.ctx)
        return ((a, c[..., 0, :, :na], c[..., 0, :, na:]), (b, c[..., 1, :, :nc], c[..., 1, :, nc:]))
    if kind == "up":
        return ((x.reshape(len(x), nc, nv), c[..., 1, :, :nc], c[..., 0, :, na:]),)
    cv, co, ov, oo = td._split_block_vectors(x)
    z = xp.concatenate((xp.concatenate((co, cv), 2), xp.concatenate((oo, ov), 2)), 1)
    return ((z, c[..., 0, :, :na], c[..., 1, :, nc:]),)


def _dm(td, ref, x, order):
    o = _orbitals(td, ref.c, x)
    d = xp.stack([h @ z @ v.T for z, h, v in o], axis=1)
    if not order:
        return d
    first = _orbitals(td, ref.c1, x)
    d1 = xp.stack(
        [ha[:, None] @ z @ v.T + h @ z @ transpose(va[:, None]) for (z, h, v), (_, ha, va) in zip(o, first)], axis=2
    )
    if order == 1:
        return d, d1, None
    a, b = (xp.asarray(i) for i in zip(*ref.pairs))
    second = _orbitals(td, ref.c2, x)
    d2 = xp.stack(
        [
            hab[:, None] @ z @ v.T
            + h @ z @ transpose(vab[:, None])
            + ha[a, None] @ z @ transpose(va[b, None])
            + ha[b, None] @ z @ transpose(va[a, None])
            for (z, h, v), (_, ha, va), (_, hab, vab) in zip(o, first, second)
        ],
        axis=2,
    )
    return d, d1, d2


def _inner(a, b):
    return a.reshape(*a.shape[:-2], -1) @ transpose(b.reshape(*b.shape[:-2], -1))


def _mul(k, y):
    return contract("...ijg,...xjg->...xig", k, y)


class Transitions:
    """分块积分 Axc=RᵀKR。混合二阶只对目标左右态收缩。"""

    def __init__(self, td, ref, order):
        self.td, self.ref, self.order = td, ref, order
        self.grid = ref.xc
        self.sc = layout(td)[0] == "sc"
        self.samples = None if self.sc else (td.collinear_samples if td.method == 1 else 0)
        self.nf = self.grid.nf if self.sc or self.samples else 1
        self.dim = td.v.shape[0]
        self.d, self.d1, _ = _dm(td, ref, xp.eye(self.dim), 1)
        self.value = xp.zeros((self.dim, self.dim))
        for (w, _, _), (v, _, _), rho in self.grid.blocks(0):
            r = _rho(v[: self.nf], self.d)
            k = self._kernels(rho, 0)[0]
            self.value += _inner(r, _mul(w * k, r))

    def _kernels(self, rho, order):
        if self.sc:
            return self.grid.evaluate(rho, order + 2)[2:]
        return _transverse(self.grid, rho, order, self.samples, self.td.mcol_grad_shift)

    def first(self, x):
        order, ref = self.order, self.ref
        ax = xp.zeros((ref.p, len(x), self.dim))
        error_scale = xp.zeros(())
        a = b = None
        if order == 2:
            a, b = (xp.asarray(i) for i in zip(*ref.pairs))
            self.curvature = xp.zeros((len(a), len(x), len(x)))
            dm, dm1, dm2 = _dm(self.td, ref, x, 2)
        for weights, bas, rho in self.grid.blocks(order):
            r1, r2 = _features(bas, ref.d, ref.d1, a, b, ref.d2 if order == 2 else None)
            if self.nf != self.grid.nf:
                r1 = r1[:, :: self.grid.nf]
                if order == 2:
                    r2 = r2[:, :: self.grid.nf]
            kernels = self._kernels(rho, order)
            k, dk, ddk = _weighted(kernels, weights, r1, r2, a, b)
            v = bas[0][: self.nf]
            dv = bas[1][:, None, : self.nf]
            r = _rho(v, self.d)
            dr = _rho(dv, self.d) + _rho(v, self.d1)
            y = (x @ r.reshape(self.dim, -1)).reshape(len(x), *r.shape[1:])
            dy = (x @ dr.reshape(ref.p, self.dim, -1)).reshape(ref.p, *y.shape)
            ky = _mul(k, y)
            dky = _mul(dk, y)
            ax += _inner(ky, dr) + _inner(_mul(k, dy) + dky, r)
            if order == 2:
                if self.nf == 5:
                    # 有些 MGGA 在低密度、τ≈τ_W 时四阶张量严重相消。检测有效数字损失。
                    z, d = abs(y).max(axis=0), abs(r1).max(axis=0)
                    error_scale += contract("ijabg,ig,jg,ag,bg->", abs(weights[0] * kernels[2]), z, z, d, d)
                ddy = _rho(bas[2][:, None, : self.nf], dm) + _rho(v, dm2)
                ddy += _rho(dv[a], dm1[b]) + _rho(dv[b], dm1[a])
                rows = _inner(ddy, ky) + _inner(dy[a], _mul(k, dy)[b])
                rows += _inner(dy[a], dky[b]) + _inner(dy[b], dky[a])
                self.curvature += rows + transpose(rows) + _inner(y, _mul(ddk, y))
        self.roundoff = np.finfo(float).eps * float(error_scale)
        if not np.isfinite(self.roundoff) or self.roundoff > 1e-7:
            raise FloatingPointError(
                f"{self.grid.xc} fourth-order kernel cancellation on the SCF grid "
                f"(estimated double precision roundoff scale {self.roundoff:.3g}). "
                "Check low-density grid points. No points were removed."
            )
        return ax


def shifted_fock(td, ref, order):
    """只修正激发算子的 B88 Fock。SCF 驻定方程和全程 HF Fock 保持不变。"""
    from copy import copy

    eta, grid = td.fock_grad_shift, ref.xc
    factor = dict(libxc.parse_xc(grid.xc)[1])[libxc.XC_CODES["GGA_X_B88"]]
    n, p = ref.c.shape[-1], ref.p
    f = xp.zeros((2, n * n))
    df = xp.zeros((p, *f.shape))
    a = c = None
    if order == 2:
        a, c = (xp.asarray(i) for i in zip(*ref.pairs))
        ddf = xp.zeros((len(a), *f.shape))
    for weights, b, r in grid.blocks(order):
        rho1, rho2 = _features(b, ref.d, ref.d1, a, c, ref.d2 if order == 2 else None)
        # B88 交换自旋可分，σ_ab 的正则化对它无贡献。
        base = grid.evaluate(r, order + 1, 0.0, "B88,")
        new = grid.evaluate(r, order + 1, eta, "B88,")
        diff = [factor * (x - y) for x, y in zip(new[1:], base[1:])]
        v, v1, v2 = _weighted(diff, weights, rho1, rho2, a, c)
        f += _project(b[0], v)
        df += _project(b[1], v) + _project(b[0], v1)
        if order == 2:
            ddf += _project(b[2], v) + _project(b[0], v2)
            ddf += _project(b[1][a], v1[c]) + _project(b[1][c], v1[a])
    f, df = f.reshape(2, n, n), df.reshape(p, 2, n, n)
    inputs = copy(ref)
    inputs.f = ref.f + transpose(ref.c) @ f @ ref.c
    inputs.f1 = ref.f1 + transform1(ref.c, f, ref.c1, df)
    if order == 2:
        inputs.f2 = ref.f2 + transform2(
            ref.c, f, ref.c1[a], ref.c1[c], df[a], df[c], ref.c2, ddf.reshape(-1, 2, n, n)
        )
    return inputs
