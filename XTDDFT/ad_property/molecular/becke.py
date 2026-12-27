"""原子中心数值积分。固定径向、角向点集，对 Becke 分区权重求一阶和二阶导。"""

import numpy as np
from pyscf.dft import radi

from ....utils.backend import asnumpy


def _weights(centers, xyz, owner, volume, adjust, order):
    """返回 w、w_a、w_ab。按核坐标上三角存储，避免对接近零的分区因子取对数。"""
    n = len(centers)
    p = 3 * n
    a, b = np.triu_indices(p if order == 2 else 0)
    atoms, axes = np.divmod(np.arange(p), 3)

    def distance(x, i, j):
        r = np.linalg.norm(x, axis=1)
        if np.any(r == 0):
            raise ValueError("Coincident centers or grid point on a nucleus")
        scale = (atoms == i).astype(float) - (atoms == j)
        dr = scale[:, None] * x.T[axes] / r
        d2r = ((axes[a] == axes[b]) * scale[a] * scale[b])[:, None] - dr[a] * dr[b]
        return r, dr, d2r / r

    def ratio(x, y):
        t = x[0] / y[0]
        dt = (x[1] - t * y[1]) / y[0]
        d2t = (x[2] - t * y[2] - dt[a] * y[1][b] - dt[b] * y[1][a]) / y[0]
        return t, dt, d2t

    r = [distance(xyz - c, owner, i) for i, c in enumerate(centers)]
    prod = np.ones((n, len(xyz)))
    dp = np.zeros((n, p, len(xyz)))
    d2p = np.zeros((n, len(a), len(xyz)))
    for i in range(n):
        for j in range(i):
            length = distance((centers[i] - centers[j])[None], i, j)
            t, dt, d2t = ratio(tuple(u - v for u, v in zip(r[i], r[j])), length)
            c = adjust(i, j, 0.0) if adjust is not None else 0.0
            f, df, d2f = t + c * (1 - t * t), 1 - 2 * c * t, -2 * c
            for _ in range(3):
                slope = 1.5 * (1 - f * f)
                d2f = slope * d2f - 3 * f * df * df
                df = slope * df
                f = 0.5 * f * (3 - f * f)
            # 链式法则先对单个开关求导，再用乘积法则累积每个原子的分区函数。
            ds, d2s = 0.5 * df * dt, 0.5 * (df * d2t + d2f * dt[a] * dt[b])
            for k, sign in ((i, -1), (j, 1)):
                s = 0.5 * (1 + sign * f)
                d2p[k] = s * d2p[k] + sign * (ds[a] * dp[k, b] + ds[b] * dp[k, a] + d2s * prod[k])
                dp[k] = s * dp[k] + sign * ds * prod[k]
                prod[k] *= s
    pieces = (prod, dp, d2p)
    partition = ratio(tuple(t[owner] for t in pieces), tuple(t.sum(0) for t in pieces))
    return tuple(volume * t for t in partition)


def moving_blocks(mol, grids, coords, weights, order, size):
    """使用 SCF 选中的真实格点及其母原子，保持裁剪集合不变。"""
    if getattr(grids.becke_scheme, "__name__", "") != "original_becke":
        raise NotImplementedError("Grid response requires the original Becke partition")
    if getattr(grids, "atm_idx", None) is None or getattr(grids, "quadrature_weights", None) is None:
        raise ValueError("Grid response requires SCF atom indices and unpartitioned quadrature weights")
    labels = asnumpy(grids.atm_idx)
    vol = asnumpy(grids.quadrature_weights)
    if labels.shape != weights.shape or vol.shape != weights.shape:
        raise ValueError("SCF grid metadata is inconsistent with the grid")
    valid = (vol != 0) | (weights != 0)
    if np.any((labels[valid] < 0) | (labels[valid] >= mol.natm)):
        raise ValueError("Invalid SCF grid atom indices")
    adjust = None
    if grids.radii_adjust is not None and grids.atomic_radii is not None:
        name = getattr(grids.radii_adjust, "__name__", "")
        if name not in ("treutler_atomic_radii_adjust", "becke_atomic_radii_adjust"):
            raise NotImplementedError("Unsupported atomic radius correction for grid response")
        adjust = getattr(radi, name)(mol, asnumpy(grids.atomic_radii))
    centers = mol.atom_coords()
    for owner in range(mol.natm):
        indices = np.flatnonzero((labels == owner) & valid)
        for i in range(0, len(indices), size):
            sl = indices[i : i + size]
            w, dw, d2w = _weights(centers, coords[sl], owner, vol[sl], adjust, order)
            if not np.allclose(w, weights[sl], rtol=1e-11, atol=1e-11):
                raise ValueError("SCF weights disagree with the Becke partition")
            yield owner, sl, dw, d2w if order == 2 else None
