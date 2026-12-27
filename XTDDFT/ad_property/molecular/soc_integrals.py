"""BP / sf-X2C SOC 的解析积分导数。矩阵轴与 x2c_somf 一致。"""

import numpy as np
from pyscf import gto
from scipy.linalg import eigh

from ....utils.backend import xp
from .integrals import centers


def _root(a, da):
    # 用平方根的 Sylvester 方程求 Fréchet 导数，允许正定子空间内的重根。
    e, u = eigh(a)
    if e[0] <= 0:
        raise ValueError("Nonpositive sf-X2C metric")
    w = np.sqrt(e)
    s, inv = (u * w) @ u.T, (u / w) @ u.T
    ds = u @ ((u.T @ da @ u) / (w[:, None] + w)) @ u.T
    return s, inv, ds, -inv @ ds @ inv


def _decouple(mol, c, dt, dv, ds, dw):
    """只求正负能谱间的投影响应。正能空间内部的规范在 X = CS CL⁻¹ 中抵消。"""
    t, v, s, w = (mol.intor_symmetric("int1e_" + name) for name in ("kin", "nuc", "ovlp", "pnucp"))
    n = len(s)
    b = 0.5 / c**2
    h = np.block([[v, t], [t, 0.5 * b * w - t]])
    m = np.block([[s, 0 * t], [0 * t, b * t]])
    dh = np.block([[dv, dt], [dt, 0.5 * b * dw - dt]])
    dm = np.block([[ds, 0 * dt], [0 * dt, b * dt]])
    e, coeff = eigh(h, m)
    pos, neg = coeff[:, n:], coeff[:, :n]
    gap = e[n:] - e[:n, None]
    if gap.min() <= 0:
        raise ValueError("No positive/negative sf-X2C gap")
    inv = np.linalg.inv(pos[:n])
    x = pos[n:] @ inv
    rotation = neg.T @ (dh @ pos - (dm @ pos) * e[n:]) / gap
    dx = (neg[n:] - x @ neg[:n]) @ rotation @ inv
    st = s + b * x.T @ t @ x
    tmp = dx.swapaxes(-2, -1) @ t @ x
    dst = ds + b * (tmp + tmp.swapaxes(-2, -1) + x.T @ dt @ x)
    sh, si, dsh, dsi = _root(s, ds)
    tmp = dsi @ st @ si
    _, ri, _, dri = _root(si @ st @ si, tmp + tmp.swapaxes(-2, -1) + si @ dst @ si)
    return x, si @ ri @ sh, dx, dsi @ ri @ sh + si @ dri @ sh + si @ ri @ dsh


def one_electron(mol, c, iop):
    """∂A Wso 和解耦矩阵。用总平移消去显式的核势中心导数。"""
    if mol.cart or mol.has_ecp():
        raise NotImplementedError("SOC requires spherical all-electron AOs")
    n, na = mol.nao, mol.natm
    atom = np.repeat(np.arange(na), np.diff(mol.aoslice_by_atom()[:, 2:]).ravel())
    mask = np.eye(na)[:, atom]
    delta = mask[:, None, :] - mask[:, :, None]
    dv = np.zeros((na, 3, n, n))
    dp = np.zeros((na, 3, 4, n, n))
    for a, z in enumerate(mol.atom_charges()):
        with mol.with_rinv_origin(mol.atom_coord(a)):
            fac = z * (mask - np.eye(na)[:, a, None])
            dp += fac[:, None, None, :, None] * mol.intor("int1e_ipsprinvsp").reshape(3, 4, n, n)
            if iop == "x2c":
                dv += fac[:, None, :, None] * mol.intor("int1e_iprinv")
    dp = dp.reshape(-1, 4, n, n)
    dso = dp[:, :3] - dp[:, :3].swapaxes(-2, -1)
    if iop == "bp":
        zero = np.zeros((3 * na, n, n))
        return np.eye(n), np.eye(n), zero, zero, dso
    if iop != "x2c":
        raise ValueError("Expected bp or x2c")
    ds = (delta[:, None] * mol.intor("int1e_ipovlp")).reshape(-1, n, n)
    dt = (delta[:, None] * mol.intor("int1e_ipkin")).reshape(-1, n, n)
    dv = (dv + dv.swapaxes(-2, -1)).reshape(-1, n, n)
    dw = dp[:, 3] + dp[:, 3].swapaxes(-2, -1)
    return (*_decouple(mol, c, dt, dv, ds, dw), dso)


def _powers(l):
    return [(x, y, l - x - y) for x in range(l, -1, -1) for y in range(l - x, -1, -1)]


def _derivative_basis(mol):
    """在未收缩笛卡尔基组中，∂A χ_l = 2αχ_(l+1) − lχ_(l−1)。"""
    prim, coeff = mol.decontract_basis(to_cart=True, aggregate=True)
    offsets = prim.ao_loc_nr()
    basis, blocks = [], []

    # libcint 在 s、p 笛卡尔壳层中含球谐归一化因子。
    def scale(l):
        return np.sqrt((2 * l + 1) / (4 * np.pi)) if l < 2 else 1.0

    for sh, row in enumerate(prim._bas):
        l = int(row[gto.ANG_OF])
        (alpha,) = prim.bas_exp(sh)
        for delta in (1, -1) if l else (1,):
            new = row.copy()
            new[gto.ANG_OF] += delta
            basis.append(new)
            rows = _powers(l + delta)
            block = np.zeros((3, len(rows), mol.nao))
            for i, powers in enumerate(_powers(l)):
                for axis, power in enumerate(powers):
                    if not power and delta < 0:
                        continue
                    p = list(powers)
                    p[axis] += delta
                    f = 2 * alpha if delta > 0 else -power
                    block[axis, rows.index(tuple(p))] += f * coeff[offsets[sh] + i]
            blocks.append(block * scale(l) / scale(l + delta))
    prim._bas = np.asarray(basis, dtype=np.int32)
    return prim, np.concatenate(blocks, axis=1)


def _cross(dd):
    u = dd.reshape(3, 3, *dd.shape[1:])
    return u[[1, 2, 0], [2, 0, 1]] - u[[2, 0, 1], [1, 2, 0]]


def _two_centers(mol):
    # libcint 没有通用的三阶 ipip1ip2。把核坐标导数移到 i 或 j 的基函数上。
    deriv, d = _derivative_basis(mol)
    pair = gto.conc_mol(deriv, mol)
    b, e = deriv.nbas, pair.nbas
    cart = mol.cart2sph_coeff(normalized="sp")
    for i, j in (((0, b), (b, e)), ((b, e), (0, b))):
        raw = pair.intor("int2e_ip1ip2_cart", shls_slice=(*i, *j, b, e, b, e))
        k = _cross(raw)
        del raw
        left, right = (d, cart[None]) if i[0] == 0 else (cart[None], d)
        yield xp.asarray(np.einsum("xijkl,aip,ajq,kr,ls->axpqrs", k, left, right, cart, cart, optimize=True))


def somf_integrals(mol, one_center):
    """K 和按需生成的全导数。交换电子对改变叉积符号。"""
    if one_center:
        k = xp.zeros((3,) + (mol.nao,) * 4)
        for i, j, p, q in mol.aoslice_by_atom():
            if q > p:
                t = mol.intor("int2e_ip1ip2_sph", shls_slice=(i, j) * 4)
                k[:, p:q, p:q, p:q, p:q] = xp.asarray(_cross(t))
        zero = xp.zeros_like(k)
        return k, lambda a: zero
    from ...soc.x2c_somf import get_kint

    k = xp.asarray(get_kint(mol))
    atom = centers(mol)
    di, dj = _two_centers(mol)

    def first(a):
        i = (atom == a // 3).astype(float)
        t = di[a % 3] * i[:, None, None, None] + dj[a % 3] * i[None, :, None, None]
        return t - t.transpose(0, 3, 4, 1, 2)

    return k, first
