"""笛卡尔核坐标的 AO 积分导数。按方向取 ERI，含 RI 三中心和度量的响应。"""

from functools import cached_property

import numpy as np
from pyscf import df
from pyscf.grad.rhf import grad_nuc
from pyscf.hessian import rhf

from ....utils.backend import xp


def centers(mol):
    return xp.asarray(np.repeat(np.arange(mol.natm), np.diff(mol.aoslice_by_atom()[:, 2:4]).ravel()))


def _pair(t):
    t = t + t.swapaxes(0, 1)
    return t + t.transpose(2, 3, 0, 1)


class _FourCenter:
    def __init__(self, mol, omega, order):
        self.atom = centers(mol)
        with mol.with_range_coulomb(omega):
            self.g = xp.asarray(mol.intor("int2e"))
            self.ip = xp.asarray(-mol.intor("int2e_ip1"))
            if order == 2:
                shape = (3, 3) + self.g.shape
                self.g12 = xp.asarray(mol.intor("int2e_ipvip1")).reshape(shape)
                self.g13 = xp.asarray(mol.intor("int2e_ip1ip2")).reshape(shape)

    def __call__(self, a=None, b=None):
        if a is None:
            return self.g
        i = (self.atom == a // 3)[:, None, None, None]
        if b is None:
            return _pair(i * self.ip[a % 3])
        # 用四中心总平移恒等式消去 g11。
        m = (self.atom == b // 3).astype(float)
        delta = m[None, :] - m[:, None]
        p = delta[:, None, :, None] * self.g13[a % 3, b % 3]
        return _pair(i * (delta[:, :, None, None] * self.g12[a % 3, b % 3] + p + p.swapaxes(2, 3)))


class _RI:
    """G=BᵀV⁻¹B。对 VT=B 隐式求导。保留辅助基组的中心移动。"""

    def __init__(self, mol, aux, omega, order):
        self.atom, self.aux = centers(mol), centers(aux)
        n, k = mol.nao, aux.nao
        self.shape = (n,) * 4
        with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):

            def three(name):
                return xp.asarray(df.incore.aux_e2(mol, aux, intor=name, aosym="s1"))

            self.b = three("int3c2e").reshape(-1, k).T
            self.v = xp.asarray(aux.intor("int2c2e"))
            self.ip = three("int3c2e_ip1")
            self.v1 = xp.asarray(aux.intor("int2c2e_ip1"))
            if order == 2:
                shape = (3, 3, n, n, k)
                self.b11 = three("int3c2e_ipip1").reshape(shape)
                self.b12 = three("int3c2e_ipvip1").reshape(shape)
                self.v11 = xp.asarray(aux.intor("int2c2e_ipip1")).reshape(3, 3, k, k)
        self.t = xp.linalg.solve(self.v, self.b)
        self.g = (self.b.T @ self.t).reshape(self.shape)
        if not xp.isfinite(self.g).all():
            raise ValueError("Singular RI metric")
        self.responses = {}

    def _delta(self, a):
        m = (self.aux == a // 3).astype(float)
        return (self.atom == a // 3)[:, None, None] - m, m[:, None] - m

    def _bv(self, a, b):
        d, u = self._delta(a)
        if b is None:
            val, v = -d * self.ip[a % 3], -u * self.v1[a % 3]
        else:
            e, w = self._delta(b)
            val = d * (e * self.b11[a % 3, b % 3] + e.swapaxes(0, 1) * self.b12[a % 3, b % 3])
            v = u * w * self.v11[a % 3, b % 3]
        return (val + val.swapaxes(0, 1)).reshape(-1, len(self.v)).T, v

    def _response(self, a):
        if a not in self.responses:
            db, dv = self._bv(a, None)
            y = db - dv @ self.t
            self.responses[a] = (y, xp.linalg.solve(self.v, y))
        return self.responses[a]

    def __call__(self, a=None, b=None):
        if a is None:
            return self.g
        db, dv = self._bv(a, b)
        side = db.T @ self.t
        if b is not None:
            side += self._response(a)[0].T @ self._response(b)[1]
        return (side + side.T - self.t.T @ dv @ self.t).reshape(self.shape)


class Integrals:
    def __init__(self, mf, order, omega, alpha, hyb):
        self.mol = mol = mf.mol
        na, n = mol.natm, mol.nao
        self.atom = centers(mol)
        self.s = xp.asarray(mf.get_ovlp())
        self.h = xp.asarray(mf.get_hcore())
        self.ip = xp.asarray(mol.intor("int1e_ipovlp"))
        mask = xp.eye(na)[:, self.atom]
        self.mask = mask
        diff = mask[:, :, None] - mask[:, None, :]
        self.diff = diff
        self.s1 = (-diff[:, None] * self.ip).reshape(-1, n, n)
        hc = mf.nuc_grad_method().hcore_generator()
        self.h1 = xp.asarray(np.concatenate([hc(i) for i in range(na)]))
        self.gn = xp.asarray(grad_nuc(mol)).ravel()
        if order == 2:
            self.s11 = xp.asarray(mol.intor("int1e_ipipovlp")).reshape(3, 3, n, n)
            hc2 = rhf.Hessian(mf).hcore_generator()
            self.h2 = xp.asarray([[hc2(i, j) for j in range(na)] for i in range(na)])
        fitted = getattr(mf, "with_df", None)
        if fitted:
            if getattr(mf, "only_dfj", False):
                raise NotImplementedError("Require RI-JK, only_dfj=False")
            aux = getattr(fitted, "auxmol", None) or df.addons.make_auxmol(mol, fitted.auxbasis)
            build = lambda w: _RI(mol, aux, w, order)
        else:
            build = lambda w: _FourCenter(mol, w, order)
        self.full = build(0.0)
        self.long = build(omega) if abs(omega) > 1e-10 and alpha != hyb else None
        self.hyb, self.alpha = hyb, alpha

    @cached_property
    def hn(self):
        p = 3 * self.mol.natm
        return xp.asarray(rhf.hess_nuc(self.mol)).transpose(0, 2, 1, 3).reshape(p, p)

    def eri(self, a=None, b=None):
        g = self.full(a, b)
        k = g if self.hyb == 1 else self.hyb * g
        if self.long:
            k = k + (self.alpha - self.hyb) * self.long(a, b)
        return g, k

    def second(self, a, b):
        s2 = self.s11[a % 3, b % 3] * self.diff[a // 3] * self.diff[b // 3]
        return s2, self.h2[a // 3, b // 3, a % 3, b % 3]

    def right(self, a, b=None):
        """<χ_i|∂a χ_j> 及其对 b 的全导数。"""
        col = self.mask[a // 3][None, :]
        if b is None:
            return col * self.ip[a % 3]
        return -col * self.diff[b // 3] * self.s11[a % 3, b % 3]
