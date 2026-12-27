"""ROHF/ROKS、UHF/UKS 的隐式轨道和密度响应，支持固定网格和移动网格。"""

from functools import cached_property

import numpy as np
from pyscf.dft import numint

from ....utils.ad_tools import check_residual, sym, transpose
from ....utils.backend import asnumpy, backend, contract, xp
from ...base import _as_cpu_mf, _is_pbc_mf, _positive_integer, mf_info
from ...grad._backend import is_gpu_mf
from .integrals import Integrals


def dot(a, b):
    return (a * b).sum(axis=(-3, -2, -1))


def response(g, k, d):
    j = contract("pqrs,...rs->...pq", g, d.sum(axis=-3))
    return j[..., None, :, :] - contract("prqs,...trs->...tpq", k, d)


def transform1(c, f, dc, df):
    return sym(transpose(dc) @ f @ c) + transpose(c) @ df @ c


def transform2(c, f, ca, cb, fa, fb, cab, fab):
    mixed = transpose(cab) @ f @ c + transpose(ca) @ f @ cb + transpose(ca) @ fb @ c + transpose(cb) @ fa @ c
    return sym(mixed) + transpose(c) @ fab @ c


def _metric(ref, etfs, order):
    """D_a = <φ|∂a φ>。电子平移因子仅去除反对称 AO 项。"""
    c, dc, ao = ref.c, ref.c1, ref.ao
    right = 0.5 * ao.s1 if etfs else xp.stack([ao.right(i) for i in range(ref.p)])
    v = ao.s @ dc + right[:, None] @ c
    metric = transpose(c) @ v
    check_residual(metric + transpose(metric), 1e-9, "MO connection")
    if order == 1:
        return metric, None
    deriv = xp.empty((ref.p, *metric.shape))
    for l, (a, b) in enumerate(ref.pairs):
        for i, j in ((a, b), (b, a)) if a != b else ((a, b),):
            dr = 0.5 * ao.second(i, j)[0] if etfs else ao.right(i, j)
            deriv[i, j] = transpose(dc[j]) @ v[i] + transpose(c) @ (
                ao.s1[j] @ dc[i] + ao.s @ ref.c2[l] + dr @ c + right[i] @ dc[j]
            )
    check_residual(deriv + transpose(deriv), 1e-8, "derivative of MO connection")
    return metric, deriv


class Ground:
    """先解一阶响应。NAC 的核导数还需二阶轨道响应，同一参考可跨方法共享。"""

    def __init__(self, td, order=2, *, grid_response=False, with_hessian=True):
        if not isinstance(grid_response, (bool, np.bool_)):
            raise TypeError("grid_response must be a boolean")
        self.grid_response = grid_response
        mf = td.mf
        if _positive_integer(order, "order") > 2:
            raise ValueError("order must be 1 or 2")
        if not mf.converged:
            raise RuntimeError("SCF not converged")
        if _is_pbc_mf(mf) or getattr(mf, "disp", None) or getattr(mf, "do_nlc", lambda: False)():
            raise NotImplementedError("Requires a molecular reference without dispersion or NLC")
        if backend.is_gpu != is_gpu_mf(mf):
            raise ValueError("Select the backend of the reference first")
        _, occ, c = mf_info(mf)
        if c.dtype != np.float64 or c.shape[1] != c.shape[2]:
            raise NotImplementedError("Requires a full real float64 orbital space")
        self.c, self.occ = c, occ.astype(float)
        self.u = mf.mo_coeff.ndim == 3
        self.mf, self.order = mf, order
        self._connection_key = None
        self.p = mf.mol.natm * 3
        m = _as_cpu_mf(mf)
        xc = getattr(m, "xc", "HF")
        ni = getattr(m, "_numint", None) or numint.NumInt()
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(xc, spin=m.mol.spin)
        self.ao = ao = Integrals(m, order, omega, alpha, hyb)
        self.d = d = (c * self.occ[:, None, :]) @ transpose(c)
        self.xc = None
        if ni._xc_type(xc) != "HF":
            from .grid import Grid

            self.xc = Grid(m, mf, d, grid_response)
        g, k = ao.eri()
        self.fa = fa = ao.h + response(g, k, d)
        self.hfa = ao.h + response(g, g, d)
        en = 0.5 * dot(d, ao.h + fa) + m.mol.energy_nuc()
        if self.xc:
            en += self.xc.e
            self.fa = fa = fa + self.xc.f
        check_residual(en - mf.e_tot, 1e-8, "SCF energy reconstruction")
        self.energy = float(en)
        self.f, self.hf = transpose(c) @ fa @ c, transpose(c) @ self.hfa @ c
        check_residual(transpose(c) @ ao.s @ c - xp.eye(c.shape[-1]), 1e-9, "orbital metric")
        self._jacobian()
        self._first()
        if order == 2:
            self._second(with_hessian)

    def _kernel(self, d):
        f = response(*self.ao.eri(), d)
        if self.xc:
            f += self.xc.kernel(d)
        return f

    def _jacobian(self):
        # K 只连接不同占据数的轨道。RO 共用一个旋转，U 分开两自旋。
        occ = asnumpy(self.occ)
        total = occ if self.u else occ.sum(0, keepdims=True)
        spin, p, q = np.where(total[:, :, None] < total[:, None, :])
        u = np.zeros((len(p), *total.shape, total.shape[-1]))
        u[np.arange(len(p)), spin, p, q] = 1.0
        u = u - u.swapaxes(-2, -1)
        self.basis = basis = xp.asarray(u)
        self.crot = dc = self.c @ basis
        self.drot = dd = self._dm(dc)
        self.frot = df = self._kernel(dd)
        self.hfrot = response(self.ao.full(), self.ao.full(), dd)
        check_residual(self._pack(self.f), 1e-8, "SCF stationarity")
        self.j = self._pack(transform1(self.c, self.fa, dc, df)).T
        check_residual(self.j - self.j.T, 1e-8, "orbital Jacobian symmetry")

    def _pack(self, f):
        return contract("...spq,kspq->...k", f * self.occ[:, None, :], self.basis)

    def _dm(self, dc):
        return sym((dc * self.occ[:, None, :]) @ transpose(self.c))

    def _solve(self, f):
        rhs = -self._pack(f).T
        y = xp.linalg.solve(self.j, rhs)
        check_residual(self.j @ y - rhs, 1e-10, "coupled orbital response")
        return tuple(contract("ka,kspq->aspq", y, t) for t in (self.crot, self.drot, self.frot, self.hfrot))

    def _first(self):
        ao, c, d = self.ao, self.c, self.d
        nr = self.p
        ct = transpose(c)
        dc = -0.5 * c @ (ct @ ao.s1[:, None] @ c)
        dd = self._dm(dc)
        v = xp.empty_like(dc)
        vh = xp.empty_like(dc)
        for a in range(nr):
            g, k = ao.eri(a)
            v[a] = response(g, k, d)
            vh[a] = response(g, g, d)
        df = ao.h1[:, None] + v + self._kernel(dd)
        dh = ao.h1[:, None] + vh + response(ao.full(), ao.full(), dd)
        if self.xc:
            df += self.xc.f1
        c1, d1, f1, h1 = self._solve(transform1(c, self.fa, dc, df))
        self.c1, self.d1, self.fa1, self.hfa1 = dc + c1, dd + d1, df + f1, dh + h1
        self.f1 = transform1(c, self.fa, self.c1, self.fa1)
        self.hf1 = transform1(c, self.hfa, self.c1, self.hfa1)
        check_residual(self._pack(self.f1), 1e-9, "first order stationarity")
        self.gradient = ao.gn + dot(d, ao.h1[:, None] + 0.5 * v) + dot(self.d1, self.fa)
        if self.xc:
            self.gradient += self.xc.e1
        self.geom = ao.h1[:, None] + v

    def _second(self, with_hessian):
        ao, c, d = self.ao, self.c, self.d
        nr = self.p
        self.pairs = pairs = list(zip(*np.triu_indices(nr)))
        a, b = (xp.asarray(i) for i in zip(*pairs))
        ca, cb = self.c1[a], self.c1[b]
        da, db = self.d1[a], self.d1[b]
        s2 = xp.stack([ao.second(i, j)[0] for i, j in pairs])[:, None]
        sm = transform2(c, ao.s, ca, cb, ao.s1[a, None], ao.s1[b, None], 0.0 * ca, s2)
        dc = -0.5 * c @ sm
        dd = self._dm(dc) + sym((ca * self.occ[:, None, :]) @ transpose(cb))
        df, dh = self._kernel(dd), response(ao.full(), ao.full(), dd)
        if with_hessian:
            e = ao.hn[a, b] + dot(da, self.geom[b]) + dot(db, self.geom[a])
            e += dot(da, response(*ao.eri(), db))
        if self.xc:
            e2, f2 = self.xc.second(self.d1, pairs)
            df += f2
            if with_hessian:
                e += e2
        # 顺次取一个 ERI_ab。只保留二阶 Fock、轨道与密度。
        for l, (i, j) in enumerate(pairs):
            g, k = ao.eri(i, j)
            h2 = ao.second(i, j)[1]
            v = response(g, k, d)
            df[l] += h2 + v
            dh[l] += h2 + response(g, g, d)
            if with_hessian:
                e[l] += dot(d, h2 + 0.5 * v)
        for i in range(nr):
            g, k = ao.eri(i)
            v, vh = response(g, k, self.d1), response(g, g, self.d1)
            for j in range(nr):
                idx = min(i, j) * nr - min(i, j) * (min(i, j) + 1) // 2 + max(i, j)
                factor = 2 if i == j else 1
                df[idx] += factor * v[j]
                dh[idx] += factor * vh[j]

        def mo(f, f1, cab, fab):
            return transform2(c, f, ca, cb, f1[a], f1[b], cab, fab)

        c2, d2, f2, h2 = self._solve(mo(self.fa, self.fa1, dc, df))
        self.c2, self.d2 = dc + c2, dd + d2
        self.f2 = mo(self.fa, self.fa1, self.c2, df + f2)
        self.hf2 = mo(self.hfa, self.hfa1, self.c2, dh + h2)
        check_residual(self._pack(self.f2), 1e-9, "second order stationarity")
        self.hessian = None
        if with_hessian:
            self.hessian = xp.empty((nr, nr))
            self.hessian[a, b] = self.hessian[b, a] = e + dot(self.d2, self.fa)

    def connection(self, use_etfs, order):
        """同一参考的所有态对共享轨道联络，至多保留一套核导数。"""
        if self._connection_key != (use_etfs, order):
            self._connection = _metric(self, use_etfs, order)
            self._connection_key = (use_etfs, order)
        return self._connection

    @cached_property
    def dipole_integrals(self):
        """与原 TDM 同号的长度规范 +r。电荷中心也随原子移动。"""
        from ...base import _charge_center, _molecular_dipole_integrals

        m = self.mf.mol
        n = m.nao
        z = xp.asarray(m.atom_charges(), dtype=float)
        r = xp.asarray(_molecular_dipole_integrals(self.mf))
        with m.with_common_orig(_charge_center(m)):
            irp = xp.asarray(m.intor("int1e_irp", comp=9)).reshape(3, 3, n, n)
        right = -self.ao.mask[:, None, None, None, :] * irp.swapaxes(0, 1)
        origin = (z / z.sum())[:, None, None] * xp.eye(3)
        dr = (sym(right) - origin[..., None, None] * self.ao.s).reshape(-1, 3, n, n)
        c, dc = self.c[:, None], self.c1[:, :, None]
        return transpose(c) @ r @ c, sym(transpose(dc) @ r @ c) + transpose(c) @ dr[:, None] @ c

    def inputs(self, a=None, b=None, pair=None):
        if b is not None:
            return self.c2[pair], self.f2[pair], self.hf2[pair], *self.ao.eri(a, b)
        if a is not None:
            return self.c1[a], self.f1[a], self.hf1[a], *self.ao.eri(a)
        return self.c, self.f, self.hf, *self.ao.eri()
