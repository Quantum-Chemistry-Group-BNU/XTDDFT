"""Fixed-grid RO PBE0, implicit derivatives with DF and no four-index AO tensor."""

import cupy as cp
import numpy as np

from ....utils.ad_tools import check_residual, sym
from ...base import _as_cpu_mf
from .linalg import Factor, max_skew
from .one_electron import One
from .ri import RI, fields, release
from .xc import XC


class Reference:
    ri_class = RI
    xc_class = XC

    def __init__(self, mf):
        self.mf = mf
        self.c = c = cp.asarray(mf.mo_coeff)
        self.n = n = len(c)
        self.p = mf.mol.natm * 3
        self.o, self.nc = mf.mol.nelec
        o, nc = self.o, self.nc
        self.hyb = 0.25
        self.occ = occ = cp.stack([cp.arange(n) < k for k in (o, nc)]).astype(float)
        self.dmo = dm = occ[:, None, :] * cp.eye(n)
        self.energy = float(mf.e_tot)
        self.ao = ao = One(_as_cpu_mf(mf), c)
        self.ri = ri = self.ri_class(self)
        self.xc = xc = self.xc_class(self)
        j, k = fields(ri.b, ri.t, occ)
        self.hf = ao.hm + j - k
        self.f = ao.hm + j - self.hyb * k + xc.f
        en = (dm * (ao.hm + 0.5 * (j - self.hyb * k))).sum() + xc.energy + mf.mol.energy_nuc()
        check_residual(en - self.energy, 1e-8, "ROKS energy")
        self.counts = [
            ((1, 1), nc * (n - o)),
            ((0, 1), nc * (o - nc)),
            ((1, 0), (o - nc) * (n - o)),
        ]
        pairs = [np.mgrid[:nc, o:n], np.mgrid[:nc, nc:o], np.mgrid[nc:o, o:n]]
        self.hole, self.part = cp.asarray(np.concatenate([p.reshape(2, -1) for p in pairs], axis=1))
        self.wspin = (occ[:, self.hole] - occ[:, self.part]).T
        check_residual(self.pack(self.f), 1e-8, "stationarity")
        check_residual(c.T @ ao.s @ c - cp.eye(n), 1.0e-9, "orthogonality")

    def pack(self, f):
        return (f[..., self.hole, self.part] * self.wspin.T).sum(-2)

    def newton_step(self, a):
        """Precondition the small SCF correction with RI. Apply XC to one vector at a time."""
        rhs = -self.pack(self.f)
        solve = Factor(a)
        residual = rhs.copy()
        step = cp.zeros_like(rhs)
        prev = last = old = None
        for i in range(40):
            direction = solve(residual[None])[0]
            scale = direction @ residual
            # 矩阵已被 Cholesky 因子覆盖，需随搜索方向一起更新 RI 作用量。
            image = residual.copy()
            if prev is not None:
                beta = scale / prev
                direction += beta * last
                image += beta * old
            op = image + self.xc.action(self, direction)
            alpha = scale / (direction @ op)
            step += alpha * direction
            residual -= alpha * op
            if float(abs(residual).max()) < 1e-14:
                break
            last, old, prev = direction, image, scale
        check_residual(residual, 1e-13, "Newton residual")
        return step

    def orbitals(self, save_xc, refine=True):
        o = self.o
        u0 = -0.5 * self.ao.sm1
        k = len(self.hole)
        a = cp.zeros((k, k))
        # SCF 会筛除部分 AO。用求导时的完整求积和 RI 度量恢复轨道驻定性。
        if refine and float(abs(self.pack(self.f)).max()) > 1.0e-10:
            self.ri.rotation(self, a)
            step = self.newton_step(a)
            check_residual(step, 1.0e-6, "Newton rotation")
            del a
            h = cp.zeros_like(self.c)
            h[self.part, self.hole] = step
            h = 0.5 * (h - h.T)
            eye = cp.eye(len(h))
            rot = cp.linalg.solve(eye - h, eye + h)
            mf = self.mf
            mf.mo_coeff = self.c @ rot
            self.__init__(mf)
            check_residual(self.pack(self.f), 1.0e-10, "Newton stationarity")
            return self.orbitals(save_xc, False)
        self.xc.kernel(a, self.hole, self.part, self.counts, scale=2.0)
        if save_xc:
            self.xc.save_spin(a)
        self.ri.rotation(self, a)
        err = max_skew(a)
        if not err < 1.0e-9:
            raise RuntimeError(f"CPHF matrix skew {err:.3e} exceeds 1e-9")
        self.jacobian = Factor(a)
        del a
        release()
        # 正交约束的特解 U₀ = −S′/2，与显式核导数一起构成 CPHF 右端。
        h0 = self.ao.hm1 + sym(self.ao.hm @ u0)
        _, f0 = self.xc.first(u0)
        j0, k0 = self.ri.first_fock(u0, occupied=True)
        f0 = f0[:, :, :o] + h0[:, None, :o] + j0[:, None] - self.hyb * k0
        y = self.jacobian(-self.pack(f0))
        del f0, k0, j0
        self.jacobian = self.jacobian.packed()
        release()
        u = u0
        u[:, self.part, self.hole] += y
        u[:, self.hole, self.part] -= y
        self.u = u
        check_residual(sym(u) + self.ao.sm1, 1.0e-10, "first-order orthogonality")
        self.c1 = self.c @ u
        self.d1 = self.c @ sym(u[:, None] @ self.dmo) @ self.c.T

    def first(self):
        u = self.u
        h = self.ao.hm1 + sym(self.ao.hm @ u)
        de, v = self.xc.first(u, save=True)
        j, k = self.ri.first_fock(u)
        self.hf1 = h[:, None] + j[:, None] - k
        self.f1 = h[:, None] + j[:, None] - self.hyb * k + v
        self.gradient = (
            self.ao.gn + de + (self.dmo * (h[:, None] + 0.5 * (j[:, None] - self.hyb * k))).sum((1, 2, 3))
        )
        check_residual(self.pack(self.f1), 1.0e-9, "first-order stationarity")
