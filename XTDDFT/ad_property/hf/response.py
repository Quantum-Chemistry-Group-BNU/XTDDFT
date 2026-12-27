"""实数 ROKS(HF) 下的驻定方程及投影 XSF 响应。态编号从 1 开始。"""

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from ....utils.ad_tools import check_isolated, check_residual, sym
from ....utils.backend import asnumpy, backend, contract, xp
from ...base import _check_solution, _is_pbc_mf, _positive_integer
from ...grad._backend import is_gpu_mf
from ...xsf_tda_down import XSF_TDA_down
from .integrals import Integrals


def _targets(td, ops, states):
    if not isinstance(td, XSF_TDA_down) or not len(states):
        raise ValueError("Expected XSF-TDA-down and at least one root")
    targets = [_positive_integer(i, "state") - 1 for i in states]
    _check_solution(td, max(targets) + 1)
    mf = td.mf
    if (
        td.type_u
        or td.method != 2
        or td.SA != 3
        or not td.re
        or _is_pbc_mf(mf)
        or getattr(mf, "xc", "").upper() != "HF"
        or getattr(mf, "with_df", None)
        or getattr(mf, "with_x2c", None)
        or getattr(mf, "disp", None)
        or mf.mo_coeff.shape != (td.mol.nao, td.mol.nao)
    ):
        raise NotImplementedError("Requires conventional molecular ROKS(HF), method=2, SA=3, remove=True")
    if is_gpu_mf(mf) != backend.is_gpu or any(x.dtype != np.float64 for x in (mf.mo_coeff, td.e, td.v)):
        raise ValueError("Expected real float64 orbitals and amplitudes on the selected backend")
    if (td.nc, td.no, td.nv, td.re) != ops.LAYOUT:
        raise ValueError("Generated code and orbital layout differ")
    e = asnumpy(td.e)
    dim = td.nocc_a * td.nvir_b - 1
    if td.v.shape[0] != dim or len(e) > dim or np.any(np.diff(e) < 0):
        raise ValueError("Expected ordered roots in the full projected space")
    for i in targets:
        if i + 1 == len(e) < dim:
            raise ValueError("Solve for the next root too, to check isolation")
    check_isolated(e, targets)
    return targets


class Orbitals:
    """C = C₀(I+U)。同占据块的上三角非对角元固定为零。"""

    def __init__(self, c, occ, eri, sm, f):
        n = len(c)
        total = asnumpy(occ.sum(0))
        self.row, self.col = map(
            xp.asarray, np.where(np.tri(n, dtype=bool) | (total[:, None] != total[None, :]))
        )
        self.i, self.j = map(xp.asarray, np.triu_indices(n))
        self.p, self.q = map(xp.asarray, np.where(total[:, None] < total[None, :]))
        self.w = occ[:, self.q] - occ[:, self.p]
        self.c = c
        check_residual(self.pack(sm - xp.eye(n), f), 1e-9, "ROHF stationarity")
        # 小分子以单位 U 方向批量建立约束 Jacobian。J/K 对密度是线性的。
        m = len(self.row)
        u = xp.zeros((m, n, n))
        u[xp.arange(m), self.row, self.col] = 1.0
        d = u[:, None] * occ[:, None, :]
        dm = c @ sym(d) @ c.T
        v = contract("pqrs,xrs->xpq", eri, dm.sum(1))[:, None] - contract("prqs,xtrs->xtpq", eri, dm)
        df = f @ u[:, None]
        df = sym(df) + c.T @ v @ c
        ds = sm @ u
        self.jt = self.pack(sym(ds), df)

    def pack(self, sm, f):
        rotations = (self.w * f[..., self.p, self.q]).sum(axis=-2)
        return xp.concatenate((sm[..., self.i, self.j], rotations), axis=-1)

    def project(self, bar_c):
        return (self.c.T @ bar_c)[..., self.row, self.col]

    def multipliers(self, bar_c):
        rhs = -self.project(bar_c).T
        z = xp.linalg.solve(self.jt, rhs)
        check_residual(self.jt @ z - rhs, 1e-10, "Z-vector")
        for t in z.T:
            zs = xp.zeros_like(self.c)
            zf = xp.zeros((2, *self.c.shape))
            k = len(self.i)
            zs[self.i, self.j] = t[:k]
            zf[:, self.p, self.q] = self.w * t[k:]
            yield zs, zf

    def forward(self, ao, dm, directions):
        """J U' = -r_R。仅求给定方向的一阶轨道响应，不保留各方向的 ERI。"""
        c = self.c
        rhs = []
        for v in directions:
            ds, dh = (contract("r,rij->ij", v, t) for t in (ao.s1, ao.h1))
            dg = ao.eri_dot(v)
            df = dh + contract("pqrs,rs->pq", dg, dm.sum(0)) - contract("prqs,trs->tpq", dg, dm)
            rhs.append(self.pack(c.T @ ds @ c, c.T @ df @ c))
        rhs = -xp.stack(rhs).T
        du = xp.linalg.solve(self.jt.T, rhs)
        check_residual(self.jt.T @ du - rhs, 1e-10, "ROHF response")
        u = xp.zeros((len(directions), *c.shape))
        u[:, self.row, self.col] = du.T
        return c @ u


def _amplitude(a, x, omega, dax):
    """在 X 的正交补上解 CP-TDA。XXᵀ 固定零模，不移动其他根。"""
    x, b = x.ravel(), dax.ravel()
    rhs = x * (x @ b) - b
    if callable(a):
        # 与项目的 CPU Davidson 一样，仅将 Krylov 基置于主机。
        def apply(y):
            y = xp.asarray(y)
            return asnumpy(a(y[None]).ravel() - omega * y + x * (x @ y))

        op = LinearOperator((x.size, x.size), matvec=apply, dtype=np.float64)
        sol, info = gmres(op, asnumpy(rhs), atol=1e-13, rtol=1e-12, restart=min(x.size, 60))
        if info:
            raise RuntimeError(f"CP-TDA GMRES failed, info={info}")
        dx = xp.asarray(sol)
        residual = xp.asarray(apply(dx)) - rhs
    else:
        op = a - omega * xp.eye(x.size) + xp.outer(x, x)
        dx = xp.linalg.solve(op, rhs)
        residual = op @ dx - rhs
    check_residual(residual, 1e-10, "CP-TDA")
    check_residual(x @ dx, 1e-10, "CP-TDA orthogonality")
    return dx[None]


def derivatives(td, ops, states=(1,), *, hessian=True, vector=None, timings=None):
    """总梯度 (态,N,3) 和 Hessian (态,3N,3N)，均用原子单位。

    hessian=False 只返回梯度。传入长度 3N 的方向时返回梯度和 Hv (态,3N)。
    ops 为预生成模块。态编号从 1 开始。
    """
    targets = _targets(td, ops, states)
    nr = td.mol.natm * 3
    if vector is not None:
        vector = xp.asarray(vector)
        if (
            not hessian
            or vector.shape != (nr,)
            or vector.dtype != np.float64
            or not xp.isfinite(vector).all()
        ):
            raise ValueError("HVP requires a finite real float64 vector of length 3N and hessian=True")
    start = perf_counter()

    def mark(label):
        nonlocal start
        if timings is not None:
            if backend.is_gpu:
                xp.cuda.runtime.deviceSynchronize()
            now = perf_counter()
            timings[label] = timings.get(label, 0.0) + now - start
            start = now

    ao = Integrals(td.mf)
    c, occ = td.mo_coeff[0], td.mo_occ
    inputs = (c, ao.s, ao.h, ao.eri, occ)
    settings = (xp.asarray(td.vects), xp.asarray(td.foo, dtype=float), xp.asarray(td.fglobal, dtype=float))
    sm, f, dm, ref = ops.reference(*inputs)
    check_residual(ref + td.mol.energy_nuc() - td.mf.e_tot, 1e-9, "HF energy")
    mark("AO integrals and HF")
    orbit = Orbitals(c, occ, ao.eri, sm, f)
    mark("ROHF Jacobian")
    xs = [td.v[:, i].reshape(1, -1) for i in targets]
    bars = []
    for i, x in zip(targets, xs):
        e, ax, *energy_bar = ops.energy_vjp(*inputs, x, x, *settings)
        check_residual(e - ref - td.e[i], 1e-9, "XSF energy")
        check_residual(ax - td.e[i] * x, 1e-10, "XSF eigenpair")
        check_residual((x * x).sum() - 1.0, 1e-10, "XSF normalization")
        bars.append(energy_bar)
    mark("Energy VJP")
    z = list(orbit.multipliers(xp.stack([b[0] for b in bars])))
    mark("Z solve")
    gradients, weights = [], []
    for energy_bar, (zs, zf) in zip(bars, z):
        gc, *w = (a + b for a, b in zip(energy_bar, ops.constraint_vjp(*inputs, zs, zf)))
        check_residual(orbit.project(gc), 1e-10, "Lagrangian stationarity")
        weights.append(w)
        gradients.append(ao.pullback(*w).reshape(-1, 3) + ao.g_nuc)
    del bars, energy_bar
    mark("Constraint VJP and gradient")
    g = xp.stack(gradients)
    if not hessian:
        return g

    directions = xp.eye(nr) if vector is None else vector[None]
    tangents = orbit.forward(ao, dm, directions)
    mark("ROHF response")
    result = ao.second(weights, directions)
    mark("Integral curvature")
    a = td.gen_tda_operation_sf(foo=td.foo, fglobal=td.fglobal)[0] if td.davidson else xp.asarray(td.A)
    for j, (v, dc) in enumerate(zip(directions, tangents)):
        ds, dh = (contract("r,rij->ij", v, t) for t in (ao.s1, ao.h1))
        dg = ao.eri_dot(v)
        mark("AO tangents")
        for k, (i, x, (zs, zf)) in enumerate(zip(targets, xs, z)):
            (dax,) = ops.ax_jvp(c, ao.h, ao.eri, occ, x, *settings, dc, dh, dg)
            dx = _amplitude(a, x, td.e[i], dax)
            mark("A JVP and CP-TDA")
            # Z 固定。左右振幅均在生成的 HVP 内求导，不能再加全谱响应。
            dgc, *dw = ops.hvp(*inputs, x, x, *settings, zs, zf, dc, ds, dh, dg, dx)
            if vector is None:
                result[k, :, j] += contract("rij,ij->r", tangents, dgc)
            else:
                # 用一次伴随求解代替其余 3N-1 个 C'。dZᵀr_R = (dL_C):C'。
                dz = next(orbit.multipliers(dgc[None]))
                _, *extra = ops.constraint_vjp(*inputs, *dz)
                dw = [a + b for a, b in zip(dw, extra)]
            result[k, :, j] += ao.pullback(*dw)
            mark("Lagrangian HVP")
    return g, result if vector is None else result[:, :, 0]
