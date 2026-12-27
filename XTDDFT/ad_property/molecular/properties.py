"""孤立实 TDA 根的总能量、梯度、Hessian、NAC 及 NAC 的核坐标导数。"""

from copy import copy

import numpy as np

from ....utils.ad_tools import check_residual, transpose
from ....utils.backend import contract, xp
from ...base import _check_solution, _positive_integer
from .ground import Ground
from .layout import _parameters, layout, on_backend, transform


def _gamma(td, i, j, n):
    """沿用已验证的跃迁密度和自旋系数。空间 MO 矩阵收缩公共的第一套轨道。"""
    t = xp.asarray(td.transition_density_matrix(state_f=i, state_i=j))
    if t.shape == (n, n):
        return xp.stack((t, xp.zeros_like(t)))
    if t.shape != (2 * n, 2 * n):
        raise ValueError("Invalid transition density shape")
    return xp.stack((t[:n, :n], t[n:, n:]))


class Derivatives:
    """传入同一参考的 Ground 可在多个态和方法之间共享轨道响应。

    nstates 选取最低各根，roots 可选取不连续的物理态号。order=1 只求一阶响应。
    仅需梯度及 NAC 矢量时，order=1 可传 amplitudes=False 跳过 CP-TDA。
    能量 Hessian 和 NAC Jacobian 的末两轴按原子优先的 x,y,z 排列。
    """

    def __init__(
        self, td, nstates=None, *, order=2, ground=None, program=None, refine=None, grid_response=None,
        roots=None, amplitudes=True,
    ):
        if _positive_integer(order, "order") > 2:
            raise ValueError("order must be 1 or 2")
        if roots is None:
            count = _positive_integer((td.nstates or 1) if nstates is None else nstates, "nstates")
            roots = range(1, count + 1)
        elif nstates is not None:
            raise ValueError("Specify either roots or nstates")
        self.roots = tuple(_positive_integer(i, "state") for i in roots)
        count = len(self.roots)
        if not count or len(set(self.roots)) != count:
            raise ValueError("Choose one or more distinct roots")
        _check_solution(td, max(self.roots))
        spec = layout(td)
        if td.v.dtype != np.float64 or td.e.dtype != np.float64:
            raise ValueError("Require real float64 eigenpairs")
        if program is None:
            from .program import compile_program

            program = compile_program(td, count)
        if (program.LAYOUT, program.NROOTS) != (spec, count):
            raise ValueError("Generated layout or root count mismatch")
        self.td, self.count, self.order = td, count, order
        td = on_backend(td)
        u = xp.asarray(transform(td))
        if td.v.shape[0] != len(u):
            raise NotImplementedError("Truncated excitation spaces are not supported")
        if ground is None:
            ground = Ground(td, order, grid_response=False if grid_response is None else grid_response)
        elif grid_response is not None and grid_response != ground.grid_response:
            raise ValueError("Ground and electronic responses must use the same grid response")
        if ground.mf is not td.mf or ground.order < order:
            raise ValueError("Use the same SCF object and sufficient orbital derivative order")
        self.ground = ref = ground
        p = ref.p
        if getattr(td, "fock_grad_shift", 0.0):
            from .grid import shifted_fock

            ref = shifted_fock(td, ref, order)
        args = (*ref.inputs(), *_parameters(td))
        amat = program.apply(*args, xp.eye(len(u)))[0].T
        xc = ref.xc is not None and (spec[0] == "sc" or td.method != 2)
        if xc:
            from .grid import Transitions

            grid = Transitions(td, ref, order)
            amat += grid.value
        check_residual(amat - amat.T, 1e-9, "response operator symmetry")
        self.refined = td.davidson if refine is None else refine
        x = self._eigenpairs(td, amat, u)
        self.energy = self.omega + ref.energy
        # 原始 AX 的静态 JVP。所有导数均在振幅固定的条件下生成。
        args += (x,)
        ax = xp.stack([program.first(*args, *ref.inputs(a))[0] for a in range(p)])
        if xc:
            ax += grid.first(x)
        self.t = ax @ x.T
        self.dw = self.t.diagonal(axis1=1, axis2=2).T
        self.gradient = (self.dw + ref.gradient).reshape(count, -1, 3)
        if order == 1 and not amplitudes:
            return
        dx = self._amplitudes(amat, x, ax)
        self.dv = u.T @ transpose(dx)
        if order == 2:
            self._second(program, args, ref, x, ax, dx, grid.curvature if xc else None)

    def _eigenpairs(self, td, amat, u):
        """检查所选各根与完整谱的间隔，精化时沿用原求解器的相位。"""
        cols = [i - 1 for i in self.roots]
        ev, vec = xp.linalg.eigh(amat)
        target = ev[cols]
        gaps = xp.abs(ev[None] - target[:, None])
        gaps[xp.arange(self.count), xp.asarray(cols)] = xp.inf
        self.gaps = gaps.min(axis=1)
        if float(self.gaps.min()) < 1e-7:
            raise ValueError("Target root is not isolated (gap below 1e-7 Ha)")
        x = (u @ xp.asarray(td.v[:, cols])).T
        w = xp.asarray(td.e[cols])
        if self.refined:
            overlap = (vec[:, cols].T * x).sum(1)
            if float(abs(overlap).min()) < 0.999 or float(abs(w - target).max()) > 1e-6:
                raise ValueError("Ambiguous root in dense refinement")
            x = xp.sign(overlap)[:, None] * vec[:, cols].T
            w = target
        check_residual(w - target, 1e-8, "ordered excitation energies")
        check_residual(x @ x.T - xp.eye(self.count), 1e-9, "eigenvector normalization")
        check_residual(x @ amat - w[:, None] * x, 1e-9, "AX residual")
        self.omega, self.v = w, u.T @ x.T
        return x

    def _amplitudes(self, amat, x, ax):
        """在每个孤立根的正交补空间上解 CP-TDA。"""
        dx = xp.empty_like(ax)
        for i, w in enumerate(self.omega):
            rhs = self.dw[i, :, None] * x[i] - ax[:, i]
            op = amat - w * xp.eye(len(amat)) + xp.outer(x[i], x[i])
            dx[:, i] = xp.linalg.solve(op, rhs.T).T
            check_residual(dx[:, i] @ op - rhs, 1e-9, "CP-TDA")
            check_residual(dx[:, i] @ x[i], 1e-9, "CP-TDA gauge")
        return dx

    def _second(self, program, args, ref, x, ax, dx, second):
        # d_b [X_i^T A_a X_j]。左右振幅各微分一次，含完整的 CP-TDA 项。
        right = contract("aik,bjk->abij", ax, dx)
        self.dt = right + transpose(right)
        for l, (a, b) in enumerate(ref.pairs):
            val = program.second(*args, *ref.inputs(a), *ref.inputs(b), *ref.inputs(a, b, l))[0] @ x.T
            if second is not None:
                val += second[l]
            self.dt[a, b] += val
            if a != b:
                self.dt[b, a] += val
        if ref.hessian is not None:
            self.hessian = self.dt.diagonal(axis1=2, axis2=3).transpose(2, 0, 1) + ref.hessian
            check_residual(self.hessian - transpose(self.hessian), 1e-8, "Hessian symmetry")

    def _pair_indices(self, i, j):
        if any(
            isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or (k != 0 and k not in self.roots)
            for k in (i, j)
        ):
            raise ValueError("State index outside the response space")
        return tuple(self.roots.index(k) + 1 if k else 0 for k in (i, j))

    def _transition(self, i, j, derivative=True):
        """γ 对左右振幅分别线性。独立两列也适用于 i=j 的乘积法则。"""
        ref = self.ground
        n = ref.c.shape[-1]
        if i == j == 0 or (min(i, j) == 0 and layout(self.td)[0] != "sc"):
            return xp.zeros((2, n, n)), xp.zeros((ref.p, 2, n, n)) if derivative else None
        td = copy(on_backend(self.td))
        td.nstates = 2
        cols = [max(0, i - 1), max(0, j - 1)]
        td.v = self.v[:, cols]
        indices = (1 if i else 0, 2 if j else 0, n)
        gamma = _gamma(td, *indices)
        if not derivative:
            return gamma, None
        if not hasattr(self, "dv"):
            raise ValueError("Transition density derivatives require CP-TDA amplitudes")
        dgamma = xp.zeros((ref.p, *gamma.shape))
        for side, root in enumerate((i, j)):
            if root:
                td.v = self.v[:, cols].copy()
                for a in range(ref.p):
                    td.v[:, side] = self.dv[a, :, root - 1]
                    dgamma[a] += _gamma(td, *indices)
        return gamma, dgamma

    def transition_dipole(self, i, j, *, include_ground_dipole=False):
        """返回 μ_ij[k] 和 ∂_(A,x) μ_ij[k]。按 +r 约定，单位 e·bohr 和 e。

        (0,0) 为参考态偶极。激发态对角元默认是相对参考态的变化量。
        """
        i, j = self._pair_indices(i, j)
        gamma, dgamma = self._transition(i, j)
        return self._dipole(gamma, dgamma, i == j and (not i or include_ground_dipole))

    def _dipole(self, gamma, dgamma, include_ground):
        if include_ground:
            gamma += xp.stack([xp.diag(s) for s in self.ground.occ])
        r, dr = self.ground.dipole_integrals
        value = contract("sij,skij->k", gamma, r)
        grad = contract("asij,skij->ak", dgamma, r) + contract("sij,askij->ak", gamma, dr)
        return value, grad.reshape(-1, 3, 3)

    def nac(self, i, j, *, use_etfs=False):
        """返回 d_ij[A,x] 和 ∂_(B,y) d_ij[A,x]，一阶任务只返回 d。0 为参考态。"""
        names = {"nac", "nac_gradient"} if self.order == 2 else {"nac"}
        values = self.pair_properties(i, j, names, use_etfs=use_etfs)
        if self.order == 1:
            return values["nac"]
        return values["nac"], values["nac_gradient"]

    def pair_properties(self, i, j, names, *, use_etfs=False):
        """NAC 和跃迁偶极矩共用同一对态的跃迁密度及其核导数。"""
        i, j = self._pair_indices(i, j)
        derivative = bool(names & {"dipole_gradient", "nac_gradient"})
        gamma, dgamma = self._transition(i, j, derivative)
        values = {}
        if "dipole_gradient" in names:
            values["transition_dipole"], values["dipole_gradient"] = self._dipole(gamma, dgamma, False)
        if names & {"nac", "nac_gradient"}:
            dg = dgamma if "nac_gradient" in names else None
            values["nac"], values["nac_gradient"] = self._nac(i, j, gamma, dg, use_etfs)
        return {key: value for key, value in values.items() if key in names}

    def _nac(self, i, j, gamma, dgamma, use_etfs):
        ref = self.ground
        # 实归一化本征态的对角导数耦合为零，核坐标算符保持自旋。
        if i == j or (min(i, j) == 0 and layout(self.td)[0] != "sc"):
            return xp.zeros((ref.p // 3, 3)), xp.zeros((ref.p, ref.p)) if dgamma is not None else None
        order = 2 if dgamma is not None else 1
        connection, dc = ref.connection(use_etfs, order)
        d = contract("sij,asij->a", gamma, connection)
        if i * j:
            gap = self.omega[j - 1] - self.omega[i - 1]
            amplitude = self.t[:, i - 1, j - 1] / gap
            d += amplitude
        d = d.reshape(-1, 3)
        if dgamma is None:
            return d, None
        jac = contract("sij,absij->ab", gamma, dc)
        if i * j:
            dg = self.dw[j - 1] - self.dw[i - 1]
            jac += (self.dt[:, :, i - 1, j - 1] - amplitude[:, None] * dg) / gap
        jac += contract("bsij,asij->ab", dgamma, connection)
        return d, jac
