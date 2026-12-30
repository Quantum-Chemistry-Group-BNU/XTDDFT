"""CPHF and CP-TDA for two isolated roots of each requested spin sector."""

from types import SimpleNamespace
from typing import NamedTuple

import cupy as cp

from ....utils.ad_tools import check_residual, transpose
from .action import Action
from .linalg import amplitudes, refine
from .moments import dipole, pair_density
from .nuclear import curvature, nac
from .reference import Reference
from .ri import release
from .transition import operator_first


class PairProperties(NamedTuple):
    """Total energy derivatives and 1->2 transition properties in atomic units."""

    omega: cp.ndarray
    gradient: cp.ndarray
    hessian: cp.ndarray
    nac: cp.ndarray
    nac_gradient: cp.ndarray
    transition_dipole: cp.ndarray
    dipole_gradient: cp.ndarray


class SOCProperties(NamedTuple):
    """Complex SI matrix and its derivative with nuclear coordinates first."""

    hso: cp.ndarray
    gradient: cp.ndarray


def _cp_tda(op, second):
    release()
    a = op.build_matrix()
    e, x = refine(a, op.init, cp.asarray(op.td.e[:3]))
    op.x = x
    v = op.original(x).T.copy()
    check_residual(v - cp.asarray(op.td.v[:, :2]), 1e-5, "TDA amplitudes")
    release()
    op.ax = ax = operator_first(op, save_curvature=second)
    release()
    t = ax @ x.T
    check_residual(t - transpose(t), 1e-9, "dA symmetry")
    dw = t.diagonal(axis1=1, axis2=2).T
    op.dx = amplitudes(a, x, e, ax)
    dv = transpose(op.original(op.dx)).copy()
    return SimpleNamespace(td=op.td, omega=e, v=v, dv=dv, dw=dw, t=t)


def _properties(op, d, names, roots, use_etfs, pair_batch):
    """A transition density and its derivative serve both dipole and NAC."""
    mu = dmu = coupling = jacobian = hessian = gamma_gap = None
    if names & {"nac", "nac_gradient", "transition_dipole", "dipole_gradient"}:
        derivative = bool(names & {"nac_gradient", "dipole_gradient"})
        gamma, dgamma = pair_density(op, d, derivative=derivative)
        if names & {"transition_dipole", "dipole_gradient"}:
            mu, dmu = dipole(op.r, gamma, dgamma if "dipole_gradient" in names else None)
            if dmu is not None and not cp.isfinite(dmu).all():
                raise ArithmeticError("Non-finite transition dipole gradient")
        if names & {"nac", "nac_gradient"}:
            dg = dgamma if "nac_gradient" in names else None
            coupling, jacobian = nac(op, d, gamma, dg, use_etfs)
            if jacobian is not None:
                gap = d.omega[1] - d.omega[0]
                gamma_gap = gap * gamma
            del dg
        del gamma, dgamma

    if roots or gamma_gap is not None:
        release()
        hessian, numerator = curvature(op, roots, gamma_gap, pair_batch)
        if jacobian is not None:
            jacobian += numerator / gap
            if not cp.isfinite(jacobian).all():
                raise ArithmeticError("Non-finite NAC derivative")
    gradient = (op.r.gradient + d.dw).reshape(2, -1, 3) if "gradient" in names else None
    return PairProperties(d.omega, gradient, hessian, coupling, jacobian, mu, dmu)


def _reference(mf, solvers, reference_class=Reference):
    n = mf.mol.nao
    if mf.mo_coeff.shape != (n, n) or mf.mo_coeff.dtype != cp.float64:
        raise ValueError("Expected a full set of real float64 ROKS orbitals")
    na, nb = mf.mol.nelec
    occ = (cp.arange(n) < na).astype(float) + (cp.arange(n) < nb)
    if not cp.array_equal(cp.asarray(mf.mo_occ), occ):
        raise ValueError("Expected closed, open, then virtual orbitals")
    for td in solvers.values():
        if td.v.dtype != cp.float64 or td.e.dtype != cp.float64:
            raise ValueError("Expected real float64 TDA eigenpairs")
        if float(cp.diff(cp.asarray(td.e[:3])).min()) <= 1e-7:
            raise ValueError("The first two roots must be isolated by more than 1e-7 Ha")

    # 共享计算和显存不足后的重试都只能重置本次请求的积分缓存。
    mf = mf.copy()
    mf.with_df = mf.with_df.copy()
    mf._numint = mf._numint.copy()
    mf.with_df.reset()
    mf._numint.reset()
    release()
    ref = reference_class(mf)
    ref.orbitals("xtda" in solvers)
    ref.first()
    return ref


def calculate(mf, solvers, names, states, *, pair_batch=True, use_etfs=False,
              reference_class=Reference, finish_curvature=None):
    """Solve CPHF once and retain CP-TDA vectors across sectors only for SOC."""
    roots = tuple(i - 1 for i in states) if "hessian" in names else ()
    second = bool(roots or "nac_gradient" in names)
    ref = _reference(mf, solvers, reference_class)
    result, sections = {}, {}
    for key, td in solvers.items():
        op = Action(ref, td)
        d = _cp_tda(op, second)
        result[key] = _properties(op, d, names, roots, use_etfs, pair_batch)
        if "soc_gradient" in names:
            sections[key] = d
        del op, d
        release()

    if finish_curvature is not None:
        finish_curvature(ref, result)

    if sections:
        from .soc import interaction

        # SOMF 只需一阶轨道与密度响应，先释放轨道 Hessian 和 RI 张量。
        ground = SimpleNamespace(
            mf=ref.mf, p=ref.p, mask=ref.ao.mask, c=ref.c, c1=ref.c1, d=ref.xc.dm, d1=ref.d1
        )
        del ref
        release()
        result["soc"] = SOCProperties(*interaction(ground, sections))
    return result
