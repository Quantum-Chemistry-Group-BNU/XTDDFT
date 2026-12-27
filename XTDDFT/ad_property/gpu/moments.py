"""Evaluate both sides of the transition-density product rule on the GPU."""

from copy import copy
from types import SimpleNamespace

import cupy as cp
import numpy as np

from ....utils.ad_tools import pairwise_dot, sym, transpose
from ...base import _charge_center, _molecular_dipole_integrals
from ..autodiff.emit import bind_globals


def pair_density(op, d, *, derivative):
    """Batch the two columns of the bilinear 1->2 density with their tangents."""
    r = op.r
    p, n = r.p if derivative else 0, r.n
    td = copy(d.td)
    v = d.v.T
    # 首行给出零阶密度，后两组分别对左右振幅求导。
    left, right = v[:1], v[1:2]
    if derivative:
        dv = d.dv.swapaxes(1, 2)
        left = cp.concatenate((left, dv[:, 0], cp.broadcast_to(v[0], dv[:, 0].shape)))
        right = cp.concatenate((cp.broadcast_to(v[1], (p + 1, len(v[1]))), dv[:, 1]))
    m = len(left)
    if op.kind == "up":
        # SF-up 限制性参考态的粒子块与空穴块按自旋求和。
        x, y = (v.reshape(m, r.nc, n - r.o) for v in (left, right))
        z = cp.zeros((m, n, n))
        z[:, r.o :, r.o :] = transpose(x) @ y
        z[:, : r.nc, : r.nc] = -(y @ transpose(x))
    else:
        # 原式只转置左矢，故方向指标在左矢放首轴，在右矢放末轴。
        def contract(eq, a, b):
            inp, out = eq.split("->")
            return cp.einsum("p" + inp + "p->" + out + "p", a, b)

        def trace(x):
            return cp.trace(x, axis1=1, axis2=2) if x.shape[0] == m else cp.trace(x)

        arrays = SimpleNamespace(
            zeros=lambda shape, dtype: cp.zeros((*shape, m), dtype=dtype),
            result_type=lambda *args: cp.float64,
            trace=trace,
            sqrt=np.sqrt,
        )
        if op.sc:
            split = bind_globals(td._split_analysis_vectors, _asnumpy=cp.asarray)

            def parts(i):
                a = split(td, (left if i == 0 else right).T)
                return [((x if i == 0 else x.transpose(1, 2, 0)),) for x in a]

            td._state_blocks = parts
            original = td._transition_density_matrix_restricted_excited
        else:

            def parts(i):
                if i == 0:
                    return td._split_block_vectors(left)
                return [x.transpose(1, 2, 0) for x in td._split_block_vectors(right)]

            td._state_analysis_blocks = parts
            original = td._transition_density_matrix_r
        gamma = bind_globals(original, contract=contract, np=arrays)
        z = gamma(td, 0, 1).transpose(2, 0, 1)
    if not derivative:
        return z[0], None
    return z[0].copy(), z[1 : p + 1] + z[p + 1 :]


def dipole(r, g, dg):
    """Contract the MO and basis derivatives before adding the moving charge origin."""
    c, mol, n = r.c, r.mf.mol, r.n
    mo = c.T @ cp.asarray(_molecular_dipole_integrals(r.mf)) @ c
    val = (g * mo).sum((1, 2))
    if dg is None:
        return val, None
    grad = pairwise_dot(dg, mo) + pairwise_dot(r.u, mo @ sym(g))
    ga = c @ g @ c.T
    with mol.with_common_orig(_charge_center(mol)):
        ip = cp.asarray(mol.intor("int1e_irp", comp=9)).reshape(3, 3, n, n)
    gr = grad.reshape(-1, 3, 3)
    gr -= ((ip * sym(ga)).sum(2) @ r.ao.mask.T).transpose(2, 1, 0)
    charge = cp.asarray(mol.atom_charges(), dtype=float)
    gr -= (charge / charge.sum())[:, None, None] * cp.eye(3) * (ga * r.ao.s).sum()
    return val, gr
