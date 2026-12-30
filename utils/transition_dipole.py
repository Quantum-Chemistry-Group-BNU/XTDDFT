"""Batched length-gauge dipoles in the public, real-valued state basis."""

import numpy as np

from ..XTDDFT.base import _molecular_dipole_integrals
from .backend import backend


def _states(td):
    # State-major blocks should have unit stride along the virtual index.
    return np.asfortranarray(backend.asnumpy(td.v[:, :td.nstates]))


def _pairs(x, y):
    """All state pairs for one transformed block, keeping the Cartesian axis last."""
    n = len(x)
    return (x.reshape(n, -1) @ y.reshape(3, n, -1).swapaxes(1, 2)).transpose(1, 2, 0)


def _diagonal(x, occupied, virtual):
    return _pairs(x, x @ virtual[:, None] - occupied[:, None] @ x)


def _mixed(cv, co, ov, rco, rov, from_co, from_ov):
    return _pairs(cv, from_co * (co @ rov[:, None]) + from_ov * (rco[:, None] @ ov))


def _restricted(td, ao, down):
    xp = backend.xp
    mo = xp.column_stack((td.ctx.orbo_a, td.ctx.orbv_a))
    r = mo.T @ xp.asarray(ao) @ mo
    vectors = xp.asfortranarray(td.v[:, :td.nstates])
    c, i = td.nc, td.nc + td.no
    rcc, roo, rvv = r[:, :c, :c], r[:, c:i, c:i], r[:, i:, i:]
    rco, rov = r[:, :c, c:i], r[:, c:i, i:]
    if down:
        cv, co, ov, oo = td._split_block_vectors(vectors.T)
    else:
        cv, co, ov, triplet = td._analysis_blocks(vectors)

    result = _diagonal(cv, rcc, rvv) + _diagonal(co, rcc, roo) + _diagonal(ov, roo, rvv)
    if down:
        result += _diagonal(oo, roo, roo)
        a = b = 1.
        d = 0.
        if td.SA:
            p = 2*td.ground_s
            a, b, d = np.sqrt((p+1)/p), np.sqrt(p/(p-1)), 1/np.sqrt(p*(p-1))
        cross = _mixed(cv, co, ov, rco, rov, a, -a)
        # Only the CO/OO and OV/OO couplings contain the trace subtraction.
        z = b*oo - d*xp.trace(oo, axis1=1, axis2=2)[:, None, None]*xp.eye(td.no)
        cross += _pairs(ov, z @ rov[:, None]) - _pairs(co, rco[:, None] @ z)
    else:
        result += _diagonal(triplet, rcc, rvv)
        a = np.sqrt(.5)
        b = np.sqrt(.5 + 1/td.no)
        cross = _mixed(cv, co, ov, rco, rov, a, -a)
        cross += _mixed(triplet, co, ov, rco, rov, b, b)
    # The public analysis and SOCSI interfaces expect NumPy moments.
    return backend.asnumpy(result + cross + cross.swapaxes(0, 1))


def up(td):
    xp = backend.xp
    occ, vir = xp.asarray(td.ctx.orbo_b), xp.asarray(td.ctx.orbv_a)
    ao = xp.asarray(_molecular_dipole_integrals(td.mf))
    x = xp.ascontiguousarray(td.v[:, :td.nstates].T).reshape(-1, td.nc, td.nv)
    return backend.asnumpy(_diagonal(x, occ.T @ ao @ occ, vir.T @ ao @ vir))


def down(td):
    return _restricted(td, _molecular_dipole_integrals(td.mf), True)


def transition_dipoles_ground(td):
    ao = _molecular_dipole_integrals(td.mf)
    ctx = td.ctx
    occ, vir = backend.asnumpy(ctx.orbo_a), backend.asnumpy(ctx.orbv_a)
    vectors = _states(td)
    blocks = td._split_analysis_vectors(vectors)
    if td.type_u:
        cv, ov, co, beta = blocks
        alpha = np.concatenate((cv, ov), axis=1)
        beta = np.concatenate((co, beta), axis=2)
        occ_b, vir_b = backend.asnumpy(ctx.orbo_b), backend.asnumpy(ctx.orbv_b)
        return (np.einsum("xia,sia->sx", occ.T @ ao @ vir, alpha)
                + np.einsum("xia,sia->sx", occ_b.T @ ao @ vir_b, beta))
    # The restricted public order is CV(0), CO(0), OV(0), CV(1).
    cv, co, ov, _ = blocks
    core, opened = occ[:, :td.nc], occ[:, td.nc:]
    return (np.sqrt(2.) * np.einsum("xia,sia->sx", core.T @ ao @ vir, cv)
            + np.einsum("xia,sia->sx", core.T @ ao @ opened, co)
            + np.einsum("xia,sia->sx", opened.T @ ao @ vir, ov))


def transition_dipole_matrix(td, include_ground_dipole=False):
    ao = _molecular_dipole_integrals(td.mf)
    if td.type_u:
        ctx = td.ctx
        alpha, beta = td._full_spin_conserving_amplitudes(_states(td))

        def sector(x, occ, vir):
            occ, vir = backend.asnumpy(occ), backend.asnumpy(vir)
            return _diagonal(x, occ.T @ ao @ occ, vir.T @ ao @ vir)

        matrix = sector(alpha, ctx.orbo_a, ctx.orbv_a) + sector(beta, ctx.orbo_b, ctx.orbv_b)
    else:
        matrix = _restricted(td, ao, False)
    if include_ground_dipole:
        dm = backend.asnumpy(td.mf.make_rdm1())
        if dm.ndim == 3:
            dm = dm.sum(axis=0)
        matrix[np.diag_indices(len(matrix))] += np.einsum("xij,ji->x", ao, dm)
    return matrix
