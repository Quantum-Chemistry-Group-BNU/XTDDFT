"""Use the derivative integral operators supplied with GPU4PySCF 1.9.4."""

import cupy as cp
import numpy as np
from gpu4pyscf.df import int3c2e_bdiv as engine
from gpu4pyscf.gto.mole import SortedMole


def setup(ri, tril, *, optimizer=engine.Int3c2eOpt):
    mol = SortedMole.from_mol(ri.primary, decontract=True)
    opt = optimizer(mol, ri.mol).build(cutoff=1.0e-16, tril=tril)
    addr = opt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
    c = opt.coeff
    if c.shape != (opt.mol.nao, ri.n):
        raise RuntimeError("Unexpected GPU4PySCF AO transformation layout")
    return opt, addr, c


def first(ri, axis):
    """Derivative on one AO leg, transforming the other leg during integral assembly."""
    opt, addr, c = setup(ri, False)
    m = len(c)
    ev, sorting, offsets = engine._int3c2e_ip1_evaluator(opt, engine.int3c2e_scheme_ip1(0.0, 27), 96)
    aux = cp.empty_like(opt.aux_coeff)
    aux[sorting] = opt.aux_coeff
    ip = cp.zeros((ri.k, ri.n * ri.n))
    right = c @ ri.c
    for k, (s, e) in enumerate(zip(offsets, offsets[1:])):
        ds = ev(k)
        if ds.shape != (3, len(addr), e - s):
            raise RuntimeError(f"Unexpected three-center first derivative shape {ds.shape}")
        dense = cp.zeros((e - s, m * m))
        dense[:, addr] = ds[axis].T
        x = c.T @ dense.reshape(-1, m, m) @ right
        tau = aux[s:e]
        sel = cp.flatnonzero((tau != 0).any(axis=0))
        ip[sel] += tau[:, sel].T @ x.reshape(e - s, -1)
        del dense, ds, x
    return ip.reshape(ri.k, ri.n, ri.n)


def second(ri, w):
    """Contract the adjoint of the three-center integrals before expanding Cartesian pairs."""
    import ctypes as ct

    from gpu4pyscf.df.hessian.rhf import int3c2e_scheme_ip2
    from gpu4pyscf.lib.utils import splits_by_blocksize

    opt, addr, c = ri.triangle
    m, aux = opt.mol, opt.auxmol
    size = 96
    offsets, pattern = engine._split_l_ctr_pattern(
        np.r_[0, np.cumsum(aux.l_ctr_counts)], aux.uniq_l_ctr, size
    )
    sorting = engine.argsort_aux(offsets, pattern)
    coeff = cp.empty_like(opt.aux_coeff)
    coeff[sorting] = opt.aux_coeff
    ao = aux.ao_loc[offsets]
    parts = splits_by_blocksize(ao, size)
    offs = cp.asarray(offsets + m.nbas, dtype=cp.int32)
    sp, stride, mem = int3c2e_scheme_ip2()
    stride = cp.asarray(stride, dtype=cp.int32)
    l = int(m.uniq_l_ctr[:, 0].max()) + 1
    u = int(aux.uniq_l_ctr[:, 0].max()) + 1
    shared = int(mem[:u, :l, :l].max())
    ix, loc = m.aggregate_shl_pairs(opt.bas_ij_cache, np.minimum(sp[0] * 4, np.maximum(sp[0] // 4, 16)))
    pairs = engine.get_ao_pair_loc(m.uniq_l_ctr[:, 0], opt.bas_ij_cache)
    if len(addr) != int(pairs[-1]):
        raise RuntimeError("Inconsistent GPU4PySCF AO pair count")
    env = opt.int3c2e_envs
    h = cp.zeros((m.natm, m.natm, 3, 3))
    cc = c @ ri.c

    def ptr(x):
        return ct.c_void_p(x.data.ptr)

    for i, j in zip(parts, parts[1:]):
        a, b = ao[i], ao[j]
        el = coeff[a:b]
        sel = cp.flatnonzero((el != 0).any(axis=0))
        y = el[:, sel] @ w[sel].reshape(len(sel), -1)
        v = cc @ y.reshape(-1, ri.n, ri.n) @ cc.T
        packed = cp.ascontiguousarray(v.reshape(b - a, -1).T[addr])
        if packed.shape != (len(addr), b - a):
            raise RuntimeError(f"Invalid three-center adjoint shape {packed.shape}")
        err = engine.libvhf_rys.ejk_int3c2e_ip2(
            ptr(h),
            ptr(packed),
            ct.c_void_p(),
            ct.c_double(0),
            ct.c_double(1),
            ct.c_double(1),
            ct.byref(env),
            ct.c_int(shared),
            ct.c_int(len(loc) - 1),
            ct.c_int(j - i),
            ptr(loc),
            ptr(ix),
            ptr(offs[i:]),
            ptr(stride),
            ptr(pairs),
            ct.c_int(a),
            ct.c_int(b - a),
        )
        if err:
            raise RuntimeError("GPU4PySCF three-center second derivative contraction failed")
    # The kernel returns one triangle of shell pairs and one ordering of the two centers.
    h = h.transpose(0, 2, 1, 3).reshape(m.natm * 3, -1)
    return 2 * (h + h.T)
