"""Host-memory j3c_oo fallback for gpu4pyscf DF-UHF/TDUKS gradient kernels.

When ``2 * naux * nocc**2 * 8`` exceeds free GPU VRAM, keep ``j3c_oo`` in
host RAM and run all int3c2e integrals, metric solves, and contractions on GPU.
"""

import ctypes
import numpy as np
from pyscf import lib


def should_use_host_oo(mol, auxmol, dm, hermi=1, threshold=0.6):
    """Return True when gpu4pyscf's in-VRAM ``j3c_oo`` buffer would not fit."""
    import cupy as cp
    from gpu4pyscf.df.grad.rhf import _factorize_dm
    from gpu4pyscf.lib.cupy_helper import get_avail_mem

    dm_factor_l, _ = _factorize_dm(mol, dm, hermi)
    nocc = int(dm_factor_l.shape[2])
    naux = int(auxmol.nao)
    need_bytes = 2 * naux * nocc * nocc * 8
    mem_free = get_avail_mem(exclude_memory_pool=True)
    return need_bytes > threshold * mem_free or need_bytes >= int(cp.cuda.Device().mem_info[1] * 0.85)


def jk_energy_per_atom_host_oo(int3c2e_opt, dm, j_factor=1, k_factor=1, hermi=0,
                               auxbasis_response=True, verbose=None,
                               omega=None, lr_factor=None, sr_factor=None):
    """Drop-in replacement for ``gpu4pyscf.df.grad.uhf._jk_energy_per_atom``."""
    import cupy as cp
    from gpu4pyscf.df.grad.rhf import _factorize_dm, _gen_metric_solver, int3c2e_scheme
    from gpu4pyscf.df.int3c2e_bdiv import (
        _split_l_ctr_pattern, get_ao_pair_loc, int2c2e, int2c2e_ip1_per_atom, libvhf_rys,
    )
    from gpu4pyscf.lib import logger
    from gpu4pyscf.lib.cupy_helper import contract, get_avail_mem, ndarray
    from gpu4pyscf.lib.utils import splits_by_blocksize
    from gpu4pyscf.scf.jk import _check_rsh_factors

    assert dm.ndim == 3
    if hermi == 2:
        j_factor = 0
    if k_factor == 0:
        from gpu4pyscf.df.grad.rhf import _j_energy_per_atom
        assert omega is None or omega == 0
        return _j_energy_per_atom(int3c2e_opt, dm[0] + dm[1], hermi,
                                  auxbasis_response, verbose) * j_factor
    if j_factor != 0 and (omega is not None and omega != 0):
        raise RuntimeError(
            "Cannot compute J contributions with range-separated Coulomb operator.")

    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    dm_factor_l, dm_factor_r = _factorize_dm(mol, dm, hermi)
    nao, nocc = dm_factor_l.shape[1:]
    pair_addresses = int3c2e_opt.pair_and_diag_indices(
        cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)
    naux = auxmol.nao
    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem_avail = max(int(mem_free * 0.75) - nao * nao * 8, 256 * 1024 * 1024)
    batch_size = max(1, min(naux, int(mem_avail * 0.45 / (nao_pair * 8))))
    eval_j3c, aux_sorting, _, aux_offsets = int3c2e_opt.int3c2e_evaluator(
        aux_batch_size=batch_size, reorder_aux=True, cart=True,
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    batch_size = min(batch_size, int((aux_offsets[1:] - aux_offsets[:-1]).max()))
    blksize = max(1, min(batch_size, int(mem_avail * 0.35 / (nao * max(nao, nocc) * 2 * 8)) // 8 * 8))
    log.note("Host-memory DF grad j3c_oo: %.2f GB in RAM (free VRAM=%.2f GB, batch=%d, blk=%d)",
             2 * naux * nocc * nocc * 8 * 1e-9, mem_free * 1e-9, batch_size, blksize)

    j3c_full = cp.zeros((nao, nao, blksize))
    buf = cp.empty((batch_size, nao_pair))
    buf1 = cp.empty((blksize, nocc, nao))
    oo_chunk = cp.empty((blksize, nocc, nocc))
    j3c_oo = np.empty((2, naux, nocc, nocc), dtype=np.float64)
    aux0 = aux1 = 0
    for kbatch in range(len(aux_offsets) - 1):
        compressed = eval_j3c(aux_batch_id=kbatch, out=buf)
        for k0, k1 in lib.prange(0, compressed.shape[1], blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            j3c = j3c_full[:, :, :dk]
            j3c[j_addr, i_addr] = j3c[i_addr, j_addr] = compressed[:, k0:k1]
            tmp = ndarray((nocc, nao, dk), buffer=buf1)
            out_s = oo_chunk[:dk]
            for spin in range(2):
                contract("pqr,pi->iqr", j3c, dm_factor_r[spin], out=tmp)
                contract("iqr,qj->rij", tmp, dm_factor_l[spin], out=out_s)
                j3c_oo[spin, aux0:aux1] = out_s.get()
    j3c_full = buf = buf1 = oo_chunk = eval_j3c = j3c = tmp = compressed = None
    t0 = log.timer_debug1("contract dm (host oo)", *t0)

    aux_coeff = cp.asarray(auxmol.ctr_coeff)
    aux_coeff, tmp = cp.empty_like(aux_coeff), aux_coeff
    aux_coeff[aux_sorting] = tmp
    tmp = None
    j2c = int2c2e(auxmol, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    metric_solve = _gen_metric_solver(
        j2c, "CD" if (mol.omega <= 0 and not auxmol.mol.cart) else "ED")
    j2c = None

    dm_oo = j3c_oo
    j3c_flat = j3c_oo.reshape(2, naux, nocc * nocc)
    pair_blksize = max(1, min(nocc * nocc, int(mem_avail * 0.35 / (naux * 4 * 8))))
    buf = cp.empty((aux_coeff.shape[1], pair_blksize), order="F")
    for spin in range(2):
        for p0, p1 in lib.prange(0, nocc * nocc, pair_blksize):
            dp = p1 - p0
            tmp = buf[:, :dp]
            src = cp.asarray(j3c_flat[spin, :, p0:p1])
            contract("uv,up->vp", aux_coeff, src, out=tmp)
            tmp = metric_solve(tmp, overwrite=True)
            contract("uv,vp->up", aux_coeff, tmp, out=src)
            j3c_flat[spin, :, p0:p1] = src.get()
    metric_solve = j3c_flat = aux_coeff = buf = tmp = src = None
    auxvec = cp.asarray(dm_oo.trace(axis1=2, axis2=3).sum(axis=0)) if j_factor != 0 else None

    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
        short_range=omega < 0, gout_width=54, deriv=(1, 0, 0))
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    lmax = mol.uniq_l_ctr[:, 0].max()
    laux = auxmol.uniq_l_ctr[:, 0].max()
    shm_size_max = shm_size[:laux + 1, :lmax + 1, :lmax + 1].max()
    pair_batch_size = np.minimum(nsp_per_block[0] * 4, np.maximum(nsp_per_block[0] // 4, 16))
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(int3c2e_opt.bas_ij_cache, pair_batch_size)
    ao_pair_loc = get_ao_pair_loc(mol.uniq_l_ctr[:, 0], int3c2e_opt.bas_ij_cache)
    aux_loc = auxmol.ao_loc
    l_ctr_aux_offsets = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    l_ctr_aux_offsets, _ = _split_l_ctr_pattern(l_ctr_aux_offsets, auxmol.uniq_l_ctr, batch_size)
    ksh_offsets_cpu = l_ctr_aux_offsets
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu + mol.nbas, dtype=np.int32)
    aux_offsets = aux_loc[ksh_offsets_cpu]
    if j_factor != 0:
        dm = mol.apply_C_mat_CT(dm[0] + dm[1])

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    kern = libvhf_rys.sum_ejk_int3c2e_ip1
    aux0 = aux1 = 0
    buf = cp.empty(nao_pair * batch_size)
    buf1 = cp.empty((blksize, nao, nao))
    buf2 = cp.empty(blksize * nao * (2 * nocc if hermi == 1 else max(2 * nocc, nao)))
    blk_oo = max(1, min(blksize, int(mem_avail * 0.15 / max(1, 2 * nocc * nocc * 8))))
    ejk = cp.zeros((mol.natm, 3))
    ejk_aux = cp.zeros((mol.natm, 3))
    aux_splits = splits_by_blocksize(aux_offsets, batch_size)
    for kbatch, kend in zip(aux_splits[:-1], aux_splits[1:]):
        naux_in_batch = aux_offsets[kend] - aux_offsets[kbatch]
        aux_ao_offset = aux_loc[ksh_offsets_cpu[kbatch]]
        compressed = ndarray((nao_pair, naux_in_batch), buffer=buf)
        for k0, k1 in lib.prange(0, naux_in_batch, blk_oo):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            dm_tensor = ndarray((nao, nao, dk), buffer=buf1)
            tmp = ndarray((2, nocc, nao, dk), buffer=buf2)
            beta = 0
            if j_factor != 0:
                cp.multiply(dm[:, :, None], auxvec[aux0:aux1], out=dm_tensor)
                beta = j_factor
            sub_oo = cp.asarray(np.ascontiguousarray(dm_oo[:, aux0:aux1]))
            contract("nrji,nqj->niqr", sub_oo, dm_factor_l, out=tmp)
            contract("niqr,npi->pqr", tmp, dm_factor_r, -k_factor, beta, out=dm_tensor)
            sub_oo = None
            if hermi == 1:
                cp.take(dm_tensor.reshape(-1, dk), pair_addresses, axis=0, out=compressed[:, k0:k1])
            else:
                dm_tensor1 = ndarray((nao, nao, dk), buffer=buf2)
                dm_tensor1[:] = dm_tensor.transpose(1, 0, 2)
                dm_tensor1[:] += dm_tensor
                cp.take(dm_tensor1.reshape(-1, dk), pair_addresses, axis=0, out=compressed[:, k0:k1])
        err = kern(
            ctypes.cast(ejk.data.ptr, ctypes.c_void_p),
            ctypes.cast(ejk_aux.data.ptr, ctypes.c_void_p),
            ctypes.cast(compressed.data.ptr, ctypes.c_void_p),
            lib.c_null_ptr(), ctypes.c_int(1),
            ctypes.c_double(omega), ctypes.c_double(lr_factor), ctypes.c_double(sr_factor),
            ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1), ctypes.c_int(kend - kbatch),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets_gpu[kbatch:].data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(aux_ao_offset), ctypes.c_int(nao), ctypes.c_int(nao_pair),
            ctypes.c_int(naux_in_batch), ctypes.c_int(mol.natm))
        if err != 0:
            raise RuntimeError("int3c2e_ejk_ip1 failed")
    buf = buf1 = buf2 = compressed = dm_tensor = tmp = None
    if hermi == 1:
        ejk *= 2
        ejk_aux *= 2
    t0 = log.timer_debug1("contract int3c2e_ejk_ip1 (host oo)", *t0)

    if auxbasis_response:
        dm_aux = cp.zeros((naux, naux)) if j_factor == 0 else j_factor * (auxvec[:, None] * auxvec)
        same_factor = dm_factor_l is dm_factor_r
        row_blk = max(1, min(nocc, int(mem_avail * 0.25 / (naux * nocc * 8))))
        for n in range(2):
            for i0, i1 in lib.prange(0, nocc, row_blk):
                a = cp.asarray(dm_oo[n, :, i0:i1, :]).reshape(naux, -1)
                b = a if same_factor else cp.asarray(dm_oo[n, :, :, i0:i1].transpose(0, 2, 1)).reshape(naux, -1)
                contract("rp,sp->rs", a, b, alpha=-k_factor, beta=1.0, out=dm_aux)
        dm_aux = dm_aux[aux_sorting[:, None], aux_sorting]
        ejk_aux -= cp.asarray(int2c2e_ip1_per_atom(auxmol, dm_aux, omega, lr_factor, sr_factor))
        t0 = log.timer_debug1("contract int2c2e_ip1 (host oo)", *t0)
        ejk += ejk_aux
    return ejk.get()
