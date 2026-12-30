#
# Description: The sfX2C_soDKH1 Hamiltonian
#
# OriginalTheory: JCP 137, 154114 (2012)
#                 JCP 141, 054111 (2014)
#
# Implementation: Mol. Phys. 111 (24), 3741-3755
#.                see Eqs(34)-(53) for details of formulae.
#
# Implemented by Zhendong Li (zhendongli2008@gmail.com)
#
# Functions:
#
# def inv12(s):
# def sfx2c1e(t, v, w, s, c):
# def get_p(dm,x,rp):
# def get_wso(mol):
# def get_kint(mol):
# def get_hso1e(wso,x,rp):
# def get_fso2e(kint,x,rp,pLL,pLS,pSS):
# def get_fso2e_direct(mol,x,rp,pLL,pLS,pSS):
# def get_fso2e_direct_par(mol,x,rp,pLL,pLS,pSS,nproc):
# def get_fso2e_block_par(mol,x,rp,pLL,pLS,pSS,nproc,max_block_ao):
# def get_soDKH1_somf(myhf,mol,c,iop='x2c',include_mf2e=True,mf2e_impl='auto',nproc=1,use_1c=True,debug=False):
# 
"""Spin-free X2C + SOMF spin-orbit Hamiltonian (sf-X2C + DKH1).

Original implementation by Zhendong Li; see JCP 137, 154114 (2012),
JCP 141, 054111 (2014) and Mol. Phys. 111, 3741 (2013).
"""
import multiprocessing
import os
import time

import numpy as np
import scipy.linalg
from functools import reduce
from typing import Literal

from ...utils.backend import asnumpy, get_array_module, require_cupy, resolve_backend

try:
    from loguru import logger
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

_GSO_DIRECT_PAR_STATE = {}
_DEFAULT_BLOCK_AO = 24

Mf2eImpl = Literal['auto', 'full', 'direct', 'direct-par', 'block-par']

def _set_pyscf_num_threads(num_threads):
    try:
        from pyscf import lib
    except Exception:
        return None
    try:
        old_threads = lib.num_threads()
        lib.num_threads(int(num_threads))
        return old_threads
    except Exception:
        return None

def _restore_pyscf_num_threads(old_threads):
    if old_threads is None:
        return
    try:
        from pyscf import lib
        lib.num_threads(int(old_threads))
    except Exception:
        pass

def _format_memory(num_bytes):
    if num_bytes is None:
        return 'unknown'
    return f'{num_bytes/1024.0**3:.2f} GiB'

def _get_available_memory_bytes():
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        pass
    try:
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (AttributeError, OSError, ValueError):
        return None

def _estimate_full_mf2e_memory_bytes(nb, dtype=np.float64):
    '''
    Estimate the dominant peak-memory cost of the original full-K build.
    ddint uses 9*nb^4 elements, kint uses 3*nb^4 elements. A modest safety
    factor is applied to leave room for temporaries and Python overhead.
    '''
    itemsize = np.dtype(dtype).itemsize
    nq = nb**4
    dominant = (9 + 3) * nq * itemsize
    overhead = (12 * nb * nb + 3 * nb * nb * nb) * itemsize
    return int((dominant + overhead) * 1.25)

def _estimate_block_mf2e_memory_bytes(nb,
                                      max_block_ao=_DEFAULT_BLOCK_AO,
                                      nproc=1,
                                      dtype=np.float64, use_1c=False):
    '''
    Estimate the peak memory for block-par. The dominant cost is the temporary
    block integral tensor plus one set of accumulated Gso matrices per worker.
    '''
    itemsize = np.dtype(dtype).itemsize
    block_ao = min(int(max_block_ao), int(nb))
    block_dominant = (9 + 3) * (block_ao ** 4) * itemsize
    worker_gso = 9 * nb * nb * itemsize
    shared = (12 * nb * nb + 3 * nb * nb * nb) * itemsize
    workers = max(1, int(nproc or 1))
    if use_1c:
        # 每个进程都会同时持有 ddblk 的 9 个分量和 kblk 的 3 个分量。
        # 只计一份会低估单中心并行收缩的峰值，导致 auto 选中放不下的块。
        block_dominant *= workers
    return int((block_dominant + shared + (workers + 1) * worker_gso) * 1.35)

def _estimate_direct_mf2e_memory_bytes(nb,
                                       max_shell_ao,
                                       dtype=np.float64):
    '''
    Estimate the peak memory for the serial direct contraction. The largest
    shell-quartet temporary scales with the maximum shell size, while the
    dominant persistent arrays are the accumulated Gso/P/X/R matrices.
    '''
    itemsize = np.dtype(dtype).itemsize
    shell_ao = max(1, int(max_shell_ao))
    block_dominant = (9 + 3) * (shell_ao ** 4) * itemsize
    shared = (21 * nb * nb + 3 * nb * nb * nb) * itemsize
    return int((block_dominant + shared) * 1.35)

def _resolve_mf2e_impl(mf2e_impl, mol, nb, nproc=1, max_block_ao=_DEFAULT_BLOCK_AO, use_1c=False):
    if mf2e_impl != 'auto':
        return mf2e_impl, None, None, None, None
    ao_loc = mol.ao_loc_nr()
    max_shell_ao = int((ao_loc[1:] - ao_loc[:-1]).max())
    estimated = _estimate_full_mf2e_memory_bytes(nb)
    if use_1c:
        # 积分器按整壳层取数，单个大壳层就可能超过目标宽度。按实际最宽块估算，
        # 同时只计有首指标块可分配的进程，避免虚高的内存估计触发串行回退。
        blocks = _partition_shell_blocks_by_ao(mol, max_block_ao, True)
        max_block_ao = max(int(ao_loc[j] - ao_loc[i]) for i, j in blocks)
        nproc = min(nproc or 1, len(blocks))
    block_estimated = _estimate_block_mf2e_memory_bytes(nb, max_block_ao, nproc, use_1c=use_1c)
    direct_estimated = _estimate_direct_mf2e_memory_bytes(nb, max_shell_ao)
    available = _get_available_memory_bytes()
    if available is None:
        return 'block-par', estimated, block_estimated, direct_estimated, available
    # 单中心近似会丢弃全部跨原子项。即使能存下全分子张量，也只算原子内的块。
    if not use_1c and estimated < 0.7 * available:
        return 'full', estimated, block_estimated, direct_estimated, available
    if block_estimated < 0.7 * available:
        return 'block-par', estimated, block_estimated, direct_estimated, available
    # 大块放不下时逐组计算四个壳层的积分，缩小工作区并保留调用者的 use_1c 设置。
    if direct_estimated < 0.7 * available:
        return 'direct', estimated, block_estimated, direct_estimated, available
    raise MemoryError(
        'Insufficient memory for all mf2e implementations: '
        f'full={_format_memory(estimated)}, '
        f'block-par={_format_memory(block_estimated)}, '
        f'direct={_format_memory(direct_estimated)}, '
        f'available={_format_memory(available)}'
    )

def inv12(s):
    '''
    Return s^{-1/2}
    '''
    e,v = scipy.linalg.eigh(s)
    return reduce(np.dot,(v,np.diag(1/np.sqrt(e)),v.T))

def sfx2c1e(t, v, w, s, c):
    """Build spin-free X2C decoupling ``X``, renormalization ``R``, and 1e Hamiltonian ``h1e``.

    Parameters
    ----------
    t : numpy.ndarray
        Kinetic energy integral matrix ``T``.
    v : numpy.ndarray
        Nuclear attraction integral matrix ``V``.
    w : numpy.ndarray
        Spin-free relativistic ``p . V_ne . p`` integral matrix.
    s : numpy.ndarray
        Overlap metric ``S``.
    c : float
        Speed of light in atomic units.
    """
    nao = s.shape[0]
    n2 = nao * 2
    # costruct h and m
    h = np.zeros((n2,n2), dtype=v.dtype)
    m = np.zeros((n2,n2), dtype=v.dtype)
    # ref.(42) of JCP 137, 154114 (2012)
    h[:nao,:nao] = v
    h[:nao,nao:] = t
    h[nao:,:nao] = t
    h[nao:,nao:] = w * (.25/c**2) - t
    m[:nao,:nao] = s
    m[nao:,nao:] = t * (.5/c**2)
    e, a = scipy.linalg.eigh(h, m)
    cl = a[:nao,nao:]
    cs = a[nao:,nao:]
    x = cs.dot(cl.T.dot(np.linalg.inv(cl.dot(cl.T)))) # ref.(40)
    stilde = s + x.T.dot(m[nao:,nao:].dot(x)) # ref.(39) and here m[nao:,nao:] = t * (.5/c**2) is t·a^2/2
    sih = inv12(s) # s^{-1/2}
    # 式 (38) 同时需要 S 的正、负半次幂。二者互逆，复用 sih 可省去一次本征分解。
    sh = np.linalg.inv(sih) # s^{1/2}
    rp = sih.dot(inv12(sih.dot(stilde.dot(sih))).dot(sh)) # ref.(38)
    # ref.(48) of JCP 137, 154114 (2012) 
    l1e = h[:nao,:nao] + h[:nao,nao:].dot(x) + x.T.dot(h[nao:,:nao]) + x.T.dot(h[nao:,nao:].dot(x))
    h1e = rp.T.dot(l1e.dot(rp))
    return x,rp,h1e

def get_p(dm,x,rp):
    """Build picture-change transformed spin-averaged density blocks ``(pLL, pLS, pSS)``."""
    pLL = rp.dot(dm.dot(rp.T))
    pLS = pLL.dot(x.T)
    pSS = x.dot(pLL.dot(x.T))
    return pLL,pLS,pSS

def get_wso(mol):
    """Compute one-electron spin-orbit potential integrals ``Wso`` in the AO basis."""
    nb = mol.nao_nr()
    wso = np.zeros((3,nb,nb))
    for iatom in range(mol.natm):
        zA  = mol.atom_charge(iatom)
        xyz = mol.atom_coord(iatom)
        # The working molecule can be the caller's molecule.
        with mol.with_rinv_origin(xyz):
            wso += -zA*mol.intor('cint1e_prinvxp_sph', 3) # sign due to integration by part
    return wso

def get_kint(mol,debug=0):
    r"""Build full two-electron spin-orbit integral tensor ``K(l)_{mu,nu;kappa,lambda}`` from ``int2e_ip1ip2_sph``."""
    nb = mol.nao_nr()
    npair = nb*nb # number of excitations
    nq = npair*npair # two single excitation
    ddint = mol.intor('int2e_ip1ip2_sph').reshape(3,3,nq)
    kint = np.zeros((3,nq))
    kint[0] = ddint[1,2] - ddint[2,1] # Lx = y p_z - z p_y
    kint[1] = ddint[2,0] - ddint[0,2] # Ly = z p_x - x p_z
    kint[2] = ddint[0,1] - ddint[1,0] # Lz = x p_y - y p_x
    kint = kint.reshape(3,nb,nb,nb,nb)
    if debug:
        for n in range(0,kint.shape[0]):
            logger.info(f"axis-{n}, kint+kint.T={np.linalg.norm(kint[n]+kint[n].transpose(3,4,1,2))}")
    return kint

def get_hso1e(wso,x,rp):
    """Transform the one-electron spin-orbit operator ``wso`` into the sf-X2C picture."""
    # 三个方向共用 XR，按 (XR)ᵀ Wso (XR) 变换，避免逐分量重复乘 X 和 R。
    xr = x @ rp
    return xr.T @ wso @ xr

def get_fso2e(kint,x,rp,pLL,pLS,pSS):
    """Contract full two-electron spin-orbit integrals ``kint`` with spin-averaged density blocks."""
    nb = x.shape[0]
    fso2e = np.zeros((3,nb,nb))
    for ic in range(3):
        gsoLL  = -np.einsum('lmkn,lk->mn',kint[ic],pSS)*2.

        gsoLS  = -np.einsum('mlkn,lk->mn',kint[ic],pLS)
        gsoLS -=  np.einsum('lmkn,lk->mn',kint[ic],pLS)

        gsoSS  = -np.einsum('mnkl,lk->mn',kint[ic],pLL)*2.
        gsoSS -=  np.einsum('mnlk,lk->mn',kint[ic],pLL)*2.
        gsoSS +=  np.einsum('mlnk,lk->mn',kint[ic],pLL)*2.

        fso2e[ic] = gsoLL + gsoLS.dot(x) + x.T.dot(-gsoLS.T) + x.T.dot(gsoSS.dot(x))
        fso2e[ic] = reduce(np.dot,(rp.T,fso2e[ic],rp))
    return fso2e

def _atom_ao_slices(mol):
    ao_loc = mol.ao_loc_nr() # 获取基函数的位置索引（ao_loc[i] = 第 i 个壳层的第一个基函数下标）
    atom_slices = []
    for ia in range(mol.natm):
        shell_ids = [ish for ish in range(mol.nbas) if mol.bas_atom(ish) == ia]
        if not shell_ids:
            continue
        atom_slices.append((ao_loc[shell_ids[0]], ao_loc[shell_ids[-1] + 1]))
    return atom_slices

def get_fso2e_1c(kint,mol,x,rp,pLL,pLS,pSS):
    '''
    Full-K contraction with the one-center approximation. Only AO quartets
    whose four functions belong to the same atom are retained.
    '''
    nb = x.shape[0]
    gsoLL = np.zeros((3,nb,nb))
    gsoLS = np.zeros((3,nb,nb))
    gsoSS = np.zeros((3,nb,nb))
    for a0, a1 in _atom_ao_slices(mol):
        for ic in range(3):
            ksub = kint[ic, a0:a1, a0:a1, a0:a1, a0:a1]
            gsoLL[ic, a0:a1, a0:a1] += -2. * np.einsum(
                'lmkn,lk->mn', ksub, pSS[a0:a1,a0:a1]
            )
            gsoLS[ic, a0:a1, a0:a1] += -np.einsum(
                'mlkn,lk->mn', ksub, pLS[a0:a1,a0:a1]
            )
            gsoLS[ic, a0:a1, a0:a1] += -np.einsum(
                'lmkn,lk->mn', ksub, pLS[a0:a1,a0:a1]
            )
            gsoSS[ic, a0:a1, a0:a1] += -2. * np.einsum(
                'mnkl,lk->mn', ksub, pLL[a0:a1,a0:a1]
            )
            gsoSS[ic, a0:a1, a0:a1] += -2. * np.einsum(
                'mnlk,lk->mn', ksub, pLL[a0:a1,a0:a1]
            )
            gsoSS[ic, a0:a1, a0:a1] += 2. * np.einsum(
                'mlnk,lk->mn', ksub, pLL[a0:a1,a0:a1]
            )
    return _finalize_fso2e(gsoLL,gsoLS,gsoSS,x,rp)

def _shell_groups_for_1c(mol, ish0, ish1):
    groups = []
    for ia in range(mol.natm):
        shells = [
            ish for ish in range(mol.nbas)
            if mol.bas_atom(ish) == ia
        ]
        local_shells = [ish for ish in shells if ish0 <= ish < ish1]
        if local_shells:
            groups.append((local_shells, shells))
    return groups

def _block_groups_for_1c(mol, blocks, ib0, ib1):
    groups = []
    for ia in range(mol.natm):
        block_ids = [
            ib for ib, (sh0, _) in enumerate(blocks)
            if mol.bas_atom(sh0) == ia
        ]
        local_blocks = [ib for ib in block_ids if ib0 <= ib < ib1]
        if local_blocks:
            groups.append((local_blocks, block_ids))
    return groups

def _accumulate_gso_shell_range(mol,pLL,pLS,pSS,ish0,ish1,use_1c=False,xp=None):
    xp = np if xp is None else xp
    nb = pLL.shape[0]
    gsoLL = xp.zeros((3,nb,nb))
    gsoLS = xp.zeros((3,nb,nb))
    gsoSS = xp.zeros((3,nb,nb))
    ao_loc = mol.ao_loc_nr()
    if use_1c:
        shell_groups = _shell_groups_for_1c(mol, ish0, ish1)
    else:
        shell_groups = [(range(ish0, ish1), range(mol.nbas))]
    for local_shells, shells in shell_groups:
        for ish in local_shells:
            i0, i1 = ao_loc[ish], ao_loc[ish+1]
            di = i1 - i0
            for jsh in shells:
                j0, j1 = ao_loc[jsh], ao_loc[jsh+1]
                dj = j1 - j0
                for ksh in shells:
                    k0, k1 = ao_loc[ksh], ao_loc[ksh+1]
                    dk = k1 - k0
                    for lsh in shells:
                        l0, l1 = ao_loc[lsh], ao_loc[lsh+1]
                        dl = l1 - l0
                        ddblk = mol.intor_by_shell(
                            'int2e_ip1ip2_sph', (ish, jsh, ksh, lsh)
                        ).reshape(3,3,di,dj,dk,dl)
                        kblk = np.empty((3,di,dj,dk,dl), dtype=ddblk.dtype)
                        kblk[0] = ddblk[1,2] - ddblk[2,1]
                        kblk[1] = ddblk[2,0] - ddblk[0,2]
                        kblk[2] = ddblk[0,1] - ddblk[1,0]
                        kblk = xp.asarray(kblk)
                        for ic in range(3):
                            gsoLL[ic, j0:j1, l0:l1] += -2. * xp.einsum(
                                'lmkn,lk->mn', kblk[ic], pSS[i0:i1,k0:k1]
                            )
                            gsoLS[ic, i0:i1, l0:l1] += -xp.einsum(
                                'mlkn,lk->mn', kblk[ic], pLS[j0:j1,k0:k1]
                            )
                            gsoLS[ic, j0:j1, l0:l1] += -xp.einsum(
                                'lmkn,lk->mn', kblk[ic], pLS[i0:i1,k0:k1]
                            )
                            gsoSS[ic, i0:i1, j0:j1] += -2. * xp.einsum(
                                'mnkl,lk->mn', kblk[ic], pLL[l0:l1,k0:k1]
                            )
                            gsoSS[ic, i0:i1, j0:j1] += -2. * xp.einsum(
                                'mnlk,lk->mn', kblk[ic], pLL[k0:k1,l0:l1]
                            )
                            gsoSS[ic, i0:i1, k0:k1] += 2. * xp.einsum(
                                'mlnk,lk->mn', kblk[ic], pLL[j0:j1,l0:l1]
                            )
    return gsoLL,gsoLS,gsoSS

def _finalize_fso2e(gsoLL,gsoLS,gsoSS,x,rp,xp=None):
    '''
    Apply the final X and R transformations to the accumulated Gso blocks.
    '''
    xp = np if xp is None else xp
    x = xp.asarray(x)
    rp = xp.asarray(rp)
    # 三个自旋分量共用 X 和 R，LS 的另一项是同一乘积的负转置。
    ls = gsoLS @ x
    fso2e = gsoLL + ls - ls.swapaxes(-1, -2) + x.T @ (gsoSS @ x)
    return rp.T @ fso2e @ rp

def get_fso2e_direct(mol,x,rp,pLL,pLS,pSS,use_1c=False,xp=None):
    '''
    Generate fso2e without explicitly storing the full K tensor.
    The algebra is identical to get_fso2e(); only the contraction order
    is changed to accumulate shell blocks directly into the final matrices.
    '''
    gsoLL,gsoLS,gsoSS = _accumulate_gso_shell_range(
        mol,pLL,pLS,pSS,0,mol.nbas,use_1c,xp
    )
    return _finalize_fso2e(gsoLL,gsoLS,gsoSS,x,rp,xp)

def _partition_shell_blocks_by_ao(mol,max_block_ao,use_1c=False):
    ao_loc = mol.ao_loc_nr()
    blocks = []
    if use_1c:
        # 同元素也可能使用不同基组。逐原子读取壳层边界，避免套用首个原子的
        # 分块后漏掉较大基组的尾部，或把相邻原子的壳层并入同一个块。
        for sh0, end, _, _ in mol.aoslice_by_atom():
            for sh in range(sh0 + 1, end):
                if ao_loc[sh + 1] - ao_loc[sh0] > max_block_ao:
                    blocks.append((sh0, sh))
                    sh0 = sh
            # 超宽的单个壳层也要完整保留，空壳层区间则不产生积分任务。
            if sh0 < end:
                blocks.append((sh0, end))
        return blocks

    sh0 = 0
    for sh1 in range(mol.nbas):
        if ao_loc[sh1] - ao_loc[sh0] > max_block_ao and sh1 - 1 > sh0:
            blocks.append((sh0, sh1 - 1))
            sh0 = sh1 - 1
    blocks.append((sh0, mol.nbas))
    return blocks

def _accumulate_gso_block_range(mol,pLL,pLS,pSS,ib0,ib1,max_block_ao,use_1c=False):
    xp = get_array_module(pLL)
    if xp is np:
        contract = np.einsum
    else:
        from gpu4pyscf.lib.cupy_helper import contract
    nb = pLL.shape[0]
    gsoLL, gsoLS, gsoSS = (xp.zeros((3,nb,nb)) for _ in range(3))
    ao_loc = mol.ao_loc_nr()
    blocks = _partition_shell_blocks_by_ao(mol, max_block_ao, use_1c)
    if use_1c:
        block_groups = _block_groups_for_1c(mol, blocks, ib0, ib1)
    else:
        block_groups = [(range(ib0, ib1), range(len(blocks)))]

    for local_blocks, block_ids in block_groups:
        for ib in local_blocks:
            ish0, ish1 = blocks[ib]
            i0, i1 = ao_loc[ish0], ao_loc[ish1]
            di = i1 - i0
            # 并行任务只划分 i。j、k、l 要遍历同一原子的所有块，否则会漏掉
            # 分属不同进程的同中心交叉项，例如同一原子上 s 壳层与 p 壳层的耦合。
            for jb in block_ids:
                jsh0, jsh1 = blocks[jb]
                j0, j1 = ao_loc[jsh0], ao_loc[jsh1]
                dj = j1 - j0
                for kb in block_ids:
                    ksh0, ksh1 = blocks[kb]
                    k0, k1 = ao_loc[ksh0], ao_loc[ksh1]
                    dk = k1 - k0
                    for lb in block_ids:
                        lsh0, lsh1 = blocks[lb]
                        l0, l1 = ao_loc[lsh0], ao_loc[lsh1]
                        dl = l1 - l0
                        ddblk = mol.intor(
                            'int2e_ip1ip2_sph',
                            aosym='s1',
                            shls_slice=(ish0, ish1, jsh0, jsh1, ksh0, ksh1, lsh0, lsh1),
                        ).reshape(3,3,di,dj,dk,dl)
                        kblk = np.empty((3,di,dj,dk,dl), dtype=ddblk.dtype)
                        kblk[0] = ddblk[1,2] - ddblk[2,1]
                        kblk[1] = ddblk[2,0] - ddblk[0,2]
                        kblk[2] = ddblk[0,1] - ddblk[1,0]
                        # PySCF 在 CPU 算四中心积分，先取反对称组合，再把三个方向一起传到 GPU。
                        # x 是 SOC 分量，l、k 与密度收缩。自由指标 m、n 在各项中对应不同 AO 块，
                        # 同一输出块可以收到多组壳层的贡献，不能用赋值覆盖。
                        kblk = xp.asarray(kblk)
                        gsoLL[:, j0:j1, l0:l1] -= 2 * contract('xlmkn,lk->xmn', kblk, pSS[i0:i1,k0:k1])
                        gsoLS[:, i0:i1, l0:l1] -= contract('xmlkn,lk->xmn', kblk, pLS[j0:j1,k0:k1])
                        gsoLS[:, j0:j1, l0:l1] -= contract('xlmkn,lk->xmn', kblk, pLS[i0:i1,k0:k1])
                        gsoSS[:, i0:i1, j0:j1] -= 2 * contract('xmnkl,lk->xmn', kblk, pLL[l0:l1,k0:k1])
                        gsoSS[:, i0:i1, j0:j1] -= 2 * contract('xmnlk,lk->xmn', kblk, pLL[k0:k1,l0:l1])
                        gsoSS[:, i0:i1, k0:k1] += 2 * contract('xmlnk,lk->xmn', kblk, pLL[j0:j1,l0:l1])
    return gsoLL,gsoLS,gsoSS

def _init_gso_direct_par_worker(mol,pLL,pLS,pSS,use_1c=False,num_threads=1):
    _set_pyscf_num_threads(num_threads)
    global _GSO_DIRECT_PAR_STATE
    _GSO_DIRECT_PAR_STATE = {
        'mol': mol,
        'pLL': pLL,
        'pLS': pLS,
        'pSS': pSS,
        'use_1c': use_1c,
    }

def _gso_direct_par_worker(task):
    ish0, ish1 = task
    return _accumulate_gso_shell_range(
        _GSO_DIRECT_PAR_STATE['mol'],
        _GSO_DIRECT_PAR_STATE['pLL'],
        _GSO_DIRECT_PAR_STATE['pLS'],
        _GSO_DIRECT_PAR_STATE['pSS'],
        ish0,
        ish1,
        _GSO_DIRECT_PAR_STATE['use_1c'],
    )

def _gso_block_par_worker(task):
    ib0, ib1, max_block_ao = task
    return _accumulate_gso_block_range(
        _GSO_DIRECT_PAR_STATE['mol'],
        _GSO_DIRECT_PAR_STATE['pLL'],
        _GSO_DIRECT_PAR_STATE['pLS'],
        _GSO_DIRECT_PAR_STATE['pSS'],
        ib0,
        ib1,
        max_block_ao,
        _GSO_DIRECT_PAR_STATE['use_1c'],
    )

def _partition_shell_ranges(mol,nparts):
    '''
    Split shells into a small number of contiguous ranges. The shell AO sizes
    are used as cheap weights so each worker gets a comparable amount of work.
    '''
    nparts = max(1, min(int(nparts), mol.nbas))
    if nparts == 1:
        return [(0, mol.nbas)]

    ao_loc = mol.ao_loc_nr()
    shell_weights = ao_loc[1:] - ao_loc[:-1]
    total_weight = int(shell_weights.sum())
    target_weight = max(1, total_weight / nparts)

    tasks = []
    ish0 = 0
    acc = 0
    remaining_parts = nparts
    for ish, weight in enumerate(shell_weights):
        acc += int(weight)
        remaining_shells = mol.nbas - (ish + 1)
        if remaining_parts > 1 and (
            acc >= target_weight or remaining_shells < (remaining_parts - 1)
        ):
            tasks.append((ish0, ish + 1))
            ish0 = ish + 1
            acc = 0
            remaining_parts -= 1
    if ish0 < mol.nbas:
        tasks.append((ish0, mol.nbas))
    return tasks

def get_fso2e_direct_par(mol,x,rp,pLL,pLS,pSS,nproc,use_1c=False):
    '''
    Parallel exact direct SOMF contraction. Each worker accumulates a shell
    range and returns partial Gso blocks that are summed in the parent.
    '''
    if nproc is None or nproc <= 1 or mol.nbas <= 1:
        return get_fso2e_direct(mol,x,rp,pLL,pLS,pSS,use_1c)

    methods = multiprocessing.get_all_start_methods()
    ctx = multiprocessing.get_context('fork' if 'fork' in methods else methods[0])
    if mol.nbas <= 3 * nproc:
        tasks = [(ish, ish+1) for ish in range(mol.nbas)]
    else:
        tasks = _partition_shell_ranges(mol, 2 * nproc)
    gsoLL = np.zeros((3,pLL.shape[0],pLL.shape[1]))
    gsoLS = np.zeros((3,pLL.shape[0],pLL.shape[1]))
    gsoSS = np.zeros((3,pLL.shape[0],pLL.shape[1]))
    logger.info(
        f"direct-par setup: processes={nproc}, tasks={len(tasks)}, "
        f"shells={mol.nbas}, use_1c={use_1c}"
    )
    progress_stride = max(1, len(tasks) // 10)
    done = 0
    par_time0 = time.time()
    with ctx.Pool(
        processes=nproc,
        initializer=_init_gso_direct_par_worker,
        initargs=(mol,pLL,pLS,pSS,use_1c,1),
    ) as pool:
        for partLL, partLS, partSS in pool.imap_unordered(_gso_direct_par_worker, tasks):
            gsoLL += partLL
            gsoLS += partLS
            gsoSS += partSS
            done += 1
            if done == 1 or done == len(tasks) or done % progress_stride == 0:
                logger.info(
                    f"direct-par progress: {done}/{len(tasks)} tasks "
                    f"finished in {time.time()-par_time0:.2f}s"
                )
    logger.info("direct-par finalize: assembling fso2e from accumulated Gso blocks")
    return _finalize_fso2e(gsoLL,gsoLS,gsoSS,x,rp)

def get_fso2e_block_par(mol,x,rp,pLL,pLS,pSS,nproc,max_block_ao=_DEFAULT_BLOCK_AO,use_1c=False):
    '''
    Parallel exact semi-direct contraction on larger AO shell blocks. This
    trades some memory for fewer integral calls and larger contraction kernels.
    '''
    blocks = _partition_shell_blocks_by_ao(mol, max_block_ao, use_1c)
    if nproc is None or nproc <= 1:
        gsoLL,gsoLS,gsoSS = _accumulate_gso_block_range(
            mol,pLL,pLS,pSS,0,len(blocks),max_block_ao,use_1c
        )
        return _finalize_fso2e(gsoLL,gsoLS,gsoSS,x,rp,get_array_module(pLL))

    methods = multiprocessing.get_all_start_methods()
    ctx = multiprocessing.get_context('fork' if 'fork' in methods else methods[0])
    ntask = max(1, min(len(blocks), int(nproc)))
    tasks = []
    start = 0
    for idx in range(ntask):
        stop = start + (len(blocks) - start + (ntask - idx) - 1) // (ntask - idx)
        tasks.append((start, stop, max_block_ao))
        start = stop
    gsoLL = np.zeros((3,pLL.shape[0],pLL.shape[1]))
    gsoLS = np.zeros((3,pLL.shape[0],pLL.shape[1]))
    gsoSS = np.zeros((3,pLL.shape[0],pLL.shape[1]))
    logger.info(
        f"block-par setup: processes={min(int(nproc), len(tasks))}, "
        f"tasks={len(tasks)}, blocks={len(blocks)}, "
        f"max_block_ao={max_block_ao}, use_1c={use_1c}"
    )
    progress_stride = max(1, len(tasks) // 10)
    done = 0
    par_time0 = time.time()
    with ctx.Pool(
        processes=min(int(nproc), len(tasks)),
        initializer=_init_gso_direct_par_worker,
        initargs=(mol,pLL,pLS,pSS,use_1c,1),
    ) as pool:
        for partLL, partLS, partSS in pool.imap_unordered(_gso_block_par_worker, tasks):
            gsoLL += partLL
            gsoLS += partLS
            gsoSS += partSS
            done += 1
            if done == 1 or done == len(tasks) or done % progress_stride == 0:
                logger.info(
                    f"block-par progress: {done}/{len(tasks)} tasks "
                    f"finished in {time.time()-par_time0:.2f}s"
                )
    logger.info("block-par finalize: assembling fso2e from accumulated Gso blocks")
    return _finalize_fso2e(gsoLL,gsoLS,gsoSS,x,rp)

def _x2c_basis_and_contraction(with_x2c, mol):
    """Return the working molecule and its map to the original AO basis."""
    # With xuncontract=True, decouple in the primitive working basis and map
    # the operator back to the original SCF AO basis. With False, decouple
    # directly in that AO basis. Set xuncontract before scalar-X2C SCF to
    # use the same decoupling space for the reference and the SOC operators.
    xmol, coeff = mol, None
    if with_x2c is not None:
        xmol, coeff = with_x2c.get_xmol(mol)
    if coeff is None:
        if xmol is not mol:
            raise NotImplementedError(
                "A separate X2C working basis requires a projection to the original AO basis"
            )
        # PySCF returns no contraction for the original AO basis with xuncontract=False.
        coeff = np.eye(mol.nao_nr())
    return xmol, coeff


def get_soDKH1_somf(myhf,
                    mol,
                    c,
                    iop='x2c',
                    include_mf2e=True,
                    mf2e_impl:Mf2eImpl='auto',
                    nproc=1,
                    use_1c=True,
                    backend="auto",
                    debug=False, *, block_fn=None
    ):
    """Construct the effective one-electron spin-orbit matrix ``Vso`` (sf-X2C or BP + SOMF) in the AO basis.

    Parameters
    ----------
    myhf : pyscf.scf.hf.SCF
        Converged molecular SCF object (recommended with ``scf.sfx2c``).
    mol : pyscf.gto.Mole
        PySCF molecule object.
    c : float
        Speed of light in atomic units.
    iop : {'x2c', 'bp'}, default='x2c'
        Relativistic spin-orbit flavor (spin-free X2C or Breit-Pauli).
    include_mf2e : bool, default=True
        Include two-electron spin-orbit mean-field (SOMF) terms.
    mf2e_impl : {'auto', 'full', 'direct', 'direct-par', 'block-par'}, default='auto'
        Two-electron SOMF contraction strategy. CPU one-center auto mode
        uses per-atom blocks or falls back to direct under memory pressure.
    nproc : int, default=1
        Number of worker processes for parallel CPU SOMF modes.
    use_1c : bool, default=True
        Use the one-center approximation for two-electron SOMF integrals.
    backend : {'auto', 'cpu', 'gpu'}, default='auto'
        GPU mode contracts AO blocks on one device using GPU4PySCF.
        PySCF evaluates the four-center integrals on the CPU.
    debug : bool, default=False
        Log extra diagnostic norms.

    Returns
    -------
    ndarray
        Effective spin-orbit operator ``Vso`` of shape ``(3, nao, nao)`` in the
        AO basis (NumPy array on CPU, CuPy array when ``backend='gpu'``).
    """
    logger.info(f"Begin to generate Vso")
    time0 = time.time()
    mode = resolve_backend(backend)
    xp = require_cupy() if mode == "gpu" else np
    xmol, contr_coeff = _x2c_basis_and_contraction(getattr(myhf, "with_x2c", None), mol)
    nb = contr_coeff.shape[0]
    resolved_impl = mf2e_impl
    est_full_mem = None
    est_block_mem = None
    est_direct_mem = None
    avail_mem = None
    if include_mf2e:
        if mode == "gpu":
            # 多进程不能共享同一个 CUDA 上下文，复用单进程 AO 分块。
            resolved_impl = "block-par"
            nproc = 1
        else:
            # X2C 解收缩会改变各原子的 AO 数，选路和实际积分都要用 xmol 的壳层布局。
            resolved_impl, est_full_mem, est_block_mem, est_direct_mem, avail_mem = _resolve_mf2e_impl(
                mf2e_impl, xmol, nb, nproc, use_1c=use_1c
            )
    logger.info(
        f"get_soDKH1_somf with iop={iop}, SOMF={include_mf2e}, "
        f"mf2e_impl={mf2e_impl}->{resolved_impl}, nproc={nproc}, "
        f"use_1c={use_1c}, (nb,nc)={contr_coeff.shape}"
    )
    if include_mf2e and est_full_mem is not None:
        logger.info(
            f"memory estimate full={_format_memory(est_full_mem)}, "
            f"block-par={_format_memory(est_block_mem)}, "
            f"direct={_format_memory(est_direct_mem)}, "
            f"available={_format_memory(avail_mem)}"
        )
    if iop == 'x2c':
        t = xmol.intor_symmetric('int1e_kin') # kinetic energy term
        v = xmol.intor_symmetric('int1e_nuc') # Nuclear attraction term
        s = xmol.intor_symmetric('int1e_ovlp') # Overlap (Metric)
        w = xmol.intor_symmetric('int1e_pnucp') # p·Vne·p
        x,rp,h1e = sfx2c1e(t, v, w, s, c)
    elif iop == 'bp':
        x = np.identity(nb)
        rp = np.identity(nb)
    else:
        raise ValueError(f"iop={iop} not in {'x2c','bp'}")
    cc = xp.asarray(contr_coeff)
    x, rp = xp.asarray(x), xp.asarray(rp)
    wso = xp.asarray(get_wso(xmol))
    a4 = 0.25/c**2 # alpha^2/4
    hso1e = get_hso1e(wso,x,rp)
    VsoDKH1 = a4*hso1e  # 式 (36) 的单电子项，下面按需加上同一表象的 SOMF 项。
    if include_mf2e:
        # 式 (50) 用自旋平均密度。纯单电子 SOC 无需构造这三个密度块。
        dm = myhf.make_rdm1()
        dm = asnumpy(dm) if xp is np else xp.asarray(dm)
        if dm.ndim == 3:
            dm = dm[0] + dm[1]
        pLL,pLS,pSS = get_p(cc @ (dm * 0.5) @ cc.T, x, rp)
        mf2e_time0 = time.time()
        limited_threads = None
        try:
            if resolved_impl != 'full':
                limited_threads = _set_pyscf_num_threads(1)
                if limited_threads is not None and limited_threads != 1:
                    logger.info(
                        f"mf2e thread control ({resolved_impl}): "
                        f"temporarily set pyscf/lib threads {limited_threads} -> 1"
                    )
            if resolved_impl == 'full':
                kint_time0 = time.time()
                kint = get_kint(xmol)
                kint_time1 = time.time()
                if debug:
                    for ic in range(3):
                        logger.info(f"ic={ic, np.linalg.norm(kint[ic]+kint[ic].transpose(2,3,0,1))}")
                fso2e_time0 = time.time()
                if use_1c:
                    fso2e = get_fso2e_1c(kint,xmol,x,rp,pLL,pLS,pSS)
                else:
                    fso2e = get_fso2e(kint,x,rp,pLL,pLS,pSS)
                fso2e_time1 = time.time()
                logger.info(
                    f"mf2e timing ({resolved_impl}): "
                    f"get_kint={kint_time1-kint_time0:.2f}s, "
                    f"get_fso2e={fso2e_time1-fso2e_time0:.2f}s, "
                    f"total={fso2e_time1-mf2e_time0:.2f}s"
                )
            elif resolved_impl == 'direct':
                fso2e = get_fso2e_direct(xmol,x,rp,pLL,pLS,pSS,use_1c,xp)
                mf2e_time1 = time.time()
                logger.info(f"mf2e timing ({resolved_impl}): total={mf2e_time1-mf2e_time0:.2f}s")
            elif resolved_impl == 'direct-par':
                fso2e = get_fso2e_direct_par(xmol,x,rp,pLL,pLS,pSS,nproc,use_1c)
                mf2e_time1 = time.time()
                logger.info(f"mf2e timing ({resolved_impl}, nproc={nproc}): total={mf2e_time1-mf2e_time0:.2f}s")
            elif resolved_impl == 'block-par':
                if block_fn is None:
                    block_fn = get_fso2e_block_par
                fso2e = block_fn(xmol,x,rp,pLL,pLS,pSS,nproc,use_1c=use_1c)
                mf2e_time1 = time.time()
                logger.info(f"mf2e timing ({resolved_impl}, nproc={nproc}): total={mf2e_time1-mf2e_time0:.2f}s")
            else:
                raise ValueError(f"mf2e_impl={mf2e_impl} not in {'auto','full','direct','direct-par','block-par'}")
        finally:
            if resolved_impl != 'full':
                _restore_pyscf_num_threads(limited_threads)
        VsoDKH1 += a4*(fso2e)

    if debug:
        for ic in range(3):
            tmp = hso1e[ic]
            logger.info(f"{ic} hso1e  norm={np.linalg.norm(asnumpy(tmp)):.12e}, "
                f"Norm(tmp+tmp.T)={np.linalg.norm(asnumpy(tmp + tmp.T)):.12e}")
            if include_mf2e:
                tmp = fso2e[ic]
                logger.info(f"{ic} fso2e  norm={np.linalg.norm(asnumpy(tmp)):.12e}, "
                    f"Norm(tmp+tmp.T)={np.linalg.norm(asnumpy(tmp + tmp.T)):.12e}")
                tmp = xp.asarray(hso1e[ic]) + fso2e[ic]
                logger.info(f"{ic} vso2e  norm={np.linalg.norm(asnumpy(tmp)):.12e}, "
                    f"Norm(tmp+tmp.T)={np.linalg.norm(asnumpy(tmp + tmp.T)):.12e}")

    # 解收缩时 cc 为矩形。先缩小右侧 AO 维，再投影回 SCF 基组。
    VsoDKH1contr = cc.T @ (VsoDKH1 @ cc)
    if debug:
        for ic in range(3):
            tmp = VsoDKH1contr[ic]
            logger.info(f"{ic} VsoDKH1contr  norm={np.linalg.norm(asnumpy(tmp)):.12e}, "
                f"Norm(tmp+tmp.T)={np.linalg.norm(asnumpy(tmp + tmp.T)):.12e}")
    time1 = time.time()
    logger.info(f"End of generating Vso, cost time={time1-time0:.2f}s")
    return VsoDKH1contr


def _one_center_blocks(mol, x, rp, pLL, pLS, pSS, nproc, max_block_ao=_DEFAULT_BLOCK_AO, use_1c=False):
    """Reuse shell-equivalent one-center integrals for distinct atomic densities."""
    from ..ad_property.molecular.soc_integrals import _cross

    atoms = mol.aoslice_by_atom()
    if (not use_1c or (nproc or 1) > 1 or mol.cart or
            any(h <= l or h-l > max_block_ao for _, _, l, h in atoms)):
        return get_fso2e_block_par(mol, x, rp, pLL, pLS, pSS, nproc, max_block_ao, use_1c)
    xp = get_array_module(pLL)
    # Identical shell records including exponent/coefficient pointers in this mol
    # imply identical translated one-center integrals. Densities remain atom specific.
    groups = {}
    for i, j, l, h in atoms:
        groups.setdefault(mol._bas[i:j, 1:].tobytes(), []).append((i, j, slice(l, h)))
    g = xp.zeros((3, 3, *pLL.shape))
    for group in groups.values():
        i, j, _ = group[0]
        k = xp.asarray(_cross(mol.intor("int2e_ip1ip2_sph", shls_slice=(i, j)*4)))
        ll, ls, ss = (xp.stack([p[q, q] for _, _, q in group]) for p in (pLL, pLS, pSS))

        def field(indices, density):
            return xp.einsum("c" + indices + ",alk->acmn", k, density)

        a = -2 * field("lmkn", ss)
        b = -field("mlkn", ls) - field("lmkn", ls)
        c = 2 * (field("mlnk", ll) - field("mnkl", ll) - field("mnlk", ll))
        for idx, (_, _, q) in enumerate(group):
            g[0, :, q, q], g[1, :, q, q], g[2, :, q, q] = a[idx], b[idx], c[idx]
    return _finalize_fso2e(*g, x, rp, xp)
