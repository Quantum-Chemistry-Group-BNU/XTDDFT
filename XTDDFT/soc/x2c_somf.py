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

from ...utils.backend import asnumpy, require_cupy, resolve_backend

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
                                      dtype=np.float64):
    '''
    Estimate the peak memory for block-par. The dominant cost is the temporary
    block integral tensor plus one set of accumulated Gso matrices per worker.
    '''
    itemsize = np.dtype(dtype).itemsize
    block_ao = min(int(max_block_ao), int(nb))
    block_dominant = (9 + 3) * (block_ao ** 4) * itemsize
    worker_gso = 9 * nb * nb * itemsize
    shared = (12 * nb * nb + 3 * nb * nb * nb) * itemsize
    workers = max(1, int(nproc))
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

def _resolve_mf2e_impl(mf2e_impl, mol, nb, nproc=1, max_block_ao=_DEFAULT_BLOCK_AO):
    if mf2e_impl != 'auto':
        return mf2e_impl, None, None, None, None
    ao_loc = mol.ao_loc_nr()
    max_shell_ao = int((ao_loc[1:] - ao_loc[:-1]).max())
    estimated = _estimate_full_mf2e_memory_bytes(nb)
    block_estimated = _estimate_block_mf2e_memory_bytes(nb, max_block_ao, nproc)
    direct_estimated = _estimate_direct_mf2e_memory_bytes(nb, max_shell_ao)
    available = _get_available_memory_bytes()
    if available is None:
        return 'block-par', estimated, block_estimated, direct_estimated, available
    if estimated < 0.7 * available:
        return 'full', estimated, block_estimated, direct_estimated, available
    if block_estimated < 0.7 * available:
        return 'block-par', estimated, block_estimated, direct_estimated, available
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
    sh = np.linalg.inv(inv12(s)) # s^{1/2}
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
    nb = x.shape[0]
    hso1e = np.zeros((3,nb,nb))
    for ic in range(3):
        hso1e[ic] = reduce(np.dot,(rp.T,x.T,wso[ic],x,rp))
    return hso1e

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
    nb = x.shape[0]
    fso2e = xp.zeros((3,nb,nb))
    for ic in range(3):
        fso2e[ic] = gsoLL[ic] + gsoLS[ic].dot(x) + x.T.dot(-gsoLS[ic].T) + x.T.dot(gsoSS[ic].dot(x))
        fso2e[ic] = reduce(xp.dot,(rp.T,fso2e[ic],rp))
    return fso2e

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
    sh0 = 0
    ao0 = ao_loc[0]
    atom0 = mol.bas_atom(sh0) if use_1c and mol.nbas > 0 else None
    
    if use_1c:
        shells = []
        atoms = []
        for ia in range(mol.natm): # [i,j] i:atoms, j:shells
            tmp_shell = [ish for ish in range(mol.nbas) if mol.bas_atom(ish) == ia]
            tmp_atom = mol.elements[ia]
            if tmp_atom not in atoms:
                atoms.append(mol.elements[ia])
                shells = shells + tmp_shell 
    else:
        shells = list(range(mol.nbas))
    for sh1 in shells:
        if use_1c and sh1 < shells[-1]+1 and mol.bas_atom(sh1) != atom0: # mol.bas_atom(sh1)!=atom0: can't split same atom shell in different blcok
            sh1_id = shells.index(sh1)
            blocks.append((sh0, shells[sh1_id-1]+1)) # next atom, not include sh1
            sh0 = sh1
            ao0 = ao_loc[sh0]
            atom0 = mol.bas_atom(sh0)
            continue
        aocur = ao_loc[sh1] - ao0 # how many AO have store
        if aocur > max_block_ao and sh1 - 1 > sh0 and sh1 < shells[-1]+1: # up to max_block_ao
            blocks.append((sh0, sh1 - 1))
            sh0 = sh1 - 1
            ao0 = ao_loc[sh0]
            atom0 = mol.bas_atom(sh0) if use_1c else None
    blocks.append((sh0, shells[-1] + 1))
    return blocks

def _accumulate_gso_block_range(mol,pLL,pLS,pSS,ib0,ib1,max_block_ao,use_1c=False):
    nb = pLL.shape[0]
    gsoLL = np.zeros((3,nb,nb))
    gsoLS = np.zeros((3,nb,nb))
    gsoSS = np.zeros((3,nb,nb))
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
            atom_id = mol.bas_atom(ish0) # find atom id base on ish0
            atom_name = mol.elements[atom_id] # atom name, and shell id in atom
            ref_shells = [ish for ish in range(mol.nbas) if mol.bas_atom(ish) == atom_id]
            atom_shell_id = ref_shells.index(ish0)
            if use_1c:
                shifts = []
                for ia in range(mol.natm): # all atoms
                    if mol.elements[ia] != atom_name:
                        continue
                    atom_shells = [ish for ish in range(mol.nbas) if mol.bas_atom(ish) == ia]
                    shift = ao_loc[atom_shells[atom_shell_id]] - i0
                    shifts.append(shift)
            else:
                shifts = [0]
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
                        for shift in shifts: 
                            for ic in range(3):
                                gsoLL[ic, j0+shift:j1+shift, l0+shift:l1+shift] += -2. * np.einsum(
                                    'lmkn,lk->mn', kblk[ic], pSS[i0+shift:i1+shift,k0+shift:k1+shift]
                                )
                                gsoLS[ic, i0+shift:i1+shift, l0+shift:l1+shift] += -np.einsum(
                                    'mlkn,lk->mn', kblk[ic], pLS[j0+shift:j1+shift,k0+shift:k1+shift]
                                )
                                gsoLS[ic, j0+shift:j1+shift, l0+shift:l1+shift] += -np.einsum(
                                    'lmkn,lk->mn', kblk[ic], pLS[i0+shift:i1+shift,k0+shift:k1+shift]
                                )
                                gsoSS[ic, i0+shift:i1+shift, j0+shift:j1+shift] += -2. * np.einsum(
                                    'mnkl,lk->mn', kblk[ic], pLL[l0+shift:l1+shift,k0+shift:k1+shift]
                                )
                                gsoSS[ic, i0+shift:i1+shift, j0+shift:j1+shift] += -2. * np.einsum(
                                    'mnlk,lk->mn', kblk[ic], pLL[k0+shift:k1+shift,l0+shift:l1+shift]
                                )
                                gsoSS[ic, i0+shift:i1+shift, k0+shift:k1+shift] += 2. * np.einsum(
                                    'mlnk,lk->mn', kblk[ic], pLL[j0+shift:j1+shift,l0+shift:l1+shift]
                                )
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
        return _finalize_fso2e(gsoLL,gsoLS,gsoSS,x,rp)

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
                    debug=False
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
        Two-electron SOMF contraction strategy.
    nproc : int, default=1
        Number of worker processes for parallel CPU SOMF modes.
    use_1c : bool, default=True
        Use the one-center approximation for two-electron SOMF integrals.
    backend : {'auto', 'cpu', 'gpu'}, default='auto'
        Execution backend for contractions. ``'gpu'`` forces the serial direct
        two-electron contraction using CuPy arrays.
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
    nc = contr_coeff.shape[1]
    resolved_impl = mf2e_impl
    est_full_mem = None
    est_block_mem = None
    est_direct_mem = None
    avail_mem = None
    if include_mf2e:
        if mode == "gpu":
            resolved_impl = "direct"
            logger.info(
                "get_soDKH1_somf: GPU backend uses the serial direct fso2e; "
                "multiprocessing impls (direct-par/block-par) are CPU-only"
            )
        else:
            resolved_impl, est_full_mem, est_block_mem, est_direct_mem, avail_mem = _resolve_mf2e_impl(
                mf2e_impl, xmol, nb, nproc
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
    dm = myhf.make_rdm1()
    # Spin-Averaged for ROHF or UHF
    if len(dm.shape)==3: 
        dm = (dm[0]+dm[1])/2.
    else: # Here the DM matrix element is 1 or 1/2 or 0, not 2, 1, 0
        dm = dm/2.
    dm = reduce(np.dot,(contr_coeff,dm,contr_coeff.T))
    pLL,pLS,pSS = get_p(dm,x,rp) # ref.(50)
    if mode == "gpu":
        pLL = xp.asarray(pLL)
        pLS = xp.asarray(pLS)
        pSS = xp.asarray(pSS)
    wso = get_wso(xmol)
    # Make combination Hsd = hso1e + fso2e ref.(36)
    a4 = 0.25/c**2 # alpha^2/4
    hso1e = get_hso1e(wso,x,rp)
    VsoDKH1 = a4*(hso1e)
    if mode == "gpu":
        VsoDKH1 = xp.asarray(VsoDKH1)
    if include_mf2e:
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
                fso2e = get_fso2e_block_par(xmol,x,rp,pLL,pLS,pSS,nproc,use_1c=use_1c)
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

    cc = xp.asarray(contr_coeff)
    VsoDKH1contr = xp.zeros((3,nc,nc))
    for ic in range(3):
        VsoDKH1contr[ic] = reduce(xp.dot,(cc.T,VsoDKH1[ic],cc))
    if debug:
        for ic in range(3):
            tmp = VsoDKH1contr[ic]
            logger.info(f"{ic} VsoDKH1contr  norm={np.linalg.norm(asnumpy(tmp)):.12e}, "
                f"Norm(tmp+tmp.T)={np.linalg.norm(asnumpy(tmp + tmp.T)):.12e}")
    time1 = time.time()
    logger.info(f"End of generating Vso, cost time={time1-time0:.2f}s")
    return VsoDKH1contr
