"""Spin-orbit state-interaction matrix builder and diagonalizer across ``|GS>``, ``|So>``, ``|S+>``, and ``|S->``."""

# General SOC state interaction: |GS> |So> |S+> |S-> blocks.
# Original implementation: Bohan Zhang @BNU 2025.11.07.
# Refactored for XTDDFT: transition dipole blocks are computed by the
# local method classes (XTDA/XSF_TDA_down/SF_TDA_up) and passed as tdm_blocks.
import time

import numpy as np
from math import sqrt as sqrt
sqrt2 = sqrt(2)

from typing import Optional, Union
from pyscf import scf, dft
from opt_einsum import contract as einsum

from ..base import _molecular_ground_dipole
from ...utils.backend import asnumpy, get_array_module, require_cupy, resolve_backend
from ...utils.unit import au2D, eV2cm_1, ha2eV

try:
    from loguru import logger
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

from sympy import Rational
from sympy.physics.wigner import wigner_3j

def _to_halfint(value, tol=1e-8):
    '''
    Convert a float-like spin quantum number to an exact Sympy half-integer.
    '''
    value = float(value)
    twice = round(2 * value)
    if abs(2 * value - twice) > tol:
        raise ValueError(f"expecting integer or half-integer, got {value}")
    return Rational(int(twice), 2)

def w(S,M,Sprime,Mprime):
    '''
    Calculate w(S,M,S',M') geo-factor by using Sympy
    '''
    S = _to_halfint(S)
    M = _to_halfint(M)
    Sprime = _to_halfint(Sprime)
    Mprime = _to_halfint(Mprime)

    phase_exp = S - M
    if phase_exp.q != 1:
        raise ValueError(f"S-M must be an integer, got {phase_exp}")
    phase = -1 if phase_exp.p % 2 else 1

    denom = wigner_3j(S,1,Sprime,-S,S-Sprime,Sprime)
    if abs(float(denom.doit().evalf()))<1e-9:
        return 0.
    else:
        num = wigner_3j(S,1,Sprime,-M,M-Mprime,Mprime)
        return float((phase * num / denom).evalf())

def symm_matrix(h):
    '''
    Fill the lower triangle of the matrix using the upper triangle
    '''
    xp = get_array_module(h)
    return xp.triu(h) + xp.triu(h, 1).T.conjugate()

States_list = ['|GS>', '|S->', '|So>', '|S+>']

class SI_driver():
    """Spin-orbit state-interaction driver across ``|GS>``, ``|S->``, ``|So>``, and ``|S+>`` blocks.

    Parameters
    ----------
    mf : pyscf.scf.hf.SCF
        Reference RHF/ROHF/RKS/ROKS object from PySCF (required; must provide ``mf.mol``).
    S : float
        Reference total spin quantum number (required; must equal ``mol.spin / 2``).
    Vso : numpy.ndarray
        One-electron effective spin-orbit integrals transformed into the **MO basis**
        (shape ``(3, nmo, nmo)``; see Mol. Phys. 111(24), 3741-3755).
    ngs : {0, 1}, default=1
        Include (``1``) or exclude (``0``) the reference ground state ``|GS>``.
    states : dict, optional
        Mapping from block keys (``'|GS>'``, ``'|S->'``, ``'|So>'``, ``'|S+>'``)
        to lists of ``(energy_ha, ci_vector)`` tuples.
    cal_osc : bool, default=False
        Whether to build and transform the spin-orbit coupled transition dipole
        tensor (``self.dmso``) for oscillator-strength summaries.
    tdm_blocks : dict, optional
        Precomputed transition dipole blocks (``{'gs_so', 'so', 'sm', 'sp'}``)
        from ``XTDA``, ``XSF_TDA_down``, and ``SF_TDA_up``. Required when ``cal_osc=True``.
    backend : {'auto', 'cpu', 'gpu'}, default='auto'
        Array backend used for state-interaction contractions.
    """
    def __init__(
            self,
            mf: Optional[Union[
                scf.hf.RHF,
                scf.rohf.ROHF,
                dft.rks.RKS,
                dft.roks.ROKS
            ]] = None,
            S: float = None,
            Vso: np.ndarray = None,
            ngs: Optional[Union[int, bool]] = 1,
            states: Optional[dict] = None,
            cal_osc:bool = False,
            tdm_blocks: Optional[dict] = None,
            backend: str = "auto",
    ) -> None:
        super().__init__()
        self.mf = mf
        self.mol = mf.mol
        self.cal_osc = bool(cal_osc)
        mode = resolve_backend(backend)
        self.backend = mode
        self.xp = require_cupy() if mode == "gpu" else np
        # Spin and corresponding relationship
        self.S = S
        if not np.isclose(self.S, self.mol.spin / 2.0):
            raise ValueError("S must equal mol.spin / 2")
        self.str2S = {'|GS>': self.S, '|So>': self.S, '|S+>': self.S+1, '|S->': self.S-1}
        self.S2str = {(self.S, 1):'|GS>', (self.S, 0):'|So>', (self.S+1, 0):'|S+>', (self.S-1, 0):'|S->'}
        # Vso to hm
        self.hm = self.cal_hm(Vso)
        if self.cal_osc:
            if tdm_blocks is None:
                raise ValueError("tdm_blocks is required when cal_osc=True")
            self._tdm_gs_so = self.xp.asarray(tdm_blocks["gs_so"])
            self._tdm_so = self.xp.asarray(tdm_blocks["so"])
            self._tdm_sm = (None if tdm_blocks.get("sm") is None
                            else self.xp.asarray(tdm_blocks["sm"]))
            self._tdm_sp = self.xp.asarray(tdm_blocks["sp"])
            self.mu_nuc = self.xp.asarray(_molecular_ground_dipole(mf))
        # check state label
        self.ngs = ngs
        states = {} if states is None else states
        self.states = {
            key: [(e, self.xp.asarray(x)) for e, x in values]
            for key, values in states.items()
        }
        # deal with Ground state
        if int(ngs) == 0:
            self.states['|GS>'] = []
        elif int(ngs) == 1:
            self.states['|GS>'] = [(0.0, self.xp.array([1.0]))]
        for key in ('|So>', '|S+>', '|S->'):
            if key not in self.states:
                self.states[key] = []
        # calculate nc, no, nv and corresponding slice
        self.cal_dims()

    def kernel(self,printnum=100):
        """Build and diagonalize the effective spin-orbit Hamiltonian.

        Parameters
        ----------
        printnum : int, default=100
            Maximum number of spin-orbit states printed in the summary tables.

        Returns
        -------
        eso : numpy.ndarray
            Spin-orbit coupled eigenvalues in Hartree.
        vso : numpy.ndarray
            Spin-orbit coupled eigenvectors.
        """
        logger.info(f"Perform SI calculation with Si={self.S}")
        time0 = time.time()
        self.heff = asnumpy(self.make_heff())
        self.hso = asnumpy(self.hso)
        if self.cal_osc:
            self.dm = asnumpy(self.dm)
        self.Omega = asnumpy(self.Omega)
        logger.info(f"Begin to diag Omega+hso --{self.heff.shape}--")
        logger.info(f"{'='*20} Heff diagonalization {'='*20}")
        time1 = time.time()
        # heff is tiny (<~300); keep the final eigh on CPU for exact
        # reproducibility while the heavy einsums run on the selected backend.
        import scipy
        self.eso, self.vso = scipy.linalg.eigh(self.heff, driver='evd')
        if self.cal_osc:
            self.dmso = einsum('pi,pqn,ql->iln', self.vso.conjugate(), self.dm, self.vso)
        self.esf = np.diag(self.vso.T.conjugate() @ self.Omega @ self.vso).real
        time2 = time.time()
        self.codetime = time2-time0
        logger.info(f"End diagonalization, cost time {time2-time1:.2f}s")
        logger.info(f"End SI calculation, cost time {self.codetime:.2f}s")
        self.summary(printnum)
        # self.summary_osc(20)
        return self.eso, self.vso
    
    def summary(self,printnum=100):
        logger.info(f"{'='*16} Basic setting {'='*16}")
        logger.info(f"Time cost {self.codetime:.2f}s")
        logger.info(f"|Ref⟩ with S = Sz = {self.S}")
        logger.info(f"|Ref⟩ with E (in Hatree) = {self.mf.e_tot}")
        logger.info(f"Interaction among {self.nSm} |S-⟩, {self.ngs} |GS⟩, {self.nSo} |So⟩, {self.nSp} |S+⟩.")
        logger.info(f"{'='*18} Summary of S I calculation {'='*18}")
        print(f"  No   i-th   Excited state    v**2        Esf(eV)       Eso(eV)     En-E1(eV)    En-E1(cm-1)")
        for i, e in enumerate(self.eso[:printnum]):
            str_state, e_sf = self.v2state(self.vso[:,i])
            print(f"{i:4d} {str_state}  {e_sf*ha2eV:>12.8f}  {self.eso[i]*ha2eV:>12.8f}     {((self.eso[i]-self.eso[0])*ha2eV):>10.8f}    {((self.eso[i]-self.eso[0])*ha2eV*eV2cm_1):>10.2f}")
    
    def summary_osc(self,printnum=100,unit='eV'):
        logger.info(f"{'='*16} Dipole moments and Oscillator strength {'='*16}")
        # print(f" I-th     J-th         X              Y              Z              f(I,J)")
        for i, ei in enumerate(self.eso[:printnum]):
            for j, ej in enumerate(self.eso[:printnum]):
                self.print_osc_local(i,j,unit)

    def print_osc_local(self,i,j,unit_='eV'):
        if not self.cal_osc: raise ValueError(f"You must set `cal_osc=True` to calculate Dipole moments and Oscillator strength!")
        if unit_ == 'au':
            trans_unit = 1.
        elif unit_ == 'eV':
            trans_unit = ha2eV
        elif unit_ == 'debye':
            trans_unit = au2D
        dm = self.dmso[i,j,:]
        dE = self.eso[j]-self.eso[i]
        dmu = dm.T.conjugate()@dm
        f = ((2/3)*(dE)*dmu).real
        print(f'\n[{i:>3d}] <--- [{j:>3d}]: |rij|**2={dmu.real:<10.8f}, △E = {dE*trans_unit:>10.8f} {unit_}, f = {f:<10.8f}')
        print(f"                          X           Y           Z")
        print(f"              Real   {dm[0].real:>8.4f}    {dm[1].real:>8.4f}    {dm[2].real:>8.4f}")
        print(f"              Imag   {dm[0].imag:>8.4f}    {dm[1].imag:>8.4f}    {dm[2].imag:>8.4f}")
        print('-'*50)
        return dE, f

    def print_hso_local(self,SML,SMR):
        SL, ML, iL, igsL = SML
        SR, MR, iR, igsR = SMR
        strL = self.S2str[(SL, igsL)]
        strR = self.S2str[(SR, igsR)]
        marker = '⟨' + strL[1:-1] + f" {ML:.1f} {iL}|hso|" + strR[1:-1] + f" {MR:.1f} {iR}⟩"
        # hso = self.hso[L_pos,R_pos]
        hso = self.hso[self.cal_hso_pos(SL, ML, iL, igsL,SR, MR, iR, igsR)]
        print(f"{marker} = {hso:.8f} Ha. = {hso*ha2eV:.8f} eV = {hso*ha2eV*eV2cm_1:.8f} cm-1")
    
    def print_hso(self,debug=0):
        for L_pos in range(0,self.dim_hso,1):
            for R_pos in range(L_pos,self.dim_hso,1):
                if debug: print(f"(L,R)={(L_pos,R_pos)}")
                SML = self.cal_pos(L_pos)
                SMR = self.cal_pos(R_pos)
                self.print_hso_local(SML,SMR)
    
    def v2state(self,v):
        """Return the dominant spin-free state label and energy for an ``Heff`` eigenvector ``v``."""
        v2 = (v.T.conjugate()*v).real
        pos = np.argmax(v2)
        S, M, ith, igs = self.cal_pos(pos)
        strS = self.S2str[(S, igs)] # e.g. |So>
        state_str = f'{ith:>3d}-th   ' + strS[:-1] + f', {M:+.1f}⟩      {100*v2[pos]:>5.1f}%'
        # e.g. ' 99-th    |So, +0.5⟩  95.3%'
        # Esf
        esf = self.states[strS][ith][0]
        return state_str, esf
    
    def cal_hm(self, Vso):
        '''
        Transfer Vso to hm
        '''
        Vso = self.xp.asarray(Vso)
        hm = self.xp.zeros((*Vso.shape[1:], 3), dtype=np.complex128)
        hm[...,0]  =  1j*Vso[0,:,:] - Vso[1,:,:] # h^1
        hm[...,1]  =  1j*Vso[2,:,:]*sqrt2 # h^0
        hm[...,2]  = -1j*Vso[0,:,:] - Vso[1,:,:] # h^-1
        if not bool(self.xp.allclose(hm[..., 0], hm[..., -1].conjugate())):
            raise ValueError("Vso does not satisfy the h(+1)/h(-1) symmetry")
        if not bool(self.xp.allclose(hm[..., 1], -hm[..., 1].conjugate())):
            raise ValueError("Vso does not satisfy the h(0) anti-Hermitian symmetry")
        return hm[...,::-1]
    
    # Transition dipoles come from the local method classes via tdm_blocks.

    def cal_dims(self) -> None:
        '''
        Calculate some dimesions
        '''
        self.norb = self.hm.shape[0]
        self.nelec = self.mol.nelectron
        Smax = int(self.S*2)
        self.n = (self.nelec-Smax)//2, Smax, self.norb-(self.nelec-Smax)//2-Smax
        self.nc,self.no,self.nv = self.n
        # delta
        self.delta_c = self.xp.eye(self.nc)
        self.delta_o = self.xp.eye(self.no)
        self.delta_v = self.xp.eye(self.nv)
        self.slc = slice(0,self.nc,1)
        self.slo = slice(self.nc,self.nc+self.no,1)
        self.slv = slice(self.nc+self.no,self.norb,1)
        self.sl = (self.slc, self.slo, self.slv)
        logger.info(f"Slice of orbitals:")
        logger.info(f"slc {self.slc} length: {self.nc}")
        logger.info(f"slo {self.slo} length: {self.no}")
        logger.info(f"slv {self.slv} length: {self.nv}")
        if self.nc + self.no + self.nv != self.norb:
            raise ValueError("inconsistent core/open/virtual orbital dimensions")
        self.cv = self.nc * self.nv
        self.co = self.nc * self.no
        self.ov = self.no * self.nv
        self.oo = self.no * self.no
        self.o1o2 = self.no * (self.no-1)
        self.o1o1 = self.no-1
        # make slice
        ## |S->
        self.dim_Sm = self.cv+self.co+self.ov+self.oo+self.no
        self.sl_S_1_dim0 = slice(0, self.cv, 1)
        self.sl_S_1_dim1 = slice(self.cv, self.cv+self.co, 1)
        self.sl_S_1_dim2 = slice(self.cv+self.co, self.cv+self.co+self.ov, 1)
        self.sl_S_1_dim3 = slice(self.cv+self.co+self.ov, self.cv+self.co+self.ov+self.oo, 1)
        self.sl_S_1_dim4 = slice(self.cv+self.co+self.ov+self.oo, self.cv+self.co+self.ov+self.oo+self.no, 1)
        # self.sl_S_1_dim4 = slice(self.cv+self.co+self.ov+self.oo, self.cv+self.co+self.ov+self.o1o2+self.o1o1, 1)
        logger.info(f"Slice of |S-⟩ is")
        logger.info(f"|S-⟩ CV(1):   Slice {self.sl_S_1_dim0}, length: {self.cv}")
        logger.info(f"|S-⟩ CO(1):   Slice {self.sl_S_1_dim1}, length: {self.co}")
        logger.info(f"|S-⟩ OV(1):   Slice {self.sl_S_1_dim2}, length: {self.ov}")
        logger.info(f"|S-⟩ O1O2(1): Slice {self.sl_S_1_dim3}, length: {self.oo}")
        logger.info(f"|S-⟩ O1O1(1): Slice {self.sl_S_1_dim4}, length: {self.no}")
        ## |S>
        self.dim_So = self.cv+self.co+self.ov+self.cv
        self.sl_S_dim0 = slice(0, self.cv, 1)
        self.sl_S_dim1 = slice(self.cv, self.cv+self.co, 1)
        self.sl_S_dim2 = slice(self.cv+self.co, self.cv+self.co+self.ov, 1)
        self.sl_S_dim3 = slice(self.cv+self.co+self.ov, self.cv+self.co+self.ov+self.cv, 1)
        logger.info(f"Slice of |So⟩ is")
        logger.info(f"|So⟩ CV(0):   Slice {self.sl_S_dim0}, length: {self.cv}")
        logger.info(f"|So⟩ CO(0):   Slice {self.sl_S_dim1}, length: {self.co}")
        logger.info(f"|So⟩ OV(0):   Slice {self.sl_S_dim2}, length: {self.ov}")
        logger.info(f"|So⟩ CV(1):   Slice {self.sl_S_dim3}, length: {self.cv}")
        ## |S+>
        logger.info(f"Slice of |S+⟩ is")
        self.dim_Sp = self.cv
        logger.info(f"|S+⟩ CV(1):                           length: {self.cv}")
        # hso pos
        self.nGS = self.ngs
        self.nSo = len(self.states['|So>'])
        self.nSp = len(self.states['|S+>'])
        self.nSm = len(self.states['|S->'])
        self.dim0 = int((2*self.S-1)*self.nSm)
        self.dim1 = int((2*self.S-1)*self.nSm + (2*self.S+1)*self.nGS)
        self.dim2 = int((2*self.S-1)*self.nSm + (2*self.S+1)*(self.nGS+self.nSo))
        self.dim3 = int((2*self.S-1)*self.nSm + (2*self.S+1)*(self.nGS+self.nSo) + (2*self.S+3)*(self.nSp))
        self.dim_hso = int((2*self.S-1)*self.nSm + (2*self.S+1)*(self.nGS+self.nSo) + (2*self.S+3)*self.nSp)
        self.str2dim = {'|S->': 0,'|GS>': self.dim0,'|So>': self.dim1,'|S+>': self.dim2}
        self.str2nS = {'|S->': self.nSm,'|GS>': self.nGS,'|So>': self.nSo,'|S+>': self.nSp}
        logger.info(f"Interaction among {self.nSm} |S-⟩, {self.ngs} |GS⟩, {self.nSo} |So⟩, {self.nSp} |S+⟩.")

    def cal_hso_pos(self,SL,ML,Li,igsL,SR,MR,Ri,igsR,debug=0):
        """Return the ``(row, col)`` index in ``hso`` for bra ``(SL, ML, Li, igsL)`` and ket ``(SR, MR, Ri, igsR)``."""
        L_index = self.S2str[(SL,igsL)] # e.g. |So>
        R_index = self.S2str[(SR,igsR)]
        L_dim = self.str2dim[L_index] # begin of this kind of state
        R_dim = self.str2dim[R_index]
        L_Mnum = ML+SL # the (L_Mnum)-th M
        R_Mnum = MR+SR
        L_length = self.str2nS[L_index]
        R_length = self.str2nS[R_index]
        L_pos = int(L_dim + L_Mnum*L_length + Li)
        R_pos = int(R_dim + R_Mnum*R_length + Ri)
        if debug:
            logger.debug(f"(SL,ML,Li,igsL,SR,MR,Ri,igsR) = {(SL,ML,Li,igsL,SR,MR,Ri,igsR)}")
            logger.debug(f"state={L_index}, begin={L_dim}, {int(L_Mnum)}-M, foot-length={L_length}")
        return (L_pos, R_pos)

    def cal_pos_hso(self,L_pos,R_pos):
        '''
        Given position in hso (L_pos,R_pos)
        Return the quantum number (S,M,i,igs) of bra and ket,
        which is correspondig to matrix in func `cal_hso_pos`
        '''
        return (*self.cal_pos(L_pos), *self.cal_pos(R_pos))
    
    def cal_pos(self,pos):
        igs = 0
        if 0<=pos<self.dim0: # |S->
            S = self.S-1
            M, ith = divmod(pos, self.nSm)
        elif self.dim0<=pos<self.dim1: # |GS>
            pos = pos-self.dim0
            S = self.S
            M = pos
            ith = 0
            igs = 1
        elif self.dim1<=pos<self.dim2: # |So>
            pos = pos-self.dim1
            S = self.S
            M, ith = divmod(pos, self.nSo)
        elif self.dim2<=pos<self.dim_hso: # |S+>
            pos = pos-self.dim2
            S = self.S+1
            M, ith = divmod(pos, self.nSp)
        else:
            raise ValueError(f"position {pos} out of range (dim_hso={self.dim_hso})")
        M = -S + M
        return (S,M,ith,igs)
    
    def make_heff(self):
        '''
        Construct Heff = hso + Omega
        '''
        logger.info(f"{'='*20} Begin to make heff {'='*20}")
        logger.info(f"dim of Heff = {self.dim_hso}")
        time0 = time.time()
        if self.cal_osc:
            self.dm = self.xp.zeros((self.dim_hso, self.dim_hso,3,))
        hso = self.xp.zeros((self.dim_hso, self.dim_hso,),dtype=np.complex128)
        Omega = self.xp.zeros((self.dim_hso, self.dim_hso,))
        count = 0
        n_sum = int((self.dim_hso**2+self.dim_hso)//2)
        progress_stride = max(1, n_sum // 10)
        # 不同激发根可有相同的 (S, M)。本次构造只缓存与激发态序号无关的 w，
        # 每个态对的电子矩阵元 h 和跃迁偶极 d 仍须分别计算。
        factors = {}
        twice_spin = {label: int(2 * _to_halfint(s)) for label, s in self.str2S.items()}
        for L_index in States_list: # [L_index]: |S->, |GS>, |So>, |S+> Different [SL]
            SL = self.str2S[L_index]
            for Li, L_value in enumerate(self.states[L_index]): # [L_value]: Different eigenvecter for fixed SL
                L = (L_index, L_value)
                for R_index in States_list: # [R_index]: |S->, |GS>, |So>, |S+> Different [SR]
                    SR = self.str2S[R_index]
                    for Ri, R_value in enumerate(self.states[R_index]): # [R_value]: Different eigenvecter for fixed SR
                        R = (R_index, R_value)
                        # ============ construct matrix element ============
                        h, exitcode = self.make_hso_local(SL,SR,L,R) # <Phi|hm|Phi> without geo-factor w(SL,ML,SR,MR)
                        if self.cal_osc:
                            d = self.make_dm_local(SL,SR,Li,Ri,L,R) # <Phi|Ol|Phi>
                        # 用整数枚举 2M，步长 2 对应 ΔM=1。整数和半整数自旋共用同一循环，
                        # 计算矩阵位置、选择定则和 Wigner 因子时再换回实际的 M 值。
                        sl2, sr2 = twice_spin[L_index], twice_spin[R_index]
                        for ml2 in range(-sl2, sl2 + 1, 2):
                            ML = ml2 * 0.5
                            for mr2 in range(-sr2, sr2 + 1, 2):
                                MR = mr2 * 0.5
                                igsL, igsR = 0, 0
                                if L[0] == '|GS>': igsL = 1
                                if R[0] == '|GS>': igsR = 1
                                # Obtain posision of hm (L,R)
                                Lpos, Rpos = self.cal_hso_pos(SL,ML,Li,igsL,SR,MR,Ri,igsR)
                                if Lpos <= Rpos: # For only upper triangle
                                    # Debug
                                    # logger.debug(f"(SL,ML,Li,igsL,SR,MR,Ri,igsR) = {(SL,ML,Li,igsL,SR,MR,Ri,igsR)}")
                                    # logger.debug(f"Lpos={Lpos}({L_index}, {float(ML)}, {Li}-th),\
                                    #                 Rpos={Rpos}({R_index}, {float(MR)}, {Ri}-th)")
                                    # -----------------------------------------------------
                                    # make sure that hso_so is calculated only once.
                                    if not exitcode == 1:
                                        logger.warning(f"exitcode={exitcode}, check hso!")
                                    # check out |M'-M|<=1 condition
                                    if abs(MR-ML)<=1 and abs(SR-SL)<=1:
                                        # w 含左态相位 (-1)^(S_L-M_L)，交换左右态可能变号，键须保留顺序。
                                        key = (sl2, ml2, sr2, mr2)
                                        if key not in factors:
                                            factors[key] = w(SL, ML, SR, MR)
                                        hso[Lpos, Rpos] = h[int(MR-ML)+1] * factors[key]
                                    # else:
                                        # hso[Lpos, Rpos] = 0.0
                                    if self.cal_osc:
                                        if abs(MR-ML)<1e-6 and abs(SR-SL)<=1e-6:
                                            self.dm[Lpos, Rpos, :] = d
                                    count += 1
                                    if count % progress_stride == 0 or count == n_sum:
                                        logger.info(f"{100*count//n_sum}% -- finish {count}/{n_sum}")
                                if Lpos == Rpos: # E^{(0)}_I
                                    if self.cal_osc:
                                        self.dm[Lpos, Rpos, :] += self.mu_nuc
                                    if abs(L_value[0] - R_value[0]) >= 1e-6:
                                        raise ValueError("diagonal SI states must share the same energy")
                                    if abs(hso[Lpos, Rpos].imag) > 1e-6: # real if diagonal
                                        logger.warning(f"{(Lpos, Rpos), (SL,ML,Li,igsL,SR,MR,Ri,igsR)},abs(hso[Lpos, Rpos].imag) = {abs(hso[Lpos, Rpos].imag):.2e}")
                                    Omega[Lpos, Rpos] = L[1][0]
        self.hso = symm_matrix(hso)
        if self.cal_osc:
            for i in range(0,self.dm.shape[-1],1):
                self.dm[...,i] = symm_matrix(self.dm[...,i])
        self.hso = self.hso - self.xp.diag(self.xp.diag(self.hso))
        self.Omega = Omega
        self.heff = self.hso + self.Omega
        time1 = time.time()
        ndiff_hso = self.xp.linalg.norm(self.hso-self.hso.T.conjugate())
        ndiff_heff = self.xp.linalg.norm(self.heff-self.heff.T.conjugate())
        logger.info(f"Norm(Hso-Hso.dagger)={ndiff_hso:.2e}")
        logger.info(f"Norm(Heff-Heff.dagger)={ndiff_heff:.2e}")
        # if ndiff_heff > 1e-6: breakpoint()
        logger.info(f"End of contructing heff, cost time {time1-time0:.2f}s")
        return self.heff

    def make_hso_local(self, SL, SR, L, R):
        """Compute local reduced spin-orbit matrix elements ``XL <Phi(SL)|hm|Phi(SR)> XR``."""
        igsL, igsR = 0, 0
        if L[0] == '|GS>': igsL = 1
        if R[0] == '|GS>': igsR = 1
        exitcode = 0
        hso_local = 0

        # S-1 S-1
        if abs(SL-(self.S-1))<1e-6 and abs(SR-(self.S-1))<1e-6 and int(igsL+igsR) == 0:
            hso_local = self.interact_S_1S_1(L,R); exitcode += 1
        # S-1 GS
        if abs(SL-(self.S-1))<1e-6 and abs(SR-(self.S))<1e-6 and int(igsR-igsL) == 1:
            hso_local = self.interact_S_1GS(L,R); exitcode += 1
        # S-1 S
        if abs(SL-(self.S-1))<1e-6 and abs(SR-(self.S))<1e-6 and int(igsL+igsR) == 0:
            hso_local = self.interact_S_1S(L,R); exitcode += 1
        # S-1 S+1
        if abs(SL-(self.S-1))<1e-6 and abs(SR-(self.S+1))<1e-6 and int(igsL+igsR) == 0:
            hso_local = self.interact_S_1S1(L,R); exitcode += 1

        # GS GS
        if abs(SL-(self.S))<1e-6 and abs(SR-(self.S))<1e-6 and int(igsL+igsR) == 2:
            hso_local = self.interact_GSGS(L,R); exitcode += 1
        # GS S
        if abs(SL-(self.S))<1e-6 and abs(SR-(self.S))<1e-6 and int(igsL-igsR) == 1:
            hso_local = self.interact_GSS(L,R); exitcode += 1
        # GS S+1
        if abs(SL-(self.S))<1e-6 and abs(SR-(self.S+1))<1e-6 and int(igsL-igsR) == 1:
            hso_local = self.interact_GSS1(L,R); exitcode += 1

        # S S
        if abs(SL-(self.S))<1e-6 and abs(SR-(self.S))<1e-6 and int(igsL+igsR) == 0:
            hso_local = self.interact_SS(L,R); exitcode += 1
        # S S+1
        if abs(SL-(self.S))<1e-6 and abs(SR-(self.S+1))<1e-6 and int(igsL+igsR) == 0:
            hso_local = self.interact_SS1(L,R); exitcode += 1

        # S+1 S+1
        if abs(SL-(self.S+1))<1e-6 and abs(SR-(self.S+1))<1e-6 and int(igsL+igsR) == 0:
            hso_local = self.interact_S1S1(L,R); exitcode += 1

        return hso_local, exitcode
    
    # Interaction part
    def interact_S_1S_1(self, L, R):
        dim = self.cv+self.co+self.ov+self.oo+self.no
        hX = self.xp.zeros((dim,3,), dtype=np.complex128)
        # XL-- S-1 [CV CO OV OO O]
        XL = L[1][1]
        # =============== line0 ===============
        # 0. Case (1) (S-1)(CV1) (S-1)(CV1)
        XR = R[1][1][self.sl_S_1_dim0].reshape(self.nc,self.nv)
        factor = (1-self.S)/(self.S*sqrt2)
        hX[self.sl_S_1_dim0] += factor*einsum('abm,ij,jb->iam',self.hm[self.slv,self.slv,:], self.delta_c, XR).reshape(self.cv,3)
        hX[self.sl_S_1_dim0] += factor*einsum('jim,ab,jb->iam',self.hm[self.slc,self.slc,:], self.delta_v, XR).reshape(self.cv,3)
        # 1. Case (2) (S-1)(CV1) (S-1)(CO1)
        XR = R[1][1][self.sl_S_1_dim1].reshape(self.nc,self.no)
        factor = sqrt((2*self.S+1)/self.S)*(1-self.S)/(self.S*2)
        hX[self.sl_S_1_dim0] += factor*einsum('atm,ij,jt->iam', self.hm[self.slv,self.slo,:], self.delta_c, XR).reshape(self.cv,3)
        # 2. Case (3) (S-1)(CV1) (S-1)(OV1)
        XR = R[1][1][self.sl_S_1_dim2].reshape(self.no,self.nv)
        factor = sqrt((2*self.S+1)/self.S)*(1-self.S)/(self.S*2)
        hX[self.sl_S_1_dim0] += factor*einsum('tim,ab,tb->iam', self.hm[self.slo,self.slc,:], self.delta_v, XR).reshape(self.cv,3)
        # 3. Case (4) (S-1)(CV1) (S-1)(O1O2) = 0
        # 4. Case (5) (S-1)(CV1) (S-1)(O1O1) = 0 #
        # =============== line1 ===============
        # 0. Case (2) (S-1)(CO1) (S-1)(CV1)
        XR = R[1][1][self.sl_S_1_dim0].reshape(self.nc,self.nv)
        factor = sqrt((2*self.S+1)/self.S)*(1-self.S)/(self.S*2)
        hX[self.sl_S_1_dim1] += factor*einsum('ia,atm,ij->jtm',XR, -self.hm[self.slv,self.slo,:], self.delta_c).reshape(self.co,3)
        # 1. Case (11) (S-1)(CO1) (S-1)(CO1)
        XR = R[1][1][self.sl_S_1_dim1].reshape(self.nc,self.no)
        factor = -(self.S-1)/(self.S*sqrt2)
        hX[self.sl_S_1_dim1] += factor*einsum('jim,ut,jt->ium', self.hm[self.slc,self.slc,:], self.delta_o, XR).reshape(self.co,3)
        hX[self.sl_S_1_dim1] += factor*einsum('utm,ij,jt->ium', ((2*self.S+1)/(2*self.S-1))*self.hm[self.slo,self.slo,:], self.delta_c, XR).reshape(self.co,3)
        # 2. Case (12) (S-1)(CO1) (S-1)(OV1) = 0
        # 3. Case (13) (S-1)(CO1) (S-1)(O1O2)
        XR = R[1][1][self.sl_S_1_dim3].reshape(self.no,self.no)
        factor = -(self.S-1)/sqrt(self.S*(2*self.S-1))
        hX[self.sl_S_1_dim1] += factor*einsum('wim,ut,wt->ium', self.hm[self.slo,self.slc,:], self.delta_o, XR).reshape(self.co,3)
        # 4. Case (14) (S-1)(CO1) (S-1)(O1O1)
        XR = R[1][1][self.sl_S_1_dim4]
        factor = -1.0/(2*sqrt(self.S*(2*self.S-1)))
        hX[self.sl_S_1_dim1] += factor*einsum('uim,ut,t->ium', self.hm[self.slo,self.slc,:],\
                       ((1-self.S)/self.S) + 2*(self.S-1)*self.delta_o, XR).reshape(self.co,3)
        # =============== line2 ===============
        # 0. Case (3) (S-1)(OV1) (S-1)(CV1)
        XR = R[1][1][self.sl_S_1_dim0].reshape(self.nc,self.nv)
        factor = sqrt((2*self.S+1)/self.S)*(1-self.S)/(self.S*2)
        hX[self.sl_S_1_dim2] += factor*einsum('ia,tim,ab->tbm',XR, -self.hm[self.slo,self.slc,:], self.delta_v).reshape(self.ov,3)
        # 1. Case (12) (S-1)(OV1) (S-1)(CO1) = 0
        # 2. Case (20) (S-1)(OV1) (S-1)(OV1)
        XR = R[1][1][self.sl_S_1_dim2].reshape(self.no,self.nv)
        factor = -(self.S-1)/(self.S*sqrt2)
        hX[self.sl_S_1_dim2] += factor*einsum('abm,ut,tb->uam', self.hm[self.slv,self.slv,:], self.delta_o, XR).reshape(self.ov,3)
        hX[self.sl_S_1_dim2] += factor*einsum('tum,ab,tb->uam', ((2*self.S+1)/(2*self.S-1))*self.hm[self.slo,self.slo,:], self.delta_v, XR).reshape(self.ov,3)
        # 3. Case (21) (S-1)(OV1) (S-1)(O1O2)
        XR = R[1][1][self.sl_S_1_dim3].reshape(self.no,self.no)
        factor = (1-self.S)/sqrt(self.S*(2*self.S-1))
        hX[self.sl_S_1_dim2] += factor*einsum('atm,uw,wt->uam', self.hm[self.slv,self.slo,:], self.delta_o, XR).reshape(self.ov,3)
        # 4. Case (22) (S-1)(OV1) (S-1)(O1O1)
        XR = R[1][1][self.sl_S_1_dim4]
        factor = -1.0/(2*sqrt(self.S*(2*self.S-1)))
        hX[self.sl_S_1_dim2] += factor*einsum('aum,ut,t->uam', self.hm[self.slv,self.slo,:],\
                      ((1-self.S)/self.S + 2*(self.S-1)*self.delta_o), XR).reshape(self.ov,3)
        # =============== line3 ===============
        # 0. Case (4) (S-1)(O1O2) (S-1)(CV1) = 0
        # 1. Case (13) (S-1)(O1O2) (S-1)(CO1)
        XR = R[1][1][self.sl_S_1_dim1].reshape(self.nc,self.no)
        factor = -(self.S-1)/sqrt(self.S*(2*self.S-1))
        hX[self.sl_S_1_dim3] += factor*einsum('iu,wim,ut->wtm',XR, -self.hm[self.slo,self.slc,:], self.delta_o).reshape(self.oo,3)
        # 2. Case (21) (S-1)(O1O2) (S-1)(OV1)
        XR = R[1][1][self.sl_S_1_dim2].reshape(self.no,self.nv)
        factor = (1-self.S)/sqrt(self.S*(2*self.S-1))
        hX[self.sl_S_1_dim3] += factor*einsum('ua,atm,uw->wtm',XR, -self.hm[self.slv,self.slo,:], self.delta_o).reshape(self.oo,3)
        # 3. Case (28) (S-1)(O1O2) (S-1)(O1O2)
        XR = R[1][1][self.sl_S_1_dim3].reshape(self.no,self.no)
        factor = -1/sqrt2
        hX[self.sl_S_1_dim3] += factor*einsum('wvm,ut,wt->vum', self.hm[self.slo,self.slo,:], self.delta_o, XR).reshape(self.oo,3)
        hX[self.sl_S_1_dim3] += factor*einsum('utm,vw,wt->vum', self.hm[self.slo,self.slo,:], self.delta_o, XR).reshape(self.oo,3)
        # 4. Case (29) (S-1)(O1O2) (S-1)(O1O1)
        XR = R[1][1][self.sl_S_1_dim4]
        factor = -1/sqrt2
        hX[self.sl_S_1_dim3] += factor*einsum('uvm,ut,t->vum', self.hm[self.slo,self.slo,:], self.delta_o, XR).reshape(self.oo,3)
        hX[self.sl_S_1_dim3] += factor*einsum('uvm,vt,t->vum', self.hm[self.slo,self.slo,:], self.delta_o-1/self.S, XR).reshape(self.oo,3)
        # =============== line4 ===============
        # 0. Case (5) (S-1)(O1O1) (S-1)(CV1) = 0 #
        # 1. Case (14) (S-1)(O1O1) (S-1)(CO1)
        XR = R[1][1][self.sl_S_1_dim1].reshape(self.nc,self.no)
        factor = -1.0/(2*sqrt(self.S*(2*self.S-1)))
        hX[self.sl_S_1_dim4] += factor*einsum('iu,uim,ut->tm',XR, -self.hm[self.slo,self.slc,:],\
                       ((1-self.S)/self.S) + 2*(self.S-1)*self.delta_o)
        # 2. Case (22) (S-1)(O1O1) (S-1)(OV1)
        XR = R[1][1][self.sl_S_1_dim2].reshape(self.no,self.nv)
        factor = -1.0/(2*sqrt(self.S*(2*self.S-1)))
        hX[self.sl_S_1_dim4] += factor*einsum('ua,aum,ut->tm',XR, -self.hm[self.slv,self.slo,:],\
                      ((1-self.S)/self.S + 2*(self.S-1)*self.delta_o))
        # 3. Case (29) (S-1)(O1O1) (S-1)(O1O2)
        XR = R[1][1][self.sl_S_1_dim3].reshape(self.no,self.no)
        factor = -1/sqrt2
        hX[self.sl_S_1_dim4] += factor*einsum('vu,uvm,ut->tm',XR, -self.hm[self.slo,self.slo,:], self.delta_o)
        hX[self.sl_S_1_dim4] += factor*einsum('vu,uvm,vt->tm',XR, -self.hm[self.slo,self.slo,:], self.delta_o-1/self.S)
        # 4. Case (35) (S-1)(O1O1) (S-1)(O1O1) = 0
        return XL@hX
    
    def interact_S_1GS(self, L, R):
        dim = self.cv+self.co+self.ov+self.oo+self.no
        hX = self.xp.zeros((dim,3,), dtype=np.complex128)
        # XL-- S-1 [CV CO OV OO O]
        XL = L[1][1]
        # =============== line0 ===============
        # Case (6) (S-1)(CV1) GS
        factor = sqrt((2*self.S-1)/(2*self.S+1))
        hX[self.sl_S_1_dim0] += factor*einsum('aim->iam', self.hm[self.slv,self.slc,:]).reshape(self.cv,3)
        # =============== line1 ===============
        # Case (15) (S-1)(CO1) GS
        factor = sqrt((2*self.S-1)/(2*self.S))
        hX[self.sl_S_1_dim1] += factor*einsum('uim->ium', self.hm[self.slo,self.slc,:]).reshape(self.co,3)
        # =============== line2 ===============
        # Case (23) (S-1)(OV1) GS
        factor = sqrt((2*self.S-1)/(2*self.S))
        hX[self.sl_S_1_dim2] += factor*einsum('aum->uam', self.hm[self.slv,self.slo,:]).reshape(self.ov,3)
        # =============== line3 ===============
        # Case (30) (S-1)(O1O2) GS
        factor = 1.0
        hX[self.sl_S_1_dim3] += factor*einsum('uvm->vum', self.hm[self.slo,self.slo,:]).reshape(self.oo,3)
        # =============== line4 ===============
        # Case (36) (S-1)(O1O1) GS = 0
        return XL@hX
    
    def interact_S_1S(self, L, R):
        dim = self.cv+self.co+self.ov+self.oo+self.no
        hX = self.xp.zeros((dim,3,), dtype=np.complex128)
        # XL-- S-1 [CV CO OV OO O]
        XL = L[1][1]
        # return XL@hX
        # =============== line0 ===============
        # Case (7) (S-1)(CV1) S(CV0)
        XR = R[1][1][self.sl_S_dim0].reshape(self.nc,self.nv)
        factor = sqrt((2*self.S-1)/(2*self.S+1))/sqrt2
        hX[self.sl_S_1_dim0] += factor*einsum('abm,ij,jb->iam', self.hm[self.slv,self.slv,:],self.delta_c, XR).reshape(self.cv,3)
        hX[self.sl_S_1_dim0] += factor*einsum('jim,ab,jb->iam',-self.hm[self.slc,self.slc,:],self.delta_v, XR).reshape(self.cv,3)
        # Case (8) (S-1)(CV1) S(CO0)
        XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
        factor = -sqrt((2*self.S-1)/(2*self.S+1))/(2*self.S)
        hX[self.sl_S_1_dim0] += factor*einsum('atm,ij,jt->iam', self.hm[self.slv,self.slo,:],self.delta_c, XR).reshape(self.cv,3)
        # Case (9) (S-1)(CV1) S(OV0)
        XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
        factor = sqrt((2*self.S-1)/(2*self.S+1))/(2*self.S)
        hX[self.sl_S_1_dim0] += factor*einsum('tim,ab,tb->iam', self.hm[self.slo,self.slc,:],self.delta_v, XR).reshape(self.cv,3)
        # Case (10) (S-1)(CV1) S(CV1)
        XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
        factor = -sqrt(((1+self.S)*(2*self.S-1))/(2*self.S*(2*self.S+1)))
        hX[self.sl_S_1_dim0] += factor*einsum('abm,ij,jb->iam', self.hm[self.slv,self.slv,:],self.delta_c, XR).reshape(self.cv,3)
        hX[self.sl_S_1_dim0] += factor*einsum('jim,ab,jb->iam', self.hm[self.slc,self.slc,:],self.delta_v, XR).reshape(self.cv,3)
        # =============== line1 ===============
        # Case (16) (S-1)(CO1) S(CV0)
        XR = R[1][1][self.sl_S_dim0].reshape(self.nc,self.nv)
        factor = sqrt((2*self.S-1)/(self.S))/2.
        hX[self.sl_S_1_dim1] += factor*einsum('ubm,ij,jb->ium', self.hm[self.slo,self.slv,:],self.delta_c, XR).reshape(self.co,3)
        # Case (17) (S-1)(CO1) S(CO0)
        XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
        factor = -sqrt((2*self.S-1)/(2*self.S))
        hX[self.sl_S_1_dim1] += factor*einsum('jim,ut,jt->ium', self.hm[self.slc,self.slc,:],self.delta_o, XR).reshape(self.co,3)
        hX[self.sl_S_1_dim1] += factor*einsum('utm,ij,jt->ium', self.hm[self.slo,self.slo,:]/(2*self.S-1),self.delta_c, XR).reshape(self.co,3)
        # Case (18) (S-1)(CO1) S(OV0) = 0
        # Case (19) (S-1)(CO1) S(CV1)
        XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
        factor = -sqrt(((1+self.S)*(2*self.S-1)))/(2*self.S)
        hX[self.sl_S_1_dim1] += factor*einsum('ubm,ij,jb->ium', self.hm[self.slo,self.slv,:],self.delta_c, XR).reshape(self.co,3)
        # =============== line2 ===============
        # Case (24) (S-1)(OV1) S(CV0)
        XR = R[1][1][self.sl_S_dim0].reshape(self.nc,self.nv)
        factor = -sqrt((2*self.S-1)/(self.S))/2.
        hX[self.sl_S_1_dim2] += factor*einsum('jum,ab,jb->uam', self.hm[self.slc,self.slo,:],self.delta_v, XR).reshape(self.ov,3)
        # Case (25) (S-1)(OV1) S(CO0) = 0
        # Case (26) (S-1)(OV1) S(OV0)
        XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
        factor = sqrt((2*self.S-1)/(2*self.S))
        hX[self.sl_S_1_dim2] += factor*einsum('abm,ut,tb->uam', self.hm[self.slv,self.slv,:],self.delta_o, XR).reshape(self.ov,3)
        hX[self.sl_S_1_dim2] += factor*einsum('tum,ab,tb->uam', self.hm[self.slo,self.slo,:]/(2*self.S-1),self.delta_v, XR).reshape(self.ov,3)
        # Case (27) (S-1)(OV1) S(CV1)
        XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
        factor = -sqrt(((1+self.S)*(2*self.S-1)))/(2*self.S)
        hX[self.sl_S_1_dim2] += factor*einsum('jum,ab,jb->uam', self.hm[self.slc,self.slo,:],self.delta_v, XR).reshape(self.ov,3)
        # =============== line3 ===============
        # Case (31) (S-1)(O1O2) S(CV0) = 0
        # Case (32) (S-1)(O1O2) S(CO0)
        XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
        factor = -1.0
        hX[self.sl_S_1_dim3] += factor*einsum('jvm,tu,jt->vum', self.hm[self.slc,self.slo,:],self.delta_o, XR).reshape(self.oo,3)
        # Case (33) (S-1)(O1O2) S(OV0)
        XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
        factor = 1.0
        hX[self.sl_S_1_dim3] += factor*einsum('ubm,vt,tb->vum', self.hm[self.slo,self.slv,:],self.delta_o, XR).reshape(self.oo,3)
        # Case (34) (S-1)(O1O2) S(CV1) = 0
        # =============== line4 ===============
        # Case (37) (S-1)(O1O1) S(CV0) = 0
        # Case (38) (S-1)(O1O1) S(CO0)
        XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
        factor = -1.0
        hX[self.sl_S_1_dim4] += factor*einsum('jtm,ut,jt->um', self.hm[self.slc,self.slo,:],(self.delta_o-1./(2*self.S)), XR)
        # Case (39) (S-1)(O1O1) S(OV0)
        XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
        factor = 1.0
        hX[self.sl_S_1_dim4] += factor*einsum('tbm,ut,tb->um', self.hm[self.slo,self.slv,:],(self.delta_o-1./(2*self.S)), XR)
        # Case (40) (S-1)(O1O1) S(CV1) = 0
        return XL@hX
    
    def interact_S_1S1(self, L, R):
        XhX = self.xp.zeros((3,), dtype=np.complex128)
        return XhX
    
    def interact_GSGS(self, L, R):
        XhX = self.xp.zeros((3,), dtype=np.complex128)
        # Case (41) GS GS = 0
        return XhX

    def interact_GSS(self, L, R):
        XhX = self.xp.zeros((3,), dtype=np.complex128)
        # Case (42) GS S(CV0) = 0
        # Case (43) GS S(CO0)
        XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
        factor = -1/sqrt2
        XhX += factor*einsum('jvm,jv->m', self.hm[self.slc,self.slo,:], XR)
        # Case (44) GS S(OV0)
        XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
        factor = 1/sqrt2
        XhX += factor*einsum('vbm,vb->m', self.hm[self.slo,self.slv,:], XR)
        # Case (45) GS S(CV1)
        if self.S != 0:
            XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
            factor = -sqrt(self.S/(1+self.S))
            XhX += factor*einsum('jbm,jb->m',self.hm[self.slc,self.slv,:], XR)
        return XhX

    def interact_GSS1(self, L, R):
        XhX = self.xp.zeros((3,), dtype=np.complex128)
        # Case (46) GS (S+1)(CV1)
        XR = R[1][1].reshape(self.nc,self.nv)
        factor = -1.0
        XhX += factor*einsum('jbm,jb->m', self.hm[self.slc,self.slv,:], XR)
        return XhX
    
    def interact_SS(self, L, R):
        # XL-- S [CV CO OV CV]
        XL = L[1][1]
        hX = self.xp.zeros((XL.shape[0],3,), dtype=np.complex128)
        # ====== line0 ==========
        # Case (47) S(CV0) S(CV0) = 0
        # Case (48) S(CV0) S(CO0)
        XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
        factor = -1/2
        hX[self.sl_S_dim0] += factor*einsum('avm,ij,jv->iam', self.hm[self.slv,self.slo,:], self.delta_c, XR).reshape(self.cv,3)
        # Case (49) S(CV0) S(OV0)
        XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
        factor = -1/2
        hX[self.sl_S_dim0] += factor*einsum('vim,ab,vb->iam', self.hm[self.slo,self.slc,:], self.delta_v, XR).reshape(self.cv,3)
        # Case (50) S(CV0) S(CV1)
        if self.S != 0:
            XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
            factor = -sqrt(self.S/(2*(1+self.S)))
            hX[self.sl_S_dim0] += factor*einsum('abm,ij,jb->iam', self.hm[self.slv,self.slv,:], self.delta_c, XR).reshape(self.cv,3)
            hX[self.sl_S_dim0] += factor*einsum('jim,ab,jb->iam',-self.hm[self.slc,self.slc,:], self.delta_v, XR).reshape(self.cv,3)
        # ====== line1 ==========
        # Case (48) S(CO0) S(CV0)
        XR = R[1][1][self.sl_S_dim0].reshape(self.nc,self.nv)
        factor = -1/2
        hX[self.sl_S_dim1] += factor*einsum('ia,avm,ij->jvm',XR, -self.hm[self.slv,self.slo,:], self.delta_c).reshape(self.co,3)
        # Case (52) S(CO0) S(CO0)
        XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
        factor = -1/sqrt2
        hX[self.sl_S_dim1] += factor*einsum('uvm,ij,jv->ium', self.hm[self.slo,self.slo,:], self.delta_c, XR).reshape(self.co,3)
        hX[self.sl_S_dim1] += factor*einsum('jim,uv,jv->ium',-self.hm[self.slc,self.slc,:], self.delta_o, XR).reshape(self.co,3)
        # Case (53) S(CO0) S(OV0) = 0
        # Case (54) S(CO0) S(CV1)
        if self.S != 0:
            XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
            factor = (1-self.S)/(2*sqrt(self.S*(self.S+1)))
            hX[self.sl_S_1_dim1] += factor*einsum('ubm,ij,jb->ium',self.hm[self.slo,self.slv,:], self.delta_c, XR).reshape(self.co,3)
        # ====== line2 ==========
        # Case (49) S(OV0) S(CV0)
        XR = R[1][1][self.sl_S_dim0].reshape(self.nc,self.nv)
        factor = -1/2
        hX[self.sl_S_dim2] += factor*einsum('ia,vim,ab->vbm',XR, -self.hm[self.slo,self.slc,:], self.delta_v).reshape(self.ov,3)
        # Case (53) S(OV0) S(CO0) = 0
        # Case (56) S(OV0) S(OV0)
        XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
        factor = 1/sqrt2
        hX[self.sl_S_dim2] += factor*einsum('abm,uv,vb->uam', self.hm[self.slv,self.slv,:], self.delta_o, XR).reshape(self.ov,3)
        hX[self.sl_S_dim2] += factor*einsum('vum,ab,vb->uam',-self.hm[self.slo,self.slo,:], self.delta_v, XR).reshape(self.ov,3)
        # Case (57) S(OV0) S(CV1)
        if self.S != 0:
            XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
            factor = (self.S-1)/(2*sqrt(self.S*(self.S+1)))
            hX[self.sl_S_dim2] += factor*einsum('jum,ab,jb->uam', self.hm[self.slc,self.slo,:], self.delta_v, XR).reshape(self.ov,3)
        # ====== line3 ==========
        # Case (50) S(CV1) S(CV0)
            XR = R[1][1][self.sl_S_dim0].reshape(self.nc,self.nv)
            factor = -sqrt(self.S/(2*(1+self.S)))
            hX[self.sl_S_dim3] += factor*einsum('ia,abm,ij->jbm',XR,-self.hm[self.slv,self.slv,:], self.delta_c).reshape(self.cv,3)
            hX[self.sl_S_dim3] += factor*einsum('ia,jim,ab->jbm',XR, self.hm[self.slc,self.slc,:], self.delta_v).reshape(self.cv,3)
        # Case (54) S(CV1) S(CO0)
            XR = R[1][1][self.sl_S_dim1].reshape(self.nc,self.no)
            factor = (1-self.S)/(2*sqrt(self.S*(self.S+1)))
            hX[self.sl_S_dim3] += factor*einsum('iu,ubm,ij->jbm',XR,-self.hm[self.slo,self.slv,:], self.delta_c).reshape(self.cv,3)
        # Case (57) S(CV1) S(OV0)
            XR = R[1][1][self.sl_S_dim2].reshape(self.no,self.nv)
            factor = (self.S-1)/(2*sqrt(self.S*(self.S+1)))
            hX[self.sl_S_dim3] += factor*einsum('ua,jum,ab->jbm',XR,-self.hm[self.slc,self.slo,:], self.delta_v).reshape(self.cv,3)
        # Case (59) S(CV1) S(CV1)
            XR = R[1][1][self.sl_S_dim3].reshape(self.nc,self.nv)
            factor = 1/(sqrt2*(1+self.S))
            hX[self.sl_S_dim3] += factor*einsum('abm,ij,jb->iam', self.hm[self.slv,self.slv,:], self.delta_c, XR).reshape(self.cv,3)
            hX[self.sl_S_dim3] += factor*einsum('jim,ab,jb->iam', self.hm[self.slc,self.slc,:], self.delta_v, XR).reshape(self.cv,3)
        return XL@hX

    def interact_SS1(self, L, R):
        # XL-- S [CV CO OV CV]
        XL = L[1][1]
        hX = self.xp.zeros((XL.shape[0],3,), dtype=np.complex128)
        XR = R[1][1].reshape(self.nc,self.nv)
        # ====== line0 ==========
        # Case (51) S(CV0) (S+1)(CV1)
        factor = 1/sqrt2
        hX[self.sl_S_dim0] += factor*einsum('jim,ab,jb->iam', self.hm[self.slc,self.slc,:], self.delta_v, XR).reshape(self.cv,3)
        hX[self.sl_S_dim0] += factor*einsum('abm,ij,jb->iam',-self.hm[self.slv,self.slv,:], self.delta_c, XR).reshape(self.cv,3)
        # ====== line1 ==========
        # Case (55) S(CO0) (S+1)(CV1)
        factor = -1.
        hX[self.sl_S_dim1] += factor*einsum('ubm,ij,jb->ium', self.hm[self.slo,self.slv,:], self.delta_c, XR).reshape(self.co,3)
        # ====== line2 ==========
        # Case (58) S(OV0) (S+1)(CV1)
        factor = 1.
        hX[self.sl_S_dim2] += factor*einsum('jum,ab,jb->uam', self.hm[self.slc,self.slo,:], self.delta_v, XR).reshape(self.ov,3)
        # ====== line3 ==========
        # Case (60) (S+1)(CV1) (S+1)(CV1)
        if self.S != 0:
            factor = -sqrt(self.S/(2*(self.S+1)))
            hX[self.sl_S_dim3] += factor*einsum('jim,ab,jb->iam', self.hm[self.slc,self.slc,:], self.delta_v, XR).reshape(self.cv,3)
            hX[self.sl_S_dim3] += factor*einsum('abm,ij,jb->iam', self.hm[self.slv,self.slv,:], self.delta_c, XR).reshape(self.cv,3)
        return XL@hX
    
    def interact_S1S1(self, L, R):
        XhX = self.xp.zeros((3,), dtype=np.complex128)
        # Case (61) S(CO0) (S+1)(CV1)
        XR = R[1][1].reshape(self.nc,self.nv)
        XL = L[1][1].reshape(self.nc,self.nv)
        factor = 1/sqrt2
        XhX += factor*einsum('ia,abm,ij,jb->m',XL, self.hm[self.slv,self.slv,:], self.delta_c, XR)
        XhX += factor*einsum('ia,jim,ab,jb->m',XL, self.hm[self.slc,self.slc,:], self.delta_v, XR)
        return XhX
    
    # The following content concerns the calculation of the transition density matrices.
    # then obtain oscillator strength
    def make_dm_local(self, SL, SR, Li, Ri, L, R):
        """Look up the spin-free transition dipole ``<Phi_L|O^l|Phi_R>`` from precomputed local blocks."""
        if abs(SL - SR) > 1e-9:
            return self.xp.zeros(3)
        igsL = L[0] == '|GS>'
        igsR = R[0] == '|GS>'
        if igsL or igsR:
            if igsL and igsR:
                return self.xp.zeros(3)
            if igsL:
                return self.xp.asarray(self._tdm_gs_so[Ri])
            return self.xp.asarray(self._tdm_gs_so[Li]).conj()
        if abs(SL - (self.S - 1)) < 1e-9:
            return self.xp.asarray(self._tdm_sm[Li, Ri])
        if abs(SL - (self.S + 1)) < 1e-9:
            return self.xp.asarray(self._tdm_sp[Li, Ri])
        return self.xp.asarray(self._tdm_so[Li, Ri])
