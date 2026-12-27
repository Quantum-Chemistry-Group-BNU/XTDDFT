"""All-electron AO derivatives. Accumulate center pairs before expanding the atom axes."""

from functools import cached_property

import cupy as cp
from gpu4pyscf.gto.int3c1e_ipip import VHFOpt, int1e_grids_ipip1, int1e_grids_ipvip1
from pyscf.grad.rhf import grad_nuc
from pyscf.hessian.rhf import hess_nuc

from ....utils.ad_tools import pairwise_dot, sym, transpose
from ..molecular.integrals import centers


def pull_one(u, base, first, weights):
    # U = C^{-1} dC。利用伴随方程的驻定性消去 d²C。
    p = len(u)
    half = first + 0.5 * base @ u
    return cp.stack([sym(2 * pairwise_dot(half @ w, u)) for w in weights]).reshape(-1, p, p)


def grouped(aa, ab, weights, mask):
    """Contract second integrals from one AO or two AOs, using signed center masks."""
    na = len(mask)
    second = (aa[None] * weights[:, None, None]).sum(-1)
    y = mask @ (second[..., None] * mask.T)
    y += mask @ (ab[None] * weights[:, None, None]) @ mask.T
    return 2 * y.transpose(0, 3, 1, 4, 2).reshape(len(weights), 3 * na, 3 * na)


class One:
    def __init__(self, mf, c):
        self.mol = m = mf.mol
        self.c = c
        self.mask = cp.eye(m.natm)[:, centers(m)]
        diff = self.mask[:, :, None] - self.mask[:, None, :]
        self.n = n = m.nao
        self.p = m.natm * 3
        self.s = cp.asarray(mf.get_ovlp())
        self.ip = cp.asarray(m.intor("int1e_ipovlp"))
        s1 = (-diff[:, None] * self.ip).reshape(-1, n, n)
        self.h = cp.asarray(mf.get_hcore())
        hc = mf.nuc_grad_method().hcore_generator()
        self.gn = cp.asarray(grad_nuc(m)).ravel()
        self.sm1 = c.T @ s1 @ c
        self.hm = c.T @ self.h @ c
        self.hm1 = cp.empty_like(self.sm1)
        for i in range(m.natm):
            self.hm1[3 * i : 3 * i + 3] = c.T @ cp.asarray(hc(i)) @ c

    @cached_property
    def s11(self):
        return cp.asarray(self.mol.intor("int1e_ipipovlp")).reshape(3, 3, self.n, self.n)

    @cached_property
    def hn(self):
        return cp.asarray(hess_nuc(self.mol)).transpose(0, 2, 1, 3).reshape(self.p, self.p)

    @cached_property
    def right(self):
        r = (self.mask[:, None, None, :] * self.ip).reshape(-1, self.n, self.n)
        return self.c.T @ r @ self.c

    def connection(self, u, gamma, dgamma, use_etfs):
        """Contract d_b <i|d_a j> before constructing either coordinate-pair matrix."""
        right = 0.5 * self.sm1 if use_etfs else self.right
        d = u + right
        value = (d * gamma).sum((1, 2))
        if dgamma is None:
            return value, None
        v = pairwise_dot(d, dgamma)
        v += pairwise_dot(u @ gamma.T, u + self.sm1)
        v += pairwise_dot(right @ gamma.T, u)
        v += pairwise_dot(transpose(right) @ gamma, u)
        # <chi_i|d_a chi_j>'_b = -I_aj (I_bi - I_bj) s11_xy,ij
        # For ETFs, differentiate half of the full AO overlap on both sides.
        weight = 0.5 * sym(gamma) if use_etfs else gamma
        t = self.s11 * (self.c @ weight @ self.c.T)
        r = self.mask @ transpose(t) @ self.mask.T
        idx = cp.arange(len(self.mask))
        r[:, :, idx, idx] -= r.sum(axis=-1)
        v -= r.transpose(2, 0, 3, 1).reshape(self.p, self.p)
        return value, v

    def second(self, u, charge, metric, ndiag):
        c, m = self.c, self.mol
        z = cp.stack(
            [
                pull_one(u, self.hm, self.hm1, charge),
                pull_one(u, cp.eye(self.n), self.sm1, metric),
            ]
        ).sum(0)
        ch = c @ charge @ c.T

        def integral(name):
            return cp.asarray(m.intor("int1e_" + name)).reshape(3, 3, self.n, self.n)

        z += grouped(self.s11, -self.s11, c @ metric @ c.T, self.mask)
        z += grouped(integral("ipipkin"), integral("ipkinip"), ch, self.mask)
        # 将两个 AO 中心的位移都写成相对于吸引核的位移。
        opt = VHFOpt(m)
        opt.build(1e-16, aosym=False)
        xyz, charges = cp.asarray(m.atom_coords()), cp.asarray(m.atom_charges())
        for k in range(m.natm):
            mask = self.mask.copy()
            mask[k] -= 1
            xy, q = xyz[k : k + 1], charges[k : k + 1]
            aa = int1e_grids_ipip1(m, xy, charges=q, intopt=opt)
            ab = int1e_grids_ipvip1(m, xy, charges=q, intopt=opt)
            z -= grouped(aa, ab, ch, mask)
        if ndiag:
            z[:ndiag] += self.hn
        return z
