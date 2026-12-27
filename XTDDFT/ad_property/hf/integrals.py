"""PySCF/libcint 的解析 AO 中心导数。只在需要的方向上展开四中心一阶量。"""

import numpy as np
from pyscf.grad.rhf import grad_nuc
from pyscf.hessian import rhf

from ....utils.backend import contract, xp
from ...base import _as_cpu_mf


def _weight(g):
    # 一中心导数的伴随。先对换两对，再交换第一对内部的指标，次序不能颠倒。
    paired = g + g.transpose(2, 3, 0, 1)
    return paired + paired.swapaxes(0, 1)


class Integrals:
    def __init__(self, mf):
        self.mf = _as_cpu_mf(mf)
        mol = self.mf.mol
        n, na = mol.nao, mol.natm
        self.s = xp.asarray(self.mf.get_ovlp())
        self.h = xp.asarray(self.mf.get_hcore())
        self.eri = xp.asarray(mol.intor("int2e"))
        mask = np.zeros((na, n))
        for a, (_, _, start, end) in enumerate(mol.aoslice_by_atom()):
            mask[a, start:end] = 1.0
        self.mask = xp.asarray(mask)
        self.diff = self.mask[:, :, None] - self.mask[:, None, :]
        self.s1 = (-self.diff[:, None] * xp.asarray(mol.intor("int1e_ipovlp"))).reshape(-1, n, n)
        h1 = self.mf.nuc_grad_method().hcore_generator()
        self.h1 = xp.asarray(np.concatenate([h1(a) for a in range(na)]))
        self.ip = xp.asarray(-mol.intor("int2e_ip1"))
        self.g_nuc = xp.asarray(grad_nuc(mol))

    def pullback(self, ws, wh, wg):
        """所有 dI/dR 与一组反向权重的内积，形状 (3N,)。"""
        one = contract("rij,ij->r", self.s1, ws) + contract("rij,ij->r", self.h1, wh)
        two = self.mask @ contract("xijkl,ijkl->ix", self.ip, _weight(wg))
        return one + two.ravel()

    def eri_dot(self, v):
        """仅展开一个核方向上的四中心 ERI 切向量。"""
        shift = v.reshape(-1, 3).T @ self.mask
        first = contract("xi,xijkl->ijkl", shift, self.ip)
        pair = first + first.swapaxes(0, 1)
        return pair + pair.transpose(2, 3, 0, 1)

    def second(self, weights, directions):
        """固定伴随的积分曲率和核排斥项。返回 (态, 坐标, 方向)。"""
        mol = self.mf.mol
        n, na = mol.nao, mol.natm
        v = directions.reshape(-1, na, 3)
        ws, wh, wg = zip(*weights)
        d = contract("dby,bij->dyij", v, self.diff)
        s11 = xp.asarray(mol.intor("int1e_ipipovlp")).reshape(3, 3, n, n)
        h2 = rhf.Hessian(self.mf).hcore_generator()
        core = xp.asarray(np.array([[h2(a, b) for b in range(na)] for a in range(na)]))
        out = contract("abxyij,sij,dby->saxd", core, xp.stack(wh), v)
        out += contract("aij,dyij,xyij,sij->saxd", self.diff, d, s11, xp.stack(ws))
        out += contract("abxy,dby->axd", xp.asarray(rhf.hess_nuc(mol)), v)

        # 平移不变性消去 g11。按第一中心分壳收缩 g12、g13 和末两指标互换的 g14。
        w = xp.stack([_weight(g) for g in wg])
        for a, (sh0, sh1, i0, i1) in enumerate(mol.aoslice_by_atom()):
            shells = (int(sh0), int(sh1), 0, mol.nbas, 0, mol.nbas, 0, mol.nbas)
            shape = (3, 3, i1 - i0, n, n, n)
            block = w[:, i0:i1]
            g12 = xp.asarray(mol.intor("int2e_ipvip1", shls_slice=shells)).reshape(shape)
            mixed = contract("xyijkl,sijkl->sxyij", g12, block)
            del g12
            g13 = xp.asarray(mol.intor("int2e_ip1ip2", shls_slice=shells)).reshape(shape)
            mixed += contract("xyijkl,sijkl->sxyik", g13, block + block.swapaxes(-1, -2))
            del g13
            out[:, a] -= contract("sxyij,dyij->sxd", mixed, d[:, :, i0:i1])
        return out.reshape(len(weights), 3 * na, len(v))
