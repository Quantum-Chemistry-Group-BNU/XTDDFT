#!/usr/bin/env python
"""O₂ 三重态的直接 SSC、SOC 和联合零场分裂，采用小基组演示接口。"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

from pyscf import dft, gto, scf

from XTDDFT.utils.backend import set_backend

# 保留 CPU 上的 sf-X2C 参考态和稠密 TDA，避免转换 GPU4PySCF 不支持的参考态。
set_backend("cpu")

from XTDDFT.XTDDFT.soc import SOCSI
from XTDDFT.XTDDFT.ssc import ZFS


def report(label, zfs):
    print(f"\n{label}  S = {zfs.S:g}")
    print(f"D = {zfs.D:.8f}  E = {zfs.E:.8f}  cm^-1")
    print("Levels (cm^-1)", zfs.levels)
    print("Multiplet weights", zfs.weights)
    print("D tensor (cm^-1)\n", zfs.tensor)
    print("Principal axes (columns X, Y, Z)\n", zfs.axes)
    print(f"Rank-two fit residual = {zfs.residual:.3e} cm^-1")


if __name__ == "__main__":
    mol = gto.M(atom="O 0 0 0; O 0 0 1.2", spin=2, basis="sto-3g", verbose=3)
    mf = scf.sfx2c(dft.ROKS(mol))
    mf.xc = "bhandhlyp"
    mf.grids.level = 1
    mf.kernel()

    # 实际计算须对基组和三个自旋分支的根数分别做收敛检查。
    # SOC 与后续 ZFS 使用同一后端。单卡运行时设置 XTDDFT_BACKEND=gpu。
    backend = os.environ.get("XTDDFT_BACKEND", "cpu")
    soc = SOCSI(mf, nstates=(8, 8, 4), davidson=False, cal_osc=False, backend=backend)
    soc.kernel(printnum=0)
    zfs = ZFS(soc)
    zfs.kernel(ssc=None)
    report("SOC", zfs)
    zfs.kernel(include_soc=False)
    report("SSC", zfs)
    zfs.kernel()
    report("SOC + ground-state SSC", zfs)

    # 需要逐根分析时，先把各根自身的 SSC 全部嵌入，再复用同一套联合本征态。
    # zfs.kernel(ssc="all")
    # zfs.project("|So>", state=1)  # XTDA 第一根。XSF 和 UP 对应 |S-> 和 |S+>。
