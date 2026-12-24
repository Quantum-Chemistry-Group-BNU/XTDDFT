#!/usr/bin/env python
"""计算 ROKS 参考态和三个 TDA 分支各个电子根自身的直接 SSC。"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

from pyscf import dft, gto

from XTDDFT.utils.backend import set_backend

set_backend("cpu")

from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.ssc import SSC
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA


def report(label, obj):
    # 同一组轨道和振幅可切换 SSC 后端，单卡运行时设置 XTDDFT_BACKEND=gpu。
    driver = SSC(obj, backend=os.environ.get("XTDDFT_BACKEND", "cpu"))
    tensor = driver.kernel()
    for i, state in enumerate(driver.states):
        print(f"\n{label}  state = {state}  S = {driver.S:g}")
        print(f"D = {driver.D[i]:.8f}  E = {driver.E[i]:.8f}  cm^-1")
        print("D tensor (cm^-1)\n", tensor[i])
        print("Principal axes (columns X, Y, Z)\n", driver.axes[i])


if __name__ == "__main__":
    # H8 五重态参考可同时演示 S=2、3、1 三种非零的 SSC 张量。
    xyz = [(0,0,0), (1.4,.1,0), (0,2,.1), (1.8,2.2,.4),
           (.3,.4,2), (2.2,0,2.2), (.1,2.2,2.2), (1.6,2,2.4)]
    mol = gto.M(atom=[("H", r) for r in xyz], basis="sto-3g", spin=4, verbose=3)
    mf = dft.ROKS(mol, xc="bhandhlyp")
    mf.grids.level = 2
    mf.conv_tol = 1e-11
    mf.kernel()
    report("ROKS", mf)

    # 默认计算全部已收敛根。只取第一个激发根时用 SSC(td).kernel(state=1)。
    for solver in (XTDA, SF_TDA_up, XSF_TDA_down):
        td = solver(mf, method=0, davidson=False)
        td.kernel(nstates=2)
        report(solver.__name__, td)
