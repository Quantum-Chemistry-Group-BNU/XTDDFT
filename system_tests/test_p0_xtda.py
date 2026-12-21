"""XTDA ΔA 的小体系算符、预条件对角元及每次 vind 收缩计数。"""

from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT import xtda


@pytest.mark.parametrize("reference", ["ROHF", "ROKS", "UKS", "ROHF-empty"])
def test_xtda_delta_a(reference):
    # CH₂ 的 nc 和 nv 不等，能暴露切片错位。H₂⁻ 在最小基组中只有 COβ。
    empty = reference == "ROHF-empty"
    mol = gto.M(atom="H 0 0 0; H 0 0 0.9" if empty else
                "C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65",
                basis="sto-3g", spin=1 if empty else 2,
                charge=-1 if empty else 0, verbose=0)
    if reference.startswith("ROHF"):
        mf = scf.ROHF(mol)
    else:
        mf = getattr(dft, reference)(mol, xc="pbe0")
        mf.grids.level = 0
    mf.chkfile = None
    mf.run(conv_tol=1e-11)
    assert mf.converged

    td = xtda.XTDA(mf, so2st=False, jk_block_split=reference == "ROKS",
                   jk_batch_size=2)
    ctx, p = td.ctx, td.order
    ncv = td.nc * td.nv
    assert (ncv == 0) == empty
    rng = np.random.default_rng(704)
    z = rng.normal(size=(1, len(p)))
    if ncv:
        # 在原始 α|β 顺序中分别激活两个 CV 块；β 的 CO 与 CV 逐行交错。
        cv = np.zeros((2, len(p)))
        cv[0, p[:ncv]] = rng.normal(size=ncv)
        cv[1, p[-ncv:]] = rng.normal(size=ncv)
        z = np.vstack([cv, cv.sum(axis=0), z])

    # 预条件量仅含 Fock 能隙和 ΔA 自通道对角元，不含响应核或 CV 交叉项。
    fa, fb = xtda._get_mo_fock(mf, ctx.mo_coeff, ctx.mo_occ)
    gaps = np.r_[(fa.diagonal()[ctx.viridx_a] - fa.diagonal()[ctx.occidx_a, None]).ravel(),
                 (fb.diagonal()[ctx.viridx_b] - fb.diagonal()[ctx.occidx_b, None]).ravel()]
    calls = []
    for enabled in (False, True):
        td.use_delta_a = enabled
        a = td.get_Amat()
        if not enabled:
            base = a.copy()
        vind, h = td.gen_tda_operation()
        with patch.object(xtda, "contract", wraps=xtda.contract) as spy:
            y = vind(z)
            calls.append(spy.call_count)
        # 稠密矩阵按激发块排列，vind 沿用 α、β 的原始顺序，先用同一排列对齐输入和输出。
        np.testing.assert_allclose(y[:, p], z[:, p] @ a.T, atol=1e-10, rtol=0)
        np.testing.assert_allclose(h[p], gaps[p] + np.diag(a - base), atol=1e-10, rtol=0)

    # 开关相减排除共同的 AO 投影及基础 Fock 收缩，旧实现此处为 16。
    active = reference in ("ROHF", "ROKS")
    if active:
        assert np.max(np.abs((a - base)[:ncv, -ncv:])) > 1e-8
    else:
        np.testing.assert_allclose(a, base, atol=1e-10, rtol=0)
    assert calls[1] - calls[0] == (4 if active else 0)
