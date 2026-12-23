"""Check molecular DF projection against explicit three-index contractions."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto, lib

from XTDDFT.XTDDFT import xsf_tda_down as xsf


@pytest.mark.parametrize("layout", ["shared", "different", "complex", "full", "shuffled"])
def test_half_transform(layout):
    rng = np.random.default_rng(41)
    nao = 9
    c, d = [np.linalg.qr(rng.normal(size=(nao, nao)))[0] for _ in range(2)]
    if layout == "shared":
        d = c
    if layout == "complex":
        d = d * np.exp(1j * rng.normal(size=nao))
    packed = rng.normal(size=(7, 45)) * 0.1
    b = lib.unpack_tril(packed)
    df = SimpleNamespace(_cderi=packed)
    if layout == "full":
        df._cderi = b.reshape(7, -1)
    if layout == "shuffled":
        row, col = np.tril_indices(nao)
        df.intopt = SimpleNamespace(cderi_row=row[::-1], cderi_col=col[::-1])
        df.loop = lambda **kwargs: iter([packed[:, ::-1]])
    td = xsf.XSF_TDA_down.__new__(xsf.XSF_TDA_down)
    td.mf = SimpleNamespace(with_df=df, max_memory=1000)
    td.nc, td.no, td.nv = 2, 3, 4
    td.mo_coeff = np.stack((c, d))
    td.occidx_a, td.viridx_b = np.arange(5), np.arange(2, 9)
    # 用完全展开的积分独立求值，分别取 Cα–Oβ 和 Oα–Vβ。
    q = np.einsum("Lpq,pi,qj->Lij", b, c.conj(), d)
    j = np.sum(abs(q)**2, axis=0)
    fast = layout in ("shared", "different")
    # 用解包行数区分尾块、预算缩到一行和退回逐对收缩，三条路径应给出相同的 J。
    for pairs, memory, rows in ((None, 1000, [3,3,1]), (4, 1000, [3,3,1]),
                                (4, 0.009, [1]*7), (1, 1000, []), (None, 0, [])):
        td.mf.max_memory = memory
        with patch.object(lib, "current_memory", return_value=(0,0)), \
             patch.object(lib, "unpack_tril", wraps=lib.unpack_tril) as unpack:
            co, ov = td._response_j_diagonals_from_df(pairs, 3)
        np.testing.assert_allclose(co, j[:2,2:5], atol=1e-13, rtol=0)
        np.testing.assert_allclose(ov, j[2:5,5:], atol=1e-13, rtol=0)
        assert [len(call.args[0]) for call in unpack.call_args_list] == (rows if fast else [])

    if layout == "shared":
        # 9 个 AO 只有 45 个下三角元素。多一列时必须在推断矩阵维数之前拒绝。
        df.loop = lambda **kwargs: iter([np.zeros((1, 46))])
        td.mf.max_memory = 10000
        with pytest.raises(ValueError, match="CDERI shape"):
            td._response_j_diagonals_from_df(4, 3)


def test_df_hdiag_file_and_fallback(tmp_path):
    mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="b3lyp").density_fit()
    mf.grids.level = 0
    mf.run(conv_tol=1e-11)
    assert mf.converged
    td = xsf.XSF_TDA_down(mf, method=0, SA=3)
    assert td.delta_a_diag_method == "auto"
    _, automatic = td.gen_tda_operation_sf()
    td.delta_a_diag_method = "response"
    _, ref = td.gen_tda_operation_sf()
    np.testing.assert_allclose(automatic, ref, atol=1e-10, rtol=0)
    td.delta_a_diag_method = "df"
    target = tmp_path / "hdiag.npy"
    _, diag = td.gen_tda_operation_sf(hdiag_file=target)
    np.testing.assert_allclose(diag, ref, atol=1e-10, rtol=0)
    # 禁止重新构建，确保合法文件直接复用，长度错误时明确报错。
    with patch.object(td, "_build_preconditioner_hdiag", side_effect=AssertionError):
        np.testing.assert_array_equal(td.gen_tda_operation_sf(hdiag_file=target)[1], diag)
        np.save(target, diag[1:])
        with pytest.raises(ValueError, match="Saved hdiag shape"):
            td.gen_tda_operation_sf(hdiag_file=target)
    # 同一种缺数据错误，显式 DF 需要报错，auto 要能恢复到响应法的对角元。
    with patch.object(td, "_df_cderi_data", side_effect=ValueError("no DF data")):
        for td.delta_a_diag_method in ("df", "pbc_df"):
            with pytest.raises(ValueError, match="no DF data"):
                td._response_j_diagonals()
        td.delta_a_diag_method = "auto"
        np.testing.assert_allclose(td.gen_tda_operation_sf()[1], ref, atol=1e-10, rtol=0)


def test_direct_open_shell_projection():
    mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="b3lyp")
    mf.grids.level = 0
    mf.run(conv_tol=1e-11)
    assert mf.converged
    td = xsf.XSF_TDA_down(mf, method=0, SA=3)
    c = mf.mo_coeff
    opened = c[:, td.nc:td.nc+td.no]
    ref = np.einsum("pqrs,pi,qu,ri,su->iu", mol.intor("int2e"), c, opened, c, opened,
                    optimize=True)
    tol = mf.direct_scf_tol
    for batch in (None, 1):
        co, ov = td._response_j_diagonals(batch_size=batch)
        np.testing.assert_allclose(co, ref[:td.nc], atol=1e-12, rtol=0)
        np.testing.assert_allclose(ov, ref[td.nc+td.no:].T, atol=1e-12, rtol=0)
    assert mf.direct_scf_tol == tol
