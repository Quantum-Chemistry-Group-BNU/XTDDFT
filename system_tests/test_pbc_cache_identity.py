"""Gamma CDERI cache identity, including reuse with the same AO dimensions."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from pyscf.pbc import df, gto

from XTDDFT.utils.df_cderi_cache import (
    attach_pbc_gamma_cderi_cache, build_pbc_gamma_cderi_cache,
    prepare_pbc_gamma_df_cderi_cache as prepare,
)
from XTDDFT.utils.pbc_cderi_outcore import write_pbc_gamma_cderi_cache_from_blocks
from XTDDFT.utils.streaming_pbc_df_jk import install_streaming_df_jk, streaming_jk_from_h5


DM = np.array([[1., .1], [.4, .7]])


def gamma(distance):
    # Real PySCF integrals in the compressed layout expected by the GPU writer.
    cell = gto.M(atom=f"H 2 2 2; H 2 2 {2+distance}", a=np.eye(3)*6,
                 basis="sto-3g", precision=1e-8, mesh=[17]*3, verbose=0)
    gdf = df.GDF(cell)
    gdf.auxbasis = "weigend"
    gdf.build()
    jk = gdf.get_jk(DM, hermi=0, exxdiv=None)
    blocks = list(gdf.sr_loop(compact=True))
    assert all(sign == 1 and np.max(abs(imag)) < 1e-12 for _, imag, sign in blocks)
    data = np.vstack([real for real, _, _ in blocks])
    return cell, data, jk


@pytest.fixture(scope="module")
def geometries():
    return gamma(.74), gamma(1.30)


def adapted(geometry):
    cell, data, _ = geometry
    rows, cols = np.tril_indices(cell.nao)
    return SimpleNamespace(cell=cell, nao=cell.nao, is_gamma_point=True, auxbasis="weigend",
                           _cderi={0: data}, _cderi_idx=(rows*cell.nao+cols, np.flatnonzero(rows==cols)),
                           get_jk=None)


def test_auto_rebuilds_and_load_rejects_before_mutating(geometries, tmp_path):
    a, b = geometries
    with prepare(adapted(a), tmp_path) as h:
        path = h.h5file.filename
    obj = adapted(b)
    with pytest.raises(ValueError, match="identity"):
        prepare(obj, dict(cache_dir=tmp_path, mode="load"))
    assert obj._cderi[0] is b[1]
    for geometry in (b, b, a):
        obj = adapted(geometry)
        with prepare(obj, tmp_path) as h:
            assert prepare(obj, tmp_path) is h
            for size in (1, 7, 256):
                actual = streaming_jk_from_h5(path, DM, aux_block_size=size, hermi=0, use_gpu=False)
                np.testing.assert_allclose(actual, geometry[2], atol=1e-10, rtol=0)
        assert obj._cderi is None


def test_live_handle_and_build(geometries, tmp_path):
    a, b = geometries
    obj = adapted(a)
    builds = []

    def build():
        builds.append(obj.cell)
        obj._cderi = {0: b[1]}
        obj._cderi_idx = adapted(b)._cderi_idx

    first = prepare(obj, tmp_path)
    obj.cell = b[0]
    obj.build = build
    with pytest.raises(ValueError, match="identity"):
        prepare(obj, dict(cache_dir=tmp_path, mode="load"))
    with prepare(obj, tmp_path) as second:
        assert second is not first
        np.testing.assert_array_equal(obj._cderi[0], b[1])
        with prepare(obj, dict(cache_dir=tmp_path, mode="build")) as third:
            assert third is not second
            first.close()
            np.testing.assert_array_equal(obj._cderi[0], b[1])
    assert len(builds) == 2


def test_validate_outcore_and_legacy(geometries, tmp_path):
    a, b = geometries
    obj = adapted(a)
    path = tmp_path / "cache.h5"
    write_pbc_gamma_cderi_cache_from_blocks(
        obj, path, cderi_blocks=[(0, 3, a[1])], cderi_shape=a[1].shape,
        cderi_idx=obj._cderi_idx)
    with attach_pbc_gamma_cderi_cache(adapted(a), path):
        pass
    aux = adapted(a)
    aux.auxbasis = "other"
    lattice = adapted(a)
    lattice.cell = a[0].copy()
    lattice.cell.a = np.eye(3)*7
    short_range = adapted(a)
    short_range._omega = -.11
    for other in (adapted(b), aux, lattice, short_range):
        with pytest.raises(ValueError, match="identity"):
            attach_pbc_gamma_cderi_cache(other, path)
    with h5py.File(path, "r+") as handle:
        del handle["pbc_gamma"].attrs["identity"]
    with pytest.raises(ValueError, match="identity"):
        attach_pbc_gamma_cderi_cache(adapted(a), path)


def test_streaming_validates_install_and_reads(geometries, tmp_path):
    a, b = geometries
    path = tmp_path / "shared_omega_0.h5"
    build_pbc_gamma_cderi_cache(adapted(a), path)
    opts = dict(cache_dir=tmp_path, tag="shared", omegas=(0.,), build_cache=False, use_gpu=False)
    with pytest.raises(ValueError, match="identity"):
        install_streaming_df_jk(SimpleNamespace(with_df=adapted(b)), **opts)
    obj = adapted(a)
    install_streaming_df_jk(SimpleNamespace(with_df=obj), **opts)
    np.testing.assert_allclose(obj.get_jk(DM, hermi=0), a[2], atol=1e-10, rtol=0)
    obj.cell = b[0]
    with pytest.raises(ValueError, match="identity"):
        obj.get_jk(DM)
    obj.cell = a[0]
    build_pbc_gamma_cderi_cache(adapted(b), path)
    with pytest.raises(ValueError, match="identity"):
        obj.get_jk(DM)


def test_explicit_build_once_per_response_and_off(geometries, tmp_path, monkeypatch):
    from XTDDFT.XTDDFT import base
    from XTDDFT.utils.df_cderi_cache import DFCderiCacheConfig

    obj = adapted(geometries[0])
    mf = SimpleNamespace(cell=obj.cell, with_df=obj)
    monkeypatch.setattr(base, "_is_gpu4pyscf_df", lambda gdf: gdf is obj)
    builds = []

    def build():
        builds.append(True)
        fresh = adapted(geometries[0])
        obj._cderi, obj._cderi_idx = fresh._cderi, fresh._cderi_idx

    obj.build = build
    cfg = DFCderiCacheConfig(mode="build", cache_dir=tmp_path)
    for count in (1, 2):
        base._set_df_cache_config_on_mf(mf, cfg)
        handle = base._prepare_pbc_gamma_df_cache(mf)
        assert base._prepare_pbc_gamma_df_cache(mf) is handle
        assert len(builds) == count
    base._set_df_cache_config_on_mf(mf, {"mode": "off"})
    assert handle.h5file is None and obj._cderi is None


def test_signed_omega_and_interrupted_rebuild(geometries, tmp_path):
    obj = adapted(geometries[0])
    obj._omega = -.11
    path = tmp_path / "range.h5"
    build_pbc_gamma_cderi_cache(obj, path)
    old = path.read_bytes()
    with pytest.raises(ValueError, match="cover"):
        write_pbc_gamma_cderi_cache_from_blocks(
            obj, path, cderi_blocks=[(0, 2, obj._cderi[0][:, :2])],
            cderi_shape=obj._cderi[0].shape, cderi_idx=obj._cderi_idx)
    assert path.read_bytes() == old
    with pytest.raises(ValueError, match="identity"):
        streaming_jk_from_h5(path, DM, gdf=obj, omega=.11, use_gpu=False)
    with h5py.File(path, "r+") as handle:
        handle["pbc_gamma"].attrs["omega"] = .11
    with pytest.raises(ValueError, match="identity"):
        attach_pbc_gamma_cderi_cache(obj, path)


def test_streaming_auto_build_and_hook(geometries, tmp_path, monkeypatch):
    from XTDDFT.utils import pbc_cderi_outcore

    a, b = geometries
    build_pbc_gamma_cderi_cache(adapted(a), tmp_path / "shared_omega_0.h5")
    obj = adapted(b)
    builds = []

    def hook(gdf, path, group, overwrite):
        builds.append(gdf.cell)
        build_pbc_gamma_cderi_cache(gdf, path, group, overwrite)
        # A third-party builder knows the tensor layout, not our metadata.
        with h5py.File(path, "r+") as handle:
            del handle[group].attrs["identity"]

    builder = SimpleNamespace(build_cderi_outcore=hook)
    monkeypatch.setattr(pbc_cderi_outcore, "_require_gpu4pyscf_rsdf_builder", lambda: builder)
    for _ in range(2):
        install_streaming_df_jk(SimpleNamespace(with_df=obj), cache_dir=tmp_path, tag="shared",
                                omegas=(0.,), build_cache=True, use_gpu=False)
        np.testing.assert_allclose(obj.get_jk(DM, hermi=0), b[2], atol=1e-10, rtol=0)
    assert len(builds) == 1
    prepare(obj, {"mode": "off"})
    assert obj.get_jk is None and obj._cderi is None


@pytest.mark.parametrize("existing", [False, True])
def test_gamma_block_stream_integrity(geometries, tmp_path, existing):
    a, b = geometries
    obj = adapted(b)
    data = b[1]
    path = tmp_path / "gamma.h5"

    def write(blocks):
        return write_pbc_gamma_cderi_cache_from_blocks(
            obj, path, cderi_blocks=blocks, cderi_shape=data.shape, cderi_idx=obj._cderi_idx)

    def interrupted():
        yield 0, 3, data
        raise RuntimeError("interrupted")

    if existing:
        build_pbc_gamma_cderi_cache(adapted(a), path)
        original = path.read_bytes()
    full = (0, 3, data)
    first = (0, 2, data[:, :2])
    for blocks, message in (
        ([full, full], "column 0"),
        ([full, (1, 2, 2 * data[:, 1:2])], "column 1"),
        ([first, (1, 3, data[:, 1:])], "column 1"),
        ([first], "missing column 2"),
        ([(0, 4, data)], "range"),
        ([(0, 2, data)], "shape"),
        ([(0, 2, data[:, :2].astype("f4")), (2, 3, data[:, 2:])], "dtype"),
        ([first, (2, 3, data[:, 2:].astype("f4"))], "dtype"),
        (interrupted(), "interrupted"),
    ):
        with pytest.raises((ValueError, RuntimeError), match=message):
            write(blocks)
        if existing:
            assert path.read_bytes() == original
            jk = streaming_jk_from_h5(path, DM, hermi=0, use_gpu=False)
            np.testing.assert_allclose(jk, a[2], atol=1e-10, rtol=0)
        else:
            assert not path.exists()
    assert write([(2, 3, data[:, 2:]), first]).path == path
    for size in (1, 7, 256):
        jk = streaming_jk_from_h5(path, DM, hermi=0, use_gpu=False, aux_block_size=size)
        np.testing.assert_allclose(jk, b[2], atol=1e-10, rtol=0)


def test_molecular_cache_replacement(tmp_path, monkeypatch):
    from pyscf import df as molecular_df, gto as molecular_gto
    from pyscf.lib.exceptions import BasisNotFoundError
    from XTDDFT.utils import df_cderi_cache as cache

    mol = molecular_gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", verbose=0)
    path = tmp_path / "mol.h5"
    build = cache.build_molecular_cderi_cache
    with pytest.raises(BasisNotFoundError):
        build(mol, path, auxbasis="invalid-basis")
    assert not path.exists()
    info = build(mol, path, auxbasis="weigend")
    old = path.read_bytes()
    assert build(mol, path, auxbasis="invalid-basis", overwrite=False) == info
    with pytest.raises(BasisNotFoundError):
        build(mol, path, auxbasis="invalid-basis")
    assert path.read_bytes() == old

    def fail_validation(*args, **kwargs):
        raise OSError("failed after integral build")

    with monkeypatch.context() as patch:
        patch.setattr(cache, "molecular_cderi_cache_info", fail_validation)
        with pytest.raises(OSError, match="integral build"):
            build(mol, path, auxbasis="weigend", dataset="new")
    assert path.read_bytes() == old
    assert cache.molecular_cderi_cache_info(path) == info
    new = build(mol, path, auxbasis="weigend", dataset="new")
    assert new.path == path and new.dataset == "new" and list(tmp_path.iterdir()) == [path]
    coeff = np.array([[.8, .6], [-.6, .8]])
    direct = molecular_df.DF(mol, auxbasis="weigend").ao2mo(coeff, compact=False)
    mo = cache.ao2mo_from_molecular_cderi_cache(path, coeff, dataset="new", block_size=1)
    np.testing.assert_allclose(mo, direct, atol=1e-10, rtol=0)


def _write_real_gamma(gdf, path, omega, chunked):
    from contextlib import nullcontext

    # 用真实 CPU GDF 的三中心积分生成两种流式文件，保持带符号的 omega 和 DF 参数。
    with (gdf.range_coulomb(omega) if omega else nullcontext(gdf)) as source:
        blocks = list(source.sr_loop(compact=True))
        assert all(s == 1 and np.max(abs(im)) < 1e-12 for _, im, s in blocks)
        data = np.vstack([r for r, _, _ in blocks])
    rows, cols = np.tril_indices(gdf.cell.nao)
    idx = rows * gdf.cell.nao + cols, np.flatnonzero(rows == cols)
    if chunked:
        write_pbc_gamma_cderi_cache_from_blocks(
            gdf, path, cderi_blocks=[(0, 1, data[:, :1]), (1, len(rows), data[:, 1:])],
            cderi_shape=data.shape, cderi_idx=idx, omega=omega)
    else:
        obj = gdf.copy()
        obj._cderi, obj._cderi_idx, obj._omega = {0: data}, idx, omega
        build_pbc_gamma_cderi_cache(obj, path)


@pytest.mark.parametrize("chunked", [False, True])
def test_streaming_batch_and_ewald(geometries, tmp_path, chunked):
    from unittest.mock import patch
    from XTDDFT.utils import streaming_pbc_df_jk as stream

    gdf = df.GDF(geometries[0][0])
    gdf.is_gamma_point, gdf.auxbasis = True, "weigend"
    gdf.build()
    mf = SimpleNamespace(with_df=gdf)
    for filename, omega in (("0", 0.), ("minus_0p11", -.11)):
        path = tmp_path / f"trial_omega_{filename}.h5"
        _write_real_gamma(gdf, path, omega, chunked)
        with h5py.File(path, "r") as h:
            assert (h["pbc_gamma/cderi_0"].chunks is not None) == chunked

    original = gdf.get_jk
    for size in (None, 1, 7, 256):
        install_streaming_df_jk(mf, cache_dir=tmp_path, tag="trial", aux_block_size=size,
                                build_cache=False, use_gpu=False)
        assert gdf._xtddft_streaming_aux_block_size == size
        with patch.object(stream, "_gamma_ewald_terms", wraps=stream._gamma_ewald_terms) as terms:
            for omega in (0., -.11):
                calls = terms.call_count
                for exxdiv in (None, "ewald"):
                    for j, k in ((True, False), (False, True), (True, True)):
                        opts = dict(omega=omega, exxdiv=exxdiv, hermi=0, with_j=j, with_k=k)
                        # 同一 omega 下改变密度的方向和幅度，检验缓存只复用 S 和 Madelung，
                        # 每个密度的 S D S 仍与原生结果一致。
                        for dm in (DM, np.stack([DM.T, 2*DM])):
                            ref = original(dm, **opts)
                            result = gdf.get_jk(dm, **opts)
                            for a, b in zip(result, ref):
                                if b is None:
                                    assert a is None
                                else:
                                    assert a.shape == b.shape
                                    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
                        assert terms.call_count == calls + int(k and exxdiv == "ewald")
    prepare(gdf, {"mode": "off"})
    assert gdf.get_jk == original and "get_jk" not in vars(gdf)


def test_streaming_ewald_identity(geometries, tmp_path, monkeypatch):
    from XTDDFT.utils import streaming_pbc_df_jk as stream

    a, b = geometries
    path = tmp_path / "trial_omega_0.h5"
    build_pbc_gamma_cderi_cache(adapted(a), path)
    obj = adapted(a)
    mf = SimpleNamespace(with_df=obj)
    install_streaming_df_jk(mf, cache_dir=tmp_path, tag="trial", omegas=(0.,),
                            build_cache=False, use_gpu=False)
    calls = []
    def terms(*args, **kw):
        calls.append(obj.cell)
        return np.eye(2), len(calls)
    monkeypatch.setattr(stream, "_gamma_ewald_terms", terms)
    np.testing.assert_allclose(obj.get_jk(DM, hermi=0, exxdiv="ewald")[1], a[2][1]+DM,
                               atol=1e-10, rtol=0)
    # 文件名和 AO 维数都没变。先验证旧晶胞被拒绝，再验证新晶胞会重新求常量。
    build_pbc_gamma_cderi_cache(adapted(b), path)
    with pytest.raises(ValueError, match="identity"):
        obj.get_jk(DM, hermi=0, exxdiv="ewald")
    assert len(calls) == 1
    obj.cell = b[0]
    np.testing.assert_allclose(obj.get_jk(DM, hermi=0, exxdiv="ewald")[1], b[2][1]+2*DM,
                               atol=1e-10, rtol=0)
    assert calls == [a[0], b[0]]


def test_streaming_memory_budget(geometries, tmp_path, monkeypatch):
    from XTDDFT.utils import streaming_pbc_df_jk as stream

    obj = adapted(geometries[0])
    path = tmp_path / "trial_omega_0.h5"
    build_pbc_gamma_cderi_cache(obj, path)
    mf = SimpleNamespace(with_df=obj)
    for size in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="aux_block_size"):
            install_streaming_df_jk(mf, cache_dir=tmp_path, aux_block_size=size)
        with pytest.raises(ValueError, match="aux_block_size"):
            streaming_jk_from_h5(path, DM, aux_block_size=size, use_gpu=False)
    assert obj.get_jk is None
    install_streaming_df_jk(mf, cache_dir=tmp_path, tag="trial", omegas=(0.,),
                            aux_block_size=None, build_cache=False, use_gpu=False)
    sizes = []
    expand = stream._expand_cderi_block
    def record(block, *args):
        sizes.append(len(block))
        return expand(block, *args)
    monkeypatch.setattr(stream, "_expand_cderi_block", record)
    naux = obj._cderi[0].shape[0]
    # 单个实 DM 的输出和索引占 200 字节，每行 96 字节。7 行时应出现尾块。
    for available, batch in ((None, 1), (2*(200+7*96), 7), (2**20, naux)):
        sizes.clear()
        monkeypatch.setattr(stream, "_free_bytes", lambda *_: (available, None))
        np.testing.assert_allclose(obj.get_jk(DM, hermi=0), geometries[0][2], atol=1e-10, rtol=0)
        assert sizes == [min(batch, naux-i) for i in range(0, naux, batch)]
    monkeypatch.setattr(stream, "_free_bytes", lambda *_: (512, None))
    with pytest.raises(MemoryError, match="density batch"):
        obj.get_jk(DM)
    # 分别验证显存与主存限制，避免为测试实际创建大型 GPU 数组。
    data = SimpleNamespace(shape=(100, 3), dtype=np.dtype(float), chunks=(4, 3))
    auto = stream._auto_aux_block_size
    gpu = object()
    monkeypatch.setattr(stream, "_free_bytes", lambda *_: (2**20, 2*(176+6*96)))
    assert auto(data, DM[None], True, True, gpu, obj) == 4
    assert auto(data, np.stack([DM]*3), True, True, gpu, obj) < 4
    assert auto(data, DM[None].astype(complex), True, True, gpu, obj) < 4
    assert auto(data, DM[None], True, False, gpu, obj) > 4
    monkeypatch.setattr(stream, "_free_bytes", lambda *_: (2*(72+3*24), 2**20))
    assert auto(data, DM[None], True, True, gpu, obj) == 3
    monkeypatch.setattr(stream, "_free_bytes", lambda *_: (None, 1))
    with pytest.raises(MemoryError, match="GPU"):
        auto(data, DM[None], True, True, gpu, obj)


def test_hse_short_range_streaming_route(tmp_path):
    from unittest.mock import patch
    from pyscf.pbc import dft
    from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
    from XTDDFT.utils import streaming_pbc_df_jk as stream

    cell = gto.M(atom="O 2.5 2.5 2; O 2.5 2.5 3.2075", a=np.eye(3)*6, spin=2,
                 basis="sto-3g", precision=1e-8, mesh=[17]*3, verbose=0)
    mf = dft.ROKS(cell, xc="hse06", exxdiv="ewald").density_fit(auxbasis="weigend")
    mf.chkfile = None
    mf.run(conv_tol=1e-10)
    assert mf.converged
    gdf = mf.with_df
    gdf.is_gamma_point = True
    full, sr = tmp_path/"trial_omega_0.h5", tmp_path/"trial_omega_minus_0p11.h5"
    _write_real_gamma(gdf, full, 0., False)
    _write_real_gamma(gdf, sr, -.11, True)
    vind, h = XSF_TDA_down(mf, method=0, SA=0, davidson_verbose=False).gen_tda_operation_sf()
    z = np.random.default_rng(20).normal(size=(2, len(h)))
    ref = vind(z)
    # 已有短程对象时旧代码绕过钩子，首次创建时旧代码会选到全程文件。还要验证无文件时原生回退。
    for cached, omegas in [(True, (0., -.11)), (False, (0., -.11)), (False, (0.,))]:
        if not cached:
            gdf._rsh_df.clear()
        install_streaming_df_jk(mf, cache_dir=tmp_path, tag="trial", omegas=omegas,
                                aux_block_size=None, build_cache=False, use_gpu=False)
        if -.11 not in omegas:
            # 稠密 AO→MO 变换会先创建短程副本，不能让它带着父钩子进入原生回退。
            with gdf.range_coulomb(-.11) as sr_df:
                sr_df.ao2mo(np.eye(cell.nao))
        with patch.object(stream, "streaming_jk_from_h5", wraps=stream.streaming_jk_from_h5) as reads:
            np.testing.assert_allclose(vind(z), ref, rtol=0, atol=1e-10)
            # 已有短程对象时原生回退也能给出正确值，必须记录文件和 omega 才能确认走了流式路径。
            paths = [(c.args[0], c.kwargs["omega"]) for c in reads.call_args_list]
            assert paths == ([(sr, -.11)] if -.11 in omegas else [])
    # 让卸载前创建的副本继续存活，检查它不会在关闭流式接口后调用旧的全程钩子。
    gdf._rsh_df.clear()
    with gdf.range_coulomb(-.11) as sr_df:
        sr_df.ao2mo(np.eye(cell.nao))
    prepare(gdf, {"mode": "off"})
    assert "get_jk" not in vars(sr_df)
    np.testing.assert_allclose(vind(z), ref, rtol=0, atol=1e-10)
