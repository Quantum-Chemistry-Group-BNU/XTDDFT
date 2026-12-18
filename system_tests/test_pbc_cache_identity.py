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
