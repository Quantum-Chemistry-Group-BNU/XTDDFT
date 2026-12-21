"""Out-of-core density-fitting CDERI cache helpers.

The molecular helpers in this module are a small correctness prototype for the
larger PBC/GPU4PySCF out-of-core path.  They keep the three-center DF tensor on
disk and read it over the auxiliary basis dimension when contracting to MO ERIs.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import h5py
import numpy as np
from pyscf import df, lib

from .backend import _asnumpy, contract


@dataclass(frozen=True)
class CderiCacheInfo:
    path: Path
    dataset: str
    naux: int
    nao_pair: int
    aosym: str


@dataclass(frozen=True)
class DFCderiCacheConfig:
    """Optional Gamma CDERI reuse. Load rejects legacy or mismatched files,
    auto replaces them, and build forces a fresh cache for each request.
    """

    mode: str = "off"
    cache_dir: Path | str | None = None
    tag: str = "df_cderi"
    build_backend: str = "gpu4pyscf"

    def __post_init__(self):
        mode = self.mode.lower()
        if mode not in ("off", "load", "build", "auto"):
            raise ValueError("df cderi cache mode must be 'off', 'load', 'build', or 'auto'")
        object.__setattr__(self, "mode", mode)
        build_backend = self.build_backend.lower()
        if build_backend not in ("gpu4pyscf", "outcore"):
            raise ValueError("df cderi cache build_backend must be 'gpu4pyscf' or 'outcore'")
        object.__setattr__(self, "build_backend", build_backend)
        if self.cache_dir is not None:
            object.__setattr__(self, "cache_dir", _as_path(self.cache_dir))


class PbcGammaCderiCacheHandle:
    """Keep an attached PBC gamma CDERI HDF5 cache alive for a GDF object."""

    def __init__(self, gdf, h5file):
        self.gdf = gdf
        self.h5file = h5file
        self.cderi = gdf._cderi
        self.build_request = None
        self.path = Path(h5file.filename).resolve()
        self.group = self.cderi[0].parent.name

    def matches(self, path, group):
        return (self.h5file and self.cderi is getattr(self.gdf, "_cderi", None)
                and self.cderi[0].id.valid
                and self.path == path.resolve() and self.group == "/" + group.strip("/"))

    def close(self) -> None:
        if self.h5file is not None:
            if getattr(self.gdf, "_cderi", None) is self.cderi:
                self.gdf._cderi = self.gdf._cderi_idx = self.gdf._cderip = None
            if getattr(self.gdf, "_xtddft_cache_handle", None) is self:
                self.gdf._xtddft_cache_handle = None
            self.h5file.close()
            self.h5file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _as_path(path) -> Path:
    return Path(path).expanduser()


def normalize_df_cderi_cache_config(config) -> DFCderiCacheConfig:
    if config is None:
        return DFCderiCacheConfig()
    if isinstance(config, DFCderiCacheConfig):
        return config
    if isinstance(config, (str, Path)):
        return DFCderiCacheConfig(mode="auto", cache_dir=config)
    if isinstance(config, dict):
        return DFCderiCacheConfig(**config)
    raise TypeError("df_cache must be None, a path, a dict, or DFCderiCacheConfig")


def _omega_label(omega) -> str:
    value = 0.0 if omega is None else float(omega)
    text = f"{abs(value):.12g}".replace(".", "p").replace("+", "")
    return f"minus_{text}" if value < 0 else text


def pbc_gamma_cderi_cache_path(config: DFCderiCacheConfig, omega=None) -> Path:
    if config.cache_dir is None:
        raise ValueError("df cderi cache requires cache_dir when mode is not 'off'")
    return _as_path(config.cache_dir) / f"{config.tag}_omega_{_omega_label(omega)}.h5"


def build_molecular_cderi_cache(
    mol,
    path,
    auxbasis="weigend+etb",
    dataset="j3c",
    max_memory=2000,
    overwrite=True,
) -> CderiCacheInfo:
    """Build a molecular DF CDERI HDF5 cache with PySCF outcore integrals."""

    cache_path = _as_path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not overwrite:
        return molecular_cderi_cache_info(cache_path, dataset=dataset)

    with TemporaryDirectory(dir=cache_path.parent) as tmp:
        pending = Path(tmp) / cache_path.name
        df.outcore.cholesky_eri(
            mol,
            str(pending),
            auxbasis=auxbasis,
            dataname=dataset,
            aosym="s2ij",
            max_memory=max_memory,
            verbose=getattr(mol, "verbose", 0),
        )
        with h5py.File(pending, "r+") as handle:
            handle[dataset].attrs["aosym"] = "s2ij"
            handle[dataset].attrs["auxbasis"] = str(auxbasis)
        info = molecular_cderi_cache_info(pending, dataset=dataset)
        if info.naux < 1 or info.nao_pair != mol.nao * (mol.nao + 1) // 2:
            raise ValueError("Invalid molecular CDERI dimensions")
        pending.replace(cache_path)
    return molecular_cderi_cache_info(cache_path, dataset=dataset)


def molecular_cderi_cache_info(path, dataset="j3c") -> CderiCacheInfo:
    cache_path = _as_path(path)
    with h5py.File(cache_path, "r") as handle:
        h5d = handle[dataset]
        naux, nao_pair = h5d.shape
        aosym = h5d.attrs.get("aosym", "s2ij")
        if isinstance(aosym, bytes):
            aosym = aosym.decode()
    return CderiCacheInfo(
        path=cache_path,
        dataset=dataset,
        naux=int(naux),
        nao_pair=int(nao_pair),
        aosym=str(aosym),
    )


def iter_molecular_cderi_blocks(path, dataset="j3c", block_size=256) -> Iterator[np.ndarray]:
    """Yield packed CDERI blocks from HDF5 over the auxiliary basis dimension."""

    if block_size <= 0:
        raise ValueError("block_size must be positive")
    cache_path = _as_path(path)
    with h5py.File(cache_path, "r") as handle:
        h5d = handle[dataset]
        naux = h5d.shape[0]
        for p0 in range(0, naux, block_size):
            p1 = min(p0 + block_size, naux)
            yield np.asarray(h5d[p0:p1])


def _normalize_mo_coeffs(mo_coeffs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(mo_coeffs, np.ndarray) and mo_coeffs.ndim == 2:
        coeffs = (mo_coeffs,) * 4
    else:
        coeffs = tuple(mo_coeffs)
    if len(coeffs) != 4:
        raise ValueError("mo_coeffs must be a 2D array or a sequence of four 2D arrays")
    return tuple(np.asarray(coeff) for coeff in coeffs)


def ao2mo_from_molecular_cderi_cache(
    path,
    mo_coeffs,
    dataset="j3c",
    block_size=256,
    compact=False,
) -> np.ndarray:
    """Contract cached molecular CDERI blocks to MO ERIs.

    The returned layout matches PySCF ``df.DF(...).ao2mo(..., compact=False)``:
    ``(nmo_i * nmo_j, nmo_k * nmo_l)``.
    """

    if compact:
        raise NotImplementedError("compact=True is not implemented for cached molecular CDERI ao2mo.")
    ci, cj, ck, cl = _normalize_mo_coeffs(mo_coeffs)
    ni, nj = ci.shape[1], cj.shape[1]
    nk, nl = ck.shape[1], cl.shape[1]
    eri = np.zeros((ni * nj, nk * nl), dtype=np.result_type(ci, cj, ck, cl, np.float64))

    for packed in iter_molecular_cderi_blocks(path, dataset=dataset, block_size=block_size):
        cderi = lib.unpack_tril(packed)
        lij = contract("Lpq,pi,qj->Lij", cderi, ci.conj(), cj).reshape(packed.shape[0], -1)
        lkl = contract("Lpq,pk,ql->Lkl", cderi, ck.conj(), cl).reshape(packed.shape[0], -1)
        eri += contract("Lp,Lq->pq", lij, lkl)
    return eri


def _gamma_omega(gdf, omega=None):
    if omega is None:
        omega = getattr(gdf, "_omega", None)
    if omega is None:
        omega = getattr(gdf.cell, "omega", 0.)
    return float(omega) or 0.


def _gamma_identity(gdf, omega=None):
    """Fingerprint the integral inputs, independently of the cache filename."""
    cell = gdf.cell
    inputs = dict(
        version=1, omega=_gamma_omega(gdf, omega), lattice=cell.lattice_vectors(),
        atoms=[cell.atom_symbol(i) for i in range(cell.natm)], coords=cell.atom_coords(),
        basis=cell._basis, shells=cell._bas[:, :4], pseudo=cell._pseudo, ecp=cell._ecp, cart=cell.cart,
        dimension=cell.dimension, low_dim_ft_type=cell.low_dim_ft_type,
        precision=cell.precision, mesh=cell.mesh, rcut=cell.rcut,
        df={name: getattr(gdf, name, None) for name in
            ("auxbasis", "exp_to_discard", "linear_dep_threshold", "mesh", "eta")},
    )
    data = json.dumps(inputs, sort_keys=True, allow_nan=False, default=lambda a: _asnumpy(a).tolist())
    return sha256(data.encode()).hexdigest()


def _check_gamma_identity(h5g, gdf, omega=None):
    if (h5g.attrs.get("identity") != _gamma_identity(gdf, omega)
            or h5g.attrs.get("omega") != _gamma_omega(gdf, omega)
            or not h5g.attrs.get("is_gamma_point", False)
            or h5g.attrs.get("nao") != gdf.cell.nao):
        raise ValueError("CDERI cache identity mismatch or missing. Rebuild for the current cell.")


@contextmanager
def _gamma_output(path, gdf, group, omega=None):
    """Publish a complete cache in one rename, including when an old reader is open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = _gamma_identity(gdf, omega)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        yield pending
        with h5py.File(pending, "r+") as handle:
            h5g = handle[group]
            h5g.attrs["identity"] = identity
            _check_gamma_identity(h5g, gdf, omega)
            if ("cderi_idx_diag" not in h5g
                    or h5g["cderi_0"].shape[1] != h5g["cderi_idx_pair"].size):
                raise ValueError("CDERI AO-pair index count mismatch")
        pending.replace(path)


def _existing_gamma_info(gdf, path, group, omega=None):
    with h5py.File(path, "r") as handle:
        _check_gamma_identity(handle[group], gdf, omega)
    return pbc_gamma_cderi_cache_info(path, group=group)


def _require_pbc_gamma_gdf(gdf) -> None:
    if not getattr(gdf, "is_gamma_point", False):
        raise NotImplementedError("Only gamma-point PBC GDF objects are supported.")
    cderi = getattr(gdf, "_cderi", None)
    if cderi is None or 0 not in cderi:
        raise ValueError("gdf._cderi[0] is not available. Build the gamma-point GDF first.")
    if getattr(gdf, "_cderi_idx", None) is None:
        raise ValueError("gdf._cderi_idx is not available. Build the gamma-point GDF first.")


def build_pbc_gamma_cderi_cache(
    gdf,
    path,
    group="pbc_gamma",
    overwrite=True,
) -> CderiCacheInfo:
    """Write a built GPU4PySCF/PBC gamma CDERI object to HDF5."""

    _require_pbc_gamma_gdf(gdf)
    cache_path = _as_path(path)
    if cache_path.exists() and not overwrite:
        return _existing_gamma_info(gdf, cache_path, group)

    if isinstance(gdf._cderi[0], h5py.Dataset):
        _check_gamma_identity(gdf._cderi[0].parent, gdf)
    cderi0 = _asnumpy(gdf._cderi[0])
    pair_idx, diag_idx = gdf._cderi_idx
    with _gamma_output(cache_path, gdf, group) as pending, h5py.File(pending, "w") as handle:
        h5g = handle.create_group(group)
        h5g.create_dataset("cderi_0", data=cderi0)
        cderip = getattr(gdf, "_cderip", None)
        if cderip is not None and 0 in cderip:
            h5g.create_dataset("cderip_0", data=_asnumpy(cderip[0]))
        h5g.create_dataset("cderi_idx_pair", data=_asnumpy(pair_idx).astype(np.int64, copy=False))
        h5g.create_dataset("cderi_idx_diag", data=_asnumpy(diag_idx).astype(np.int64, copy=False))
        h5g.attrs["format"] = "gpu4pyscf_pbc_gamma_cderi"
        h5g.attrs["is_gamma_point"] = True
        h5g.attrs["nao"] = int(getattr(gdf, "nao", getattr(getattr(gdf, "cell", None), "nao", 0)))
        h5g.attrs["omega"] = _gamma_omega(gdf)
        h5g.attrs["auxbasis"] = repr(getattr(gdf, "auxbasis", None))
    return pbc_gamma_cderi_cache_info(cache_path, group=group)


def pbc_gamma_cderi_cache_info(path, group="pbc_gamma") -> CderiCacheInfo:
    cache_path = _as_path(path)
    with h5py.File(cache_path, "r") as handle:
        h5g = handle[group]
        h5d = h5g["cderi_0"]
        naux, nao_pair = h5d.shape
    return CderiCacheInfo(
        path=cache_path,
        dataset=f"{group}/cderi_0",
        naux=int(naux),
        nao_pair=int(nao_pair),
        aosym="gpu4pyscf_pbc_gamma_compressed",
    )


def attach_pbc_gamma_cderi_cache(gdf, path, group="pbc_gamma", *, omega=None) -> PbcGammaCderiCacheHandle:
    """Attach an HDF5-backed gamma CDERI cache to a GPU4PySCF PBC GDF object."""

    cache_path = _as_path(path)
    handle = h5py.File(cache_path, "r")
    try:
        h5g = handle[group]
        _check_gamma_identity(h5g, gdf, omega)
        cderi = h5g["cderi_0"]
        cderip = {0: h5g["cderip_0"]} if "cderip_0" in h5g else {}
        pair_idx = np.asarray(h5g["cderi_idx_pair"])
        diag_idx = np.asarray(h5g["cderi_idx_diag"])
        if (pair_idx.size != cderi.shape[1] or np.any(pair_idx < 0)
                or np.any(pair_idx >= gdf.cell.nao**2)):
            raise ValueError("Invalid CDERI AO-pair indices")
        if gdf.__class__.__module__.startswith("gpu4pyscf"):
            import cupy as cp

            cp.cuda.runtime.getDeviceCount()
            pair_idx = cp.asarray(pair_idx)
            diag_idx = cp.asarray(diag_idx)
        previous = getattr(gdf, "_xtddft_cache_handle", None)
        if previous is not None and previous.gdf is gdf:
            previous.close()
        gdf.is_gamma_point = True
        gdf.nao = gdf.cell.nao
        gdf._omega = float(h5g.attrs["omega"])
        gdf._cderi = {0: cderi}
        gdf._cderip = cderip
        gdf._cderi_idx = (pair_idx, diag_idx)
        binding = PbcGammaCderiCacheHandle(gdf, handle)
        gdf._xtddft_cache_handle = binding
        return binding
    except Exception:
        handle.close()
        raise


def _uninstall_streaming_df_jk(gdf):
    if not hasattr(gdf, "_xtddft_streaming_original_get_jk"):
        return
    original = gdf._xtddft_streaming_original_get_jk
    paths = gdf._xtddft_streaming_cache_paths
    # 类方法应由实例重新绑定。直接写回已绑定的 original，会让后续短程浅拷贝
    # 仍在全程对象上求 J/K。调用方原先在实例上设置的自定义方法则要原样恢复。
    if getattr(original, "__func__", None) is getattr(type(gdf), "get_jk", False):
        del gdf.get_jk
    else:
        gdf.get_jk = original
    del gdf._xtddft_streaming_original_get_jk
    del gdf._xtddft_streaming_cache_paths
    del gdf._xtddft_streaming_aux_block_size
    # 继承钩子的短程副本与父对象共享同一个路径字典。按对象身份判断，
    # 避免误卸载路径相同但由调用者独立安装的接口。
    for child in getattr(gdf, "_rsh_df", {}).values():
        if getattr(child, "_xtddft_streaming_cache_paths", None) is paths:
            _uninstall_streaming_df_jk(child)


def prepare_pbc_gamma_df_cderi_cache(gdf, config=None, omega=None, group="pbc_gamma",
                                    *, reuse_build=False):
    """Validate before reuse. A TD solve may reuse its own explicit build across matvecs."""
    cfg = normalize_df_cderi_cache_config(config)
    active = getattr(gdf, "_xtddft_cache_handle", None)
    if active is not None and active.gdf is not gdf:
        active = None  # A shallow range-separated copy does not own the parent handle.
    if cfg.mode == "off":
        if active is not None:
            active.close()
        # 流式读取每次自行打开文件，即使没有常驻句柄，也要移除钩子及其 Ewald 缓存。
        _uninstall_streaming_df_jk(gdf)
        return None
    if not getattr(gdf, "is_gamma_point", False):
        return None

    omega = _gamma_omega(gdf, omega)
    path = pbc_gamma_cderi_cache_path(cfg, omega=omega)
    force = cfg.mode == "build"
    if active is not None and active.matches(path, group):
        if reuse_build and active.build_request is cfg:
            force = False
        if not force and active.h5file[group].attrs.get("identity") == _gamma_identity(gdf, omega):
            return active

    if not force and path.exists():
        try:
            return attach_pbc_gamma_cderi_cache(gdf, path, group, omega=omega)
        except (KeyError, ValueError, OSError):
            if cfg.mode == "load":
                raise
    elif cfg.mode == "load":
        raise FileNotFoundError(f"CDERI cache does not exist: {path}")

    if _gamma_omega(gdf) != omega:
        raise ValueError("Build CDERI with a GDF object configured for the requested omega.")
    if active is not None:
        active.close()
    if cfg.build_backend == "outcore":
        from .pbc_cderi_outcore import build_pbc_gamma_cderi_cache_outcore

        build_pbc_gamma_cderi_cache_outcore(gdf, path, group=group)
    else:
        # Never copy an old attached dataset into a cache for a new geometry.
        if hasattr(gdf, "build"):
            gdf._cderi = None
            gdf.auxcell = None
            gdf.build()
        build_pbc_gamma_cderi_cache(gdf, path, group=group)
    binding = attach_pbc_gamma_cderi_cache(gdf, path, group, omega=omega)
    binding.build_request = cfg
    return binding
