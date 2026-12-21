"""Streaming gamma-point PBC DF J/K from HDF5 CDERI caches.

This module is intentionally narrow: it targets gamma-point GPU4PySCF PBC GDF
objects whose compressed CDERI tensor has been written by
XTDDFT.utils.df_cderi_cache.  The J/K contraction reads auxiliary-function
blocks from HDF5, optionally sized to fit the current density batch and memory.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import reduce
from numbers import Integral
from pathlib import Path
from types import MethodType

import h5py
import numpy as np


STREAMING_PBC_DF_JK_VERSION = "2026-06-11-gpu-overlap-ewald"


def _omega_key(omega) -> float:
    value = 0.0 if omega is None else float(omega)
    return 0.0 if abs(value) < 1e-14 else value


def _array_module(use_gpu: bool):
    if not use_gpu:
        return np
    try:
        import cupy as cp
    except ModuleNotFoundError as err:
        raise RuntimeError("use_gpu=True requires cupy") from err
    return cp


def _normalize_dm(dm, xp):
    arr = xp.asarray(dm)
    if arr.ndim == 2:
        return arr.reshape(1, arr.shape[0], arr.shape[1]), True
    if arr.ndim == 3:
        return arr, False
    raise NotImplementedError(
        "streaming PBC DF J/K supports 2D DM or stacked 3D DM only"
    )


def _restore_shape(value, single_dm):
    if value is None:
        return None
    return value[0] if single_dm else value


def _expand_cderi_block(packed, rows, cols, nao, xp):
    block = xp.zeros((packed.shape[0], nao, nao), dtype=packed.dtype)
    block[:, rows, cols] = packed
    block[:, cols, rows] = packed
    return block


def _is_gamma_kpts(value) -> bool:
    if value is None:
        return True
    arr = np.asarray(value)
    if arr.shape == (3,):
        return bool(np.allclose(arr, 0.0))
    if arr.shape == (1, 3):
        return bool(np.allclose(arr, 0.0))
    return False


def _apply_ewald_exxdiv_for_gamma(vk, dm, overlap, madelung, xp):
    """Apply PySCF's gamma-point Ewald exchange-divergence correction."""

    if vk is None:
        return None
    dm_work, single_dm = _normalize_dm(dm, xp)
    vk_work, vk_single = _normalize_dm(vk, xp)
    if single_dm != vk_single:
        raise ValueError("vk and dm stack dimensions are inconsistent")

    s = xp.asarray(overlap)
    correction = xp.asarray(madelung) * xp.stack([
        reduce(xp.dot, (s, dm_i, s)) for dm_i in dm_work
    ])
    vk_work = vk_work + correction
    return _restore_shape(vk_work, single_dm)


def _should_apply_ewald_exxdiv(*, with_k, exxdiv) -> bool:
    return bool(with_k and isinstance(exxdiv, str) and exxdiv.lower() == "ewald")


def _gamma_madelung(cell, *, tools_module=None):
    if tools_module is None:
        from pyscf.pbc import tools as tools_module

    return tools_module.pbc.madelung(cell, np.zeros((1, 3)))


def _gamma_overlap(cell, *, kpts=None, use_gpu=False, int1e_module=None):
    if int1e_module is None and use_gpu:
        try:
            from gpu4pyscf.pbc.gto import int1e as int1e_module
        except Exception:
            int1e_module = None

    if int1e_module is None:
        overlap = cell.pbc_intor("int1e_ovlp", hermi=1, kpts=kpts)
    else:
        overlap = int1e_module.int1e_ovlp(cell, kpts=kpts)

    if getattr(overlap, "ndim", 0) == 3 and overlap.shape[0] == 1:
        return overlap[0]
    return overlap


def _gamma_ewald_terms(
    dfobj, omega, *, kpts=None, use_gpu=False, tools_module=None, int1e_module=None
):
    """Return gamma-point overlap and Madelung in the requested range context."""

    # 计算 Ewald 常量只需切换晶胞的程分离参数。若在 GDF 上切换，
    # 后端可能缓存继承流式钩子的短程副本，干扰后续原生 J/K 调用。
    cell = dfobj.cell
    with cell.with_range_coulomb(_omega_key(omega)):
        overlap = _gamma_overlap(
            cell, kpts=kpts, use_gpu=use_gpu, int1e_module=int1e_module
        )
        madelung = _gamma_madelung(cell, tools_module=tools_module)
        return overlap, madelung


def _validate_aux_block_size(size):
    # None 由每次收缩按实际负载选批长。bool 虽是整数子类，却不能用来表示行数。
    if size is not None and (not isinstance(size, Integral) or isinstance(size, bool) or size <= 0):
        raise ValueError("aux_block_size must be a positive integer or None")


def _free_bytes(gdf, xp):
    host = None
    try:
        import psutil
    except ImportError:
        pass
    else:
        try:
            host = psutil.virtual_memory().available
            limit = getattr(gdf, "max_memory", None)
            if limit is not None:
                # max_memory 是整个进程的 MB 上限。扣掉已驻留内存后还要受系统可用量约束。
                host = min(host, int(limit * 1e6) - psutil.Process().memory_info().rss)
        except (psutil.Error, OSError, RuntimeError):
            host = None
    device = None
    if xp is not np:
        try:
            device = xp.cuda.runtime.memGetInfo()[0]
        except RuntimeError:
            pass
    return host, device


def _auto_aux_block_size(h5d, dm, with_j, with_k, xp, gdf):
    # 每个辅助行都要保留压缩积分和展开的 AO 矩阵。对每个密度，J 只需一个投影值，
    # K 却要一个 nao×nao 中间矩阵，所以相同文件在不同密度批量下能读的行数不同。
    naux, npair = h5d.shape
    nset, nao, _ = dm.shape
    item = np.result_type(h5d.dtype, dm.dtype).itemsize
    packed = npair * h5d.dtype.itemsize
    per_row = packed + nao**2 * h5d.dtype.itemsize
    per_row += nset * item * (int(with_j) + int(with_k) * nao**2)
    # 预留一半给重排、并发拷贝和库工作区。输出同时有累加矩阵和当前块的结果。
    output = 2 * (int(with_j) + int(with_k)) * nset * nao**2 * item
    index = npair * np.dtype(np.int64).itemsize
    host, device = _free_bytes(gdf, xp)
    # 主机保留线性索引及行、列索引。GPU 只接收行、列索引与压缩块，
    # 在设备上解包并收缩，因此批长必须同时满足两侧各自的预算。
    if xp is np:
        budgets = [("host", host, 3 * index + output, per_row)]
    else:
        budgets = [("host", host, 3 * index, packed),
                   ("GPU", device, 2 * index + output, per_row)]
    rows = max(1, naux)
    for space, free, fixed, cost in budgets:
        # 容量未知时沿用单行策略。若已知另一侧连一行也放不下，仍要在分配前报错。
        if free is None:
            rows = 1
        elif free // 2 < fixed + cost:
            raise MemoryError(
                f"One CDERI row with {nset} density matrices needs {fixed + cost} "
                f"{space} bytes, budget {max(0, free // 2)}. Reduce the density batch size."
            )
        else:
            rows = min(rows, (free // 2 - fixed) // cost)
    # 只向下对齐，减少相邻批次重复触及同一个 HDF5 块的机会，不能为对齐突破预算。
    if h5d.chunks and h5d.chunks[0] <= rows < naux:
        rows -= rows % h5d.chunks[0]
    return rows


def streaming_jk_from_h5(
    cache_path,
    dm,
    *,
    group="pbc_gamma",
    aux_block_size=1,
    with_j=True,
    with_k=True,
    hermi=1,
    use_gpu=True,
    gdf=None,
    omega=None,
):
    """Contract J/K using HDF5 auxiliary blocks.

    Set aux_block_size=None to budget auxiliary rows for the current DM batch.
    Supply gdf for input validation. A density matrix alone cannot identify the cell.
    """

    _validate_aux_block_size(aux_block_size)
    if not (with_j or with_k):
        return None, None

    xp = _array_module(use_gpu)
    dm_work, single_dm = _normalize_dm(dm, xp)
    nset, nao, nao2 = dm_work.shape
    if nao != nao2:
        raise ValueError("density matrix must be square")

    with h5py.File(Path(cache_path), "r") as handle:
        h5g = handle[group]
        if gdf is not None:
            from .df_cderi_cache import _check_gamma_identity

            _check_gamma_identity(h5g, gdf, omega)
        h5d = h5g["cderi_0"]
        file_nao = int(h5g.attrs["nao"])
        if file_nao != nao:
            raise ValueError(f"cache nao {file_nao} does not match DM nao {nao}")

        # 先核对文件和单行预算，避免在已知内存不足时先分配大型输出矩阵。
        if aux_block_size is None:
            aux_block_size = _auto_aux_block_size(h5d, dm_work, with_j, with_k, xp, gdf)
        vj = xp.zeros((nset, nao, nao), dtype=dm_work.dtype) if with_j else None
        vk = xp.zeros((nset, nao, nao), dtype=dm_work.dtype) if with_k else None

        pair_idx = np.asarray(h5g["cderi_idx_pair"], dtype=np.int64)
        rows_np, cols_np = np.divmod(pair_idx, nao)
        rows = xp.asarray(rows_np)
        cols = xp.asarray(cols_np)

        naux = int(h5d.shape[0])
        for p0 in range(0, naux, aux_block_size):
            p1 = min(p0 + aux_block_size, naux)
            packed = xp.asarray(np.asarray(h5d[p0:p1]))
            cderi = _expand_cderi_block(packed, rows, cols, nao, xp)

            vj_block, vk_block = streaming_jk_from_cderi_block(
                cderi, dm_work, with_j=with_j, with_k=with_k, xp=xp
            )
            if vj_block is not None:
                vj += vj_block
            if vk_block is not None:
                vk += vk_block

            # 块结果已累加。先释放引用，避免下一轮解包时仍占用上一轮的临时矩阵。
            del cderi, packed, vj_block, vk_block

    return _restore_shape(vj, single_dm), _restore_shape(vk, single_dm)


def streaming_jk_from_cderi_block(cderi, dm_work, *, with_j=True, with_k=True, xp=np):
    """Contract one expanded CDERI block against stacked density matrices."""

    vj = vk = None
    if with_j:
        rho = xp.einsum("Lpq,xpq->xL", cderi, dm_work, optimize=True)
        vj = xp.einsum("xL,Lpq->xpq", rho, cderi, optimize=True)
    if with_k:
        tmp = xp.einsum("Lpq,xqr->Lxpr", cderi, dm_work, optimize=True)
        vk = xp.einsum("Lxpr,Lsr->xps", tmp, cderi, optimize=True)
    return vj, vk


def install_streaming_df_jk(
    mf,
    *,
    cache_dir,
    tag="uks_hse06_ccpvdz",
    omegas=(0.0, -0.11),
    aux_block_size=1,
    build_cache=True,
    use_gpu=True,
):
    """Build CDERI caches and patch ``mf.with_df.get_jk`` to stream them."""

    # 在创建文件或替换 get_jk 前拒绝非法批长，保留调用者原来的接口。
    _validate_aux_block_size(aux_block_size)
    with_df = getattr(mf, "with_df", None)
    if with_df is None:
        raise ValueError("mf.with_df is required")
    if not getattr(with_df, "is_gamma_point", False):
        raise NotImplementedError("streaming DF J/K currently supports gamma point only")

    from .df_cderi_cache import (
        DFCderiCacheConfig, _check_gamma_identity, _gamma_identity, pbc_gamma_cderi_cache_path,
        prepare_pbc_gamma_df_cderi_cache, _uninstall_streaming_df_jk,
    )

    config = DFCderiCacheConfig(
        mode="auto",
        cache_dir=Path(cache_dir),
        tag=tag,
        build_backend="outcore",
    )

    cache_paths = {}
    for omega in omegas:
        omega = _omega_key(omega)
        cache_path = pbc_gamma_cderi_cache_path(config, omega=omega)
        cache_paths[omega] = cache_path
        if build_cache:
            context = with_df.range_coulomb(omega) if omega else nullcontext(with_df)
            with context as target:
                target.is_gamma_point = True
                target._omega = omega
                prepare_pbc_gamma_df_cderi_cache(target, config, omega=omega)
        with h5py.File(cache_path, "r") as handle:
            _check_gamma_identity(handle["pbc_gamma"], with_df, omega)

    # 等新文件全部通过校验再替换旧接口，防止重装时把旧流式方法当作原生回退入口。
    _uninstall_streaming_df_jk(with_df)
    original_get_jk = with_df.get_jk
    setattr(with_df, "_xtddft_streaming_original_get_jk", original_get_jk)
    setattr(with_df, "_xtddft_streaming_cache_paths", cache_paths)
    # 保留 None 到实际调用，安装时还不知道密度个数、数据类型和剩余显存。
    setattr(with_df, "_xtddft_streaming_aux_block_size", aux_block_size)
    # 常量只在本次安装内有效，重新安装或卸载时随钩子释放。
    ewald = {}

    def streaming_get_jk(
        self,
        dm,
        hermi=1,
        kpts=None,
        kpts_band=None,
        with_j=True,
        with_k=True,
        omega=None,
        exxdiv=None,
    ):
        actual_omega = _omega_key(omega)
        cache_path = cache_paths.get(actual_omega)
        if cache_path is None or not _is_gamma_kpts(kpts) or not _is_gamma_kpts(kpts_band):
            native = original_get_jk
            if actual_omega and getattr(native, "__self__", None) is self and hasattr(self, "copy"):
                # 原生后端按 omega 浅拷贝 GDF。先从无钩子的副本进入原生路径，
                # 避免短程请求递归进入全程接口，同时保持父对象的流式接口和文件句柄有效。
                plain = self.copy()
                _uninstall_streaming_df_jk(plain)
                native = plain.get_jk
            return native(dm, hermi, kpts, kpts_band, with_j, with_k, omega=omega, exxdiv=exxdiv)

        vj, vk = streaming_jk_from_h5(
            cache_path,
            dm,
            aux_block_size=aux_block_size,
            with_j=with_j,
            with_k=with_k,
            hermi=hermi,
            use_gpu=use_gpu,
            gdf=self,
            omega=actual_omega,
        )
        if _should_apply_ewald_exxdiv(with_k=with_k, exxdiv=exxdiv):
            # 同一路径可能已换文件，必须等本次读取重新验证晶胞后再查常量。
            # 程分离参数影响 Madelung 值，设备上的数组也不能直接跨设备沿用。
            xp = _array_module(use_gpu)
            device = xp.cuda.runtime.getDevice() if use_gpu else None
            gamma = (0., 0., 0.) if kpts is None else tuple(np.asarray(kpts).ravel())
            key = (actual_omega, gamma, device)
            identity = _gamma_identity(self, actual_omega)
            if key not in ewald or ewald[key][0] != identity:
                overlap, madelung = _gamma_ewald_terms(
                    self, actual_omega, kpts=kpts, use_gpu=use_gpu
                )
                ewald[key] = identity, xp.asarray(overlap), xp.asarray(madelung)
            _, overlap, madelung = ewald[key]
            # 只有 S 和 Madelung 常量与密度无关，Madelung × S D S 随每个新 D 重算一次。
            vk = _apply_ewald_exxdiv_for_gamma(vk, dm, overlap, madelung, xp)
        return vj, vk

    with_df.get_jk = MethodType(streaming_get_jk, with_df)
    print("Installed streaming HDF5 DF J/K")
    for omega, path in cache_paths.items():
        print(f"  omega={omega}: {path}")
    print(f"  aux_block_size={aux_block_size}")
    return cache_paths


def _self_test():
    import tempfile

    nao = 4
    pair_idx = np.array([0, 1, 4, 5, 8, 10], dtype=np.int64)
    cderi = np.arange(30, dtype=float).reshape(5, 6) / 10.0
    dm = np.arange(32, dtype=float).reshape(2, nao, nao) / 17.0
    dm = dm + dm.transpose(0, 2, 1)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "cache.h5"
        with h5py.File(path, "w") as handle:
            group = handle.create_group("pbc_gamma")
            group.create_dataset("cderi_0", data=cderi)
            group.create_dataset("cderi_idx_pair", data=pair_idx)
            group.create_dataset("cderi_idx_diag", data=np.array([], dtype=np.int64))
            group.attrs["nao"] = nao
            group.attrs["omega"] = 0.0
        streaming_jk_from_h5(path, dm, aux_block_size=2, use_gpu=False)
    print("streaming_pbc_df_jk self-test ok")


if __name__ == "__main__":
    _self_test()
