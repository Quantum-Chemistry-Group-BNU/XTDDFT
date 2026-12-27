"""原始 TDA 振幅、vind 和静态代码共用的轨道分块约定。"""

from copy import copy

import numpy as np

from ....utils.backend import xp
from ...sf_tda_up import SF_TDA_up
from ...xsf_tda_down import XSF_TDA_down
from ...xtda import XTDA, _st2so_matrix


def layout(td):
    """自旋翻转的横向 XC 另由格点核求导。三种近似共用同一非 XC 算子。"""
    if isinstance(td, XTDA):
        method, sa, remove = "sc", int(td._should_use_delta_a(td.mf, td.ctx)), False
    elif isinstance(td, SF_TDA_up):
        method, sa, remove = "up", 0, False
    elif isinstance(td, XSF_TDA_down):
        # get_Amat 和 gen_tda_operation_sf 在 U 参考上都不加 ΔA，即使显式指定了 SA。
        method, sa, remove = "down", 0 if td.type_u else int(td.SA), bool(td.re)
        if td.type_u and remove:
            raise ValueError("Unrestricted spin flip requires remove=False")
    else:
        raise TypeError("Expected XTDA, SF_TDA_up or XSF_TDA_down")
    return (method, td.nc, td.no, td.nv, sa, remove)


def dimension(spec):
    """Full excitation dimension in the orbital layout used by vind."""
    kind, nc, no, nv, _, remove = spec
    if kind == "sc":
        return (nc + no) * nv + nc * (no + nv)
    if kind == "up":
        return nc * nv
    if kind == "down":
        return (nc + no) * (no + nv) - int(remove)
    raise ValueError(f"Unknown TDA sector {kind!r}")


def transform(td):
    """保存的振幅 → 原 vind 输入。返回正交变换，非 XTDA 为单位阵。"""
    spec = layout(td)
    kind, nc, no, nv, _, _ = spec
    if kind == "sc":
        n = len(td.order)
        u = np.eye(n) if td.type_u else _st2so_matrix(nc, no, nv)
        return u[np.argsort(td.order)]
    return np.eye(dimension(spec))


def on_backend(td):
    # 稠密 XSF 的投影有时保存在 CPU，上游 split/contract 要求与振幅同后端。
    if layout(td)[0] == "down" and td.re and not isinstance(td.vects, xp.ndarray):
        td = copy(td)
        td.vects = xp.asarray(td.vects)
    return td


def _parameters(td):
    if layout(td)[0] != "down":
        return ()
    projector = xp.asarray(td.vects) if td.re else xp.eye(td.no**2)
    return projector, xp.asarray(td.foo, dtype=float), xp.asarray(td.fglobal, dtype=float)
