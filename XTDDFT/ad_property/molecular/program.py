"""从现有三类 vind 生成固定振幅的 AX、AX' 和混合二阶方向导数。"""

from functools import lru_cache
from types import SimpleNamespace

from ..autodiff import Accumulator, einsum, jvp, variable, zeros
from ..autodiff.emit import HEADER, bind_globals, compile_module, function
from . import vind
from .layout import dimension, layout


@lru_cache(maxsize=32)
def source(spec, nroots):
    """运行时输入 K 为混合/长程交换的 ERI，G 与 HF Fock 始终为全程。"""
    kind, nc, no, nv, sa, remove = spec
    n = nc + no + nv
    dim = dimension(spec)
    if not 1 <= nroots <= dim or not 0 <= sa <= 3:
        raise ValueError("Invalid response layout or root count")
    c, f, hf = (variable(i, (2, n, n)) for i in ("c", "f", "hf"))
    g, k = (variable(i, (n,) * 4) for i in ("eri", "exchange"))
    args = (c, f, hf, g, k)
    p = variable("projector", (no * no, no * no - int(remove)))
    params = (p, variable("foo"), variable("fglobal")) if kind == "down" else ()
    code = HEADER + f"\n\nLAYOUT = {spec!r}\nNROOTS = {nroots}\n"

    def trace(x):
        if kind == "sc":
            return vind.xtda(nc, no, nv, sa, *args, x)
        if kind == "up":
            return vind.sf_up(nc, no, nv, c, f, k, x)
        return vind.xsf_down(
            (nc, no, nv, remove), {}, c[0], g, f, hf, x, *params, sa=sa, exchange_eri=k, beta=c[1]
        )

    # A 的零阶仅用于小体系的投影响应和对照。导数只作用于所选态。
    eye = variable("vectors", (dim, dim))
    code += function("apply", (*args, *params, eye), {"ax": trace(eye)})
    x = variable("vectors", (nroots, dim))
    base = (*args, *params, x)
    da, db, dab = (tuple(variable(prefix + t.data, t.shape) for t in args) for prefix in ("a_", "b_", "ab_"))
    first = jvp((trace(x),), dict(zip(args, da)))[0]
    mixed = jvp((first,), dict(zip(args + da, db + dab)))[0]
    code += function("first", base + da, {"dax": first})
    code += function("second", base + da + db + dab, {"d2ax": mixed})
    return code


def compile_program(td, nroots, filename=None):
    """显式编译。可直接导入已保存的文件，后续几何不必重新构图。"""
    return compile_module(source(layout(td), nroots), filename)


def compile_soc(soc, filename=None):
    """从原始 sf-X2C / SOMF 张量收缩生成 AO 算子及其一阶 JVP。"""
    from ...soc.x2c_somf import _x2c_basis_and_contraction

    m = _x2c_basis_and_contraction(getattr(soc.mf, "with_x2c", None), soc.mol)[0]
    return compile_module(_soc_source(m.nao, soc.include_mf2e), filename)


@lru_cache(maxsize=8)
def _soc_source(n, include_mf2e):
    from operator import matmul

    from ...soc import x2c_somf as so

    x, rp, dm = (variable(i, (n, n)) for i in ("x", "rp", "dm"))
    w = variable("wso", (3, n, n))
    v = so.get_hso1e(w, x, rp)
    args = (w, x, rp)
    if include_mf2e:
        k = variable("kint", (3, n, n, n, n))
        ops = SimpleNamespace(zeros=lambda shape: Accumulator(zeros(shape)), dot=matmul, einsum=einsum)
        f = bind_globals(so.get_fso2e, np=ops)
        v += f(k, x, rp, *so.get_p(dm, x, rp)).value
        args += (dm, k)
    dargs = tuple(variable("d" + t.data, t.shape) for t in args)
    (dv,) = jvp((v,), dict(zip(args, dargs)))
    return HEADER + function("value", args, {"v": v}) + function("first", args + dargs, {"dv": dv})
