"""生成 HF 极限下 XSF 的参考态、拉格朗日量和 Hessian 向量积程序。"""

from operator import index

from ..autodiff import einsum, jvp, variable, vjp
from ..autodiff.emit import HEADER, function
from ..molecular import vind


def source(nc, no, nv, remove=True):
    """按轨道分块编译一次。左右态、积分、投影和缩放因子都是运行时输入。"""
    nc, no, nv = map(index, (nc, no, nv))
    if not isinstance(remove, bool):
        raise TypeError("remove must be boolean")
    if no < 2 or nc < 0 or nv < 0:
        raise ValueError("SA=3 requires at least two open orbitals")
    layout = (nc, no, nv, remove)
    n = nc + no + nv
    dim = (nc + no) * (no + nv) - int(remove)
    c, s, h = (variable(name, (n, n)) for name in ("c", "s", "h"))
    eri = variable("eri", (n,) * 4)
    occ = variable("occ", (2, n))
    f, hf, zf = (variable(name, (2, n, n)) for name in ("f", "hf", "zf"))
    zs = variable("zs", (n, n))
    left, right = (variable(name, (1, dim)) for name in ("left", "right"))
    p = variable("projector", (no * no, no * no - int(remove)))
    foo, fg = variable("foo"), variable("fglobal")
    settings = (p, foo, fg)
    code = HEADER + f"\n\nLAYOUT = {layout!r}\n"

    # 固定 MO Fock 时，bar_eri 和 bar_c 只含显式的跃迁密度贡献。
    labels = {}
    ax = vind.xsf_down(layout, labels, c, eri, f, hf, right, *settings)
    m = einsum("xi,xi->", left, ax)
    inputs = (f, hf, eri, c)
    bars = vjp(m, inputs)
    outputs = dict(ax=ax, m=m, **{"bar_" + x.data: v for x, v in zip(inputs, bars)})
    labels.update({v: k for k, v in outputs.items()})
    code += function("pair", (*inputs, left, right, *settings), outputs, labels)

    # 同一组轨道上的全程 HF Fock。仅在 HF 极限才把参考 Fock 与它绑定。
    dm = (c * occ[:, None, :]) @ c.T
    fao = h + vind.coulomb(eri, dm.sum(0)) - vind.exchange(eri, dm)
    fmo = c.T @ fao @ c
    smo = c.T @ s @ c
    ref = 0.5 * einsum("spq,spq->", dm, h + fao)
    labels = {dm: "dm", fao: "fock_ao", fmo: "fock_mo", smo: "overlap_mo", ref: "reference"}
    code += function("reference", (c, s, h, eri, occ), {"smo": smo, "fmo": fmo, "dm": dm, "ref": ref}, labels)
    ax = vind.xsf_down(layout, labels, c, eri, fmo, fmo, right, *settings)
    m = einsum("xi,xi->", left, ax)
    energy = ref + m
    # zs,zf 是压缩约束乘子的矩阵表示。常数 -Tr(zs) 对下列偏导均为零。
    constraint = einsum("pq,pq->", zs, smo) + einsum("spq,spq->", zf, fmo)
    labels.update({ax: "ax", m: "matrix_element", energy: "energy"})
    variables = (c, s, h, eri)
    args = (*variables, occ, left, right, *settings)
    # 先算能量 VJP 求 Z，随后只需补上约束的 VJP，不重复计算 ΔA。
    for name, scalar, params, outputs in (
        ("energy_vjp", energy, args, {"energy": energy, "ax": ax}),
        ("constraint_vjp", constraint, (*variables, occ, zs, zf), {}),
    ):
        outputs.update({"bar_" + v.data: b for v, b in zip(variables, vjp(scalar, variables))})
        labels.update({v: k for k, v in outputs.items()})
        code += function(name, params, outputs, labels)

    # A'X 保持振幅不动。L 的方向导数还要微分左右两侧振幅，每侧一次。
    seeds = {v: variable("d" + v.data, v.shape) for v in variables}
    (dax,) = jvp((ax,), seeds)
    dc, ds, dh, dg = seeds.values()
    code += function("ax_jvp", (c, h, eri, occ, right, *settings, dc, dh, dg), {"dax": dax}, labels)
    dx = variable("dx", right.shape)
    bars = vjp(energy + constraint, variables)
    dbars = jvp(bars, {**seeds, left: dx, right: dx})
    outputs = {"dbar_" + v.data: b for v, b in zip(variables, dbars)}
    labels.update({v: k for k, v in outputs.items()})
    code += function("hvp", (*args, zs, zf, dc, ds, dh, dg, dx), outputs, labels)
    return code
