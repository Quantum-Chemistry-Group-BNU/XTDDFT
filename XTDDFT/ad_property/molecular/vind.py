"""在符号张量上执行三类 TDA 的 vind，供通用响应、伴随、GPU 和 HF 路径复用。"""

import math
from types import SimpleNamespace

import numpy as np

from ...base import _make_spinflip_vind
from ...xsf_tda_down import XSF_TDA_down
from ...xtda import XTDA
from ..autodiff import Accumulator, Tensor, concatenate, einsum, zeros
from ..autodiff.emit import bind_globals


def coulomb(g, dm):
    return einsum("pqrs,...rs->...pq", g, dm)


def exchange(g, dm):
    # chemist's ERI。跃迁密度的第一个下标为空穴，不能对称化。
    return einsum("prqs,...rs->...pq", g, dm)


class _Blocks:
    """原 XTDA 用连续占据/虚轨道指标选列、取方块，编译成基本切片。"""

    def __init__(self, x):
        self.x = x

    def __getitem__(self, key):
        def contiguous(i):
            if isinstance(i, slice):
                return i
            v = np.asarray(i).ravel()
            if not len(v):
                return slice(0, 0)
            if not np.all(np.diff(v) == 1):
                raise NotImplementedError("Non-contiguous MO block")
            return slice(int(v[0]), int(v[-1]) + 1)

        return self.x[tuple(map(contiguous, key))]


class _Result(Accumulator):
    def reshape(self, *shape):
        return self.value.reshape(*shape)


def xtda(nc, no, nv, delta, c, f, hf, g, k, x, *, response=None):
    """XTDA 的两个自旋通道共用库仑势，各自使用对应的交换势。"""
    na, n = nc + no, nc + no + nv
    ctx = SimpleNamespace(
        nc=nc,
        no=no,
        nv=nv,
        nocc_a=na,
        nocc_b=nc,
        nvir_a=nv,
        nvir_b=no + nv,
        occidx_a=np.arange(na),
        occidx_b=np.arange(nc),
        viridx_a=np.arange(na, n),
        viridx_b=np.arange(nc, n),
        mo_coeff=tuple(_Blocks(ci) for ci in c),
        mo_occ=None,
    )
    mf = SimpleNamespace(spin=no)
    td = SimpleNamespace(
        mf=mf,
        ctx=ctx,
        jk_block_split=False,
        _get_fock_mo=lambda: tuple(_Blocks(fi) for fi in f),
        _should_use_delta_a=lambda *args, **kw: delta,
        _hdiag_from_fock=lambda *args, **kw: None,
        _tag_transition_dm=lambda dms, *args: dms,
        _apply_response_in_batches=lambda fn, dm: fn(dm),
        _batched_vind=lambda fn: fn,
    )
    td._split_vectors = lambda z, ctx: XTDA._split_vectors(td, z, ctx)

    def ao_response(dms):
        coul = coulomb(g, dms[0] + dms[1])
        return tuple(coul - exchange(k, dm) for dm in dms)

    def contraction(eq, *args):
        out = einsum(eq, *args)
        return _Result(out) if eq == "xpo,pv->xov" else out

    array = SimpleNamespace(asarray=lambda a: a, hstack=lambda xs: concatenate(xs, 1), sqrt=math.sqrt)
    build = bind_globals(
        XTDA._reference_response,
        xp=array,
        contract=contraction,
        _asarray=array.asarray,
        _get_hf_mo_fock=lambda *args: hf,
        _system=lambda mf: mf,
        gen_response_tda=lambda *args, **kw: ao_response if response is None else response,
    )
    return build(td)[0](x)


def sf_up(nc, no, nv, c, f, k, x, *, response=None):
    """SF-up 从 β 闭壳层轨道激发至 α 虚轨道。"""
    start = nc + no
    problem = SimpleNamespace(
        ndim=(nc, nv),
        orbo=c[1, :, :nc],
        orbv=c[0, :, start:],
        occ_block=f[1, :nc, :nc],
        vir_block=f[0, start:, start:],
    )
    build = bind_globals(
        _make_spinflip_vind,
        xp=SimpleNamespace(asarray=lambda a: a),
        _gpu_ri_jk=lambda mf: False,
        contract=einsum,
        _ao_response_batches=lambda fn, dm: fn(dm),
    )
    if response is None:
        response = lambda dm: -exchange(k, dm)
    return build(problem, response, None)(x)


def xsf_down(
    layout,
    labels,
    c,
    eri,
    fock,
    hf,
    x,
    projector,
    foo,
    fglobal,
    *,
    sa=3,
    exchange_eri=None,
    beta=None,
    transition=None,
    delta_blocks=None,
):
    """直接执行原 vind 的常规四中心路径。跳过预条件、DF 排程和数值求根。"""
    nc, no, nv, remove = layout
    array = SimpleNamespace(
        asarray=lambda a: a,
        zeros_like=lambda a: Accumulator(zeros(a.shape)),
        sqrt=math.sqrt,
        eye=lambda n: Tensor("eye", (n, n)),
        hstack=lambda blocks: concatenate(blocks, 1),
    )
    ops = {"xp": array, "contract": einsum}
    split = bind_globals(XSF_TDA_down._split_block_vectors, **ops)
    join = bind_globals(XSF_TDA_down._join_block_vectors, **ops)

    def response(mf, *, hermi, ctx, with_xc):
        if with_xc or hermi != 0:
            raise NotImplementedError("Expected COL and nonsymmetric transition densities")
        if transition is not None:
            return transition
        return lambda dm: -exchange(eri if exchange_eri is None else exchange_eri, dm)

    names = ("cv", "co", "ov", "oo")

    def blocks(dms):
        if delta_blocks is not None:
            return delta_blocks(dms)
        result = []
        for name, dm in zip(names, dms):
            j = coulomb(eri, dm) if name in ("co", "ov") else None
            k = exchange(eri, dm)
            labels[dm], labels[k] = "density_" + name, "k_" + name
            if j is not None:
                labels[j] = "j_" + name
            result.append((j, k))
        return tuple(result)

    def split_x(*args):
        parts = split(td, *args)
        labels.update({t: "x_" + name for t, name in zip(parts, names)})
        return parts

    def join_ax(*parts, **kwargs):
        labels.update({t: "ax_" + name for t, name in zip(parts, names)})
        return join(td, *parts, **kwargs)

    td = SimpleNamespace(
        nc=nc,
        no=no,
        nv=nv,
        re=remove,
        method=2,
        SA=sa,
        mf=None,
        ctx=None,
        mo_coeff=(c, c if beta is None else beta),
        occidx_a=slice(nc + no),
        viridx_b=slice(nc, None),
        delta_a_jk_batch_size=1,
        _get_fock_mo=lambda: fock,
        _get_hf_fock_mo=lambda: hf,
        get_vect=lambda: projector,
        _load_hdiag_file=lambda *args: (),
        _batched_vind=lambda f: f,
        _apply_delta_a_jk_response_blocks=blocks,
    )
    td._split_block_vectors = split_x
    td._join_block_vectors = join_ax
    build = bind_globals(
        XSF_TDA_down._reference_response,
        **ops,
        _asarray=array.asarray,
        _gpu_ri_jk=lambda mf: False,
        gen_response_sf=response,
        b88_excitation_fock=lambda td, f: (f, None, None),
        _ao_response_batches=lambda fn, dm: fn(dm),
    )
    vind, _ = build(td, foo=foo, fglobal=fglobal, use_delta_a=sa > 0, project_oo=remove)
    return vind(x)
