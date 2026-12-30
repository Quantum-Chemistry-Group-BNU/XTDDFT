"""Matrix-free static adjoints of one or two molecular open-shell TDA roots."""

from functools import lru_cache
from typing import Callable, NamedTuple

import numpy as np

from ....utils.ad_tools import check_isolated, transpose
from ....utils.backend import asnumpy, xp
from ....utils.hxc_part import b88_excitation_fock
from ....utils.nac_tools import (
    _contract_eri_terms,
    _contract_mixed_sf_xc,
    _contract_mixed_xc_kernel,
    _contract_one_electron,
    _contract_xc_derivative,
    _df_response_dm,
    _joint_relaxed_xc,
    _nac_exchange_params,
    _nac_integrals,
    _nac_reference_response,
    _nac_scf,
    _NACXCCache,
    _roks_multipliers,
    _sc_exchange_dm,
    _sc_exchange_terms,
    _sf_exchange_dms,
    _sf_exchange_terms,
    _sym,
    _transition_potential,
    _uks_multipliers,
)
from ...base import _check_solution, _gpu_ri_jk, _positive_integer, mf_info
from ...grad._backend import (
    df_occupied,
    df_reference_exchange,
    df_spin_batch,
    df_transition,
    nuclear_gradient,
)
from ...nac.nac_roks_xsf import _block_slices
from ..autodiff import Tensor, concatenate, variable, vjp
from ..autodiff.emit import HEADER, compile_module, function
from . import vind
from .layout import _parameters, dimension, layout, on_backend
from .properties import _gamma


@lru_cache(16)
def _source(spec):
    kind, nc, no, nv, sa, remove = spec
    if not no:
        raise NotImplementedError("Pair adjoints require open-shell TDA")
    n = nc + no + nv
    dim = dimension(spec)
    shape = (2, n, n)
    sc = kind == "sc"
    left, right = (variable(s, (1, dim)) for s in ("left", "right"))
    f = variable("f", shape)
    hf = variable("hf", (n, n) if sc else shape)
    v = variable("v", (2, 1, n, n) if sc else (1, n, n))
    eye = Tensor("eye", (n, n))
    densities, operators = [], {}

    def response(dms):
        # 在响应算子两端截断计算图。反向时在左密度上调用同一套 J/K 和 fxc。
        densities.append(dms)
        return v

    def blocks(dms):
        def op(name, dm):
            field = variable(name, dm.shape)
            operators[field] = dm
            return field

        return tuple(
            (op("j" + key, dm) if key in ("co", "ov") else None, op("k" + key, dm))
            for key, dm in zip(("cv", "co", "ov", "oo"), dms)
        )

    settings = ()
    if sc:
        ax = vind.xtda(nc, no, nv, sa, (eye, eye), f, (-hf, hf), None, None, right, response=response)
    elif kind == "up":
        c = eye.broadcast_to(shape)
        ax = vind.sf_up(nc, no, nv, c, f, None, right, response=response)
    else:
        settings = (variable("projector", (no**2, no**2 - int(remove))), variable("foo"), variable("fglobal"))
        ax = vind.xsf_down(
            (nc, no, nv, remove),
            {},
            eye,
            None,
            f,
            hf,
            right,
            *settings,
            sa=sa,
            transition=response,
            delta_blocks=blocks,
        )
    t, delta, dl, *bars = vjp(ax, (f, hf, v, *operators), left)
    (dr,) = densities
    outputs = {
        "t": _sym(t),
        "delta": _sym(delta),
        "dl": dl[:, 0] if sc else dl[0],
        "dr": concatenate(dr, 0) if sc else dr[0],
    }
    code = HEADER + f"\n\nLAYOUT = {spec!r}\n"
    if operators:
        # 每处截断产生一对密度 (bar_V, D)。全程 J/K 对非对称跃迁密度也自伴。
        for op in ("j", "k"):
            fields = [(f, b) for f, b in zip(operators, bars) if f.data.startswith(op) and b.op != "zeros"]
            if fields:
                if op == "k" and [f.data for f, _ in fields] != ["kcv", "kco", "kov", "koo"][: len(fields)]:
                    raise ValueError("Unexpected order of exchange blocks")
                outputs[op] = concatenate([d for f, b in fields for d in (b, operators[f])], 0)
    code += function("weights", (left, right, *settings), outputs)
    if operators:
        size = sum(outputs[key].shape[0] for key in ("j", "k") if key in outputs)
        d, y = (variable(s, (size, n, n)) for s in ("d", "y"))
        (dq,) = vjp(eye @ d @ eye.T, (eye,), y)
        code += function("blocks", (d, y), {"q": dq.T})

    # 在当前 MO 基中取 C=I，对 C M Cᵀ 求导。自旋适配项共享轨道旋转。
    t, occ, vt = (variable(s, shape) for s in ("t", "occ", "vt"))
    dl, dr, vl, vr = (variable(s, shape if sc else (n, n)) for s in ("dl", "dr", "vl", "vr"))
    inputs = (t, dl, dr, occ, f, vl, vr, vt)
    terms = [(t, f), (dl, vr), (dr, vl), (occ, vt)]
    if sa:
        delta = variable("delta", hf.shape)
        inputs += (delta, hf)
        terms.append((delta, hf))
        if sc:
            vd = variable("vd", hf.shape)
            inputs += (vd,)
            terms.append(((occ[0] - occ[1]) * 0.5, vd))
    rotation = eye if sa else eye.broadcast_to(shape)

    def rotate(m):
        if not sa and m.ndim == 2:
            hole = int(kind == "up")
            return rotation[hole] @ m @ rotation[1 - hole].T
        return rotation @ m @ rotation.swapaxes(-1, -2)

    q = sum(vjp(rotate(m), (rotation,), field)[0] for m, field in terms)
    code += function("orbital", inputs, {"q": q.swapaxes(-1, -2)})
    return code


def compile_pair(td, filename=None):
    """Compile layout-specific TDA VJPs, with no dense ERI or excitation matrix."""
    return compile_module(_source(layout(td)), filename)


def _block_response(td, program, c, blocks, terms, *, spin_batch=df_spin_batch):
    """Apply each cut integral to both sides before the orbital pullback."""
    mf = td.mf
    potentials = []
    for k, pair in enumerate(blocks):
        ao = c @ pair @ c.T
        densities = ao
        if k:
            if _gpu_ri_jk(mf):
                # A K adjoint can mix blocks. Only the source is confined to CV, CO, OV or OO.
                full = slice(td.nc + td.no), slice(td.nc, None)
                slices = [s for block in _block_slices(td) for s in (full, block)]
                densities = [
                    df_transition(d, c[:, h], m[h, p], c[:, p]) for d, m, (h, p) in zip(ao, pair, slices)
                ]
                ao = spin_batch(ao, [(d.factor_l, d.factor_r) for d in densities])
            field = mf.get_k(mf.mol, ao, hermi=0)
        else:
            field = mf.get_j(mf.mol, _df_response_dm(mf, ao), hermi=0)
        terms.append((densities[::2], densities[1::2], (0, 1, 1) if k else None, 1.0))
        v = c.T @ field @ c
        potentials.append(v.reshape(-1, 2, *v.shape[1:])[:, ::-1].reshape(v.shape))
    return program.blocks(xp.concatenate(blocks), xp.concatenate(potentials))[0]


def _targets(td, i, j, nac_only):
    """先验证物理态号，后续所有收缩只用所选列的局部下标。"""
    single = j is None
    if single and nac_only:
        raise ValueError("NAC requires two distinct excited states")
    i = _positive_integer(i, "i")
    j = i if single else _positive_integer(j, "j")
    if not single and i == j:
        raise ValueError("Select two distinct excited states")
    _check_solution(td, max(i, j))
    energies = asnumpy(td.e)
    indices = [i - 1] if single else [i - 1, j - 1]
    check_isolated(energies, indices)
    gap = float(energies[j - 1] - energies[i - 1])
    if single:
        pairs = ((0, 0),)
    elif nac_only:
        pairs = ((0, 1),)
    else:
        pairs = ((0, 0), (1, 1), (0, 1))
    return indices, pairs, gap


def _weights(td, program, indices, pairs):
    """由静态 VJP 得到 Fock、跃迁势和 ΔA 各分块的权重。"""
    vectors = xp.asarray(td.v[:, indices])
    if program.LAYOUT[0] == "sc":
        parts = td._full_spin_conserving_amplitudes(vectors)
        x = xp.concatenate([a.reshape(len(indices), -1) for a in parts], axis=1)
    else:
        x = vectors.T
    settings = _parameters(td)
    return [program.weights(x[a : a + 1], x[b : b + 1], *settings) for a, b in pairs]


def _df_optimizer(df):
    """同一构型的各次 RI-JK 收缩共用一份壳对筛选表。"""
    from gpu4pyscf.df.grad.tdrhf import Int3c2eOpt, SortedMole

    class BlockedOpt(Int3c2eOpt):
        def int3c2e_evaluator(self, ao_pair_batch_size=None, aux_batch_size=None, *args, **kwargs):
            # Limit the AO-pair workspaces even on an idle GPU. Keep smaller memory-based batches.
            if aux_batch_size is not None:
                aux_batch_size = min(aux_batch_size, 1024)
            return super().int3c2e_evaluator(ao_pair_batch_size, aux_batch_size, *args, **kwargs)

    df.reset()
    return BlockedOpt(SortedMole.from_mol(df.mol, decontract=True), df.auxmol).build()


def _adjoint_potential(mf, t, ft, delta_dm, exchange, hyb, merged):
    # XSF 的 HF 和 KS Fock 作用于同一组占据轨道。
    if merged and delta_dm is not None:
        charge = (t + delta_dm).sum(0)
        weight = hyb * t + delta_dm
        v = ft + mf.get_j(mf.mol, _df_response_dm(mf, charge), hermi=1)
        return v - mf.get_k(mf.mol, _df_response_dm(mf, weight), hermi=1)
    v = _transition_potential(mf, ft, _df_response_dm(mf, t), exchange, with_j=True)
    if delta_dm is not None:
        v = v + _transition_potential(mf, 0.0, _df_response_dm(mf, delta_dm), (0, 1, 1), with_j=True)
    return v


class PairKernels(NamedTuple):
    """Per-request contractions for the same pair adjoint and Z equations."""

    reference_response: Callable = _nac_reference_response
    conserving_xc: Callable = _contract_mixed_xc_kernel
    transverse_xc: Callable = _contract_mixed_sf_xc
    response_dm: Callable = _df_response_dm
    adjoint_potential: Callable = _adjoint_potential
    roks_multipliers: Callable = _roks_multipliers
    relaxed_xc: Callable = _joint_relaxed_xc
    integrals: Callable = _nac_integrals
    df_optimizer: Callable = _df_optimizer
    contract_eri: Callable = _contract_eri_terms
    xc_derivative: Callable = _contract_xc_derivative
    spin_batch: Callable = df_spin_batch


def analytic_pair(td, i, j=None, *, program=None, use_etfs=False, nac_only=False, kernels=PairKernels()):
    """Return a gradient, two gradients with d_ij, or just the off-diagonal d_ij."""
    single = j is None
    indices, pairs, gap = _targets(td, i, j, nac_only)
    mf = td.mf
    scf = _nac_scf(mf, allow_df_uhf=True)
    if not isinstance(mf, (scf.rohf.ROHF, scf.uhf.UHF)) or getattr(mf, "second_grids", None) is not None:
        raise NotImplementedError("Pair adjoints require molecular RO or U orbitals with a single grid")
    if getattr(mf, "disp", None):
        raise NotImplementedError("Pair adjoints do not include dispersion")
    if td.v.dtype != np.float64 or mf.mo_coeff.dtype != np.float64:
        raise ValueError("Require real float64 orbitals and amplitudes")
    if program is None:
        program = compile_pair(td)
    if program.LAYOUT != layout(td):
        raise ValueError("Generated pair layout mismatch")
    kind, nc, no, _, sa, _ = program.LAYOUT
    sc = kind == "sc"
    td = on_backend(td)
    use_delta = sa and (sc or td.fglobal != 0)
    _, occ, coeff = mf_info(mf)
    unrestricted = mf.mo_coeff.ndim == 3
    if coeff.shape[1] != coeff.shape[2] or bool(xp.any(occ[:, 1:] > occ[:, :-1])):
        raise NotImplementedError("Require full-rank MO coefficients in occupied-first order")
    c = coeff if unrestricted else coeff[0]
    ct = transpose(c)
    hole = particle = c
    if unrestricted and not sc:
        hole, particle = (c[1], c[0]) if kind == "up" else (c[0], c[1])
    f = xp.asarray(td._get_fock_mo())
    occ_mo = xp.stack([xp.diag(row) for row in occ])
    reference = c @ occ_mo @ ct
    data = _weights(td, program, indices, pairs)
    t, delta = (xp.stack([d[k] for d in data]) for k in (0, 1))
    transitions = data[-1][2:4]
    t_ao = c @ t @ ct
    dm = [hole @ d @ transpose(particle) for d in transitions]
    response, _, (xctype, hybrid, omega, alpha, hyb) = kernels.reference_response(None, mf, coeff, occ)
    exchange, trans_exchange = _nac_exchange_params(
        omega, alpha, hyb, davidson=td.davidson, dense_omega_tol=0.0 if sc else 1e-10
    )
    cache = _NACXCCache(mf, pairs)
    kref = reference
    if sc:
        fx, ft, vxc = kernels.conserving_xc(
            mf, coeff, occ, *dm, t_ao[-1], xctype, cache, diagonal_dms=tuple(t_ao[:-1])
        )
        if hybrid and not omega:
            dm = [_sc_exchange_dm(td, coeff, d, ao) for d, ao in zip(transitions, dm)]
    else:
        fl, fr, ft = kernels.transverse_xc(
            td, coeff, occ, *dm, xctype, cache, parallel=True, adjoint_dms=t_ao
        )
        fx = (fl[None], fr[None])
        if xctype == "HF":
            vxc = xp.zeros_like(ft[0])
        if hybrid and not omega:
            kref, *dm = _sf_exchange_dms(td, c, reference, *transitions, *dm)
    v = [
        transpose(hole)
        @ _transition_potential(
            mf, field[:, 0] if sc else field[0, 0], d, trans_exchange if hybrid else None, with_j=sc
        )
        @ particle
        for field, d in zip(fx, dm[: len(indices)])
    ]
    merged = _gpu_ri_jk(mf) and not omega
    if use_delta:
        delta_dm = c @ delta @ c.T
        if sc:
            co = c[:, nc : nc + no] * np.sqrt(0.5)
            spin_dm = df_occupied(mf, co @ co.T, co)
            hf = c.T @ mf.get_k(mf.mol, spin_dm, hermi=1) @ c
            vd = c.T @ mf.get_k(mf.mol, kernels.response_dm(mf, delta_dm), hermi=1) @ c
        else:
            hf = xp.asarray(td._get_hf_fock_mo())
    q = []
    delta_terms = [[] for _ in pairs]
    for k, (a, b) in enumerate(pairs):
        exc_fock, shift_v, shift_t = b88_excitation_fock(td, f, t_ao[k])
        if shift_t is not None:
            ft[k] += shift_t
        vt = kernels.adjoint_potential(
            mf, t_ao[k], ft[k, :, 0], delta_dm[k] if use_delta and not sc else None,
            exchange if hybrid else None, hyb, merged,
        )
        extra = (delta[k], hf if use_delta else f) if sa else ()
        if sc and sa:
            extra += (vd[k],)
        (qa,) = program.orbital(t[k], *data[k][2:4], occ_mo, exc_fock, v[a], v[b], ct @ vt @ c, *extra)
        if use_delta and not sc:
            qa += _block_response(td, program, c, data[k][4:], delta_terms[k],
                                  spin_batch=kernels.spin_batch)
        q.append(qa if unrestricted or sa else qa.sum(0))
    del data, transitions, t, delta, v
    # 非对角拉格朗日量先乘能隙，最后收缩后再除回。
    if not single:
        gamma_t = transpose(_gamma(td, i, j, c.shape[-1])) * gap
        if not unrestricted:
            gamma_t = gamma_t.sum(0)
        q[-1] += gamma_t
    if unrestricted:
        indices = [xp.ix_(xp.arange(n, c.shape[-1]), xp.arange(n)) for n in (nc + no, nc)]
        z, w = _uks_multipliers(xp.stack(q), c, occ, f, response, indices, mf=mf)
    else:
        z, w = kernels.roks_multipliers(xp.stack(q), c, occ, f, response, nc, no, mf=mf)
    del response, q
    if xctype != "HF":
        fz, potential = kernels.relaxed_xc(td, coeff, occ, z, cache, not sc)
        ft[:, :, 1:] += fz[:, :, 1:]
        if not sc:
            vxc = potential
        del fz
    if not nac_only:
        ground_weight = occ_mo @ f
        w[:2] += _sym(ground_weight if unrestricted else ground_weight.sum(0))
        gn = nuclear_gradient(mf)
    grad, hcore, rows = kernels.integrals(mf)
    df_opt = kernels.df_optimizer(mf.with_df) if merged else None
    merge_k = not sc and not unrestricted and merged and (hybrid or use_delta)
    result = []
    for k, (a, b) in enumerate(pairs):
        diagonal = a == b
        metric = c @ (-2 * w[k] if diagonal else gamma_t - 2 * w[k]) @ ct
        relaxed = t_ao[k] + z[k]
        # 基态双电子项含 1/2 因子，h 和 Vxc 不含。
        eri_dm = relaxed + 0.5 * reference if diagonal else relaxed
        lhs, rhs = reference.sum(0)[None], eri_dm.sum(0)[None]
        if sc:
            lhs = xp.concatenate((lhs, dm[a].sum(0)[None]))
            rhs = xp.concatenate((rhs, dm[b].sum(0)[None]))
        elif use_delta:
            # Both J terms have the reference charge on their left.
            rhs += delta_dm[k].sum(0)
        terms = [(lhs, rhs, None, 1.0)]
        if merge_k:
            # Both Focks use the same full-range exchange on the RO occupied space.
            occupied = c[:, : nc + no], c[:, :nc]
            weight = hyb * eri_dm + (delta_dm[k] if use_delta else 0)
            for ref, d, co in df_reference_exchange(mf, reference, weight, occupied):
                if co.size:
                    terms.append(([df_occupied(mf, ref, co)], [d], (0, 1, 1), -1.0))
            if hybrid:
                terms.append(([dm[a]], [dm[b]], trans_exchange, -1.0))
        elif hybrid:
            if sc:
                terms.extend(
                    _sc_exchange_terms(
                        td, coeff, reference, eri_dm, exchange, trans_exchange, dm[a], dm[b], 1.0
                    )
                )
            else:
                terms.extend(_sf_exchange_terms(kref, eri_dm, dm[a], dm[b], 1.0, exchange, trans_exchange))
        density = relaxed + reference if diagonal else relaxed
        charge = density.sum(0)
        if use_delta:
            if sc:
                terms.append(
                    (
                        [spin_dm] if hasattr(spin_dm, "factor_l") else spin_dm[None],
                        delta_dm[k : k + 1],
                        (0, 1, 1),
                        1.0,
                    )
                )
            else:
                hfd = delta_dm[k]
                charge += hfd.sum(0)
                if not merge_k:
                    terms.append((kref, hfd, (0, 1, 1), -1.0))
                terms.extend(delta_terms[k])
        de = kernels.contract_eri(grad, rows, terms, df_opt=df_opt)
        de += _contract_one_electron(
            hcore,
            rows,
            metric.sum(0) if unrestricted else metric,
            reference,
            density,
            vxc,
            ft[k, :, 1:],
            use_etfs=use_etfs,
            hcore_charge=charge,
            xc_derivative=kernels.xc_derivative,
        )
        if shift_v is not None:
            de += kernels.xc_derivative(shift_v, t_ao[k], rows)
        for u, r in ((a, b),) if diagonal else ((a, b), (b, a)):
            d = _sym(dm[r])
            de += (2 if diagonal else 1) * kernels.xc_derivative(fx[u][:, 1:], d if sc else d[None], rows)
        result.append(xp.asarray(de) + gn if diagonal else xp.asarray(de) / gap)
    return result[0] if single or nac_only else tuple(result)
