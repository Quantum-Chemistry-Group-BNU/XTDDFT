"""One-center X2C-SOMF as a block-linear integral map between static JVPs."""

from copy import copy
from types import MethodType, SimpleNamespace

import cupy as cp

from ....utils.ad_tools import blocks, check_residual, sym, transpose
from ...soc import x2c_somf as so
from ...soc.si_driver import States_list
from ...soc.si_driver import w as spin_factor
from ...soc.soc_si import SOCSI, BDF_c, SI_driver
from ..autodiff import jvp, variable
from ..autodiff.emit import HEADER, bind_globals, compile_module, function
from ..molecular.soc_integrals import _cross, _decouple, _root


def program(n):
    x, r, dm = (variable(k, (n, n)) for k in ("x", "r", "dm"))
    w, ll, ls, ss = (variable(k, (3, n, n)) for k in ("w", "ll", "ls", "ss"))
    p = so.get_p(dm, x, r)
    v = so.get_hso1e(w, x, r) + so._finalize_fso2e(ll, ls, ss, x, r, SimpleNamespace(asarray=lambda a: a))
    code = HEADER
    for key, args, val in (
        ("density", (dm, x, r), p),
        ("field", (w, x, r, ll, ls, ss), (v,)),
    ):
        ds = {a: variable("d" + a.data, a.shape) for a in args}

        def emit(name, inputs, outputs):
            return function(name, inputs, {f"y{i}": q for i, q in enumerate(outputs)})

        code += emit(key, args, val)
        code += emit("d" + key, args + tuple(ds.values()), jvp(val, ds))
    return compile_module(code)


def decouple(mol, mask):
    """Integral centers move analytically, dense metric algebra runs on the device."""

    def eig(h, m):
        inv = cp.linalg.inv(cp.linalg.cholesky(m))
        e, y = cp.linalg.eigh(inv @ h @ inv.T)
        return e, inv.T @ y

    def block(rows):
        return cp.concatenate([cp.concatenate(row, axis=-1) for row in rows], axis=-2)

    dec = bind_globals(
        _decouple,
        np=SimpleNamespace(linalg=cp.linalg, block=block),
        eigh=eig,
        _root=bind_globals(_root, np=cp, eigh=cp.linalg.eigh),
    )
    fake = SimpleNamespace(intor_symmetric=lambda name: cp.asarray(mol.intor_symmetric(name)))
    n = mol.nao
    delta = mask[:, None, :] - mask[:, :, None]

    def deriv(name):
        return (delta[:, None] * cp.asarray(mol.intor(name))).reshape(-1, n, n)

    dv = cp.empty((mol.natm, 3, n, n))
    dp = cp.empty((mol.natm, 3, 4, n, n))
    for a, z in enumerate(mol.atom_charges()):
        with mol.with_rinv_at_nucleus(a):
            dv[a] = -z * cp.asarray(mol.intor("int1e_iprinv"))
            dp[a] = -z * cp.asarray(mol.intor("int1e_ipsprinvsp")).reshape(3, 4, n, n)
    dv -= mask[:, None, :, None] * dv.sum(0)
    dp -= mask[:, None, None, :, None] * dp.sum(0)
    dp = dp.reshape(-1, 4, n, n)
    args = (
        deriv("int1e_ipkin"),
        sym(dv).reshape(-1, n, n),
        deriv("int1e_ipovlp"),
        sym(dp[:, 3]),
    )
    x, r, dx, dr = dec(fake, BDF_c, *args)
    return x, r, dx, dr, dp[:, :3] - transpose(dp[:, :3])


def one_center(mol, p):
    """The AO kernel within a single atom is invariant under nuclear translation."""
    a = len(p)
    g = cp.zeros((a, 3, 3, mol.nao, mol.nao))
    for i, j, l, h in mol.aoslice_by_atom():
        q = slice(l, h)
        k = cp.asarray(_cross(mol.intor("int2e_ip1ip2_sph", shls_slice=(i, j) * 4)))
        ll, ls, ss = p[:, :, q, q].swapaxes(0, 1)

        def field(indices, m, k=k):
            return cp.einsum("c" + indices + ",alk->acmn", k, m)

        g[:, 0, :, q, q] = -2 * field("lmkn", ss)
        g[:, 1, :, q, q] = -field("mlkn", ls) - field("lmkn", ls)
        g[:, 2, :, q, q] = 2 * (field("mlnk", ll) - field("mnkl", ll) - field("mnlk", ll))
    return g


def operator(ref):
    mol = ref.mf.mol
    w = cp.asarray(so.get_wso(mol))
    x, r, dx, dr, dw = decouple(mol, ref.mask)
    prog = program(mol.nao)
    dm = 0.5 * ref.d.sum(0)
    ddm = 0.5 * ref.d1.sum(1)
    p = cp.empty((ref.p + 1, 3, mol.nao, mol.nao))
    p[0] = cp.stack(prog.density(dm, x, r))
    for i in range(ref.p):
        p[i + 1] = cp.stack(prog.ddensity(dm, x, r, ddm[i], dx[i], dr[i]))
    g = one_center(mol, p)
    coeff = 0.25 / BDF_c**2
    v = coeff * prog.field(w, x, r, *g[0])[0]
    dv = cp.empty_like(dw)
    for i in range(ref.p):
        dv[i] = coeff * prog.dfield(w, x, r, *g[0], dw[i], dx[i], dr[i], *g[i + 1])[0]
    check_residual(sym(dv), 1.0e-10, "SOC operator derivative antisymmetry")
    return v, dv


SECTORS = ("xsf", "xtda", "sf")


def derivative_blocks(soc, sections, ref, dv):
    """Use the ordinary SI trilinear forms, batching derivatives on each leg."""
    p, n = ref.p, ref.mf.mol.nao
    drv = soc.mysi
    tangent = copy(soc)
    for key, item in sections.items():
        part = copy(item.td)
        part.v = item.dv.transpose(1, 0, 2).reshape(len(item.v), -1)
        part.e = item.dw.T.ravel()
        setattr(tangent, key, part)
    raw = tangent._collect_states(*(p * 2 if key in sections else 0 for key in SECTORS))
    ds = {k: cp.stack([x for _, x in a]).reshape(p, 2, -1) for k, a in raw.items() if a}
    labels = [k for k in States_list if drv.states[k]]
    amps = {k: cp.stack([x for _, x in drv.states[k]]) for k in labels}
    level = cp.zeros((p, drv.dim_hso, drv.dim_hso), dtype=cp.complex128)

    # 算符导数保留核坐标轴和三个球张量分量，振幅导数分别作用在左右两侧。
    def batched(eq, *args):
        lhs, rhs = eq.split("->")
        if "..." not in rhs or "p" in lhs or "q" in lhs:
            raise RuntimeError(f"Cannot batch the SOC contraction {eq}")
        eq = lhs.replace("m", "pm") + "->" + rhs
        return cp.einsum(eq.replace("...", "pq"), *args)

    multi = copy(drv)
    for name in dir(SI_driver):
        if name.startswith("interact_"):
            fun = bind_globals(getattr(SI_driver, name), einsum=batched)
            setattr(multi, name, MethodType(fun, multi))

    c = ref.c
    for block in blocks(p, 15):
        b = block.stop - block.start
        dc = ref.c1[block, None]
        v = soc.Vso
        d = transpose(dc) @ v @ c + c.T @ dv[block] @ c + c.T @ v @ dc
        spherical = drv.cal_hm(d.swapaxes(0, 1).reshape(3, -1, n)).reshape(b, n, n, 3)
        multi.hm = spherical.transpose(1, 2, 0, 3)
        for k, left in enumerate(labels):
            for right in labels[k:]:
                sl, sr = drv.str2S[left], drv.str2S[right]
                if abs(sl - sr) > 1 or sl + sr < 1 or left == right == "|GS>":
                    continue
                x, y = amps[left], amps[right].T
                nl, nr = len(x), y.shape[1]

                def local(driver, l, r, sl=sl, sr=sr, left=left, right=right):
                    h, code = driver.make_hso_local(sl, sr, (left, (None, l)), (right, (None, r)))
                    if code != 1:
                        raise RuntimeError(f"Unsupported SOC interaction between {left} and {right}")
                    return h

                if right == "|GS>":
                    # 单重态与参考态耦合时，原式中参考态一侧没有激发振幅。
                    single = copy(drv)
                    a = []
                    for hm in spherical:
                        single.hm = hm
                        a.append(local(single, x, y))
                    h = cp.stack(a).reshape(b, nl, nr, 3)
                else:
                    ramp = cp.broadcast_to(y[:, None], (len(y), b, nr))
                    value = local(multi, x, ramp)
                    value += local(drv, x, ds[right][block].transpose(2, 0, 1))
                    h = value.reshape(nl, b, nr, 3).swapaxes(0, 1)
                if left != "|GS>":
                    dl = ds[left][block].reshape(b * nl, -1)
                    h += local(drv, dl, y).reshape(b, nl, nr, 3)
                for il in range(int(2 * sl + 1)):
                    row = drv.str2dim[left] + il * nl
                    for ir in range(int(2 * sr + 1)):
                        col = drv.str2dim[right] + ir * nr
                        dm = (ir - sr) - (il - sl)
                        if col < row or abs(dm) > 1:
                            continue
                        value = spin_factor(sl, il - sl, sr, ir - sr)
                        level[block, row : row + nl, col : col + nr] = value * h[..., int(dm) + 1]
    upper = cp.triu(level, 1)
    return (upper + transpose(upper).conj()).reshape(-1, 3, drv.dim_hso, drv.dim_hso)


def interaction(ref, sections):
    """Differentiate the one-center X2C-SOMF matrix in the spin-free SI basis."""
    v, dv = operator(ref)
    counts = tuple(2 if label in sections else 0 for label in SECTORS)
    soc = SOCSI(ref.mf, nstates=counts, cal_osc=False, iop="x2c", use_1c=True, backend="gpu")
    for key in SECTORS:
        td = None
        if key in sections:
            d = sections[key]
            td = copy(d.td)
            td.v, td.e, td.nstates = d.v, d.omega, 2
        setattr(soc, key, td)
    soc.Vso = v
    soc.Vso_mo = ref.c.T @ v @ ref.c
    soc.states = soc._collect_states(*counts)
    soc.mysi = SI_driver(ref.mf, soc.S, soc.Vso_mo, states=soc.states, backend="gpu")
    soc.mysi.make_heff()
    g = derivative_blocks(soc, sections, ref, dv)
    hso = soc.mysi.hso
    if g.dtype != cp.complex128 or not cp.isfinite(g).all():
        raise RuntimeError("Expected a finite complex128 SOC gradient")
    if g.shape != (ref.p // 3, 3, len(hso), len(hso)):
        raise RuntimeError(f"Unexpected SOC gradient shape {g.shape}")
    check_residual(hso - hso.T.conj(), 1e-11, "SOC Hermiticity")
    check_residual(g - transpose(g).conj(), 1e-11, "SOC derivative Hermiticity")
    return hso, g
