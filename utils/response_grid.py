"""Longitudinal and spin-flip grid projections using the reference LibXC kernels."""

import numpy as np
from pyscf.dft import numint2c, roks

from ..XTDDFT.base import _ao_response_batches, _iter_block_data, _response_max_memory
from ..XTDDFT.grad._backend import gpu_sf_block_loop
from .backend import backend
from .hxc_part import (
    _cache_xc_kernel_sf_gpu_mol,
    _cache_xc_kernel_sf_mc_gpu_mol,
    alda0_kernel_values,
    cache_xc_kernel_sf,
    cache_xc_kernel_sf_mc,
    gen_response_sf,
    gen_response_sf_mc,
)
from . import cpu_response, native, ri_response as ri


def panels(mf, coeff, d):
    xp = backend.xp
    ni, grids = mf._numint, mf.grids
    opt = ni.gdftopt
    values = xp.empty((coeff.shape[1], d, len(grids.weights)))
    ordered = opt.sort_orbitals(coeff, axis=[0])
    start = 0
    for ao, mask, weights, _ in gpu_sf_block_loop(ni, opt._sorted_mol, grids, mf.mol.nao, int(d == 4)):
        stop = start + len(weights)
        c = ordered[mask]
        for s in range(d):
            values[:, s, start:stop] = c.T @ (ao[s] if d == 4 else ao)
        start = stop
    if start != values.shape[-1]:
        raise ValueError("Unexpected grid width")
    return values


def density(x, left, right):
    """Evaluate occupied times contracted virtual orbitals and the product rule."""
    xp = backend.xp
    i, d, n = left.shape
    rho = (x.reshape(-1, len(right)) @ right).reshape(len(x), i, d, n)
    field = xp.einsum("bigx,ix->bgx", rho, left[:, 0])
    if d == 4:
        field[:, 1:] += xp.einsum("bix,igx->bgx", rho[:, :, 0], left[:, 1:])
    return field, rho


def potential(field, rho, left, right):
    xp = backend.xp
    i, d, n = left.shape
    xp.multiply(left[:, :1], field[:, None], out=rho)
    if d == 4:
        rho[:, :, 0] += xp.einsum("igx,bgx->bix", left[:, 1:], field[:, 1:])
    return (rho.reshape(-1, d*n) @ right.T).reshape(len(field), i, len(right))


def _longitudinal(td, coeff, budget):
    xp, mf, info = backend.xp, td.mf, td.cache_info
    ni, grids = mf._numint, mf.grids
    n, m, c, o = len(grids.weights), coeff.shape[1], td.nc, td.no
    size = 8*n*(4*m+64)
    build = 8*n*(m+2*64+16)
    per_row = 8*n*(4*(2*c+o)+c+o+24)
    batch = (budget-size)//per_row
    if batch < 1 or size+build > budget:
        return None
    ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    rho0, vxc, fxc = ni.cache_xc_kernel(mf.mol, grids, mf.xc, td.ctx.mo_coeff, td.ctx.mo_occ, 1)
    kernel = (fxc * grids.weights).reshape(8, 8, n)
    del rho0, vxc, fxc
    mo = panels(mf, coeff, 4)
    a, b = (mo[:m//2], mo[m//2:]) if td.type_u else (mo, mo)
    spin = ((a[:c+o], a[c+o:].reshape(-1, 4*n)), (b[:c], b[c:].reshape(-1, 4*n)))
    info.update(mo_bytes=size, mo_work=build)

    def apply(x, y):
        count = min(len(x), batch)
        info["mo_work"] = max(info["mo_work"], count*per_row)
        info["pair_work"] = max(info["pair_work"], size+info["mo_work"])
        for start in range(0, len(x), count):
            s = slice(start, start+count)
            xa, xb = td._split_vectors(x[s], td.ctx)
            ya, yb = td._split_vectors(y[s], td.ctx)
            fa, ra = density(xa, *spin[0])
            fb, rb = density(xb, *spin[1])
            field = xp.einsum("bix,ijx->bjx", xp.concatenate((fa, fb), axis=1), kernel)
            ya += potential(field[:, :4], ra, *spin[0])
            yb += potential(field[:, 4:], rb, *spin[1])
            del fa, fb, ra, rb, field

    return apply


def screened(td):
    """Use the same symmetric GGA contraction for XTDA and the Z equations."""
    if not (backend.is_gpu and td.pair_mib == "auto" and td.xctype == "GGA"
            and not td.mf.do_nlc() and getattr(td.mf, "second_grids", None) is None):
        return None
    from ..XTDDFT.ad_property.gpu.adjoint_grid import GGA

    info, n, g = td.cache_info, td.nao, td.mf.grids.size
    budget = info["pair_budget"] - info["pair_bytes"]
    size = 8*g*(4*n+256)
    row = 8*(12*n*n+4*n*min(g, 4096))
    batch = (budget-size)//row
    if batch < 1:
        return None
    grid = GGA(td.mf, td.mo_coeff, td.mo_occ)
    if grid.nbytes > size:
        return None
    info.update(ao_bytes=grid.nbytes, pair_work=max(info["pair_work"], size))

    def apply(dm):
        count = min(dm.shape[1], batch)
        info["pair_work"] = max(info["pair_work"], size+row*count)
        info["ao_hits"] += 1
        v = backend.xp.empty_like(dm)
        for start in range(0, dm.shape[1], count):
            s = slice(start, start+count)
            d = dm[:, s]
            v[:, s] = grid.apply((d+d.swapaxes(-1, -2))*.5)
        return v
    return apply


def operation(td, fock, delta, add):
    """Keep the original solver, diagonal and guesses. Eliminate the AO round trip."""
    xp, info = backend.xp, td.cache_info
    c, o, v, ctx = td.nc, td.no, td.nv, td.ctx
    m = c+o+v
    if (not td.mo_grid or td.xctype != "GGA" or min(c, v) < 1 or o < 0
            or fock.shape != (2, m, m) or fock.dtype != np.float64):
        return None
    lib = native.library(backend.is_gpu)
    if not hasattr(lib, "xtda_fock"):
        return None
    for occ, vir in ((ctx.occidx_a, ctx.viridx_a), (ctx.occidx_b, ctx.viridx_b)):
        if not xp.array_equal(xp.concatenate((occ, vir)), xp.arange(m)):
            return None
    coeff = xp.hstack(tuple(ctx.mo_coeff)) if td.type_u else ctx.mo_coeff[0]
    budget = info["pair_budget"]-info["pair_bytes"]
    try:
        project = (_longitudinal(td, coeff, budget) if backend.is_gpu
                   else cpu_response._mo_grid(td, coeff, info, budget))
    except MemoryError:
        if backend.is_gpu:
            raise
        return None
    if project is None:
        return None
    info["pair_work"] = max(info["pair_work"], info["mo_bytes"]+info["mo_work"])
    location = native.location(xp)
    dim = (c+o)*v+c*(o+v)

    def vind(rows):
        if backend.xp is not xp or native.location(xp) != location:
            raise RuntimeError("Backend, device or stream changed after MO setup")
        x = native.trials(xp, rows, dim, location)
        y = xp.empty_like(x)
        work = xp.empty((4, len(x), c, v)) if delta is not None else None
        p = native.buffers(None, fock, delta, x, None, None, None, y, work, xp=xp)
        native.check(lib.xtda_fock(*native.context(xp), c, o, v, len(x), p))
        project(x, y)
        add(x, y)
        return y

    return vind


def _transverse_grid(td, occ, vir):
    """ALDA0 needs only scalar density. MCOL-GGA also needs its spatial derivatives."""
    xp, mf, info = backend.xp, td.mf, td.cache_info
    ni = mf._numint
    n, i, a = len(mf.grids.weights), occ.shape[1], vir.shape[1]
    deriv = int(td.method == 1 and td.xctype == "GGA")
    d = 4 if deriv else 1
    size = 8*n*d*(i+a+d)
    per_row = 8*n*(d*i + (i+2*d if deriv else 1))
    build = 8*n*(i+a+2*d*d+14)
    budget = info["pair_budget"] - info["pair_bytes"]
    available = budget - size
    batch = available//per_row
    if (backend.is_gpu and batch < 1) or available < build:
        return None
    coeff = xp.hstack((occ, vir))
    label = "mcol_bytes" if td.method == 1 else "alda0_bytes"
    values = None
    if backend.is_gpu:
        if td.method == 1:
            fxc = _cache_xc_kernel_sf_mc_gpu_mol(mf, td.mo_coeff, td.mo_occ,
                  td.collinear_samples, mcol_grad_shift=td.mcol_grad_shift)
        elif (td.pair_mib == "auto" and td.xctype == "GGA" and ri.restricted(td)
              and td.no and td.nc and available >= build + 8*n*(2*td.no+256)):
            # SF-up excludes the open orbitals from both trial spaces, but
            # their density is still needed for the reference magnetization.
            c, o = td.nc, td.no
            if td.isf == 1:
                coeff = xp.hstack((coeff, td.ctx.orbo_a[:, c:]))
            mo = panels(mf, coeff, 1)
            values = mo[:i+a]
            opened = mo[i+a:] if td.isf == 1 else mo[c:c+o]
            beta = xp.einsum("ig,ig->g", mo[:c, 0], mo[:c, 0])
            alpha = beta + xp.einsum("ig,ig->g", opened[:, 0], opened[:, 0])
            fxc = .5*alda0_kernel_values(ni, mf.xc, xp.stack((alpha, beta)), "GGA", array_api=xp)[0]
            build += 8*n*(o+256)
            size += mo.nbytes-values.nbytes
            batch = (budget-size)//per_row
        else:
            fxc = _cache_xc_kernel_sf_gpu_mol(mf, td.mo_coeff, td.mo_occ)[0, 0]
        kernel = 2 * fxc * mf.grids.weights
        del fxc
    else:
        limit = _response_max_memory(mf, None)
        if td.method == 1:
            mc = numint2c.NumInt2C()
            mc.collinear, mc.collinear_samples = "mcol", td.collinear_samples
            mc.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
            kernel = cache_xc_kernel_sf_mc(
                mc, mf, mf.mol, mf.grids, mf.xc, td.mo_coeff, td.mo_occ,
                parallel=td.isf == -1 and isinstance(mf, roks.ROKS),
                mcol_grad_shift=td.mcol_grad_shift)[2] * (2*mf.grids.weights)
        else:
            kernel = cache_xc_kernel_sf(mf, td.mo_coeff, td.mo_occ, max_memory=limit)
        blocks = _iter_block_data(mf, ni, deriv, limit)
        return cpu_response.spin_grid(coeff, i, a, d, n, kernel, blocks, info, budget, build, label)
    if values is None:
        values = panels(mf, coeff, d)
    if kernel.size != n*d*d:
        raise ValueError("Transverse grid and kernel have different widths")
    kernel = kernel.reshape(d, d, n) if deriv else kernel.reshape(n)
    left, right = values[:i], values[i:].reshape(a, d*n)
    info[label] = size
    info["pair_work"] = max(info["pair_work"], size+build)

    def apply(x):
        x = x.astype(np.result_type(x.dtype, np.float64), copy=False)
        y = xp.empty_like(x)
        count = min(batch, len(x))
        info["pair_work"] = max(info["pair_work"], size + count*per_row)
        for k in range(0, len(x), count):
            z = x[k:k+count]
            field, rho = density(z, left, right)
            if deriv:
                field = xp.einsum("ghx,bhx->bgx", kernel, field)
            else:
                field *= kernel
            y[k:k+count] = potential(field, rho, left, right)
            del rho, field
        return y

    return apply


def transverse(td, occ, vir):
    """Keep LibXC's transverse kernel and include exchange once in MO space."""
    if td.method == 2 or td.xctype in (None, "HF"):
        return None
    if td.xctype in ("LDA", "GGA") and (backend.is_gpu or td.accelerate is True):
        try:
            projected = _transverse_grid(td, occ, vir)
        except MemoryError:
            if backend.is_gpu:
                raise
            projected = None
        if projected is not None:
            return projected
    view = td.mf.copy()
    view.get_k = ri.zero_k
    if td.method == 1:
        response = gen_response_sf_mc(view, hermi=0, collinear_samples=td.collinear_samples,
                                      parallel=td.isf == -1 and isinstance(view, roks.ROKS),
                                      ctx=td.ctx, mcol_grad_shift=td.mcol_grad_shift)
    else:
        response = gen_response_sf(view, hermi=0, ctx=td.ctx)

    def apply(x):
        dm = occ @ x @ vir.T
        return occ.T @ _ao_response_batches(response, dm) @ vir

    return apply


def _products(grid, s, t):
    """Group the product rule by the two orbitals carrying the GGA derivatives."""
    from ..XTDDFT.ad_property.gpu.linalg import addmm

    cp = backend.xp
    o, c = grid.mol.nelec
    n = len(grid.c)
    v = n-c
    ii = cp.tril_indices(o)
    aa = tuple(x+c for x in cp.tril_indices(v))
    ia = cp.arange(o*v)
    ia = ia//v, c+ia%v
    if s == t:
        ij, ab = ii, aa
    else:
        # Mixed spin rho-gradient terms are directional. Never symmetrize them.
        ij = cp.arange(o*o)
        ij = ij//o, ij%o
        ab = cp.arange(v*v)
        ab = c+ab//v, c+ab%v
    left = cp.zeros((len(ij[0]), len(aa[0])))
    right = left if s == t else cp.zeros((len(ii[0]), len(ab[0])))
    cross = cp.zeros((o*v, o*v))
    pairs = cp.ElementwiseKernel(
        "raw float64 x, raw float64 z, raw int64 a, raw int64 b, int32 n, int32 m, bool weighted",
        "float64 y", """
        const int g = i/m, j = i%m;
        const int p = g*4*n+a[j], q = g*4*n+b[j];
        y = weighted ? x[p]*z[q]+x[p+n]*z[q+n]+x[p+2*n]*z[q+2*n]+x[p+3*n]*z[q+3*n]
                     : x[p]*x[q];
        """, "gga_pair_products")
    for sl, ao in grid.loop(1, 2048):
        x = cp.ascontiguousarray((ao @ grid.c).swapaxes(0, 1))
        k = grid.k[4*s:4*s+4, 4*t:4*t+4, sl].transpose(2, 0, 1)
        z = k @ x

        def pair(indices, weighted):
            m = len(indices[0])
            return pairs(x, z, *indices, n, m, weighted, size=len(x)*m).reshape(len(x), m)

        addmm(left, pair(ij, True).T, pair(aa, False))
        # Count the density-density term once, on the hole pair.
        z[:, 0] -= k[:, 0, :1]*x[:, 0]
        addmm(right, pair(ii, False).T, pair(ab, True))
        z[:, 0] = 0.
        z[:, 1:] -= k[:, 1:, :1]*x[:, :1]
        addmm(cross, pair(ia, True).T, pair(ia, False))
    return left, right, cross


def joint_gga(grid, gram):
    """Assemble both response matrices from the same AA, AB and BB quadrature."""
    from ..XTDDFT.ad_property.gpu.linalg import Panels

    cp = backend.xp
    o, c = grid.mol.nelec
    n = len(grid.c)
    v = n-c
    h = grid.k[1:4, 5:, :grid.ng]
    if not cp.allclose(h, h.swapaxes(0, 1), atol=1e-13, rtol=1e-12):
        raise RuntimeError("Expected a symmetric PBE0 mixed spin-gradient block")
    join = cp.ElementwiseKernel(
        "raw float64 l, raw float64 r, raw float64 w, int32 o, int32 v, "
        "int32 first, int32 p, int32 q, int32 width, bool same",
        "float64 y", """
        const int row = first+i/width, col = i%width;
        const int h = row/p, a = v-p+row%p, j = col/q, b = v-q+col%q;
        const int ij = max(h,j)*(max(h,j)+1)/2 + min(h,j);
        const int ab = max(a,b)*(max(a,b)+1)/2 + min(a,b);
        const long long nv = (long long)v*(v+1)/2, m = o*v;
        const int u = h*v+b, z = j*v+a;
        y = w[u*m+z]+w[z*m+u];
        if (same) y += l[ij*nv+ab];
        else y += l[(h*o+j)*nv+ab] + r[((long long)ij*v+a)*v+b];
        """, "gga_spin_entries")
    # ROKS order is closed-virtual, closed-open, open-virtual.
    cv = cp.arange(c*(n-o)).reshape(c, n-o)
    co = cv.size + cp.arange(c*(o-c)).reshape(c, o-c)
    ov = cv.size + co.size + cp.arange((o-c)*(n-o))
    pos = cp.concatenate((cv.ravel(), ov)), cp.concatenate((co, cv), axis=1).ravel()
    na, nb = map(len, pos)
    panels = Panels(na+nb, [(None, na), (None, nb)])
    for s, t in ((0, 0), (0, 1), (1, 1)):
        products = _products(grid, s, t)
        p, q = n-grid.mol.nelec[s], n-grid.mol.nelec[t]
        cols = pos[t]
        for start, block in panels.data.items():
            if (start >= na) != bool(s):
                continue
            i = start - s*na
            rows = pos[s][i:i+len(block)]
            g = join(*products, o, v, i, p, q, len(cols), s == t,
                     size=len(rows)*len(cols)).reshape(len(rows), -1)
            if s == t:
                block[:, :len(cols)-i] = g[:, i:]
            else:
                block[:, na-start:] = g
                gram[cols[:, None], rows] += 2*g.T
            gram[rows[:, None], cols] += 2*g
            del g
        del products
    return panels
