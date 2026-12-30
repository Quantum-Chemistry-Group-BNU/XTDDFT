"""Reuse the same RI derivatives for CPHF, CP-TDA and nuclear curvature."""

from functools import cached_property, partial

from ....utils.backend import backend
from ....utils import response_grid as grid, ri_response as response_ri
from ...grad.df_integrals import _gpu_aux_e2, _gpu_first, _ordered_opt


def _rotation(fit, r, out):
    """Accumulate the two spin channels while gathering J, K and transposed J."""
    from .ri import blocks

    cp = backend.xp
    kernel = cp.ElementwiseKernel(
        "raw int64 hole, raw int64 part, raw int64 pos, raw float64 w, raw float64 f, "
        "raw float64 j, raw float64 k, int32 n, int32 c, int32 o, int32 first, int32 dim, float64 hyb",
        "raw float64 out", """
        const int row = pos[i / dim], col = i % dim;
        const int h = hole[row], u = part[row], g = hole[col], v = part[col];
        const int len = n - c, a = u - c, b = v - c, local = h - first;
        const double wa = w[2*row], wb = w[2*row+1], xa = w[2*col], xb = w[2*col+1];
        const double direct = j[((local*len+a)*o+g)*len+b];
        const double cross = j[((local*len+b)*o+g)*len+a];
        const double exchange = k[((local*o+g)*len+a)*len+b];
        double t = 2*(wa+wb)*(xa+xb)*direct - hyb*(wa*xa+wb*xb)*(exchange+cross);
        for (int s = 0; s < 2; ++s) {
            const int p = s*n*n;
            double z = h == g ? f[p+u*n+v] : 0.;
            if (h == v) z -= f[p+u*n+g];
            if (u == v) z -= f[p+g*n+h];
            if (u == g) z += f[p+v*n+h];
            t += z * w[2*row+s];
        }
        out[(long long)row*dim+col] += t;
        """, "roks_rotation")
    w, f = cp.ascontiguousarray(r.wspin), cp.ascontiguousarray(r.f)
    for sl in blocks(r.o, 4):
        pos = cp.flatnonzero((r.hole >= sl.start) & (r.hole < sl.stop))
        direct, exchange, _ = fit.rect(sl, slice(r.o), r.nc)
        kernel(r.hole, r.part, pos, w, f, direct, exchange.swapaxes(1, 2), r.n, r.nc, r.o,
               sl.start, len(out), r.hyb, out, size=len(pos)*len(out))
        del direct, exchange, _
    return out


def _panel_width(p, o, n, remaining):
    # shortcut: Above 512 MiB per occupied panel the DNC projection slows down.
    # Recheck this throughput limit on other accelerators.
    cap = max(24, min(96, (512 << 20)//(8*p*o*n)))
    per_aux = 8*(p*(4*o*n + 6*o*o + 64) + 12*n*n)
    width = 24 + min(cap-24, int(remaining//per_aux))
    return width, (width-24)*per_aux


def _spin_pairs(grid):
    """ALDA0: (ia|jb) is symmetric separately in i,j and a,b, for both spin flips."""
    from .linalg import addmm, blocks

    cp = backend.xp
    o, c = grid.mol.nelec
    i, j = cp.tril_indices(o)
    a, b = cp.tril_indices(len(grid.c)-c)
    a, b = a+c, b+c
    pairs = cp.zeros((len(i), len(a)))
    kernel = cp.concatenate([grid.alda(s, 0)[0].ravel() for s in blocks(grid.ng, 16384)])
    for s, ao in grid.loop(0, 2048):
        mo = ao @ grid.c
        left = mo[:, i] * mo[:, j] * kernel[s, None]
        right = mo[:, a] * mo[:, b]
        addmm(pairs, left.T, right)
        del left, right
    return pairs


def _spin_panels(pairs, out, holes, particles, c, projector):
    cp = backend.xp
    gather = cp.ElementwiseKernel(
        "raw float64 pairs, raw int64 h, raw int64 v, int32 start, int32 n, int32 stride",
        "float64 g", """
        const int x = start + i/n, y = start + i%n;
        const int hi = max(h[x], h[y]), a = max(v[x], v[y]);
        const int ij = hi*(hi+1)/2 + min(h[x], h[y]);
        const int ab = a*(a+1)/2 + min(v[x], v[y]);
        g = pairs[(long long)ij*stride + ab];
        """, "alda_pair_panel")
    n = len(holes)
    head = n if projector is None else n-len(projector)
    particles = particles-c
    for start, block in out.data.items():
        end = start+len(block)
        first = min(head, start)
        last = n if end > head else end
        g = gather(pairs, holes, particles, first, n-first, pairs.shape[1],
                   size=(last-first)*(n-first)).reshape(last-first, n-first)
        if projector is not None:
            # Project the open-open block on both legs before dropping the redundant column.
            g[:, head-first:out.n-first] = g[:, head-first:] @ projector
            if end > head:
                g[head-first:out.n-first] = projector.T @ g[head-first:]
        block += g[start-first:end-first, start-first:out.n-first]
        del g


def _add_curvature(results, blocks):
    """Restore the diagonal root rows and the off-diagonal numerator in sector order."""
    xp = backend.xp
    if len(results) != len(blocks):
        raise ValueError("Expected one curvature block per sector")
    for (data, gap), group in zip(results, blocks):
        count = 0 if data.hessian is None else len(data.hessian)
        if len(group) != count + int(data.nac_gradient is not None):
            raise RuntimeError("Unexpected number of RI curvature terms")
        if count:
            data.hessian[:] += group[:count]
            if not float(xp.max(abs(data.hessian-data.hessian.swapaxes(-1, -2)))) < 1e-9:
                raise ArithmeticError("Asymmetric energy Hessian")
        if data.nac_gradient is not None:
            data.nac_gradient[:] += group[-1] / gap
            if not xp.isfinite(data.nac_gradient).all():
                raise ArithmeticError("Non-finite NAC derivative")


def _solve(sectors, names, states, *, use_etfs, panel, combine, longitudinal, transverse):
    from . import _prepare_solvers, driver, int3c2e, ri, xc

    solvers = _prepare_solvers(sectors)
    mf = next(iter(solvers.values())).mf
    if not panel:
        return driver.calculate(mf, solvers, names, states, use_etfs=use_etfs)

    weights = []
    keep_derivatives = not combine and len(solvers) > 1
    # Target 80 MiB per B @ U panel and keep a multiple of 16 auxiliary functions.
    row_bytes = 8 * mf.mol.nao**2
    transition_width = min(160, 16 * (1 + ((80 << 20) - 1) // (16 * row_bytes)))

    class SharedRI(ri.RI):
        aux_e2 = staticmethod(_gpu_aux_e2)
        mixed_block_size = panel
        transition_block_size = transition_width
        rotation = _rotation

        @cached_property
        def triangle(self):
            return int3c2e.setup(self, True, optimizer=_ordered_opt())

        @cached_property
        def ip(self):
            return _gpu_first(self.primary, self.mol, self.c)

        def first_integral(self, axis, *, overwrite=False):
            # Only the last projection can whiten the raw AO derivatives in place.
            e = self.ip[axis]
            if overwrite and keep_derivatives:
                return e.copy()
            return e

        def curvature(self, ref, terms):
            if not combine:
                return super().curvature(ref, terms)
            weights.extend(terms)
            return 0.

    class SharedXC(xc.XC):
        remaining = len(solvers.keys() & {"sf", "xsf"})
        pairs = None
        spin = None

        def save_spin(self, gram):
            if self.spin is None:
                super().save_spin(gram)

        def kernel(self, out, i, a, counts, sf=False, scale=1., projector=None):
            if longitudinal and not sf:
                if scale == 2. and not isinstance(out, xc.Panels):
                    self.spin = grid.joint_gga(self, out)
                    return
                if self.spin is not None:
                    if scale != 1. or out.n != self.spin.n or out.data.keys() != self.spin.data.keys():
                        raise RuntimeError("Unexpected XTDA spin layout")
                    out.data = self.spin.data
                    self.spin = None
                    return
            if not sf or not transverse:
                return super().kernel(out, i, a, counts, sf, scale, projector)
            if self.pairs is None:
                self.pairs = _spin_pairs(self)
            _spin_panels(self.pairs, out, i, a, self.mol.nelec[1], projector)
            self.remaining -= 1
            if not self.remaining:
                self.pairs = None

    class Reference(driver.Reference):
        ri_class = SharedRI
        xc_class = SharedXC

    def finish_curvature(ref, result):
        # All sectors share B, U, the metric and moving centers. Add RI before SOC.
        from .ri_derivatives import curvature

        blocks = curvature(ref, weights)
        results = [(data, data.omega[1] - data.omega[0]) for data in result.values()]
        _add_curvature(results, blocks.reshape(len(results), -1, ref.p, ref.p))
        weights.clear()

    return driver.calculate(mf, solvers, names, states, use_etfs=use_etfs, reference_class=Reference,
                            finish_curvature=finish_curvature if combine else None)


def solve(request, sectors, use_etfs):
    """Plan optional shared intermediates. Return None for the standard driver."""
    from .. import driver

    # All sectors share a reference. Sample the device once and honor the tightest cap.
    limits = {getattr(td, "derivative_mib", 0): td for td in sectors.values()}
    mf = next(iter(sectors.values())).mf
    aux = getattr(getattr(mf, "with_df", None), "auxmol", None)
    if 0 in limits or aux is None or not driver._two_root_gpu(request, sectors, None):
        return None

    budget = min(response_ri.budget_bytes(td) for td in limits.values())
    n = mf.mol.nao
    tensor = 8*aux.nao*n*n
    size = 6*tensor + 8*6*96*mf.mol.npgto_nr()**2
    panel, combine = 24, False
    longitudinal = transverse = False
    if size > budget:
        size = panel = 0
    else:
        o, c = mf.mol.nelec
        v = n-c
        ij, ab = o*(o+1)//2, v*(v+1)//2
        # The spin panels survive the RI setup, the GGA products do not.
        if next(iter(sectors)) == "xtda":
            dim = o*(n-o) + c*v
            panels = 8*dim*(dim+1024)//2
            work = 8*(o**2*ab + ij*v**2 + (o*v)**2 + 2048*(v**2+ij+16*n))
            needed = panels + max(size, work)
            if needed <= budget:
                longitudinal, size = True, needed
        if sectors.keys() & {"sf", "xsf"}:
            needed = 3*tensor + 8*(ij*ab + 2048*(3*ab + 3*ij + 2*n))
            if needed <= budget:
                transverse, size = True, max(size, needed)
    if panel and request.names & {"hessian", "nac_gradient"}:
        p = 3*mf.mol.natm
        pairs = (len(request.states) if "hessian" in request.names else 0) + int("nac_gradient" in request.names)
        # The spin panels have been consumed. Three raw axes coexist with the weights.
        needed = (3+len(sectors)*pairs)*tensor
        if len(sectors) > 1 and needed <= budget:
            combine, size = True, max(size, needed)
        panel, extra = _panel_width(p, o, n, budget-size)
        size += extra
    calculate = partial(_solve, panel=panel, combine=combine,
                        longitudinal=longitudinal, transverse=transverse)
    try:
        data = driver._gpu_results(request, sectors, use_etfs, solve=calculate)
    except (MemoryError, RuntimeError) as err:
        if not response_ri.memory_error(err):
            raise
        data = None
    if data is None:
        response_ri.release()
        return None
    request.cache_bytes = size
    return data
