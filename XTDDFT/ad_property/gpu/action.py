"""Trace the original matvec with the response fields supplied as MO inputs.

固定振幅后，响应对 F、HF Fock 及各 J/K/XC 势均为线性，同一程序也可作用于方向导数。
"""

from functools import lru_cache

import cupy as cp
import numpy as np

from ....utils.ad_tools import blocks, transpose
from ..autodiff import Tensor, variable
from ..autodiff.emit import HEADER, compile_module, function
from ..molecular import vind
from ..molecular.layout import _parameters, layout
from ..molecular.pair import compile_pair
from .linalg import Panels


@lru_cache(12)
def compile_fields(spec, dim, m):
    kind, nc, no, nv, sa, remove = spec
    n = nc + no + nv
    c = Tensor("eye", (n, n))
    f, h = (variable(s, (2, n, n)) for s in ("f", "hf"))
    x = variable("x", (m, dim))
    v = variable("v", (2, m, n, n) if kind == "sc" else (m, n, n))
    params = [x, f, h, v]

    def field(_):
        return v

    if kind == "sc":
        ax = vind.xtda(nc, no, nv, sa, (c, c), f, h, None, None, x, response=field)
    elif kind == "up":
        ax = vind.sf_up(nc, no, nv, c.broadcast_to(f.shape), f, None, x, response=field)
    else:
        q = variable("projector", (no * no, no * no - int(remove)))
        settings = (q, variable("foo"), variable("fglobal"))
        params.extend(settings)

        def jk(_):
            jj = [variable("j" + s, v.shape) for s in ("co", "ov")]
            kk = [variable("k" + s, v.shape) for s in ("cv", "co", "ov", "oo")]
            params.extend((*jj, *kk))
            return tuple(zip((None, *jj, None), kk))

        ax = vind.xsf_down(
            (nc, no, nv, remove),
            {},
            c,
            None,
            f,
            h,
            x,
            *settings,
            sa=sa,
            transition=field,
            delta_blocks=jk,
        )
    return HEADER + function("apply", tuple(params), {"ax": ax})


def rectangle(i, I, a, A):
    return np.mgrid[i:I, a:A].reshape(2, -1)


class Action:
    def __init__(self, r, td):
        self.r, self.td = r, td
        self.spec = layout(td)
        self.kind, c, no, nv, _, _ = self.spec
        self.sc = self.kind == "sc"
        self.down = self.kind == "down"
        self.settings = _parameters(td)
        self.dim = td.v.shape[0]
        n, o = r.n, r.o
        self.init = cp.asarray(td.v[:, :3].T)
        self.pair = compile_pair(td)
        if self.sc:
            self.init = cp.asarray(td._raw_v[:, :3].T)
            pairs = [rectangle(0, o, o, n), rectangle(0, c, c, n)]
            self.counts = [((1, 0), o * nv), ((0, 1), c * (no + nv))]
        elif self.down:
            pairs = [
                rectangle(0, c, o, n),
                rectangle(0, c, c, o),
                rectangle(c, o, o, n),
                rectangle(c, o, c, o),
            ]
            self.counts = [((1,), o * (nv + no))]
        else:
            pairs = [rectangle(0, c, o, n)]
            self.counts = [((1,), c * nv)]
        self.indices = cp.asarray(np.concatenate(pairs, axis=1))
        self.groups = [v.shape[1] for v in pairs]
        self.apply = compile_module(compile_fields(self.spec, self.dim, 2)).apply
        self.batch = min(80, self.dim)
        self.build = compile_module(compile_fields(self.spec, self.dim, self.batch)).apply

    def original(self, x):
        """Recover the ST coefficients without a dense change-of-basis matrix."""
        if not self.sc:
            return x
        n = self.td.nc * self.td.nv
        a, u, b = self.td.nc * self.td.no, self.td.no * self.td.nv, self.td
        t = x[..., b.order]
        l, r = t[..., :n], t[..., -n:]
        return cp.concatenate(
            (
                (l + r) * np.sqrt(0.5),
                t[..., n + u : n + u + a],
                t[..., n : n + u],
                (r - l) * np.sqrt(0.5),
            ),
            axis=-1,
        )

    def build_matrix(self):
        r, ri = self.r, self.r.ri
        n, c, o = r.n, r.nc, r.o
        dim = self.dim
        a = Panels(dim, self.counts, r.xc.beta if self.sc else None)
        r.xc.kernel(
            a,
            *self.indices,
            self.counts,
            sf=not self.sc,
            projector=self.settings[0] if self.down else None,
        )
        start, stop = (c, o) if self.kind != "up" else (o, c)
        nv = n - start
        lo = 0
        for group, m in enumerate(self.groups):
            end = lo + m
            is_oo = self.down and group == 3
            nr = m - int(is_oo)
            cols = self.indices[:, lo:end]
            h0, h1 = int(cols[0].min()), int(cols[0].max()) + 1
            for sl in blocks(h1 - h0, 4):
                i0 = sl.start + h0
                i1 = sl.stop + h0
                j, k, _ = ri.rect(slice(i0, i1), slice(stop), start)
                j, k = (t.reshape(-1, stop, nv) for t in (j, k))
                rows = cp.flatnonzero((cols[0] >= i0) & (cols[0] < i1))
                loc = (cols[0, rows] - i0) * nv + cols[1, rows] - start
                if is_oo:
                    if len(rows) != m:
                        raise RuntimeError("The projected open-shell block must fit in one batch")
                    proj = self.settings[0].T
                    j, k = ((proj @ t[loc].reshape(m, -1)).reshape(nr, stop, nv) for t in (j, k))
                    rows = cp.arange(nr)
                    loc = rows
                for piece in blocks(len(rows), self.batch):
                    ix = rows[piece] + lo
                    l = len(ix)
                    u = cp.zeros((self.batch, dim))
                    u[cp.arange(l), ix] = 1
                    jk = cp.zeros((2, self.batch, n, n))
                    jk[0, :l, :stop, start:] = j[loc[piece]]
                    jk[1, :l, :stop, start:] = k[loc[piece]]
                    coul, exch = jk
                    extra = ()
                    if self.sc:
                        v = cp.stack((transpose(coul), transpose(coul)))
                        v[group] -= r.hyb * transpose(exch)
                    else:
                        v = -r.hyb * exch
                        if self.down:
                            zero = cp.zeros_like(v)
                            extra = tuple(coul if group == i else zero for i in (1, 2))
                            extra += tuple(exch if group == i else zero for i in range(4))
                    z = self.build(u, r.f, r.hf, v, *self.settings, *extra)[0]
                    a.put(z[:l], add=True)
                    del v, jk, coul, exch, z, extra, u
                del j, k, _
            lo = end
        err = a.skew()
        residual = float(abs(a.apply(self.init) - cp.asarray(self.td.e[:3, None]) * self.init).max())
        if not (err < 1e-9 and residual < 1e-6):
            raise RuntimeError(f"TDA matrix skew {err:.3e}, eigenpair residual {residual:.3e}")
        return a
