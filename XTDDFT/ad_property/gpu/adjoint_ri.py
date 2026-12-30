"""Pull a full-range RI adjoint back through the SCF factors and the metric."""

import ctypes as ct

import cupy as cp
import numpy as np
from gpu4pyscf.df.grad import tdrhf as gpu
from gpu4pyscf.df.int3c2e_bdiv import argsort_aux
from gpu4pyscf.lib.cupy_helper import tag_array
from gpu4pyscf.lib.cusolver import LinAlgError
from gpu4pyscf.pbc.df.int2c2e import Int2c2eOpt
from pyscf.df.addons import make_auxmol
from pyscf.lib.exceptions import BasisNotFoundError
from scipy.linalg import cho_factor, cho_solve

from .linalg import addmm
from ....utils import nac_tools
from ....utils import ri_response as ri
from ...grad.df_integrals import _ordered_opt


# Gather both orientations directly into one compressed buffer.
_pack = cp.ElementwiseKernel(
    "raw float64 w, raw T addr, int32 n, int32 pairs", "float64 out", """
    const long long base = (long long)(i / pairs) * n * n;
    const int a = addr[i % pairs];
    out = w[base+a] + w[base+(a%n)*n+a/n];
    """, "pack_ri_adjoint")


class Orbital:
    """ROKS stationary equations only consume occupied rows of the potential."""
    def __init__(self, mf, ao, coeff, closed, occupied, *, space=0):
        p, n, _ = ao.shape
        i, h = occupied, occupied-closed
        self.ao = ao
        self.c = coeff[:, :i]
        overlap = mf.get_ovlp()
        self.dual = overlap @ self.c
        self.open = self.dual[:, closed:i]
        u = self.c.T @ ao
        self.j = u.reshape(p, i*n)
        self.k = cp.ascontiguousarray(u.swapaxes(0, 1)).reshape(i*p, n)
        self.packed_bytes = 0
        if space is None:  # A full Z channel already supplies the exchange.
            return
        # D_beta - D_alpha = L C_open^T + C_open L^T. Project both
        # orientations once, then each trial needs only (n * h) coefficients.
        a = self.j.T @ cp.ascontiguousarray(u[:, closed:]).reshape(p, h*n)
        b = (u @ self.c[:, closed:]).reshape(p, i*h).T @ ao.reshape(p, n*n)
        delta = a.reshape(i, n, h, n).transpose(0, 3, 1, 2)
        delta = delta + b.reshape(i, h, n, n).transpose(0, 2, 3, 1)
        self.delta = cp.ascontiguousarray(delta).reshape(i*n, n*h)
        del a, b, delta
        # Only multi-RHS calls reserve space for the packed (ij|ab) build.
        v = n-i
        if 8*(i*(i+1)//2)*(v*(v+1)//2) <= space:
            vir = coeff[:, i:]
            self.virtual = overlap @ vir
            ii, jj = cp.tril_indices(i)
            aa, bb = cp.tril_indices(v)
            oo = (u @ self.c)[:, ii, jj]
            vv = (vir.T @ ao @ vir)[:, aa, bb]
            eri = cp.ascontiguousarray(oo.T @ vv)
            self.direct = ri.exchange(eri, cp.ones((4, 4)), i, 0)
            self.packed_bytes = eri.nbytes

    def exchange(self, d):
        n, i = self.c.shape
        return (self.k @ d).reshape(i, -1) @ self.ao.reshape(-1, n)

    def project(self, x):
        """Use the occupied RI rows already needed by the Z equation."""
        m = x.shape[1]
        u = self.j.reshape(len(self.ao), self.c.shape[1], -1)
        if m <= u.shape[1] and cp.array_equal(x, self.c[:, :m]):
            return u[:, :m]
        if m == self.open.shape[1] and cp.array_equal(x, self.c[:, -m:]):
            return u[:, -m:]
        return x.T @ self.ao

    def open_exchange(self, dm):
        # VD couples to (occ_alpha - occ_beta)/2 only. Restore both open
        # legs for the orbital VJP, without evaluating the closed/virtual block.
        h = self.open.shape[1]
        n = len(self.c)
        bo = self.k[-h*len(self.ao):]
        k = cp.stack([(bo @ d).reshape(h, -1) @ self.ao.reshape(-1, n) for d in dm])
        v = self.open @ k
        return v + v.swapaxes(-1, -2) - (v @ self.c[:, -h:]) @ self.open.T

    def _trial_exchange(self, a):
        # D_alpha = C_occ X + X^T C_occ^T. Only one orientation needs B_P X^T.
        n, i = self.c.shape
        x = self.dual.T @ a
        t = (self.k @ x.reshape(-1, n).T).reshape(i, len(self.ao), len(a), i)
        k = t.transpose(2, 0, 1, 3).reshape(len(a)*i, -1) @ self.j.reshape(-1, n)
        k = k.reshape(x.shape)
        # In the occupied block the other orientation is its transpose.
        return (k + (k @ self.c).swapaxes(-1, -2) @ self.dual.T
                + self.direct(x @ self.virtual) @ self.virtual.T)

    def apply(self, dm, hyb):
        n, i = self.c.shape
        a, b = dm.reshape(2, -1, n, n)
        # The closed-open block belongs to beta only. Exclude its transpose
        # when extracting the trial from the occupied rows of the sum.
        rows = self.dual.T @ (a+b)
        rows[:, i-self.open.shape[1]:] = self.open.T @ a
        q = 2*rows.reshape(len(a), -1) @ self.j.T
        j = (q @ self.j).reshape(len(a), i, n)
        k = self._trial_exchange(a) if self.packed_bytes else cp.stack([self.exchange(d) for d in a])
        leg = (b-a) @ self.open
        correction = (leg.reshape(len(a), -1) @ self.delta.T).reshape(k.shape)
        alpha = j - hyb*k
        return (self.dual @ cp.stack((alpha, alpha-hyb*correction))).reshape(dm.shape)

    def adjoint(self, mf, t, ft, delta, exchange, hyb, merged):
        charge, weight = t, hyb*t
        if delta is not None:
            charge, weight = charge+delta, weight+delta
        j = mf.get_j(mf.mol, charge.sum(0), hermi=1)
        k = self.dual @ cp.stack([self.exchange(d) for d in weight])
        # Restore the occupied columns too: the static VJP differentiates
        # both legs of C_occ C_occ^T, and never uses the virtual-virtual block.
        return ft + j - (k+k.swapaxes(-1, -2)-(k @ self.c) @ self.dual.T)


# Keep each XSF cut's original rank. The library batch pads CO, OV and OO
# to the width of CV, although the K contractions below run separately.
def spin_batch(dm, factors):
    return tag_array(dm, cuts=factors)


def ao_view(mf, orbital):
    """Full AO J/K outside the projected Z solve, using its unpacked factors."""
    ao = orbital.ao
    n = ao.shape[-1]
    flat = ao.reshape(len(ao), -1)
    rows = ao.reshape(-1, n)

    def j(mol, dm, hermi):
        return (dm.reshape(-1, n*n) @ flat.T @ flat).reshape(dm.shape)

    def k(mol, dm, hermi):
        if getattr(dm, "open_only", False):
            return orbital.open_exchange(dm)
        out = cp.empty_like(dm, order="C")
        result = out.reshape(-1, n, n)
        factors = getattr(dm, "cuts", None)
        if (hasattr(dm, "factor_l") and dm.factor_l.shape[-1] < n
                and not getattr(dm, "symmetrize", 0)):
            left = dm.factor_l.reshape(len(result), n, -1)
            right = cp.broadcast_to(dm.factor_r, left.shape)
            factors = list(zip(left, right))
        if factors is not None:
            if len(result) != len(factors):
                raise ValueError("Each exchange density needs one pair of factors")
            for dst, (l, r) in zip(result, factors):
                a = orbital.project(l).reshape(-1, n)
                b = a if l is r else orbital.project(r).reshape(-1, n)
                cp.matmul(a.T, b, out=dst)
        else:
            for dst, x in zip(result, dm.reshape(-1, n, n)):
                cp.matmul(rows.T, (x @ ao).reshape(-1, n), out=dst)
        return out

    view = mf.copy()
    view.get_j, view.get_k = j, k
    view.get_jk = lambda mol, dm, hermi: (j(mol, dm, hermi), k(mol, dm, hermi))
    return view


def _weights(orbital, c, k):
    """Return exchange dE/dB and the auxiliary product before undoing the Cholesky."""
    p = len(orbital.ao)
    g = cp.zeros((p, p))
    left, right = [], []

    def add(l, z, s):
        left.append((c @ l)*s)
        right.append(z)

    for u, v, s in k:
        if hasattr(v, "factor_l") and v.factor_l.shape[1] < u.factor_l.shape[1]:
            u, v = v, u  # W+W^T permits using the smaller rank on the left.
        # U=L R^T. Exchange differentiates both orientations of B, even for NAC.
        l, r = u.factor_l, u.factor_r
        if hasattr(v, "factor_l"):
            x, y = v.factor_l, v.factor_r
            a = orbital.project(r) @ y
            b = orbital.project(l) @ x
            add(l, a @ (c @ x).T, s)
            add(r, b @ (c @ y).T, s)
        elif l.data.ptr == r.data.ptr and l.strides == r.strides:
            b = orbital.project(l)
            a = b @ (v+v.T)
            add(l, a @ c.T, s)
            s *= .5
        else:
            raise ValueError("Expected occupied or explicitly factored exchange")
        g += s * (a.reshape(p, -1) @ b.reshape(p, -1).T)
        del a, b
    # Write the large Cartesian tensor once for all exchange terms.
    z = cp.concatenate(right, axis=1)
    del right
    return cp.hstack(left) @ z, g+g.T


class Adjoint:
    """One set of screened shell pairs for the entire AD request."""
    def __init__(self, mf, orbital):
        self.orbital = orbital
        ao = orbital.ao
        mol = gpu.SortedMole.from_mol(mf.mol, decontract=True)
        opt = self.opt = _ordered_opt()(mol, mf.with_df.auxmol).build()
        mol, aux = opt.mol, opt.auxmol
        self.metric = Int2c2eOpt(aux)
        self.c = cp.asarray(mol.ctr_coeff)
        # SCF uses B = L^-1 (P|ij) in the original spherical auxiliary order.
        try:
            self.chol = gpu.cholesky(self.metric.int2c2e(None))
        except LinAlgError as exc:
            raise np.linalg.LinAlgError("RI metric requires the reference eigensolver") from exc
        self.u = gpu.solve_triangular(self.chol, cp.asarray(aux.ctr_coeff).T, lower=True).T
        self.addr = opt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
        if self.c.shape != (mol.nao, ao.shape[1]) or self.u.shape != (aux.nao, len(ao)):
            raise ValueError("Unexpected GPU4PySCF contraction matrices")
        if max(len(self.addr)*aux.nao, mol.nao**2) >= 2**31:
            raise MemoryError("Use the streamed RI derivative for large auxiliary panels")
        # Use the same Rys shell partitions as GPU4PySCF's summed derivative.
        groups, stride, shm = gpu.int3c2e_scheme(short_range=False, gout_width=54, deriv=(1, 0, 0))
        self.stride = cp.asarray(stride, dtype=cp.int32)
        lm, la = (x.uniq_l_ctr[:, 0].max()+1 for x in (mol, aux))
        self.shm = int(shm[:la, :lm, :lm].max())
        size = np.minimum(groups[0]*4, np.maximum(groups[0]//4, 16))
        self.pairs, self.shells = mol.aggregate_shl_pairs(opt.bas_ij_cache, size)
        self.loc = gpu.get_ao_pair_loc(mol.uniq_l_ctr[:, 0], opt.bas_ij_cache)
        offsets = np.append(0, np.cumsum(aux.l_ctr_counts))
        offsets, groups = gpu._split_l_ctr_pattern(offsets, aux.uniq_l_ctr, 1024)
        self.aux_shells = cp.asarray(offsets+mol.nbas, dtype=cp.int32)
        # The summed Rys kernel uses component-major auxiliary shells, the
        # metric derivative uses the unpermuted Cartesian order.
        self.order = argsort_aux(offsets, groups)
        # L^-T is triangular. Skip exact leading zeros before permuting the
        # Cartesian rows into Rys order, including for nontrivial contractions.
        start = cp.argmax(self.u != 0, axis=1).get() // 256 * 256
        order = cp.asarray(self.order)
        self.panels = []
        for k in np.unique(start):
            idx = cp.asarray(np.flatnonzero(start == k))
            self.panels.append((k, order[idx], self.u[idx, k:]))

    def precondition(self, mf, coeff, diagonal, *, nc, no):
        """Project the SCF Coulomb factors into the minimal Woodbury basis."""
        aux = mf.with_df.auxmol
        try:
            small = make_auxmol(mf.mol, "sto-3g")
        except BasisNotFoundError:
            return None
        p, m, n = len(self.chol), small.nao, len(diagonal)
        if m >= min(p, n) or not cp.all(diagonal > 1e-8):
            return nac_tools._z_precond(mf, coeff, diagonal, nc=nc, no=no)
        # Only the preconditioner uses the fitted (small|ia). GMRES checks
        # the residual with all SCF auxiliary functions and the full XC kernel.
        v = Int2c2eOpt(aux+small).int2c2e(None)
        l = gpu.solve_triangular(self.chol, cp.ascontiguousarray(v[:p, p:]), lower=True)
        u = (l.T @ self.orbital.j).reshape(m, nc+no, -1) @ coeff[:, nc:]
        b = u.swapaxes(1, 2)
        parts = (2*b[:, no:, :nc], b[:, no:, nc:], b[:, :no, :nc])
        u = cp.concatenate([a.reshape(m, -1) for a in parts], axis=1)
        q = u / diagonal
        factor = cho_factor((.5*v[p:, p:] + q @ u.T).get())

        def apply(vector):
            x = cp.asarray(vector).reshape(-1, n)
            y = cho_solve(factor, (q @ x.T).get())
            return (x / diagonal - cp.asarray(y).T @ q).get().ravel()

        return apply

    def multipliers(self, *args, **kwargs):
        try:
            return nac_tools._roks_multipliers(*args, preconditioner=self.precondition, **kwargs)
        except RuntimeError as err:
            if not str(err).startswith("Z-vector GMRES failed:"):
                raise
            return nac_tools._roks_multipliers(*args, **kwargs)

    def _charges(self, densities, scale, compressed):
        # Apply V^-1 separately to each charge before forming the metric product.
        # This also keeps the gradient shell screen for a small NAC denominator.
        opt = self.opt
        d = opt.mol.apply_C_mat_CT(cp.stack(densities))
        d = gpu.transpose_sum(d, inplace=True)*.5
        raw = opt.auxmol.apply_CT_dot(opt.contract_dm(d, hermi=1), axis=1)
        q = gpu.solve_triangular(self.chol, raw.T, lower=True)
        q = gpu.solve_triangular(self.chol.T, q, lower=False)
        q = opt.auxmol.apply_C_dot(q)
        cross = q.reshape(len(q), -1, 2)[:, :, ::-1]*cp.asarray(scale)[None, :, None]
        cross = cross.reshape(q.shape)
        ordered = cp.empty_like(cross)
        ordered[self.order] = 2*cross
        addmm(compressed, cp.ascontiguousarray(d.reshape(len(d), -1)[:, self.addr]).T, ordered.T)
        return q @ cross.T

    def __call__(self, grad, rows, terms, *, df_opt=None):
        j, jf, k = [], [], []
        for left, right, exchange, scale in terms:
            if exchange is not None and exchange[0]:
                raise ValueError("Expected full-range exchange")
            if len(left) != len(right):
                raise ValueError("RI density lists have different lengths")
            for u, v, s in zip(left, right, np.broadcast_to(scale, (len(left),))):
                if exchange is None:
                    j.extend((u, v.T))
                    jf.append(s)
                else:
                    k.append((u, v, s*exchange[2]))
        mol, aux = self.opt.mol, self.opt.auxmol
        if k:
            w, g = _weights(self.orbital, self.c, k)
            packed = _pack(w, self.addr, mol.nao, len(self.addr), size=len(w)*len(self.addr))
            packed = packed.reshape(len(w), -1)
            del w
            compressed = cp.empty((len(self.addr), aux.nao))
            for offset, cols, panel in self.panels:
                compressed[:, cols] = packed[offset:].T @ panel.T
            dm = self.u @ g @ self.u.T
            del packed
        else:
            compressed = cp.zeros((len(self.addr), aux.nao))
            dm = cp.zeros((aux.nao, aux.nao))
        if j:
            dm += self._charges(j, jf, compressed)
        # The metric term has the opposite sign. The Rys kernel adds motion
        # of the auxiliary center of each three-center integral to that buffer.
        motion = -cp.asarray(self.metric.energy_ip1_per_atom(dm))
        primary = cp.zeros_like(motion)
        envs = self.opt.int3c2e_envs
        omega, lr, sr = gpu._check_rsh_factors(mol, 0., None, None)
        ptr = lambda a: ct.c_void_p(a.data.ptr)
        err = gpu.libvhf_rys.sum_ejk_int3c2e_ip1(
            ptr(primary), ptr(motion), ptr(compressed), None, 1,
            ct.c_double(omega), ct.c_double(lr), ct.c_double(sr), ct.byref(envs), self.shm,
            len(self.shells)-1, len(self.aux_shells)-1, ptr(self.shells), ptr(self.pairs),
            ptr(self.aux_shells), ptr(self.stride), ptr(self.loc), 0,
            int(mol.nao), len(self.addr), int(aux.nao), int(mol.natm))
        if err:
            raise RuntimeError("GPU4PySCF three-center derivative failed")
        return primary+motion
