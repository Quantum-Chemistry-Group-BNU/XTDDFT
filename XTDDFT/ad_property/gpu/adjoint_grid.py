"""Screened FP64 GGA for the single-GPU molecular response."""

import cupy as cp
import numpy as np
from gpu4pyscf.lib.cupy_helper import add_sparse, contract, take_last2d

from ...grad._backend import gpu_sf_block_loop
from ....utils.hxc_part import alda0_kernel_values


# Each warp covers the same points. First split the AO sum, then assign one
# spin/component to each warp. The last pass reuses the D chi buffer.
_response = r"""
template<bool triplet>
__device__ __forceinline__ void field(const double * __restrict__ ao,
        const double * __restrict__ kernel, double *prod, int n, int g, int batch,
        const double * __restrict__ om, const double * __restrict__ leg,
        const int * __restrict__ mask, double * __restrict__ beta) {
    const int x = threadIdx.x, y = threadIdx.y, p = blockIdx.x * 32 + x;
    const int width = n * g, b = blockIdx.y * width, stride = batch * width;
    __shared__ double partial[8][8][32], w[8][32];
    double d[8] = {};
    if (p < g) {
        double o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (triplet) o[j] = om[j*g+p];
        for (int t = y; t < n; t += 8) {
            int i = t*g+p;
            double a = prod[b+i], l, r, z;
            if (triplet) {
                int q = 2*mask[t];
                l = leg[q];
                r = leg[q+1];
                z = a + l*o[0] + r*o[1];
            } else z = prod[stride+b+i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const double v = ao[j*width+i];
                d[j] += a*v;
                d[4+j] += triplet ? z*v + ao[i]*(l*o[2*j]+r*o[2*j+1]) : z*v;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) partial[j][y][x] = d[j];
    __syncthreads();
    double r = 0.;
    #pragma unroll
    for (int j = 0; j < 8; ++j) r += partial[y][j][x];
    // For a symmetric D, grad(rho) = 2 (grad chi)^T D chi.
    partial[y][0][x] = y%4 ? 2*r : r;
    __syncthreads();
    double f = 0.;
    if (p < g) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            f += partial[j][0][x]*kernel[(8*j+y)*g+p];
    }
    w[y][x] = y%4 ? f : .5*f;
    __syncthreads();
    double f0 = 0., f1 = 0.;
    if (triplet && p < g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            f0 += om[2*j*g+p]*w[4+j][x];
            f1 += om[(2*j+1)*g+p]*w[4+j][x];
        }
    }
    for (int t = y; t < n; t += 8) {
        int i = t*g+p;
        double r0 = 0., r1 = 0.;
        if (p < g) {
            double a = 0., z = 0.;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const double v = ao[j*width+i];
                a += w[j][x]*v;
                z += w[4+j][x]*v;
            }
            if (triplet) {
                prod[i] = a+z;
                r0 = z*om[p] + f0*ao[i];
                r1 = z*om[g+p] + f1*ao[i];
            } else {
                prod[b+i] = a;
                prod[stride+b+i] = z;
            }
        }
        if (triplet) {
            #pragma unroll
            for (int k = 16; k; k >>= 1) {
                r0 += __shfl_down_sync(0xffffffff, r0, k);
                r1 += __shfl_down_sync(0xffffffff, r1, k);
            }
            if (!x) {
                atomicAdd(beta+2*mask[t], r0);
                atomicAdd(beta+2*mask[t]+1, r1);
            }
        }
    }
}
"""
_field = cp.RawKernel(_response + r"""
extern "C" __global__ void response(const double *ao, const double *k, double *prod,
                                   int n, int g, int batch) {
    field<false>(ao, k, prod, n, g, batch, nullptr, nullptr, nullptr, nullptr);
}
""", "response")
_triplet = cp.RawKernel(_response + r"""
extern "C" __global__ void triplet(const double *ao, const double *k, double *prod,
        int n, int g, const double *om, const double *leg, const int *mask, double *beta) {
    field<true>(ao, k, prod, n, g, 1, om, leg, mask, beta);
}
""", "triplet")


_center = cp.ElementwiseKernel(
    "raw float64 ao, raw float64 weights, int32 n, int32 g",
    "float64 scalar, float64 grad, raw float64 deriv", """
    const int size = n*g, j = i%size, b = i/size, p = 4*g*b + i%g;
    const double a = weights[p], x = weights[p+g], y = weights[p+2*g], z = weights[p+3*g];
    const double dx = ao[j+size], dy = ao[j+2*size], dz = ao[j+3*size];
    grad = x*dx + y*dy + z*dz;
    scalar = .5*a*ao[j] + grad;
    const int t = 3*b*size+j;
    deriv[t]        = a*dx + x*ao[j+4*size] + y*ao[j+5*size] + z*ao[j+6*size];
    deriv[t+size]   = a*dy + x*ao[j+5*size] + y*ao[j+7*size] + z*ao[j+8*size];
    deriv[t+2*size] = a*dz + x*ao[j+6*size] + y*ao[j+8*size] + z*ao[j+9*size];
    """, "gga_center")


# For each symmetric D, sum its two differentiated legs directly into the
# AO rows. prod = D chi, gprod = D (sum_j field_j d_j chi).
_rows = cp.RawKernel(r"""
extern "C" __global__ void center_rows(const double * __restrict__ ao,
        const double * __restrict__ field, const double * __restrict__ prod,
        const double * __restrict__ gprod, const int * __restrict__ mask,
        double * __restrict__ out, int n, int g, int count) {
    int x = threadIdx.x, r = blockIdx.x, width = n*g;
    double fx = 0., fy = 0., fz = 0.;
    for (int p = blockIdx.y*blockDim.x+x; p < g; p += blockDim.x*gridDim.y) {
        int i = r*g+p;
        double a = 0., u = 0., v = 0., w = 0.;
        for (int s = 0; s < count; ++s) {
            int t = 4*s*g+p;
            double d = prod[s*width+i];
            a += d*field[t] + gprod[s*width+i];
            u += d*field[t+g];
            v += d*field[t+2*g];
            w += d*field[t+3*g];
        }
        fx += a*ao[i+width]   + u*ao[i+4*width] + v*ao[i+5*width] + w*ao[i+6*width];
        fy += a*ao[i+2*width] + u*ao[i+5*width] + v*ao[i+7*width] + w*ao[i+8*width];
        fz += a*ao[i+3*width] + u*ao[i+6*width] + v*ao[i+8*width] + w*ao[i+9*width];
    }
    #pragma unroll
    for (int k = 16; k; k >>= 1) {
        fx += __shfl_down_sync(0xffffffff, fx, k);
        fy += __shfl_down_sync(0xffffffff, fy, k);
        fz += __shfl_down_sync(0xffffffff, fz, k);
    }
    if (x%32 == 0) {
        int j = 3*mask[r];
        atomicAdd(out+j, -2*fx);
        atomicAdd(out+j+1, -2*fy);
        atomicAdd(out+j+2, -2*fz);
    }
}
""", "center_rows")


def center_sum(xc, density, rows):
    """The single-RHS path puts all center terms in the reference potential."""
    if xc.shape[1] == 0:  # Transition and T potentials only carry the value.
        return 0.
    if xc.shape != (1, 3, density.shape[-1]):
        raise ValueError("Expected the contracted GGA center rows")
    force = xc[0].T.get()
    return np.asarray([force[block].sum(axis=0) for block in rows])


def _project(out, ao, mask, field, *, value=True):
    """One-sided AO derivatives. Only the value gets its transpose here."""
    n, g = ao.shape[1:]
    field = cp.ascontiguousarray(field.reshape(-1, 4, g))
    b = len(field)
    v, w = cp.empty((2, b*n, g))
    d = cp.empty((3*b*n, g))
    _center(ao, field, n, g, v, w, d)
    if value:
        m = (v @ ao[0].T).reshape(b, n, n)
        add_sparse(out[0], m+m.swapaxes(1, 2), mask)
    grad = (d @ ao[0].T).reshape(b, 3, n, n)
    grad += (ao[1:4].reshape(3*n, g) @ w.T).reshape(3, n, b, n).transpose(2, 0, 1, 3)
    add_sparse(out[1:].reshape(-1, *out.shape[-2:]), -grad.swapaxes(0, 1).reshape(-1, n, n), mask)


def _density(ao, mask, d):
    n, g = ao.shape[1:]
    x = take_last2d(d, mask).reshape(-1, n) @ ao[0]
    rho = contract("big,jig->bjg", x.reshape(-1, n, g), ao[:4])
    rho[:, 1:] *= 2
    return rho


def _value(out, ao, mask, field):
    n, g = ao.shape[1:]
    field = field.reshape(-1, 4, g).copy()
    field[:, 0] *= .5
    scaled = contract("bxg,xig->big", field, ao[:4])
    v = (scaled.reshape(-1, g) @ ao[0].T).reshape(-1, n, n)
    add_sparse(out, v+v.swapaxes(1, 2), mask)


class GGA:
    """Hold only one SCF geometry. All masks are in physical AO order."""
    def __init__(self, mf, coeff, occ, *, derivative=False, third=False, orbital=None, diagonal=None):
        ni, grids, self.n = mf._numint, mf.grids, mf.mol.nao
        self.diagonal = diagonal
        if ni.gdftopt is None or ni.gdftopt.mol is not mf.mol:
            ni.build(mf.mol, grids.coords)
        opt = ni.gdftopt
        indices = opt.sort_orbitals(cp.arange(self.n, dtype=cp.int32), axis=[0])
        mol = opt._sorted_mol
        self.blocks = []
        self.rho = cp.empty((2, 4, grids.size))
        start = 0
        # Keep the response block partition for all three contractions.
        for ao, mask, weight, _ in gpu_sf_block_loop(ni, mol, grids, self.n, 1+int(derivative)):
            sl = slice(start, start+len(weight))
            mask = indices[mask]
            for s, c in enumerate(coeff[:, mask]):
                self.rho[s, :, sl] = ni.eval_rho2(mol, ao[:4], c, occ[s], None, "GGA")
            if len(mask):
                self.blocks.append((sl, mask, ao.copy(order="C")))
            start = sl.stop
        if start != grids.size:
            raise ValueError("Incomplete GGA quadrature")
        xc = ni.eval_xc_eff(mf.xc, self.rho, deriv=3 if third else 2, xctype="GGA", spin=1)
        v, f = xc[1:3]
        if third:
            self.third = xc[3].reshape(8, 8, 8, -1)
        self.v = v * grids.weights
        self.k = [cp.ascontiguousarray(f[..., sl] * grids.weights[sl]) for sl, _, _ in self.blocks]
        self.nbytes = self.rho.nbytes + self.v.nbytes + sum(
            a.nbytes+m.nbytes+k.nbytes for (_, m, a), k in zip(self.blocks, self.k))
        if third:
            self.nbytes += self.third.nbytes
        if orbital is not None and orbital.open.shape[1] == 2:
            self.open = orbital.open
            self.om = [cp.ascontiguousarray(orbital.c[m, -2:].T @ ao[:4])
                       for _, m, ao in self.blocks]
            self.nbytes += sum(a.nbytes for a in self.om)

    def _triplet(self, a, b):
        # D_beta - D_alpha = L O^T + O L^T. The ROKS orbital derivative
        # uses V_alpha + V_beta on closed rows and V_alpha on open rows.
        leg = cp.ascontiguousarray((b-a) @ self.open)
        total = cp.zeros_like(a, order="C")
        rows = cp.zeros((self.n, 2))
        for (_, mask, ao), k, om in zip(self.blocks, self.k, self.om):
            n, g = ao.shape[1:]
            if 4*n*g >= 2**31 or mask.dtype != cp.int32:
                raise OverflowError("Invalid triplet GGA panel indexing")
            buf = take_last2d(a, mask) @ ao[0]
            _triplet(((g+31)//32,), (32, 8), (ao, k, buf, np.int32(n), np.int32(g),
                                               om, leg, mask, rows))
            add_sparse(total, buf @ ao[0].T, mask)
        beta = self.open @ rows.T
        return cp.stack((total+total.T-beta, beta))

    def apply(self, dm):
        """Full two-spin response, or its occupied projection for a single ROKS Z."""
        if dm.ndim not in (3, 4) or dm.shape[0] != 2 or dm.shape[-2:] != (self.n, self.n) or dm.dtype != cp.float64:
            raise ValueError("Expected two spin channels of real FP64 AO densities")
        d = cp.ascontiguousarray(dm.reshape(-1, self.n, self.n))
        batch = len(d)//2
        if batch == 1 and hasattr(self, "om"):
            return self._triplet(*d).reshape(dm.shape)
        v = cp.zeros_like(d)
        for (_, mask, ao), k in zip(self.blocks, self.k):
            n, g = ao.shape[1:]
            if 2*batch*n*g >= 2**31:
                raise OverflowError("GGA panel exceeds 32-bit indexing")
            buf = take_last2d(d, mask).reshape(-1, n) @ ao[0]
            _field(((g+31)//32, batch), (32, 8), (ao, k, buf, np.int32(n), np.int32(g), np.int32(batch)))
            add_sparse(v, (buf @ ao[0].T).reshape(len(d), n, n), mask)
        return (v + v.swapaxes(1, 2)).reshape(dm.shape)

    def _mixed(self, mf, left, right, adjoint, sc):
        n, count = self.n, len(adjoint)
        channels = 2 if sc else 1
        # A diagonal VJP usually supplies the very same transition on both legs.
        same = count == 1 and cp.array_equal(left, right)
        dm = left.reshape(channels, n, n) if same else cp.stack((left, right)).reshape(-1, n, n)
        nt = len(dm)
        dm = cp.concatenate(((dm+dm.swapaxes(1, 2))*.5, adjoint.reshape(-1, n, n)))
        direct = self.diagonal is not None
        if not sc:
            sf = cp.stack(alda0_kernel_values(mf._numint, mf.xc, self.rho[:, 0], "GGA",
                                             with_kxc=True, array_api=cp))
        if direct:
            # A diagonal derivative pairs the left field twice with the right
            # transition. NAC pairs each field with the opposite transition.
            self.t = adjoint[0]
            trans = dm[:nt]
            self.trans = (2*trans[-channels:] if self.diagonal or same else
                          cp.concatenate((trans[channels:], trans[:channels])))
            self.potential = cp.zeros((1, 4, n))
            out = cp.zeros((1, nt+2, n, n))
        else:
            if not sc:
                potential = cp.zeros((4, 2, n, n))
            out = cp.zeros((4, nt+2 if sc else nt, n, n))
            ft = cp.zeros((4, 2*count, n, n))
        self.pending = []
        for (sl, mask, ao), k in zip(self.blocks, self.k):
            g = ao.shape[2]
            rho = _density(ao, mask, dm)
            r = (rho if sc else rho[nt:]).reshape(-1, 8, g)
            f = contract("big,ijg->bjg", r, k.reshape(8, 8, g))
            total = f[-count:]
            weight = mf.grids.weights[sl]
            if sc:
                l, h = r[0], r[0 if same else 1]
                third = self.third[..., sl]
                pairs = ((l, l), (h, h), (l, h)) if count == 3 else ((l, h),)
                for y, (a, b) in zip(total, pairs):
                    extra = contract("ig,ikg->kg", a, contract("jg,ijkg->ikg", b, third))*weight
                    y += extra
                field = f[:-count].reshape(nt, 4, g)
            else:
                l, h = rho[0, 0], rho[0 if same else 1, 0]
                products = cp.stack((l*l, h*h, l*h)) if count == 3 else (l*h)[None]
                shift = products[:, None] * (weight * sf[1:, sl])
                total[:, ::4] += shift
                if direct:
                    extra = cp.zeros((8, g))
                    extra[::4] = shift[0]
                    field = cp.zeros((nt, 4, g))
                    field[:, 0] = rho[:nt, 0]*(weight*sf[0, sl])
            if direct:
                self.pending.append((extra.reshape(2, 4, g), field[:len(self.trans)]))
                _value(out[0], ao, mask, cp.concatenate((field, total.reshape(2, 4, g))))
                continue
            if sc:
                _project(out, ao, mask, cp.concatenate((field, self.v[..., sl])))
            else:
                # ALDA0 has no gradients of the transverse density.
                m = len(mask)
                scaled = (rho[:nt, 0]*(weight*sf[0, sl]))[:, None] * ao[0]
                v = (ao[:4].reshape(-1, g) @ scaled.reshape(-1, g).T).reshape(4, m, nt, m)
                v[1:] *= -1
                add_sparse(out.reshape(-1, n, n), v.swapaxes(1, 2).reshape(-1, m, m), mask)
                _project(potential, ao, mask, self.v[..., sl])
            # Only the value enters the orbital VJP. Delay the center derivative
            # until the relaxed density is known, then project f[T+Z]+k[L,R] once.
            self.pending.append(total)
            _value(ft[0], ao, mask, total)
        blocks = out.swapaxes(0, 1)
        fl = blocks[:channels]
        fr = fl if same else blocks[channels:nt]
        if direct:
            return (fl, fr), blocks[None, -2:], self.potential
        self.potential = blocks[-2:] if sc else potential.swapaxes(0, 1)
        return (fl, fr), ft.swapaxes(0, 1).reshape(count, 2, 4, n, n), self.potential

    def conserving(self, mf, coeff, occ, left, right, t, xctype, cache, *, diagonal_dms):
        return self._mixed(mf, left, right, cp.stack((*diagonal_dms, t)), True)

    def transverse(self, td, coeff, occ, left, right, xctype, cache, *, parallel, adjoint_dms):
        (fl, fr), ft, _ = self._mixed(td.mf, left, right, adjoint_dms, False)
        return fl[0], fr[0], ft

    def _pending_blocks(self):
        if not len(self.blocks) == len(self.k) == len(self.pending):
            raise ValueError("Incomplete grid derivatives")
        return zip(self.blocks, self.k, self.pending)

    def _centers(self, coeff, occ, z):
        reference = (coeff*occ[:, None, :]) @ coeff.swapaxes(1, 2)
        densities = cp.concatenate((reference, self.t+z, self.trans))
        count = len(densities)
        rows = cp.zeros((self.n, 3))
        for (sl, mask, ao), k, (extra, trans) in self._pending_blocks():
            n, g = ao.shape[1:]
            if 10*n*g >= 2**31 or mask.dtype != cp.int32:
                raise OverflowError("Invalid GGA derivative panel indexing")
            d = take_last2d(densities, mask)
            x = (d.reshape(-1, n) @ ao[0]).reshape(count, n, g)
            rho = contract("big,jig->bjg", x[2:4], ao[:4])
            rho[:, 1:] *= 2
            f = contract("ig,ijg->jg", rho.reshape(8, g), k.reshape(8, 8, g))
            f = f.reshape(2, 4, g) + extra
            # The ground-state contribution is present only in a gradient.
            v = self.v[..., sl]
            if self.diagonal:
                f += v
            field = cp.ascontiguousarray(cp.concatenate((f, v, trans)))
            y = d @ contract("bxg,xig->big", field[:, 1:], ao[1:4])
            _rows((n, 8), (128,), (ao, field, x, y, mask, rows, np.int32(n),
                                     np.int32(g), np.int32(count)))
        self.potential[0, 1:] = rows.T
        del self.pending, self.t, self.trans

    def relaxed(self, td, coeff, occ, z, cache, with_vxc):
        if self.diagonal is not None:
            self._centers(coeff, occ, z[0])
            # The caller adds only slots 1: of this array to the T potential.
            return z[:, :, None], self.potential if with_vxc else None
        n = self.n
        out = cp.zeros((4, 2*len(z), n, n))
        dm = cp.ascontiguousarray(z.reshape(-1, n, n))
        for (_, mask, ao), k, t in self._pending_blocks():
            g = ao.shape[2]
            r = _density(ao, mask, dm).reshape(-1, 8, g)
            f = contract("big,ijg->bjg", r, k.reshape(8, 8, g))
            _project(out, ao, mask, t+f, value=False)
        del self.pending
        return out.swapaxes(0, 1).reshape(len(z), 2, 4, n, n), self.potential if with_vxc else None
