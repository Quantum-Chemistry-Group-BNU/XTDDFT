"""Cholesky response solves in the original matrix storage."""

import cupy as cp
import numpy as np
from cupy_backends.cuda.libs import cublas, cusolver

from ....utils.ad_tools import blocks, check_residual


def max_skew(x):
    return max(float(cp.max(cp.abs(x[s] - x.T[s]))) for s in blocks(len(x), 512))


class Factor:
    """cuSOLVER writes the upper triangle of a C-order symmetric matrix."""

    def __init__(self, a):
        n = len(a)
        if not a.flags.c_contiguous or a.shape != (n, n) or a.dtype != cp.float64:
            raise RuntimeError("Cholesky requires a square, C-contiguous float64 matrix")
        self.a = a
        self.handle = h = cp.cuda.device.get_cusolver_handle()
        self.lower = l = cublas.CUBLAS_FILL_MODE_LOWER
        ip = cp.empty(1, cp.int32)
        count = cusolver.dpotrf_bufferSize(h, l, n, a.data.ptr, n)
        work = cp.empty(count)
        cusolver.dpotrf(h, l, n, a.data.ptr, n, work.data.ptr, count, ip.data.ptr)
        if int(ip[0]):
            raise ArithmeticError(f"Nonpositive response pivot {int(ip[0])}")

    def __call__(self, rhs):
        out = cp.array(rhs, dtype=cp.float64, order="C", copy=True)
        n = len(self.a)
        if out.ndim != 2 or out.shape[-1] != n:
            raise RuntimeError(f"Expected a batch of length-{n} right-hand sides")
        ip = cp.empty(1, cp.int32)
        cusolver.dpotrs(
            self.handle,
            self.lower,
            n,
            len(out),
            self.a.data.ptr,
            n,
            out.data.ptr,
            n,
            ip.data.ptr,
        )
        if int(ip[0]):
            raise ArithmeticError(f"Response solve failed at {int(ip[0])}")
        return out

    def packed(self):
        """Keep just the Cholesky panels for the subsequent one- or two-row adjoints."""
        from cupyx.scipy.linalg import solve_triangular

        n = len(self.a)
        data = Panels(n, [(None, n)])
        data.put(self.a)

        def solve(rhs):
            out = rhs.copy()
            for i, a in data.data.items():
                j = i + len(a)
                out[:, i:j] = solve_triangular(a[:, : len(a)], out[:, i:j].T, trans="T").T
                if j < n:
                    out[:, j:] -= out[:, i:j] @ a[:, len(a) :]
            for i, a in reversed(data.data.items()):
                j = i + len(a)
                if j < n:
                    out[:, i:j] -= out[:, j:] @ a[:, len(a) :].T
                out[:, i:j] = solve_triangular(a[:, : len(a)], out[:, i:j].T).T
            return out

        return solve


ONE = np.array(1.0)


def addmm(out, x, y):
    """out += x @ y with strided FP64 views, including truncated row panels."""
    m, n = out.shape
    k = x.shape[1]
    if x.shape != (m, k) or y.shape != (k, n):
        raise RuntimeError(f"Incompatible matrix product {x.shape} @ {y.shape} for {out.shape}")
    if out.strides[1] != 8 or not (out.dtype == x.dtype == y.dtype == cp.float64):
        raise RuntimeError("DGEMM requires float64 inputs and contiguous output rows")

    def arg(t):
        if t.strides[1] == 8:
            return cublas.CUBLAS_OP_N, t.data.ptr, t.strides[0] // 8
        if t.strides[0] != 8:
            raise RuntimeError("Expected unit stride in one DGEMM input dimension")
        return cublas.CUBLAS_OP_T, t.data.ptr, t.strides[1] // 8

    ta, a, lda = arg(y)
    tb, b, ldb = arg(x)
    cublas.dgemm(
        cp.cuda.device.get_cublas_handle(),
        ta,
        tb,
        n,
        m,
        k,
        ONE.ctypes.data,
        a,
        lda,
        b,
        ldb,
        ONE.ctypes.data,
        out.data.ptr,
        out.strides[0] // 8,
    )


class Panels:
    """Upper block triangle with each spin sector starting on a panel boundary."""

    width = 1024

    def __init__(self, dim, counts, tail=None):
        self.n = dim
        self.data = {}
        off = 0
        for _, m in counts:
            end = min(off + m, dim)
            for i in range(off, end, self.width):
                if off and tail is not None:
                    self.data[i] = tail.data[i - off]
                else:
                    self.data[i] = cp.zeros((min(end - i, self.width), dim - i))
            off = end
        if off != dim:
            raise RuntimeError("Spin sectors do not cover the response matrix")
        self.written = 0

    def put(self, rows, add=False):
        start = self.written
        self.written += len(rows)
        for i, block in self.data.items():
            end = i + len(block)
            lo, hi = max(start, i), min(self.written, end)
            if lo < hi:
                target = block[lo - i : hi - i]
                source = rows[lo - start : hi - start, i:]
                if add:
                    target += source
                else:
                    target[:] = source

    def apply(self, x):
        if self.written != self.n:
            raise RuntimeError("Incomplete TDA response matrix")
        y = cp.zeros(x.shape)
        for i, block in self.data.items():
            j = i + len(block)
            addmm(y[:, i:], x[:, i:j], block)
            if j < self.n:
                addmm(y[:, i:j], x[:, j:], block[:, len(block) :].T)
        return y

    def skew(self):
        return max(max_skew(a[:, : len(a)]) for a in self.data.values())

    def solve(self, x, shifts, rhs, tol):
        """Jacobi-PCG for all nuclear directions, orthogonal to the two selected roots."""

        def remove(y):
            return y - (y @ x.T) @ x

        diag = cp.concatenate([a.diagonal() for a in self.data.values()])
        scale = 1.0 / cp.maximum(diag - shifts, 0.005)
        y = cp.zeros_like(rhs)
        residual = remove(rhs)
        p, prev = None, None
        for i in range(320):
            z = remove(residual * scale)
            rz = (residual * z).sum(1, keepdims=True)
            if p is None:
                p = z
            else:
                p = z + (rz / cp.maximum(prev, 1.0e-80)) * p
            q = remove(self.apply(p) - shifts * p)
            alpha = rz / cp.maximum((q * p).sum(1, keepdims=True), 1.0e-80)
            y += alpha * p
            residual -= alpha * q
            prev = rz
            if i % 4 == 3 and float(cp.max(cp.abs(residual))) < tol:
                break
        y = remove(y)
        err = remove(self.apply(y) - shifts * y - rhs)
        check_residual(err, 5 * tol, "projected TDA solve")
        return y


def refine(a, initial, w):
    """Ritz correction of the two converged roots in the projected TDA space."""
    if float(cp.diff(w).min()) <= 1.0e-7:
        raise ValueError("Nonisolated target root")

    def ritz(z):
        x = cp.linalg.qr(z.T, mode="reduced")[0].T.copy()
        ax = a.apply(x)
        e, v = cp.linalg.eigh(x @ ax.T)
        return e, v.T @ x, v.T @ ax

    e, x, ax = ritz(initial)
    check_residual(e - w, 1e-7, "Davidson excitation energies")
    x = x[:2]
    rhs = e[:2, None] * x - ax[:2]
    dx = a.solve(x, e[:2, None], rhs, 2e-14)
    e, x, ax = ritz(x + dx)
    check_residual(ax - e[:, None] * x, 1e-10, "AX residual")
    overlap = (x * initial[:2]).sum(1)
    check_residual(abs(overlap) - 1, 1e-6, "Davidson root tracking")
    return e, cp.sign(overlap)[:, None] * x


def amplitudes(a, x, e, ax):
    """Restore the coupling to the partner analytically after the projected solve."""
    v = ax.reshape(-1, a.n)
    shifts = cp.tile(e, len(ax))[:, None]
    inner = v @ x.T
    y = a.solve(x, shifts, -v, 2.0e-13)
    check_residual(y @ x.T, 1.0e-9, "CP-TDA parallel transport")
    dx = y.reshape(ax.shape)
    for i in range(2):
        j = 1 - i
        dx[:, i] += (inner[i::2, j] / (e[i] - e[j]))[:, None] * x[j]
        err = a.apply(dx[:, i]) - e[i] * dx[:, i] + ax[:, i] - inner[i::2, i, None] * x[i]
        check_residual(err, 1.0e-9, "CP-TDA residual")
    return dx
