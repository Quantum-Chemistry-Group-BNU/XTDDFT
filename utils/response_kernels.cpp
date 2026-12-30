// Molecular FP64 kernels for XTDA, UTDA, SF-TDA-up and XSF-TDA-down.
// Python owns the FP64 arrays. C, O and V denote closed, open and virtual orbitals.
// xtda/xtda_fock project the spin-conserving response. All four methods use
// pair_response for exchange. The last section contains CPU-only grid and RI code.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cublas_v2.h>
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
inline void check(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(int(rc)));
}
#else
extern "C" void dgemm_(const char *, const char *, int *, int *, int *, double *, double *, int *,
                       double *, int *, double *, double *, int *);
extern "C" void dspmv_(const char *, int *, double *, double *, double *, int *, double *, double *,
                       int *);
#endif

// Row-major view. A zero batch stride broadcasts one matrix over every trial.
struct Mat {
    double *p;
    int ld;
    long long stride = 0;
    bool trans = false;
    Mat T() const { return {p, ld, stride, !trans}; }
};

struct Blas {
#ifdef __CUDACC__
    cublasHandle_t h;
    cudaStream_t stream;
    Blas(void *handle, void *s)
        : h(static_cast<cublasHandle_t>(handle)), stream(static_cast<cudaStream_t>(s)) {
        cudaStream_t previous;
        check(cublasGetStream(h, &previous));
        if (previous != stream) check(cublasSetStream(h, stream));
        cublasPointerMode_t mode;
        check(cublasGetPointerMode(h, &mode));
        if (mode != CUBLAS_POINTER_MODE_HOST) throw std::runtime_error("Expected host BLAS scalars");
    }
#else
    Blas(void *, void *) {}
#endif
    void gemm(int m, int n, int k, Mat a, Mat b, Mat c, double alpha = 1, double beta = 0,
              int batch = 1) {
        // Column-major BLAS computes C^T = B^T A^T.
#ifdef __CUDACC__
        auto tb = b.trans ? CUBLAS_OP_T : CUBLAS_OP_N;
        auto ta = a.trans ? CUBLAS_OP_T : CUBLAS_OP_N;
        if (batch == 1)
            check(cublasDgemm(h, tb, ta, n, m, k, &alpha, b.p, b.ld, a.p, a.ld, &beta, c.p, c.ld));
        else
            check(cublasDgemmStridedBatched(h, tb, ta, n, m, k, &alpha, b.p, b.ld, b.stride, a.p, a.ld,
                                            a.stride, &beta, c.p, c.ld, c.stride, batch));
#else
        for (int i = 0; i < batch; ++i)
            dgemm_(b.trans ? "T" : "N", a.trans ? "T" : "N", &n, &m, &k, &alpha, b.p + i * b.stride,
                   &b.ld, a.p + i * a.stride, &a.ld, &beta, c.p + i * c.stride, &c.ld);
#endif
    }
};

template <class F> const char *guard(F f) {
    try {
        f();
        return nullptr;
    } catch (const std::exception &e) {
        static thread_local std::string error;
        error = e.what();
        return error.c_str();
    }
}

#ifdef __CUDACC__
#define DEVICE __device__
template <class F> __global__ void kernel(int count, F f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) f(i);
}
template <class F> void each(Blas &blas, int count, F f) {
    kernel<<<(count + 255LL) / 256, 256, 0, blas.stream>>>(count, f);
    check(cudaGetLastError());
}
#else
#define DEVICE
template <class F> void each(Blas &, int count, F f) {
    for (int i = 0; i < count; ++i) f(i);
}
#endif

// Retain the six-slot timing ABI. Only Delta A is timed inside the response.
using Clock = std::chrono::steady_clock;
static thread_local bool profiling = false;
static thread_local double delta_seconds = 0.;

extern "C" void xtda_profile(double *out) {
    profiling = !out;
    if (out) {
        std::fill_n(out, 6, 0.);
        out[0] = delta_seconds;
    } else {
        delta_seconds = 0.;
    }
}

// The eigensolver owns the norms. No device synchronization here.
extern "C" int xtda_norm_syncs() { return 0; }

// A trial contains alpha(CO,V) followed by beta(C,OV), with virtual index fastest.
void response(Blas &blas, int nao, int c, int o, int v, int batch, double **p, bool project) {
    double *coeff = p[0], *fock = p[1], *delta = p[2], *x = p[3], *mo_a = p[4], *mo_b = p[5];
    double *ao = p[6], *y = p[7], *work = p[8];
    int m = c + o + v, na = (c + o) * v, dim = na + c * (o + v);
    for (int s = 0; s < 2; ++s) {
        int occ = s ? c : c + o, vir = m - occ, off = s ? na : 0;
        if (!occ || !vir) continue;
        Mat z{x + off, vir, dim}, out{y + off, vir, dim};
        if (ao) {
            Mat co{coeff, m}, cv{coeff + occ, m};
            Mat tmp{s ? mo_b : mo_a, occ, 1LL * nao * occ};
            Mat dm{ao + 1LL * s * batch * nao * nao, nao, 1LL * nao * nao};
            if (!project) {
                blas.gemm(nao, occ, vir, cv, z.T(), tmp, 1, 0, batch);
                blas.gemm(nao, nao, occ, tmp, co.T(), dm, 1, 0, batch);
                continue;
            }
            blas.gemm(nao, occ, nao, dm, co, tmp, 1, 0, batch);
            blas.gemm(occ, vir, nao, tmp.T(), cv, out, 1, 0, batch);
        }
        double *f = fock + 1LL * s * m * m;
        Mat foo{f, m}, fvv{f + occ * (m + 1LL), m};
        blas.gemm(occ, vir, vir, z, fvv.T(), out, 1, ao ? 1 : 0, batch);
        blas.gemm(occ, vir, occ, foo, z, out, -1, 1, batch);
    }
    if (!project || !delta) return;

    Clock::time_point start;
    if (profiling) start = Clock::now();
    int cv = c * v, count = batch * cv;
    Mat cc{delta, m}, vv{delta + (c + o) * (m + 1LL), m};
    for (int s = 0; s < 2; ++s) {
        Mat z{x + (s ? na + o : 0), s ? o + v : v, dim};
        Mat virt{work + 2LL * s * count, v, cv}, core{virt.p + count, v, cv};
        blas.gemm(c, v, v, z, vv.T(), virt, 1, 0, batch);
        blas.gemm(c, v, c, cc, z, core, 1, 0, batch);
    }
    // High-spin ROKS: o = 2S. The negative cross term couples only C -> V.
    double q = std::sqrt(1 + 2.0 / o), a = .5 * (1 - q + 1.0 / o), b = .5 * (-1 + q + 1.0 / o),
           ab = .5 / o;
    each(blas, count, [=] DEVICE(int i) {
        int j = i % cv, row = i / cv * dim;
        double va = work[i], ca = work[i + count], vb = work[i + 2LL * count],
               cb = work[i + 3LL * count];
        y[row + j] += a * va + b * ca - ab * (vb + cb);
        y[row + na + j + (j / v + 1) * o] += b * vb + a * cb - ab * (va + ca);
    });
    if (profiling) delta_seconds += std::chrono::duration<double>(Clock::now() - start).count();
}

extern "C" const char *xtda(void *h, void *stream, int nao, int c, int o, int v, int batch, double **p,
                            int project) {
    return guard([&] {
        Blas blas(h, stream);
        response(blas, nao, c, o, v, batch, p, project);
    });
}

// J/K and XC can both be added directly in MO space without allocating AO matrices.
extern "C" const char *xtda_fock(void *h, void *stream, int c, int o, int v, int batch, double **p) {
    return xtda(h, stream, 0, c, o, v, batch, p, 1);
}

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif
HOST_DEVICE inline int triangle(int i, int j) {
    return i >= j ? int(1LL * i * (i + 1) / 2 + j) : int(1LL * j * (j + 1) / 2 + i);
}

// The weight table uses CV, CO, OV and OO in that order. Each source/target
// pair combines bare exchange and the unscaled HF spin correction.
#ifdef __CUDACC__
__global__ void spin_exchange(int ni, int na, int core, int open, int batch, const double *eri,
                              const double *weights, const double *x, double *y) {
    int ia = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    int n = ni * na, start = blockIdx.y * 4;
    if (ia >= n) return;
    int i = ia / na, a = ia % na, ab = triangle(na - 1, na - 1) + 1;
    const double *scale = weights + 4 * (2 * (i >= core) + (a < open));
    double sum[4] = {};
    for (int j = 0; j < ni; ++j) {
        const double *g = eri + size_t(triangle(i, j)) * ab;
        for (int b = lane; b < na; b += 32) {
            double k = g[triangle(a, b)] * scale[2 * (j >= core) + (b < open)];
#pragma unroll
            for (int t = 0; t < 4; ++t)
                if (start + t < batch) sum[t] += k * x[(start + t) * n + j * na + b];
        }
    }
    for (int t = 0; t < 4 && start + t < batch; ++t) {
        for (int d = 16; d; d /= 2) sum[t] += __shfl_down_sync(0xffffffff, sum[t], d);
        if (lane == 0) y[(start + t) * n + ia] = sum[t];
    }
}
#endif

extern "C" const char *pair_response([[maybe_unused]] void *stream, int ni, int na, int core, int open,
                                     int batch, [[maybe_unused]] int workers, double **p) {
    return guard([&] {
#ifdef __CUDACC__
        dim3 grid((1LL * ni * na + 7) / 8, (batch + 3) / 4);
        spin_exchange<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(ni, na, core, open, batch,
                                                                           p[0], p[1], p[2], p[3]);
        check(cudaGetLastError());
#else
        int ab = triangle(na - 1, na - 1) + 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1) schedule(static)
#endif
        for (int r = 0; r < batch * ni; ++r) {
            int i = r % ni, inc = 1;
            double *dest = p[3] + r * na;
            double *row = p[4] + r * na;
            std::fill_n(dest, na, 0.);
            for (int j = 0; j < ni; ++j) {
                double *g = p[0] + size_t(triangle(i, j)) * ab, *x = p[2] + (r - i + j) * na;
                double one = 1., zero = 0.;
                dspmv_("U", &na, &one, g, x, &inc, &zero, row, &inc);
                for (int a = 0; a < na; ++a) {
                    double *w = p[1] + 4 * (2 * (i >= core) + (a < open)) + 2 * (j >= core);
                    // Correct only the open-shell columns of the symmetric BLAS product.
                    double z = 0.;
                    if (w[0] != w[1])
                        for (int b = 0; b < open; ++b) z += g[triangle(a, b)] * x[b];
                    dest[a] += w[0] * row[a] + (w[1] - w[0]) * z;
                }
            }
        }
#endif
    });
}

#ifndef __CUDACC__
#ifdef _OPENMP
#include <omp.h>
#endif

// dE/dB contains both orientations of each nonsymmetric transition density.
extern "C" void df_weights(int n, int aux, [[maybe_unused]] int workers, double **p) {
    const size_t stride = size_t(n) * n;
    Mat u{p[0], n}, v{p[1], n};
    Blas blas(nullptr, nullptr);
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1) schedule(static)
#endif
    for (int a = 0; a < aux; ++a) {
        int slot = 0;
#ifdef _OPENMP
        slot = omp_get_thread_num();
#endif
        Mat t{p[2] + a * stride, n}, w{p[3] + a * stride, n}, tmp{p[4] + slot * stride, n};
        blas.gemm(n, n, n, u, t, tmp);
        blas.gemm(n, n, n, tmp, v.T(), w, 1, 1);
        blas.gemm(n, n, n, u.T(), t, tmp);
        blas.gemm(n, n, n, tmp, v, w, 1, 1);
    }
}

// Both spins share (ij|ab). A packed PySCF lower triangle is BLAS upper by columns.
extern "C" void mo_exchange(int c, int o, int v, int batch, double scale, [[maybe_unused]] int workers,
                            double **p) {
    int occ = c + o, vir = o + v, split = occ * v, dim = split + c * vir;
    size_t ab = size_t(vir) * (vir + 1) / 2;
    double *alpha = p[3];
    for (int t = 0; t < batch; ++t) {
        double *x = p[1] + t * dim, *y = p[2] + t * dim;
        for (int i = 0; i < occ; ++i) {
            std::fill_n(alpha + i * vir, o, 0.);
            std::copy_n(x + i * v, v, alpha + i * vir + o);
        }
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1) schedule(static)
#endif
        for (int r = 0; r < occ + c; ++r) {
            bool beta = r >= occ;
            int i = beta ? r - occ : r, slot = 0, inc = 1;
#ifdef _OPENMP
            slot = omp_get_thread_num();
#endif
            double *z = beta ? x + split : alpha, *row = alpha + size_t(occ + slot) * vir;
            for (int j = 0; j < (beta ? c : occ); ++j) {
                size_t k = std::max(i, j), ij = k * (k + 1) / 2 + std::min(i, j);
                double add = j ? 1. : 0.;
                dspmv_("U", &vir, &scale, p[0] + ij * ab, z + j * vir, &inc, &add, row, &inc);
            }
            double *dest = y + (beta ? split + i * vir : i * v);
            for (int a = 0; a < (beta ? vir : v); ++a) dest[a] += row[a + (beta ? 0 : o)];
        }
    }
}

// Orbital panels hold either values only or values plus their three derivatives.
// Different workers accumulate disjoint grid blocks and reduce in a fixed order.
template <int Spins, int Components, bool Unrestricted = false>
static const char *mo_grid(int c, int o, int v, int batch, int blocks, int points, int workers,
                           double **p) {
    return guard([&] {
        Blas blas(nullptr, nullptr);
        constexpr int fields = Spins * Components;
        int m = c + o + v, split = (c + o) * v, dim = split + c * (o + v), width = Components * points;
        int stride = dim + (c + o + 2 * Spins) * width;
        for (int t = 0; t < batch; ++t) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1) schedule(static)
#endif
            for (int w = 0; w < workers; ++w) {
                double *out = p[4] + size_t(w) * stride, *rho = out + dim;
                double *field = rho + Spins * width, *u = field + Spins * width;
                std::fill_n(out, dim, 0.);
                for (int b = w; b < blocks; b += workers) {
                    double *panel = p[0] + size_t(b) * (Unrestricted ? 2 : 1) * m * width;
                    std::fill_n(rho, 2 * Spins * width, 0.);
                    for (int s = 0; s < Spins; ++s) {
                        double *mo = panel + (Unrestricted ? s * m * width : 0);
                        int occ = s ? c : c + o, vir = m - occ;
                        Mat x{p[2] + size_t(t) * dim + (s ? split : 0), vir};
                        blas.gemm(occ, width, vir, x, {mo + occ * width, width}, {u, width});
                        double *r = rho + s * width;
                        for (int i = 0; i < occ; ++i) {
                            double *a = mo + i * width, *z = u + i * width;
                            for (int g = 0; g < points; ++g) r[g] += a[g] * z[g];
                            for (int d = points; d < width; d += points)
                                for (int g = 0; g < points; ++g)
                                    r[d + g] += a[g] * z[d + g] + a[d + g] * z[g];
                        }
                    }
                    // The LibXC Hessian and weights are fixed throughout the solve.
                    for (int i = 0; i < fields; ++i)
                        for (int j = 0; j < fields; ++j) {
                            double *f = p[1] + (size_t(i * fields + j) * blocks + b) * points;
                            for (int g = 0; g < points; ++g)
                                field[j * points + g] += rho[i * points + g] * f[g];
                        }
                    for (int s = 0; s < Spins; ++s) {
                        double *mo = panel + (Unrestricted ? s * m * width : 0);
                        int occ = s ? c : c + o, vir = m - occ;
                        double *f = field + s * width;
                        for (int i = 0; i < occ; ++i) {
                            double *a = mo + i * width, *z = u + i * width;
                            for (int g = 0; g < points; ++g) z[g] = a[g] * f[g];
                            for (int d = points; d < width; d += points)
                                for (int g = 0; g < points; ++g) {
                                    z[g] += a[d + g] * f[d + g];
                                    z[d + g] = a[g] * f[d + g];
                                }
                        }
                        blas.gemm(occ, vir, width, {u, width}, Mat{mo + occ * width, width}.T(),
                                  {out + (s ? split : 0), vir}, 1, 1);
                    }
                }
            }
            for (int w = 0; w < workers; ++w) {
                double *src = p[4] + size_t(w) * stride;
                for (int i = 0; i < dim; ++i) p[3][size_t(t) * dim + i] += src[i];
            }
        }
    });
}

extern "C" const char *mo_gga(int c, int o, int v, int batch, int blocks, int points, int workers,
                              double **p) {
    return mo_grid<2, 4>(c, o, v, batch, blocks, points, workers, p);
}

extern "C" const char *uks_gga(int c, int o, int v, int batch, int blocks, int points, int workers,
                               double **p) {
    return mo_grid<2, 4, true>(c, o, v, batch, blocks, points, workers, p);
}

extern "C" const char *sf_grid(int occ, int vir, int d, int batch, int blocks, int points, int workers,
                               double **p) {
    if (d == 1) return mo_grid<1, 1>(0, occ, vir, batch, blocks, points, workers, p);
    if (d == 4) return mo_grid<1, 4>(0, occ, vir, batch, blocks, points, workers, p);
    return "Invalid transverse grid dimension";
}

// B[P,i,j] is symmetric. Its (P*i,j) view avoids a full transpose on unpack.
static const char *exchange(int n, int alpha, int beta, int batch, int aux, double **p,
                            [[maybe_unused]] int workers) {
    return guard([&] {
        Blas blas(nullptr, nullptr);
        Mat b{p[2], n}, right{p[3], n};
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if (workers > 1) schedule(static)
#endif
        for (int t = 0; t < 2 * batch; ++t) {
            int s = t / batch, i = t % batch;
            int rank = s ? beta : alpha;
            if (!rank) continue;
            int slot = 0;
#ifdef _OPENMP
            slot = omp_get_thread_num();
#endif
            Mat work{p[4] + 1LL * slot * alpha * aux * n, n};
            Mat left{p[s] + 1LL * i * n * rank, rank};
            Mat k{p[5] + 1LL * t * n * n, n};
            // Work and right both store (occupied, auxiliary, AO).
            blas.gemm(rank, aux * n, n, left.T(), b.T(), {work.p, aux * n});
            blas.gemm(n, n, rank * aux, work.T(), right, k, 1, 1);
        }
    });
}

extern "C" const char *ri_k(int n, int alpha, int beta, int batch, int aux, double **p) {
    return exchange(n, alpha, beta, batch, aux, p, 1);
}

#ifdef _OPENMP
extern "C" const char *ri_k_parallel(int n, int alpha, int beta, int batch, int aux, double **p,
                                     int workers) {
    return exchange(n, alpha, beta, batch, aux, p, workers);
}
#endif
#endif
