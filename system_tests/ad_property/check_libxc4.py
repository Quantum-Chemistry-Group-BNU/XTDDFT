"""Verify raw and transformed fourth derivatives on a CUDA device."""

import os
from time import perf_counter

import cupy as cp
import numpy as np
from gpu4pyscf.dft import libxc as gpu
from gpu4pyscf.dft import libxc4
from gpu4pyscf.dft import numint as gpu_ni
from pyscf.dft import libxc, numint

# ===== Input =====
functionals = (
    "LDA,VWN",
    "PBE0",
    "PBE",
    "BLYP",
    "B3LYP",
    "CAM-B3LYP",
    "M06-2X",
    "TPSS",
    "TPSSh",
    "SCAN",
    "0.5*PBE+0.25*LDA,VWN",
)
point = np.array([[0.56, 0.40, -0.22, 0.15, 0.68], [0.34, 0.25, -0.08, 0.16, 0.41]])
# =================

print(os.environ["CUDA_VISIBLE_DEVICES"], cp.cuda.runtime.getDeviceProperties(0)["name"])
print("CUDA", libxc4._lib.xc_version_string(), libxc4._lib._name, gpu.__file__)
print("CPU oracle", libxc.libxc_version())
assert cp.cuda.runtime.getDeviceCount() == 1
cpu, cuda = numint.NumInt(), gpu_ni.NumInt()
rng = np.random.default_rng(2026)
tested = 0
start = perf_counter()
for xc in functionals:
    nf = {"LDA": 1, "GGA": 4, "MGGA": 5}[libxc.xc_type(xc)]
    for spin in (0, 1):
        r = point[: spin + 1, :nf, None] * rng.uniform(0.92, 1.08, (spin + 1, nf, 33))
        if not spin:
            r = r[0]
        data = cp.asarray(r)
        actual = cuda.eval_xc_eff(xc, data, deriv=4, spin=spin)
        density_only = libxc4.evaluate(xc, data, 4, spin=spin, density_only=True)
        ref = cpu.eval_xc_eff(xc, r, deriv=4, spin=spin)
        assert len(actual) == len(ref) == 5
        errors = []
        for k, (a, b) in enumerate(zip(actual, ref)):
            assert isinstance(a, cp.ndarray) and a.shape == b.shape and a.dtype == np.float64
            first = (slice(None), slice(1)) if spin else (slice(1),)
            cp.testing.assert_allclose(density_only[k], a[first * k], rtol=1e-12, atol=1e-13)
            diff = abs(a.get() - b)
            errors.append(float(np.max(diff / (1 + abs(b)))))
            if not errors[-1] < 1e-8:
                print("MISMATCH", xc, spin, k, errors[-1], np.unravel_index(np.argmax(diff), a.shape))
        print(f" {xc:24s} spin {spin}  max abs/(1+|ref|)", *(f"{err:.3e}" for err in errors))
        assert np.isfinite(errors).all() and max(errors) < 1e-8, (xc, spin, errors)
        assert float(cp.max(abs(actual[4]))) > 0
        tested += 1
density = cp.asarray(point[:, 0].copy())[None, :]
direct = gpu.XCfun(1, "polarized").compute(density, do_exc=False, do_vxc=False, do_lxc=True)
assert set(direct) == {"v4rho4"}
print("raw lda", direct["v4rho4"])
np.testing.assert_allclose(
    direct["v4rho4"].get().T,
    libxc.eval_xc1("LDA_X", density.get().T, spin=1, deriv=4)[-5:],
    rtol=1e-12,
    atol=1e-13,
)
try:
    cuda.eval_xc_eff("R2SCAN", cp.asarray(point[:, :, None]), deriv=4, spin=1)
except NotImplementedError as exc:
    print("Unsupported order explicitly rejected", exc)
else:
    raise AssertionError("Expected R2SCAN to stop below fourth order")
print("PASS CUDA Lxc", tested, "cases", perf_counter() - start, "s")
