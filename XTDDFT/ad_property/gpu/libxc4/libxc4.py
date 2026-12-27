"""CUDA Libxc 7.2.2, separate opaque handles from GPU4PySCF's bundled Libxc."""

import ctypes as C
import os
import weakref
from functools import lru_cache
from itertools import combinations_with_replacement as combos
from itertools import product
from pathlib import Path

import cupy as cp
from pyscf.dft import libxc

_library = Path(__file__).resolve().parents[1] / "lib" / "libxc4.so"
_lib = C.CDLL(os.getenv("XTDDFT_CUDA_XC4") or str(_library))
_lib.xc_version_string.restype = C.c_char_p
DEVICE = 1 << 18
if _lib.xc_version_string() != b"7.2.2" or not _lib.xc_func_info_get_default_flags() & DEVICE:
    raise RuntimeError("Expected Libxc 7.2.2 built with ENABLE_CUDA=ON")
_ptr = C.c_void_p
_lib.xc_func_alloc.restype = _lib.xc_func_get_info.restype = _ptr
for _name in ("xc_lda_new", "xc_gga_new", "xc_mgga_new", "xc_func_end", "xc_func_free"):
    getattr(_lib, _name).restype = None


def _release(handle):
    _lib.xc_func_end(handle)
    _lib.xc_func_free(handle)


class _Functional:
    def __init__(self, number, ns):
        self.handle = h = _ptr(_lib.xc_func_alloc())
        if not h:
            raise MemoryError("xc_func_alloc")
        if _lib.xc_func_init_flags(h, int(number), ns, DEVICE):
            _lib.xc_func_free(h)
            raise ValueError(f"Libxc failed to initialize {number}")
        weakref.finalize(self, _release, h)
        info = _ptr(_lib.xc_func_get_info(h))
        self.flags = _lib.xc_func_info_get_flags(info)
        self.family = {1: "LDA", 128: "LDA", 2: "GGA", 32: "GGA", 4: "MGGA", 64: "MGGA"}[
            _lib.xc_func_info_get_family(info)
        ]
        if not self.flags & DEVICE or self.flags & (1 << 15):
            raise NotImplementedError("Device evaluation without Laplacian required")


@lru_cache(128)
def _functional(device, number, ns):
    return _Functional(number, ns)


@lru_cache(None)
def _layout(family, ns, order):
    # Each output field packs Cartesian products of symmetric spin multi-indices.
    from gpu4pyscf.dft import libxc as gpu

    labels = getattr(gpu, family + "_OUTPUT_LABELS")
    count = {"LDA": 1, "GGA": 2, "MGGA": 4}[family]
    dims = (ns, ns * (ns + 1) // 2, ns, ns)[:count]
    names = ("rho", "sigma", "lapl", "tau")[:count]
    columns, fields, offset = {}, {}, 0
    for k in range(order + 1):
        for groups in combos(range(count), k):
            label = (
                "zk"
                if not k
                else (
                    "v"
                    + (str(k) if k > 1 else "")
                    + "".join(
                        names[i] + (str(groups.count(i)) if groups.count(i) > 1 else "")
                        for i in range(count)
                        if i in groups
                    )
                )
            )
            if labels[len(fields)] != label:
                raise RuntimeError(f"Unexpected Libxc field order at {label}")
            keys = list(product(*(combos(range(d), groups.count(i)) for i, d in enumerate(dims))))
            for j, key in enumerate(keys):
                columns[tuple((i, s) for i, row in enumerate(key) for s in row)] = (offset, len(keys), j)
            fields[label] = (offset, len(keys))
            offset += len(keys)
    return names, dims, fields, columns, offset, len(labels)


def _native(number, ns, inp, order):
    if ns not in (1, 2) or not 0 <= order <= 4:
        raise ValueError("Expected one or two spin channels and orders 0 through 4")
    f = _functional(cp.cuda.Device().id, number, ns)
    required = (1 << (order + 1)) - 1
    if f.flags & required != required:
        raise NotImplementedError(f"Libxc {number} does not support derivative {order}")
    layout = _layout(f.family, ns, order)
    names, dims, fields, _, width, nfields = layout
    ng, rem = divmod(inp["rho"].size, ns)
    if rem or not ng:
        raise ValueError("Invalid density size")
    arrays = []
    for name, dim in zip(names, dims):
        a = inp.get(name)
        if name == "lapl" and a is None:
            a = cp.zeros((ng, ns))
        if a is None or a.size != ng * dim or a.shape not in ((ng * dim,), (ng, dim)):
            raise ValueError(f"Invalid {name} input")
        a = cp.asarray(a, dtype=cp.float64, order="C")
        if a.device.id != cp.cuda.Device().id:
            raise ValueError("Density and Libxc must use the same CUDA device")
        arrays.append(a)
    raw = cp.empty(width * ng, dtype=cp.float64)
    pointers = (_ptr * nfields)(*(raw.data.ptr + off * ng * 8 for off, _ in fields.values()))
    fn = getattr(_lib, "xc_" + f.family.lower() + "_new")
    # Upstream Libxc launches on the legacy default stream.
    stream = cp.cuda.get_current_stream()
    if stream.ptr:
        stream.synchronize()
    fn(f.handle, order, C.c_size_t(ng), *(_ptr(a.data.ptr) for a in arrays), pointers)
    if stream.ptr:
        cp.cuda.Stream.null.synchronize()
    return raw, f.family, layout


def compute(number, ns, inp, requested):
    if not isinstance(inp, dict):
        inp = {"rho": inp}
    raw, _, layout = _native(number, ns, inp, 4)
    ng = inp["rho"].size // ns
    result = {}
    for label, (start, width) in layout[2].items():
        k = 0 if label == "zk" else int(label[1]) if label[1].isdigit() else 1
        if requested[k]:
            result[label] = raw[start * ng : (start + width) * ng].reshape(ng, width)
    return result


def _terms(indices, ns, nf, names):
    """Chain rule, indexed by a Libxc multi-index and factors of ∇ρ."""
    terms = {((), ()): 1}
    for i in indices:
        spin, axis = divmod(i, nf)
        if axis == 0:
            direct = [((0, spin), (), 1)]
        elif axis == 4:
            direct = [((3, spin), (), 1)] if "tau" in names else []
        else:
            # σ_ab = ∇ρ_a · ∇ρ_b.  Its second derivative is generated
            # by differentiating an existing gradient factor below.
            direct = (
                [((1, spin + s), (s * nf + axis,), 1 + int(s == spin)) for s in range(ns)]
                if "sigma" in names
                else []
            )
        nxt = {}
        for (raw, factors), coeff in terms.items():
            for z, dz, scale in direct:
                key = tuple(sorted(raw + (z,))), tuple(sorted(factors + dz))
                nxt[key] = nxt.get(key, 0) + coeff * scale
            if i in factors:
                j = factors.index(i)
                key = raw, factors[:j] + factors[j + 1 :]
                nxt[key] = nxt.get(key, 0) + coeff * factors.count(i)
        terms = nxt
    return terms


@lru_cache(64)
def _plan(device, ns, nf, family, order):
    """Map distinct chain-rule products to symmetric Cartesian derivatives."""
    from cupyx.scipy.sparse import csr_matrix

    names, _, _, columns, _, _ = _layout(family, ns, order)
    slots, expand = {}, []
    for k in range(order + 1):
        for key in product(range(ns * nf), repeat=k):
            expand.append(slots.setdefault(tuple(sorted(key)), len(slots)))
    rows, factors, select, values, ptr = [], {}, [], [], [0]
    for indices in slots:
        for (raw, powers), scale in _terms(indices, ns, nf, names).items():
            rows.append(columns[raw])
            select.append(factors.setdefault(powers, len(factors)))
            values.append(scale)
        ptr.append(len(rows))
    offsets = cp.asarray(rows, dtype=cp.int64)
    expand = cp.asarray(expand, dtype=cp.int32)
    if nf == 1 or order == 0:
        # Only density derivatives, with no sigma chain rule.
        return offsets[expand].T, None
    matrix = csr_matrix(
        (
            cp.asarray(values, dtype=cp.float64),
            cp.arange(len(rows), dtype=cp.int32),
            cp.asarray(ptr, dtype=cp.int32),
        ),
        shape=(len(slots), len(rows)),
    )
    # The last row of the input is a constant one for shorter monomials.
    powers = [row + (ns * nf,) * (order - len(row)) for row in factors]
    return offsets.T, (cp.asarray(powers, dtype=cp.int32), cp.asarray(select, dtype=cp.int32), matrix, expand)


def _transform(raw, x, out, plan, scale, add):
    (start, width, index), chain = plan
    ng = out.shape[1]
    base = (start * ng + index)[:, None]
    # Keep temporary gathers bounded even when the caller supplies a whole grid.
    block = max(1, 2**22 // max(out.shape[0], len(start)))
    for pos in range(0, ng, block):
        end = min(pos + block, ng)
        grid = cp.arange(pos, end)
        terms = raw[base + width[:, None] * grid]
        if chain is not None:
            powers, select, matrix, expand = chain
            features = cp.vstack((x[:, pos:end], cp.ones(end - pos)))
            terms *= features[powers].prod(1)[select]
            terms = (matrix @ terms)[expand]
        target = out[:, pos:end]
        if add:
            target += terms * scale
        else:
            cp.multiply(terms, scale, out=target)


def evaluate(xc, rho, order, spin=None, omega=None, *, density_only=False):
    """Return energy per electron and derivatives in (spin,variable)^k × grid order."""
    if not isinstance(rho, cp.ndarray) or rho.dtype != cp.float64:
        raise TypeError("Require a CuPy float64 density")
    if not 0 <= order <= 4:
        raise ValueError("XC derivative order must be 0 through 4")
    if spin is None:
        spin = int(rho.ndim >= 2 and rho.shape[0] == 2)
    ns, ng = spin + 1, rho.shape[-1]
    if spin not in (0, 1) or not ng:
        raise ValueError("Expected unpolarized or polarized density on nonempty grid")
    xctype = libxc.xc_type(xc)
    nf = {"HF": 1, "LDA": 1, "GGA": 4, "MGGA": 5}[xctype]
    density = rho.reshape(ns, -1, ng)
    if nf == 5 and density.shape[1] == 6:
        density = density[:, [0, 1, 2, 3, 5]]
    if density.shape[1] != nf:
        raise ValueError(f"Invalid {xctype} density layout")
    density = cp.ascontiguousarray(density)
    params, components = libxc.parse_xc(xc)
    if omega or (omega is None and params[2]):
        raise NotImplementedError("Explicit range-separation parameter requires the standard backend")
    inp = {"rho": cp.ascontiguousarray(density[:, 0].T)}
    if nf > 1:
        grad = density[:, 1:4]
        inp["sigma"] = cp.stack([(grad[a] * grad[b]).sum(0) for a, b in combos(range(ns), 2)], axis=1)
    if nf == 5:
        inp["tau"] = cp.ascontiguousarray(density[:, 4].T)
    if density_only:
        nf = 1
    nrow = sum((ns * nf) ** k for k in range(order + 1))
    out = cp.empty((nrow, ng), dtype=cp.float64)
    if not components:
        out.fill(0)
    for j, (number, weight) in enumerate(components):
        raw, family, _ = _native(int(number), ns, inp, order)
        plan = _plan(density.device.id, ns, nf, family, order)
        _transform(raw, density.reshape(-1, ng), out, plan, weight, j != 0)
    shape = (ns, nf) if spin else (nf,)
    ans, start = [], 0
    for k in range(order + 1):
        stop = start + (ns * nf) ** k
        ans.append(out[start:stop].reshape(shape * k + (ng,)))
        start = stop
    return ans
