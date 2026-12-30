"""Cross-geometry overlaps of molecular restricted TDA states.

Let C, O and V denote the closed-shell, singly occupied and virtual orbital
spaces of the high-spin reference ``|0>``.  For two geometries L and R the AO
overlap is converted to the MO basis as::

    M = C_L^dagger S^{LR} C_R,    M_{pq} = <phi_p^L | phi_q^R>.

The many-electron states are expanded in Slater determinants::

    |Psi_I> = sum_D A_{DI} |D>.

``basis.py`` builds the expansion from tensor-coupled excitation operators.
The inter-geometry overlap is then::

    W_{IJ} = sum_{D,F} (A^L_{DI})^* <D^L | F^R> A^R_{FJ},
    <D^L | F^R> = det M[D_alpha,F_alpha] det M[D_beta,F_beta].

``determinant.py`` performs the determinant contraction without enumerating
the full determinant space.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import zip_longest

import numpy as np
from pyscf import gto

from ...XTDDFT.base import _is_pbc_mf
from ...XTDDFT.sf_tda_up import SF_TDA_up
from ...XTDDFT.xsf_tda_down import XSF_TDA_down
from ...XTDDFT.xtda import XTDA
from ..backend import _asnumpy, get_array_module
from ..ri_response import memory_error
from .basis import (
    _occupied_orbitals,
    sf_tda_up_configurations,
    xsf_tda_down_configurations,
    xtda_configurations,
)
from .determinant import determinant_overlap, grouped_overlap


def _configurations(model, nc, no, nv, finite_spin):
    nocc = nc + no
    nmo = nocc + nv
    core = range(nc)
    opened = range(nc, nocc)
    virtual = range(nocc, nmo)

    # Alpha spin orbitals occupy bits [0, nocc), beta spin orbitals occupy
    # bits [nmo, nmo + nc) in the high-spin reference.
    reference = ((1 << nocc) - 1) | (((1 << nc) - 1) << nmo)

    if model is XTDA:
        configs = xtda_configurations(reference, nmo, core, opened, virtual)
    elif model is SF_TDA_up:
        configs = sf_tda_up_configurations(reference, nmo, core, virtual)
    else:
        configs = xsf_tda_down_configurations(
            reference, nmo, core, opened, virtual, finite_spin=finite_spin)
    return reference, configs


def _model(td):
    for model in (XTDA, SF_TDA_up, XSF_TDA_down):
        if isinstance(td, model):
            return model, int(td.nc), int(td.no), int(td.nv), getattr(td, "SA", 0) > 0
    raise NotImplementedError("Unsupported overlap model")


def _vectors(td, xp, dtype):
    """Restore the full traceless open-open block before applying spin weights."""
    _, nc, no, nv, _ = _model(td)
    vectors = xp.asarray(_asnumpy(td.v) if xp is np else td.v, dtype=dtype)
    if isinstance(td, XSF_TDA_down):
        if td.SA > 0 and (not td.re or no < 2):
            raise ValueError(
                "Finite-spin XSF overlap requires remove=True "
                "and at least two open shells"
            )
        expected_rows = (nc + no) * (no + nv) - int(td.re)
        if vectors.shape[0] != expected_rows:
            raise ValueError("XSF overlap requires the full excitation space")
        if td.re:
            split = nc * nv + nc * no + no * nv
            projector = _asnumpy(td.vects) if xp is np else xp.asarray(td.vects)
            vectors = xp.vstack((vectors[:split], projector @ vectors[split:]))
    return vectors


def _determinants(td, dtype):
    """V3 reference expansion for the unaccelerated path and direct minors."""
    reference, configs = _configurations(*_model(td))
    vectors = _vectors(td, np, dtype)
    first_root = int(isinstance(td, XTDA))
    nstates = vectors.shape[1] + first_root
    coefficients = defaultdict(lambda: np.zeros(nstates, dtype=dtype))
    if first_root:
        coefficients[reference][0] = 1.0

    # Each config is the determinant expansion of one spin-adapted basis
    # function.  Its weights multiply the corresponding solver amplitude
    # vector ``vectors[row]`` and are accumulated for all roots.
    for row, config in enumerate(configs):
        for det, weight in config.items():
            if weight:
                coefficients[det][first_root:] += weight * vectors[row]
    return coefficients


@lru_cache(maxsize=8)
def _layout(model, nc, no, nv, finite_spin):
    """Group amplitudes by occupied holes, using one representative virtual."""
    # V is empty in the reference. Moving a particle within V crosses no
    # occupied orbital, so its phase and spin weights are constant across V.
    n = nc + no
    mask = (1 << n) - 1
    _, configs = _configurations(model, nc, no, 1, finite_spin)
    groups = [defaultdict(list) for _ in range(3)]  # occupied, alpha V, beta V
    if model is XTDA:
        # The reference has every alpha orbital and only the closed beta orbitals.
        beta_holes = mask ^ ((1 << nc) - 1)
        groups[0][0, beta_holes] = []
    virtual_bits = (1 << n) | (1 << (2*n+1))
    row = 0
    for config in configs:
        width = nv if next(iter(config)) & virtual_bits else 1
        for det, weight in config.items():
            alpha, beta = det & ((1 << (n+1))-1), det >> (n+1)
            group = (alpha >> n) + 2*(beta >> n)
            holes = mask ^ (alpha & mask), mask ^ (beta & mask)
            if weight and (not group or nv):
                groups[group][holes].append((row, weight))
        row += width

    # Virtual projections fill one hole. Multiple terms can reach the same
    # occupied determinant, including ones absent from the original expansion.
    positions = {holes: i for i, holes in enumerate(groups[0])}
    scatter = []
    for spin, patterns in enumerate(groups[1:]):
        terms = []
        for index, holes in enumerate(patterns):
            for p in _occupied_orbitals(holes[spin]):
                filled = list(holes)
                filled[spin] ^= 1 << p
                target = positions.setdefault(tuple(filled), len(positions))
                above = (mask ^ holes[spin]) >> (p+1)
                terms.append((index, p, target, (-1)**bin(above).count("1")))
        scatter.append(np.asarray(terms, dtype=int).reshape(-1, 4).T)

    # A determinant can receive both singlet and triplet contributions.
    layers = []
    for group in groups:
        contributions = []
        for layer in zip_longest(*group.values(), fillvalue=(0, 0.)):
            starts, weights = zip(*layer)
            contributions.append((np.asarray(starts), np.asarray(weights)))
        layers.append(contributions)
    patterns = tuple(positions), tuple(groups[1]), tuple(groups[2])
    return row, patterns, layers, scatter


def _grouped(td, xp, dtype):
    """Cache only geometry-local coefficients, never a cross-geometry projection."""
    key = _model(td)
    vectors = _vectors(td, xp, dtype)
    cache = getattr(td, "_overlap_cache", None)
    if cache is not None:
        previous, saved, blocks = cache
        if (previous == key and saved.dtype == dtype and get_array_module(saved) is xp
                and (xp is np or saved.device == vectors.device)
                and xp.array_equal(saved, vectors)):
            return blocks

    rows, patterns, layers, scatter = _layout(*key)
    if len(vectors) != rows:
        raise ValueError("Overlap requires the full excitation space")
    offset = int(isinstance(td, XTDA))
    roots = vectors.shape[1] + offset
    arrays = []
    for spin, (holes, contributions) in enumerate(zip(patterns, layers)):
        width = td.nv if spin else 1
        block = xp.zeros((len(holes), width, roots), dtype=dtype)
        for starts, weights in contributions:
            idx = xp.asarray(starts)[:, None] + xp.arange(width)
            block[:len(starts), :, offset:] += xp.asarray(weights)[:, None, None] * vectors[idx]
        arrays.append(block)
    if offset:
        arrays[0][0, 0, 0] = 1
    blocks = patterns, arrays, scatter
    td._overlap_cache = key, vectors.copy(), blocks
    return blocks


def _ordered_mos(td, xp):
    """Return MO coefficients ordered as C | O | V (occupations 2, 1, 0)."""
    occupations = _asnumpy(td.mf.mo_occ)
    coeff = td.mf.mo_coeff
    coeff = _asnumpy(coeff) if xp is np else xp.asarray(coeff)
    if td.accelerate and np.all(occupations[:-1] >= occupations[1:]):
        return coeff
    return coeff[:, np.argsort(-occupations, kind="stable")]


def wavefunction_overlap(left, right, *, ao_overlap=None):
    """Return the raw overlap matrix, with reference state 0 on both axes.

    Rows belong to the states of ``left`` and columns to the states of
    ``right``.  Root order and phase are retained.  Spin-flip and spin-
    conserving models must not be mixed.
    """
    if type(left) is not type(right) or not isinstance(
        left, (XTDA, XSF_TDA_down, SF_TDA_up)
    ):
        raise NotImplementedError(
            "Use two solutions of the same restricted model"
        )
    if (left.nc, left.no) != (right.nc, right.no):
        raise ValueError(
            "The two references must have the same closed and open shell counts"
        )
    if any(
        _is_pbc_mf(td.mf) or td.mf.mo_coeff.ndim != 2
        for td in (left, right)
    ):
        raise NotImplementedError(
            "Overlap requires molecular restricted references"
        )
    if left.v is None or right.v is None:
        raise RuntimeError("Run td.kernel() before calculating overlaps")

    # S^{LR} connects anchored AO bases; M is the corresponding MO overlap.
    if ao_overlap is None:
        ao_overlap = gto.intor_cross("int1e_ovlp", left.mf.mol, right.mf.mol)
    nocc = left.nc + left.no
    dtype = np.result_type(np.float64, left.v.dtype, right.v.dtype,
                           left.mf.mo_coeff.dtype, right.mf.mo_coeff.dtype)
    block = None
    if left.accelerate and right.accelerate:
        xp = get_array_module(left.v, right.v)
        try:
            mo_overlap = _ordered_mos(left, xp).conj().T @ xp.asarray(ao_overlap) @ _ordered_mos(right, xp)
            block = grouped_overlap(xp, mo_overlap.astype(dtype, copy=False), nocc,
                                    _grouped(left, xp, dtype), _grouped(right, xp, dtype))
        except (MemoryError, RuntimeError) as err:
            if not memory_error(err):
                raise
            left._overlap_cache = right._overlap_cache = None
    if block is None:
        # Recompute on the host for V3, including its direct near-singular path.
        mo_overlap = _ordered_mos(left, np).conj().T @ ao_overlap @ _ordered_mos(right, np)
        block = determinant_overlap(
            mo_overlap.astype(dtype, copy=False), nocc,
            _determinants(left, dtype), _determinants(right, dtype),
        )
    if isinstance(left, XTDA):
        return block

    # Spin-flip roots differ by one beta electron from the high-spin
    # reference, so their overlap with the reference is identically zero.
    nstates_left = block.shape[0] + 1
    nstates_right = block.shape[1] + 1
    overlap = np.zeros(
        (nstates_left, nstates_right), dtype=dtype
    )
    occupied = _asnumpy(mo_overlap[:nocc, :nocc])
    overlap[0, 0] = np.linalg.det(occupied) * np.linalg.det(occupied[:left.nc, :left.nc])
    overlap[1:, 1:] = block
    return overlap
