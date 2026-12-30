"""Contract Slater determinants with at most one electron in the virtual space.

For the MO overlap matrix partitioned into B = C | O and V,

    M = [[A, F],
         [H, T]],

define

    X = H A^{-1},   Y = A^{-1} F,   S = T - H A^{-1} F.

A determinant with at most one virtual electron has a virtual row/column that
can be expanded into B rows/columns by X or Y.  Terms that create a repeated
B row/column vanish; the remaining terms fill occupied holes.  The residual
virtual-virtual overlap is the Schur complement S and contributes only between
virtuals of the same spin.  All-B determinants are then contracted with
Jacobi's complementary-minor identity,

    det A[I^c, J^c]
      = (-1)^(sum(I) + sum(J)) det(A) det(A^{-1}[J, I]).
"""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from ..backend import _asnumpy
from .basis import _occupied_orbitals


# Both accumulation paths switch to direct Slater minors below this threshold.
_MIN_OCCUPIED_SINGULAR_VALUE = 1e-2


def _occupied_and_virtual(ci, nmo, projection, nroots):
    """Fold each virtual into the occupied orbitals and an orthogonal remainder."""
    nv, nocc = projection.shape
    mo_mask = (1 << nmo) - 1
    occupied_mask = (1 << nocc) - 1
    occupied = defaultdict(lambda: np.zeros(nroots, dtype=projection.dtype))
    virtual = tuple(defaultdict(lambda: np.zeros((nv, nroots), dtype=projection.dtype)) for _ in range(2))
    for det, coeff in ci.items():
        spins = det & mo_mask, det >> nmo
        holes = tuple(occupied_mask ^ (spin & occupied_mask) for spin in spins)
        if spins[0] >> nocc:
            a = (spins[0] >> nocc).bit_length() - 1
            virtual[0][holes][a] += coeff
        elif spins[1] >> nocc:
            a = (spins[1] >> nocc).bit_length() - 1
            virtual[1][holes][a] += coeff
        else:
            occupied[holes] += coeff

    for spin, patterns in enumerate(virtual):
        for holes, coeff in patterns.items():
            for p in _occupied_orbitals(holes[spin]):
                filled = list(holes)
                filled[spin] ^= 1 << p
                remaining = (occupied_mask ^ holes[spin]) >> (p + 1)
                sign = 1 - 2 * (bin(remaining).count("1") % 2)
                occupied[tuple(filled)] += sign * (projection[:, p] @ coeff)
    return occupied, *virtual


def _hole_indices(masks):
    return np.array([list(_occupied_orbitals(mask)) for mask in masks], dtype=int)


_cached_holes = lru_cache(maxsize=64)(_hole_indices)


def _occupied_metric(inverse, determinant, left, right, *, small=False):
    metric = np.full((len(left), len(right)), determinant ** 2, dtype=inverse.dtype)
    indices = _cached_holes if small else _hole_indices
    # Jacobi's identity expresses occupied minors through the missing orbitals.
    for left_masks, right_masks in zip(zip(*left), zip(*right)):
        left_holes, right_holes = indices(left_masks), indices(right_masks)
        if left_holes.shape[1]:
            minors = inverse[right_holes[None, :, :, None], left_holes[:, None, None, :]]
            phase = 1 - 2 * ((left_holes.sum(axis=1)[:, None] + right_holes.sum(axis=1)[None, :]) % 2)
            if small and minors.shape[-1] == 1:
                det = minors[..., 0, 0]
            elif small and minors.shape[-1] == 2:
                det = minors[..., 0, 0]*minors[..., 1, 1] - minors[..., 0, 1]*minors[..., 1, 0]
            else:
                det = np.linalg.det(minors)
            metric *= phase * det
    return metric


def _direct_overlap(mo, left, right, result):
    """Use direct minors for an ill-conditioned occupied block."""
    def occupations(det, nmo):
        alpha = det & ((1 << nmo) - 1)
        return list(_occupied_orbitals(alpha)), list(_occupied_orbitals(det >> nmo))

    right_items = list(right.items())
    for start in range(0, len(right_items), 64):
        dets, right_coeff = zip(*right_items[start:start + 64])
        right_coeff = np.stack(right_coeff)
        spin_blocks = zip(*(occupations(det, mo.shape[1]) for det in dets))
        right_alpha, right_beta = (np.array(block, dtype=int) for block in spin_blocks)
        for det, left_coeff in left.items():
            left_alpha, left_beta = (np.array(block, dtype=int) for block in occupations(det, mo.shape[0]))
            metric = np.linalg.det(mo[left_alpha[None, :, None], right_alpha[:, None, :]])
            metric *= np.linalg.det(mo[left_beta[None, :, None], right_beta[:, None, :]])
            result += np.outer(left_coeff.conj(), metric @ right_coeff)
    return result


def determinant_overlap(mo, nocc, left_ci, right_ci):
    """Contract two determinant expansions using the C+O block of the MO overlap."""
    shape = (len(next(iter(left_ci.values()))), len(next(iter(right_ci.values()))))
    result = np.zeros(shape, dtype=mo.dtype)

    occupied_overlap = mo[:nocc, :nocc]
    # Inverse minors can amplify roundoff when the occupied subspaces lose overlap.
    if np.linalg.svd(occupied_overlap, compute_uv=False)[-1] < _MIN_OCCUPIED_SINGULAR_VALUE:
        return _direct_overlap(mo, left_ci, right_ci, result)
    inverse = np.linalg.inv(occupied_overlap)
    determinant = np.linalg.det(occupied_overlap)
    left_projection = mo[nocc:, :nocc] @ inverse
    right_projection = inverse @ mo[:nocc, nocc:]
    # Each determinant contains at most one virtual orbital. Its remainder
    # overlaps only another remainder of equal spin, via this Schur complement.
    virtual_overlap = mo[nocc:, nocc:] - mo[nocc:, :nocc] @ right_projection
    left_parts = _occupied_and_virtual(left_ci, mo.shape[0], left_projection.conj(), shape[0])
    right_parts = _occupied_and_virtual(right_ci, mo.shape[1], right_projection.T, shape[1])

    for spin, (left_block, right_block) in enumerate(zip(left_parts, right_parts)):
        if not left_block or not right_block:
            continue
        right_patterns, right_coeff = list(right_block), np.stack(list(right_block.values()))
        if spin:
            right_coeff = np.einsum("vw,bwj->bvj", virtual_overlap, right_coeff, optimize=True)
        right_flat = right_coeff.reshape(len(right_block), -1)
        left_items = list(left_block.items())
        # Bound the temporary arrays of complementary minors.
        for start in range(0, len(left_items), 32):
            left_patterns, left_coeff = zip(*left_items[start:start + 32])
            metric = _occupied_metric(inverse, determinant, left_patterns, right_patterns)
            paired = (metric @ right_flat).reshape(len(left_coeff), *right_coeff.shape[1:])
            result += np.stack(left_coeff).conj().reshape(-1, shape[0]).T @ paired.reshape(-1, shape[1])
    return result


def _fold(xp, grouped, projection):
    """Only the occupied coefficients depend on the other geometry."""
    patterns, arrays, scatter = grouped
    occupied = _asnumpy(arrays[0][:, 0]).copy()
    for coeff, (rows, holes, target, sign) in zip(arrays[1:], scatter):
        if len(rows):
            values = xp.einsum("iv,ivr->ir", projection[:, holes].T, coeff[rows])
            np.add.at(occupied, target, sign[:, None] * _asnumpy(values))
    return zip(patterns, (xp.asarray(occupied), *arrays[1:]))


def grouped_overlap(xp, mo, nocc, left, right):
    """Contract all virtuals and roots in a hole group together."""
    occupied = _asnumpy(mo[:nocc, :nocc])
    if np.linalg.svd(occupied, compute_uv=False)[-1] < _MIN_OCCUPIED_SINGULAR_VALUE:
        return None
    inverse = np.linalg.inv(occupied)
    determinant = np.linalg.det(occupied)
    inv = xp.asarray(inverse)
    x = mo[nocc:, :nocc] @ inv
    y = inv @ mo[:nocc, nocc:]
    schur = mo[nocc:, nocc:] - mo[nocc:, :nocc] @ y
    lhs = _fold(xp, left, x.conj())
    rhs = _fold(xp, right, y.T)
    nleft, nright = left[1][0].shape[-1], right[1][0].shape[-1]
    result = xp.zeros((nleft, nright), dtype=mo.dtype)
    for (lp, a), (rp, b) in zip(lhs, rhs):
        if not lp or not rp:
            continue
        if b.ndim == 3:
            # Contract the virtual index in one matrix product across all roots.
            virtual = b.transpose(1, 0, 2).reshape(schur.shape[1], -1)
            b = (schur @ virtual).reshape(schur.shape[0], len(rp), nright).transpose(1, 0, 2)
        b = b.reshape(len(rp), -1)
        for start in range(0, len(lp), 128):
            rows = slice(start, start+128)
            metric = _occupied_metric(inverse, determinant, lp[rows], rp, small=True)
            paired = xp.asarray(metric) @ b
            result += a[rows].reshape(-1, nleft).conj().T @ paired.reshape(-1, nright)
    return _asnumpy(result)
