"""Spin-adapted determinant expansions obtained from tensor coupling.

The many-electron basis is generated from a high-spin restricted open-shell
reference ``|0> = |S, S>``, with S = n_open / 2.  A Slater determinant is stored as
an integer bit mask::

    alpha spin orbitals: bits [0, nmo)
    beta  spin orbitals: bits [nmo, 2 * nmo)

The spin-adapted single-excitation tensors acting on spatial orbitals (p, q)
are::

    S^dag_{pq}(0,0) = (p^dag_alpha q_alpha + p^dag_beta q_beta) / sqrt(2)
    T^dag_{pq}(1,+1) = -p^dag_alpha q_beta
    T^dag_{pq}(1, 0) = (p^dag_alpha q_alpha - p^dag_beta q_beta) / sqrt(2)
    T^dag_{pq}(1,-1) = p^dag_beta q_alpha

Here p^dag_sigma creates an electron in spatial orbital p with spin sigma,
and q_tau annihilates one in spatial orbital q with spin tau.  Coupling
T^dag(1) to the reference multiplet ``|S, M>`` gives states of total spin
S_f = S-1, S, S+1.  The expansions
below use the Condon-Shortley CG coefficients and the exact determinant weights
expected by the solver amplitude vectors::

    XTDA:       CV(0) | CO | OV | CV(1)
    SF-TDA-up:  CV
    XSF-TDA-down: CV | CO | OV | OO

Every yielded dictionary maps a determinant bit mask to the coefficient of
that determinant in one orthonormal spin-adapted basis function.
"""

from collections import defaultdict
from itertools import product
from math import sqrt


def _occupied_orbitals(bits):
    """Yield the occupied orbital indices of a bit mask in ascending order."""
    while bits:
        lowest = bits & -bits
        yield lowest.bit_length() - 1
        bits ^= lowest


def _excite(mask, hole, particle):
    """Apply a^dag_particle a_hole to an ordered spin-orbital determinant.

    The determinant is represented by the occupancy mask ``mask``.  The
    excitation removes the electron in spin orbital ``hole`` and creates one
    in ``particle``.  The returned phase is

        (-1)^m,  m = number of occupied spin orbitals strictly between
                     hole and particle.

    The excitation is Pauli-forbidden (returns None) when ``hole`` is empty or
    ``particle`` is occupied.  This is the action of the second-quantized
    operator a^dag_particle a_hole; it is not enough to toggle the two bits.
    """
    if not (mask >> hole) & 1 or (mask >> particle) & 1:
        return None
    start, stop = sorted((hole, particle))
    between = (1 << stop) - (1 << (start + 1))
    parity = bin(mask & between).count("1") % 2
    return mask ^ (1 << hole) ^ (1 << particle), 1 - 2 * parity


def _add_excitation(config, mask, weight, hole, particle):
    """Accumulate weight * a^dag_particle a_hole |mask> into ``config``."""
    excited = _excite(mask, hole, particle)
    if excited is not None:
        new_mask, sign = excited
        config[new_mask] += sign * weight


def _apply_spin_ladder(config, nmo, *, raise_spin):
    """Apply S_+ or S_- to a determinant expansion.

    S_+ = sum_p p^dag_alpha p_beta
    S_- = sum_p p^dag_beta p_alpha

    ``raise_spin=True`` applies S_+ (beta -> alpha); ``False`` applies S_-
    (alpha -> beta).  Orbital p can contribute only when the source spin is
    occupied and the target spin is empty, which is exactly the bit condition
    used below.
    """
    alpha_mask = (1 << nmo) - 1
    result = defaultdict(float)
    for mask, weight in config.items():
        alpha_occupied = mask & alpha_mask
        beta_occupied = (mask >> nmo) & alpha_mask
        if raise_spin:
            movable = beta_occupied & ~alpha_occupied
            hole_offset, particle_offset = nmo, 0
        else:
            movable = alpha_occupied & ~beta_occupied
            hole_offset, particle_offset = 0, nmo
        for orbital in _occupied_orbitals(movable):
            _add_excitation(
                result, mask, weight,
                orbital + hole_offset, orbital + particle_offset,
            )
    return result


def xtda_configurations(reference, nmo, core, opened, virtual):
    """Yield XTDA determinant expansions in the order CV(0), CO, OV, CV(1).

    CV(0)::

        S^dag_{pq}(0,0)|0>
        = (p^dag_alpha q_alpha + p^dag_beta q_beta)|0> / sqrt(2).

    CO and OV are single beta and single alpha excitations, respectively.

    CV(1) is T^dag_{pq}(1) coupled to the reference multiplet with S_f = S.
    For the high-spin component M = S, the Condon-Shortley CG coefficients are::

        A = <1,0; S,S | S,S>     = -sqrt(n / (n + 2))
        B = <1,1; S,S-1 | S,S>   = +sqrt(2 / (n + 2))

    The coupled state is::

        |CV(1)> = A T^dag_{pq}(1,0)|0>
                + B T^dag_{pq}(1,1)|S,S-1>
                = A (p^dag_alpha q_alpha - p^dag_beta q_beta)|0> / sqrt(2)
                - B p^dag_alpha q_beta S_-|0> / sqrt(n).

    The second term is the n-determinant spin-complemented contribution.
    """
    n_open = len(opened)
    sqrt_two = sqrt(2.0)

    # CV(0): singlet-coupled closed-shell excitation.
    for hole, particle in product(core, virtual):
        config = defaultdict(float)
        _add_excitation(
            config, reference, 1.0 / sqrt_two, hole, particle
        )
        _add_excitation(
            config, reference, 1.0 / sqrt_two,
            hole + nmo, particle + nmo,
        )
        yield dict(config)

    # CO: only the beta excitation survives because the alpha open-shell
    # orbital is already occupied in the reference.
    for hole, particle in product(core, opened):
        det, sign = _excite(reference, hole + nmo, particle + nmo)
        yield {det: sign}

    # OV: only the alpha excitation survives because the beta open-shell
    # orbital is empty in the reference.
    for hole, particle in product(opened, virtual):
        det, sign = _excite(reference, hole, particle)
        yield {det: sign}

    # CV(1): spin-coupled triplet excitation with total spin S.
    # At S=0, _so2st stores the M=0 triplet as (beta - alpha)/sqrt(2)
    # and the spin-lowered reference is empty.
    cg_mu0 = -sqrt(n_open / (n_open + 2.0)) if n_open else -1.0
    cg_mu_plus1 = sqrt(2.0 / (n_open + 2.0))
    spin_lowered = _apply_spin_ladder(
        {reference: 1.0}, nmo, raise_spin=False
    )
    for hole, particle in product(core, virtual):
        config = defaultdict(float)

        # T^dag(1,0) = (p^dag_alpha q_alpha - p^dag_beta q_beta) / sqrt(2).
        _add_excitation(
            config, reference, cg_mu0 / sqrt_two, hole, particle
        )
        _add_excitation(
            config, reference, -cg_mu0 / sqrt_two,
            hole + nmo, particle + nmo,
        )

        # T^dag(1,1) = -p^dag_alpha q_beta,
        # |S,S-1> = S_-|0> / sqrt(n).
        for lowered_det, lowered_weight in spin_lowered.items():
            _add_excitation(
                config, lowered_det,
                -cg_mu_plus1 * lowered_weight / sqrt(n_open),
                hole + nmo, particle,
            )
        yield dict(config)


def sf_tda_up_configurations(reference, nmo, core, virtual):
    """Yield SF-TDA-up determinant expansions; only the CV block is present.

    The tensor component is
    T^dag_{pq}(1,+1)|0> = -p^dag_alpha q_beta|0>.
    The solver stores the opposite overall phase, so
    +p^dag_alpha q_beta|0> is used here.
    """
    for hole, particle in product(core, virtual):
        det, sign = _excite(reference, hole + nmo, particle)
        yield {det: sign}


def xsf_tda_down_configurations(
    reference, nmo, core, opened, virtual, *, finite_spin
):
    """Yield XSF-TDA-down determinant expansions in the order CV, CO, OV, OO.

    The finite-spin states are the S_f = S - 1 components of
    T^dag_{pq}(1) coupled to the reference multiplet.  With Condon-Shortley
    coefficients::

        a = <1,-1; S,S   | S-1,S-1> = +sqrt((n-1) / (n+1))
        b = <1, 0; S,S-1 | S-1,S-1> = -sqrt(2(n-1) / (n(n+1)))
        c = <1,+1; S,S-2 | S-1,S-1> = +sqrt(2 / (n(n+1)))

    The unnormalized coupled state for a particle-hole pair (p, q) is::

        |Psi> = a p^dag_beta q_alpha|0>
              + b (p^dag_alpha q_alpha - p^dag_beta q_beta) S_-|0>
                / sqrt(2n)
              - c p^dag_alpha q_beta S_-^2|0> / sqrt(2n(n-1)).

    The CV component has norm 1.  The CO and OV components have norm
    sqrt((n+1)/n), so their weights are multiplied by sqrt(n/(n+1)).
    OO excitations are not projected: after remove=True the solver amplitudes
    already live in the traceless OO subspace, and each OO amplitude multiplies
    a single spin-flip determinant.
    """
    n_open = len(opened)
    if finite_spin and n_open < 2:
        raise ValueError("Finite-spin XSF requires at least two open shells")

    spin_lowered = None
    spin_lowered_sq = None
    if finite_spin:
        spin_lowered = _apply_spin_ladder(
            {reference: 1.0}, nmo, raise_spin=False
        )
        spin_lowered_sq = _apply_spin_ladder(
            spin_lowered, nmo, raise_spin=False
        )

    # CG coefficients of the S_f = S - 1, M = S - 1 component.
    if finite_spin:
        cg_mu_minus1 = sqrt((n_open - 1.0) / (n_open + 1.0))
        cg_mu0 = -sqrt(
            2.0 * (n_open - 1.0) / (n_open * (n_open + 1.0))
        )
        cg_mu_plus1 = sqrt(2.0 / (n_open * (n_open + 1.0)))
        sqrt_2n = sqrt(2.0 * n_open)
        sqrt_2n_n_minus_1 = sqrt(
            2.0 * n_open * (n_open - 1.0)
        )
        co_ov_normalization = sqrt(n_open / (n_open + 1.0))

    for holes, particles in (
        (core, virtual),
        (core, opened),
        (opened, virtual),
        (opened, opened),
    ):
        for hole, particle in product(holes, particles):
            # OO block, or the SA=0 model: one raw spin-flip determinant.
            if not finite_spin or (hole in opened and particle in opened):
                det, sign = _excite(
                    reference, hole, particle + nmo
                )
                yield {det: sign}
                continue

            config = defaultdict(float)

            # T^dag(1,-1) = p^dag_beta q_alpha.
            _add_excitation(
                config, reference, cg_mu_minus1, hole, particle + nmo
            )

            # T^dag(1,0) S_-|0>
            #   = (p^dag_alpha q_alpha - p^dag_beta q_beta) S_-|0>
            #     / sqrt(2n).
            for lowered_det, lowered_weight in spin_lowered.items():
                _add_excitation(
                    config, lowered_det,
                    cg_mu0 * lowered_weight / sqrt_2n,
                    hole, particle,
                )
                _add_excitation(
                    config, lowered_det,
                    -cg_mu0 * lowered_weight / sqrt_2n,
                    hole + nmo, particle + nmo,
                )

            # -p^dag_alpha q_beta S_-^2|0>.
            for lowered_det, lowered_weight in spin_lowered_sq.items():
                _add_excitation(
                    config, lowered_det,
                    -cg_mu_plus1 * lowered_weight
                    / sqrt_2n_n_minus_1,
                    hole + nmo, particle,
                )

            # CV is already normalized; CO and OV require sqrt(n/(n+1)).
            if not (hole in core and particle in virtual):
                config = {
                    det: weight * co_ov_normalization
                    for det, weight in config.items()
                }
            yield dict(config)
