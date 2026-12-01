"""System tests for XTDA state alignment, transition densities, and NACs.

The numerical integration test compares XTDA excitation energies, transition
reduced density matrices, and finite-difference NAC vectors against BDF output
for CH2NH+.
"""

from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = ROOT.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from XTDDFT.XTDDFT.nac.nac import (
    _state_pairs,
    align_amplitudes,
    signed_permutation,
)


def test_alignment_reorders_and_phases_roots():
    reference = np.eye(3)
    displaced = reference[:, [2, 0, 1]] * np.array([-1.0, 1.0, -1.0])

    np.testing.assert_allclose(align_amplitudes(reference, displaced), reference)


def test_ambiguous_alignment_fails():
    with pytest.raises(ValueError, match="signed permutation"):
        signed_permutation(np.full((2, 2), 0.75), "state")


@pytest.mark.parametrize("pairs", [[], [0, 1.0], [-1, 0], [0, 0], [[0, 1, 2]]])
def test_state_pair_validation(pairs):
    with pytest.raises(ValueError):
        _state_pairs(pairs)


def test_one_pair_is_normalized_to_a_matrix():
    np.testing.assert_array_equal(_state_pairs((0, 1)), [[0, 1]])


def test_xsf_transition_density_uses_physical_excited_state_labels():
    from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

    method = object.__new__(XSF_TDA_down)
    method.type_u = False
    method.nstates = 2
    method.v = np.zeros((1, 2))
    calls = []
    method._transition_density_matrix_r = (
        lambda state_f, state_i: calls.append((state_f, state_i)) or np.eye(1)
    )

    np.testing.assert_array_equal(method.transition_density_matrix(2, 1), np.eye(1))
    assert calls == [(1, 0)]
    with pytest.raises(ValueError, match='starting at 1'):
        method.transition_density_matrix(0, 1)


def test_xsf_oo_transition_density_uses_hole_index_order():
    """Check the OO hole term against direct one-electron determinant action."""
    from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

    method = object.__new__(XSF_TDA_down)
    method.nc = method.nv = 0
    method.no = 3
    method.type_u = False
    method.re = False
    method.SA = 3
    method.ground_s = 1.5
    method.nstates = 2
    method.v = np.zeros((9, 2))
    method.v[3, 0] = 1.0  # final OO amplitude: particle 0, hole 1
    method.v[6, 1] = 1.0  # initial OO amplitude: particle 0, hole 2

    expected = np.zeros((3, 3))
    expected[2, 1] = -1.0
    np.testing.assert_array_equal(method.transition_density_matrix(1, 2), expected)

    operator = np.arange(27.0).reshape(3, 3, 3)
    method._dipole_mo_integrals = lambda: (operator, None)
    expected_dipole = np.einsum("xpq,pq->x", operator, expected)
    np.testing.assert_array_equal(method.transition_dipole_matrix()[0, 1], expected_dipole)


def test_xsf_oo_block_nto_preserves_hole_particle_direction():
    """A traceless Q[hole O0, particle O1] must export that same direction."""
    from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

    method = object.__new__(XSF_TDA_down)
    method.nc, method.no, method.nv = 1, 2, 1
    method.type_u, method.re = False, True
    method.nstates = 1
    method.v = np.zeros((8, 1), dtype=complex)
    method.v[6, 0] = 0.6 + 0.8j  # projected OO off-diagonal: hole O0 -> particle O1

    block = method.block_nto(state=0, nroots=1)["OO"]
    np.testing.assert_allclose(abs(block["holes"][:, 0]), [0, 1, 0, 0])
    np.testing.assert_allclose(abs(block["particles"][:, 0]), [0, 0, 1, 0])
    np.testing.assert_allclose(block["singular_values"], [1])
    np.testing.assert_allclose(block["weights"], [1])
    np.testing.assert_allclose(block["block_weight"], 1)
    np.testing.assert_allclose(block["trace_overlap"], [0])
    reconstructed = (block["particles"] * block["singular_values"]) @ block["holes"].conj().T
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 1] = method.v[6, 0]
    np.testing.assert_allclose(reconstructed, expected, atol=1e-14)


@pytest.mark.parametrize("sa", [0, 1, 2, 3])
def test_xsf_co_oo_transition_density_uses_creation_annihilation_order(sa):
    """For S=1, E_ui|OO_uu-OO_tt>/sqrt(2) = -|CO_ui>."""
    from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

    method = object.__new__(XSF_TDA_down)
    method.nc, method.no, method.nv = 1, 2, 1
    method.type_u, method.re, method.SA = False, sa > 0, sa
    method.ground_s, method.nstates = 1.0, 2
    method.v = np.zeros((8 if sa else 9, 2), dtype=complex)
    co_phase, oo_phase = 1j, 0.6 + 0.8j
    method.v[1, 0] = co_phase
    if sa:
        method.v[5, 1] = oo_phase  # first projected OO diagonal basis vector
    else:
        method.v[5, 1], method.v[8, 1] = oo_phase / np.sqrt(2), -oo_phase / np.sqrt(2)

    expected = np.zeros((4, 4), dtype=complex)
    expected[1, 0] = -co_phase.conjugate() * oo_phase / (1 if sa else np.sqrt(2))
    gamma = method.transition_density_matrix(1, 2)
    np.testing.assert_allclose(gamma, expected, atol=1e-14)
    np.testing.assert_allclose(method.transition_density_matrix(2, 1), expected.conj().T, atol=1e-14)
    orbital_derivative = np.zeros((4, 4))
    orbital_derivative[1, 0], orbital_derivative[0, 1] = 1, -1
    np.testing.assert_allclose(np.einsum("pq,pq->", gamma, orbital_derivative), expected[1, 0])


@pytest.mark.parametrize("oo_diagonal, expected_value", [(0, -1 / np.sqrt(2)), (1, 1 / np.sqrt(2))])
def test_xsf_co_oo_trace_term_uses_same_direction(oo_diagonal, expected_value):
    """Raw OO diagonals test the nonzero rho term against S=1 CSFs."""
    from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down

    method = object.__new__(XSF_TDA_down)
    method.nc, method.no, method.nv = 1, 2, 0
    method.type_u, method.re, method.SA = False, False, 3
    method.ground_s, method.nstates = 1.0, 2
    method.v = np.zeros((6, 2))
    method.v[0, 0] = 1
    method.v[2 + 3 * oo_diagonal, 1] = 1
    expected = np.zeros((3, 3))
    expected[1, 0] = expected_value
    np.testing.assert_allclose(method.transition_density_matrix(1, 2), expected, atol=1e-14)
    np.testing.assert_allclose(method.transition_density_matrix(2, 1), expected.T, atol=1e-14)


def test_sf_up_hole_transition_uses_bra_ket_index_order(monkeypatch):
    """Check the beta-hole term in the SF-TDA-UP transition properties."""
    from types import SimpleNamespace

    from XTDDFT.XTDDFT import sf_tda_up

    method = object.__new__(sf_tda_up.SF_TDA_up)
    method.nc = 2
    method.nv = 1
    method.nstates = 2
    method.v = np.eye(2)
    method.mf = object()
    method.ctx = SimpleNamespace(
        mo_coeff=np.stack([np.eye(3), np.eye(3)]),
        viridx_a=np.array([2]),
        occidx_b=np.array([0, 1]),
    )

    expected = np.zeros((6, 6))
    expected[4, 3] = -1.0
    np.testing.assert_array_equal(method.transition_density_matrix(1, 2), expected)
    np.testing.assert_array_equal(method.transition_density_matrix(2, 1), expected.T)
    np.testing.assert_array_equal(method.transition_density_matrix(0, 1), np.zeros((6, 6)))
    np.testing.assert_array_equal(method.transition_density_matrix(1, 0), np.zeros((6, 6)))
    default = method.transition_density_matrix()
    assert default[2, 2] == 1 and default[3, 3] == -1
    singular_values, holes, particles = method.nto(1, 2)
    np.testing.assert_allclose((particles * singular_values) @ holes.T, expected)
    with pytest.raises(ValueError, match="physical state 0"):
        method.transition_density_matrix(None, 1)
    with pytest.raises(ValueError, match="at least one"):
        method.transition_density_matrix(0, 0)
    with pytest.raises(IndexError, match="out of range"):
        method.transition_density_matrix(0, 3)

    operator = np.arange(27.0).reshape(3, 3, 3)
    monkeypatch.setattr(sf_tda_up, "_as_cpu_mf", lambda mf: mf)
    monkeypatch.setattr(sf_tda_up, "_as_cpu_ctx", lambda mf, ctx: ctx)
    monkeypatch.setattr(sf_tda_up, "_molecular_dipole_integrals", lambda mf: operator)
    expected_dipole = np.einsum("xpq,pq->x", operator, expected[3:, 3:])
    np.testing.assert_array_equal(method.transition_dipole_matrix()[0, 1], expected_dipole)


# BDF reference: CH2NH_XTDA_itrans0_resp.out, HF/def2-SVP, raw NACMEs.
# Both BDF and the Python API use physical labels: S0 is the ground state.
REFERENCE_DATA = Path(__file__).with_name('CH2NH_XTDA_reference.npz')
CH2NH_GEOMETRY = '''
C -2.91400807 -0.55823559  0.03052752
H -2.37721823 -1.66302155  0.09965968
H -3.96527633 -0.77226144 -0.33224522
N -2.34030191  0.59563094  0.25221390
H -2.80790566  1.54696657  0.05511270
'''
PHYSICAL_STATE_PAIRS = tuple(
    (state_i, state_j)
    for state_i in range(7)
    for state_j in range(state_i + 1, 7)
)


def _load_bdf_ch2nh_reference():
    reference = np.load(REFERENCE_DATA)
    pairs = [tuple(pair) for pair in reference['nac_state_pairs']]
    assert pairs == list(PHYSICAL_STATE_PAIRS)
    nac = reference['nac_raw_bohr']
    assert nac.shape == (len(PHYSICAL_STATE_PAIRS), 5, 3)
    return reference['excitation_energies_hartree'], nac



@pytest.mark.slow
def test_ch2nh_hf_def2svp_nac_matches_bdf():
    """Compare XTDA energies/TDMs and all S0-S6 NAC pairs with BDF."""
    from pyscf import dft, gto, lib

    from XTDDFT.XTDDFT.xtda import XTDA
    from XTDDFT.utils.backend import set_backend

    set_backend('cpu')
    lib.num_threads(2)
    reference_energies, reference_nac = _load_bdf_ch2nh_reference()

    mol = gto.M(
        atom=CH2NH_GEOMETRY,
        basis='def2-svp',
        unit='Angstrom',
        charge=1,
        spin=1,
        symmetry=False,
        verbose=0,
    )
    mf = dft.ROKS(mol, xc='HF')
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged

    td = XTDA(mf, davidson=True, davidson_backend='cpu', so2st=False)
    td.kernel(nstates=10)
    assert np.all(td.converged)
    energy_error = np.abs(np.asarray(td.e)[:6] - reference_energies)
    print(
        f"BDF excitation energies: 6 states; "
        f"max |error| = {energy_error.max():.3e} hartree"
    )
    np.testing.assert_allclose(
        np.asarray(td.e)[:6], reference_energies, rtol=0.0, atol=2e-7
    )

    np.testing.assert_allclose(
        td.transition_density_matrix(0, 1),
        td.transition_density_matrix(1, 0).conj().T,
    )

    reference_data = np.load(REFERENCE_DATA)
    tdm_pairs = [tuple(pair) for pair in reference_data['tdm_state_pairs']]
    calculated_tdm = np.asarray(
        [td.transition_density_matrix(state_i, state_j) for state_i, state_j in tdm_pairs]
    )
    reference_tdm = reference_data['tdm_alpha_plus_beta']
    # BDF and PySCF may choose different signs for individual MOs.  A MO
    # phase change transforms gamma as D @ gamma @ D, so absolute entries are
    # invariant and are the appropriate cross-program comparison here.
    tdm_error = np.abs(np.abs(calculated_tdm) - np.abs(reference_tdm))
    print(
        f"BDF transition RDMs: {len(tdm_pairs)} excited-state pairs, "
        f"matrix shape {calculated_tdm.shape[1:]}; "
        f"max |absolute-entry error| = {tdm_error.max():.3e}"
    )
    np.testing.assert_allclose(
        np.abs(calculated_tdm),
        np.abs(reference_tdm),
        rtol=0.0,
        atol=1.0e-5,
    )

    result = td.nac_method(pairs=PHYSICAL_STATE_PAIRS, step=1e-4).kernel()
    calculated_nac = np.array([result[pair] for pair in PHYSICAL_STATE_PAIRS])

    # Each electronic eigenvector has an arbitrary global sign.  Align one sign
    # per state pair before comparing the complete 5-atom Cartesian vector.
    pair_phase = np.where(
        np.einsum('kax,kax->k', calculated_nac, reference_nac) < 0.0,
        -1.0,
        1.0,
    )
    phase_aligned_reference = reference_nac * pair_phase[:, None, None]
    nac_error = np.abs(calculated_nac - phase_aligned_reference)
    ground_pairs = np.array([state_i == 0 for state_i, _ in PHYSICAL_STATE_PAIRS])
    print(
        f"BDF raw NACMEs: {len(PHYSICAL_STATE_PAIRS)} state pairs, "
        f"{calculated_nac.size} Cartesian components"
    )
    print(
        f"ground-excited max |error| = {nac_error[ground_pairs].max():.3e} bohr^-1"
    )
    print(
        f"excited-excited max |error| = "
        f"{nac_error[~ground_pairs].max():.3e} bohr^-1"
    )
    np.testing.assert_allclose(
        calculated_nac,
        phase_aligned_reference,
        rtol=0.0,
        atol=5e-3,
    )
