"""Compare UTDA NAC with derivatives of cross-geometry determinant overlaps."""

import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.nac.nac_uks_sc import AnalyticNAC
from XTDDFT.XTDDFT.xtda import XTDA


@pytest.mark.parametrize("last", [1., 1. + 1e-12])
def test_z_vector_reuses_only_exact_final_response(monkeypatch, last):
    from XTDDFT.utils import nac_tools

    calls = []

    def project(v):
        calls.append(float(v[0]))
        return v.copy(), np.array([[0., v[0]], [0., 0.]])

    def solve(operator, rhs, **kwargs):
        # 模拟求解器在残差检查后原地更新解向量。
        z = np.array([last])
        operator.matvec(z)
        z[:] = rhs
        return z, 0

    monkeypatch.setattr(nac_tools, "gmres", solve)
    z, _ = nac_tools._solve_z_vector(project, lambda q: q[1, :1], np.ones(1), np.ones(1))
    assert z[0] == 1.
    assert calls == ([last] if last == 1. else [last, 1.])


def test_df_eri_dedup_preserves_auxiliary_side_indices(monkeypatch):
    from XTDDFT.utils import nac_tools

    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="6-31g", verbose=0)
    grad = scf.RHF(mol).density_fit(auxbasis="weigend").nuc_grad_method()
    rows = [slice(p, q) for p, q in mol.aoslice_by_atom()[:, 2:]]
    density, transition = np.random.default_rng(71).normal(size=(2, mol.nao, mol.nao))
    density = density + density.T
    left = np.stack((density, density))
    right = np.stack((transition, transition.T))
    with monkeypatch.context() as patch:
        patch.setattr(nac_tools, "_unique_eri_densities", lambda dm: (dm, slice(None)))
        reference = nac_tools._contract_eri(grad, rows, left, right, (0.0, 0.25, 0.25))
    actual = nac_tools._contract_eri(grad, rows, left, right, (0.0, 0.25, 0.25))
    np.testing.assert_allclose(actual, reference, atol=1e-11, rtol=0)
    # A response density below PySCF's absolute SVD threshold must still contribute.
    tiny = nac_tools._contract_eri(grad, rows, left, right * 2.**-40, (0.0, 0.25, 0.25))
    np.testing.assert_allclose(tiny * 2.**40, reference, atol=1e-11, rtol=0)


def _determinants(td):
    ctx = td.ctx
    occupied = tuple(tuple(indices) for indices in (ctx.occidx_a, ctx.occidx_b))
    configurations = [occupied]
    for spin, virtual in enumerate((ctx.viridx_a, ctx.viridx_b)):
        for hole in range(len(occupied[spin])):
            for particle in virtual:
                orbitals = list(occupied)
                # Insert the particle at the hole's position, preserving the phase of a†_a a_i.
                orbitals[spin] = occupied[spin][:hole] + (particle,) + occupied[spin][hole + 1:]
                configurations.append(tuple(orbitals))
    amplitudes = np.zeros((len(td.e) + 1, len(configurations)))
    amplitudes[0, 0] = 1
    for root in range(len(td.e)):
        amplitudes[root + 1, 1:] = np.concatenate([
            block.ravel() for block in td._unrestricted_ground_amplitudes(root)
        ])
    return configurations, amplitudes


def _state_overlap(left, right):
    configs_l, amp_l = _determinants(left)
    configs_r, amp_r = _determinants(right)
    ao = gto.intor_cross("int1e_ovlp", left.mol, right.mol)
    mo = left.mf.mo_coeff.swapaxes(-1, -2) @ ao @ right.mf.mo_coeff
    overlaps = np.asarray([
        [np.linalg.det(mo[0][np.ix_(la, ra)]) * np.linalg.det(mo[1][np.ix_(lb, rb)])
         for ra, rb in configs_r]
        for la, lb in configs_l
    ])
    state_overlap = amp_l @ overlaps @ amp_r.T
    diagonal = state_overlap.diagonal()
    assert np.all(abs(diagonal) > 0.99), "Displaced roots did not match the reference"
    return state_overlap * np.sign(diagonal)


def _check_nac_against_determinant_overlaps(mol, xc, fitted, davidson, step):
    guess = None if xc is None else scf.UHF(mol).run().make_rdm1()

    def solve(mol, reference=None):
        mf = scf.UHF(mol) if xc is None else dft.UKS(mol, xc=xc)
        if fitted:
            mf = mf.density_fit(auxbasis="sto-3g")
        if xc is not None:
            mf.grids.level = 1
            if reference is not None:
                mf.grids.coords, mf.grids.weights = reference.grids.coords, reference.grids.weights
        mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
        mf.max_cycle = 100
        mf.kernel(dm0=guess if reference is None else reference.make_rdm1())
        assert mf.converged
        td = XTDA(mf, davidson=davidson, davidson_verbose=False)
        td.kernel(nstates=3)
        return td

    td = solve(mol)
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3)]
    couplings = AnalyticNAC(td, pairs + [(2, 1), (2, 2)]).kernel()
    np.testing.assert_array_equal(couplings[2, 1], -couplings[1, 2])
    np.testing.assert_array_equal(couplings[2, 2], 0)
    for atom, axis in ((1, 2), (2, 0)):
        overlaps = []
        for displacement in (step, -step):
            coords = mol.atom_coords()
            coords[atom, axis] += displacement
            other = solve(mol.set_geom_(coords, unit="Bohr", inplace=False), td.mf)
            overlaps.append(_state_overlap(td, other))
        finite_difference = (overlaps[0] - overlaps[1]) / (2 * step)
        actual = [couplings[pair][atom, axis] for pair in pairs]
        expected = [finite_difference[pair] for pair in pairs]
        np.testing.assert_allclose(actual, expected, atol=8e-6, rtol=3e-5)


@pytest.mark.parametrize(("xc", "fitted", "davidson"), [
    (None, False, False),
    ("lda,vwn", False, False),
    ("PBE0", False, True),
    ("TPSS", False, False),
    ("0.25*SR_HF(0.11)+0.75*PBE,PBE", True, False),
    ("0.25*SR_HF(0.11)+0.75*PBE,PBE", True, True),
])
def test_utda_nac_against_determinant_overlaps(xc, fitted, davidson):
    mol = gto.M(atom="H 0 0 0; H 0 0 1.1; H .1 .2 3.2; H -.1 .3 5.7",
                basis="6-31g", unit="Bohr", spin=2, verbose=0)
    # The TPSS overlap difference for this geometry is step-sensitive.
    step = 1e-4 if xc == "TPSS" else 1e-3
    _check_nac_against_determinant_overlaps(mol, xc, fitted, davidson, step)


def test_m06l_nac_against_determinant_overlaps():
    mol = gto.M(atom="O 0 0 0; H 1.4 .1 1.1; H -1.25 .2 1.25",
                basis="6-31g", unit="Bohr", charge=1, spin=1, verbose=0)
    _check_nac_against_determinant_overlaps(mol, "M06L", fitted=False, davidson=False, step=1e-3)
