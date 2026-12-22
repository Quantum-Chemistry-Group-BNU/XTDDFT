"""Regression checks for public vectors, root selection, and saved units."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, lib
from pyscf.pbc import gto as pbcgto

from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.nac import nac


def test_ro_dense_so_matrix_returns_st_properties():
    mol = gto.M(atom="C 0 0 0; H 0 .95 .15; H .1 -.75 .65",
                basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="b3lyp")
    mf.grids.level = 1
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    solvers = [XTDA(mf, davidson=False, so2st=value) for value in (True, False)]
    for td in solvers:
        td.kernel(nstates=3)
    st, so = solvers
    np.testing.assert_allclose(st.e, so.e, atol=1e-10)
    overlap = np.diag(st.v.T @ so.v)
    np.testing.assert_allclose(abs(overlap), 1, atol=1e-9)
    so.v *= np.sign(overlap)
    np.testing.assert_allclose(st.transition_dipole_array(),
                               so.transition_dipole_array(), atol=1e-8)
    np.testing.assert_allclose(st.nuc_grad_method(state=2).kernel(),
                               so.nuc_grad_method(state=2).kernel(), atol=1e-8)


def test_gpu_davidson_retains_search_space(monkeypatch):
    from XTDDFT.XTDDFT import base

    def eigh(vind, x0, precond, *, pick, nroots, **kwargs):
        return pick(w, x0, nroots, {})

    monkeypatch.setattr(base, "require_cupy", lambda: np)
    monkeypatch.setitem(sys.modules, "gpu4pyscf.tdscf._lr_eig", SimpleNamespace(eigh=eigh))
    w = np.array([-.2, .0005, .1, .3])
    for threshold, idx in [(None, [0, 1, 2, 3]), (0., [1, 2, 3])]:
        values, vectors, indices = base._gpu_davidson(None, w, np.eye(4), 2, threshold)
        np.testing.assert_array_equal(indices, idx)
        np.testing.assert_array_equal(values, w[idx])
        np.testing.assert_array_equal(vectors, np.eye(4)[:, idx])


def test_pbc_davidson_keeps_negative_and_small_roots():
    td = XSF_TDA_down.__new__(XSF_TDA_down)
    td.mf = SimpleNamespace(cell=pbcgto.Cell())
    td.davidson_backend = "cpu"
    td.davidson_method = "davidson"
    td.davidson_matvec_batch_size = None
    hdiag = np.array([-.2, .0005, .1, .3])
    td.gen_tda_operation_sf = lambda **kwargs: (lambda xs: xs * hdiag, hdiag)
    td.init_guess = lambda nroots, **kwargs: np.eye(4)
    td.davidson_process(2)
    np.testing.assert_allclose(td.e, hdiag[:2], atol=1e-12)
    dense_e, _ = td._diagonalize_dense(np.diag(hdiag), 2)
    np.testing.assert_allclose(dense_e, hdiag[:2], atol=1e-12)


@pytest.mark.parametrize("method, marker", [
    ("davidson", "|r|="), ("krylov", "Krylov Solver Starts"),
])
def test_xtda_davidson_verbose_switch(capfd, monkeypatch, method, marker):
    monkeypatch.setattr(lib.StreamObject, "stdout", sys.stdout)
    mol = gto.M(atom="C 0 0 0; H 0 .95 .15; H .1 -.75 .65",
                basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="HF").run()
    verbose = XTDA(mf, davidson_method=method)
    quiet = XTDA(mf, davidson_method=method, davidson_verbose=False)
    capfd.readouterr()

    verbose.kernel(nstates=2)
    assert marker in capfd.readouterr().out
    quiet.kernel(nstates=2)
    captured = capfd.readouterr()
    assert marker not in captured.out
    assert "converged:" not in captured.err
    np.testing.assert_array_equal(quiet.converged, verbose.converged)
    np.testing.assert_allclose(quiet.e, verbose.e)


def test_nac_compatibility_saves_hartree(monkeypatch, tmp_path):
    mol = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
    mf = SimpleNamespace(converged=True, kernel=lambda: None)
    energies = np.array([.125, .25])
    td = SimpleNamespace(e=energies, kernel=lambda **kwargs: (energies * 27.2114, None))
    result = {(0, 1): np.zeros((1, 3))}
    monkeypatch.setattr(nac.dft, "ROKS", lambda mol: mf)
    monkeypatch.setattr(nac, "XTDA", lambda *args, **kwargs: td)
    monkeypatch.setattr(nac, "NAC", lambda *args: SimpleNamespace(kernel=lambda: result))
    monkeypatch.chdir(tmp_path)
    nac.finite_difference_nac(mol, [(0, 1)], "b3lyp")
    with np.load("xtda_nac.npz") as saved:
        np.testing.assert_array_equal(saved["energies_hartree"], energies[:1])
    assert "0.125" in (tmp_path / "xtda_nac.txt").read_text()


@pytest.mark.parametrize("reference,spin", [
    (dft.ROKS, None), (dft.UKS, 0), (dft.UKS, 1), (dft.UKS, None),
])
def test_orbital_order_preserves_energies_and_gradients(reference, spin):
    from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up

    mol = gto.M(atom="C 0 0 0; H 0 .95 .15; H .1 -.75 .65",
                basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc="HF").run(conv_tol=1e-12)
    assert mf.converged
    # Move the first virtual to the front without changing either block internally.
    order = np.broadcast_to(np.arange(mol.nao), mf.mo_occ.shape).copy()
    for s, row in enumerate(np.atleast_2d(order)):
        if spin is None or s == spin:
            n = mol.nelec[s]
            row[:n+1] = np.roll(row[:n+1], 1)
    moved = mf.copy()
    moved.mo_coeff = np.take_along_axis(mf.mo_coeff, order[..., None, :], axis=-1)
    moved.mo_energy = np.take_along_axis(mf.mo_energy, order, axis=-1)
    moved.mo_occ = np.take_along_axis(mf.mo_occ, order, axis=-1)
    np.testing.assert_allclose(moved.make_rdm1(), mf.make_rdm1(), atol=1e-13, rtol=0)
    before = [a.copy() for a in (moved.mo_coeff, moved.mo_energy, moved.mo_occ)]
    for cls in (XTDA, SF_TDA_up, XSF_TDA_down):
        ref = cls(mf, method=0, davidson=False)
        td = cls(moved, method=0, davidson=False)
        ref.kernel(nstates=3)
        td.kernel(nstates=3)
        np.testing.assert_allclose(td.A, ref.A, atol=1e-10, rtol=0)
        np.testing.assert_allclose(td.nuc_grad_method().kernel(),
                                   ref.nuc_grad_method().kernel(), atol=1e-7, rtol=0)
        td.davidson = True
        td.kernel(nstates=3)
        assert np.all(td.converged)
        np.testing.assert_allclose(td.e, ref.e, atol=1e-9, rtol=0)
    for old, current in zip(before, (moved.mo_coeff, moved.mo_energy, moved.mo_occ)):
        np.testing.assert_array_equal(current, old)


def test_unrestricted_occupation_sort_keeps_spin_labels():
    from pyscf import scf

    mol = gto.M(atom="O 0 0 0", spin=2, basis="sto-3g", verbose=0)
    mf = scf.UHF(mol).run()
    order = np.array([[4, 3, 2, 1, 0], [4, 0, 3, 2, 1]])
    mf.mo_occ = np.take_along_axis(mf.mo_occ, order, axis=1)
    mf.mo_coeff = tuple(lib.tag_array(c[:, p], orbsym=p) for c, p in zip(mf.mo_coeff, order))
    mf.mo_energy = np.take_along_axis(mf.mo_energy, order, axis=1)
    td = XTDA(mf, davidson=False)
    np.testing.assert_array_equal(td.mf.mo_coeff[0].orbsym, order[0])
    np.testing.assert_array_equal(td.mf.mo_coeff[1].orbsym, [0, 2, 1, 4, 3])


@pytest.mark.parametrize("dtype", [float, np.uint8])
def test_restricted_sort_keeps_symmetry_and_spin_energies(dtype):
    mol = gto.M(atom="C 0 0 0; H 0 .8 .6; H 0 -.8 .6", spin=2,
                basis="sto-3g", symmetry=True, verbose=0)
    mf = dft.ROKS(mol, xc="HF").run()
    assert mf.converged
    # Interleave the three occupancy groups, reversing the order within each.
    perm = [6, 4, 2, 5, 1, 3, 0]
    expected = [2, 1, 0, 4, 3, 6, 5]
    moved = mf.copy()
    moved.mo_occ = mf.mo_occ[perm].astype(dtype)
    moved.mo_coeff = lib.tag_array(mf.mo_coeff[:, perm], orbsym=mf.mo_coeff.orbsym[perm])
    moved.mo_energy = lib.tag_array(mf.mo_energy[perm], mo_ea=mf.mo_energy.mo_ea[perm],
                                    mo_eb=mf.mo_energy.mo_eb[perm])
    ordered = XTDA(moved, davidson=False).mf
    np.testing.assert_array_equal(ordered.mo_occ, mf.mo_occ)
    np.testing.assert_array_equal(ordered.mo_coeff, mf.mo_coeff[:, expected])
    np.testing.assert_array_equal(ordered.mo_coeff.orbsym, mf.mo_coeff.orbsym[expected])
    np.testing.assert_array_equal(ordered.mo_energy, mf.mo_energy[expected])
    np.testing.assert_array_equal(ordered.mo_energy.mo_ea, mf.mo_energy.mo_ea[expected])
    np.testing.assert_array_equal(ordered.mo_energy.mo_eb, mf.mo_energy.mo_eb[expected])
    np.testing.assert_array_equal(moved.mo_coeff.orbsym, mf.mo_coeff.orbsym[perm])


@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=pytest.mark.gpu)])
@pytest.mark.parametrize("restricted", [True, False])
def test_orbital_sort_backend_and_shared_labels(gpu, restricted):
    from XTDDFT.XTDDFT.base import _ordered_reference

    xp, tag_array = np, lib.tag_array
    if gpu:
        xp = pytest.importorskip("cupy")
        if not xp.is_available():
            pytest.skip("No CUDA device")
        pytest.importorskip("gpu4pyscf")
        from gpu4pyscf.lib.cupy_helper import tag_array

    mol = gto.M(atom="O 0 0 0", spin=2, basis="sto-3g", verbose=0)
    mf = dft.ROKS(mol) if restricted else dft.UKS(mol)
    if restricted:
        occ = xp.array([1, 2, 1, 2, 2], dtype=xp.uint8)
        expected = xp.array([1, 3, 4, 0, 2])
    else:
        occ = xp.array([[1, 1, 1, 1, 1], [0, 1, 0, 1, 1]], dtype=bool)
        expected = xp.array([[0, 1, 2, 3, 4], [1, 3, 4, 0, 2]])
    labels = xp.arange(5)
    mf.mo_occ = occ
    mf.mo_coeff = tag_array(xp.broadcast_to(xp.eye(5), occ.shape[:-1] + (5, 5)), orbsym=labels)
    mf.mo_energy = tag_array(xp.broadcast_to(-labels, occ.shape), orbsym=labels)
    ordered = _ordered_reference(mf, occ)
    for array in (ordered.mo_occ, ordered.mo_coeff, ordered.mo_energy, ordered.mo_coeff.orbsym,
                  ordered.mo_energy.orbsym):
        assert isinstance(array, xp.ndarray)
    xp.testing.assert_array_equal(ordered.mo_coeff.orbsym, expected)
    xp.testing.assert_array_equal(ordered.mo_energy.orbsym, expected)
    xp.testing.assert_array_equal(ordered.mo_energy, -expected)
    xp.testing.assert_array_equal(ordered.mo_coeff.argmax(axis=-2), expected)
    assert _ordered_reference(ordered, ordered.mo_occ) is ordered


def test_duplicate_initial_guesses_preserve_independent_directions():
    from XTDDFT.XTDDFT.base import _prepare_davidson_init_space

    basis = np.eye(4)
    q = _prepare_davidson_init_space(basis[1:3], basis[[0, 0]])
    assert q.shape == (3, 4)
    np.testing.assert_allclose(q.T @ q, np.diag([1, 1, 1, 0]), atol=1e-13)


def test_xtda_without_virtual_orbitals_keeps_core_to_open_excitations():
    from pyscf import scf

    mol = gto.M(atom="N 0 0 0", basis="sto-3g", spin=3, verbose=0)
    mf = scf.ROHF(mol).run()
    td = XTDA(mf, davidson=False, davidson_verbose=False)
    assert td.nv == 0 and td.nc * td.no == 6
    dense, _ = td.kernel(nstates=3)
    td.davidson = True
    for method in ("davidson", "krylov"):
        td.davidson_method = method
        energies, _ = td.kernel(nstates=3)
        assert np.all(td.converged)
        np.testing.assert_allclose(energies, dense, atol=1e-8, rtol=0)
