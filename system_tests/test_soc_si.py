import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.soc import SOCSI, soc_si


@pytest.fixture(scope="module")
def nitrogen_reference():
    mol = gto.M(atom="N 0 0 0", basis="6-31g", spin=3, verbose=0)
    mf = scf.sfx2c(dft.ROKS(mol))
    mf.xc = "bhandhlyp"
    mf.kernel()
    assert mf.converged

    # Exercise the sorted MO order when the XTDA block is absent.
    order = np.roll(np.arange(mf.mo_occ.size), -1)
    mf.mo_coeff = mf.mo_coeff[:, order]
    mf.mo_occ = mf.mo_occ[order]
    mf.mo_energy = mf.mo_energy[order]
    return mf


@pytest.mark.parametrize("davidson", [True, False])
def test_soc_si_zero_root_blocks(nitrogen_reference, davidson):
    options = dict(davidson=davidson, davidson_verbose=False, backend="cpu")
    full = SOCSI(nitrogen_reference, nstates=(1, 1, 1), **options)
    full.kernel(printnum=0)
    subset = SOCSI(nitrogen_reference, **options)

    for counts, ngs, blocks, dimension in (
        ((0, 0, 1), 1, ("|GS>", "|S+>"), 10),
        ((0, 1, 0), 0, ("|So>",), 4),
        ((1, 0, 0), 0, ("|S->",), 2),
        ((0, 0, 0), 1, ("|GS>",), 4),
    ):
        subset.nstates = counts
        subset.ngs = ngs
        energies, vectors = subset.kernel(printnum=0)
        assert energies.shape == (dimension,)
        assert vectors.shape == (dimension, dimension)
        assert tuple(td is not None for td in (subset.xsf, subset.xtda, subset.sf)) == tuple(
            n > 0 for n in counts
        )
        if any(counts):
            np.testing.assert_allclose(subset.Vso_mo, full.Vso_mo, atol=1e-12)

        positions = []
        for pos in range(full.mysi.dim_hso):
            spin, _, _, igs = full.mysi.cal_pos(pos)
            if full.mysi.S2str[spin, igs] in blocks:
                positions.append(pos)
        indices = np.ix_(positions, positions)
        np.testing.assert_allclose(subset.mysi.heff, full.mysi.heff[indices], atol=1e-12)
        np.testing.assert_allclose(subset.mysi.dm, full.mysi.dm[indices], atol=1e-12)


def test_soc_si_rejects_empty_space_before_building_integrals(nitrogen_reference, monkeypatch):
    def unexpected_integrals(*args, **kwargs):
        pytest.fail("An empty SI space does not need SOC integrals")

    monkeypatch.setattr(soc_si, "get_soDKH1_somf", unexpected_integrals)
    td = SOCSI(nitrogen_reference, nstates=(0, 0, 0), ngs=0)
    with pytest.raises(ValueError, match="SOC-SI 空间为空"):
        td.kernel(printnum=0)


def test_soc_si_accepts_fewer_mos_than_aos(nitrogen_reference):
    mf = nitrogen_reference.copy()
    keep = np.ones(mf.mo_occ.size, dtype=bool)
    keep[np.flatnonzero(mf.mo_occ == 0)[-1]] = False
    mf.mo_coeff = mf.mo_coeff[:, keep]
    mf.mo_occ = mf.mo_occ[keep]
    mf.mo_energy = mf.mo_energy[keep]

    td = SOCSI(mf, nstates=(1, 1, 1), davidson=False, backend="cpu")
    energies, _ = td.kernel(printnum=0)

    nao, nmo = mf.mo_coeff.shape
    assert nmo == nao - 1
    assert td.mysi.hm.shape == (nmo, nmo, 3)
    assert td.mysi.nv == np.count_nonzero(mf.mo_occ == 0)
    assert energies.shape == (16,)
    assert np.isfinite(energies).all()


def test_soc_si_ground_dipole_uses_transition_operator():
    mol = gto.M(atom="O 0 0 1; H 0 0 2", basis="6-31g", charge=1, spin=2, verbose=0)
    mf = scf.sfx2c(dft.ROKS(mol))
    mf.xc = "bhandhlyp"
    mf.kernel()
    assert mf.converged

    td = SOCSI(mf, nstates=(0, 1, 0), davidson=False, backend="cpu")
    td.kernel(printnum=0)

    origin = np.average(mol.atom_coords(), weights=mol.atom_charges(), axis=0)
    # Convert PySCF's bare physical dipole at zero to the SI sign and origin.
    expected = -mf.undo_x2c().dip_moment(unit="au", verbose=0) + mol.charge * origin
    np.testing.assert_allclose(td.mysi.dm[0, 0], expected, atol=1e-10, rtol=0)
