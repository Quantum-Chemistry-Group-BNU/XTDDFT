import numpy as np
import pytest
from pyscf import dft, gto, scf

from XTDDFT.XTDDFT.soc import get_soDKH1_somf, get_zeeman
from XTDDFT.utils.unit import BDF_c


@pytest.fixture(scope="module")
def contracted_reference():
    mol = gto.M(atom="O 0 0 0; H 0 0 1", basis="6-31g", spin=1, verbose=0)
    mf = scf.sfx2c(dft.ROKS(mol))
    mf.with_x2c.xuncontract = False
    mf.xc = "bhandhlyp"
    mf.kernel()
    assert mf.converged
    return mf


def test_x2c_operators_use_original_ao_basis_without_decontraction(contracted_reference):
    mf = contracted_reference
    mol = mf.mol
    nao = mol.nao_nr()
    origin = (0.4, 0.6, 0.8)
    with mol.with_rinv_origin(origin):
        rinv = mol.intor("int1e_rinv")
        vso = get_soDKH1_somf(mf, mol, BDF_c, backend="cpu")
        np.testing.assert_array_equal(mol.intor("int1e_rinv"), rinv)

    h10, h11 = get_zeeman(mf, mol, BDF_c, origin, backend="cpu")
    assert vso.shape == h10.shape == (3, nao, nao)
    assert h11.shape == (3, 3, nao, nao)
    for operator in (vso, h10, h11):
        assert np.isfinite(operator).all()
        assert np.linalg.norm(operator) > 0


def test_x2c_operators_reject_unmapped_custom_basis(contracted_reference, monkeypatch):
    mf = contracted_reference
    mol = mf.mol
    monkeypatch.setattr(mf.with_x2c, "basis", "3-21g")
    xmol, _ = mf.with_x2c.get_xmol(mol)
    assert xmol.nao_nr() == mol.nao_nr()

    with pytest.raises(NotImplementedError, match="separate X2C working basis"):
        get_soDKH1_somf(mf, mol, BDF_c, backend="cpu")
    with pytest.raises(NotImplementedError, match="separate X2C working basis"):
        get_zeeman(mf, mol, BDF_c, (0, 0, 0), backend="cpu")
