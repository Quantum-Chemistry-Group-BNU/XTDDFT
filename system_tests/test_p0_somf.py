import numpy as np
import pytest
from pyscf import gto, lib, scf

from XTDDFT.XTDDFT.soc import get_soDKH1_somf, x2c_somf as somf
from XTDDFT.utils.unit import BDF_c


@pytest.mark.parametrize("basis2", ["6-31g", "3-21g", "sto-3g"])
@pytest.mark.parametrize("reverse", [False, True])
def test_somf_1c_mixed_basis(basis2, reverse):
    # 交换两个氧原子的顺序，分别检出套用首个原子分块造成的越界和漏算。
    atoms = [("O1", (0, 0, 0)), ("O2", (0, 0, 1.2075))]
    mol = gto.M(atom=atoms[::-1] if reverse else atoms, unit="Angstrom",
                basis={"O1": "6-31g", "O2": basis2}, spin=2, verbose=0)
    mf = scf.sfx2c(scf.ROHF(mol))
    mf.with_x2c.xuncontract = False
    mf.chkfile = None
    mf.run(conv_tol=1e-11)
    assert mf.converged

    def build(mode):
        return get_soDKH1_somf(mf, mol, BDF_c, mf2e_impl=mode,
                               nproc=1, use_1c=True, backend="cpu")

    ref = build("full")
    for mode in ("direct", "block-par"):
        value = build(mode)
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value, ref, atol=1e-12, rtol=0)


@pytest.mark.parametrize("use_1c", [True, False])
@pytest.mark.parametrize("nproc", [1, 2])
def test_somf_cross_blocks(use_1c, nproc):
    mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2, verbose=0)
    x = rp = np.eye(mol.nao)
    dm = np.random.default_rng(12).normal(size=x.shape)
    args = (x, rp, *somf.get_p(dm + dm.T, x, rp))
    kint = somf.get_kint(mol)
    if use_1c:
        # p 壳层本身比目标块大，仍须保留同一原子 s 与 p 之间的交叉项。
        blocks = somf._partition_shell_blocks_by_ao(mol, 2, True)
        assert blocks == [(0, 2), (2, 3), (3, 5), (5, 6)]
        ref = somf.get_fso2e_1c(kint, mol, *args)
    else:
        ref = somf.get_fso2e(kint, *args)
    result = somf.get_fso2e_block_par(mol, *args, nproc=nproc, max_block_ao=2, use_1c=use_1c)
    np.testing.assert_allclose(result, ref, rtol=0, atol=1e-12)


def test_somf_decontracted():
    # 强制解收缩使积分基组大于 SCF 基组，检验分块和回投影是否使用各自的 AO 范围。
    mol = gto.M(atom="O 0 0 0; H 0 0 1", basis="sto-3g", spin=1, verbose=0)
    mf = scf.sfx2c(scf.ROHF(mol))
    mf.with_x2c.xuncontract = True
    mf.run()
    assert mf.converged and mf.with_x2c.get_xmol(mol)[0].nao > mol.nao
    ref, block = [get_soDKH1_somf(mf, mol, BDF_c, mf2e_impl=mode,
                                   use_1c=True, nproc=1, backend="cpu")
                  for mode in ("full", "block-par")]
    np.testing.assert_allclose(block, ref, rtol=0, atol=1e-12)


def test_somf_auto(monkeypatch):
    mol = gto.M(atom="O1 0 0 0; O2 0 0 1.2075", spin=2, verbose=0,
                basis={"O1": "6-31g", "O2": "3-21g"})
    mf = scf.sfx2c(scf.ROHF(mol))
    mf.with_x2c.xuncontract = False
    mf.run()
    assert mf.converged
    ref = get_soDKH1_somf(mf, mol, BDF_c, mf2e_impl="full", backend="cpu")
    # 固定全量参考后禁止再建四中心全张量，避免数值相同却未走单中心分块。
    monkeypatch.setattr(somf, "get_kint", lambda *_: pytest.fail("unexpected full tensor"))
    monkeypatch.setattr(somf, "_get_available_memory_bytes", lambda: 10**10)
    resolve = somf._resolve_mf2e_impl
    assert resolve("auto", mol, mol.nao)[0] == "full"
    _, _, block, direct, _ = resolve("auto", mol, mol.nao, use_1c=True)
    assert direct < block
    # 目标 2 AO 仍不能拆分 3 AO 的 p 壳层，并发度不能超过实际块数。
    count = len(somf._partition_shell_blocks_by_ao(mol, 2, True))
    estimate = resolve("auto", mol, mol.nao, nproc=99, max_block_ao=2, use_1c=True)[2]
    nb = mol.nao
    assert estimate == int((12*3**4*count + 12*nb**2 + 3*nb**3 + (count+1)*9*nb**2)*8*1.35)

    threads = lib.num_threads()
    try:
        lib.num_threads(2)
        # 自动选路可用总量的 70%。除以 1.4 让有效预算恰好落在两种估算的中点。
        for available, mode in [(10**10, "block-par"), (None, "block-par"),
                                (int((block + direct)/1.4), "direct")]:
            monkeypatch.setattr(somf, "_get_available_memory_bytes", lambda: available)
            assert resolve("auto", mol, nb, use_1c=True)[0] == mode
            value = get_soDKH1_somf(mf, mol, BDF_c, backend="cpu")
            assert lib.num_threads() == 2
            np.testing.assert_allclose(value, ref, rtol=0, atol=1e-12)
        monkeypatch.setattr(somf, "_get_available_memory_bytes", lambda: 1)
        with pytest.raises(MemoryError):
            get_soDKH1_somf(mf, mol, BDF_c, backend="cpu")
        one = get_soDKH1_somf(mf, mol, BDF_c, include_mf2e=False, backend="cpu")
        assert np.isfinite(one).all() and lib.num_threads() == 2
    finally:
        lib.num_threads(threads)
