"""Check GPU NACs against CPU results and central differences."""

import numpy as np
import pytest
from pyscf import dft, gto

from XTDDFT.XTDDFT.nac import nac_roks_sc, nac_roks_sfu, nac_roks_xsf, nac_uks_sc, nac_uks_sf
from XTDDFT.XTDDFT.optimize.MECI import MECI, _excited_overlap_matrix, _gradient_pair_scope
from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils.backend import asnumpy, backend, set_backend


pytestmark = pytest.mark.gpu
ATOM = "C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65"


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("No CUDA device")
    pytest.importorskip("gpu4pyscf")
    previous = backend.mode
    set_backend("gpu")
    try:
        yield cp
    finally:
        set_backend(previous)


def _cpu_reference(td, **options):
    # 固定参考轨道、积分网格与振幅相位，单独比较 CPU 和 GPU 的导数。
    cpu = td.mf.to_cpu()
    cpu.grids.coords = asnumpy(td.mf.grids.coords)
    cpu.grids.weights = asnumpy(td.mf.grids.weights)
    ref = type(td)(cpu, **options)
    ref.e, ref.v = asnumpy(td.e), asnumpy(td.v)
    ref.nstates, ref.converged = td.nstates, asnumpy(td.converged)
    if isinstance(td, XSF_TDA_down):
        ref.re, ref.foo, ref.fglobal = td.re, td.foo, td.fglobal
    return ref


@pytest.mark.parametrize("reference, solver, driver, method, xc", [
    (dft.ROKS, XTDA, nac_roks_sc, 0, "b3lyp"),
    (dft.ROKS, SF_TDA_up, nac_roks_sfu, 0, "pbe"),
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 1, "b3lyp"),
    (dft.UKS, XTDA, nac_uks_sc, 0, "cam-b3lyp"),
    (dft.UKS, SF_TDA_up, nac_uks_sf, 1, "pbe"),
    (dft.UKS, XSF_TDA_down, nac_uks_sf, 2, "lda,vwn"),
])
@pytest.mark.parametrize("fitted", [False, True], ids=["direct", "df"])
def test_gpu_analytic_nac(gpu, reference, solver, driver, method, xc, fitted):
    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc=xc).to_gpu()
    if fitted:
        mf = mf.density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    options = dict(method=method, davidson_verbose=False)
    if solver is not XTDA:
        options["collinear_samples"] = 12
    td = solver(mf, davidson_backend="gpu", **options)
    td.kernel(nstates=3)
    pairs = [(0, 1), (1, 2), (2, 1), (1, 1)]
    actual = driver.AnalyticNAC(td, pairs).kernel(use_etfs=fitted)
    np.testing.assert_array_equal(actual[2, 1], -actual[1, 2])
    np.testing.assert_array_equal(actual[1, 1], 0)

    set_backend("cpu")
    ref = _cpu_reference(td, **options)
    expected = driver.AnalyticNAC(ref, pairs[:2]).kernel(use_etfs=fitted)
    for pair, value in expected.items():
        np.testing.assert_allclose(actual[pair], value, atol=2e-7, rtol=2e-6)


def test_gpu_response_batches(gpu, monkeypatch):
    from XTDDFT.XTDDFT import base
    from XTDDFT.XTDDFT.grad import _backend

    values = gpu.arange(20).reshape(2, 10, 1, 1)
    calls = []
    oom = gpu.cuda.memory.OutOfMemoryError

    def apply(i, j):
        calls.append((i, j))
        if i == 4 and j == 8:
            raise oom(1, 1)
        return values[:, i:j]

    # 预算允许四个向量。第二批失败后保留第一批，只减半剩余批次。
    monkeypatch.setattr(_backend, "gpu_available_memory", lambda: 16 * 1024)
    result = base._response_batches(apply, 10, 1024, limit=7, axis=1)
    gpu.testing.assert_array_equal(result, values)
    assert calls == [(0, 4), (4, 8), (4, 6), (6, 8), (8, 10)]

    # 单向量也失败时必须将原异常交还上层。
    def fail(i, j):
        raise oom(1, 1)

    with pytest.raises(oom):
        base._response_batches(fail, 3, 1024)

    def invalid(i, j):
        assert j - i == 3
        raise gpu.cuda.runtime.CUDARuntimeError(1)

    with pytest.raises(gpu.cuda.runtime.CUDARuntimeError):
        base._response_batches(invalid, 3, 1024)


def test_gpu_z_response_batches(gpu, monkeypatch):
    from XTDDFT.utils.nac_tools import _z_response
    from XTDDFT.XTDDFT.grad import _backend

    left = gpu.arange(60, dtype=float).reshape(2, 5, 3, 2)
    right = gpu.arange(12, dtype=float).reshape(2, 3, 2)
    dm = left @ right[:, None].swapaxes(-1, -2)
    dm += dm.swapaxes(-1, -2).copy()
    calls = []

    def response(part):
        calls.append(part.shape[1])
        if len(calls) == 2:
            raise gpu.cuda.memory.OutOfMemoryError(1, 1)
        assert part.z_split and part.symmetrize == 1 and part.occ_coeff is right
        assert part.mo1 is part.factor_l and part.factor_r is right
        x = part.mo1 @ right[:, None].swapaxes(-1, -2)
        gpu.testing.assert_array_equal(part, x + x.swapaxes(-1, -2))
        return part + part[::-1]

    monkeypatch.setattr(_backend, "gpu_available_memory", lambda: 4 * 2 * 16 * 3**2 * dm.itemsize)
    result = _z_response(response, dm, left, right)
    gpu.testing.assert_array_equal(result, dm + dm[::-1])
    assert calls == [2, 2, 1, 1, 1]

    def single(part):
        assert not hasattr(part, "mo1") and part.symmetrize == 1
        x = part.factor_l @ part.factor_r.swapaxes(-1, -2)
        return x + x.swapaxes(-1, -2)

    result = _z_response(single, dm[:, :1], left[:, :1], right)
    gpu.testing.assert_array_equal(result, dm[:, :1])

    def one_adjoint(part):
        assert not part.z_split and part.mo1.shape == left[:, :1].shape
        x = part.mo1 @ part.occ_coeff[:, None].swapaxes(-1, -2)
        return x + x.swapaxes(-1, -2)

    result = _z_response(one_adjoint, dm[:, :1], left[:, :1], right, batched=True)
    gpu.testing.assert_array_equal(result, dm[:, :1])


def test_gpu_direct_derivative_batches(gpu, monkeypatch):
    from gpu4pyscf.grad import tdrhf
    from XTDDFT.XTDDFT.grad._backend import jk_energies_per_atom
    from XTDDFT.XTDDFT.grad import gradient_roks_sfu, gradient_uks_sfu, gradient_uks_sfd

    for module in (gradient_roks_sfu, gradient_uks_sfu, gradient_uks_sfd):
        assert module.jk_energies_per_atom is jk_energies_per_atom

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="b3lyp").to_gpu()
    dm = gpu.asarray(np.random.default_rng(76).normal(size=(8, mol.nao, mol.nao)))
    pairs = list(zip(dm[:4], dm[4:]))
    jf, kf = [1., 0., -.5, 0.], [0., -.2, 0., 1.]
    ref = jk_energies_per_atom(mf, pairs, jf, kf).sum(axis=0)
    native = tdrhf._jk_energies_per_atom
    sizes = []

    def limited(opt, batch, j, k, **kwargs):
        sizes.append(len(batch))
        if len(batch) > 2:
            raise gpu.cuda.memory.OutOfMemoryError(1, 1)
        return native(opt, batch, j, k, **kwargs)

    monkeypatch.setattr(tdrhf, "_jk_energies_per_atom", limited)
    actual = jk_energies_per_atom(mf, pairs, jf, kf, sum_results=True)
    assert sizes == [4, 2, 2]
    np.testing.assert_allclose(actual, ref, atol=1e-10, rtol=0)


@pytest.mark.parametrize("fitted", [False, True], ids=["direct", "df"])
def test_gpu_sc_jk_derivatives(gpu, fitted):
    from types import SimpleNamespace
    from XTDDFT.XTDDFT.grad._backend import sc_jk_derivatives, jk_energies_per_atom

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.UKS(mol, xc="b3lyp").to_gpu()
    if fitted:
        from gpu4pyscf.df.grad.tduks import Gradients
        mf = mf.density_fit(auxbasis="weigend")
        mf.with_df.build()
    else:
        from gpu4pyscf.grad.tduks import Gradients
    td = SimpleNamespace(base=SimpleNamespace(_scf=mf), auxbasis_response=True, verbose=mf.verbose)
    a, b, x, y = gpu.asarray(np.random.default_rng(101).normal(size=(4, 2, mol.nao, mol.nao)) * .2)
    r = a @ a.swapaxes(-1, -2)
    z = (b + b.swapaxes(-1, -2)) * .5
    delta = (y + y.swapaxes(-1, -2)) * .5
    xt = x.swapaxes(-1, -2)

    # 用原来的对称、反对称密度分开计算，核对密度对的转置、权重和长程算符。
    def reference(j, k, omega):
        def veff(dm, hermi=1):
            return Gradients.get_veff(td, mol, dm, j if hermi == 1 else 0., k,
                                      omega=omega, hermi=hermi)
        return 2 * (veff(r + z) - veff(z) + 2 * veff((x + xt) * .5) - 2 * veff((x - xt) * .5, 2))

    for hyb, alpha, omega in ((0., 0., 0.), (.2, .2, 0.), (.25, .7, .33)):
        expected = reference(1., hyb, 0.)
        if omega:
            expected += reference(0., alpha - hyb, omega)
        expected += jk_energies_per_atom(mf, [list(delta)], [0.], [-4.], hermi=1, sum_results=True)
        actual = sc_jk_derivatives(td, r, z, [[d, d.T] for d in x], hyb, alpha, omega, delta)
        np.testing.assert_allclose(asnumpy(actual), asnumpy(expected), atol=1e-9, rtol=1e-10)
        if fitted:
            paired = sc_jk_derivatives(td, r, z, [[d, d.T] for d in x], hyb, alpha, omega, delta,
                                       occupied=tuple(a))
            np.testing.assert_allclose(asnumpy(paired), asnumpy(expected), atol=1e-9, rtol=1e-10)


def test_gpu_xsf_direct_diagonal(gpu, monkeypatch):
    from XTDDFT.XTDDFT import xsf_tda_down as xsf

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="b3lyp").to_gpu()
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    td = XSF_TDA_down(mf, SA=3, method=0)

    # 小体系直接收缩四中心积分，独立检查 CO 和 OV 的投影及排列。
    c = asnumpy(td.mo_coeff[0])
    u = c[:, td.nc:td.nc + td.no]
    ref = np.einsum("pqrs,pi,qu,ri,su->ui", mol.intor("int2e"), c, u, c, u, optimize=True)
    get_k = xsf._get_k
    sizes = []
    tol = td.mf.direct_scf_tol

    def exchange(mf, dm, hermi):
        assert mf is not td.mf and mf.direct_scf_tol == min(tol, 1e-16)
        assert hermi == 1
        sizes.append(len(dm))
        return get_k(mf, dm, hermi)

    monkeypatch.setattr(xsf, "_get_k", exchange)
    for limit, expected in ((None, [2]), (1, [1, 1])):
        sizes.clear()
        co, ov = td._response_j_diagonals(batch_size=limit)
        assert sizes == expected and td.mf.direct_scf_tol == tol
        np.testing.assert_allclose(asnumpy(co), ref[:, :td.nc].T, atol=1e-11, rtol=0)
        np.testing.assert_allclose(asnumpy(ov), ref[:, td.nc + td.no:], atol=1e-11, rtol=0)


def test_gpu_xsf_df_diagonal(gpu, monkeypatch):
    from XTDDFT.XTDDFT.grad import _backend

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="b3lyp").to_gpu().density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    df = mf.with_df
    if (getattr(df, "_cderi_idx", None) is None or len(df._cderi) != 1
            or hasattr(df.intopt, "sort_orbitals")):
        pytest.skip("Requires single-device GPU4PySCF with molecular AO pair addresses")

    td = XSF_TDA_down(mf, SA=3, method=0)
    assert td.delta_a_diag_method == "response"
    ref = td._response_j_diagonals()
    td.delta_a_diag_method = "df"
    td.delta_a_diag_df_aux_batch_size = 7
    loop = df.loop
    sizes = []

    def interrupted(blksize, unpack):
        sizes.append(blksize)
        for block in loop(blksize=blksize, unpack=unpack):
            yield block
            # 完成第一块后再失败，确保重试没有沿用部分和。
            if blksize == 7:
                raise gpu.cuda.memory.OutOfMemoryError(1, 1)

    monkeypatch.setattr(df, "loop", interrupted)
    for limit, expected in ((1, [7, 3]), (None, [])):
        sizes.clear()
        if limit is None:
            # 连一行都放不下时直接用 CPU，不应调用 GPU 解包。
            monkeypatch.setattr(_backend, "gpu_available_memory", lambda: 0)
        actual = td._response_j_diagonals(batch_size=limit)
        assert sizes == expected
        for result, target in zip(actual, ref):
            gpu.testing.assert_allclose(result, target, atol=1e-11, rtol=0)


@pytest.mark.parametrize("method", [0, 1])
@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
def test_gpu_xsf_ri_jk_factors(gpu, monkeypatch, method, reference):
    from unittest.mock import patch
    from gpu4pyscf.tdscf import _uhf_resp_sf
    from XTDDFT.XTDDFT import xsf_tda_down as xsf
    from XTDDFT.utils import hxc_part

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc="b3lyp").to_gpu().density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged and xsf._gpu_ri_jk(mf)
    td = XSF_TDA_down(mf, SA=3 if reference is dft.ROKS else 0, method=method,
                      collinear_samples=60 * method, delta_a_diag_j_batch_size=3)
    vind, diag = td.gen_tda_operation_sf(fglobal=.44)
    # 同一套 RI 积分、相同的非对称跃迁密度，另含零向量和纯 OO 向量。
    z = gpu.asarray(np.random.default_rng(92).normal(size=(5, diag.size)))
    z[0] = 0
    z[1, :-3] = 0
    with patch.object(hxc_part, "_gpu_gga_response", wraps=hxc_part._gpu_gga_response) as batch:
        actual = vind(z)
        if gpu.cuda.runtime.getDeviceCount() == 1 and not hasattr(_uhf_resp_sf, "nr_uks_fxc_sf"):
            assert batch.call_args.args[-1].ndim == (1 if method == 0 else 3)
    # 固定外层向量数，单独压缩基础响应及四种 ΔA 来源的批长，检查右因子和尾批。
    from XTDDFT.XTDDFT import base
    from gpu4pyscf.df import df_jk
    batches = base._response_batches

    def split(apply, count, work, limit=None, axis=0):
        return batches(apply, count, work, 2 if work == 8 * mol.nao**2 * 8 else limit, axis)

    with patch.object(base, "_response_batches", split), \
         patch.object(df_jk, "decompose_rdm1_svd", wraps=df_jk.decompose_rdm1_svd) as svd:
        gpu.testing.assert_allclose(vind(z), actual, atol=1e-9, rtol=1e-10)
        svd.assert_not_called()
    # 同时回退到 GPU4PySCF 的 MCOL 核构造和逐向量格点响应。
    monkeypatch.setattr(xsf, "_gpu_ri_jk", lambda mf: False)
    monkeypatch.setattr(hxc_part, "_gpu_gga_fits", lambda *args: False)
    monkeypatch.setattr(hxc_part, "_gpu_mcol_gga", lambda *args, **kwargs: None)
    ref, expected = td.gen_tda_operation_sf(fglobal=.44)
    gpu.testing.assert_allclose(diag, expected, atol=1e-10, rtol=0)
    gpu.testing.assert_allclose(actual, ref(z), atol=1e-8, rtol=0)


@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
@pytest.mark.parametrize("solver", [SF_TDA_up, XTDA])
def test_gpu_transition_response(gpu, monkeypatch, solver, reference):
    from unittest.mock import patch
    from gpu4pyscf.df import df_jk
    from XTDDFT.XTDDFT import base
    from XTDDFT.utils import hxc_part

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc="b3lyp").to_gpu().density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    td = solver(mf, method=0)
    build = td.gen_tda_operation if solver is XTDA else td.gen_tda_operation_sf
    vind, diag = build()
    z = gpu.asarray(np.random.default_rng(901).normal(size=(5, diag.size)))
    z[0] = 0
    # 自定义参考态或轨道上下文不能读写默认参考态的缓存。
    if solver is XTDA:
        from copy import copy
        from XTDDFT.XTDDFT import xtda

        cached = td._fock_mo
        with patch.object(xtda, "_get_mo_fock", wraps=xtda._get_mo_fock) as get_fock:
            build(ctx=copy(td.ctx))
            build(mf=td.mf.copy())
            assert get_fock.call_count == 2 and td._fock_mo is cached
        td._reset_results()
        assert td._fock_mo is None
    # 同一组非对称跃迁密度，单独检验切批末尾的一个右端及 α、β 不等宽的占据空间。
    with patch.object(df_jk, "decompose_rdm1_svd", wraps=df_jk.decompose_rdm1_svd) as svd:
        actual = vind(z)
        if solver is XTDA:
            td.jk_batch_size = 2
            td.jk_block_split = True
            gpu.testing.assert_allclose(vind(z), actual, atol=1e-9, rtol=1e-10)
            td.jk_batch_size = None
            td.jk_block_split = False
        else:
            # 外层手动上限为 4，内层模拟 RI-K 工作区不足，减半后仍须保留轨道因子。
            batches = base._ao_response_batches
            calls = []

            def limited(vresp, dm):
                def response(part):
                    calls.append(len(part))
                    if len(part) > 2:
                        raise gpu.cuda.memory.OutOfMemoryError(1, 1)
                    return vresp(part)

                return batches(response, dm)

            td.davidson_matvec_batch_size = 4
            with patch.object(base, "_ao_response_batches", limited):
                batched, _ = build()
                gpu.testing.assert_allclose(batched(z), actual, atol=1e-9, rtol=1e-10)
                assert calls == [4, 2, 2, 1]
                gpu.testing.assert_allclose(batched(z[-1]), actual[-1:], atol=1e-9, rtol=1e-10)
            td.davidson_matvec_batch_size = None
        svd.assert_not_called()
    monkeypatch.setattr(base, "_gpu_ri_jk", lambda mf: False)
    monkeypatch.setattr(hxc_part, "_gpu_ri_jk", lambda mf: False)
    monkeypatch.setattr(hxc_part, "_gpu_gga_fits", lambda *args: False)
    ref, expected = build()
    gpu.testing.assert_allclose(diag, expected, atol=1e-10, rtol=0)
    gpu.testing.assert_allclose(actual, ref(z), atol=1e-8, rtol=0)


def test_gpu_df_long_range_response(gpu):
    # CAM 的长程度量正定，最小本征值约为 3e-12。提前截断会改变 SCF 所用的 RI 近似。
    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="cam-b3lyp").to_gpu().density_fit(auxbasis="weigend")
    mf.grids.level = 0
    mf.small_rho_cutoff = 0
    mf.direct_scf_tol = 1e-16
    mf.run(conv_tol=1e-12, conv_tol_grad=2e-11)
    assert mf.converged
    for solver in (XTDA, SF_TDA_up):
        td = solver(mf, method=0, davidson=False)
        td.kernel(nstates=2)
        result = td.analytic_derivatives(1, order=1)
        grad = td.nuc_grad_method(state=1)
        grad.cphf_conv_tol = 1e-12
        np.testing.assert_allclose(asnumpy(grad.kernel()), asnumpy(result.gradient[0]), atol=1e-9, rtol=0)


def test_gpu_df_nac_small_response(gpu):
    from XTDDFT.XTDDFT.base import mf_info
    from XTDDFT.utils.nac_tools import _gpu_eri_terms, _nac_reference_response

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="HF").to_gpu().density_fit(auxbasis="weigend")
    mf.run(conv_tol=1e-11)
    assert mf.converged
    dm = gpu.asarray(np.random.default_rng(73).normal(size=(2, mol.nao, mol.nao)))
    dm += dm.transpose(0, 2, 1).copy()
    scale = 1e-12
    response = nac_roks_xsf._hf_response(mf, dm)
    j, k = mf.get_jk(mol, dm, hermi=1)
    gpu.testing.assert_allclose(response, j.sum(axis=0) - k, atol=1e-11, rtol=0)
    small = nac_roks_xsf._hf_response(mf, scale * dm)
    np.testing.assert_allclose(asnumpy(small / scale), asnumpy(response), atol=1e-11, rtol=0)
    _, occ, coeff = mf_info(mf)
    apply = _nac_reference_response(None, mf, coeff, occ)[0]
    np.testing.assert_allclose(asnumpy(apply(scale * dm) / scale), asnumpy(response), atol=1e-11, rtol=0)

    def exchange(factor):
        return _gpu_eri_terms(mf, [(dm[:1], factor * dm[1:], (0., 1., 1.), 1.)])

    np.testing.assert_allclose(exchange(scale) / scale, exchange(1.), atol=1e-11, rtol=0)
    np.testing.assert_array_equal(exchange(0.), 0.)


def test_gpu_df_transition_derivatives(gpu, monkeypatch):
    from unittest.mock import patch
    from gpu4pyscf.df.grad.tdrhf import Gradients
    from XTDDFT.XTDDFT.grad import _backend as bk

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol).to_gpu().density_fit(auxbasis="weigend")
    mf.with_df.build()
    rng = np.random.default_rng(73)
    pairs, plain = [], []
    for m, n in ((2, 3), (3, 2), (2, 2)):
        left, right = gpu.asarray(rng.normal(size=(2, mol.nao, 3)))
        x = gpu.asarray(rng.normal(size=(m, n)))
        dm = left[:, :m] @ x @ right[:, :n].T
        tagged = bk.df_transition(dm, left[:, :m], x, right[:, :n])
        assert tagged.factor_l.shape[1] == min(m, n)
        pairs.append([tagged, bk.df_transpose(tagged)])
        plain.append([dm, dm.T])

    # 同时检查纯 J 分组、非对称 K 的方向和低显存逐对回退。
    jf, kf = [0., .5, 0.], [.2, 0., -.4]
    native = Gradients.jk_energies_per_atom
    sizes = []

    def limited(grad, batch, *args, **kwargs):
        sizes.append(len(batch))
        if len(batch) > 1:
            raise gpu.cuda.memory.OutOfMemoryError(1, 1)
        return native(grad, batch, *args, **kwargs)

    with patch.object(Gradients, "jk_energies_per_atom", limited):
        split = bk.df_jk_energies_per_atom(mf, pairs, jf, kf, sum_results=True)
        assert sizes == [1, 2, 1, 1]
    with patch.object(Gradients, "jk_energies_per_atom", wraps=Gradients.jk_energies_per_atom) as call:
        actual = bk.df_jk_energies_per_atom(mf, pairs, jf, kf, sum_results=True)
        assert [len(c.args[1]) for c in call.call_args_list] == [1, 2]
        call.reset_mock()
        monkeypatch.setattr(bk, "gpu_available_memory", lambda: 0)
        ref = bk.df_jk_energies_per_atom(mf, plain, jf, kf, sum_results=True)
        assert call.call_count == 3
    np.testing.assert_allclose(split, ref, atol=1e-8, rtol=1e-10)
    np.testing.assert_allclose(actual, ref, atol=1e-8, rtol=1e-10)


def test_gpu_sc_exchange_factors(gpu):
    from types import SimpleNamespace
    from XTDDFT.XTDDFT.grad._backend import sc_q_dm, sf_transition_pair
    from XTDDFT.utils.nac_tools import _sc_exchange_dm, _sc_exchange_terms

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.UKS(mol).to_gpu().density_fit()
    td = SimpleNamespace(mf=mf, nc=2, no=2)
    coeff, amp = gpu.asarray(np.random.default_rng(81).normal(size=(2, 2, mol.nao, mol.nao)))
    pairs, oo, vv, densities = [], [], [], []
    # α 取虚轨道一侧，β 取占据轨道一侧，批量 J/K 的补零列不参与单对导数。
    for c, a, n in zip(coeff, amp, (4, 2)):
        occ, vir, x = c[:, :n], c[:, n:], a[n:, :n]
        oo.append(-x.T @ x)
        vv.append(x @ x.T)
        densities.append(occ @ oo[-1] @ occ.T + vir @ vv[-1] @ vir.T)
        pairs.append(sf_transition_pair(mf, vir @ x @ occ.T, vir, x, occ))
    dm = gpu.stack([pair[0] for pair in pairs])
    q = sc_q_dm(gpu.stack([*densities, *dm]), pairs, oo, vv)
    k = _sc_exchange_dm(td, coeff, amp, dm)
    for batch in (q, k):
        gpu.testing.assert_allclose(batch.factor_l @ batch.factor_r.swapaxes(-1, -2), batch, atol=1e-11)
    ref = gpu.stack([c[:, :n] @ c[:, :n].T for c, n in zip(coeff, (4, 2))])
    exchange = (0., .2, .2)
    lhs, rhs, _, _ = _sc_exchange_terms(td, coeff, ref, densities, exchange, exchange, k, k, .25)[0]
    for spin, n in enumerate((4, 2)):
        for part, scale in ((lhs, 4.), (rhs, 1.)):
            x = part[2 * spin + 1]
            assert x.factor_l.shape[1] == min(n, mol.nao - n)
            gpu.testing.assert_allclose(x.factor_l @ x.factor_r.T, dm[spin] * scale, atol=1e-11)


@pytest.mark.parametrize("isf", [1, -1])
def test_gpu_sf_exchange_factors(gpu, isf):
    from types import SimpleNamespace
    from XTDDFT.utils.nac_tools import _sf_exchange_dms, _sf_exchange_terms

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol).to_gpu().density_fit()
    td = SimpleNamespace(mf=mf, nc=3, no=2, isf=isf)
    rng = np.random.default_rng(17)
    c, l, r = gpu.asarray(rng.normal(size=(3, mol.nao, mol.nao)))
    # SF-down 包括开壳层的行和列，SF-up 只含闭壳层到空轨道的块。
    h, p = (3, 5) if isf == 1 else (5, 3)
    for x in (l, r):
        x[h:] = 0
        x[:, :p] = 0
    ref = gpu.stack([c[:, :n] @ c[:, :n].T for n in (5, 3)])
    dl, dr = c @ l @ c.T, c @ r @ c.T
    tagged = _sf_exchange_dms(td, c, ref, l, r, dl, dr)
    exchange = (0., .2, .2)
    gap = 2e-4
    lhs, rhs, _, sign = _sf_exchange_terms(tagged[0], ref, *tagged[1:], gap, exchange, exchange)[0]
    assert sign == -1.
    for dm, expected in zip([*lhs, rhs[-1]], [*ref, dl / gap, dr]):
        gpu.testing.assert_allclose(dm, expected)
        gpu.testing.assert_allclose(dm.factor_l @ dm.factor_r.T, expected, atol=1e-9, rtol=1e-12)
    assert len(_sf_exchange_terms(ref, ref, dl, dr, gap, exchange, (.3, .5, .2))) == 2


def test_gpu_alda0_density_kernel(gpu):
    from unittest.mock import patch
    from gpu4pyscf.dft.numint import NumInt
    from XTDDFT.utils.hxc_part import alda0_kernel_values

    ni = NumInt()
    # 同时覆盖 m = 0、小磁化、正负极化以及单独落入任一分支的格点块。
    m = gpu.asarray([0., 1e-8, -.009, .011, -.35])
    rho = gpu.stack((1 + m, 1 - m)) * .5
    for xc in ("B3LYP", "PBE"):
        for density in (rho, rho[:, :3], rho[:, 3:]):
            full = gpu.zeros((2, 4, density.shape[1]))
            full[:, 0] = density
            ref = alda0_kernel_values(ni, xc, full, "GGA", with_kxc=True, array_api=gpu)
            with patch.object(ni, "eval_xc_eff", wraps=ni.eval_xc_eff) as evaluate:
                actual = alda0_kernel_values(ni, xc, density, "GGA", with_kxc=True, array_api=gpu)
                kernel = alda0_kernel_values(ni, xc, density, "GGA", array_api=gpu)[0]
                assert evaluate.called == (xc == "PBE")
            for value, expected in zip((*actual, kernel), (*ref, ref[0])):
                assert gpu.isfinite(value).all()
                gpu.testing.assert_allclose(value, expected, atol=1e-11, rtol=1e-11)


def test_gpu_joint_gga_kernels(gpu, monkeypatch):
    from unittest.mock import patch
    from gpu4pyscf.tdscf._uhf_resp_sf import mcfun_eval_xc_adapter_sf
    from XTDDFT.utils import hxc_part, nac_tools
    from XTDDFT.XTDDFT.grad import _backend
    from XTDDFT.XTDDFT.base import mf_info
    from gpu4pyscf.lib.cupy_helper import tag_array

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="b3lyp").to_gpu().density_fit()
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    ni = mf._numint
    rng = np.random.default_rng(34)
    rho = gpu.asarray(rng.normal(size=(2, 4, 37)) * .05)
    rho[0, 0] += 1
    # 同时检查零磁化、零梯度以及多分量泛函的 NumInt 回退。
    rho[1, :, 0] = 0
    rho[:, 1:, 1] = 0
    for xc, samples in ((mf.xc, 60), ("PBE", 13)):
        projection = hxc_part._mcol_gga_projection
        with patch.object(hxc_part, "_mcol_gga_projection", wraps=projection) as project:
            f, k = hxc_part._gpu_mcol_gga(ni, xc, samples)(rho)
            assert project.call_count == int(xc == mf.xc)
        assert gpu.isfinite(f).all() and gpu.isfinite(k).all()
        ref = mcfun_eval_xc_adapter_sf(ni, xc, samples)(xc, rho, deriv=3, xctype="GGA")
        gpu.testing.assert_allclose(f, ref[2], atol=1e-12, rtol=1e-12)
        gpu.testing.assert_allclose(k, ref[3], atol=1e-12, rtol=1e-12)

    _, occ, coeff = mf_info(mf)
    td = XSF_TDA_down(mf, method=1, collinear_samples=60)
    driver = nac_roks_xsf.AnalyticNAC(td, (1, 2))
    response = nac_tools._nac_reference_response(driver, mf, coeff, occ)[0]
    assert mf._numint is ni and "nr_uks_fxc" not in vars(ni)
    left = gpu.asarray(rng.normal(size=(2, 3, mol.nao, 2)))
    right = coeff[:, :, :2].copy()
    dm = left @ right[:, None].swapaxes(-1, -2)
    dm = tag_array(dm + dm.swapaxes(-1, -2), mo1=left, occ_coeff=right,
                   factor_l=left, factor_r=right, symmetrize=1)
    with patch.object(nac_tools, "_gpu_gga_response", wraps=nac_tools._gpu_gga_response) as batch:
        actual = response(dm)
        if gpu.cuda.runtime.getDeviceCount() == 1:
            batch.assert_called_once()
    monkeypatch.setattr(_backend, "gpu_available_memory", lambda: 0)
    monkeypatch.setattr(nac_tools, "_gpu_gga_response", lambda *args: pytest.fail("low memory"))
    gpu.testing.assert_allclose(actual, response(dm), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("direct", [False, True])
def test_gpu_xc_retry(gpu, monkeypatch, direct):
    from types import SimpleNamespace
    from gpu4pyscf.dft import numint
    from XTDDFT.XTDDFT.grad import _backend

    default = numint.MIN_BLK_SIZE
    grids = SimpleNamespace(size=2048, get_non0ao_idx=None)
    ni = SimpleNamespace(block_loop=lambda *args: range(0, grids.size, default))
    monkeypatch.setattr(_backend, "_gpu_grid_blocks",
                        lambda ni, mol, grids, deriv, size: range(0, grids.size, size))
    attempts = []
    oom = gpu.cuda.runtime.CUDARuntimeError if direct else gpu.cuda.memory.OutOfMemoryError

    @_backend.retry_xc
    def integrate(limit):
        total = 0
        for start in _backend.gpu_sf_block_loop(ni, None, grids, 1, 0):
            size = _backend._xc_block.get()
            if start == 0:
                attempts.append(size)
            total += size
            if size > limit and (start or size == grids.size):
                raise oom(2) if direct else oom(128, 256)
        return total

    assert integrate(512) == grids.size
    assert attempts == [min(default, 2048), 1024, 512]
    with pytest.raises(oom):
        integrate(0)
    assert attempts[-1] == 256 and _backend._xc_block.get() is None
    assert numint.MIN_BLK_SIZE == default


def test_mcol_gpu_blocks(gpu):
    from gpu4pyscf.dft import numint

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0, max_memory=48000)
    mf = dft.ROKS(mol, xc="b3lyp").to_gpu()
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    td = XSF_TDA_down(mf, method=1, collinear_samples=12,
                      davidson_backend="gpu", davidson_verbose=False)
    td.kernel(nstates=3)
    pool = gpu.get_default_memory_pool()
    limit, default = pool.get_limit(), numint.MIN_BLK_SIZE
    results = []
    try:
        for mib, size in [(1840, 4096), (8192, 16384)]:
            # 仅限制本进程的池，不实际占满设备。
            budget = pool.used_bytes() + mib * 1024**2
            if (limit and limit < budget) or gpu.cuda.runtime.memGetInfo()[0] < 8 * 1024**3:
                pytest.skip("Requires 8 GiB of free GPU memory")
            pool.set_limit(size=budget)
            stats = {}
            with _gradient_pair_scope(td, (1, 2), xc_stats=stats) as gradients:
                assert td._meci_xc_blocks["blksize"] == size
                d = nac_roks_xsf.AnalyticNAC(td, [(1, 2)]).kernel()[1, 2]
                results.append(np.stack((*gradients, d)))
            assert stats["hits"] > 0 and numint.MIN_BLK_SIZE == default
    finally:
        pool.set_limit(size=limit)
    np.testing.assert_allclose(*results, atol=2e-8, rtol=2e-7)


@pytest.mark.slow
def test_gpu_nac_finite_difference(gpu):
    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="HF").to_gpu()
    mf.grids.level = 0
    mf.conv_tol_grad = 1e-8
    mf.run(conv_tol=1e-12, max_cycle=100)
    assert mf.converged
    td = XTDA(mf, davidson_backend="gpu", davidson_verbose=False)
    td.kernel(nstates=3)
    pairs = [(0, 1), (1, 2)]
    analytic = nac_roks_sc.AnalyticNAC(td, pairs).kernel()
    numeric = td.nac_method(pairs, step=1e-3).kernel()
    for pair in pairs:
        np.testing.assert_allclose(analytic[pair], numeric[pair], atol=5e-5, rtol=0)


@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
def test_gpu_meci(reference, gpu):
    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc="b3lyp").to_gpu().density_fit(auxbasis="weigend")
    mf.grids.level = 1
    mf.run(conv_tol=1e-11)
    assert mf.converged
    td = XTDA(mf, davidson_backend="gpu", davidson_verbose=False)
    td.kernel(nstates=3)
    opt = MECI(td, buffer_states=1, switch_gap=1., max_steps=0)
    stats = {}
    with _gradient_pair_scope(td, (1, 2), xc_stats=stats) as gradients:
        coupling = opt._nac_cls(td, [(1, 2)]).kernel()[1, 2]
    assert stats["hits"] > 0 and not hasattr(td, "_meci_xc_blocks")

    set_backend("cpu")
    ref = _cpu_reference(td, davidson_verbose=False)
    with _gradient_pair_scope(ref, (1, 2), reuse_xc=False) as expected:
        np.testing.assert_allclose(gradients, expected, atol=2e-6, rtol=2e-6)
    driver = nac_roks_sc if reference is dft.ROKS else nac_uks_sc
    np.testing.assert_allclose(coupling, driver.AnalyticNAC(ref, [(1, 2)]).kernel()[1, 2],
                               atol=2e-7, rtol=2e-6)

    set_backend("gpu")
    opt.kernel()
    assert opt.history[0].bp_source == "analytic"
    coords = mol.atom_coords().ravel()
    coords[4] += 0.01
    moved, ov = opt._solve_at_coords(coords, td.mf.make_rdm1(), (1, 2), 0.01, td)
    np.testing.assert_allclose(ov, _excited_overlap_matrix(td, moved), atol=1e-10)
    assert moved.mf._numint is not td.mf._numint
    assert np.all(abs(_excited_overlap_matrix(td, moved).diagonal()) > 0.95)


@pytest.mark.parametrize("uks", [False, True])
def test_gpu_z_precond(gpu, monkeypatch, uks):
    from gpu4pyscf.df.int3c2e import get_int3c2e
    from pyscf import df
    from XTDDFT.utils import nac_tools

    if gpu.cuda.runtime.getDeviceCount() != 1:
        pytest.skip("Joint Z preconditioning requires one visible GPU")
    mol = gto.M(atom=ATOM, basis="6-31g", spin=2, verbose=0)
    mf = dft.ROKS(mol).to_gpu()
    rng = np.random.default_rng(5)
    c, _ = np.linalg.qr(rng.normal(size=(mol.nao, mol.nao)))
    nc, no = mol.nelec[1], mol.spin
    ni = nc + no
    # 两种求逆共用同一份三中心积分，避免混入 CPU、GPU 的积分筛选差异。
    aux = df.addons.make_auxmol(mol, "sto-3g")
    b = asnumpy(get_int3c2e(mol, aux)).transpose(2, 0, 1)
    if uks:
        c = np.stack((c, c[:, ::-1]))
        # 故意打乱两个自旋的轨道次序，直接组装含 αβ 耦合的稠密矩阵。
        indices = [np.split(rng.permutation(mol.nao), [n])[::-1] for n in (ni, nc)]
        options = dict(blocks=[gpu.ix_(gpu.asarray(a), gpu.asarray(i)) for a, i in indices])
        u = np.stack([cs[:, a] @ b @ cs[:, i] for cs, (v, o) in zip(c, indices)
                      for a in v for i in o], axis=1)
    else:
        options = dict(nc=nc, no=no)
        # 逐对组装稠密矩阵，独立核对 VC、VO、OC 顺序及自旋权重。
        pairs = [(a, i) for a in range(ni, mol.nao) for i in range(nc)]
        pairs += [(a, i) for a in range(ni, mol.nao) for i in range(nc, ni)]
        pairs += [(a, i) for a in range(nc, ni) for i in range(nc)]
        u = np.stack([(2 if a >= ni and i < nc else 1) * (c[:, a] @ b @ c[:, i])
                      for a, i in pairs], axis=1)
    d = np.linspace(0.1, 3., u.shape[1])
    h = np.diag(d) + 2 * u.T @ np.linalg.solve(aux.intor("int2c2e"), u)
    rhs = rng.normal(size=(3, len(d)))
    args = mf, gpu.asarray(c)
    apply = nac_tools._z_precond(*args, gpu.asarray(d), **options)
    np.testing.assert_allclose(apply(rhs.ravel()).reshape(rhs.shape),
                               np.linalg.solve(h, rhs.T).T, atol=1e-11, rtol=1e-11)
    assert nac_tools._z_precond(*args, gpu.asarray(-d), **options) is None
    monkeypatch.setattr(nac_tools, "gpu_available_memory", lambda: 0)
    assert nac_tools._z_precond(*args, gpu.asarray(d), **options) is None


@pytest.mark.parametrize("reference, solver, driver, method, xc", [
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 0, "b3lyp"),
    (dft.UKS, XSF_TDA_down, nac_uks_sf, 0, "b3lyp"),
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 1, "b3lyp"),
    (dft.ROKS, XSF_TDA_down, nac_roks_xsf, 1, "lda,vwn"),
    (dft.ROKS, SF_TDA_up, nac_roks_sfu, 0, "b3lyp"),
    (dft.ROKS, SF_TDA_up, nac_roks_sfu, 1, "b3lyp"),
    (dft.UKS, SF_TDA_up, nac_uks_sf, 1, "b3lyp"),
    (dft.UKS, XSF_TDA_down, nac_uks_sf, 1, "b3lyp"),
    (dft.ROKS, XTDA, nac_roks_sc, 0, "b3lyp"),
    (dft.UKS, XTDA, nac_uks_sc, 0, "b3lyp"),
])
@pytest.mark.parametrize("fitted", [False, True], ids=["direct", "df"])
def test_gpu_joint_z(gpu, reference, solver, driver, method, xc, fitted, monkeypatch):
    from XTDDFT.utils import nac_tools

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    mf = reference(mol, xc=xc).to_gpu()
    if fitted:
        mf = mf.density_fit()
    mf.grids.level = 1
    # 手写 UKS 梯度取轨道能量，AD 使用完整 Fock。二者的比较需要轨道也收敛。
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-11, max_cycle=200)
    assert mf.converged
    options = {} if solver is XTDA else dict(collinear_samples=12 * method)
    td = solver(mf, method=method, davidson_backend="gpu", davidson_verbose=False, **options)
    td.kernel(nstates=3)
    driver = driver.AnalyticNAC
    # 独立梯度、NAC 和联合导数均应沿用求根时的参考 Fock。
    assert td._fock_mo is not None
    monkeypatch.setattr("XTDDFT.XTDDFT.base._get_mo_fock", lambda *a: pytest.fail("duplicate Fock"))
    from unittest.mock import patch

    with patch.object(nac_tools, "_z_precond", wraps=nac_tools._z_precond) as precond:
        with _gradient_pair_scope(td, (1, 2)) as gradients:
            assert precond.call_count == 2
            cache = getattr(td, "_meci_xc_blocks", None)
            hits = cache["hits"] if cache else 0
            d = driver(td, (1, 2)).kernel(use_etfs=bool(method))[1, 2]
            if solver is XTDA or (method == 1 and xc == "b3lyp"):
                assert cache["hits"] > hits
                if method == 1:
                    for key, values in cache["blocks"].items():
                        if key[0] == "spin_flip":
                            assert all(v.base is None for v in values[2:] if v is not None)
        assert precond.call_count == 3
    passes = []
    blocks = nac_tools._xc_grid_blocks

    def track(mf, coeff, occ, xc_cache, channel, *args, **kwargs):
        passes.append(channel)
        if channel == "longitudinal" and xc == "b3lyp":
            assert kwargs["samples"] == 1
        yield from blocks(mf, coeff, occ, xc_cache, channel, *args, **kwargs)

    monkeypatch.setattr(nac_tools, "_xc_grid_blocks", track)
    if not fitted and solver is SF_TDA_up:
        # 强制分成 2+1。分块使用的筛选缓存不得覆盖原来的积分缓存。
        batches = nac_tools._response_batches
        monkeypatch.setattr(nac_tools, "_response_batches",
                            lambda f, n, work, axis: batches(f, n, work, limit=2, axis=axis))
        tol, opts = td.mf.direct_scf_tol, td.mf._opt_gpu.copy()
    if solver is XSF_TDA_down and td.SA:
        assert td._hf_fock_mo is not None
        monkeypatch.setattr(td.__module__ + "._get_hf_mo_fock", lambda *a: pytest.fail("duplicate HF Fock"))
    # 反序调用应交换两个梯度并反转 NAC 的符号。
    joint = driver(td, (2, 1)).kernel_with_gradients(use_etfs=bool(method))
    if not fitted and solver is SF_TDA_up:
        assert td.mf.direct_scf_tol == tol and td.mf._opt_gpu == opts
    np.testing.assert_allclose(joint, (gradients[1], gradients[0], -d), atol=2e-8, rtol=2e-7)
    assert not hasattr(td, "_meci_xc_blocks")
    # 两个态的 LL、RR 与 NAC 的 LR 共用第一轮，三个 Z 共用第二轮。
    expected_passes = ["spin_conserving" if solver is XTDA else "spin_flip", "longitudinal"]
    assert passes == expected_passes
    if fitted:
        passes.clear()
        with patch.object(nac_roks_xsf, "_delta_weights", side_effect=AssertionError("manual weights")), \
             patch.object(nac_roks_xsf, "_delta_q", side_effect=AssertionError("manual response")):
            actual = td.analytic_pair(2, 1, use_etfs=bool(method))
            assert passes == expected_passes
            passes.clear()
            single = td.analytic_gradient(state=1)
            assert passes == expected_passes
            passes.clear()
            nac = td.analytic_nac(2, 1, use_etfs=bool(method))
            assert passes == expected_passes
        assert all(isinstance(a, gpu.ndarray) for a in actual)
        np.testing.assert_allclose(gpu.stack(actual).get(), joint, atol=2e-8, rtol=2e-7)
        np.testing.assert_allclose(single.get(), gradients[0], atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(nac.get(), -d, atol=2e-8, rtol=2e-7)
    if solver is XSF_TDA_down and reference is dft.ROKS and method == 0:
        # 进入 GP 时应直接使用联合结果，不能再单独计算一次 NAC。
        monkeypatch.setattr(driver, "kernel", lambda self: pytest.fail("duplicate NAC"))
        opt = MECI(td, buffer_states=1, switch_gap=1., max_steps=0)
        opt.kernel()
        rec = opt.history[0]
        np.testing.assert_allclose([rec.g_low, rec.g_high], np.reshape(gradients, (2, -1)),
                                   atol=2e-8, rtol=2e-7)
        assert rec.bp_source == "analytic"
    td._reset_results()
    assert td._hf_fock_mo is None


@pytest.fixture
def gpu_ad_si(gpu):
    pytest.importorskip("gpu4pyscf.dft.libxc4")
    from XTDDFT.XTDDFT.soc import SOCSI

    mol = gto.M(atom=ATOM, basis="def2-svp", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="pbe0").to_gpu().density_fit(auxbasis="weigend")
    mf.grids.level = 0
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-10, direct_scf_tol=1e-16, max_cycle=180)
    assert mf.converged
    si = SOCSI(mf, nstates=(3, 3, 3), cal_osc=False, backend="gpu", davidson_backend="gpu",
               xsf_kwargs={"SA": 3, "delta_a_diag_method": "df"}, davidson_verbose=False)
    si.kernel(printnum=0)
    return si


def test_gpu_ad_properties(gpu, gpu_ad_si, tmp_path, monkeypatch):
    """The packed two-root GPU solver must agree with the full molecular response."""
    from XTDDFT.XTDDFT.ad_property import gpu_derivatives

    si = gpu_ad_si
    mf = si.mf
    monkeypatch.chdir(tmp_path)
    original = mf.mo_coeff.copy()
    with pytest.raises(ValueError, match="Duplicate"):
        gpu_derivatives(si.xtda, si.xtda)
    fast = gpu_derivatives(si.xtda, si.sf, si.xsf)
    separate = gpu_derivatives(si.xsf, pair_batch=False, with_soc=False)
    assert set(separate) == {"xsf"}
    for a, b in zip(separate["xsf"], fast["xsf"]):
        gpu.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    gpu.testing.assert_array_equal(mf.mo_coeff, original)
    assert not list(tmp_path.iterdir())

    responses = {}
    ground = None
    for key in ("xtda", "sf", "xsf"):
        td = getattr(si, key)
        ref = responses[key] = td.analytic_derivatives(3, ground=ground)
        ground = ref.ground
        expected = (ref.omega[:2], ref.gradient[:2], ref.hessian[:2],
                    *ref.nac(1, 2), *ref.transition_dipole(1, 2))
        for field, value in zip(fast[key]._fields, expected):
            gpu.testing.assert_allclose(getattr(fast[key], field), value, rtol=0,
                                        atol=1e-8 if field == "nac_gradient" else 1e-9,
                                        err_msg=f"{key} {field}")

    # Keep two roots per multiplet and all three spin projections of the reference.
    idx = gpu.asarray(np.r_[0:2, 3:6, np.arange(6, 30).reshape(-1, 3)[:, :2].ravel()])
    full = si.analytic_derivatives(responses=responses)
    for field in ("hso", "gradient"):
        target = getattr(full, field)[..., idx[:, None], idx]
        gpu.testing.assert_allclose(getattr(fast["soc"], field), target, rtol=0, atol=1e-10)


def test_gpu_property_driver(gpu, gpu_ad_si, monkeypatch):
    """Single requests contract just the required pairs. Joint requests share the reference."""
    from XTDDFT.XTDDFT.ad_property.gpu import nuclear
    from XTDDFT.XTDDFT.ad_property.molecular import Ground
    from XTDDFT.XTDDFT.properties import PropertyDriver

    si = gpu_ad_si
    solvers = [si.xtda, si.sf, si.xsf]
    names = ("gradient", "hessian", "nac", "nac_gradient", "transition_dipole", "dipole_gradient",
             "soc", "soc_gradient")
    ref = si.xsf.analytic_derivatives(2)
    dnac = ref.nac(2, 1, use_etfs=True)[1]
    contractions = []
    original = nuclear.frozen

    def record(op, pairs, *args, **kwargs):
        contractions.append(pairs)
        return original(op, pairs, *args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected dense orbital response")

    monkeypatch.setattr(nuclear, "frozen", record)
    monkeypatch.setattr(Ground, "__init__", unexpected)
    data = PropertyDriver(solvers, names, states=(2, 1), pairs=[(1, 2), (2, 1)]).kernel()
    assert contractions == [((1, 1), (0, 0), (0, 1))] * 3
    contractions.clear()
    assert set(data) == {"xtda", "sf", "xsf", "soc", "soc_gradient"}
    for key, td in zip(("xtda", "sf", "xsf"), solvers):
        block = data[key]
        assert set(block) == set(names[:6])
        for name in names[2:6]:
            sign = -1 if name.startswith("nac") else 1
            gpu.testing.assert_allclose(block[name][1, 2], sign * block[name][2, 1], rtol=0, atol=1e-10)
        for engine in ("manual", "ad"):
            joint = td.property_method(("gradient", "nac"), pairs=(2, 1), engine=engine).kernel()
            for i in (1, 2):
                gpu.testing.assert_allclose(joint["gradient"][i], block["gradient"][i], rtol=0, atol=1e-7)
            gpu.testing.assert_allclose(joint["nac"][2, 1], block["nac"][2, 1], rtol=0, atol=1e-7)

    subset = PropertyDriver(solvers, "soc_gradient", states=(1, 2)).kernel()
    assert set(subset) == {"soc_gradient"}
    gpu.testing.assert_allclose(subset["soc_gradient"], data["soc_gradient"], rtol=0, atol=1e-10)
    dmu = si.sf.transition_dipole_grad_method((1, 2)).kernel()
    gpu.testing.assert_allclose(dmu[1, 2], data["sf"]["dipole_gradient"][1, 2], rtol=0, atol=1e-9)
    assert not contractions
    h = si.xtda.hessian_method(state=2).kernel()
    gpu.testing.assert_allclose(h, data["xtda"]["hessian"][2], rtol=0, atol=1e-9)
    assert contractions.pop() == ((1, 1),)
    derivative = si.xsf.nac_grad_method((2, 1)).kernel(use_etfs=True)
    gpu.testing.assert_allclose(derivative[2, 1], dnac, rtol=0, atol=1e-8)
    assert contractions.pop() == ((0, 1),)
    partial = si.xtda.property_method(("hessian", "nac", "transition_dipole"), states=1, pairs=(1, 2)).kernel()
    for name in ("nac", "transition_dipole"):
        gpu.testing.assert_allclose(partial[name][1, 2], data["xtda"][name][1, 2], atol=1e-9, rtol=0)
    assert contractions == [((0, 0),)]
