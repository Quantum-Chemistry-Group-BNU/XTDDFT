"""Memory selection without a molecule, a CUDA context or a large allocation."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np

from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.XTDDFT.grad import df_response as derivatives
from XTDDFT.utils import ri_response as ri
from XTDDFT.XTDDFT import properties
from XTDDFT.XTDDFT.ad_property.gpu import shared


def test_optional_cuda_libxc(monkeypatch):
    from XTDDFT.XTDDFT.ad_property import driver

    request = SimpleNamespace(nroots=2, grid_response=False, pairs=[(1, 2)], names={"hessian"})
    sectors = {"xtda": SimpleNamespace(e=[1, 2, 3], mf=Mock())}
    module = "gpu4pyscf.dft.libxc4"
    monkeypatch.setattr(driver, "backend", SimpleNamespace(is_gpu=True))
    monkeypatch.setattr(driver.gpu, "unsupported_reason", lambda mf, sectors: None)
    monkeypatch.setattr(driver.gpu, "integral_api_supported", lambda: True)
    monkeypatch.setitem(sys.modules, module, Mock())
    monkeypatch.setenv("XTDDFT_CUDA_XC4", "")
    assert not driver._two_root_gpu(request, sectors, None)
    monkeypatch.delenv("XTDDFT_CUDA_XC4")
    assert driver._two_root_gpu(request, sectors, None)
    monkeypatch.setitem(sys.modules, module, None)
    assert not driver._two_root_gpu(request, sectors, None)


def test_limits():
    td = SimpleNamespace(derivative_mib="auto", mf=SimpleNamespace(max_memory=4000))
    with (patch.object(ri, "backend", is_gpu=False),
          patch.object(ri, "psutil", Error=ri.psutil.Error) as host):
        host.Process.return_value.memory_info.return_value.rss = 1_000_000_000
        host.virtual_memory.return_value.available = 6_000_000_000
        assert ri.budget_bytes(td) == 2_000_000_000
        host.virtual_memory.return_value.available = 300_000_000
        assert ri.budget_bytes(td) == 200_000_000
        td.mf.max_memory = 500
        assert ri.budget_bytes(td) == 0
        host.virtual_memory.side_effect = host.Error()
        assert ri.budget_bytes(td) == 0

    with (patch.object(ri, "backend", is_gpu=True),
          patch.object(ri, "gpu_available_memory", side_effect=[300, 0, OSError()]) as free):
        assert [ri.budget_bytes(td) for _ in range(3)] == [200, 0, 0]
        for value in (0, .5, 1536):
            td.derivative_mib = value
            assert ri.budget_bytes(td) == value * 2**20
        assert free.call_count == 3
    for invalid in ("automatic", "1536", -1, np.nan, np.inf, None):
        with np.testing.assert_raises(ValueError):
            XTDA(None, derivative_mib=invalid)
        for cls in (XTDA, SF_TDA_up, XSF_TDA_down):
            with np.testing.assert_raises(ValueError):
                cls(None, method=0, pair_mib=invalid)
    with np.testing.assert_raises(ValueError):
        XTDA(None, pair_mib="auto", ri_k_mib=16)
    t = XTDA.__new__(XTDA)
    t.pair_mib = "auto"
    with (patch.object(ri, "backend", is_gpu=True),
          patch.object(ri, "gpu_available_memory", side_effect=[300, 180, OSError()])):
        assert [ri.budget_bytes(t, "pair_mib") for _ in range(3)] == [200, 120, 0]


def test_first_plan():
    mo = np.eye(6)
    mol = SimpleNamespace(omega=0, npgto_nr=lambda: 10, nao_nr=lambda cart: 8)
    fit = SimpleNamespace(naux=14, auxmol=SimpleNamespace(npgto_nr=lambda: 18))
    mf = SimpleNamespace(mo_coeff=mo, mol=mol, with_df=fit, grids=SimpleNamespace(size=41),
                         do_nlc=lambda: False)
    td = SimpleNamespace(mf=mf, mo_coeff=np.stack((mo, mo)), nc=2, no=2, nv=2, nao=6,
                         mo_occ=np.array([[1., 1, 1, 1, 0, 0], [1., 1, 0, 0, 0, 0]]),
                         accelerate=True, davidson=True, method=0, xctype="GGA", hyb=.25,
                         derivative_info={"budget_bytes": 1 << 30})
    gpu = SimpleNamespace(is_gpu=True, xp=np)
    with patch.object(derivatives, "backend", gpu), patch.object(ri, "backend", gpu):
        plan = derivatives._first_plan(td)
        assert min(plan) > 0
        td.accelerate = "python"
        assert derivatives._first_plan(td) is None
        td.accelerate = True
        td.derivative_info["budget_bytes"] = sum(plan) - 1
        assert derivatives._first_plan(td) is None
        td.derivative_info["budget_bytes"] += 1
        assert derivatives._first_plan(td) == plan
        td.mo_occ[1, 1] = .5
        assert not ri.restricted(td)
        td.mo_occ[1, 1] = 1
        td.mo_coeff[1, 0, 0] = -1
        assert not ri.restricted(td)


def test_replan():
    mol = SimpleNamespace(cart=False, has_ecp=lambda: False, npgto_nr=lambda: 20,
                          _pseudo=False, _bas=np.zeros((1, 2)))
    aux = SimpleNamespace(nao=60)
    fit = SimpleNamespace(auxmol=aux, naux=60)
    td = SimpleNamespace(derivative_mib="auto", nao=12, mf=SimpleNamespace(mol=mol, with_df=fit))
    lib = SimpleNamespace(__version__="other")
    dense = 8*(14*12**2*60 + 6*60**2 + 6*96*20**2)
    metric = 8*(6*60**2 + 8*20**2)
    with (patch.object(derivatives, "backend", is_gpu=True), patch.object(ri, "backend", is_gpu=True),
          patch.object(ri, "available", return_value=True),
          patch.dict("sys.modules", gpu4pyscf=lib),
          patch.object(ri, "gpu_available_memory", return_value=dense*3//2) as free):
        assert derivatives._work(td) is None
        lib.__version__ = "1.9.4"
        assert derivatives._work(td) == (dense, False)
        assert td.derivative_info["budget_bytes"] == dense
        free.return_value -= 1
        assert derivatives._work(td) == (metric, True)
        free.return_value = metric*3//2 - 1
        assert derivatives._work(td) is None and not td.derivative_info
        free.return_value = dense*3//2
        td.nao *= 2
        assert derivatives._work(td) == (metric, True)

        td.derivative_mib = 16
        original = Mock(return_value="uncached")

        def handle(req, fn, view):
            if not req.blocked:
                raise MemoryError
            assert req.streamed and req.z_reference(None, True) is view.mf
            return fn(view)

        with (patch.object(ri, "release") as release, patch.object(ri, "blocked", return_value={})):
            assert derivatives._run(td, handle, original, td) == "uncached"
            release.assert_called_once()
        assert td.derivative_info == dict(streamed=True, fallback="gpu_oom")
        assert td.derivative_mib == 16 and original.call_args.args[0].derivative_mib == 0
        with patch.object(ri, "_gpu_oom", return_value=False), np.testing.assert_raises(RuntimeError):
            derivatives._run(td, Mock(side_effect=RuntimeError), original)
        original.assert_called_once()


def test_operator_replay():
    calls = []
    td = SimpleNamespace(pair_mib="auto", _batched_vind=lambda op: op)
    cache = None

    @ri.operator
    def build(view, *, shift):
        nonlocal cache
        calls.append(view.pair_mib)
        assert not view.cache_info
        if not view.pair_mib:
            assert cache() is None
            return lambda x: x + shift, shift
        data = np.array([shift])
        cache = ref(data)
        view.cache_info["pair_bytes"] = data.nbytes
        if shift < 0:
            raise RuntimeError("cuBLAS status 3")

        def apply(x):
            if x == 1:
                raise RuntimeError("bad input")
            if x == 2:
                raise MemoryError
            return x + data[0]
        return apply, shift

    gpu = SimpleNamespace(is_gpu=True, xp=Mock())
    # A Mock would retain the exception traceback and keep the failed cache alive.
    with (patch.object(ri, "backend", gpu), patch.object(ri, "_gpu_oom", lambda err: False),
          patch.object(ri, "blocked", return_value=dict(pair_mib=0))):
        op, diag = build(td, shift=4)
        assert op(0) == diag == 4
        with np.testing.assert_raises_regex(RuntimeError, "bad input"):
            op(1)
        assert op(2) == 6 and op(3) == 7 and calls == ["auto", 0]
        assert td.pair_mib == "auto" and td.cache_info["fallback"] == "gpu_oom"
        build(td, shift=5)
        assert calls[-1] == "auto" and "pair_bytes" in td.cache_info
        with patch.object(ri, "available", return_value=True):
            op, diag = build(td, shift=-1)
        assert calls[-2:] == ["auto", 0] and op(2) == 1 and diag == -1
        assert td.cache_info == dict(k="three_center", fallback="gpu_oom")


def test_solver_replay():
    mf = object()
    td = SimpleNamespace(pair_mib="auto", mf=mf, davidson=True, e=None, cache_info={})
    original = Mock(side_effect=[MemoryError, RuntimeError("minimum workspace")])
    with (patch.object(ri, "backend", is_gpu=True), patch.object(ri, "available", return_value=True),
          patch.object(ri, "release"), patch.object(ri, "blocked", return_value=dict(mf=object(), pair_mib=0)),
          np.testing.assert_raises_regex(RuntimeError, "minimum workspace")):
        ri.solver(original)(td, 3)
    assert original.call_count == 2 and td.mf is mf and td.pair_mib == "auto"


def test_three_center_limits():
    fit = SimpleNamespace(copy=SimpleNamespace)
    td = SimpleNamespace(nao=100, mf=SimpleNamespace(copy=SimpleNamespace, with_df=fit),
                         delta_a_diag_df_aux_batch_size=7)
    with patch.object(ri, "gpu_available_memory", side_effect=[1 << 30, 1 << 30, 64*100**2*20, 0]):
        options = ri.blocked(td)
        size = options["mf"].with_df.get_blksize
        assert [size(), size(nao=200), size()] == [64, 5, 1]
    assert options["delta_a_diag_df_aux_batch_size"] == 7
    assert options["pair_mib"] == 0 and "get_blksize" not in vars(fit)


def test_cached_grid():
    mol = object()
    grids = SimpleNamespace(size=2)
    calls = []

    def loop(*args):
        calls.append(args)
        scratch = np.empty((4, 3, 1))
        for i in range(2):
            scratch.fill(i)
            yield scratch, None, None, None

    base = SimpleNamespace(gdftopt=SimpleNamespace(_sorted_mol=mol), block_loop=loop, copy=SimpleNamespace)
    mf = SimpleNamespace(mol=SimpleNamespace(nao=3), _numint=base, grids=grids)
    info = dict(ao_hits=0)
    assert derivatives._cached_grid(mf, info, 191) is base
    ni = derivatives._cached_grid(mf, info, 192)
    for _ in range(2):
        assert [x[0].item(0) for x in ni.block_loop(mol, grids, 3, 1)] == [0, 1]
    assert len(calls) == 1 and info == dict(ao_hits=1, ao_bytes=192)
    list(ni.block_loop(mol, grids, 3, 0))
    assert len(calls) == 2 and base.block_loop is loop
    # Padded shell rows can exceed the dense estimate. Never replay a partial grid.
    mf.mol.nao = 2
    ni = derivatives._cached_grid(mf, info, 128)
    for _ in range(2):
        assert len(list(ni.block_loop(mol, grids, 2, 1))) == 2
    assert len(calls) == 4


def test_spin_difference():
    rng = np.random.default_rng(17)
    ao = rng.normal(size=(9, 8, 8))
    ao = ao+ao.swapaxes(1, 2)
    coeff, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    z = np.zeros((2, 8, 8))
    z[:, :3, 5:] = rng.normal(size=(3, 3))
    z[0, 3:5, 5:] = rng.normal(size=(2, 3))
    z[1, :3, 3:5] = rng.normal(size=(3, 2))
    with patch.object(derivatives, "backend", xp=np):
        apply = derivatives._z_factors(ao, coeff, np.eye(8), 5, 3)
        for offset in (0., 1.):
            # An independent closed-virtual component requires the general K product.
            z[1, 0, 5] += offset
            dm = coeff @ (z+z.swapaxes(1, 2)) @ coeff.T
            q, vk = apply(dm)
            ref = np.einsum("pij,sjk,pkl->sil", ao, dm, ao)
            rows = coeff[:, :5].T
            np.testing.assert_allclose(rows @ vk, rows @ ref, rtol=0, atol=1e-11)
            np.testing.assert_allclose(q, np.einsum("pij,sij->sp", ao, dm), rtol=0, atol=1e-11)


def test_high_order_budget():
    mol = SimpleNamespace(nao=364, nelec=(71, 69), natm=35, npgto_nr=lambda: 602)
    mf = SimpleNamespace(mol=mol, with_df=SimpleNamespace(auxmol=SimpleNamespace(nao=1827)))
    sectors = {k: SimpleNamespace(mf=mf, accelerate=True, derivative_mib="auto") for k in ("xtda", "sf", "xsf")}
    driver = properties.PropertyDriver(list(sectors.values()), ["hessian", "nac_gradient"], pairs=(1, 2))
    result = SimpleNamespace(hessian=[1., 2.], nac_gradient=3.)
    with (patch.object(properties, "backend", is_gpu=True),
          patch.object(properties, "_check_solution"),
          patch.object(properties, "group_solvers", return_value=sectors),
          patch("XTDDFT.XTDDFT.ad_property.driver._two_root_gpu", return_value=True),
          patch.object(ri, "budget_bytes") as budget,
          patch.object(shared, "_solve", return_value=dict.fromkeys(sectors, result)) as solve):
        full = 12*8*1827*364**2
        for limit, modes in ((0, (False, False, False)), (14 << 30, (False, True, False)),
                             (full-1, (True, True, False)), (full, (True, True, True))):
            budget.return_value = limit
            driver.kernel()
            options = solve.call_args.kwargs
            assert tuple(options[k] for k in ("longitudinal", "transverse", "combine")) == modes
            assert driver.cache_bytes <= limit
        assert budget.call_count == 4 and driver.cache_bytes == full
        with (patch("XTDDFT.XTDDFT.ad_property.driver.compute", return_value={"original": True}) as original,
              patch.object(ri, "release") as release, patch.object(ri, "_gpu_oom", return_value=False),
              patch.object(ri, "backend", is_gpu=True)):
            solve.side_effect = RuntimeError("cuBLAS status 3")
            assert driver.kernel(use_etfs=True) == {"original": True}
            assert driver.cache_bytes == 0
            release.assert_called_once()
            original.assert_called_once_with(driver, sectors, None, True)
            solve.side_effect = RuntimeError("bad shape")
            with np.testing.assert_raises_regex(RuntimeError, "bad shape"):
                driver.kernel()
            original.assert_called_once()


def test_soc_dispatch():
    # No molecule: check selection of the one-center driver and two-root SI basis.
    td = XTDA.__new__(XTDA)
    td.mf = object()
    td.e, td.v, td.converged, td._raw_v = np.arange(3.), np.eye(3), None, None
    td.derivative_mib = "auto"
    factory = Mock()
    with (patch.object(properties, "_check_solution"),
          patch.object(properties, "SOCSI", type("SOC", (), {"__new__": factory}))):
        for td.accelerate in (False, True, "python"):
            factory.return_value = Mock()
            factory.return_value.mysi.hso = np.eye(9)
            data = properties.PropertyDriver(td, "soc", states=(1, 2)).kernel()
            assert factory.call_args.kwargs["accelerate"] == td.accelerate
            assert data["soc"].shape == (9, 9)
            assert len(td.e) == 3 and len(factory.return_value.xtda.e) == 2
            factory.return_value._assemble.assert_called_once_with(0, 2, 0, printnum=0)


def test_curvature_blocks():
    # Large occupied rows can cap the block even on a device with ample memory.
    assert shared._panel_width(105, 71, 364, 80 << 30) == (24, 0)
    assert shared._panel_width(45, 21, 120, 0) == (24, 0)
    width, size = shared._panel_width(45, 21, 120, 2 << 30)
    assert width == 96 and 0 < size <= 2 << 30
    assert shared._panel_width(45, 21, 120, size-1)[0] == 95


@patch.object(shared, "backend", SimpleNamespace(xp=np))
def test_joint_curvature():
    for n, nac in ((1, False), (0, True), (2, True)):
        result = [(SimpleNamespace(hessian=np.ones((n, 3, 3)) if n else None,
                                   nac_gradient=np.ones((3, 3)) if nac else None), gap)
                  for gap in (.25, .5)]
        blocks = np.arange(2*(n+nac)).reshape(2, -1, 1, 1) * np.ones((3, 3))
        shared._add_curvature(result, blocks)
        for j, (value, gap) in enumerate(result):
            if n:
                np.testing.assert_equal(value.hessian, 1 + blocks[j, :n])
            if nac:
                np.testing.assert_equal(value.nac_gradient, 1 + blocks[j, -1]/gap)
    with np.testing.assert_raises(RuntimeError):
        shared._add_curvature(result, blocks[:, :1])
