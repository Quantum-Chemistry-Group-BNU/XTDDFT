"""Check the optional extension and the reference boundary without an SCF."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from XTDDFT.utils import native, ri_response as ri
from XTDDFT.XTDDFT.ssc import ZFS
from XTDDFT.XTDDFT.ssc import ssc
from XTDDFT.XTDDFT.grad.df_integrals import _bind_gpu, _weights, contract


def test_loader_retries_and_reports_errors():
    lib = SimpleNamespace(xtda=Mock(), ri_k=Mock(), pair_response=Mock())
    with patch.object(native, "library", side_effect=[OSError(), lib, RuntimeError("bad kernel")]):
        assert native.optional_library(False) is None
        assert native.optional_library(False) is lib
        with pytest.raises(RuntimeError, match="bad kernel"):
            native.optional_library(False)
    with patch.object(native.ct, "CDLL", return_value=lib):
        assert native.library.__wrapped__(False) is lib
        assert lib.xtda.restype is native.ct.c_char_p
    with patch.object(native.ct, "CDLL", return_value=SimpleNamespace()), pytest.raises(AttributeError):
        native.library.__wrapped__(False)


def test_trials():
    x = np.arange(12.).reshape(3, 4)
    rows = native.trials(np, x[::-1], 4, None)
    assert rows.flags.c_contiguous
    np.testing.assert_array_equal(rows, x[::-1])
    assert native.trials(np, x[0], 4, None).shape == (1, 4)
    for bad in (x[:0], x[:, :-1], x.astype(np.float32), x[None]):
        with pytest.raises(ValueError):
            native.trials(np, bad, 4, None)
    with pytest.raises(ValueError):
        native.buffers(x[:, ::2])


def test_private_gpu_callback_is_local():
    def external(x, *, axis=0):
        return np.sum(x, axis=axis)

    bound = _bind_gpu(external, np=SimpleNamespace(sum=np.max))
    assert bound([3, 2]) == 3 and external([3, 2]) == 5
    with pytest.raises(RuntimeError, match="missing_callback"):
        _bind_gpu(external, missing_callback=Mock())


def test_derivative_weights():
    rng = np.random.default_rng(50)
    t = rng.normal(size=(7, 4, 4))
    u, v = rng.normal(size=(2, 4, 4))
    terms = [([u], [v], (0., 1., .25), .5)]
    w = .125 * (u @ t @ v.T + u.T @ t @ v)
    expected = .5 * (w + w.swapaxes(1, 2))
    with patch.object(native, "library", side_effect=OSError()):
        np.testing.assert_allclose(_weights(terms, t), expected, rtol=0, atol=1e-12)
    with patch.object(native, "library", side_effect=AssertionError("native kernel requested")):
        np.testing.assert_allclose(_weights(terms, t, use_native=False), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_weights(terms, t), expected, rtol=0, atol=1e-12)


def test_auxiliary_motion():
    """Vary both RI tensors on two synthetic centers, with nonsymmetric densities."""
    def basis(n):
        slices = np.array([[0, 0, 0, 2], [0, 0, 2, n]])
        return SimpleNamespace(natm=2, aoslice_by_atom=lambda: slices)

    mf = SimpleNamespace(mol=basis(4), with_df=SimpleNamespace(auxmol=basis(5)))
    rng = np.random.default_rng(4)
    b = rng.normal(scale=.2, size=(5, 4, 4))
    b += b.swapaxes(1, 2)
    v = rng.normal(size=(5, 5))
    v = v.T @ v + np.eye(5)
    ip = rng.normal(scale=.1, size=(3, 5, 4, 4))
    metric = rng.normal(scale=.1, size=(3, 5, 5))
    metric -= metric.swapaxes(1, 2)
    u, w = rng.normal(size=(2, 4, 4))
    t = np.linalg.solve(v, b.reshape(5, -1)).reshape(b.shape)
    terms = [([u], [w], None, .7), ([u], [w], (0., 1., .25), -.8)]
    result = contract(mf, (t, ip, metric))(None, None, terms)

    # Complex-step differentiation of the scalar energy, independent of the adjoint.
    ao = np.array([1, 1, 0, 0])
    aux = np.array([1, 1, 0, 0, 0])
    expected = []
    for db, dv in zip(ip, metric):
        leg = (aux[:, None, None] - ao[None, :, None]) * db
        bx = b + 1e-20j * (leg + leg.swapaxes(1, 2))
        vx = v + 1e-20j * (aux[None, :] - aux[:, None]) * dv
        tx = np.linalg.solve(vx, bx.reshape(5, -1)).reshape(b.shape)
        energy = (.7*np.einsum("pij,pkl,ij,kl->", bx, tx, u, w)
                  - .2*np.einsum("pij,pkl,ik,jl->", bx, tx, u, w))
        expected.append(energy.imag / 1e-20)
    np.testing.assert_allclose(result, [expected, -np.array(expected)], rtol=0, atol=1e-12)


@pytest.mark.parametrize("use_native", [True, False])
def test_packed_exchange(use_native):
    if use_native:
        if not Path(native.__file__).with_name("cpu.so").is_file():
            pytest.skip("make cpu for the native comparison")
        # An installed but unloadable binary must fail the native comparison.
        lib = native.library(False)
        assert hasattr(lib, "xtda_profile") and hasattr(lib, "xtda_norm_syncs")
    rng = np.random.default_rng(51)
    eri = rng.normal(size=(6, 10))
    weights = rng.normal(size=(4, 4))
    x = rng.normal(size=(5, 3, 4))
    y = ri.exchange(eri, weights, 1, 2, use_native=use_native)(x)

    def indices(n):
        i, j = np.tril_indices(n)
        packed = np.empty((n, n), dtype=int)
        packed[i, j] = packed[j, i] = np.arange(len(i))
        return packed

    dense = eri[indices(3)[:, :, None, None], indices(4)]
    block = 2*(np.arange(3)[:, None] >= 1) + (np.arange(4) < 2)
    factor = weights[block[:, None, :, None], block[None, :, None, :]]
    np.testing.assert_allclose(y, np.einsum("ijab,sjb->sia", dense*factor, x), rtol=0, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.complex64])
def test_python_exchange_precision(dtype):
    eri = np.array([[1. / 3.]])
    apply = ri.exchange(eri, np.ones((4, 4)), 1, 0, use_native=False)
    x = np.array([[[1j if dtype == np.complex64 else 1]]], dtype=dtype)
    result = apply(x)
    assert result.dtype == np.result_type(dtype, np.float64)
    np.testing.assert_allclose(result, x.astype(result.dtype) / 3., rtol=0, atol=1e-15)


def test_batched_spin_spin_action():
    rng = np.random.default_rng(413)
    mol = SimpleNamespace(nao=3)
    dms = list(rng.normal(size=(11, 3, 3)))

    def evaluate(mol, matrices, scripts, **kwargs):
        assert len(matrices) == len(scripts)
        return [np.arange(1., 10.)[:, None, None] * dm * (1 + i % 5)
                for i, dm in enumerate(matrices)]

    with patch.object(ssc.jk, "get_jk", side_effect=evaluate) as jk:
        expected = [ssc._r_action(mol, dm) for dm in dms]
        jk.reset_mock()
        results = list(ssc._actions(mol, iter(dms)))
        assert 1 < jk.call_count < len(dms)
        assert len(results) == len(dms)
        for i, (source, value) in enumerate(results):
            assert source is dms[i]
            np.testing.assert_array_equal(value, expected[i])


def test_zfs_cache_lifetime():
    obj = ZFS.__new__(ZFS)
    obj.soc = SimpleNamespace(accelerate=True)
    assert obj._ssc_class("target") is ssc.SSC
    with patch.object(ssc, "_r_action", return_value=np.zeros((9, 2, 2))) as action:
        mol, dm = object(), np.eye(2)
        driver = obj._ssc_class("all")
        driver._ground_cpu(mol, dm)
        driver._ground_cpu(mol, dm.copy())
        assert action.call_count == 1
        driver._ground_cpu(mol, dm * 2)
        obj._ssc_class("all")._ground_cpu(mol, dm * 2)
        assert action.call_count == 3
