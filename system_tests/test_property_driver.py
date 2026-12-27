"""Public .kernel() API on a small, asymmetric triplet CH2 molecule."""

from copy import copy

import numpy as np
import pytest
from pyscf import dft, gto
from XTDDFT.XTDDFT.ad_property.molecular import Derivatives, Ground
from XTDDFT.XTDDFT.nac import NAC
from XTDDFT.XTDDFT.properties import PropertyDriver
from XTDDFT.XTDDFT.soc import SOCSI

SECTORS = ("xtda", "sf", "xsf")
PROPERTIES = ("gradient", "hessian", "nac", "nac_gradient", "transition_dipole", "dipole_gradient")


@pytest.fixture(scope="module")
def si():
    mol = gto.M(atom="C 0 0 0; H 0 0.95 0.15; H 0.1 -0.75 0.65", basis="sto-3g", spin=2, verbose=0)
    mf = dft.ROKS(mol, xc="HF").run(conv_tol=1e-13, conv_tol_grad=1e-11, max_cycle=200)
    assert mf.converged
    soc = SOCSI(mf, nstates=(2, 2, 2), xsf_method=2, sf_method=2, davidson=False)
    soc.kernel(printnum=0)
    return soc


@pytest.fixture(scope="module")
def reference(si):
    results = {}
    ground = None
    for key in SECTORS:
        results[key] = getattr(si, key).analytic_derivatives(2, ground=ground)
        ground = results[key].ground
    return results


def compare(value, expected):
    np.testing.assert_allclose(value, expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("key", SECTORS)
def test_gradient_and_nac_engines(si, reference, key):
    td, ref = getattr(si, key), reference[key]
    pair = (2, 1)
    assert isinstance(td.nac_method(pair), NAC)
    compare(td.nuc_grad_method(2).kernel(), ref.gradient[1])
    for engine in ("manual", "ad"):
        grad = td.nuc_grad_method(state=2, engine=engine)
        compare(grad.kernel(), ref.gradient[1])
        compare(grad.de, ref.gradient[1])
        nac = td.nac_method(pair, engine=engine)
        compare(nac.kernel()[pair], ref.nac(*pair)[0])
        g2, g1, d21 = nac.kernel_with_gradients(use_etfs=True)
        compare([g1, g2], ref.gradient)
        compare(d21, ref.nac(*pair, use_etfs=True)[0])
        names = ("gradient", "nac", "transition_dipole")
        joint = td.property_method(names, pairs=pair, engine=engine).kernel(use_etfs=True)
        assert set(joint) == set(names)
        assert tuple(joint["gradient"]) == pair
        compare(joint["gradient"][2], g2)
        compare(joint["gradient"][1], g1)
        compare(joint["nac"][pair], d21)
        compare(joint["transition_dipole"][pair], ref.transition_dipole(*pair)[0])


@pytest.mark.parametrize("key", SECTORS)
def test_single_properties(si, reference, key):
    td, ref = getattr(si, key), reference[key]
    compare(td.hessian_method(state=2).kernel(), ref.hessian[1])
    pairs = [(1, 2), (2, 1), (0, 2), (1, 1)]
    nac = td.nac_method(pairs, engine="ad").kernel()
    dnac = td.nac_grad_method(pairs).kernel()
    mu = td.transition_dipole_method(pairs).kernel()
    dmu = td.transition_dipole_grad_method(pairs).kernel()
    for pair in pairs:
        compare(nac[pair], ref.nac(*pair)[0])
        compare(dnac[pair], ref.nac(*pair)[1])
        compare(mu[pair], ref.transition_dipole(*pair)[0])
        compare(dmu[pair], ref.transition_dipole(*pair)[1])


def test_shared_responses(si, reference, monkeypatch):
    expected = si.analytic_derivatives(responses=reference)
    compare(si.soc_method().kernel(), si.mysi.hso)
    compare(si.soc_grad_method().kernel(), expected.gradient)
    assert si.cal_osc
    calls = []
    original = Ground.__init__

    def record(self, td, order, **kwargs):
        calls.append(order)
        original(self, td, order, **kwargs)

    monkeypatch.setattr(Ground, "__init__", record)
    names = PROPERTIES + ("soc", "soc_gradient")
    for source in (si, [si.xtda, si.sf, si.xsf]):
        calls.clear()
        data = PropertyDriver(source, names, states=(2, 1), pairs=(1, 2)).kernel()
        assert calls == [2]
        assert set(data) == {*SECTORS, "soc", "soc_gradient"}
        compare(data["soc"], expected.hso)
        compare(data["soc_gradient"], expected.gradient)
        for key in SECTORS:
            ref = reference[key]
            result = data[key]
            assert set(result) == set(PROPERTIES)
            for state in (2, 1):
                compare(result["gradient"][state], ref.gradient[state - 1])
                compare(result["hessian"][state], ref.hessian[state - 1])
            pair = (1, 2)
            for name, target in zip(PROPERTIES[2:], (*ref.nac(*pair), *ref.transition_dipole(*pair))):
                compare(result[name][pair], target)


def test_selective_response(si, reference, monkeypatch):
    td = si.xtda

    def unexpected(*args, **kwargs):
        pytest.fail("Unrequested response was evaluated")

    monkeypatch.setattr(Ground, "_second", unexpected)
    monkeypatch.setattr(Derivatives, "_amplitudes", unexpected)
    compare(td.nuc_grad_method(2, engine="ad", grid_response=True).kernel(), reference["xtda"].gradient[1])
    pair = (0, 2)
    compare(td.nac_method(pair, engine="ad").kernel()[pair], reference["xtda"].nac(*pair)[0])
    monkeypatch.setattr(Ground, "__init__", unexpected)
    compare(td.nuc_grad_method(2, engine="ad").kernel(atmlst=[1]), reference["xtda"].gradient[1, [1]])
    assert set(td.property_method("transition_dipole", pairs=(1, 2)).kernel()) == {"transition_dipole"}
    assert set(si.property_method("soc", engine="manual").kernel()) == {"soc"}


def test_sparse_roots(si):
    td = copy(si.xsf)
    td.kernel(nstates=3, remove=True)
    ref = td.analytic_derivatives(3)
    data = td.property_method(PROPERTIES, states=3, pairs=(3, 1)).kernel()
    assert list(data["hessian"]) == [3]
    compare(data["gradient"][3], ref.gradient[2])
    compare(data["hessian"][3], ref.hessian[2])
    compare(data["nac_gradient"][3, 1], ref.nac(3, 1)[1])
    compare(data["dipole_gradient"][3, 1], ref.transition_dipole(3, 1)[1])


def test_invalid_requests(si):
    td = si.sf
    with pytest.raises(ValueError, match="engine"):
        td.nuc_grad_method(engine="other")
    with pytest.raises(NotImplementedError, match="ad"):
        td.hessian_method(engine="manual")
    with pytest.raises(ValueError, match="step"):
        td.nac_method(engine="ad", step=0.01)
    with pytest.raises(ValueError, match="pairs"):
        td.property_method("nac")
    with pytest.raises(ValueError, match="unknown"):
        td.property_method("other")
    with pytest.raises(ValueError, match="positive"):
        td.hessian_method(0)
    with pytest.raises(ValueError, match="available"):
        td.hessian_method(3).kernel()
    with pytest.raises(ValueError, match="Duplicate"):
        PropertyDriver([td, td], "soc").kernel()
    with pytest.raises(RuntimeError, match="kernel"):
        SOCSI(td.mf).soc_grad_method().kernel()


def test_soc_space_and_input_ownership(si, monkeypatch):
    """Using the requested SI space must leave the original TDA solution intact."""
    inputs = [si.xtda, si.sf, si.xsf]

    def unexpected(*args, **kwargs):
        pytest.fail("An existing TDA problem was solved a second time")

    for td in inputs:
        monkeypatch.setattr(td, "kernel", unexpected)
    short = PropertyDriver(inputs, ("soc", "soc_gradient"), states=1).kernel()
    # In each spin projection retain the first root plus all reference components.
    idx = np.r_[0, 2:5, 5:21:2]
    compare(short["soc"], si.mysi.hso[np.ix_(idx, idx)])
    compare(short["soc_gradient"], si.soc_grad_method().kernel()[..., idx[:, None], idx])
    for td in inputs:
        assert td.nstates == 2 and td.v.shape[1] == len(td.e) == 2
    ground = SOCSI(si.mf, nstates=(0, 0, 0), cal_osc=False)
    ground.kernel(printnum=0)
    assert ground.soc_method().kernel().shape == (3, 3)
    compare(ground.soc_grad_method().kernel(), np.zeros((3, 3, 3, 3)))


def test_reference_nac_and_single_dipole(si, reference):
    td = si.xtda
    pair = (0, 2)
    ref = reference["xtda"]
    for engine in ("manual", "ad"):
        compare(td.nac_method(pair, engine=engine).kernel()[pair], ref.nac(*pair)[0])
        compare(td.transition_dipole_method(pair, engine=engine).kernel()[pair], ref.transition_dipole(*pair)[0])
    result = td.property_method(("nac", "dipole_gradient"), pairs=pair).kernel()
    compare(result["nac"][pair], ref.nac(*pair)[0])
    compare(result["dipole_gradient"][pair], ref.transition_dipole(*pair)[1])


def test_soc_rejects_misordered_or_incomplete_responses(si, reference):
    ground = reference["xsf"].ground
    reordered = Derivatives(si.xsf, roots=(2, 1), order=1, ground=ground)
    with pytest.raises(ValueError, match="SOCSI order"):
        si.analytic_derivatives(responses={"xsf": reordered})
    first_order = Derivatives(si.xsf, order=1, ground=ground, amplitudes=False)
    with pytest.raises(ValueError, match="CP-TDA"):
        si.analytic_derivatives(responses={"xsf": first_order})
    with pytest.raises(ValueError, match="CP-TDA"):
        first_order.transition_dipole(1, 2)
