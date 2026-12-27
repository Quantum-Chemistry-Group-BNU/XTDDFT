from pathlib import Path
from copy import deepcopy
from functools import lru_cache
import sys
from io import StringIO
import re

import numpy as np
import pytest
from pyscf import dft, gto


ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = ROOT.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from XTDDFT.XTDDFT.sf_tda_up import SF_TDA_up
from XTDDFT.XTDDFT.xsf_tda_down import XSF_TDA_down
from XTDDFT.XTDDFT.xtda import XTDA
from XTDDFT.utils import unit


# Small triplet CH2 reference with closed, open, and virtual orbital blocks.
ATOM = (
    ("C", (0.00,  0.00,  0.00)),
    ("H", (0.00,  0.95,  0.15)),
    ("H", (0.10, -0.75,  0.65)),
)
CASES = (
    ("roks", "sc", 0),
    ("uks", "sc", 0),
    ("roks", "sfu", 0),
    ("uks", "sfu", 0),
    ("roks", "sfd", 0),
    ("uks", "sfd", 0),
    ("roks", "sfu", 1),
    ("uks", "sfu", 1),
    ("roks", "sfd", 1),
    ("uks", "sfd", 2),
)


@pytest.mark.parametrize("spin, charge", [(2, 0), (3, 1)])
def test_molecular_derivative_api(spin, charge):
    from XTDDFT.XTDDFT.nac import nac_roks_sc, nac_roks_sfu, nac_roks_xsf
    from XTDDFT.XTDDFT.optimize._geometry import _excited_overlap_matrix
    from XTDDFT.XTDDFT.soc import SOCSI

    mol = gto.M(atom=ATOM, spin=spin, charge=charge, basis="sto-3g", verbose=0)
    mf = dft.ROKS(mol, xc="HF").run(conv_tol=1e-13, conv_tol_grad=1e-11, max_cycle=200)
    assert mf.converged
    soc = SOCSI(mf, nstates=(2, 2, 2), xsf_method=2, sf_method=2, davidson=False)
    with pytest.raises(RuntimeError, match="kernel"):
        soc.analytic_derivatives()
    soc.kernel(printnum=0)
    responses = {}
    ground = None
    for name in ("xtda", "sf", "xsf"):
        td = getattr(soc, name)
        r = responses[name] = td.analytic_derivatives(ground=ground)
        ground = r.ground
        np.testing.assert_allclose(r.gradient[0], td.nuc_grad_method(1).kernel(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(r.hessian, r.hessian.swapaxes(1, 2), atol=1e-10, rtol=0)
        d, jac = r.nac(1, 2)
        g1, g2, d12 = td.analytic_pair(1, 2)
        np.testing.assert_allclose(td.analytic_gradient(), r.gradient[0], atol=1e-9, rtol=0)
        np.testing.assert_allclose([g1, g2], r.gradient[:2], atol=1e-9, rtol=0)
        np.testing.assert_allclose(d12, d, atol=1e-9, rtol=0)
        np.testing.assert_allclose(td.analytic_nac(1, 2), d, atol=1e-9, rtol=0)
        with pytest.raises(ValueError, match="distinct"):
            td.analytic_pair(1, 1)
        np.testing.assert_allclose(r.nac(2, 1)[0], -d, atol=1e-10, rtol=0)
        np.testing.assert_allclose(r.nac(2, 1)[1], -jac, atol=1e-9, rtol=0)
        mu, dmu = r.transition_dipole(1, 2)
        np.testing.assert_allclose(mu, td.transition_dipole_matrix()[0, 1], atol=1e-12, rtol=0)
        np.testing.assert_allclose(dmu.sum(axis=0), 0, atol=1e-10, rtol=0)

    result = soc.analytic_derivatives(responses=responses)
    n = 7 * (spin + 1)
    assert result.gradient.shape == (3, 3, n, n)
    assert result.gradient.dtype == np.complex128
    assert np.max(abs(result.gradient.imag)) > 1e-7
    np.testing.assert_allclose(result.gradient.sum(0), 0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.dipole_gradient.sum(0), 0, atol=1e-10, rtol=0)

    # 沿第二个原子的 y 方向，用旧接口直接复核一整列核响应，按跨几何重叠定相。
    def sample(h):
        xyz = mol.atom_coords()
        xyz[1, 1] += h
        other = mol.set_geom_(xyz, unit="Bohr", inplace=False)
        ref = dft.ROKS(other, xc="HF").run(dm0=mf.make_rdm1(), conv_tol=1e-13, conv_tol_grad=1e-12,
                                           max_cycle=200)
        assert ref.converged
        trial = SOCSI(ref, nstates=(2, 2, 2), xsf_method=2, sf_method=2, davidson=False)
        trial.kernel(printnum=0)
        signs, values = {}, {}
        for name, module in (("xsf", nac_roks_xsf), ("xtda", nac_roks_sc), ("sf", nac_roks_sfu)):
            td = getattr(trial, name)
            ov = _excited_overlap_matrix(getattr(soc, name), td).diagonal()
            assert np.min(abs(ov)) > .99
            signs[name] = np.sign(ov)
            parity = signs[name].prod()
            d = module.AnalyticNAC(td, pairs=[(1, 2)]).kernel()[1, 2]
            values[name] = np.r_[td.nuc_grad_method(1).kernel().ravel(), parity * d.ravel(),
                                 parity * td.transition_dipole_matrix()[0, 1]]
        phase = np.r_[np.tile(signs["xsf"], spin - 1), np.ones(spin + 1),
                      np.tile(signs["xtda"], spin + 1), np.tile(signs["sf"], spin + 3)]
        values["soc"] = trial.mysi.hso * phase[:, None] * phase
        return values

    step = 1e-4
    p, m = sample(step), sample(-step)
    p2, m2 = sample(2 * step), sample(-2 * step)
    fd = {k: (8 * (p[k] - m[k]) - p2[k] + m2[k]) / (12 * step) for k in p}
    for name, r in responses.items():
        actual = np.r_[r.hessian[0, :, 4], r.nac(1, 2)[1][:, 4], r.transition_dipole(1, 2)[1][1, 1]]
        np.testing.assert_allclose(actual, fd[name], atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.gradient[1, 1], fd["soc"], atol=1e-9, rtol=0)


def test_unrestricted_pair_adjoint():
    """Independent alpha and beta rotations must agree with implicit differentiation."""
    mol = gto.M(atom=ATOM, spin=2, basis="sto-3g", verbose=0)
    mf = dft.UKS(mol, xc="HF").density_fit(auxbasis="weigend")
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-11, direct_scf_tol=1e-16, max_cycle=200)
    assert mf.converged
    for solver in (XTDA, SF_TDA_up, XSF_TDA_down):
        opts = {} if solver is XTDA else dict(method=2)
        if solver is XSF_TDA_down:
            opts["SA"] = 0
        td = solver(mf, davidson=False, **opts)
        td.kernel(nstates=2)
        ref = td.analytic_derivatives(order=1)
        g2, g1, d21 = td.analytic_pair(2, 1, use_etfs=True)
        for engine in ("manual", "ad"):
            values = td.nac_method((2, 1), engine=engine).kernel(use_etfs=True)
            np.testing.assert_allclose(values[2, 1], d21, atol=1e-9, rtol=0)
        np.testing.assert_allclose(td.analytic_gradient(2), ref.gradient[1], atol=1e-9, rtol=0)
        np.testing.assert_allclose([g1, g2], ref.gradient, atol=1e-9, rtol=0)
        np.testing.assert_allclose(d21, ref.nac(2, 1, use_etfs=True), atol=1e-9, rtol=0)
        np.testing.assert_allclose(td.analytic_nac(2, 1, use_etfs=True), d21, atol=1e-9, rtol=0)


def test_moving_becke_response():
    """A collinear SF root needs only Kxc, including its moving-grid Hessian."""
    mol = gto.M(atom=ATOM, spin=2, basis="sto-3g", verbose=0)

    def solve(m):
        mf = dft.UKS(m, xc="pbe0")
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-12, max_cycle=200)
        assert mf.converged
        td = SF_TDA_up(mf, method=2, davidson=False)
        td.kernel(nstates=2)
        return td

    td = solve(mol)
    r = td.analytic_derivatives(2, grid_response=True)
    moving = td.property_method(("gradient", "nac"), pairs=(2, 1), engine="ad", grid_response=True).kernel()
    np.testing.assert_allclose(moving["gradient"][2], r.gradient[1], atol=1e-9, rtol=0)
    np.testing.assert_allclose(moving["nac"][2, 1], r.nac(2, 1)[0], atol=1e-9, rtol=0)
    grad = td.mf.nuc_grad_method()
    grad.grid_response = True
    np.testing.assert_allclose(r.ground.gradient.reshape(3, 3), grad.kernel(), atol=1e-9, rtol=0)
    np.testing.assert_allclose(r.gradient.sum(1), 0, atol=1e-10, rtol=0)
    for mat in (r.hessian, r.nac(1, 2)[1]):
        np.testing.assert_allclose(mat.reshape(-1, 3, 3).sum(1), 0, atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match="grid response"):
        td.analytic_derivatives(2, ground=r.ground, grid_response=False)

    def sample(h):
        coords = mol.atom_coords()
        coords[1, 1] += h
        displaced = solve(mol.set_geom_(coords, unit="Bohr", inplace=False))
        first = displaced.analytic_derivatives(2, order=1, grid_response=True)
        return np.column_stack((displaced.e + displaced.mf.e_tot, first.gradient.reshape(2, 9)))

    h = 0.0005
    fd = (8 * (sample(h) - sample(-h)) - sample(2*h) + sample(-2*h)) / (12*h)
    np.testing.assert_allclose(r.gradient[:, 1, 1], fd[:, 0], atol=1e-7, rtol=0)
    np.testing.assert_allclose(r.hessian[:, :, 4], fd[:, 1:], atol=1e-7, rtol=0)


@pytest.mark.parametrize("nblock", [2, 4])
def test_cpu_tda_derivative_batch_keeps_exchange_direction(nblock):
    from pyscf import lib
    from pyscf.grad import rhf as grad
    from XTDDFT.XTDDFT.grad._backend import (
        cpu_td_full_range_jk_derivatives, supports_cpu_full_range_jk_derivatives,
    )

    if not supports_cpu_full_range_jk_derivatives():
        pytest.skip("PySCF does not expose the combined screened derivative operator")
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="6-31g", verbose=0)
    rng = np.random.default_rng(82)
    densities = rng.normal(size=(2, nblock, mol.nao, mol.nao))
    if nblock == 4:
        densities[:, 3] = densities[:, 2].swapaxes(-1, -2)
    dm = densities.reshape(-1, mol.nao, mol.nao)
    extra = rng.normal(size=(2, mol.nao, mol.nao))
    with lib.with_omp_threads(2):
        j, k, k_extra = cpu_td_full_range_jk_derivatives(mol, dm, extra)
        ref_j, ref_k = grad.get_jk(mol, dm)
        ref_extra = grad.get_k(mol, extra)
    np.testing.assert_allclose(j, ref_j.reshape(2, nblock, 3, mol.nao, mol.nao).sum(axis=0),
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(k, ref_k, atol=1e-12, rtol=0)
    np.testing.assert_allclose(k_extra, ref_extra, atol=1e-12, rtol=0)


def build_mf(reference, atom=ATOM):
    mol = gto.M(
        atom=atom,
        unit="Angstrom",
        spin=2,
        charge=0,
        basis="sto3g",
        verbose=0,
    )
    mf = dft.ROKS(mol) if reference == "roks" else dft.UKS(mol)
    mf.xc = "b3lyp"
    mf.conv_tol = 1e-11
    mf.grids.level = 4  # Level 3 fails the existing total-gradient tolerance.
    mf.kernel()
    assert mf.converged
    return mf


@pytest.fixture(scope="module")
def solve_td():
    # The six channels share two references at each of three geometries.
    cached_mf = lru_cache(maxsize=6)(build_mf)

    def solve(reference, channel, method, atom=ATOM, nstates=1):
        geometry = tuple((symbol, tuple(coord)) for symbol, coord in atom)
        # Solvers may mutate their reference: never expose the cached object.
        mf = deepcopy(cached_mf(reference, geometry))
        if channel == "sc":
            td = XTDA(mf, davidson=True)
        elif channel == "sfu":
            td = SF_TDA_up(mf, method=method, davidson=True, collinear_samples=20)
        else:
            td = XSF_TDA_down(mf, method=method, davidson=True, collinear_samples=20)
        td.kernel(nstates=nstates)
        return td

    yield solve
    cached_mf.cache_clear()


@pytest.mark.parametrize("reference,channel,method", (
    ("roks", "sc", 0), ("uks", "sc", 0),
    ("roks", "sfu", 1), ("uks", "sfu", 1), ("uks", "sfd", 1),
))
def test_gradient_pair_reuses_reference_xc(reference, channel, method, solve_td, monkeypatch):
    from XTDDFT.XTDDFT.optimize.MECI import _analytic_nac_driver, _gradient_pair_scope, _state_gradient_pair

    if method == 1:
        pytest.importorskip("mcfun")
    td = solve_td(reference, channel, method, nstates=2)
    assert np.all(td.converged)
    assert td._fock_mo is not None
    monkeypatch.setattr("XTDDFT.XTDDFT.base._get_mo_fock", lambda *a: pytest.fail("duplicate Fock"))
    expected = _state_gradient_pair(td, (1, 2), reuse_xc=False)
    stats = {}
    driver = _analytic_nac_driver(td)
    ref = driver(td, (1, 2)).kernel()[1, 2]
    with _gradient_pair_scope(td, (1, 2), xc_stats=stats) as actual:
        cache = td._meci_xc_blocks
        hits = cache["hits"]
        d = driver(td, (1, 2)).kernel()[1, 2]
        assert cache["hits"] > hits
        np.testing.assert_allclose(d, ref, atol=1e-9, rtol=0)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    assert 0 < hits <= stats["misses"]
    assert not hasattr(td, "_meci_xc_blocks")


@pytest.mark.parametrize("reference,channel,method", CASES)
def test_analytic_gradient_smoke(reference, channel, method, solve_td):
    td = solve_td(reference, channel, method)
    mo_coeff = np.array(td.mf.mo_coeff, copy=True)
    mo_occ = np.array(td.mf.mo_occ, copy=True)

    gradient_method = td.nuc_grad_method(state=1)
    gradient_method.verbose = 4
    gradient_method.stdout = StringIO()
    gradient = gradient_method.kernel()
    output = gradient_method.stdout.getvalue()
    match = re.search(r"Z-vector GMRES matvec calls: (\d+)", output)
    assert match is not None and int(match[1]) > 0, output

    assert gradient.shape == (len(ATOM), 3)
    assert np.isfinite(gradient).all()
    np.testing.assert_allclose(td.mf.mo_coeff, mo_coeff)
    np.testing.assert_allclose(td.mf.mo_occ, mo_occ)


def test_uks_sc_analytic_gradient_honors_nontrivial_atmlst(solve_td):
    td = solve_td("uks", "sc", 0)
    gradient_method = td.nuc_grad_method(state=1)

    full = gradient_method.kernel()
    selected = gradient_method.kernel(atmlst=[2, 0])

    assert selected.shape == (2, 3)
    np.testing.assert_allclose(selected, full[[2, 0]], atol=1e-12, rtol=1e-12)


def displaced_atom(atom_index, axis, displacement):
    atom = [(symbol, np.array(coord, dtype=float)) for symbol, coord in ATOM]
    atom[atom_index][1][axis] += displacement
    return atom


@pytest.mark.slow
@pytest.mark.parametrize("reference,channel,method", CASES)
def test_analytic_gradient_matches_one_coordinate_finite_difference(
    reference, channel, method, solve_td
):
    atom_index, axis, step = 1, 1, 1e-3
    td = solve_td(reference, channel, method)
    analytic = td.nuc_grad_method(state=1).kernel()[atom_index, axis]

    td_plus = solve_td(
        reference, channel, method, displaced_atom(atom_index, axis, step)
    )
    td_minus = solve_td(
        reference, channel, method, displaced_atom(atom_index, axis, -step)
    )
    energy_plus = td_plus.mf.e_tot + td_plus.e[0]
    energy_minus = td_minus.mf.e_tot + td_minus.e[0]
    finite_difference = (energy_plus - energy_minus) / (2 * step / unit.bohr)

    assert analytic == pytest.approx(finite_difference, abs=5e-4, rel=5e-3)


@pytest.mark.parametrize("channel", ["sfd", "sfu"])
@pytest.mark.parametrize("omega", [None, 0.3])
@pytest.mark.parametrize("reference", ["uks", "roks"])
def test_df_dense_sf_exchange_matches_df_jk(channel, omega, reference):
    """Dense SF must use the same fitted exchange as the Davidson response."""
    from scipy.linalg import fractional_matrix_power
    from XTDDFT.XTDDFT.sf_tda_up import add_hf_a_b2a
    from XTDDFT.XTDDFT.xsf_tda_down import add_hf_a_a2b

    mol = gto.M(atom=ATOM, spin=2, basis="sto3g", verbose=0)
    mf = (dft.ROKS(mol) if reference == "roks" else dft.UKS(mol)).density_fit(auxbasis="weigend")
    coeff = fractional_matrix_power(mol.intor("int1e_ovlp"), -0.5)
    mf.mo_coeff = coeff if reference == "roks" else np.stack((coeff, coeff))
    occupied, virtual = coeff[:, :2], coeff[:, 2:5]
    build = add_hf_a_a2b if channel == "sfd" else add_hf_a_b2a
    actual = build(np.zeros((2, 3, 2, 3)), mf, occupied, virtual,
                   2, 3, hyb=0.4, omega=omega)
    expected = np.empty_like(actual)
    for j in range(2):
        for b in range(3):
            dm = np.outer(virtual[:, b], occupied[:, j])
            k = mf.get_k(mol, dm, hermi=0, omega=omega)
            expected[:, :, j, b] = -0.4 * (virtual.T @ k @ occupied).T
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)


def test_uks_sfd_pure_functional_gradient_smoke():
    """Unequal alpha/beta occupied sizes expose a transposed Q contraction."""
    mol = gto.M(atom=ATOM, spin=2, basis="sto3g", verbose=0)
    mf = dft.UKS(mol)
    mf.xc = "pbe"
    mf.grids.level = 1
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    td = XSF_TDA_down(mf, method=2, davidson=True)
    td.kernel(nstates=1)
    gradient = td.nuc_grad_method().kernel()
    assert gradient.shape == (3, 3)
    assert np.isfinite(gradient).all()


@pytest.fixture
def gpu_df_backend():
    """Enable CUDA only for the explicit server-side DF regression cases."""
    cp = pytest.importorskip("cupy")
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA runtime is unavailable")
    if device_count == 0:
        pytest.skip("No CUDA device")
    pytest.importorskip("gpu4pyscf")
    from XTDDFT.utils.backend import backend, set_backend
    previous = backend.mode
    set_backend("gpu")
    try:
        yield cp
    finally:
        set_backend(previous)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("channel,method", [("sc", 0), ("sfd", 1), ("sfu", 1),
                                            ("sfd", 2), ("sfu", 2)])
@pytest.mark.parametrize("xc", ["pbe", "b3lyp", "cam-b3lyp"])
@pytest.mark.parametrize("reference", ["uks", "roks"])
def test_gpu_df_gradient_finite_difference(gpu_df_backend, channel, method, xc, reference):
    """Run on CUDA: pure/hybrid/RSH, both SF kernels, and SC with the same DF energy."""
    cp = gpu_df_backend

    def solve(atom):
        mol = gto.M(atom=atom, spin=2, basis="sto3g", unit="Angstrom", verbose=0)
        mf = (dft.ROKS(mol) if reference == "roks" else dft.UKS(mol))
        mf = mf.to_gpu().density_fit(auxbasis="weigend")
        mf.xc = xc
        mf.grids.level = 4
        mf.conv_tol = 1e-12
        mf.max_cycle = 200
        mf.kernel()
        assert mf.converged
        if channel == "sc":
            td = XTDA(mf, davidson=True)
        elif channel == "sfd":
            td = XSF_TDA_down(mf, method=method, davidson=True, collinear_samples=24)
        else:
            td = SF_TDA_up(mf, method=method, davidson=True, collinear_samples=24)
        td.kernel(nstates=3)
        assert np.asarray(td.converged).all()
        return td

    def scalar(value):
        return float(cp.asnumpy(value)) if isinstance(value, cp.ndarray) else float(value)

    td = solve(ATOM)
    grad = td.nuc_grad_method(state=1)
    full = cp.asnumpy(grad.kernel())
    assert np.isfinite(full).all()
    np.testing.assert_allclose(cp.asnumpy(grad.kernel(atmlst=[2, 0])),
                               full[[2, 0]], atol=1e-8, rtol=1e-8)
    # A root crossing would invalidate a fixed-root finite difference.
    assert scalar(td.e[1] - td.e[0]) > 1e-5
    step = 1e-3  # Angstrom; returned gradient is Hartree/Bohr.
    plus = solve(displaced_atom(1, 1, step))
    minus = solve(displaced_atom(1, 1, -step))
    def ao_transitions(state):
        # Compare physical transition functions, not MO coefficients whose
        # phases may change independently at the displaced geometries.
        from XTDDFT.utils.backend import asnumpy
        coeff = asnumpy(state.ctx.mo_coeff)
        occ = asnumpy(state.ctx.mo_occ)
        if channel == "sc":
            if reference == "roks":
                a, b = state._full_spin_conserving_amplitudes(asnumpy(state.v[:, :1]))
                amplitudes = (a[0], b[0])
            else:
                amplitudes = state._unrestricted_ground_amplitudes(0)
            blocks = [(0, 0, amplitudes[0]), (1, 1, amplitudes[1])]
        elif channel == "sfd":
            blocks = [(0, 1, state._spinflip_amplitude_matrix_u(0))]
        else:
            blocks = [(1, 0, state._state_amplitude(0))]
        return [coeff[h][:, occ[h] > 0] @ amplitude
                @ coeff[p][:, occ[p] == 0].T for h, p, amplitude in blocks]

    reference_transitions = ao_transitions(td)
    def norm(state, transitions):
        overlap = state.mol.intor("int1e_ovlp")
        return sum(np.einsum("ij,ij->", t, overlap @ t @ overlap.T) for t in transitions)
    for other in (plus, minus):
        cross = gto.intor_cross("int1e_ovlp", td.mol, other.mol)
        other_transitions = ao_transitions(other)
        overlap = abs(sum(np.einsum("ij,ij->", left, cross @ right @ cross.T)
                          for left, right in zip(reference_transitions, other_transitions)))
        overlap /= np.sqrt(norm(td, reference_transitions) * norm(other, other_transitions))
        assert overlap > 0.9, "Possible root change: inspect displaced states"
    fd = (scalar(plus.mf.e_tot + plus.e[0])
          - scalar(minus.mf.e_tot + minus.e[0])) / (2 * step / unit.bohr)
    assert full[1, 1] == pytest.approx(fd, abs=5e-4, rel=5e-3)


def test_roks_df_correction_integrals_match_reference():
    """XSFD's dense correction must fit both its HF Fock and four-index ERIs."""
    from XTDDFT.XTDDFT.base import _make_rohf_reference_mf, _ao2mo_full_gamma
    from scipy.linalg import fractional_matrix_power

    mol = gto.M(atom=ATOM, spin=2, basis="sto3g", verbose=0)
    mf = dft.ROKS(mol).density_fit(auxbasis="weigend")
    coeff = fractional_matrix_power(mol.intor("int1e_ovlp"), -0.5)
    dm = coeff[:, :3] @ coeff[:, :3].T
    hf = _make_rohf_reference_mf(mf)
    np.testing.assert_allclose(hf.get_jk(mol, dm), mf.get_jk(mol, dm), atol=1e-10)
    expected = mf.with_df.ao2mo([coeff] * 4, compact=False)
    np.testing.assert_allclose(_ao2mo_full_gamma(mf, coeff).reshape(expected.shape),
                               expected, atol=1e-10)


@pytest.mark.parametrize("channel", ["sc", "sfd", "sfu"])
def test_roks_df_dense_and_davidson_energies_agree(channel):
    mol = gto.M(atom=ATOM, spin=2, basis="sto3g", verbose=0)
    mf = dft.ROKS(mol).density_fit(auxbasis="weigend")
    mf.xc = "b3lyp"
    mf.grids.level = 1
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    energies = []
    for davidson in (False, True):
        if channel == "sc":
            td = XTDA(mf, davidson=davidson, use_delta_a=True)
        elif channel == "sfd":
            td = XSF_TDA_down(mf, method=2, davidson=davidson, SA=3)
        else:
            td = SF_TDA_up(mf, method=2, davidson=davidson)
        td.kernel(nstates=3)
        energies.append(np.asarray(td.e)[:3])
    np.testing.assert_allclose(*energies, atol=1e-8, rtol=1e-7)


@pytest.mark.gpu
def test_gpu_xsc_correction_pair_normalization(gpu_df_backend):
    """The mixed-pair correction equals polarization of the old RHF expression."""
    from XTDDFT.XTDDFT.grad.gradient_roks_sc import jk_energies_per_atom
    from gpu4pyscf.df.grad import tduks as df_grad
    from gpu4pyscf.grad import tduks as direct_grad
    from types import SimpleNamespace

    cp = gpu_df_backend
    mol = gto.M(atom=ATOM, spin=2, basis="sto3g", verbose=0)
    rng = np.random.default_rng(17)
    a, b = cp.asarray(rng.normal(size=(2, mol.nao, mol.nao)))
    a, b = a + a.T, b + b.T
    for fitted in (False, True):
        mf = dft.ROKS(mol).to_gpu()
        if fitted:
            mf = mf.density_fit(auxbasis="weigend")
            mf.with_df.build()
        grad = SimpleNamespace(base=SimpleNamespace(_scf=mf), auxbasis_response=True)
        get_veff = (df_grad if fitted else direct_grad).Gradients.get_veff
        def quadratic(dm):
            # A closed-shell density has two equal spin components.
            spin_dm = cp.stack((dm / 2, dm / 2)) if fitted else dm
            return get_veff(grad, mol, spin_dm, j_factor=0., k_factor=-1., hermi=1)
        expected = 4 * (quadratic(a + b) - quadratic(a) - quadratic(b))
        actual = jk_energies_per_atom(mf, [[a, b]], [0.], [-4.], hermi=1,
                                      sum_results=True)
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("channel,method", [("sc", 0), ("sfd", 1), ("sfu", 1),
                                            ("sfd", 2), ("sfu", 2)])
@pytest.mark.parametrize("xc", ["pbe", "b3lyp", "cam-b3lyp"])
@pytest.mark.parametrize("reference", ["uks", "roks"])
def test_cpu_df_gradient_finite_difference(channel, method, xc, reference):
    def solve(atom):
        mol = gto.M(atom=atom, spin=2, basis="sto3g", unit="Angstrom", verbose=0)
        mf = (dft.ROKS(mol) if reference == "roks" else dft.UKS(mol))
        mf = mf.density_fit(auxbasis="weigend")
        mf.xc, mf.grids.level, mf.conv_tol = xc, 4, 1e-12
        mf.kernel()
        assert mf.converged
        if channel == "sc":
            td = XTDA(mf, davidson=True)
        elif channel == "sfd":
            td = XSF_TDA_down(mf, method=method, davidson=True, collinear_samples=24)
        else:
            td = SF_TDA_up(mf, method=method, davidson=True, collinear_samples=24)
        td.kernel(nstates=2)
        assert np.asarray(td.converged).all()
        assert td.e[1] - td.e[0] > 1e-5
        return td

    td = solve(ATOM)
    gradient = td.nuc_grad_method(state=1)
    full = gradient.kernel()
    assert np.isfinite(full).all()
    np.testing.assert_allclose(gradient.kernel(atmlst=[2, 0]), full[[2, 0]], atol=1e-9)
    step = 1e-3
    plus = solve(displaced_atom(1, 1, step))
    minus = solve(displaced_atom(1, 1, -step))
    fd = (plus.mf.e_tot + plus.e[0] - minus.mf.e_tot - minus.e[0]) / (2 * step / unit.bohr)
    assert full[1, 1] == pytest.approx(fd, abs=5e-4, rel=5e-3)


@pytest.mark.parametrize("spin_conserving", [False, True])
@pytest.mark.parametrize("omega", [0., 0.3])
def test_cpu_df_aux_response_matches_auxiliary_center_finite_difference(spin_conserving, omega):
    """Move only an auxiliary center: isolate the three-center/metric response."""
    from pyscf import df
    from XTDDFT.XTDDFT.grad._backend import cpu_df_get_jk, cpu_df_td_aux

    mol = gto.M(atom=ATOM, spin=2, basis="sto3g", verbose=0)
    mf = dft.UKS(mol).density_fit(auxbasis="weigend")
    mf.with_df.build()
    auxmol = mf.with_df.auxmol
    rng = np.random.default_rng(21)
    raw = rng.normal(size=(6, mol.nao, mol.nao)) * 0.1
    pa, pb = (d @ d.T for d in raw[:2])
    qa, qb = (d + d.T for d in raw[2:4])
    xa, xb = raw[4:]
    scale = 0.5 if spin_conserving else 0.25
    densities = np.stack((pa, qa, xa, xa.T, pb, qb, xb, xb.T)
                         if spin_conserving else (pa, qa, pb, qb))
    hyb, alpha = 0.2, 0.65
    vj, vk = cpu_df_get_jk(mf.nuc_grad_method(), densities, hyb, alpha, omega)
    actual = cpu_df_td_aux(vj, vk, scale)
    if not spin_conserving:
        _, vkx = cpu_df_get_jk(mf.nuc_grad_method(), np.stack((xa, xa.T)),
                               hyb, alpha, omega, with_j=False)
        actual -= vkx.aux[0, 1] + vkx.aux[1, 0]

    def energy(aux):
        def eri(w):
            with mol.with_range_coulomb(w), aux.with_range_coulomb(w):
                three = df.incore.aux_e2(mol, aux, intor="int3c2e", aosym="s1")
                metric = aux.intor("int2c2e")
            three = three.reshape(mol.nao**2, -1)
            return (three @ np.linalg.solve(metric, three.T)).reshape((mol.nao,) * 4)
        full = eri(0.)
        exchange = hyb * full
        if omega:
            exchange += (alpha - hyb) * eri(omega)
        def j(a, b):
            return np.einsum("ijkl,ji,lk->", full, a, b)
        def k(a, b):
            return np.einsum("ijkl,li,jk->", exchange, a, b)
        value = 0.5*j(pa+pb, pa+pb) + scale*j(pa+pb, qa+qb)
        value -= 0.5*(k(pa, pa)+k(pb, pb)) + scale*(k(pa, qa)+k(pb, qb))
        value -= k(xa, xa.T)
        if spin_conserving:
            value += j(xa+xb, xa+xb) - k(xb, xb.T)
        return value

    step = 1e-4  # Bohr, fixed AO centers and fixed AO densities.
    coords = auxmol.atom_coords()
    plus, minus = coords.copy(), coords.copy()
    plus[1, 1] += step
    minus[1, 1] -= step
    finite_difference = (energy(auxmol.set_geom_(plus, unit="Bohr", inplace=False))
                         - energy(auxmol.set_geom_(minus, unit="Bohr", inplace=False))) / (2*step)
    assert actual[1, 1] == pytest.approx(finite_difference, abs=2e-8, rel=2e-6)


@pytest.mark.parametrize('sum_results', [False, True])
@pytest.mark.parametrize('omega', [None, 0.3])
def test_gpu_df_derivative_pairs_are_streamed(monkeypatch, sum_results, omega):
    """Preserve pair ordering/scaling while isolating the pure-J density pair."""
    from types import SimpleNamespace
    from XTDDFT.XTDDFT.grad._backend import df_jk_energies_per_atom
    calls = []
    x = np.array([[1., 2.], [3., 4.]])
    pairs = [[x, x], [2*x, x], [x, x.T]]
    jf, kf = [0.5, 0., 0.], [0., 0.2, 0.4]

    def native(grad, dm_list, j_factor, k_factor, **kwargs):
        assert grad.auxbasis_response
        assert len(dm_list) == 1
        calls.append((dm_list, kwargs))
        j = 0 if j_factor is None else j_factor[0]
        k = 0 if k_factor is None else k_factor[0]
        a, b = dm_list[0]
        # Deliberately sensitive to X versus X.T and density-pair ordering.
        value = j * a.sum() * b.sum() - k * np.sum(a * b.T)
        result = np.full((1, 2, 3), value)
        return result.sum(axis=0) if kwargs['sum_results'] else result

    monkeypatch.setitem(sys.modules, 'gpu4pyscf.df.grad.tdrhf',
                        SimpleNamespace(Gradients=SimpleNamespace(jk_energies_per_atom=native)))
    actual = df_jk_energies_per_atom(object(), pairs, jf, kf,
                                   omega=omega, sum_results=sum_results)
    expected = np.stack([np.full((2, 3), j*a.sum()*b.sum()-k*np.sum(a*b.T))
                         for (a, b), j, k in zip(pairs, jf, kf)])
    np.testing.assert_allclose(actual, expected.sum(axis=0) if sum_results else expected)
    assert len(calls) == 3
    assert calls[2][0][0][1] is x.T or np.array_equal(calls[2][0][0][1], x.T)
    assert all(c[1]['omega'] == (0. if omega is None else omega) for c in calls)


@pytest.mark.gpu
@pytest.mark.parametrize('sum_results', [False, True])
def test_gpu_df_streamed_matches_native(gpu_df_backend, sum_results):
    from types import SimpleNamespace
    from gpu4pyscf.df.grad.tdrhf import Gradients
    from XTDDFT.XTDDFT.grad._backend import df_jk_energies_per_atom
    cp = gpu_df_backend
    mol = gto.M(atom=ATOM, spin=2, basis='sto3g', verbose=0)
    mf = dft.UKS(mol).to_gpu().density_fit(auxbasis='weigend')
    mf.with_df.build()
    rng = np.random.default_rng(7)
    a, b, x = cp.asarray(rng.normal(size=(3, mol.nao, mol.nao)))
    a, b = a + a.T, b + b.T
    pairs = [[a, b], [a, a], [x, x.T]]
    jf, kf = [0.5, 0., 0.], [0., 0.2, 0.4]
    grad = SimpleNamespace(base=SimpleNamespace(_scf=mf), auxbasis_response=True)
    expected = Gradients.jk_energies_per_atom(
        grad, pairs, jf, kf, sum_results=sum_results)
    actual = df_jk_energies_per_atom(
        mf, pairs, jf, kf, sum_results=sum_results)
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("xc,xctype", [("svwn", "LDA"), ("pbe", "GGA")])
def test_alda0_density_derivative_matches_finite_difference(xc, xctype):
    """The gradient kernel must use the same quotient as AldA0."""
    from types import SimpleNamespace
    from pyscf.dft import numint
    from XTDDFT.utils.hxc_part import (
        AldA0,
        _alda0_rho_and_denom,
        alda0_kernel_and_density_derivative,
    )

    rho_alpha = np.array([0.2, 0.5, 0.05, 1.0, 0.31])
    rho_beta = np.array([0.1, 0.45, 0.04, 0.2, 0.30])
    if xctype == "LDA":
        rho = (rho_alpha, rho_beta)
    else:
        rho_a = np.zeros((4, rho_alpha.size))
        rho_b = np.zeros((4, rho_beta.size))
        rho_a[0], rho_b[0] = rho_alpha, rho_beta
        rho = (rho_a, rho_b)

    ni = numint.NumInt()
    projected, denom = _alda0_rho_and_denom(np, rho[0], rho[1], xctype)
    exc_vxc_fxc = ni.eval_xc_eff(xc, projected, deriv=2, xctype=xctype, spin=1)
    kernel, df_alpha, df_beta = alda0_kernel_and_density_derivative(
        exc_vxc_fxc[1], exc_vxc_fxc[2], denom,
    )
    bare = AldA0(ni, SimpleNamespace(xc=xc), rho, np.ones(rho_alpha.size), xctype)
    np.testing.assert_allclose(kernel, bare, rtol=0, atol=1e-12)

    step = 1e-6

    def kernel_at(alpha, beta):
        if xctype == "LDA":
            trial = (alpha, beta)
            rho_eff = trial
        else:
            trial_a = np.zeros((4, alpha.size))
            trial_b = np.zeros((4, beta.size))
            trial_a[0], trial_b[0] = alpha, beta
            trial = (trial_a, trial_b)
            rho_eff = np.stack(trial)
        _, trial_denom = _alda0_rho_and_denom(np, trial[0], trial[1], xctype)
        potential = ni.eval_xc_eff(
            xc, rho_eff, deriv=1, xctype=xctype, spin=1,
        )[1]
        return (potential[0, 0] - potential[1, 0]) / trial_denom

    df_alpha_fd = (
        kernel_at(rho_alpha + step, rho_beta) - kernel_at(rho_alpha - step, rho_beta)
    ) / (2 * step)
    df_beta_fd = (
        kernel_at(rho_alpha, rho_beta + step) - kernel_at(rho_alpha, rho_beta - step)
    ) / (2 * step)
    np.testing.assert_allclose(df_alpha, df_alpha_fd, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(df_beta, df_beta_fd, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("xc,xctype", [
    ("lda,vwn", "LDA"), ("blyp", "GGA"), ("pbe0", "GGA"), ("tpss", "MGGA"), ("m06-2x", "MGGA"),
])
def test_alda0_small_spin_limit_matches_finite_difference(xc, xctype):
    """ALDA0 small-spin quadrature must stay finite at m = 0 and match FD derivatives."""
    from types import SimpleNamespace
    from pyscf.dft import numint
    from XTDDFT.utils.hxc_part import (
        AldA0, _alda0_rho_and_denom, alda0_kernel_values,
    )

    ni = numint.NumInt()
    total = np.array([0.0, 0.3, 1e-7, 0.25, 1.4])
    spin = np.array([0.0, 0.0, 1e-11, -1e-6, 1e-3])
    rho_alpha = 0.5 * (total + spin)
    rho_beta = 0.5 * (total - spin)

    def pack(alpha, beta):
        if xctype == "LDA":
            return np.stack((alpha, beta))
        ncomp = 4 if xctype == "GGA" else 5
        arr = np.zeros((2, ncomp, alpha.size))
        arr[0, 0] = alpha
        arr[1, 0] = beta
        return arr

    rho_alda, _ = _alda0_rho_and_denom(np, *pack(rho_alpha, rho_beta), xctype)
    kernel, df_alpha, df_beta = alda0_kernel_values(
        ni, xc, rho_alda, xctype, with_kxc=True, array_api=np,
    )
    assert np.all(np.isfinite(kernel))
    assert np.all(np.isfinite(df_alpha))
    assert np.all(np.isfinite(df_beta))

    bare = AldA0(ni, SimpleNamespace(xc=xc), rho_alda, np.ones_like(total), xctype)
    np.testing.assert_allclose(kernel, bare, rtol=0, atol=1e-12)

    fxc_zero = ni.eval_xc_eff(xc, rho_alda, deriv=2, xctype=xctype, spin=1)[2]
    assert kernel[0] == 0.0
    np.testing.assert_allclose(
        kernel[1], fxc_zero[0, 0, 0, 0, 1] - fxc_zero[0, 0, 1, 0, 1], rtol=1e-12, atol=1e-12,
    )

    step = 1e-6 * total[1:]
    k_ap = alda0_kernel_values(ni, xc, pack(rho_alpha[1:] + step, rho_beta[1:]), xctype)[0]
    k_am = alda0_kernel_values(ni, xc, pack(rho_alpha[1:] - step, rho_beta[1:]), xctype)[0]
    k_bp = alda0_kernel_values(ni, xc, pack(rho_alpha[1:], rho_beta[1:] + step), xctype)[0]
    k_bm = alda0_kernel_values(ni, xc, pack(rho_alpha[1:], rho_beta[1:] - step), xctype)[0]
    np.testing.assert_allclose(df_alpha[1:], (k_ap - k_am) / (2 * step), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(df_beta[1:], (k_bp - k_bm) / (2 * step), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
def test_df_spin_conserving_gradient_translation_and_total_energy(reference):
    # No grid or XC response in the HF limit. The total force must vanish.
    mol = gto.M(atom=ATOM, spin=2, basis="sto-3g", verbose=0)

    def solve(m):
        mf = reference(m, xc="HF").density_fit(auxbasis="weigend")
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        td = XTDA(mf, davidson=False)
        td.kernel(nstates=3)
        return td

    td = solve(mol)
    gradients = np.array([td.nuc_grad_method(state=i).kernel() for i in (1, 2, 3)])
    np.testing.assert_allclose(gradients.sum(axis=1), 0, atol=1e-8, rtol=0)
    coords = mol.atom_coords()
    step = 1e-4
    for i, j in np.ndindex(coords.shape):
        delta = np.zeros_like(coords)
        delta[i, j] = step
        plus, minus = [solve(mol.set_geom_(coords + d, unit="Bohr", inplace=False))
                       for d in (delta, -delta)]
        fd = (plus.mf.e_tot - minus.mf.e_tot + plus.e - minus.e) / (2 * step)
        np.testing.assert_allclose(gradients[:, i, j], fd, atol=1e-7, rtol=0)


@pytest.mark.parametrize("reference", [dft.ROKS, dft.UKS])
@pytest.mark.parametrize("solver", [SF_TDA_up, XSF_TDA_down])
def test_dense_alda0_mgga_matches_davidson(reference, solver):
    mol = gto.M(atom=ATOM, spin=2, basis="sto-3g", verbose=0)
    mf = reference(mol, xc="tpss")
    mf.grids.level = 1
    mf.kernel()
    assert mf.converged
    opts = {"SA": 0} if solver is XSF_TDA_down else {}
    dense = solver(mf, method=0, davidson=False, **opts)
    dense.kernel(nstates=3)
    col = solver(mf, method=2, davidson=False, **opts)
    col.kernel()
    assert np.max(abs(dense.A - col.A)) > 1e-3
    iterative = solver(mf, method=0, davidson=True, davidson_verbose=False, **opts)
    iterative.kernel(nstates=3)
    vind, _ = iterative.gen_tda_operation_sf()
    np.testing.assert_allclose(dense.A, vind(np.eye(len(dense.A))).T, atol=1e-9, rtol=0)
    np.testing.assert_allclose(dense.e, iterative.e, atol=1e-7, rtol=0)


@pytest.mark.parametrize("solver", [SF_TDA_up, XSF_TDA_down])
def test_dense_alda0_mgga_gradient_matches_fixed_grid_difference(solver):
    mol = gto.M(atom=ATOM, spin=2, basis="sto-3g", verbose=0)
    opts = {"SA": 0} if solver is XSF_TDA_down else {}

    def solve(m, ref=None):
        mf = dft.ROKS(m, xc="tpss")
        mf.grids.level = 1
        if ref is not None:
            mf.grids.coords, mf.grids.weights = ref.grids.coords, ref.grids.weights
            mf.small_rho_cutoff = 0
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        td = solver(mf, method=0, davidson=False, **opts)
        td.kernel()
        return td

    td = solve(mol)
    step = 1e-4
    delta = np.zeros_like(mol.atom_coords())
    delta[1, 1] = step
    plus, minus = [solve(mol.set_geom_(mol.atom_coords() + d, unit="Bohr", inplace=False), td.mf)
                   for d in (delta, -delta)]
    fd = (plus.mf.e_tot - minus.mf.e_tot + plus.e[0] - minus.e[0]) / (2 * step)
    assert td.nuc_grad_method().kernel()[1, 1] == pytest.approx(fd, abs=1e-6)


@pytest.mark.parametrize("omega", [None, 0.11, 0.20])
@pytest.mark.parametrize("solver", [XSF_TDA_down, SF_TDA_up])
def test_dense_alda0_hse06_matches_reference_omega(solver, omega):
    mol = gto.M(atom=ATOM, spin=2, basis="sto-3g", verbose=0)
    mf = dft.ROKS(mol, xc="hse06")
    if solver is SF_TDA_up:
        # Molecular SF-up supports range-separated exchange through DF.
        mf = mf.density_fit(auxbasis="weigend")
    if omega is not None:
        mf.omega = omega
    mf.grids.level = 1
    mf.run(conv_tol=1e-12)
    assert mf.converged
    opts = {"SA": 0} if solver is XSF_TDA_down else {}
    dense = solver(mf, method=0, davidson=False, **opts)
    dense.kernel(nstates=3)
    iterative = solver(mf, method=0, davidson=True, davidson_verbose=False, **opts)
    iterative.kernel(nstates=3)
    vind, _ = iterative.gen_tda_operation_sf()
    eye = np.eye(len(dense.A))
    delta = dense.A - vind(eye).T
    if solver is SF_TDA_up:
        # Remove the DF difference between short-range K and full K minus long-range K.
        col = solver(mf, method=2, davidson=False)
        col.kernel()
        col_vind, _ = col.gen_tda_operation_sf()
        delta -= col.A - col_vind(eye).T
    np.testing.assert_allclose(delta, 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(dense.e, iterative.e, atol=1e-7, rtol=0)


@pytest.mark.parametrize("xc,df,foo,fglobal", [
    ("HF", False, 0.4, 0.68),
    ("HF", True, 0.4, 0.68),
    ("pbe0", False, 1.0, None),
])
def test_unprojected_xsf_gradient_oo_trace(xc, df, foo, fglobal):
    mol = gto.M(atom=ATOM, spin=2, basis="sto-3g", verbose=0)

    def solve(m, ref=None):
        mf = dft.ROKS(m, xc=xc)
        if df:
            mf = mf.density_fit(auxbasis="weigend")
        mf.grids.level = 1
        if ref is not None and xc != "HF":
            # Hold quadrature points and weights fixed during differentiation.
            mf.grids.coords, mf.grids.weights = ref.grids.coords, ref.grids.weights
            mf.small_rho_cutoff = 0
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        td = XSF_TDA_down(mf, method=2 if xc == "HF" else 0, SA=3, davidson=False)
        td.kernel(nstates=3, remove=False, foo=foo, fglobal=fglobal)
        return td

    td = solve(mol)
    assert abs(np.trace(td._state_analysis_blocks(0)[3])) > 0.1
    gradients = [td.nuc_grad_method(state=i).kernel()[1, 1] for i in (1, 3)]
    adjoint = td.analytic_pair(1, 3)
    np.testing.assert_allclose([g[1, 1] for g in adjoint[:2]], gradients, atol=1e-9, rtol=0)
    trial = deepcopy(td)
    trial.e[1] = trial.e[2] - 1e-10
    with pytest.raises(ValueError, match="not isolated"):
        trial.analytic_pair(1, 3)
    for step in (2e-4, 5e-5):
        delta = np.zeros_like(mol.atom_coords())
        delta[1, 1] = step
        plus, minus = [solve(mol.set_geom_(mol.atom_coords() + d, unit="Bohr", inplace=False), td.mf)
                       for d in (delta, -delta)]
        fd = (plus.mf.e_tot - minus.mf.e_tot + plus.e - minus.e) / (2 * step)
        np.testing.assert_allclose(gradients, fd[[0, 2]], atol=1e-6, rtol=0)


@pytest.mark.parametrize("uks", [False, True])
def test_cpu_z_aux_blocks(monkeypatch, uks):
    from pyscf import df
    from XTDDFT.utils import nac_tools

    mol = gto.M(atom=ATOM, basis="6-31g", spin=2, verbose=0)
    mf = dft.UKS(mol) if uks else dft.ROKS(mol)
    aux = df.addons.make_auxmol(mol, "sto-3g")
    rng = np.random.default_rng(19)
    c = np.linalg.qr(rng.normal(size=(mol.nao, mol.nao)))[0]
    ni, nc = mol.nelec
    if uks:
        c = np.stack((c, c[:, ::-1]))
        options = dict(blocks=[np.ix_(np.arange(n, mol.nao), np.arange(n)) for n in (ni, nc)])
    else:
        options = dict(nc=nc, no=mol.spin)
    size = ni * (mol.nao - ni) + nc * (mol.nao - nc if uks else mol.spin)
    d = np.linspace(.1, 3., size)
    rhs = rng.normal(size=3 * size)
    ref = nac_tools._z_precond(mf, c, d, **options)(rhs)
    # 仅留一个 p 壳层的工作区，跨块后须保持自旋与轨道对的排列。
    resident = (2 * size + 3 * aux.nao) * aux.nao * 8
    budget = resident + 3 * 4 * mol.nao**2 * 8
    monkeypatch.setattr(nac_tools, "xc_cache_budget", lambda mf: budget)
    actual = nac_tools._z_precond(mf, c, d, **options)(rhs)
    np.testing.assert_allclose(actual, ref, atol=1e-11, rtol=1e-11)
    assert nac_tools._z_precond(mf, c, -d, **options) is None
    budget = resident
    assert nac_tools._z_precond(mf, c, d, **options) is None


def test_cpu_df_exchange_pairs(monkeypatch):
    from XTDDFT.utils import nac_tools

    mol = gto.M(atom=ATOM, basis="sto-3g", spin=2, verbose=0)
    grad = dft.UKS(mol).density_fit(auxbasis="weigend").nuc_grad_method()
    rows = [slice(i, j) for i, j in mol.aoslice_by_atom()[:, 2:]]
    a, b = np.random.default_rng(31).normal(size=(2, 3, mol.nao, mol.nao))
    weights = np.array([.5, -1., 2.])
    exchange = (0., .25, .25)
    contract = nac_tools._contract_eri
    ref = contract(grad, rows, a * weights[:, None, None], b, exchange)

    def one_pair(mf_grad, rows, left, right, op):
        assert len(left) == len(right) == 1
        return contract(mf_grad, rows, left, right, op)

    monkeypatch.setattr(nac_tools, "_contract_eri", one_pair)
    actual = nac_tools._contract_eri_terms(grad, rows, [(a, b, exchange, weights)])
    np.testing.assert_allclose(actual, ref, atol=1e-10, rtol=0)
