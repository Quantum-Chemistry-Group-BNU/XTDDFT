"""Select the molecular response needed by a property request."""

from copy import copy

from ...utils.backend import backend
from ..properties import PAIR, STATE, _assemble_soc, _dipoles
from . import gpu
from .molecular import Derivatives, Ground
from .molecular.grid import device_evaluator


def _two_root_gpu(request, sectors, soc):
    """The RI solver uses the third root to check isolation of the first two."""
    if not backend.is_gpu or request.grid_response or not 0 < request.nroots <= 2:
        return False
    if any(pair not in ((1, 2), (2, 1)) for pair in request.pairs):
        return False
    if any(len(td.e) < 3 for td in sectors.values()):
        return False
    # A precomputed SI object owns its operator, root counts and spin basis.
    if "soc_gradient" in request.names and (soc is not None or request.nroots != 2):
        return False
    mf = next(iter(sectors.values())).mf
    return (gpu.unsupported_reason(mf, sectors) is None
            and gpu.integral_api_supported() and device_evaluator() is not None)


def _gpu_results(request, sectors, use_etfs, *, solve=None):
    names = request.names
    if solve is None:
        solve = gpu.solve
    data = solve(sectors, names, request.states, use_etfs=use_etfs)
    result = {}
    for key in sectors:
        response = data[key]
        block = result[key] = {}
        if "gradient" in names:
            block["gradient"] = {i: response.gradient[i - 1] for i in request.states}
        if "hessian" in names:
            block["hessian"] = dict(zip(request.states, response.hessian))
        for name in names & PAIR:
            value = getattr(response, name)
            antisymmetric = name in ("nac", "nac_gradient")
            block[name] = {(i, j): -value if antisymmetric and i > j else value for i, j in request.pairs}
    if "soc_gradient" in names:
        result["soc_gradient"] = data["soc"].gradient
        if "soc" in names:
            result["soc"] = data["soc"].hso
    return result


def _sector_results(request, response, use_etfs):
    names = request.names
    result = {}
    for name in names & STATE:
        values = getattr(response, name)
        result[name] = {i: values[response.roots.index(i)] for i in request.states}
    if "transition_dipole" in names and "dipole_gradient" not in names:
        result["transition_dipole"] = _dipoles(response.td, request.pairs)
    for i, j in request.pairs:
        if names & {"nac", "nac_gradient", "dipole_gradient"}:
            values = response.pair_properties(i, j, names, use_etfs=use_etfs)
            for name, value in values.items():
                result.setdefault(name, {})[i, j] = value
    return result


def compute(request, sectors, soc, use_etfs):
    """Share the SCF response across spin sectors and CP-TDA across properties."""
    if _two_root_gpu(request, sectors, soc):
        return _gpu_results(request, sectors, use_etfs)

    names = request.names
    if "soc_gradient" in names:
        soc = copy(soc) if soc is not None else _assemble_soc(sectors, request.nroots)
        soc.cal_osc = False
        sectors = {key: getattr(soc, key) for key in sectors}

    order = 2 if names & {"hessian", "nac_gradient"} else 1
    ground = Ground(next(iter(sectors.values())), order, grid_response=request.grid_response,
                    with_hessian="hessian" in names)
    roots = set(request.states) if names & STATE else set()
    if names & {"nac", "nac_gradient", "dipole_gradient"}:
        roots.update(i for pair in request.pairs for i in pair if i)
    result, responses = {}, {}
    for key, td in sectors.items():
        # SI consumes every root in the original multiplet ordering.
        selected = range(1, len(td.e) + 1) if "soc_gradient" in names else sorted(roots)
        response = Derivatives(td, order=order, ground=ground, roots=selected,
                               amplitudes=bool(names & {"soc_gradient", "dipole_gradient"}))
        result[key] = _sector_results(request, response, use_etfs)
        if "soc_gradient" in names:
            responses[key] = response

    if responses:
        coupling = soc.analytic_derivatives(responses=responses)
        result["soc_gradient"] = coupling.gradient
        if "soc" in names:
            result["soc"] = coupling.hso
    return result
