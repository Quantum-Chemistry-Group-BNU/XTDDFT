"""Molecular property drivers. State labels are one-based, with 0 reserved for the reference."""

from copy import copy
from numbers import Integral

import numpy as np

from ..utils.backend import asarray, backend, xp
from .base import _check_solution, _positive_integer
from .nac.nac import _state_pairs
from .sf_tda_up import SF_TDA_up
from .soc import SOCSI
from .xsf_tda_down import XSF_TDA_down
from .xtda import XTDA

STATE = {"gradient", "hessian"}
PAIR = {"nac", "nac_gradient", "transition_dipole", "dipole_gradient"}
SOC = {"soc", "soc_gradient"}
AD_ONLY = {"hessian", "nac_gradient", "dipole_gradient", "soc_gradient"}


def group_solvers(solvers):
    """Assign a unique spin sector to each solver on a shared SCF reference."""
    sectors = {}
    for td in solvers:
        if isinstance(td, XTDA):
            key = "xtda"
        elif isinstance(td, SF_TDA_up):
            key = "sf"
        elif isinstance(td, XSF_TDA_down):
            key = "xsf"
        else:
            raise TypeError("Expected XTDA, SF_TDA_up or XSF_TDA_down")
        if td.mf is not solvers[0].mf:
            raise ValueError("All solvers must share the same SCF object")
        if key in sectors:
            raise ValueError(f"Duplicate TDA sector: {key}")
        sectors[key] = td
    if not sectors:
        raise ValueError("Supply at least one converged TDA solver")
    return sectors


def _dipoles(td, pairs):
    """Use the original length-gauge moments without building a response."""
    matrix = td.transition_dipole_matrix() if any(i and j for i, j in pairs) else None
    ground = None
    if any(0 in pair for pair in pairs) and isinstance(td, XTDA):
        ground = td.transition_dipoles_ground()
    result = {}
    for i, j in pairs:
        if i and j:
            value = matrix[i - 1, j - 1]
        elif ground is not None:
            value = ground[max(i, j) - 1]
        else:
            value = xp.zeros(3)
        result[i, j] = asarray(value)
    return result


def _pair_result(states, pair, values):
    i, j = pair
    gi, gj, d = values
    gradients = {i: asarray(gi), j: asarray(gj)}
    return {"gradient": {k: gradients[k] for k in states}, "nac": {pair: asarray(d)}}


def _first_order(td, names, states, pairs, engine, use_etfs):
    """Use a single three-RHS solve for the two gradients and their NAC."""
    result = {}
    if "transition_dipole" in names:
        result["transition_dipole"] = _dipoles(td, pairs)

    joint = ("gradient" in names and "nac" in names and len(pairs) == 1
             and len(states) == 2 and set(pairs[0]) == set(states))
    if joint:
        i, j = pairs[0]
        if engine == "manual":
            driver = td.nac_method(pairs=pairs, engine="manual")
            gi, gj, d = driver.kernel_with_gradients(use_etfs=use_etfs)
        else:
            gi, gj, d = td.analytic_pair(i, j, use_etfs=use_etfs)
        result.update(_pair_result(states, (i, j), (gi, gj, d)))
        return result

    if "gradient" in names:
        if engine == "manual":
            result["gradient"] = {i: asarray(td.nuc_grad_method(i).kernel()) for i in states}
        else:
            result["gradient"] = {i: td.analytic_gradient(i) for i in states}
    if "nac" in names:
        if engine == "manual":
            values = td.nac_method(pairs, engine="manual").kernel(use_etfs=use_etfs)
            result["nac"] = {pair: asarray(values[pair]) for pair in pairs}
        else:
            result["nac"] = _adjoint_nacs(td, pairs, use_etfs)
    return result


def _adjoint_nacs(td, pairs, use_etfs):
    values = {}
    for i, j in pairs:
        if i == j or 0 in (i, j):
            # XTDA reference pairs use orbital response in the general solver.
            values[i, j] = xp.zeros((td.mol.natm, 3))
        elif (j, i) in values:
            values[i, j] = -values[j, i]
        else:
            values[i, j] = td.analytic_nac(i, j, use_etfs=use_etfs)
    return values


def _requires_response(names, sectors, pairs, grid_response):
    """The fixed-grid adjoint handles ordinary gradients and excited-state NACs."""
    if names & AD_ONLY:
        return True
    if not names & {"nac", "gradient"}:
        return False
    if grid_response or ("nac" in names and "xtda" in sectors and any(0 in pair for pair in pairs)):
        return True
    mf = next(iter(sectors.values())).mf
    return backend.is_gpu and hasattr(mf, "xc") and mf._numint._xc_type(mf.xc) == "MGGA"


def _assemble_soc(sectors, count):
    """Build SOC from an existing TDA solution without solving those roots again."""
    mf = next(iter(sectors.values())).mf
    modes = [td.accelerate for td in sectors.values()]
    mode = "python" if "python" in modes else True
    soc = SOCSI(mf, cal_osc=False, accelerate=mode if all(modes) else False)
    counts = []
    for key in ("xsf", "xtda", "sf"):
        td = sectors.get(key)
        if td is not None and count and count < len(td.e):
            td = copy(td)
            td.nstates = count
            td.e, td.v = td.e[:count], td.v[:, :count]
            if td.converged is not None:
                td.converged = td.converged[:count]
            if td._raw_v is not None:
                td._raw_v = td._raw_v[:, :count]
        setattr(soc, key, td)
        counts.append(len(td.e) if td is not None else 0)
    soc.nstates = tuple(counts)
    soc._assemble(*counts, printnum=0)
    return soc


class PropertyDriver:
    """Compute a selection of state, pair and spin-orbit properties in one call.

    Supply a converged TDA solver, a sequence of solvers sharing one SCF
    object, or a completed SOCSI. A single solver returns a dictionary
    indexed by property, then by state or pair. Sequences and SOCSI add an
    outer sector key (xtda, sf, xsf). SOC matrices are always at the top level.

    Use states for gradient and hessian, and pairs for nac, nac_gradient,
    transition_dipole and dipole_gradient. Request soc and soc_gradient for
    the spin-free SOC matrix and its derivative. For a sequence of solvers,
    the SOC basis includes every root through the highest requested index.
    A completed SOCSI keeps its full basis. The default engine is "ad".
    """

    def __init__(self, base, properties, *, states=None, pairs=None, engine="ad", grid_response=False):
        self.base = base
        self.names = names = frozenset((properties,) if isinstance(properties, str) else properties)
        unknown = names - STATE - PAIR - SOC
        if not names or unknown:
            raise ValueError(f"Expected one or more molecular properties, unknown names: {unknown}")
        if engine not in ("manual", "ad"):
            raise ValueError("engine must be 'manual' or 'ad'")
        if not isinstance(grid_response, (bool, np.bool_)):
            raise TypeError("grid_response must be a boolean")
        if engine == "manual" and names & AD_ONLY:
            raise NotImplementedError(f"{sorted(names & AD_ONLY)} require engine='ad'")
        if engine == "manual" and grid_response:
            raise NotImplementedError("Moving grids require engine='ad'")
        self.engine = engine
        self.grid_response = grid_response
        if pairs is None and names & PAIR:
            raise ValueError("Specify pairs for NAC or transition dipole properties")
        self.pairs = ()
        if pairs is not None:
            self.pairs = tuple(dict.fromkeys(tuple(map(int, p)) for p in _state_pairs(pairs)))
        if states is None:
            states = [i for pair in self.pairs for i in pair if i] if names & STATE else ()
            if names & STATE and not states:
                states = (1,)
        if isinstance(states, Integral):
            states = (states,)
        self.states = tuple(dict.fromkeys(_positive_integer(i, "state") for i in states))
        if names & STATE and not self.states:
            raise ValueError("Specify at least one positive state")
        self.nroots = max((*self.states, *(i for pair in self.pairs for i in pair)), default=0)

    def kernel(self, *, use_etfs=False):
        """Return only requested quantities, in atomic units, on the selected backend."""
        self.cache_bytes = 0
        if not isinstance(use_etfs, (bool, np.bool_)):
            raise TypeError("use_etfs must be a boolean")
        soc = self.base if isinstance(self.base, SOCSI) else None
        single = soc is None and not isinstance(self.base, (tuple, list))
        if soc is not None:
            if not hasattr(soc, "mysi") or not hasattr(soc.mysi, "hso"):
                raise RuntimeError("Run SOCSI.kernel() first")
            solvers = [td for td in (soc.xtda, soc.sf, soc.xsf) if td is not None]
            if not solvers and self.names <= SOC:
                result = {}
                if "soc" in self.names:
                    result["soc"] = asarray(soc.mysi.hso)
                if "soc_gradient" in self.names:
                    result["soc_gradient"] = soc.analytic_derivatives(grid_response=self.grid_response).gradient
                return result
        else:
            solvers = [self.base] if single else self.base
        sectors = group_solvers(solvers)
        for td in sectors.values():
            _check_solution(td, max(self.nroots, 1))

        response = self.engine == "ad" and _requires_response(
            self.names, sectors, self.pairs, self.grid_response
        )
        result = None
        if (backend.is_gpu and soc is None and self.engine == "ad"
                and all(td.accelerate is True and td.derivative_mib for td in sectors.values())):
            if self.names & AD_ONLY and ("soc" not in self.names or "soc_gradient" in self.names):
                from .ad_property.gpu.shared import solve
                result = solve(self, sectors, use_etfs)
            elif (not response and len(sectors) > 1 and self.names == {"gradient", "nac"}
                  and len(self.states) == 2 and len(self.pairs) == 1 and min(self.states) > 0
                  and set(self.states) == set(self.pairs[0])):
                from .grad.df_response import shared_pair
                result = shared_pair(self, sectors, use_etfs)

        if result is None:
            if response:
                from .ad_property.driver import compute
                result = compute(self, sectors, soc, use_etfs)
            else:
                result = {key: _first_order(td, self.names, self.states, self.pairs, self.engine, use_etfs)
                          for key, td in sectors.items()}

        if "soc" in self.names and "soc" not in result:
            soc = soc or _assemble_soc(sectors, self.nroots)
            result["soc"] = asarray(soc.mysi.hso)
        if single:
            result.update(result.pop(next(iter(sectors))))
        return {name: value for name, value in result.items() if not isinstance(value, dict) or value}


class StateProperty(PropertyDriver):
    """Single-state gradient or Hessian with the usual array return value."""

    def __init__(self, td, name, state, engine, grid_response):
        super().__init__(td, name, states=(state,), engine=engine, grid_response=grid_response)
        self.name, self.state = name, state

    def kernel(self, atmlst=None):
        if atmlst is not None and self.name != "gradient":
            raise NotImplementedError("Hessians include all nuclear coordinates")
        value = super().kernel()[self.name][self.state]
        if atmlst is not None:
            value = value[list(atmlst)]
        self.de = value
        return value


class PairProperty(PropertyDriver):
    """Return a dictionary keyed by the requested physical state pairs."""

    def __init__(self, td, name, pairs, engine, grid_response):
        super().__init__(td, name, pairs=pairs, engine=engine, grid_response=grid_response)
        self.name = name

    def kernel(self, *, use_etfs=False):
        self.de = super().kernel(use_etfs=use_etfs)[self.name]
        return self.de


class AdNAC(PairProperty):
    def kernel_with_gradients(self, *, use_etfs=False):
        if len(self.pairs) != 1 or min(self.pairs[0]) == 0 or self.pairs[0][0] == self.pairs[0][1]:
            raise ValueError("Choose one pair of distinct excited states")
        i, j = self.pairs[0]
        r = self.base.property_method(("gradient", "nac"), states=(i, j), pairs=self.pairs,
                                      engine="ad", grid_response=self.grid_response).kernel(use_etfs=use_etfs)
        self.de = r["nac"]
        return r["gradient"][i], r["gradient"][j], self.de[i, j]


class SOCProperty(PropertyDriver):
    def kernel(self):
        return super().kernel()[next(iter(self.names))]
