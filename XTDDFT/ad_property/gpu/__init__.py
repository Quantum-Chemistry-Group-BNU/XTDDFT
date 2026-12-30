"""Fixed-grid, density-fitted response on a single GPU."""


def gpu_derivatives(*solvers, pair_batch=True, with_soc=True):
    """Compute two-root properties for one or more converged triplet ROKS/PBE0 solvers.

    Supply XTDA, SF_TDA_up and/or XSF_TDA_down objects sharing the same GPU
    reference. Solve for at least three roots to check the second root's gap.
    Spin-flip solvers use ALDA0 and XSF requires SA=3 and remove=True.

    Returns a dict keyed by "xtda", "sf" and "xsf" for the supplied sectors.
    Each entry contains omega, gradient, hessian, nac, nac_gradient,
    transition_dipole and dipole_gradient for roots 1 and 2 in atomic units.
    The optional "soc" entry contains hso and gradient for the combined
    one-center X2C-SOMF space, including the reference state.

    Set pair_batch=False to contract the two diagonal Hessian terms separately
    from the off-diagonal NAC derivative. The CPHF solution is always shared.
    """
    from ....utils.backend import backend
    from ...properties import group_solvers

    if not solvers:
        raise ValueError("Supply at least one converged TDA solver")
    if not isinstance(pair_batch, bool) or not isinstance(with_soc, bool):
        raise TypeError("pair_batch and with_soc must be boolean")
    if not backend.is_gpu:
        raise ValueError("Select the GPU backend before calling gpu_derivatives")
    sectors = group_solvers(solvers)
    reason = unsupported_reason(solvers[0].mf, sectors)
    if reason:
        raise NotImplementedError(reason)
    names = {"gradient", "hessian", "nac", "nac_gradient", "transition_dipole", "dipole_gradient"}
    if with_soc:
        names.update(("soc", "soc_gradient"))
    return solve(sectors, names, (1, 2), pair_batch=pair_batch)


def integral_api_supported():
    # The summed Rys kernels use private GPU4PySCF 1.9.4 interfaces.
    import gpu4pyscf
    return getattr(gpu4pyscf, "__version__", None) == "1.9.4"


def unsupported_reason(mf, sectors):
    """Check eligibility before allocating the RI matrices or clearing SCF caches."""
    from ...base import _gpu_ri_jk
    from ..molecular.layout import dimension, layout

    # SF_TDA_up 总用两组自旋块，参考态的类型由 SCF 轨道决定。
    if (
        not _gpu_ri_jk(mf)
        or getattr(mf.mo_coeff, "ndim", None) != 2
        or getattr(mf, "xc", "").lower() != "pbe0"
        or mf.mol.cart
        or mf.mol.has_ecp()
        or getattr(mf, "with_x2c", None)
        or getattr(mf, "disp", None)
        or getattr(mf, "do_nlc", lambda: False)()
        or getattr(mf, "second_grids", None) is not None
    ):
        return "Requires molecular, all-electron ROKS/PBE0 with spherical AOs and RI-JK"
    for td in sectors.values():
        spec = layout(td)
        kind, nc, no, nv, sa, remove = spec
        if (
            not nc
            or not nv
            or no != 2
            or td.method != 0
            or getattr(td, "mcol_grad_shift", 0)
            or getattr(td, "fock_grad_shift", 0)
            or (kind == "down" and (sa != 3 or not remove))
        ):
            return "Requires triplet ROKS, method=0, and SA=3, remove=True for XSF"
        if nc + no + nv != mf.mol.nao or td.v.shape[0] != dimension(spec):
            return "Truncated excitation spaces are not supported"
    return None


def _prepare_solvers(sectors):
    from ...base import _check_solution
    from ..molecular.layout import on_backend

    for key, td in sectors.items():
        _check_solution(td, 3)
        if key == "xtda" and td._raw_v is None:
            raise ValueError("XTDA requires the original spin-orbital amplitudes")
    return {key: on_backend(td) for key, td in sectors.items()}


def solve(sectors, names, states, *, pair_batch=True, use_etfs=False):
    from .driver import calculate

    solvers = _prepare_solvers(sectors)
    mf = next(iter(solvers.values())).mf
    return calculate(mf, solvers, names, states, pair_batch=pair_batch, use_etfs=use_etfs)
