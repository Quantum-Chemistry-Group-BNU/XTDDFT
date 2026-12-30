"""Analytic nuclear gradient drivers for XTDDFT excited states."""


def _reference_family(mf):
    names = {cls.__name__.upper() for cls in type(mf).__mro__}

    if "ROKS" in names or "SYMADAPTEDROKS" in names:
        return "roks"
    if "UKS" in names:
        return "uks"

    raise NotImplementedError(
        "Analytic gradients require a molecular ROKS or UKS reference"
    )


def _validate_gradient_solution(td, state):
    from ._backend import validate_gradient_backend
    from ..base import _check_solution, _positive_integer
    from ..xsf_tda_down import XSF_TDA_down

    state = _positive_integer(state, "state")
    validate_gradient_backend(td.mf)
    _check_solution(td, state, single_root=True)
    if isinstance(td, XSF_TDA_down) and not td.type_u and td.SA not in (0, 3):
        raise NotImplementedError(f"Restricted XSF-TDA gradients do not support SA={td.SA}")


def nuc_grad_method(td, state=1):
    """Dispatch the analytic excited-state nuclear gradient driver for ``td``.

    Supports molecular ROKS and UKS references (conventional or RI-JK density
    fitting, ``only_dfj=False``) for ``XTDA`` (``method=0``), ``SF_TDA_up``
    (``method`` in ``{0, 1, 2}``), and ``XSF_TDA_down`` (``method`` in
    ``{0, 1, 2}``). For restricted ``XSF_TDA_down``, analytic gradients
    support ``SA=0`` and ``SA=3`` only (``SA=1`` and ``SA=2`` are not
    implemented).

    Parameters
    ----------
    td : ``XTDA`` or ``SF_TDA_up`` or ``XSF_TDA_down``
        Completed response solver after calling ``td.kernel()``.
    state : int, default=1
        One-based excited-state index.

    Returns
    -------
    Gradients
        Method- and reference-specific analytic gradient object. Call
        ``.kernel()`` to compute the ``(natm, 3)`` gradient in Hartree/Bohr.
    """
    from ..sf_tda_up import SF_TDA_up
    from ..xsf_tda_down import XSF_TDA_down
    from ..xtda import XTDA

    _validate_gradient_solution(td, state)
    state = int(state)

    supported = (
        isinstance(td, XTDA) and td.method == 0
        or isinstance(td, SF_TDA_up) and td.method in (0, 1, 2)
        or isinstance(td, XSF_TDA_down) and td.method in (0, 1, 2)
    )
    if not supported:
        raise NotImplementedError(
            f"Analytic gradients are not implemented for "
            f"{type(td).__name__} method={getattr(td, 'method', None)!r}"
        )

    reference = _reference_family(td.mf)
    is_uks = reference == "uks"

    if isinstance(td, XTDA):
        if is_uks:
            from .gradient_uks_sc import SC_gradient
        else:
            from .gradient_roks_sc import SC_gradient
        return SC_gradient(td, state=state)

    if isinstance(td, SF_TDA_up):
        if is_uks:
            from .gradient_uks_sfu import SFU_gradient
        else:
            from .gradient_roks_sfu import SFU_gradient
        return SFU_gradient(td, method=td.method, state=state)

    if isinstance(td, XSF_TDA_down):
        if is_uks:
            from .gradient_uks_sfd import SFD_gradient
        else:
            from .gradient_roks_sfd import SFD_gradient
        return SFD_gradient(td, method=td.method, state=state)

    raise NotImplementedError(
        f"Gradient is not implemented for {type(td).__name__}"
    )
