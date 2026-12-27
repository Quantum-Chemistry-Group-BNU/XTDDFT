"""Non-adiabatic coupling (NAC) drivers."""

from .nac import NAC, finite_difference_nac

__all__ = ["NAC", "analytic_nac_driver", "finite_difference_nac"]


def analytic_nac_driver(td):
    """Return the matching AnalyticNAC class or None if unavailable for this route."""
    from ..grad import _reference_family
    from ..xsf_tda_down import XSF_TDA_down
    from ..xtda import XTDA

    mf = td.mf
    # SF-up uses two spin blocks even for a restricted reference.
    is_uks = mf.mo_coeff.ndim == 3 if mf.mo_coeff is not None else _reference_family(mf) == "uks"
    if isinstance(td, XTDA):
        from .nac_roks_sc import AnalyticNAC as ROKSNAC
        from .nac_uks_sc import AnalyticNAC as UKSNAC
        return UKSNAC if is_uks else ROKSNAC

    if is_uks:
        if (
            (getattr(mf, "with_df", None) is not None and getattr(mf, "only_dfj", False))
            or (hasattr(mf, "do_nlc") and mf.do_nlc())
            or (isinstance(td, XSF_TDA_down) and (td.SA != 0 or td.re))
        ):
            return None
        from .nac_uks_sf import AnalyticNAC
        return AnalyticNAC

    if isinstance(td, XSF_TDA_down):
        if td.SA > 0 and not td.re:
            return None
        from .nac_roks_xsf import AnalyticNAC
        return AnalyticNAC

    from .nac_roks_sfu import AnalyticNAC
    return AnalyticNAC
