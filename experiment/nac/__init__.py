"""固定格点的分子 SF-TDA-down 直接响应 NAC。"""

from . import nac_roks_xsf, nac_uks_sf


def DirectNAC(td, pairs=(0, 1)):
    """按参考态选择 ROKS/XSF 或 UKS/USF 直接响应求解器。"""
    driver = nac_uks_sf if td.type_u else nac_roks_xsf
    return driver.DirectNAC(td, pairs)
