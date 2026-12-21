"""UKS/UHF USF-TDA-down 直接响应。"""

import numpy as np

from ...XTDDFT.nac.nac_uks_sf import AnalyticNAC
from ...XTDDFT.xsf_tda_down import XSF_TDA_down
from ._direct import _DirectResponse


class DirectNAC(_DirectResponse, AnalyticNAC):
    """对 SA=0、remove=False 的 USF 根计算带符号的 NAC，单位 bohr⁻¹。

    先运行 td.kernel()，再将已指认的原始根号传入 pairs（从 1 开始）。
    例如 BH 的 S₀、S₁、S₂ 若对应第 1、3、4 根，d₁₂ 取 (3, 4)。
    mo1[A,k,σ] 是 Cσ 对原子 A 第 k 个坐标的导数。amplitude 和 orbital
    分别保存振幅响应与轨道连接，二者之和为 kernel() 返回的耦合。
    """

    def __init__(self, td, pairs=(0, 1)):
        if not isinstance(td, XSF_TDA_down):
            raise NotImplementedError("DirectNAC requires spin-flip down")
        super().__init__(td, pairs)

    @staticmethod
    def _rotation_space(occ):
        # UKS 中每个自旋满足独立的 F^σ_ai = 0。两套 VO 旋转是独立未知量，
        # 但每列 Hessian 都含两自旋的密度响应，因此必须联立求解。
        indices = np.where(occ[:, :, None] < occ[:, None, :])

        def project(df):
            return df[indices]

        return indices, project

    @staticmethod
    def _orbital_term(connection, gamma):
        # 自旋轨道按 α、β 排列。<φ^σ_p|∂φ^τ_q> 只在 σ=τ 时有贡献。
        nmo = connection.shape[-1]
        blocks = np.stack((gamma[:nmo, :nmo], gamma[nmo:, nmo:]))
        return np.einsum("kspq,spq->k", connection, blocks)
