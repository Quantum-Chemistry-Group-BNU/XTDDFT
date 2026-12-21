"""ROKS/ROHF XSF-TDA-down 直接响应。"""

import numpy as np

from ...XTDDFT.nac.nac_roks_xsf import AnalyticNAC
from ._direct import _DirectResponse


class DirectNAC(_DirectResponse, AnalyticNAC):
    """沿用 AnalyticNAC 的构造参数和态编号，独立求解直接响应。

    td.kernel() 后调用 DirectNAC(td, pairs=[(1, 2), (1, 3)]).kernel()。
    0 为高自旋参考态，1 为第一个 XSF 根。返回值单位 bohr⁻¹。
    mo1[A,k] 为 ∂C/∂R_Ak，amplitude 和 orbital 分别保存振幅项和轨道连接项。
    若仅请求对角项或参考态耦合，直接返回零，mo1 保持为 None。

    例如 BH 的三个 σ 态已经依次指认为第 1、2、3 根时，S₁ 和 S₂ 的耦合为

        nac = DirectNAC(td, pairs=[(1, 2), (1, 3), (2, 3)])
        d12 = nac.kernel()[(2, 3)]           # (natm, 3)，保留态的相位
        axial = (-d12[0, 2] + 11*d12[1, 2]) / 12  # B 在前，H 在后，沿 +z

    上式的轴向权重沿用 BH 扫描的质心约定，其他分子请按实际坐标投影。
    """

    @staticmethod
    def _rotation_space(occ):
        # ROKS 的 VC、VO、OC 旋转由 α、β 共用。驻定条件为
        # Σσ (n_qσ - n_pσ) F^σ_pq = 0，同一占据块内的旋转规范取零。
        n = occ.sum(axis=0)
        p, q = np.where(n[:, None] < n[None, :])
        weights = occ[:, q] - occ[:, p]

        def project(df):
            return (weights * df[:, p, q]).sum(axis=0)

        return (slice(None), p, q), project

    @staticmethod
    def _orbital_term(connection, gamma):
        # 两自旋的轨道连接相同，项目的 ROKS 跃迁密度已对自旋求和。
        return np.einsum("kpq,pq->k", connection[:, 0], gamma)
