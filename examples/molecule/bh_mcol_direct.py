"""BH / ROKS / XSF-TDA / BLYP / MCOL，原来的直接响应自适应判据。

    python examples/molecule/bh_mcol_direct.py --output bh_direct.npz
    python examples/molecule/bh_mcol_direct.py --spin-order 2 --tol 1e-5
    python examples/molecule/bh_mcol_direct.py --fock-grad-shift 5e-9 --mcol-grad-shift 5e-9

先在 G1 用 ALDA0 的三个 σ 态作试探，求轨道响应。G2 上检查投影核及其
沿键长的全导数。只有通过判据的单元参与 MCOL 积分。最后重新对角化，
用最终的 MCOL 根计算轴向 NAC。这里的符号只对应当前构型的本征向量相位。
第二条命令只作快速演示。G1 使用 PySCF level 3，G2 的默认单元阈值沿用
原直接响应判据的 7e-9。自旋空间采用分段 GL16，保留本机 Libxc 密度截断。
两个正则化参数独立，默认均为 0，单位 bohr⁻⁴。fock_grad_shift 作用于试探态
和最终激发 Fock 及其导数，mcol_grad_shift 只作用于 G2 的横向核及其偏导。
参考态 SCF、CPROKS 和有限自旋修正中的全程 HF Fock 始终保持原定义。
"""

from copy import copy
from importlib import import_module

import numpy as np

from bh_mcol_ao_grid import CHANNELS, ROOT, fock_delta, options, products, reference, run

import_module(f"{ROOT.name}.utils.backend").set_backend("cpu")
direct = import_module(f"{ROOT.name}.experiment.nac._direct")
DirectNAC = import_module(f"{ROOT.name}.experiment.nac").DirectNAC
xsf = import_module(f"{ROOT.name}.XTDDFT.xsf_tda_down")

# B 位于原点、H 在正 z 轴上。核位移保持 11:1 质量比的质心固定。
AXIS = np.array([-1., 11.]) / 12
PAIRS = [(1, 2), (1, 3), (2, 3)]


def axial(array):
    """把逐原子 xyz 排列的一阶导数投影到键长方向。"""
    return np.tensordot(AXIS, array.reshape(6, *array.shape[1:])[2::3], axes=1)


def response(pilot):
    """沿用实验模块的直接 CPROKS 方程。三组态对共用同一个 C'。"""
    mf = pilot.mf
    driver = DirectNAC(pilot, PAIRS)
    _, occ, coeff = direct.mf_info(mf)
    induced, _, params = direct._nac_reference_response(driver, mf, coeff, occ)
    rows = [slice(i, j) for i, j in mf.mol.aoslice_by_atom()[:, 2:]]
    l, s, dm1, df, df_hf = direct._orbital_response(
        mf, coeff, occ, induced, params[0], rows, True, driver._rotation_space(occ))
    connection = axial(l + s.swapaxes(-1, -2))[0]
    np.testing.assert_allclose(connection + connection.T, 0, atol=1e-10)
    return axial(l)[0], connection, (coeff, occ, l, dm1, df, df_hf, rows)


def transitions(ao, c, dc, motion, dk):
    """T、T' 和 K'·ρ'。分段自旋求积已经返回了核对 (ρα,ρβ) 各分量的偏导。"""
    v = ao[CHANNELS] @ c
    dv = ao[CHANNELS] @ dc - ao[[3, 6, 9]] @ (motion[:, None] * c)
    # ρσ=Σ_i φ_i²。沿核坐标微分得到 2Σ_i φ_i φ'_i，包括空间梯度分量。
    drho = np.stack([2 * np.trace(products(v[:, :, :n], dv[:, :, :n]), axis1=2, axis2=3)
                     for n in (4, 2)])
    dkernel = np.einsum("abscg,scg->abg", dk, drho)
    # 4 个 α 空穴 × 12 个 β 粒子，按 (i,a) 展平。
    t = products(v[:, :, :4], v[:, :, 2:])
    dt = products(dv[:, :, :4], v[:, :, 2:]) + products(v[:, :, :4], dv[:, :, 2:])
    return t.reshape(3, len(ao[0]), 48), dt.reshape(3, len(ao[0]), 48), dkernel


def bilinear(t, dt, kernel, dkernel):
    """逐点形成 TᵀKT 和 T'ᵀKT + TᵀKT' + TᵀK'T，最后两轴为试探态对。"""
    p, dp = t.transpose(1, 0, 2), dt.transpose(1, 0, 2)
    kp = kernel.transpose(2, 0, 1) @ p
    h = dp.swapaxes(1, 2) @ kp
    return (p.swapaxes(1, 2) @ kp,
            h + h.swapaxes(1, 2) + p.swapaxes(1, 2) @ dkernel.transpose(2, 0, 1) @ p)


def amplitudes(td):
    """使用项目的去冗余 OO 展开，还原三个态的 4×12 自旋翻转振幅。"""
    return np.column_stack([td._spinflip_amplitude_matrix_u(i).ravel() for i in range(3)])


def fock_derivative(td, pair, orbital_data):
    """计算 Xᵢᵀ ΔA'_Fock Xⱼ。先解未正则化的 CPROKS，再对 ΔF 单独用链式法则。"""
    coeff, occ, l, dm1, _, _, rows = orbital_data
    c = coeff[0]
    left, right = (direct._block_amplitudes(td, i, c.shape[1])[1].sum(axis=0) for i in pair)
    # α 空穴带负号，β 粒子带正号。固定左右激发振幅，只微分 Fock 矩阵元。
    t = direct._sym(np.stack((-right @ left.T, left.T @ right)))
    t_ao = c @ t @ c.T
    delta, v1, ft = fock_delta(td.mf, td.fock_grad_shift, t_ao)
    # C'=C L。外侧两个 MO 系数的导数和参考密度中 MO 系数的导数。
    rotate = np.sum(t * (l.swapaxes(-1, -2) @ delta + delta @ l), axis=(1, 2, 3))
    density = np.einsum("ksij,sij->k", dm1, ft[:, 0])
    # 固定 AO 密度矩阵时，分别移动 Fock 两侧和参考密度中的 AO 中心。
    ref = (coeff * occ[:, None, :]) @ c.T
    explicit = (direct._contract_xc_derivative(v1, t_ao, rows)
                + direct._contract_xc_derivative(ft[:, 1:], ref, rows))
    return AXIS @ (explicit + (rotate + density).reshape(-1, 3))[:, 2]


def calculate(args):
    mf = reference(args.distance)
    pilot = xsf.XSF_TDA_down(mf, method=0, SA=3, davidson=False, davidson_verbose=False,
                             fock_grad_shift=args.fock_grad_shift)
    pilot.kernel(nstates=47, remove=True, fglobal=.3)
    trial = amplitudes(pilot)
    l, connection, orbital_data = response(pilot)
    c = mf.mo_coeff
    dc = c @ l
    motion = np.repeat(AXIS, np.diff(mf.mol.aoslice_by_atom()[:, 2:], axis=1).ravel())
    a, da = np.zeros((2, 48, 48))

    def indicator(ao, rho, kernel, dk):
        t, dt, dkernel = transitions(ao, c, dc, motion, dk)
        # 判据只看 3×3 投影。试探振幅固定，不对本征向量求导。
        b, db = bilinear(t @ trial, dt @ trial, kernel, dkernel)
        return np.vstack((rho[:, 0], b.reshape(-1, 9).T, db.reshape(-1, 9).T))

    def accumulate(ao, weight, kernel, dk):
        t, dt, dkernel = transitions(ao, c, dc, motion, dk)
        # 先乘权重再展平 (分量,格点)，避免为每个点保存 48×48 矩阵。
        def integral(left, k, right):
            kr = np.einsum("abg,bgi,g->agi", k, right, weight)
            return left.reshape(-1, 48).T @ kr.reshape(-1, 48)
        h = integral(dt, kernel, t)
        a[:] += integral(t, kernel, t)
        da[:] += h + h.T + integral(t, dkernel, t)

    run(mf, indicator, args, accumulate)
    np.testing.assert_allclose(a, a.T, atol=1e-10)
    np.testing.assert_allclose(da, da.T, atol=1e-10)

    # 只替换本例的横向 MCOL 积分。常规 Fock、有限自旋修正和 OO 投影由项目处理。
    class IntegratedXSF(xsf.XSF_TDA_down):
        def get_Amat_MCOL(self, collinear_samples):
            # -1 跳过内置的固定自旋采样，保留 MCOL 路径的激发 Fock 修正。
            super().get_Amat_MCOL(-1)
            self.sf_tda_A += xsf._convert_a2b_to_cv_co_ov_oo(a, self.nc, self.no, self.nv)
            return self.sf_tda_A

    td = IntegratedXSF(mf, method=1, SA=3, davidson=False, davidson_verbose=False,
                       fock_grad_shift=args.fock_grad_shift, mcol_grad_shift=args.mcol_grad_shift)
    td.kernel(nstates=47, remove=True, fglobal=.3)
    x = amplitudes(td)
    print("MCOL 前三根总能量 / Ha", mf.e_tot + td.e[:3])
    print("根对   振幅项          轨道连接项       NAC / bohr⁻¹")
    # G2 的 dA 已包含全部横向核项。用 COL 视图只求 G1 Fock 和有限自旋部分。
    base = copy(td)
    base.method = 2
    base.fock_grad_shift = 0.0  # ΔF' 在下方单独计入一次。
    cache = direct._NACXCCache(mf, PAIRS)
    for i, j in PAIRS:
        rest = direct._matrix_element(base, (i, j), *orbital_data, "GGA", None, cache)
        numerator = AXIS @ rest[:, 2] + x[:, i-1] @ da @ x[:, j-1]
        if td.fock_grad_shift:
            numerator += fock_derivative(td, (i, j), orbital_data)
        gap = td.e[j-1] - td.e[i-1]
        if abs(gap) < 1e-10:
            raise ValueError(f"无法分辨第 {i}、{j} 根的能隙")
        mix = numerator / gap
        orb = np.sum(connection * td.transition_density_matrix(state_f=i, state_i=j))
        print(f"{i},{j}  {mix: .10f}   {orb: .10f}   {mix+orb: .10f}")


if __name__ == "__main__":
    calculate(options(__doc__, 7e-9))
