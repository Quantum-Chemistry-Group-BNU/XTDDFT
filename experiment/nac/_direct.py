"""固定格点的 SF-TDA-down 直接响应 NAC（分子 CPU，实轨道）。

对每个核坐标 ξ 解一次耦合微扰方程，得到 C' = C L，再对激发矩阵 A 用链式法则。
对非简并实本征态，X_i^T X'_j = X_i^T A' X_j / (ω_j - ω_i)。
只需要这一个投影，无须构造整个 X'_j，也无须为态对求 Z 向量。

本模块复用原 NAC 的态空间展开、有限自旋权重和 AO 导数积分。轨道响应
使用下方的前向方程。两种方法对照时应传入同一个 td，以固定根次序和相位。
格点、权重和自旋采样沿用求解时的设置，求导过程中不自适应加点。
"""

import numpy as np
from pyscf.hessian import uhf, uks
from scipy.linalg import solve

from ...XTDDFT.base import _check_solution, _get_hf_mo_fock, _get_mo_fock, mf_info
from ...XTDDFT.nac.nac import _state_pairs
from ...XTDDFT.nac.nac_roks_xsf import (
    _FULL_EXCHANGE, _block_amplitudes, _delta_weights, _hf_response,
)
from ...XTDDFT.nac.nac_uks_sf import _spin_amplitudes
from ...utils.nac_tools import (
    _NACXCCache, _contract_eri_terms, _contract_mixed_sf_xc, _contract_xc_derivative,
    _nac_exchange_params, _nac_reference_response, _sym, _transition_potential,
)


def _density_derivative(coeff, l, matrix):
    """微分 Cα M Cβ^T。USF 的空穴和粒子使用不同的轨道响应。"""
    return coeff[0] @ (l[0] @ matrix + matrix @ l[1].T) @ coeff[1].T


def _orbital_response(mf, coeff, occ, response, xctype, rows, finite_spin, rotations):
    """返回每个 ξ 的 L、单侧重叠、参考密度导数及两种 Fock 导数。"""
    ct = coeff.swapaxes(-1, -2)
    f = np.asarray(_get_mo_fock(mf, coeff, occ))
    # UKS/UHF 仅用于求固定 AO 密度的显式 Fock 导数。
    hess = uhf.Hessian(mf) if xctype == "HF" else uks.Hessian(mf.to_uks())

    def explicit_fock(hessian):
        # (自旋, 原子, xyz, AO, AO) → (ξ, 自旋, AO, AO)
        h1 = np.asarray(hessian.make_h1(coeff, occ))
        return h1.reshape(2, -1, *h1.shape[-2:]).swapaxes(0, 1)

    def density(l):
        return coeff @ (2 * _sym(l * occ[:, None, :])) @ ct

    def induced(l):
        # D'_σ 来自 C'。外侧两项来自把 AO Fock 变换到随核移动的 MO 基。
        return l.swapaxes(-1, -2) @ f + f @ l + ct @ response(density(l)) @ coeff

    (spin, p, q), project = rotations

    def rotation(y):
        u = np.zeros_like(f)
        u[spin, p, q], u[spin, q, p] = y, -y
        return u

    # shortcut: 小分子基准显式构建轨道 Hessian，大体系应换成矩阵自由迭代求解。
    h = np.empty((len(p), len(p)))
    unit = np.zeros(len(p))
    for k in range(len(p)):
        unit[k] = 1
        h[:, k] = project(induced(rotation(unit)))
        unit[k] = 0
    s1 = mf.nuc_grad_method().get_ovlp(mf.mol)
    # s = <χ'|χ> 的 MO 表示。正交约束给出 L + L^T = -(s + s^T)。
    s = np.asarray([ct[:, :, r] @ s1[:, None, r] @ coeff for r in rows])
    s = s.reshape(-1, *f.shape)
    l0 = -_sym(s)
    df0 = ct @ explicit_fock(hess) @ coeff + np.asarray([induced(l) for l in l0])
    # H y_ξ = -b_ξ。一次分解同时求所有 3N 个右端，所得 L 与具体激发态无关。
    rhs = np.stack([project(df) for df in df0], axis=1)
    y = solve(h, -rhs)
    u = np.asarray([rotation(column) for column in y.T])
    l = l0 + u
    dm1 = np.asarray([density(lk) for lk in l])
    df = df0 + np.asarray([induced(du) for du in u])

    # ΔA 使用全程 HF Fock，但轨道响应仍由实际参考泛函决定。
    df_hf = df
    if finite_spin and xctype != "HF":
        hf = np.asarray(_get_hf_mo_fock(mf, coeff, occ))
        dh = explicit_fock(uhf.Hessian(mf))
        df_hf = np.asarray([lk.swapaxes(-1, -2) @ hf + hf @ lk
                            + ct @ (block + _hf_response(mf, dm)) @ coeff
                            for lk, block, dm in zip(l, dh, dm1)])
    return l, s, dm1, df, df_hf


def _matrix_element(td, pair, coeff, occ, l, dm1, df, df_hf, rows, xctype, exchange, cache):
    """直接计算 X_i^T A' X_j，固定左右振幅，所有结果按原子、xyz 排列。"""
    mf, nmo = td.mf, coeff.shape[-1]
    if td.type_u:
        # USF 跃迁仅占 α 已占据 × β 虚轨道，不能假定两自旋 MO 编号相同。
        occupied = tuple(np.flatnonzero(n) for n in occ)
        virtual = tuple(np.flatnonzero(n == 0) for n in occ)
        x, y = _spin_amplitudes(td, occupied, virtual, 0, 1, nmo, *pair)
    else:
        # 每侧四块依次是 CV、CO、OV、OO，行为空穴，列为粒子。
        (lb, left), (rb, right) = [_block_amplitudes(td, i, nmo) for i in pair]
        x, y = left.sum(axis=0), right.sum(axis=0)
    dx, dy = coeff[0] @ x @ coeff[1].T, coeff[0] @ y @ coeff[1].T
    # 自旋翻转 α → β，空穴 Fock 项带负号，粒子项带正号。
    t = np.stack((-y @ x.T, x.T @ y))
    result = np.einsum("kspq,spq->k", df, t)
    fl, fr, kxc = _contract_mixed_sf_xc(td, coeff, occ, dx, dy, xctype, cache)
    # 对 ρ_L K ρ_R 求导。fl、fr 含 K 乘相应跃迁密度，kxc 含核对参考密度的导数。
    # 0 槽与系数导数收缩，1:4 槽已经微分了 AO 中心，二者不可重复计入。
    ref = (coeff * occ[:, None, :]) @ coeff.swapaxes(-1, -2)
    explicit = (_contract_xc_derivative(fl[None, 1:], _sym(dy)[None], rows)
                + _contract_xc_derivative(fr[None, 1:], _sym(dx)[None], rows)
                + _contract_xc_derivative(kxc[:, 1:], ref, rows))
    vl = _transition_potential(mf, fl[0], dx, exchange)
    vr = _transition_potential(mf, fr[0], dy, exchange)
    result += np.einsum("sij,ksij->k", kxc[:, 0], dm1)
    for k, lk in enumerate(l):
        result[k] += np.sum(vr * _density_derivative(coeff, lk, x))
        result[k] += np.sum(vl * _density_derivative(coeff, lk, y))

    # 二电子积分的显式中心导数与上面 D'_L、D'_R 贡献分开计算。
    terms = [] if exchange is None else [(dx[None], dy[None], exchange, -1.0)]
    if not td.type_u and td.SA and td.fglobal:
        c = coeff[0]
        w, j, kex = _delta_weights(td, lb, rb)
        result += np.einsum("kspq,spq->k", df_hf, w)
        # 有限自旋 ΔA 的独立 J、K 积分也有四个 MO 系数随核移动。
        a, b = c @ left @ c.T, c @ right @ c.T
        vj, vk = mf.get_jk(dm=np.concatenate((a, b)), hermi=0)
        for weight, op in ((j, None), (kex, _FULL_EXCHANGE)):
            u, v = np.nonzero(weight)
            if len(u):
                terms.append((a[u], b[v], op, weight[u, v]))
        for k, lk in enumerate(l):
            da = _density_derivative(coeff, lk, left)
            db = _density_derivative(coeff, lk, right)
            for weight, pot in ((j, vj), (kex, vk)):
                result[k] += np.einsum("uv,uij,vij", weight, da, pot[4:])
                result[k] += np.einsum("uv,uij,vij", weight, pot[:4], db)
    if terms:
        explicit += _contract_eri_terms(mf.nuc_grad_method(), rows, terms)
    return result.reshape(-1, 3) + explicit


class _DirectResponse:
    """两种参考态共用的前向求导流程。构造参数与后端检查沿用各自的 AnalyticNAC。"""

    def kernel(self, *, use_etfs=False):
        td, mf, mol = self.base, self.base.mf, self.mol
        self.de = self.mo1 = None
        self.amplitude, self.orbital = {}, {}
        pairs = _state_pairs(self.pairs)
        _check_solution(td, int(pairs.max()))
        if np.iscomplexobj(td.v) or np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("DirectNAC requires real orbitals and amplitudes")
        active = {tuple(sorted((i, j))) for i, j in pairs.tolist() if i and j and i != j}
        gaps = {(i, j): td.e[j - 1] - td.e[i - 1] for i, j in active}
        for pair, gap in gaps.items():
            if gap == 0 or (td.type_u and abs(gap) < 1e-10):
                raise ValueError(f"DirectNAC requires a resolved energy gap for states {pair}")
        if active:
            if getattr(mf, "with_df", None) is not None or td.fock_grad_shift:
                raise NotImplementedError("DirectNAC requires conventional integrals and fock_grad_shift=0")
            if td.v.shape[0] != (td.nc + td.no) * (td.no + td.nv) - int(td.re):
                raise NotImplementedError("DirectNAC requires an untruncated excitation space")
            if td.SA and not td.re:
                raise NotImplementedError("Finite-spin DirectNAC requires td.kernel(remove=True)")
            _, occ, coeff = mf_info(mf)
            # 带分子对称性的 UKS 可能返回 (Cα, Cβ) 元组。只在副本上统一响应接口的数组形状。
            if td.type_u and not hasattr(mf.mo_coeff, "ndim"):
                mf = mf.copy()
                mf.mo_coeff = coeff
            response, _, params = _nac_reference_response(self, mf, coeff, occ)
            xctype, hybrid, *rsh = params
            exchange = _nac_exchange_params(*rsh, davidson=td.davidson, dense_omega_tol=1e-10)[1]
            rows = [slice(a, b) for a, b in mol.aoslice_by_atom()[:, 2:]]
            l, s, dm1, df, df_hf = _orbital_response(
                mf, coeff, occ, response, xctype, rows, td.SA and td.fglobal, self._rotation_space(occ),
            )
            mo1 = (coeff @ l).reshape(mol.natm, 3, *coeff.shape)
            self.mo1 = mo1 if td.type_u else mo1[:, :, 0]
            # <φ_p|φ'_q> = L_pq + <χ|χ'>_pq。ETF 只去掉 AO 重叠的反对称部分。
            connection = l + (_sym(s) if use_etfs else s.swapaxes(-1, -2))
            cache = _NACXCCache(mf, pairs)

        values = {}
        for (i, j), gap in gaps.items():
            numerator = _matrix_element(td, (i, j), coeff, occ, l, dm1, df, df_hf, rows,
                                        xctype, exchange if hybrid else None, cache)
            gamma = td.transition_density_matrix(state_f=i, state_i=j)
            orbital = self._orbital_term(connection, gamma).reshape(-1, 3)
            values[i, j] = numerator / gap, orbital

        # 参考态与 SF 根的 M_S 不同；实归一态的对角耦合为零。反向态对整体变号。
        zero = np.zeros((mol.natm, 3))
        for i, j in pairs.tolist():
            a, b = values.get(tuple(sorted((i, j))), (zero, zero))
            sign = 1 if i <= j else -1
            self.amplitude[i, j], self.orbital[i, j] = sign * a, sign * b
        self.de = {pair: a + self.orbital[pair] for pair, a in self.amplitude.items()}
        return self.de
