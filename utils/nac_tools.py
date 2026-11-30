"""AO derivative contractions shared by molecular ROKS NAC drivers."""

import numpy as np
from pyscf.dft import numint2c
from pyscf.grad import tdrks as tdrks_grad
from scipy.sparse.linalg import LinearOperator, gmres

from ..XTDDFT.base import _get_k
from ..XTDDFT.grad._backend import cpu_df_get_jk
from ..XTDDFT.grad.gradient_roks_sc import SC_gradient
from .hxc_part import (
    _alda0_rho_and_denom, alda0_kernel_and_density_derivative,
    mcfun_eval_xc_adapter_sf,
)


def _sym(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) * 0.5


def _contract_eri(mf_grad, rows_by_atom, left, right, exchange=None):
    r"""固定 AO 矩阵系数，求库仑或交换积分收缩的核坐标导数。

    left[n] 和 right[n] 是第 n 对 AO 矩阵 U_n、V_n。
    两个输入的形状均为 (n_pair, nao, nao)，输出 result[A, k] 为所有
    密度对在核坐标 xi = R[A,k] 上的贡献之和，形状为 (natm, 3)。

    exchange=None 时，库仑分支计算
    \sum_{n,\mu\nu\lambda\eta} (U_n)_{\mu\nu}(V_n)_{\lambda\eta}
        \partial_\xi (\mu\nu|\lambda\eta)_{\mathrm{full}}。
    传入 (omega, alpha, hyb) 时，交换分支改用积分排列
    (\mu\lambda|\nu\eta)，全程项乘 hyb，程分离项乘 alpha - hyb。
    程分离项在 omega 非零时加入。偏导只作用于积分。

    get_j 和 get_k 返回积分中第一个 AO 的中心导数，rows_by_atom[A]
    选出属于原子 A 的 AO 行。J 分支先将 U_n、V_n 对称化，因而每对
    积分指标内的两个 AO 导数可以合并为两倍的单侧导数。get_j 按
    [left, right] 计算，J'[U_n] 与 V_n 收缩，J'[V_n] 与 U_n 收缩，
    所以权重按 [2*right, 2*left] 排列。K 分支用原矩阵与转置矩阵
    分别收缩，计入四个 AO 中心的导数。密度拟合时再加辅助基响应。
    """
    fitted = getattr(mf_grad.base, "with_df", None) is not None
    if fitted:
        mf_grad.auxbasis_response = True
    count = len(left)
    indices = np.arange(count)
    if exchange is None:
        left, right = _sym(left), _sym(right)
        derivative = mf_grad.get_j(dm=np.concatenate((left, right)), hermi=0)
        weights = np.concatenate((right, left)) * 2
        aux_left = indices
    else:
        left_t, right_t = left.swapaxes(-1, -2), right.swapaxes(-1, -2)
        dm = np.concatenate((left, right, left_t, right_t))
        omega, alpha, hyb = exchange
        if fitted:
            derivative = cpu_df_get_jk(mf_grad, dm, hyb, alpha, omega, with_j=False)[1]
        else:
            derivative = hyb * mf_grad.get_k(dm=dm, hermi=0)
            if omega != 0 and alpha != hyb:
                derivative += (alpha - hyb) * mf_grad.get_k(dm=dm, hermi=0, omega=omega)
        weights = np.concatenate((right, left, right_t, left_t))
        # DF exchange weights contract the first density in trace order.
        aux_left = indices + 2 * count

    result = np.asarray([
        np.einsum("sxpq,spq->x", derivative[:, :, rows], weights[:, rows])
        for rows in rows_by_atom
    ])
    if fitted:
        aux_right = indices + count
        result += (derivative.aux[aux_left, aux_right]
                   + derivative.aux[aux_right, aux_left]).sum(axis=0)
    return result


def _roks_multipliers(q, coeff, occ, fock, response, nc, no):
    """Solve the VC/VO/OC equation and back-substitute the symmetric W."""
    ni = nc + no
    core, opened, virtual = slice(nc), slice(nc, ni), slice(ni, None)
    blocks = ((virtual, core), (virtual, opened), (opened, core))
    nv = coeff.shape[1] - ni

    def pack(matrix):
        return np.concatenate([matrix[r, c].ravel() for r, c in blocks])

    def projected_fock(vector):
        vc, vo, oc = np.split(vector, [nv * nc, nv * ni])
        z = np.zeros_like(fock)
        z[:, virtual, core] = vc.reshape(nv, nc)
        z[0, virtual, opened] = vo.reshape(nv, no)
        z[1, opened, core] = oc.reshape(no, nc)
        z = _sym(z)
        z_ao = coeff @ z @ coeff.T
        z_q = 2 * (z @ fock + occ[:, :, None] * (coeff.T @ response(z_ao) @ coeff))
        return z_ao, z_q.sum(axis=0)

    def matvec(vector):
        _, z_q = projected_fock(vector)
        # 用 qp 方程减去 pq 方程，消去对称的 W。
        return pack(z_q.T - z_q)

    rhs = pack(q - q.T)
    if not rhs.size or not np.any(rhs):
        return np.zeros((2, coeff.shape[0], coeff.shape[0])), _sym(q) * 0.5

    energies = fock.diagonal(axis1=1, axis2=2)
    gaps = energies[:, :, None] - energies[:, None, :]
    occupations = occ[:, None, :] - occ[:, :, None]
    diagonal = pack((gaps * occupations).sum(axis=0))
    diagonal = np.where(abs(diagonal) < 1e-8, np.copysign(1e-8, diagonal), diagonal)
    shape = (rhs.size, rhs.size)
    z, info = gmres(
        LinearOperator(shape, matvec=matvec, dtype=rhs.dtype), rhs,
        M=LinearOperator(shape, matvec=lambda v: v / diagonal, dtype=rhs.dtype),
        rtol=SC_gradient.cphf_conv_tol, maxiter=SC_gradient.cphf_max_cycle,
    )
    if info != 0:
        raise RuntimeError(f"Z-vector GMRES failed: info={info}")
    z_ao, z_q = projected_fock(z)
    return z_ao, _sym(q + z_q) * 0.5


def _xc_grid_blocks(mf, spin_coeff, occ):
    """Yield reference densities and an AO integrator for each fixed grid block."""
    mol, ni = mf.mol, mf._numint
    xctype = ni._xc_type(mf.xc)
    eval_mat = {
        "LDA": tdrks_grad._lda_eval_mat_,
        "GGA": tdrks_grad._gga_eval_mat_,
        "MGGA": tdrks_grad._mgga_eval_mat_,
    }.get(xctype)
    if eval_mat is None or mf.do_nlc():
        raise NotImplementedError(f"Analytic NAC XC derivatives are unavailable for {mf.xc}")

    nao = spin_coeff.shape[1]
    shls_slice, ao_loc = (0, mol.nbas), mol.ao_loc_nr()
    ao_deriv = 1 if xctype == "LDA" else 2
    for ao, mask, weight, _ in ni.block_loop(mol, mf.grids, nao, ao_deriv, mf.max_memory):
        ao_value = ao[0] if xctype == "LDA" else ao
        rho = np.asarray([
            ni.eval_rho2(mol, ao_value, coeff, occupation, mask, xctype, with_lapl=False)
            for coeff, occupation in zip(spin_coeff, occ)
        ])

        def integrate(matrix, field):
            eval_mat(mol, matrix, ao, field, mask, shls_slice, ao_loc)

        yield ao_value, mask, weight, rho, integrate


def _contract_xc_derivative(xc, density, rows_by_atom):
    """Sum left and right AO center derivatives against symmetric density blocks."""
    return 2 * np.asarray([
        np.einsum("sxpq,spq->x", xc[:, :, rows], density[:, rows])
        for rows in rows_by_atom
    ])


def _contract_one_electron(hcore_deriv, s1, rows_by_atom, metric, reference, relaxed,
                          vxc, density_xc):
    """Combine core, overlap, and longitudinal XC contributions."""
    charge = relaxed.sum(axis=0)
    result = np.asarray([
        np.einsum("xpq,pq->x", hcore_deriv(atom), charge)
        + np.einsum("xpq,pq->x", s1[:, rows], metric[rows])
        for atom, rows in enumerate(rows_by_atom)
    ])
    result += _contract_xc_derivative(vxc[:, 1:], relaxed, rows_by_atom)
    result += _contract_xc_derivative(density_xc, reference, rows_by_atom)
    return result


def _contract_mixed_sf_xc(td, spin_coeff, occ, left, right, xctype):
    """Return transverse AO potentials for each side and their joint XC derivative.

    Index 0 stores the potential matrix. Indices 1:4 store its three
    single-sided AO center derivatives. The joint term has a reference
    spin axis and weights the derivative of the transverse kernel.
    """
    mf = td.mf
    nao = spin_coeff.shape[1]
    fl, fr = (np.zeros((4, nao, nao)) for _ in range(2))
    kxc = np.zeros((2, 4, nao, nao))
    if xctype == "HF" or td.method == 2:
        return fl, fr, kxc
    # Match which transverse terms the dense energy builders include.
    if (
        td.method == 0 and not td.davidson
        and (xctype not in ("LDA", "GGA") or getattr(td, "collinear", False))
    ):
        return fl, fr, kxc
    if td.method == 1 and not td.davidson and td.collinear_samples < 0:
        return fl, fr, kxc

    if td.method == 1:
        ni_mc = numint2c.NumInt2C()
        ni_mc.collinear = "mcol"
        ni_mc.collinear_samples = td.collinear_samples
        eval_mc = mcfun_eval_xc_adapter_sf(ni_mc, mf.xc)

    ni, mol = mf._numint, mf.mol
    left, right = _sym(left), _sym(right)
    for ao_value, mask, weight, rho, integrate in _xc_grid_blocks(mf, spin_coeff, occ):
        tl, tr = (
            ni.eval_rho(mol, ao_value, dm, mask, xctype, hermi=1, with_lapl=False)
            .reshape(-1, weight.size)
            for dm in (left, right)
        )
        if td.method == 0:
            rho_alda, magnetization = _alda0_rho_and_denom(np, *rho, xctype)
            vxc, fxc = ni.eval_xc_eff(mf.xc, rho_alda, deriv=2, xctype=xctype, spin=1)[1:3]
            kernel, da, db = alda0_kernel_and_density_derivative(vxc, fxc, magnetization)
            fields = np.zeros((4, *tl.shape))
            fields[:, 0] = weight * np.stack((
                kernel * tl[0], kernel * tr[0], da * tl[0] * tr[0], db * tl[0] * tr[0],
            ))
        else:
            # Match cache_xc_kernel_sf_mc, including the shift of the reference input.
            rho_tmz = np.stack((rho[0] + rho[1], rho[0] - rho[1])) + 1e-11
            kernel, derivative = eval_mc(mf.xc, rho_tmz, deriv=3, xctype=xctype)[2:4]
            fl_field, fr_field = np.einsum("xyg,lyg,g->lxg", kernel, (tl, tr), 2 * weight)
            dn, dm = np.einsum("xg,yg,xyszg,g->szg", tl, tr, derivative, 2 * weight)
            fields = (fl_field, fr_field, dn + dm, dn - dm)

        for matrix, field in zip((fl, fr, *kxc), fields):
            integrate(matrix, field)

    # The grid integrators return electron-coordinate derivatives.
    fl[1:] *= -1
    fr[1:] *= -1
    kxc[:, 1:] *= -1
    return fl, fr, kxc


def _transition_exchange_potential(mf, density, exchange):
    omega, alpha, hyb = exchange
    result = hyb * _get_k(mf, density, hermi=0) if hyb else np.zeros_like(density)
    if omega and alpha != hyb:
        result += (alpha - hyb) * _get_k(mf, density, hermi=0, omega=omega)
    return result
