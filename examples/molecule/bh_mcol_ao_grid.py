"""BH / BLYP / MCOL，先按 AO 加权的 XC 积分细化 G2，再求激发态。

    python examples/molecule/bh_mcol_ao_grid.py --output bh_ao.npz
    python examples/molecule/bh_mcol_ao_grid.py --spin-order 2 --tol 0.05
    python examples/molecule/bh_mcol_ao_grid.py --fock-grad-shift 5e-9 --mcol-grad-shift 5e-9

本例到 G2 为止。G1 是 PySCF 的 ROKS 格点，G2 只给横向 MCOL 核及偏导使用。
在 BH 的 σ 空间，柱坐标方位角积分为 2π，只剩 (r,z)。每个点的 GGA 分量
按 (密度, 径向导数, 轴向导数) 排列。两个正则化参数默认均为 0，单位 bohr⁻⁴。
fock_grad_shift 只在 G1 上计算激发 Fock 修正，不影响参考态和 AO 选格点。
mcol_grad_shift 在每个自旋投影上同时修正横向核及其偏导，保留原分段节点。
保存的 coords、weights 含柱坐标 Jacobian，只适用于该轴对称子空间和轴向导数。
第二条命令只作快速演示。阈值约束单元的高阶矩，不是能量或 NAC 的误差上界。
自旋分段复用 experiment/adaptive_mcol.py，保留本机 Libxc 的密度截断。
"""

import argparse
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyscf import dft, gto, lib, symm

# 也可直接从未安装的源码目录运行，目录名不要求是 XTDDFT。
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
spin = import_module(f"{ROOT.name}.experiment.adaptive_mcol")
hxc = import_module(f"{ROOT.name}.utils.hxc_part")

X, W = np.polynomial.legendre.leggauss(16)
TAIL = np.polynomial.legendre.legvander(X, 15)[:, 14:16]
CHANNELS = [0, 1, 3]  # 在 y=0、x=r 的半平面取值。


def reference(distance):
    """先在常规 G1 上收敛 4α、2β 的 σσ 三重态，再保留完整 14σ 空间。"""
    mol = gto.M(atom=[("B", (0, 0, 0)), ("H", (0, 0, distance))],
                basis="aug-cc-pvdz", unit="Bohr", spin=2, symmetry="Coov", verbose=0)
    mf = dft.ROKS(mol, xc="BLYP")
    mf.irrep_nelec = {"A1": (4, 2)}
    mf.grids.level = 3
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    if not mf.converged:
        raise RuntimeError("BH ROKS 未收敛")
    sigma = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff) == "A1"
    mf.mo_coeff = np.asarray(mf.mo_coeff[:, sigma])
    mf.mo_energy = mf.mo_energy[sigma]
    mf.mo_occ = mf.mo_occ[sigma]
    np.testing.assert_array_equal(mf.mo_occ, [2, 2, 1, 1] + [0] * 10)
    return mf


def initial_cells(distance):
    # B 在 z=0，H 在 z=R。两个核和轴线都落在单元边界。
    radial = [0, .18, .7, 2., 5., 11., 22.]
    z = np.unique(np.r_[-np.array(radial), distance / 2, distance + np.array(radial)])
    return [(l, h, b, t) for l, h in zip(radial, radial[1:]) for b, t in zip(z, z[1:])]


def nodes(cell):
    """把参考方形的 GL16×16 规则映到柱坐标单元，r 为慢指标。"""
    l, h, b, t = cell
    r = (l + h + (h - l) * X) / 2
    z = (b + t + (t - b) * X) / 2
    coords = np.column_stack((np.repeat(r, 16), np.zeros(256), np.tile(z, 16)))
    weights = 2*np.pi * coords[:, 0] * (h-l)*(t-b)/4 * np.outer(W, W).ravel()
    return coords, weights


def fock_delta(mf, fock_grad_shift, t_ao=None):
    """只积分激发 Fock 的 B88 增量 ΔF，不求激发态。可选的 T 用于直接响应。"""
    # eη(ρ,g) = e(ρ,√(g²+η²)) - e(ρ,η) + e(ρ,0)。复用项目的补偿项及其导数。
    c = mf.mo_coeff
    ref = SimpleNamespace(mf=mf, xctype="GGA", fock_grad_shift=fock_grad_shift,
                          mo_coeff=(c, c), mo_occ=(mf.mo_occ > 0, mf.mo_occ == 2))
    zero = np.zeros((2, c.shape[1], c.shape[1]))
    return hxc.b88_excitation_fock(ref, zero, t_ao)


def transverse(mf, tm, spin_order, mcol_grad_shift=0.0):
    """返回 (n,m) 表示下的 f 和 ∂f。η=0 沿用原来的未正则化路径。"""
    if not mcol_grad_shift:
        return spin.eval_xc_eff_sf(mf.xc, tm, order=spin_order, block_size=32)[2:]
    # BH 高自旋 ROKS 中 ρα ≥ ρβ。使用相同的局部分段，只替换节点上的泛函导数。
    f = np.empty((4, 4, tm.shape[-1]))
    k = np.empty((4, 4, 2, 4, tm.shape[-1]))
    for start in range(0, tm.shape[-1], 32):
        block = slice(start, start + 32)
        n, m = tm[:, :, block]
        t, w = spin.spin_grid((n + m).T / 2, (n - m).T / 2, spin_order, paired=True)
        row, col = np.nonzero(w)
        s = 1 - 2*t[row, col]
        projected = np.stack((n[:, row], m[:, row] * s))
        # 项目例程已将补偿型二、三阶导数转到 (n, s m) 表示。
        fx, kx = hxc.__mcfun_fn_eval_xc(
            mf._numint, mf.xc, "GGA", projected, 3, mcol_grad_shift)[2:]
        first = np.r_[0, np.cumsum(np.count_nonzero(w, axis=1))[:-1]]
        f[..., block] = np.add.reduceat(fx[1, :, 1] * w[row, col], first, axis=-1)
        # 固定投影 s 求导：∂/∂m = s ∂/∂(s m)，只有最后一条磁化密度腿乘 s。
        part = kx[1, :, 1]
        part[:, :, 1] *= s
        k[..., block] = np.add.reduceat(part * w[row, col], first, axis=-1)
    return f, k


def fields(mf, ao, spin_order, mcol_grad_shift=0.0):
    """使用固定参考密度。先完成各空间点的局部分段自旋求积。"""
    v = ao[:4] @ mf.mo_coeff
    rho = np.stack([np.einsum("gi,xgi->xg", v[0, :, :n], v[:, :, :n]) for n in (4, 2)])
    rho[:, 1:] *= 2
    tm = np.stack((rho[0] + rho[1], rho[0] - rho[1]))
    f, k = transverse(mf, tm, spin_order, mcol_grad_shift)
    # 接口返回 f 与 ∂f/∂(n,m)。横向核 K=2f，n=ρα+ρβ，m=ρα-ρβ。
    f = 2 * f[CHANNELS][:, CHANNELS]
    k = 2 * k[CHANNELS][:, CHANNELS][:, :, :, CHANNELS]
    dk = np.stack((k[:, :, 0] + k[:, :, 1], k[:, :, 0] - k[:, :, 1]), axis=2)
    return rho[:, CHANNELS], f, dk


def products(a, b):
    """两组函数的乘积和空间梯度，形状 (3, 点数, 左函数数, 右函数数)。"""
    pair = a[:, :, :, None] * b[0, :, None, :]
    pair[1:] += a[0, :, :, None] * b[1:, :, None, :]
    return pair


def ao_indicator(mf):
    """只用 AO 尺度，不依赖任何激发向量、Z 向量或 MO 响应。"""
    mol = mf.mol
    sigma = mol.symm_orb[mol.irrep_name.index("A1")]
    occupied = mf.mo_coeff[:, :4]

    def indicator(ao, rho, kernel, dk):
        # B^a_{μν} = ∂a(χμ χν)，a=0 表示不求导。
        # b² = Tr(Bᵀ Dα B)。通过 Dα=Cocc Coccᵀ 求范数，避免弥散虚轨道两两
        # 相乘把尾区放大。另一侧仍遍历全部 σ AO。这里没有任何激发态信息。
        # d 分别计算左右 AO 中心移动的范数。3,6,9 槽为 z、xz、zz 导数。
        v = ao[CHANNELS] @ sigma
        dv = -ao[[3, 6, 9]] @ sigma
        o = ao[CHANNELS] @ occupied
        do = -ao[[3, 6, 9]] @ occupied

        def norm(a, b):
            return np.linalg.norm(products(a, b), axis=(-2, -1))

        b = norm(o, v)
        d = norm(do, v) + norm(o, dv)
        beta = norm(o[:, :, :2], v)

        # kxc 的中心导数槽最终与参考密度矩阵收缩，故第三条腿可直接用
        # 固定 D 时的 ∂ρσ/∂Z_A。分别检查 B、H，避免两个核的贡献相消。
        # 在 β 轨道节点附近，用任意虚轨道代替第二个占据因子会严重高估这一项。
        drho = []
        for p, q in mol.aoslice_by_atom()[:, 2:]:
            moved = -ao[[3, 6, 9], :, p:q] @ occupied[p:q]
            terms = 2 * products(o, moved).diagonal(axis1=2, axis2=3)
            drho.append(np.stack((terms.sum(axis=2), terms[:, :, :2].sum(axis=2))))

        # 保留核的符号，逐分量检查高阶矩。K 对称，因此只需检查一侧的 d。
        # 第三条 AO 腿 c 来自对参考密度求偏导，对应拉格朗日法中的 kxc。
        bb = b[:, None] * b[None, :]
        k3 = dk * bb[:, :, None, None, :]
        return np.vstack((rho[:, 0], (kernel * bb).reshape(9, -1),
                          (kernel * d[:, None] * b[None, :]).reshape(9, -1),
                          (k3 * np.stack((b, beta))).reshape(54, -1),
                          *((k3 * dr).reshape(54, -1) for dr in drho)))

    return indicator


def moments(values, weight):
    """各分量先带权积分掉另一个方向，再取 14、15 阶 Legendre 矩绝对值的最大值。"""
    y = (values * weight).reshape(-1, 16, 16)
    return tuple(np.max(np.abs(y.sum(axis=axis) @ TAIL)) for axis in (2, 1))


def refine(cell, er, ez):
    l, h, b, t = cell
    rs = [l, (l+h)/2, h] if er * 10 >= ez else [l, h]
    zs = [b, (b+t)/2, t] if ez * 10 >= er else [b, t]
    return [(x, y, u, v) for x, y in zip(rs, rs[1:]) for u, v in zip(zs, zs[1:])]


def adaptive_grid(mf, indicator, args):
    """只产出通过判据的单元。两个示例共用这一循环，父单元被拆分后不再累加。"""
    pending = initial_cells(args.distance)
    for level in range(40):
        children = []
        for cell in pending:
            coords, weight = nodes(cell)
            ao = mf.mol.eval_gto("GTOval_sph_deriv2", coords)
            rho, kernel, dk = fields(mf, ao, args.spin_order, args.mcol_grad_shift)
            values = indicator(ao, rho, kernel, dk)
            er, ez = moments(values, weight)
            if not np.isfinite([er, ez]).all():
                raise FloatingPointError(f"检测到非有限积分矩，单元 {cell}")
            if max(er, ez) > args.tol:
                children.extend(refine(cell, er, ez))
            else:
                yield cell, weight, ao, rho, kernel, dk, max(er, ez)
        print(f"第 {level+1} 轮，检查 {len(pending)} 个单元，下一轮 {len(children)} 个", flush=True)
        if not children:
            return
        pending = children
    raise RuntimeError(f"达到细分上限，仍有 {len(pending)} 个子单元待检查")


def options(description, tol):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=float, default=1.5, help="B–H 键长，bohr")
    parser.add_argument("--spin-order", type=int, default=16, help="每个自旋子区间的 GL 阶数")
    parser.add_argument("--tol", type=float, default=tol, help="单元高阶矩绝对阈值")
    parser.add_argument("--fock-grad-shift", "--fock_grad_shift", type=float, default=0.0,
                        help="G1 激发 Fock 的 B88 正则化参数，默认 0")
    parser.add_argument("--mcol-grad-shift", "--mcol_grad_shift", type=float, default=0.0,
                        help="G2 横向核及其偏导的正则化参数，默认 0")
    parser.add_argument("--output", type=Path, help="可选，保存 G2 格点为 npz")
    args = parser.parse_args()
    if not all(np.isfinite(x) and x > 0 for x in (args.distance, args.tol, args.spin_order)):
        parser.error("键长、阈值和阶数必须为正")
    for name in ("fock_grad_shift", "mcol_grad_shift"):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0:
            parser.error(f"{name} 必须为有限非负数")
    lib.num_threads(1)
    return args


def run(mf, indicator, args, accumulate):
    """接受的单元恰好覆盖整个圆柱，验证体积和自旋电子数后再保存。"""
    print(f"fock_grad_shift={args.fock_grad_shift:g}, mcol_grad_shift={args.mcol_grad_shift:g}")
    cells, errors = [], []
    charge = np.zeros(2)
    volume = 0.
    for cell, wt, ao, rho, kernel, dk, error in adaptive_grid(mf, indicator, args):
        cells.append(cell)
        errors.append(error)
        volume += wt.sum()
        charge += rho[:, 0] @ wt
        accumulate(ao, wt, kernel, dk)
    np.testing.assert_allclose(volume, np.pi * 22**2 * (44 + args.distance), rtol=1e-11)
    np.testing.assert_allclose(charge, mf.mol.nelec, atol=1e-5, rtol=0)
    print(f"G2 保留 {len(cells)} 个单元，{256*len(cells)} 点，最大高阶矩 {max(errors):.3e}")
    print("G2 电子数 (α, β)", charge)
    if args.output:
        xyz, weights = zip(*(nodes(cell) for cell in cells))
        np.savez(args.output, coords=np.vstack(xyz), weights=np.concatenate(weights),
                 cells=cells, errors=errors, charge=charge, distance=args.distance,
                 spin_order=args.spin_order, tol=args.tol, fock_grad_shift=args.fock_grad_shift,
                 mcol_grad_shift=args.mcol_grad_shift)


def calculate(args):
    mf = reference(args.distance)
    delta, _, _ = fock_delta(mf, args.fock_grad_shift)
    print("G1 激发 Fock 修正 max|ΔF| (α, β) / Ha", np.max(abs(delta), axis=(1, 2)))
    # 举例检查一个真实 AO 矩阵元和沿 δρσ=P 的核偏导积分。它们不参与选格点。
    # P 是 B(2s) H(1s) 的 AO 乘积及其梯度，不是某个激发态的跃迁密度。
    (mu,) = mf.mol.search_ao_label("0 B 2s")
    (nu,) = mf.mol.search_ao_label("1 H 1s")
    integrals = np.zeros(3)

    def accumulate(ao, weight, kernel, dk):
        v = ao[CHANNELS]
        p = products(v[:, :, [mu]], v[:, :, [nu]])[:, :, 0, 0]
        integrals[0] += np.einsum("ag,abg,bg,g->", p, kernel, p, weight)
        integrals[1:] += np.einsum("ag,abscg,bg,cg,g->s", p, dk, p, p, weight)

    run(mf, ao_indicator(mf), args, accumulate)
    print("B(2s) H(1s) 的 ∫PᵀKP 和沿 P 的 α、β 偏导积分", integrals)
    return integrals


if __name__ == "__main__":
    calculate(options(__doc__, 1e-3))
