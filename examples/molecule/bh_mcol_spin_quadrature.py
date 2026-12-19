"""BH / BLYP 的分段 MCOL 自旋积分。依赖 NumPy 和 SciPy。

    python examples/molecule/bh_mcol_spin_quadrature.py

spin_grid 给出一个空间格点的节点和权重。blyp_kernel 计算用于自旋翻转
响应矩阵的横向核及其方向导数。输入的两行依次为 α、β，每行是
(ρ, ∂xρ, ∂yρ, ∂zρ)，单位为原子单位，假定 ρα ≥ ρβ（高自旋 ROKS）。

本例只改自旋求积。mcol_grad_shift 用于投影核，激发 Fock 的
fock_grad_shift 在自旋积分之外独立施加。批量扫描用同一公式的编译实现。
"""
from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre


@lru_cache(None)
def _gauss(order):
    x, w = roots_legendre(order)
    return (x + 1) / 2, w / 2


def spin_grid(rho, order=16):
    """折叠两支 t=(1±s)/2，返回 [0,1] 上的节点 t 和积分权重 w。

    每段取 order 个节点。用 w 对被积函数求和，无需额外乘 t² 或 1/2。
    在 t=0 附近按十进位分段，另外解析定位梯度抵消处并向两侧扩展。
    """
    rho = np.asarray(rho, dtype=float)
    if rho.shape != (2, 4):
        raise ValueError("rho must have shape (2, 4)")
    a, b = rho
    if not (np.isfinite(rho).all() and a[0] >= b[0] >= 0):
        raise ValueError("Require finite inputs and rho_alpha >= rho_beta >= 0")
    if a[0] + b[0] < 1e-18:
        return np.empty(0), np.empty(0)

    cuts = [0., .5, 1., *(10.**-j for j in range(1, 17))]
    delta = a - b
    if delta[0] > 0:
        cuts.append((1e-18 - b[0]) / delta[0])  # B88 的单自旋密度阈值
        if a[0] + b[0] >= 1e-14:
            t = (1e-14 - b[0]) / delta[0]      # LYP 同时使用两支
            cuts.extend((t, 1 - t))

    # 梯度模的极小点和局部尺度。加密只发生在自旋变量 t 上。
    dg = delta[1:]
    norm2 = dg @ dg
    if norm2 > 0:
        t0 = np.clip(-(b[1:] @ dg) / norm2, 0., 1.)
        p = b + t0 * delta
        width = max(np.linalg.norm(p[1:]), p[0]**(4/3), 1e-30) / np.sqrt(norm2)
        cuts.append(t0)
        while 0 < width < 1:
            cuts.extend((t0 - width, t0 + width))
            width *= 5

    edges = np.unique(np.clip(cuts, 0., 1.))
    h = np.diff(edges)[:, None]
    x, w = _gauss(order)
    return (edges[:-1, None] + h * x).ravel(), (h * w).ravel()


def blyp_kernel(rho, drho, mcol_grad_shift=0., order=16):
    """返回 4×4 的 K 和 dK/dR。drho 含轨道响应。对被积函数求导后再积分。"""

    rho, drho = np.asarray(rho, float), np.asarray(drho, float)
    eta = mcol_grad_shift
    if drho.shape != rho.shape or not np.isfinite(drho).all():
        raise ValueError("Expected two finite (2, 4) arrays")
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("mcol_grad_shift must be finite and nonnegative")
    t, w = spin_grid(rho, order)
    if not len(t):
        return np.zeros((4, 4)), np.zeros((4, 4))

    def project(pair):
        a, b = pair
        return b[:, None] + np.stack([t, 1-t])[:, None, :] * (a-b)[:, None]

    p, dp = project(rho), project(drho)
    K, dK = _b88(p[0], dp[0], w, eta)
    # LYP 对梯度不变量呈线性，补偿后保持原式。两支联合计算 2∂²/∂m²。
    if rho[:, 0].sum() >= 1e-14:
        corr, dcorr = _lyp(p, dp, w)
        K += corr
        dK += dcorr
    return K, dK


def _shape(t):
    """B88 单自旋交换能密度 n^(4/3) h(t)。这里 t 是约化梯度的平方，与自旋节点无关。"""
    beta = .0042
    x = np.sqrt(t)
    u = 1/np.sqrt(1+t)
    s = x*np.arcsinh(x)
    s1 = .5*(s/t + u)
    s2 = .5*((s1-s/t)/t - .5*u**3)
    s3 = .5*((s2-2*(s1-s/t)/t)/t + .75*u**5)
    # t 很小时直接求二、三阶导数会发生相消。
    small = t < .002
    if small.any():
        poly = np.polynomial.Polynomial([0, 1, -1/6, 3/40, -5/112, 35/1152, -63/2816])
        for j, values in enumerate((s, s1, s2, s3)):
            values[small] = poly.deriv(j)(t[small])
    inv = 1/(1+6*beta*s)
    v = 6*beta*inv
    r = t*inv
    r1 = inv-v*s1*r
    r2 = -v*(2*s1*r1+s2*r)
    r3 = -v*(3*s1*r2+3*s2*r1+s3*r)
    return -.75*(6/np.pi)**(1/3)-beta*r, -beta*r1, -beta*r2, -beta*r3


def _b88(p, dp, w, eta):
    """B88 自旋可分。两支折叠后只算第一支的 Hessian 和沿 R 的导数。"""
    use = p[0] >= 1e-18
    n, g = p[0, use], p[1:, use]
    dn, dg = dp[0, use], dp[1:, use]
    w = w[use]
    a = 4/3
    u = n*np.cbrt(n)
    v = 1/u
    rel = dn/n
    t_min = 1e-40*v**2
    t = np.maximum(t_min, ((g*g).sum(axis=0)+eta**2)*v**2)
    dt = 2*(g*dg).sum(axis=0)*v**2 - 2*a*t*rel
    h, h1, h2, h3 = _shape(t)

    def density(s, h, h1, h2, h3):
        H = a*(a-1)*h + s*(2*a*h1 + 4*a*a*s*h2)
        H1 = a*(a+1)*h1 + s*((2*a+8*a*a)*h2 + 4*a*a*s*h3)
        return H, H1

    A, At = density(t, h, h1, h2, h3)
    dA = At*dt
    if eta:
        # e(n,√(g²+η²)) − e(n,η) + e(n,0)，补偿仅影响纯密度导数。
        base = eta**2*v**2
        H0, H0t = density(base, *_shape(base))
        Hz, Hzt = density(t_min, *_shape(t_min))
        A = (A-H0)+Hz
        dA += (H0t*base-Hzt*t_min)*2*a*rel

    # 混合块为 B g，梯度块为 C I + E g gᵀ。
    B = -2*a*v/n*(h1 + 2*t*h2)
    C = 2*v*h1
    E = 4*v**3*h2
    dB = -(a+1)*B*rel - 2*a*v/n*(3*h2+2*t*h3)*dt
    dC = -a*C*rel + 2*v*h2*dt
    dE = -3*a*E*rel + 4*v**3*h3*dt
    K = np.zeros((4, 4))
    dK = np.zeros_like(K)
    K[0, 0] = w @ (u/n**2*A)
    dK[0, 0] = w @ (u/n**2*(dA+(a-2)*A*rel))
    K[1:, 0] = K[0, 1:] = g @ (w*B)
    dK[1:, 0] = dK[0, 1:] = g @ (w*dB) + dg @ (w*B)
    K[1:, 1:] = (w @ C)*np.eye(3) + (g*(w*E)) @ g.T
    cross = (dg*(w*E)) @ g.T
    dK[1:, 1:] = (w @ dC)*np.eye(3) + (g*(w*dE)) @ g.T + cross + cross.T
    return K, dK


def _lyp(p, dp, weights):
    """直接用总密度、磁化及其梯度展开 LYP 的 2∂²/∂m²，避免近完全极化时的相消。"""
    x, y = np.maximum(p[:, 0], 1e-14)
    dx, dy = dp[:, 0]
    n, m = x+y, x-y
    dn, dm = dx+dy, dx-dy
    g, j = p[0, 1:] + p[1, 1:], p[0, 1:] - p[1, 1:]
    dg, dj = dp[0, 1:] + dp[1, 1:], dp[0, 1:] - dp[1, 1:]
    a, b, c, d = .04918, .132, .2533, .349
    r, z = dn/n, 1/np.cbrt(n)
    den = 1/(1+d*z)
    delta = z * (c+d*den)
    u = 4*a*den/n
    du = u * (d*z*den/3-1) * r
    W = -2*a*b*np.exp(-c*z)*den*z**2/n**3
    dW = W * (delta-11) * r/3
    B, dB = (11-delta)/18, (c+d*den**2)*z*r/54
    Q, dQ = n-3*m*m/n, dn-3*m*(2*dm-m*r)/n
    U, dU = n/2+B*Q/4, dn/2+(dB*Q+B*dQ)/4
    H, dH = (4*m*m-n*n)/18, (4*m*dm-n*dn)/9
    L = U*g + 4/9*m*j
    dL = dU*g + U*dg + 4/9*(dm*j+m*dj)

    X, Y = np.cbrt(x), np.cbrt(y)
    h, v = X**2+Y**2, x*X**2-y*Y**2
    dh, dv = 2/3*(dx/X+dy/Y), 5/3*(X**2*dx-Y**2*dy)
    C = 2**(11/3)*.3*(3*np.pi**2)**(2/3)
    A = C*(-.5*(x*x*X**2+y*y*Y**2) - 4/3*m*v + 10/9*x*y*h)
    dA = C*(-4/3*(x*X**2*dx+y*Y**2*dy+dm*v+m*dv) + 10/9*((dx*y+x*dy)*h+x*y*dh))
    gg, gm = (7*delta-39)/36, -1.5*B*m/n
    dgm = -1.5*(dB*m+B*(dm-m*r))/n
    A += (gg*g*g + 2/9*j*j + gm*g*j).sum(axis=0)
    dA += (-3.5*dB*g*g + 2*gg*g*dg + 4/9*j*dj + dgm*g*j + gm*(dg*j+g*dj)).sum(axis=0)

    def integrate(nn, ng, grad):
        result = np.eye(4) * (grad @ weights)
        result[0, 0] = nn @ weights
        result[1:, 0] = result[0, 1:] = ng @ weights
        return result

    return (integrate(u+W*A, W*L, W*H),
            integrate(du+dW*A+W*dA, dW*L+W*dL, dW*H+W*dH))


if __name__ == "__main__":
    # R = 1.2 bohr，空间格点 (5.82850375, 0, 3.91551893) bohr。
    rho = np.array([
        [3.1355056812243864e-4, -2.0534770981306240e-4, 0., -1.0254974187107638e-4],
        [8.0536912563983711e-11, 2.3941502630617920e-9, 0., 1.2441668283745047e-9],
    ])
    drho = np.array([
        [-1.9738841301920483e-6, -1.7093884801725801e-5, 0., 7.7042375844609797e-6],
        [-8.4337772795575625e-10, -4.3989091301826455e-7, 0., -1.9148202891209735e-7],
    ])
    t, w = spin_grid(rho)
    assert len(t) == 512
    np.testing.assert_allclose([w.sum(), w @ t, w @ (t*t)], [1., .5, 1/3], atol=1e-14, rtol=0.)
    print(f"{len(t)//16} panels, {len(t)} nodes, sum(w) = {w.sum():.15g}")
    # 用批量扫描的编译实现独立计算的结果检查核及解析导数。
    for eta, reference in [(0., (-1919.5348584, 238465.5620324)),
                           (5e-9, (-1149.3454935, 8830.4766489))]:
        K, dK = blyp_kernel(rho, drho, eta)
        np.testing.assert_allclose([K[3, 3], dK[3, 3]], reference, rtol=1e-8)
        print(f"eta = {eta:g}    Kzz = {K[3,3]:.10g}    dKzz/dR = {dK[3,3]:.10g}")
