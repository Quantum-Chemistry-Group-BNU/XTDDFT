"""Direct electron spin-spin contribution to molecular zero-field splitting."""

from functools import partial
from itertools import islice
from types import CodeType, FunctionType, SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.data import nist
from pyscf.scf import jk

from ...utils.backend import _asnumpy, get_array_module, require_cupy, resolve_backend
from ..base import (
    _check_reference, _check_solution, _is_pbc_mf, _positive_integer,
    _reject_k_method, _validated_occupations,
)
from ..sf_tda_up import SF_TDA_up
from ..xtda import XTDA
from ..xsf_tda_down import XSF_TDA_down


def _r_action(mol, dm):
    """Contract R[hp,kq] = J[hk,qp] - J[hp,kq] against dm[k,q] in the AO basis."""
    return next(_r_actions(mol, [dm]))


def _r_actions(mol, densities):
    """Evaluate the same R operator for a batch of nonsymmetric AO densities."""
    # int2e_ip1ip2 仅对 i 和 k 求导。两对 AO 乘积分别补齐导数，
    # 交换项的四种位置都要保留，激发振幅对应的 dm 通常不对称。
    # 直接项可先合并被收缩的一对，再补上输出指标的转置。
    scripts = ('ijkl,jk->il', 'ijkl,ik->jl', 'ijkl,jl->ik', 'ijkl,il->jk', 'ijkl,lk->ij')
    matrices = [m for dm in densities for m in (dm, dm, dm, dm, dm + dm.T)]
    result = jk.get_jk(mol, matrices, scripts * len(densities), intor='int2e_ip1ip2',
                       aosym='s1', comp=9)
    for i in range(len(densities)):
        k1, k2, k3, k4, j = result[5*i:5*i+5]
        yield k1 + k2 + k3 + k4 - j - j.transpose(0, 2, 1)


def _make_rys(mol):
    """Prepare the mixed (di j | dk l) derivatives for a single CUDA device."""
    from gpu4pyscf.hessian import rhf

    if rhf.num_devices != 1:
        raise ValueError("Select one GPU with CUDA_VISIBLE_DEVICES for SSC")
    if mol.omega != 0 or mol._bas[:, 1].max() > rhf.LMAX:
        raise NotImplementedError("GPU SSC requires Coulomb integrals and supported shells")

    # GPU4PySCF 的 Hessian 驱动同时调用同侧和异侧二阶导数。仅在本地
    # 副本中跳过同侧的 type12，复用原有筛选和调度，不修改全局 Hessian。
    fn = getattr(rhf, '_partial_ejk_ip2', None)
    names = set()
    if fn is not None:
        for code in fn.__code__.co_consts:
            if isinstance(code, CodeType):
                names.update(code.co_names)
    if not {'RYS_per_atom_jk_ip2_type12', 'RYS_per_atom_jk_ip2_type3'} <= names:
        raise RuntimeError("Unsupported GPU4PySCF Hessian driver. Use backend='cpu' for SSC.")
    lib = SimpleNamespace(
        RYS_per_atom_jk_ip2_type12=lambda *args: 0,
        RYS_per_atom_jk_ip2_type3=rhf.libvhf_rys.RYS_per_atom_jk_ip2_type3,
    )
    mixed = FunctionType(fn.__code__, dict(fn.__globals__, libvhf_rys=lib),
                         fn.__name__, fn.__defaults__)
    opt = rhf._VHFOpt(mol, direct_scf_tol=1e-14, tile=1).build()
    # RHF 默认组合为 J-K/2，SSC 需要 K-J。
    return partial(mixed, mol, vhfopt=opt, k_factor=-2., verbose=0)


def _quadratic(rys, x, symmetric=False):
    """Evaluate Q(X) = X:R(X) without storing a four-index AO tensor."""
    # R 与转置可交换，对称和反对称部分的交叉项为零。反对称部分只有交换项。
    w = rys((x+x.T)*0.5, j_factor=-1.).sum(axis=(0, 1))
    if not symmetric:
        w += rys((x-x.T)*0.5, j_factor=0.).sum(axis=(0, 1))
    return w


def _batched_quadratic(rys, x, symmetric=False):
    if symmetric:
        return _quadratic(rys, x, symmetric=True)
    # Two spin channels X/2 and X.T/2 give J(sym X) and K(sym X)+K(antisym X)
    # with the UHF exchange prefactor. Only one Rys integral pass is needed.
    pair = require_cupy().stack((x, x.T)) * .5
    return rys(pair, j_factor=-1.).sum(axis=(0, 1))


def _actions(mol, densities):
    # Bound density and Cartesian output panels, including per-thread JK buffers.
    panels = 64 + 45 * lib.num_threads()
    count = max(1, min(8, (256 << 20) // (8 * mol.nao**2 * panels)))
    while batch := list(islice(densities, count)):
        yield from zip(batch, _r_actions(mol, batch))


def _xtda_coefficients(n):
    """Coefficients of W0, particle, hole and residual terms in CV0, CO, OV, CV1 order."""
    # CV(1) 的主项按 beta - alpha 定相。伴随的开壳层翻转已计入 t、r 和 TT 对角项。
    denom = n*(n+2)
    t = (n-1)/np.sqrt(2*denom)
    r = (n-4)/np.sqrt(2*denom)
    u, v, w = 1/np.sqrt(2), np.sqrt(2)*t, 4*(n-1)/denom
    b = np.array([1., 1., 1., 1-12/denom])
    p = np.array([[0, -u, 0, -v], [-u, -1, 0, -r], [0, 0, 1, 0], [-v, -r, 0, w]])
    h = np.array([[0, 0, -u, v], [0, 1, 0, 0], [-u, 0, -1, r], [v, 0, r, w]])
    # R 只需作用在 CO-OV 和 CV(1) 上。下标 0、1 对应这两个组合。
    g = np.array([[-0.5, -t], [-t, -(n-1)/(n+2)]])
    return b, p, h, g


def _xsf_coefficients(n):
    """Coefficients for normalized projected CV, CO, OV, OO excitations (n >= 4)."""
    # 在左右种子上都施加 1 - S₋S₊/n + S₋²S₊²/[2n(n+1)]。
    # 对种子 a†(pβ)a(hα)|0> 作用一次 S₊ 得 Eα - Eβ，再作用一次得 -2U。
    # 其中 Eα 只在 p∈V 时存在，Eβ 只在 h∈C 时存在，U 是 UP 种子。
    # OO 上的一次升自旋只给出 Tr(Xoo)|0>，在无迹空间中消失。
    # 将 S₋ 移过 W，用 [S₊,[W,S₋]] = -6W 化简，再除以两侧投影范数。
    # b、p、h 按原四块排列。g 中 CO 和 OV 同号，合并为 CV、CO+OV、OO 三组。
    a = (n-2)*(n-3)
    b1 = (n-3)*(n+2)/(n*(n-1))
    b = np.array([a*(n+2)*(n+3)/(n*n*(n-1)*(n+1)), b1, b1, 1.])
    g21 = a/(2*n*np.sqrt(n*(n+1)))
    g20 = a/(2*n*np.sqrt((n+1)*(n-1)))
    g10 = (n-3)/(2*np.sqrt(n*(n-1)))
    g = np.array([[a/(2*n*(n+1)), g21, g20],
                  [g21, a/(2*n*(n-1)), g10],
                  [g20, g10, 0.5]])
    # 同一空穴只可能连接 CV/CO 或 OV/OO。交换 CO、OV 得到共粒子项。
    p = np.zeros((4, 4))
    p[0, 0] = -2*g[0, 0]*(n+2)/n
    # CV 与 CO 的投影范数不同，混合块需同时除以 N_CV 和 N_CO。
    p[0, 1] = p[1, 0] = -2*g21*(n+2)/(n-1)
    p[1, 1] = -b1
    p[2:, 2:] = -2*g[1:, 1:]
    h = p[np.ix_([0, 2, 1, 3], [0, 2, 1, 3])]
    return b, p, h, g


def _root_w(w0, contract, blocks, coeff, residual):
    """Evaluate X.T W X for one real root, with X indexed by hole and particle."""
    b, p, h, g = coeff
    # B0 = δhk δpq W0，P = δhk f[p,q]，H = δpq f[k,h]。
    # 直接累加与 f 收缩的一体矩阵，保留同一根内所有交叉项。
    # p、h 已含空穴的费米符号。左右块两个次序都遍历，不能再乘 2。
    xp = get_array_module(blocks)
    w = w0 * xp.dot(xp.asarray(b), xp.einsum('ihp,ihp->i', blocks, blocks))
    density = xp.zeros_like(blocks[0], dtype=np.float64)
    for i, j in zip(*np.nonzero(p)):
        density += p[i,j] * (blocks[i].T @ blocks[j])
    for i, j in zip(*np.nonzero(h)):
        density += h[i,j] * (blocks[i] @ blocks[j].T)
    return w + contract(density, g, residual)


def _contract_cpu(mol, mo, f, density, g, residual, *, action=_r_action):
    w = np.einsum('xij,ij->x', f, density)
    # R 的左右振幅都转到 AO 基，逐组收缩，避免构造四指标积分和组态矩阵。
    dm = mo @ residual @ mo.T
    for i, right in enumerate(dm):
        if np.any(right):
            left = np.einsum('j,jpq->pq', g[i], dm)
            w += np.einsum('xij,ij->x', action(mol, right), left)
    return w.reshape(3, 3)


def _contract_gpu(rys, mo, dm, density, g, residual, *, quadratic=_quadratic):
    cp = require_cupy()
    d = mo @ density @ mo.T
    # f:D = -P:R(D)/2 = [Q(P-D) - Q(P+D)]/8，P 为单占轨道密度。
    w = (quadratic(rys, dm-d, symmetric=True) - quadratic(rys, dm+d, symmetric=True)) / 8
    # 对至多 3×3 的实对称 g 作谱分解，保留不同组态之间的两个交叉项。
    values, vectors = np.linalg.eigh(g)
    for value, col in zip(values, vectors.T):
        if abs(value) > 1e-15:
            z = cp.tensordot(cp.asarray(col), residual, axes=1)
            w += value * quadratic(rys, mo @ z @ mo.T)
    return w


def _principal_axes(tensor):
    """Order principal values by |X| <= |Y| <= |Z| and use right-handed axes."""
    values, axes = np.linalg.eigh(tensor)
    order = np.argsort(abs(values), axis=1)
    x, y, z = np.take_along_axis(values, order, axis=1).T
    axes = np.take_along_axis(axes, order[:, None, :], axis=2)
    axes[:, :, 0] *= np.sign(np.linalg.det(axes))[:, None]
    # 零张量没有可指定的主轴。简并主值只确定对应的子空间。
    axes[z == 0] = np.nan
    return 1.5*z, 0.5*(x-y), axes


class SSC:
    """First-order direct spin-spin splitting of individual spin multiplets.

    Parameters
    ----------
    obj : SCF or TDA object
        Converged molecular ROHF/ROKS reference or a solved XTDA, SF_TDA_up
        or projected XSF_TDA_down object on that reference. Uses fixed real
        spatial orbitals.
    backend : {'auto', 'cpu', 'gpu'}, default='auto'
        Follow the project backend or select PySCF or GPU4PySCF explicitly.
        Results are NumPy arrays for both backends.

    Attributes
    ----------
    states : ndarray
        Physical state labels. Zero denotes the SCF reference.
    tensor : ndarray
        Cartesian traceless D tensors in cm^-1, shape (nroots, 3, 3).
    D, E : ndarray
        Axial and rhombic parameters in cm^-1, shape (nroots,).
    axes : ndarray
        Principal axes X, Y, Z as columns in the molecular frame, one matrix
        per root. Zero tensors have undefined axes (NaN).

    Notes
    -----
    Uses spin-adapted TDA wavefunctions. No SOC contributions or couplings
    between different electronic roots are included.
    """

    def __init__(self, obj, backend='auto'):
        self.backend = resolve_backend(backend)
        self.td = obj if isinstance(obj, (XTDA, SF_TDA_up, XSF_TDA_down)) else None
        self.mf = obj if self.td is None else obj.mf
        _reject_k_method(self.mf)
        if _is_pbc_mf(self.mf):
            raise NotImplementedError("SSC 目前只支持分子体系")
        if self.mf.mo_occ is not None and np.ndim(self.mf.mo_occ) != 1:
            raise NotImplementedError("SSC requires a restricted ROHF/ROKS reference")
        self.mol = self.mf.mol
        #: Spin of the selected multiplets.
        self.S = self.mol.spin / 2.0
        if isinstance(obj, SF_TDA_up):
            self.S += 1
        elif isinstance(obj, XSF_TDA_down):
            self.S -= 1
        self.states = self.tensor = self.D = self.E = self.axes = None

    def _states(self, state):
        td = self.td
        if td is None:
            if state is not None and state != 0:
                raise ValueError("SSC on an SCF reference requires state=0")
            _check_reference(self.mf)
            return np.array([0])
        if isinstance(td, XSF_TDA_down) and (self.S < 0 or td.SA != 3 or not td.re):
            raise NotImplementedError("XSF-TDA SSC requires 2S_ref >= 2, SA=3 and remove=True")
        if state is not None:
            state = _positive_integer(state, "state")
            _check_solution(td, state, single_root=True)
            return np.array([state])
        _check_solution(td, 1)
        return np.arange(1, td.nstates+1)

    def _excited_w(self, root, mo, w0, contract):
        td = self.td
        xp = get_array_module(mo)
        dtype = np.result_type(td.v.dtype, np.float64)
        nc, n = td.nc, td.no
        c, o, v = slice(0, nc), slice(nc, nc+n), slice(nc+n, None)
        # 取求解器自身的分块与轨道次序，统一嵌入 X[hole, particle]。
        # UP 的 type_u 不代表非限制性参考，参考类型由 mf.mo_occ 判断。
        if isinstance(td, SF_TDA_up):
            x = xp.zeros((1, mo.shape[1], mo.shape[1]), dtype=dtype)
            x[0, c, v] = xp.asarray(td._state_amplitude(root))
            # UP 的粒子与空穴自旋相反，W = B0 + P + H + R/2。
            coeff = np.ones(1), np.ones((1, 1)), np.ones((1, 1)), np.array([[0.5]])
            residual = x
        else:
            x = xp.zeros((4, mo.shape[1], mo.shape[1]), dtype=dtype)
            if isinstance(td, XTDA):
                blocks = td._state_blocks(root)
                x[0,c,v], x[1,c,o], x[2,o,v], x[3,c,v] = (xp.asarray(a[0]) for a in blocks)
                coeff = _xtda_coefficients(n)
                residual = xp.stack((x[1]-x[2], x[3]))
            else:
                # _state_analysis_blocks 已把压缩的 OO 振幅还原到无迹空间。
                blocks = td._state_analysis_blocks(root)
                x[0,c,v], x[1,c,o], x[2,o,v], x[3,o,o] = map(xp.asarray, blocks)
                if abs(xp.trace(x[3])) > 1e-8:
                    raise ValueError("XSF-TDA SSC requires traceless OO amplitudes")
                coeff = _xsf_coefficients(n)
                residual = xp.stack((x[0], x[1]+x[2], x[3]))
        if not np.isclose(float(xp.linalg.norm(x)), 1., rtol=1e-7, atol=1e-10):
            raise ValueError("SSC requires normalized TDA amplitudes")
        # 实轨道下各分量的 CSF 矩阵实对称，X† K X 中实部和虚部的交叉项相消。
        w = _root_w(w0, contract, x.real, coeff, residual.real)
        if xp.iscomplexobj(x):
            w += _root_w(w0, contract, x.imag, coeff, residual.imag)
        return w

    _make_rys = staticmethod(_make_rys)
    _ground_gpu = staticmethod(_quadratic)
    _ground_cpu = None

    def _cpu_actions(self, states, mo):
        if self.td is not None and not self.td.accelerate:
            return _r_action, _r_action
        ground = self._ground_cpu
        if self.td is None:
            return ground or _r_action, _r_action

        def requests():
            for label in states:
                rows = []

                def collect(density, g, residual):
                    rows.extend(m for m in mo @ residual @ mo.T if m.any())
                    return 0.

                self._excited_w(label - 1, mo, np.zeros((3, 3)), collect)
                yield from rows

        def densities(dm):
            if ground is None:
                yield dm
            yield from requests()

        responses = None

        def consume(mol, dm):
            nonlocal responses
            if responses is None:
                responses = _actions(mol, densities(dm))
            source, value = next(responses)
            if not np.array_equal(source, dm):
                raise RuntimeError("SSC contraction order changed")
            return value

        return ground or consume, consume

    def kernel(self, state=None):
        """Calculate the Cartesian SSC tensors and principal-axis parameters.

        Parameters
        ----------
        state : int, optional
            Select one excited root (one-based) or the reference (0 for SCF).
            By default calculate all roots of the supplied object.

        Returns
        -------
        tensor : numpy.ndarray
            Shape (nroots, 3, 3) in cm^-1, including the root axis for a
            single state. See D, E and axes for principal parameters.
        """
        self.states = self.tensor = self.D = self.E = self.axes = None
        states = self._states(state)
        occ = _asnumpy(_validated_occupations(self.mf))
        mo = self.mf.mo_coeff
        if np.issubdtype(mo.dtype, np.complexfloating):
            raise NotImplementedError("SSC requires real spatial orbitals")
        if self.td is not None and np.any(occ[:-1] < occ[1:]):
            raise ValueError("SSC requires the solver's C|O|V orbital order")

        # 自旋秩二选择定则。S=0 或 1/2 时整个多重态的直接 SSC 为零。
        tensor = np.zeros((len(states), 3, 3))
        if self.S >= 1:
            xp = require_cupy() if self.backend == 'gpu' else np
            mo = _asnumpy(mo, dtype=np.float64) if xp is np else xp.asarray(mo, dtype=np.float64)
            opened = mo[:, xp.asarray(occ == 1)]
            dm = opened @ opened.T
            # 所有根共用 f[p,q] = 1/2 Σu A[pu;qu]，u 只遍历单占轨道。
            # R(P_open) = -2 f，W0 = 1/2 Tr_open f。
            if self.backend == 'gpu':
                rys = self._make_rys(self.mol)
                w0 = -0.25 * self._ground_gpu(rys, dm, symmetric=True)
                quadratic = _batched_quadratic if self.td is not None and self.td.accelerate else _quadratic
                contract = partial(_contract_gpu, rys, mo, dm, quadratic=quadratic)
            else:
                ground, action = self._cpu_actions(states, mo)
                f_ao = -0.5 * ground(self.mol, dm)
                w0 = np.einsum('xij,ij->x', f_ao, dm).reshape(3, 3) / 2
                if self.td is not None:
                    contract = partial(_contract_cpu, self.mol, mo, mo.T @ f_ao @ mo, action=action)
            if self.td is None:
                tensor[0] = _asnumpy(w0)
            else:
                for i, label in enumerate(states):
                    tensor[i] = _asnumpy(self._excited_w(label-1, mo, w0, contract))
            # 对笛卡尔分量取对称无迹部分，消去标量接触项。电子对只计一次。
            tensor = (tensor + tensor.transpose(0, 2, 1)) / 2
            tensor -= np.trace(tensor, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3
            kappa = (nist.G_ELECTRON*nist.ALPHA/2)**2
            tensor *= kappa*nist.HARTREE2WAVENUMBER / (self.S*(2*self.S-1))
        self.D, self.E, self.axes = _principal_axes(tensor)
        self.states, self.tensor = states, tensor
        return tensor
