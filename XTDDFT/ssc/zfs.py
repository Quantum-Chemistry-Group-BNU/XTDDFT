"""Zero-field splitting from spin-orbit state interaction and direct spin-spin coupling."""

import warnings
from functools import lru_cache

import numpy as np
from pyscf.data import nist
from scipy.linalg import eigh

from ...utils.backend import _asnumpy, require_cupy, resolve_backend
from ...utils.symmetry import group_degenerate_roots
from ..base import _check_reference, _check_solution, _positive_integer, _validated_occupations
from . import ssc as impl
from .ssc import SSC, _principal_axes


def _eigh(h, backend):
    """Keep small SI matrices on the host and return NumPy arrays in both cases."""
    if backend == 'gpu' and h.shape[0] >= 256:
        cp = require_cupy()
        e, v = cp.linalg.eigh(cp.asarray(h))
        return e.get(), v.get()
    return eigh(h, driver='evd')


def _quadrupole(S):
    """Return the spin quadrupoles Q[xyz,xyz,M,M'] in ascending M order."""
    # SI_driver 的 M 从 -S 到 S 递增，升算符位于下副对角线。
    m = np.arange(-S, S+1)
    plus = np.diag(np.sqrt((S-m[:-1])*(S+m[:-1]+1)), -1)
    spin = np.array([(plus+plus.T)/2, (plus-plus.T)/(2j), np.diag(m)])
    ss = spin[:, None] @ spin[None, :]
    q = (ss + ss.swapaxes(0, 1)) / 2
    q -= S*(S+1)/3 * np.eye(3)[:, :, None, None] * np.eye(len(m))
    return q


# 升序 M = (-1, 0, +1) 基下的笛卡尔三重态零场基 |Tx>, |Ty>, |Tz>，满足 Sa |Ta> = 0。
_TRIPLET_CARTESIAN = np.array([
    [1.0, 1.0j, 0.0],
    [0.0, 0.0, np.sqrt(2.0)],
    [-1.0, 1.0j, 0.0],
], dtype=np.complex128) / np.sqrt(2.0)


def _project_tensor(S, energies, vectors, weight_gap=1.):
    """Project an isolated multiplet onto its rank-two spin Hamiltonian."""
    # 极分解的酉因子 U V† 等价于 C(C†C)^(-1/2)，无需显式求逆。
    u, singular, vh = np.linalg.svd(vectors)
    if singular[-1] < 1e-8:
        raise ValueError("Singular multiplet projection. Check the SI space and target root.")
    # 入选与落选的边界权重相差不到一个百分点时，微小扰动也可能改变归属。
    if singular[-1]**2 <= 0.5 or weight_gap < 0.01:
        warnings.warn("Strong mixing with other roots. The target multiplet may not be isolated.",
                      RuntimeWarning, stacklevel=3)
    rotation = u @ vh
    # 先去掉质心，避免激发能远大于零场分裂时丢失精度。
    h = (rotation * (energies-energies.mean())) @ rotation.conj().T
    q = _quadrupole(S)
    tensor = np.zeros((3, 3))
    if S >= 1:
        # 对称无迹空间有五个独立分量。Q 的 Gram 算符在该空间正比于单位阵，
        # 归一化系数为其迹除以 5。非对角分量 ab 和 ba 均参与求和。
        norm = np.vdot(q, q).real / 5
        tensor = np.einsum('abij,ji->ab', q, h).real / norm
        tensor -= np.eye(3)*tensor.trace()/3
    residual = np.linalg.norm(h - np.einsum('ab,abij->ij', tensor, q))
    return tensor, residual


def _ground(fn):
    previous = None

    def reuse(source, dm, **kwargs):
        nonlocal previous
        if (previous is None or previous[0] is not source or
                not impl.get_array_module(dm).array_equal(previous[1], dm)):
            previous = source, dm, fn(source, dm, **kwargs)
        return previous[2]

    return reuse


class ZFS:
    """Zero-field splitting of an isolated spin-free multiplet.

    Parameters
    ----------
    soc : ``SOCSI``
        Completed molecular SOC-SI calculation. Keep its reference, roots
        and state-interaction results unchanged during the analysis.
    backend : {'auto', 'cpu', 'gpu'}, optional
        Default to the SOCSI backend. Override for SSC and joint diagonalization.

    Attributes
    ----------
    hss, heff : ndarray
        Direct spin-spin matrix and total SI Hamiltonian in Hartree.
    e, v : ndarray
        Full SI energies in Hartree and eigenvectors in the original SI basis.
    indices, weights : ndarray
        Zero-based SI eigenstate indices and target weights in energy order.
        Within a numerical degeneracy the indices label energy slots and
        the weights refer to the target-adapted basis. The stored v is unchanged.
    levels : ndarray
        Selected 2S+1 levels relative to their lowest level in cm^-1.
    tensor, D, E, axes
        Rank-two Cartesian tensor (3, 3), axial and rhombic parameters in
        cm^-1, and right-handed principal axes as columns X, Y, Z.
    residual : float
        Frobenius norm in cm^-1 of the traceless projected Hamiltonian
        outside the rank-two fit. Higher spin terms can contribute for S >= 2.
    """

    def __init__(self, soc, backend=None):
        self.soc = soc
        if backend is None:
            backend = getattr(soc, 'backend', 'auto')
        self.backend = resolve_backend(backend)
        self.hss = self.heff = self.e = self.v = None
        self._reset_projection()

    def _reset_projection(self):
        self.S = self.indices = self.weights = self.levels = None
        self.tensor = self.D = self.E = self.axes = self.residual = None

    def _positions(self, block, state):
        si = self._si
        if not si.str2nS.get(block):
            raise ValueError(f"Block {block!r} is absent from the SOC-SI calculation")
        if block == '|GS>':
            if state is not None and state != 0:
                raise ValueError("The reference requires state=0")
            root = 0
        else:
            root = _positive_integer(1 if state is None else state, "state") - 1
        count = si.str2nS[block]
        if root >= count:
            raise ValueError(f"Only {count} roots are available in {block}")
        # SI 的块内顺序为 M、根编号。同一根的磁子态相隔 count 个位置。
        return si.str2dim[block] + root + count*np.arange(int(2*si.str2S[block]+1))

    def _diagonalize_ssc(self):
        """Keep uncoupled roots separate even when their spectra coincide."""
        # 无 SOC 时各根之间没有耦合。先对角化各根的 SSC，再加回无自旋能量。
        e = np.diag(self._si.Omega).real.copy()
        v = np.eye(len(e), dtype=self.hss.dtype)
        for label, count in self._si.str2nS.items():
            for root in range(count):
                pos = self._positions(label, 0 if label == '|GS>' else root+1)
                ix = np.ix_(pos, pos)
                h = self.hss[ix]
                if np.any(h):
                    delta, v[ix] = eigh(h, driver='evd')
                    e[pos] += delta
        order = np.argsort(e, kind='stable')
        return e[order], v[:, order]

    def _ssc_class(self, ssc):
        if ssc != "all" or not self.soc.accelerate:
            return SSC

        # The open-shell reference may be reused only within this ZFS evaluation.
        class Shared(SSC):
            _ground_cpu = staticmethod(_ground(impl._r_action))
            _make_rys = staticmethod(lru_cache(1)(impl._make_rys))
            _ground_gpu = staticmethod(_ground(impl._quadratic))

        return Shared

    def kernel(self, block='|GS>', state=None, *, ssc='target', include_soc=True):
        """Diagonalize the combined SI matrix and return the selected 3x3 tensor.

        Use ``|GS>`` (state 0), ``|S->`` (XSF), ``|So>`` (XTDA) or ``|S+>`` (UP).
        Excited states are numbered from 1 within each block and default to 1.
        Set ssc='target' for just the chosen multiplet, 'all' for the diagonal
        multiplet blocks of all retained roots, or None for SOC alone.
        Set include_soc=False to check the direct spin-spin limit.
        """
        self._reset_projection()
        self.hss = self.heff = self.e = self.v = None
        soc = self.soc
        si = getattr(soc, 'mysi', None)
        if getattr(si, 'vso', None) is None:
            raise RuntimeError("Run SOCSI.kernel() before calculating ZFS")
        if ssc not in ('target', 'all', None) or (ssc is None and not include_soc):
            raise ValueError("Choose ssc='target', 'all' or None and enable at least one interaction")
        self._si = si
        if state is None:
            state = 0 if block == '|GS>' else 1
        positions = self._positions(block, state)
        self._target = positions[0] if ssc == 'target' else None
        _check_reference(soc.mf)
        occ = _asnumpy(_validated_occupations(soc.mf))
        if occ.ndim != 1 or np.count_nonzero(occ == 1) != 2*si.S or soc.mol.spin != 2*si.S:
            raise ValueError("SOC-SI spin and restricted open-shell occupations disagree")

        objects = {'|GS>': soc.mf, '|S->': soc.xsf, '|So>': soc.xtda, '|S+>': soc.sf}
        for label, td in objects.items():
            if label != '|GS>' and si.str2nS[label]:
                _check_solution(td, si.str2nS[label])
                if td.nstates != si.str2nS[label] or len(td.e) != td.nstates:
                    raise ValueError("Root counts changed. Run SOCSI.kernel() again.")

        # 即使 SOC 为零，含 Sy 的 SSC 矩阵元仍可能是纯虚数。
        hss = np.zeros_like(si.heff, dtype=np.complex128)
        if ssc is not None:
            driver_class = self._ssc_class(ssc)
            for label, obj in objects.items():
                if not si.str2nS[label] or (ssc == 'target' and label != block):
                    continue
                driver = driver_class(obj, backend=self.backend)
                # 一次计算同一分支的全部根可复用参考态积分。单块模式只取目标根。
                tensors = driver.kernel(state=state if ssc == 'target' else None)
                q = _quadrupole(driver.S)
                for root, tensor in zip(driver.states, tensors):
                    pos = self._positions(label, root)
                    # 只嵌入同一电子根内部的完整子块，包括主对角元，单位换回 Hartree。
                    hss[np.ix_(pos, pos)] = np.einsum('ab,abij->ij', tensor, q)
            hss /= nist.HARTREE2WAVENUMBER

        self.hss = hss
        self.heff = (si.heff if include_soc else si.Omega) + hss
        if ssc is None:
            self.e, self.v = si.eso.copy(), si.vso.copy()
        elif not include_soc:
            self.e, self.v = self._diagonalize_ssc()
        else:
            self.e, self.v = _eigh(self.heff, self.backend)
        # 只合并数值简并的 SI 能级，不能沿用电子根分组的默认容差（Hartree）。
        self._degenerate = []
        if include_soc:
            self._degenerate = [g for g in group_degenerate_roots(self.e, tol=1e-12) if len(g) > 1]
        return self.project(block, state)

    def project(self, block='|GS>', state=None):
        """Analyze a multiplet of the same Hamiltonian without new integrals.

        Use kernel(ssc='all') first to include every root's direct SSC.
        With SOC, resolve the target projection within groups spanning at
        most 1e-12 Hartree. A gap below 0.01 between the last selected and
        first excluded weights triggers a mixing warning.
        """
        self._reset_projection()
        if self.v is None:
            raise RuntimeError("Run ZFS.kernel() before projecting a multiplet")
        pos = self._positions(block, state)
        if self._target is not None and pos[0] != self._target:
            raise ValueError("SSC was computed for another root. Run kernel for this root or use ssc='all'.")
        # 简并空间内本征矢可任意混合。令目标行子块 C = U Σ V†，用 C V = U Σ
        # 集中目标权重。只修改当前投影的副本，保留原始 SI 本征矢供其他根使用。
        projected = self.v[pos]
        for group in self._degenerate:
            u, singular, _ = np.linalg.svd(projected[:, group], full_matrices=False)
            projected[:, group] = 0
            projected[:, group[:len(singular)]] = u * singular

        weights = np.sum(abs(projected)**2, axis=0)
        order = np.argsort(-weights, kind='stable')
        indices = np.sort(order[:len(pos)])
        gap = 1.
        if len(order) > len(pos):
            gap = weights[order[len(pos)-1]] - weights[order[len(pos)]]
        levels = (self.e[indices] - self.e[indices[0]]) * nist.HARTREE2WAVENUMBER
        S = self._si.str2S[block]
        tensor, residual = _project_tensor(S, levels, projected[:, indices], gap)
        d, e, axes = _principal_axes(tensor[None])
        self.S, self.indices, self.weights = S, indices, weights[indices]
        self.levels, self.tensor, self.residual = levels, tensor, residual
        self.D, self.E, self.axes = d[0], e[0], axes[0]
        return tensor

    def project_soc(self, singlet_block='|S->', singlet_state=1,
                    triplet_block='|GS>', triplet_state=None):
        """Project singlet-triplet SOCME onto a triplet's ZFS principal axes.

        Uses the bare SOC matrix in ``self._si.hso`` and the right-handed
        principal axes (columns X, Y, Z) obtained from projecting the target
        triplet of the current ZFS Hamiltonian.
        """
        if self.v is None:
            raise RuntimeError("Run ZFS.kernel() before projecting SOCME")
        if triplet_state is None:
            triplet_state = 0 if triplet_block == '|GS>' else 1
        s_pos = self._positions(singlet_block, singlet_state)
        t_pos = self._positions(triplet_block, triplet_state)
        if self._si.str2S[singlet_block] != 0 or self._si.str2S[triplet_block] != 1:
            raise ValueError("project_soc requires a singlet (S=0) and a triplet (S=1) block")
        self.project(triplet_block, triplet_state)
        h_m = _asnumpy(self._si.hso[s_pos[0], t_pos]) * nist.HARTREE2WAVENUMBER
        # 从升序 M 基变到分子笛卡尔基，再投影到三重态 ZFS 主轴基 (X, Y, Z)。
        h_xyz = (h_m @ _TRIPLET_CARTESIAN) @ self.axes
        abs_h = np.abs(h_xyz)
        norm_sq = float(np.dot(abs_h, abs_h))
        norm = float(np.sqrt(norm_sq))
        bare_norm = float(np.linalg.norm(h_m))
        fractions = (abs_h**2 / norm_sq) if norm_sq > 0 else np.zeros(3)
        return {
            'H_xyz': h_xyz,
            'abs_H_xyz': abs_h,
            'fractions': fractions,
            'xy_fraction': float(fractions[0] + fractions[1]),
            'norm': norm,
            'bare_norm': bare_norm,
            'axes': self.axes.copy(),
            'D': float(self.D),
            'E': float(self.E),
        }
