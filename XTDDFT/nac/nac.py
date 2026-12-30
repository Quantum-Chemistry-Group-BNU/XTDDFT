"""Central finite-difference non-adiabatic coupling (NAC) driver and orbital alignment utilities."""

import copy
import warnings
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.lib import logger

from ..base import _check_solution, _is_pbc_mf
from ..grad import _reference_family
from ..sf_tda_up import SF_TDA_up
from ..xsf_tda_down import XSF_TDA_down
from ..xtda import XTDA
from ...utils.backend import _asnumpy, backend, get_array_module
from ...utils.unit import bohr


def _state_pairs(pairs):
    pairs = np.asarray(pairs)
    if pairs.shape == (2,):
        pairs = pairs[None, :]
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not pairs.size
        or pairs.dtype.kind not in "iu"
        or np.any(pairs < 0)
        or np.any(np.all(pairs == 0, axis=1))
    ):
        raise ValueError(
            "pairs must contain physical states >= 0 and cannot be (0, 0)"
        )
    return pairs


def signed_permutation(overlap, label, threshold=0.5):
    """由重叠矩阵确定唯一的换序和正负号。

    对足够小的位移，每个参考轨道（或参考激发态）应只与一个位移后的
    轨道（或激发态）有较大重叠。矩阵中该元素的位置给出对应关系，符号
    给出应乘的相位。若某行或某列不能唯一匹配，说明步长过大、求解根数
    不足，或存在不能用简单正负号处理的简并子空间旋转，此时停止计算比
    猜测配对更可靠。
    """
    overlap = np.asarray(overlap)
    if np.iscomplexobj(overlap):
        raise NotImplementedError(
            "Signed-permutation alignment requires real vectors"
        )
    selected = np.abs(overlap) > threshold
    if (
        overlap.ndim != 2
        or overlap.shape[0] != overlap.shape[1]
        or not np.isfinite(overlap).all()
        or not np.all(selected.sum(axis=0) == 1)
        or not np.all(selected.sum(axis=1) == 1)
    ):
        raise ValueError(
            f"{label} overlap cannot be mapped to a signed permutation. "
            "Try a smaller step or more TDA roots; degenerate rotations "
            f"require a different alignment.\n{overlap}"
        )
    return np.where(selected, np.sign(overlap), 0.0)


def diagonal_phase_alignment(overlap, label, threshold=0.5):
    """Align real root phases by column sign, retaining adiabatic root order."""
    overlap = np.asarray(overlap)
    if np.iscomplexobj(overlap):
        raise NotImplementedError("Diagonal phase alignment requires real overlaps")
    diagonal = np.diag(overlap)
    below = np.flatnonzero(np.abs(diagonal) < threshold)
    if below.size:
        values = ", ".join(f"{state}: {diagonal[state]:.3e}" for state in below)
        warnings.warn(
            f"{label}: diagonal overlap below {threshold} for state(s) "
            f"{values}. No root permutation is applied. The adiabatic "
            "root order may have changed, or the displacement is too large.",
            RuntimeWarning,
            stacklevel=2,
        )
    phases = np.where(diagonal < 0.0, -1.0, 1.0)
    return overlap * phases[None, :]


def mo_overlap(reference_mf, displaced_mf):
    """计算跨构型 MO 重叠 ``<phi_p(R0)|phi_q(R)>``。

    两个构型的 AO 基函数也随核坐标移动，因此不能直接比较 MO 系数。
    这里先由 PySCF 计算跨构型 AO 重叠 ``S_AO(R0,R)``，再变换为
    ``C(R0).T @ S_AO(R0,R) @ C(R)``。
    """
    ao_overlap = gto.intor_cross(
        "int1e_ovlp", reference_mf.mol, displaced_mf.mol
    )
    xp = get_array_module(reference_mf.mo_coeff)
    return _asnumpy(reference_mf.mo_coeff.T @ xp.asarray(ao_overlap) @ displaced_mf.mo_coeff)


def align_mos(reference_mf, displaced_mf, threshold=0.5):
    """在各占据块内换序、换号，使位移构型 MO 与参考构型逐一对应。

    对齐后第 ``p`` 列仍表示参考构型中的第 ``p`` 个轨道。随后建立的
    TDA 组态基也就与参考构型具有相同顺序，位移前后的振幅分量才可以
    直接相减。
    """
    reference_occ, displaced_occ = _asnumpy(reference_mf.mo_occ), _asnumpy(displaced_mf.mo_occ)
    if not np.array_equal(np.sort(reference_occ), np.sort(displaced_occ)):
        raise ValueError("Displaced SCF changed the reference orbital occupations")

    overlap = mo_overlap(reference_mf, displaced_mf)
    order = np.empty(reference_occ.size, dtype=int)
    phase = np.empty(reference_occ.size)
    for occupation in np.unique(reference_occ):
        rows = np.flatnonzero(reference_occ == occupation)
        cols = np.flatnonzero(displaced_occ == occupation)
        permutation = signed_permutation(
            overlap[np.ix_(rows, cols)], f"MO (occupation {occupation:g})", threshold
        )
        partners = np.argmax(np.abs(permutation), axis=1)
        order[rows] = cols[partners]
        phase[rows] = permutation[np.arange(rows.size), partners]

    coeff, energy = displaced_mf.mo_coeff, displaced_mf.mo_energy
    xp = get_array_module(coeff)
    if xp is np:
        tag_array = lib.tag_array
    else:
        from gpu4pyscf.lib.cupy_helper import tag_array
    aligned_coeff = xp.asarray(coeff)[:, order] * xp.asarray(phase)
    if getattr(coeff, "orbsym", None) is not None:
        aligned_coeff = tag_array(aligned_coeff, orbsym=xp.asarray(coeff.orbsym)[order])
    energy_tags = {
        name: xp.asarray(getattr(energy, name))[order]
        for name in ("mo_ea", "mo_eb", "orbsym")
        if getattr(energy, name, None) is not None
    }
    aligned_energy = xp.asarray(energy)[order]
    # PySCF 的 copy 保留当前位移构型的积分优化器 _opt，Python 的 copy.copy 会将其置为 None。
    # 轨道对齐只换序、换号，原子坐标和 AO 基组不变。J/K 仍按当前位移构型和密度重新计算。
    aligned_mf = displaced_mf.copy()
    aligned_mf.mo_coeff = aligned_coeff
    aligned_mf.mo_energy = (
        tag_array(aligned_energy, **energy_tags) if energy_tags else aligned_energy
    )
    aligned_mf.mo_occ = displaced_mf.mo_occ[order]
    return aligned_mf


def align_amplitudes(reference_amplitudes, displaced_amplitudes, threshold=0.5):
    """把位移构型的 TDA 根换序、换号到参考态顺序。

    MO 对齐后，两边振幅使用相同的组态标签，按 ``X(R0).T @ X(R)``
    配对。跨构型 MO 重叠另用于 NAC 的轨道项。返回值的第 ``J`` 列
    对应参考构型的第 ``J`` 个激发态。
    """
    permutation = signed_permutation(
        reference_amplitudes.T @ displaced_amplitudes,
        "TDA state",
        threshold,
    )
    return displaced_amplitudes @ permutation.T


def displaced_mol(mol, atom, axis, step):
    """Copy a molecule and move one Cartesian coordinate in angstrom."""
    coordinates = mol.atom_coords(unit="Angstrom").copy()
    coordinates[atom, axis] += step
    moved = mol.copy()
    moved.set_geom_(coordinates, unit="Angstrom")
    return moved


def _displaced_scf(reference_mf, mol):
    # 位移和 MECI 试探步共用 SCF 设置，但 reset 不能清空参考构型的积分缓存。
    mf = copy.deepcopy(reference_mf)
    if getattr(reference_mf, "_numint", None) is not None and mf._numint is None:
        # GPU4PySCF 深拷贝时不保留数值积分器。
        mf._numint = copy.copy(reference_mf._numint)
    mf.reset(mol)
    mf.chkfile = None
    return mf


def _build_solver_copy(reference_td, mf, nstates):
    """Construct a fresh TDA solver on ``mf`` inheriting all reference options."""
    option_names = (
        "method", "davidson", "davidson_backend", "davidson_method",
        "davidson_verbose", "davidson_matvec_batch_size",
    )
    kernel_options = {"nstates": nstates}
    if isinstance(reference_td, XTDA):
        solver = XTDA
        option_names += (
            "so2st", "dense_batch_size", "jk_batch_size", "jk_block_split", "use_delta_a",
        )
    elif isinstance(reference_td, SF_TDA_up):
        solver = SF_TDA_up
        option_names += ("collinear_samples", "mcol_grad_shift")
    else:
        solver = XSF_TDA_down
        option_names += (
            "SA", "collinear_samples", "delta_a_jk_batch_size",
            "delta_a_diag_j_batch_size", "delta_a_diag_method",
            "delta_a_diag_df_aux_batch_size", "delta_a_diag_df_backend",
            "mcol_grad_shift", "fock_grad_shift",
        )
        kernel_options.update(
            remove=reference_td.re,
            foo=reference_td.foo,
            fglobal=reference_td.fglobal,
        )
    # 只传递构造选项，积分和响应缓存必须按新构型重建。
    option_names += reference_td._geometry_options
    new_td = solver(
        mf,
        df_cache=reference_td.df_cache_config,
        **{name: getattr(reference_td, name) for name in option_names},
    )
    return new_td, kernel_options


class NAC(lib.StreamObject):
    """Finite-difference NAC driver following the gradient driver style.

    Example::

        td.kernel(nstates=4)
        nac = td.nac_method(pairs=[(0, 1), (1, 2)])
        vectors = nac.kernel()  # dict: (I, J) -> (natom, 3), bohr^-1

    Use method="overlap" for many-electron differences, also available for ROHF.
    Supports molecular ROKS references with XTDA, SF-TDA-up and
    XSF-TDA-down. State 0 denotes the reference. States 1, 2, ... are roots
    of the supplied TDA solution. Reference-to-spin-flip couplings vanish.
    All available reference roots are tracked, including unused buffer roots.
    ``kernel`` always calculates all atoms and does not write files.
    """

    def __init__(self, td, pairs=(0, 1), step=1e-4, align_threshold=0.5, *, method="amplitude"):
        if method not in ("amplitude", "overlap"):
            raise ValueError("method must be 'amplitude' or 'overlap'")
        self.method = method
        supported = (
            isinstance(td, (XTDA, SF_TDA_up, XSF_TDA_down))
            and (not isinstance(td, XTDA) or td.method == 0)
            and not _is_pbc_mf(td.mf)
            and (
                (method == "overlap" and isinstance(td.mf, scf.rohf.ROHF))
                or _reference_family(td.mf) == "roks"
            )
        )
        if not supported:
            raise NotImplementedError(
                "Finite-difference NAC requires molecular ROKS (or ROHF for overlap) "
                "with XTDA, SF-TDA-up or XSF-TDA-down"
            )
        self.base = td
        self.mol = td.mf.mol
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.pairs = _state_pairs(pairs)
        self.step = step
        self.align_threshold = align_threshold
        self.de = None

    def _solve_displaced(self, mol, reference_amplitudes):
        reference_td = self.base
        reference_mf = reference_td.mf
        displaced_mf = _displaced_scf(reference_mf, mol)
        displaced_mf.kernel()
        if not displaced_mf.converged:
            raise RuntimeError("Displaced SCF did not converge")

        # Only amplitude differences require a common MO ordering and phase.
        if self.method == "amplitude":
            displaced_mf = align_mos(reference_mf, displaced_mf, self.align_threshold)

        displaced_td, kernel_options = _build_solver_copy(
            reference_td, displaced_mf, reference_amplitudes.shape[1]
        )
        # 跟踪参考计算已有的全部根，包括用户为稳定 Davidson 求解而额外
        # 请求的 buffer roots；根数过少时，目标态可能在位移后跑出子空间。
        displaced_td.kernel(**kernel_options)
        _check_solution(displaced_td, reference_amplitudes.shape[1])
        if self.method == "overlap":
            overlap = reference_td.overlap(displaced_td)
            return displaced_mf, diagonal_phase_alignment(overlap, "TDA state", self.align_threshold)

        # 根换序后的两侧振幅必须对应同一个参考态 J 才能相减。
        displaced_amplitudes = align_amplitudes(
            reference_amplitudes,
            _asnumpy(displaced_td.v),
            self.align_threshold,
        )
        return displaced_mf, displaced_amplitudes

    def kernel(self):
        """Return ``{(state_i, state_j): NAC}`` for all atoms."""
        self.de = None
        requested_pairs = _state_pairs(self.pairs)
        if not np.isfinite(self.step) or self.step <= 0:
            raise ValueError("step must be positive and finite (angstrom)")
        if (
            not np.isfinite(self.align_threshold)
            or not 0 < self.align_threshold < 1
        ):
            raise ValueError("align_threshold must lie between zero and one")
        reference_td = self.base
        reference_mf = reference_td.mf
        _check_solution(reference_td, int(requested_pairs.max()))

        # 物理态 I>0 对应 reference_amplitudes[:, I-1]；态 0 是基态。
        reference_amplitudes = _asnumpy(reference_td.v)
        if np.iscomplexobj(reference_amplitudes) or np.iscomplexobj(
            reference_mf.mo_coeff
        ):
            raise NotImplementedError(
                "NAC currently requires real orbitals and amplitudes"
            )
        # 实态的对角 NAC 为零；自旋投影不同使参考态与翻转自旋态之间的 NAC 为零。
        spin_flip = not isinstance(reference_td, XTDA)
        results = {tuple(pair): np.zeros((self.mol.natm, 3)) for pair in requested_pairs}
        pairs = np.unique(np.sort(requested_pairs, axis=1), axis=0)
        pairs = pairs[(pairs[:, 0] != pairs[:, 1]) & ((pairs[:, 0] != 0) | (not spin_flip))]
        if not len(pairs):
            self.de = results
            return self.de
        if isinstance(reference_td, XSF_TDA_down):
            nc, no, nv = reference_td.nc, reference_td.no, reference_td.nv
            if reference_amplitudes.shape[0] != (nc + no) * (no + nv) - int(reference_td.re):
                raise NotImplementedError("XSF-TDA NAC requires an untruncated excitation space")
            if reference_td.SA > 0 and not reference_td.re:
                raise NotImplementedError("Finite-spin XSF-TDA NAC requires td.kernel(remove=True)")

        if self.method == "amplitude":
            # 固定参考构型的 γ^{IJ}。SF-up 的空间轨道连接对两个自旋通道相同。
            gamma = np.asarray([
                reference_td.transition_density_matrix(state_f=i, state_i=j) for i, j in pairs
            ])
            if isinstance(reference_td, SF_TDA_up):
                nmo = reference_mf.mo_coeff.shape[1]
                gamma = gamma[:, :nmo, :nmo] + gamma[:, nmo:, nmo:]
            excited_pairs = np.all(pairs > 0, axis=1)

        # nac[k, A, alpha] 对应第 k 个态对在原子 A、方向 alpha 的 NAC。
        nac = np.zeros((len(pairs), self.mol.natm, 3))
        # self.step 的单位为 angstrom；utils.unit.bohr 是 1 bohr 的 angstrom
        # 数值，所以 dR 是以 bohr 表示的半步长 h。
        dR = self.step / bohr

        # 对每个核坐标 R_{A alpha} 独立求解 R0+h 和 R0-h。
        for atom in range(self.mol.natm):
            for axis in range(3):
                logger.info(self, "NAC atom %d, %s", atom + 1, "XYZ"[axis])
                plus_mol = displaced_mol(self.mol, atom, axis, self.step)
                minus_mol = displaced_mol(self.mol, atom, axis, -self.step)
                plus_mf, plus = self._solve_displaced(
                    plus_mol, reference_amplitudes
                )
                minus_mf, minus = self._solve_displaced(
                    minus_mol, reference_amplitudes
                )
                if self.method == "overlap":
                    # Antisymmetrize the central difference of real state overlaps.
                    difference = plus - minus
                    i, j = pairs.T
                    nac[:, atom, axis] = (difference[i, j] - difference[j, i]) / (4 * dR)
                    continue

                # PDF 式 (7)：
                # <phi_p|d phi_q/dR> ~=
                #   [<phi_p(R0)|phi_q(R0+h)> -
                #    <phi_p(R0)|phi_q(R0-h)>] / (2h)。
                orbital_derivative = (
                    mo_overlap(reference_mf, plus_mf)
                    - mo_overlap(reference_mf, minus_mf)
                ) / (2.0 * dR)
                # 对实、归一化且相位连续的轨道，归一化条件的导数给出
                # <phi_p|d phi_p/dR> = 0；显式置零可去除数值噪声。
                np.fill_diagonal(orbital_derivative, 0.0)

                # PDF 式 (8)：dX_J/dR ~= [X_J(R0+h)-X_J(R0-h)]/(2h)。
                amplitude_derivative = (plus - minus) / (2.0 * dR)

                # PDF 式 (6) 第一项：sum_pq gamma_pq^{IJ}
                #                              <phi_p|d phi_q/dR>。
                orbital_term = np.einsum(
                    "kpq,pq->k", gamma, orbital_derivative
                )
                # PDF 式 (6) 第二项只存在于两个激发态之间。
                # 固定左态振幅 X_I，只对右态振幅 X_J 求核导数。参考态没有 TDA 振幅。
                amplitude_term = np.zeros(len(pairs))
                amplitude_term[excited_pairs] = np.einsum(
                    "dk,dk->k",
                    reference_amplitudes[:, pairs[excited_pairs, 0] - 1],
                    amplitude_derivative[:, pairs[excited_pairs, 1] - 1],
                )
                nac[:, atom, axis] = orbital_term + amplitude_term

        # 只计算 I<J，按实正交态的 d_JI = -d_IJ 恢复反向态对。
        for (i, j), coupling in zip(pairs, nac):
            if (i, j) in results:
                results[i, j] = coupling
            if (j, i) in results:
                results[j, i] = -coupling
        self.de = results
        return self.de


def finite_difference_nac(mol, pairs, xc, step=1e-4, save=True, *, davidson_verbose=True):
    """Compatibility entry point using physical states (0=ground, 1=S1, ...)."""
    pairs = _state_pairs(pairs)
    mf = backend.cast(dft.ROKS(mol))
    mf.xc = xc
    mf.max_cycle = 400
    mf.conv_tol = 1e-11
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("ROKS did not converge")

    td = XTDA(mf, davidson=True, davidson_backend="cpu", davidson_verbose=davidson_verbose)
    td.kernel(nstates=int(pairs.max()))
    energies = _asnumpy(td.e[:int(pairs.max())]).copy()
    nac_driver = NAC(td, pairs, step)
    result = nac_driver.kernel()
    if save:
        _write_results(mol, pairs, energies, result, xc, step)
    return result


def _write_results(mol, pairs, energies, result, xc, step):
    nac = np.asarray([result[tuple(pair)] for pair in pairs])
    symbols = np.asarray([mol.atom_symbol(atom) for atom in range(mol.natm)])
    with Path("xtda_nac.txt").open("w", encoding="utf-8") as output:
        print(
            "XTDA central-finite-difference NAC / bohr^-1; state 0 is ground",
            file=output,
        )
        print(f"Step = {step:.8e} angstrom", file=output)
        print(
            "Excitation energies / hartree (physical states 1, 2, ...):",
            energies,
            file=output,
        )
        for pair_index, (state_i, state_j) in enumerate(pairs):
            print(f"\nState pair {state_i} {state_j}", file=output)
            for atom, symbol in enumerate(symbols):
                x, y, z = nac[pair_index, atom]
                values = " ".join(f"{value:18.10e}" for value in (x, y, z))
                print(f"{atom + 1:4d} {symbol:3s} {values}", file=output)
    np.savez_compressed(
        "xtda_nac.npz",
        state_pairs=pairs,
        nac_per_bohr=nac,
        energies_hartree=energies,
        symbols=symbols,
        coordinates_angstrom=mol.atom_coords(unit="Angstrom"),
        dx_angstrom=step,
        xc=xc,
    )
