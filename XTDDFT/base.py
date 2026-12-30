"""Shared base classes and numerical helpers for XTDDFT response solvers."""

from contextlib import contextmanager
from dataclasses import replace
from inspect import signature
from numbers import Integral
from types import SimpleNamespace
import numpy as np
from scipy.linalg import qr
from pyscf import ao2mo, lib, scf
from pyscf.dft import numint, xc_deriv
from pyscf.pbc import scf as pbc_scf
from pyscf.pbc.dft import numint as pbc_numint

from ..utils.backend import (
    backend,
    contract,
    get_array_module,
    require_cupy,
    xp,
    _asarray,
    _asnumpy,
    set_backend,
)
from ..utils.unit import ha2eV
from ..utils.df_cderi_cache import (
    normalize_df_cderi_cache_config,
    prepare_pbc_gamma_df_cderi_cache,
)

try:
    from loguru import logger
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

def _is_k_method(mf):
    return mf.__class__.__name__.upper().startswith("K")

def _reject_k_method(mf):
    if _is_k_method(mf):
        raise NotImplementedError(
            f"{mf.__class__.__name__} is not supported. "
            "Use molecular methods or Gamma-point PBC methods such as RKS, UKS, or ROKS."
        )

def _validated_occupations(mf):
    """Check raw occupations before sorting or projecting them into spin blocks."""
    _reject_k_method(mf)
    occ = _asarray(mf.mo_occ)
    module = get_array_module(occ)
    if occ.ndim == 1:
        if not module.all((occ == 0) | (occ == 1) | (occ == 2)):
            raise ValueError("Restricted response requires 0/1/2 occupations.")
        counts = (int((occ > 0).sum()), int((occ == 2).sum()))
    elif occ.ndim == 2 and occ.shape[0] == 2:
        if not module.all((occ == 0) | (occ == 1)):
            raise ValueError("Unrestricted response requires 0/1 occupations.")
        counts = tuple(int(row.sum()) for row in occ)
    else:
        raise ValueError("Expected one restricted or two spin-resolved occupation arrays.")

    # Inspect spin blocks separately to avoid stacking large MO matrices for validation.
    coeffs = (mf.mo_coeff,) if occ.ndim == 1 else mf.mo_coeff
    if (occ.ndim == 2 and len(coeffs) != 2) or any(
        getattr(c, "ndim", None) != 2 or c.shape[1] != occ.shape[-1] for c in coeffs
    ):
        raise ValueError("MO occupations do not match the coefficient columns.")
    expected = getattr(mf, "nelec", None)
    if expected is None:
        expected = _system(mf).nelec
    if counts != tuple(expected):
        raise ValueError(f"MO occupations imply spin electron counts {counts}, expected {expected}.")
    return occ


def _ordered_reference(mf, occ):
    """Group orbitals by descending occupation, preserving order within each group."""
    module = get_array_module(occ)
    if not module.any(occ[..., :-1] < occ[..., 1:]):
        return mf

    # CuPy sorts stably by default. Subtraction from 2 also handles unsigned occupations.
    kind = "stable" if module is np else None
    order = module.argsort(2 - occ, axis=-1, kind=kind)

    def reorder(values, idx=order):
        # Symmetry-adapted UKS can tag each spin block separately.
        if idx.ndim == 2 and isinstance(values, (tuple, list)):
            parts = tuple(reorder(row, perm) for row, perm in zip(values, idx))
            return parts if any(hasattr(row, "orbsym") for row in parts) else module.stack(parts)
        array = module.asarray(values)
        indices = idx[..., None, :] if array.ndim > idx.ndim else idx
        result = module.take_along_axis(array, indices, axis=-1)
        tags = {}
        for name in ("orbsym", "mo_ea", "mo_eb"):
            tag = getattr(values, name, None)
            if tag is not None:
                tag = module.broadcast_to(module.asarray(tag), idx.shape)
                tags[name] = module.take_along_axis(tag, idx, axis=-1)
        if not tags:
            return result
        if module is np:
            return lib.tag_array(result, **tags)
        from gpu4pyscf.lib.cupy_helper import tag_array
        return tag_array(result, **tags)

    ordered = mf.copy()
    ordered.mo_coeff = reorder(mf.mo_coeff)
    ordered.mo_energy = reorder(mf.mo_energy)
    ordered.mo_occ = reorder(mf.mo_occ)
    return ordered


def mf_info(mf):
    """Normalize UKS/ROKS orbital data into a two-spin representation."""
    return _spin_orbitals(mf, _validated_occupations(mf))


def _spin_orbitals(mf, mo_occ0):
    mo_coeff0 = _asarray(mf.mo_coeff)
    mo_energy0 = _asarray(mf.mo_energy)
    if mo_coeff0.ndim == 3:
        return mo_energy0, mo_occ0, mo_coeff0

    mo_energy = xp.stack([mo_energy0, mo_energy0])
    mo_coeff = xp.stack([mo_coeff0, mo_coeff0])
    mo_occ = xp.stack((mo_occ0 > 0, mo_occ0 == 2)).astype(float)
    return mo_energy, mo_occ, mo_coeff

def _build_spin_orbital_spaces(mo_coeff, mo_occ):
    occidx_a = xp.where(mo_occ[0] == 1)[0]
    viridx_a = xp.where(mo_occ[0] == 0)[0]
    occidx_b = xp.where(mo_occ[1] == 1)[0]
    viridx_b = xp.where(mo_occ[1] == 0)[0]

    orbo_a = mo_coeff[0][:, occidx_a]
    orbv_a = mo_coeff[0][:, viridx_a]
    orbo_b = mo_coeff[1][:, occidx_b]
    orbv_b = mo_coeff[1][:, viridx_b]

    nc = int(len(occidx_b))
    nv = int(len(viridx_a))
    no = int(len(occidx_a) - len(occidx_b))
    nmo_a = nc + nv + no
    return SimpleNamespace(
        occidx_a=occidx_a, viridx_a=viridx_a,
        occidx_b=occidx_b, viridx_b=viridx_b,
        orbo_a=orbo_a, orbv_a=orbv_a,
        orbo_b=orbo_b, orbv_b=orbv_b,
        nc=nc, nv=nv, no=no, nmo_a=nmo_a,
        nocc_a=int(len(occidx_a)), nvir_a=int(len(viridx_a)),
        nocc_b=int(len(occidx_b)), nvir_b=int(len(viridx_b)),
        nao=int(mo_coeff[0].shape[0]),
    )

def _build_sf_context(mf, mo_energy=None, mo_occ=None, mo_coeff=None):
    if mo_energy is None or mo_occ is None or mo_coeff is None:
        mo_energy, mo_occ, mo_coeff = mf_info(mf)
    spaces = _build_spin_orbital_spaces(mo_coeff, mo_occ)
    cell = getattr(mf, "cell", None)
    mol = None if cell is not None else getattr(mf, "mol", None)
    ctx = {"mf": mf, "cell": cell, "mol": mol, "mo_energy": mo_energy,
           "mo_occ": mo_occ, "mo_coeff": mo_coeff}
    ctx.update(vars(spaces))
    return SimpleNamespace(**ctx)

def _as_cpu_sf_context(ctx, mf=None):
    """Copy an existing spin-flip context to NumPy without recomputing mf_info."""
    out = {}
    for key, value in vars(ctx).items():
        if key == "mf":
            out[key] = mf if mf is not None else value
        elif key == "cell" and mf is not None:
            out[key] = getattr(mf, "cell", None)
        elif key == "mol" and mf is not None:
            out[key] = None if getattr(mf, "cell", None) is not None else getattr(mf, "mol", None)
        elif hasattr(value, "get"):
            out[key] = value.get()
        elif hasattr(value, "shape"):
            out[key] = np.asarray(value)
        else:
            out[key] = value
    return SimpleNamespace(**out)

def _as_cpu_mf(mf):
    return mf.to_cpu() if hasattr(mf, "to_cpu") else mf


def _as_cpu_ctx(mf, ctx=None):
    mode = backend.mode
    set_backend("cpu")
    try:
        ctx = _build_sf_context(mf) if ctx is None else _as_cpu_sf_context(ctx, mf)
    finally:
        set_backend(mode)
    return ctx


def _system(mf):
    return mf.cell if _is_pbc_mf(mf) else mf.mol


def _charge_center(mol):
    charges = mol.atom_charges()
    coords = mol.atom_coords()
    return np.einsum("z,zr->r", charges, coords) / charges.sum()


def _molecular_dipole_integrals(mf):
    """AO dipole integrals in the length gauge, centered at the nuclear charge center."""
    if _is_pbc_mf(mf):
        raise NotImplementedError(
            "Length-gauge transition dipole moments are only implemented for molecular systems."
        )
    mol = mf.mol
    with mol.with_common_orig(_charge_center(mol)):
        return np.asarray(mol.intor_symmetric("int1e_r", comp=3))


def _molecular_ground_dipole(mf):
    """Use the same bare position operator and origin as the transition dipoles."""
    dip_ao = _molecular_dipole_integrals(mf)
    dm = _asnumpy(mf.make_rdm1())
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    # The nuclear dipole vanishes at this origin. Keep the +r convention of the TDM.
    return np.einsum("xpq,qp->x", dip_ao, dm).real


def _safe_filename_part(value):
    text = str(value).strip().replace(" ", "_")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)


def _default_results_filename(obj):
    cls_name = _safe_filename_part(obj.__class__.__name__).lower()
    if hasattr(obj, "_result_method_label"):
        method = obj._result_method_label()
    else:
        method = f"method{getattr(obj, 'method', 'unknown')}"
    parts = [cls_name, _safe_filename_part(method).lower()]
    if getattr(obj, "davidson", False):
        parts.append(getattr(obj, "davidson_method", "davidson"))
    else:
        parts.append("dense")
    if hasattr(obj, "SA"):
        parts.append(f"sa{getattr(obj, 'SA')}")
    nstates = getattr(obj, "nstates", None)
    if nstates is not None:
        parts.append(f"nstates{nstates}")
    parts.append("results")
    return "_".join(parts) + ".npz"


def save_excitation_results(obj, filename=None, **metadata):
    """Save excitation energies and eigenvectors from a completed calculation."""
    if obj.e is None or obj.v is None:
        raise ValueError("No excitation results are available. Run kernel() before saving.")
    energies = _asnumpy(obj.e)
    vectors = _asnumpy(obj.v)
    if (energies.ndim != 1 or not energies.size or vectors.ndim != 2
            or vectors.shape[1] != energies.size or getattr(obj, "nstates", energies.size) != energies.size):
        raise ValueError("Inconsistent root counts for nstates, energies and vectors")
    data = {
        "e_ha": energies,
        "e_ev": energies * ha2eV,
        "vectors": vectors,
        "class_name": np.asarray(obj.__class__.__name__),
        "method": np.asarray(getattr(obj, "method", "")),
        "method_label": np.asarray(
            obj._result_method_label() if hasattr(obj, "_result_method_label") else ""
        ),
        "nstates": np.asarray(energies.size),
    }
    if getattr(obj, "converged", None) is not None:
        data["converged"] = _asnumpy(obj.converged)
        if data["converged"].shape != energies.shape:
            raise ValueError("Expected one convergence flag per root")
    if hasattr(obj, "SA"):
        data["SA"] = np.asarray(obj.SA)
    if hasattr(obj, "fglobal"):
        data["fglobal"] = np.asarray(obj.fglobal)
        data["remove"] = np.asarray(obj.re)
    if getattr(obj, "_raw_v", None) is not None:
        raw = _asnumpy(obj._raw_v)
        if raw.ndim != 2 or raw.shape[1] != energies.size:
            raise ValueError("Expected one raw vector per root")
        data["raw_vectors"] = raw
    for key, value in metadata.items():
        if key in data or key in ("converged", "raw_vectors", "SA", "fglobal", "remove",
                                   "file", "allow_pickle"):
            raise ValueError(f"Reserved result field: {key}")
        data[key] = np.asarray(value)
    filename = _default_results_filename(obj) if filename is None else str(filename)
    if not filename.endswith(".npz"):
        filename += ".npz"
    np.savez_compressed(filename, **data)
    return filename


def _is_ks_mf(mf):
    return hasattr(mf, "_numint") and hasattr(mf, "xc")

def _make_spin_dm(mo_coeff, mo_occ):
    return xp.asarray([
        (mo_coeff[s] * mo_occ[s]) @ mo_coeff[s].conj().T
        for s in range(2)
    ])

def _get_gamma_kpt(mf):
    """Return the Gamma k-point and reject general k-point calculations."""
    _reject_k_method(mf)
    if hasattr(mf, "kpts"):
        kpts = np.asarray(mf.kpts).reshape(-1, 3)
        if len(kpts) != 1 or np.linalg.norm(kpts[0]) > 1e-9:
            raise NotImplementedError("XTDDFT currently supports molecular and Gamma-point PBC calculations only.")
        return kpts[0]
    kpt = np.asarray(getattr(mf, "kpt", np.zeros(3))).reshape(3)
    if np.linalg.norm(kpt) > 1e-9:
        raise NotImplementedError("XTDDFT currently supports molecular and Gamma-point PBC calculations only.")
    return kpt

def _ensure_gamma_df(mf, prepare_cache=True):
    """Select gpu4pyscf's real Gamma-point GDF path before CDERI is built."""
    _get_gamma_kpt(mf)
    with_df = getattr(mf, "with_df", None)
    if with_df is None or not hasattr(with_df, "is_gamma_point"):
        return
    if getattr(with_df, "_cderi", None) is None:
        with_df.is_gamma_point = True
    elif not with_df.is_gamma_point:
        logger.warning(
            "mf.with_df was already built with is_gamma_point=False; "
            "resetting it with is_gamma_point=True for batched Gamma-point exchange."
        )
        with_df.reset(mf.cell)
        with_df.is_gamma_point = True
    if prepare_cache:
        _prepare_pbc_gamma_df_cache(mf)

def _is_gpu4pyscf_df(with_df):
    return with_df is not None and with_df.__class__.__module__.startswith("gpu4pyscf")

def _gpu_ri_jk(mf):
    return (_is_gpu4pyscf_df(getattr(mf, "with_df", None))
            and not getattr(mf, "only_dfj", False) and not _is_pbc_mf(mf))


def _get_df_cache_config(mf):
    return getattr(mf, "_xtddft_df_cderi_cache_config", None)

def _set_df_cache_config_on_mf(mf, df_cache):
    if df_cache is None and hasattr(mf, "_xtddft_df_cderi_cache_config"):
        return getattr(mf, "_xtddft_df_cderi_cache_config")
    config = normalize_df_cderi_cache_config(df_cache)
    if config.mode == "build":
        # Each explicit build starts a new request, shared by its subsequent matvecs.
        config = replace(config)
    elif config.mode == "off" and df_cache is not None:
        with_df = getattr(mf, "with_df", None)
        if with_df is not None:
            prepare_pbc_gamma_df_cderi_cache(with_df, config)
    setattr(mf, "_xtddft_df_cderi_cache_config", config)
    return config

def _prepare_pbc_gamma_df_cache(mf, omega=None):
    config = _get_df_cache_config(mf)
    if config is None or getattr(config, "mode", "off") == "off":
        return None
    if not _is_pbc_mf(mf):
        return None
    with_df = getattr(mf, "with_df", None)
    if not _is_gpu4pyscf_df(with_df):
        return None
    if not getattr(with_df, "is_gamma_point", False):
        return None
    actual_omega = getattr(with_df, "_omega", 0.0) if omega is None else omega
    return prepare_pbc_gamma_df_cderi_cache(with_df, config, omega=actual_omega, reuse_build=True)

@contextmanager
def _cached_range_coulomb(with_df, omega, df_cache_config=None):
    with with_df.range_coulomb(omega) as rsh_df:
        if df_cache_config is not None and getattr(df_cache_config, "mode", "off") != "off":
            mf_like = SimpleNamespace(cell=getattr(with_df, "cell", None), with_df=rsh_df)
            setattr(mf_like, "_xtddft_df_cderi_cache_config", df_cache_config)
            rsh_df.is_gamma_point = True
            if _is_gpu4pyscf_df(rsh_df):
                rsh_df._omega = omega
            _prepare_pbc_gamma_df_cache(mf_like, omega=omega)
        yield rsh_df

def _df_ao2mo_pbc(mf, mo_coeffs, omega=None, compact=False):
    kpt = _get_gamma_kpt(mf)
    if omega is not None and abs(omega) >= 1e-14:
        _ensure_gamma_df(mf, prepare_cache=False)
        with _cached_range_coulomb(mf.with_df, omega, _get_df_cache_config(mf)) as rsh_df:
            try:
                return rsh_df.ao2mo(mo_coeffs, kpt, compact=compact)
            except TypeError:
                return rsh_df.ao2mo(mo_coeffs, [kpt] * 4, compact=compact)
    _ensure_gamma_df(mf)
    try:
        return mf.with_df.ao2mo(mo_coeffs, kpt, compact=compact)
    except TypeError:
        return mf.with_df.ao2mo(mo_coeffs, [kpt] * 4, compact=compact)

def _get_veff_gamma(mf, dm):
    _ensure_gamma_df(mf)
    try:
        return mf.get_veff(mf.cell, dm, kpt=_get_gamma_kpt(mf))
    except TypeError:
        try:
            return mf.get_veff(mf.cell, dm, kpts=np.asarray([_get_gamma_kpt(mf)]))
        except TypeError:
            return mf.get_veff(mf.cell, dm)

def _get_veff_mol(mf, dm):
    mol = getattr(mf, "mol", None)
    try:
        return mf.get_veff(mol, dm)
    except TypeError:
        return mf.get_veff(dm=dm)

def _drop_gamma_axis(mat):
    mat = _asarray(mat)
    if mat.ndim == 3 and mat.shape[0] == 1:
        return mat[0]
    if mat.ndim == 4 and mat.shape[1] == 1:
        return mat[:, 0]
    return mat

def _as_spin_potential(vhf):
    vhf = _drop_gamma_axis(vhf)
    if vhf.ndim == 2:
        vhf = xp.stack([vhf, vhf])
    return vhf

def _get_hcore_gamma(mf):
    _ensure_gamma_df(mf)
    try:
        return mf.get_hcore(mf.cell, kpt=_get_gamma_kpt(mf))
    except TypeError:
        try:
            return mf.get_hcore(mf.cell, kpts=np.asarray([_get_gamma_kpt(mf)]))
        except TypeError:
            return mf.get_hcore()

def _get_hcore_mol(mf):
    mol = getattr(mf, "mol", None)
    try:
        return mf.get_hcore(mol)
    except TypeError:
        return mf.get_hcore()

def _is_pbc_mf(mf):
    return getattr(mf, "cell", None) is not None

def _is_gpu_mf(mf):
    return backend.is_gpu or mf.__class__.__module__.startswith("gpu4pyscf")

def _make_rohf_reference_mf(mf):
    if _is_pbc_mf(mf):
        hf = pbc_scf.ROHF(mf.cell)
        hf.kpt = _get_gamma_kpt(mf)
    else:
        hf = scf.ROHF(mf.mol)
        if getattr(mf, "with_x2c", None) is not None and hasattr(hf, "x2c"):
            hf = hf.x2c()
        if getattr(mf, "with_df", None) is not None:
            hf = hf.density_fit(with_df=mf.with_df,
                                only_dfj=getattr(mf, "only_dfj", False))

    for name in ("with_df", "exxdiv", "max_memory", "verbose", "stdout"):
        if hasattr(mf, name):
            try:
                setattr(hf, name, getattr(mf, name))
            except AttributeError:
                pass
    return hf

def _ao2mo_full_gamma(mf, mo_coeff):
    mo_coeff = _asnumpy(mo_coeff)
    nmo = mo_coeff.shape[1]
    if _is_pbc_mf(mf):
        eri = _df_ao2mo_pbc(mf, [mo_coeff] * 4, compact=False)
    elif getattr(mf, "with_df", None) is not None and not getattr(mf, "only_dfj", False):
        eri = mf.with_df.ao2mo([mo_coeff] * 4, compact=False)
    else:
        eri = ao2mo.general(mf.mol, [mo_coeff] * 4, compact=False)
    return _asnumpy(eri).reshape(nmo, nmo, nmo, nmo)

def _iter_ao_blocks(mf, ni, ao_deriv, max_memory=None, mol=None, nao=None, kpt=None, force_cpu=False):
    if not force_cpu and _is_gpu_mf(mf):
        if _is_pbc_mf(mf):
            _ensure_gamma_df(mf)
            kpt = _get_gamma_kpt(mf) if kpt is None else kpt
            for ao_ks, weight, coords in ni.block_loop(mf.cell, mf.grids, ao_deriv, kpt):
                yield SimpleNamespace(
                    ao=ao_ks[0], ao_ks=ao_ks, mask=None,
                    weight=weight, coords=coords, idx=None,
                )
        else:
            mol = mf.mol if mol is None else mol
            nao = mol.nao_nr() if nao is None else nao
            for ao, idx, weight, coords in ni.block_loop(mol, mf.grids, nao, ao_deriv):
                yield SimpleNamespace(
                    ao=ao, ao_ks=None, mask=None,
                    weight=weight, coords=coords, idx=idx,
                )
        return

    if _is_pbc_mf(mf):
        kpt = _get_gamma_kpt(mf) if kpt is None else kpt
        for ao, ao_k2, mask, weight, coords in ni.block_loop(
            mf.cell, mf.grids, mf.cell.nao_nr(), ao_deriv,
            kpt, None, max_memory,
        ):
            yield SimpleNamespace(
                ao=ao, ao_ks=(ao, ao_k2), mask=mask,
                weight=weight, coords=coords, idx=None,
            )
    else:
        for ao, mask, weight, coords in ni.block_loop(
            mf.mol, mf.grids, mf.mol.nao_nr(), ao_deriv, max_memory
        ):
            yield SimpleNamespace(
                ao=ao, ao_ks=None, mask=mask,
                weight=weight, coords=coords, idx=None,
            )

def _iter_block_data(mf, ni, ao_deriv, max_memory, force_cpu=False):
    for block in _iter_ao_blocks(mf, ni, ao_deriv, max_memory, force_cpu=force_cpu):
        yield block.ao, block.mask, block.weight, block.coords

def _get_k(mf, dm, hermi=0, omega=None):
    kwargs = {"hermi": hermi}
    if omega is not None and abs(omega) > 1e-14:
        kwargs["omega"] = omega
    if _is_pbc_mf(mf):
        dm = _asarray(dm)
        with_df = getattr(mf, "with_df", None)
        gamma_df = bool(getattr(with_df, "is_gamma_point", False))
        if omega is not None and abs(omega) > 1e-14 and gamma_df:
            _ensure_gamma_df(mf, prepare_cache=False)
            if hasattr(with_df, "_xtddft_streaming_cache_paths"):
                # 让安装了流式接口的原对象按带符号的 omega 选文件。提前进入 range_coulomb
                # 会让已有副本绕过接口，或让新副本因收不到 omega 而把短程 K 算成全程 K。
                out = with_df.get_jk(dm, hermi=hermi, kpts=None, with_j=False, with_k=True,
                                     omega=omega, exxdiv=getattr(mf, "exxdiv", None))
                return out[1] if isinstance(out, tuple) else out
            with _cached_range_coulomb(with_df, omega, _get_df_cache_config(mf)) as rsh_df:
                out = rsh_df.get_jk(
                    dm, hermi=hermi, kpts=None, with_j=False, with_k=True,
                    exxdiv=getattr(mf, "exxdiv", None),
                )
                return out[1] if isinstance(out, tuple) else out
        _ensure_gamma_df(mf)
        try:
            return mf.get_k(mf.cell, dm, kpt=_get_gamma_kpt(mf), **kwargs)
        except (TypeError, AssertionError) as err:
            try:
                return mf.get_k(mf.cell, dm, **kwargs)
            except (TypeError, AssertionError):
                if dm.ndim == 3:
                    return xp.stack([
                        _get_k(mf, dm_i, hermi=hermi, omega=omega)
                        for dm_i in dm
                    ])
                raise err
    return mf.get_k(mf.mol, dm, **kwargs)

def _get_j(mf, dm, hermi=0):
    dm = _asarray(dm)
    if _is_pbc_mf(mf):
        _ensure_gamma_df(mf)
        if dm.ndim == 4:
            return xp.stack([
                _get_j(mf, dm[:, i], hermi=hermi)
                for i in range(dm.shape[1])
            ], axis=1)
        with_df = getattr(mf, "with_df", None)
        gamma_df = bool(getattr(with_df, "is_gamma_point", False))
        if gamma_df:
            out = with_df.get_jk(
                dm, hermi=hermi, kpts=None, with_j=True, with_k=False,
                exxdiv=getattr(mf, "exxdiv", None),
            )
            return out[0] if isinstance(out, tuple) else out
        try:
            return mf.get_j(mf.cell, dm, hermi=hermi, kpt=_get_gamma_kpt(mf))
        except (TypeError, AssertionError) as err:
            try:
                return mf.get_j(mf.cell, dm, hermi=hermi)
            except (TypeError, AssertionError):
                if dm.ndim == 3:
                    return xp.stack([
                        _get_j(mf, dm_i, hermi=hermi)
                        for dm_i in dm
                    ])
                raise err
    return mf.get_j(mf.mol, dm, hermi=hermi)

def _get_jk(mf, dm, hermi=0, batch=False):
    dm = _asarray(dm)
    if _is_pbc_mf(mf):
        _ensure_gamma_df(mf)
        if dm.ndim == 4:
            vjs, vks = [], []
            for i in range(dm.shape[1]):
                vj, vk = _get_jk(mf, dm[:, i], hermi=hermi, batch=False)
                vjs.append(vj)
                vks.append(vk)
            return xp.stack(vjs, axis=1), xp.stack(vks, axis=1)
        with_df = getattr(mf, "with_df", None)
        gamma_df = bool(getattr(with_df, "is_gamma_point", False))
        if batch and dm.ndim == 3 and not gamma_df:
            vjs, vks = [], []
            for dm_i in dm:
                vj, vk = _get_jk(mf, dm_i, hermi=hermi, batch=False)
                vjs.append(vj)
                vks.append(vk)
            return xp.stack(vjs), xp.stack(vks)
        if dm.ndim == 3 and dm.shape[0] != 2 and not batch:
            return _get_jk(mf, dm, hermi=hermi, batch=True)
        if gamma_df:
            return with_df.get_jk(
                dm, hermi=hermi, kpts=None, with_j=True, with_k=True,
                exxdiv=getattr(mf, "exxdiv", None),
            )
        try:
            return mf.get_jk(mf.cell, dm, hermi=hermi, kpt=_get_gamma_kpt(mf))
        except TypeError:
            return mf.get_jk(mf.cell, dm, hermi=hermi)
    return mf.get_jk(mf.mol, dm, hermi=hermi)

def _is_unrestricted_mf(mf):
    cls_name = mf.__class__.__name__.upper()
    if "UKS" in cls_name or "UHF" in cls_name or "ROKS" in cls_name or "ROHF" in cls_name: # 
        return True
    mo_coeff = getattr(mf, "mo_coeff", None)
    if isinstance(mo_coeff, (tuple, list)):
        return len(mo_coeff) == 2
    if mo_coeff is None:
        return False
    return _asarray(mo_coeff).ndim >= 3

def _make_fock_dm(mf, mo_coeff, mo_occ):
    dm_spin = _make_spin_dm(mo_coeff, mo_occ)
    if _is_unrestricted_mf(mf):
        return dm_spin
    dm = dm_spin[0] + dm_spin[1]
    return dm

def _make_reference_dm(mf, mo_occ):
    dm0 = mf.make_rdm1()
    if np.asarray(mf.mo_coeff).ndim == 2:
        if np.asarray(dm0).ndim == 2:
            coeff = np.asarray(mf.mo_coeff)
            occ = np.asarray(_asnumpy(mo_occ))
            dm0 = lib.tag_array(np.asarray([
                (coeff * occ[s]) @ coeff.conj().T for s in range(2)
            ]))
        dm0.mo_coeff = (mf.mo_coeff, mf.mo_coeff)
        dm0.mo_occ = mo_occ
    return dm0

def _response_max_memory(mf, max_memory):
    if max_memory is not None:
        return max_memory
    mem_now = lib.current_memory()[0]
    return max(2000, mf.max_memory * .8 - mem_now)

def _get_hcore(mf):
    h1e = _get_hcore_gamma(mf) if _is_pbc_mf(mf) else _get_hcore_mol(mf)
    return _drop_gamma_axis(h1e)

def _get_ovlp(mf):
    if _is_pbc_mf(mf):
        try:
            return _drop_gamma_axis(mf.get_ovlp(mf.cell, kpt=_get_gamma_kpt(mf)))
        except TypeError:
            try:
                return _drop_gamma_axis(mf.get_ovlp(mf.cell))
            except TypeError:
                return _drop_gamma_axis(mf.get_ovlp())
    try:
        return mf.get_ovlp(mf.mol)
    except TypeError:
        return mf.get_ovlp()

def _get_veff(mf, dm):
    return _get_veff_gamma(mf, dm) if _is_pbc_mf(mf) else _get_veff_mol(mf, dm)

def _get_mo_fock(mf, mo_coeff, mo_occ=None, force_cpu=False):
    _reject_k_method(mf)
    if force_cpu:
        mo_coeff = np.asarray(_asnumpy(mo_coeff))
        if mo_occ is None:
            dm = mf.make_rdm1()
        else:
            mo_occ = np.asarray(_asnumpy(mo_occ))
            dm = np.asarray([
                (mo_coeff[s] * mo_occ[s]) @ mo_coeff[s].conj().T
                for s in range(2)
            ])
            if not _is_unrestricted_mf(mf):
                dm = dm.sum(axis=0)
        vhf = np.asarray(_asnumpy(_drop_gamma_axis(_get_veff(mf, dm))))
        if vhf.ndim == 2:
            vhf = np.stack([vhf, vhf])
        h1e = np.asarray(_asnumpy(_get_hcore(mf)))
        focka_mo = mo_coeff[0].conj().T @ (h1e + vhf[0]) @ mo_coeff[0]
        fockb_mo = mo_coeff[1].conj().T @ (h1e + vhf[1]) @ mo_coeff[1]
        return focka_mo, fockb_mo

    mo_coeff = _asarray(mo_coeff)
    if mo_occ is None:
        dm = mf.make_rdm1()
    else:
        dm = _make_fock_dm(mf, mo_coeff, _asarray(mo_occ))
    vhf = _as_spin_potential(_get_veff(mf, dm))
    h1e = _asarray(_get_hcore(mf))
    focka_mo = mo_coeff[0].conj().T @ (h1e + vhf[0]) @ mo_coeff[0]
    fockb_mo = mo_coeff[1].conj().T @ (h1e + vhf[1]) @ mo_coeff[1]
    return focka_mo, fockb_mo

def _get_hf_mo_fock(mf, mo_coeff, mo_occ):
    mo_coeff = _asarray(mo_coeff)
    mo_occ = _asarray(mo_occ)
    dm = xp.asarray([
        (mo_coeff[s] * mo_occ[s]) @ mo_coeff[s].conj().T
        for s in range(2)
    ])
    vj, vk = _get_jk(mf, dm, hermi=1)
    vj, vk = _asarray(vj), _asarray(vk)
    coul = vj if vj.ndim == 2 else vj[0] + vj[1]
    if vk.ndim == 2:
        vk = xp.stack([vk, vk])
    vhf = coul - vk
    h1e = _asarray(_get_hcore(mf))
    return (
        mo_coeff[0].conj().T @ (h1e + vhf[0]) @ mo_coeff[0],
        mo_coeff[1].conj().T @ (h1e + vhf[1]) @ mo_coeff[1],
    )

def _spinflip_gaps(ctx, isf):
    if isf == 1:
        return (ctx.mo_energy[0][ctx.viridx_a, None]
                - ctx.mo_energy[1][ctx.occidx_b]).T.ravel()
    if isf == -1:
        return (ctx.mo_energy[1][ctx.viridx_b, None]
                - ctx.mo_energy[0][ctx.occidx_a]).T.ravel()
    raise ValueError(f"Unsupported isf={isf!r}; expected -1 or 1.")

def _build_initial_guess_from_gaps(gaps, nstates):
    gaps = xp.asarray(gaps)
    nov = int(gaps.size)
    nroots = min(nstates, nov)
    if nroots < 1:
        raise ValueError("No spin-flip excitation space is available.")
    e_threshold = xp.sort(gaps)[nroots - 1] + 1e-5
    idx = xp.where(gaps <= e_threshold)[0]
    x0 = xp.zeros((int(idx.size), nov))
    x0[xp.arange(int(idx.size)), idx] = 1.0
    return x0

def _prepare_davidson_init_space(x0, init_space=None, lindep=1e-14):
    if init_space is None:
        return x0
    x0_np = np.asarray(_asnumpy(x0))
    init_np = np.asarray(_asnumpy(init_space))
    if init_np.ndim == 1:
        init_np = init_np.reshape(1, -1)
    ndim = x0_np.shape[1]
    if init_np.shape[1] != ndim:
        if init_np.shape[0] == ndim:
            init_np = init_np.T
        else:
            raise ValueError(
                f"init_space has shape {init_np.shape}; expected (*, {ndim}) or ({ndim}, *)."
            )
    candidates = np.vstack([init_np, x0_np])
    candidates = candidates[np.linalg.norm(candidates, axis=1) > lindep]
    if candidates.size == 0:
        raise ValueError("init_space and x0 do not contain any nonzero vector.")
    q, r, _ = qr(candidates.T, mode="economic", pivoting=True)
    keep = np.abs(np.diag(r)) > lindep
    return get_array_module(x0, init_space).asarray(q[:, keep].T)

def _make_spinflip_problem(ctx, fock_mo, isf):
    focka_mo, fockb_mo = fock_mo
    if isf == 1:
        return SimpleNamespace(
            hdiag=_spinflip_gaps(ctx, isf),
            ndim=(ctx.nocc_b, ctx.nvir_a),
            orbo=ctx.orbo_b,
            orbv=ctx.orbv_a,
            occ_block=fockb_mo[:ctx.nocc_b, :ctx.nocc_b],
            vir_block=focka_mo[ctx.nocc_a:, ctx.nocc_a:],
        )
    if isf == -1:
        return SimpleNamespace(
            hdiag=_spinflip_gaps(ctx, isf),
            ndim=(ctx.nocc_a, ctx.nvir_b),
            orbo=ctx.orbo_a,
            orbv=ctx.orbv_b,
            occ_block=focka_mo[:ctx.nocc_a, :ctx.nocc_a],
            vir_block=fockb_mo[ctx.nocc_b:, ctx.nocc_b:],
        )
    raise ValueError(f"Unsupported isf={isf!r}; expected -1 or 1.")

def _make_spinflip_vind(problem, vresp, mf):
    use_factors = _gpu_ri_jk(mf) and problem.orbo.dtype == problem.orbv.dtype == np.double


    def vind(zs0):
        zs = xp.asarray(zs0).reshape(-1, *problem.ndim)
        if use_factors and zs.dtype == np.double:
            from gpu4pyscf.lib.cupy_helper import tag_array

            # SF-up 的 D = Cβ_occ X Cα_virᵀ。整批共用左因子，RI-K 无需重新分解 D。
            right = problem.orbv @ zs.swapaxes(1, 2)
            dmov = tag_array(problem.orbo @ right.swapaxes(1, 2),
                             factor_l=problem.orbo, factor_r=right)
        else:
            dmov = contract('xov,qv,po->xpq', zs, problem.orbv.conj(), problem.orbo)
        v1ao = xp.asarray(_ao_response_batches(vresp, dmov))
        vs = contract(
            'xpq,po,qv->xov',
            v1ao, problem.orbo.conj(), problem.orbv,
        )  # 转化为分子轨道，这里是对轨道做变换
        vs += contract('ab,xib->xia', problem.vir_block, zs)
        vs -= contract('ij,xja->xia', problem.occ_block, zs)
        return vs.reshape(zs.shape[0], -1)
    return vind

def _cpu_davidson(vind, hdiag, x0, nroots, positive_eig_threshold=None,
                  *, verbose=lib.logger.DEBUG):
    def aop(xs):
        return _asnumpy(vind(xp.asarray(xs)))

    pick = None
    if positive_eig_threshold is not None:
        def pick(w, v, nroots, envs):
            del envs
            idx = np.where(w > positive_eig_threshold)[0]
            return w[idx], v[:, idx], idx

    x0 = _asnumpy(x0)
    hdiag = _asnumpy(hdiag)
    max_space = max(12, min(80, max(4 * nroots, x0.shape[0] + 2 * nroots)))

    return lib.davidson1(
        aop, x0, hdiag,
        tol=1e-8, lindep=1e-14,
        nroots=nroots, max_cycle=3000, max_space=max_space, pick=pick,
        verbose=verbose,
    )
def _krylov(vind, hdiag, x0, nroots, *, verbose=lib.logger.DEBUG):
    try:
        from pyscf.tdscf._krylov_tools import krylov_solver
    except ImportError as err:
        raise RuntimeError(
            "davidson_method='krylov' requires pyscf-forge's "
            "pyscf.tdscf._krylov_tools.krylov_solver."
        ) from err

    hdiag = np.asarray(_asnumpy(hdiag))
    x0 = np.asarray(_asnumpy(x0))
    if np.iscomplexobj(hdiag) or np.iscomplexobj(x0):
        raise NotImplementedError("davidson_method='krylov' requires real trial vectors and diagonals.")

    max_space = max(12, min(80, max(4 * nroots, x0.shape[0] + 2 * nroots)))
    if "restart_subspace" in signature(krylov_solver).parameters:
        # Leave room for a block of residuals after loading the initial vectors.
        restart = {"restart_subspace": max(max_space, x0.shape[0] + nroots)}
        # Forge writes iter_record.json in the working directory at DEBUG level.
        verbose = min(verbose, lib.logger.INFO)
    else:
        # Older Forge versions measure the restart interval in iterations.
        restart_iter = max(1, int(np.ceil(max(max_space, x0.shape[0]) / max(nroots, 1))))
        restart = {"restart_iter": restart_iter}

    def aop(xs):
        return np.asarray(_asnumpy(vind(xp.asarray(xs))))

    def initguess_fn(n_states, hdiag):
        del n_states, hdiag
        return True, None, x0

    def precond_fn(rhs, omega_shift):
        denom = hdiag[None, :] - np.asarray(omega_shift)[:, None]
        threshold = 1.0e-8
        denom = np.where(
            np.abs(denom) < threshold,
            np.where(denom >= 0, threshold, -threshold),
            denom,
        )
        return True, np.asarray(rhs) / denom

    return krylov_solver(
        matrix_vector_product=aop,
        hdiag=hdiag,
        problem_type="eigenvalue",
        initguess_fn=initguess_fn,
        precond_fn=precond_fn,
        n_states=nroots,
        conv_tol=1e-7,
        max_iter=3000,
        extra_init=0,
        gram_schmidt=True,
        verbose=verbose,
        **restart,
    )


def _gpu_oom(err):
    if not backend.is_gpu:
        return False
    cuda = require_cupy().cuda
    # GPU4PySCF 的大数组可绕过 CuPy 池，直接返回 cudaErrorMemoryAllocation (2)。
    return (isinstance(err, cuda.memory.OutOfMemoryError)
            or isinstance(err, cuda.runtime.CUDARuntimeError) and err.status == 2)


def _response_batches(apply, count, bytes_per_vector, limit=None, axis=0):
    """Assemble independent response slices in order, or sum their derivatives for axis=None."""
    if count <= 1:
        return apply(0, count)
    size = min(count, limit or count)
    if backend.is_gpu:
        from .grad._backend import gpu_available_memory

        cp = require_cupy()
        # 整批能放下时直接返回。估算只用可用显存的 1/4，给积分工作区和子空间留余量。
        free = min(gpu_available_memory(), cp.cuda.runtime.memGetInfo()[0])
        size = min(size, max(1, free // (4 * bytes_per_vector)))

    start = 0
    out = None
    while True:
        stop = min(start + size, count)
        try:
            result = apply(start, stop)
        except (MemoryError, RuntimeError) as err:
            # 只重试尚未完成的切片。单向量失败交还外层收缩或调用方。
            if stop - start <= 1 or not _gpu_oom(err):
                raise
            size = (stop - start) // 2
            continue
        if start == 0 and stop == count:
            return result

        if axis is None:
            # 每批已按密度对权重求和，只累加成功批次的原子导数。
            out = result if out is None else out + result
            if stop == count:
                return out
            start = stop
            continue

        # 分批时直接写入最终位置，避免拼接时同时保留两份完整 AO 势。
        pair = isinstance(result, tuple)
        parts = result if pair else (result,)
        if out is None:
            out = []
            for part in parts:
                if part is None:
                    out.append(None)
                else:
                    shape = list(part.shape)
                    shape[axis] = count
                    out.append(get_array_module(part).empty(shape, dtype=part.dtype))
        for target, part in zip(out, parts):
            if part is not None:
                target.swapaxes(0, axis)[start:stop] = part.swapaxes(0, axis)
        del result, parts, part
        if stop == count:
            return tuple(out) if pair else out[0]
        start = stop


def _ao_response_batches(vresp, dm):
    """Batch a spin-flip response without losing the right factor of each trial."""
    def apply(i, j):
        if j - i == len(dm):
            return vresp(dm)
        part = dm[i:j]
        if hasattr(dm, "factor_r"):
            from gpu4pyscf.lib.cupy_helper import tag_array
            # 共享占据轨道保持不变，右因子必须和非对称跃迁密度同步切片。
            part = tag_array(part, factor_l=dm.factor_l, factor_r=dm.factor_r[i:j])
        return vresp(part)

    return _response_batches(apply, len(dm), 8 * dm.shape[-1]**2 * dm.itemsize)


def _gpu_davidson(vind, hdiag, x0, nroots, positive_eig_threshold=None,
                  *, verbose=lib.logger.DEBUG):
    cp = require_cupy()
    from gpu4pyscf.tdscf._lr_eig import eigh as lr_eigh

    hdiag = cp.asarray(hdiag)
    x0 = cp.asarray(x0)

    def precond(dx, e, *args):
        e = cp.asarray(e)
        denom = hdiag - e[:, None] if e.ndim > 0 and dx.ndim > 1 else hdiag - e
        threshold = 1.0e-8
        small = abs(denom) < threshold
        denom = cp.where(small, cp.where(denom >= 0, threshold, -threshold), denom)
        return dx / denom

    def pick(w, v, nroots, envs):
        # GPU4PySCF 用返回的全部 Ritz 向量更新子空间，只对前 nroots 个检查收敛。
        # 投影本征值已升序排列，提前截断会丢掉上一轮的搜索方向。
        if positive_eig_threshold is None:
            return w, v, cp.arange(w.size)
        idx = cp.where(w > positive_eig_threshold)[0]
        return w[idx], v[:, idx], idx

    return lr_eigh(
        vind, x0, precond,
        # GPU4PySCF compares lindep with the squared preconditioned norm.
        tol_residual=1e-7, lindep=1e-20,
        nroots=nroots, pick=pick, max_cycle=3000, verbose=verbose,
    )[:3]

def _normalize_acceleration(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value == "python":
        return value
    raise TypeError('accelerate must be True, False or "python"')


def _normalize_davidson_method(method):
    method = method.lower()
    if method not in ("davidson", "krylov"):
        raise ValueError("davidson_method must be 'davidson' or 'krylov'")
    return method


def _run_davidson(mf, davidson_backend, vind, hdiag, x0, nroots,
                  positive_eig_threshold=None, davidson_method="davidson",
                  *, davidson_verbose=True):
    davidson_method = _normalize_davidson_method(davidson_method)
    verbose = lib.logger.DEBUG if davidson_verbose else lib.logger.QUIET
    if davidson_method == "krylov":
        if davidson_backend == "gpu" and not _is_gpu_mf(mf):
            raise RuntimeError("davidson_backend='gpu' requires the gpu backend/gpu4pyscf path.")
        return _krylov(vind, hdiag, x0, nroots, verbose=verbose)
    if davidson_backend == "gpu":
        if not _is_gpu_mf(mf):
            raise RuntimeError("davidson_backend='gpu' requires the gpu backend/gpu4pyscf path.")
        return _gpu_davidson(
            vind, hdiag, x0, nroots,
            positive_eig_threshold=positive_eig_threshold, verbose=verbose,
        )
    return _cpu_davidson(
        vind, hdiag, x0, nroots,
        positive_eig_threshold=positive_eig_threshold, verbose=verbose,
    )

def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _check_reference(mf):
    if not getattr(mf, "converged", False):
        raise RuntimeError("Reference SCF did not converge")
    if getattr(mf, "e_tot", None) is None or not np.isfinite(mf.e_tot):
        raise RuntimeError("Reference SCF energy is not finite")


def _check_solution(td, nstates, *, single_root=False):
    """Check the requested gradient root or the full pool used for state tracking."""
    _check_reference(td.mf)
    if td.e is None or td.v is None:
        raise RuntimeError("Run td.kernel() before calculating excited-state properties")
    if td.e.ndim != 1 or td.v.ndim != 2 or td.v.shape[1] != len(td.e):
        raise RuntimeError("Excitation energies and vectors have inconsistent root counts")
    if len(td.e) < nstates:
        raise ValueError(f"Requested {nstates} excited-state roots, but only {len(td.e)} are available")
    roots = slice(nstates - 1, nstates) if single_root else slice(None)
    if td.converged is None:
        if td.davidson:
            raise RuntimeError("Missing iterative solver convergence flags")
    else:
        flags = _asnumpy(td.converged)
        if flags.shape != td.e.shape:
            raise RuntimeError("Expected one convergence flag per excited-state root")
        if not np.all(flags[roots] == 1):
            raise RuntimeError("The excited-state solver did not converge")
    if not (get_array_module(td.e).isfinite(td.e[roots]).all()
            and get_array_module(td.v).isfinite(td.v[:, roots]).all()):
        raise RuntimeError("Excited-state energies and vectors must be finite")


class XTDDFT_base:
    """Base class for open-shell TDA and spin-flip TDA response solvers.

    Stores the reference SCF object, normalized orbital spaces (core ``C``,
    open-shell ``O``, virtual ``V``), exchange-correlation parameters, and
    converged excitation results.

    Parameters
    ----------
    mf : pyscf.scf.hf.SCF
        Converged PySCF (or GPU4PySCF) ROHF/ROKS or UHF/UKS reference object
        for a molecular or Gamma-point periodic system.
    method : int
        Exchange-correlation kernel approximation identifier (solver-specific).
    davidson : bool, default=True
        If ``True``, use an iterative eigensolver (Davidson or Krylov);
        if ``False``, build and diagonalize the dense response matrix.
    df_cache : DFCderiCacheConfig or dict or str, optional
        Optional density-fitting CDERI cache configuration for PBC/DF paths.
    davidson_verbose : bool, default=True
        Whether to print iterative eigensolver progress logs.
    accelerate : bool or "python", default=True
        True selects supported optimizations automatically. "python" skips
        XTDDFT's native kernels. False uses the reference implementation.
    pair_mib, derivative_mib : float or "auto", optional
        Extra space for response and derivative caches in MiB. Zero disables
        that cache. The default estimates available memory for each request.
    """

    davidson_verbose = True

    def _batched_vind(self, vind):
        limit = getattr(self, "davidson_matvec_batch_size", None)
        if limit is None and not backend.is_gpu:
            return vind

        def apply(zs):
            zs = xp.asarray(zs)
            if zs.ndim == 1:
                return vind(zs)
            # 在生成 AO 密度前切分。按每向量 16 个 AO 方阵估算双自旋或四块 ΔA 的密度、势和临时量。
            work = 16 * self.mo_coeff.shape[-2]**2 * zs.itemsize
            return _response_batches(lambda i, j: vind(zs[i:j]), len(zs), work, limit)

        return apply

    # Only initialized solvers may use the optional kernels.
    accelerate = False
    _geometry_options = ("accelerate", "pair_mib", "derivative_mib")

    def __init__(self, mf, method, davidson=True, df_cache=None, *, davidson_verbose=True,
                 accelerate=True, pair_mib="auto", derivative_mib="auto"):
        from ..utils.ri_response import check_budget

        self.accelerate = _normalize_acceleration(accelerate)
        check_budget(pair_mib)
        self.pair_mib = pair_mib
        self.derivative_mib = derivative_mib
        mf = backend.cast(mf)
        self.mf = _ordered_reference(mf, _validated_occupations(mf))
        self.df_cache_config = _set_df_cache_config_on_mf(self.mf, df_cache)
        self.method = method
        self.davidson = davidson
        self.davidson_verbose = davidson_verbose
        orbitals = _spin_orbitals(self.mf, _asarray(self.mf.mo_occ))
        self.ctx = _build_sf_context(self.mf, *orbitals)
        self.__dict__.update(vars(self.ctx))
        self._reset_results()
        # 在这里先给出泛函参数
        if _is_ks_mf(self.mf):
            self.mfxctype = self.mf.xc
            self.ni = self.mf._numint
            self.ni.libxc.test_deriv_order(self.mf.xc, 2, raise_error=True)
            if getattr(self.mf, "nlc", None) or self.ni.libxc.is_nlc(self.mf.xc):
                logger.warning(
                        'NLC functional found in DFT object. Its second '
                        'derivative is not available and is not included in '
                        'the response function.'
                )
            self.omega, self.alpha, self.hyb = self.ni.rsh_and_hybrid_coeff(
                self.mf.xc, _system(self.mf).spin
            )
            logger.info(f'Omega:{self.omega}, alpha:{self.alpha}, hyb:{self.hyb}')
            self.xctype = self.ni._xc_type(self.mf.xc)
        else:  # HF
            self.mfxctype = None
            self.omega = 0
            self.alpha = 1.0
            self.hyb = 1.0
            self.xctype = None

    @property
    def derivative_mib(self):
        """'auto' takes a fresh memory snapshot per request. Zero disables caching."""
        return self._derivative_mib

    @derivative_mib.setter
    def derivative_mib(self, value):
        from ..utils.ri_response import check_budget
        check_budget(value)
        self._derivative_mib = value
        self.derivative_info = {}

    def _reset_results(self):
        self.cache_info = {}
        self.derivative_info = {}
        self._fock_mo = self._hf_fock_mo = None
        self.A = self.e = self.v = self._raw_v = None
        self.nstates = self.converged = self.result_file = None
        self.dS2 = self.symmetry_report = None
        for name in ("sf_tda_A", "vect", "vects", "_overlap_cache"):
            self.__dict__.pop(name, None)

    @contextmanager
    def _solving(self, nstates, dimension):
        """Keep only results from a completed solve on this reference."""
        self._reset_results()
        nstates = _positive_integer(nstates, "nstates")
        _check_reference(self.mf)
        if dimension < 1:
            raise ValueError("No excitation space is available")
        try:
            yield min(nstates, dimension)
            self.nstates = len(self.e)
        except Exception:
            self._reset_results()
            raise

    def _get_fock_mo(self):
        if self._fock_mo is None:
            self._fock_mo = _get_mo_fock(self.mf, self.mo_coeff, self.mo_occ)
        return self._fock_mo

    def nuc_grad_method(self, state=1, *, engine="manual", grid_response=False):
        """Create an analytic excited-state nuclear gradient driver.

        Parameters
        ----------
        state : int, default=1
            One-based excited-state index (``1`` selects the lowest excited root).
        engine : {"manual", "ad"}
            Hand-written gradient or static automatic differentiation.
        grid_response : bool
            Include moving Becke grids in the AD response.

        Returns
        -------
        Gradients
            Configured nuclear gradient driver whose ``kernel()`` method returns
            the nuclear gradient array of shape ``(natm, 3)`` in Hartree/Bohr.
        """
        if not isinstance(grid_response, (bool, np.bool_)):
            raise TypeError("grid_response must be a boolean")
        if engine == "manual" and not grid_response:
            from .grad import nuc_grad_method
            return nuc_grad_method(self, state=state)
        from .properties import StateProperty
        return StateProperty(self, "gradient", state, engine, grid_response)

    def hessian_method(self, state=1, *, engine="ad", grid_response=False):
        """Return a driver for the total (3N, 3N) energy Hessian of one root."""
        from .properties import StateProperty
        return StateProperty(self, "hessian", state, engine, grid_response)

    def nac_grad_method(self, pairs, *, engine="ad", grid_response=False):
        """Return a driver for the (3N, 3N) Jacobian of each NAC vector."""
        from .properties import PairProperty
        return PairProperty(self, "nac_gradient", pairs, engine, grid_response)

    def transition_dipole_method(self, pairs, *, engine="manual"):
        """Return a driver for the three length-gauge components of each requested pair."""
        from .properties import PairProperty
        return PairProperty(self, "transition_dipole", pairs, engine, False)

    def transition_dipole_grad_method(self, pairs, *, engine="ad", grid_response=False):
        """Return a driver for the (N, 3, 3) nuclear derivative of each transition dipole."""
        from .properties import PairProperty
        return PairProperty(self, "dipole_gradient", pairs, engine, grid_response)

    def property_method(self, properties, *, states=None, pairs=None, engine="ad", grid_response=False):
        """Build a joint property driver. Its kernel returns results by property and state or pair."""
        from .properties import PropertyDriver
        return PropertyDriver(self, properties, states=states, pairs=pairs,
                              engine=engine, grid_response=grid_response)

    def overlap(self, other):
        """Return the many-electron overlaps with another solved geometry.

        The two restricted molecular solvers must have the same type and
        closed and open shell counts. The NumPy matrix has one row per state
        of this solver and one column per state of ``other``. Index 0 is the
        reference on each side. Root order and phases are preserved.
        """
        from ..utils.overlap import wavefunction_overlap
        return wavefunction_overlap(self, other)

    def nac_method(self, pairs=(0, 1), step=1e-4, align_threshold=0.5, *,
                   engine="fd", grid_response=False, method="amplitude"):
        """Build a NAC driver. Its kernel returns a dict keyed by state pairs.

        The historical default ``engine="fd"`` takes central differences with
        ``step`` in Angstrom and matches roots above ``align_threshold``.
        Use ``method="overlap"`` to difference phase-aligned wavefunction
        overlaps in energy order, without matching individual orbitals.
        Choose ``"manual"`` or ``"ad"`` for analytic vectors in bohr⁻¹.
        State 0 denotes the reference and positive labels start at 1.
        """
        if not isinstance(grid_response, (bool, np.bool_)):
            raise TypeError("grid_response must be a boolean")
        if engine == "fd":
            from .nac import NAC
            if grid_response:
                raise ValueError("grid_response is an analytic AD option")
            return NAC(self, pairs, step, align_threshold, method=method)
        if method != "amplitude":
            raise ValueError("method applies only to engine='fd'")
        if step != 1e-4 or align_threshold != 0.5:
            raise ValueError("step and align_threshold apply only to engine='fd'")
        if engine == "manual":
            from .nac import analytic_nac_driver
            if grid_response:
                raise NotImplementedError("Moving grids require engine='ad'")
            driver = analytic_nac_driver(self)
            if driver is None:
                raise NotImplementedError("No manual analytic NAC for this reference and solver")
            return driver(self, pairs=pairs)
        from .properties import AdNAC
        return AdNAC(self, "nac", pairs, engine, grid_response)

    def analytic_gradient(self, state=1, *, program=None):
        """Total open-shell gradient from one fixed-grid static adjoint."""
        from .grad.df_response import analytic_pair

        return analytic_pair(self, state, program=program)

    def analytic_pair(self, i, j, *, program=None, use_etfs=False):
        """Fixed-grid open-shell adjoints. Return (gradient_i, gradient_j, NAC_ij)."""
        from .grad.df_response import analytic_pair

        return analytic_pair(self, i, j, program=program, use_etfs=use_etfs)

    def analytic_nac(self, i, j, *, program=None, use_etfs=False):
        """Return the fixed-grid NAC vector in Bohr^-1 using one off-diagonal adjoint."""
        from .grad.df_response import analytic_pair

        return analytic_pair(self, i, j, program=program, use_etfs=use_etfs, nac_only=True)

    def analytic_derivatives(self, nstates=None, *, order=2, ground=None, program=None, refine=None,
                             grid_response=None):
        """Evaluate molecular responses for the first nstates isolated roots.

        Run kernel() first. Order 1 gives total energy gradients, NAC vectors
        and transition dipoles with nuclear derivatives. Order 2 also gives
        Hessians and NAC Jacobians. State 0 is the reference in pair queries.
        The default DFT grid is fixed. Set grid_response=True for moving
        atom-centered Becke grids, or inherit the supplied ground response.
        This dense solver uses atomic units.
        """
        from .ad_property.molecular import Derivatives
        return Derivatives(self, nstates, order=order, ground=ground, program=program, refine=refine,
                           grid_response=grid_response)

    def get_Amat(self):  # 完整的A矩阵
        raise NotImplementedError
    
    def _init_guess(self, nstates):
        raise NotImplementedError
    
    def davidson_process(self, nstates):
        raise NotImplementedError

    def save_results(self, filename=None, **metadata):
        """Save converged excitation energies and eigenvectors to a compressed ``.npz`` file.

        Parameters
        ----------
        filename : str or pathlib.Path, optional
            Output file path. If ``None``, a descriptive default filename is generated.
        **metadata
            Additional metadata arrays. Names of result fields are reserved.

        Returns
        -------
        str
            Path to the written file, including the ``.npz`` suffix.
        """
        filename = save_excitation_results(self, filename=filename, **metadata)
        self.result_file = filename
        return filename
