"""Dense and streamed integral derivatives for a fixed molecular geometry."""

from types import SimpleNamespace

import numpy as np
from pyscf import df, lib
from scipy.linalg import cho_factor, cho_solve

from ..ad_property.autodiff.emit import bind_globals
from ...utils.backend import backend
from ...utils import native


def _bind_gpu(fn, **callbacks):
    """Keep GPU4PySCF's private integral overrides local to this request."""
    missing = callbacks.keys() - set(fn.__code__.co_names)
    if missing:
        raise RuntimeError(
            f"Incompatible routine {fn.__module__}.{fn.__name__}, missing {sorted(missing)}"
        )
    result = bind_globals(fn, **callbacks)
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def _ordered_opt():
    from gpu4pyscf.df import int3c2e_bdiv as engine

    # Int3c2eOpt sorts the surviving shell pairs by address. One bin above
    # log(cutoff) keeps the same set without sorting by Schwarz magnitude first.
    screen = _bind_gpu(engine._cache_q_cond_and_non0pairs, Q_COND_MARGIN=64.)

    class Ordered(engine.Int3c2eOpt):
        build = _bind_gpu(engine.Int3c2eOpt.build, _cache_q_cond_and_non0pairs=screen)

    return Ordered


def _gpu_aux_e2(mol, aux):
    from gpu4pyscf.df import int3c2e_bdiv as engine

    aux_e2 = _bind_gpu(engine.aux_e2, Int3c2eOpt=_ordered_opt())
    return aux_e2(mol, aux)


def _gpu_first(mol, aux, coeff=None):
    """Apply the AO transformations to all three Cartesian axes in one shell pass."""
    from gpu4pyscf.df import int3c2e_bdiv as engine
    from ..ad_property.gpu.int3c2e import setup

    xp = backend.xp
    n = mol.nao
    basis = SimpleNamespace(primary=mol, mol=aux, n=n)
    opt, addr, c = setup(basis, False, optimizer=_ordered_opt())
    ev, order, offsets = engine._int3c2e_ip1_evaluator(opt, engine.int3c2e_scheme_ip1(0., 27), 96)
    transform = xp.empty_like(opt.aux_coeff)
    transform[order] = opt.aux_coeff
    ip = xp.zeros((3, aux.nao, n*n))
    m = len(c)
    right = c if coeff is None else c @ coeff
    for k, (p, q) in enumerate(zip(offsets, offsets[1:])):
        ds = ev(k)
        if ds.shape != (3, len(addr), q-p):
            raise ValueError("Unexpected three-center derivative layout")
        dense = xp.zeros((3, q-p, m*m))
        dense[:, :, addr] = ds.swapaxes(1, 2)
        panel = c.T @ dense.reshape(-1, m, m) @ right
        tau = transform[p:q]
        columns = xp.flatnonzero((tau != 0).any(axis=0))
        ip[:, columns] += tau[:, columns].T @ panel.reshape(3, q-p, -1)
        del ds, dense, panel
    return ip.reshape(3, aux.nao, n, n)


def _gpu_ao(fit):
    p, n = fit.naux, fit.nao
    ao = backend.xp.empty((p, n, n))
    start = 0
    for raw, _ in fit.loop(blksize=min(256, p)):
        stop = start + len(raw)
        ao[start:stop] = raw
        start = stop
    if start != p:
        raise ValueError("Incomplete RI factors for the adjoint")
    return ao


def _integrals(mol, aux):
    if backend.is_gpu:
        import cupyx
        from gpu4pyscf.pbc.df.int2c2e import Int2c2eOpt

        xp = backend.xp
        metric = Int2c2eOpt(aux)
        b = _gpu_aux_e2(mol, aux).transpose(2, 0, 1)
        with cupyx.errstate(linalg="raise"):
            l_inv = xp.linalg.inv(xp.linalg.cholesky(metric.int2c2e(None)))
        t = (l_inv.T @ (l_inv @ b.reshape(aux.nao, -1))).reshape(b.shape)
        del b
        return t, _gpu_first(mol, aux), metric.int2c2e_ip1(None)
    metric = cho_factor(aux.intor("int2c2e"), lower=True)
    packed = df.incore.aux_e2(mol, aux, aosym="s2ij").T
    t = lib.unpack_tril(np.ascontiguousarray(cho_solve(metric, packed, overwrite_b=True)))
    del packed
    ip = df.incore.aux_e2(mol, aux, intor="int3c2e_ip1", comp=3)
    return t, np.ascontiguousarray(ip.transpose(0, 3, 1, 2)), aux.intor("int2c2e_ip1")


def _gpu_one(mf):
    """Reuse the attraction integral setup, overlap and kinetic derivatives for all RHS."""
    from gpu4pyscf.gto.int3c1e_ip import VHFOpt, int1e_grids_ip1, int1e_grids_ip2
    from gpu4pyscf.pbc.gto.int1e import int1e_ipkin, int1e_ipovlp

    xp, mol = backend.xp, mf.mol
    rows = [slice(i, j) for i, j in mol.aoslice_by_atom()[:, 2:]]
    centers = xp.asarray(np.repeat(np.eye(mol.natm), [s.stop-s.start for s in rows], axis=1))
    opt = VHFOpt(mol)
    opt.build(1e-16, aosym=False)
    xyz = xp.asarray(mol.atom_coords())
    # GPU4PySCF 1.9.4 returns electronic derivatives, so -Z and -d/dr cancel.
    charges = xp.asarray(mol.atom_charges(), dtype=xp.float64)
    dh = int1e_grids_ip1(mol, xyz, charges=charges, intopt=opt) - int1e_ipkin(mol)
    ds = -int1e_ipovlp(mol)

    def one(charge, metric):
        # The overlap weight for the off-diagonal NAC is directional.
        g = 2*xp.einsum("xij,ji->ix", dh, charge) + xp.einsum("xij,ij->ix", ds, metric)
        nuc = int1e_grids_ip2(mol, xyz, dm=charge, intopt=opt)
        return backend.asnumpy(centers @ g + nuc.T * charges[:, None])

    return None, one, rows


def _weights(terms, t, *, use_native=True):
    """For B=(P|ij), V=(P|Q), T=V^-1 B, form W=dE/dB at fixed V."""
    xp = backend.xp
    w = xp.zeros_like(t)
    flat = t.reshape(len(t), -1)
    kernel = None
    if use_native and not backend.is_gpu:
        kernel = getattr(native.optional_library(False), "df_weights", None)
    if kernel is not None:
        workers = min(len(t), lib.num_threads())
        work = np.empty((workers, *t.shape[1:]))
    for left, right, exchange, scale in terms:
        if len(left) != len(right) or (exchange is not None and exchange[0]):
            raise ValueError("Expected pairs of full-range density matrices")
        for u, v, s in zip(left, right, np.broadcast_to(scale, (len(left),))):
            u, v = xp.asarray(u), xp.asarray(v)
            if exchange is None:
                w += (s * (flat @ u.ravel()))[:, None, None] * v
                w += (s * (flat @ v.ravel()))[:, None, None] * u
            else:
                # The two orientations differ for a transition density.
                u = u * (s * exchange[2])
                if u.shape != t.shape[1:] or v.shape != u.shape:
                    raise ValueError("Expected square AO transition densities")
                if kernel is not None:
                    u, v = np.ascontiguousarray(u), np.ascontiguousarray(v)
                    kernel(len(u), len(t), workers, native.buffers(u, v, t, w, work))
                else:
                    w += u @ t @ v.T
                    w += u.T @ t @ v
    return (w + w.swapaxes(1, 2)) * .5


def contract(mf, tensors=None, *, use_native=True):
    """Share the fixed-geometry tensors across the LL, RR and LR right-hand sides."""
    xp = backend.xp
    mol, aux = mf.mol, mf.with_df.auxmol
    t, ip, metric = tensors if tensors is not None else _integrals(mol, aux)
    def centers(basis):
        slices = basis.aoslice_by_atom()
        return xp.asarray(np.repeat(np.eye(basis.natm), slices[:, 3]-slices[:, 2], axis=1))

    primary, auxiliary = centers(mol), centers(aux)

    def apply(grad, rows, terms, *, df_opt=None):
        w = _weights(terms, t, use_native=use_native)
        # Translation invariance supplies the auxiliary-center derivative of B.
        # The two centers of -W T^T/2 : dV give identical contributions.
        dot = xp.matmul if backend.is_gpu else lib.dot
        g = dot(w.reshape(len(t), -1), t.reshape(len(t), -1).T)
        ao = xp.einsum("xpij,pij->xi", ip, w)
        aux_rows = xp.einsum("xpij,pij->xp", ip, w)
        aux_rows += xp.einsum("xpq,pq->xp", metric, g) * .5
        return 2*(auxiliary @ aux_rows.T - primary @ ao.T)

    return apply


def _cpu_jk(mf, tensors=None):
    """Return AO rows and the two directional auxiliary responses expected by PySCF."""
    from pyscf.df.grad.rhf import _decompose_rdm1_svd
    from ._backend import cpu_df_get_jk

    aux = mf.with_df.auxmol
    t, ip, metric = tensors if tensors is not None else _integrals(mf.mol, aux)
    p, n, _ = t.shape
    atoms = aux.aoslice_by_atom()[:, 2]
    # Auxiliary motion of B and the corresponding side of -T^t dV T.
    moved = ip + ip.swapaxes(-1, -2)
    for axis in range(3):
        moved[axis] += lib.dot(metric[axis], t.reshape(p, -1)).reshape(t.shape)

    def jk(grad, dm, hyb, alpha, omega, hermi=0, with_j=True):
        if omega or hermi or not hyb:
            return cpu_df_get_jk(grad, dm, hyb, alpha, omega, hermi, with_j)
        left, right = _decompose_rdm1_svd(grad, mf.mol, dm)
        l, r = np.hstack(left), np.hstack(right)
        ranks = np.array([a.shape[1] for a in left])
        offsets = ranks.cumsum() - ranks
        count = len(dm)
        vk = np.zeros((count, 3, n, n))
        ka = np.zeros((count, count, len(atoms), 3))
        active = np.flatnonzero(ranks)
        # Bound the (P, rank_i, sum_j rank_j) pair product by one AO slab.
        width = max(1, n*n // max(n, l.shape[1]))
        for i in active:
            for start in range(0, ranks[i], width):
                sl = slice(start, start+width)
                def project(a, b):
                    return lib.dot(a.reshape(-1, n), b[:, sl]).reshape(p, n, -1).transpose(0, 2, 1).copy()
                tr = project(t, right[i]).reshape(-1, n)
                pairs = lib.dot(tr, l)
                for axis in range(3):
                    dl = project(ip[axis], left[i]).reshape(-1, n)
                    vk[i, axis] -= lib.dot(dl.T, tr) * hyb
                    weight = project(moved[axis], left[i]).reshape(-1, n)
                    tmp = (lib.dot(weight, r) * pairs).reshape(p, -1, r.shape[1]).sum(axis=1)
                    centers = np.add.reduceat(tmp, atoms, axis=0)
                    ka[i, active, :, axis] += hyb*np.add.reduceat(centers, offsets[active], axis=1).T
        vk = lib.tag_array(vk, aux=ka)
        if not with_j:
            return None, vk
        rho = lib.dot(t.reshape(p, -1), np.array([a @ b.T for a, b in zip(left, right)]).reshape(count, -1).T)
        vj = np.empty_like(vk, subok=False)
        ja = np.empty_like(ka)
        for axis in range(3):
            d = ip[axis].reshape(p, -1)
            vj[:, axis] = -lib.dot(rho.T, d).reshape(count, n, n)
            drho = lib.dot(d, (dm + dm.transpose(0, 2, 1)).reshape(count, -1).T)
            dv = metric[axis] @ rho
            term = drho[:, :, None] * rho[:, None] + rho[:, :, None] * dv[:, None]
            ja[..., axis] = np.add.reduceat(term, atoms, axis=0).transpose(1, 2, 0)
        return lib.tag_array(vj, aux=ja), vk

    return jk


def _stream_gpu(mf, *, blocked=False):
    """Keep GPU4PySCF's low-rank blocks and reuse the metric across all density pairs."""
    from gpu4pyscf.df.grad import tdrhf
    from gpu4pyscf.pbc.df.int2c2e import Int2c2eOpt
    from ..ad_property.molecular.pair import _df_optimizer
    from ._backend import _df_pair_work, _response_batches
    from ...utils.nac_tools import _gpu_eri_terms

    if blocked:
        # GPU4PySCF 1.9.4 sizes its derivative panels from device free memory
        # alone. Bound the auxiliary axis by the remaining CuPy allowance too.
        class Bounded(tdrhf.Int3c2eOpt):
            def int3c2e_evaluator(self, ao_pair_batch_size=None, aux_batch_size=None, *args, **kwargs):
                width = mf.with_df.get_blksize(nao=self.mol.nao)
                angular = int(self.auxmol.uniq_l_ctr[:, 0].max())
                width = max(width, (angular+1)*(angular+2)//2)
                return super().int3c2e_evaluator(ao_pair_batch_size, min(aux_batch_size or width, width),
                                                 *args, **kwargs)

        opt = Bounded(tdrhf.SortedMole.from_mol(mf.mol, decontract=True), mf.with_df.auxmol).build()
    else:
        opt = _df_optimizer(mf.with_df.copy())
    metric = Int2c2eOpt(opt.auxmol)
    v = metric.int2c2e(None)

    def value(aux, omega=None, lr_factor=None, sr_factor=None):
        if aux is not opt.auxmol or omega or lr_factor not in (1., None) or sr_factor not in (1., None):
            return tdrhf.int2c2e(aux, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        return v.copy()

    def first(aux, dm, omega=None, lr_factor=None, sr_factor=None):
        return metric.energy_ip1_per_atom(dm, None, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)

    hooks = dict(int2c2e=value, int2c2e_ip1_per_atom=first)
    apply = _bind_gpu(
        tdrhf._jk_energies_per_atom,
        _j_energies_per_atom=_bind_gpu(tdrhf._j_energies_per_atom, **hooks),
        _jk_energies_by_dm_factors=_bind_gpu(tdrhf._jk_energies_by_dm_factors, **hooks),
    )

    def grouped(mf, pairs, jf, kf, *, sum_results, opt=opt):
        total = 0
        for exchange in (False, True):
            indices = [i for i, k in enumerate(kf) if bool(k) == exchange]
            if not indices:
                continue

            def run(start, stop):
                ix = indices[start:stop]
                js = [jf[i] for i in ix]
                ks = [kf[i] for i in ix] if exchange else None
                return apply(opt, [pairs[i] for i in ix], js if any(js) else None, ks, sum_results, omega=0.)

            work = max(_df_pair_work(mf, pairs[i], exchange) for i in indices)
            total += _response_batches(run, len(indices), work, axis=None)
        return total

    def contract(grad, rows, terms, *, df_opt=None):
        return _gpu_eri_terms(mf, terms, df_opt=opt, df_jk=grouped)
    return contract, grouped
