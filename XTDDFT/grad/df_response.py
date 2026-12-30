"""First-order derivative requests, including manual and automatic differentiation."""

from copy import copy
from functools import cached_property, partial
from types import SimpleNamespace

import numpy as np
from pyscf import lib

from ..ad_property.gpu import integral_api_supported
from ...utils import nac_tools
from ...utils.backend import backend
from ...utils import cpu_response, ri_response as ri
from .df_integrals import _cpu_jk, _gpu_ao, _gpu_one, _integrals, _stream_gpu, contract


def _z_factors(ao, coeff, overlap, i, c):
    """Keep (P|iμ) instead of materializing the full (iμ|ja) response."""
    xp = backend.xp
    p, n, _ = ao.shape
    dual = overlap @ coeff
    # Put the occupied index first once, so every K iteration can use the product in place.
    u = xp.ascontiguousarray((coeff[:, :i].T @ ao).swapaxes(0, 1))
    occ = u.reshape(i*p, n)
    if 0 < i-c <= 2:
        opened = coeff[:, c:i]
        uo = (occ @ opened).reshape(i, -1)
        bo = xp.ascontiguousarray(u[c:i].swapaxes(0, 1)).reshape(-1, n)

    def apply(dm):
        x = (dual[:, :i].T @ dm @ dual[:, c:]).reshape(-1, i, n-c)
        rows = x @ coeff[:, c:].T
        q = 2*(u @ rows.transpose(1, 2, 0)).sum(0).T
        vk = xp.empty((len(x), i, n))
        densities = dm.reshape(-1, n, n)
        for j, density in enumerate(densities):
            if j == 1 and len(x) == 2 and 0 < i-c <= 2:
                # The ROKS closed-virtual block is common to both spins.
                diff = density - densities[0]
                leg = diff @ dual[:, c:i]
                half = leg @ opened.T
                if xp.max(abs(diff-half-half.T)) <= 1e-13*xp.max(abs(densities)):
                    vk[j] = vk[0] + (occ @ leg).reshape(i, -1) @ bo
                    vk[j] += uo @ (leg.T @ ao).reshape(-1, n)
                    continue
            # K_occ = sum_P (Cocc.T B_P) D B_P for the symmetric trial density.
            vk[j] = (occ @ density).reshape(i, -1) @ ao.reshape(-1, n)
        return q, (dual[:, :i] @ vk).reshape(dm.shape)

    return apply


def _z_channel(ao, coeff, overlap, i, c):
    """Only occupied potential rows enter the adjoint. Its trial density is symmetric."""
    xp = backend.xp
    dot = xp.matmul if backend.is_gpu else lib.dot
    p, n, _ = ao.shape
    a = n-c
    b = coeff.T @ ao @ coeff

    def flat(x):
        return xp.ascontiguousarray(x.reshape(p, -1))

    # K[pq,ia] = (pi|qa) + (pa|qi), with p occupied and q unrestricted.
    ov = flat(b[:, :i, c:])
    oo = flat(b[:, :i, :i])
    k = xp.empty((i, n, i, a))
    # Tile the unrestricted row so a second full (pq,ia) array is never needed.
    width = max(1, (512 * 2**20) // (8*i*i*a))
    for pos in range(0, n, width):
        q = slice(pos, pos+width)
        k[:, q] = dot(oo.T, flat(b[:, q, c:])).reshape(i, i, -1, a).transpose(0, 2, 1, 3)
        k[:, q] += dot(ov.T, flat(b[:, q, :i])).reshape(i, a, -1, i).transpose(0, 2, 3, 1)
    k = k.reshape(i*n, i*a)
    dual = overlap @ coeff

    def apply(dm):
        x = (dual[:, :i].T @ dm @ dual[:, c:]).reshape(-1, i*a)
        vk = dual[:, :i] @ (x @ k.T).reshape(-1, i, n) @ dual.T
        return 2*(x @ ov.T), vk.reshape(dm.shape)

    return apply


def _cached_grid(mf, info, limit):
    """Retain the sorted GGA blocks for one adjoint solve on the current device."""
    base = mf._numint
    opt = getattr(base, "gdftopt", None)
    if opt is None or limit < 32*mf.mol.nao*mf.grids.size:
        return base
    stored = []

    def loop(mol, grids, nao=None, deriv=0, *args, **kwargs):
        nonlocal stored
        if (stored is None or args or kwargs or grids is not mf.grids or mol is not opt._sorted_mol
                or nao != mf.mol.nao or deriv != 1 or base.gdftopt is not opt):
            yield from base.block_loop(mol, grids, nao, deriv, *args, **kwargs)
            return
        if stored:
            info["ao_hits"] += 1
            yield from stored
            return
        panels, size = [], 0
        for ao, mask, weights, coords in base.block_loop(mol, grids, nao, deriv):
            size += ao.nbytes
            if size <= limit:
                # GPU4PySCF reuses its output buffer on the next iteration.
                panels.append((ao.copy(), mask, weights, coords))
            yield ao, mask, weights, coords
        if size <= limit:
            stored = panels
            info["ao_bytes"] = size
        else:
            stored = None

    ni = base.copy()
    ni.block_loop = loop
    return ni


def _z_reference(td, coeff, info, budget=None, *, factored=False):
    """Use one RO projection or the independent occupied spaces of a UKS reference."""
    xp, mf = backend.xp, td.mf
    c, i, n = td.nc, td.nc + td.no, td.nao
    fit = mf.with_df
    p = fit.naux if backend.is_gpu else len(fit._cderi)
    unrestricted = mf.mo_coeff.ndim == 3
    if factored:
        channel = _z_factors
        factors = p*i*n*(2 if unrestricted else 1)
        if not unrestricted and 0 < i-c <= 2:
            factors += p*(i-c)*(n+i)
        scratch = 2 * max(min(p, 256)*n*n, p*i*n)
        size = 8*(p*n*n + factors + scratch + 32*n*n)
    else:
        channel = _z_channel
        matrix = 8*i*n*i*(n-c)
        size = 8*5*p*n*n + 2*matrix + 2*min(matrix, 512*2**20)
    remaining = (ri.budget_bytes(td) if budget is None else budget) - size
    if not c or i >= n or coeff.shape != (2, n, n) or remaining < 0:
        return mf
    ao = _gpu_ao(fit) if backend.is_gpu else lib.unpack_tril(fit._cderi)
    overlap = mf.get_ovlp()
    alpha = channel(ao, coeff[0], overlap, i, i if unrestricted else c)
    if unrestricted:
        beta = channel(ao, coeff[1], overlap, c, c)
    flat = ao.reshape(p, -1)

    def get_jk(mol, dm, hermi=1, with_j=True, with_k=True, **kw):
        if mol is not mf.mol or hermi != 1 or kw or not (with_j and with_k):
            return mf.get_jk(mol, dm, hermi, with_j=with_j, with_k=with_k, **kw)
        if unrestricted:
            qa, ka = alpha(dm[0])
            qb, kb = beta(dm[1])
            q, vk = xp.concatenate((qa, qb)), xp.stack((ka, kb))
        else:
            q, vk = alpha(dm)
        # J acts on both spins, so retain its full AO matrix.
        return (q @ flat).reshape(dm.shape), vk

    view = mf.copy()
    view.get_jk = get_jk
    info.update(z_bytes=size, z_factored=factored, ao_bytes=0, ao_hits=0, ao_build_s=0.)
    if backend.is_gpu and td.xctype == "GGA" and factored:
        view._numint = _cached_grid(mf, info, remaining)
    elif not backend.is_gpu and td.xctype in ("LDA", "GGA"):
        grid = SimpleNamespace(mf=mf, nao=n, xctype=td.xctype,
                               ao_cache_mib=min(64, remaining/2**20))
        view._numint = cpu_response._grid(grid, info)
    return view


def _work(td):
    td.derivative_info = {}
    mf = td.mf
    if (not td.derivative_mib or not ri.available(td) or mf.mol.cart
            or getattr(mf, "with_x2c", None) or mf.mol.has_ecp()
            or getattr(mf, "second_grids", None) is not None):
        return None
    aux = mf.with_df.auxmol
    n, p = td.nao, aux.nao
    if backend.is_gpu and not integral_api_supported():
        return None
    if not backend.is_gpu:
        # reduceat needs one nonempty auxiliary interval per atom.
        slices = aux.aoslice_by_atom()
        if np.any(slices[:, 2] == slices[:, 3]):
            return None
    rank = mf.with_df.naux if backend.is_gpu else len(mf.with_df._cderi)
    budget = ri.budget_bytes(td)
    work = 8*(14*n*n*p + 6*p*p)
    if backend.is_gpu:
        work += 8*6*96*mf.mol.npgto_nr()**2  # decontracted panels in _gpu_first
    # shortcut: Above the tested small-molecule budget dense weights lost on DNC.
    # Recalibrate the crossover when more intermediate sizes are available.
    streamed = backend.is_gpu and (work > 1536 * 2**20 or
                                   (td.derivative_mib == "auto" and work > budget))
    if streamed:
        # Count the shared metric, derivative setup and shell maps. GPU4PySCF
        # chooses its own density-pair batches from remaining device memory.
        work = 8*(6*p*p + 8*mf.mol.npgto_nr()**2)
    if rank == p and work <= budget:
        td.derivative_info["budget_bytes"] = budget
        return work, streamed
    return None


def _first_plan(td):
    """Room for the SCF factors, screened GGA and one adjoint, independent of state count."""
    mf = td.mf
    if (not backend.is_gpu or td.accelerate is not True
            or not td.davidson or td.method != 0
            or td.xctype != "GGA" or not td.hyb or mf.do_nlc() or mf.mol.omega
            or not min(td.nc, td.no, td.nv) or not ri.restricted(td)):
        return None
    n, p, i = td.nao, mf.with_df.naux, td.nc+td.no
    g, a = mf.grids.size, mf.with_df.auxmol.npgto_nr()
    # Cartesian W, its packed image and the auxiliary transform live in pairs.
    # The preceding GGA pass can reuse this scratch, but retains its screened AO.
    m, rank = mf.mol.nao_nr(cart=True), 5*i+6*td.no
    panels = max(2*p*m*max(rank, m), (p+a)*m*m)
    ri_work = 8*max(panels + 8*a*a + 96*n*n, 1280*g + 112*n*min(4096, g))
    z = 8*(p*(n*n+3*i*n+td.no*(n+i)) + (40+4*i*td.no)*n*n)
    grid = 8*g*(10*n+608)
    if ri_work+z+grid <= td.derivative_info["budget_bytes"]:
        return ri_work, z, grid
    return None


def _gpu_gradient(steps, integrate, one, grouped=None):
    """Translate the reference GPU J/2, -K/4 trace convention to RI terms."""
    from . import _backend

    def jk(mf, dm_list, j_factor, k_factor, *, sum_results):
        if not sum_results:
            return _backend.jk_energies_per_atom(mf, dm_list, j_factor, k_factor)
        terms = []
        if not len(dm_list) == len(j_factor) == len(k_factor):
            raise ValueError("Each density pair needs J and K factors")
        for (u, v), j, k in zip(dm_list, j_factor, k_factor):
            if j:
                terms.append(([u], [v.T], None, j/2))
            if k:
                terms.append(([u], [v.T], (0., 1., 1.), -k/4))
        return integrate(None, None, terms)

    hooks = dict(gpu_jk=grouped if grouped is not None else jk)
    if one:
        def hcore(grad, dm, dme):
            return one(grad.base)[1](dm, -2*dme.T)
        hooks["gpu_hcore"] = hcore
    return partial(steps, **hooks)


class _Request:
    """Private storage shared only by the right-hand sides of one driver call."""
    def __init__(self, td, work, streamed):
        self.td, self.work, self.streamed = td, work, streamed
        self.blocked = streamed and not work
        self.mf = td.mf
        mol = self.mf.mol
        self.gpu_core = (backend.is_gpu and not self.blocked and not mol._pseudo
                         and mol._bas[:, 1].max() <= 3)

    @cached_property
    def tensors(self):
        self.td.derivative_info["work_bytes"] = self.work
        return _integrals(self.mf.mol, self.mf.with_df.auxmol)

    @cached_property
    def blocks(self):
        self.td.derivative_info.update(work_bytes=self.work, streamed=True)
        return _stream_gpu(self.mf, blocked=self.blocked)

    @cached_property
    def contract(self):
        if self.streamed:
            return self.blocks[0]
        return contract(self.mf, self.tensors, use_native=self.td.accelerate is True)

    def integrate(self, *args, **kwargs):
        # The reference one-electron and XC derivatives accumulate on the host.
        return backend.asnumpy(self.contract(*args, **kwargs))

    @cached_property
    def core(self):
        return _gpu_one(self.mf)

    def _one(self, mf):
        return self.core

    @cached_property
    def jk(self):
        return _cpu_jk(self.mf, self.tensors)

    def _cpu(self, *args, **kwargs):
        return self.jk(*args, **kwargs)

    def steps(self, grad):
        steps = type(grad)._gradient_steps
        if backend.is_gpu:
            grouped = self.blocks[1] if self.streamed else None
            return _gpu_gradient(steps, self.integrate, self._one if self.gpu_core else None, grouped)
        if self.td.hyb:
            return partial(steps, cpu_jk=self._cpu)
        return steps

    def z_reference(self, coeff, single):
        if self.blocked:
            return self.mf
        # The full exchange projection pays off for three right-hand sides.
        info = self.td.derivative_info
        return _z_reference(self.td, coeff, info, info["budget_bytes"] - self.work,
                            factored=self.streamed and single)

    def gradient(self, fn, driver, *, atmlst):
        grad = copy(driver)
        grad.base = copy(self.td)
        grad.base._scf = self.mf.copy()
        # Only gen_response is for Z. Other J/K calls need the full K.
        if self.td.hyb:
            z = self.z_reference(self.td.mo_coeff, single=True)
            grad.base._scf.gen_response = z.gen_response
        return next(self.steps(grad)(grad, atmlst=atmlst))

    def _z_response(self, driver, mf, coeff, occ, *, single):
        view = self.z_reference(coeff, single)
        return nac_tools._nac_reference_response(driver, view, coeff, occ)

    def _multipliers(self, single):
        # Only the Z solve uses the projected response. The manual NAC also needs full K.
        td, mf = self.td, self.mf
        solve = nac_tools._uks_multipliers if mf.mo_coeff.ndim == 3 else nac_tools._roks_multipliers
        z_response = None

        def multipliers(q, c, occ, fock, full, *blocks, **opts):
            nonlocal z_response
            if z_response is None:
                z_response = self._z_response(None, mf, td.mo_coeff, occ, single=single)[0]
            return solve(q, c, occ, fock, z_response, *blocks, **opts)
        return multipliers

    def ad(self, fn, td, *args, **kwargs):
        plan = None if self.blocked else _first_plan(td)
        if plan:
            return self.first_ad(fn, plan, td, *args, **kwargs)
        single = len(args) == 1 or kwargs.get("nac_only", False)
        from ..ad_property.molecular.pair import PairKernels

        response = partial(self._z_response, single=single) if td.hyb else nac_tools._nac_reference_response
        kernels = PairKernels(
            contract_eri=self.integrate, df_optimizer=lambda df: None,
            integrals=self._one if self.gpu_core else nac_tools._nac_integrals,
            reference_response=response,
        )
        return fn(td, *args, kernels=kernels, **kwargs)

    def first_ad(self, fn, plan, td, *args, **kwargs):
        """Share the SCF factors and a single grid between the orbital and nuclear VJPs."""
        from ..ad_property.molecular.pair import PairKernels
        from ...utils.hxc_part import _xc_response_params
        from ..ad_property.gpu import adjoint_grid, adjoint_ri

        mf = self.mf
        work, z, limit = plan
        info = td.derivative_info
        joint = len(args) > 1 and not kwargs.get("nac_only", False)
        if not hasattr(self, "grid"):
            self.ao = _gpu_ao(mf.with_df)
            if getattr(self, "project", False):
                self.channel = _z_channel(self.ao, td.mo_coeff[0], mf.get_ovlp(), td.nc+td.no, td.nc)
            budget = getattr(self, "budget", info["budget_bytes"])
            self.orbital = adjoint_ri.Orbital(mf, self.ao, td.mo_coeff[0], td.nc, td.nc+td.no,
                                            space=None if hasattr(self, "channel") else
                                            (budget-work-z-limit if joint else 0))
            direct = not joint and not getattr(td, "fock_grad_shift", 0.)
            self.grid = adjoint_grid.GGA(mf, td.mo_coeff, td.mo_occ, derivative=True,
                                       third=not hasattr(self.td, "isf"),
                                       orbital=None if joint else self.orbital,
                                       diagonal=len(args) == 1 if direct else None)
            if self.grid.nbytes > limit:
                raise MemoryError("Screened grid exceeded the derivative budget")
            self.integrals = adjoint_ri.Adjoint(mf, self.orbital)
        orbital, grid = self.orbital, self.grid
        info.update(work_bytes=work, z_bytes=z+orbital.packed_bytes, z_pair_bytes=orbital.packed_bytes,
                    z_factored=not hasattr(self, "channel"), ao_bytes=grid.nbytes,
                    ao_hits=0, ri_adjoint=True, streamed=False)

        def response(driver, view, coeff, occ):
            params = _xc_response_params(mf, mf._numint)

            def apply(dm):
                info["ao_hits"] += 1
                if hasattr(self, "channel"):
                    q, vk = self.channel(dm)
                    j = q.reshape(2, -1, len(self.ao)).sum(0) @ orbital.j
                    j = orbital.dual @ j.reshape(-1, td.nc+td.no, td.nao)
                    return grid.apply(dm) + j.reshape(dm.shape[1:]) - params[-1]*vk
                return grid.apply(dm) + orbital.apply(dm, params[-1])
            return apply, None, params

        def integrate(grad, rows, terms, *, df_opt):
            return backend.asnumpy(df_opt(grad, rows, terms))

        view = copy(td)
        view.mf = view._scf = adjoint_ri.ao_view(mf, orbital)
        kernels = PairKernels(
            reference_response=response,
            conserving_xc=grid.conserving,
            transverse_xc=grid.transverse,
            adjoint_potential=orbital.adjoint,
            response_dm=lambda mf, dm: adjoint_ri.tag_array(dm, open_only=True),
            spin_batch=adjoint_ri.spin_batch,
            relaxed_xc=grid.relaxed,
            df_optimizer=lambda df: self.integrals,
            contract_eri=integrate,
            roks_multipliers=nac_tools._roks_multipliers if joint else self.integrals.multipliers,
            xc_derivative=(adjoint_grid.center_sum if grid.diagonal is not None
                           else nac_tools._contract_xc_derivative),
            integrals=self._one if self.gpu_core else nac_tools._nac_integrals,
        )
        return fn(view, *args, kernels=kernels, **kwargs)

    def manual(self, fn, driver, *, use_etfs, joint):
        hooks = dict(contract_eri=self.integrate)
        if self.gpu_core:
            hooks["integrals"] = self._one
        if self.td.hyb:
            hooks["multipliers"] = self._multipliers(not joint and len(driver.pairs) == 1)
        return fn(driver, use_etfs=use_etfs, joint=joint, request=self, **hooks)


def _uncached(td, retry, original, target, *args, **kwargs):
    # The reference may reset its DF optimizer. Never reset the caller's SCF factors.
    view = copy(td)
    vars(view).update(ri.blocked(td))
    view._scf = view.mf
    view.derivative_mib = 0
    if retry:
        original = partial(retry, _Request(view, 0, True), original)
    if target is td:
        return original(view, *args, **kwargs)
    driver = copy(target)
    driver.base = view
    value = original(driver, *args, **kwargs)
    target.de = driver.de
    return value


def _run(td, handler, original, *args, **kwargs):
    if not td.derivative_mib or not getattr(td, "accelerate", True):
        return original(*args, **kwargs)
    retry = False
    try:
        work = _work(td)
        if work:
            return handler(_Request(td, *work), original, *args, **kwargs)
    except np.linalg.LinAlgError:
        td.derivative_info = {}
    except (MemoryError, RuntimeError) as err:
        if not ri.memory_error(err):
            raise
        retry = backend.is_gpu
        td.derivative_info = {}
    if retry:
        ri.release()
        td.derivative_info.update(streamed=True, fallback="gpu_oom")
    if backend.is_gpu and td.derivative_mib and ri.available(td):
        return _uncached(td, handler if retry else None, original, *args, **kwargs)
    # Recreate both gradient generators if a joint calculation ran out of space.
    return original(*args, **kwargs)


def analytic_pair(td, *args, **kwargs):
    from ..ad_property.molecular import pair
    return _run(td, _Request.ad, pair.analytic_pair, td, *args, **kwargs)


def shared_pair(driver, sectors, use_etfs):
    """One allocation lifetime for multiple sectors with two gradients and one NAC each."""
    from ..ad_property.molecular.pair import analytic_pair
    from ..properties import _pair_result

    base = sectors.get("xtda", next(iter(sectors.values())))
    for td in sectors.values():
        if not _work(td):
            return None
        plan = _first_plan(td)
        if plan is None:
            return None
        if td is base:
            work, z, grid = plan
        elif (not backend.xp.array_equal(td.mo_coeff, base.mo_coeff)
              or not backend.xp.array_equal(td.mo_occ, base.mo_occ)):
            return None
    budget = min(td.derivative_info["budget_bytes"] for td in sectors.values())
    n, p, i = base.nao, base.mf.with_df.naux, base.nc+base.no
    # The projected Z exchange amortizes its build over six or nine RHS.
    channel = 8*i*(n-base.nc)*(i*n+p)
    shared = _Request(base, work, False)
    shared.budget = budget
    shared.project = max(work+grid+z+channel, 8*5*p*n*n+2*channel+(1 << 30)) <= budget
    plan = work, z+channel*shared.project, grid
    i, j = driver.pairs[0]
    try:
        result = {
            key: _pair_result(driver.states, (i, j),
                              shared.first_ad(analytic_pair, plan, td, i, j, use_etfs=use_etfs))
            for key, td in sectors.items()
        }
    except np.linalg.LinAlgError:
        return None
    except (MemoryError, RuntimeError) as err:
        if not ri.memory_error(err):
            raise
    else:
        driver.cache_bytes = plan[0]+plan[1]+shared.orbital.packed_bytes+shared.grid.nbytes
        return result
    # Discard partial results and the failed workspace before replaying all sectors.
    del shared
    ri.release()
    result = {}
    for key, td in sectors.items():
        td.derivative_info = dict(streamed=True, fallback="gpu_oom")
        values = _uncached(td, _Request.ad, analytic_pair, td, i, j, use_etfs=use_etfs)
        result[key] = _pair_result(driver.states, (i, j), values)
    return result


def gradient(driver, original, atmlst):
    if not getattr(driver.base, "accelerate", False) or not getattr(driver, "auxbasis_response", True):
        return original(driver, atmlst=atmlst)
    return _run(driver.base, _Request.gradient, original, driver, atmlst=atmlst)


def nac(driver, *, use_etfs, joint):
    return _run(driver.base, _Request.manual, type(driver)._evaluate, driver,
                use_etfs=use_etfs, joint=joint)
