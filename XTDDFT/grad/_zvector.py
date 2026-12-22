"""单态与联合梯度共用的 Z 右端、轨道分块和回代。"""

from ._backend import array_module, is_gpu_mf, ucphf_module


def _roks_solve(td, w, mo_coeff, mo_occ, fockamo, fockbmo, nc, no, log):
    """独立梯度沿用 VC、VO、OC 投影和原后端的 GMRES。"""
    mf = td.base._scf
    xp = array_module(mf)
    ni = nc + no
    nv = mo_coeff.shape[-1] - ni
    orbo_a, orbv_a = mo_coeff[0, :, :ni], mo_coeff[0, :, ni:]
    orbo_b, orbv_b = mo_coeff[1, :, :nc], mo_coeff[1, :, nc:]
    fa = (fockamo + fockamo.T) * .5
    fb = (fockbmo + fockbmo.T) * .5
    fockacc, fockaoo, fockavv = fa[:nc, :nc], fa[nc:ni, nc:ni], fa[ni:, ni:]
    fockbcc, fockboo, fockbvv = fb[:nc, :nc], fb[nc:ni, nc:ni], fb[ni:, ni:]
    fockaoc, fockavc = fa[nc:ni, :nc], fa[ni:, :nc]
    fockbvc, fockbvo = fb[ni:, :nc], fb[ni:, nc:ni]
    fcc, fvv = fockacc + fockbcc, fockavv + fockbvv
    vresp = mf.gen_response(mo_coeff, mo_occ, hermi=1)
    z_matvecs = 0

    def matvec(x):
        nonlocal z_matvecs
        z_matvecs += 1
        xvc = x[:nv*nc].reshape(nv, nc)
        xvo = x[nv*nc:nv*nc+nv*no].reshape(nv, no)
        xoc = x[nv*nc+nv*no:].reshape(no, nc)
        xa = xp.hstack((xvc, xvo))
        xb = xp.vstack((xoc, xvc))
        dm1 = xp.stack((orbv_a @ xa @ orbo_a.T, orbv_b @ xb @ orbo_b.T))
        v1 = vresp((dm1 + dm1.swapaxes(-1, -2)) * .5)
        v1a = orbv_a.T @ v1[0] @ orbo_a
        v1b = orbv_b.T @ v1[1] @ orbo_b
        # VC 同时作用于两自旋，VO 只作用于 α，OC 只作用于 β。
        fvc = (xvc @ fcc - fvv @ xvc - fockbvo @ xoc + xvo @ fockaoc
               - 2 * (v1a[:, :nc] + v1b[no:]))
        fvo = (xvo @ fockaoo - fockavv @ xvo - fockbvc @ xoc.T
               + xvc @ fockaoc.T - 2 * v1a[:, nc:])
        foc = (xoc @ fockbcc - fockboo @ xoc - fockbvo.T @ xvc
               + xvo.T @ fockavc - 2 * v1b[:no])
        return xp.hstack((fvc.ravel(), fvo.ravel(), foc.ravel()))

    if is_gpu_mf(mf):
        from cupyx.scipy.sparse.linalg import LinearOperator, gmres
    else:
        from scipy.sparse.linalg import LinearOperator, gmres

    # Fock-diagonal preconditioner
    dvc = xp.diag(fcc)[None, :] - xp.diag(fvv)[:, None]
    dvo = xp.diag(fockaoo)[None, :] - xp.diag(fockavv)[:, None]
    doc = xp.diag(fockbcc)[None, :] - xp.diag(fockboo)[:, None]
    diagonal = xp.hstack((dvc.ravel(), dvo.ravel(), doc.ravel()))
    floor = 1e-8
    diagonal = xp.where(
        xp.abs(diagonal) < floor,
        xp.where(diagonal < 0, -floor, floor),
        diagonal
    )
    inv_diagonal = 1.0 / diagonal

    operator = LinearOperator((w.size, w.size), matvec=matvec, dtype=w.dtype)
    precond = LinearOperator(
        operator.shape,
        matvec=lambda x: inv_diagonal * x.ravel(),
        dtype=w.dtype,
    )
    z_callbacks = 0

    def count_z_iteration(_):
        nonlocal z_callbacks
        z_callbacks += 1

    if is_gpu_mf(mf):
        # CuPy calls the x callback at every residual check, including the
        # initial/final check. Subtract these matvecs to count Arnoldi steps.
        z, info = gmres(operator, w, M=precond, tol=td.cphf_conv_tol,
                        maxiter=td.cphf_max_cycle,
                        callback=count_z_iteration, callback_type='x')
        z_iterations = z_matvecs - z_callbacks
    else:
        # Explicit pr_norm preserves maxiter's restart-cycle meaning in SciPy.
        z, info = gmres(operator, w, M=precond, rtol=td.cphf_conv_tol,
                        maxiter=td.cphf_max_cycle,
                        callback=count_z_iteration, callback_type='pr_norm')
        z_iterations = z_callbacks
    log.info("Z-vector iterations (GMRES inner): %d; matvec calls: %d",
             z_iterations, z_matvecs)
    if info != 0:
        raise RuntimeError(f"Z-vector GMRES failed: info={info}")
    return z, vresp


def roks_gradient_z(td, w, mo_coeff, mo_occ, fockamo, fockbmo, nc, no, log, *, joint):
    """联合方程与梯度的投影符号相反。直接复用逐项验残差时的 AO 响应。"""
    xp = array_module(td.base._scf)
    ni = nc + no
    nv = mo_coeff.shape[-1] - ni
    if joint:
        z, veff = yield -w
    else:
        z, vresp = _roks_solve(td, w, mo_coeff, mo_occ, fockamo, fockbmo, nc, no, log)
    vc, vo, oc = xp.split(z, [nv * nc, nv * ni])
    vc = vc.reshape(nv, nc)
    za = xp.hstack((vc, vo.reshape(nv, no)))
    zb = xp.vstack((oc.reshape(no, nc), vc))
    dm = xp.stack((mo_coeff[0, :, ni:] @ za @ mo_coeff[0, :, :ni].T,
                   mo_coeff[1, :, nc:] @ zb @ mo_coeff[1, :, :nc].T))
    if not joint:
        veff = vresp((dm + dm.swapaxes(-1, -2)) * .5)
    return za, zb, dm, veff


def uks_gradient_z(td, wa, wb, log, *, joint, spin_flip):
    """UKS 分别展开两个 VO 块。SF 梯度内部以 Z/2 回代，联合方程使用完整 Z。"""
    mf = td.base._scf
    xp = array_module(mf)
    ca, cb = mf.mo_coeff
    ia, ib = wa.shape[1], wb.shape[1]

    def density(za, zb):
        return xp.stack((ca[:, ia:] @ za @ ca[:, :ia].T, cb[:, ib:] @ zb @ cb[:, :ib].T))

    scale = 2 if spin_flip else 1
    if joint:
        z, veff = yield -scale * xp.hstack((wa.ravel(), wb.ravel()))
        za = z[:wa.size].reshape(wa.shape) / scale
        zb = z[wa.size:].reshape(wb.shape) / scale
    else:
        vresp = mf.gen_response(hermi=1)
        iterations = 0

        def fvind(x):
            nonlocal iterations
            iterations += 1
            dm = density(x[0, :wa.size].reshape(wa.shape), x[0, wa.size:].reshape(wb.shape))
            v = vresp(dm + dm.swapaxes(-1, -2))
            va = ca[:, ia:].T @ v[0] @ ca[:, :ia]
            vb = cb[:, ib:].T @ v[1] @ cb[:, :ib]
            return xp.hstack((va.ravel(), vb.ravel()))

        za, zb = ucphf_module(mf).solve(
            fvind, mf.mo_energy, mf.mo_occ, (wa, wb),
            max_cycle=td.cphf_max_cycle, tol=td.cphf_conv_tol)[0]
        log.info("Z-vector iterations (UCPHF Krylov): %d", iterations)
    dm = density(za, zb)
    if not joint:
        veff = vresp((dm + dm.swapaxes(-1, -2)) * (.5 * scale))
    return za, zb, dm, veff
