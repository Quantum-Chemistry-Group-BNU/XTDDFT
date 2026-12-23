"""单态与联合梯度共用的 Z 右端、轨道分块和回代。"""

from ._backend import array_module


def roks_gradient_z(td, w, mo_coeff, mo_occ, fockamo, fockbmo, nc, no, log, *, joint):
    """联合方程与梯度的投影符号相反。直接复用逐项验残差时的 AO 响应。"""
    mf = td.base._scf
    xp = array_module(mf)
    ni = nc + no
    nv = mo_coeff.shape[-1] - ni
    if joint:
        z, veff = yield -w
    else:
        from ...utils.nac_tools import _roks_multipliers

        response = mf.gen_response(mo_coeff, mo_occ, hermi=1)
        z, veff = _roks_multipliers(-w, mo_coeff[0], mo_occ, xp.stack((fockamo, fockbmo)),
                                    response, nc, no, mf=mf, gradient=td)
    vc, vo, oc = xp.split(z, [nv * nc, nv * ni])
    vc = vc.reshape(nv, nc)
    za = xp.hstack((vc, vo.reshape(nv, no)))
    zb = xp.vstack((oc.reshape(no, nc), vc))
    dm = xp.stack((mo_coeff[0, :, ni:] @ za @ mo_coeff[0, :, :ni].T,
                   mo_coeff[1, :, nc:] @ zb @ mo_coeff[1, :, :nc].T))
    return za, zb, dm, veff


def uks_gradient_z(td, wa, wb, log, *, joint, spin_flip):
    """UKS 分别展开两个 VO 块。SF 梯度内部以 Z/2 回代，联合方程使用完整 Z。"""
    mf = td.base._scf
    xp = array_module(mf)
    ca, cb = mf.mo_coeff
    ia, ib = wa.shape[1], wb.shape[1]

    scale = 2 if spin_flip else 1
    rhs = -scale * xp.hstack((wa.ravel(), wb.ravel()))
    if joint:
        z, veff = yield rhs
    else:
        from ...utils.nac_tools import _uks_multipliers

        blocks = [xp.ix_(xp.arange(n, c.shape[1]), xp.arange(n)) for n, c in ((ia, ca), (ib, cb))]
        fock = xp.stack([xp.diag(e) for e in mf.mo_energy])
        z, veff = _uks_multipliers(rhs, xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_occ), fock,
                                   mf.gen_response(hermi=1), blocks, mf=mf, gradient=td)
    za = z[:wa.size].reshape(wa.shape) / scale
    zb = z[wa.size:].reshape(wb.shape) / scale
    dm = xp.stack((ca[:, ia:] @ za @ ca[:, :ia].T, cb[:, ib:] @ zb @ cb[:, :ib].T))
    return za, zb, dm, veff
