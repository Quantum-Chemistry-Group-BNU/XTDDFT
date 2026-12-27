"""分子 SOCSI 的复数自旋轨道耦合矩阵元核导数，单位 Ha/bohr。"""

from copy import copy
from numbers import Integral

from scipy.linalg import eigh

from ....utils.ad_tools import check_residual, transpose
from ....utils.backend import asarray, asnumpy, contract, xp
from ....utils.unit import BDF_c
from ...soc.si_driver import SI_driver
from ...soc.x2c_somf import _x2c_basis_and_contraction, get_wso
from .ground import Ground
from .properties import Derivatives
from .soc_integrals import one_electron, somf_integrals


def _operator(soc, ref, program):
    """Vso 与 ∂Vso，先在解收缩基组内求导，再投影回原基组。"""
    c = BDF_c if soc.c is None else soc.c
    mol, cc = _x2c_basis_and_contraction(getattr(soc.mf, "with_x2c", None), soc.mol)
    cc = xp.asarray(cc)
    x, rp, dx, dr, dw = map(xp.asarray, one_electron(mol, c, soc.iop))
    args = (xp.asarray(get_wso(mol)), x, rp)
    if soc.include_mf2e:
        k, dk = somf_integrals(mol, soc.use_1c)
        args += (cc @ (0.5 * ref.d.sum(0)) @ cc.T, k)
        dm = cc @ (0.5 * ref.d1.sum(1)) @ cc.T
    if program is None:
        from .program import compile_soc

        program = compile_soc(soc)
    v = (0.25 / c**2) * cc.T @ program.value(*args)[0] @ cc
    check_residual(v - asarray(soc.Vso), 1e-10, "SOC operator reconstruction")
    deriv = xp.empty((ref.p, *v.shape))
    for a in range(ref.p):
        ds = (dw[a], dx[a], dr[a])
        if soc.include_mf2e:
            ds += (dm[a], dk(a))
        deriv[a] = (0.25 / c**2) * cc.T @ program.first(*args, *ds)[0] @ cc
    check_residual(deriv + transpose(deriv), 1e-10, "SOC derivative antisymmetry")
    return v, deriv


class _SIResponse(SI_driver):
    """复用原 SI 自旋因子及三线性收缩，只将一个输入替换为切向量。"""

    def make_hso_local(self, SL, SR, L, R):
        h, code = super().make_hso_local(SL, SR, L, R)
        if L[0] != "|GS>":
            dl = (L[0], (L[1][0], self.dv[L[0]]))
            h += self.base.make_hso_local(SL, SR, dl, R)[0]
        if R[0] != "|GS>":
            dr = (R[0], (R[1][0], self.dv[R[0]].T))
            h += self.base.make_hso_local(SL, SR, L, dr)[0]
        return h, code


def _dipole_blocks(responses, ref):
    """与 SOCSI._collect_tdm_blocks 相同的分区，仅更换各矩阵元的导数。"""
    blocks = {}
    for name, key in (("xsf", "sm"), ("xtda", "so"), ("sf", "sp")):
        if name not in responses:
            continue
        r = responses[name]
        n = r.count
        block = xp.empty((ref.p, n, n, 3))
        for i in range(n):
            for j in range(i, n):
                g = r.transition_dipole(i + 1, j + 1)[1].reshape(-1, 3)
                block[:, i, j] = block[:, j, i] = g
        blocks[key] = block
        if key == "so":
            blocks["gs_so"] = xp.stack(
                [r.transition_dipole(0, i + 1)[1].reshape(-1, 3) for i in range(n)], axis=1
            )
    dr = ref.dipole_integrals[1]
    return blocks, contract("si,askii->ak", ref.occ, dr)


class SOCGradient:
    """以收敛的 SOCSI 为输入。gradient[A,x,I,J] = ∂Hso[I,J]/∂R[A,x]。

    复用分区求解结果时，responses 按 xsf、xtda、sf 名称索引。
    Hso 为对角化前的裸耦合，根相位、M 分量顺序与原 SI_driver 保持一致。
    """

    def __init__(self, soc, *, responses=None, program=None, grid_response=None):
        if not hasattr(soc, "mysi") or not hasattr(soc.mysi, "hso"):
            raise RuntimeError("Run SOCSI.kernel() first")
        sections = {key: getattr(soc, key) for key in ("xsf", "xtda", "sf")}
        counts = [0 if td is None else len(td.e) for td in sections.values()]
        self.responses = {}
        supplied = [r.ground for r in (responses or {}).values() if r is not None]
        ref = supplied[0] if supplied else None
        if grid_response is None:
            grid_response = ref.grid_response if supplied else False
        if any(g.grid_response != grid_response or g.mf is not soc.mf for g in supplied):
            raise ValueError("All SOC sections must use the same SCF and grid response")
        tangent = copy(soc)
        for name, td in sections.items():
            if td is None:
                continue
            response = (responses or {}).get(name)
            if response is None:
                response = Derivatives(td, len(td.e), ground=ref, order=1, grid_response=grid_response)
            if response.td is not td or response.roots != tuple(range(1, len(td.e) + 1)):
                raise ValueError("Expected all roots in the original SOCSI order")
            if not hasattr(response, "dv"):
                raise ValueError("SOC derivatives require CP-TDA amplitudes")
            self.responses[name] = response
            ref = response.ground
            part = copy(td)
            part.v, part.e = response.v, response.omega
            setattr(tangent, name, part)
        if ref is None:
            ref = Ground(soc, 1, grid_response=grid_response)
        v, self.dVso = _operator(soc, ref, program)
        c, dc = ref.c[0], ref.c1[:, 0, None]
        check_residual(c.T @ v @ c - asarray(soc.Vso_mo), 1e-10, "SOC MO ordering")
        self.dVso_mo = transpose(dc) @ v @ c + c.T @ self.dVso @ c + c.T @ v @ dc
        states = tangent._collect_states(*counts)
        driver = _SIResponse(soc.mf, soc.S, soc.Vso_mo, soc.ngs, states, backend=soc.backend)
        driver.base = soc.mysi
        if any(r.refined for r in self.responses.values()):
            blocks = tangent._collect_tdm_blocks(*counts) if soc.cal_osc else None
            driver.base = SI_driver(
                soc.mf,
                soc.S,
                soc.Vso_mo,
                soc.ngs,
                states,
                cal_osc=soc.cal_osc,
                tdm_blocks=blocks,
                backend=soc.backend,
            )
            driver.base.make_heff()
            eso, vso = eigh(asnumpy(driver.base.heff), driver="evd")
        else:
            eso, vso = soc.eso, soc.vso
        self.eso, self.vso = asarray(eso), asarray(vso)
        self.hso = asarray(driver.base.hso)
        if soc.cal_osc:
            self.dipoles = asarray(driver.base.dm)
            blocks, ground = _dipole_blocks(self.responses, ref)
            driver.cal_osc = True
        rows, energies, dipoles = [], [], []
        for a in range(ref.p):
            for name, response in self.responses.items():
                part = getattr(tangent, name)
                part.v, part.e = response.dv[a], response.dw[:, a]
            ds = tangent._collect_states(*counts)
            driver.dv = {key: soc.xp.stack([x for _, x in block]) for key, block in ds.items() if block}
            # SI 依照分区、M、根的顺序展开激发能导数。
            for key, block in ds.items():
                driver.states[key] = [(de, t) for (de, _), (_, t) in zip(block, states[key])]
            driver.hm = driver.cal_hm(soc._asarray(self.dVso_mo[a]))
            if soc.cal_osc:
                driver.mu_nuc = soc._asarray(ground[a])
                for key, value in blocks.items():
                    setattr(driver, "_tdm_" + key, soc._asarray(value[a]))
            driver.make_heff()
            rows.append(asarray(driver.hso))
            energies.append(asarray(driver.Omega.diagonal()))
            if soc.cal_osc:
                dipoles.append(asarray(driver.dm))
        self.gradient = xp.stack(rows).reshape(-1, 3, *self.hso.shape)
        check_residual(self.gradient - transpose(self.gradient).conj(), 1e-11, "SOC derivative Hermiticity")
        self.domega = xp.stack(energies).reshape(-1, 3, len(self.hso))
        if soc.cal_osc:
            self.dipole_gradient = xp.stack(dipoles).reshape(-1, 3, *self.dipoles.shape)

    def _state(self, i):
        """SI 系数基中取平行输运规范 V_i† dV_i=0。"""
        if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(self.eso):
            raise ValueError("Use a zero-based SOC eigenstate index")
        vi = self.vso[:, i]
        others = xp.arange(len(vi)) != i
        gap = self.eso[i] - self.eso[others]
        if gap.size and float(abs(gap).min()) < 1e-7:
            raise ValueError("SOC eigenstate is not isolated (gap below 1e-7 Ha)")
        v = self.vso[:, others]
        rhs = self.gradient @ vi + self.domega * vi
        return vi, ((rhs @ v.conj()) / gap) @ v.T

    def transition_dipole(self, i, j):
        """SOC 混合本征态间的复偶极及其导数。i,j 从 0 开始，按 SOC 能量升序。"""
        if not hasattr(self, "dipoles"):
            raise ValueError("SOC transition dipoles require SOCSI(cal_osc=True)")
        left, dl = self._state(i)
        right, dr = self._state(j)
        mu = self.dipoles
        value = contract("i,ijx,j->x", left.conj(), mu, right)
        grad = contract("abi,ijx,j->abx", dl.conj(), mu, right)
        grad += contract("i,abijx,j->abx", left.conj(), self.dipole_gradient, right)
        grad += contract("i,ijx,abj->abx", left.conj(), mu, dr)
        return value, grad
