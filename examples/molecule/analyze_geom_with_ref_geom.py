# Overlay optimized geometry (red) on the supplement (blue) and label RMSE.
# Residual after Kabsch is multiplied by diff_scale so the two skeletons can be
# seen apart; the printed RMSE is the true value, not the scaled one.
import csv
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path

from matplotlib.lines import Line2D

# ===== parameters =====
method = "xsf"          # usf, xsf
kernel = "alda0"        # alda0, mcol
xc = "b3lyp"            # b3lyp, bhandhlyp
show_h = False
diff_scale = 1          # scale coordinate
# None = all 11 molecules, both states.  Or e.g. [("m-xylene", "singlet")]
panels = None
GEOM_DIR = Path("/Users/whope/Workplace/xtddft/result/cheol11/cheol11_opt_geoms/USF_XSF")
GEOM_DIR_REF = Path("/Users/whope/Workplace/xtddft/result/cheol11/cheol11_opt_geoms/reference")
# ======================

COV_RAD = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "S": 1.05, "P": 1.07}
REF_STEM = {
    "tmm_planar": "TMM_planar",
    "tmm_twist": "TMM_twisted",
    "alpha_2-dht": "alpha_2-DHT",
    "alpha_3-dht": "alpha_3-DHT",
    "alpha_4-dht": "alpha_4-DHT",
}
MOL_LABEL = {
    "m-xylene": "m-Xy",
    "2_7-NQ": "2,7-NQ",
    "tmm_planar": "TMM(A1)",
    "tmm_twist": "TMM(B2)",
    "alpha_2-dht": r"$\alpha$,2-DHT",
    "alpha_4-dht": r"$\alpha$,4-DHT",
    "alpha_3-dht": r"$\alpha$,3-DHT",
    "o-benzyne": "o-By",
    "m-benzyne": "m-By",
    "1_8-NQ": "1,8-NQ",
    "p-benzyne": "p-By",
}
MOL_ORDER = list(MOL_LABEL)

COLOR_REF = "#1f4e9e"
COLOR_OPT = "#d62728"


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    symbols, coords = [], []
    for line in lines[2:2 + n]:
        s, x, y, z = line.split()[:4]
        symbols.append(s)
        coords.append([float(x), float(y), float(z)])
    return symbols, np.asarray(coords)


def kabsch_rotate(P, Q):
    C = P.T @ Q
    u, _s, vt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    if d == 0:
        d = 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def align(P, Q):
    P_c = P - P.mean(axis=0)
    Q_c = Q - Q.mean(axis=0)
    R = kabsch_rotate(P_c, Q_c)
    P_a = P_c @ R.T
    rmse = float(np.sqrt(np.mean(np.sum((P_a - Q_c) ** 2, axis=1))))
    return P_a, Q_c, rmse


def bonds(symbols, coords):
    out = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            lim = 1.3 * (COV_RAD.get(symbols[i], 0.8) + COV_RAD.get(symbols[j], 0.8))
            if np.linalg.norm(coords[i] - coords[j]) < lim:
                out.append((i, j))
    return out


def ref_xyz(mol, state):
    if mol == "tmm_twist" and state == "triplet":
        return GEOM_DIR_REF / "TMM_planar_triplet.xyz"
    stem = REF_STEM.get(mol, mol)
    return GEOM_DIR_REF / f"{stem}_{state}.xyz"


def opt_xyz(mol, state):
    return GEOM_DIR / f"{method}_{kernel}_{xc}_{mol}_{state}.xyz"


def draw_overlay(ax, mol, state, row):
    symbols, P = read_xyz(opt_xyz(mol, state))
    symbols_r, Q = read_xyz(ref_xyz(mol, state))
    if symbols != symbols_r:
        raise ValueError(f"element order differs: {mol} {state}")
    P_a, Q_c, rmse_all = align(P, Q)
    heavy = np.array([s.upper() != "H" for s in symbols])
    _, _, rmse_heavy = align(P[heavy], Q[heavy])
    if row is not None:
        rmse_all = float(row["rmse_all_A"])
        rmse_heavy = float(row["rmse_heavy_A"])

    mask = np.ones(len(symbols), dtype=bool) if show_h else heavy
    origin = Q_c[heavy].mean(axis=0)
    _, _, vt = np.linalg.svd(Q_c[heavy] - origin, full_matrices=False)

    def xy(coords):
        return (coords - origin) @ vt[:2].T

    ref_xy = xy(Q_c)
    opt_xy = xy(Q_c + diff_scale * (P_a - Q_c))
    for i, j in bonds(symbols, Q):
        if not (mask[i] and mask[j]):
            continue
        ax.plot(
            [ref_xy[i, 0], ref_xy[j, 0]], [ref_xy[i, 1], ref_xy[j, 1]],
            color=COLOR_REF, lw=2.2, solid_capstyle="round", zorder=2,
        )
        ax.plot(
            [opt_xy[i, 0], opt_xy[j, 0]], [opt_xy[i, 1], opt_xy[j, 1]],
            color=COLOR_OPT, lw=1.8, solid_capstyle="round", zorder=3,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    title = f"{MOL_LABEL[mol]}  {state}"
    if row is not None and row["converged"] != "yes":
        title += "  *"
    ax.set_title(title, fontsize=12)
    label = f"RMSE {rmse_all:.3f} Å"
    if abs(rmse_all - rmse_heavy) > 0.002:
        label += f"\nskeleton {rmse_heavy:.3f} Å"
    ax.text(0.0, -0.02, label, transform=ax.transAxes, fontsize=12, va="top", ha="left")
    return rmse_all, rmse_heavy


by = {}
for r in csv.DictReader((GEOM_DIR / "rmse.csv").open(encoding="utf-8")):
    by[(r["method"], r["kernel"], r["xc"], r["molecule"], r["state"])] = r

if panels is None:
    panels = [(mol, state) for mol in MOL_ORDER for state in ("singlet", "triplet")]

n = len(panels)
ncols = 4 if n > 8 else (2 if n > 2 else max(n, 1))
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.3 * nrows))
axes = np.atleast_1d(axes).ravel()
for ax, (mol, state) in zip(axes, panels):
    draw_overlay(ax, mol, state, by.get((method, kernel, xc, mol, state)))
for ax in axes[n:]:
    ax.axis("off")

xc_label = "BHHLYP" if xc == "bhandhlyp" else xc.upper()
fig.legend(
    handles=[
        Line2D([0], [0], color=COLOR_REF, lw=2.2, label="supplement"),
        Line2D([0], [0], color=COLOR_OPT, lw=1.8, label="optimized"),
    ],
    loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02),
)
note = f"{method.upper()}  {kernel.upper()}  {xc_label}"
if diff_scale != 1:
    note += f"    displacement ×{diff_scale:g} (RMSE is unscaled)"
if not show_h:
    note += "    heavy-atom skeleton"
fig.suptitle(note, y=1.04, fontsize=14)
fig.tight_layout()
fig.savefig(f"./geom_overlay_{method}_{kernel}_{xc}.png")
fig.savefig(f"./geom_overlay_{method}_{kernel}_{xc}.pdf")
# plt.show()


