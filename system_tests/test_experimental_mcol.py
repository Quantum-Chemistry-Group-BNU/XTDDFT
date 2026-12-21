"""Checks for the opt-in fixed-size GGA spin quadrature."""

import numpy as np
import pytest
from pyscf.dft import numint2c

from XTDDFT.experiment.adaptive_mcol import eval_xc_eff_sf, spin_grid
from XTDDFT.utils.hxc_part import mcfun_eval_xc_adapter_sf


@pytest.mark.parametrize("paired", [True, False])
def test_spin_grid_moments(paired):
    # Vacuum, identical channels, interior minimum, and a density cutoff.
    a = np.array([[0, 0], [1, 2], [1, -1], [.1, 1]])
    b = np.array([[0, 0], [1, 2], [.2, 3], [0, 0]])
    t, w = spin_grid(a, b, paired=paired)
    assert t.shape == w.shape == (4, 1120)
    x = 2*t if paired else t
    assert np.all((0 <= x) & (x <= 1)) and np.all(w >= 0)
    for k in range(32):
        np.testing.assert_allclose((w*x**k).sum(axis=1), 1/(k+1), atol=1e-14, rtol=0)


def test_mcol_matches_ordinary_rule_and_spin_flip():
    ni = numint2c.NumInt2C()
    ni.collinear = "mcol"
    ni.collinear_samples = 64
    rho = np.array([[.8, .1, .04, -.05], [.2, .02, -.03, .04]])
    flip = rho * np.array([[1], [-1]])
    batch = np.stack([rho, flip, np.zeros_like(rho)], axis=-1)
    ref = mcfun_eval_xc_adapter_sf(ni, "BLYP")("BLYP", batch, deriv=3)
    f, k = eval_xc_eff_sf("BLYP", batch, block_size=2)[2:]
    np.testing.assert_allclose(f, ref[2], atol=1e-12, rtol=1e-11)
    np.testing.assert_allclose(k, ref[3], atol=1e-12, rtol=1e-11)
    np.testing.assert_allclose(f[..., 0], f[..., 1], atol=1e-13)
    np.testing.assert_allclose(k[:, :, 1, :, 0], -k[:, :, 1, :, 1], atol=1e-13)


def test_kxc_directional_derivative():
    rho = np.array([[.8, .1, .04, -.05], [-.2, .02, -.03, .04]])[..., None]
    direction = np.array([[.07, .04, -.02, .01], [.11, -.03, .02, .05]])[..., None]
    k = eval_xc_eff_sf("BLYP", rho)[3]
    step = 1e-5
    plus, minus = [eval_xc_eff_sf("BLYP", rho + s*step*direction, deriv=2)[2]
                   for s in (1, -1)]
    np.testing.assert_allclose((plus-minus)/(2*step),
                               np.einsum("ijskg,skg->ijg", k, direction),
                               atol=1e-9, rtol=1e-6)


def test_bh_endpoint():
    # BH at 14.2 bohr, r_perp=2.529, z=17.699. Independent segmented
    # B88+LYP GL32 reference in (density, radial, axial) coordinates.
    a = [7.8808239742949067e-5, -8.3361697974072734e-5, 0, -1.1528913160480584e-4]
    b = [6.1482193588469545e-11, 1.6442256949914176e-11, 0, 2.2317851794292277e-11]
    da = [1.0553611195354936e-4, -1.2197385454049814e-4, 0, -1.3848181850623418e-4]
    db = [-9.1545456245862244e-11, 8.0779507440132229e-12, 0, 6.3681748304802124e-12]

    def tm(x, y):
        return np.stack([np.add(x, y), np.subtract(x, y)])[..., None]

    f, k = eval_xc_eff_sf("BLYP", tm(a, b))[2:]
    indices = np.ix_([0, 1, 3], [0, 1, 3])
    np.testing.assert_allclose(2*f[..., 0][indices], [
        [909.861263, 443.413466, 614.295978],
        [443.413466, -2688.962830, 1982.011314],
        [614.295978, 1982.011314, -1377.768177],
    ], rtol=1e-6)
    df = np.einsum("ijskg,skg->ij", k, tm(da, db))
    np.testing.assert_allclose(2*df[indices], [
        [-1064.905900, -385.776348, -699.082543],
        [-385.776348, 3073.124331, -1673.738486],
        [-699.082543, -1673.738486, 860.306582],
    ], rtol=1e-6)
