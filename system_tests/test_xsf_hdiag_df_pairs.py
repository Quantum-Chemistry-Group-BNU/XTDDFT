"""Check packed Gamma-point DF J diagonals against the response path."""

from types import SimpleNamespace
from importlib import import_module
import unittest
from unittest.mock import patch

import numpy as np

xsf = import_module("XTDDFT.XTDDFT.xsf_tda_down")


def check_df_j_diagonal(layout):
    # O and V are orthogonal combinations of AO 0 and 2. Their off-diagonal
    # pair contributions cancel; neither stored orientation does on its own.
    r = np.sqrt(0.5)
    coeff = np.array([[0, r, r], [1, 0, 0], [0, r, -r]])
    factors = np.array([
        [[1.0, 0.2, 0.9], [0.2, 0.5, 0.4], [0.9, 0.4, 0.8]],
        [[0.1, 0.3, 0.5], [0.3, 0.7, 0.2], [0.5, 0.2, 0.6]],
    ])
    negative = factors[1:2] * 0.2
    signed = layout == "gamma-signed"
    if layout == "gamma-full":
        df = SimpleNamespace(_cderi={0: factors.reshape(2, -1)})
    else:
        row, col = np.tril_indices(3)
        if layout != "molecular-packed":
            # Sparse, shuffled pair map; the omitted pair is zero in native J.
            take = np.array([3, 0, 5, 2, 1])
            factors[:, 1, 2] = factors[:, 2, 1] = 0.0
            negative[:, 1, 2] = negative[:, 2, 1] = 0.0
            row, col = row[take], col[take]
            df = SimpleNamespace(
                _cderi={0: factors[:, row, col]},
                _cderi_idx=(3 * row + col, np.flatnonzero(row == col)),
            )
            if signed:
                df._cderip = {0: negative[:, row, col]}
        else:
            df = SimpleNamespace(_cderi=factors[:, row, col])

    def reference_j(mf, dm, hermi):
        assert hermi == 0

        def contract(f):
            rho = np.einsum("Lpq,xpq->xL", f, dm)
            return np.einsum("Lpq,xL->xpq", f, rho)

        positive_j = contract(factors)
        return positive_j - contract(negative) if signed else positive_j

    td = xsf.XSF_TDA_down.__new__(xsf.XSF_TDA_down)
    td.mf = SimpleNamespace(
        with_df=df,
        cell=None if layout == "molecular-packed" else SimpleNamespace(dimension=2 if layout in ("gamma-signed", "gamma-2d-unsigned") else 3),
    )
    td.nc, td.no, td.nv = 1, 1, 1
    td.mo_coeff = np.stack([coeff, coeff])
    td.occidx_a = np.array([0, 1])
    td.viridx_b = np.array([1, 2])
    td.delta_a_diag_method = "response"
    with patch.object(xsf, "_get_j", reference_j):
        expected = td._response_j_diagonals(batch_size=1)
    td.delta_a_diag_method = "df"
    td.delta_a_diag_df_aux_batch_size = 1
    actual = td._response_j_diagonals(batch_size=1)
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)


class TestDFPairDiagonals(unittest.TestCase):
    def test_matches_response(self):
        for layout in ("gamma-packed", "gamma-full", "gamma-signed", "gamma-2d-unsigned", "molecular-packed"):
            with self.subTest(layout=layout):
                check_df_j_diagonal(layout)


if __name__ == "__main__":
    unittest.main()
