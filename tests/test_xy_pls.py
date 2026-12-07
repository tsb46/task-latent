"""Tests for the unregularized simultaneous XY-PLS estimator."""

import unittest

import numpy as np

from task_latent.model.xy_pls import XYPLSRegressor


def dense_xy_pls_reference(X, Y, q, u):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    xm = X.mean(axis=0)
    ym = Y.mean(axis=0)
    xc = X - xm
    yc = Y - ym

    xd = xc.copy()
    W = []
    for _ in range(q):
        C = xd.T @ yc
        left, _, _ = np.linalg.svd(C, full_matrices=False)
        w = left[:, 0]
        s = xd @ w
        l = xd.T @ s / (s @ s)
        xd = xd - np.outer(s, l)
        W.append(w)
    W = np.column_stack(W)

    yd = yc.copy()
    G = []
    for _ in range(u):
        C = yd.T @ xc
        left, _, _ = np.linalg.svd(C, full_matrices=False)
        g = left[:, 0]
        c = yd @ g
        h = yd.T @ c / (c @ c)
        yd = yd - np.outer(c, h)
        G.append(g)
    G = np.column_stack(G)

    T = xc @ W
    U = yc @ G
    A = np.linalg.lstsq(T, U, rcond=None)[0]
    B = W @ A @ G.T
    intercept = ym - xm @ B
    return W, G, A, B, intercept


class XYPLSTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20260302)
        n, p, r = 80, 7, 11
        self.X = rng.normal(size=(n, p))
        Zx = rng.normal(size=(n, 3))
        Zy = rng.normal(size=(n, 4))
        self.X = self.X + Zx @ rng.normal(size=(3, p))
        self.Y = Zx @ rng.normal(size=(3, r)) + Zy @ rng.normal(size=(4, r))
        self.Y += rng.normal(scale=0.05, size=(n, r))

    def test_shapes_reference_predictions_and_independent_deflation(self):
        q, u = 3, 5
        model = XYPLSRegressor(
            n_predictor_components=q,
            n_response_components=u,
        ).fit(self.X, self.Y)
        W, G, A, B, intercept = dense_xy_pls_reference(self.X, self.Y, q, u)

        self.assertEqual(model.W_.shape, (7, q))
        self.assertEqual(model.G_.shape, (11, u))
        self.assertEqual(model.A_.shape, (q, u))
        self.assertEqual(model.coef_.shape, (7, 11))
        np.testing.assert_allclose(model.coef_, W @ A @ G.T, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(model.intercept_, intercept, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            model.predict(self.X), self.X @ B + intercept, rtol=1e-5, atol=1e-5
        )

        independent = np.linalg.lstsq(
            (self.X - self.X.mean(axis=0)) @ model.W_,
            (self.Y - self.Y.mean(axis=0)) @ model.G_,
            rcond=None,
        )[0]
        np.testing.assert_allclose(model.A_, independent, rtol=1e-5, atol=1e-5)

    def test_invalid_and_degenerate_inputs(self):
        for kwargs in (
            {"n_predictor_components": 0, "n_response_components": 2},
            {"n_predictor_components": 8, "n_response_components": 2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                XYPLSRegressor(**kwargs).fit(self.X, self.Y)
        with self.assertRaises(TypeError):
            XYPLSRegressor(
                n_predictor_components=2,
                n_response_components=False,
            ).fit(self.X, self.Y)

        legacy = XYPLSRegressor(q=2, u=3).fit(self.X, self.Y)
        self.assertEqual(legacy.n_predictor_components, 2)
        self.assertEqual(legacy.n_response_components, 3)

        constant = np.ones((20, 2))
        with self.assertRaises(ValueError):
            XYPLSRegressor(
                n_predictor_components=1,
                n_response_components=1,
            ).fit(constant, np.ones((20, 3)))

    def test_score_detailed_includes_intercept(self):
        model = XYPLSRegressor(
            n_predictor_components=2,
            n_response_components=3,
        ).fit(self.X, self.Y)
        scores = model.score_detailed(self.X, self.Y, voxel_chunk_size=4)
        predicted = model.predict(self.X)
        ss_res = np.sum((self.Y - predicted) ** 2, axis=0)
        ss_tot = np.sum((self.Y - self.Y.mean(axis=0)) ** 2, axis=0)
        expected = 1.0 - ss_res / ss_tot
        np.testing.assert_allclose(scores["r2_voxel"], expected)


if __name__ == "__main__":
    unittest.main()
