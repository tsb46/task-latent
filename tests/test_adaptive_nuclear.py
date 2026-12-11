"""Numerical regression tests for the spatial subspace estimator."""

import unittest

import numpy as np

from task_latent.model.subspace_regression import SubspaceRegressor


class SubspaceNumericalTests(unittest.TestCase):
    def test_identity_design_has_closed_form_complement_shrinkage(self):
        x = np.eye(3)
        y = np.diag([5.0, 2.0, 0.2])
        q = np.array([[1.0], [1.0], [0.0]]) / np.sqrt(2.0)
        alpha = 3.0
        projector = q @ q.T

        model = SubspaceRegressor(q, alpha=alpha).fit(x, y)

        expected_in = y @ projector
        expected_out = y @ (np.eye(3) - projector) / (1.0 + alpha)
        np.testing.assert_allclose(model.coef_in_, expected_in, atol=1e-14)
        np.testing.assert_allclose(model.coef_out_, expected_out, atol=1e-14)
        np.testing.assert_allclose(model.coef_, expected_in + expected_out, atol=1e-14)
        np.testing.assert_allclose(
            model.predict(x), expected_in + expected_out, atol=1e-14
        )

    def test_rotating_basis_does_not_change_fitted_subspace(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8, 3))
        y = rng.normal(size=(8, 4))
        q = np.linalg.qr(rng.normal(size=(4, 2)))[0]
        rotation = np.array([[0.6, -0.8], [0.8, 0.6]])

        for kind in ("regularized", "restricted", "ols"):
            with self.subTest(kind=kind):
                original = SubspaceRegressor(q, alpha=1.5, model=kind).fit(x, y)
                rotated = SubspaceRegressor(q @ rotation, alpha=1.5, model=kind).fit(
                    x, y
                )
                np.testing.assert_allclose(
                    rotated.coef_in_, original.coef_in_, atol=1e-14
                )
                np.testing.assert_allclose(
                    rotated.coef_out_, original.coef_out_, atol=1e-14
                )
                np.testing.assert_allclose(
                    rotated.predict(x), original.predict(x), atol=1e-14
                )


if __name__ == "__main__":
    unittest.main()
