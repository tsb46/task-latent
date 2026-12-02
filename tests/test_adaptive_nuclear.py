"""Tests for adaptive prediction-space nuclear-norm regression."""

import unittest

import numpy as np

from task_latent.model.nn_regression import AdaptiveNuclearNormRegressor


class AdaptiveNuclearNormRegressorTests(unittest.TestCase):
    def test_identity_design_matches_adaptive_threshold_formula(self):
        X = np.eye(3)
        Y = np.diag([5.0, 2.0, 0.2])
        model = AdaptiveNuclearNormRegressor(
            lambda_nuclear=0.5,
            lambda_l2=1.0,
            gamma=1.0,
            weight_epsilon=1e-6,
            verbose=2,
        ).fit(X, Y)

        expected_weights = np.array([1.0, 2.5, 25.0])
        expected_singular_values = np.array([2.25, 0.375, 0.0])
        np.testing.assert_allclose(model.adaptive_weights_, expected_weights)
        np.testing.assert_allclose(model.prediction_s_, expected_singular_values)
        np.testing.assert_allclose(model.coef_, np.diag(expected_singular_values))
        np.testing.assert_allclose(model.predict(X), X @ model.coef_)
        np.testing.assert_allclose(model.predict(X, reduced=True), model.predict(X))
        self.assertEqual(model.U_.shape, (3, 2))
        self.assertEqual(model.s_.shape, (2,))
        self.assertEqual(model.Vt_.shape, (2, 3))
        np.testing.assert_allclose(
            model.U_ @ np.diag(model.s_) @ model.Vt_, model.coef_
        )
        self.assertTrue(np.isfinite(model.score(X, Y)))
        detailed = model.score_detailed(X, Y, voxel_chunk_size=2)
        self.assertEqual(detailed["r2_voxel"].shape, (3,))
        self.assertEqual(model.get_rank(), 2)
        self.assertEqual(model.n_iter_, 1)
        self.assertTrue(model.converged_)
        self.assertTrue(np.isfinite(model.objective_))

    def test_gamma_zero_is_uniform_prediction_space_shrinkage(self):
        X = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [2.0, -1.0]])
        Y = np.arange(12.0).reshape(4, 3) / 3
        lambda_nuclear = 0.2
        lambda_l2 = 0.7
        model = AdaptiveNuclearNormRegressor(
            lambda_nuclear=lambda_nuclear,
            lambda_l2=lambda_l2,
            gamma=0,
        ).fit(X, Y)

        Ux, sx, _ = np.linalg.svd(X, full_matrices=False)
        rank = np.linalg.matrix_rank(X)
        Q = Ux[:, :rank]
        projected = Q.T @ Y
        Uy, pilot_s, Vty = np.linalg.svd(projected, full_matrices=False)
        expected_s = np.maximum(pilot_s - lambda_nuclear, 0) / (1 + lambda_l2)
        expected_prediction = Q @ ((Uy * expected_s) @ Vty)
        np.testing.assert_allclose(model.adaptive_weights_, np.ones_like(pilot_s))
        np.testing.assert_allclose(model.predict(X), expected_prediction, atol=1e-10)

    def test_rank_deficient_design_uses_minimum_norm_coefficients(self):
        X = np.array(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0], [-1.0, 2.0, 1.0]]
        )
        Y = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 1.5], [-2.0, 0.0]])
        model = AdaptiveNuclearNormRegressor(
            lambda_nuclear=0.0, lambda_l2=0.0, gamma=0
        ).fit(X, Y)

        expected_prediction = X @ np.linalg.pinv(X) @ Y
        expected_coef = np.linalg.pinv(X) @ expected_prediction
        np.testing.assert_allclose(model.predict(X), expected_prediction, atol=1e-10)
        np.testing.assert_allclose(model.coef_, expected_coef, atol=1e-10)
        np.testing.assert_allclose(model.predict(X, reduced=True), expected_prediction)
        self.assertLess(
            np.linalg.norm(model.coef_[0] + model.coef_[1] - model.coef_[2]), 1e-10
        )

    def test_zero_design_and_invalid_options(self):
        X = np.zeros((4, 2))
        Y = np.ones((4, 3))
        model = AdaptiveNuclearNormRegressor().fit(X, Y)
        np.testing.assert_array_equal(model.coef_, np.zeros((2, 3)))
        np.testing.assert_array_equal(model.predict(X), np.zeros_like(Y))
        self.assertEqual(model.get_rank(), 0)
        self.assertEqual(model.get_effective_rank(), 0.0)

        for options in (
            {"gamma": -1},
            {"lambda_l2": np.inf},
            {"weight_epsilon": 0},
            {"rank_k": 0},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                AdaptiveNuclearNormRegressor(**options).fit(np.eye(2), np.eye(2))

        with self.assertRaises(ValueError):
            AdaptiveNuclearNormRegressor().fit(
                np.eye(2), np.eye(2), smoothness_matrix=np.eye(2)
            )


if __name__ == "__main__":
    unittest.main()
