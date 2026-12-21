"""Tests for adaptive nuclear-norm regression with augmented coefficient L2."""

import unittest

import numpy as np

from task_latent.model.nn_regression import NuclearNormRegressor


def augmented(X, Y, lambda_l2):
    p = X.shape[1]
    X_aug = np.vstack([X, np.sqrt(lambda_l2) * np.eye(p)])
    Y_aug = np.vstack([Y, np.zeros((p, Y.shape[1]))])
    return X_aug, Y_aug


class AdaptiveNuclearTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(40, 6))
        self.Y = self.X @ rng.normal(size=(6, 2)) @ rng.normal(size=(2, 9))
        self.Y += 0.3 * rng.normal(size=self.Y.shape)

    def test_matches_augmented_adaptive_svt(self):
        l1, l2, gamma = 2.0, 0.7, 1.5
        model = NuclearNormRegressor(lambda_nuclear=l1, lambda_l2=l2, gamma=gamma).fit(
            self.X, self.Y
        )

        X_aug, Y_aug = augmented(self.X, self.Y, l2)
        Q, _ = np.linalg.qr(X_aug)
        U, d, Vt = np.linalg.svd(Q.T @ Y_aug, full_matrices=False)
        w = (d[0] / np.maximum(d, 1e-6 * d[0])) ** gamma
        s = np.maximum(d - l1 * w, 0)
        Z = Q @ ((U * s) @ Vt)
        expected = np.linalg.lstsq(X_aug, Z, rcond=None)[0]

        np.testing.assert_allclose(model.pilot_s_, d, atol=1e-9)
        np.testing.assert_allclose(model.prediction_s_, s, atol=1e-9)
        np.testing.assert_allclose(model.coef_, expected, atol=1e-8)

    def test_zero_nuclear_equals_coefficient_ridge(self):
        l2 = 1.3
        model = NuclearNormRegressor(lambda_nuclear=0, lambda_l2=l2).fit(self.X, self.Y)
        ridge = np.linalg.solve(self.X.T @ self.X + l2 * np.eye(6), self.X.T @ self.Y)
        np.testing.assert_allclose(model.coef_, ridge, atol=1e-9)

    def test_prediction_spectrum_is_of_stacked_matrix(self):
        l2 = 5.0
        model = NuclearNormRegressor(lambda_nuclear=0, lambda_l2=l2).fit(self.X, self.Y)
        k = model.prediction_s_.size
        stacked = np.vstack([self.X @ model.coef_, np.sqrt(l2) * model.coef_])
        np.testing.assert_allclose(
            np.linalg.svd(stacked, compute_uv=False)[:k],
            model.prediction_s_,
            atol=1e-8,
        )
        xb_only = np.linalg.svd(self.X @ model.coef_, compute_uv=False)[:k]
        self.assertFalse(np.allclose(xb_only, model.prediction_s_))

    def test_gamma_zero_uses_uniform_weights(self):
        model = NuclearNormRegressor(lambda_nuclear=1.0, lambda_l2=0.5, gamma=0).fit(
            self.X, self.Y
        )
        np.testing.assert_allclose(model.adaptive_weights_, 1.0)

    def test_objective_not_worse_than_perturbations(self):
        l1, l2 = 3.0, 0.4
        model = NuclearNormRegressor(lambda_nuclear=l1, lambda_l2=l2, gamma=1.0).fit(
            self.X, self.Y
        )
        w = model.adaptive_weights_

        def objective(B):
            s = np.linalg.svd(
                np.vstack([self.X @ B, np.sqrt(l2) * B]), compute_uv=False
            )[: w.size]
            return (
                0.5 * np.sum((self.Y - self.X @ B) ** 2)
                + 0.5 * l2 * np.sum(B**2)
                + l1 * np.dot(w, s)
            )

        rng = np.random.default_rng(1)
        best = objective(model.coef_)
        for _ in range(50):
            trial = model.coef_ + 1e-2 * rng.normal(size=model.coef_.shape)
            self.assertLessEqual(best, objective(trial) + 1e-9)

    def test_api_outputs_and_validation(self):
        model = NuclearNormRegressor(lambda_nuclear=1.0, lambda_l2=0.5, verbose=2).fit(
            self.X, self.Y
        )
        np.testing.assert_allclose(model.predict(self.X), self.X @ model.coef_)
        np.testing.assert_allclose(
            model.predict(self.X, reduced=True), model.predict(self.X), atol=1e-8
        )
        np.testing.assert_allclose(
            (model.U_ * model.s_) @ model.Vt_, model.coef_, atol=1e-8
        )
        active_s = model.prediction_s_[model.prediction_s_ > 0]
        np.testing.assert_allclose(
            (model.prediction_U_ * active_s) @ model.prediction_Vt_,
            self.X @ model.coef_,
            atol=1e-8,
        )
        self.assertTrue(np.isfinite(model.objective_))
        self.assertTrue(np.isfinite(model.score(self.X, self.Y)))
        detail = model.score_detailed(self.X, self.Y, voxel_chunk_size=4)
        self.assertEqual(detail["r2_voxel"].shape, (9,))

        for options in (
            {"gamma": -1},
            {"lambda_l2": np.inf},
            {"weight_epsilon": 0},
            {"rank_k": 0},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                NuclearNormRegressor(**options).fit(self.X, self.Y)
        with self.assertRaises(ValueError):
            NuclearNormRegressor().fit(self.X, self.Y, smoothness_matrix=np.eye(6))

    def test_zero_design_with_no_l2(self):
        model = NuclearNormRegressor(lambda_l2=0).fit(np.zeros((4, 2)), np.ones((4, 3)))
        np.testing.assert_array_equal(model.coef_, np.zeros((2, 3)))
        self.assertEqual(model.get_rank(), 0)


if __name__ == "__main__":
    unittest.main()
