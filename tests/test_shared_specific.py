"""Numerical and integration tests for shared-specific reduced-rank regression."""

import unittest

import numpy as np
import scipy.linalg
from scipy.optimize import approx_fprime

from task_latent.model.regression_diagnostics import (
    shared_specific_factor_diagnostics,
    shared_specific_sweep,
)
from task_latent.model.shared_specific_regression import SharedSpecificRegressor


class SharedSpecificTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.basis = np.array([[1.0, 0.0], [1.0, 0.7], [0.2, 1.0]])
        self.times = np.array([0.0, 0.8, 2.0])
        self.X = rng.normal(size=(28, 6))
        self.Y = self.X @ rng.normal(size=(6, 4)) + rng.normal(size=(28, 4)) * 0.1
        self.scales = np.array([0.7, 1.2, 2.0])
        self.pairs = [("task", "a"), ("task", "b"), ("task", "c")]

    def test_structured_penalty_gradient(self):
        rng = np.random.default_rng(7)
        model = SharedSpecificRegressor(
            2,
            1,
            lambda_shared=3,
            lambda_specific=0.8,
            balance_delta=0.03,
            sparse_epsilon=0.2,
        )
        grams = (
            model._basis_gram(self.basis, self.times)[None, :, :]
            / self.scales[:, None, None] ** 2
        )
        A = rng.normal(size=(6, 3))
        value, gradient = model._structured_penalty(A, grams)
        numeric = approx_fprime(
            A.ravel(),
            lambda a: model._structured_penalty(a.reshape(A.shape), grams)[0],
            epsilon=1e-6,
        )
        self.assertGreater(value, 0)
        np.testing.assert_allclose(
            gradient.ravel(), np.asarray(numeric), atol=1e-5, rtol=1e-5
        )
        zero_value, zero_gradient = model._structured_penalty(np.zeros_like(A), grams)
        self.assertEqual(zero_value, 0)
        np.testing.assert_array_equal(zero_gradient, np.zeros_like(A))

    def test_unpenalized_matches_closed_form_ridge_rrr(self):
        model = SharedSpecificRegressor(1, 1, lambda_l2=2, max_iter=30, tol=1e-7)
        model.fit(
            self.X,
            self.Y,
            basis=self.basis,
            times=self.times,
            condition_scales=self.scales,
        )
        Q = self.X.T @ self.X + 2 * np.eye(6)
        eig, U = np.linalg.eigh(Q)
        whitened = (U / np.sqrt(eig)) @ U.T @ (self.X.T @ self.Y)
        _, _, vt = scipy.linalg.svd(whitened, full_matrices=False)
        expected = np.linalg.solve(Q, self.X.T @ self.Y) @ vt[:2].T @ vt[:2]
        np.testing.assert_allclose(model.coef_, expected, atol=1e-7)
        np.testing.assert_allclose(
            model.spatial_maps_.T @ model.spatial_maps_, np.eye(2), atol=1e-10
        )
        np.testing.assert_allclose(
            (model.U_ * model.s_) @ model.Vt_, model.coef_, atol=1e-10
        )
        np.testing.assert_allclose(
            model.predict(self.X, reduced=True), model.predict(self.X), atol=1e-10
        )
        np.testing.assert_allclose(
            model.shared_coef_ + model.specific_coef_, model.coef_
        )
        self.assertTrue(model.converged_)
        self.assertTrue(np.all(np.diff(model.loss_history_) <= 1e-8))

    def test_constrained_factors_and_repeatability(self):
        kwargs = {
            "shared_rank": 1,
            "specific_rank": 1,
            "lambda_l2": 1,
            "lambda_shared": 8,
            "lambda_specific": 1,
            "n_starts": 3,
            "max_iter": 60,
            "random_state": 12,
        }
        a = SharedSpecificRegressor(**kwargs).fit(
            self.X,
            self.Y,
            basis=self.basis,
            times=self.times,
            condition_scales=self.scales,
        )
        b = SharedSpecificRegressor(**kwargs).fit(
            self.X,
            self.Y,
            basis=self.basis,
            times=self.times,
            condition_scales=self.scales,
        )
        np.testing.assert_allclose(a.coef_, b.coef_)
        self.assertEqual(len(a.start_results_), 3)
        self.assertTrue(np.all(np.diff(a.loss_history_) <= 1e-8))
        info = shared_specific_factor_diagnostics(a, self.pairs)
        self.assertEqual(info["factor_types"], ["shared", "specific"])
        self.assertEqual(info["curves"].shape, (2, 3, 3))
        weights = np.array([0.4, 1.0, 0.6])
        np.testing.assert_allclose(
            info["energy"],
            np.sum(info["curves"] ** 2 * weights[None, None, :], axis=2).T,
        )
        self.assertTrue(
            np.all(
                (info["participation_ratio"] >= 1)
                & (info["participation_ratio"] <= 3 + 1e-12)
            )
        )

    def test_zero_rank_deficiency_and_invalid_inputs(self):
        X = np.zeros_like(self.X)
        model = SharedSpecificRegressor(1, 1, lambda_l2=0).fit(
            X, self.Y, basis=self.basis, times=self.times
        )
        np.testing.assert_array_equal(model.coef_, np.zeros_like(model.coef_))
        self.assertEqual(model.get_rank(), 0)
        self.assertTrue(
            np.isnan(
                shared_specific_factor_diagnostics(model, self.pairs)[
                    "participation_ratio"
                ]
            ).all()
        )
        with self.assertRaises(ValueError):
            SharedSpecificRegressor(0, 0).fit(
                self.X, self.Y, basis=self.basis, times=self.times
            )
        with self.assertRaises(ValueError):
            SharedSpecificRegressor(1, 1, lambda_smooth=1).fit(
                self.X, self.Y, basis=self.basis, times=self.times
            )
        with self.assertRaises(ValueError):
            SharedSpecificRegressor(1, 1).fit(
                self.X,
                self.Y,
                basis=self.basis,
                times=self.times,
                condition_scales=np.array([1, 0, 1]),
            )

    def test_singular_design_and_convergence_reporting(self):
        X = self.X.copy()
        X[:, 5] = X[:, 0]
        model = SharedSpecificRegressor(1, 1, lambda_l2=0, tol=1e-7).fit(
            X, self.Y, basis=self.basis, times=self.times
        )
        U, _, _ = scipy.linalg.svd(X, full_matrices=False)
        Q = U[:, : np.linalg.matrix_rank(X)]
        projected = Q @ (Q.T @ self.Y)
        left, singular, right = scipy.linalg.svd(projected, full_matrices=False)
        expected = (left[:, :2] * singular[:2]) @ right[:2]
        np.testing.assert_allclose(X @ model.coef_, expected, atol=1e-7)
        limited = SharedSpecificRegressor(
            1,
            1,
            lambda_shared=20,
            lambda_specific=3,
            max_iter=1,
            inner_max_iter=1,
            tol=1e-14,
        ).fit(self.X, self.Y, basis=self.basis, times=self.times)
        self.assertFalse(limited.converged_)
        self.assertEqual(limited.n_iter_, 1)
        self.assertGreaterEqual(limited.start_results_[0]["inner_failures"], 1)

    def test_penalties_encourage_expected_structure(self):
        X = np.eye(6)
        Y = np.array([[4.0], [0.2], [2.0], [0.2], [1.0], [0.2]])
        basis = np.ones((2, 1))
        times = np.array([0.0, 1.0])
        shared = SharedSpecificRegressor(
            1, 0, lambda_l2=0.1, lambda_shared=20, max_iter=300, tol=1e-7
        ).fit(X, Y, basis=basis, times=times)
        baseline = SharedSpecificRegressor(1, 0, lambda_l2=0.1).fit(
            X, Y, basis=basis, times=times
        )
        pairs = [("task", str(i)) for i in range(6)]
        score_shared = shared_specific_factor_diagnostics(shared, pairs)[
            "participation_ratio"
        ][0]
        score_baseline = shared_specific_factor_diagnostics(baseline, pairs)[
            "participation_ratio"
        ][0]
        self.assertGreater(score_shared, score_baseline)
        # A rank-one response with three unequal nonzero blocks has an exact
        # closed-form ridge baseline, making shrinkage comparisons transparent.
        Y2 = np.array([[3.0], [1.5], [0.5], [0.0], [0.0], [0.0]])
        sparse = SharedSpecificRegressor(
            0,
            1,
            lambda_l2=0.1,
            lambda_specific=0.4,
            sparse_epsilon=1e-3,
            max_iter=300,
            tol=1e-7,
        ).fit(X, Y2, basis=basis, times=times)
        plain = SharedSpecificRegressor(0, 1, lambda_l2=0.1).fit(
            X, Y2, basis=basis, times=times
        )
        self.assertLess(
            np.linalg.norm(sparse.structured_loadings_, 1),
            np.linalg.norm(plain.structured_loadings_, 1),
        )

    def test_cv_scores_and_training_only_scales(self):
        X = [self.X[i * 7 : (i + 1) * 7].copy() * (i + 1) for i in range(4)]
        Y = [x @ np.arange(24, dtype=float).reshape(6, 4) / 10 for x in X]
        conditions = [set(self.pairs) for _ in X]
        tasks = [{"task"} for _ in X]

        def sweep(chunk=2):
            return shared_specific_sweep(
                X,
                Y,
                self.pairs,
                self.basis,
                self.times,
                conditions,
                tasks,
                [1],
                [1],
                [0.0],
                [0.0],
                [1.0],
                n_splits=2,
                normalize_training_designs=True,
                voxel_batch_size=chunk,
                estimator_options={"max_iter": 10},
            )

        result = sweep()
        other = sweep(chunk=4)
        np.testing.assert_allclose(
            result["results"][0]["overall"]["ssr"],
            other["results"][0]["overall"]["ssr"],
        )
        for fold in result["results"][0]["folds"]:
            scales = np.array(
                [
                    np.linalg.norm(
                        np.vstack([X[i][:, j * 2 : (j + 1) * 2] for i in fold["train"]])
                    )
                    for j in range(3)
                ]
            )
            np.testing.assert_allclose(list(fold["training_scales"].values()), scales)
            divisors = np.repeat(scales, 2)
            model = SharedSpecificRegressor(1, 1, lambda_l2=1, max_iter=10).fit(
                np.vstack([X[i] for i in fold["train"]]) / divisors,
                np.vstack([Y[i] for i in fold["train"]]),
                basis=self.basis,
                times=self.times,
                condition_scales=scales,
            )
            expected = sum(
                np.sum((Y[i] - (X[i] / divisors) @ model.coef_) ** 2, axis=0)
                for i in fold["validation"]
            )
            np.testing.assert_allclose(fold["ssr"], expected)
        first = result["results"][0]["folds"][0]
        for i in first["validation"]:
            X[i] *= 100
        changed = sweep()["results"][0]["folds"][0]
        self.assertEqual(first["training_scales"], changed["training_scales"])

    def test_cv_smoothing_and_invalid_folds(self):
        X = [self.X[i * 7 : (i + 1) * 7].copy() for i in range(4)]
        Y = [self.Y[i * 7 : (i + 1) * 7].copy() for i in range(4)]
        conditions = [set(self.pairs) for _ in X]
        tasks = [{"task"} for _ in X]
        kwargs = {
            "n_splits": 2,
            "normalize_training_designs": True,
            "lambdas_smooth": [0, 1],
            "estimator_options": {"max_iter": 10},
        }

        def sweep():
            return shared_specific_sweep(
                X,
                Y,
                self.pairs,
                self.basis,
                self.times,
                conditions,
                tasks,
                [1],
                [1],
                [0],
                [0],
                [1],
                **kwargs,
            )

        result = sweep()
        self.assertEqual([r["lambda_smooth"] for r in result["results"]], [0, 1])
        self.assertTrue(
            all(f["status"] == "scored" for f in result["results"][1]["folds"])
        )
        for i in (0, 1, 2):
            conditions[i].remove(self.pairs[2])
            X[i][:, 4:] = 0
        result = sweep()
        self.assertIn(
            "missing_training_coverage",
            [f["status"] for f in result["results"][0]["folds"]],
        )
        conditions = [set(self.pairs) for _ in X]
        X[3][:, 4:] = 0
        result = sweep()
        self.assertTrue(
            all(
                f["status"] == "invalid_training_scale"
                for f in result["results"][0]["folds"]
            )
        )
        self.assertTrue(np.isnan(result["results"][0]["overall"]["r2"]).all())


if __name__ == "__main__":
    unittest.main()
