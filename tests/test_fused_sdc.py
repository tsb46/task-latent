"""Tests for the independent SCS-based fused response estimator."""

import unittest
from typing import cast
from unittest import mock

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scratch.benchmark_fused_scs import objective_values
from task_latent.model.fused_regression import (
    FusedResponseRegressor,
    FusedResponseRegressorSDC,
)


class FusedSDCTests(unittest.TestCase):
    def setUp(self):
        self.times = np.array([0.0, 0.4, 1.3, 2.0])
        self.basis = np.column_stack((np.ones(4), self.times + 0.5))

    def model(self, penalty=0.5, **kwargs):
        return FusedResponseRegressorSDC(penalty, self.basis, self.times, **kwargs)

    def test_multidimensional_nonorthogonal_closed_form(self):
        model = self.model(tol=1e-9, max_iter=10000)
        r = model.curve_transform_
        x = np.kron(np.eye(2), r)
        y = np.array([[3.0, -1.0], [4.0, 2.0], [0.0, 1.0], [0.0, -2.0]])
        model.fit([x[:2], x[2:]], [y[:2], y[2:]])
        assert_allclose(
            model.coef_[:, 0].reshape(2, 2) @ r.T, [[2.7, 3.6], [0.3, 0.4]], atol=2e-6
        )
        assert_array_equal(model.converged_, [True, True])
        assert_array_equal(model.status_val_, [1, 1])
        self.assertEqual(model.graph_edges_, [(0, 1)])
        self.assertTrue(np.all(np.isfinite(model.primal_residual_)))
        self.assertTrue(np.all(np.isfinite(model.dual_residual_)))
        self.assertTrue(np.all(np.isfinite(model.duality_gap_)))

    def test_matches_admm_for_multiple_runs_and_voxels(self):
        rng = np.random.default_rng(42)
        xs = [rng.normal(size=(30, 6)), rng.normal(size=(23, 6))]
        ys = [rng.normal(size=(len(x), 4)) for x in xs]
        scs = self.model(tol=1e-9, max_iter=20000, voxel_batch_size=2).fit(xs, ys)
        admm = FusedResponseRegressor(
            0.5, self.basis, self.times, tol=1e-9, max_iter=20000
        ).fit(xs, ys)
        self.assertTrue(np.all(scs.converged_))
        self.assertTrue(np.all(admm.converged_))
        assert_allclose(
            objective_values(xs, ys, scs.coef_, scs.curve_transform_, 0.5),
            objective_values(xs, ys, admm.coef_, admm.curve_transform_, 0.5),
            atol=1e-7,
        )
        assert_allclose(scs.coef_, admm.coef_, atol=2e-6)
        stacked = self.model(tol=1e-9, max_iter=20000).fit(
            [np.vstack(xs)], [np.vstack(ys)]
        )
        assert_allclose(stacked.coef_, scs.coef_, atol=2e-6)

    def test_direct_path_singular_minimum_norm_and_single_condition(self):
        x = np.array([[1.0, 1.0], [2, 2], [3, 3], [4, 4]])
        y = np.column_stack((x[:, 0], 2 * x[:, 0]))
        with self.assertWarnsRegex(RuntimeWarning, "rank deficient"):
            model = self.model(penalty=0).fit([x], [y])
        assert_allclose(model.coef_, np.linalg.lstsq(x, y, rcond=None)[0], atol=1e-12)
        assert_array_equal(model.n_iter_, [0, 0])
        self.assertTrue(np.all(np.isnan(model.primal_residual_)))
        self.assertTrue(np.all(model.converged_))
        self.assertEqual(model.graph_edges_, [])
        with self.assertWarnsRegex(RuntimeWarning, "rank deficient"):
            one = self.model(penalty=10).fit([x], [y])
        assert_allclose(one.coef_, model.coef_)

    def test_zero_penalty_multiple_conditions_matches_lstsq(self):
        rng = np.random.default_rng(6)
        x = rng.normal(size=(20, 6))
        y = rng.normal(size=(20, 3))
        model = self.model(penalty=0, voxel_batch_size=2).fit([x], [y])
        assert_allclose(model.coef_, np.linalg.lstsq(x, y, rcond=None)[0], atol=1e-12)
        self.assertEqual(len(model.graph_edges_), 3)
        assert_array_equal(model.n_iter_, [0, 0, 0])

    def test_threaded_workspaces_match_serial_predictions_and_objectives(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(40, 6))
        y = rng.normal(size=(40, 7))
        a = self.model(tol=1e-8, max_iter=10000, voxel_batch_size=2).fit([x], [y])
        b = self.model(tol=1e-8, max_iter=10000, voxel_batch_size=2, n_jobs=3).fit(
            [x], [y]
        )
        self.assertTrue(np.all(a.converged_))
        self.assertTrue(np.all(b.converged_))
        assert_allclose(a.coef_, b.coef_, atol=3e-6)
        assert_allclose(
            objective_values([x], [y], a.coef_, a.curve_transform_, 0.5),
            objective_values([x], [y], b.coef_, b.curve_transform_, 0.5),
            atol=1e-7,
        )

    def test_inaccurate_and_failed_refit(self):
        x = np.eye(4)
        y = np.array([[2.0], [-1.0], [1.0], [-2.0]])
        with self.assertWarnsRegex(RuntimeWarning, "did not converge"):
            model = self.model(tol=1e-12, max_iter=1).fit([x], [y])
        self.assertFalse(model.converged_[0])
        self.assertEqual(model.status_val_[0], 2)
        self.assertEqual(model.n_iter_[0], 1)
        self.assertTrue(np.all(np.isfinite(model.coef_)))
        with self.assertRaises(ValueError):
            model.fit([x], [np.ones((3, 1))])
        self.assertFalse(hasattr(model, "coef_"))
        with self.assertRaises(ValueError):
            model.predict(x)

    def test_scs_failure_does_not_publish_stale_results(self):
        x, y = np.eye(4), np.ones((4, 1))
        model = self.model().fit([x], [y])
        with (
            mock.patch(
                "scs.SCS.solve",
                return_value={
                    "info": {"status_val": -1, "status": "unbounded"},
                    "x": None,
                },
            ),
            self.assertRaisesRegex(RuntimeError, "SCS failed"),
        ):
            model.fit([x], [y])
        self.assertFalse(hasattr(model, "coef_"))

    def test_predictions_and_scoring(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(20, 4))
        y = x @ rng.normal(size=(4, 3))
        model = self.model(penalty=0).fit([x], [y])
        assert_allclose(model.predict(x), y, atol=1e-12)
        assert_allclose(model.predict(x, slice(1, 3)), y[:, 1:3], atol=1e-12)
        detailed = model.score_detailed(
            x, y, np.repeat(["a", "b"], 10), voxel_chunk_size=1
        )
        assert_allclose(detailed["r2_voxel"], 1)
        assert_allclose(detailed["r2_voxel_by_task"]["a"], 1)
        self.assertAlmostEqual(model.score(x, y), 1)
        self.assertAlmostEqual(model.score(x, y, "variance_weighted"), 1)
        self.assertAlmostEqual(model.score(x, y, [1, 2, 3]), 1)
        with self.assertRaises(ValueError):
            model.score_detailed(x, y, task_indices=np.arange(20))

    def test_validation(self):
        for kwargs in (
            {"lambda_fusion": -1},
            {"tol": 0},
            {"max_iter": 0},
            {"n_jobs": True},
            {"voxel_batch_size": 0},
            {"verbose": -1},
        ):
            params = {"lambda_fusion": 1, "basis": self.basis, "times": self.times}
            params.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FusedResponseRegressorSDC(**params)
        model = self.model()
        x, y = np.eye(4), np.ones((4, 2))
        for xs, ys in (
            ([], []),
            ([x], []),
            ((x,), [y]),
            ([x], [y[:3]]),
            ([x * np.nan], [y]),
            ([x], [np.full_like(y, np.inf)]),
        ):
            with self.subTest(xs=xs), self.assertRaises(ValueError):
                model.fit(cast(list[np.ndarray], xs), ys)


if __name__ == "__main__":
    unittest.main()
