import io
import unittest
import warnings
from contextlib import redirect_stdout
from typing import cast
from unittest import mock

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import linalg
from scipy.optimize import minimize

from task_latent.model.fused_regression import FusedResponseRegressor


class FusedRegressionTests(unittest.TestCase):
    def setUp(self):
        self.basis = np.ones((2, 1))
        self.times = np.array([0.0, 1.0])

    def model(self, penalty=0.0, **kwargs):
        return FusedResponseRegressor(penalty, self.basis, self.times, **kwargs)

    def test_two_nodes_closed_form_and_zero_group(self):
        x = np.eye(2)
        y = np.array([[3.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = self.model(0.75, tol=1e-10, max_iter=10000).fit([x], [y])
        assert_allclose(model.coef_, [[2.25, 1, 0], [-0.25, 1, 0]], atol=1e-8)
        self.assertEqual(model.graph_edges_, [(0, 1)])
        self.assertTrue(np.all(model.converged_))
        self.assertTrue(np.all(np.isfinite(model.primal_residual_)))
        self.assertTrue(np.all(np.isfinite(model.dual_residual_)))
        fused = self.model(4.0, tol=1e-10).fit([x], [y])
        assert_allclose(fused.coef_, [[1, 1, 0], [1, 1, 0]], atol=1e-8)

    def test_sparse_graph_adjoint_matches_edge_scatter(self):
        from scipy.sparse import csr_matrix

        rng = np.random.default_rng(42)
        n_conditions, n_basis, n_voxels = 5, 3, 4
        edges = [
            (i, j) for i in range(n_conditions) for j in range(i + 1, n_conditions)
        ]
        left = np.array([i for i, _ in edges])
        right = np.array([j for _, j in edges])
        edge_index = np.arange(len(edges))
        incidence_transpose = csr_matrix(
            (
                np.r_[np.ones(len(edges)), -np.ones(len(edges))],
                (
                    np.r_[left, right],
                    np.r_[edge_index, edge_index],
                ),
            ),
            shape=(n_conditions, len(edges)),
        )
        edge_values = rng.normal(size=(len(edges), n_basis, n_voxels))
        expected = np.zeros((n_conditions, n_basis, n_voxels))
        np.add.at(expected, left, edge_values)
        np.add.at(expected, right, -edge_values)

        actual = FusedResponseRegressor._adjoint(edge_values, incidence_transpose)

        assert_allclose(actual, expected, atol=1e-14)

    def test_timing_output_is_opt_in_and_reports_solver_phases(self):
        x = np.eye(2)
        y = np.array([[2.0, 0.0], [-1.0, 0.0]])

        normal_output = io.StringIO()
        with redirect_stdout(normal_output):
            self.model(0.5, max_iter=1000, tol=1e-7).fit([x], [y])
        self.assertNotIn("FUSED_TIMING", normal_output.getvalue())

        timing_output = io.StringIO()
        with redirect_stdout(timing_output):
            profiled = self.model(0.5, max_iter=1000, tol=1e-7, verbose=2)
            profiled.fit([x], [y])
        report = timing_output.getvalue()
        self.assertIn("FUSED_TIMING setup", report)
        self.assertIn("FUSED_TIMING batch", report)
        self.assertIn("rhs_graph=", report)
        self.assertIn("solve=", report)
        self.assertIn("stationarity=", report)
        self.assertIn("avg_outer_iter=", report)
        self.assertIn("FUSED_TIMING total", report)

        threaded_output = io.StringIO()
        with redirect_stdout(threaded_output):
            self.model(
                0.5,
                max_iter=1000,
                tol=1e-7,
                verbose=2,
                n_jobs=2,
                voxel_batch_size=1,
            ).fit([x], [y])
        threaded_report = threaded_output.getvalue()
        threaded_batches = [
            line
            for line in threaded_report.splitlines()
            if line.startswith("FUSED_TIMING batch")
        ]
        self.assertEqual(len(threaded_batches), 2)
        self.assertIn("voxels=0:1", threaded_batches[0])
        self.assertIn("voxels=1:2", threaded_batches[1])
        self.assertIn("FUSED_TIMING total", threaded_report)

    def test_multidimensional_closed_form_group_shrinkage(self):
        basis = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
        model = FusedResponseRegressor(
            0.5, basis, [0.0, 1.0, 2.0], tol=1e-10, max_iter=10000
        )
        r = model.curve_transform_
        x = np.block([[r, np.zeros((2, 2))], [np.zeros((2, 2)), r]])
        y = np.array([[3.0], [4.0], [0.0], [0.0]])
        model.fit([x], [y])
        theta = model.coef_.reshape(2, 2) @ r.T
        assert_allclose(theta, [[2.7, 3.6], [0.3, 0.4]], atol=1e-8)
        self.assertTrue(model.converged_[0])

    def test_nonorthogonal_basis_and_scipy_convex_reference(self):
        rng = np.random.default_rng(42)
        times = np.array([0.0, 0.4, 1.3, 2.0])
        basis = np.column_stack((np.ones(4), times + 0.5))
        x = rng.normal(size=(24, 6))
        y = rng.normal(size=(24, 2))
        lam = 0.9
        model = FusedResponseRegressor(
            lam, basis, times, rho=2, tol=1e-10, max_iter=10000
        )
        model.fit([x], [y])
        self.assertTrue(np.all(model.converged_))
        weights = np.array([0.2, 0.65, 0.8, 0.35])
        h = basis.T @ (weights[:, None] * basis)
        r = model.curve_transform_
        assert_allclose(r.T @ r, h, atol=1e-12)
        self.assertGreater(abs(r[0, 1]), 0.1)
        edges = model.graph_edges_
        for voxel in range(2):

            def objective(a, voxel=voxel):
                residual = y[:, voxel] - x @ a[:6]
                return 0.5 * residual @ residual + lam * np.sum(a[6:])

            def constraints(a):
                b = a[:6].reshape(3, 2)
                return np.array(
                    [
                        a[6 + n] - np.linalg.norm(r @ (b[i] - b[j]))
                        for n, (i, j) in enumerate(edges)
                    ]
                )

            b0 = np.linalg.lstsq(x, y[:, voxel], rcond=None)[0]
            t0 = np.array(
                [
                    np.linalg.norm(
                        r @ (b0[:6].reshape(3, 2)[i] - b0[:6].reshape(3, 2)[j])
                    )
                    + 0.1
                    for i, j in edges
                ]
            )
            result = minimize(
                objective,
                np.r_[b0, t0],
                method="SLSQP",
                constraints=[{"type": "ineq", "fun": constraints}],
                options={"ftol": 1e-12, "maxiter": 2000},
            )
            self.assertTrue(result.success, result.message)
            actual = np.r_[
                model.coef_[:, voxel],
                [
                    np.linalg.norm(
                        r
                        @ (
                            model.coef_[:, voxel].reshape(3, 2)[i]
                            - model.coef_[:, voxel].reshape(3, 2)[j]
                        )
                    )
                    for i, j in edges
                ],
            ]
            self.assertLessEqual(abs(objective(actual) - result.fun), 1e-8)
            assert_allclose(actual[:6], result.x[:6], atol=2e-6)

    def test_multiple_runs_joint_fit_matches_stacked_raw_least_squares(self):
        rng = np.random.default_rng(3)
        xs = [rng.normal(size=(20, 3)), rng.normal(size=(17, 3))]
        ys = [rng.normal(size=(20, 4)), rng.normal(size=(17, 4))]
        model = self.model().fit(xs, ys)
        expected = np.linalg.lstsq(np.vstack(xs), np.vstack(ys), rcond=None)[0]
        assert_allclose(model.coef_, expected, atol=1e-12)
        assert_array_equal(model.n_iter_, np.zeros(4, dtype=int))
        self.assertTrue(np.all(model.converged_))
        assert_allclose(model.predict(xs[0], slice(1, 3)), xs[0] @ expected[:, 1:3])
        assert_allclose(
            model.predict(xs[0], slice(None, None, 2)),
            (xs[0] @ expected)[:, ::2],
        )

    def test_batch_consistency_and_independent_stopping(self):
        rng = np.random.default_rng(11)
        xs = [rng.normal(size=(28, 4)), rng.normal(size=(20, 4))]
        ys = [rng.normal(size=(len(x), 7)) for x in xs]
        ys[0][:, 0] = 0
        ys[1][:, 0] = 0
        a = self.model(0.7, voxel_batch_size=1, tol=1e-8).fit(xs, ys)
        b = self.model(0.7, voxel_batch_size=5, tol=1e-8).fit(xs, ys)
        assert_allclose(a.coef_, b.coef_, atol=1e-12)
        assert_array_equal(a.n_iter_, b.n_iter_)
        assert_array_equal(a.converged_, b.converged_)
        assert_allclose(a.primal_residual_, b.primal_residual_, atol=1e-12)
        assert_allclose(a.dual_residual_, b.dual_residual_, atol=1e-12)
        self.assertEqual(b.n_iter_[0], 1)

    def test_threaded_batches_match_serial_for_direct_and_admm(self):
        rng = np.random.default_rng(2026)
        xs = [rng.normal(size=(24, 4)), rng.normal(size=(19, 4))]
        ys = [rng.normal(size=(len(x), 9)) for x in xs]
        ys[0][:, 0] = 0
        ys[1][:, 0] = 0

        for penalty in (0.0, 0.8):
            serial = self.model(
                penalty,
                voxel_batch_size=2,
                tol=1e-8,
                max_iter=3000,
                n_jobs=1,
            ).fit(xs, ys)
            for n_jobs in (2, 3):
                with self.subTest(penalty=penalty, n_jobs=n_jobs):
                    threaded = self.model(
                        penalty,
                        voxel_batch_size=2,
                        tol=1e-8,
                        max_iter=3000,
                        n_jobs=n_jobs,
                    ).fit(xs, ys)
                    assert_allclose(threaded.coef_, serial.coef_, atol=1e-12)
                    assert_array_equal(threaded.converged_, serial.converged_)
                    assert_array_equal(threaded.n_iter_, serial.n_iter_)
                    assert_allclose(
                        threaded.primal_residual_, serial.primal_residual_, atol=1e-12
                    )
                    assert_allclose(
                        threaded.dual_residual_, serial.dual_residual_, atol=1e-12
                    )
            if penalty:
                self.assertGreater(np.unique(serial.n_iter_).size, 1)

    def test_threaded_fit_limits_blas_but_serial_fit_does_not(self):
        x = np.eye(2)
        y = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        with mock.patch(
            "task_latent.model.fused_regression.threadpool_limits"
        ) as limits:
            self.model().fit([x], [y])
            limits.assert_not_called()
            self.model(n_jobs=2, voxel_batch_size=1).fit([x], [y])
            limits.assert_called_once_with(limits=1)

    def test_singular_task_design_returns_minimum_norm_solution(self):
        x = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        y = np.array([[1.0], [2.0], [3.0], [4.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = self.model().fit([x], [y])
        self.assertTrue(
            any("Task design is rank deficient" in str(w.message) for w in caught)
        )
        assert_allclose(model.coef_, [[0.5], [0.5]], atol=1e-12)

    def test_singular_admm_system_uses_pseudoinverse(self):
        x = np.zeros((4, 2))
        y = np.ones((4, 1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = self.model(1).fit([x], [y])
        self.assertTrue(any("pseudoinverse" in str(w.message) for w in caught))
        assert_allclose(model.coef_, 0)
        self.assertTrue(model.converged_[0])

    def test_pseudoinverse_must_not_silently_drop_weak_common_signal(self):
        x = 1e-8 * np.eye(2)
        y = np.ones((2, 1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = self.model(1, max_iter=5).fit([x], [y])
        if model.converged_[0]:
            assert_allclose(x @ model.coef_, y, rtol=1e-4, atol=1e-8)
        else:
            self.assertTrue(any("did not converge" in str(w.message) for w in caught))

    def test_cholesky_weak_design_requires_data_space_stationarity(self):
        x = 1e-8 * np.eye(2)
        y = np.array([[1.0, 0.0, 2.0], [-1.0, 0.0, -2.0]])
        # The exact fitted values for the first voxel are [0.5, -0.5].
        # Two ADMM steps have tiny split residuals but are far from that optimum.
        with (
            mock.patch(
                "task_latent.model.fused_regression.linalg.cho_solve",
                wraps=linalg.cho_solve,
            ) as cho_solve,
            self.assertWarnsRegex(RuntimeWarning, "did not converge"),
        ):
            model = self.model(5e-9, rho=1e-16, max_iter=2).fit([x], [y])
        self.assertGreater(cho_solve.call_count, 0)
        assert_array_equal(model.converged_, [False, True, False])
        assert_array_equal(model.n_iter_, [2, 1, 2])
        self.assertLess(model.primal_residual_[0], 1e-6)
        self.assertLess(model.dual_residual_[0], 1e-7)
        fitted = x @ model.coef_[:, 0]
        assert_allclose(fitted, [2 / 9, -2 / 9], atol=1e-12)
        stationarity = fitted - y[:, 0] + np.array([0.5, -0.5])
        self.assertGreater(np.linalg.norm(stationarity), 0.3)

        model = self.model(5e-9, rho=1e-16, max_iter=1000).fit([x], [y])
        self.assertTrue(np.all(model.converged_))
        assert_allclose(x @ model.coef_[:, 0], [0.5, -0.5], atol=2e-4)

    def test_cholesky_ill_conditioned_direction_checked_per_voxel(self):
        x = np.array([[1.0, 1.0], [1e-7, -1e-7]])
        y = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
        with (
            mock.patch(
                "task_latent.model.fused_regression.linalg.cho_solve",
                wraps=linalg.cho_solve,
            ) as cho_solve,
            self.assertWarnsRegex(RuntimeWarning, "did not converge"),
        ):
            model = self.model(5e-8, rho=1e-14, max_iter=2).fit([x], [y])
        self.assertGreater(cho_solve.call_count, 0)
        assert_array_equal(model.converged_, [False, True, False])
        self.assertLess(model.primal_residual_[0], 1e-6)
        # In the weak difference direction the data-space KKT residual is
        # fitted[1] - observed[1] + lambda / 1e-7; its optimum is 0.5.
        weak_error = (x @ model.coef_)[1, 0] - 1 + 0.5
        self.assertGreater(abs(weak_error), 0.2)

    def test_singular_system_with_identifiable_signal(self):
        # A common null direction remains, but the difference is identifiable.
        x = np.array([[1.0, -1.0], [2.0, -2.0]])
        y = np.array([[2.0], [4.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = self.model(0.5, tol=1e-9, max_iter=10000).fit([x], [y])
        self.assertTrue(any("pseudoinverse" in str(w.message) for w in caught))
        self.assertTrue(model.converged_[0])
        assert_allclose(model.coef_, [[0.95], [-0.95]], atol=1e-7)

    def test_pseudoinverse_does_not_hide_weak_difference_direction(self):
        x = np.array([[1.0, 1.0], [1e-8, -1e-8]])
        y = np.array([[0.0], [1.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = self.model(1e-10, rho=1e-20, max_iter=5).fit([x], [y])
        self.assertFalse(model.converged_[0])
        self.assertTrue(any("did not converge" in str(w.message) for w in caught))

    def test_response_dtype_storage_and_preallocation_validation(self):
        x = np.eye(3)
        model = self.model(voxel_batch_size=2)
        for dtype in (np.float32, np.float64, np.int16):
            y = np.arange(24, dtype=dtype).reshape(3, 8)[:, ::2]
            self.assertTrue(np.shares_memory(model._response_array(y, "Y"), y))
            model.fit([x], [y])
            assert_allclose(model.coef_, y, atol=1e-12)
            self.assertEqual(y.dtype, np.dtype(dtype))
        for y in (
            np.ones((3, 4), dtype=complex),
            np.ones((3, 4), dtype=object),
            np.full((3, 4), "1"),
            np.ones((3, 4), dtype=bool),
        ):
            with self.subTest(dtype=y.dtype), self.assertRaises(ValueError):
                model.fit([x], [y])
        y = np.ones((3, 5), dtype=np.float32)
        y[1, 4] = np.inf
        with mock.patch.object(
            model, "_adjoint", side_effect=AssertionError("allocated solver")
        ):
            with self.assertRaisesRegex(ValueError, "Y_runs\\[0\\]"):
                model.fit([x], [y])
            with self.assertRaisesRegex(ValueError, "Y_runs\\[1\\]"):
                model.fit([x, x], [np.ones_like(y), y])

        y = np.arange(15, dtype=np.float32).reshape(3, 5)
        original_asarray, original_isfinite = np.asarray, np.isfinite

        def guarded_asarray(value, *args, **kwargs):
            dtype = kwargs.get("dtype", args[0] if args else None)
            if isinstance(value, np.ndarray) and value is y and dtype is not None:
                raise AssertionError("full response conversion")
            return original_asarray(value, *args, **kwargs)

        def guarded_isfinite(value, *args, **kwargs):
            if isinstance(value, np.ndarray) and value.shape == y.shape:
                raise AssertionError("full response finite check")
            return original_isfinite(value, *args, **kwargs)

        with (
            mock.patch(
                "task_latent.model.fused_regression.np.asarray",
                side_effect=guarded_asarray,
            ),
            mock.patch(
                "task_latent.model.fused_regression.np.isfinite",
                side_effect=guarded_isfinite,
            ),
        ):
            model.fit([x], [y])
        assert_allclose(model.coef_, y)

    def test_task_only_prediction_and_scores(self):
        from sklearn.metrics import r2_score

        rng = np.random.default_rng(42)
        x = rng.normal(size=(12, 2))
        y = x @ np.array([[1.0, 2.0, -1.0], [2.0, 0.0, 1.0]])
        model = self.model().fit([x], [y])
        pred = model.predict(x)
        assert_allclose(pred, y, atol=1e-12)
        assert_allclose(
            model.predict(x, voxel_slice=slice(1, 3)),
            pred[:, 1:3],
        )
        for aggregation in ("uniform_average", "raw_values", "variance_weighted"):
            assert_allclose(
                model.score(x, y, aggregation),
                r2_score(y, model.predict(x), multioutput=aggregation),
            )
        labels = np.repeat(["a", "b"], 6)
        detailed = model.score_detailed(x, y, labels, voxel_chunk_size=1)
        assert_allclose(detailed["r2_voxel"], 1)
        assert_allclose(detailed["r2_voxel_by_task"]["a"], 1)
        self.assertEqual(detailed["r2_by_task"]["b"], 1)
        self.assertAlmostEqual(model.score(x, y), 1)
        with self.assertRaises(ValueError):
            model.score_detailed(x, y, task_indices=np.arange(12))

    def test_one_condition_has_no_edges_even_with_penalty(self):
        x = np.arange(6.0)[:, None]
        y = 2 * x + 3
        model = self.model(100).fit([x], [y])
        self.assertEqual(model.graph_edges_, [])
        assert_allclose(model.coef_, np.linalg.lstsq(x, y, rcond=None)[0], atol=1e-12)
        assert_array_equal(model.n_iter_, [0])

    def test_nonconvergence_warning_and_diagnostics(self):
        with self.assertWarnsRegex(RuntimeWarning, "did not converge"):
            model = self.model(0.5, max_iter=1, tol=1e-12).fit(
                [np.eye(2)], [np.array([[2.0], [-1.0]])]
            )
        assert_array_equal(model.converged_, [False])
        assert_array_equal(model.n_iter_, [1])
        self.assertGreater(model.primal_residual_[0], 0)

    def test_input_validation(self):
        for kwargs in (
            {"lambda_fusion": -1},
            {"lambda_fusion": np.nan},
            {"rho": 0},
            {"tol": 0},
            {"max_iter": 0},
            {"voxel_batch_size": 1.5},
            {"n_jobs": 0},
            {"n_jobs": -1},
            {"n_jobs": 1.5},
            {"n_jobs": True},
            {"verbose": -1},
        ):
            params = {"lambda_fusion": 1, "basis": self.basis, "times": self.times}
            params.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FusedResponseRegressor(**params)
        for basis, times in (
            (np.ones((2, 2)), [0, 1]),
            (np.ones((2, 1)), [0, 0]),
            (np.ones((2, 1)), [1, 0]),
            (np.array([[1.0], [np.nan]]), [0, 1]),
            (np.ones((1, 1)), [0]),
            (np.empty((2, 0)), [0, 1]),
        ):
            with self.subTest(basis=basis, times=times), self.assertRaises(ValueError):
                FusedResponseRegressor(0, basis, times)
        model = self.model()
        x, y = np.eye(2), np.ones((2, 1))
        for xs, ys in (
            ([], []),
            ([x], []),
            ((x,), [y]),
            ([x], [np.ones((3, 1))]),
            ([x, x[:, :1]], [y, y]),
            ([x], [np.ones((2, 0))]),
            ([x * np.nan], [y]),
            ([np.empty((0, 2))], [np.empty((0, 1))]),
        ):
            with self.subTest(xs=xs), self.assertRaises(ValueError):
                model.fit(cast(list[np.ndarray], xs), ys)
        with self.assertRaises(ValueError):
            FusedResponseRegressor(0, np.eye(2), [0, 1]).fit(
                [np.ones((4, 3))], [np.ones((4, 1))]
            )

    def test_prediction_validation_and_failed_refit(self):
        model = self.model()
        with self.assertRaises(ValueError):
            model.predict(np.eye(2))
        model.fit([np.vstack((np.eye(2), [0.0, 0.0]))], [np.ones((3, 2))])
        for x in (
            np.ones((2, 3)),
            np.full((2, 2), np.nan),
        ):
            with self.subTest(x=x), self.assertRaises(ValueError):
                model.predict(x)
        with self.assertRaises(ValueError):
            model.predict(np.eye(2), 0)
        with self.assertRaises(ValueError):
            model.fit([], [])
        for name in (
            "coef_",
            "graph_edges_",
            "converged_",
            "n_iter_",
            "primal_residual_",
            "dual_residual_",
        ):
            self.assertFalse(hasattr(model, name), name)
        with self.assertRaises(ValueError):
            model.predict(np.eye(2))

    def test_failed_refit_inside_solver_clears_all_fitted_state(self):
        model = self.model(1)
        x, y = np.eye(2), np.ones((2, 1))
        model.fit([x], [y])
        with (
            mock.patch(
                "task_latent.model.fused_regression.linalg.cho_solve",
                side_effect=RuntimeError("failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "failure"),
        ):
            model.fit([x], [y])
        for name in (
            "coef_",
            "graph_edges_",
            "converged_",
            "n_iter_",
            "primal_residual_",
            "dual_residual_",
        ):
            self.assertFalse(hasattr(model, name), name)

    def test_failed_threaded_refit_clears_all_fitted_state(self):
        model = self.model(1, n_jobs=2, voxel_batch_size=1)
        x, y = np.eye(2), np.ones((2, 3))
        model.fit([x], [y])
        with (
            mock.patch(
                "task_latent.model.fused_regression.linalg.cho_solve",
                side_effect=RuntimeError("threaded failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "threaded failure"),
        ):
            model.fit([x], [y])
        for name in (
            "coef_",
            "graph_edges_",
            "converged_",
            "n_iter_",
            "primal_residual_",
            "dual_residual_",
        ):
            self.assertFalse(hasattr(model, name), name)


if __name__ == "__main__":
    unittest.main()
