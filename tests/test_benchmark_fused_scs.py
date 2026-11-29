"""Independent checks of the SCS comparison formulation and CLI."""

import io
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
from numpy.testing import assert_allclose

from scratch.benchmark_fused_scs import (
    main,
    objective_values,
    solve_scs,
    synthetic_data,
)
from task_latent.model.fused_regression import FusedResponseRegressor


class SCSComparisonTests(unittest.TestCase):
    def test_group_norm_two_condition_closed_form_and_workspace_updates(self):
        # A nonorthogonal basis ensures that the full curve metric is used.
        times = np.array([0.0, 0.4, 1.3, 2.0])
        basis = np.column_stack((np.ones(4), times + 0.5))
        metric = FusedResponseRegressor(0.5, basis, times)
        r = metric.curve_transform_
        x = np.kron(np.eye(2), r)
        y = np.array([[3.0, -1.0], [4.0, 2.0], [0.0, 1.0], [0.0, -2.0]])
        coef, info, _ = solve_scs([x], [y], basis, times, 0.5, tol=1e-9, max_iter=10000)
        expected_theta = np.array([[2.7, 3.6], [0.3, 0.4]])
        assert_allclose(coef[:, 0].reshape(2, 2) @ r.T, expected_theta, atol=1e-6)
        self.assertTrue(all(result["status_val"] == 1 for result in info))
        model = FusedResponseRegressor(0.5, basis, times, tol=1e-9, max_iter=10000).fit(
            [x], [y]
        )
        assert_allclose(coef, model.coef_, atol=2e-6)

        # Verify the reported objective independently using trapezoidal weights.
        weights = np.array([0.2, 0.65, 0.8, 0.35])
        response_diff = basis @ (coef[:2] - coef[2:])
        expected = 0.5 * np.sum((x @ coef - y) ** 2, axis=0)
        expected += 0.5 * np.sqrt(np.sum(weights[:, None] * response_diff**2, axis=0))
        assert_allclose(objective_values([x], [y], coef, r, 0.5), expected, atol=1e-12)

    def test_zero_penalty_matches_unregularized_least_squares(self):
        X, Y, basis, times = synthetic_data(2, 3, 2, 30, 2)
        coef, info, _ = solve_scs(X, Y, basis, times, 0, tol=1e-9, max_iter=10000)
        expected = np.linalg.lstsq(np.vstack(X), np.vstack(Y), rcond=None)[0]
        self.assertTrue(all(result["status_val"] == 1 for result in info))
        assert_allclose(coef, expected, atol=2e-6)

    def test_rank_deficient_design_compares_objectives_and_predictions(self):
        X, Y, basis, times = synthetic_data(5, 3, 2, 40, 2)
        for x in X:
            x[:, 1] = x[:, 0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            model = FusedResponseRegressor(
                0.2, basis, times, rho=1, tol=1e-8, max_iter=30000
            ).fit(X, Y)
        coef, info, _ = solve_scs(X, Y, basis, times, 0.2, tol=1e-8, max_iter=30000)
        self.assertTrue(np.all(model.converged_))
        self.assertTrue(all(result["status_val"] == 1 for result in info))
        assert_allclose(
            objective_values(X, Y, coef, model.curve_transform_, 0.2),
            objective_values(X, Y, model.coef_, model.curve_transform_, 0.2),
            atol=1e-6,
        )
        assert_allclose(np.vstack(X) @ coef, np.vstack(X) @ model.coef_, atol=1e-5)

    def test_cli_reports_success_and_nonconvergence(self):
        with redirect_stdout(io.StringIO()) as output:
            result = main(["--voxels", "2", "--conditions", "3", "--basis", "2"])
        self.assertEqual(result, 0, output.getvalue())
        self.assertIn("Comparison passed", output.getvalue())
        with redirect_stdout(io.StringIO()) as output:
            result = main(
                [
                    "--voxels",
                    "2",
                    "--conditions",
                    "3",
                    "--basis",
                    "2",
                    "--max-iter",
                    "1",
                ]
            )
        self.assertEqual(result, 1)
        self.assertIn("Comparison FAILED", output.getvalue())

    def test_cli_rejects_unpaired_data_options(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                main(["--subject", "02"])
        self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
