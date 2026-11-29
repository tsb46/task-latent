"""Independent checks of adaptive ridge-pilot graph fusion."""

import unittest
import warnings
import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import linalg
from scipy.optimize import minimize

from task_latent.model import fused_regression as fused
import main


ESTIMATORS = (fused.FusedResponseRegressor, fused.FusedResponseRegressorSCS)


def reference_weights(design, y, transform, alpha):
    """Independent ridge solve in curve coordinates and explicit edge weights."""
    k = transform.shape[0]
    c = design.shape[1] // k
    curve_design = design @ np.kron(np.eye(c), np.linalg.inv(transform))
    if alpha:
        theta = np.linalg.solve(
            curve_design.T @ curve_design + alpha * np.eye(c * k),
            curve_design.T @ y,
        )
    else:
        theta = np.linalg.lstsq(curve_design, y, rcond=None)[0]
    theta = theta.reshape(c, k, -1)
    edges = [(i, j) for i in range(c) for j in range(i + 1, c)]
    out = np.empty((len(edges), y.shape[1]))
    for voxel in range(y.shape[1]):
        distances = np.array(
            [np.linalg.norm(theta[i, :, voxel] - theta[j, :, voxel]) for i, j in edges]
        )
        positive = distances[(distances > 0) & np.isfinite(distances)]
        if not len(positive):
            out[:, voxel] = 1
        else:
            raw = 1 / (0.1 + distances / np.median(positive))
            out[:, voxel] = np.clip(raw / np.median(raw), 0.1, 10)
    return out


class AdaptiveFusionTests(unittest.TestCase):
    def setUp(self):
        self.times = np.array([0.0, 0.4, 1.3, 2.0])
        self.basis = np.column_stack((np.ones(4), self.times + 0.5))

    def model(self, cls, penalty=0.3, **kwargs):
        return cls(penalty, self.basis, self.times, tol=1e-9, max_iter=20000, **kwargs)

    def test_pilot_weights_match_independent_ridge_in_curve_coordinates(self):
        rng = np.random.default_rng(814)
        design = rng.normal(size=(24, 6))
        y = rng.normal(size=(24, 4))
        y[:, 3] = 0
        model = self.model(ESTIMATORS[0])
        r = model.curve_transform_
        curve_design = design @ np.kron(np.eye(3), np.linalg.inv(r))
        u, s, vt = linalg.svd(curve_design, full_matrices=False)
        left = np.array([0, 0, 1])
        right = np.array([1, 2, 2])
        for alpha in (0, 0.2, 7):
            with self.subTest(alpha=alpha):
                actual = fused._adaptive_edge_weights(
                    u, s, vt, y, left, right, 2, alpha
                )
                expected = reference_weights(design, y, r, alpha)
                assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
                assert_array_equal(actual[:, 3], 1)
                self.assertFalse(np.allclose(actual[:, 0], actual[:, 1]))

    def test_weights_formula_caps_and_zero_pilot(self):
        # Identity design, one basis coefficient, and a zero edge make the
        # median-normalized zero-edge weight exceed the upper cap.
        x = np.eye(3)
        y = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 10000]], dtype=float)
        u, s, vt = linalg.svd(x, full_matrices=False)
        actual = fused._adaptive_edge_weights(
            u, s, vt, y, np.array([0, 0, 1]), np.array([1, 2, 2]), 1, 1
        )
        assert_allclose(actual[:, 0], [10, 1, 1], atol=1e-14)
        assert_array_equal(actual[:, 1], 1)
        self.assertTrue(np.all((actual >= 0.1) & (actual <= 10)))
        assert_allclose(actual, reference_weights(x, y, np.eye(1), 1), atol=1e-13)
        many_y = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [1000000.0]])
        edges = [(i, j) for i in range(6) for j in range(i + 1, 6)]
        u, s, vt = linalg.svd(np.eye(6), full_matrices=False)
        capped = fused._adaptive_edge_weights(
            u,
            s,
            vt,
            many_y,
            np.array([i for i, _ in edges]),
            np.array([j for _, j in edges]),
            1,
            1,
        )
        self.assertEqual(np.min(capped), 0.1)

    def test_analytic_scalar_solution_and_voxel_specific_weights(self):
        x = np.eye(3)
        y = np.array([[0, 0, 0], [1, 3, 0], [4, 4, 0]], dtype=float)
        lam = 0.08
        weights = reference_weights(x, y, np.eye(1), 1)
        # For strictly increasing unfused coefficients, the exact gradient
        # is constant; the third voxel has the exact zero solution.
        expected = np.empty_like(y)
        expected[0] = y[0] + lam * (weights[0] + weights[1])
        expected[1] = y[1] + lam * (-weights[0] + weights[2])
        expected[2] = y[2] - lam * (weights[1] + weights[2])
        expected[:, 2] = 0
        for cls in ESTIMATORS:
            with self.subTest(cls=cls.__name__):
                model = cls(
                    lam,
                    np.ones((2, 1)),
                    [0, 1],
                    adaptive_fusion=True,
                    tol=1e-10,
                    max_iter=20000,
                    voxel_batch_size=2,
                ).fit([x], [y])
                self.assertTrue(np.all(model.converged_))
                assert_allclose(model.coef_, expected, atol=2e-7)
                self.assertEqual(model.graph_edges_, [(0, 1), (0, 2), (1, 2)])
                plain = cls(
                    lam, np.ones((2, 1)), [0, 1], tol=1e-10, max_iter=20000
                ).fit([x], [y])
                self.assertGreater(
                    np.linalg.norm(plain.coef_[:, :2] - expected[:, :2]), 0.02
                )

    def test_nonlinear_multidimensional_reference_and_training_runs(self):
        rng = np.random.default_rng(123)
        xs = [rng.normal(size=(18, 6)), rng.normal(size=(15, 6))]
        ys = [rng.normal(size=(len(x), 3)) for x in xs]
        ys[0][:, 2] = 0
        ys[1][:, 2] = 0
        x = np.vstack(xs)
        y = np.vstack(ys)
        lam, alpha = 0.4, 2.0
        models = [
            self.model(
                cls,
                lam,
                adaptive_fusion=True,
                adaptive_ridge_alpha=alpha,
                voxel_batch_size=2,
            ).fit(xs, ys)
            for cls in ESTIMATORS
        ]
        r = models[0].curve_transform_
        weights = reference_weights(x, y, r, alpha)
        edges = [(0, 1), (0, 2), (1, 2)]
        for voxel in range(2):

            def objective(a):
                residual = x @ a[:6] - y[:, voxel]
                return 0.5 * (residual @ residual) + lam * weights[:, voxel] @ a[6:]

            def constraints(a):
                beta = a[:6].reshape(3, 2)
                return np.array(
                    [
                        a[6 + edge] - np.linalg.norm(r @ (beta[i] - beta[j]))
                        for edge, (i, j) in enumerate(edges)
                    ]
                )

            initial_beta = np.linalg.lstsq(x, y[:, voxel], rcond=None)[0]
            result = minimize(
                objective,
                np.r_[initial_beta, [2.0, 2.0, 2.0]],
                constraints=[{"type": "ineq", "fun": constraints}],
                method="SLSQP",
                options={"ftol": 1e-12, "maxiter": 2000},
            )
            self.assertTrue(result.success, result.message)
            for model in models:
                self.assertTrue(model.converged_[voxel])
                assert_allclose(model.coef_[:, voxel], result.x[:6], atol=3e-6)
        for model in models:
            assert_allclose(model.coef_[:, 2], 0, atol=1e-10)

    def test_default_equivalence_and_skipped_pilot_for_direct_paths(self):
        rng = np.random.default_rng(72)
        x = rng.normal(size=(15, 6))
        y = rng.normal(size=(15, 4))
        for cls in ESTIMATORS:
            with self.subTest(cls=cls.__name__):
                default = self.model(cls).fit([x], [y])
                explicit = self.model(
                    cls, adaptive_fusion=False, adaptive_ridge_alpha=0
                ).fit([x], [y])
                assert_array_equal(default.coef_, explicit.coef_)
                assert_array_equal(default.n_iter_, explicit.n_iter_)
                for penalty, design in ((0, x), (1, x[:, :2])):
                    with mock.patch.object(
                        fused,
                        "_adaptive_edge_weights",
                        side_effect=AssertionError("pilot called"),
                    ):
                        adaptive = self.model(cls, penalty, adaptive_fusion=True).fit(
                            [design], [y]
                        )
                        plain = self.model(cls, penalty).fit([design], [y])
                    assert_array_equal(adaptive.coef_, plain.coef_)
                    assert_array_equal(adaptive.n_iter_, 0)

    def test_batches_parallel_and_training_only(self):
        rng = np.random.default_rng(922)
        xs = [rng.normal(size=(20, 6)), rng.normal(size=(19, 6))]
        ys = [rng.normal(size=(len(x), 7)) for x in xs]
        ys[0][:, 0] = 0
        ys[1][:, 0] = 0
        for cls in ESTIMATORS:
            with self.subTest(cls=cls.__name__):
                serial = self.model(cls, adaptive_fusion=True, voxel_batch_size=2).fit(
                    xs, ys
                )
                parallel = self.model(
                    cls, adaptive_fusion=True, voxel_batch_size=2, n_jobs=3
                ).fit(xs, ys)
                singles = self.model(cls, adaptive_fusion=True, voxel_batch_size=1).fit(
                    xs, ys
                )
                self.assertTrue(np.all(serial.converged_))
                assert_allclose(serial.coef_, parallel.coef_, atol=3e-7)
                assert_allclose(serial.coef_, singles.coef_, atol=3e-7)
                # Adding unrelated held-out data or another voxel cannot
                # alter the training-only fit of the original voxels.
                extra = [np.column_stack((y, rng.normal(size=len(y)))) for y in ys]
                extended = self.model(
                    cls, adaptive_fusion=True, voxel_batch_size=2
                ).fit(xs, extra)
                assert_allclose(serial.coef_, extended.coef_[:, :7], atol=3e-7)
                with mock.patch.object(
                    fused, "_adaptive_edge_weights", wraps=fused._adaptive_edge_weights
                ) as pilot:
                    serial.predict(np.ones((2, 6)))
                    pilot.assert_not_called()

    def test_pilots_are_bounded_batches_of_training_data(self):
        rng = np.random.default_rng(945)
        xs = [rng.normal(size=(11, 6)), rng.normal(size=(9, 6))]
        ys = [rng.normal(size=(len(x), 5)) for x in xs]
        stacked = np.vstack(ys)
        for cls in ESTIMATORS:
            with self.subTest(cls=cls.__name__):
                with mock.patch.object(
                    fused, "_adaptive_edge_weights", wraps=fused._adaptive_edge_weights
                ) as pilot:
                    model = self.model(
                        cls,
                        adaptive_fusion=True,
                        adaptive_ridge_alpha=0.4,
                        voxel_batch_size=2,
                    ).fit(xs, ys)
                self.assertEqual(pilot.call_count, 3)
                expected = reference_weights(
                    np.vstack(xs), stacked, model.curve_transform_, 0.4
                )
                for start, call in zip((0, 2, 4), pilot.call_args_list):
                    u, s, vt, batch_y, left, right, k, alpha = call.args
                    assert_array_equal(batch_y, stacked[:, start : start + 2])
                    assert_allclose(
                        fused._adaptive_edge_weights(
                            u, s, vt, batch_y, left, right, k, alpha
                        ),
                        expected[:, start : start + 2],
                        atol=1e-12,
                    )

    def test_alpha_zero_rank_deficient_and_scalar_validation(self):
        x = np.array([[1.0, 0, 0], [0, 1, 0], [1, 1, 0]])
        y = np.array([[2.0, 0], [-1, 0], [1, 0]])
        u, s, vt = linalg.svd(x, full_matrices=False)
        actual = fused._adaptive_edge_weights(
            u, s, vt, y, np.array([0, 0, 1]), np.array([1, 2, 2]), 1, 0
        )
        assert_allclose(actual, reference_weights(x, y, np.eye(1), 0), atol=1e-13)
        for cls in ESTIMATORS:
            with self.subTest(cls=cls.__name__):
                for key, values in (
                    ("adaptive_fusion", [0, 1, None, "true", np.array(True)]),
                    (
                        "adaptive_ridge_alpha",
                        [-1, np.inf, np.nan, True, "1", [1], np.array(1.0)],
                    ),
                ):
                    for value in values:
                        with (
                            self.subTest(key=key, value=value),
                            self.assertRaises(ValueError),
                        ):
                            self.model(cls, **{key: value})
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    model = cls(
                        0.1,
                        np.ones((2, 1)),
                        [0, 1],
                        adaptive_fusion=True,
                        adaptive_ridge_alpha=0,
                        tol=1e-9,
                        max_iter=20000,
                    ).fit([x], [y])
                self.assertTrue(np.all(model.converged_))
                assert_allclose(model.coef_[:, 1], 0, atol=1e-9)

    def test_main_adaptive_fit_records_options(self):
        rng = np.random.default_rng(815)
        x = rng.normal(size=(24, 3))
        y = rng.normal(size=(24, 2))
        pairs = [("task", name) for name in ("a", "b", "c")]
        scales = dict(zip(pairs, (1.0, 2.0, 3.0)))
        basis = SimpleNamespace(
            basis=np.ones((2, 1)), times=np.array([0.0, 1.0]), dt=1.0
        )
        data = SimpleNamespace(
            fmri=[y],
            events=[],
            scan_metadata=[],
        )
        args = SimpleNamespace(
            lambda_fusion=0.1,
            adaptive_fusion=True,
            adaptive_ridge_alpha=0.3,
            voxel_batch_size=1,
            n_jobs=1,
            max_iter=2000,
            tol=1e-6,
            verbose=0,
            subject="01",
            dataset="multitask",
            save_responses=False,
            save_model=True,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                main, "build_fused_designs", return_value=([x], pairs, scales)
            ),
            mock.patch.object(main, "build_scoring_masks", return_value={}),
        ):
            main.run_fused(args, None, data, basis, Path(tmp))
            with open(Path(tmp) / "r2_scores.pkl", "rb") as stream:
                scores = pickle.load(stream)
            with open(Path(tmp) / "model.pkl", "rb") as stream:
                model = pickle.load(stream)
        self.assertTrue(scores["params"]["adaptive_fusion"])
        self.assertEqual(scores["params"]["adaptive_ridge_alpha"], 0.3)
        self.assertTrue(model.adaptive_fusion)
        self.assertEqual(model.adaptive_ridge_alpha, 0.3)
        self.assertIn("condition-normalized", scores["coefficient_units"])


if __name__ == "__main__":
    unittest.main()
