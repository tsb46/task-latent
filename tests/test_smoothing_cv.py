"""Synthetic tests for leakage-free smoothing cross-validation."""

import inspect
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import numpy as np
import pandas as pd

import task_latent.model.basis as basis_module
import tune_lambda
from main import build_run_designs
from task_latent.dataset.loader import Dataset, ScanMetadata
from task_latent.model.nn_regression import RowSpaceNuclearNormRegressor
from task_latent.model.regression_diagnostics import lambda_sweep


class LegacyRegressor:
    """Strict legacy signature also records the exact matrices used for fitting."""

    fits: ClassVar[list[Any]] = []

    def __init__(self, lambda_nuclear, lambda_l2):
        self.lambda_l2 = lambda_l2

    def fit(self, X, Y):
        self.fits.append((X.copy(), Y.copy()))
        self.coef_ = np.linalg.solve(
            X.T @ X + (self.lambda_l2 + 0.1) * np.eye(X.shape[1]), X.T @ Y
        )
        self.s_ = np.linalg.svd(self.coef_, compute_uv=False)
        self.n_iter_ = 1
        return self

    def get_rank(self):
        return int(np.count_nonzero(self.s_ > 1e-10))

    def get_effective_rank(self):
        return float(self.get_rank())


class SmoothRegressor(LegacyRegressor):
    fits: ClassVar[list[Any]] = []

    def __init__(self, lambda_nuclear, lambda_l2, lambda_smooth=0):
        super().__init__(lambda_nuclear, lambda_l2)
        self.lambda_smooth = lambda_smooth

    def fit(self, X, Y, *, smoothness_matrix=None):
        self.fits.append(
            (
                X.copy(),
                None if smoothness_matrix is None else smoothness_matrix.copy(),
                self.lambda_smooth,
            )
        )
        penalty = (
            0 if smoothness_matrix is None else self.lambda_smooth * smoothness_matrix
        )
        self.coef_ = np.linalg.solve(
            X.T @ X + (self.lambda_l2 + 0.1) * np.eye(X.shape[1]) + penalty, X.T @ Y
        )
        self.s_ = np.linalg.svd(self.coef_, compute_uv=False)
        self.n_iter_ = 1
        return self


def fake_smoothness_matrix(basis, times, scales, duration_sec=None):
    # Pair-major blocks, with unequal feature penalties to reveal ordering errors.
    block = np.diag(np.arange(1, basis.shape[1] + 1, dtype=float))
    result = np.zeros((len(scales) * basis.shape[1],) * 2)
    for i, scale in enumerate(scales):
        sl = slice(i * basis.shape[1], (i + 1) * basis.shape[1])
        result[sl, sl] = block / scale**2
    return result


class SmoothingCVTests(unittest.TestCase):
    def setUp(self):
        LegacyRegressor.fits.clear()
        SmoothRegressor.fits.clear()
        self.pairs = [("task", "a"), ("task", "b")]
        self.basis = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        self.times = np.array([0.0, 1.0, 2.0])
        self.X = [
            np.array(
                [[1.0, 2.0, 3.0, 1.0], [2.0, -1.0, 1.0, 4.0], [-1.0, 1.0, 2.0, -2.0]]
            )
            * factor
            for factor in (1.0, 2.0, 5.0, 10.0)
        ]
        self.Y = [x @ np.array([[1.0], [2.0], [-1.0], [0.5]]) for x in self.X]
        self.conditions = [set(self.pairs) for _ in self.X]
        self.tasks = [{"task"} for _ in self.X]

    def sweep(self, **kwargs):
        return lambda_sweep(
            self.X,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            self.conditions,
            self.tasks,
            [0.0],
            [0.5],
            n_splits=2,
            **kwargs,
        )

    def test_training_only_normalization_and_disabled_legacy_estimator(self):
        original = [x.copy() for x in self.X]
        result = self.sweep(
            estimator_factory=LegacyRegressor, normalize_training_designs=True
        )
        candidate = result["results"][0]
        self.assertEqual(candidate["lambda_smooth"], 0.0)
        for fold, (x_fit, _) in zip(candidate["folds"], LegacyRegressor.fits):
            scales = np.array(
                [
                    np.linalg.norm(
                        np.vstack(
                            [self.X[i][:, j * 2 : (j + 1) * 2] for i in fold["train"]]
                        )
                    )
                    for j in range(2)
                ]
            )
            np.testing.assert_allclose(list(fold["training_scales"].values()), scales)
            np.testing.assert_allclose(
                x_fit,
                np.vstack([self.X[i] for i in fold["train"]]) / np.repeat(scales, 2),
            )
            coef = np.linalg.solve(
                x_fit.T @ x_fit + 0.6 * np.eye(4),
                x_fit.T @ np.vstack([self.Y[i] for i in fold["train"]]),
            )
            expected_ssr = sum(
                np.sum(
                    (self.Y[i] - (self.X[i] / np.repeat(scales, 2)) @ coef) ** 2, axis=0
                )
                for i in fold["validation"]
            )
            np.testing.assert_allclose(fold["ssr"], expected_ssr)
        for before, after in zip(original, self.X):
            np.testing.assert_array_equal(before, after)

    def test_matrix_scaling_grid_order_and_smoothing_forwarding(self):
        calls = []

        def builder(basis, times, scales, duration_sec=None):
            calls.append((scales.copy(), duration_sec))
            return fake_smoothness_matrix(basis, times, scales, duration_sec)

        with patch.object(
            basis_module, "build_smoothness_matrix", builder, create=True
        ):
            result = self.sweep(
                estimator_factory=SmoothRegressor,
                normalize_training_designs=True,
                lambdas_smooth=[0.0, 3.0],
                smoothness_duration_sec=1.5,
            )
        self.assertEqual([r["lambda_smooth"] for r in result["results"]], [0.0, 3.0])
        self.assertEqual(len(calls), 2)  # No construction for zero smoothing.
        for (scales, duration), fold, (_, penalty, strength) in zip(
            calls, result["results"][1]["folds"], SmoothRegressor.fits[2:]
        ):
            np.testing.assert_allclose(scales, list(fold["training_scales"].values()))
            np.testing.assert_allclose(
                penalty, fake_smoothness_matrix(self.basis, self.times, scales)
            )
            self.assertEqual(duration, 1.5)
            self.assertEqual(strength, 3.0)
        self.assertFalse(
            np.allclose(
                result["results"][0]["overall"]["ssr"],
                result["results"][1]["overall"]["ssr"],
            )
        )

    def test_heldout_design_cannot_change_training_scales_or_fit(self):
        first = self.sweep(
            estimator_factory=LegacyRegressor, normalize_training_designs=True
        )
        train_fit = LegacyRegressor.fits[0][0].copy()
        fold = first["results"][0]["folds"][0]
        for i in fold["validation"]:
            self.X[i] *= 100
        LegacyRegressor.fits.clear()
        second = self.sweep(
            estimator_factory=LegacyRegressor, normalize_training_designs=True
        )
        self.assertEqual(
            fold["training_scales"], second["results"][0]["folds"][0]["training_scales"]
        )
        np.testing.assert_array_equal(train_fit, LegacyRegressor.fits[0][0])

    def test_legacy_positional_call_and_ranking(self):
        result = lambda_sweep(
            self.X,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            self.conditions,
            self.tasks,
            [0.0],
            [0.5],
            2,
            0,
            LegacyRegressor,
            {},
            2,
            False,
        )
        for fold, (x_fit, _) in zip(
            result["results"][0]["folds"], LegacyRegressor.fits
        ):
            np.testing.assert_array_equal(
                x_fit, np.vstack([self.X[i] for i in fold["train"]])
            )
        base = result["results"][0]
        ranked = tune_lambda.rank_lambda_results(
            {"results": [dict(base, lambda_smooth=2.0), dict(base, lambda_smooth=0.0)]}
        )
        self.assertEqual(tune_lambda.select_best_lambda(ranked), (0.0, 0.5, 0.0))

    def test_unscaled_designs_use_unit_penalty_scales(self):
        with patch.object(
            basis_module, "build_smoothness_matrix", fake_smoothness_matrix, create=True
        ):
            result = self.sweep(estimator_factory=SmoothRegressor, lambdas_smooth=[1.0])
        for fold, (x_fit, penalty, _) in zip(
            result["results"][0]["folds"], SmoothRegressor.fits
        ):
            np.testing.assert_allclose(
                x_fit, np.vstack([self.X[i] for i in fold["train"]])
            )
            self.assertEqual(list(fold["training_scales"].values()), [1.0, 1.0])
            np.testing.assert_allclose(
                penalty, fake_smoothness_matrix(self.basis, self.times, np.ones(2))
            )

    def test_missing_coverage_and_zero_training_scale_are_visible(self):
        self.conditions[0].remove(self.pairs[1])
        self.X[0][:, 2:] = 0
        for x in self.X:
            x[:, :2] = 0
        result = self.sweep(
            estimator_factory=LegacyRegressor, normalize_training_designs=True
        )
        for fold in result["results"][0]["folds"]:
            self.assertEqual(fold["status"], "invalid_training_scale")
            self.assertIn(self.pairs[0], fold["invalid_training_scale_pairs"])
        self.assertEqual(len(LegacyRegressor.fits), 0)
        self.conditions = [{self.pairs[0]} for _ in self.X]
        for x in self.X:
            x[:, 2:] = 0
        result = self.sweep(
            estimator_factory=LegacyRegressor, normalize_training_designs=True
        )
        self.assertTrue(
            all(
                f["status"] == "missing_training_coverage"
                for f in result["results"][0]["folds"]
            )
        )
        self.assertTrue(
            all(
                self.pairs[1] in f["missing_training_pairs"]
                for f in result["results"][0]["folds"]
            )
        )

    def test_invalid_smoothing_grid_and_duration(self):
        for grid in ([], [-1], [float("nan")], [float("inf")]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                self.sweep(lambdas_smooth=grid)
        for duration in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                self.sweep(smoothness_duration_sec=duration)

    def test_real_estimator_without_smoothing(self):
        result = self.sweep(
            normalize_training_designs=True,
            estimator_options={"max_iter": 200, "tol": 1e-8},
        )
        self.assertTrue(
            all(f["status"] == "scored" for f in result["results"][0]["folds"])
        )
        self.assertTrue(np.isfinite(result["results"][0]["overall"]["ssr"]).all())

    @unittest.skipUnless(
        hasattr(basis_module, "build_smoothness_matrix")
        and "smoothness_matrix"
        in inspect.signature(RowSpaceNuclearNormRegressor.fit).parameters,
        "Smoothness basis and estimator integration not yet available",
    )
    def test_real_estimator_with_smoothness(self):
        result = self.sweep(
            lambdas_smooth=[0.0, 1.0],
            normalize_training_designs=True,
            estimator_options={"max_iter": 200, "tol": 1e-8},
        )
        self.assertTrue(
            all(f["status"] == "scored" for r in result["results"] for f in r["folds"])
        )
        self.assertTrue(np.isfinite(result["results"][1]["overall"]["ssr"]).all())

    def test_cli_raw_design_and_report(self):
        events = [
            pd.DataFrame({"task": ["task", "task"], "trial_type": ["a", "b"]})
            for _ in self.X
        ]
        data = SimpleNamespace(
            fmri=self.Y,
            events=events,
            scan_metadata=[
                SimpleNamespace(label="task", session="s", run=str(i)) for i in range(4)
            ],
        )
        labels = [(task, cond, k) for task, cond in self.pairs for k in range(2)]
        fake_basis = SimpleNamespace(basis=self.basis, times=self.times)
        real_sweep = lambda_sweep

        def sweep_with_fake(*args, **kwargs):
            kwargs["estimator_factory"] = SmoothRegressor
            kwargs["estimator_options"] = {}
            return real_sweep(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.pkl"
            args = tune_lambda.build_parser().parse_args(
                [
                    "-s",
                    "01",
                    "-d",
                    "language",
                    "--lambda-nuclear",
                    "0",
                    "--lambda-l2",
                    "0.5",
                    "--lambda_smooth",
                    "0",
                    "3",
                    "--n-splits",
                    "2",
                    "--out",
                    str(out),
                ]
            )
            with (
                patch.object(tune_lambda, "DataLoader") as loader,
                patch.object(tune_lambda, "HRFBasis") as cls,
                patch.object(
                    tune_lambda,
                    "build_run_designs",
                    return_value=(dict(enumerate(self.X)), labels, {}),
                ) as designs,
                patch.object(tune_lambda, "lambda_sweep", side_effect=sweep_with_fake),
                patch.object(
                    basis_module,
                    "build_smoothness_matrix",
                    fake_smoothness_matrix,
                    create=True,
                ),
            ):
                loader.return_value.load.return_value = data
                cls.return_value.create.return_value = fake_basis
                report = tune_lambda.run(args)
            self.assertFalse(designs.call_args.kwargs["normalize_condition_groups"])
            self.assertEqual(designs.call_args.kwargs["regressor_type"], "duration")
            self.assertEqual(report["provenance"]["regressor_type"], "duration")
            self.assertEqual(report["provenance"]["lambda_smooth_grid"], [0.0, 3.0])
            self.assertIn("training runs", report["provenance"]["design_normalization"])
            self.assertIn("lambda_smooth", report["best_parameters"])
            self.assertTrue(out.exists())

    def test_cli_regressor_types_construct_real_designs(self):
        rng = np.random.default_rng(42)
        events = [
            pd.DataFrame(
                {
                    "task": ["task", "task"],
                    "trial_type": ["a", "a"],
                    "onset": [2.0, 20.0],
                    "duration": [4.0, 4.0],
                }
            )
            for _ in range(2)
        ]
        data = Dataset(
            fmri=[rng.normal(size=(45, 2)) for _ in events],
            events=events,
            scan_metadata=[
                ScanMetadata(
                    label="task",
                    conditions=["a"],
                    tr=1.0,
                    n_frames=45,
                    session="s",
                    run=str(i),
                    scan_index=i,
                    condition_onset_offsets={},
                )
                for i in range(2)
            ],
            task_conditions=["a"],
            subject="01",
            normalize=True,
        )
        seen_designs = {}
        for kind in ("duration", "onset"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "report.pkl"
                args = tune_lambda.build_parser().parse_args(
                    [
                        "-s",
                        "01",
                        "-d",
                        "language",
                        "--lambda-nuclear",
                        "0",
                        "--lambda-l2",
                        "0.5",
                        "--n-splits",
                        "2",
                        "--regressor_type",
                        kind,
                        "--out",
                        str(path),
                    ]
                )
                with (
                    patch.object(tune_lambda, "DataLoader") as loader,
                    patch.object(
                        tune_lambda, "lambda_sweep", wraps=lambda_sweep
                    ) as sweep,
                ):
                    loader.return_value.load.return_value = data
                    report = tune_lambda.run(args)
                self.assertEqual(report["provenance"]["regressor_type"], kind)
                with path.open("rb") as stream:
                    self.assertEqual(
                        pickle.load(stream)["provenance"]["regressor_type"], kind
                    )
                self.assertTrue(sweep.call_args.kwargs["normalize_training_designs"])
                raw_designs = sweep.call_args.args[0]
                seen_designs[kind] = raw_designs[0]
                basis = tune_lambda.HRFBasis(
                    duration_sec=30.0,
                    knots_per_sec=0.25,
                    knot_spacing="uniform",
                    basis_type="cr",
                    zero_at_onset=True,
                ).create()
                expected, _, _ = build_run_designs(
                    data, basis, normalize_condition_groups=False, regressor_type=kind
                )
                for index, design in enumerate(raw_designs):
                    np.testing.assert_allclose(design, expected[index])
                for fold in report["lambda_sweep"]["results"][0]["folds"]:
                    self.assertEqual(fold["status"], "scored")
                    scale = np.linalg.norm(
                        np.vstack([raw_designs[i] for i in fold["train"]])
                    )
                    self.assertAlmostEqual(
                        fold["training_scales"][("task", "a")], scale
                    )
        self.assertGreater(
            np.linalg.norm(seen_designs["onset"] - seen_designs["duration"]), 1.0
        )


if __name__ == "__main__":
    unittest.main()
