import unittest
from typing import ClassVar
from unittest import mock

import numpy as np

from task_latent.model.fused_diagnostics import (
    composition_stability,
    design_diagnostics,
    fusion_summary,
    infer_task_families,
    lambda_sweep,
    whole_run_splits,
)


class RecordingRegressor:
    """Small least-squares test double implementing only the requested contract."""

    fits: ClassVar[list[dict]] = []

    def __init__(self, lambda_fusion, basis, times, **options):
        self.basis = basis
        self.lambda_fusion = lambda_fusion

    def fit(self, X_runs, Y_runs):
        type(self).fits.append(
            {
                "X": [x.copy() for x in X_runs],
                "Y": [y.copy() for y in Y_runs],
                "lambda": self.lambda_fusion,
            }
        )
        self.coef_ = np.linalg.lstsq(np.vstack(X_runs), np.vstack(Y_runs), rcond=None)[
            0
        ]
        self.curve_transform_ = np.eye(self.basis.shape[1])
        self.converged_ = np.ones(Y_runs[0].shape[1], dtype=bool)
        return self

    def predict_task(self, X, voxel_slice=None):
        return X @ self.coef_[:, voxel_slice]


class FusedDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        RecordingRegressor.fits = []
        self.pairs = [("AlphaTask", "a"), ("BetaTask", "b")]
        self.basis = np.array([[1.0], [1.0]])
        self.times = np.array([0.0, 1.0])
        rng = np.random.default_rng(42)
        self.X = [rng.normal(size=(12, 2)) for _ in range(4)]
        beta = np.array([[1.0, 2.0, 0.0], [-0.5, 0.3, 0.0]])
        self.Y = [x @ beta for x in self.X]
        self.conditions = [set(self.pairs) for _ in self.X]
        self.tasks = [{"AlphaTask", "BetaTask"} for _ in self.X]

    def test_design_rank_and_association(self):
        x = np.column_stack([np.ones(4), [1.0, -1, 1, -1]])
        result = design_diagnostics(
            [x], self.pairs, self.basis, self.times, [set(self.pairs)]
        )
        self.assertEqual(result["rank"], 2)
        self.assertTrue(np.isfinite(result["condition_number"]))
        np.testing.assert_allclose(result["raw_energy"], [4, 4])
        np.testing.assert_allclose(result["association"], [[1, 0], [0, 1]])
        self.assertEqual(result["graph_edge_count"], 1)
        self.assertEqual(result["support_runs"].tolist(), [1, 1])
        np.testing.assert_array_equal(result["cooccurrence_runs"], [[1, 1], [1, 1]])

    def test_rank_deficiency_is_detected(self):
        x = np.column_stack([np.ones(7), 2 * np.ones(7)])
        result = design_diagnostics(
            [x], self.pairs, self.basis, self.times, [set(self.pairs)]
        )
        self.assertEqual(result["rank"], 1)
        self.assertTrue(np.all(np.isfinite(result["association"])))

    def test_fold_reproducibility_and_missing_coverage(self):
        conditions = [{self.pairs[0]}, {self.pairs[0]}, {self.pairs[1]}]
        folds = whole_run_splits(conditions, self.pairs, n_splits=3, seed=7)
        self.assertEqual(
            folds, whole_run_splits(conditions, self.pairs, n_splits=3, seed=7)
        )
        self.assertEqual(sorted(i for f in folds for i in f["validation"]), [0, 1, 2])
        for f in folds:
            self.assertFalse(set(f["train"]) & set(f["validation"]))
        missing = [f for f in folds if not f["valid"]]
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["missing_training_pairs"], [self.pairs[1]])

    def test_sweep_raw_scores_constant_voxels(self):
        out = lambda_sweep(
            self.X,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            self.conditions,
            self.tasks,
            [0, 10],
            n_splits=2,
            seed=3,
            estimator_factory=RecordingRegressor,
            voxel_batch_size=1,
        )
        self.assertEqual(len(RecordingRegressor.fits), 4)
        for result in out["results"]:
            np.testing.assert_allclose(result["overall"]["r2"][:2], 1, atol=1e-12)
            self.assertTrue(np.isnan(result["overall"]["r2"][2]))
            self.assertNotIn("task_only_r2", result["overall"])
            self.assertNotIn("by_task", result)
            self.assertEqual(result["overall"]["runs"], 4)
            for fold in result["folds"]:
                self.assertEqual(fold["nonconverged_voxels"], 0)
                self.assertEqual(fold["fusion"]["informative_converged_voxels"], 2)
        for fold, recorded in zip(out["splits"], RecordingRegressor.fits[:2]):
            for x, i in zip(recorded["X"], fold["train"]):
                np.testing.assert_array_equal(x, self.X[i])
            for y, i in zip(recorded["Y"], fold["train"]):
                np.testing.assert_array_equal(y, self.Y[i])

    def test_invalid_folds_not_fitted(self):
        x = [np.column_stack([np.arange(12), np.zeros(12)]) for _ in range(2)]
        x.append(np.column_stack([np.zeros(12), np.arange(12)]))
        conditions = [{self.pairs[0]}, {self.pairs[0]}, {self.pairs[1]}]
        tasks = [{"AlphaTask"}, {"AlphaTask"}, {"BetaTask"}]
        out = lambda_sweep(
            x,
            self.Y[:3],
            self.pairs,
            self.basis,
            self.times,
            conditions,
            tasks,
            [0],
            n_splits=3,
            estimator_factory=RecordingRegressor,
        )
        self.assertEqual(len(RecordingRegressor.fits), 2)
        self.assertEqual(
            sum(
                f["status"] == "missing_training_coverage"
                for f in out["results"][0]["folds"]
            ),
            1,
        )

    def test_sweep_training_only_condition_normalization(self):
        # Per-condition pre-scaling must cancel without using held-out norms.
        pre_scaled = [x / np.array([3.0, 7.0]) for x in self.X]
        out = lambda_sweep(
            pre_scaled,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            self.conditions,
            self.tasks,
            [0],
            n_splits=2,
            seed=3,
            estimator_factory=RecordingRegressor,
            normalize_train_design=True,
        )
        self.assertTrue(out["normalize_train_design"])
        np.testing.assert_allclose(out["results"][0]["overall"]["r2"][:2], 1)
        for fold, recorded in zip(out["splits"], RecordingRegressor.fits):
            train = fold["train"]
            norms = np.sqrt(sum(np.sum(pre_scaled[i] ** 2, axis=0) for i in train))
            for x, i in zip(recorded["X"], train):
                np.testing.assert_allclose(x, pre_scaled[i] / norms)
        # Amplifying the held-out design does not affect a fold's training scales.
        val = out["splits"][0]["validation"]
        changed = [x.copy() for x in pre_scaled]
        for i in val:
            changed[i] *= 100
        RecordingRegressor.fits = []
        again = lambda_sweep(
            changed,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            self.conditions,
            self.tasks,
            [0],
            n_splits=2,
            seed=3,
            estimator_factory=RecordingRegressor,
            normalize_train_design=True,
        )
        np.testing.assert_allclose(
            out["results"][0]["folds"][0]["training_design_scales"],
            again["results"][0]["folds"][0]["training_design_scales"],
        )

    def test_sweep_adaptive_pilot_uses_fold_training_data(self):
        from task_latent.model import fused_regression

        rng = np.random.default_rng(815)
        pairs = [("task", label) for label in ("a", "b", "c")]
        xs = [rng.normal(size=(12, 3)) for _ in range(4)]
        ys = [rng.normal(size=(12, 2)) + i for i in range(4)]
        with mock.patch.object(
            fused_regression,
            "_adaptive_edge_weights",
            wraps=fused_regression._adaptive_edge_weights,
        ) as pilot:
            out = lambda_sweep(
                xs,
                ys,
                pairs,
                self.basis,
                self.times,
                [set(pairs)] * 4,
                [{"task"}] * 4,
                [0.1],
                n_splits=2,
                seed=3,
                estimator_options={
                    "adaptive_fusion": True,
                    "adaptive_ridge_alpha": 0.3,
                },
                normalize_train_design=True,
            )
        self.assertEqual(pilot.call_count, 2)
        for fold, call in zip(out["splits"], pilot.call_args_list):
            np.testing.assert_array_equal(
                call.args[3], np.vstack([ys[i] for i in fold["train"]])
            )
            self.assertEqual(call.args[7], 0.3)

    def test_fusion_uses_integrated_curve_not_coefficient_distance(self):
        class Model:
            coef_ = np.array([[0.0, 0.0, 2.0], [0.1, 0.0, 2.0]])
            converged_ = np.array([True, False, True])

        result = fusion_summary(
            Model(),
            self.pairs,
            self.basis,
            [0, 4],
            np.array([True, True, False]),
            0.15,
            1,
        )
        self.assertEqual(result["informative_converged_voxels"], 1)
        self.assertEqual(result["edges"][0]["fused_count"], 0)
        self.assertAlmostEqual(result["edges"][0]["mean_distance"], 0.2)

    def test_nonorthogonal_fusion_factor_and_voxel_subset(self):
        basis = np.array([[1.0, 1.0], [1.0, 2.0], [0.5, 3.0], [2.0, 4.0]])
        times = np.array([0.0, 0.2, 1.3, 3.0])
        weights = np.array([0.1, 0.65, 1.4, 0.85])

        class Model:
            coef_ = np.array(
                [
                    [0.0, 1.0, 2.0, 3.0],
                    [1.0, 2.0, 3.0, 4.0],
                    [1.0, 0.0, 1.0, 2.0],
                    [0.0, 0.0, 2.0, 0.0],
                ]
            )
            converged_ = np.array([True, True, False, True])
            # The summary uses the supplied basis, not an unverified attribute.
            curve_transform_ = np.eye(2)

        diff = Model.coef_[:2] - Model.coef_[2:]
        direct = np.sqrt(np.sum(weights[:, None] * (basis @ diff) ** 2, axis=0))
        tolerance = (direct[0] + direct[3]) / 2
        for batch in (1, 2, 10):
            out = fusion_summary(
                Model(),
                self.pairs,
                basis,
                times,
                [True, False, True, True],
                tolerance,
                batch,
                voxel_indices=[0, 2, 3],
            )
            edge = out["edges"][0]
            self.assertEqual(out["informative_converged_voxels"], 2)
            self.assertAlmostEqual(edge["mean_distance"], direct[[0, 3]].mean())
            self.assertEqual(
                edge["fused_count"], int(np.sum(direct[[0, 3]] <= tolerance))
            )
        empty = fusion_summary(
            Model(), self.pairs, basis, times, [True] * 4, tolerance, voxel_indices=[]
        )
        self.assertEqual(empty["edges"][0]["n_voxels"], 0)
        self.assertTrue(np.isnan(empty["edges"][0]["mean_distance"]))
        for indices in ([0, 0], [-1], [4], [1.5], [[0]]):
            with (
                self.subTest(indices=indices),
                self.assertRaisesRegex(ValueError, "voxel_indices"),
            ):
                fusion_summary(
                    Model(),
                    self.pairs,
                    basis,
                    times,
                    [True] * 4,
                    tolerance,
                    voxel_indices=indices,
                )
        with self.assertRaises(ValueError):
            fusion_summary(
                Model(), self.pairs, basis, [0, 1, 1, 2], [True] * 4, tolerance
            )
        with self.assertRaises(ValueError):
            fusion_summary(Model(), self.pairs, basis, times, [True] * 3, tolerance)

    def test_fusion_factor_supports_rank_deficient_basis(self):
        basis = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])

        class Model:
            coef_ = np.array([[1.0], [2.0], [0.0], [1.0]])
            converged_ = True

        out = fusion_summary(Model(), self.pairs, basis, [0.0, 1.0, 2.0], [True], 0.0)
        expected = np.sqrt(
            np.sum(np.array([0.5, 1.0, 0.5]) * (basis @ [1.0, 1.0]) ** 2)
        )
        self.assertAlmostEqual(out["edges"][0]["mean_distance"], expected)

    def test_sweep_real_estimator_contract(self):
        try:
            from task_latent.model.fused_regression import FusedResponseRegressorSCS
        except ImportError:
            self.skipTest("parallel fused estimator is not available")
        if not hasattr(FusedResponseRegressorSCS, "predict_task"):
            self.skipTest("fused estimator predict_task API is not available yet")
        out = lambda_sweep(
            self.X,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            self.conditions,
            self.tasks,
            [0, 0.1],
            n_splits=2,
            seed=3,
            estimator_factory=FusedResponseRegressorSCS,
            voxel_batch_size=1,
            estimator_options={"voxel_batch_size": 2, "max_iter": 2000, "tol": 1e-6},
        )
        np.testing.assert_allclose(
            out["results"][0]["overall"]["r2"][:2], 1, atol=1e-12
        )
        self.assertTrue(np.all(out["results"][1]["overall"]["r2"][:2] > 0.99))
        self.assertEqual(len(out["results"][1]["folds"][0]["fusion"]["edges"]), 1)

    def test_composition_removes_mixed_runs_and_restricts_graph(self):
        x = [self.X[0].copy(), self.X[1].copy(), self.X[2].copy(), self.X[3].copy()]
        x[0][:, 1] = 0
        x[1][:, 0] = 0
        x[3][:, 0] = 0
        conditions = [
            {self.pairs[0]},
            {self.pairs[1]},
            set(self.pairs),
            {self.pairs[1]},
        ]
        tasks = [{"AlphaTask"}, {"BetaTask"}, {"AlphaTask", "BetaTask"}, {"BetaTask"}]
        out = composition_stability(
            x,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            conditions,
            tasks,
            [0],
            estimator_factory=RecordingRegressor,
            voxel_indices=[0, 1],
            voxel_batch_size=1,
        )
        alpha, beta = out["results"][0]["holdouts"]
        self.assertEqual(alpha["retained_runs"], [1, 3])
        self.assertEqual(alpha["removed_runs"], [0, 2])
        self.assertEqual(alpha["retained_pairs"], [self.pairs[1]])
        self.assertEqual(beta["retained_runs"], [0])
        self.assertEqual(beta["retained_pairs"], [self.pairs[0]])
        self.assertEqual(
            [fit["X"][0].shape[1] for fit in RecordingRegressor.fits], [2, 1, 1]
        )
        np.testing.assert_array_equal(RecordingRegressor.fits[1]["X"][0], x[1][:, 1:2])
        self.assertEqual(alpha["edge_changes"], [])

    def test_families_unavailable_and_explicit_override(self):
        self.assertEqual(
            infer_task_families(
                ["ArchiSocial2", "ArchiSpatial", "RSVPLanguage", "foo_bar"],
                {"foo_bar": "custom"},
            ),
            {
                "ArchiSocial2": "archi",
                "ArchiSpatial": "archi",
                "RSVPLanguage": "rsvp",
                "foo_bar": "custom",
            },
        )
        out = composition_stability(
            self.X,
            self.Y,
            self.pairs,
            self.basis,
            self.times,
            self.conditions,
            self.tasks,
            [0],
            level="family",
            estimator_factory=RecordingRegressor,
        )
        self.assertTrue(
            all(h["status"] == "unavailable" for h in out["results"][0]["holdouts"])
        )
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(len(RecordingRegressor.fits), 0)
        one = composition_stability(
            [x[:, :1] for x in self.X],
            self.Y,
            self.pairs[:1],
            self.basis,
            self.times,
            [{self.pairs[0]}] * 4,
            [{"AlphaTask"}] * 4,
            [0],
            estimator_factory=RecordingRegressor,
        )
        self.assertEqual(one["status"], "unavailable")

    def test_composition_reports_retained_edge_distances(self):
        rng = np.random.default_rng(7)
        pairs = [("Alpha", "a"), ("Beta", "b"), ("Gamma", "c")]
        conditions = [{pairs[0]}, {pairs[1], pairs[2]}, {pairs[0], pairs[1]}]
        tasks = [{p[0] for p in present} for present in conditions]
        X = []
        for present in conditions:
            x = rng.normal(size=(12, 3))
            for i, pair in enumerate(pairs):
                if pair not in present:
                    x[:, i] = 0
            X.append(x)
        Y = [x @ np.array([[1.0, 2.0], [2.0, 3.0], [2.0, 3.0]]) + 4 for x in X]
        out = composition_stability(
            X,
            Y,
            pairs,
            self.basis,
            self.times,
            conditions,
            tasks,
            [0],
            estimator_factory=RecordingRegressor,
            fusion_tolerance=1e-8,
        )
        alpha = out["results"][0]["holdouts"][0]
        self.assertEqual(alpha["retained_runs"], [1])
        self.assertEqual(len(alpha["edge_changes"]), 1)
        self.assertEqual(alpha["edge_changes"][0]["pair_i"], pairs[1])
        self.assertEqual(alpha["edge_changes"][0]["pair_j"], pairs[2])
        self.assertAlmostEqual(alpha["edge_changes"][0]["changed_fraction"], 0)
        np.testing.assert_array_equal(RecordingRegressor.fits[1]["X"][0], X[1][:, 1:])

    def test_composition_extra_task_identity_and_curve_distances(self):
        rng = np.random.default_rng(99)
        pairs = [("Alpha", "a"), ("Beta", "b"), ("Gamma", "c")]
        conditions = [{pairs[0]}, {pairs[1], pairs[2]}, {pairs[1], pairs[2]}]
        # Alpha is present in run 1 even though that run has no Alpha condition.
        tasks = [{"Alpha"}, {"Alpha", "Beta", "Gamma"}, {"Beta", "Gamma"}]
        basis = np.array([[1.0, 1.0], [1.0, 2.0], [0.5, 3.0], [2.0, 4.0]])
        times = np.array([0.0, 0.2, 1.3, 3.0])
        weights = np.array([0.1, 0.65, 1.4, 0.85])
        X = []
        for present in conditions:
            x = rng.normal(size=(12, 6))
            for i, pair in enumerate(pairs):
                if pair not in present:
                    x[:, 2 * i : 2 * i + 2] = 0
            X.append(x)
        beta = rng.normal(size=(6, 2))
        Y = [x @ beta + rng.normal(size=(12, 2)) * 0.1 for x in X]
        out = composition_stability(
            X,
            Y,
            pairs,
            basis,
            times,
            conditions,
            tasks,
            [0],
            estimator_factory=RecordingRegressor,
            voxel_indices=[1],
            voxel_batch_size=1,
        )
        alpha = out["results"][0]["holdouts"][0]
        self.assertEqual(alpha["removed_runs"], [0, 1])
        self.assertEqual(alpha["retained_runs"], [2])
        full = RecordingRegressor(0, basis, times).fit(X, Y).coef_
        reduced = RecordingRegressor(0, basis, times).fit([X[2][:, 2:]], [Y[2]]).coef_
        norm = lambda d: np.sqrt(np.sum(weights * (basis @ d) ** 2))
        self.assertAlmostEqual(
            alpha["curve_changes"][0]["mean_curve_distance"],
            norm(full[2:4, 1] - reduced[:2, 1]),
        )
        edge = alpha["edge_changes"][0]
        self.assertAlmostEqual(
            edge["full_mean_distance"], norm(full[2:4, 1] - full[4:6, 1])
        )
        self.assertAlmostEqual(
            edge["retained_mean_distance"], norm(reduced[:2, 1] - reduced[2:4, 1])
        )

    def test_invalid_presence_and_inputs(self):
        with self.assertRaisesRegex(ValueError, "nonzero block"):
            design_diagnostics(
                self.X,
                self.pairs,
                self.basis,
                self.times,
                [{self.pairs[0]}] * 4,
            )
        with self.assertRaisesRegex(ValueError, "run_tasks"):
            lambda_sweep(
                self.X,
                self.Y,
                self.pairs,
                self.basis,
                self.times,
                self.conditions,
                [{"AlphaTask"}] * 4,
                [0],
                n_splits=2,
                estimator_factory=RecordingRegressor,
            )
        with self.assertRaises(ValueError):
            whole_run_splits(self.conditions, self.pairs, n_splits=5)

    def test_lambda_sweep_verbose_is_opt_in(self):
        import contextlib
        import io

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            lambda_sweep(
                self.X,
                self.Y,
                self.pairs,
                self.basis,
                self.times,
                self.conditions,
                self.tasks,
                [0],
                n_splits=2,
                seed=3,
                estimator_factory=RecordingRegressor,
            )
        self.assertEqual(stdout.getvalue(), "")

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            lambda_sweep(
                self.X,
                self.Y,
                self.pairs,
                self.basis,
                self.times,
                self.conditions,
                self.tasks,
                [0],
                n_splits=2,
                seed=3,
                estimator_factory=RecordingRegressor,
                verbose=True,
            )
        output = stdout.getvalue()
        self.assertIn("[lambda_sweep] lambda", output)
        self.assertIn("fold_stats", output)
        self.assertIn("lambda_stats", output)
