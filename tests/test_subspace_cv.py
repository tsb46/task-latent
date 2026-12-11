"""Synthetic tests independent of the concurrently developed estimator."""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from task_latent.model.regression_diagnostics import (
    build_scoring_masks,
    coefficient_diagnostics,
    design_diagnostics,
    response_energy_diagnostics,
    score_scoring_masks,
    whole_run_splits,
)
from task_latent.model.subspace_cv import cross_validate
from task_latent.model.subspace_regression import DesignSVD


class CountingDesignSVD(DesignSVD):
    instances = []

    def __init__(self, X_runs, scales=None):
        super().__init__(X_runs, scales)
        self.inputs = tuple(id(x) for x in X_runs)
        self.projections = 0
        self.instances.append(self)

    def project(self, Y_runs, block_size=2048):
        self.projections += 1
        return super().project(Y_runs, block_size=block_size)


class ContractRegressor:
    """Small explicit reference for the separately implemented contract."""

    fits = []
    cached_fits = []

    def __init__(self, Q, alpha=0.0, model="regularized", block_size=2048):
        self.Q, self.alpha, self.model = Q, alpha, model

    def fit(self, X_runs, Y_runs, scales=None):
        if isinstance(X_runs, DesignSVD):
            self.fits.append((X_runs.inputs, X_runs.scales_.copy(), self.model))
            self.cached_fits.append((X_runs, Y_runs))
            scales = X_runs.scales_
            x = (X_runs.u_ * X_runs.singular_values_) @ X_runs.vt_
        else:
            self.fits.append(
                (tuple(id(x) for x in X_runs), np.asarray(scales).copy(), self.model)
            )
            x = np.vstack(X_runs) / scales
        y = X_runs.u_ @ Y_runs.uy if hasattr(Y_runs, "uy") else np.vstack(Y_runs)
        projection = self.Q @ self.Q.T
        ordinary = np.linalg.pinv(x) @ y
        self.coef_in_ = (ordinary @ projection) / scales[:, None]
        if self.model == "restricted":
            out = np.zeros_like(ordinary)
        elif self.model == "ols":
            out = ordinary @ (np.eye(y.shape[1]) - projection)
        else:
            out = np.linalg.solve(
                x.T @ x + self.alpha * np.eye(x.shape[1]), x.T @ y
            ) @ (np.eye(y.shape[1]) - projection)
        self.coef_out_ = out / scales[:, None]
        self.coef_ = self.coef_in_ + self.coef_out_
        return self

    def predict(self, X):
        return X @ self.coef_


class SubspaceCVTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = [rng.normal(size=(11 + i, 3)) * (i + 1) for i in range(6)]
        beta = rng.normal(size=(3, 5))
        self.Y = [x @ beta + rng.normal(scale=0.5, size=(len(x), 5)) for x in self.X]
        for y in self.Y:
            y[:, -1] = 4.0  # undefined R², but defined MSE
        self.Q = np.eye(5)[:, :2]
        self.labels = [("task", "a", 0), ("task", "a", 1), ("task", "b", 0)]
        self.ids = [f"run-{i}" for i in range(6)]
        ContractRegressor.fits = []
        ContractRegressor.cached_fits = []
        CountingDesignSVD.instances = []
        module = types.ModuleType("task_latent.model.subspace_regression")
        module.SubspaceRegressor = ContractRegressor
        module.DesignSVD = CountingDesignSVD
        self.patcher = patch.dict(
            sys.modules, {"task_latent.model.subspace_regression": module}
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def run_cv(self, **kw):
        args = dict(n_splits=3, seed=7, block_size=2, run_ids=self.ids)
        args.update(kw)
        return cross_validate(
            self.X, self.Y, self.Q, self.labels, [0, 1, 2], [0.1, 2.0], **args
        )

    def test_folds_scaling_and_predictions(self):
        result = self.run_cv()
        self.assertEqual(len(result["results"]), 10)
        candidates = {
            (
                entry["candidate"]["model"],
                entry["candidate"]["k"],
                entry["candidate"]["alpha"],
            )
            for entry in result["results"]
        }
        expected = {("ols", 2, 0.0)}
        expected.update(("restricted", k, 0.0) for k in (0, 1, 2))
        expected.update(
            ("regularized", k, alpha) for k in (0, 1, 2) for alpha in (0.1, 2.0)
        )
        self.assertEqual(candidates, expected)
        self.assertEqual(
            set(result),
            {
                "config",
                "splits",
                "results",
                "selected",
                "selected_by_model",
                "final_training",
                "final_model",
                "final_diagnostics",
                "final_response_energy",
            },
        )
        self.assertIsNone(result["final_response_energy"])
        self.assertFalse(result["config"]["response_energy"]["available"])
        self.assertTrue(
            all(
                "response_energy" not in f
                for c in result["results"]
                for f in c["folds"]
            )
        )
        self.assertEqual(
            sorted(i for split in result["splits"] for i in split["validation"]),
            list(range(6)),
        )
        all_fits = set(fit[0] for fit in ContractRegressor.fits)
        for split in result["splits"]:
            self.assertFalse(set(split["train"]) & set(split["validation"]))
            self.assertEqual(
                set(split["train"]) | set(split["validation"]), set(range(6))
            )
            train = split["train"]
            self.assertEqual(split["train_ids"], [self.ids[i] for i in train])
            self.assertEqual(
                split["validation_ids"], [self.ids[i] for i in split["validation"]]
            )
            expected_a = np.sqrt(
                sum(np.sum(self.X[i][:, :2] ** 2) for i in train)
                / (sum(len(self.X[i]) for i in train) * 2)
            )
            np.testing.assert_allclose(split["column_scales"][:2], expected_a)
            self.assertEqual(split["training_scales"][("task", "a")], expected_a)
            self.assertIn(tuple(id(self.X[i]) for i in train), all_fits)
        for candidate in result["results"]:
            c = candidate["candidate"]
            for fold in candidate["folds"]:
                split = fold["split"]
                self.assertEqual(
                    [r["run"] for r in fold["per_run"]], split["validation"]
                )
                self.assertEqual(fold["metrics"]["r2_valid_voxels"], 4)
                reference = ContractRegressor(
                    self.Q[:, : c["k"]], c["alpha"], c["model"]
                ).fit(
                    [self.X[i] for i in split["train"]],
                    [self.Y[i] for i in split["train"]],
                    scales=split["column_scales"],
                )
                sse = sum(
                    np.sum((self.Y[i] - reference.predict(self.X[i])) ** 2, axis=0)
                    for i in split["validation"]
                )
                self.assertAlmostEqual(
                    fold["metrics"]["mse_mean"], sse.mean() / split["validation_frames"]
                )
        np.testing.assert_allclose(
            result["final_model"].coef_,
            result["final_model"].coef_in_ + result["final_model"].coef_out_,
        )

    def test_reproducibility_and_shared_folds(self):
        a, b = self.run_cv(), self.run_cv()
        self.assertEqual(a["selected"], b["selected"])
        self.assertEqual(a["selected_by_model"], b["selected_by_model"])
        self.assertEqual(
            [s["validation"] for s in a["splits"]],
            [s["validation"] for s in b["splits"]],
        )
        expected = [s["validation"] for s in a["splits"]]
        for x, y in zip(a["results"], b["results"]):
            self.assertEqual(x["candidate"], y["candidate"])
            np.testing.assert_allclose(
                x["metrics"]["r2"],
                y["metrics"]["r2"],
                equal_nan=True,
            )
            self.assertEqual([f["split"]["validation"] for f in x["folds"]], expected)

    def test_default_run_ids_and_grid_normalization(self):
        result = cross_validate(
            self.X,
            self.Y,
            self.Q,
            self.labels,
            [2, 0, 2, 1],
            [2.0, 0.1, 2.0],
            n_splits=3,
            refit=False,
        )
        self.assertEqual(result["config"]["run_ids"], list(range(6)))
        self.assertEqual(result["config"]["k_values"], [0, 1, 2])
        self.assertEqual(result["config"]["alphas"], [0.1, 2.0])
        self.assertEqual(len(result["results"]), 10)
        for split in result["splits"]:
            self.assertEqual(split["train_ids"], split["train"])
            self.assertEqual(split["validation_ids"], split["validation"])

    def test_one_factorization_per_training_fold(self):
        result = self.run_cv()
        splits = result["splits"] + [result["final_training"]]
        self.assertEqual(len(CountingDesignSVD.instances), len(splits))
        expected = sorted(
            tuple(sorted(id(self.X[i]) for i in s["train"])) for s in splits
        )
        actual = sorted(tuple(sorted(d.inputs)) for d in CountingDesignSVD.instances)
        self.assertEqual(actual, expected)
        for design in CountingDesignSVD.instances:
            matching = [
                s
                for s in splits
                if tuple(id(self.X[i]) for i in s["train"]) == design.inputs
            ]
            self.assertTrue(
                any(
                    np.array_equal(design.scales_, s["column_scales"]) for s in matching
                )
            )
        for design in CountingDesignSVD.instances[:-1]:
            self.assertEqual(design.projections, 1)
            used = [
                projection
                for d, projection in ContractRegressor.cached_fits
                if d is design
            ]
            self.assertEqual(len(used), len(result["results"]))
            self.assertTrue(all(hasattr(projection, "uy") for projection in used))
            self.assertTrue(all(projection is used[0] for projection in used))

    def test_two_run_cv_is_single_level(self):
        from task_latent.model import subspace_cv

        self.X, self.Y, self.ids = self.X[:2], self.Y[:2], self.ids[:2]
        with patch.object(subspace_cv, "_splits", wraps=subspace_cv._splits) as splits:
            result = self.run_cv(n_splits=2)
        self.assertEqual(splits.call_count, 1)
        self.assertEqual(len(result["splits"]), 2)
        self.assertEqual(
            {tuple(s["validation"]) for s in result["splits"]}, {(0,), (1,)}
        )
        for split in result["splits"]:
            self.assertEqual(len(split["train"]), 1)
            self.assertEqual(len(split["validation"]), 1)
        self.assertFalse(any("inner" in key or "outer" in key for key in result))
        self.assertNotIn("inner_splits", result["config"])
        with self.assertRaises(TypeError):
            self.run_cv(n_splits=2, inner_splits=2)

        self.patcher.stop()
        try:
            real = self.run_cv(n_splits=2)
            self.assertEqual(len(real["splits"]), 2)
            self.assertIsNotNone(real["final_model"])
            for entry in real["results"]:
                self.assertEqual(entry["metrics"]["runs"], 2)
        finally:
            self.patcher.start()

    def test_refit_false_keeps_selection_and_full_training_scales(self):
        without = self.run_cv(refit=False)
        self.assertIsNone(without["final_model"])
        self.assertIsNone(without["final_diagnostics"])
        self.assertEqual(len(CountingDesignSVD.instances), len(without["splits"]))
        self.assertEqual(without["final_training"]["train"], list(range(6)))
        expected_a = np.sqrt(
            sum(np.sum(x[:, :2] ** 2) for x in self.X) / (sum(map(len, self.X)) * 2)
        )
        np.testing.assert_allclose(
            without["final_training"]["column_scales"][:2], expected_a
        )
        with_refit = self.run_cv(refit=True)
        self.assertEqual(without["selected"], with_refit["selected"])
        self.assertEqual(without["selected_by_model"], with_refit["selected_by_model"])
        self.assertIsNotNone(with_refit["final_model"])
        self.assertIsNotNone(with_refit["final_diagnostics"])
        for a, b in zip(without["results"], with_refit["results"]):
            np.testing.assert_allclose(
                a["metrics"]["r2"], b["metrics"]["r2"], equal_nan=True
            )

    def test_response_energy_matches_training_models_and_preserves_selection(self):
        # Two complete basis blocks, with shuffled/non-adjacent feature rows.
        self.X = [np.column_stack((x, 0.4 * x[:, 2] + x[:, 0])) for x in self.X]
        self.labels = [
            ("task", "a", 1),
            ("task", "b", 0),
            ("task", "a", 0),
            ("task", "b", 1),
        ]
        basis = np.array([[0.0, 1.0], [1.0, 0.5], [0.2, 1.5], [0.3, -0.5]])
        times = np.array([0.0, 0.2, 1.3, 3.0])
        events = []
        plain = self.run_cv()
        result = self.run_cv(
            hrf_basis=basis,
            hrf_times=times,
            min_response_energy=2.0,
            progress_callback=events.append,
        )
        self.assertEqual(result["selected"], plain["selected"])
        self.assertEqual(result["selected_by_model"], plain["selected_by_model"])
        np.testing.assert_allclose(
            result["final_model"].coef_, plain["final_model"].coef_
        )
        config = result["config"]["response_energy"]
        self.assertTrue(config["available"])
        self.assertEqual((config["time_start"], config["time_end"]), (0.0, 3.0))
        self.assertEqual(config["min_total_energy"], 2.0)
        self.assertIn("Trapezoidal", config["integration"])
        self.assertIn("training", config["provenance"])
        self.assertIn("not held-out", config["provenance"])

        def compare(actual, expected):
            self.assertEqual(set(actual), set(expected))
            for key, value in expected.items():
                if isinstance(value, np.ndarray) or isinstance(
                    value, (float, np.floating)
                ):
                    np.testing.assert_allclose(
                        actual[key], value, equal_nan=True, atol=1e-12
                    )
                else:
                    self.assertEqual(actual[key], value)

        fit_events = [e for e in events if e["event"] == "fit_end"]
        self.assertEqual(
            len(fit_events), len(result["results"]) * len(result["splits"])
        )
        for with_diag, without_diag in zip(result["results"], plain["results"]):
            self.assertEqual(with_diag["candidate"], without_diag["candidate"])
            for key in ("sse", "sst", "r2", "mse"):
                np.testing.assert_allclose(
                    with_diag["metrics"][key],
                    without_diag["metrics"][key],
                    equal_nan=True,
                )
            for fold, original in zip(with_diag["folds"], without_diag["folds"]):
                split, c = fold["split"], with_diag["candidate"]
                ref = ContractRegressor(
                    self.Q[:, : c["k"]], c["alpha"], c["model"]
                ).fit(
                    [self.X[i] for i in split["train"]],
                    [self.Y[i] for i in split["train"]],
                    scales=split["column_scales"],
                )
                expected = response_energy_diagnostics(
                    ref, self.labels, basis, times, block_size=2, min_total_energy=2.0
                )
                compare(fold["response_energy"], expected)
                for key in ("in_energy", "out_energy"):
                    np.testing.assert_allclose(
                        fold["energy"][key], original["energy"][key]
                    )
                event = fit_events.pop(0)
                for event_key, diag_key in (
                    ("response_median_out_fraction", "median_out_fraction"),
                    ("response_valid_conditions", "valid_conditions"),
                    ("response_overall_out_fraction", "overall_out_fraction"),
                ):
                    np.testing.assert_allclose(
                        event[event_key], expected[diag_key], equal_nan=True
                    )
        expected_final = response_energy_diagnostics(
            result["final_model"],
            self.labels,
            basis,
            times,
            block_size=2,
            min_total_energy=2.0,
        )
        compare(result["final_response_energy"], expected_final)
        no_refit = self.run_cv(hrf_basis=basis, hrf_times=times, refit=False)
        self.assertIsNone(no_refit["final_response_energy"])
        self.assertIn("response_energy", no_refit["results"][0]["folds"][0])
        no_hrf_events = []
        self.run_cv(refit=False, progress_callback=no_hrf_events.append)
        self.assertTrue(
            all(not any(k.startswith("response_") for k in e) for e in no_hrf_events)
        )

    def test_response_validation_precedes_splits_and_fits(self):
        from task_latent.model import subspace_cv

        basis = np.ones((3, 2))
        times = [0.0, 0.5, 2.0]
        cases = [
            {"hrf_basis": basis},
            {"hrf_times": times},
            # Existing labels have an incomplete b block for this basis.
            {"hrf_basis": basis, "hrf_times": times},
            {"hrf_basis": np.ones((3, 1)), "hrf_times": [0, 1, 1]},
            {"hrf_basis": np.ones((2, 1)), "hrf_times": times},
            {
                "hrf_basis": np.ones((3, 1)),
                "hrf_times": times,
                "min_response_energy": -1,
            },
        ]
        for options in cases:
            with (
                self.subTest(options=options),
                patch.object(subspace_cv, "_splits") as splits,
            ):
                with self.assertRaises(ValueError):
                    self.run_cv(**options)
                splits.assert_not_called()
                self.assertEqual(ContractRegressor.fits, [])
                self.assertEqual(CountingDesignSVD.instances, [])

    def test_two_run_cv_with_response_energy(self):
        self.X, self.Y, self.ids = self.X[:2], self.Y[:2], self.ids[:2]
        self.labels = [("task", "a", 0), ("task", "b", 0), ("task", "c", 0)]
        basis = np.array([[0.0], [1.0], [0.5]])
        times = [0.0, 0.3, 2.0]
        self.patcher.stop()
        try:
            plain = self.run_cv(n_splits=2)
            result = self.run_cv(n_splits=2, hrf_basis=basis, hrf_times=times)
            self.assertEqual(result["selected"], plain["selected"])
            self.assertEqual(len(result["splits"]), 2)
            for entry, reference in zip(result["results"], plain["results"]):
                np.testing.assert_allclose(
                    entry["metrics"]["r2"], reference["metrics"]["r2"], equal_nan=True
                )
                for fold in entry["folds"]:
                    self.assertEqual(len(fold["split"]["train"]), 1)
                    self.assertEqual(fold["response_energy"]["time_end"], 2.0)
            self.assertIsNotNone(result["final_response_energy"])
        finally:
            self.patcher.start()

    def test_selection_uses_pooled_r2_and_deterministic_ties(self):
        from task_latent.model.subspace_cv import _rank_key

        result = self.run_cv()
        family_order = {"ols": 0, "restricted": 1, "regularized": 2}

        def rank(entry):
            c = entry["candidate"]
            return (
                -entry["metrics"]["r2_mean"],
                family_order[c["model"]],
                c["k"],
                c["alpha"],
            )

        entries = result["results"]
        self.assertEqual(result["selected"], min(entries, key=rank)["candidate"])
        for family in family_order:
            family_entries = [e for e in entries if e["candidate"]["model"] == family]
            self.assertEqual(
                result["selected_by_model"][family],
                min(family_entries, key=rank)["candidate"],
            )
        candidates = [
            {"model": "regularized", "k": 1, "alpha": 2.0},
            {"model": "regularized", "k": 1, "alpha": 0.1},
            {"model": "regularized", "k": 0, "alpha": 2.0},
            {"model": "restricted", "k": 2, "alpha": 0.0},
            {"model": "restricted", "k": 0, "alpha": 0.0},
            {"model": "ols", "k": 2, "alpha": 0.0},
        ]
        tied = [{"candidate": c, "metrics": {"r2_mean": 0.5}} for c in candidates]
        ordered = [entry["candidate"] for entry in sorted(tied, key=_rank_key)]
        self.assertEqual(ordered, list(reversed(candidates)))

    def test_condition_and_task_window_scores_use_full_predictions(self):
        # Two tasks, including two overlapping conditions, with one run missing b.
        self.labels = [("t", "a", 0), ("t", "b", 0), ("u", "c", 0)]
        for i, x in enumerate(self.X):
            x[:] = 0
            x[[0, 1, 2], 0] = [1, 2, 1]
            if i != 0:
                x[[2, 3], 1] = [1, 3]
            x[[5, 6], 2] = [2, 1]
            if i == 0:
                x[6, 2] = 0  # one-frame windows have undefined R²
        result = self.run_cv()
        compact_keys = {"r2_mean", "mse_mean", "r2_valid_voxels", "frames", "runs"}

        def verify(record, samples, compact=True):
            if compact:
                self.assertEqual(set(record), compact_keys)
            sse = sum(((y - p) ** 2).sum(axis=0) for y, p in samples)
            sst = sum(((y - y.mean(axis=0)) ** 2).sum(axis=0) for y, _ in samples)
            raw = sum((y**2).sum(axis=0) for y, _ in samples)
            frames = sum(len(y) for y, _ in samples)
            valid = sst > np.finfo(float).eps ** 2 * frames * raw
            r2 = 1 - sse[valid] / sst[valid]
            self.assertEqual(record["frames"], frames)
            self.assertEqual(record["runs"], len(samples))
            self.assertEqual(record["r2_valid_voxels"], valid.sum())
            np.testing.assert_allclose(
                record["r2_mean"], r2.mean() if len(r2) else np.nan, equal_nan=True
            )
            np.testing.assert_allclose(record["mse_mean"], sse.mean() / frames)
            if not compact:
                np.testing.assert_allclose(record["sse"], sse)
                np.testing.assert_allclose(record["sst"], sst)
                np.testing.assert_allclose(record["mse"], sse / frames)
                np.testing.assert_allclose(record["r2"][valid], r2)
                self.assertTrue(np.isnan(record["r2"][~valid]).all())

        def collect(comp, split, candidate):
            ref = ContractRegressor(
                self.Q[:, : candidate["k"]], candidate["alpha"], candidate["model"]
            ).fit(
                [self.X[i] for i in split["train"]],
                [self.Y[i] for i in split["train"]],
                scales=split["column_scales"],
            )
            samples = {"metrics": [], "by_condition": {}, "by_task": {}}
            for run in comp["per_run"]:
                i = run["run"]
                y, pred = self.Y[i], ref.predict(self.X[i])
                verify(run["metrics"], [(y, pred)])
                samples["metrics"].append((y, pred))
                masks = {
                    "by_condition": {
                        ("t", "a"): self.X[i][:, 0] != 0,
                        ("t", "b"): self.X[i][:, 1] != 0,
                        ("u", "c"): self.X[i][:, 2] != 0,
                    },
                    "by_task": {
                        "t": np.any(self.X[i][:, :2] != 0, axis=1),
                        "u": self.X[i][:, 2] != 0,
                    },
                }
                for key, group in masks.items():
                    self.assertEqual(
                        set(run[key]),
                        {name for name, mask in group.items() if mask.any()},
                    )
                    for name, mask in group.items():
                        if mask.any():
                            pair = (y[mask], pred[mask])
                            verify(run[key][name], [pair])
                            samples[key].setdefault(name, []).append(pair)
            verify(comp["metrics"], samples["metrics"])
            for key in ("by_condition", "by_task"):
                self.assertEqual(set(comp[key]), set(samples[key]))
                for name, data in samples[key].items():
                    verify(comp[key][name], data)
            return samples

        def merge(total, samples):
            total["metrics"].extend(samples["metrics"])
            for key in ("by_condition", "by_task"):
                for name, data in samples[key].items():
                    total[key].setdefault(name, []).extend(data)

        def empty_samples():
            return {"metrics": [], "by_condition": {}, "by_task": {}}

        for candidate in result["results"]:
            total = empty_samples()
            for fold in candidate["folds"]:
                merge(total, collect(fold, fold["split"], candidate["candidate"]))
            verify(candidate["metrics"], total["metrics"], compact=False)
            for key in ("by_condition", "by_task"):
                self.assertEqual(set(candidate[key]), set(total[key]))
                for name, data in total[key].items():
                    verify(candidate[key][name], data)
            self.assertEqual(candidate["by_condition"][("t", "b")]["runs"], 5)
            self.assertEqual(candidate["by_condition"][("u", "c")]["frames"], 11)

    def test_missing_coverage_invalid_inputs_and_undefined_selection(self):
        self.X[0][:, 2] = 0
        for x in self.X[2:]:
            x[:, 2] = 0
        with self.assertRaisesRegex(ValueError, "coverage|scale"):
            self.run_cv()
        self.assertEqual(ContractRegressor.fits, [])
        self.assertEqual(CountingDesignSVD.instances, [])
        for ks, alphas, ids in (
            ([3], [1.0], None),
            ([1], [0.0], None),
            ([1], [1.0], ["same"] * 6),
        ):
            with self.subTest(ks=ks, alphas=alphas, ids=ids):
                with self.assertRaises(ValueError):
                    cross_validate(
                        self.X,
                        self.Y,
                        self.Q,
                        self.labels,
                        ks,
                        alphas,
                        n_splits=2,
                        run_ids=ids,
                    )
        self.X = [np.ones((4, 3)) for _ in range(4)]
        self.Y = [np.ones((4, 5)) for _ in range(4)]
        with self.assertRaisesRegex(ValueError, "selection is undefined"):
            cross_validate(
                self.X,
                self.Y,
                self.Q,
                self.labels,
                [1],
                [1.0],
                n_splits=2,
            )

    def test_holdout_changes_do_not_affect_its_training_fits(self):
        original = self.run_cv()
        held_out = original["splits"][0]["validation"]
        for i in held_out:
            self.X[i] = self.X[i] * 1000
            self.Y[i] = self.Y[i] * 30
        changed = self.run_cv()
        before, after = original["splits"][0], changed["splits"][0]
        np.testing.assert_array_equal(before["column_scales"], after["column_scales"])
        for a, b in zip(original["results"], changed["results"]):
            for name in ("in_energy", "out_energy"):
                np.testing.assert_allclose(
                    a["folds"][0]["energy"][name], b["folds"][0]["energy"][name]
                )

    def test_real_estimator_integration(self):
        self.patcher.stop()
        try:
            from task_latent.model.subspace_regression import SubspaceRegressor

            result = self.run_cv()
            self.assertIsInstance(result["final_model"], SubspaceRegressor)
            chosen = result["selected"]
            ref = ContractRegressor(
                self.Q[:, : chosen["k"]], chosen["alpha"], chosen["model"]
            ).fit(self.X, self.Y, scales=result["final_training"]["column_scales"])
            np.testing.assert_allclose(
                result["final_model"].coef_, ref.coef_, atol=1e-10
            )
            for entry in result["results"]:
                for fold in entry["folds"]:
                    candidate, split = entry["candidate"], fold["split"]
                    ref = ContractRegressor(
                        self.Q[:, : candidate["k"]],
                        candidate["alpha"],
                        candidate["model"],
                    ).fit(
                        [self.X[i] for i in split["train"]],
                        [self.Y[i] for i in split["train"]],
                        scales=split["column_scales"],
                    )
                    sse = sum(
                        np.sum((self.Y[i] - ref.predict(self.X[i])) ** 2, axis=0)
                        for i in split["validation"]
                    )
                    np.testing.assert_allclose(
                        fold["metrics"]["mse_mean"],
                        sse.mean() / split["validation_frames"],
                        atol=1e-10,
                    )
        finally:
            self.patcher.start()

    def test_all_real_candidates_match_uncached_reference(self):
        self.patcher.stop()
        try:
            from task_latent.model.subspace_regression import SubspaceRegressor

            # A rank-deficient training design exercises the SVD minimum-norm path.
            for x in self.X:
                x[:, 1] = 2 * x[:, 0]
            result = self.run_cv()
            for candidate in result["results"]:
                c = candidate["candidate"]
                for fold in candidate["folds"]:
                    split = fold["split"]
                    model = SubspaceRegressor(
                        self.Q[:, : c["k"]],
                        alpha=c["alpha"],
                        model=c["model"],
                        block_size=2,
                    ).fit(
                        [self.X[i] for i in split["train"]],
                        [self.Y[i] for i in split["train"]],
                        scales=split["column_scales"],
                    )
                    for run in fold["per_run"]:
                        i = run["run"]
                        expected = np.sum(
                            (self.Y[i] - model.predict(self.X[i])) ** 2, axis=0
                        )
                        np.testing.assert_allclose(
                            run["metrics"]["mse_mean"],
                            expected.mean() / len(self.Y[i]),
                            atol=1e-10,
                        )
                        mask = np.any(self.X[i][:, :2] != 0, axis=1)
                        self.assertEqual(
                            run["by_condition"][("task", "a")]["frames"],
                            int(mask.sum()),
                        )
        finally:
            self.patcher.start()

    def test_multi_basis_condition_uses_union_of_nonzero_rows(self):
        from task_latent.model.subspace_cv import _groups, _window_masks

        x = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, 0]])
        labels = [("t", "a", 0), ("t", "a", 1), ("t", "b", 0)]
        conditions, tasks = _window_masks([x], _groups(labels))[0]
        self.assertEqual(conditions[("t", "a")].tolist(), [True, True, False, False])
        self.assertEqual(tasks["t"].tolist(), [True, True, True, False])

    def test_window_threshold_is_relative_per_condition_and_run(self):
        from scipy.signal import fftconvolve
        from task_latent.model.subspace_cv import _groups, _window_masks

        labels = [("t", "a", 0), ("t", "a", 1), ("t", "b", 0), ("u", "zero", 0)]
        x = np.zeros((8, 4))
        x[:, 0] = [1e-11, 1e-10, 1.01e-10, -1, 0, 0, 0, 0]
        x[4, 1] = -0.5
        x[5, 2] = 1e-20  # small absolute values still count for their own block
        x[6, 2] = 1e-31
        conditions, tasks = _window_masks([x], _groups(labels))[0]
        self.assertEqual(
            conditions[("t", "a")].tolist(),
            [False, False, True, True, True, False, False, False],
        )
        self.assertEqual(
            conditions[("t", "b")].tolist(),
            [False, False, False, False, False, True, False, False],
        )
        self.assertFalse(conditions[("u", "zero")].any())
        self.assertEqual(
            tasks["t"].tolist(), [False, False, True, True, True, True, False, False]
        )

        impulse = np.zeros(128)
        impulse[50] = 1
        convolved = fftconvolve(impulse, np.ones(5))[:128, None]
        self.assertTrue(np.any(convolved[:50] != 0))
        mask = _window_masks([convolved], _groups([("t", "fft", 0)]))[0][0][
            ("t", "fft")
        ]
        np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(50, 55))

    def test_diagnostics_svd_and_windows(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=(3, 5)), rng.normal(size=(3, 5))
        model = types.SimpleNamespace(
            coef_in_=a, coef_out_=b, coef_=a + b, feature_labels_=self.labels
        )
        d = coefficient_diagnostics(model, leading_rank=3, block_size=2)
        u, s, vt = np.linalg.svd(b, full_matrices=False)
        np.testing.assert_allclose(d["singular_values"], s)
        np.testing.assert_allclose(
            (d["loadings"] * d["singular_values"]) @ d["spatial_maps"], b, atol=1e-12
        )
        np.testing.assert_allclose(d["out_energy"], (b * b).sum(axis=1))
        zero = coefficient_diagnostics(
            types.SimpleNamespace(coef_in_=a * 0, coef_out_=b * 0)
        )
        self.assertEqual(zero["effective_rank"], 0.0)
        self.assertTrue(np.isnan(zero["overall_out_fraction"]))
        X = np.ones((4, 3))
        Y = np.array([[0.0] * 5, [2.0] * 5, [10.0] * 5, [12.0] * 5])
        means, vox = score_scoring_masks(
            model,
            X,
            Y,
            {"all": np.ones(4, dtype=bool)},
            run_lengths=[2, 2],
            voxel_chunk_size=2,
        )
        expected = 1 - np.sum((Y - X @ model.coef_) ** 2, axis=0) / 4
        np.testing.assert_allclose(vox["all"], expected)
        self.assertAlmostEqual(means["all"], expected.mean())
        details = score_scoring_masks(
            model,
            X,
            Y,
            {"all": np.ones(4, dtype=bool)},
            run_lengths=[2, 2],
            return_details=True,
        )
        np.testing.assert_allclose(details["all"]["mse"], details["all"]["sse"] / 4)
        self.assertEqual(details["all"]["runs"], 2)
        self.assertEqual(details["all"]["r2_valid_voxels"], 5)
        meta = types.SimpleNamespace(
            scan_index=0, n_frames=4, condition_onset_offsets={"a": (1, 3)}
        )
        masks = build_scoring_masks(
            types.SimpleNamespace(scan_metadata=[meta], fmri=[Y])
        )
        self.assertEqual(masks["a"].tolist(), [False, True, True, False])
        diag = design_diagnostics(
            [np.ones((4, 1))], [("t", "c")], np.ones((2, 1)), [0, 1], [[("t", "c")]]
        )
        self.assertEqual(diag["rank"], 1)
        self.assertTrue(
            all(
                f["valid"]
                for f in whole_run_splits([[("t", "c")]] * 4, [("t", "c")], 2)
            )
        )


if __name__ == "__main__":
    unittest.main()
