"""Tests for the model-agnostic cross-validation module."""

import unittest
from typing import assert_type

import numpy as np

from task_latent.model.cv import (
    cross_validate,
    param_candidates,
    run_splits,
    score_runs,
)
from task_latent.model.nn_regression import NuclearNormRegressor


class Ridge:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, Y):
        self.coef_ = np.linalg.solve(X.T @ X + self.alpha * np.eye(X.shape[1]), X.T @ Y)
        return self

    def predict(self, X):
        return X @ self.coef_


def synthetic(n_runs=6, frames=30, p=4, v=7):
    rng = np.random.default_rng(0)
    B = rng.normal(size=(p, v))
    X = [rng.normal(size=(frames, p)) for _ in range(n_runs)]
    Y = [x @ B + 0.1 * rng.normal(size=(frames, v)) for x in X]
    return X, Y


class CrossValidationTests(unittest.TestCase):
    def test_param_candidates(self):
        self.assertEqual(
            len(param_candidates({"a": [1, 2], "b": [3, 4, 5], "c": 0})), 6
        )
        self.assertEqual(param_candidates([{"a": 1}, {"a": 2}]), [{"a": 1}, {"a": 2}])
        with self.assertRaises(ValueError):
            param_candidates({"a": []})

    def test_splits_are_disjoint_and_cover_runs(self):
        splits = run_splits(7, 3, seed=1)
        held_out = sorted(i for s in splits for i in s["validation"])
        self.assertEqual(held_out, list(range(7)))
        for s in splits:
            self.assertFalse(set(s["train"]) & set(s["validation"]))
        with self.assertRaises(ValueError):
            run_splits(3, 4)

    def test_selects_better_hyperparameter_and_pools_scores(self):
        X, Y = synthetic()
        windows = {("t",): [np.arange(len(x)) < 15 for x in X]}
        cv = cross_validate(
            Ridge, {"alpha": [1e-3, 1e6]}, X, Y, n_splits=3, windows=windows
        )
        self.assertEqual(cv["selected"], {"alpha": 1e-3})
        low, high = cv["results"]
        self.assertGreater(low["metrics"]["r2_mean"], 0.9)
        self.assertLess(high["metrics"]["r2_mean"], 0.1)
        self.assertEqual(low["metrics"]["runs"], 6)
        self.assertEqual(low["by_window"][("t",)]["frames"], 6 * 15)
        self.assertEqual(len(low["folds"]), 3)

    def test_works_with_nuclear_norm_regressor_grid(self):
        X, Y = synthetic()
        cv = cross_validate(
            NuclearNormRegressor,
            {"lambda_nuclear": [0.0, 5.0], "lambda_l2": [0.1], "gamma": [0, 1]},
            X,
            Y,
            n_splits=2,
        )
        self.assertEqual(len(cv["results"]), 4)
        self.assertIn("lambda_nuclear", cv["selected"])

    def test_score_runs_matches_manual_r2(self):
        X, Y = synthetic(n_runs=2)
        model = Ridge(0.1).fit(np.vstack(X), np.vstack(Y))
        overall, _ = score_runs(model.predict, X, Y)
        sse = sum(np.sum((y - model.predict(x)) ** 2, axis=0) for x, y in zip(X, Y))
        sst = sum(np.sum((y - y.mean(0)) ** 2, axis=0) for y in Y)
        np.testing.assert_allclose(overall["r2"], 1 - sse / sst)

    def test_validation_errors(self):
        X, Y = synthetic(n_runs=3)
        with self.assertRaises(ValueError):
            cross_validate(Ridge, {"alpha": [1]}, X, Y[:2])
        with self.assertRaises(ValueError):
            cross_validate(Ridge, {"alpha": [1]}, X, Y, run_ids=[0, 0, 1])

    def test_fit_sees_only_training_runs(self):
        X, Y = synthetic(n_runs=6, frames=30)
        seen = []

        class Recorder(Ridge):
            def fit(self, X, Y):
                seen.append(len(X))
                return super().fit(X, Y)

        cross_validate(Recorder, {"alpha": [1.0]}, X, Y, n_splits=3)
        self.assertEqual(seen, [4 * 30] * 3)

    def test_explicit_candidates_progress_and_tie_break(self):
        X, Y = synthetic(n_runs=4)
        events = []
        cv = cross_validate(
            Ridge,
            [{"alpha": 0.5}, {"alpha": 0.5}],
            X,
            Y,
            n_splits=2,
            progress=events.append,
        )
        self.assertEqual(len(events), 4)
        self.assertEqual({e["n_candidates"] for e in events}, {2})
        self.assertEqual(cv["selected"], {"alpha": 0.5})
        self.assertEqual(
            cv["results"][0]["metrics"]["r2_mean"],
            cv["results"][1]["metrics"]["r2_mean"],
        )

    def test_window_scores_use_window_frames_only(self):
        X, Y = synthetic(n_runs=2)
        model = Ridge(0.1).fit(np.vstack(X), np.vstack(Y))
        masks = [np.arange(30) < 10, None]
        _, by_window = score_runs(model.predict, X, Y, {"w": masks})
        y, pred = Y[0][:10], model.predict(X[0])[:10]
        expected = 1 - np.sum((y - pred) ** 2, 0) / np.sum((y - y.mean(0)) ** 2, 0)
        self.assertEqual(by_window["w"]["frames"], 10)
        self.assertEqual(by_window["w"]["runs"], 1)
        np.testing.assert_allclose(by_window["w"]["r2"], expected)

    def test_tuple_window_keys_keep_their_type(self):
        X, Y = synthetic(n_runs=2)
        model = Ridge(0.1).fit(np.vstack(X), np.vstack(Y))
        masks: dict[tuple[str, ...], list[np.ndarray | None]] = {
            ("task",): [np.ones(len(X[0]), dtype=bool), None]
        }
        _, by_window = score_runs(model.predict, X, Y, masks)
        key = assert_type(next(iter(by_window)), tuple[str, ...])
        self.assertEqual(key, ("task",))
        self.assertEqual(by_window[key]["frames"], len(X[0]))

    def test_diagnostics_hook_reaches_folds_and_progress(self):
        X, Y = synthetic(n_runs=4)
        events = []
        cv = cross_validate(
            NuclearNormRegressor,
            {"lambda_nuclear": [1.0], "lambda_l2": [0.1]},
            X,
            Y,
            n_splits=2,
            diagnostics=lambda m: {"effective_rank": m.get_effective_rank()},
            progress=events.append,
        )
        fold_values = [f["effective_rank"] for f in cv["results"][0]["folds"]]
        self.assertEqual(fold_values, [e["effective_rank"] for e in events])
        self.assertTrue(all(v > 0 for v in fold_values))

    def test_invalid_predictions_rejected(self):
        X, Y = synthetic(n_runs=2)
        with self.assertRaises(ValueError):
            score_runs(lambda x: np.full((len(x), 3), np.nan), X, Y)
        with self.assertRaises(ValueError):
            cross_validate(Ridge, {"alpha": [1]}, X, Y, windows={"w": [None]})


if __name__ == "__main__":
    unittest.main()
