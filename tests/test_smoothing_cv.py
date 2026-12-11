"""Exercise the tuning CLI with synthetic task and independent rest runs."""

import contextlib
import csv
import io
import pickle
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import nibabel as nib
import numpy as np
import pandas as pd

import main as fit_cli
import tune_lambda
from task_latent.dataset.loader import Dataset, ScanMetadata
from task_latent.model.basis import HRFBasis
from task_latent.model.subspace_regression import SubspaceRegressor


class SyntheticLoader:
    """Loader boundary only is mocked; all modeling and output code is real."""

    def __init__(self, dataset, subject, exclude_rest=True):
        if (dataset, subject) != ("language", "01"):
            raise AssertionError("unexpected subject or dataset")
        self.exclude_rest = exclude_rest
        self.mask = nib.Nifti1Image(
            np.array([[[1], [0]], [[1], [1]]], dtype=np.uint8), np.eye(4)
        )
        self.tasks = ["task", "rest"] if not exclude_rest else ["task"]

    def load(self, tasks=None, normalize=True):
        if not normalize:
            raise AssertionError("normalization must match the CLI")
        rng = np.random.default_rng(42)
        if not self.exclude_rest:
            if tasks != ["rest"]:
                raise AssertionError("dedicated rest must be requested")
            fmri = [rng.normal(size=(32, 3)), rng.normal(size=(29, 3))]
            meta = [
                ScanMetadata("rest", [], 1.0, len(y), "s", str(i), i, {})
                for i, y in enumerate(fmri)
            ]
            return Dataset(fmri, [pd.DataFrame() for _ in fmri], meta, [], "01", True)
        if tasks is not None:
            raise AssertionError("unexpected task filter")
        events = [
            pd.DataFrame(
                {
                    "task": ["task", "task"],
                    "trial_type": ["a", "b"],
                    "onset": [2.0 + i, 19.0 + i],
                    "duration": [3.0, 4.0],
                }
            )
            for i in range(4)
        ]
        meta = [
            ScanMetadata(
                "task",
                ["a", "b"],
                1.0,
                48,
                "s",
                str(i),
                i,
                {"a": (2, 14), "b": (19, 34)},
            )
            for i in range(4)
        ]
        data = Dataset(
            [np.zeros((48, 3)) for _ in meta], events, meta, ["a", "b"], "01", True
        )
        basis = HRFBasis(
            duration_sec=30.0,
            knots_per_sec=0.5,
            knot_spacing="uniform",
            basis_type="cr",
            zero_at_onset=True,
        ).create()
        with contextlib.redirect_stdout(io.StringIO()):
            designs, labels, _ = fit_cli.build_run_designs(
                data, basis, normalize_condition_groups=False
            )
        beta = rng.normal(size=(len(labels), 3))
        ys = [designs[i] @ beta + rng.normal(scale=0.1, size=(48, 3)) for i in range(4)]
        return Dataset(ys, events, meta, ["a", "b"], "01", True)


def tuning_args(path):
    return tune_lambda.build_parser().parse_args(
        [
            "-s",
            "01",
            "-d",
            "language",
            "--out",
            str(path),
            "--k",
            "1",
            "--lambdas",
            "0",
            "0.5",
            "--n-splits",
            "2",
            "--voxel-batch-size",
            "2",
            "--seed",
            "3",
        ]
    )


def create_report(path):
    with (
        patch.object(tune_lambda, "DataLoader", SyntheticLoader),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        return tune_lambda.run(tuning_args(path))


class TuningCLITests(unittest.TestCase):
    def test_verbose_reports_each_fold_and_pooled_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "verbose.pkl"
            args = tuning_args(path)
            args.verbose = True
            output = io.StringIO()
            with (
                patch.object(tune_lambda, "DataLoader", SyntheticLoader),
                contextlib.redirect_stdout(output),
            ):
                verbose_report = tune_lambda.run(args)
            text = output.getvalue()
            self.assertIn("Fitting rest PCA:", text)
            self.assertIn("Rest PCA complete:", text)
            self.assertIn("Preparing 2 folds for 3 candidates", text)
            self.assertEqual(text.count(" starting\n"), 6)
            self.assertEqual(text.count("training coefficient energy in="), 6)
            self.assertEqual(text.count("training response median out fraction="), 6)
            self.assertEqual(text.count("valid conditions="), 6)
            self.assertEqual(text.count("pooled held-out mean R²="), 3)
            for entry in verbose_report["cv"]["results"]:
                candidate = entry["candidate"]
                label = f"model={candidate['model']} K={candidate['k']} alpha={candidate['alpha']:g}"
                self.assertIn(label, text)
                self.assertIn(
                    f"pooled held-out mean R²={entry['metrics']['r2_mean']:.6g}", text
                )
                self.assertIn(f"mean MSE={entry['metrics']['mse_mean']:.6g}", text)
                for fold in entry["folds"]:
                    self.assertIn(
                        f"held-out mean R²={fold['metrics']['r2_mean']:.6g}", text
                    )
                    self.assertIn(f"mean MSE={fold['metrics']['mse_mean']:.6g}", text)
            quiet_path = Path(tmp) / "quiet.pkl"
            quiet_output = io.StringIO()
            with (
                patch.object(tune_lambda, "DataLoader", SyntheticLoader),
                contextlib.redirect_stdout(quiet_output),
            ):
                quiet_report = tune_lambda.run(tuning_args(quiet_path))
            self.assertNotIn("training coefficient energy in=", quiet_output.getvalue())
            self.assertNotIn("Fitting rest PCA:", quiet_output.getvalue())
            self.assertEqual(
                verbose_report["cv"]["selected"], quiet_report["cv"]["selected"]
            )
            for a, b in zip(
                verbose_report["cv"]["results"], quiet_report["cv"]["results"]
            ):
                np.testing.assert_array_equal(a["metrics"]["r2"], b["metrics"]["r2"])

    def test_verbose_flag_aliases(self):
        for flag in ("-v", "--verbose"):
            args = tune_lambda.build_parser().parse_args(
                ["-s", "01", "-d", "language", "--out", "unused.pkl", flag]
            )
            self.assertTrue(args.verbose)

    def test_synthetic_tuning_report_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.pkl"
            report = create_report(path)
            with path.open("rb") as stream:
                saved = pickle.load(stream)
            self.assertEqual(saved["cv"]["selected"], report["cv"]["selected"])
            self.assertEqual(saved["provenance"]["subject"], "01")
            self.assertEqual(saved["provenance"]["lambda_grid_requested"], [0.0, 0.5])
            self.assertEqual(len(saved["provenance"]["rest_run_ids"]), 2)
            self.assertEqual(len(saved["provenance"]["task_run_ids"]), 4)
            q = saved["rest_pca"]["basis"]
            self.assertEqual(saved["rest_pca"]["backend"], "sklearn.decomposition.PCA")
            self.assertTrue(saved["rest_pca"]["sklearn_version"])
            self.assertEqual(q.shape, (3, 1))
            np.testing.assert_allclose(q.T @ q, np.eye(1), atol=1e-6)
            cv = saved["cv"]
            self.assertNotIn("final_model", cv)
            self.assertEqual(
                set(cv),
                {
                    "config",
                    "splits",
                    "results",
                    "selected",
                    "selected_by_model",
                    "final_training",
                    "final_diagnostics",
                    "final_response_energy",
                },
            )
            self.assertIsNone(cv["final_diagnostics"])
            self.assertIsNone(cv["final_response_energy"])
            self.assertEqual(cv["config"]["n_splits"], 2)
            self.assertNotIn("inner_splits", cv["config"])
            self.assertIn("optimistic", cv["config"]["selection_note"].lower())
            self.assertIn("not independent", cv["config"]["selection_note"].lower())
            self.assertEqual(len(cv["results"]), 3)
            self.assertEqual(
                {r["candidate"]["model"] for r in cv["results"]},
                {"ols", "restricted", "regularized"},
            )
            data = SyntheticLoader("language", "01").load()
            basis = HRFBasis(**saved["provenance"]["hrf_options"]).create()
            with contextlib.redirect_stdout(io.StringIO()):
                designs, labels, _ = fit_cli.build_run_designs(
                    data, basis, normalize_condition_groups=False
                )
            self.assertEqual(labels, cv["config"]["feature_labels"])
            ids = saved["provenance"]["task_run_ids"]
            xs = [designs[i] for i in saved["provenance"]["task_scan_indices"]]
            ys = [data.fmri[i] for i in saved["provenance"]["task_scan_indices"]]
            self.assertEqual(cv["final_training"]["train_ids"], ids)
            self.assertEqual(
                sorted(i for split in cv["splits"] for i in split["validation"]),
                list(range(len(ids))),
            )
            for entry in cv["results"]:
                candidate = entry["candidate"]
                sse, sst = np.zeros(3), np.zeros(3)
                frames = 0
                self.assertEqual(len(entry["folds"]), len(cv["splits"]))
                for fold, split in zip(entry["folds"], cv["splits"]):
                    train, validation = split["train"], split["validation"]
                    self.assertEqual(fold["split"]["train"], train)
                    self.assertEqual(fold["split"]["validation"], validation)
                    self.assertFalse(set(train) & set(validation))
                    self.assertEqual(set(train) | set(validation), set(range(len(ids))))
                    self.assertEqual(split["train_ids"], [ids[i] for i in train])
                    self.assertEqual(
                        split["validation_ids"], [ids[i] for i in validation]
                    )
                    self.assertEqual(
                        [r["run_id"] for r in fold["per_run"]], split["validation_ids"]
                    )
                    model = SubspaceRegressor(
                        q[:, : candidate["k"]],
                        model=candidate["model"],
                        alpha=candidate["alpha"],
                        block_size=2,
                    ).fit(
                        [xs[i] for i in train],
                        [ys[i] for i in train],
                        scales=split["column_scales"],
                    )
                    for i in validation:
                        y = ys[i]
                        sse += np.sum((y - model.predict(xs[i])) ** 2, axis=0)
                        sst += np.sum((y - y.mean(axis=0)) ** 2, axis=0)
                        frames += len(y)
                metrics = entry["metrics"]
                np.testing.assert_allclose(metrics["sse"], sse, atol=1e-10)
                np.testing.assert_allclose(metrics["sst"], sst, atol=1e-10)
                np.testing.assert_allclose(metrics["r2"], 1 - sse / sst, atol=1e-10)
                np.testing.assert_allclose(metrics["mse"], sse / frames, atol=1e-10)
                self.assertAlmostEqual(metrics["r2_mean"], np.mean(1 - sse / sst))
                self.assertEqual(metrics["frames"], frames)
                self.assertEqual(metrics["runs"], len(ids))
            family_order = {"ols": 0, "restricted": 1, "regularized": 2}

            def rank(entry):
                c = entry["candidate"]
                return (
                    -entry["metrics"]["r2_mean"],
                    family_order[c["model"]],
                    c["k"],
                    c["alpha"],
                )

            self.assertEqual(cv["selected"], min(cv["results"], key=rank)["candidate"])
            winner = next(r for r in cv["results"] if r["candidate"] == cv["selected"])
            self.assertEqual(
                winner["metrics"]["r2_mean"],
                max(r["metrics"]["r2_mean"] for r in cv["results"]),
            )
            for family in family_order:
                entries = [
                    r for r in cv["results"] if r["candidate"]["model"] == family
                ]
                self.assertEqual(
                    cv["selected_by_model"][family], min(entries, key=rank)["candidate"]
                )
            for plot in tune_lambda._plot_paths(path).values():
                self.assertTrue(plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            with self.assertRaises(FileExistsError):
                create_report(path)

    def test_invalid_cli_options_are_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.pkl"
            args = tuning_args(path)
            args.lambdas = [0.0]
            with patch.object(tune_lambda, "DataLoader") as loader:
                with self.assertRaisesRegex(ValueError, "positive lambda"):
                    tune_lambda.run(args)
                loader.assert_not_called()
            args = tuning_args(path)
            args.n_splits = 1
            with self.assertRaisesRegex(ValueError, "split"):
                tune_lambda.run(args)
            self.assertFalse(path.exists())

    def test_removed_inner_splits_option_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tune_lambda.build_parser().parse_args(
                [
                    "-s",
                    "01",
                    "-d",
                    "language",
                    "--out",
                    "unused.pkl",
                    "--inner-splits",
                    "2",
                ]
            )

    def test_two_task_runs_support_flat_cv(self):
        class TwoRunLoader(SyntheticLoader):
            def load(self, tasks=None, normalize=True):
                data = super().load(tasks=tasks, normalize=normalize)
                if not self.exclude_rest:
                    return data
                return Dataset(
                    data.fmri[:2],
                    data.events[:2],
                    data.scan_metadata[:2],
                    data.task_conditions,
                    data.subject,
                    data.normalize,
                )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two-runs.pkl"
            with (
                patch.object(tune_lambda, "DataLoader", TwoRunLoader),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                report = tune_lambda.run(tuning_args(path))
            cv = report["cv"]
            self.assertEqual(len(cv["splits"]), 2)
            self.assertEqual(
                {tuple(s["validation"]) for s in cv["splits"]}, {(0,), (1,)}
            )
            for split in cv["splits"]:
                self.assertEqual(len(split["train"]), 1)
                self.assertEqual(len(split["validation"]), 1)
            for entry in cv["results"]:
                self.assertEqual(entry["metrics"]["runs"], 2)
            self.assertTrue(path.is_file())

    def test_response_energy_csv_matches_report_and_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "energy.pkl"
            args = tuning_args(path)
            args.min_response_energy = (
                tune_lambda.build_parser()
                .parse_args(
                    [
                        "-s",
                        "01",
                        "-d",
                        "language",
                        "--out",
                        str(path),
                        "--min-response-energy",
                        "1e100",
                    ]
                )
                .min_response_energy
            )
            output = io.StringIO()
            with (
                patch.object(tune_lambda, "DataLoader", SyntheticLoader),
                contextlib.redirect_stdout(output),
            ):
                report = tune_lambda.run(args)
            csv_path = tune_lambda._response_energy_path(path)
            self.assertIn(f"Saved response energy CSV: {csv_path}", output.getvalue())
            self.assertEqual(report["provenance"]["min_response_energy"], 1e100)
            with csv_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            expected = []
            for entry in report["cv"]["results"]:
                for fold_index, fold in enumerate(entry["folds"], 1):
                    energy = fold["response_energy"]
                    self.assertEqual(energy["valid_conditions"], 0)
                    self.assertTrue(np.isnan(energy["median_out_fraction"]))
                    for i, pair in enumerate(energy["conditions"]):
                        expected.append(
                            (entry["candidate"], fold_index, pair, energy, i)
                        )
            self.assertEqual(len(rows), len(expected))
            self.assertGreater(len(rows), 0)
            for row, (candidate, fold_index, pair, energy, i) in zip(rows, expected):
                self.assertEqual(
                    (row["model"], int(row["k"]), float(row["alpha"])),
                    (candidate["model"], candidate["k"], candidate["alpha"]),
                )
                self.assertEqual(int(row["fold"]), fold_index)
                self.assertEqual((row["task"], row["condition"]), pair)
                for key in ("in_energy", "out_energy", "total_energy", "out_fraction"):
                    np.testing.assert_allclose(
                        float(row[key]), energy[key][i], equal_nan=True
                    )
                self.assertEqual(row["valid"], str(bool(energy["valid"][i])))
                self.assertEqual(row["valid"], "False")
            # The threshold affects condition ratios, not the energy itself.
            baseline_path = Path(tmp) / "baseline.pkl"
            baseline = create_report(baseline_path)
            with tune_lambda._response_energy_path(baseline_path).open(
                newline="", encoding="utf-8"
            ) as stream:
                baseline_rows = list(csv.DictReader(stream))
            self.assertEqual(len(baseline_rows), len(rows))
            expected_baseline = [
                (fold["response_energy"], i)
                for entry in baseline["cv"]["results"]
                for fold in entry["folds"]
                for i in range(len(fold["response_energy"]["conditions"]))
            ]
            for row, (energy, i) in zip(baseline_rows, expected_baseline):
                for key in ("in_energy", "out_energy", "total_energy", "out_fraction"):
                    np.testing.assert_allclose(
                        float(row[key]), energy[key][i], equal_nan=True
                    )
                self.assertEqual(row["valid"], str(bool(energy["valid"][i])))
            self.assertTrue(any(row["valid"] == "True" for row in baseline_rows))
            for a, b in zip(report["cv"]["results"], baseline["cv"]["results"]):
                for fa, fb in zip(a["folds"], b["folds"]):
                    for key in ("in_energy", "out_energy", "total_energy"):
                        np.testing.assert_allclose(
                            fa["response_energy"][key], fb["response_energy"][key]
                        )
                    self.assertGreater(fb["response_energy"]["valid_conditions"], 0)

    def test_response_energy_plot_best_per_k_and_nan_folds(self):
        def result(model, k, alpha, score, medians):
            return {
                "candidate": {"model": model, "k": k, "alpha": alpha},
                "metrics": {"r2_mean": score},
                "folds": [
                    {
                        "energy": {"in_energy": [1], "out_energy": [2]},
                        "response_energy": {"median_out_fraction": value},
                    }
                    for value in medians
                ],
            }

        cv = {
            "results": [
                result("ols", 2, 0, 0, [0.9]),
                result("restricted", 1, 0, 0, [0.0, float("nan")]),
                result("restricted", 2, 0, 0, [float("nan"), float("nan")]),
                result("regularized", 1, 1, 0.3, [0.1, 0.5, float("nan")]),
                result("regularized", 1, 2, 0.2, [0.9, 0.9]),
                result("regularized", 2, 1, 0.1, [0.8]),
                result("regularized", 2, 2, 0.2, [0.2, 0.4]),
            ]
        }
        figures = [(MagicMock(), MagicMock()) for _ in range(4)]
        files = {name: io.BytesIO() for name in tune_lambda._plot_paths(Path("x.pkl"))}
        with (
            patch.object(tune_lambda.plt, "subplots", side_effect=figures),
            patch.object(tune_lambda.plt, "close"),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", RuntimeWarning)
            tune_lambda._plot_reports(cv, files)
        ax = figures[3][1]
        calls = ax.plot.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args[0], [1, 2])
        np.testing.assert_allclose(calls[0].args[1], [0.3, 0.3])
        np.testing.assert_allclose(calls[1].args[1], [0, np.nan], equal_nan=True)
        self.assertIn("median", ax.set.call_args.kwargs["ylabel"])
        self.assertIn("response", ax.set.call_args.kwargs["title"])

    def test_zero_response_energy_csv_and_failed_output_cleanup(self):
        cv = {
            "results": [
                {
                    "candidate": {"model": "ols", "k": 0, "alpha": 0.0},
                    "folds": [
                        {
                            "response_energy": {
                                "conditions": [("task,1", "zero")],
                                "in_energy": [0.0],
                                "out_energy": [0.0],
                                "total_energy": [0.0],
                                "out_fraction": [float("nan")],
                                "valid": [False],
                            }
                        }
                    ],
                }
            ]
        }
        stream = io.StringIO(newline="")
        tune_lambda._write_response_energy_csv(cv, stream)
        row = next(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(row["task"], "task,1")
        self.assertTrue(np.isnan(float(row["out_fraction"])))
        self.assertEqual(row["valid"], "False")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.pkl"
            unrelated = Path(tmp) / "unrelated.txt"
            unrelated.write_text("keep", encoding="utf-8")
            with (
                patch.object(tune_lambda, "DataLoader", SyntheticLoader),
                patch.object(
                    tune_lambda, "_plot_reports", side_effect=RuntimeError("failure")
                ),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "failure"),
            ):
                tune_lambda.run(tuning_args(path))
            for output in (
                path,
                *tune_lambda._plot_paths(path).values(),
                tune_lambda._response_energy_path(path),
            ):
                self.assertFalse(output.exists())
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep")

    def test_progress_optional_response_summary_and_legacy_event(self):
        event = {
            "event": "fit_end",
            "candidate": {"model": "ols", "k": 1, "alpha": 0},
            "candidate_index": 1,
            "candidate_count": 1,
            "fold_index": 1,
            "fold_count": 1,
            "r2_mean": 0.1,
            "mse_mean": 0.2,
            "r2_valid_voxels": 3,
            "in_energy": 4,
            "out_energy": 5,
            "fit_seconds": 1,
            "score_seconds": 2,
        }
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            tune_lambda._print_progress(event)
            tune_lambda._print_progress(
                {
                    **event,
                    "response_median_out_fraction": 0.25,
                    "response_valid_conditions": 2,
                }
            )
        old, new = output.getvalue().splitlines()
        self.assertIn("training coefficient energy in=4 out=5", old)
        self.assertNotIn("response median", old)
        self.assertIn("response median out fraction=0.25", new)
        self.assertIn("valid conditions=2", new)

    def test_response_energy_argument_and_output_collisions(self):
        self.assertEqual(tuning_args(Path("unused.pkl")).min_response_energy, 0.0)
        for value in ("-1", "nan", "inf", "-inf"):
            with (
                self.subTest(value=value),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                tune_lambda.build_parser().parse_args(
                    [
                        "-s",
                        "01",
                        "-d",
                        "language",
                        "--out",
                        "unused.pkl",
                        f"--min-response-energy={value}",
                    ]
                )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.pkl"
            for existing in (
                tune_lambda._response_energy_path(path),
                tune_lambda._plot_paths(path)["response_energy_k"],
            ):
                existing.write_bytes(b"preserve")
                with (
                    patch.object(tune_lambda, "DataLoader") as loader,
                    self.assertRaises(FileExistsError),
                ):
                    tune_lambda.run(tuning_args(path))
                loader.assert_not_called()
                self.assertEqual(existing.read_bytes(), b"preserve")
                existing.unlink()
            for value in (-1.0, float("nan"), float("inf"), True):
                args = tuning_args(path)
                args.min_response_energy = value
                with (
                    patch.object(tune_lambda, "DataLoader") as loader,
                    self.assertRaisesRegex(ValueError, "min_response_energy"),
                ):
                    tune_lambda.run(args)
                loader.assert_not_called()

    def test_mismatched_mask_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:

            class MismatchedLoader(SyntheticLoader):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    if self.exclude_rest:
                        self.mask = nib.Nifti1Image(
                            np.ones((2, 2, 1), dtype=np.uint8), np.eye(4)
                        )

            with (
                patch.object(tune_lambda, "DataLoader", MismatchedLoader),
                self.assertRaisesRegex(ValueError, "same nonempty voxel support"),
            ):
                tune_lambda.run(tuning_args(Path(tmp) / "report.pkl"))


if __name__ == "__main__":
    unittest.main()
