"""Synthetic end-to-end coverage for the subspace fitting CLI."""

import contextlib
import copy
import csv
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

import main as fit_cli
from test_smoothing_cv import SyntheticLoader, create_report


def fit_args(root, *extra):
    return fit_cli.build_parser().parse_args(
        [
            "-s",
            "01",
            "-d",
            "language",
            "--out-dir",
            str(root),
            "--voxel-batch-size",
            "2",
            *extra,
        ]
    )


def run_fit(args):
    with (
        patch.object(fit_cli, "DataLoader", SyntheticLoader),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        fit_cli.main(args)


class MainCLITests(unittest.TestCase):
    def assert_nested_equal(self, actual, expected):
        if isinstance(expected, dict):
            self.assertIsInstance(actual, dict)
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                with self.subTest(key=key):
                    self.assert_nested_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertIsInstance(actual, type(expected))
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assert_nested_equal(a, b)
        elif isinstance(expected, np.ndarray):
            np.testing.assert_equal(actual, expected)
        else:
            self.assertEqual(actual, expected)

    def assert_map(self, path, rows, mask):
        image = nib.load(path)
        self.assertIsInstance(image, nib.Nifti1Image)
        assert isinstance(image, nib.Nifti1Image)
        volume = np.asarray(image.dataobj)
        self.assertEqual(volume.shape, (*mask.shape, len(rows)))
        np.testing.assert_allclose(volume[mask].T, rows, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(volume[~mask], 0)
        assert image.affine is not None
        np.testing.assert_allclose(image.affine, np.eye(4))
        return image

    def assert_response_exports(self, out, model, dt, *, restricted=False):
        for name in ("coef_full", "coef_in", "coef_out"):
            self.assertFalse((out / f"{name}.nii.gz").exists())
        response_dir = out / "responses"
        with (response_dir / "index.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(
                reader.fieldnames,
                ["file", "file_in", "file_out", "task", "condition", "dt_seconds"],
            )
            records = list(reader)
        pairs = {(task, condition) for task, condition, _ in model.feature_labels_}
        self.assertEqual(len(records), len(pairs))
        self.assertEqual({(r["task"], r["condition"]) for r in records}, pairs)
        self.assertEqual(
            {r["file"] for r in records},
            {
                f"task-{task}_condition-{condition}_full.nii.gz"
                for task, condition in pairs
            },
        )

        # Stop at the last regularly spaced time not exceeding the HRF window.
        times = np.arange(int(np.floor(model.hrf_basis_.duration_sec / dt)) + 1) * dt
        delta = np.zeros(len(times))
        delta[0] = 1.0
        projected = model.hrf_basis_.project(delta, tr=dt)
        mask = np.asarray(SyntheticLoader("language", "01").mask.dataobj, dtype=bool)
        for row in records:
            with self.subTest(task=row["task"], condition=row["condition"]):
                self.assertAlmostEqual(float(row["dt_seconds"]), dt)
                prefix = row["file"].removesuffix("_full.nii.gz")
                self.assertEqual(row["file_in"], f"{prefix}_in.nii.gz")
                self.assertEqual(row["file_out"], f"{prefix}_out.nii.gz")
                indices = [
                    model.feature_labels_.index((row["task"], row["condition"], k))
                    for k in range(projected.shape[1])
                ]
                volumes = {}
                for key, coef in (
                    ("file", model.coef_),
                    ("file_in", model.coef_in_),
                    ("file_out", model.coef_out_),
                ):
                    image = self.assert_map(
                        response_dir / row[key], projected @ coef[indices], mask
                    )
                    self.assertAlmostEqual(image.header.get_zooms()[-1], dt)
                    self.assertEqual(image.header.get_xyzt_units()[1], "sec")
                    volumes[key] = np.asarray(image.dataobj)
                np.testing.assert_allclose(
                    volumes["file"],
                    volumes["file_in"] + volumes["file_out"],
                    atol=1e-6,
                    rtol=1e-6,
                )
                if restricted:
                    np.testing.assert_allclose(volumes["file_out"], 0, atol=1e-12)
        return times

    def test_explicit_fit_outputs_maps_and_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fit_args(
                tmp,
                "--model",
                "regularized",
                "--k",
                "1",
                "--alpha",
                "0.5",
                "--save-responses",
                "--response-dt",
                "2",
            )
            run_fit(args)
            out = Path(tmp)
            with (out / "model.pkl").open("rb") as stream:
                model = pickle.load(stream)
            with (out / "diagnostics.pkl").open("rb") as stream:
                diagnostics = pickle.load(stream)
            rest = np.load(out / "rest_pca.npz")
            self.assertEqual(
                diagnostics["selection"], {"model": "regularized", "k": 1, "alpha": 0.5}
            )
            self.assertEqual(diagnostics["subject"], "01")
            self.assertEqual(
                diagnostics["rest_provenance"]["backend"], "sklearn.decomposition.PCA"
            )
            self.assertIn("In-sample", diagnostics["fit_scope"])
            self.assertIsNone(diagnostics["cv"])
            np.testing.assert_allclose(model.coef_, model.coef_in_ + model.coef_out_)
            self.assertEqual(diagnostics["feature_labels"], model.feature_labels_)
            np.testing.assert_allclose(rest["basis"], model.Q)
            mask = np.asarray(
                SyntheticLoader("language", "01").mask.dataobj, dtype=bool
            )
            rotation = diagnostics["task_aligned_rotation"]
            self.assert_map(out / "task_aligned_basis.nii.gz", rotation["spatial_maps"].T, mask)
            np.testing.assert_allclose(rotation["spatial_maps"], model.Q @ rotation["rotation"])
            for name, rows in (
                ("rest_basis", rest["basis"].T),
                (
                    "leading_components",
                    diagnostics["coefficient_diagnostics"]["spatial_maps"],
                ),
            ):
                self.assert_map(out / f"{name}.nii.gz", rows, mask)
            with (out / "coefficient_energy.csv").open(newline="") as stream:
                coefficient_records = list(csv.DictReader(stream))
            energy = diagnostics["response_energy"]
            np.testing.assert_allclose(rotation["condition_energy"].sum(axis=1), energy["in_energy"])
            np.testing.assert_allclose(rotation["weights"] @ rotation["condition_energy"], rotation["eigenvalues"])
            with (out / "task_aligned_spectrum.csv").open(newline="") as stream:
                spectrum_rows = list(csv.DictReader(stream))
            self.assertEqual(len(spectrum_rows), 1)
            self.assertAlmostEqual(float(spectrum_rows[0]["weighted_energy"]), rotation["eigenvalues"][0])
            with (out / "task_aligned_condition_energy.csv").open(newline="") as stream:
                direction_rows = list(csv.DictReader(stream))
            self.assertEqual(len(direction_rows), len(energy["conditions"]))
            for i, row in enumerate(direction_rows):
                self.assertEqual((row["task"], row["condition"]), tuple(rotation["conditions"][i]))
                self.assertAlmostEqual(float(row["energy"]), energy["in_energy"][i])
                self.assertAlmostEqual(float(row["weight"]), rotation["weights"][i])
            self.assertEqual(energy["min_total_energy"], 0.0)
            self.assertEqual(energy["time_start"], model.hrf_basis_.times[0])
            self.assertEqual(energy["time_end"], model.hrf_basis_.times[-1])
            with (out / "response_energy.csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(
                    reader.fieldnames,
                    [
                        "task",
                        "condition",
                        "in_energy",
                        "out_energy",
                        "total_energy",
                        "out_fraction",
                        "valid",
                    ],
                )
                response_records = list(reader)
            self.assertEqual(
                [
                    "task",
                    "condition",
                    "in_energy",
                    "out_energy",
                    "total_energy",
                    "out_fraction",
                    "valid",
                ],
                list(coefficient_records[0]),
            )
            self.assertEqual(coefficient_records, response_records)
            self.assertEqual(
                [(r["task"], r["condition"]) for r in response_records],
                energy["conditions"],
            )
            for i, pair in enumerate(energy["conditions"]):
                rows = [
                    model.feature_labels_.index((*pair, k))
                    for k in range(model.hrf_basis_.basis.shape[1])
                ]
                direct = []
                for coef in (model.coef_in_, model.coef_out_):
                    response = model.hrf_basis_.basis @ coef[rows]
                    squares = response**2
                    direct.append(
                        np.sum(
                            (squares[:-1] + squares[1:])
                            * np.diff(model.hrf_basis_.times)[:, None]
                            / 2
                        )
                    )
                total = sum(direct)
                for key, expected in (
                    ("in_energy", direct[0]),
                    ("out_energy", direct[1]),
                    ("total_energy", total),
                    ("out_fraction", direct[1] / total),
                ):
                    self.assertAlmostEqual(energy[key][i], expected)
                    self.assertAlmostEqual(float(response_records[i][key]), expected)
                self.assertTrue(energy["valid"][i])
                self.assertEqual(response_records[i]["valid"], "True")
            self.assertEqual(energy["valid_conditions"], len(response_records))
            self.assertAlmostEqual(
                energy["median_out_fraction"], np.median(energy["out_fraction"])
            )
            self.assertAlmostEqual(
                energy["overall_out_fraction"],
                sum(energy["out_energy"]) / sum(energy["total_energy"]),
            )
            self.assertTrue((out / "spectrum.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((out / "loadings.png").read_bytes().startswith(b"\x89PNG"))
            data = SyntheticLoader("language", "01").load()
            with contextlib.redirect_stdout(io.StringIO()):
                designs, labels, _ = fit_cli.build_run_designs(
                    data, model.hrf_basis_, False
                )
            expected_sse = sum(
                np.sum((y - designs[i] @ model.coef_) ** 2, axis=0)
                for i, y in enumerate(data.fmri)
            )
            np.testing.assert_allclose(diagnostics["fit_metrics"]["sse"], expected_sse)
            self.assertEqual(diagnostics["fit_metrics"]["frames"], 4 * 48)
            self.assertEqual(labels, model.feature_labels_)
            self.assert_response_exports(out, model, 2.0)

    def test_default_response_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = fit_args(out, "--model", "regularized", "--k", "1", "--alpha", "0.5")
            run_fit(args)
            with (out / "model.pkl").open("rb") as stream:
                model = pickle.load(stream)
            self.assert_response_exports(out, model, 1.0)

    def test_empty_task_aligned_subspace_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_fit(fit_args(out, "--model", "ols", "--k", "0", "--alpha", "0"))
            with (out / "diagnostics.pkl").open("rb") as stream:
                result = pickle.load(stream)["task_aligned_rotation"]
            self.assertEqual(result["rotation"].shape, (0, 0))
            self.assertEqual(result["condition_energy"].shape[1], 0)
            self.assertFalse((out / "task_aligned_basis.nii.gz").exists())
            for name in ("task_aligned_spectrum.csv", "task_aligned_condition_energy.csv"):
                with (out / name).open(newline="") as stream:
                    self.assertEqual(list(csv.DictReader(stream)), [])

    def test_response_filename_escaping_and_collisions(self):
        pairs = [
            ("stroop", "StroopCon"),
            ("task/../other", "condition/one"),
            ("Task", "condition"),
            ("task", "condition"),
            ("task_condition-a", "b"),
            ("task", "a_condition-b"),
            ("tâsk", "space and %"),
            ("x" * 500, "long"),
            ("x" * 499 + "y", "long"),
        ]
        prefixes = fit_cli._response_filenames(pairs)
        self.assertEqual(prefixes[0], "task-stroop_condition-StroopCon")
        self.assertEqual(len({name.casefold() for name in prefixes}), len(pairs))
        self.assertTrue(all("/" not in name and "\\" not in name for name in prefixes))
        self.assertTrue(
            all(
                len((name + "_full.nii.gz").encode("utf-8")) <= 255 for name in prefixes
            )
        )
        self.assertEqual(prefixes, fit_cli._response_filenames(pairs))
        self.assertIn("%2F", prefixes[1])
        self.assertIn("%20", prefixes[6])
        self.assertIn("%25", prefixes[6])
        with self.assertRaises(ValueError):
            fit_cli._response_filenames([pairs[0], pairs[0]])

    def test_response_export_preserves_original_unsafe_labels(self):
        class UnsafeLabelLoader(SyntheticLoader):
            def load(self, tasks=None, normalize=True):
                data = super().load(tasks=tasks, normalize=normalize)
                if not self.exclude_rest:
                    return data
                for events in data.events:
                    events["task"] = "task/../example"
                    events["trial_type"] = events["trial_type"].map(
                        {"a": "a/b", "b": "a%2Fb"}
                    )
                return data

        with tempfile.TemporaryDirectory() as tmp:
            args = fit_args(tmp, "--model", "regularized", "--k", "1", "--alpha", "0.5")
            with (
                patch.object(fit_cli, "DataLoader", UnsafeLabelLoader),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                fit_cli.main(args)
            response_dir = Path(tmp) / "responses"
            with (response_dir / "index.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(
                {(r["task"], r["condition"]) for r in rows},
                {("task/../example", "a/b"), ("task/../example", "a%2Fb")},
            )
            for row in rows:
                for field in ("file", "file_in", "file_out"):
                    self.assertNotIn("/", row[field])
                    self.assertTrue((response_dir / row[field]).is_file())
            self.assertEqual(len({r["file"].casefold() for r in rows}), 2)

    def test_response_export_matches_energy_on_hrf_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = fit_args(
                out,
                "--model",
                "regularized",
                "--k",
                "1",
                "--alpha",
                "0.5",
                "--response-dt",
                "0.1",
            )
            run_fit(args)
            with (out / "diagnostics.pkl").open("rb") as stream:
                energy = pickle.load(stream)["response_energy"]
            with (out / "responses" / "index.csv").open(newline="") as stream:
                records = list(csv.DictReader(stream))
            mask = np.asarray(
                SyntheticLoader("language", "01").mask.dataobj, dtype=bool
            )
            for record in records:
                i = energy["conditions"].index((record["task"], record["condition"]))
                for filename, key in (
                    ("file_in", "in_energy"),
                    ("file_out", "out_energy"),
                ):
                    volume = np.asarray(
                        nib.load(out / "responses" / record[filename]).dataobj
                    )
                    curves = volume[mask].astype(np.float64)
                    squared = curves**2
                    integral = np.sum((squared[:, :-1] + squared[:, 1:]) * 0.05)
                    np.testing.assert_allclose(integral, energy[key][i], rtol=2e-6)

    def test_restricted_response_export_non_divisible_dt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = fit_args(
                out,
                "--model",
                "restricted",
                "--k",
                "1",
                "--alpha",
                "0",
                "--response-dt",
                "7",
            )
            run_fit(args)
            with (out / "model.pkl").open("rb") as stream:
                model = pickle.load(stream)
            np.testing.assert_allclose(model.coef_out_, 0, atol=1e-12)
            times = self.assert_response_exports(out, model, 7.0, restricted=True)
            self.assertEqual(model.hrf_basis_.duration_sec, 30.0)
            np.testing.assert_array_equal(times, [0, 7, 14, 21, 28])

    def test_tuning_report_round_trip_and_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tuning.pkl"
            report = create_report(path)
            args = fit_args(Path(tmp) / "fit", "--tuning-report", str(path))
            run_fit(args)
            out = Path(tmp) / "fit"
            with (out / "model.pkl").open("rb") as stream:
                model = pickle.load(stream)
            with (out / "diagnostics.pkl").open("rb") as stream:
                result = pickle.load(stream)
            self.assertEqual(result["selection"], report["cv"]["selected"])
            for key in (
                "selected",
                "selected_by_model",
                "final_training",
                "splits",
                "results",
            ):
                self.assertIn(key, result["cv"])
                self.assert_nested_equal(result["cv"][key], report["cv"][key])
            self.assertNotIn("final_model", result["cv"])
            np.testing.assert_allclose(
                result["training"]["column_scales"],
                report["cv"]["final_training"]["column_scales"],
            )
            np.testing.assert_allclose(
                np.load(out / "rest_pca.npz")["basis"], report["rest_pca"]["basis"]
            )
            selected = report["cv"]["selected"]
            np.testing.assert_allclose(
                model.Q, report["rest_pca"]["basis"][:, : selected["k"]]
            )
            with self.assertRaises(FileExistsError):
                run_fit(args)

    def test_tampered_reports_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.pkl"
            report = create_report(path)
            for case in (
                "subject",
                "dataset",
                "regressor",
                "normalization",
                "mask",
                "hrf",
                "runs",
                "frames",
                "labels",
                "scales",
                "basis",
            ):
                with self.subTest(case=case):
                    altered = copy.deepcopy(report)
                    if case == "subject":
                        altered["provenance"]["subject"] = "other"
                    elif case == "dataset":
                        altered["provenance"]["dataset"] = "multitask"
                    elif case == "regressor":
                        altered["provenance"]["regressor_type"] = "onset"
                    elif case == "normalization":
                        altered["provenance"]["preprocessing"]["loader_normalize"] = (
                            False
                        )
                    elif case == "mask":
                        altered["provenance"]["mask"]["support_sha256"] = "wrong"
                    elif case == "hrf":
                        altered["provenance"]["hrf_options"]["duration_sec"] = 20.0
                    elif case == "runs":
                        altered["cv"]["final_training"]["train_ids"][0] = (
                            "task",
                            "s",
                            "missing",
                        )
                    elif case == "frames":
                        altered["cv"]["final_training"]["train_frames"] += 1
                    elif case == "labels":
                        altered["cv"]["config"]["feature_labels"][0] = ("other", "a", 0)
                    elif case == "scales":
                        altered["cv"]["final_training"]["column_scales"][0] *= 2
                    else:
                        altered["rest_pca"]["basis"][:, 0] *= 2
                    tampered = Path(tmp) / f"{case}.pkl"
                    with tampered.open("wb") as stream:
                        pickle.dump(altered, stream)
                    root = Path(tmp) / case
                    with self.assertRaisesRegex(
                        ValueError,
                        "mismatch|do(?:es)? not match|orthonormal|different fMRI normalization",
                    ):
                        run_fit(fit_args(root, "--tuning-report", str(tampered)))
                    self.assertFalse(root.exists())

    def test_response_energy_threshold_and_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = ("--model", "regularized", "--k", "1", "--alpha", "0.5")
            baseline_dir = Path(tmp) / "baseline"
            zero_args = fit_args(baseline_dir, *options, "--min-response-energy", "0")
            self.assertEqual(zero_args.min_response_energy, 0.0)
            run_fit(zero_args)
            with (baseline_dir / "diagnostics.pkl").open("rb") as stream:
                baseline = pickle.load(stream)["response_energy"]
            threshold = float(np.min(baseline["total_energy"]))
            self.assertGreater(threshold, 0)
            output_dir = Path(tmp) / "threshold"
            args = fit_args(
                output_dir, *options, "--min-response-energy", str(threshold)
            )
            output = io.StringIO()
            with (
                patch.object(fit_cli, "DataLoader", SyntheticLoader),
                contextlib.redirect_stdout(output),
            ):
                fit_cli.main(args)
            with (output_dir / "diagnostics.pkl").open("rb") as stream:
                energy = pickle.load(stream)["response_energy"]
            with (output_dir / "response_energy.csv").open(newline="") as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(energy["min_total_energy"], threshold)
            np.testing.assert_array_equal(
                energy["valid"], energy["total_energy"] > threshold
            )
            self.assertLess(energy["valid_conditions"], len(records))
            self.assertEqual(
                [r["valid"] == "True" for r in records], energy["valid"].tolist()
            )
            for i, valid in enumerate(energy["valid"]):
                if not valid:
                    self.assertTrue(np.isnan(energy["out_fraction"][i]))
                    self.assertTrue(np.isnan(float(records[i]["out_fraction"])))
            self.assertAlmostEqual(
                energy["overall_out_fraction"], baseline["overall_out_fraction"]
            )
            self.assertIn(
                f"median={energy['median_out_fraction']:.6g}", output.getvalue()
            )
            self.assertIn(
                f"energy-weighted overall={energy['overall_out_fraction']:.6g}",
                output.getvalue(),
            )
            self.assertIn(
                f"valid conditions={energy['valid_conditions']}/{len(records)}",
                output.getvalue(),
            )
            with (baseline_dir / "model.pkl").open("rb") as stream:
                baseline_model = pickle.load(stream)
            with (output_dir / "model.pkl").open("rb") as stream:
                threshold_model = pickle.load(stream)
            np.testing.assert_array_equal(baseline_model.coef_, threshold_model.coef_)

    def test_invalid_options_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            invalid = [
                ([], "Specify"),
                (
                    [
                        "--model",
                        "ols",
                        "--k",
                        "0",
                        "--alpha",
                        "0",
                        "--tuning-report",
                        "x",
                    ],
                    "either",
                ),
                (
                    [
                        "--model",
                        "ols",
                        "--k",
                        "0",
                        "--alpha",
                        "0",
                        "--response-dt",
                        "0",
                    ],
                    "response-dt",
                ),
                (
                    [
                        "--model",
                        "ols",
                        "--k",
                        "0",
                        "--alpha",
                        "0",
                        "--voxel-batch-size",
                        "0",
                    ],
                    "voxel-batch-size",
                ),
                *(
                    (
                        [
                            "--model",
                            "ols",
                            "--k",
                            "0",
                            "--alpha",
                            "0",
                            f"--min-response-energy={value}",
                        ],
                        "min-response-energy",
                    )
                    for value in ("-1", "nan", "inf", "-inf")
                ),
            ]
            for extra, message in invalid:
                with (
                    self.subTest(extra=extra),
                    patch.object(fit_cli, "DataLoader") as loader,
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        fit_cli.main(fit_args(tmp, *extra))
                    loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
