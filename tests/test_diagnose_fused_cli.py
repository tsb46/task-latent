import importlib.util
import pickle
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from task_latent.dataset.loader import Dataset, ScanMetadata

SCRIPT = Path(__file__).resolve().parents[1] / "scratch" / "diagnose_fused.py"
spec = importlib.util.spec_from_file_location("diagnose_fused_cli", SCRIPT)
assert spec is not None and spec.loader is not None
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def fixture(order=(0, 1, 2, 3)):
    labels = [["Alpha", "instruct"], ["Beta"], ["Alpha"], ["Beta"]]
    events = [
        pd.DataFrame(
            {
                "task": run_labels,
                "trial_type": ["cue" if x == "instruct" else "go" for x in run_labels],
                "onset": [1.0 + 4 * i for i in range(len(run_labels))],
                "duration": [1.0] * len(run_labels),
            }
        )
        for run_labels in labels
    ]
    metadata = [
        ScanMetadata(
            label="battery",
            conditions=[],
            tr=1.0,
            n_frames=12,
            session="01",
            run=str(i),
            scan_index=j,
            condition_onset_offsets={},
        )
        for j, i in enumerate(order)
    ]
    fmri = [np.random.default_rng(42 + i).normal(size=(12, 3)) + i for i in order]
    dataset = Dataset(
        fmri,
        [events[i] for i in order],
        metadata,
        [],
        "01",
        True,
    )
    return dataset


class Basis:
    basis = np.ones((2, 1))
    times = np.array([0.0, 1.0])

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def create(self):
        return self


def synthetic_designs(data, basis):
    pairs = [("Alpha", "go"), ("Beta", "go"), ("instruct", "cue")]
    positions = {pair: j for j, pair in enumerate(pairs)}
    designs = []
    for metadata, events in zip(data.scan_metadata, data.events):
        x = np.zeros((metadata.n_frames, len(pairs)))
        for pair in set(zip(events["task"], events["trial_type"])):
            x[:, positions[pair]] = int(metadata.run) + 1
        designs.append(x)
    return designs, pairs, {pair: 1.0 for pair in pairs}


class DiagnosticCLITests(unittest.TestCase):
    def _run_cli(self, dataset, output, family=False, n_jobs=None):
        argv = [
            "--subject",
            "01",
            "--dataset",
            "language",
            "--lambdas",
            "0",
            "--n_splits",
            "2",
            "--seed",
            "13",
            "--out",
            str(output),
        ]
        if family:
            argv.append("--family")
        if n_jobs is not None:
            argv.extend(["--n_jobs", str(n_jobs)])
        args = cli.build_parser().parse_args(argv)
        with (
            patch.object(cli, "DataLoader") as loader,
            patch.object(cli, "HRFBasis", Basis),
            patch.object(cli, "build_fused_designs", side_effect=synthetic_designs),
            patch.object(cli, "design_diagnostics", return_value={"ok": True}),
            patch.object(
                cli,
                "lambda_sweep",
                return_value={"splits": [{"train": [0], "validation": [1]}]},
            ) as sweep,
            patch.object(
                cli,
                "composition_stability",
                side_effect=lambda *a, **k: {
                    "status": "ok",
                    "level": k["level"],
                },
            ) as stability,
        ):
            loader.return_value.load.return_value = dataset
            report = cli.run(args)
        return report, sweep, stability

    def test_event_task_labels_are_used_without_mapping(self):
        data = fixture()
        pairs = [("Alpha", "go"), ("Beta", "go"), ("instruct", "cue")]
        conditions, event_tasks = cli.event_run_metadata(data.events, pairs)
        self.assertEqual(conditions[0], {("Alpha", "go"), ("instruct", "cue")})
        self.assertEqual(event_tasks[0], {"Alpha", "instruct"})
        self.assertEqual(event_tasks[1], {"Beta"})

        with tempfile.TemporaryDirectory() as tmp:
            report, sweep, stability = self._run_cli(
                data, Path(tmp) / "report.pkl", n_jobs=4
            )
        self.assertEqual(report["stability"]["task"]["status"], "ok")
        self.assertEqual(report["stability"]["family"], {"status": "not_requested"})
        self.assertEqual(sweep.call_args.args[6], event_tasks)
        self.assertEqual(sweep.call_args.args[7], [0.0])
        self.assertEqual(sweep.call_args.kwargs["estimator_options"]["n_jobs"], 4)
        self.assertEqual(stability.call_count, 1)
        self.assertEqual(stability.call_args.kwargs["estimator_options"]["n_jobs"], 4)
        self.assertEqual(report["provenance"]["estimator_options"]["n_jobs"], 4)
        self.assertEqual(stability.call_args.args[6], event_tasks)
        self.assertEqual(stability.call_args.kwargs["level"], "task")
        self.assertEqual(
            report["provenance"]["runs"][0]["event_tasks"], ["Alpha", "instruct"]
        )
        self.assertNotIn("instruction_pairs", report["provenance"])
        self.assertNotIn("run_task_mapping", report["provenance"])
        self.assertIn("z-scores each whole run", report["scoring_description"])
        self.assertIn("offline/transductive", report["scoring_description"])
        self.assertNotIn("nuisance", report["scoring_description"].lower())

    def test_physical_run_sorting_is_deterministic_after_loader_reordering(self):
        original = fixture()
        permuted = fixture((2, 0, 3, 1))
        with tempfile.TemporaryDirectory() as tmp:
            first, first_sweep, _ = self._run_cli(original, Path(tmp) / "first.pkl")
            second, second_sweep, _ = self._run_cli(permuted, Path(tmp) / "second.pkl")

        self.assertEqual(first["folds"], second["folds"])
        first_runs, second_runs = (
            first["provenance"]["runs"],
            second["provenance"]["runs"],
        )
        self.assertEqual([x["run_id"]["run"] for x in first_runs], ["0", "1", "2", "3"])
        self.assertEqual(
            [x["run_id"]["run"] for x in second_runs], ["0", "1", "2", "3"]
        )
        self.assertEqual([x["scan_index"] for x in second_runs], [1, 3, 0, 2])
        for first_run, second_run in zip(
            first_sweep.call_args.args[0], second_sweep.call_args.args[0]
        ):
            np.testing.assert_array_equal(first_run, second_run)
        for first_run, second_run in zip(
            first_sweep.call_args.args[1], second_sweep.call_args.args[1]
        ):
            np.testing.assert_array_equal(first_run, second_run)
        self.assertEqual(
            first_sweep.call_args.args[5:7], second_sweep.call_args.args[5:7]
        )

    def test_run_identity_validation_and_sort_order(self):
        self.assertEqual(cli.run_id("battery", "01", 1), ("battery", "01", "1"))
        self.assertNotEqual(
            cli.run_id("battery", "01", "01"), cli.run_id("battery", "01", 1)
        )
        self.assertEqual(
            sorted(
                [("b", "1", "1"), ("b", "1", None), ("b", "1", "01")],
                key=cli.run_sort_key,
            ),
            [("b", "1", None), ("b", "1", "01"), ("b", "1", "1")],
        )
        for invalid in (True, "", 1.5):
            with self.subTest(run=invalid), self.assertRaises(ValueError):
                cli.run_id("battery", "01", invalid)

    def test_duplicate_physical_run_identity_is_rejected(self):
        data = fixture()
        data.scan_metadata[1] = replace(data.scan_metadata[1], run="0")
        with tempfile.TemporaryDirectory() as tmp:
            args = cli.build_parser().parse_args(
                [
                    "--subject",
                    "01",
                    "--dataset",
                    "language",
                    "--lambdas",
                    "0",
                    "--n_splits",
                    "2",
                    "--out",
                    str(Path(tmp) / "bad.pkl"),
                ]
            )
            with patch.object(cli, "DataLoader") as loader:
                loader.return_value.load.return_value = data
                with self.assertRaisesRegex(ValueError, "(?i)duplicate.*run"):
                    cli.run(args)

    def test_parser_excludes_instruction_and_mapping_options(self):
        args = cli.build_parser().parse_args(
            [
                "--subject",
                "01",
                "--dataset",
                "language",
                "--lambdas",
                "0",
                "1e-2",
                "--out",
                "report.pkl",
                "--family",
            ]
        )
        self.assertEqual(args.lambdas, [0.0, 0.01])
        self.assertTrue(args.family)
        self.assertEqual(args.n_jobs, 1)
        explicit = cli.build_parser().parse_args(
            [
                "--subject",
                "01",
                "--dataset",
                "language",
                "--lambdas",
                "0",
                "--out",
                "report.pkl",
                "--n_jobs",
                "3",
            ]
        )
        self.assertEqual(explicit.n_jobs, 3)
        self.assertFalse(hasattr(args, "instruction_label"))
        self.assertFalse(hasattr(args, "run_tasks_json"))
        for value in ("0", "-1"):
            with (
                self.subTest(n_jobs=value),
                self.assertRaises(SystemExit),
                patch("sys.stderr"),
            ):
                cli.build_parser().parse_args(
                    [
                        "--subject",
                        "01",
                        "--dataset",
                        "language",
                        "--lambdas",
                        "0",
                        "--out",
                        "x",
                        "--n_jobs",
                        value,
                    ]
                )
        for value in ("-1", "nan", "inf"):
            with (
                self.subTest(value=value),
                self.assertRaises(SystemExit),
                patch("sys.stderr"),
            ):
                cli.build_parser().parse_args(
                    [
                        "--subject",
                        "01",
                        "--dataset",
                        "language",
                        "--lambdas",
                        value,
                        "--out",
                        "x",
                    ]
                )
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            cwd="/",
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertNotIn("--run_tasks_json", result.stdout)
        self.assertNotIn("--instruction_label", result.stdout)
        self.assertNotIn("nuisance", result.stdout.lower())

    def test_family_option_runs_additional_stability(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, _, stability = self._run_cli(
                fixture(), Path(tmp) / "family.pkl", family=True
            )
        self.assertEqual(stability.call_count, 2)
        self.assertEqual(
            [call.kwargs["level"] for call in stability.call_args_list],
            ["task", "family"],
        )
        self.assertEqual(report["stability"]["family"]["level"], "family")

    def test_output_is_pickled_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.pkl"
            report, _, _ = self._run_cli(fixture(), path)
            with path.open("rb") as stream:
                saved = pickle.load(stream)
            self.assertEqual(saved["folds"], report["folds"])
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                self._run_cli(fixture(), path)
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
