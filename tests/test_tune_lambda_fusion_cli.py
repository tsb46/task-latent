import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import main as fit_cli


SCRIPT = Path(__file__).resolve().parents[1] / "tune_lambda_fusion.py"
spec = importlib.util.spec_from_file_location("tune_lambda_fusion_cli", SCRIPT)
assert spec is not None and spec.loader is not None
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class TuneLambdaFusionCLITests(unittest.TestCase):
    def test_adaptive_options_for_both_parsers(self):
        for parser, base in (
            (fit_cli.build_parser(), ["-s", "02", "-d", "multitask"]),
            (
                cli.build_parser(),
                ["-s", "02", "-d", "multitask", "--lambdas", "0", "--out", "/tmp/a"],
            ),
        ):
            with self.subTest(parser=parser.prog):
                defaults = parser.parse_args(base)
                self.assertFalse(defaults.adaptive_fusion)
                self.assertEqual(defaults.adaptive_ridge_alpha, 1.0)
                enabled = parser.parse_args(
                    base + ["--adaptive-fusion", "--adaptive-ridge-alpha", "0.2"]
                )
                self.assertTrue(enabled.adaptive_fusion)
                self.assertEqual(enabled.adaptive_ridge_alpha, 0.2)
                with self.assertRaises(SystemExit):
                    parser.parse_args(base + ["--adaptive_ridge_alpha", "-1"])

    def test_adaptive_tuning_forwards_options_and_scaling(self):
        pair = ("task", "a")
        data = SimpleNamespace(
            fmri=[np.ones((4, 1)), np.ones((4, 1))],
            events=[pd.DataFrame({"task": ["task"], "trial_type": ["a"]})] * 2,
            scan_metadata=[
                SimpleNamespace(label="task", session="1", run=str(i)) for i in range(2)
            ],
        )
        basis = SimpleNamespace(basis=np.ones((2, 1)), times=np.array([0.0, 1.0]))
        result = {
            "results": [
                {
                    "lambda_fusion": 0.1,
                    "overall": {"r2": np.array([0.5]), "r2_valid_voxels": 1},
                    "folds": [],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            args = cli.build_parser().parse_args(
                [
                    "-s",
                    "02",
                    "-d",
                    "multitask",
                    "--lambdas",
                    "0.1",
                    "--n_splits",
                    "2",
                    "--adaptive_fusion",
                    "--adaptive_ridge_alpha",
                    "0.2",
                    "--out",
                    str(Path(tmp) / "report.pkl"),
                ]
            )
            with (
                patch.object(cli, "DataLoader") as loader,
                patch.object(cli, "HRFBasis") as basis_factory,
                patch.object(
                    cli,
                    "build_fused_designs",
                    return_value=([np.ones((4, 1))] * 2, [pair], {pair: 1.0}),
                ),
                patch.object(cli, "lambda_sweep", return_value=result) as sweep,
            ):
                loader.return_value.load.return_value = data
                basis_factory.return_value.create.return_value = basis
                report = cli.run(args)
            self.assertTrue(sweep.call_args.kwargs["normalize_train_design"])
            options = sweep.call_args.kwargs["estimator_options"]
            self.assertTrue(options["adaptive_fusion"])
            self.assertEqual(options["adaptive_ridge_alpha"], 0.2)
            self.assertEqual(report["provenance"]["estimator_options"], options)

    def test_ranking_prefers_highest_mean_finite_r2(self):
        sweep = {
            "results": [
                {
                    "lambda_fusion": 0.0,
                    "overall": {"r2": np.array([0.2, 0.4]), "r2_valid_voxels": 2},
                    "folds": [],
                },
                {
                    "lambda_fusion": 1.0,
                    "overall": {"r2": np.array([0.5, np.nan]), "r2_valid_voxels": 1},
                    "folds": [],
                },
                {
                    "lambda_fusion": 10.0,
                    "overall": {"r2": np.array([np.nan, np.nan]), "r2_valid_voxels": 0},
                    "folds": [],
                },
            ]
        }
        ranked = cli.rank_lambda_results(sweep)
        self.assertEqual(ranked[0]["lambda_fusion"], 1.0)
        self.assertEqual(ranked[1]["lambda_fusion"], 0.0)
        self.assertEqual(cli.select_best_lambda(ranked), 1.0)

    def test_invalid_fold_limits_are_rejected(self):
        args = cli.build_parser().parse_args(
            [
                "--subject",
                "02",
                "--dataset",
                "multitask",
                "--lambdas",
                "0",
                "1",
                "--n_splits",
                "1",
                "--out",
                "/tmp/not-created.pkl",
            ]
        )
        with self.assertRaises(ValueError):
            cli.run(args)

    def test_verbose_flag_is_opt_in(self):
        base = cli.build_parser().parse_args(
            [
                "--subject",
                "02",
                "--dataset",
                "multitask",
                "--lambdas",
                "0",
                "1",
                "--out",
                "/tmp/report.pkl",
            ]
        )
        verbose = cli.build_parser().parse_args(
            [
                "--subject",
                "02",
                "--dataset",
                "multitask",
                "--lambdas",
                "0",
                "1",
                "--out",
                "/tmp/report.pkl",
                "-v",
            ]
        )
        self.assertFalse(base.verbose)
        self.assertTrue(verbose.verbose)


if __name__ == "__main__":
    unittest.main()
