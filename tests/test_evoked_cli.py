"""Synthetic integration tests for the evoked-bias CLI."""

import csv
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.masking import unmask
from scipy.stats import zscore

from cli import evoked_bias as cli
from task_latent.dataset.loader import ScanMetadata
from task_latent.model.design import build_run_designs, default_hrf
from task_latent.model.nn_regression import NuclearNormRegressor


class FakeLoader:
    """Two one-condition tasks plus rest, all built from shared spatial modes."""

    def __init__(
        self, rest_tr=1.5, task_runs=6, evoked=0.0, seed=0, conditions=("a",)
    ):
        self.conditions = conditions
        self.rng = np.random.default_rng(seed)
        self.mask = nib.Nifti1Image(np.ones((8, 8, 8), np.uint8), np.diag([4.0, 4, 4, 1]))
        self.tasks = ["one", "rest", "two"]
        self.rest_tr, self.task_runs, self.evoked = rest_tr, task_runs, evoked
        self.modes = self.rng.normal(size=(4, 512)) * np.array([[4], [3], [2], [2]])
        self.map = self.rng.normal(size=512)
        self.cache = {}

    def noise(self, n):
        return self.rng.normal(size=(n, 4)) @ self.modes + self.rng.normal(size=(n, 512))

    def load(self, tasks, normalize, verbose):
        assert normalize
        key = tuple(tasks)
        if key not in self.cache:
            self.cache[key] = self._make(tasks)
        data = self.cache[key]
        return SimpleNamespace(**{**vars(data), "fmri": list(data.fmri)})

    def _make(self, tasks):
        fmri, events, metas = [], [], []
        for task in tasks:
            rest = task == "rest"
            for r in range(8 if rest else self.task_runs):
                tr, n = (self.rest_tr, 150) if rest else (1.5, 120)
                y = self.noise(n)
                onset = np.sort(self.rng.uniform(0, 160, 12))
                events.append(
                    pd.DataFrame()
                    if rest
                    else pd.DataFrame(
                        {"onset": onset, "duration": 1.0, "trial_type": np.resize(self.conditions, 12), "task": task}
                    )
                )
                if self.evoked and not rest:
                    response = np.zeros(n)
                    for o in onset:
                        at = int(o / tr) + 3
                        response[at : at + 3] += self.evoked
                    y += np.outer(response, self.map)
                fmri.append(zscore(y, axis=0).astype(np.float32))
                metas.append(
                    ScanMetadata(task, list(self.conditions), tr, n, f"{r // 2 if rest else r}", None, r, {})
                )
        return SimpleNamespace(fmri=fmri, events=events, scan_metadata=metas)

    def to_4d(self, values):
        return unmask(values, self.mask)


class EvokedBiasCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_cli(self, loader, *extra):
        args = cli.build_parser().parse_args(
            ["-s", "001", "-d", "euskalibur", "-o", str(self.root / "out"),
             "--n-draws", "20", "--n-penalized", "4", "--n-subsets", "5",
             "--n-penalized-subsets", "2", *extra]
        )  # fmt: skip
        with patch.object(cli, "DataLoader", return_value=loader):
            cli.main(args)
        with (self.root / "out/results.csv").open() as f:
            rows = {
                (r["task"], r["units"], r["metric"], r["measure"]): r
                for r in csv.DictReader(f)
            }
        with (self.root / "out/results.pkl").open("rb") as f:
            return rows, pickle.load(f)

    def test_saved_fit_outputs_and_evoked_signal(self):
        loader = FakeLoader(evoked=3.0)
        data = loader.load(["one", "two"], True, False)
        X, _, scales = build_run_designs(data, default_hrf())
        params = {"lambda_nuclear": 1.0, "lambda_l2": 0.01, "gamma": 2.0, "rank_k": None}
        fit = NuclearNormRegressor(**params).fit(np.vstack(X), np.vstack(data.fmri))
        scores = {"params": params, "condition_scales": scales, "singular_values": fit.s_}
        with (self.root / "r2_scores.pkl").open("wb") as f:
            pickle.dump({**scores, "subject": "001"}, f)
        rows, results = self.run_cli(loader, "--fit-dir", str(self.root), "--save-betas")

        for task in ("one", "two", "all"):
            row = rows[task, "signal", "cross_run_energy", "total"]
            self.assertGreater(float(row["value"]), 5 * float(row["se"]))
            self.assertLess(float(row["p"]), 0.05)
            real = float(rows[task, "signal", "naive_energy_real_matched", "total"]["value"])
            null = float(rows[task, "signal", "naive_energy_pseudo_mean", "total"]["value"])
            self.assertGreater(real, null)
        # Rest halves hold 4 runs, so 4 of the 6 task runs are matched.
        self.assertEqual(
            results["info"]["runs matched, real vs. pseudo"], {"one": 4, "two": 4}
        )
        joint, one, two = (
            results["real"]["signal", t]["summary"]["cross"][0] for t in ("all", "one", "two")
        )
        np.testing.assert_allclose(joint, one + two)
        for name in ("real_vs_pseudo.png", "energy_vs_runs.png", "component_maps.png",
                     "summary.md", "run_betas.npz", "maps_cross_run.nii.gz"):  # fmt: skip
            self.assertTrue((self.root / "out" / name).exists(), name)

        with (self.root / "r2_scores.pkl").open("wb") as f:
            pickle.dump({**scores, "subject": "002"}, f)
        with self.assertRaisesRegex(ValueError, "saved fit is for subject"):
            self.run_cli(loader, "--fit-dir", str(self.root))
        with self.assertRaisesRegex(ValueError, "designs differ"):
            with (self.root / "r2_scores.pkl").open("wb") as f:
                pickle.dump(scores, f)
            self.run_cli(loader, "--fit-dir", str(self.root), "--regressor-type", "onset")

    def test_tr_mismatch_without_evoked_signal(self):
        loader = FakeLoader(rest_tr=1.3)
        _, results = self.run_cli(loader, "--n-penalized", "0", "--drift-cutoff", "0.01")
        info = results["info"]
        self.assertIn("YES", info["TR mismatch"])
        self.assertEqual(info["rest frames used"], "138 of 150")  # 180 s at 1.3 s
        null = results["pseudo"]["signal", "all"]
        real = results["real"]["signal", "all"]
        # Same noise process, so naive energies agree although nothing is evoked.
        self.assertLess(abs(real["naive_matched"][0] / null["naive"][:, 0].mean() - 1), 0.25)
        self.assertGreater(real["summary"]["bias_fraction"][0][0], 0.6)
        self.assertEqual(results["penalized"], {})

    def test_common_design_equals_relabelled_events(self):
        data = FakeLoader(conditions=("a", "b")).load(["one", "two"], True, False)
        X, labels, scales = build_run_designs(data, default_hrf())
        common = cli.common_designs(X, labels, scales)
        for events in data.events:
            events["trial_type"] = "any"
        Y, labels, scales = build_run_designs(data, default_hrf())
        self.assertEqual(common[0].shape[1], 28)
        factors = [scales[lab[:2]] for lab in labels]
        for got, expected in zip(common, Y):
            np.testing.assert_allclose(got, expected * factors, atol=1e-10)

    def test_common_response_and_sharing(self):
        # Both conditions evoke the same response, so it is fully shared.
        # 20 runs: with 6, the ratio's sampling SD is about 0.2.
        loader = FakeLoader(evoked=10.0, task_runs=20, conditions=("a", "b"))
        options = ("--n-penalized", "0")
        base_rows, base = self.run_cli(loader, *options)
        self.assertEqual(base["common"], {})
        with (self.root / "out/results.csv").open() as f:
            before = list(csv.DictReader(f))
        _, results = self.run_cli(loader, *options, "--common-response")
        with (self.root / "out/results.csv").open() as f:
            after = list(csv.DictReader(f))
        # The flag adds rows without changing any other result.
        self.assertEqual(before, [r for r in after if r["model"] != "common"])
        self.assertTrue(any(r["model"] == "common" for r in after))
        for task in ("one", "two"):
            self.assertEqual(results["sharing"][task]["n_conditions"], 2)
            self.assertAlmostEqual(
                results["sharing"][task]["ratio"][0][0], 1, delta=0.05
            )
            common = results["common"]["real"]["signal", task]
            separate = results["real"]["signal", task]
            self.assertLess(common["p"][0], 0.05)
            self.assertLess(
                common["summary"]["bias_fraction"][0][0],
                separate["summary"]["bias_fraction"][0][0],
            )
        text = (self.root / "out/summary.md").read_text()
        self.assertIn("## Common response", text)
        self.assertIn("## Sharing across conditions", text)

    def test_too_few_runs_and_missing_penalties(self):
        with self.assertRaisesRegex(ValueError, "too few runs"):
            self.run_cli(FakeLoader(task_runs=2), "--n-penalized", "0")
        with self.assertRaisesRegex(ValueError, "--fit-dir"):
            self.run_cli(FakeLoader())

    def test_rest_split_keeps_sessions_together(self):
        metas = [SimpleNamespace(session=s) for s in "aabbccdd"]
        self.assertEqual(cli.split_rest(metas), [[0, 1, 4, 5], [2, 3, 6, 7]])
        one = [SimpleNamespace(session="rest")] * 7
        self.assertEqual(cli.split_rest(one), [[0, 2, 4, 6], [1, 3, 5]])
        with self.assertRaisesRegex(ValueError, "too few rest runs"):
            cli.split_rest(one[:5])


if __name__ == "__main__":
    unittest.main()
