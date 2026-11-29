import importlib.util
import pickle
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "fusion_summary.py"
spec = importlib.util.spec_from_file_location("fusion_summary_cli", SCRIPT)
assert spec is not None and spec.loader is not None
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class FakeBasis:
    basis = np.eye(2)
    times = np.array([0.0, 1.0])


class FakeModel:
    coef_ = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.1, 0.0],
            [0.1, 0.0],
        ]
    )
    converged_ = np.array([True, True])
    feature_labels_: ClassVar[list[tuple[str, str, int]]] = [
        ("TaskA", "a", 0),
        ("TaskA", "a", 1),
        ("TaskB", "b", 0),
        ("TaskB", "b", 1),
    ]
    hrf_basis_ = FakeBasis()


class FusionSummaryCLITests(unittest.TestCase):
    def test_extract_pairs_and_basis(self):
        model = FakeModel()
        self.assertEqual(cli.extract_pairs(model), [("TaskA", "a"), ("TaskB", "b")])
        basis, times = cli.extract_basis(model)
        np.testing.assert_array_equal(basis, np.eye(2))
        np.testing.assert_array_equal(times, [0.0, 1.0])

    def test_parser_requires_matching_dataset_subject(self):
        args = cli.build_parser().parse_args(
            [
                "--model",
                "model.pkl",
                "--dataset",
                "language",
                "--out",
                "summary.pkl",
            ]
        )
        with (
            tempfile.TemporaryDirectory(),
            self.assertRaisesRegex(ValueError, "subject and --dataset"),
        ):
            cli.run(args)

    def test_run_saves_pickle_csv_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model_path = tmp / "model.pkl"
            out_path = tmp / "summary.pkl"
            csv_path = tmp / "edges.csv"
            json_path = tmp / "summary.json"

            with model_path.open("wb") as stream:
                pickle.dump(FakeModel(), stream, protocol=pickle.HIGHEST_PROTOCOL)

            args = cli.build_parser().parse_args(
                [
                    "--model",
                    str(model_path),
                    "--informative-mask",
                    str(tmp / "unused.npy"),
                    "--fusion-tolerance",
                    "0.2",
                    "--out",
                    str(out_path),
                    "--csv",
                    str(csv_path),
                    "--json",
                    str(json_path),
                ]
            )

            mask_path = tmp / "unused.npy"
            np.save(mask_path, np.array([True, True]))
            report = cli.run(args)

            self.assertEqual(report["n_voxels"], 2)
            self.assertEqual(report["summary"]["informative_converged_voxels"], 2)
            self.assertTrue(out_path.exists())
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())

            with out_path.open("rb") as stream:
                saved = pickle.load(stream)
            self.assertEqual(saved["pairs"], report["pairs"])


if __name__ == "__main__":
    unittest.main()
