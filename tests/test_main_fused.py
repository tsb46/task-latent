import argparse
import importlib.util
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import ClassVar, cast
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd

import main
from task_latent.dataset.loader import Dataset, ScanMetadata
from task_latent.model.basis import HRFBasis, convolve_event_with_basis


def make_data():
    events = [
        pd.DataFrame(
            {
                "task": ["alpha", "alpha", " Instruct ", "beta"],
                "trial_type": ["go", "INSTRUCTION", "cue", "custom"],
                "onset": [1.0, 5.0, 9.0, 13.0],
                "duration": [1.0] * 4,
            }
        ),
        pd.DataFrame(
            {
                "task": ["alpha", "beta"],
                "trial_type": ["go", "go"],
                "onset": [2.0, 8.0],
                "duration": [1.0, 1.0],
            }
        ),
    ]
    metadata = [
        ScanMetadata(
            label="battery",
            conditions=[],
            tr=1.0,
            n_frames=20,
            session="1",
            run=str(i),
            scan_index=i,
            condition_onset_offsets={"window": (1, 15), "short": (0, 1)}
            if i == 0
            else {"window": (2, 12)},
        )
        for i in range(2)
    ]
    rng = np.random.default_rng(42)
    fmri = [rng.normal(size=(20, 3)) for _ in events]
    fmri[0][:, 2] = 2
    fmri[1][:, 2] = 2
    return Dataset(
        fmri=fmri,
        events=events,
        scan_metadata=metadata,
        task_conditions=[],
        subject="01",
        normalize=True,
    )


class FakeFused:
    def __init__(
        self,
        lambda_fusion,
        basis,
        times,
        max_iter=1000,
        tol=1e-4,
        voxel_batch_size=128,
        n_jobs=1,
        verbose=0,
    ):
        self.basis = basis
        self.n_jobs = n_jobs

    def fit(self, X_runs, Y_runs):
        self.coef_ = (
            np.arange(X_runs[0].shape[1] * Y_runs[0].shape[1], dtype=float).reshape(
                X_runs[0].shape[1], -1
            )
            / 30
        )
        self.graph_edges_ = [(0, 1)]
        self.converged_ = np.ones(Y_runs[0].shape[1], dtype=bool)
        self.n_iter_ = 2
        self.curve_transform_ = np.eye(self.basis.shape[1])
        return self

    def predict_task(self, X, voxel_slice=None):
        if voxel_slice is None:
            voxel_slice = slice(None)
        return X @ self.coef_[:, voxel_slice]


class FakeLoader:
    images: ClassVar[list[np.ndarray]] = []

    def __init__(self, dataset, subject):
        pass

    def load(self, normalize):
        assert normalize
        return make_data()

    def to_4d(self, data):
        self.images.append(data.copy())
        return nib.Nifti1Image(data.T.reshape((3, 1, 1, len(data))), np.eye(4))


def args_for(tmp):
    return argparse.Namespace(
        out_dir=tmp,
        subject="01",
        dataset="language",
        model="fused",
        lambda_fusion=1.0,
        voxel_batch_size=1,
        n_jobs=1,
        max_iter=10,
        tol=1e-4,
        verbose=0,
        save_responses=True,
        response_dt=7.0,
        save_model=True,
    )


class FusedWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.data = make_data()
        self.basis = HRFBasis(
            duration_sec=8, knots_per_sec=0.5, basis_type="cr"
        ).create()

    def test_parser_n_jobs_default_and_override(self):
        parser = main.build_parser()
        base = ["-s", "01", "-d", "language"]
        self.assertEqual(parser.parse_args(base).n_jobs, 1)
        self.assertEqual(parser.parse_args(base + ["--n_jobs", "3"]).n_jobs, 3)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            parser.parse_args(base + ["--n_jobs", "0"])

    def test_designs_are_physical_and_include_instruction_conditions(self):
        X, pairs, scales = main.build_fused_designs(self.data, self.basis)
        k = self.basis.basis.shape[1]
        self.assertEqual(
            pairs,
            [
                (" Instruct ", "cue"),
                ("alpha", "INSTRUCTION"),
                ("alpha", "go"),
                ("beta", "custom"),
                ("beta", "go"),
            ],
        )
        self.assertEqual([x.shape[1] for x in X], [len(pairs) * k] * 2)
        raw, _ = convolve_event_with_basis(
            self.data.events[0].iloc[[0]],
            tr=1.0,
            basis=self.basis,
            n_frames=20,
            per_condition_normalization=False,
            per_task_normalization=False,
            slicetime_ref=main.SLICE_TIMING_REF,
        )
        alpha_go = pairs.index(("alpha", "go"))
        np.testing.assert_allclose(X[0][:, alpha_go * k : (alpha_go + 1) * k], raw)
        self.assertGreater(scales[("alpha", "go")], 0)
        self.assertTrue(np.any(X[0]))
        self.assertTrue(np.all(X[1][:, : 2 * k] == 0))

    def test_invalid_inputs(self):
        self.data.fmri[1] = self.data.fmri[1][:, :2]
        with self.assertRaisesRegex(ValueError, "voxel"):
            main.build_fused_designs(self.data, self.basis)
        self.data = make_data()
        self.data.events[0].loc[0, "duration"] = -1
        with self.assertRaisesRegex(ValueError, "duration"):
            main.build_fused_designs(self.data, self.basis)

    def test_chunked_task_scores_match_pooled_predictions(self):
        X, _, _ = main.build_fused_designs(self.data, self.basis)
        model = FakeFused(1, self.basis.basis, self.basis.times).fit(X, self.data.fmri)
        masks = main.build_scoring_masks(self.data)
        scores = main.score_fused_runs(model, X, self.data.fmri, masks, 1)
        actual = np.vstack(self.data.fmri)
        pred = np.vstack([model.predict_task(x) for x in X])
        expected = main.RowSpaceNuclearNormRegressor._r2_raw(actual, pred)
        np.testing.assert_allclose(scores["r2_voxel"], expected)
        mask = masks["window"]
        np.testing.assert_allclose(
            scores["r2_voxel_by_task"]["window"],
            main.RowSpaceNuclearNormRegressor._r2_raw(actual[mask], pred[mask]),
        )
        self.assertNotIn("short", scores["r2_by_task"])
        self.assertEqual(scores["r2_voxel"][2], 0)
        np.testing.assert_array_equal(
            scores["r2_informative_mask"], [True, True, False]
        )
        self.assertAlmostEqual(scores["r2_mean_informative"], expected[:2].mean())
        self.assertEqual(scores["n_voxels_informative"], 2)
        self.assertAlmostEqual(
            scores["r2_percentiles_informative"][50], np.median(expected[:2])
        )
        self.assertEqual(scores["n_voxels_informative_by_task"]["window"], 2)

    def test_constant_voxels_and_window_specific_informative_scores(self):
        class Predictions:
            def predict_task(self, X, voxel_slice):
                return X[:, voxel_slice]

        # 0.1 exposes rounding in the chunked mean for constant values.
        Y = [
            np.array([[0.1, 0.0, 1.0], [0.1, 0.0, 2.0]]),
            np.array([[0.1, 1.0, 3.0], [0.1, 1.0, 4.0]]),
        ]
        X = [y.copy() for y in Y]
        X[0][:, 1] = 3.0
        masks = {
            "first": np.array([True, True, False, False]),
            "constant": np.array([True, False, True, False]),
        }
        scores = main.score_fused_runs(Predictions(), X, Y, masks, 2)
        np.testing.assert_array_equal(scores["r2_voxel"], [1.0, -17.0, 1.0])
        np.testing.assert_array_equal(
            scores["r2_informative_mask"], [False, True, True]
        )
        self.assertEqual(scores["r2_mean_informative"], -8.0)
        np.testing.assert_array_equal(
            scores["r2_informative_mask_by_task"]["first"], [False, False, True]
        )
        self.assertEqual(scores["r2_mean_informative_by_task"]["first"], 1.0)
        self.assertEqual(scores["n_voxels_informative_by_task"]["first"], 1)
        self.assertEqual(scores["r2_percentiles_informative_by_task"]["first"][95], 1.0)

        constant = [np.full((2, 2), 0.1), np.full((2, 2), 0.1)]
        all_constant = main.score_fused_runs(
            Predictions(),
            constant,
            constant,
            {"all": np.ones(4, dtype=bool)},
            1,
        )
        np.testing.assert_array_equal(all_constant["r2_voxel"], [1.0, 1.0])
        self.assertEqual(all_constant["n_voxels_informative"], 0)
        self.assertTrue(np.isnan(all_constant["r2_mean_informative"]))
        self.assertTrue(np.isnan(all_constant["r2_percentiles_informative"][50]))
        self.assertTrue(np.isnan(all_constant["r2_mean_informative_by_task"]["all"]))
        self.assertEqual(all_constant["n_voxels_informative_by_task"]["all"], 0)

    def test_fake_end_to_end(self):
        module = types.ModuleType("task_latent.model.fused_regression")
        module.__dict__["FusedResponseRegressorSCS"] = FakeFused
        FakeLoader.images = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(main, "DataLoader", FakeLoader),
            patch.dict(sys.modules, {module.__name__: module}),
        ):
            args = args_for(tmp)
            args.n_jobs = 3
            main.main(args)
            out = Path(tmp) / "sub-01" / "fused" / "language"
            with open(out / "r2_scores.pkl", "rb") as f:
                scores = pickle.load(f)
            with open(out / "model.pkl", "rb") as f:
                model = pickle.load(f)
            self.assertEqual(scores["params"]["n_jobs"], 3)
            self.assertEqual(model.n_jobs, 3)
            self.assertNotIn("rank", scores)
            self.assertFalse((out / "vt_maps.nii.gz").exists())
            self.assertEqual(
                scores["condition_labels"],
                [
                    (" Instruct ", "cue"),
                    ("alpha", "INSTRUCTION"),
                    ("alpha", "go"),
                    ("beta", "custom"),
                    ("beta", "go"),
                ],
            )
            self.assertEqual(
                scores["run_metadata"][0]["event_task_labels"],
                [" Instruct ", "alpha", "beta"],
            )
            self.assertEqual(
                scores["run_metadata"][1]["event_task_labels"], ["alpha", "beta"]
            )
            self.assertNotIn("instruction_pairs", scores)
            self.assertNotIn("instruction_by_run", scores)
            self.assertNotIn("nuisance_columns_by_run", scores)
            self.assertNotIn(
                "instruction_task_labels_unknown_origin", scores["run_metadata"][0]
            )
            self.assertIn("ordinary conditions", scores["event_description"])
            self.assertEqual(len(scores["graph_edges"]), 1)
            np.testing.assert_array_equal(
                scores["response_times_seconds"], [0, 7, 14, 21, 28]
            )
            self.assertEqual(len(FakeLoader.images), len(scores["condition_labels"]))
            self.assertEqual(
                scores["response_paths"][(" Instruct ", "cue")],
                "responses/ Instruct /cue.nii.gz",
            )
            self.assertEqual(
                scores["response_paths"][("alpha", "INSTRUCTION")],
                "responses/alpha/INSTRUCTION.nii.gz",
            )
            from scipy.interpolate import interp1d

            phi = interp1d(model.hrf_basis_.times, model.hrf_basis_.basis, axis=0)(
                scores["response_times_seconds"]
            )
            k = phi.shape[1]
            for i, pair in enumerate(scores["condition_labels"]):
                path = out / scores["response_paths"][pair]
                image = nib.load(path)
                header = cast(nib.Nifti1Header, image.header)
                self.assertEqual(header.get_xyzt_units()[1], "sec")
                self.assertEqual(cast(tuple[float, ...], header.get_zooms())[3], 7.0)
                np.testing.assert_allclose(
                    FakeLoader.images[i],
                    phi @ model.coef_[i * k : (i + 1) * k],
                    atol=1e-6,
                )
            data = make_data()
            X, _, _ = main.build_fused_designs(data, model.hrf_basis_)
            expected = main.score_fused_runs(
                model, X, data.fmri, main.build_scoring_masks(data), 2
            )
            np.testing.assert_allclose(scores["r2_voxel"], expected["r2_voxel"])

    def test_dataset_isolation_and_existing_outputs_are_never_reused(self):
        module = types.ModuleType("task_latent.model.fused_regression")
        module.__dict__["FusedResponseRegressorSCS"] = FakeFused
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(main, "DataLoader", FakeLoader),
            patch.dict(sys.modules, {module.__name__: module}),
        ):
            args = args_for(tmp)
            main.main(args)
            language = Path(tmp) / "sub-01" / "fused" / "language"
            original_score = (language / "r2_scores.pkl").read_bytes()
            original_model = (language / "model.pkl").read_bytes()
            original_responses = {
                p: p.read_bytes() for p in (language / "responses").rglob("*.nii.gz")
            }
            args.save_model = False
            args.save_responses = False
            with self.assertRaises(FileExistsError):
                main.main(args)
            self.assertEqual((language / "r2_scores.pkl").read_bytes(), original_score)
            self.assertEqual((language / "model.pkl").read_bytes(), original_model)
            self.assertEqual(
                {p: p.read_bytes() for p in (language / "responses").rglob("*.nii.gz")},
                original_responses,
            )
            args.dataset = "multitask"
            main.main(args)
            multitask = language.parent / "multitask"
            self.assertTrue((multitask / "r2_scores.pkl").exists())
            self.assertFalse((multitask / "model.pkl").exists())
            self.assertFalse((multitask / "responses").exists())
            with open(multitask / "r2_scores.pkl", "rb") as f:
                self.assertEqual(pickle.load(f)["dataset"], "multitask")
            with self.assertRaises(FileExistsError):
                main.run_fused(
                    args,
                    FakeLoader("multitask", "01"),
                    self.data,
                    self.basis,
                    multitask,
                )

    def test_instruction_task_is_an_ordinary_condition_and_in_run_provenance(self):
        module = types.ModuleType("task_latent.model.fused_regression")
        module.__dict__["FusedResponseRegressorSCS"] = FakeFused
        self.data.events[0].loc[1, "task"] = "gamma"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(main, "DataLoader", FakeLoader),
            patch.object(FakeLoader, "load", return_value=self.data),
            patch.dict(sys.modules, {module.__name__: module}),
        ):
            args = args_for(tmp)
            args.save_model = False
            args.save_responses = False
            main.main(args)
            out = Path(tmp) / "sub-01" / "fused" / "language"
            with open(out / "r2_scores.pkl", "rb") as f:
                scores = pickle.load(f)
            self.assertIn("gamma", scores["run_metadata"][0]["event_task_labels"])
            self.assertNotIn("gamma", scores["run_metadata"][1]["event_task_labels"])
            self.assertIn(("gamma", "INSTRUCTION"), scores["condition_labels"])
            self.assertNotIn("instruction_by_run", scores)

    def test_failed_fit_directory_cannot_be_reused(self):
        module = types.ModuleType("task_latent.model.fused_regression")
        module.__dict__["FusedResponseRegressorSCS"] = FakeFused
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(main, "DataLoader", FakeLoader),
            patch.object(FakeFused, "fit", side_effect=RuntimeError("fit failed")),
            patch.dict(sys.modules, {module.__name__: module}),
        ):
            args = args_for(tmp)
            with self.assertRaisesRegex(RuntimeError, "fit failed"):
                main.main(args)
            out = Path(tmp) / "sub-01" / "fused" / "language"
            self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError):
                main.main(args)

    def test_existing_directory_or_partial_fit_blocks_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = args_for(tmp)
            out = Path(tmp) / "sub-01" / "fused" / "language"
            out.mkdir(parents=True)
            marker = out / "user-file"
            marker.write_text("keep")
            with (
                patch.object(main, "DataLoader") as loader,
                self.assertRaises(FileExistsError),
            ):
                main.main(args)
            loader.assert_not_called()
            self.assertEqual(marker.read_text(), "keep")

    def test_fused_model_requires_explicit_lambda(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = args_for(tmp)
            args.lambda_fusion = None
            with self.assertRaisesRegex(ValueError, "explicit"):
                main.main(args)

    @unittest.skipUnless(
        importlib.util.find_spec("task_latent.model.fused_regression"),
        "fused estimator not yet available",
    )
    def test_real_estimator_end_to_end(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(main, "DataLoader", FakeLoader),
        ):
            args = args_for(tmp)
            args.save_model = False
            main.main(args)
            with open(Path(tmp) / "sub-01/fused/language/r2_scores.pkl", "rb") as f:
                scores = pickle.load(f)
            self.assertEqual(len(scores["condition_labels"]), 5)
            self.assertEqual(scores["r2_voxel"].shape, (3,))


if __name__ == "__main__":
    unittest.main()
