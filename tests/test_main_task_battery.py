import argparse
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import main
from task_latent.dataset.events import (
    get_condition_onset_offsets,
    multitask_block_grouper,
)
from task_latent.dataset.loader import DataLoader, Dataset, ScanMetadata
from task_latent.model.basis import HRFBasis, convolve_event_with_basis
from task_latent.model.nn_regression import RowSpaceNuclearNormRegressor


def make_dataset():
    events = [
        pd.DataFrame(
            {
                "task": ["a", "b"],
                "trial_type": ["same", "same"],
                "onset": [1.0, 5.0],
                "duration": [1.0, 1.0],
            }
        ),
        pd.DataFrame(
            {"task": ["a"], "trial_type": ["same"], "onset": [2.0], "duration": [2.0]}
        ),
        pd.DataFrame(),
    ]
    bounds = [{"a": (-2, 8), "b": (4, 14)}, {"a": (1, 5)}, {}]
    metadata = [
        ScanMetadata(
            label="battery",
            conditions=[],
            tr=1.0,
            n_frames=12,
            session="1",
            run=str(i),
            scan_index=i,
            condition_onset_offsets=bounds[i],
        )
        for i in range(3)
    ]
    fmri = [np.arange(24, dtype=float).reshape(12, 2) / 10 + i for i in range(3)]
    return Dataset(
        fmri=fmri,
        events=events,
        scan_metadata=metadata,
        task_conditions=["same"],
        subject="01",
        normalize=True,
    )


class TaskBatteryTests(unittest.TestCase):
    def setUp(self):
        self.data = make_dataset()
        self.basis = HRFBasis(duration_sec=8, knots_per_sec=0.5, basis_type="cr")
        self.basis.create()

    def test_design_alignment_and_impulse_scale(self):
        runs, labels, scales = main.build_run_designs(self.data, self.basis)
        n_basis = self.basis.basis.shape[1]
        self.assertEqual(
            labels, [(t, "same", k) for t in ("a", "b") for k in range(n_basis)]
        )
        self.assertTrue(np.all(runs[1][:, n_basis:] == 0))
        self.assertTrue(np.all(runs[2] == 0))
        raw, _ = convolve_event_with_basis(
            self.data.events[0].iloc[[0]],
            tr=1,
            n_frames=12,
            basis=self.basis,
            per_condition_normalization=False,
            slicetime_ref=main.SLICE_TIMING_REF,
        )
        np.testing.assert_allclose(runs[0][:, :n_basis] * scales[("a", "same")], raw)
        self.assertAlmostEqual(
            sum(np.sum(r[:, :n_basis] ** 2) for r in runs.values()), 1.0
        )
        model = RowSpaceNuclearNormRegressor()
        model.coef_ = np.arange(len(labels) * 2, dtype=float).reshape(len(labels), 2)
        responses = main.predict_condition_responses(
            model, self.basis, labels, scales, 0.5
        )
        delta = np.zeros(len(np.arange(0, self.basis.duration_sec + 0.5, 0.5)))
        delta[0] = 1
        expected = (
            self.basis.project(delta, tr=0.5)
            @ model.coef_[:n_basis]
            / scales[("a", "same")]
        )
        np.testing.assert_allclose(responses[("a", "same")], expected)
        self.assertFalse(
            np.allclose(responses[("a", "same")], responses[("b", "same")])
        )

    def test_optional_condition_group_normalization(self):
        normalized, labels, scales = main.build_run_designs(
            self.data, self.basis, normalize_condition_groups=True
        )
        raw, raw_labels, raw_scales = main.build_run_designs(
            self.data, self.basis, normalize_condition_groups=False
        )
        default, default_labels, default_scales = main.build_run_designs(
            self.data, self.basis
        )
        self.assertEqual(labels, raw_labels)
        self.assertEqual(labels, default_labels)
        self.assertEqual(default_scales, scales)
        self.assertEqual(raw_scales, {pair: 1.0 for pair in scales})
        n_basis = self.basis.basis.shape[1]
        for i, pair in enumerate(sorted(scales)):
            cols = slice(i * n_basis, (i + 1) * n_basis)
            expected_norm = np.sqrt(sum(np.sum(x[:, cols] ** 2) for x in raw.values()))
            self.assertAlmostEqual(scales[pair], expected_norm)
            self.assertAlmostEqual(
                sum(np.sum(x[:, cols] ** 2) for x in normalized.values()), 1.0
            )
            for run in raw:
                np.testing.assert_allclose(
                    normalized[run][:, cols] * scales[pair], raw[run][:, cols]
                )
                np.testing.assert_array_equal(default[run][:, cols], normalized[run][:, cols])
        for run, events in enumerate(self.data.events):
            if events.empty:
                np.testing.assert_array_equal(raw[run], np.zeros_like(raw[run]))
                continue
            for i, pair in enumerate(sorted(scales)):
                group = events[(events["task"] == pair[0]) & (events["trial_type"] == pair[1])]
                if group.empty:
                    continue
                expected, _ = convolve_event_with_basis(
                    group, tr=1, n_frames=12, basis=self.basis,
                    per_condition_normalization=False,
                    per_task_normalization=False, slicetime_ref=main.SLICE_TIMING_REF,
                )
                np.testing.assert_allclose(raw[run][:, i*n_basis:(i+1)*n_basis], expected)
        model = RowSpaceNuclearNormRegressor()
        model.coef_ = np.arange(len(labels) * 2, dtype=float).reshape(len(labels), 2)
        responses = main.predict_condition_responses(model, self.basis, labels, raw_scales, 0.5)
        delta = np.zeros(len(np.arange(0, self.basis.duration_sec + 0.5, 0.5)))
        delta[0] = 1
        np.testing.assert_allclose(
            responses[("a", "same")],
            self.basis.project(delta, tr=0.5) @ model.coef_[:n_basis],
        )

    def test_zero_signal_only_rejected_when_normalizing(self):
        self.data.events[0].loc[:, "onset"] = 1000.0
        self.data.events[1].loc[:, "onset"] = 1000.0
        with self.assertRaisesRegex(ValueError, "No finite design signal"):
            main.build_run_designs(self.data, self.basis)
        runs, _, scales = main.build_run_designs(
            self.data, self.basis, normalize_condition_groups=False
        )
        self.assertTrue(all(np.count_nonzero(run) == 0 for run in runs.values()))
        self.assertTrue(all(scale == 1.0 for scale in scales.values()))

    def test_overlapping_masks_and_scores(self):
        masks = main.build_scoring_masks(self.data)
        self.assertEqual(
            np.flatnonzero(masks["a"]).tolist(), list(range(8)) + list(range(13, 17))
        )
        self.assertEqual(np.flatnonzero(masks["b"]).tolist(), list(range(4, 12)))
        self.assertEqual(int((masks["a"] & masks["b"]).sum()), 4)
        X = np.ones((36, 1))
        Y = np.vstack(self.data.fmri)
        model = RowSpaceNuclearNormRegressor()
        model.coef_ = np.array([[0.5, 1.0]])
        means, voxels = main.score_scoring_masks(model, X, Y, masks, voxel_chunk_size=1)
        for label, mask in masks.items():
            expected = model._r2_raw(Y[mask], (X @ model.coef_)[mask])
            np.testing.assert_allclose(voxels[label], expected)
            self.assertAlmostEqual(means[label], np.mean(expected))

    def test_multitask_grouping_and_window_ends(self):
        raw = pd.DataFrame(
            {
                "taskName": ["nBack", "nBack", "stroop", "nBack", "ToM2"],
                "trial_type": ["same", "same", "same", "same", "same"],
                "onset": [0.0, 1.0, 4.0, 7.0, 10.0],
                "duration": [2.0, 2.0, 1.0, 2.0, 1.0],
                "session": ["s"] * 5,
                "run": [1] * 5,
            }
        )
        grouped = multitask_block_grouper(raw)
        nback = grouped[grouped.task == "nBack"]
        self.assertEqual(nback.onset.tolist(), [0.0, 7.0])
        self.assertEqual(nback.duration.tolist(), [3.0, 2.0])
        self.assertIn("ToM", grouped.task.tolist())
        self.assertFalse(grouped[["task", "trial_type"]].isna().any().any())
        events = pd.DataFrame(
            {"task": ["x", "x"], "onset": [0.0, 9.0], "duration": [8.0, 1.0]}
        )
        self.assertEqual(
            get_condition_onset_offsets(events, ["task"], 1, offset_pad=0)["x"], (0, 10)
        )

    def test_language_loader_uses_trial_type_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.tsv"
            pd.DataFrame(
                {
                    "onset": [0, 5, 10],
                    "duration": [2, 3, 2],
                    "trial_type": ["rest", "reading", "listening"],
                }
            ).to_csv(path, sep="\t", index=False)
            loader = DataLoader.__new__(DataLoader)
            loader.dataset = "language"
            events, conditions, bounds = loader.events_to_df(
                str(path), "taskbattery", "s", 1, 1
            )
            self.assertEqual(set(conditions), {"reading", "listening"})
            self.assertEqual(set(bounds), {"reading", "listening"})
            self.assertEqual(set(events.task), {"taskbattery"})

    def test_main_synthetic_pipeline(self):
        class FakeImage:
            def to_filename(self, path):
                Path(path).touch()

        class FakeLoader:
            def __init__(self, dataset, subject):
                pass

            def load(self, normalize):
                return make_dataset()

            def to_4d(self, data):
                return FakeImage()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(main, "DataLoader", FakeLoader),
        ):
            args = argparse.Namespace(
                out_dir=tmp,
                subject="01",
                dataset="language",
                lambda_nuclear=0.1,
                lambda_l2=1.0,
                rank_k=None,
                max_iter=3,
                tol=1e-4,
                verbose=0,
                save_responses=True,
                response_dt=0.5,
                save_model=True,
            )
            main.main(args)
            out = Path(tmp) / "sub-01"
            for name in (
                "r2_scores.pkl",
                "vt_maps.nii.gz",
                "model.pkl",
                "responses/a/same.nii.gz",
                "responses/b/same.nii.gz",
            ):
                self.assertTrue((out / name).is_file())


if __name__ == "__main__":
    unittest.main()
