import unittest
import warnings
from typing import Any, cast
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from bids.layout import Query

from task_latent.dataset.loader import DataLoader
from task_latent.io.file import FileMapper


class MaskValidationTests(unittest.TestCase):
    def setUp(self):
        self.loader = DataLoader.__new__(DataLoader)
        self.loader.mask = nib.Nifti1Image(np.ones((2, 1, 1)), np.eye(4))

    def load(self, values, normalize=False, affine=None):
        img = nib.Nifti1Image(
            np.asarray(values, dtype=float).reshape(2, 1, 1, 2),
            np.eye(4) if affine is None else affine,
        )
        with patch("task_latent.dataset.loader.nib.load", return_value=img):
            return self.loader.load_fmri(
                "synthetic.nii.gz", normalize=normalize, verbose=False
            )

    def test_nonfinite_masked_data_is_rejected_before_normalization(self):
        for value in (np.nan, np.inf, -np.inf):
            for normalize in (False, True):
                with (
                    self.subTest(value=value, normalize=normalize),
                    self.assertRaisesRegex(ValueError, "non.finite"),
                ):
                    self.load([1, value, 2, 3], normalize=normalize)

    def test_finite_constant_voxel_normalizes_to_zero(self):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Precision loss occurred")
            result = self.load([1, 1, 1, 3], normalize=True)
        np.testing.assert_allclose(result[:, 0], [0, 0])
        np.testing.assert_allclose(result[:, 1], [-1, 1])

    def test_mask_grid_mismatch_is_rejected(self):
        affine = np.eye(4)
        affine[0, 3] = 4
        with self.assertRaises(ValueError):
            self.load([1, 2, 3, 4], affine=affine)

    def test_nonfinite_image_and_mask_affines_are_rejected(self):
        for invalid_image in (True, False):
            with self.subTest(invalid_image=invalid_image):
                self.loader.mask = nib.Nifti1Image(np.ones((2, 1, 1)), np.eye(4))
                img = nib.Nifti1Image(np.ones((2, 1, 1, 2)), np.eye(4))
                affine = (img if invalid_image else self.loader.mask).affine
                assert affine is not None
                affine[0, 0] = np.nan
                with (
                    patch("task_latent.dataset.loader.nib.load", return_value=img),
                    self.assertRaisesRegex(ValueError, "non-finite affine"),
                ):
                    self.loader.load_fmri("synthetic.nii.gz", verbose=False)

    def test_nonfinite_values_outside_mask_are_excluded(self):
        self.loader.mask = nib.Nifti1Image(
            np.array([1.0, 0.0]).reshape(2, 1, 1), np.eye(4)
        )
        np.testing.assert_array_equal(self.load([1, 2, np.nan, np.inf]), [[1], [2]])


class FakeFile:
    def __init__(self, path, **entities):
        self.path = path
        self.entities = entities

    def get_entities(self):
        return self.entities


class FakeLayout:
    def __init__(self, files):
        self.files = files

    def get_sessions(self, **filters):
        return sorted({f.entities["session"] for f in self.get(**filters)})

    def get(self, **filters):
        def matches(file):
            for key, value in filters.items():
                actual = file.entities.get(key)
                if value is Query.NONE:
                    if actual is not None:
                        return False
                elif actual != value:
                    return False
            return True

        return [file for file in self.files if matches(file)]


def make_file(
    path,
    *,
    session="s1",
    task="task",
    run=None,
    scope="derivatives",
    suffix="bold",
    desc: str | None = "preprocfinal",
    extension=".nii.gz",
):
    entities = {
        "subject": "01",
        "session": session,
        "task": task,
        "scope": scope,
        "suffix": suffix,
        "desc": desc,
        "extension": extension,
    }
    if run is not None:
        entities["run"] = run
    return FakeFile(path, **entities)


class RunDiscoveryTests(unittest.TestCase):
    def mapper(self, files):
        mapper = FileMapper.__new__(FileMapper)
        mapper.subject = "01"
        mapper.tasks = ["task"]
        mapper.sessions = ["s1", "s2"]
        mapper.layout = cast(Any, FakeLayout(files))
        mapper._create_task_session_run_iter()
        return mapper

    def test_only_final_bold_files_contribute_runs_and_sessions(self):
        mapper = self.mapper(
            [
                make_file("run2", run="02"),
                make_file("run1", run="01"),
                make_file(
                    "confounds", suffix="timeseries", desc="confounds", extension=".tsv"
                ),
                make_file("other-session", session="s2", desc="preproc"),
            ]
        )
        self.assertEqual(mapper.tasks_iter, {"task": {"s1": ["01", "02"]}})

    def test_single_runless_bold_is_retained_and_events_match_runless(self):
        mapper = self.mapper(
            [
                make_file("bold"),
                make_file(
                    "events", scope="raw", suffix="events", desc=None, extension=".tsv"
                ),
                make_file(
                    "events-run1",
                    scope="raw",
                    suffix="events",
                    desc=None,
                    extension=".tsv",
                    run="01",
                ),
            ]
        )
        self.assertEqual(mapper.tasks_iter, {"task": {"s1": [None]}})
        self.assertEqual(
            mapper.get_session_event_files("s1", "task", exact_run=True), ["events"]
        )
        self.assertEqual(len(mapper.get_session_event_files("s1", "task")), 2)

    def test_ambiguous_runless_bold_is_rejected(self):
        for extra in (make_file("numbered", run="01"), make_file("another-runless")):
            with (
                self.subTest(extra=extra.path),
                self.assertRaisesRegex(ValueError, "runless"),
            ):
                self.mapper([make_file("runless"), extra])

    def test_loader_uses_discovered_sessions_and_exact_runless_events(self):
        mapper = self.mapper(
            [
                make_file("bold"),
                make_file(
                    "events", scope="raw", suffix="events", desc=None, extension=".tsv"
                ),
                make_file(
                    "unrelated",
                    session="s2",
                    scope="raw",
                    suffix="events",
                    desc=None,
                    extension=".tsv",
                ),
            ]
        )
        mapper.get_tr = lambda task: 2.0
        loader = DataLoader.__new__(DataLoader)
        loader.subject = "01"
        loader.tasks = ["task"]
        loader.exclude_rest = True
        loader.file_mapper = mapper
        loader.load_fmri = lambda *args, **kwargs: np.ones((2, 1))
        with patch.object(
            loader, "events_to_df", return_value=(pd.DataFrame(), [], {})
        ):
            result = loader.load(verbose=False)
        self.assertEqual(
            [(m.session, m.run) for m in result.scan_metadata], [("s1", None)]
        )

    def test_missing_final_bold_reports_no_sessions(self):
        mapper = self.mapper([make_file("unprocessed", desc="preproc")])
        mapper.get_tr = lambda task: 2.0
        loader = DataLoader.__new__(DataLoader)
        loader.subject = "01"
        loader.tasks = ["task"]
        loader.file_mapper = mapper
        with self.assertRaisesRegex(ValueError, "No sessions found"):
            loader.load(verbose=False)

    def test_runless_bold_does_not_match_numbered_events(self):
        mapper = self.mapper(
            [
                make_file("bold"),
                make_file(
                    "events-run1",
                    scope="raw",
                    suffix="events",
                    desc=None,
                    extension=".tsv",
                    run="01",
                ),
            ]
        )
        mapper.get_tr = lambda task: 2.0
        loader = DataLoader.__new__(DataLoader)
        loader.subject = "01"
        loader.tasks = ["task"]
        loader.exclude_rest = True
        loader.file_mapper = mapper
        loader.load_fmri = lambda *args, **kwargs: np.ones((2, 1))
        with self.assertRaisesRegex(ValueError, "No event file found"):
            loader.load(verbose=False)

    def test_duplicate_numbered_bold_files_are_not_silently_selected(self):
        mapper = self.mapper(
            [make_file("bold1", run="01"), make_file("bold2", run="01")]
        )
        mapper.get_tr = lambda task: 2.0
        loader = DataLoader.__new__(DataLoader)
        loader.subject = "01"
        loader.tasks = ["task"]
        loader.file_mapper = mapper
        with self.assertRaisesRegex(ValueError, "Multiple fMRI files"):
            loader.load(verbose=False)


if __name__ == "__main__":
    unittest.main()
