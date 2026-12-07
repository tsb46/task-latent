"""Tests for duration and onset task regressors."""

import contextlib
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import patch

import numpy as np
import pandas as pd

import main
import main_xy_pls
import regression_summary
from task_latent.dataset.loader import Dataset, ScanMetadata
from task_latent.model.basis import HRFBasis, convolve_event_with_basis


class DummyImage:
    def to_filename(self, filename):
        Path(filename).write_bytes(b"image")


class DummyNuclearModel:
    def __init__(self, **kwargs):
        self.feature_labels_: Any = None
        self.condition_scales_: Any = None
        self.hrf_basis_: Any = None
        self.regressor_type_: Any = None

    def fit(self, X, Y, **kwargs):
        self.coef_ = np.linalg.lstsq(X, Y, rcond=None)[0]
        self.Vt_ = np.zeros((1, Y.shape[1]))
        self.s_ = np.ones(1)
        self.n_iter_ = 1
        return self

    def score_detailed(self, X, Y):
        return {
            "r2_mean": 0.0,
            "r2_voxel": np.zeros(Y.shape[1]),
            "r2_percentiles": {5: 0.0},
        }

    def get_rank(self):
        return 1

    def get_effective_rank(self):
        return 1.0


def synthetic_data():
    events = pd.DataFrame(
        {
            "task": ["task", "task"],
            "trial_type": ["condition", "condition"],
            "onset": [2.0, 20.0],
            "duration": [4.0, 4.0],
        }
    )
    rng = np.random.default_rng(42)
    return Dataset(
        fmri=[rng.normal(size=(50, 3))],
        events=[events],
        scan_metadata=[
            ScanMetadata(
                label="task",
                conditions=["condition"],
                tr=1.0,
                n_frames=50,
                session="1",
                run="1",
                scan_index=0,
                condition_onset_offsets={},
            )
        ],
        task_conditions=["condition"],
        subject="01",
        normalize=True,
    )


class RegressorTypeTests(unittest.TestCase):
    def setUp(self):
        self.basis = HRFBasis(duration_sec=8, knots_per_sec=0.5).create(dt=0.1)

    def convolve(self, events, **kwargs):
        return convolve_event_with_basis(
            events, tr=1, n_frames=20, basis=self.basis, **kwargs
        )

    def test_onset_matches_unit_area_basis_and_ignores_durations(self):
        events = pd.DataFrame({"trial_type": ["a"], "onset": [2.0], "duration": [5.0]})
        actual, labels = self.convolve(events, slicetime_ref=0, regressor_type="onset")
        expected = np.zeros_like(actual)
        expected[2:11] = self.basis.basis[::10]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(labels, [f"a_knot_{i}" for i in range(actual.shape[1])])
        events["duration"] = 0
        zero, _ = self.convolve(events, slicetime_ref=0, regressor_type="onset")
        np.testing.assert_allclose(zero, actual, atol=1e-12)
        duration_zero, _ = self.convolve(events, slicetime_ref=0)
        np.testing.assert_allclose(duration_zero, 0.1 * actual, atol=1e-12)

    def test_duration_default_matches_direct_convolution(self):
        events = pd.DataFrame({"trial_type": ["a"], "onset": [2.0], "duration": [3.0]})
        default, _ = self.convolve(events, slicetime_ref=0)
        explicit, _ = self.convolve(events, slicetime_ref=0, regressor_type="duration")
        boxcar = np.zeros(191)
        boxcar[20:50] = 1
        expected = np.column_stack(
            [
                np.convolve(boxcar, self.basis.basis[:, k])[:191:10] * 0.1
                for k in range(self.basis.basis.shape[1])
            ]
        )
        np.testing.assert_allclose(default, expected, atol=1e-12)
        np.testing.assert_allclose(default, explicit, atol=1e-12)

    def test_onset_unit_area_is_independent_of_sampling_interval(self):
        events = pd.DataFrame({"trial_type": ["a"], "onset": [2.0], "duration": [4.0]})
        fine, _ = self.convolve(events, slicetime_ref=0, regressor_type="onset")
        coarse_basis = HRFBasis(duration_sec=8, knots_per_sec=0.5).create(dt=0.2)
        coarse, _ = convolve_event_with_basis(
            events, 1, 20, coarse_basis, slicetime_ref=0, regressor_type="onset"
        )
        np.testing.assert_allclose(fine, coarse, atol=1e-12)

    def test_cli_defaults_and_aliases(self):
        for module in (main, main_xy_pls):
            parser = module.build_parser()
            required = ["--subject", "01", "--dataset", "language"]
            self.assertEqual(parser.parse_args(required).regressor_type, "duration")
            self.assertEqual(
                parser.parse_args(
                    required + ["--regressor_type", "onset"]
                ).regressor_type,
                "onset",
            )

    def test_overlapping_pre_scan_and_out_of_scan_onsets(self):
        events = pd.DataFrame(
            {
                "trial_type": ["a"] * 5,
                "onset": [-2.0, 2.0, 2.0, -20.0, 50.0],
                "duration": [3.0] * 5,
            }
        )
        result, _ = self.convolve(events, slicetime_ref=0, regressor_type="onset")
        expected = np.zeros_like(result)
        expected[:7] += self.basis.basis[20::10]
        expected[2:11] += 2 * self.basis.basis[::10]
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_invalid_type_and_design_propagation(self):
        data = synthetic_data()
        with self.assertRaisesRegex(ValueError, "regressor_type"):
            self.convolve(data.events[0], regressor_type="invalid")
        with self.assertRaisesRegex(ValueError, "regressor_type"):
            main.build_run_designs(
                data, self.basis, regressor_type=cast(Any, "invalid")
            )
        onset, labels, scales = main.build_run_designs(
            data, self.basis, normalize_condition_groups=False, regressor_type="onset"
        )
        direct, _ = convolve_event_with_basis(
            data.events[0],
            1,
            50,
            self.basis,
            slicetime_ref=main.SLICE_TIMING_REF,
            regressor_type="onset",
        )
        np.testing.assert_allclose(onset[0], direct)
        self.assertEqual(len(labels), direct.shape[1])
        self.assertEqual(scales, {("task", "condition"): 1.0})
        duration, _, _ = main.build_run_designs(data, self.basis, False)
        self.assertGreater(np.linalg.norm(duration[0] - onset[0]), 0.1)

    def test_both_clis_save_type_and_use_onset_design(self):
        for module in (main, main_xy_pls):
            for kind in cast(
                tuple[Literal["duration", "onset"], ...], ("duration", "onset")
            ):
                with (
                    self.subTest(module=module.__name__, kind=kind),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    data = synthetic_data()
                    loader = SimpleNamespace(
                        load=lambda data=data, **kw: data, to_4d=lambda x: DummyImage()
                    )
                    extra = (
                        [
                            "--n-predictor-components",
                            "1",
                            "--n-response-components",
                            "1",
                            "--save-model",
                        ]
                        if module is main_xy_pls
                        else ["--save_model", "--verbose", "0"]
                    )
                    argv = [
                        "--subject",
                        "01",
                        "--dataset",
                        "language",
                        "--out_dir",
                        tmp,
                        "--regressor-type",
                        kind,
                        *extra,
                    ]
                    with (
                        patch.object(module, "DataLoader", return_value=loader),
                        patch.object(module, "build_scoring_masks", return_value={}),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        if module is main:
                            with (
                                patch.object(
                                    main,
                                    "AdaptiveNuclearNormRegressor",
                                    DummyNuclearModel,
                                ),
                                patch.object(
                                    main, "score_scoring_masks", return_value=({}, {})
                                ),
                            ):
                                main.main(main.build_parser().parse_args(argv))
                        else:
                            module.main(argv)
                    out = Path(tmp) / "language" / "sub-01"
                    with (out / "r2_scores.pkl").open("rb") as f:
                        scores = pickle.load(f)
                    model_name = "model.pkl" if module is main else "xy_pls_model.pkl"
                    with (out / model_name).open("rb") as f:
                        model = pickle.load(f)
                    self.assertEqual(scores["params"]["regressor_type"], kind)
                    self.assertEqual(model.regressor_type_, kind)
                    fresh = synthetic_data()
                    designs, _, scales = main.build_run_designs(
                        fresh, model.hrf_basis_, regressor_type=kind
                    )
                    self.assertEqual(model.condition_scales_, scales)
                    if module is main_xy_pls:
                        np.testing.assert_allclose(
                            model.X_mean_, designs[0].mean(axis=0), atol=1e-7
                        )

    def test_summary_rebuilds_saved_onset_design_with_saved_scale(self):
        data = synthetic_data()
        designs, labels, scales = main.build_run_designs(
            data, self.basis, regressor_type="onset"
        )
        model = DummyNuclearModel().fit(designs[0], data.fmri[0])
        model.feature_labels_ = labels
        model.condition_scales_ = scales
        model.hrf_basis_ = self.basis
        model.regressor_type_ = "onset"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pkl"
            with path.open("wb") as f:
                pickle.dump(model, f)
            args = regression_summary.build_parser().parse_args(
                [
                    "--model",
                    str(path),
                    "--dataset",
                    "language",
                    "--subject",
                    "01",
                    "--out",
                    str(Path(tmp) / "report.pkl"),
                ]
            )
            spectrum = {"rank": 1, "effective_rank": 1.0, "n_iter": 1}
            loader = SimpleNamespace(load=lambda **kw: data)
            with (
                patch.object(regression_summary, "DataLoader", return_value=loader),
                patch.object(
                    regression_summary, "coefficient_spectrum", return_value=spectrum
                ),
                patch.object(
                    regression_summary,
                    "component_hemodynamic_responses",
                    return_value={},
                ),
                patch.object(
                    regression_summary, "_score_model", return_value={"r2_mean": 0.0}
                ) as score,
                patch.object(
                    regression_summary, "build_scoring_masks", return_value={}
                ),
                patch.object(
                    regression_summary, "score_scoring_masks", return_value=({}, {})
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                regression_summary.run(args)
            np.testing.assert_allclose(score.call_args.args[1], designs[0])


if __name__ == "__main__":
    unittest.main()
