"""Exercise the main CLI's smoothing integration with small synthetic data."""

import contextlib
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.interpolate import CubicSpline

import main as main_module
from task_latent.model.basis import HRFBasis
from task_latent.model.nn_regression import RowSpaceNuclearNormRegressor


class DummyNifti:
    """Record the volume supplied to the writer without requiring image data."""

    def __init__(self, data, writes):
        self.data = np.array(data, copy=True)
        self.writes = writes

    def to_filename(self, filename):
        path = Path(filename)
        self.writes[path] = self.data
        path.write_bytes(b"synthetic nifti")


def independent_curvature_block(basis):
    """Integrate spline curvature products by exact per-interval Simpson rule."""
    times = basis.times
    spline = CubicSpline(times, basis.basis, axis=0)
    left = spline(times[:-1], 2)
    mid = spline((times[:-1] + times[1:]) / 2, 2)
    right = spline(times[1:], 2)
    widths = np.diff(times) / 6
    return sum(
        width * (np.outer(a, a) + 4 * np.outer(b, b) + np.outer(c, c))
        for width, a, b, c in zip(widths, left, mid, right)
    )


class MainSmoothingTests(unittest.TestCase):
    def setUp(self):
        self.basis = HRFBasis(
            duration_sec=30.0,
            knots_per_sec=0.25,
            knot_spacing="uniform",
            basis_type="cr",
            zero_at_onset=True,
        ).create()
        self.k = self.basis.basis.shape[1]
        self.pairs = [("alpha", "z"), ("beta", "a"), ("beta", "z")]
        # Deliberately non-monotonic, so sorting by scale or swapping pairs fails.
        self.scales = dict(zip(self.pairs, (0.65, 2.3, 1.15)))
        self.labels = [(*pair, k) for pair in self.pairs for k in range(self.k)]
        rng = np.random.default_rng(2026)
        raw = rng.normal(size=(64, len(self.labels)))
        for i, pair in enumerate(self.pairs):
            sl = slice(i * self.k, (i + 1) * self.k)
            raw[:, sl] *= self.scales[pair] / np.linalg.norm(raw[:, sl])
        self.X = raw / np.repeat(list(self.scales.values()), self.k)
        self.Y = self.X @ rng.normal(size=(len(self.labels), 3))
        self.Y += 0.02 * rng.normal(size=self.Y.shape)
        self.runs = {0: self.X[:30].copy(), 1: self.X[30:].copy()}
        self.data = SimpleNamespace(fmri=[self.Y[:30].copy(), self.Y[30:].copy()])
        self.mask = np.ones(len(self.Y), dtype=bool)
        self.masks = {"synthetic": self.mask}
        block = independent_curvature_block(self.basis)
        self.penalty = np.zeros((len(self.labels), len(self.labels)))
        for i, pair in enumerate(self.pairs):
            sl = slice(i * self.k, (i + 1) * self.k)
            self.penalty[sl, sl] = block / self.scales[pair] ** 2
        self.block = block

    def run_cli(self, smooth_args, expected_lambda):
        original_fit = RowSpaceNuclearNormRegressor.fit
        fits = []
        writes = {}

        def capture_fit(model, X, Y, **kwargs):
            fits.append((model, X.copy(), Y.copy(), kwargs.copy()))
            return original_fit(model, X, Y, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            args = main_module.build_parser().parse_args(
                [
                    "--subject",
                    "01",
                    "--dataset",
                    "language",
                    "--out_dir",
                    tmp,
                    "--lambda_nuclear",
                    "0.03",
                    "--lambda_l2",
                    "0.2",
                    "--max_iter",
                    "2000",
                    "--tol",
                    "1e-10",
                    "--verbose",
                    "0",
                    "--save_model",
                    "--save_responses",
                    "--response_dt",
                    "2",
                    *smooth_args,
                ]
            )
            self.assertEqual(args.lambda_smooth, expected_lambda)
            loader = SimpleNamespace(
                load=Mock(return_value=self.data),
                to_4d=lambda array: DummyNifti(array, writes),
            )
            scoring_result = ({"synthetic": 0.25}, {"synthetic": np.full(3, 0.25)})
            with (
                patch.object(
                    main_module, "DataLoader", return_value=loader
                ) as loader_cls,
                patch.object(
                    main_module,
                    "build_run_designs",
                    return_value=(self.runs, self.labels, self.scales),
                ) as design_builder,
                patch.object(
                    main_module, "build_scoring_masks", return_value=self.masks
                ) as mask_builder,
                patch.object(
                    main_module, "score_scoring_masks", return_value=scoring_result
                ) as scorer,
                patch.object(
                    main_module,
                    "build_smoothness_matrix",
                    wraps=main_module.build_smoothness_matrix,
                ) as penalty_builder,
                patch.object(RowSpaceNuclearNormRegressor, "fit", capture_fit),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main_module.main(args)

            loader_cls.assert_called_once_with("language", "01")
            loader.load.assert_called_once_with(normalize=True)
            design_builder.assert_called_once()
            self.assertIs(design_builder.call_args.args[0], self.data)
            self.assertIsInstance(design_builder.call_args.args[1], HRFBasis)
            self.assertEqual(
                design_builder.call_args.kwargs, {"normalize_condition_groups": True}
            )
            mask_builder.assert_called_once_with(self.data)
            self.assertEqual(len(fits), 1)
            fitted, X_fit, Y_fit, fit_kwargs = fits[0]
            self.assertIsInstance(fitted, RowSpaceNuclearNormRegressor)
            np.testing.assert_array_equal(X_fit, self.X)
            np.testing.assert_array_equal(Y_fit, self.Y)
            self.assertIs(scorer.call_args.args[0], fitted)
            np.testing.assert_array_equal(scorer.call_args.args[1], self.X)
            np.testing.assert_array_equal(scorer.call_args.args[2], self.Y)
            self.assertIs(scorer.call_args.args[3], self.masks)

            if expected_lambda:
                penalty_builder.assert_called_once()
                call = penalty_builder.call_args
                np.testing.assert_allclose(
                    call.args[2], [self.scales[p] for p in self.pairs]
                )
                self.assertEqual(call.kwargs["duration_sec"], self.basis.duration_sec)
                self.assertEqual(set(fit_kwargs), {"smoothness_matrix"})
                np.testing.assert_allclose(
                    fit_kwargs["smoothness_matrix"],
                    self.penalty,
                    rtol=1e-11,
                    atol=1e-12,
                )
            else:
                penalty_builder.assert_not_called()
                self.assertEqual(fit_kwargs, {})

            # A separate real fit uses an independently integrated penalty, not
            # the matrix captured from main. The disabled path passes no matrix.
            reference = RowSpaceNuclearNormRegressor(
                lambda_nuclear=0.03,
                lambda_l2=0.2,
                lambda_smooth=expected_lambda,
                max_iter=2000,
                tol=1e-10,
                verbose=0,
            )
            reference_kwargs = (
                {"smoothness_matrix": self.penalty} if expected_lambda else {}
            )
            reference.fit(self.X, self.Y, **reference_kwargs)
            self.assertLess(reference.n_iter_, 2000)
            np.testing.assert_allclose(
                fitted.coef_, reference.coef_, rtol=1e-9, atol=1e-10
            )

            # Check the penalty acts on raw-coordinate coefficients B / scale.
            raw_blocks = [
                fitted.coef_[i * self.k : (i + 1) * self.k] / self.scales[pair]
                for i, pair in enumerate(self.pairs)
            ]
            raw_curvature = sum(np.sum(b * (self.block @ b)) for b in raw_blocks)
            np.testing.assert_allclose(
                np.sum(fitted.coef_ * (self.penalty @ fitted.coef_)),
                raw_curvature,
                rtol=1e-12,
                atol=1e-12,
            )

            out = Path(tmp) / "language" / "sub-01"
            with (out / "r2_scores.pkl").open("rb") as f:
                scores = pickle.load(f)
            with (out / "model.pkl").open("rb") as f:
                saved = pickle.load(f)
            self.assertEqual(scores["params"]["lambda_smooth"], expected_lambda)
            self.assertEqual(saved.lambda_smooth, expected_lambda)
            self.assertEqual(scores["feature_labels"], self.labels)
            self.assertEqual(saved.feature_labels_, self.labels)
            self.assertEqual(scores["condition_scales"], self.scales)
            self.assertEqual(saved.condition_scales_, self.scales)
            self.assertEqual(scores["r2_by_task"], scoring_result[0])
            self.assertEqual(scores["n_frames_by_task"], {"synthetic": 64})
            np.testing.assert_allclose(
                scores["r2_voxel"], reference.score_detailed(self.X, self.Y)["r2_voxel"]
            )
            self.assertIsInstance(saved.hrf_basis_, HRFBasis)
            np.testing.assert_allclose(
                saved.coef_, reference.coef_, rtol=1e-9, atol=1e-10
            )
            np.testing.assert_allclose(writes[out / "vt_maps.nii.gz"], fitted.Vt_)

            delta = np.zeros(16)
            delta[0] = 1
            unit = self.basis.project(delta, tr=2.0)
            for i, (task, condition) in enumerate(self.pairs):
                path = out / "responses" / task / f"{condition}.nii.gz"
                self.assertTrue(path.is_file())
                expected_response = unit @ raw_blocks[i]
                np.testing.assert_allclose(
                    writes[path], expected_response, rtol=1e-6, atol=1e-7
                )
            self.assertEqual(len(writes), 1 + len(self.pairs))

        return reference.coef_

    def test_smoothing_enabled(self):
        smooth = self.run_cli(["--lambda-smooth", "12"], 12.0)
        # Verify the integration is sensitive to actually applying the penalty.
        plain = RowSpaceNuclearNormRegressor(
            lambda_nuclear=0.03, lambda_l2=0.2, max_iter=2000, tol=1e-10
        ).fit(self.X, self.Y)
        self.assertGreater(np.linalg.norm(smooth - plain.coef_), 0.01)

    def test_smoothing_disabled_by_default(self):
        self.run_cli([], 0.0)

    def test_smoothing_disabled_explicitly(self):
        self.run_cli(["--lambda_smooth", "0"], 0.0)


if __name__ == "__main__":
    unittest.main()
