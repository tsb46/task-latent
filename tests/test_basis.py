"""Tests for the HRF spline basis, lag matrices and event convolution."""

import unittest

import numpy as np
import pandas as pd

from task_latent.model.basis import HRFBasis, convolve_event_with_basis, lag_mat


def events(onsets, durations, trial_type="a"):
    return pd.DataFrame(
        {"onset": onsets, "duration": durations, "trial_type": trial_type}
    )


class HRFBasisTests(unittest.TestCase):
    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            HRFBasis(10.0, basis_type="poly")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HRFBasis(10.0, knot_spacing="random")  # type: ignore[arg-type]
        for duration, dt in ((0, 0.1), (-1, 0.1), (10, 0), (np.inf, 0.1)):
            with self.subTest(duration=duration, dt=dt), self.assertRaises(ValueError):
                HRFBasis(duration).create(dt=dt)

    def test_create_grid_and_shapes(self):
        for basis_type in ("cr", "bs"):
            for spacing in ("uniform", "geometric"):
                with self.subTest(basis_type=basis_type, spacing=spacing):
                    hrf = HRFBasis(
                        10.0, basis_type=basis_type, knot_spacing=spacing
                    ).create(dt=0.1)
                    self.assertEqual(hrf.times[0], 0)
                    self.assertAlmostEqual(hrf.times[-1], 10.0)
                    self.assertEqual(hrf.basis.shape[0], len(hrf.times))
                    self.assertTrue(np.isfinite(hrf.basis).all())

    def test_zero_at_onset_constraint(self):
        free = HRFBasis(10.0, zero_at_onset=False).create()
        constrained = HRFBasis(10.0, zero_at_onset=True).create()
        self.assertEqual(constrained.basis.shape[1], free.basis.shape[1] - 1)
        np.testing.assert_allclose(constrained.basis[0], 0, atol=1e-10)
        self.assertGreater(np.abs(free.basis[0]).max(), 1e-3)

    def test_project_requires_create(self):
        with self.assertRaises(RuntimeError):
            HRFBasis(10.0).project(np.zeros(5), tr=1.0)

    def test_project_impulse_returns_basis_on_tr_grid(self):
        hrf = HRFBasis(10.0).create(dt=0.1)
        delta = np.zeros(11)
        delta[0] = 1
        np.testing.assert_allclose(
            hrf.project(delta, tr=1.0), hrf.basis[::10], atol=1e-10
        )

    def test_project_is_linear_and_shift_equivariant(self):
        hrf = HRFBasis(10.0).create()
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=30), rng.normal(size=30)
        np.testing.assert_allclose(
            hrf.project(2 * a + b, tr=2.0),
            2 * hrf.project(a, tr=2.0) + hrf.project(b, tr=2.0),
            atol=1e-10,
        )
        shifted = np.roll(a, 3)
        shifted[:3] = 0
        np.testing.assert_allclose(
            hrf.project(shifted, tr=2.0)[3:], hrf.project(a, tr=2.0)[:-3], atol=1e-10
        )


class LagMatTests(unittest.TestCase):
    def test_values_and_fill(self):
        X = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(
            lag_mat(X, np.array([0, 1, 2])), [[1, 0, 0], [2, 1, 0], [3, 2, 1]]
        )
        self.assertEqual(lag_mat(X, np.array([1]), fill_val=-1)[0, 0], -1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            lag_mat(np.ones((2, 2)), np.array([0]))
        with self.assertRaises(ValueError):
            lag_mat(np.ones(3), np.array([-1]))
        with self.assertRaises(ValueError):
            lag_mat(np.ones(3), np.array([0.5]))


class ConvolveEventTests(unittest.TestCase):
    def setUp(self):
        self.hrf = HRFBasis(10.0).create(dt=0.1)

    def test_onset_regressor_equals_shifted_basis(self):
        tr, n_frames = 2.0, 20
        design, labels = convolve_event_with_basis(
            events([10.0], [0.0]),
            tr=tr,
            n_frames=n_frames,
            basis=self.hrf,
            slicetime_ref=0.0,
            regressor_type="onset",
        )
        self.assertEqual(design.shape, (n_frames, self.hrf.basis.shape[1]))
        self.assertEqual(labels, [f"a_knot_{k}" for k in range(design.shape[1])])
        for frame in range(n_frames):
            lag = int(round((frame * tr - 10.0) / 0.1))
            expected = self.hrf.basis[lag] if 0 <= lag < len(self.hrf.times) else 0
            np.testing.assert_allclose(design[frame], expected, atol=1e-9)

    def test_boxcar_is_dt_times_sum_of_impulses(self):
        kwargs = dict(tr=1.0, n_frames=30, basis=self.hrf, slicetime_ref=0.0)
        boxcar, _ = convolve_event_with_basis(events([4.0], [1.0]), **kwargs)
        impulses = sum(
            convolve_event_with_basis(
                events([4.0 + 0.1 * j], [0.0]), regressor_type="onset", **kwargs
            )[0]
            for j in range(10)
        )
        np.testing.assert_allclose(boxcar, 0.1 * impulses, atol=1e-9)

    def test_zero_before_onset_and_zero_duration_not_lost(self):
        design, _ = convolve_event_with_basis(
            events([10.0], [0.0]),
            tr=1.0,
            n_frames=30,
            basis=self.hrf,
            slicetime_ref=0.0,
        )
        np.testing.assert_allclose(design[:10], 0, atol=1e-12)
        self.assertGreater(np.abs(design[10:]).max(), 0)

    def test_multiple_conditions_columns_and_selection(self):
        ev = pd.concat([events([2.0], [1.0], "b"), events([8.0], [1.0], "a")])
        design, labels = convolve_event_with_basis(
            ev, tr=1.0, n_frames=25, basis=self.hrf
        )
        k = self.hrf.basis.shape[1]
        self.assertEqual(labels[0], "a_knot_0")
        self.assertEqual(labels[k], "b_knot_0")
        only_b, _ = convolve_event_with_basis(
            ev, tr=1.0, n_frames=25, basis=self.hrf, cols_to_keep=["b"]
        )
        np.testing.assert_allclose(only_b, design[:, k:])

    def test_validation_errors(self):
        ev = events([1.0], [1.0])
        with self.assertRaises(RuntimeError):
            convolve_event_with_basis(ev, tr=1.0, n_frames=5, basis=HRFBasis(10.0))
        with self.assertRaises(ValueError):
            convolve_event_with_basis(
                ev,
                tr=1.0,
                n_frames=5,
                basis=self.hrf,
                regressor_type="bad",  # type: ignore[arg-type]
            )
        with self.assertRaises(KeyError):
            convolve_event_with_basis(
                ev, tr=1.0, n_frames=5, basis=self.hrf, cols_to_keep=["missing"]
            )


if __name__ == "__main__":
    unittest.main()
