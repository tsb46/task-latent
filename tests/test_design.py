"""Tests for design-matrix construction, scoring windows and response curves."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from task_latent.constants import SLICE_TIMING_REF
from task_latent.model.basis import HRFBasis, convolve_event_with_basis
from task_latent.model.design import (
    build_run_designs,
    condition_responses,
    default_hrf,
    window_masks,
)

N_FRAMES, TR = 40, 2.0


def run_events(rows):
    return pd.DataFrame(
        rows, columns=["task", "trial_type", "onset", "duration"]
    ).astype({"onset": float, "duration": float})


def dataset(event_tables):
    return SimpleNamespace(
        events=event_tables,
        scan_metadata=[SimpleNamespace(n_frames=N_FRAMES, tr=TR) for _ in event_tables],
    )


class BuildRunDesignsTests(unittest.TestCase):
    def setUp(self):
        self.hrf = HRFBasis(10.0).create()
        self.k = self.hrf.basis.shape[1]
        self.data = dataset(
            [
                run_events(
                    [("t1", "b", 10, 4), ("t1", "a", 30, 4), ("t2", "x", 20, 2)]
                ),
                run_events([("t1", "a", 12, 4), ("t2", "x", 40, 2)]),
            ]
        )

    def raw(self, events):
        block, _ = convolve_event_with_basis(
            events,
            tr=TR,
            n_frames=N_FRAMES,
            basis=self.hrf,
            slicetime_ref=SLICE_TIMING_REF,
        )
        return block

    def test_labels_are_sorted_with_basis_index(self):
        _, labels, scales = build_run_designs(self.data, self.hrf)
        pairs = [("t1", "a"), ("t1", "b"), ("t2", "x")]
        self.assertEqual(labels, [(*p, k) for p in pairs for k in range(self.k)])
        self.assertEqual(list(scales), pairs)

    def test_blocks_normalized_by_pooled_norm(self):
        X_runs, _, scales = build_run_designs(self.data, self.hrf)
        self.assertEqual([x.shape for x in X_runs], [(N_FRAMES, 3 * self.k)] * 2)
        for i, pair in enumerate(scales):
            sl = slice(i * self.k, (i + 1) * self.k)
            self.assertAlmostEqual(sum(np.sum(x[:, sl] ** 2) for x in X_runs), 1.0)
        # Condition "a" occurs in both runs; its scale pools both raw blocks.
        a_runs = [self.raw(g[g.trial_type == "a"]) for g in self.data.events]
        expected = np.sqrt(sum(np.sum(b**2) for b in a_runs))
        self.assertAlmostEqual(scales[("t1", "a")], expected)
        np.testing.assert_allclose(
            X_runs[0][:, : self.k] * scales[("t1", "a")], a_runs[0], atol=1e-10
        )

    def test_absent_condition_and_empty_run_are_zero(self):
        data = dataset([self.data.events[0], run_events([])])
        X_runs, _, _ = build_run_designs(data, self.hrf)
        np.testing.assert_array_equal(X_runs[1], 0)
        self.assertGreater(np.abs(X_runs[0]).max(), 0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            build_run_designs(dataset([run_events([])]), self.hrf)
        # An event after the scan produces no design signal.
        late = dataset([run_events([("t", "c", 10_000, 2)])])
        with self.assertRaises(ValueError):
            build_run_designs(late, self.hrf)

    def test_onset_regressor_type_changes_design(self):
        duration, _, _ = build_run_designs(self.data, self.hrf, "duration")
        onset, _, _ = build_run_designs(self.data, self.hrf, "onset")
        self.assertEqual(duration[0].shape, onset[0].shape)
        self.assertFalse(np.allclose(duration[0], onset[0]))


class WindowMaskTests(unittest.TestCase):
    def setUp(self):
        self.labels = [("t", "a", 0), ("t", "a", 1), ("t", "b", 0), ("u", "c", 0)]
        X0 = np.zeros((6, 4))
        X0[1:3, :2] = 1.0  # condition a
        X0[2:4, 2] = 1.0  # condition b
        X0[0, 0] = 1e-12  # below the relative threshold
        X1 = np.zeros((6, 4))
        X1[4, 3] = 2.0  # condition c only
        self.windows = window_masks([X0, X1], self.labels)

    def test_keys_and_absent_runs(self):
        self.assertEqual(
            set(self.windows), {("t", "a"), ("t", "b"), ("u", "c"), ("t",), ("u",)}
        )
        self.assertIsNone(self.windows[("t", "a")][1])
        self.assertIsNone(self.windows[("u", "c")][0])

    def test_condition_and_task_windows(self):
        np.testing.assert_array_equal(
            self.windows[("t", "a")][0], [False, True, True, False, False, False]
        )
        np.testing.assert_array_equal(
            self.windows[("t", "b")][0], [False, False, True, True, False, False]
        )
        np.testing.assert_array_equal(
            self.windows[("t",)][0], [False, True, True, True, False, False]
        )
        np.testing.assert_array_equal(
            self.windows[("u",)][1], [False, False, False, False, True, False]
        )


class ConditionResponseTests(unittest.TestCase):
    def test_response_matches_scaled_basis_times_coefficients(self):
        hrf = HRFBasis(10.0).create(dt=0.1)
        k = hrf.basis.shape[1]
        labels = [("t", "a", i) for i in range(k)] + [("t", "b", i) for i in range(k)]
        scales = {("t", "a"): 2.0, ("t", "b"): 4.0}
        W = np.random.default_rng(0).normal(size=(2 * k, 3))
        model = SimpleNamespace(predict=lambda X: X @ W)

        responses = condition_responses(model, hrf, labels, scales, dt=1.0)

        self.assertEqual(responses[("t", "a")].shape, (11, 3))
        np.testing.assert_allclose(
            responses[("t", "a")], hrf.basis[::10] @ W[:k] / 2.0, atol=1e-10
        )
        np.testing.assert_allclose(
            responses[("t", "b")], hrf.basis[::10] @ W[k:] / 4.0, atol=1e-10
        )

    def test_invalid_dt(self):
        hrf = HRFBasis(10.0).create()
        for dt in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                condition_responses(SimpleNamespace(), hrf, [], {}, dt)


class DefaultHRFTests(unittest.TestCase):
    def test_default_hrf_is_created_and_zero_at_onset(self):
        hrf = default_hrf()
        self.assertEqual(hrf.duration_sec, 30.0)
        np.testing.assert_allclose(hrf.basis[0], 0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
