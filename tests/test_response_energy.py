"""Tests for condition-level reconstructed response energy diagnostics."""

from types import SimpleNamespace
from typing import Any, cast
import unittest

import numpy as np

from task_latent.model.regression_diagnostics import response_energy_diagnostics
from task_latent.model.subspace_regression import SubspaceRegressor


class ResponseEnergyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(451)
        self.times = np.array([0.0, 0.1, 0.7, 1.8, 3.0])
        # Strongly correlated columns ensure that dropping off-diagonal Gram
        # terms is detectable. Time spacing is deliberately nonuniform.
        a = rng.normal(size=5)
        self.basis = np.column_stack(
            (a, 0.8 * a + rng.normal(size=5) * 0.2, rng.normal(size=5))
        )
        self.labels = [
            (task, cond, k)
            for task, cond in [("z", "one"), ("a", "one"), ("z", "two")]
            for k in range(3)
        ]
        q = np.linalg.qr(rng.normal(size=(11, 4)))[0]
        x = rng.normal(size=(30, 9))
        y = rng.normal(size=(30, 11))
        # Use the actual model to exercise its raw coefficient representation
        # and its orthogonal spatial decomposition.
        self.model = SubspaceRegressor(q, alpha=0.8).fit(x, y)

    def direct_energy(self, coef, rows, basis=None):
        h = self.basis if basis is None else basis
        response = h @ coef[rows]
        squares = response**2
        return float(
            np.sum((squares[:-1] + squares[1:]) * np.diff(self.times)[:, None] / 2)
        )

    def test_direct_trapezoid_shuffled_labels_and_blocks(self):
        order = np.array([7, 2, 4, 8, 0, 5, 6, 3, 1])
        model = SimpleNamespace(
            coef_in_=self.model.coef_in_[order], coef_out_=self.model.coef_out_[order]
        )
        labels = [self.labels[i] for i in order]
        expected_pairs = [("z", "two"), ("z", "one"), ("a", "one")]
        reference = None
        for size in (1, 4, 11, 100, np.int64(2)):
            with self.subTest(block_size=size):
                result = response_energy_diagnostics(
                    model, labels, self.basis, self.times, block_size=cast(Any, size)
                )
                self.assertEqual(result["conditions"], expected_pairs)
                for i, pair in enumerate(expected_pairs):
                    rows = [labels.index((*pair, k)) for k in range(3)]
                    ein = self.direct_energy(model.coef_in_, rows)
                    eout = self.direct_energy(model.coef_out_, rows)
                    total_direct = self.direct_energy(
                        model.coef_in_ + model.coef_out_, rows
                    )
                    self.assertAlmostEqual(result["in_energy"][i], ein, places=12)
                    self.assertAlmostEqual(result["out_energy"][i], eout, places=12)
                    self.assertAlmostEqual(
                        result["total_energy"][i], total_direct, places=12
                    )
                    self.assertAlmostEqual(
                        result["out_fraction"][i], eout / (ein + eout), places=12
                    )
                self.assertEqual(result["valid_conditions"], 3)
                self.assertTrue(result["valid"].all())
                self.assertAlmostEqual(
                    result["mean_out_fraction"], np.mean(result["out_fraction"])
                )
                self.assertAlmostEqual(
                    result["median_out_fraction"], np.median(result["out_fraction"])
                )
                self.assertAlmostEqual(
                    result["overall_in_energy"], sum(result["in_energy"])
                )
                self.assertAlmostEqual(
                    result["overall_out_energy"], sum(result["out_energy"])
                )
                self.assertAlmostEqual(
                    result["overall_out_fraction"],
                    sum(result["out_energy"]) / sum(result["total_energy"]),
                )
                self.assertEqual((result["time_start"], result["time_end"]), (0.0, 3.0))
                self.assertIn("Trapezoidal", result["integration"])
                if reference is not None:
                    for key in (
                        "in_energy",
                        "out_energy",
                        "total_energy",
                        "out_fraction",
                    ):
                        np.testing.assert_allclose(
                            result[key], reference[key], atol=1e-14
                        )
                reference = result

    def test_change_of_basis_invariance(self):
        # H' = H A and b' = A^-1 b leave the physical HRF unchanged, even for
        # a non-orthogonal, rescaling change of basis.
        transform = np.array([[2.0, 0.4, -0.3], [0.2, 1.5, 0.1], [0.0, 0.3, 0.7]])
        new_in, new_out = self.model.coef_in_.copy(), self.model.coef_out_.copy()
        for start in range(0, len(self.labels), 3):
            rows = slice(start, start + 3)
            new_in[rows] = np.linalg.solve(transform, self.model.coef_in_[rows])
            new_out[rows] = np.linalg.solve(transform, self.model.coef_out_[rows])
        original = response_energy_diagnostics(
            self.model, self.labels, self.basis, self.times
        )
        changed = response_energy_diagnostics(
            SimpleNamespace(coef_in_=new_in, coef_out_=new_out),
            self.labels,
            self.basis @ transform,
            self.times,
        )
        for key in ("in_energy", "out_energy", "total_energy", "out_fraction"):
            np.testing.assert_allclose(
                original[key], changed[key], rtol=1e-12, atol=1e-14
            )

    def test_zero_and_absolute_threshold(self):
        labels = [("t", "zero", 0), ("t", "tiny", 0), ("t", "large", 0)]
        model = SimpleNamespace(
            coef_in_=np.array([[0.0], [1e-9], [2.0]]),
            coef_out_=np.array([[0.0], [0.0], [1.0]]),
        )
        h, t = np.ones((2, 1)), np.array([0.0, 1.0])
        default = response_energy_diagnostics(model, labels, h, t)
        np.testing.assert_array_equal(default["valid"], [False, True, True])
        self.assertTrue(np.isnan(default["out_fraction"][0]))
        self.assertEqual(default["out_fraction"][1], 0)
        self.assertEqual(default["valid_conditions"], 2)
        # Equal to the threshold is invalid, and all conditions still
        # contribute to the weighted aggregate regardless of validity.
        threshold = default["total_energy"][1]
        result = response_energy_diagnostics(
            model, labels, h, t, min_total_energy=cast(Any, threshold)
        )
        np.testing.assert_array_equal(result["valid"], [False, False, True])
        self.assertEqual(result["min_total_energy"], threshold)
        self.assertEqual(
            result["overall_out_fraction"], default["overall_out_fraction"]
        )
        no_valid = response_energy_diagnostics(
            model, labels, h, t, min_total_energy=5.0
        )
        self.assertEqual(no_valid["valid_conditions"], 0)
        self.assertTrue(np.isnan(no_valid["mean_out_fraction"]))
        self.assertTrue(np.isnan(no_valid["median_out_fraction"]))
        self.assertAlmostEqual(no_valid["overall_out_fraction"], 0.2)
        zeros = SimpleNamespace(coef_in_=np.zeros((3, 1)), coef_out_=np.zeros((3, 1)))
        zero = response_energy_diagnostics(zeros, labels, h, t)
        self.assertTrue(np.isnan(zero["overall_out_fraction"]))
        self.assertEqual(zero["overall_in_energy"], 0)
        self.assertEqual(zero["overall_out_energy"], 0)
        self.assertTrue(np.isnan(zero["out_fraction"]).all())

    def test_aggregate_includes_excluded_nonzero_condition(self):
        labels = [("t", "small", 0), ("t", "large", 0)]
        model = SimpleNamespace(
            coef_in_=np.array([[0.0], [3.0]]),
            coef_out_=np.array([[1.0], [0.0]]),
        )
        result = response_energy_diagnostics(
            model, labels, np.ones((2, 1)), [0.0, 1.0], min_total_energy=1.0
        )
        np.testing.assert_array_equal(result["valid"], [False, True])
        self.assertEqual(result["mean_out_fraction"], 0.0)
        self.assertAlmostEqual(result["overall_out_fraction"], 0.1)

    def test_nearly_singular_basis_roundoff(self):
        rng = np.random.default_rng(515)
        rng.normal(size=7)
        a = rng.normal(size=7)
        basis = np.column_stack((a, a * (1 + 1e-8)))
        coef = np.array([[1 + 1e-8], [-1.0]])
        model = SimpleNamespace(coef_in_=coef, coef_out_=np.zeros_like(coef))
        result = response_energy_diagnostics(
            model,
            [("task", "condition", 0), ("task", "condition", 1)],
            basis,
            np.arange(7, dtype=float),
            block_size=1,
        )
        self.assertGreaterEqual(result["in_energy"][0], 0.0)
        self.assertLess(result["in_energy"][0], 1e-12)
        self.assertTrue(np.isfinite(result["total_energy"]).all())

    def test_bad_labels(self):
        bad_labels = [
            self.labels[:-1],
            self.labels + [("t", "c", 0)],
            [("x", "y", 0)] * len(self.labels),
            [("z", "one", 3)] + self.labels[1:],
            [("z", "one", -1)] + self.labels[1:],
            [("z", "one", 0.0)] + self.labels[1:],
            [("z", "one", True)] + self.labels[1:],
            [("", "one", 0)] + self.labels[1:],
            [("z", None, 0)] + self.labels[1:],
            [("z", "one")] + self.labels[1:],
            [("new", "condition", 0)] + self.labels[1:],
        ]
        for labels in bad_labels:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                response_energy_diagnostics(self.model, labels, self.basis, self.times)

    def test_bad_inputs_and_overflow(self):
        good_in, good_out = self.model.coef_in_, self.model.coef_out_
        bad_models = [
            SimpleNamespace(),
            SimpleNamespace(coef_in_=good_in[:-1], coef_out_=good_out),
            SimpleNamespace(coef_in_=good_in[:, :0], coef_out_=good_out[:, :0]),
            SimpleNamespace(coef_in_=good_in.astype(complex), coef_out_=good_out),
            SimpleNamespace(coef_in_=np.full_like(good_in, np.nan), coef_out_=good_out),
            SimpleNamespace(coef_in_=good_in, coef_out_=np.full_like(good_out, np.inf)),
            SimpleNamespace(coef_in_=np.full_like(good_in, 1e308), coef_out_=good_out),
        ]
        for model in bad_models:
            with self.subTest(model=model), self.assertRaises(ValueError):
                response_energy_diagnostics(
                    model, self.labels, self.basis, self.times, block_size=2
                )
        for basis, times in [
            (self.basis[:-1], self.times),
            (self.basis[:, :0], self.times),
            (self.basis, [0]),
            (self.basis, [0, 0, 1, 2, 3]),
            (self.basis, [0, 2, 1, 3, 4]),
            (self.basis, [0, 1, 2, 3, np.nan]),
            (self.basis.astype(complex), self.times),
            (np.full_like(self.basis, np.inf), self.times),
            (np.full_like(self.basis, 1e308), self.times),
            (self.basis, np.array([-1e308, 1e308, 1.1e308, 1.2e308, 1.3e308])),
        ]:
            with self.subTest(basis=basis, times=times), self.assertRaises(ValueError):
                response_energy_diagnostics(self.model, self.labels, basis, times)
        for size in (0, -1, True, 1.5, "2"):
            with self.subTest(size=size), self.assertRaises(ValueError):
                response_energy_diagnostics(
                    self.model,
                    self.labels,
                    self.basis,
                    self.times,
                    block_size=cast(Any, size),
                )
        for threshold in (-1, np.nan, np.inf, True, 1j, [0]):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                response_energy_diagnostics(
                    self.model,
                    self.labels,
                    self.basis,
                    self.times,
                    min_total_energy=cast(Any, threshold),
                )


if __name__ == "__main__":
    unittest.main()
