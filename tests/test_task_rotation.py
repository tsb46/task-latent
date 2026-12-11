"""Numerical coverage for the task-aligned rest-subspace rotation."""

import unittest
from types import SimpleNamespace

import numpy as np

from task_latent.model.rotation import task_aligned_rotation


class TaskRotationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.q = np.linalg.qr(rng.normal(size=(8, 3)))[0]
        self.times = np.array([0.0, 0.3, 1.4, 2.0])
        self.h = np.array([[0, 1], [1, 0.8], [0.4, 0.2], [0.1, 0]])
        self.labels = [(task, condition, k) for task, condition in
                       [("a", "one"), ("b", "one"), ("b", "two")]
                       for k in range(2)]
        self.coords = rng.normal(size=(6, 3))
        self.model = SimpleNamespace(Q=self.q, coef_in_=self.coords @ self.q.T)

    def rotate(self, model=None, labels=None, basis=None, block_size=2):
        return task_aligned_rotation(
            self.model if model is None else model,
            self.labels if labels is None else labels,
            self.h if basis is None else basis,
            self.times, block_size=block_size,
        )

    def test_direct_curves_energy_and_task_weighting(self):
        result = self.rotate()
        np.testing.assert_allclose(result["weights"], [0.5, 0.25, 0.25])
        r = result["rotation"]
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(result["spatial_maps"], self.q @ r)
        curves = np.stack([self.h @ self.coords[i:i + 2] @ r for i in (0, 2, 4)])
        np.testing.assert_allclose(result["condition_curves"], curves, atol=1e-14)
        squares = curves**2
        energies = np.sum((squares[:, :-1] + squares[:, 1:]) *
                          np.diff(self.times)[None, :, None] / 2, axis=1)
        np.testing.assert_allclose(result["condition_energy"], energies)
        np.testing.assert_allclose(result["eigenvalues"], result["weights"] @ energies)
        np.testing.assert_allclose(result["energy_fractions"].sum(), 1)
        self.assertTrue(np.all(np.diff(result["eigenvalues"]) <= 0))
        for i in range(3):
            map_ = result["spatial_maps"][:, i]
            self.assertGreaterEqual(map_[np.argmax(abs(map_))], 0)
        np.testing.assert_allclose(result["spatial_maps"] @ result["spatial_maps"].T,
                                   self.q @ self.q.T, atol=1e-14)

    def test_rest_basis_and_hrf_reparameterization_invariance(self):
        original = self.rotate()
        transform = np.linalg.qr(np.random.default_rng(91).normal(size=(3, 3)))[0]
        changed = self.rotate(SimpleNamespace(Q=self.q @ transform,
                                              coef_in_=self.model.coef_in_))
        np.testing.assert_allclose(original["eigenvalues"], changed["eigenvalues"], atol=1e-13)
        np.testing.assert_allclose(original["spatial_maps"], changed["spatial_maps"], atol=1e-13)
        np.testing.assert_allclose(original["condition_curves"], changed["condition_curves"], atol=1e-13)
        change = np.array([[2.0, 0.3], [0.4, 1.0]])
        coefficients = self.model.coef_in_.copy()
        for i in (0, 2, 4):
            coefficients[i:i + 2] = np.linalg.solve(change, coefficients[i:i + 2])
        changed = self.rotate(SimpleNamespace(Q=self.q, coef_in_=coefficients), basis=self.h @ change)
        np.testing.assert_allclose(original["eigenvalues"], changed["eigenvalues"], atol=1e-13)
        np.testing.assert_allclose(original["condition_curves"], changed["condition_curves"], atol=1e-13)

    def test_shuffle_blocks_zero_and_empty_subspace(self):
        original = self.rotate()
        order = [4, 0, 3, 2, 1, 5]
        shuffled = self.rotate(SimpleNamespace(Q=self.q, coef_in_=self.model.coef_in_[order]),
                               labels=[self.labels[i] for i in order], block_size=1)
        np.testing.assert_allclose(original["eigenvalues"], shuffled["eigenvalues"])
        np.testing.assert_allclose(original["spatial_maps"], shuffled["spatial_maps"])
        zero = self.rotate(SimpleNamespace(Q=self.q, coef_in_=np.zeros((6, 8))))
        np.testing.assert_equal(zero["eigenvalues"], 0)
        self.assertTrue(np.isnan(zero["energy_fractions"]).all())
        empty = self.rotate(SimpleNamespace(Q=np.empty((8, 0)), coef_in_=np.zeros((6, 8))))
        self.assertEqual(empty["rotation"].shape, (0, 0))
        self.assertEqual(empty["spatial_maps"].shape, (8, 0))
        self.assertEqual(empty["condition_curves"].shape, (3, 4, 0))
        self.assertEqual(empty["condition_energy"].shape, (3, 0))

    def test_shared_response_is_not_centered(self):
        model = SimpleNamespace(Q=np.eye(2), coef_in_=np.array([[10., 2.], [10., -2.]]))
        result = task_aligned_rotation(model, [("t", "a", 0), ("t", "b", 0)],
                                       np.ones((2, 1)), [0., 1.])
        np.testing.assert_allclose(result["eigenvalues"], [100., 4.])
        np.testing.assert_allclose(result["spatial_maps"], np.eye(2))

    def test_invalid_inputs(self):
        for model in (SimpleNamespace(Q=self.q * 2, coef_in_=self.model.coef_in_),
                      SimpleNamespace(Q=self.q, coef_in_=np.full((6, 8), np.nan))):
            with self.assertRaises(ValueError):
                self.rotate(model)
        with self.assertRaises(ValueError):
            self.rotate(labels=self.labels[:-1] + [self.labels[0]])
        with self.assertRaises(ValueError):
            self.rotate(block_size=0)
        with self.assertRaises(ValueError):
            task_aligned_rotation(self.model, self.labels, self.h, [0, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()