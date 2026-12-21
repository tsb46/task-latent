"""Tests for sparse inverse-Laplacian principal angles and vectors."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components

from task_latent.model.subspace import compare_subspaces, graph_laplacian


class GraphLaplacianTests(unittest.TestCase):
    def test_graph_is_sparse_symmetric_and_unnormalized(self):
        coords = np.array([[0.0], [1.0], [3.0], [10.0]])
        laplacian = graph_laplacian(coords, 1)
        self.assertTrue(sparse.isspmatrix_csr(laplacian))
        np.testing.assert_array_equal(
            laplacian.toarray(),
            [[1, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 1]],
        )
        dense = laplacian.toarray()
        np.testing.assert_allclose(dense, dense.T)
        np.testing.assert_allclose(dense.sum(axis=1), 0)
        self.assertGreaterEqual(np.linalg.eigvalsh(dense).min(), -1e-12)
        self.assertEqual(dense[2, 3], -1)
        self.assertEqual(dense[1, 2], -1)

    def test_duplicate_coordinates_exclude_self(self):
        laplacian = graph_laplacian(np.zeros((8, 2)), 2)
        self.assertTrue(np.all(laplacian.diagonal() >= 2))
        np.testing.assert_allclose(np.asarray(laplacian.sum(axis=1)), 0)

    def test_graph_validation(self):
        coords = np.arange(6.0).reshape(3, 2)
        for invalid in (0, 3, 1.5, True):
            with self.subTest(n_neighbors=invalid), self.assertRaises(ValueError):
                graph_laplacian(coords, invalid)  # type: ignore[arg-type]
        for invalid in (np.ones(3), np.ones((1, 2)), [[0], [np.nan]], [[0j], [1j]]):
            with self.subTest(coordinates=invalid), self.assertRaises(ValueError):
                graph_laplacian(invalid, 1)


class SubspaceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.coords = self.rng.normal(size=(24, 3))
        self.a = self.rng.normal(size=(24, 3))
        self.b = self.rng.normal(size=(24, 5))

    def test_unweighted_agrees_with_scipy_for_different_dimensions(self):
        result = compare_subspaces(self.a, self.b, self.coords, n_neighbors=3)
        expected = np.sort(linalg.subspace_angles(self.a, self.b))
        np.testing.assert_allclose(result.angles, expected, atol=1e-12)
        np.testing.assert_allclose(
            result.vectors_a.T @ result.vectors_a, np.eye(3), atol=1e-12
        )
        np.testing.assert_allclose(
            result.vectors_b.T @ result.vectors_b, np.eye(3), atol=1e-12
        )
        np.testing.assert_allclose(
            result.vectors_a.T @ result.vectors_b, np.diag(result.cosines), atol=1e-12
        )
        self.assertEqual((result.rank_a, result.rank_b), (3, 5))

    def test_dimension_cosines_are_tucker_coefficients(self):
        result = compare_subspaces(self.a, self.b, self.coords, n_neighbors=3)
        expected = self.a.T @ self.b
        expected /= np.linalg.norm(self.a, axis=0)[:, None]
        expected /= np.linalg.norm(self.b, axis=0)[None, :]
        np.testing.assert_allclose(result.dimension_cosines, expected, atol=1e-12)

    def test_verbose_prints_summary_without_changing_result(self):
        output = StringIO()
        with redirect_stdout(output):
            result = compare_subspaces(
                self.a, self.b, self.coords, n_neighbors=3, verbose=True
            )
        self.assertIn("subspace comparison:", output.getvalue())
        self.assertIn(f"rank_a={result.rank_a}", output.getvalue())

    def test_varimax_rotates_residual_basis_without_changing_subspace(self):
        unrotated = compare_subspaces(self.a, self.b, self.coords, n_neighbors=3)
        rotated = compare_subspaces(
            self.a, self.b, self.coords, n_neighbors=3, varimax=True
        )
        self.assertEqual(rotated.task_residual_rank, unrotated.task_residual_rank)
        np.testing.assert_allclose(
            rotated.task_residual_basis.T @ rotated.task_residual_basis,
            np.eye(rotated.task_residual_rank),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rotated.task_residual_basis.T
            @ unrotated.task_residual_basis
            @ unrotated.task_residual_basis.T,
            rotated.task_residual_basis.T,
            atol=1e-10,
        )

        def objective(values):
            squared = values**2
            return np.sum(values**4) - np.sum(np.sum(squared, axis=0) ** 2) / len(
                values
            )

        self.assertGreaterEqual(
            objective(rotated.task_residual_basis),
            objective(unrotated.task_residual_basis) - 1e-10,
        )

    def test_weighted_matches_dense_reference_and_original_vectors(self):
        weight = 7.5
        result = compare_subspaces(
            self.a,
            self.b,
            self.coords,
            n_neighbors=3,
            laplacian_weight=weight,
            rtol=1e-12,
        )
        laplacian = graph_laplacian(self.coords, 3).toarray()
        metric = np.linalg.inv(np.eye(len(self.coords)) + weight * laplacian)
        root = linalg.sqrtm(metric)
        expected = np.sort(linalg.subspace_angles(root @ self.a, root @ self.b))
        np.testing.assert_allclose(result.angles, expected, atol=1e-10)
        np.testing.assert_allclose(
            result.vectors_a.T @ metric @ result.vectors_a, np.eye(3), atol=1e-10
        )
        np.testing.assert_allclose(
            result.vectors_b.T @ metric @ result.vectors_b, np.eye(3), atol=1e-10
        )
        np.testing.assert_allclose(
            result.vectors_a.T @ metric @ result.vectors_b,
            np.diag(result.cosines),
            atol=1e-10,
        )
        for vectors, subspace in (
            (result.vectors_a, self.a),
            (result.vectors_b, self.b),
        ):
            residual = (
                vectors - subspace @ np.linalg.lstsq(subspace, vectors, rcond=None)[0]
            )
            np.testing.assert_allclose(residual, 0, atol=1e-10)
        unweighted = compare_subspaces(self.a, self.b, self.coords, n_neighbors=3)
        self.assertGreater(np.max(np.abs(unweighted.angles - result.angles)), 0.01)

    def test_scaling_redundancy_and_reversal(self):
        original = compare_subspaces(
            self.a, self.b, self.coords, n_neighbors=3, laplacian_weight=4
        )
        a = np.column_stack((self.a * [1e-100, -1e100, 4], self.a[:, 0], np.zeros(24)))
        b = self.b * [2, -3, 4, 5, 6]
        changed = compare_subspaces(
            b, a, self.coords, n_neighbors=3, laplacian_weight=4
        )
        self.assertEqual((changed.rank_a, changed.rank_b), (5, 3))
        np.testing.assert_allclose(changed.cosines, original.cosines, atol=1e-10)

    def test_remove_constant_per_connected_component(self):
        coords = np.array([[0.0], [1.0], [2.0], [100.0], [101.0], [102.0]])
        a = np.column_stack(([1, 1, 1, 0, 0, 0], [1, -1, 0, 1, -1, 0]))
        b = np.column_stack(([0, 0, 0, 1, 1, 1], [1, 0, -1, 0, 1, -1]))
        result = compare_subspaces(
            a, b, coords, n_neighbors=1, laplacian_weight=3, remove_constant=True
        )
        self.assertEqual(result.n_graph_components, 2)
        self.assertEqual((result.rank_a, result.rank_b), (1, 1))
        laplacian = graph_laplacian(coords, 1)
        _, labels = connected_components(laplacian, directed=False)
        metric = np.linalg.inv(np.eye(6) + 3 * laplacian.toarray())
        projected_a, projected_b = a.astype(float), b.astype(float)
        for component in range(2):
            mask = labels == component
            projected_a[mask] -= projected_a[mask].mean(axis=0)
            projected_b[mask] -= projected_b[mask].mean(axis=0)
        expected = linalg.subspace_angles(
            linalg.sqrtm(metric) @ projected_a, linalg.sqrtm(metric) @ projected_b
        )
        np.testing.assert_allclose(result.angles, np.sort(expected), atol=1e-10)
        for vectors in (result.vectors_a, result.vectors_b):
            for component in range(2):
                np.testing.assert_allclose(
                    vectors[labels == component].sum(axis=0), 0, atol=1e-12
                )
        np.testing.assert_allclose(
            result.vectors_a.T @ metric @ result.vectors_b,
            np.diag(result.cosines),
            atol=1e-11,
        )
        with self.assertRaisesRegex(ValueError, "zero numerical rank"):
            compare_subspaces(
                np.ones((6, 1)), b, coords, n_neighbors=1, remove_constant=True
            )

    def test_increasing_weight_emphasizes_shared_smooth_mode(self):
        coords = np.arange(8.0)[:, None]
        eigenvalues, modes = np.linalg.eigh(graph_laplacian(coords, 1).toarray())
        low, high = modes[:, 1], modes[:, -1]
        a = (low + high)[:, None]
        b = (low - high)[:, None]
        weight = 10.0
        result = compare_subspaces(a, b, coords, n_neighbors=1, laplacian_weight=weight)
        low_weight = 1 / (1 + weight * eigenvalues[1])
        high_weight = 1 / (1 + weight * eigenvalues[-1])
        expected = (low_weight - high_weight) / (low_weight + high_weight)
        np.testing.assert_allclose(result.cosines, [expected], atol=1e-10)
        self.assertGreater(result.cosines[0], 0.5)

    def test_equal_and_orthogonal_subspaces(self):
        a = np.eye(24)[:, :2]
        same = compare_subspaces(a, a, self.coords, n_neighbors=3, laplacian_weight=2)
        np.testing.assert_allclose(same.cosines, 1, atol=1e-10)
        orthogonal = compare_subspaces(
            a, np.eye(24)[:, 2:5], self.coords, n_neighbors=3
        )
        np.testing.assert_allclose(orthogonal.angles, np.pi / 2, atol=1e-12)

    def test_invalid_inputs_and_solver_failure(self):
        for kwargs in (
            {"laplacian_weight": -1},
            {"laplacian_weight": np.nan},
            {"laplacian_weight": True},
            {"rtol": 0},
            {"rtol": 1},
            {"maxiter": 0},
            {"maxiter": 1.5},
            {"remove_constant": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compare_subspaces(self.a, self.b, self.coords, n_neighbors=3, **kwargs)  # type: ignore[arg-type]
        for bad in (np.zeros((24, 1)), np.ones((23, 1)), np.array([[np.nan]] * 24)):
            with self.subTest(bad=bad.shape), self.assertRaises(ValueError):
                compare_subspaces(bad, self.b, self.coords, n_neighbors=3)
        with patch("task_latent.model.subspace.cg", return_value=(np.zeros(24), 1)):
            with self.assertRaisesRegex(RuntimeError, "did not converge"):
                compare_subspaces(
                    self.a, self.b, self.coords, n_neighbors=3, laplacian_weight=1
                )

    def test_60000_locations_use_sparse_graph(self):
        n = 60_000
        coords = np.arange(n, dtype=float)[:, None]
        graph = graph_laplacian(coords, 2)
        self.assertTrue(sparse.issparse(graph))
        self.assertLess(graph.nnz, 6 * n)
        x = np.linspace(0, 10, n)
        a = np.column_stack((np.sin(x), np.cos(x)))
        b = np.column_stack((np.sin(x + 0.3), np.sin(2 * x)))
        result = compare_subspaces(a, b, coords, n_neighbors=2, laplacian_weight=1)
        self.assertEqual(result.angles.shape, (2,))
        self.assertTrue(np.isfinite(result.angles).all())


if __name__ == "__main__":
    unittest.main()
