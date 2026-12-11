"""Numerical tests for rest PCA and spatial subspace regression."""

from dataclasses import replace
import pickle
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import sklearn
from sklearn.decomposition import PCA

from task_latent.model.rest_pca import RestPCA
from task_latent.model.subspace_regression import DesignSVD, SubspaceRegressor


class SubspaceRegressionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(24, 5))
        self.y = rng.normal(size=(24, 9))
        self.qfull = np.linalg.qr(rng.normal(size=(9, 9)))[0]
        self.q = self.qfull[:, :3]
        self.scales = np.array([0.3, 0.8, 2.0, 3.1, 5.0])

    def test_explicit_complement_reference(self):
        z = self.x / self.scales
        qperp = self.qfull[:, 3:]
        for alpha in (0.0, 0.7, 100.0):
            for kind in ("regularized", "restricted", "ols"):
                with self.subTest(alpha=alpha, kind=kind):
                    model = SubspaceRegressor(self.q, alpha, kind, block_size=2).fit(
                        [self.x[:9], self.x[9:]], [self.y[:9], self.y[9:]], self.scales
                    )
                    ref_in = (
                        np.linalg.lstsq(z, self.y @ self.q, rcond=None)[0] @ self.q.T
                    )
                    if kind == "restricted":
                        ref_out = np.zeros_like(ref_in)
                    elif kind == "ols" or alpha == 0:
                        ref_out = (
                            np.linalg.lstsq(z, self.y @ qperp, rcond=None)[0] @ qperp.T
                        )
                    else:
                        ref_out = (
                            np.linalg.solve(
                                z.T @ z + alpha * np.eye(z.shape[1]),
                                z.T @ self.y @ qperp,
                            )
                            @ qperp.T
                        )
                    ref_in /= self.scales[:, None]
                    ref_out /= self.scales[:, None]
                    np.testing.assert_allclose(model.coef_in_, ref_in, atol=1e-12)
                    np.testing.assert_allclose(model.coef_out_, ref_out, atol=1e-12)
                    np.testing.assert_allclose(
                        model.coef_, ref_in + ref_out, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        model.predict(self.x), self.x @ model.coef_, atol=1e-12
                    )
                    np.testing.assert_allclose(model.coef_out_ @ self.q, 0, atol=1e-12)
                    np.testing.assert_allclose(model.coef_in_ @ qperp, 0, atol=1e-12)

    def test_zero_and_large_lambda_limits(self):
        ols = np.linalg.lstsq(self.x, self.y, rcond=None)[0]
        zero = SubspaceRegressor(self.q, 0).fit(self.x, self.y)
        np.testing.assert_allclose(zero.coef_, ols, atol=1e-12)
        restricted = SubspaceRegressor(self.q, model="restricted").fit(self.x, self.y)
        large = SubspaceRegressor(self.q, alpha=1e15).fit(self.x, self.y)
        np.testing.assert_allclose(large.coef_, restricted.coef_, atol=1e-12)
        no_basis = np.empty((self.y.shape[1], 0))
        np.testing.assert_array_equal(
            SubspaceRegressor(no_basis, model="restricted").fit(self.x, self.y).coef_,
            np.zeros((self.x.shape[1], self.y.shape[1])),
        )
        ridge = SubspaceRegressor(no_basis, alpha=2).fit(self.x, self.y)
        np.testing.assert_allclose(
            ridge.coef_,
            np.linalg.solve(self.x.T @ self.x + 2 * np.eye(5), self.x.T @ self.y),
            atol=1e-12,
        )

    def test_rank_deficiency_and_zero_design(self):
        x = self.x.copy()
        x[:, 4] = x[:, 0] + x[:, 1]
        for alpha in (0, 2.0):
            model = SubspaceRegressor(self.q, alpha).fit(x, self.y, self.scales)
            z = x / self.scales
            pinv = np.linalg.pinv(z)
            expected_in = pinv @ self.y @ self.q @ self.q.T
            qperp = self.qfull[:, 3:]
            if alpha:
                expected_out = (
                    np.linalg.solve(z.T @ z + alpha * np.eye(5), z.T @ self.y @ qperp)
                    @ qperp.T
                )
            else:
                expected_out = pinv @ self.y @ qperp @ qperp.T
            np.testing.assert_allclose(
                model.coef_,
                (expected_in + expected_out) / self.scales[:, None],
                atol=1e-12,
            )
            self.assertEqual(model.rank_, 4)
        zero = SubspaceRegressor(self.q, alpha=4).fit(np.zeros_like(x), self.y)
        np.testing.assert_array_equal(zero.coef_, np.zeros_like(zero.coef_))
        self.assertEqual(zero.rank_, 0)

    def test_blocks_and_float32(self):
        ref = SubspaceRegressor(self.q, alpha=0.8, block_size=100).fit(
            self.x, self.y, self.scales
        )
        model = SubspaceRegressor(
            self.q.astype(np.float32), alpha=0.8, block_size=1
        ).fit(
            [self.x[:4].astype(np.float32), self.x[4:].astype(np.float32)],
            [self.y[:4].astype(np.float32), self.y[4:].astype(np.float32)],
            self.scales,
        )
        self.assertEqual(model.coef_.dtype, np.float64)
        np.testing.assert_allclose(model.coef_, ref.coef_, rtol=2e-6, atol=3e-8)
        np.testing.assert_allclose(model.coef_out_ @ model.Q, 0, atol=1e-12)

    def test_reusable_design_snapshot(self):
        xs = [self.x[:9].copy(), self.x[9:].copy()]
        ys = [self.y[:9], self.y[9:]]
        cache = DesignSVD(xs, scales=self.scales)
        expected = [
            SubspaceRegressor(self.q, alpha=a).fit(xs, ys, self.scales).coef_
            for a in (0, 3)
        ]
        xs[0][:] = 1000  # Cache remains a snapshot of the original design.
        with patch("numpy.linalg.svd", side_effect=AssertionError("unexpected SVD")):
            for alpha, ref in zip((0, 3), expected):
                model = SubspaceRegressor(self.q, alpha=alpha).fit(cache, ys)
                np.testing.assert_allclose(model.coef_, ref, atol=1e-14)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q).fit(cache, ys, self.scales)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q).fit(cache, [self.y])

    def test_response_projection_reuses_across_candidates(self):
        xs = [self.x[:9], self.x[9:]]
        ys = [self.y[:9].astype(np.float32), self.y[9:].astype(np.float32)]
        for x_runs in (
            xs,
            [np.zeros_like(x) for x in xs],
            [np.column_stack((x[:, :4], x[:, 0])) for x in xs],
        ):
            design = DesignSVD(x_runs, self.scales)
            for block_size in (1, 4, 100):
                projection = design.project(ys, block_size=block_size)
                self.assertEqual(projection.uy.shape, (len(design.singular_values_), 9))
                self.assertFalse(projection.uy.flags.writeable)
                np.testing.assert_allclose(
                    projection.uy, design.u_.T @ np.vstack(ys), atol=1e-14
                )
                for q in (self.q[:, :0], self.q, self.qfull):
                    for kind in ("regularized", "restricted", "ols"):
                        for alpha in (0, 0.7, 100):
                            with self.subTest(
                                block=block_size,
                                kind=kind,
                                alpha=alpha,
                                rank=len(design.singular_values_),
                                k=q.shape[1],
                            ):
                                reference = SubspaceRegressor(q, alpha, kind, 2).fit(
                                    design, ys
                                )
                                with patch.object(
                                    design,
                                    "_project_blocks",
                                    side_effect=AssertionError("reprojected"),
                                ):
                                    cached = SubspaceRegressor(q, alpha, kind, 3).fit(
                                        design, projection
                                    )
                                for name in (
                                    "coef_",
                                    "coef_in_",
                                    "coef_out_",
                                    "singular_values_",
                                ):
                                    np.testing.assert_allclose(
                                        getattr(cached, name),
                                        getattr(reference, name),
                                        atol=1e-12,
                                    )
                                self.assertEqual(cached.rank_, reference.rank_)
                                np.testing.assert_allclose(
                                    cached.predict(self.x),
                                    reference.predict(self.x),
                                    atol=1e-12,
                                )

    def test_projection_snapshot_and_pickle_independence(self):
        design = DesignSVD([self.x[:9], self.x[9:]], self.scales)
        ys = [self.y[:9].copy(), self.y[9:].copy()]
        before = pickle.dumps(design)
        projection = design.project(ys, block_size=2)
        self.assertEqual(pickle.dumps(design), before)
        expected = SubspaceRegressor(self.q, 2).fit(design, projection).coef_
        ys[0][:] = 100
        np.testing.assert_allclose(
            SubspaceRegressor(self.q, 2).fit(design, projection).coef_, expected
        )
        restored_design, restored_projection = pickle.loads(
            pickle.dumps((design, projection))
        )
        np.testing.assert_allclose(
            SubspaceRegressor(self.q, 2)
            .fit(restored_design, restored_projection)
            .coef_,
            expected,
        )
        single = DesignSVD(self.x)
        np.testing.assert_allclose(
            SubspaceRegressor(self.q).fit(single, single.project(self.y)).coef_,
            SubspaceRegressor(self.q).fit(self.x, self.y).coef_,
            atol=1e-12,
        )

    def test_bad_response_projection_and_run_validation(self):
        design = DesignSVD([self.x[:9], self.x[9:]], self.scales)
        ys = [self.y[:9], self.y[9:]]
        projection = design.project(ys)
        other = DesignSVD([self.x[:9], self.x[9:]], self.scales)
        invalid = [
            replace(projection, _design_id=other._projection_id),
            replace(projection, run_lengths=(8, 16)),
            replace(projection, n_voxels=8),
            replace(projection, n_voxels="9"),
            replace(projection, uy=projection.uy[:-1]),
            replace(projection, uy=projection.uy.astype(complex)),
            replace(projection, uy=np.full_like(projection.uy, np.nan)),
        ]
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SubspaceRegressor(self.q).fit(design, bad)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q).fit(other, projection)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q).fit(self.x, projection)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q[:-1]).fit(design, projection)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q).fit(design, projection, self.scales)
        for bad_runs in (
            [self.y],
            [self.y[:8], self.y[8:]],
            [self.y[:9], self.y[9:, :-1]],
            [self.y[:9] * np.nan, self.y[9:]],
            [self.y[:9].astype(complex), self.y[9:]],
        ):
            with self.subTest(bad_runs=len(bad_runs)), self.assertRaises(ValueError):
                design.project(bad_runs, block_size=2)
        for block_size in (0, -1, True, 1.5):
            with self.subTest(block_size=block_size), self.assertRaises(ValueError):
                design.project(ys, block_size=block_size)
        zero_design = DesignSVD(np.zeros_like(self.x))
        with self.assertRaisesRegex(ValueError, "finite"):
            zero_design.project(self.y * np.nan)

    def test_invalid_inputs(self):
        for q in (np.ones((9, 2)), np.ones((3, 4)), np.array([[np.nan]]), np.ones(3)):
            with self.subTest(q=q.shape), self.assertRaises(ValueError):
                SubspaceRegressor(q)
        for alpha in (-1, np.inf, np.nan, "invalid", True):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                SubspaceRegressor(self.q, alpha)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q, model="bad")
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q, block_size=0)
        for scales in ([1, 2], [1, 2, 0, 4, 5], [1, 2, np.nan, 4, 5], [1, 2, 3j, 4, 5]):
            with self.subTest(scales=scales), self.assertRaises(ValueError):
                SubspaceRegressor(self.q).fit(self.x, self.y, scales)
        for x, y in (
            ([self.x, self.x], [self.y]),
            (self.x[:-1], self.y),
            (self.x, self.y[:, :-1]),
            (self.x * np.nan, self.y),
            (self.x, self.y * np.inf),
        ):
            with self.subTest(x_type=type(x)), self.assertRaises(ValueError):
                SubspaceRegressor(self.q).fit(x, y)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q).predict(self.x)
        with self.assertRaises(ValueError):
            SubspaceRegressor(self.q).fit(self.x, self.y).predict(self.x[:, :2])


class RestPCATests(unittest.TestCase):
    def test_exact_pooled_mean_variance_and_components(self):
        rng = np.random.default_rng(10)
        a = rng.normal(size=(8, 7)) + 2
        b = rng.normal(size=(5, 7)) - 3
        all_data = np.vstack([a, b])
        centered = all_data - all_data.mean(axis=0)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        for block in (1, 4, 20):
            pca = RestPCA(4, block_size=block).fit([a, b])
            self.assertEqual(pca.solver_, "exact")
            self.assertEqual(pca.backend_, "sklearn.decomposition.PCA")
            self.assertEqual(pca.sklearn_version_, sklearn.__version__)
            np.testing.assert_allclose(pca.mean_, all_data.mean(axis=0), atol=1e-14)
            np.testing.assert_allclose(pca.singular_values_, s[:4], atol=1e-12)
            np.testing.assert_allclose(
                pca.basis_ @ pca.basis_.T, vt[:4].T @ vt[:4], atol=1e-12
            )
            np.testing.assert_allclose(pca.basis_.T @ pca.basis_, np.eye(4), atol=1e-12)
            np.testing.assert_allclose(
                pca.explained_variance_ratio_,
                s[:4] ** 2 / np.sum(centered**2),
                atol=1e-14,
            )
            self.assertAlmostEqual(pca.total_variance_, np.sum(centered**2) / 12)
            self.assertEqual(pca.n_components_, 4)

    def test_randomized_matches_exact_and_is_reproducible_across_blocks(self):
        rng = np.random.default_rng(99)
        a = rng.normal(size=(70, 5)) @ rng.normal(size=(5, 85)) + 0.02 * rng.normal(
            size=(70, 85)
        )
        runs = [a[:31].astype(np.float32), a[31:].astype(np.float32)]
        centered = np.vstack(runs).astype(np.float64)
        centered -= centered.mean(axis=0)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        with patch("task_latent.model.rest_pca._EXACT_MAX_ELEMENTS", 0):
            pca = RestPCA(5, block_size=8, random_state=5).fit(runs)
            repeat = RestPCA(5, block_size=17, random_state=5).fit(runs)
        self.assertEqual(pca.solver_, "randomized")
        self.assertEqual(pca.n_iter_, 4)
        np.testing.assert_allclose(pca.singular_values_, s[:5], rtol=1e-10)
        np.testing.assert_allclose(
            pca.basis_ @ pca.basis_.T, vt[:5].T @ vt[:5], atol=1e-9
        )
        np.testing.assert_allclose(pca.basis_, repeat.basis_, atol=1e-10)
        np.testing.assert_allclose(
            pca.explained_variance_ratio_, s[:5] ** 2 / np.sum(centered**2), rtol=1e-10
        )

    def test_sklearn_backends_and_inputs_unchanged(self):
        rng = np.random.default_rng(2026)
        runs = [rng.normal(size=(11, 12)) + 2, rng.normal(size=(9, 12)) - 1]
        before = [run.copy() for run in runs]
        for solver, limit in (("full", 1_000_000), ("randomized", 0)):
            reference = PCA(
                n_components=4,
                svd_solver=solver,
                random_state=7,
                n_oversamples=10,
                iterated_power=4,
                power_iteration_normalizer="QR",
            ).fit(np.vstack(runs))
            with (
                self.subTest(solver=solver),
                patch("task_latent.model.rest_pca._EXACT_MAX_ELEMENTS", limit),
                patch("task_latent.model.rest_pca.PCA", wraps=PCA) as sklearn_pca,
            ):
                actual = RestPCA(3, block_size=4, random_state=7).fit(runs)
                sklearn_pca.assert_called_once()
                self.assertEqual(sklearn_pca.call_args.kwargs["svd_solver"], solver)
                self.assertEqual(sklearn_pca.call_args.kwargs["n_components"], 4)
                np.testing.assert_allclose(actual.mean_, reference.mean_, atol=1e-14)
                np.testing.assert_allclose(
                    actual.singular_values_, reference.singular_values_[:3]
                )
                np.testing.assert_allclose(
                    actual.explained_variance_ratio_,
                    reference.explained_variance_ratio_[:3],
                )
                np.testing.assert_allclose(
                    actual.basis_ @ actual.basis_.T,
                    reference.components_[:3].T @ reference.components_[:3],
                    atol=1e-12,
                )
                for original, current in zip(before, runs):
                    np.testing.assert_array_equal(current, original)

    def test_maximum_centered_rank_randomized(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(6, 9))
        with patch("task_latent.model.rest_pca._EXACT_MAX_ELEMENTS", 0):
            pca = RestPCA(5, random_state=1).fit(data)
        self.assertEqual(pca.solver_, "randomized")
        np.testing.assert_allclose(pca.basis_.T @ pca.basis_, np.eye(5), atol=1e-12)
        self.assertAlmostEqual(pca.explained_variance_ratio_.sum(), 1.0)

    def test_rank_zero_and_degenerate_cases(self):
        data = np.ones((5, 4))
        pca = RestPCA(0).fit([data])
        self.assertEqual(pca.basis_.shape, (4, 0))
        self.assertEqual(pca.total_variance_, 0)
        np.testing.assert_array_equal(pca.explained_variance_ratio_, [])
        with self.assertRaisesRegex(ValueError, "numerical rank"):
            RestPCA(1).fit([data])
        rank_one = np.arange(6.0)[:, None] @ np.ones((1, 4))
        with self.assertRaisesRegex(ValueError, "numerical rank"):
            RestPCA(2).fit([rank_one])
        centered_tied = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            RestPCA(1).fit([centered_tied])
        self.assertTrue(any("degenerate" in str(w.message) for w in caught))

    def test_invalid_inputs(self):
        for options in (
            {"n_components": -1},
            {"n_components": 1.2},
            {"n_components": True},
            {"n_components": 1, "block_size": 0},
            {"n_components": 1, "random_state": -1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                RestPCA(**options)
        for runs in (
            [],
            [np.ones((1, 4))],
            [np.ones((3, 4)), np.ones((2, 5))],
            [np.ones((3, 4)) * np.nan],
            [np.ones((3, 4), dtype=complex)],
        ):
            with self.subTest(runs=len(runs)), self.assertRaises(ValueError):
                RestPCA(1).fit(runs)
        with self.assertRaises(ValueError):
            RestPCA(3).fit([np.ones((3, 5))])


if __name__ == "__main__":
    unittest.main()
