"""Tests for the cross-run and pseudo-task estimators on synthetic data."""

import unittest

import numpy as np
from scipy import linalg

from task_latent.model.evoked import (
    compress,
    condition_grams,
    cross_run_components,
    cross_run_energy,
    distinct_pairs,
    energy_summary,
    measure_names,
    naive_energy,
    nuisance_basis,
    ols_map,
    principal_cosines,
    pseudo_assignment,
    run_betas,
    run_grams,
    sharing_ratio,
    sign_flip_test,
    signal_metric,
    simulate_checks,
    top_components,
)
from task_latent.model.nn_regression import NuclearNormRegressor


def orthonormal(rng, n, k):
    return linalg.qr(rng.normal(size=(n, k)), mode="economic")[0]


class EvokedTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.W = orthonormal(self.rng, 40, 6)
        self.B = [self.rng.normal(size=(n, p, 40)) + 0.3 for n, p in ((6, 4), (5, 3))]

    def brute(self, B):
        n = len(B)
        pairs = [B[r].T @ B[s] for r in range(n) for s in range(n) if r != s]
        return np.mean(pairs, axis=0)

    def test_energies_match_brute_force(self):
        names = measure_names(6, [2, 6])
        for B in self.B:
            gram = run_grams(B, self.W, [2, 6])
            M = self.brute(B)
            cross = dict(zip(names, cross_run_energy(gram)))
            self.assertAlmostEqual(cross["total"], np.trace(M))
            diag = np.diag(self.W.T @ M @ self.W)
            np.testing.assert_allclose([cross[f"pc_{i + 1}"] for i in range(6)], diag)
            self.assertAlmostEqual(cross["subspace_2"], diag[:2].sum())
            self.assertAlmostEqual(naive_energy(gram)[0], np.sum(B.mean(0) ** 2))
            pairs = [
                np.sum((B[r] + B[s]) ** 2) / 4
                for r in range(len(B))
                for s in range(r + 1, len(B))
            ]
            self.assertAlmostEqual(naive_energy(gram, 2)[0], np.mean(pairs))

    def test_components_match_brute_force(self):
        M = sum(self.brute(B) for B in self.B)
        evals, vectors = linalg.eigh(M)
        got, V = cross_run_components(self.B, 3)
        np.testing.assert_allclose(got[:3], evals[::-1][:3])
        self.assertLess(got[-1], 0)
        np.testing.assert_allclose(
            np.abs(np.sum(V * vectors[:, ::-1][:, :3], axis=0)), 1, atol=1e-8
        )

    def test_pc_order_changes_only_single_components(self):
        order = np.array([1, 0, 2, 3, 4, 5])
        a = run_grams(self.B[0], self.W, [1])
        b = run_grams(self.B[0], self.W, [1], order)
        np.testing.assert_array_equal(a[:2], b[:2])
        np.testing.assert_array_equal(a[2:][order], b[2:])

    def test_jackknife_matches_direct_leave_one_out(self):
        gram = run_grams(self.B[0], self.W, [6])
        value, se = energy_summary([gram])["cross"]
        n = len(self.B[0])
        reps = np.array(
            [
                np.trace(self.brute(np.delete(self.B[0], r, axis=0)))
                for r in range(n)
            ]
        )
        self.assertAlmostEqual(value[0], reps.mean())
        self.assertAlmostEqual(
            se[0], np.sqrt((n - 1) / n * np.sum((reps - reps.mean()) ** 2))
        )

    def test_sign_flips(self):
        strong = np.ones((1, 8, 8))
        self.assertAlmostEqual(sign_flip_test([strong])[0], 1 / 2**7)
        self.assertLess(sign_flip_test([strong, strong], n_samples=2000)[0], 0.01)
        self.assertEqual(sign_flip_test([-strong])[0], 1.0)

    def test_pair_mask(self):
        gram = self.rng.normal(size=(1, 4, 4))
        mask = np.zeros((4, 4), bool)
        mask[0, 1] = mask[1, 0] = True
        self.assertAlmostEqual(
            cross_run_energy(gram, mask)[0], (gram[0, 0, 1] + gram[0, 1, 0]) / 2
        )
        self.assertTrue(np.isnan(cross_run_energy(gram, np.zeros((4, 4), bool))[0]))
        X = [self.rng.normal(size=(50, 3)) for _ in range(2)]
        q = [nuisance_basis(50, 1.0)] * 3
        mask = distinct_pairs([X[0], X[1], X[0] * 2], q)
        np.testing.assert_array_equal(
            mask, [[False, True, False], [True, False, True], [False, True, False]]
        )

    def test_sharing_ratio(self):
        n_runs, n_conditions = 6, 3
        noisy = self.rng.normal(size=(n_runs * n_conditions, 4, 40))
        gram = run_grams(noisy, self.W, [6])
        same, different = condition_grams(gram, n_conditions)
        B = noisy.reshape(n_runs, n_conditions, 4, 40)
        expected = np.mean(
            [
                np.sum(B[0, c] * B[1, k])
                for c in range(n_conditions)
                for k in range(n_conditions)
                if c != k
            ]
        )
        self.assertAlmostEqual(different[0, 0, 1], expected)
        self.assertAlmostEqual(same[0, 0, 1], np.sum(B[0] * B[1]) / n_conditions)

        shared = np.tile(self.rng.normal(size=(1, 4, 40)), (n_conditions, 1, 1))
        # Orthogonal maps: no overlap between conditions.
        distinct = np.zeros((n_conditions, 4, 40))
        for c in range(n_conditions):
            distinct[c, :, c] = 5
        for truth, ratio in ((shared, 1), (distinct, 0), (shared + distinct, None)):
            betas = np.tile(truth, (n_runs, 1, 1)) + 0.1 * noisy
            result = sharing_ratio(
                *condition_grams(run_grams(betas, self.W, [6]), n_conditions)
            )
            if ratio is None:
                flat = truth.reshape(n_conditions, -1)
                products = flat @ flat.T
                ratio = (products.sum() - np.trace(products)) / 2 / np.trace(products)
            value, se = result["ratio"]
            self.assertAlmostEqual(value[0], ratio, delta=0.03)
            self.assertLess(se[0], 0.03)
        with self.assertRaisesRegex(ValueError, "two conditions"):
            condition_grams(gram, 1)

    def test_betas_match_full_regression_with_nuisance(self):
        X = self.rng.normal(size=(80, 4))
        Y = self.rng.normal(size=(80, 7)) + np.linspace(0, 5, 80)[:, None]
        nuisance = nuisance_basis(80, 2.0, cutoff=0.02)
        self.assertEqual(nuisance.shape[1], 7)
        np.testing.assert_allclose(nuisance.T @ nuisance, np.eye(7), atol=1e-12)
        full = np.linalg.lstsq(np.column_stack([X, nuisance]), Y, rcond=None)[0][:4]
        np.testing.assert_allclose(run_betas(X, Y, nuisance), full)

    def test_circular_shift_permutes_the_ols_map(self):
        X = self.rng.normal(size=(60, 4))
        q = nuisance_basis(60, 1.0)
        np.testing.assert_allclose(
            ols_map(np.roll(X, 11, axis=0), q),
            np.roll(ols_map(X, q), 11, axis=1),
            atol=1e-12,
        )

    def test_metric_gives_fitted_variance(self):
        X = self.rng.normal(size=(60, 4))
        q = nuisance_basis(60, 1.0)
        B = self.rng.normal(size=(4, 9))
        fitted = X @ B
        L = signal_metric([X], [q])
        self.assertAlmostEqual(np.sum((L.T @ B) ** 2), fitted.var(axis=0).sum())

    def test_bad_design_raises(self):
        X = self.rng.normal(size=(60, 4))
        q = nuisance_basis(60, 1.0)
        for bad in (np.column_stack([X, X[:, 0]]), self.rng.normal(size=(60, 60))):
            with self.assertRaisesRegex(ValueError, "rank-deficient"):
                ols_map(bad, q)

    def test_compression_preserves_ols_and_nuclear_norm_fits(self):
        W = orthonormal(self.rng, 500, 4)
        Y = [self.rng.normal(size=(30, 500)).astype(np.float32) for _ in range(2)]
        X = self.rng.normal(size=(60, 5))
        Yc, Wc = compress(Y, W, block_size=64)
        self.assertLessEqual(Wc.shape[0], 64)
        full = NuclearNormRegressor(lambda_nuclear=2, lambda_l2=0.1).fit(X, np.vstack(Y))
        small = NuclearNormRegressor(lambda_nuclear=2, lambda_l2=0.1).fit(
            X, np.vstack(Yc)
        )
        np.testing.assert_allclose(full.s_, small.s_, rtol=1e-5)
        np.testing.assert_allclose(
            principal_cosines(full.Vt_.T, W),
            principal_cosines(small.Vt_.T, Wc),
            atol=1e-5,
        )
        q = nuisance_basis(30, 1.0)
        B, Bc = (run_betas(X[:30], y[0], q) for y in (Y, Yc))
        s, V = top_components(B, 3)
        sc, Vc = top_components(Bc, 3)
        np.testing.assert_allclose(s, np.linalg.svd(B, compute_uv=False), rtol=1e-6)
        np.testing.assert_allclose(s, sc, rtol=1e-5)
        np.testing.assert_allclose(
            principal_cosines(V, W), principal_cosines(Vc, Wc), atol=1e-5
        )

    def test_assignment_never_repeats_within_task(self):
        for triples in pseudo_assignment([9, 10], 12, [9, 8], 330, self.rng):
            designs, rests, shifts = zip(*triples)
            self.assertEqual(len(set(designs)), len(designs))
            self.assertEqual(len(set(rests)), len(rests))
            self.assertTrue(all(0 <= s < 330 for s in shifts))

    def test_simulation_checks_pass(self):
        X = [
            [self.rng.normal(size=(120, 6)) for _ in range(8)],
            [self.rng.normal(size=(120, 4)) for _ in range(7)],
        ]
        for name, result in simulate_checks(X, 1.5, n_voxels=100, n_sims=250).items():
            with self.subTest(check=name):
                self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
