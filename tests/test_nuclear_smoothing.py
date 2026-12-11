"""Numerical and validation tests for the smoothness matrix."""

import unittest

import numpy as np
from scipy.interpolate import CubicSpline

from task_latent.model.basis import HRFBasis, build_smoothness_matrix


def polynomial_basis(times):
    """Columns are 1, t, t**2, t**3, in that order."""
    return np.column_stack([times**power for power in range(4)])


def polynomial_curvature(start, end):
    """Exact integral of the outer product of [0, 0, 2, 6t]."""
    result = np.zeros((4, 4))
    result[2, 2] = 4 * (end - start)
    result[2, 3] = result[3, 2] = 6 * (end**2 - start**2)
    result[3, 3] = 12 * (end**3 - start**3)
    return result


class SmoothnessMatrixTests(unittest.TestCase):
    def test_exact_polynomial_curvature_and_partial_boundary(self):
        # A nonuniform grid and a boundary inside an interval exercise clipping.
        times = np.array([1.0, 1.4, 2.3, 3.2, 4.0])
        basis = polynomial_basis(times)
        for duration in (None, 2.7, 3.2, 4.0):
            with self.subTest(duration=duration):
                end = times[-1] if duration is None else duration
                actual = build_smoothness_matrix(
                    basis, times, np.array([1.0]), duration
                )
                np.testing.assert_allclose(
                    actual, polynomial_curvature(times[0], end), atol=2e-11, rtol=2e-12
                )

    def test_condition_block_order_and_inverse_square_scaling(self):
        times = np.array([0.0, 0.7, 1.5, 2.0])
        scales = np.array([2.0, 0.5, 3.0])
        actual = build_smoothness_matrix(polynomial_basis(times), times, scales)
        block = polynomial_curvature(0, 2)
        expected = np.zeros((12, 12))
        for i, scale in enumerate(scales):
            expected[4 * i : 4 * (i + 1), 4 * i : 4 * (i + 1)] = block / scale**2
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-12)
        coefficients = np.arange(12.0).reshape(3, 4)
        direct = sum((c / s) @ block @ (c / s) for c, s in zip(coefficients, scales))
        np.testing.assert_allclose(
            coefficients.ravel() @ actual @ coefficients.ravel(), direct
        )

    def test_hrf_grid_convergence_and_positive_semidefinite(self):
        # Fine-grid trapezoidal integration of spline curvature is an independent
        # quadrature reference; coarse matrices are built by the public API.
        for basis_type in ("cr", "bs"):
            for spacing in ("uniform", "geometric"):
                for constrained in (False, True):
                    with self.subTest(
                        basis_type=basis_type, spacing=spacing, constrained=constrained
                    ):
                        hrf = HRFBasis(
                            duration_sec=8.0,
                            knots_per_sec=0.75,
                            basis_type=basis_type,
                            knot_spacing=spacing,
                            zero_at_onset=constrained,
                        )
                        fine = hrf.create(dt=0.01)
                        d2 = CubicSpline(fine.times, fine.basis, axis=0)(fine.times, 2)
                        weights = np.full(fine.times.size, 0.01)
                        weights[[0, -1]] *= 0.5
                        reference = d2.T @ (weights[:, None] * d2)
                        errors = []
                        for dt in (0.5, 0.1):
                            hrf.create(dt=dt)
                            actual = build_smoothness_matrix(
                                hrf.basis, hrf.times, np.array([1.0])
                            )
                            np.testing.assert_allclose(actual, actual.T, atol=1e-12)
                            eigenvalues = np.linalg.eigvalsh(actual)
                            self.assertGreaterEqual(
                                eigenvalues[0], -1e-10 * max(1.0, eigenvalues[-1])
                            )
                            errors.append(
                                np.linalg.norm(actual - reference)
                                / np.linalg.norm(reference)
                            )
                        self.assertLess(errors[1], errors[0])
                        self.assertLess(errors[1], 0.03)

    def test_bs_fine_grid_overshoot_does_not_change_boundary_curvature(self):
        # 0.005 can make HRFBasis.create sample slightly past the duration.
        # Clipping the integration boundary should still yield stable curvature.
        for spacing in ("uniform", "geometric"):
            for constrained in (False, True):
                with self.subTest(spacing=spacing, constrained=constrained):
                    hrf = HRFBasis(
                        duration_sec=8.0,
                        knots_per_sec=0.75,
                        basis_type="bs",
                        knot_spacing=spacing,
                        zero_at_onset=constrained,
                    )
                    reference = hrf.create(dt=0.01)
                    ref_matrix = build_smoothness_matrix(
                        reference.basis,
                        reference.times,
                        np.array([1.0]),
                        duration_sec=8.0,
                    )
                    finer = hrf.create(dt=0.005)
                    fine_matrix = build_smoothness_matrix(
                        finer.basis, finer.times, np.array([1.0]), duration_sec=8.0
                    )
                    relative_error = np.linalg.norm(
                        fine_matrix - ref_matrix
                    ) / np.linalg.norm(ref_matrix)
                    self.assertLess(relative_error, 0.03)

    def test_minimal_samples_and_zero_curvature(self):
        times = np.array([0.0, 0.5, 2.0])
        basis = np.column_stack((np.ones(3), times, times**2))
        actual = build_smoothness_matrix(basis, times, np.array([1.0, 2.0]))
        expected = np.diag([0.0, 0.0, 8.0, 0.0, 0.0, 2.0])
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(
            build_smoothness_matrix(np.zeros((3, 2)), times, np.array([1.0])),
            0,
            atol=1e-14,
        )

    def test_invalid_basis_times_scales_and_duration(self):
        times = np.array([0.0, 1.0, 2.0, 3.0])
        basis = polynomial_basis(times)
        invalid_inputs = (
            (basis[:, 0], times, [1], None),
            (np.empty((4, 0)), times, [1], None),
            (basis[:2], times[:2], [1], None),
            (basis[:3], times, [1], None),
            (basis, times[:, None], [1], None),
            (basis, [0, 1, 1, 3], [1], None),
            (basis, [0, 2, 1, 3], [1], None),
            (basis, [0, 1, np.nan, 3], [1], None),
            (np.full((4, 2), np.inf), times, [1], None),
            (basis, times, [], None),
            (basis, times, [[1]], None),
            (basis, times, [0], None),
            (basis, times, [-1], None),
            (basis, times, [np.inf], None),
            (basis, times, [np.nan], None),
            (basis, times, [1], 0),
            (basis, times, [1], -1),
            (basis, times, [1], 3.1),
            (basis, times, [1], np.nan),
            (basis, times, [1], np.inf),
        )
        for index, args in enumerate(invalid_inputs):
            with self.subTest(case=index), self.assertRaises(ValueError):
                invalid_basis, invalid_times, invalid_scales, duration = args
                build_smoothness_matrix(
                    np.asarray(invalid_basis),
                    np.asarray(invalid_times),
                    np.asarray(invalid_scales),
                    duration,
                )


if __name__ == "__main__":
    unittest.main()
