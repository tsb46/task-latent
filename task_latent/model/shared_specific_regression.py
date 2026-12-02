"""Structured reduced-rank regression with shared and selective factors.

The spatial maps are mutually orthonormal. Shared factors are encouraged to
have balanced HRF energy across task-condition blocks; specific factors use a
smooth approximation to a group-lasso penalty. The latter does not set blocks
exactly to zero. This nonconvex model can have multiple local optima.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
from scipy.optimize import minimize

from task_latent.model.nn_regression import NuclearNormRegressor


class SharedSpecificRegressor(NuclearNormRegressor):
    r"""Fit ``Y ~= X @ A @ W.T`` with shared and specific factors.

    The columns of ``W`` are orthonormal. Feature rows of ``A`` must be ordered
    by task-condition pair, then HRF basis index. For block ``g`` and factor
    ``k``, ``e[g,k]`` is the trapezoidal integral of the squared HRF curve in
    raw-design coordinates. Let ``E[k] = sum_g e[g,k]``. The minimized objective
    is the squared-error loss plus coefficient ridge and optional smoothness,
    plus, for shared factors, ``lambda_shared * sum((e-E/G)**2)/(E+delta)``,
    and, for specific factors, ``lambda_specific * sum(sqrt(e+epsilon**2)-epsilon)``.

    Parameters
    ----------
    shared_rank, specific_rank : int
        Numbers of shared and specific factors. Their sum is a rank upper bound.
    lambda_l2, lambda_smooth, lambda_shared, lambda_specific : float
        Nonnegative strengths of coefficient ridge, quadratic roughness, shared
        energy balance, and specific block sparsity, respectively.
    balance_delta : float
        Positive energy-scale stabilizer for the balance penalty.
    sparse_epsilon : float
        Positive response-norm stabilizer for the smooth sparsity penalty.
    max_iter, inner_max_iter : int
        Maximum alternating iterations and L-BFGS iterations per update.
    tol : float
        Tolerance for relative objective change and scaled stationarity.
    n_starts : int
        Number of starts, including the unrotated reduced-rank initialization.
        Additional starts use seeded rotations and small loading perturbations.
    random_state : int or None
        Seed for initial rotations.
    verbose : int
        Print per-start optimization summaries when positive.

    Notes
    -----
    ``structured_loadings_`` and ``spatial_maps_`` describe the fitted factors;
    ``U_``, ``s_``, ``Vt_`` instead describe the SVD of ``coef_``. Signs and
    within-type permutations are arbitrary. A high participation ratio does not
    establish that a component is meaningful or genuinely shared. An exactly
    zero loading block is stationary under the energy-based balance penalty;
    multiple perturbed starts can help explore alternatives.

    Examples
    --------
    >>> X = np.eye(4)
    >>> Y = np.array([[1., 0.], [0.5, 0.], [0., 1.], [0., 0.5]])
    >>> model = SharedSpecificRegressor(1, 1, lambda_l2=0.1)
    >>> _ = model.fit(X, Y, basis=np.ones((2, 1)), times=np.array([0., 1.]))
    >>> model.predict(X).shape
    (4, 2)
    """

    def __init__(
        self,
        shared_rank: int,
        specific_rank: int,
        lambda_l2: float = 1.0,
        lambda_smooth: float = 0.0,
        lambda_shared: float = 0.0,
        lambda_specific: float = 0.0,
        balance_delta: float = 1e-8,
        sparse_epsilon: float = 1e-4,
        max_iter: int = 100,
        inner_max_iter: int = 100,
        tol: float = 1e-5,
        n_starts: int = 1,
        random_state: int | None = 0,
        verbose: int = 0,
    ):
        """Initialize the factor model and optimizer settings.

        Parameters
        ----------
        shared_rank, specific_rank : int
            Nonnegative numbers of shared and specific factors. Their sum must
            be positive and cannot exceed the fitted feature or output count.
        lambda_l2, lambda_smooth, lambda_shared, lambda_specific : float
            Nonnegative coefficient ridge, quadratic roughness, shared balance,
            and specific block-sparsity strengths, respectively.
        balance_delta : float
            Positive energy-scale stabilizer in the shared-factor penalty.
        sparse_epsilon : float
            Positive response-norm stabilizer in the smooth sparsity penalty.
        max_iter, inner_max_iter : int
            Positive limits on alternating iterations and L-BFGS iterations per
            loading update, respectively.
        tol : float
            Positive tolerance for relative objective change and scaled
            stationarity. It also sets the inner gradient tolerance.
        n_starts : int
            Positive number of initializations; the first is unperturbed.
        random_state : int or None
            Seed for the additional randomized starts.
        verbose : int
            If positive, print a summary for each optimization start.

        Notes
        -----
        Validation is performed by :meth:`fit`, not by the constructor.
        """
        self.shared_rank = shared_rank
        self.specific_rank = specific_rank
        self.lambda_l2 = lambda_l2
        self.lambda_smooth = lambda_smooth
        self.lambda_shared = lambda_shared
        self.lambda_specific = lambda_specific
        self.balance_delta = balance_delta
        self.sparse_epsilon = sparse_epsilon
        self.max_iter = max_iter
        self.inner_max_iter = inner_max_iter
        self.tol = tol
        self.n_starts = n_starts
        self.random_state = random_state
        self.verbose = verbose

    def _validate_parameters(self) -> None:
        """Validate the model and optimizer parameters stored on the instance.

        Raises
        ------
        ValueError
            If factor counts or iteration limits are invalid, all factor counts
            are zero, a penalty is negative or nonfinite, or a stabilizer or
            tolerance is nonpositive or nonfinite.

        Notes
        -----
        The upper bound on the total factor count depends on the data shape and
        is checked separately in :meth:`fit`.
        """
        for name in ("shared_rank", "specific_rank"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.shared_rank + self.specific_rank == 0:
            raise ValueError("at least one factor is required")
        for name in ("max_iter", "inner_max_iter", "n_starts"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        for name in ("lambda_l2", "lambda_smooth", "lambda_shared", "lambda_specific"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("balance_delta", "sparse_epsilon", "tol"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @staticmethod
    def _basis_gram(basis: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Integrate sampled basis-function products by the trapezoid rule.

        Parameters
        ----------
        basis : ndarray of shape (n_times, n_basis)
            Sampled HRF basis functions, with one function per column.
        times : ndarray of shape (n_times,)
            Increasing sample times; spacing need not be uniform.

        Returns
        -------
        ndarray of shape (n_basis, n_basis)
            Gram matrix approximating the integral of each pair of basis
            functions over the interval covered by ``times``.

        Notes
        -----
        This helper assumes that inputs have already been validated by
        :meth:`fit`. Its matrix defines response energy, not curvature.
        """
        widths = np.diff(times)
        weights = np.zeros(times.size)
        weights[:-1] += widths / 2
        weights[1:] += widths / 2
        return basis.T @ (weights[:, None] * basis)

    def _structured_penalty(
        self, A: np.ndarray, grams: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """Evaluate the shared-balance and specific-sparsity penalties.

        Parameters
        ----------
        A : ndarray of shape (n_groups * n_basis, n_factors)
            Loadings in fitted-design coordinates, ordered by group and basis
            index. Shared columns precede specific columns.
        grams : ndarray of shape (n_groups, n_basis, n_basis)
            Response-energy Gram matrix per group, scaled by the inverse square
            of that group's design divisor.

        Returns
        -------
        value : float
            Weighted sum of the shared and specific structure penalties.
        gradient : ndarray of shape (n_groups * n_basis, n_factors)
            Analytic gradient of ``value`` with respect to ``A``.

        Notes
        -----
        Energy is clamped at zero to limit negative floating-point roundoff.
        The smoothed specific penalty encourages, but does not enforce, exact
        block sparsity. Inputs are assumed to have compatible shapes.
        """
        n_groups, n_basis, _ = grams.shape
        blocks = A.reshape(n_groups, n_basis, -1)
        gram_blocks = np.einsum("gij,gjk->gik", grams, blocks, optimize=True)
        energy = np.maximum(np.sum(blocks * gram_blocks, axis=1), 0.0)
        derivative = np.zeros_like(energy)
        value = 0.0
        if self.shared_rank and self.lambda_shared:
            e = energy[:, : self.shared_rank]
            total = e.sum(axis=0)
            residual = e - total[None, :] / n_groups
            numerator = np.sum(residual**2, axis=0)
            denominator = total + self.balance_delta
            value += self.lambda_shared * float(np.sum(numerator / denominator))
            derivative[:, : self.shared_rank] = self.lambda_shared * (
                2 * residual / denominator[None, :]
                - numerator[None, :] / denominator[None, :] ** 2
            )
        if self.specific_rank and self.lambda_specific:
            e = energy[:, self.shared_rank :]
            norms = np.sqrt(e + self.sparse_epsilon**2)
            # Rationalized form avoids cancellation for nearly zero blocks.
            value += self.lambda_specific * float(
                np.sum(e / (norms + self.sparse_epsilon))
            )
            derivative[:, self.shared_rank :] = self.lambda_specific / (2 * norms)
        gradient = 2 * gram_blocks * derivative[:, None, :]
        return value, gradient.reshape(A.shape)

    def _objective_gradient(
        self,
        A: np.ndarray,
        W: np.ndarray,
        Q: np.ndarray,
        C: np.ndarray,
        grams: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Evaluate the reduced objective and its loading gradient.

        Parameters
        ----------
        A : ndarray of shape (n_features, n_factors)
            Structured loadings to evaluate.
        W : ndarray of shape (n_outputs, n_factors)
            Orthonormal spatial maps, held fixed during the loading update.
        Q : ndarray of shape (n_features, n_features)
            ``X.T @ X`` plus the ridge and optional smoothness matrices.
        C : ndarray of shape (n_features, n_outputs)
            Precomputed cross-product ``X.T @ Y``.
        grams : ndarray of shape (n_groups, n_basis, n_basis)
            Scaled response-energy Gram matrices for the structured penalties.

        Returns
        -------
        value : float
            Objective value without the constant ``||Y||_F**2 / 2``.
        gradient : ndarray of shape (n_features, n_factors)
            Analytic gradient of the reduced objective with respect to ``A``.

        Notes
        -----
        The quadratic form relies on ``W.T @ W`` being the identity; its
        omitted constant does not affect optimization.
        """
        penalty, penalty_gradient = self._structured_penalty(A, grams)
        Q_A = Q @ A
        CW = C @ W
        value = 0.5 * float(np.sum(A * Q_A)) - float(np.sum(A * CW)) + penalty
        return value, Q_A - CW + penalty_gradient

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        basis: np.ndarray | None = None,
        times: np.ndarray | None = None,
        condition_scales: np.ndarray | None = None,
        smoothness_matrix: np.ndarray | None = None,
    ) -> SharedSpecificRegressor:
        """Fit the global multi-output shared-plus-specific model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Real, finite design matrix. Features must be ordered by
            task-condition pair, then HRF basis index.
        Y : ndarray of shape (n_samples, n_outputs)
            Real, finite response matrix aligned with ``X``.
        basis : ndarray of shape (n_times, n_basis), keyword-only
            Sampled HRF basis. Required; its column count must divide the
            number of features in ``X``.
        times : ndarray of shape (n_times,), keyword-only
            Finite, strictly increasing sample times for ``basis``. At least
            two samples are required.
        condition_scales : ndarray of shape (n_groups,), optional
            Positive finite divisors actually applied to each design block.
            Defaults to ones for raw designs. Factor penalties use these scales
            to measure HRF energy in raw-design coefficient coordinates.
        smoothness_matrix : ndarray of shape (n_features, n_features), optional
            Symmetric positive-semidefinite quadratic feature penalty. Required
            when ``lambda_smooth`` is positive.

        Returns
        -------
        self : SharedSpecificRegressor
            Fitted estimator. ``structured_loadings_`` and ``spatial_maps_``
            contain the structured factors, while ``U_``, ``s_``, and ``Vt_``
            are the SVD of the combined coefficient matrix ``coef_``.

        Raises
        ------
        ValueError
            If model parameters, data, basis, scales, smoothness matrix, or
            requested rank are invalid, or precomputed statistics overflow.
        RuntimeError
            If every optimization start produces a nonfinite objective.

        Notes
        -----
        No intercept is fitted. The alternating optimization is nonconvex;
        ``converged_`` reports the selected start's stopping status, not global
        optimality. ``loss_history_`` includes the constant ``||Y||_F**2 / 2``.
        """
        # Validate constructor settings before deriving any shapes or matrices.
        self._validate_parameters()
        if basis is None or times is None:
            raise ValueError("basis and times are required")
        # Reject complex inputs before converting to float so their imaginary
        # parts are never silently discarded.
        X, Y, basis, times = (np.asarray(a) for a in (X, Y, basis, times))
        if any(np.iscomplexobj(a) for a in (X, Y, basis, times)):
            raise ValueError("inputs must be real")
        X, Y, basis, times = (np.asarray(a, dtype=float) for a in (X, Y, basis, times))
        if (
            X.ndim != 2
            or Y.ndim != 2
            or min(X.shape, default=0) == 0
            or Y.shape[1] == 0
            or X.shape[0] != Y.shape[0]
        ):
            raise ValueError("X and Y must be nonempty aligned 2-dimensional arrays")
        if (
            basis.ndim != 2
            or basis.shape[1] == 0
            or times.ndim != 1
            or times.size < 2
            or basis.shape[0] != times.size
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("basis and strictly increasing times must be aligned")
        if any(not np.isfinite(a).all() for a in (X, Y, basis, times)):
            raise ValueError("inputs must be finite")
        # Each pair owns a consecutive block containing every basis column.
        # The total number of factors cannot exceed either matrix dimension.
        n_features, n_outputs = X.shape[1], Y.shape[1]
        n_basis = basis.shape[1]
        if n_features % n_basis:
            raise ValueError(
                "feature count must be divisible by the number of basis columns"
            )
        n_groups = n_features // n_basis
        rank = self.shared_rank + self.specific_rank
        if rank > min(n_features, n_outputs):
            raise ValueError(
                "total factor count cannot exceed min(n_features, n_outputs)"
            )
        # A supplied scale is the divisor already applied to that design block.
        # Unit scales mean that X is expressed in raw-design coordinates.
        scales = (
            np.ones(n_groups)
            if condition_scales is None
            else np.asarray(condition_scales)
        )
        if np.iscomplexobj(scales):
            raise ValueError("condition_scales must be real")
        scales = np.asarray(scales, dtype=float)
        if (
            scales.shape != (n_groups,)
            or not np.isfinite(scales).all()
            or np.any(scales <= 0)
        ):
            raise ValueError(
                "condition_scales must contain one positive finite divisor per pair"
            )
        # The basis Gram matrix integrates squared HRF amplitudes. Dividing by
        # scale**2 converts each fitted loading block back to raw-design units;
        # curvature is a separate, optional quadratic penalty matrix.
        smoothness = self._smoothness(smoothness_matrix, n_features)
        grams = self._basis_gram(basis, times)[None, :, :] / scales[:, None, None] ** 2

        # Cache the sufficient statistics for all starts and iterations. With
        # W.T @ W = I, the smooth objective apart from ||Y||²/2 is
        # 0.5 * <A, Q @ A> - <A, C @ W>, avoiding repeated X @ A @ W.T.
        Q = X.T @ X + self.lambda_l2 * np.eye(n_features)
        if self.lambda_smooth and smoothness is not None:
            Q += self.lambda_smooth * smoothness
        C = X.T @ Y
        y_constant = 0.5 * float(np.sum(Y * Y))
        if (
            not np.isfinite(Q).all()
            or not np.isfinite(C).all()
            or not np.isfinite(y_constant)
            or not np.isfinite(grams).all()
        ):
            raise ValueError("input magnitudes overflowed precomputed statistics")

        # Initialize from the unstructured reduced-rank ridge/roughness fit.
        # The eigenvalue cutoff implements a numerical pseudoinverse when Q is
        # singular; null directions receive zero inverse weight.
        eig, vectors = scipy.linalg.eigh(Q)
        cutoff = max(0.0, eig[-1]) * max(Q.shape) * np.finfo(float).eps
        inv_sqrt = np.zeros_like(eig)
        inv_sqrt[eig > cutoff] = 1 / np.sqrt(eig[eig > cutoff])
        # The leading right singular vectors of Q^{-1/2} C supply the initial
        # voxel maps. Reduced SVD still provides rank columns when the signal is
        # deficient because rank <= min(n_features, n_outputs).
        whitened = (vectors * inv_sqrt) @ (vectors.T @ C)
        _, _, vt = scipy.linalg.svd(
            whitened, full_matrices=False, lapack_driver="gesdd"
        )
        W_initial = vt[:rank].T
        # For those maps, the minimum-norm unstructured loadings are Q^+ C W.
        A_initial = (vectors * inv_sqrt**2) @ (vectors.T @ (C @ W_initial))
        rng = np.random.default_rng(self.random_state)
        best = None
        start_results = []
        gradient_scale = max(1.0, float(np.linalg.norm(C)))
        for start in range(self.n_starts):
            # Rotating both factors by the same orthogonal matrix preserves
            # A @ W.T initially, but changes the factor-specific penalties.
            # Later starts also mix shared and specific columns before fitting.
            rotation = (
                np.eye(rank)
                if start == 0
                else np.linalg.qr(rng.standard_normal((rank, rank)))[0]
            )
            A, W = A_initial @ rotation, W_initial @ rotation
            if start and np.any(A):
                # Squared block energies have zero gradient at an exactly zero
                # block; perturbations permit multistart to escape that saddle.
                A += (
                    0.02
                    * np.linalg.norm(A_initial)
                    / np.sqrt(A.size)
                    * rng.standard_normal(A.shape)
                )
            # Track full objective values for reporting; optimization excludes
            # the constant response energy because it cannot change the fit.
            value, _ = self._objective_gradient(A, W, Q, C, grams)
            history = [value + y_constant]
            converged = False
            message = "maximum alternating iterations reached"
            inner_failures = 0
            stationarity = float("inf")
            iteration = 0
            for iteration in range(1, self.max_iter + 1):
                previous = value

                # L-BFGS accepts a flat vector. Freeze the current map and
                # loading shape in defaults for this particular inner solve.
                def fun(
                    flat: np.ndarray,
                    shape: tuple[int, ...] = A.shape,
                    maps: np.ndarray = W,
                ) -> tuple[float, np.ndarray]:
                    """Evaluate the fixed-map objective for the L-BFGS solver.

                    Parameters
                    ----------
                    flat : ndarray of shape (n_features * n_factors,)
                        Flattened candidate loadings.
                    shape : tuple of int
                        Loading shape captured at the start of the inner solve.
                    maps : ndarray of shape (n_outputs, n_factors)
                        Spatial maps held fixed during the inner solve.

                    Returns
                    -------
                    value : float
                        Reduced objective without the constant response energy.
                    gradient : ndarray of shape (n_features * n_factors,)
                        Flattened analytic loading gradient.
                    """
                    result, gradient = self._objective_gradient(
                        flat.reshape(shape), maps, Q, C, grams
                    )
                    return result, gradient.ravel()

                # Minimize over A for fixed W using the analytic gradient.
                # A non-success status is recorded even if the returned
                # candidate is usable and is accepted for the next iteration.
                result = minimize(
                    fun,
                    A.ravel(),
                    jac=True,
                    method="L-BFGS-B",
                    options={
                        "maxiter": self.inner_max_iter,
                        "ftol": 1e-12,
                        "gtol": self.tol * gradient_scale * 0.1,
                    },
                )
                candidate = result.x.reshape(A.shape)
                candidate_value, _ = self._objective_gradient(candidate, W, Q, C, grams)
                if not result.success:
                    inner_failures += 1
                # Accept only finite candidates that do not increase the
                # objective beyond a small floating-point allowance.
                if np.isfinite(
                    candidate_value
                ) and candidate_value <= value + 1e-12 * max(1.0, abs(value)):
                    A, value = candidate, candidate_value
                else:
                    message = "inner update failed to decrease the objective"
                    break
                # For fixed A, solve the orthogonal Procrustes problem. If
                # C.T @ A = left @ diag(s) @ right, then left @ right maximizes
                # <W, C.T @ A> subject to W.T @ W = I.
                left, _, right = scipy.linalg.svd(
                    C.T @ A, full_matrices=False, lapack_driver="gesdd"
                )
                W = left @ right
                value, grad_A = self._objective_gradient(A, W, Q, C, grams)
                # Project the spatial-map gradient onto the tangent space of
                # the orthonormal-column constraint. Scale the larger of the
                # loading and tangent-gradient norms by ||C|| (floored at 1).
                grad_W = -(C.T @ A)
                tangent = grad_W - W @ ((W.T @ grad_W + grad_W.T @ W) / 2)
                stationarity = (
                    max(float(np.linalg.norm(grad_A)), float(np.linalg.norm(tangent)))
                    / gradient_scale
                )
                history.append(value + y_constant)
                # Require a successful inner solve, small objective change,
                # and small stationarity residual before claiming convergence.
                change = abs(previous - value) / max(1.0, abs(previous), abs(value))
                if result.success and change <= self.tol and stationarity <= self.tol:
                    converged = True
                    message = "converged"
                    break
            # Keep diagnostics for every start, including unsuccessful ones;
            # the selected start is the finite one with lowest objective.
            record = {
                "start": start,
                "objective": value + y_constant,
                "n_iter": iteration,
                "converged": converged,
                "stationarity": stationarity,
                "inner_failures": inner_failures,
                "message": message,
            }
            start_results.append(record)
            if self.verbose:
                print(
                    f"start {start}: objective={record['objective']:.6g}, stationarity={stationarity:.3g}, {message}"
                )
            if np.isfinite(value) and (best is None or value < best[0]):
                best = (value, A.copy(), W.copy(), history, record)
        if best is None:
            raise RuntimeError("all optimization starts produced nonfinite objectives")
        # Preserve the structured factorization and its additive contributions
        # separately from the coefficient matrix's singular-vector basis.
        _, A, W, history, record = best
        self.structured_loadings_ = A
        self.spatial_maps_ = W
        self.shared_coef_ = A[:, : self.shared_rank] @ W[:, : self.shared_rank].T
        self.specific_coef_ = A[:, self.shared_rank :] @ W[:, self.shared_rank :].T
        self.coef_ = self.shared_coef_ + self.specific_coef_
        # If A = U diag(s) R.T, then A W.T = U diag(s) (R.T W.T).
        # W's orthonormal columns make the latter right factor orthonormal too,
        # so the coefficient SVD needs only an SVD of the smaller A matrix.
        left, singular_values, right = scipy.linalg.svd(
            A, full_matrices=False, lapack_driver="gesdd"
        )
        self.U_, self.s_, self.Vt_ = left, singular_values, right @ W.T
        # Save the coordinate system and convergence information needed by
        # downstream factor diagnostics and cross-validation reporting.
        self.condition_scales_ = scales.copy()
        self.basis_ = basis.copy()
        self.times_ = times.copy()
        self.energy_grams_ = grams
        self.loss_history_ = history
        self.objective_ = history[-1]
        self.n_iter_ = record["n_iter"]
        self.converged_ = record["converged"]
        self.stationarity_ = record["stationarity"]
        self.message_ = record["message"]
        self.start_results_ = start_results
        return self
