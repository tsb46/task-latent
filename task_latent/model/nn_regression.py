"""
This module implements nuclear norm (low-rank) regularization for high-dimensional
multi-output regression using proximal gradient descent with SVD soft-thresholding.
"""

import numpy as np
import scipy.linalg
from sklearn.metrics import r2_score
from sklearn.utils.extmath import randomized_svd


class NuclearNormRegressor:
    """
    Nuclear norm regularized regression with optional rank constraint.

    Solves the optimization problem:
        minimize (1/2)||Y - XB||²_F + (λ₂/2)||B||²_F + λ₁||B||_*
                 + (λ_s/2) tr(B.T @ S @ B)

    where:
        - ||·||_F is the Frobenius norm
        - ||·||_* is the nuclear norm (sum of singular values)
        - B is the coefficient matrix (shape P × V)

    The nuclear norm penalty encourages low-rank solutions by shrinking singular
    values. An optional hard rank constraint can be imposed for computational
    efficiency and interpretability.

    Parameters
    ----------
    lambda_nuclear : float
        Nuclear norm regularization parameter (λ₁). Controls rank/singular value
        shrinkage. Larger values produce lower-rank solutions. A practical default
        is 1e-3, but it should be tuned via cross-validation.

    lambda_l2 : float
        L2 (Frobenius) regularization parameter (λ₂). Provides numerical stability
        and additional coefficient shrinkage. A practical default is 10, but it should
        be tuned via cross-validation.

    lambda_smooth : float, default=0
        Temporal quadratic penalty strength. A positive value requires a
        symmetric positive-semidefinite matrix S passed to ``fit``.

    rank_k : int or None, default=None
        Hard rank constraint. If specified, forces B to have rank exactly K by
        truncating singular values beyond K. Enables use of randomized SVD for
        computational speedup when K << min(P, V). If None, uses pure nuclear
        norm regularization without hard truncation.

    max_iter : int, default=1000
        Maximum number of proximal gradient iterations.

    tol : float, default=1e-4
        Convergence tolerance. Algorithm stops when relative change in B falls
        below this threshold: ||B_new - B_old||_F / ||B_old||_F < tol.

    verbose : int, default=0
        Verbosity level. If greater than 0, prints the current iteration index. If greater than
        1, prints convergence information including objective values and singular values during optimization.

    Attributes
    ----------
    coef_ : ndarray of shape (P, V)
        Fitted coefficient matrix.

    U_ : ndarray of shape (P, K)
        Left singular vectors from final SVD decomposition.

    s_ : ndarray of shape (K,)
        Singular values from final SVD decomposition (soft-thresholded).

    Vt_ : ndarray of shape (K, V)
        Right singular vectors (transposed) from final SVD decomposition.

    n_iter_ : int
        Number of iterations performed.

    loss_history_ : list of float
        Objective function values at each iteration.

    singular_value_history_ : list of ndarray
        Singular values at each iteration (if verbose=True).

    Examples
    --------
    >>> from task_latent.model.nn_regression import NuclearNormRegressor
    >>> import numpy as np
    >>>
    >>> # Generate synthetic low-rank data
    >>> X = np.random.randn(200, 50)
    >>> B_true = np.random.randn(50, 10) @ np.random.randn(10, 100)  # rank 10
    >>> Y = X @ B_true + 0.1 * np.random.randn(200, 100)
    >>>
    >>> # Fit with rank constraint
    >>> model = NuclearNormRegressor(
    ...     lambda_nuclear=1.0,
    ...     lambda_l2=0.1,
    ...     rank_k=10,
    ...     verbose=True
    ... )
    >>> model.fit(X, Y)
    >>> Y_pred = model.predict(X)
    >>> print(f"R² score: {model.score(X, Y):.3f}")
    >>> print(f"Effective rank: {model.get_effective_rank():.1f}")

    References
    ----------
    - Parikh & Boyd (2014). "Proximal Algorithms". Foundations and Trends in Optimization.
    - Cai et al. (2010). "A singular value thresholding algorithm for matrix completion"
    """

    def __init__(
        self,
        lambda_nuclear: float = 1e3,
        lambda_l2: float = 10,
        rank_k: int | None = None,
        max_iter: int = 1000,
        tol: float = 1e-4,
        verbose: int = 0,
        lambda_smooth: float = 0.0,
    ):
        self.lambda_nuclear = lambda_nuclear
        self.lambda_l2 = lambda_l2
        self.rank_k = rank_k
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.lambda_smooth = lambda_smooth

    def _smoothness(
        self, matrix: np.ndarray | None, n_features: int
    ) -> np.ndarray | None:
        """Validate the common quadratic penalty for either solver."""
        if not np.isfinite(self.lambda_smooth) or self.lambda_smooth < 0:
            raise ValueError("lambda_smooth must be finite and nonnegative")
        if matrix is None:
            if self.lambda_smooth > 0:
                raise ValueError(
                    "smoothness_matrix is required when lambda_smooth is positive"
                )
            return None
        matrix = np.asarray(matrix)
        if np.iscomplexobj(matrix):
            raise ValueError("smoothness_matrix must be real")
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (n_features, n_features) or not np.isfinite(matrix).all():
            raise ValueError(
                "smoothness_matrix must be finite and have shape (n_features, n_features)"
            )
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise ValueError("smoothness_matrix must be symmetric")
        matrix = (matrix + matrix.T) / 2
        eigenvalues = np.linalg.eigvalsh(matrix)
        if eigenvalues[0] < -1e-10 * max(1.0, float(np.max(np.abs(eigenvalues)))):
            raise ValueError("smoothness_matrix must be positive semidefinite")
        return matrix

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        smoothness_matrix: np.ndarray | None = None,
    ) -> "NuclearNormRegressor":
        """
        Fit the nuclear norm regression model using proximal gradient descent.

        Parameters
        ----------
        X : ndarray of shape (T, P)
            Design matrix (predictors).

        Y : ndarray of shape (T, V)
            Response matrix (targets).

        smoothness_matrix : ndarray of shape (P, P), optional
            Symmetric positive-semidefinite feature penalty matrix S.

        Returns
        -------
        self : NuclearNormRegressor
            Fitted estimator.
        """
        # Input validation
        X = np.asarray(X)
        Y = np.asarray(Y)

        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError("X and Y must be 2-dimensional arrays")

        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"X and Y must have same number of samples. "
                f"Got X: {X.shape[0]}, Y: {Y.shape[0]}"
            )

        T, P = X.shape
        _, V = Y.shape

        if self.rank_k is not None and self.rank_k > min(P, V):
            raise ValueError(
                f"rank_k ({self.rank_k}) cannot exceed min(P, V) = {min(P, V)}"
            )

        # Precompute the Gram terms once so the inner loop avoids Y - X @ B.
        XtX = X.T @ X
        Xty = X.T @ Y
        XtX_reg = XtX + self.lambda_l2 * np.eye(P, dtype=X.dtype)
        penalty = self._smoothness(smoothness_matrix, P)
        if penalty is not None and self.lambda_smooth:
            XtX_reg = XtX_reg + self.lambda_smooth * penalty
            L = np.linalg.eigvalsh(XtX_reg)[-1]
        else:
            L = np.linalg.norm(X, ord=2) ** 2 + self.lambda_l2
        if not np.isfinite(L) or L <= 0:
            raise ValueError(
                "smooth objective must have a positive finite Lipschitz constant"
            )
        step_size = 1.0 / L

        # Initialize coefficient matrix with scaled least squares
        B = Xty / L

        # Track convergence
        self.loss_history_ = []
        if self.verbose > 0:
            self.singular_value_history_ = []
            print("Starting proximal gradient descent...")
            print(f"  Data: T={T}, P={P}, V={V}")
            print(f"  Lipschitz constant L: {L:.4f}")
            print(f"  Step size: {step_size:.6f}")
            print(
                f"  Rank constraint: {self.rank_k if self.rank_k else 'None (pure nuclear norm)'}"
            )
            print()

        # Proximal gradient descent
        # Initialize variables in case max_iter = 0
        iteration = 0
        B_new = B
        U = np.zeros((P, 1))
        s_new = np.zeros(1)
        Vt = np.zeros((1, V))
        objective = 0.0

        for iteration in range(self.max_iter):
            # Compute gradient of smooth part
            gradient = XtX_reg @ B - Xty

            # Gradient step
            B_tilde = B - step_size * gradient

            # Proximal step: SVD soft-thresholding
            if self.rank_k is not None and self.rank_k < 0.1 * min(P, V):
                # Use randomized SVD for efficiency when K is small
                try:
                    U, s, Vt = randomized_svd(
                        B_tilde,
                        n_components=self.rank_k,
                        n_oversamples=min(10, min(P, V) - self.rank_k),
                        random_state=None,
                    )
                except (ValueError, np.linalg.LinAlgError):
                    # Fallback to full SVD if randomized fails
                    U, s, Vt = scipy.linalg.svd(
                        B_tilde, full_matrices=False, lapack_driver="gesdd"
                    )
                    U = U[:, : self.rank_k]
                    s = s[: self.rank_k]
                    Vt = Vt[: self.rank_k, :]
            else:
                # Use full SVD (reduced form)
                U, s, Vt = scipy.linalg.svd(
                    B_tilde, full_matrices=False, lapack_driver="gesdd"
                )

            # Soft-threshold singular values
            threshold = step_size * self.lambda_nuclear
            s_new = np.maximum(s - threshold, 0)

            # Apply hard rank constraint if specified
            if self.rank_k is not None and len(s_new) > self.rank_k:
                s_new = s_new[: self.rank_k]
                U = U[:, : self.rank_k]
                Vt = Vt[: self.rank_k, :]

            # Reconstruct coefficient matrix
            B_new = U @ np.diag(s_new) @ Vt

            # Compute the objective only when we need it for diagnostics.
            if self.verbose > 1:
                residual_new = Y - X @ B_new
                data_fit = 0.5 * np.linalg.norm(residual_new, "fro") ** 2
                l2_penalty = 0.5 * self.lambda_l2 * np.linalg.norm(B_new, "fro") ** 2
                nuclear_penalty = self.lambda_nuclear * np.sum(s_new)
                smooth_penalty = (
                    0.5 * self.lambda_smooth * np.sum(B_new * (penalty @ B_new))
                    if penalty is not None and self.lambda_smooth
                    else 0.0
                )
                objective = data_fit + l2_penalty + nuclear_penalty + smooth_penalty
                self.loss_history_.append(objective)
            else:
                objective = np.nan
                self.loss_history_.append(objective)

            # Check convergence
            denominator = np.linalg.norm(B, "fro")
            if denominator < 1e-10:
                rel_change = np.linalg.norm(B_new - B, "fro")
            else:
                rel_change = np.linalg.norm(B_new - B, "fro") / denominator

            # Verbose output
            if self.verbose > 0:
                self.singular_value_history_.append(s_new.copy())

                if iteration % 10 == 0 or iteration < 5:
                    s_display = s_new[: min(20, len(s_new))]
                    s_str = ", ".join([f"{sv:.4f}" for sv in s_display])
                    if len(s_new) > 20:
                        s_str += ", ..."

                    # if self.verbose > 1, print objective and singular values; else just print iteration and rank
                    if self.verbose > 1:
                        print(
                            f"Iter {iteration:4d}: obj={objective:.6e}, "
                            f"rel_change={rel_change:.6e}, rank={np.sum(s_new > 1e-10)}"
                        )
                        print(f"           singular values: [{s_str}]")
                    else:
                        print(
                            f"Iter {iteration:4d}: rel_change={rel_change:.6e}, "
                            f"rank={np.sum(s_new > 1e-10)}"
                        )

            # Check convergence
            if rel_change < self.tol:
                if self.verbose:
                    print(f"\nConverged at iteration {iteration}")
                break

            B = B_new

        # Store final results
        self.coef_ = B_new
        self.U_ = U
        self.s_ = s_new
        self.Vt_ = Vt
        self.n_iter_ = iteration + 1

        if self.verbose:
            print("\nFinal statistics:")
            print(f"  Iterations: {self.n_iter_}")
            print(f"  Final objective: {objective:.6e}")
            print(f"  Rank: {self.get_rank()}")
            print(f"  Effective rank: {self.get_effective_rank():.2f}")
            print(f"  Top 5 singular values: {s_new[: min(5, len(s_new))]}")

        return self

    def predict(self, X: np.ndarray, reduced: bool = False) -> np.ndarray:
        """
        Predict using the fitted model.

        Parameters
        ----------
        X : ndarray of shape (T_new, P)
            New design matrix.

        reduced : bool, default=False
            If False, returns full-space predictions using coef_.
            If True, returns predictions using explicit low-rank decomposition
            (U_ @ diag(s_) @ Vt_), which may be more memory-efficient.

        Returns
        -------
        Y_pred : ndarray of shape (T_new, V)
            Predicted values.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        X = np.asarray(X)

        if X.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                f"X has {X.shape[1]} features, but model was fitted with "
                f"{self.coef_.shape[0]} features"
            )

        if reduced:
            # Explicit low-rank prediction
            return X @ (self.U_ @ np.diag(self.s_) @ self.Vt_)
        else:
            # Full-space prediction
            return X @ self.coef_

    def score(
        self, X: np.ndarray, Y: np.ndarray, multioutput: str = "uniform_average"
    ) -> float:
        """
        Compute R² score (coefficient of determination).

        Parameters
        ----------
        X : ndarray of shape (T, P)
            Design matrix.

        Y : ndarray of shape (T, V)
            True response matrix.
        multioutput : str, default="uniform_average"
            Defines how to aggregate multiple output scores. Passed directly to r2_score.
            See the documentation of sklearn.metrics.r2_score for details.

        Returns
        -------
        score : float
            R² score averaged across all outputs.
        """
        Y_pred = self.predict(X)
        return r2_score(Y, Y_pred, multioutput=multioutput)

    @staticmethod
    def _r2_raw(Y: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
        """Per-column R², matching sklearn's r2_score(force_finite=True)."""
        ss_res = np.sum((Y - Y_pred) ** 2, axis=0)
        ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
        r2 = np.zeros_like(ss_res)
        nonzero = ss_tot > 0
        r2[nonzero] = 1.0 - ss_res[nonzero] / ss_tot[nonzero]
        r2[~nonzero & (ss_res == 0)] = 1.0
        return r2

    def score_detailed(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        task_indices: np.ndarray | None = None,
        percentiles: tuple[float, ...] = (5, 25, 50, 75, 90, 95, 99),
        voxel_chunk_size: int = 20000,
    ) -> dict:
        """
        Compute R² overall, per voxel, per task, and as percentiles across voxels.

        Parameters
        ----------
        X : ndarray of shape (T, P)
            Design matrix.

        Y : ndarray of shape (T, V)
            True response matrix.

        task_indices : array-like of shape (T,) or None, default=None
            Task label for each row (time point) of X and Y. If given, R² is also
            computed separately within each task (voxel-averaged, using each task's
            own mean as the baseline).

        percentiles : tuple of float, default=(5, 25, 50, 75, 90, 95, 99)
            Percentiles (0-100) of the voxel-wise R² distribution to report.

        voxel_chunk_size : int, default=20000
            Number of voxels processed at a time; lower to reduce peak memory.

        Returns
        -------
        scores : dict
            - "r2_mean": float, mean R² across voxels (same as ``score``).
            - "r2_voxel": ndarray of shape (V,), R² for each voxel.
            - "r2_percentiles": dict mapping percentile -> R² across voxels.
            - "r2_by_task": dict mapping task label -> voxel-averaged R²
              (only if ``task_indices`` is given).
            - "r2_voxel_by_task": dict mapping task label -> ndarray of shape (V,)
              (only if ``task_indices`` is given).
        """
        Y = np.asarray(Y)
        X = np.asarray(X)
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        if task_indices is not None:
            task_indices = np.asarray(task_indices)
            if task_indices.shape != (Y.shape[0],):
                raise ValueError(
                    f"task_indices must have shape ({Y.shape[0]},), "
                    f"got {task_indices.shape}"
                )
            tasks = np.unique(task_indices)
            task_masks = {t.item(): task_indices == t for t in tasks}
        else:
            task_masks = {}

        # Voxel-chunked R² so only (T, chunk) arrays are ever materialized.
        V = Y.shape[1]
        r2_voxel = np.empty(V)
        r2_voxel_by_task = {t: np.empty(V) for t in task_masks}
        for start in range(0, V, voxel_chunk_size):
            sl = slice(start, min(start + voxel_chunk_size, V))
            Y_chunk = Y[:, sl]
            Y_pred_chunk = X @ self.coef_[:, sl]
            r2_voxel[sl] = self._r2_raw(Y_chunk, Y_pred_chunk)
            for t, mask in task_masks.items():
                r2_voxel_by_task[t][sl] = self._r2_raw(
                    Y_chunk[mask], Y_pred_chunk[mask]
                )

        scores = {
            "r2_mean": float(np.mean(r2_voxel)),
            "r2_voxel": r2_voxel,
            "r2_percentiles": {
                p: float(v)
                for p, v in zip(percentiles, np.percentile(r2_voxel, percentiles))
            },
        }

        if task_masks:
            scores["r2_by_task"] = {
                t: float(np.mean(r)) for t, r in r2_voxel_by_task.items()
            }
            scores["r2_voxel_by_task"] = r2_voxel_by_task

        return scores

    def get_rank(self, threshold: float = 1e-10) -> int:
        """
        Get the rank of the coefficient matrix.

        Parameters
        ----------
        threshold : float, default=1e-10
            Singular values below this threshold are considered zero.

        Returns
        -------
        rank : int
            Number of singular values above threshold.
        """
        if not hasattr(self, "s_"):
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        return int(np.sum(self.s_ > threshold))

    def get_effective_rank(self) -> float:
        """
        Get the effective rank (participation ratio of singular values).

        The effective rank is defined as:
            sum(s)² / sum(s²)

        where s are the singular values. This provides a continuous measure
        of rank that accounts for the distribution of singular value magnitudes.

        Returns
        -------
        effective_rank : float
            Effective rank (between 1 and actual rank).
        """
        if not hasattr(self, "s_"):
            raise RuntimeError("Model has not been fitted. Call fit() first.")

        if len(self.s_) == 0 or np.sum(self.s_) < 1e-10:
            return 0.0

        return float(np.sum(self.s_) ** 2 / np.sum(self.s_**2))


class RowSpaceNuclearNormRegressor(NuclearNormRegressor):
    """
    Nuclear norm regularized regression solved in the row space of ``X.T @ Y``.

    Solves the same problem as :class:`NuclearNormRegressor`:

        minimize (1/2)||Y - XB||²_F + (λ₂/2)||B||²_F + λ₁||B||_*
                 + (λ_s/2) tr(B.T @ S @ B)

    Why this is faster
    ------------------
    Every iterate of proximal gradient descent is built from rows of ``Xty = X.T @ Y``
    (the initialization, the gradient, and SVD soft-thresholding only ever take
    linear combinations of existing rows). So every row of B lies in the row space
    of ``Xty``, which has dimension r <= P, even though each row has V entries.

    We therefore compute, once, ``Xty = Uq @ diag(Sq) @ Qt`` where ``Qt`` is (r, V)
    with orthonormal rows, and write ``B = C @ Qt`` with C of shape (P, r).
    Multiplying by an orthonormal basis does not change the Frobenius norm or
    the singular values, so the penalties are identical in terms of C. All
    iterations are then done on C; the only (P, V) products are done once at the
    end. Per-iteration cost drops from O(P²V) to O(P³).

    The solution matches ``NuclearNormRegressor`` up to floating-point error and
    the stopping tolerance, apart from the randomized SVD shortcut, which is not
    needed here and is not used.

    Parameters, attributes, ``predict``, ``score``, ``get_rank`` and
    ``get_effective_rank`` are inherited unchanged from ``NuclearNormRegressor``.

    Additional attributes
    ---------------------
    row_basis_ : ndarray of shape (r, V)
        Orthonormal basis (Qt) of the row space of ``X.T @ Y``.

    coef_reduced_ : ndarray of shape (P, r)
        Coefficients C in row-space coordinates, so that ``coef_ = C @ row_basis_``.

    Notes
    -----
    The one-off cost is ``X.T @ Y`` (T*P*V) plus an SVD of that (P, V) matrix
    (P²V). Passing float32 arrays roughly halves memory and time for these steps.

    Examples
    --------
    >>> from task_latent.model.nn_regression_rowspace import RowSpaceNuclearNormRegressor
    >>> model = RowSpaceNuclearNormRegressor(lambda_nuclear=100, lambda_l2=1e-3, rank_k=100)
    >>> model.fit(X, Y)
    >>> Vt = model.Vt_  # (K, V), same meaning as in NuclearNormRegressor
    """

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        smoothness_matrix: np.ndarray | None = None,
    ) -> "RowSpaceNuclearNormRegressor":
        """
        Fit the model using proximal gradient descent in row-space coordinates.

        Parameters
        ----------
        X : ndarray of shape (T, P)
            Design matrix (predictors).

        Y : ndarray of shape (T, V)
            Response matrix (targets).

        smoothness_matrix : ndarray of shape (P, P), optional
            Symmetric positive-semidefinite feature penalty matrix S.

        Returns
        -------
        self : RowSpaceNuclearNormRegressor
            Fitted estimator.
        """
        # --- Input validation (same checks as the original implementation) ---
        X = np.asarray(X)
        Y = np.asarray(Y)

        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError("X and Y must be 2-dimensional arrays")

        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"X and Y must have same number of samples. "
                f"Got X: {X.shape[0]}, Y: {Y.shape[0]}"
            )

        T, P = X.shape
        _, V = Y.shape

        if self.rank_k is not None and self.rank_k > min(P, V):
            raise ValueError(
                f"rank_k ({self.rank_k}) cannot exceed min(P, V) = {min(P, V)}"
            )

        # --- Precompute Gram terms once; the loop never touches X or Y again ---
        XtX = X.T @ X  # (P, P)
        Xty = X.T @ Y  # (P, V)  <- the only large product
        XtX_reg = XtX + self.lambda_l2 * np.eye(P, dtype=XtX.dtype)
        penalty = self._smoothness(smoothness_matrix, P)
        if penalty is not None and self.lambda_smooth:
            XtX_reg = XtX_reg + self.lambda_smooth * penalty

        # Lipschitz constant of the smooth part: largest eigenvalue of XtX_reg.
        # eigvalsh on the (P, P) Gram matrix avoids an SVD of the (T, P) matrix X.
        L = np.linalg.eigvalsh(XtX_reg)[-1]
        if not np.isfinite(L) or L <= 0:
            raise ValueError(
                "smooth objective must have a positive finite Lipschitz constant"
            )
        step_size = 1.0 / L

        # --- Row-space basis: Xty = Uq @ diag(Sq) @ Qt ---
        Uq, Sq, Qt = scipy.linalg.svd(Xty, full_matrices=False, lapack_driver="gesdd")

        # Drop numerically-null directions; they carry no signal. Keep at least one.
        eps = np.finfo(Sq.dtype).eps
        r = max(1, int(np.sum(Sq > Sq[0] * max(P, V) * eps)))
        Uq, Sq, Qt = Uq[:, :r], Sq[:r], Qt[:r, :]

        # Xty expressed in row-space coordinates: Xty = Xty_red @ Qt, shape (P, r).
        Xty_red = Uq * Sq

        # Initialize C with scaled least squares (reduced version of B = Xty / L)
        C = Xty_red / L

        # --- Optional diagnostics setup ---
        self.loss_history_ = []
        if self.verbose > 0:
            self.singular_value_history_ = []
            print("Starting proximal gradient descent (row-space)...")
            print(f"  Data: T={T}, P={P}, V={V}, row-space dim r={r}")
            print(f"  Lipschitz constant L: {L:.4f}")
            print(f"  Step size: {step_size:.6f}")
            print(
                f"  Rank constraint: {self.rank_k if self.rank_k else 'None (pure nuclear norm)'}"
            )
            print()

        if self.verbose > 1:
            # Constant term of the data fit; only needed for objective printing.
            Y_sq = float(np.sum(Y.astype(np.float64) ** 2))

        # --- Proximal gradient descent on C (P x r) ---
        # Initialize variables in case max_iter = 0
        iteration = 0
        C_new = C
        U = np.zeros((P, 1))
        s_new = np.zeros(1)
        Vt = np.zeros((1, r))
        objective = 0.0

        for iteration in range(self.max_iter):
            # Gradient of the smooth part, in row-space coordinates
            gradient = XtX_reg @ C - Xty_red

            # Gradient step
            C_tilde = C - step_size * gradient

            # Proximal step: SVD soft-thresholding. C_tilde is small (P x r),
            # so a full SVD is cheap and randomized SVD is unnecessary.
            U, s, Vt = scipy.linalg.svd(
                C_tilde, full_matrices=False, lapack_driver="gesdd"
            )

            # Soft-threshold singular values
            threshold = step_size * self.lambda_nuclear
            s_new = np.maximum(s - threshold, 0)

            # Apply hard rank constraint if specified
            if self.rank_k is not None and len(s_new) > self.rank_k:
                s_new = s_new[: self.rank_k]
                U = U[:, : self.rank_k]
                Vt = Vt[: self.rank_k, :]

            # Reconstruct C; scaling columns of U avoids forming diag(s)
            C_new = (U * s_new) @ Vt

            # Objective is only computed when printing diagnostics.
            if self.verbose > 1:
                # ||Y - XB||² = ||Y||² - 2<B, Xty> + <B, XtX B>; inner products
                # with Q-rotated matrices reduce exactly to the C coordinates.
                data_fit = 0.5 * (
                    Y_sq - 2.0 * np.sum(C_new * Xty_red) + np.sum(C_new * (XtX @ C_new))  # type: ignore
                )
                l2_penalty = 0.5 * self.lambda_l2 * np.linalg.norm(C_new, "fro") ** 2
                nuclear_penalty = self.lambda_nuclear * np.sum(s_new)
                smooth_penalty = (
                    0.5 * self.lambda_smooth * np.sum(C_new * (penalty @ C_new))
                    if penalty is not None and self.lambda_smooth
                    else 0.0
                )
                objective = data_fit + l2_penalty + nuclear_penalty + smooth_penalty
                self.loss_history_.append(objective)
            else:
                objective = np.nan
                self.loss_history_.append(objective)

            # Relative change; equals the change in B because Qt has orthonormal rows
            denominator = np.linalg.norm(C, "fro")
            if denominator < 1e-10:
                rel_change = np.linalg.norm(C_new - C, "fro")
            else:
                rel_change = np.linalg.norm(C_new - C, "fro") / denominator

            # Verbose output
            if self.verbose > 0:
                self.singular_value_history_.append(s_new.copy())

                if iteration % 10 == 0 or iteration < 5:
                    s_display = s_new[: min(20, len(s_new))]
                    s_str = ", ".join([f"{sv:.4f}" for sv in s_display])
                    if len(s_new) > 20:
                        s_str += ", ..."

                    if self.verbose > 1:
                        print(
                            f"Iter {iteration:4d}: obj={objective:.6e}, "
                            f"rel_change={rel_change:.6e}, rank={np.sum(s_new > 1e-10)}"
                        )
                        print(f"           singular values: [{s_str}]")
                    else:
                        print(
                            f"Iter {iteration:4d}: rel_change={rel_change:.6e}, "
                            f"rank={np.sum(s_new > 1e-10)}"
                        )

            if rel_change < self.tol:
                if self.verbose:
                    print(f"\nConverged at iteration {iteration}")
                break

            C = C_new

        # --- Map back to voxel space (the only other (P, V)-sized products) ---
        self.row_basis_ = Qt
        self.coef_reduced_ = C_new
        self.coef_ = C_new @ Qt  # (P, V)
        self.U_ = U
        self.s_ = s_new
        self.Vt_ = Vt @ Qt  # (K, r) @ (r, V) -> (K, V)
        self.n_iter_ = iteration + 1

        if self.verbose:
            print("\nFinal statistics:")
            print(f"  Iterations: {self.n_iter_}")
            print(f"  Final objective: {objective:.6e}")
            print(f"  Rank: {self.get_rank()}")
            print(f"  Effective rank: {self.get_effective_rank():.2f}")
            print(f"  Top 5 singular values: {s_new[: min(5, len(s_new))]}")

        return self


class AdaptiveNuclearNormRegressor(NuclearNormRegressor):
    r"""Reduced-rank regression with adaptive shrinkage of fitted predictions.

    Solves the prediction-space adaptive nuclear-norm problem

    .. math::

        \min_B \frac12\|Y-XB\|_F^2
        + \frac{\lambda_2}{2}\|XB\|_F^2
        + \lambda_1\sum_i w_i\sigma_i(XB),

    where the adaptive weights are estimated from the singular values of the
    training projection of ``Y`` onto the column space of ``X``. Specifically,
    ``w_i = (d_1 / max(d_i, epsilon * d_1)) ** gamma``, where ``d_i`` are the
    projected-response singular values. The weights are nondecreasing, so larger
    pilot modes receive less shrinkage. Normalizing the weights so ``w_1=1``
    merely rescales ``lambda_nuclear`` relative to the paper's ``d_i**(-gamma)``
    convention.

    The fitted prediction matrix has a closed-form adaptive SVD solution. The
    coefficient matrix is recovered as the minimum-norm solution to ``X B = Z``;
    consequently, coefficient components in the null space of ``X`` are zero.
    ``lambda_l2`` regularizes ``XB`` (not ``B``), unlike the parent estimator.

    The public prediction, scoring, rank, and effective-rank methods are
    inherited. As in the parent class, ``s_``, ``U_``, and ``Vt_`` describe the
    coefficient matrix. ``prediction_s_`` and ``adaptive_weights_`` expose the
    fitted-prediction spectrum and the adaptive thresholds' weights.

    Parameters
    ----------
    lambda_nuclear : float, default=1e3
        Strength of the adaptive nuclear penalty.
    lambda_l2 : float, default=10
        L2 penalty strength on the fitted prediction matrix ``X @ B``.
    gamma : float, default=1
        Nonnegative power controlling adaptivity. ``gamma=0`` gives uniform
        prediction-space nuclear-norm shrinkage.
    weight_epsilon : float, default=1e-6
        Relative floor for pilot singular values, preventing unbounded weights.
    rank_k : int or None, default=None
        Optional hard upper bound on the fitted rank.
    verbose : int, default=0
        If positive, print fit summaries; if greater than one, include objective.
    """

    def __init__(
        self,
        lambda_nuclear: float = 1e3,
        lambda_l2: float = 10,
        gamma: float = 1.0,
        weight_epsilon: float = 1e-6,
        rank_k: int | None = None,
        verbose: int = 0,
    ):
        super().__init__(
            lambda_nuclear=lambda_nuclear,
            lambda_l2=lambda_l2,
            rank_k=rank_k,
            max_iter=1,
            tol=0.0,
            verbose=verbose,
            lambda_smooth=0.0,
        )
        self.gamma = gamma
        self.weight_epsilon = weight_epsilon

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        smoothness_matrix: np.ndarray | None = None,
    ) -> "AdaptiveNuclearNormRegressor":
        """Fit the adaptive prediction-space model using a thin-SVD solution.

        Parameters
        ----------
        X : ndarray of shape (T, P)
            Design matrix.
        Y : ndarray of shape (T, V)
            Response matrix.

        smoothness_matrix : ndarray of shape (P, P), optional
            Symmetric positive-semidefinite feature penalty matrix S.

        Returns
        -------
        self : AdaptiveNuclearNormRegressor
            Fitted estimator.
        """
        if smoothness_matrix is not None:
            raise ValueError(
                "smoothness_matrix must be None for AdaptiveNuclearNormRegressor"
            )

        for name, value in (
            ("lambda_nuclear", self.lambda_nuclear),
            ("lambda_l2", self.lambda_l2),
            ("gamma", self.gamma),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            not np.isfinite(self.weight_epsilon)
            or self.weight_epsilon <= 0
            or self.weight_epsilon > 1
        ):
            raise ValueError("weight_epsilon must be finite and in (0, 1]")
        if self.rank_k is not None and (
            not isinstance(self.rank_k, (int, np.integer)) or self.rank_k < 1
        ):
            raise ValueError("rank_k must be a positive integer or None")

        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError("X and Y must be 2-dimensional arrays")
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"X and Y must have same number of samples. "
                f"Got X: {X.shape[0]}, Y: {Y.shape[0]}"
            )
        if min(X.shape, default=0) == 0 or Y.shape[1] == 0:
            raise ValueError("X and Y must have nonzero samples, features, and outputs")
        if np.iscomplexobj(X) or np.iscomplexobj(Y):
            raise ValueError("X and Y must be real-valued")
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("X and Y must contain only finite values")

        dtype = np.result_type(X.dtype, Y.dtype, np.float32)
        X = np.asarray(X, dtype=dtype)
        Y = np.asarray(Y, dtype=dtype)
        n_samples, n_features = X.shape
        n_outputs = Y.shape[1]
        max_rank = min(n_features, n_outputs)
        if self.rank_k is not None and self.rank_k > max_rank:
            raise ValueError(
                f"rank_k ({self.rank_k}) cannot exceed min(P, V) = {max_rank}"
            )

        # A thin SVD gives an orthonormal basis for col(X) and the minimum-norm
        # map back to coefficients, without forming the T-by-T projection matrix.
        Ux, sx, Vtx = scipy.linalg.svd(X, full_matrices=False, lapack_driver="gesdd")
        if sx.size:
            rank_tol = sx[0] * max(X.shape) * np.finfo(sx.dtype).eps
            design_rank = int(np.sum(sx > rank_tol))
        else:
            design_rank = 0

        self.loss_history_ = []
        self.n_iter_ = 1  # Closed-form fit; retained for API compatibility.
        self.converged_ = True

        if design_rank == 0:
            self.coef_ = np.zeros((n_features, n_outputs), dtype=dtype)
            self.U_ = np.zeros((n_features, 0), dtype=dtype)
            self.s_ = np.zeros(0, dtype=dtype)
            self.Vt_ = np.zeros((0, n_outputs), dtype=dtype)
            self.pilot_s_ = np.zeros(0, dtype=dtype)
            self.adaptive_weights_ = np.zeros(0, dtype=dtype)
            self.prediction_s_ = np.zeros(0, dtype=dtype)
            self.prediction_U_ = np.zeros((n_samples, 0), dtype=dtype)
            self.prediction_Vt_ = np.zeros((0, n_outputs), dtype=dtype)
            objective = (
                0.5 * float(np.sum(Y.astype(np.float64) ** 2))
                if self.verbose > 1
                else np.nan
            )
        else:
            Q = Ux[:, :design_rank]
            design_singular_values = sx[:design_rank]
            design_vt = Vtx[:design_rank, :]

            # SVD of Q.T @ Y equals the nonzero spectrum of P_X @ Y.
            projected_y = Q.T @ Y
            Uy, pilot_s, Vty = scipy.linalg.svd(
                projected_y, full_matrices=False, lapack_driver="gesdd"
            )
            if pilot_s.size and pilot_s[0] > 0:
                pilot_tol = (
                    pilot_s[0] * max(projected_y.shape) * np.finfo(pilot_s.dtype).eps
                )
                signal_rank = int(np.sum(pilot_s > pilot_tol))
            else:
                signal_rank = 0

            pilot_s = pilot_s[:signal_rank]
            Uy = Uy[:, :signal_rank]
            Vty = Vty[:signal_rank, :]
            if self.rank_k is not None:
                signal_rank = min(signal_rank, self.rank_k)
                pilot_s = pilot_s[:signal_rank]
                Uy = Uy[:, :signal_rank]
                Vty = Vty[:signal_rank, :]

            self.pilot_s_ = pilot_s.copy()
            if signal_rank:
                relative_floor = self.weight_epsilon * pilot_s[0]
                self.adaptive_weights_ = (
                    pilot_s[0] / np.maximum(pilot_s, relative_floor)
                ) ** self.gamma
                self.prediction_s_ = np.maximum(
                    pilot_s - self.lambda_nuclear * self.adaptive_weights_, 0
                ) / (1.0 + self.lambda_l2)
                active = self.prediction_s_ > 0
                prediction_s = self.prediction_s_[active]
                Uy_active = Uy[:, active]
                Vty_active = Vty[active, :]

                if prediction_s.size:
                    # B = A diag(prediction_s) Vt. A has full column rank;
                    # QR plus a small SVD yields the exact coefficient SVD.
                    A = (design_vt.T / design_singular_values[None, :]) @ Uy_active
                    Qa, Ra = np.linalg.qr(A, mode="reduced")
                    small = Ra * prediction_s[None, :]
                    Ua, coefficient_s, Vta = scipy.linalg.svd(
                        small, full_matrices=False, lapack_driver="gesdd"
                    )
                    self.U_ = Qa @ Ua
                    self.s_ = coefficient_s
                    self.Vt_ = Vta @ Vty_active
                    self.coef_ = (self.U_ * self.s_) @ self.Vt_
                    self.prediction_U_ = Q @ Uy_active
                    self.prediction_Vt_ = Vty_active
                else:
                    self.U_ = np.zeros((n_features, 0), dtype=dtype)
                    self.s_ = np.zeros(0, dtype=dtype)
                    self.Vt_ = np.zeros((0, n_outputs), dtype=dtype)
                    self.coef_ = np.zeros((n_features, n_outputs), dtype=dtype)
                    self.prediction_U_ = np.zeros((n_samples, 0), dtype=dtype)
                    self.prediction_Vt_ = np.zeros((0, n_outputs), dtype=dtype)
            else:
                self.adaptive_weights_ = np.zeros(0, dtype=dtype)
                self.prediction_s_ = np.zeros(0, dtype=dtype)
                self.U_ = np.zeros((n_features, 0), dtype=dtype)
                self.s_ = np.zeros(0, dtype=dtype)
                self.Vt_ = np.zeros((0, n_outputs), dtype=dtype)
                self.coef_ = np.zeros((n_features, n_outputs), dtype=dtype)
                self.prediction_U_ = np.zeros((n_samples, 0), dtype=dtype)
                self.prediction_Vt_ = np.zeros((0, n_outputs), dtype=dtype)

            if self.verbose > 1:
                residual = Y - X @ self.coef_
                prediction_norm_sq = float(
                    np.sum(self.prediction_s_.astype(np.float64) ** 2)
                )
                nuclear_penalty = float(
                    self.lambda_nuclear
                    * np.dot(self.adaptive_weights_, self.prediction_s_)
                )
                objective = (
                    0.5 * float(np.sum(residual.astype(np.float64) ** 2))
                    + 0.5 * self.lambda_l2 * prediction_norm_sq
                    + nuclear_penalty
                )
            else:
                objective = np.nan

        self.objective_ = objective
        self.loss_history_.append(objective)
        if self.verbose > 0:
            self.singular_value_history_ = [self.s_.copy()]
            print("Fitted adaptive prediction-space nuclear norm regression.")
            print(f"  Design rank: {design_rank}")
            print(f"  Rank: {self.get_rank()}")
            print(f"  Effective rank: {self.get_effective_rank():.2f}")
            print(f"  Adaptive gamma: {self.gamma:g}")
            if self.verbose > 1:
                print(f"  Objective: {objective:.6e}")
        return self
