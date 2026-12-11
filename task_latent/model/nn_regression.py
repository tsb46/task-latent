"""
This module implements nuclear norm (low-rank) regularization for high-dimensional
multi-output regression using proximal gradient descent with SVD soft-thresholding.
"""

import numpy as np
import scipy.linalg
from sklearn.metrics import r2_score


class NuclearNormRegressor:
    r"""Adaptive nuclear-norm regression with L2 shrinkage of the coefficients.

    With the augmented system ``X~ = [X; sqrt(lambda_l2) I]`` and
    ``Y~ = [Y; 0]``, solves

    .. math::

        \min_B \frac12\|Y-XB\|_F^2
        + \frac{\lambda_2}{2}\|B\|_F^2
        + \lambda_1\sum_i w_i\sigma_i(\tilde X B),

    where ``sigma_i(X~ B)`` are the singular values of
    ``[X B; sqrt(lambda_2) B]``. The weights are
    ``w_i = (d_1 / max(d_i, weight_epsilon * d_1)) ** gamma``, with ``d_i`` the
    singular values of the projection of ``Y~`` onto the column space of ``X~``.
    They are nondecreasing, so larger pilot modes are shrunk less.

    The augmented fit has a closed-form adaptive SVD soft-thresholding solution
    (Chen, Dong & Chan, 2013). Because the penalty acts on the stacked matrix,
    its spectrum differs from that of ``X B`` alone.

    ``s_``, ``U_`` and ``Vt_`` describe the coefficient matrix; ``prediction_s_``
    holds the thresholded singular values of ``X~ B`` and ``adaptive_weights_``
    the weights.

    Parameters
    ----------
    lambda_nuclear : float, default=1e3
        Strength of the adaptive nuclear penalty.
    lambda_l2 : float, default=10
        L2 penalty strength on the coefficient matrix ``B``.
    gamma : float, default=1
        Nonnegative adaptivity exponent; ``gamma=0`` gives uniform shrinkage.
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
        self.lambda_nuclear = lambda_nuclear
        self.lambda_l2 = lambda_l2
        self.gamma = gamma
        self.weight_epsilon = weight_epsilon
        self.rank_k = rank_k
        self.verbose = verbose

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        smoothness_matrix: np.ndarray | None = None,
    ) -> "NuclearNormRegressor":
        """Fit the adaptive model using a thin SVD of the augmented design.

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
        self : NuclearNormRegressor
            Fitted estimator.
        """
        if smoothness_matrix is not None:
            raise ValueError("smoothness_matrix must be None for NuclearNormRegressor")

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

        # Stacking sqrt(lambda_l2) * I under X folds the coefficient L2 penalty
        # into the least-squares fit.
        X_aug = np.vstack(
            [X, np.sqrt(self.lambda_l2) * np.eye(n_features, dtype=dtype)]
        )
        Ux, sx, Vtx = scipy.linalg.svd(
            X_aug, full_matrices=False, lapack_driver="gesdd"
        )
        if sx.size:
            rank_tol = sx[0] * max(X_aug.shape) * np.finfo(sx.dtype).eps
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

            # Y~ is zero below Y, so only the top T rows of Q contribute.
            projected_y = Q[:n_samples].T @ Y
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
                )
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
                    self.prediction_U_ = Q[:n_samples] @ Uy_active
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
                coef_norm_sq = float(np.sum(self.coef_.astype(np.float64) ** 2))
                nuclear_penalty = float(
                    self.lambda_nuclear
                    * np.dot(self.adaptive_weights_, self.prediction_s_)
                )
                objective = (
                    0.5 * float(np.sum(residual.astype(np.float64) ** 2))
                    + 0.5 * self.lambda_l2 * coef_norm_sq
                    + nuclear_penalty
                )
            else:
                objective = np.nan

        self.objective_ = objective
        self.loss_history_.append(objective)
        if self.verbose > 0:
            self.singular_value_history_ = [self.s_.copy()]
            print("Fitted adaptive nuclear norm regression (augmented L2).")
            print(f"  Design rank: {design_rank}")
            print(f"  Rank: {self.get_rank()}")
            print(f"  Effective rank: {self.get_effective_rank():.2f}")
            print(f"  Adaptive gamma: {self.gamma:g}")
            if self.verbose > 1:
                print(f"  Objective: {objective:.6e}")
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
