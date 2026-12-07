"""Unregularized simultaneous predictor/response PLS (XY-PLS)."""

from __future__ import annotations

import numbers

import numpy as np


class XYPLSRegressor:
    """Unregularized simultaneous predictor/response PLS regression.

    This estimator implements the independent two-pass Algorithm 2 reduction of
    Cook, Forzani, and Liu (2023).  It extracts predictor components and
    response components independently: only the block currently being reduced is
    deflated.  No nuclear norm, ridge, sparse, or smoothness penalty is applied.
    The number of retained components is the sole dimensionality control.

    Parameters
    ----------
    n_predictor_components : int, default=10
        Number of latent predictor components, ``q`` in the paper.  This controls
        compression of ``X`` and must not exceed ``min(n_features, n_samples - 1)``.
    n_response_components : int, default=10
        Number of latent response components, ``u`` in the paper.  This controls
        compression of ``Y`` independently of the predictor component count and
        must not exceed ``min(n_outputs, n_samples - 1)``.
    degeneracy_tol : float, default=1e-12
        Minimum acceptable squared score norm.  A smaller value indicates a
        numerically degenerate component and raises ``ValueError``.
    q : int or None, optional
        Deprecated compatibility alias for ``n_predictor_components``.
    u : int or None, optional
        Deprecated compatibility alias for ``n_response_components``.

    Attributes
    ----------
    W_ : ndarray of shape (n_features, n_predictor_components)
        Predictor weight matrix.
    G_ : ndarray of shape (n_outputs, n_response_components)
        Response weight matrix.
    A_ : ndarray of shape (n_predictor_components, n_response_components)
        Regression coefficients in the reduced predictor/response spaces.
    coef_ : ndarray of shape (n_features, n_outputs)
        Regression coefficients reconstructed in the original predictor/output
        space.  Equivalent to ``W_ @ A_ @ G_.T``.
    intercept_ : ndarray of shape (n_outputs,)
        Original-space intercept.
    W, G, A, B : ndarray
        Public mathematical aliases for ``W_``, ``G_``, ``A_``, and ``coef_``.
    T_, U_ : ndarray
        Original centered matrices projected into the retained latent spaces.

    Notes
    -----
    Predictor deflation uses the deflated predictor matrix and the original
    centered response matrix.  Response deflation uses the deflated response
    matrix and the original centered predictor matrix.  The opposite block is
    never deflated.  Component signs are arbitrary and do not change predictions.
    """

    def __init__(
        self,
        n_predictor_components: int = 10,
        n_response_components: int = 10,
        degeneracy_tol: float = 1e-12,
        *,
        q: int | None = None,
        u: int | None = None,
    ):
        if q is not None:
            if n_predictor_components != 10:
                raise TypeError(
                    "Specify only n_predictor_components or the q compatibility alias"
                )
            n_predictor_components = q
        if u is not None:
            if n_response_components != 10:
                raise TypeError(
                    "Specify only n_response_components or the u compatibility alias"
                )
            n_response_components = u

        self.n_predictor_components = n_predictor_components
        self.n_response_components = n_response_components
        self.degeneracy_tol = degeneracy_tol
        self.feature_labels_: list[tuple[str, str, int]] | None = None
        self.condition_scales_: dict[tuple[str, str], float] | None = None
        self.hrf_basis_: object | None = None
        self.regressor_type_: str | None = None

    @staticmethod
    def _positive_integer(name: str, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"{name} must be a positive integer")
        value = int(value)
        if value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    def fit(self, X: np.ndarray, Y: np.ndarray) -> XYPLSRegressor:
        """Fit simultaneous XY-PLS component weights and coefficients.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Real-valued predictor matrix.  Its column means are retained as
            ``X_mean_`` and subtracted before both reductions and regression.
        Y : ndarray of shape (n_samples, n_outputs)
            Real-valued response matrix.  Its column means are retained as
            ``Y_mean_`` and subtracted before both reductions and regression.

        Returns
        -------
        XYPLSRegressor
            The fitted estimator.

        Raises
        ------
        ValueError
            If dimensions, row counts, finiteness, component counts, or
            degenerate/deflated score spaces are invalid.

        Notes
        -----
        The algorithm first deflates ``X`` successively against the original
        centered ``Y``.  It then deflates ``Y`` successively against the original
        centered ``X``.  Final scores are recomputed from original centered blocks,
        ``T = Xc @ W_`` and ``U = Yc @ G_``, before least-squares reconstruction.
        """
        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError("X and Y must be two-dimensional")
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and Y must have the same number of rows")
        if X.shape[0] < 2:
            raise ValueError("X and Y must contain at least two samples")
        if np.iscomplexobj(X) or np.iscomplexobj(Y):
            raise ValueError("X and Y must be real-valued")
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("X and Y must contain finite values")

        dtype = np.dtype(np.float32)
        X = np.asarray(X, dtype=dtype)
        Y = np.asarray(Y, dtype=dtype)
        n, p = X.shape
        _, r = Y.shape
        n_predictor_components = self._positive_integer(
            "n_predictor_components", self.n_predictor_components
        )
        n_response_components = self._positive_integer(
            "n_response_components", self.n_response_components
        )
        if not np.isfinite(self.degeneracy_tol) or self.degeneracy_tol <= 0:
            raise ValueError("degeneracy_tol must be finite and positive")
        if n_predictor_components > min(p, n - 1):
            raise ValueError(
                "n_predictor_components cannot exceed "
                f"min(n_features, n_samples - 1) = {min(p, n - 1)}"
            )
        if n_response_components > min(r, n - 1):
            raise ValueError(
                "n_response_components cannot exceed "
                f"min(n_outputs, n_samples - 1) = {min(r, n - 1)}"
            )

        self.X_mean_ = X.mean(axis=0)
        self.Y_mean_ = Y.mean(axis=0)
        Xc = X - self.X_mean_

        # Predictor reduction uses X_d.T @ Yc analytically, avoiding Yc allocation.
        X_d = Xc.copy()
        weights = []
        for d in range(n_predictor_components):
            C = X_d.T @ Y
            C -= np.outer(X_d.T @ np.ones(n, dtype=dtype), self.Y_mean_)
            left, _, _ = np.linalg.svd(C, full_matrices=False)
            w = left[:, 0]
            s = X_d @ w
            denominator = float(s @ s)
            if denominator <= self.degeneracy_tol:
                raise ValueError(f"Degenerate predictor component at iteration {d + 1}")
            l = X_d.T @ s / denominator
            X_d = X_d - np.outer(s, l)
            weights.append(w)
        self.W_ = np.column_stack(weights)

        # Response reduction keeps Yd implicit as Yc minus accumulated c*h.T.
        G = []
        response_scores: list[np.ndarray] = []
        response_loadings: list[np.ndarray] = []
        ones = np.ones(n, dtype=dtype)
        for d in range(n_response_components):
            C = Y.T @ Xc
            C -= np.outer(self.Y_mean_, ones @ Xc)
            for c_previous, h_previous in zip(response_scores, response_loadings):
                C -= np.outer(h_previous, c_previous @ Xc)

            left, _, _ = np.linalg.svd(C, full_matrices=False)
            g = left[:, 0]

            c = Y @ g - ones * float(self.Y_mean_ @ g)
            for c_previous, h_previous in zip(response_scores, response_loadings):
                c -= c_previous * float(h_previous @ g)

            denominator = float(c @ c)
            if denominator <= self.degeneracy_tol:
                raise ValueError(f"Degenerate response component at iteration {d + 1}")

            h = Y.T @ c - self.Y_mean_ * float(ones @ c)
            for c_previous, h_previous in zip(response_scores, response_loadings):
                h -= h_previous * float(c_previous @ c)
            h = h / denominator

            G.append(g)
            response_scores.append(c)
            response_loadings.append(h)
        self.G_ = np.column_stack(G)

        self.T_ = Xc @ self.W_
        self.U_ = Y @ self.G_ - np.outer(ones, self.Y_mean_ @ self.G_)
        self.A_, _, self.reduced_rank_, _ = np.linalg.lstsq(
            self.T_, self.U_, rcond=None
        )
        if self.reduced_rank_ < n_predictor_components:
            raise ValueError(
                "Predictor scores are rank deficient: rank "
                f"{self.reduced_rank_} < n_predictor_components="
                f"{n_predictor_components}"
            )

        self.coef_ = self.W_ @ self.A_ @ self.G_.T
        self.intercept_ = self.Y_mean_ - self.X_mean_ @ self.coef_

        # Public names matching the mathematical specification.
        self.W = self.W_
        self.G = self.G_
        self.T = self.T_
        self.U = self.U_
        self.A = self.A_
        self.B = self.coef_
        self.intercept = self.intercept_
        self.X_scores = self.T_
        self.Y_scores = self.U_
        self.X_mean = self.X_mean_
        self.Y_mean = self.Y_mean_
        self.regression_rank = self.reduced_rank_

        self.n_iter_ = n_predictor_components + n_response_components
        self.n_predictor_components = n_predictor_components
        self.n_response_components = n_response_components

        # Compatibility aliases for the paper's q/u notation.
        self.q = n_predictor_components
        self.u = n_response_components

        self.n_features_in_ = p
        self.n_outputs_ = r
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict response values for predictor observations.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Predictor observations in the original feature space.  The fitted
            training means are already incorporated into ``intercept_``.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs)
            Predicted response matrix.

        Raises
        ------
        RuntimeError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has a different feature count.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but model was fitted with {self.n_features_in_} features"
            )
        if np.iscomplexobj(X) or not np.isfinite(X).all():
            raise ValueError("X must be real-valued and finite")
        return X @ self.coef_ + self.intercept_

    def predict_chunk(self, X: np.ndarray, voxel_slice: slice) -> np.ndarray:
        """Predict a contiguous slice of response columns.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Predictor observations in the original feature space.
        voxel_slice : slice
            Output-column slice selected from ``coef_`` and ``intercept_``.

        Returns
        -------
        ndarray of shape (n_samples, voxel_slice.size)
            Predictions for only the requested response columns.

        Notes
        -----
        This method intentionally avoids constructing the complete
        ``n_samples``-by-``n_outputs`` prediction matrix.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but model was fitted with {self.n_features_in_} features"
            )
        if np.iscomplexobj(X) or not np.isfinite(X).all():
            raise ValueError("X must be real-valued and finite")
        return X @ self.coef_[:, voxel_slice] + self.intercept_[voxel_slice]

    def score_detailed(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        task_indices: np.ndarray | None = None,
        percentiles: tuple[float, ...] = (5, 25, 50, 75, 90, 95, 99),
        voxel_chunk_size: int = 20000,
    ) -> dict:
        """Compute overall, voxelwise, percentile, and optional task R² scores.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Predictor observations used for prediction.
        Y : ndarray of shape (n_samples, n_outputs)
            Observed response matrix.
        task_indices : ndarray of shape (n_samples,), optional
            Optional task/window label for each sample.  When supplied, R² is
            recomputed separately within each label using that label's mean.
        percentiles : tuple of float, default=(5, 25, 50, 75, 90, 95, 99)
            Percentiles evaluated over voxelwise R² values.
        voxel_chunk_size : int, default=20000
            Maximum number of response columns predicted and scored at once.

        Returns
        -------
        dict
            Overall, voxelwise, percentile, and optional per-task R² arrays.
        """
        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError("X and Y must be two-dimensional")
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and Y must have the same number of rows")
        if voxel_chunk_size < 1:
            raise ValueError("voxel_chunk_size must be positive")

        r2_voxel = np.empty(Y.shape[1], dtype=float)
        if task_indices is not None:
            task_indices = np.asarray(task_indices)
            if task_indices.shape != (Y.shape[0],):
                raise ValueError(
                    f"task_indices must have shape ({Y.shape[0]},), got {task_indices.shape}"
                )
            tasks = np.unique(task_indices)
            masks = {task.item(): task_indices == task for task in tasks}
        else:
            masks = {}

        r2_by_task = {task: np.empty(Y.shape[1], dtype=float) for task in masks}
        for start in range(0, Y.shape[1], voxel_chunk_size):
            sl = slice(start, min(start + voxel_chunk_size, Y.shape[1]))
            prediction = self.predict_chunk(X, voxel_slice=sl)
            actual = Y[:, sl]
            r2_voxel[sl] = self._r2_raw(actual, prediction)
            for task, mask in masks.items():
                r2_by_task[task][sl] = self._r2_raw(actual[mask], prediction[mask])

        result = {
            "r2_mean": float(np.mean(r2_voxel)),
            "r2_voxel": r2_voxel,
            "r2_percentiles": {
                percentile: float(value)
                for percentile, value in zip(
                    percentiles, np.percentile(r2_voxel, percentiles)
                )
            },
        }
        if masks:
            result["r2_by_task"] = {
                task: float(np.mean(values)) for task, values in r2_by_task.items()
            }
            result["r2_voxel_by_task"] = r2_by_task
        return result

    @staticmethod
    def _r2_raw(Y: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
        ss_res = np.sum((Y - Y_pred) ** 2, axis=0)
        ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
        result = np.zeros_like(ss_res, dtype=float)
        nonzero = ss_tot > 0
        result[nonzero] = 1.0 - ss_res[nonzero] / ss_tot[nonzero]
        result[~nonzero & (ss_res == 0)] = 1.0
        result[~nonzero & (ss_res != 0)] = float("-inf")
        return result

    def score(self, X: np.ndarray, Y: np.ndarray) -> float:
        return float(self.score_detailed(X, Y)["r2_mean"])

    @staticmethod
    def _power_left_vector(
        matrix_product_matvec,
        dimension: int,
        dtype: np.dtype,
        max_iter: int = 100,
        tol: float = 1e-10,
    ) -> np.ndarray:
        """Estimate the leading eigenvector of A @ A.T through matrix-vector operations."""
        v = np.ones(dimension, dtype=dtype)
        v /= np.linalg.norm(v)
        for _ in range(max_iter):
            next_v = np.asarray(matrix_product_matvec(v), dtype=dtype)
            norm = float(np.linalg.norm(next_v))
            if norm <= tol:
                raise ValueError("Degenerate cross-covariance component")
            next_v /= norm
            if float(np.linalg.norm(next_v - v)) < tol:
                v = next_v
                break
            v = next_v
        return v
