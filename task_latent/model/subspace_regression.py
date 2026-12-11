"""Least squares with an unpenalized spatial subspace and ridge complement."""

from dataclasses import dataclass
from typing import Any, cast
from uuid import uuid4

import numpy as np

from .rest_pca import _positive_int, _runs


@dataclass(frozen=True, eq=False)
class ResponseProjection:
    """Store a reusable response projection for one design factorization.

    Obtain an instance with ``design.project(Y_runs, block_size=...)``. The
    projection is independent of the spatial basis, penalty, and model family,
    so it can be reused across candidates sharing the same training design.

    Parameters
    ----------
    uy : ndarray, shape (R, V)
        Snapshot of ``U.T @ Y``, where R is the retained design rank and V is
        the number of voxels. Projections produced by ``DesignSVD.project``
        are read-only and do not retain the time-by-voxel responses.
    run_lengths : tuple of int
        Frame counts of the training runs in their original order.
    n_voxels : int
        Number of columns in the response matrices.
    _design_id : str
        Identifier binding this projection to the ``DesignSVD`` that made it.

    Notes
    -----
    This is a snapshot: construct a new projection if response values or their
    run order change. The dataclass is frozen, but callers should also treat
    the contained array as immutable.
    """

    uy: np.ndarray
    run_lengths: tuple
    n_voxels: int
    _design_id: str


class DesignSVD:
    """Reusable SVD of run designs divided by fixed per-column scales.

    Parameters
    ----------
    X_runs : ndarray or sequence of ndarray
        One design ``(T, P)`` or a nonempty sequence of run designs
        ``(T_i, P)``. All runs must have the same number of columns.
    scales : array-like, shape (P,), optional
        Finite, positive column divisors. Defaults to ones, leaving the design
        unchanged. The same divisors apply to all runs in this factorization.

    Attributes
    ----------
    u_ : ndarray, shape (T_total, R)
        Retained left singular vectors of the stacked, scaled design.
    singular_values_ : ndarray, shape (R,)
        Singular values above the numerical rank threshold.
    vt_ : ndarray, shape (R, P)
        Transposed retained right singular vectors.
    scales_ : ndarray, shape (P,)
        Copy of the divisors used to scale the design.
    run_lengths_ : tuple of int
        Training-run frame counts, in concatenation order.
    n_features_ : int
        Number of design columns P.

    Raises
    ------
    ValueError
        If the run designs or scales are invalid, nonfinite, or overflow after
        scaling.

    Notes
    -----
    Pass an instance as ``X_runs`` to ``SubspaceRegressor.fit`` to reuse its
    factorization across candidates. It is a snapshot: construct a new one if
    the design, run order, or scales change. With retained rank R, stored SVD
    factors require O(T_total * R + P * R) space, excluding SVD workspace.
    """

    def __init__(self, X_runs, scales=None):
        # Validate per-run shape and column count without requiring equal run
        # lengths. Each run occupies consecutive rows in the stacked design.
        xs = _runs(X_runs, "X")
        n_features = xs[0].shape[1]
        if scales is None:
            scales = np.ones(n_features, dtype=np.float64)
        else:
            try:
                if np.iscomplexobj(scales):
                    raise ValueError("scales must be real")
                scales = np.asarray(scales, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "scales must be finite positive per-column divisors"
                ) from exc
        if (
            scales.shape != (n_features,)
            or not np.isfinite(scales).all()
            or np.any(scales <= 0)
        ):
            raise ValueError("scales must be finite positive per-column divisors")
        # Compute the factorization in float64. Scaling is columnwise: the
        # fitted parameterization uses Z = X / scales, not the raw design X.
        x = np.concatenate([np.asarray(run, dtype=np.float64) for run in xs], axis=0)
        if not np.isfinite(x).all():
            raise ValueError("X must contain only finite values")
        with np.errstate(over="ignore", invalid="ignore"):
            x /= scales
        if not np.isfinite(x).all():
            raise ValueError("scaled X exceeds float64 range")
        # Retain only numerically identifiable singular directions. Discarding
        # near-zero values implements a stable minimum-norm pseudoinverse for
        # rank-deficient designs, including an entirely zero design.
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        tolerance = np.finfo(np.float64).eps * max(x.shape) * s[0]
        keep = s > tolerance
        self.u_ = u[:, keep]
        self.singular_values_ = s[keep]
        self.vt_ = vt[keep]
        self.scales_ = scales.copy()
        self.run_lengths_ = tuple(run.shape[0] for run in xs)
        self.n_features_ = n_features
        # A cache from another SVD cannot safely be reused even when it happens
        # to have identical shapes and singular values.
        self._projection_id = uuid4().hex

    def _response_runs(self, Y_runs):
        """Validate response-run alignment against this design snapshot.

        Parameters
        ----------
        Y_runs : ndarray or sequence of ndarray
            One response matrix or ordered run matrices of shape ``(T_i, V)``.

        Returns
        -------
        list of ndarray
            Validated response arrays with a common voxel count.

        Raises
        ------
        ValueError
            If run counts, frame counts, voxel counts, or array shapes do not
            match the design. Value finiteness is checked during projection.
        """
        ys = _runs(Y_runs, "Y")
        if len(self.run_lengths_) != len(ys):
            raise ValueError("X and Y must have the same number of runs")
        if any(n != y.shape[0] for n, y in zip(self.run_lengths_, ys)):
            raise ValueError("X and Y must have matching rows in every run")
        return ys

    def _project_blocks(self, ys, block_size):
        """Yield blocks of the stacked response projection ``U.T @ Y``.

        Parameters
        ----------
        ys : sequence of ndarray
            Validated response runs in the design's original order.
        block_size : int
            Maximum number of voxel columns to process per block.

        Yields
        ------
        start, stop : int
            Half-open voxel bounds for the projected block.
        uy : ndarray, shape (R, stop - start)
            Sum of each run's contribution to the stacked ``U.T @ Y``.

        Raises
        ------
        ValueError
            If response values or the resulting projection are nonfinite.
        """
        # The SVD's U is stored as stacked run rows; offsets recover the slice
        # belonging to each response run without stacking all response data.
        offsets = np.cumsum((0,) + self.run_lengths_)
        for start in range(0, ys[0].shape[1], block_size):
            stop = min(start + block_size, ys[0].shape[1])
            uy = np.zeros((len(self.singular_values_), stop - start), dtype=np.float64)
            for i, run in enumerate(ys):
                # Matrix multiplication distributes over row concatenation:
                # U.T @ Y equals the sum of U_run.T @ Y_run over runs.
                block = np.asarray(run[:, start:stop], dtype=np.float64)
                if not np.isfinite(block).all():
                    raise ValueError("Y must contain only finite values")
                with np.errstate(over="ignore", invalid="ignore"):
                    uy += self.u_[offsets[i] : offsets[i + 1]].T @ block
            if not np.isfinite(uy).all():
                raise ValueError("response projection exceeds float64 range")
            yield start, stop, uy

    def project(self, Y_runs, block_size=2048):
        """Compute a reusable U.T @ Y snapshot, processing voxels blockwise.

        Parameters
        ----------
        Y_runs : ndarray or sequence of ndarray
            Real, finite responses ``(T_i, V)`` in this design's run order.
            Run lengths must match the design and voxel counts must agree.
        block_size : int, default=2048
            Positive maximum number of voxel columns per projection block.

        Returns
        -------
        ResponseProjection
            Read-only projection array and metadata tied to this exact SVD.

        Raises
        ------
        ValueError
            If runs are misaligned, values are nonfinite, or block_size is
            invalid. Projection overflow is also rejected.

        Notes
        -----
        Memory beyond the input is O(R * V + max_run_length * block_size),
        excluding BLAS workspaces. This method does not attach responses or
        the projection to the SVD; callers must retain the returned snapshot.
        """
        block_size = _positive_int(block_size, "block_size")
        ys = self._response_runs(Y_runs)
        n_voxels = ys[0].shape[1]
        uy = np.empty((len(self.singular_values_), n_voxels), dtype=np.float64)
        for start, stop, block in self._project_blocks(ys, block_size):
            uy[:, start:stop] = block
        # Prevent accidental mutation when this snapshot is shared by fits.
        uy.flags.writeable = False
        return ResponseProjection(uy, self.run_lengths_, n_voxels, self._projection_id)


class SubspaceRegressor:
    """Fit spatially restricted, complement-ridge, or ordinary least squares.

    Parameters
    ----------
    Q : array-like, shape (V, K)
        Finite spatial basis with orthonormal columns. An empty second
        dimension is allowed and represents an empty resting-state subspace.
        Small accepted numerical deviations are corrected by QR factorization.
    alpha : float, default=0.0
        Finite, nonnegative ridge penalty on complement coefficients in the
        scaled-design parameterization. It is ignored by ``ols`` and
        ``restricted``. A zero value makes ``regularized`` equivalent to OLS.
    model : {'regularized', 'restricted', 'ols'}, default='regularized'
        Model family. ``restricted`` sets complement coefficients to zero;
        ``ols`` leaves both spatial components unpenalized.
    block_size : int, default=2048
        Positive maximum number of voxel columns processed per block.

    Attributes
    ----------
    Q : ndarray, shape (V, K)
        Orthonormalized copy of the input spatial basis.
    coef_ : ndarray, shape (P, V)
        Full fitted coefficient matrix in raw-design units.
    coef_in_, coef_out_ : ndarray, shape (P, V)
        Coefficient matrices within the spatial subspace and its orthogonal
        complement. Their sum is ``coef_``.
    scales_ : ndarray, shape (P,)
        Per-feature divisors applied to the design during fitting.
    rank_ : int
        Numerical rank retained in the scaled-design SVD.
    singular_values_ : ndarray, shape (rank_,)
        Retained singular values of the scaled training design.

    Raises
    ------
    ValueError
        If the basis, penalty, model family, or block size is invalid.

    Notes
    -----
    Let ``Z = X / scales`` and ``P = Q @ Q.T``. The regularized model minimizes
    ``||Y - Z B||_F**2 + alpha * ||B @ (I - P)||_F**2``. The restricted
    model imposes ``B = B @ P``; OLS ignores the penalty. The objective uses
    a sum of squared errors, so the relative effect of a fixed alpha depends
    on training-set size. In a rank-deficient design, least squares uses the
    minimum-norm solution in scaled-design coordinates.

    Returned coefficients are converted to raw-design units and ``predict``
    accepts raw X. No intercept is added automatically. The implementation
    never constructs the full projector, an orthogonal-complement basis, or a
    time-by-voxel projected response. Output coefficient arrays still occupy
    O(P * V) space. A reusable ``DesignSVD`` and ``ResponseProjection`` can
    avoid repeated factorizations and response projections across candidates.
    """

    def __init__(self, Q, alpha=0.0, model="regularized", block_size=2048):
        # A V-by-zero basis is meaningful: all coefficient energy is then in
        # the complement. Reject more basis columns than spatial dimensions.
        q = np.asarray(Q)
        if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] > q.shape[0]:
            raise ValueError(
                "Q must have shape (voxels, components), with components <= voxels"
            )
        if not np.issubdtype(q.dtype, np.number) or np.iscomplexobj(q):
            raise ValueError("Q must contain real numeric values")
        q = np.asarray(q, dtype=np.float64)
        if not np.isfinite(q).all():
            raise ValueError("Q must contain only finite values")
        if not np.allclose(q.T @ q, np.eye(q.shape[1]), rtol=1e-5, atol=1e-6):
            raise ValueError("Q must have orthonormal columns")
        # Correct accepted roundoff while preserving the original span. QR's
        # sign ambiguity is adjusted using R's diagonal to keep orientation.
        if q.shape[1]:
            q, r = np.linalg.qr(q, mode="reduced")
            q *= np.where(np.diag(r) < 0, -1.0, 1.0)
        if isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha):
            raise ValueError("alpha must be a finite nonnegative number")
        try:
            # np.isscalar also accepts values that float() may reject; retain
            # the runtime conversion and its existing exception handling.
            alpha = float(cast(Any, alpha))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("alpha must be a finite nonnegative number") from exc
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite nonnegative number")
        if model not in ("regularized", "restricted", "ols"):
            raise ValueError("model must be 'regularized', 'restricted', or 'ols'")
        self.Q = q.copy()
        self.alpha = alpha
        self.model = model
        self.block_size = _positive_int(block_size, "block_size")

    def fit(self, X_runs, Y_runs, scales=None):
        """Fit spatial coefficient components using a shared design SVD.

        Parameters
        ----------
        X_runs : ndarray, sequence of ndarray, or DesignSVD
            Raw design ``(T, P)``, ordered per-run designs ``(T_i, P)``, or
            a previously constructed ``DesignSVD`` for those training runs.
        Y_runs : ndarray, sequence of ndarray, or ResponseProjection
            Aligned responses ``(T_i, V)``, or a projection snapshot created by
            the exact ``DesignSVD`` supplied as ``X_runs``. With raw responses,
            run counts, order, and frame counts must match the design.
        scales : array-like, shape (P,), optional
            Positive finite design-column divisors. Defaults to ones when a
            new design is factored. Must be omitted when ``X_runs`` is a
            ``DesignSVD``, which already fixes its scales.

        Returns
        -------
        self : SubspaceRegressor
            Fitted estimator with full, within-subspace, and complement
            coefficients in raw-design units.

        Raises
        ------
        ValueError
            If designs, scales, responses, spatial dimensions, or cached
            projections are invalid or incompatible, or contain nonfinite
            values.

        Notes
        -----
        The retained design SVD is ``Z = U @ diag(s) @ Vt``. Least squares
        uses the spectral filter ``1 / s``; ridge uses ``s / (s**2 + alpha)``.
        These filters are applied to ``U.T @ Y`` before spatial projection.
        No explicit matrix inverse or voxel-by-voxel projector is formed.
        """
        # A cached response projection is specific to its original design SVD;
        # its shape alone is not enough to prove the factors are compatible.
        if isinstance(Y_runs, ResponseProjection) and not isinstance(X_runs, DesignSVD):
            raise ValueError("a response projection requires its original DesignSVD")  # noqa: TRY004
        if isinstance(X_runs, DesignSVD):
            if scales is not None:
                raise ValueError("scales are already fixed in the cached design")
            design = X_runs
        else:
            design = DesignSVD(X_runs, scales)
        if isinstance(Y_runs, ResponseProjection):
            # Verify identity, run layout, and dimensions before using cached
            # U.T @ Y. A newly factored design has a different identifier.
            projection = Y_runs
            uy = projection.uy
            if (
                projection._design_id != design._projection_id
                or projection.run_lengths != design.run_lengths_
                or not isinstance(uy, np.ndarray)
                or uy.ndim != 2
                or isinstance(projection.n_voxels, (bool, np.bool_))
                or not isinstance(projection.n_voxels, (int, np.integer))
                or uy.shape != (len(design.singular_values_), projection.n_voxels)
                or projection.n_voxels <= 0
                or not np.issubdtype(uy.dtype, np.number)
                or np.iscomplexobj(uy)
            ):
                raise ValueError("invalid or incompatible response projection")
            n_voxels = projection.n_voxels
            ys = None
        else:
            ys = design._response_runs(Y_runs)
            n_voxels = ys[0].shape[1]
        n_features = design.n_features_
        if self.Q.shape[0] != n_voxels:
            raise ValueError("Q and Y must have the same number of voxels")
        scales = design.scales_
        s, vt = design.singular_values_, design.vt_
        # For retained nonzero singular values, the pseudoinverse applies 1/s.
        # The ridge filter is needed only for a positively penalized model;
        # alpha zero and OLS both use the same least-squares filter.
        ols_filter = 1.0 / s
        if self.model == "regularized" and self.alpha > 0:
            # Equivalent to s / (s**2 + alpha), avoiding overflow in s**2.
            ridge_filter = 1.0 / (s + self.alpha / s)
        else:
            ridge_filter = ols_filter

        # Produce full voxel-space coefficients from U.T @ Y block by block.
        # A separate ridge matrix is unnecessary for OLS and restricted fits.
        ols_coef = np.empty((n_features, n_voxels), dtype=np.float64)
        out_coef = (
            np.empty_like(ols_coef)
            if self.model == "regularized" and self.alpha > 0
            else None
        )
        if isinstance(Y_runs, ResponseProjection):
            # A cached snapshot already contains all projected voxel columns;
            # iterate over views so its blocks follow the uncached path below.
            blocks = (
                (
                    start,
                    min(start + self.block_size, n_voxels),
                    Y_runs.uy[:, start : start + self.block_size],
                )
                for start in range(0, n_voxels, self.block_size)
            )
        else:
            # Otherwise compute U.T @ Y directly from the ordered runs without
            # materializing a stacked time-by-voxel response matrix.
            blocks = design._project_blocks(ys, self.block_size)
        for start, stop, block in blocks:
            if not np.isfinite(block).all():
                raise ValueError("response projection must contain only finite values")
            ols_coef[:, start:stop] = (vt.T * ols_filter) @ block
            if out_coef is not None:
                out_coef[:, start:stop] = (vt.T * ridge_filter) @ block

        # First project each P-by-V coefficient matrix onto Q, producing only
        # P-by-K weights. The unpenalized fit supplies the within-space part;
        # the ridge fit supplies the complement when alpha is positive.
        in_weights = ols_coef @ self.Q
        if out_coef is None:
            out_coef = ols_coef
            out_weights = in_weights
        else:
            out_weights = out_coef @ self.Q
        in_coef = np.empty_like(ols_coef)
        for start in range(0, n_voxels, self.block_size):
            stop = min(start + self.block_size, n_voxels)
            # Reconstruct a voxel block of B_in = (B_ols @ Q) @ Q.T and remove
            # the matching Q component from B_ridge to obtain B_out. For a
            # restricted fit, overwrite the complement with zero instead.
            q_block = self.Q[start:stop].T
            in_coef[:, start:stop] = in_weights @ q_block
            if self.model == "restricted":
                out_coef[:, start:stop] = 0.0
            else:
                out_coef[:, start:stop] -= out_weights @ q_block

        # The fitted coefficients multiply Z = X / scales. Divide each feature
        # row by its divisor so callers can predict directly from raw X.
        in_coef /= scales[:, None]
        out_coef /= scales[:, None]
        self.coef_in_ = in_coef
        self.coef_out_ = out_coef
        self.coef_ = in_coef + out_coef
        self.scales_ = scales.copy()
        self.rank_ = len(s)
        self.singular_values_ = s.copy()
        return self

    def predict(self, X):
        """Predict responses from a raw-design matrix.

        Parameters
        ----------
        X : array-like, shape (T, P)
            Finite real design matrix in the same raw feature units and
            column order used to fit the model.

        Returns
        -------
        ndarray, shape (T, V)
            Full voxel-space predictions, ``X @ coef_``.

        Raises
        ------
        ValueError
            If the estimator is not fitted or the design is invalid,
            nonfinite, or has the wrong number of features.
        """
        if not hasattr(self, "coef_"):
            raise ValueError("fit the model before prediction")
        x = np.asarray(X)
        if x.ndim != 2 or x.shape[1] != self.coef_.shape[0]:
            raise ValueError("X must be a 2D matrix with the fitted number of columns")
        if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
            raise ValueError("X must contain real numeric values")
        x = np.asarray(x, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("X must contain only finite values")
        # coef_ is already expressed in raw-design units; do not scale X again.
        return x @ self.coef_
