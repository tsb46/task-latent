"""Per-voxel graph-fused regression of physical response curves.

For each voxel this minimizes half the summed run-wise squared residuals plus
``lambda_fusion`` times the sum of L2 curve distances over all condition pairs.
Task columns are ordered condition-major, with K consecutive *raw physical*
coefficients per condition. There are no implicit intercepts or other model
terms.

Curve distances use trapezoidal quadrature on ``times``. The upper triangular
``curve_transform_`` satisfies R.T @ R = basis.T @ W @ basis, and the solver
works in theta = R @ beta coordinates. There is no implicit normalization,
intercept, ridge in the final objective, or coupling between voxels. Optional
adaptive edge weights use a separate training-data ridge pilot.

For each voxel and complete-graph edge, let d be the pilot curve-coordinate
distance and s the median of positive finite edge distances. If no such
distance exists, all weights are one. Otherwise, normalize 1/(0.1 + d/s) by
its median across edges and clip it to [0.1, 10]. The offset, caps, and
weights are dimensionless. Pilots use only data supplied to fit and are
computed in voxel batches; neither estimator stores a full edge-by-voxel map.
"""

import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, sparse
from threadpoolctl import threadpool_limits


def _validate_adaptive_parameters(adaptive_fusion, adaptive_ridge_alpha):
    """Validate the optional pilot settings, including when it is disabled."""
    if not isinstance(adaptive_fusion, (bool, np.bool_)):
        raise ValueError("adaptive_fusion must be a boolean")  # noqa: TRY004
    if (
        isinstance(adaptive_ridge_alpha, (bool, np.bool_))
        or not isinstance(adaptive_ridge_alpha, Real)
        or not np.isfinite(float(adaptive_ridge_alpha))
        or adaptive_ridge_alpha < 0
    ):
        raise ValueError("adaptive_ridge_alpha must be a finite nonnegative number")


def _adaptive_edge_weights(u, s, vt, y, left, right, k, alpha):
    """Compute dimensionless pilot weights for one voxel batch.

    The SVD is of the stacked training design in curve coordinates. The
    ridge pilot minimizes 1/2 ||y - X theta||^2 + alpha/2 ||theta||^2;
    alpha=0 uses the numerical minimum-norm least-squares solution. For each
    voxel, scale is the median positive finite edge distance. If none exist,
    weights are one. Otherwise raw = 1/(0.1 + distance/scale), normalized
    by its per-voxel median and clipped to [0.1, 10]. The offset and caps are
    dimensionless, as are the resulting weights. Nonfinite distances get raw
    weight zero; the all-zero raw median is handled as a limiting case.
    """
    if alpha == 0:
        cutoff = (
            np.finfo(float).eps * max(u.shape[0], vt.shape[1]) * (s[0] if s.size else 0)
        )
        factors = np.zeros_like(s)
        np.divide(1.0, s, out=factors, where=s > cutoff)
    else:
        denominator = np.hypot(s, np.sqrt(alpha))
        factors = (s / denominator) / denominator
    theta = (vt.T @ (factors[:, None] * (u.T @ y))).reshape(-1, k, y.shape[1])
    with np.errstate(over="ignore", invalid="ignore"):
        distances = np.linalg.norm(theta[left] - theta[right], axis=1)
    weights = np.ones_like(distances)
    for voxel in range(y.shape[1]):
        d = distances[:, voxel]
        positive = d[np.isfinite(d) & (d > 0)]
        if positive.size == 0:
            continue
        scale = np.median(positive)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            raw = 1.0 / (0.1 + d / scale)
        raw[~np.isfinite(raw)] = 0.0
        median = np.median(raw)
        if median == 0:
            weights[:, voxel] = np.where(raw > 0, 10.0, 0.1)
        else:
            weights[:, voxel] = np.clip(raw / median, 0.1, 10.0)
    return weights


class FusedResponseRegressor:
    """Fit response curves with complete-graph fusion across conditions.

    For each voxel, the estimator minimizes the summed run-wise squared error
    plus ``lambda_fusion`` times the sum of L2 curve distances for every pair
    of conditions. Task columns are condition-major: each condition contributes
    ``K`` consecutive basis coefficients. There are no implicit intercepts,
    normalizations, ridge penalties, or couplings between voxels.

    Curve distances are integrated with trapezoidal quadrature over ``times``.
    If ``H = basis.T @ W @ basis`` and ``R`` is its upper-triangular Cholesky
    factor, then ``R.T @ R = H``. ADMM works in ``theta = R @ beta``
    coordinates, where integrated curve distances become ordinary Euclidean
    distances. Returned coefficients are converted back to physical ``beta``
    coordinates.

    ``tol`` is used as both the absolute and relative ADMM tolerance. ADMM
    convergence requires the usual primal and dual residual tests plus
    stationarity checks in numerically identifiable data-space directions.
    ``primal_residual_`` and ``dual_residual_`` contain final per-voxel L2
    residual norms. ``n_iter_`` is zero on the direct least-squares path; for a
    rank-deficient unpenalized design, that path returns the minimum-norm
    physical coefficients.

    Parameters
    ----------
    lambda_fusion : float
        Nonnegative strength of the pairwise curve-fusion penalty. Zero
        disables fusion and selects the direct least-squares path.
    basis : ndarray of shape (M, K)
        Finite real basis functions evaluated at ``times``. The basis must be
        full rank under the trapezoidal quadrature weights.
    times : array_like of shape (M,)
        Finite, strictly increasing sample times for the rows of ``basis``;
        at least two samples are required.
    rho : float, default=1.0
        Positive ADMM augmented-Lagrangian parameter.
    max_iter : int, default=1000
        Maximum number of ADMM iterations per voxel.
    tol : float, default=1e-4
        Positive absolute and relative stopping tolerance for residual and
        stationarity checks.
    voxel_batch_size : int, default=128
        Maximum number of voxels converted to floating point and optimized in
        one batch. Smaller batches reduce temporary memory use.
    n_jobs : int, default=1
        Number of voxel batches to process concurrently. Must be positive.
        Threaded execution limits BLAS to one thread per worker to avoid
        oversubscription. The default serial path does not change BLAS limits.
    adaptive_fusion : bool, default=False
        Use training-only, per-voxel ridge-pilot edge weights instead of unit
        weights. The global ``lambda_fusion`` remains unchanged.
    adaptive_ridge_alpha : float, default=1.0
        Finite nonnegative ridge strength in curve coordinates for the pilot;
        zero gives minimum-norm least squares. It does not penalize the final fit.
    verbose : int, default=0
        Nonnegative verbosity level. A positive value prints progress after
        each voxel batch.

    Attributes
    ----------
    curve_transform_ : ndarray of shape (K, K)
        Upper-triangular Cholesky factor of the trapezoidal basis Gram matrix.
        It maps physical coefficients to coordinates in which the integrated
        curve norm is Euclidean.
    coef_ : ndarray of shape (C * K, V)
        Fitted physical coefficients for ``C`` conditions and ``V`` voxels,
        ordered condition-major and then by basis function. Set by ``fit``.
    graph_edges_ : list of tuple of int
        Complete-graph condition pairs ``(i, j)`` with ``i < j``. Set by
        ``fit``.
    converged_ : ndarray of bool, shape (V,)
        Whether each voxel met all ADMM and stationarity criteria. Set by
        ``fit``.
    n_iter_ : ndarray of int, shape (V,)
        Number of ADMM iterations used per voxel; zero for direct least squares.
    primal_residual_ : ndarray of float, shape (V,)
        Final primal residual L2 norm per voxel.
    dual_residual_ : ndarray of float, shape (V,)
        Final dual residual L2 norm per voxel.
    """

    def __init__(
        self,
        lambda_fusion: float,
        basis: np.ndarray,
        times: ArrayLike,
        rho=1.0,
        max_iter=1000,
        tol=1e-4,
        voxel_batch_size=128,
        verbose=0,
        n_jobs: int = 1,
        adaptive_fusion: bool = False,
        adaptive_ridge_alpha: float = 1.0,
    ):
        """Initialize the estimator and precompute the curve metric.

        Parameters
        ----------
        lambda_fusion : float
            Nonnegative pairwise curve-fusion penalty strength.
        basis : ndarray of shape (M, K)
            Finite real basis functions sampled at ``times``.
        times : array_like of shape (M,)
            Finite, strictly increasing sample locations. Must contain at
            least two values and match the number of rows in ``basis``.
        rho : float, default=1.0
            Positive ADMM augmented-Lagrangian parameter.
        max_iter : int, default=1000
            Positive maximum number of ADMM iterations per voxel.
        tol : float, default=1e-4
            Positive tolerance used for both absolute and relative stopping
            criteria.
        voxel_batch_size : int, default=128
            Positive maximum number of voxels processed in one batch.
        verbose : int, default=0
            Nonnegative verbosity level; positive values print batch progress.
        n_jobs : int, default=1
            Positive number of voxel batches to process concurrently.
        adaptive_fusion : bool, default=False
            Enable training-only ridge-pilot edge weights.
        adaptive_ridge_alpha : float, default=1.0
            Nonnegative ridge strength for the pilot in curve coordinates.

        Raises
        ------
        ValueError
            If a scalar parameter, basis, time vector, or trapezoidal Gram
            matrix does not satisfy its required constraints.
        """
        _validate_adaptive_parameters(adaptive_fusion, adaptive_ridge_alpha)
        for name, value, allow_zero in (
            ("lambda_fusion", lambda_fusion, True),
            ("rho", rho, False),
            ("tol", tol, False),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
                or (not allow_zero and value == 0)
            ):
                raise ValueError(
                    f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number"
                )
        for name, value in (
            ("max_iter", max_iter),
            ("voxel_batch_size", voxel_batch_size),
            ("n_jobs", n_jobs),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(verbose, (bool, np.bool_))
            or not isinstance(verbose, Integral)
            or verbose < 0
        ):
            raise ValueError("verbose must be a nonnegative integer")
        basis = self._array(basis, "basis", 2)
        times = self._array(times, "times", 1)
        if times.size < 2 or basis.shape[0] != times.size or basis.shape[1] == 0:
            raise ValueError(
                "basis must have shape (M, K), K > 0, with M >= 2 matching times"
            )
        # Trapezoidal integration on a possibly nonuniform time grid is a
        # weighted sum of squared basis values. These are the per-sample
        # integration weights, with half-widths at the two endpoints.
        dt = np.diff(times)
        if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
            raise ValueError("times must be finite and strictly increasing")
        weights = np.empty(times.size)
        weights[0], weights[-1] = dt[0] / 2, dt[-1] / 2
        weights[1:-1] = (dt[:-1] + dt[1:]) / 2
        # Form a square-root-weighted basis so its ordinary Gram matrix is
        # exactly the quadrature metric H = basis.T @ W @ basis.
        weighted_basis = np.sqrt(weights)[:, None] * basis
        if (
            not np.all(np.isfinite(weighted_basis))
            or np.linalg.matrix_rank(weighted_basis) < basis.shape[1]
        ):
            raise ValueError(
                "basis has rank-deficient or non-finite trapezoidal Gram matrix H"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            h = weighted_basis.T @ weighted_basis
        if not np.all(np.isfinite(h)):
            raise ValueError("basis trapezoidal Gram matrix H must be finite")
        # Cholesky gives R with R.T @ R = H. Therefore ||basis @ beta||_W
        # equals ||R @ beta||_2, which lets the fusion proximal step use the
        # standard Euclidean group-shrinkage formula.
        try:
            transform = linalg.cholesky(h, lower=False)
        except linalg.LinAlgError as exc:
            raise ValueError(
                "basis trapezoidal Gram matrix H must be positive definite and full rank"
            ) from exc
        self.lambda_fusion = float(lambda_fusion)
        self.adaptive_fusion = bool(adaptive_fusion)
        self.adaptive_ridge_alpha = float(adaptive_ridge_alpha)
        self.basis = basis.copy()
        self.times = times.copy()
        self.rho = float(rho)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.voxel_batch_size = int(voxel_batch_size)
        self.n_jobs = int(n_jobs)
        self.verbose = int(verbose)
        self.curve_transform_ = transform

    @staticmethod
    def _array(value, name, ndim):
        """Convert input to a finite float array of the requested dimension."""
        try:
            raw = np.asarray(value)
            if raw.dtype.kind not in "iuf":
                raise ValueError("a real numeric dtype is required")
            arr = np.asarray(raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite real {ndim}D array") from exc
        if arr.ndim != ndim or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a finite real {ndim}D array")
        return arr

    @staticmethod
    def _response_array(value, name):
        """Validate numeric response shape/type without copying or casting.

        Response values are converted to float in bounded voxel batches later,
        avoiding an additional full-sized response allocation.
        """
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite real 2D array") from exc
        if arr.ndim != 2 or arr.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a finite real 2D array")
        return arr

    @staticmethod
    def _adjoint(edge_values, incidence_transpose):
        """Apply the sparse graph-incidence transpose to edge differences.

        Parameters
        ----------
        edge_values : ndarray of shape (E, K, V)
            Values on graph edges, with one ``K``-vector per edge and voxel.
        incidence_transpose : scipy.sparse.csr_matrix of shape (C, E)
            Signed node-edge incidence operator transpose.

        Returns
        -------
        ndarray of shape (C, K, V)
            Signed node-wise accumulation equivalent to multiplication by the
            transpose of the graph incidence operator.
        """
        n_conditions, n_edges = incidence_transpose.shape
        if edge_values.shape[0] != n_edges:
            raise ValueError("edge_values must match the graph edge count")
        n_basis, n_voxels = edge_values.shape[1:]
        result = incidence_transpose @ edge_values.reshape(n_edges, -1)
        return np.asarray(result).reshape(n_conditions, n_basis, n_voxels)

    def fit(
        self,
        X_runs: list[np.ndarray],
        Y_runs: list[np.ndarray],
    ):
        """Fit task-response coefficients jointly across runs.

        Each run has shape ``(T_r, C * K)`` for its task design and
        ``(T_r, V)`` for its response. Every run must use the same ordered
        condition/basis columns, including zero-filled columns for conditions
        absent from that run.

        Parameters
        ----------
        X_runs : list of ndarray
            Nonempty list of finite real task designs. Run ``r`` has shape
            ``(T_r, C * K)`` where ``K`` is the number of columns in ``basis``.
        Y_runs : list of ndarray
            Nonempty list of finite real response arrays with shape
            ``(T_r, V)``. Frame counts must match the corresponding design;
            voxel counts must match across runs. Numeric integer, single-
            precision, and double-precision arrays are accepted.

        Returns
        -------
        self : FusedResponseRegressor
            The fitted estimator. Coefficients and convergence diagnostics are
            available as fitted attributes.

        Raises
        ------
        ValueError
            If the run lists are empty or mismatched, an input is not a finite
            real array, or the run dimensions/condition columns are
            inconsistent. A failed refit clears any previously fitted results.

        Notes
        -----
        The direct path is used when fusion is disabled or there is only one
        condition. Otherwise, each voxel solves a complete-graph group-fused
        least-squares problem using ADMM. Voxels are processed independently
        and in bounded batches; ``n_jobs > 1`` enables concurrent batch workers
        with no more than ``n_jobs`` batches in flight. Rank-deficient designs
        are allowed; numerical rank and convergence checks use the design's
        SVD rather than a condition-number test on the normal equations. Set
        ``verbose >= 2`` to print removable ``FUSED_TIMING`` phase and
        per-batch timings.
        """
        # Temporary profiling instrumentation: all detailed timers and output
        # are gated by verbose >= 2 and tagged FUSED_TIMING for easy removal.
        profile_timing = self.verbose >= 2
        fit_started = perf_counter() if profile_timing else 0.0
        setup_times: dict[str, float] = {}
        stage_started = perf_counter() if profile_timing else 0.0
        # A failed refit must not leave the previous result accessible.
        for name in (
            "coef_",
            "graph_edges_",
            "converged_",
            "n_iter_",
            "primal_residual_",
            "dual_residual_",
        ):
            if hasattr(self, name):
                delattr(self, name)
        # Enforce a predictable container contract before inspecting run
        # contents; the per-run checks below then establish shared dimensions.
        if not all(isinstance(runs, list) for runs in (X_runs, Y_runs)):
            raise ValueError("X_runs and Y_runs must be lists")
        if not X_runs or len(X_runs) != len(Y_runs):
            raise ValueError("run lists must be nonempty and have equal lengths")
        xs, ys = [], []
        p = v = None
        k = self.basis.shape[1]
        for index, (x, y) in enumerate(zip(X_runs, Y_runs)):
            x = self._array(x, f"X_runs[{index}]", 2)
            y = self._response_array(y, f"Y_runs[{index}]")
            if x.shape[0] == 0 or x.shape[1] == 0 or y.shape[1] == 0:
                raise ValueError(
                    "runs must have positive frame, task-column and voxel counts"
                )
            if x.shape[0] != y.shape[0]:
                raise ValueError(f"run {index} frame counts must match")
            if x.shape[1] % k:
                raise ValueError("task columns must be a positive multiple of basis K")
            if p is not None and (x.shape[1] != p or y.shape[1] != v):
                raise ValueError("task-column and voxel counts must match across runs")
            p, v = x.shape[1], y.shape[1]
            xs.append(x)
            ys.append(y)

        assert p is not None and v is not None
        c = p // k
        e = c * (c - 1) // 2
        batch = min(v, self.voxel_batch_size)
        # Check castability/finiteness in bounded chunks before allocating the
        # graph, decompositions, or output buffers. In particular, do not
        # materialize a full-sized float64 or boolean copy of all responses.
        for index, y in enumerate(ys):
            for start in range(0, v, batch):
                with np.errstate(over="ignore", invalid="ignore"):
                    y_batch = np.asarray(y[:, start : start + batch], dtype=float)
                if not np.all(np.isfinite(y_batch)):
                    raise ValueError(f"Y_runs[{index}] must be a finite real 2D array")
                del y_batch

        if profile_timing:
            setup_times["validate_inputs"] = perf_counter() - stage_started
            stage_started = perf_counter()

        # The complete graph contains one oriented edge for every unordered
        # condition pair; edge orientation only determines the sign of its
        # difference and does not change the penalty.
        edges = [(i, j) for i in range(c) for j in range(i + 1, c)]
        left = np.array([edge[0] for edge in edges], dtype=int)
        right = np.array([edge[1] for edge in edges], dtype=int)
        if profile_timing:
            setup_times["build_graph"] = perf_counter() - stage_started
            stage_started = perf_counter()

        # With no penalty or no edges, the objective separates into ordinary
        # least squares, so there is no reason to construct the ADMM system.
        direct = self.lambda_fusion == 0 or e == 0
        if direct:
            incidence_transpose = None
        else:
            edge_indices = np.arange(e)
            incidence_transpose = sparse.csr_matrix(
                (
                    np.r_[np.ones(e), -np.ones(e)],
                    (
                        np.r_[left, right],
                        np.r_[edge_indices, edge_indices],
                    ),
                ),
                shape=(c, e),
            )
        transformed_runs = []
        original_scale = 0.0
        for x in xs:
            if direct:
                transformed = x
            else:
                # Replace each physical coefficient block beta with
                # theta = R @ beta. Thus X @ beta = (X @ R^-1) @ theta,
                # while the integrated curve penalty becomes ||theta_i -
                # theta_j||_2. The triangular solve applies R^-1 without
                # explicitly forming an inverse.
                transformed = linalg.solve_triangular(
                    self.curve_transform_.T,
                    x.reshape(-1, k).T,
                    lower=True,
                    check_finite=False,
                ).T.reshape(x.shape)
            original_scale = np.hypot(original_scale, linalg.norm(transformed))
            transformed_runs.append(transformed)
        design = np.vstack(transformed_runs)
        # Use the design SVD (not eigenvalues of X.T @ X) for numerical rank
        # and conditioning-aware data-space stationarity checks. Forming the
        # normal matrix would square the design's condition number.
        u, s, vt = linalg.svd(design, full_matrices=False, check_finite=False)
        # Scale the rank cutoff against the accumulated run-wise design norm:
        # a relative-only cutoff can promote roundoff in weak directions to
        # real signal when the design itself is very small.
        cutoff = (
            np.finfo(float).eps
            * max(design.shape)
            * max(original_scale, s[0] if s.size else 0)
        )
        rank = int(np.sum(s > cutoff))
        if rank < p:
            warnings.warn(
                f"Task design is rank deficient ({rank}/{p}); "
                "physical task coefficients may not be identifiable",
                RuntimeWarning,
                stacklevel=2,
            )
        if profile_timing:
            setup_times["transform_and_svd"] = perf_counter() - stage_started
            stage_started = perf_counter()

        solve = None
        common_u = np.empty((design.shape[0], 0))
        common_projection = np.empty((0, p))
        if not direct:
            # Fusion leaves common condition shifts unpenalized: the graph
            # Laplacian is zero on vectors shared by all conditions. Build an
            # orthonormal basis for the data-space image of that subspace so
            # stationarity in weak common-shift directions is not hidden by
            # the penalized contrast directions.
            common_design = design.reshape(-1, c, k).sum(axis=1) / np.sqrt(c)
            common_u, common_s, _ = linalg.svd(
                common_design, full_matrices=False, check_finite=False
            )
            common_cutoff = (
                np.finfo(float).eps
                * max(common_design.shape)
                * (common_s[0] if common_s.size else 0)
            )
            common_u = common_u[:, common_s > common_cutoff]
            if common_u.shape[1]:
                common_projection = common_u.T @ design
            # D.T @ D for the complete graph is L kron I_K, where L has C on
            # its diagonal and -1 off diagonal. Adding rho times this term is
            # the fixed linear system for every ADMM coefficient update.
            gram = design.T @ design
            laplacian = c * np.eye(c) - np.ones((c, c))
            system = gram + self.rho * np.kron(laplacian, np.eye(k))
            eigvals = linalg.eigvalsh(system, check_finite=False)
            system_cutoff = np.finfo(float).eps * p * max(abs(eigvals[-1]), 0.0)
            # Prefer Cholesky when the system is numerically positive definite;
            # otherwise use a symmetric pseudoinverse, never an added ridge.
            if eigvals[0] > system_cutoff:
                try:
                    factor = linalg.cho_factor(system, lower=True, check_finite=False)
                    solve = lambda b: linalg.cho_solve(factor, b, check_finite=False)
                except linalg.LinAlgError:
                    pass
            if solve is None:
                warnings.warn(
                    "ADMM system is singular or numerically rank deficient; using a pseudoinverse "
                    "without ridge regularization",
                    RuntimeWarning,
                    stacklevel=2,
                )
                inverse = linalg.pinvh(system, check_finite=False)
                solve = lambda b: inverse @ b
        if profile_timing:
            setup_times["system_factorization"] = perf_counter() - stage_started
            print(
                "FUSED_TIMING setup "
                f"T={design.shape[0]} C={c} K={k} P={p} E={e} V={v} "
                f"batch={batch} direct={direct} "
                f"validate={setup_times['validate_inputs']:.3f}s "
                f"graph={setup_times['build_graph']:.3f}s "
                f"transform_svd={setup_times['transform_and_svd']:.3f}s "
                f"system={setup_times['system_factorization']:.3f}s"
            )

        # Retain only numerically identifiable singular directions for the
        # voxelwise optimality checks that follow.
        data_u, data_s, data_vt = u[:, :rank], s[:rank], vt[:rank]

        coef = np.empty((p, v))
        converged = np.zeros(v, dtype=bool)
        iterations = np.zeros(v, dtype=int)
        primal = np.zeros(v)
        dual = np.zeros(v)

        # Estimate peak temporary memory for simultaneously active batches.
        # This is intentionally conservative and excludes the shared setup
        # matrices and final result arrays.
        n_batches = int(np.ceil(v / batch))
        active_workers = min(self.n_jobs, n_batches)
        if direct:
            worker_elements = batch * (2 * design.shape[0] + 3 * p)
        else:
            worker_elements = batch * (2 * design.shape[0] + 8 * p + 12 * e * k)
        estimated_temp_bytes = (
            active_workers * worker_elements * np.dtype(float).itemsize
        )
        if estimated_temp_bytes >= 1 << 30:
            warnings.warn(
                "Estimated voxel-batch temporary memory is "
                f"{estimated_temp_bytes / (1024**3):.1f} GiB across "
                f"{active_workers} active worker(s) (n_jobs={self.n_jobs}); "
                "reduce voxel_batch_size or n_jobs to lower peak memory",
                RuntimeWarning,
                stacklevel=2,
            )

        def fit_batch(start):
            """Fit one independent voxel slice and return results, never mutating shared state."""
            batch_started = perf_counter() if profile_timing else 0.0
            batch_times = {
                "prepare_data": 0.0,
                "cross_product": 0.0,
                "direct_solve": 0.0,
                "rhs_graph": 0.0,
                "linear_solve": 0.0,
                "edge_difference": 0.0,
                "shrink_dual": 0.0,
                "residuals": 0.0,
                "stationarity": 0.0,
                "state_update": 0.0,
                "backtransform": 0.0,
            }
            batch_iterations = 0
            stop = min(start + batch, v)
            width = stop - start
            batch_converged = np.zeros(width, dtype=bool)
            batch_n_iter = np.zeros(width, dtype=int)
            batch_primal = np.zeros(width)
            batch_dual = np.zeros(width)
            phase_started = perf_counter() if profile_timing else 0.0
            y_batches = [np.asarray(y[:, start:stop], dtype=float) for y in ys]
            y_stacked = np.vstack(y_batches)
            if profile_timing:
                batch_times["prepare_data"] += perf_counter() - phase_started
            if direct:
                # SVD least squares gives the minimum-norm solution when the
                # design is rank deficient, without adding regularization.
                phase_started = perf_counter() if profile_timing else 0.0
                beta = vt[:rank].T @ ((u[:, :rank].T @ y_stacked) / s[:rank, None])
                if profile_timing:
                    batch_times["direct_solve"] += perf_counter() - phase_started
                batch_converged[:] = True
            else:
                assert solve is not None
                edge_weights = (
                    _adaptive_edge_weights(
                        u, s, vt, y_stacked, left, right, k, self.adaptive_ridge_alpha
                    )
                    if self.adaptive_fusion
                    else None
                )
                # The right-hand side X.T @ Y is shared by all ADMM iterations
                # for this batch. The remaining state is kept per voxel.
                phase_started = perf_counter() if profile_timing else 0.0
                h = design.T @ y_stacked
                if profile_timing:
                    batch_times["cross_product"] += perf_counter() - phase_started
                # Stationarity checks are only needed once ordinary ADMM
                # residuals pass. Cache their data projections lazily, then
                # reuse them on later near-converged iterations.
                data_observed = None
                common_observed = None
                theta = np.zeros((c, k, width))
                z_edge = np.zeros((e, k, width))
                scaled_dual = np.zeros_like(z_edge)
                active = np.ones(width, dtype=bool)
                for iteration in range(1, self.max_iter + 1):
                    batch_iterations = iteration
                    # Freeze voxels as soon as they converge. This avoids
                    # spending work on them while the hardest voxels continue.
                    ids = np.flatnonzero(active)
                    z_old = z_edge[:, :, ids]
                    u_active = scaled_dual[:, :, ids]
                    phase_started = perf_counter() if profile_timing else 0.0
                    rhs = h[:, ids] + self.rho * self._adjoint(
                        z_old - u_active, incidence_transpose
                    ).reshape(p, -1)
                    if profile_timing:
                        batch_times["rhs_graph"] += perf_counter() - phase_started
                    # ADMM theta update: solve the quadratic data-fit plus
                    # augmented graph penalty for the currently active voxels.
                    phase_started = perf_counter() if profile_timing else 0.0
                    th = solve(rhs).reshape(c, k, -1)
                    if profile_timing:
                        batch_times["linear_solve"] += perf_counter() - phase_started
                    phase_started = perf_counter() if profile_timing else 0.0
                    diff = th[left] - th[right]
                    a = diff + u_active
                    # Proximal operator for lambda * sum_e ||z_e||_2:
                    # shrink every edge's K-vector toward zero as a group.
                    norms = np.linalg.norm(a, axis=1)
                    if profile_timing:
                        batch_times["edge_difference"] += perf_counter() - phase_started
                    phase_started = perf_counter() if profile_timing else 0.0
                    threshold = self.lambda_fusion / self.rho
                    if edge_weights is not None:
                        threshold = threshold * edge_weights[:, ids]
                    shrink = np.zeros_like(norms)
                    above = norms > threshold
                    np.divide(threshold, norms, out=shrink, where=above)
                    shrink[above] = 1.0 - shrink[above]
                    z_new = a * shrink[:, None, :]
                    # Scaled dual ascent enforces diff = z at convergence.
                    u_new = u_active + diff - z_new
                    if profile_timing:
                        batch_times["shrink_dual"] += perf_counter() - phase_started
                    # Standard ADMM primal/dual residuals and scale-aware
                    # stopping thresholds are computed independently per voxel.
                    phase_started = perf_counter() if profile_timing else 0.0
                    r = np.linalg.norm((diff - z_new).reshape(e * k, -1), axis=0)
                    d = self.rho * np.linalg.norm(
                        self._adjoint(z_new - z_old, incidence_transpose).reshape(
                            p, -1
                        ),
                        axis=0,
                    )
                    eps_pri = np.sqrt(e * k) * self.tol + self.tol * np.maximum(
                        np.linalg.norm(diff.reshape(e * k, -1), axis=0),
                        np.linalg.norm(z_new.reshape(e * k, -1), axis=0),
                    )
                    eps_dual = np.sqrt(
                        p
                    ) * self.tol + self.tol * self.rho * np.linalg.norm(
                        self._adjoint(u_new, incidence_transpose).reshape(p, -1),
                        axis=0,
                    )
                    if profile_timing:
                        batch_times["residuals"] += perf_counter() - phase_started
                    phase_started = perf_counter() if profile_timing else 0.0
                    done = (r <= eps_pri) & (d <= eps_dual)
                    if np.any(done) and common_u.shape[1]:
                        # The graph penalty cannot regularize common condition
                        # shifts. Verify the least-squares normal equation in
                        # that unpenalized data-space subspace separately.
                        candidates = np.flatnonzero(done)
                        theta_candidates = th.reshape(p, -1)[:, candidates]
                        if common_observed is None:
                            common_observed = common_u.T @ y_stacked
                        fitted_common = common_projection @ theta_candidates
                        observed_common = common_observed[:, ids[candidates]]
                        common_error = np.abs(fitted_common - observed_common)
                        common_scale = np.abs(observed_common)
                        fitted_norm = np.linalg.norm(
                            s[:, None] * (vt @ theta_candidates), axis=0
                        )
                        observed_norm = np.linalg.norm(
                            y_stacked[:, ids[candidates]], axis=0
                        )
                        roundoff = (
                            32
                            * np.finfo(float).eps
                            * max(design.shape)
                            * (observed_norm + fitted_norm)
                        )
                        done[candidates] &= np.all(
                            np.isfinite(common_error)
                            & np.isfinite(common_scale)
                            & np.isfinite(roundoff[None, :])
                            & (
                                common_error
                                <= self.tol * common_scale + roundoff[None, :]
                            ),
                            axis=0,
                        )
                    if np.any(done) and data_s.size:
                        # Check first-order optimality in every retained SVD
                        # direction. Dividing by each singular value makes a
                        # weak but identifiable direction visible instead of
                        # allowing coefficient-scale residuals to mask it.
                        candidates = np.flatnonzero(done)
                        theta_candidates = th.reshape(p, -1)[:, candidates]
                        if data_observed is None:
                            data_observed = data_u.T @ y_stacked
                        penalty = self.rho * self._adjoint(
                            u_new[:, :, candidates], incidence_transpose
                        ).reshape(p, -1)
                        # For X = U S V.T, divide the stationarity equation
                        # X.T @ (X theta - y) + D.T @ dual = 0 by each
                        # retained singular value. This exposes weak data
                        # directions that an absolute coefficient-space ADMM
                        # residual can hide. Tolerances are per direction and
                        # voxel, with a data-space floating-point allowance.
                        penalty_scaled = (data_vt @ penalty) / data_s[:, None]
                        # design = U @ diag(s) @ Vt. Use the compact identity
                        # U.T @ (design @ theta) = diag(s) @ Vt @ theta
                        # rather than multiplying through the tall design.
                        fitted_scaled = data_s[:, None] * (data_vt @ theta_candidates)
                        observed_scaled = data_observed[:, ids[candidates]]
                        error = np.abs(fitted_scaled - observed_scaled + penalty_scaled)
                        scale = (
                            np.abs(fitted_scaled)
                            + np.abs(observed_scaled)
                            + np.abs(penalty_scaled)
                        )
                        fitted_norm = np.linalg.norm(
                            s[:, None] * (vt @ theta_candidates), axis=0
                        )
                        observed_norm = np.linalg.norm(
                            y_stacked[:, ids[candidates]], axis=0
                        )
                        roundoff = (
                            32
                            * np.finfo(float).eps
                            * max(design.shape)
                            * (observed_norm + fitted_norm)[None, :]
                        )
                        done[candidates] &= np.all(
                            np.isfinite(error)
                            & np.isfinite(scale)
                            & np.isfinite(roundoff)
                            & (error <= self.tol * scale + roundoff),
                            axis=0,
                        )
                    if profile_timing:
                        batch_times["stationarity"] += perf_counter() - phase_started
                    phase_started = perf_counter() if profile_timing else 0.0
                    theta[:, :, ids] = th
                    z_edge[:, :, ids] = z_new
                    scaled_dual[:, :, ids] = u_new
                    batch_primal[ids] = r
                    batch_dual[ids] = d
                    batch_n_iter[ids] = iteration
                    batch_converged[ids[done]] = True
                    active[ids[done]] = False
                    if profile_timing:
                        batch_times["state_update"] += perf_counter() - phase_started
                    if not np.any(active):
                        break
                # Convert theta back to the physical basis coefficients
                # beta = R^-1 theta, preserving condition-major output order.
                phase_started = perf_counter() if profile_timing else 0.0
                beta = (
                    linalg.solve_triangular(
                        self.curve_transform_,
                        theta.reshape(c, k, width).transpose(1, 0, 2).reshape(k, -1),
                        lower=False,
                        check_finite=False,
                    )
                    .reshape(k, c, width)
                    .transpose(1, 0, 2)
                    .reshape(p, width)
                )
                if profile_timing:
                    batch_times["backtransform"] += perf_counter() - phase_started
            return (
                start,
                stop,
                beta,
                batch_converged,
                batch_n_iter,
                batch_primal,
                batch_dual,
                batch_times,
                batch_iterations,
                perf_counter() - batch_started if profile_timing else 0.0,
            )

        def store_batch(result):
            """Commit a completed batch on the calling thread in voxel order."""
            (
                start,
                stop,
                beta,
                batch_converged,
                batch_n_iter,
                batch_primal,
                batch_dual,
                batch_times,
                batch_iterations,
                elapsed,
            ) = result
            width = stop - start
            coef[:, start:stop] = beta
            converged[start:stop] = batch_converged
            iterations[start:stop] = batch_n_iter
            primal[start:stop] = batch_primal
            dual[start:stop] = batch_dual
            if self.verbose:
                print(f"Fused regression: fitted voxels {start}:{stop} of {v}")
            if profile_timing:
                per_iter = {
                    name: value / batch_iterations if batch_iterations else 0.0
                    for name, value in batch_times.items()
                }
                print(
                    "FUSED_TIMING batch "
                    f"voxels={start}:{stop} iterations={batch_iterations} "
                    f"converged={int(converged[start:stop].sum())}/{width} "
                    f"total={elapsed:.3f}s "
                    f"data={batch_times['prepare_data']:.3f}s "
                    f"XTY_or_direct={batch_times['cross_product'] + batch_times['direct_solve']:.3f}s "
                    f"rhs_graph={batch_times['rhs_graph']:.3f}s "
                    f"solve={batch_times['linear_solve']:.3f}s "
                    f"edge_diff={batch_times['edge_difference']:.3f}s "
                    f"shrink_dual={batch_times['shrink_dual']:.3f}s "
                    f"residuals={batch_times['residuals']:.3f}s "
                    f"stationarity={batch_times['stationarity']:.3f}s "
                    f"state={batch_times['state_update']:.3f}s "
                    f"backtransform={batch_times['backtransform']:.3f}s "
                    "avg_outer_iter="
                    f"rhs:{per_iter['rhs_graph']:.4f}s,"
                    f"solve:{per_iter['linear_solve']:.4f}s,"
                    f"edge:{per_iter['edge_difference'] + per_iter['shrink_dual']:.4f}s,"
                    f"checks:{per_iter['residuals'] + per_iter['stationarity']:.4f}s"
                )

        starts = iter(range(0, v, batch))
        if self.n_jobs == 1:
            for start in starts:
                store_batch(fit_batch(start))
        else:
            with (
                threadpool_limits(limits=1),
                ThreadPoolExecutor(max_workers=active_workers) as executor,
            ):
                pending = {}
                completed = {}
                next_to_commit = 0
                try:
                    for _ in range(active_workers):
                        start = next(starts, None)
                        if start is None:
                            break
                        pending[start] = executor.submit(fit_batch, start)
                    while pending or completed:
                        if pending:
                            done, not_done = wait(
                                pending.values(), return_when=FIRST_COMPLETED
                            )
                            completed_futures = sorted(
                                (start, future)
                                for start, future in pending.items()
                                if future in done
                            )
                            for start, future in completed_futures:
                                del pending[start]
                                completed[start] = future.result()
                            completed_futures.clear()
                            done.clear()
                            not_done.clear()
                            future = None
                            del completed_futures, done, not_done
                        while next_to_commit in completed:
                            result = completed.pop(next_to_commit)
                            store_batch(result)
                            del result
                            next_to_commit += batch
                        while len(pending) + len(completed) < active_workers:
                            next_start = next(starts, None)
                            if next_start is None:
                                break
                            pending[next_start] = executor.submit(fit_batch, next_start)
                except BaseException:
                    for future in pending.values():
                        future.cancel()
                    completed.clear()
                    raise

        # Publish results only after every batch has completed, so callers
        # never observe partially populated fitted attributes.
        if not np.all(converged):
            warnings.warn(
                f"ADMM did not converge for {np.count_nonzero(~converged)} of {v} voxels "
                f"within {self.max_iter} iterations",
                RuntimeWarning,
                stacklevel=2,
            )
        self.coef_ = coef
        self.graph_edges_ = edges
        self.converged_ = converged
        self.n_iter_ = iterations
        self.primal_residual_ = primal
        self.dual_residual_ = dual
        if profile_timing:
            print(
                "FUSED_TIMING total "
                f"elapsed={perf_counter() - fit_started:.3f}s "
                f"setup={sum(setup_times.values()):.3f}s "
                f"batches={int(np.ceil(v / batch))}"
            )
        return self

    def _prediction_inputs(self, X, voxel_slice):
        """Validate prediction design and return its voxel selection."""
        if not hasattr(self, "coef_"):
            raise ValueError("fit must be called before prediction")
        x = self._array(X, "X", 2)
        if x.shape[1] != self.coef_.shape[0]:
            raise ValueError("X task-column count must match the fitted design")
        if voxel_slice is not None and not isinstance(voxel_slice, slice):
            raise ValueError("voxel_slice must be a slice or None")
        if voxel_slice is not None and voxel_slice.step == 0:
            raise ValueError("voxel_slice step cannot be zero")
        return x, voxel_slice if voxel_slice is not None else slice(None)

    def predict(self, X, voxel_slice=None):
        """Predict task responses for all or a selected subset of voxels.

        Parameters
        ----------
        X : array_like of shape (n_samples, C * K)
            Finite real task design with the same ordered task columns used
            during fitting.
        voxel_slice : slice or None, default=None
            Slice selecting fitted voxels. ``None`` selects all voxels.

        Returns
        -------
        ndarray of shape (n_samples, n_selected_voxels)
            Predicted responses ``X @ coef_``.

        Raises
        ------
        ValueError
            If the estimator is not fitted, ``X`` is invalid, or the task
            column count or voxel selection is incompatible.
        """
        x, selection = self._prediction_inputs(X, voxel_slice)
        return x @ self.coef_[:, selection]

    def score_detailed(
        self,
        X,
        Y,
        task_indices=None,
        percentiles=(5, 25, 50, 75, 90, 95, 99),
        voxel_chunk_size=20000,
    ):
        """Compute voxelwise R² and summary statistics.

        Constant targets use a finite convention: R² is 1 for a perfect
        prediction and 0 otherwise. At least two samples are required for the
        overall score and for each task group.

        Parameters
        ----------
        X : array_like of shape (n_samples, C * K)
            Finite real task design in the fitted column order.
        Y : array_like of shape (n_samples, V)
            Finite real observed responses for all fitted voxels.
        task_indices : array_like of shape (n_samples,), optional
            Task/group label for each sample. When provided, separate R²
            summaries are computed for each unique label.
        percentiles : sequence of float, default=(5, 25, 50, 75, 90, 95, 99)
            Percentiles to compute from voxelwise overall R² values.
        voxel_chunk_size : int, default=20000
            Positive maximum number of voxel responses converted and scored
            in one chunk to limit temporary memory use.

        Returns
        -------
        scores : dict
            Always contains ``r2_mean`` (mean voxelwise R²), ``r2_voxel`` (an
            array of shape ``(V,)``), and ``r2_percentiles`` (mapping each
            requested percentile to its scalar value). If ``task_indices`` is
            provided, also contains ``r2_by_task`` (mean R² by label) and
            ``r2_voxel_by_task`` (voxelwise R² arrays by label).

        Raises
        ------
        ValueError
            If the estimator is not fitted, input dimensions are inconsistent,
            responses are non-finite, fewer than two samples are available, a
            task group has fewer than two samples, or ``voxel_chunk_size`` is
            not a positive integer.
        """
        x, _ = self._prediction_inputs(X, None)
        y = self._response_array(Y, "Y")
        if y.shape != (x.shape[0], self.coef_.shape[1]) or y.shape[0] < 2:
            raise ValueError(
                "Y must match X and fitted voxels and have at least two rows"
            )
        if (
            isinstance(voxel_chunk_size, (bool, np.bool_))
            or not isinstance(voxel_chunk_size, Integral)
            or voxel_chunk_size <= 0
        ):
            raise ValueError("voxel_chunk_size must be a positive integer")
        masks = {}
        if task_indices is not None:
            labels = np.asarray(task_indices)
            if labels.shape != (x.shape[0],):
                raise ValueError("task_indices must have one label per row")
            for label in np.unique(labels):
                mask = labels == label
                if np.count_nonzero(mask) < 2:
                    raise ValueError("each task must have at least two rows")
                masks[label.item() if isinstance(label, np.generic) else label] = mask

        # Keep the finite constant-target convention explicit rather than
        # returning NaN from a zero total sum of squares.
        def r2(actual, predicted):
            residual = np.sum((actual - predicted) ** 2, axis=0)
            total = np.sum((actual - actual.mean(axis=0)) ** 2, axis=0)
            result = np.zeros_like(residual)
            np.divide(residual, total, out=result, where=total != 0)
            result[total != 0] = 1 - result[total != 0]
            result[(total == 0) & (residual == 0)] = 1
            return result

        voxel_scores = np.empty(y.shape[1])
        task_scores = {label: np.empty(y.shape[1]) for label in masks}
        # Score one voxel chunk at a time: the output is only O(V), while
        # predicted/observed temporaries are bounded by chunk_size.
        for start in range(0, y.shape[1], voxel_chunk_size):
            sl = slice(start, min(start + voxel_chunk_size, y.shape[1]))
            with np.errstate(over="ignore", invalid="ignore"):
                actual = np.asarray(y[:, sl], dtype=float)
            if not np.all(np.isfinite(actual)):
                raise ValueError("Y must be a finite real 2D array")
            predicted = x @ self.coef_[:, sl]
            voxel_scores[sl] = r2(actual, predicted)
            for label, mask in masks.items():
                task_scores[label][sl] = r2(actual[mask], predicted[mask])
        scores = {
            "r2_mean": float(np.mean(voxel_scores)),
            "r2_voxel": voxel_scores,
            "r2_percentiles": {
                p: float(np.percentile(voxel_scores, p)) for p in percentiles
            },
        }
        if task_indices is not None:
            scores["r2_by_task"] = {
                label: float(np.mean(values)) for label, values in task_scores.items()
            }
            scores["r2_voxel_by_task"] = task_scores
        return scores

    def score(self, X, Y, multioutput="uniform_average"):
        """Return R² using sklearn-compatible multioutput aggregation.

        Parameters
        ----------
        X : array_like of shape (n_samples, C * K)
            Finite real task design in the fitted column order.
        Y : array_like of shape (n_samples, V)
            Finite real observed responses for all fitted voxels.
        multioutput : {"raw_values", "uniform_average", "variance_weighted"} or array_like, default="uniform_average"
            Aggregation strategy. ``"raw_values"`` returns one score per
            voxel; ``"uniform_average"`` returns their unweighted mean;
            ``"variance_weighted"`` weights by each voxel's total sum of
            squares; an array-like value supplies explicit output weights.

        Returns
        -------
        float or ndarray of shape (V,)
            Aggregated R², or per-voxel R² for ``multioutput="raw_values"``.
            If all variance weights are zero, variance-weighted mode falls
            back to the uniform mean.

        Raises
        ------
        ValueError
            If the estimator or inputs are invalid, or ``multioutput`` is an
            unsupported string.
        """
        values = self.score_detailed(X, Y, percentiles=())["r2_voxel"]
        if isinstance(multioutput, str):
            if multioutput == "raw_values":
                return values
            if multioutput == "uniform_average":
                return float(np.mean(values))
            if multioutput != "variance_weighted":
                raise ValueError("invalid multioutput")
            y = self._response_array(Y, "Y")
            # Variance weights are accumulated in chunks to avoid converting
            # the entire response matrix to float64 at once.
            weights = np.empty(y.shape[1])
            for start in range(0, y.shape[1], self.voxel_batch_size):
                sl = slice(start, min(start + self.voxel_batch_size, y.shape[1]))
                chunk = np.asarray(y[:, sl], dtype=float)
                weights[sl] = np.sum((chunk - chunk.mean(axis=0)) ** 2, axis=0)
            return (
                float(np.average(values, weights=weights))
                if np.any(weights)
                else float(np.mean(values))
            )
        return float(np.average(values, weights=multioutput))


class FusedResponseRegressorSCS:
    """Fit complete-graph fused response curves with the SCS conic solver.

    This is an independent alternative to ``FusedResponseRegressor``. For
    each voxel it minimizes half the summed run-wise squared residuals plus
    ``lambda_fusion`` times the sum of integrated L2 distances between every
    pair of condition response curves. There is no intercept, implicit
    normalization, ridge penalty, or coupling between voxels.

    The curve metric is trapezoidal quadrature on ``times``. If ``R.T @ R``
    equals ``basis.T @ W @ basis``, the solver uses ``theta = R @ beta`` and
    a second-order cone ``(t_ij, theta_i - theta_j)`` for each edge. Returned
    coefficients are in the original physical ``beta`` coordinates. SCS uses
    normal-equation data, which can lose accuracy on ill-conditioned designs.

    Parameters
    ----------
    lambda_fusion : float
        Nonnegative pairwise curve-distance penalty strength. Zero selects
        direct least squares, as does a single-condition design.
    basis : ndarray of shape (M, K)
        Finite response-basis samples with full weighted column rank.
    times : array_like of shape (M,)
        Finite, strictly increasing sample times; at least two are required.
    max_iter : int, default=1000
        Maximum number of SCS iterations per voxel.
    tol : float, default=1e-4
        SCS absolute and relative tolerances. These do not imply the same
        accuracy as the custom solver's residual and stationarity checks.
    voxel_batch_size : int, default=128
        Maximum number of voxel responses converted at once per worker.
    verbose : int, default=0
        Nonnegative verbosity; positive values print batch progress. SCS's
        own per-iteration logging is disabled.
    n_jobs : int, default=1
        Number of independent voxel workers. Each worker creates and reuses
        its own SCS workspace, increasing memory use with worker count.
        BLAS threads are limited to one for threaded fits.
    adaptive_fusion : bool, default=False
        Use training-only, per-voxel ridge-pilot edge weights instead of unit
        weights. The global ``lambda_fusion`` remains unchanged.
    adaptive_ridge_alpha : float, default=1.0
        Finite nonnegative ridge strength in curve coordinates for the pilot;
        zero gives minimum-norm least squares. It does not penalize the final fit.

    Attributes
    ----------
    curve_transform_ : ndarray of shape (K, K)
        Upper-triangular transform from physical to curve-metric coordinates.
    coef_ : ndarray of shape (C * K, V)
        Physical coefficients ordered by condition, basis, then voxel.
    graph_edges_ : list of tuple of int
        Complete-graph condition pairs in lexicographic order.
    converged_ : ndarray of bool, shape (V,)
        True only for SCS's ``solved`` status, or direct least squares. SCS
        does not perform the custom solver's extra stationarity checks.
    n_iter_ : ndarray of int, shape (V,)
        SCS iterations; zero on the direct least-squares path.
    primal_residual_, dual_residual_, duality_gap_ : ndarray of shape (V,)
        SCS conic primal residual, dual residual and gap. These are not the
        custom ADMM split residuals; they are NaN for direct least squares.
    status_ : ndarray of str, shape (V,)
        SCS status text, or ``direct least squares`` on the direct path.
    status_val_ : ndarray of int, shape (V,)
        SCS exit flags; zero is reserved here for direct least squares.
    """

    def __init__(
        self,
        lambda_fusion: float,
        basis: np.ndarray,
        times: ArrayLike,
        max_iter=1000,
        tol=1e-4,
        voxel_batch_size=128,
        verbose=0,
        n_jobs: int = 1,
        adaptive_fusion: bool = False,
        adaptive_ridge_alpha: float = 1.0,
    ):
        """Validate settings and construct the response-curve metric.

        Parameters
        ----------
        lambda_fusion : float
            Nonnegative pairwise curve-distance penalty strength.
        basis : ndarray of shape (M, K)
            Full-rank response-basis samples.
        times : array_like of shape (M,)
            Strictly increasing response-time samples.
        max_iter : int, default=1000
            Maximum SCS iterations per voxel.
        tol : float, default=1e-4
            SCS absolute and relative tolerances.
        voxel_batch_size : int, default=128
            Maximum voxel responses converted at once per worker.
        verbose : int, default=0
            Progress verbosity; zero disables progress messages.
        n_jobs : int, default=1
            Number of independent voxel workers.
        adaptive_fusion : bool, default=False
            Enable training-only ridge-pilot edge weights.
        adaptive_ridge_alpha : float, default=1.0
            Nonnegative ridge strength for the pilot in curve coordinates.

        Raises
        ------
        ValueError
            If settings, basis, sample times, or the weighted Gram matrix are
            invalid or the basis is rank deficient.
        """
        _validate_adaptive_parameters(adaptive_fusion, adaptive_ridge_alpha)
        for name, value, allow_zero in (
            ("lambda_fusion", lambda_fusion, True),
            ("tol", tol, False),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
                or (not allow_zero and value == 0)
            ):
                raise ValueError(
                    f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}"
                )
        for name, value in (
            ("max_iter", max_iter),
            ("voxel_batch_size", voxel_batch_size),
            ("n_jobs", n_jobs),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(verbose, (bool, np.bool_))
            or not isinstance(verbose, Integral)
            or verbose < 0
        ):
            raise ValueError("verbose must be a nonnegative integer")
        basis = self._array(basis, "basis", 2)
        times = self._array(times, "times", 1)
        if times.size < 2 or basis.shape[0] != times.size or basis.shape[1] == 0:
            raise ValueError(
                "basis must have shape (M, K), K > 0, with M >= 2 matching times"
            )
        dt = np.diff(times)
        if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
            raise ValueError("times must be finite and strictly increasing")
        # The trapezoidal weights are half-widths at endpoints and the sum of
        # adjacent half-widths inside; this works for nonuniform time grids.
        weights = np.empty(times.size)
        weights[0], weights[-1] = dt[0] / 2, dt[-1] / 2
        weights[1:-1] = (dt[:-1] + dt[1:]) / 2
        weighted_basis = np.sqrt(weights)[:, None] * basis
        if (
            not np.all(np.isfinite(weighted_basis))
            or np.linalg.matrix_rank(weighted_basis) < basis.shape[1]
        ):
            raise ValueError(
                "basis has rank-deficient or non-finite trapezoidal Gram matrix H"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            h = weighted_basis.T @ weighted_basis
        if not np.all(np.isfinite(h)):
            raise ValueError("basis trapezoidal Gram matrix H must be finite")
        try:
            self.curve_transform_ = linalg.cholesky(h, lower=False)
        except linalg.LinAlgError as exc:
            raise ValueError(
                "basis trapezoidal Gram matrix H must be positive definite and full rank"
            ) from exc
        self.lambda_fusion = float(lambda_fusion)
        self.adaptive_fusion = bool(adaptive_fusion)
        self.adaptive_ridge_alpha = float(adaptive_ridge_alpha)
        self.basis = basis.copy()
        self.times = times.copy()
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.voxel_batch_size = int(voxel_batch_size)
        self.verbose = int(verbose)
        self.n_jobs = int(n_jobs)

    @staticmethod
    def _array(value, name, ndim):
        """Convert a finite real array, rejecting nonnumeric input."""
        try:
            raw = np.asarray(value)
            if raw.dtype.kind not in "iuf":
                raise ValueError("a real numeric dtype is required")
            arr = np.asarray(raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite real {ndim}D array") from exc
        if arr.ndim != ndim or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a finite real {ndim}D array")
        return arr

    @staticmethod
    def _response_array(value, name):
        """Validate response shape and type without a full floating-point copy."""
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite real 2D array") from exc
        if arr.ndim != 2 or arr.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a finite real 2D array")
        return arr

    def fit(self, X_runs: list[np.ndarray], Y_runs: list[np.ndarray]):
        """Fit independent voxelwise response curves across all runs.

        Parameters
        ----------
        X_runs : list of ndarray
            Aligned run designs of shape (frames, C * K), ordered by
            condition and basis. Missing conditions must have zero columns.
        Y_runs : list of ndarray
            Responses of shape (frames, V), with the same voxels in every run.

        Returns
        -------
        self : FusedResponseRegressorSCS
            Fitted estimator, including coefficients and per-voxel status.

        Raises
        ------
        ValueError
            If runs are empty, invalid, nonfinite, or have inconsistent sizes.
        RuntimeError
            If SCS fails to return a finite solution for any voxel. A failed
            refit clears previous fitted attributes.

        Notes
        -----
        Each worker caches one conic workspace and factorization, updating the
        linear objective per voxel. Solves use cold starts, although SCS may
        retain adaptive scaling in its workspace. Inaccurate SCS solutions
        are returned but marked unconverged and trigger a warning.
        """
        # Do not expose coefficients from a previous successful fit after a
        # later validation, factorization, or worker failure.
        for name in (
            "coef_",
            "graph_edges_",
            "converged_",
            "n_iter_",
            "primal_residual_",
            "dual_residual_",
            "duality_gap_",
            "status_",
            "status_val_",
        ):
            if hasattr(self, name):
                delattr(self, name)
        if (
            not isinstance(X_runs, list)
            or not isinstance(Y_runs, list)
            or not X_runs
            or len(X_runs) != len(Y_runs)
        ):
            raise ValueError("run lists must be nonempty lists of equal length")
        xs, ys = [], []
        p = v = None
        k = self.basis.shape[1]
        for i, (x, y) in enumerate(zip(X_runs, Y_runs)):
            x = self._array(x, f"X_runs[{i}]", 2)
            y = self._response_array(y, f"Y_runs[{i}]")
            if x.shape[0] == 0 or x.shape[1] == 0 or y.shape[1] == 0:
                raise ValueError(
                    "runs must have positive frame, task-column and voxel counts"
                )
            if x.shape[0] != y.shape[0]:
                raise ValueError(f"run {i} frame counts must match")
            if x.shape[1] % k:
                raise ValueError("task columns must be a positive multiple of basis K")
            if p is not None and (x.shape[1] != p or y.shape[1] != v):
                raise ValueError("task-column and voxel counts must match across runs")
            p, v = x.shape[1], y.shape[1]
            xs.append(x)
            ys.append(y)
        assert p is not None and v is not None
        c = p // k
        batch = min(v, self.voxel_batch_size)
        # Validate in chunks before building solver matrices, avoiding a full
        # float64 response or boolean finiteness copy of all voxels.
        for i, y in enumerate(ys):
            for start in range(0, v, batch):
                with np.errstate(over="ignore", invalid="ignore"):
                    chunk = np.asarray(y[:, start : start + batch], dtype=float)
                if not np.all(np.isfinite(chunk)):
                    raise ValueError(f"Y_runs[{i}] must be a finite real 2D array")
        edges = [(i, j) for i in range(c) for j in range(i + 1, c)]
        e = len(edges)
        direct = self.lambda_fusion == 0 or e == 0
        coef = np.empty((p, v))
        converged = np.zeros(v, dtype=bool)
        iterations = np.zeros(v, dtype=int)
        primal = np.full(v, np.nan)
        dual = np.full(v, np.nan)
        gap = np.full(v, np.nan)
        statuses = np.empty(v, dtype=object)
        status_values = np.zeros(v, dtype=int)

        if direct:
            # Use the original design for the same minimum-norm physical beta
            # as ordinary least squares, even when the design is singular.
            design = np.vstack(xs)
            u, s, vt = linalg.svd(design, full_matrices=False, check_finite=False)
            scale = 0.0
            for x in xs:
                scale = np.hypot(scale, linalg.norm(x))
            cutoff = (
                np.finfo(float).eps
                * max(design.shape)
                * max(scale, s[0] if s.size else 0)
            )
            rank = int(np.sum(s > cutoff))
            if rank < p:
                warnings.warn(
                    f"Task design is rank deficient ({rank}/{p}); physical task coefficients may not be identifiable",
                    RuntimeWarning,
                    stacklevel=2,
                )
            for start in range(0, v, batch):
                stop = min(start + batch, v)
                y = np.vstack(
                    [np.asarray(run[:, start:stop], dtype=float) for run in ys]
                )
                coef[:, start:stop] = vt[:rank].T @ (
                    (u[:, :rank].T @ y) / s[:rank, None]
                )
            converged[:] = True
            statuses[:] = "direct least squares"
        else:
            # SCS is imported only for this path, so the two estimator classes
            # remain independent and the direct path does not require SCS.
            import scs

            r = self.curve_transform_
            # In theta coordinates the loss uses X R^-1. Solve triangular
            # systems rather than explicitly computing an inverse.
            transformed = [
                linalg.solve_triangular(
                    r.T, x.reshape(-1, k).T, lower=True, check_finite=False
                ).T.reshape(x.shape)
                for x in xs
            ]
            pilot = None
            if self.adaptive_fusion:
                pilot_u, pilot_s, pilot_vt = linalg.svd(
                    np.vstack(transformed), full_matrices=False, check_finite=False
                )
                left = np.array([i for i, _ in edges], dtype=int)
                right = np.array([j for _, j in edges], dtype=int)
                pilot = (pilot_u, pilot_s, pilot_vt, left, right)
            gram = sum(x.T @ x for x in transformed)
            # SCS minimizes 1/2 z.T P z + q.T z. Its loss omits the constant
            # 1/2 ||y||², which does not affect the fitted coefficients.
            P = sparse.block_diag(
                (sparse.csc_matrix(np.triu(gram)), sparse.csc_matrix((e, e))),
                format="csc",
            )
            # Stack one cone per edge. A z + s = 0 gives the cone slack
            # s_e = (t_e, theta_i - theta_j), enforcing its norm inequality.
            rows, cols, values = [], [], []
            for edge, (i, j) in enumerate(edges):
                first = edge * (k + 1)
                rows.append(first)
                cols.append(p + edge)
                values.append(-1.0)
                for component in range(k):
                    rows.extend((first + component + 1, first + component + 1))
                    cols.extend((i * k + component, j * k + component))
                    values.extend((-1.0, 1.0))
            A = sparse.csc_matrix((values, (rows, cols)), shape=(e * (k + 1), p + e))
            b = np.zeros(e * (k + 1))
            cone = {"q": [k + 1] * e}
            workers = min(self.n_jobs, (v + batch - 1) // batch)
            # Assign separate batches to workers; each owns its SCS instance,
            # since one mutable workspace must never be solved concurrently.
            starts = list(range(0, v, batch))
            assignments = [starts[i::workers] for i in range(workers)]

            def fit_worker(worker_starts):
                solver = None
                for start in worker_starts:
                    stop = min(start + batch, v)
                    # Cross products are the only voxel-dependent loss terms.
                    # Compute a bounded batch, not a full response conversion.
                    cross = np.zeros((p, stop - start))
                    for x, y in zip(transformed, ys):
                        cross += x.T @ np.asarray(y[:, start:stop], dtype=float)
                    edge_weights = None
                    if pilot is not None:
                        pilot_u, pilot_s, pilot_vt, left, right = pilot
                        edge_weights = _adaptive_edge_weights(
                            pilot_u,
                            pilot_s,
                            pilot_vt,
                            np.vstack(
                                [np.asarray(y[:, start:stop], dtype=float) for y in ys]
                            ),
                            left,
                            right,
                            k,
                            self.adaptive_ridge_alpha,
                        )
                    for local, voxel in enumerate(range(start, stop)):
                        penalty = (
                            self.lambda_fusion * edge_weights[:, local]
                            if edge_weights is not None
                            else np.full(e, self.lambda_fusion)
                        )
                        q = np.r_[-cross[:, local], penalty]
                        if solver is None:
                            solver = scs.SCS(
                                {"P": P, "A": A, "b": b, "c": q},
                                cone,
                                eps_abs=self.tol,
                                eps_rel=self.tol,
                                max_iters=self.max_iter,
                                verbose=False,
                            )
                        else:
                            solver.update(c=q)
                        result = solver.solve(warm_start=False)
                        info = result["info"]
                        solution = result.get("x")
                        # Negative status values represent solver failure or an
                        # infeasibility certificate, not a coefficient vector.
                        if (
                            info["status_val"] not in (1, 2)
                            or solution is None
                            or not np.all(np.isfinite(solution[:p]))
                        ):
                            raise RuntimeError(
                                f"SCS failed for voxel {voxel}: {info['status']}"
                            )
                        theta = solution[:p].reshape(c, k)
                        coef[:, voxel] = linalg.solve_triangular(
                            r, theta.T, check_finite=False
                        ).T.reshape(p)
                        if not np.all(np.isfinite(coef[:, voxel])):
                            raise RuntimeError(
                                f"SCS produced non-finite physical coefficients for voxel {voxel}"
                            )
                        converged[voxel] = info["status_val"] == 1
                        iterations[voxel] = info["iter"]
                        primal[voxel] = info["res_pri"]
                        dual[voxel] = info["res_dual"]
                        gap[voxel] = info["gap"]
                        statuses[voxel] = info["status"]
                        status_values[voxel] = info["status_val"]
                    if self.verbose:
                        print(
                            f"SCS fused regression: fitted voxels {start}:{stop} of {v}"
                        )

            if workers == 1:
                fit_worker(assignments[0])
            else:
                # Prevent nested BLAS parallelism while separate native SCS
                # workspaces execute concurrently on disjoint output columns.
                with (
                    threadpool_limits(limits=1),
                    ThreadPoolExecutor(max_workers=workers) as executor,
                ):
                    list(executor.map(fit_worker, assignments))

        if not np.all(converged):
            warnings.warn(
                f"SCS did not converge for {np.count_nonzero(~converged)} of {v} voxels within {self.max_iter} iterations",
                RuntimeWarning,
                stacklevel=2,
            )
        # Publish only after every worker succeeds; incomplete intermediate
        # results are never exposed as a partially fitted estimator.
        self.coef_ = coef
        self.graph_edges_ = edges
        self.converged_ = converged
        self.n_iter_ = iterations
        self.primal_residual_ = primal
        self.dual_residual_ = dual
        self.duality_gap_ = gap
        self.status_ = statuses
        self.status_val_ = status_values
        return self

    def _prediction_inputs(self, X, voxel_slice):
        """Validate prediction input and return a voxel slice."""
        if not hasattr(self, "coef_"):
            raise ValueError("fit must be called before prediction")
        x = self._array(X, "X", 2)
        if x.shape[1] != self.coef_.shape[0]:
            raise ValueError("X task-column count must match the fitted design")
        if voxel_slice is not None and not isinstance(voxel_slice, slice):
            raise ValueError("voxel_slice must be a slice or None")
        if voxel_slice is not None and voxel_slice.step == 0:
            raise ValueError("voxel_slice step cannot be zero")
        return x, voxel_slice if voxel_slice is not None else slice(None)

    def predict(self, X, voxel_slice=None):
        """Predict task responses from physical coefficients.

        Parameters
        ----------
        X : array_like of shape (n_samples, C * K)
            Finite design in the same column order used for fitting.
        voxel_slice : slice or None, default=None
            Optional selection of fitted voxels.

        Returns
        -------
        ndarray of shape (n_samples, n_selected_voxels)
            Task-only prediction, ``X @ coef_``.
        """
        x, selection = self._prediction_inputs(X, voxel_slice)
        return x @ self.coef_[:, selection]

    def predict_task(self, X, voxel_slice=None):
        """Predict task responses for all or selected fitted voxels.

        Parameters
        ----------
        X : array_like of shape (n_samples, C * K)
            Finite task design using the fitted condition-major column order.
        voxel_slice : slice or None, default=None
            Optional slice selecting fitted voxels.

        Returns
        -------
        ndarray of shape (n_samples, n_selected_voxels)
            Task-only prediction ``X @ coef_[:, voxel_slice]``.
        """
        return self.predict(X, voxel_slice=voxel_slice)

    def score_detailed(
        self,
        X,
        Y,
        task_indices=None,
        percentiles=(5, 25, 50, 75, 90, 95, 99),
        voxel_chunk_size=20000,
    ):
        """Compute voxelwise and optionally task-specific in-sample R².

        Parameters
        ----------
        X : array_like of shape (n_samples, C * K)
            Finite task design in fitted column order.
        Y : array_like of shape (n_samples, V)
            Finite observed responses for all fitted voxels.
        task_indices : array_like of shape (n_samples,), optional
            Group labels; every group must have at least two samples.
        percentiles : sequence of float, optional
            Percentiles of the overall voxelwise R² distribution.
        voxel_chunk_size : int, default=20000
            Maximum voxels scored at once.

        Returns
        -------
        dict
            Mean, voxelwise, and percentile R²; when labels are provided,
            additionally includes mean and voxelwise R² by group.

        Notes
        -----
        Constant targets get R² of one for perfect predictions and zero
        otherwise, matching the finite convention of the existing estimator.
        """
        x, _ = self._prediction_inputs(X, None)
        y = self._response_array(Y, "Y")
        if y.shape != (x.shape[0], self.coef_.shape[1]) or y.shape[0] < 2:
            raise ValueError(
                "Y must match X and fitted voxels and have at least two rows"
            )
        if (
            isinstance(voxel_chunk_size, (bool, np.bool_))
            or not isinstance(voxel_chunk_size, Integral)
            or voxel_chunk_size <= 0
        ):
            raise ValueError("voxel_chunk_size must be a positive integer")
        masks = {}
        if task_indices is not None:
            labels = np.asarray(task_indices)
            if labels.shape != (x.shape[0],):
                raise ValueError("task_indices must have one label per row")
            for label in np.unique(labels):
                mask = labels == label
                if np.count_nonzero(mask) < 2:
                    raise ValueError("each task must have at least two rows")
                masks[label.item() if isinstance(label, np.generic) else label] = mask

        def r2(actual, predicted):
            # Force finite scores for constant targets, just as in the
            # original estimator, rather than dividing by zero.
            residual = np.sum((actual - predicted) ** 2, axis=0)
            total = np.sum((actual - actual.mean(axis=0)) ** 2, axis=0)
            result = np.zeros_like(residual)
            np.divide(residual, total, out=result, where=total != 0)
            result[total != 0] = 1 - result[total != 0]
            result[(total == 0) & (residual == 0)] = 1
            return result

        voxel_scores = np.empty(y.shape[1])
        task_scores = {label: np.empty(y.shape[1]) for label in masks}
        # Score one voxel chunk at a time: the output is only O(V), while
        # predicted/observed temporaries are bounded by chunk_size.
        for start in range(0, y.shape[1], voxel_chunk_size):
            sl = slice(start, min(start + voxel_chunk_size, y.shape[1]))
            with np.errstate(over="ignore", invalid="ignore"):
                actual = np.asarray(y[:, sl], dtype=float)
            if not np.all(np.isfinite(actual)):
                raise ValueError("Y must be a finite real 2D array")
            predicted = x @ self.coef_[:, sl]
            voxel_scores[sl] = r2(actual, predicted)
            for label, mask in masks.items():
                task_scores[label][sl] = r2(actual[mask], predicted[mask])
        scores = {
            "r2_mean": float(np.mean(voxel_scores)),
            "r2_voxel": voxel_scores,
            "r2_percentiles": {
                p: float(np.percentile(voxel_scores, p)) for p in percentiles
            },
        }
        if task_indices is not None:
            scores["r2_by_task"] = {
                label: float(np.mean(values)) for label, values in task_scores.items()
            }
            scores["r2_voxel_by_task"] = task_scores
        return scores

    def score(self, X, Y, multioutput: str | ArrayLike = "uniform_average"):
        """Return voxelwise or aggregated R².

        Parameters
        ----------
        X : array_like of shape (n_samples, C * K)
            Finite task design in fitted column order.
        Y : array_like of shape (n_samples, V)
            Finite observed responses for all fitted voxels.
        multioutput : {"raw_values", "uniform_average", "variance_weighted"} or array_like
            Aggregation mode, or explicit per-voxel weights.

        Returns
        -------
        float or ndarray of shape (V,)
            Aggregated R², or voxelwise R² for ``raw_values``.
        """
        values = self.score_detailed(X, Y, percentiles=())["r2_voxel"]
        if isinstance(multioutput, str):
            if multioutput == "raw_values":
                return values
            if multioutput == "uniform_average":
                return float(np.mean(values))
            if multioutput != "variance_weighted":
                raise ValueError("invalid multioutput")
            y = self._response_array(Y, "Y")
            weights = np.empty(y.shape[1])
            for start in range(0, y.shape[1], self.voxel_batch_size):
                sl = slice(start, min(start + self.voxel_batch_size, y.shape[1]))
                chunk = np.asarray(y[:, sl], dtype=float)
                weights[sl] = np.sum((chunk - chunk.mean(axis=0)) ** 2, axis=0)
            return (
                float(np.average(values, weights=weights))
                if np.any(weights)
                else float(np.mean(values))
            )
        return float(np.average(values, weights=np.asarray(multioutput, dtype=float)))
