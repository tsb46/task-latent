"""Diagnostics and whole-run tuning for nuclear-norm response regression.

The estimator fits one coefficient matrix across all selected voxels. Cross-
validation therefore stacks training runs for each fit and only chunks held-out
prediction/scoring; it never fits independent voxel batches.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from task_latent.dataset.loader import Dataset
from task_latent.model.nn_regression import NuclearNormRegressor

Pair = tuple[str, str]
EstimatorFactory = Callable[..., Any]


def _normalize_pairs(pairs: Sequence[Pair | Sequence[str]]) -> list[Pair]:
    """Validate and normalize task-condition pair labels.

    Parameters
    ----------
    pairs : sequence of pairs
        Ordered labels, each containing a task and condition string.

    Returns
    -------
    list of tuple of str
        The input pairs normalized to two-item tuples.

    Raises
    ------
    ValueError
        If the input is empty, contains malformed labels, or has duplicates.

    Examples
    --------
    >>> _normalize_pairs([["TaskA", "Face"]])
    [('TaskA', 'Face')]
    """
    normalized = [tuple(pair) for pair in pairs]
    if (
        not normalized
        or any(
            len(pair) != 2
            or any(not isinstance(label, str) or not label for label in pair)
            for pair in normalized
        )
        or len(set(normalized)) != len(normalized)
    ):
        raise ValueError("pairs must contain unique nonempty (task, condition) strings")
    return normalized  # type: ignore[return-value]


def _inputs(
    X_runs: Iterable[ArrayLike],
    pairs: Sequence[Pair | Sequence[str]],
    basis: ArrayLike,
    times: ArrayLike,
    Y_runs: Iterable[ArrayLike] | None = None,
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]] | None = None,
    run_tasks: Iterable[Iterable[str]] | None = None,
) -> tuple[
    list[NDArray[np.float64]],
    list[Pair],
    NDArray[np.float64],
    NDArray[np.float64],
    list[NDArray[Any]] | None,
    list[set[tuple[str, ...]]] | None,
    list[set[str]] | None,
]:
    """Coerce and validate aligned run designs, response arrays, and metadata.

    Parameters
    ----------
    X_runs : iterable of array-like, shape (n_frames, n_features)
        One design matrix per run. Values are converted to ``float``.
    pairs : sequence of (task, condition) pairs
        Ordered condition blocks in each run design.
    basis : array-like, shape (n_times, n_basis)
        Basis defining the width of each condition block.
    times : array-like, shape (n_times,)
        Finite, strictly increasing sample times for the basis.
    Y_runs : iterable of array-like, optional
        Per-run responses, each aligned with its design and sharing a voxel count.
    run_conditions : iterable of pair iterables, optional
        Authoritative event support for each run.
    run_tasks : iterable of string iterables, optional
        Authoritative task labels for each run.

    Returns
    -------
    tuple
        Validated designs, pair labels, basis, times, optional responses, optional
        condition sets, and optional task sets.

    Raises
    ------
    ValueError
        If an array is nonfinite, dimensions are inconsistent, or metadata does
        not align with the designs.

    Examples
    --------
    >>> x, pairs, basis, times, y, conditions, tasks = _inputs(
    ...     [np.ones((3, 1))], [("TaskA", "Face")], np.ones((2, 1)), [0., 1.]
    ... )
    >>> x[0].shape, basis.shape, y
    ((3, 1), (2, 1), None)
    """
    X = [np.asarray(value, dtype=float) for value in X_runs]
    pairs = _normalize_pairs(pairs)
    B = np.asarray(basis, dtype=float)
    times = np.asarray(times, dtype=float)
    if not X:
        raise ValueError("X_runs must be nonempty")
    if (
        B.ndim != 2
        or B.shape[1] == 0
        or times.ndim != 1
        or times.shape != (B.shape[0],)
        or len(times) < 2
        or not np.isfinite(B).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("basis and strictly increasing finite times must be aligned")
    n_features = len(pairs) * B.shape[1]
    if any(
        x.ndim != 2
        or x.shape[0] == 0
        or x.shape[1] != n_features
        or not np.isfinite(x).all()
        for x in X
    ):
        raise ValueError(
            "X_runs must be finite nonempty matrices with aligned pair blocks"
        )

    Y = None
    if Y_runs is not None:
        Y = [np.asarray(value) for value in Y_runs]
        if (
            len(Y) != len(X)
            or any(
                y.ndim != 2
                or y.shape[0] != x.shape[0]
                or y.shape[1] == 0
                or not np.issubdtype(y.dtype, np.number)
                or np.iscomplexobj(y)
                or not np.isfinite(y).all()
                for x, y in zip(X, Y)
            )
            or len({y.shape[1] for y in Y}) != 1
        ):
            raise ValueError("Y_runs must be finite aligned frames-by-voxels arrays")

    conditions = None
    if run_conditions is not None:
        values = list(run_conditions)
        if len(values) != len(X):
            raise ValueError("run_conditions must align with runs")
        conditions = [set(map(tuple, values_for_run)) for values_for_run in values]
        known = set(pairs)
        for x, present in zip(X, conditions):
            if not present <= known:
                raise ValueError("run_conditions contains unknown pairs")
            for index, pair in enumerate(pairs):
                if pair not in present and np.any(
                    x[:, index * B.shape[1] : (index + 1) * B.shape[1]] != 0
                ):
                    raise ValueError("nonzero design block absent from run_conditions")

    tasks = None
    if run_tasks is not None:
        values = list(run_tasks)
        if len(values) != len(X):
            raise ValueError("run_tasks must align with runs")
        tasks = [set(value) for value in values]
        if any(
            any(not isinstance(task, str) or not task for task in value)
            for value in tasks
        ):
            raise ValueError("run_tasks must contain nonempty task strings")
        if conditions is not None and any(
            not {pair[0] for pair in run_pairs} <= task_set
            for run_pairs, task_set in zip(conditions, tasks)
        ):
            raise ValueError("run_tasks must include every task in run_conditions")
    return X, pairs, B, times, Y, conditions, tasks


def design_diagnostics(
    X_runs: Iterable[ArrayLike],
    pairs: Sequence[Pair | Sequence[str]],
    basis: ArrayLike,
    times: ArrayLike,
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]],
) -> dict[str, Any]:
    """Summarize design identifiability and condition support across runs.

    Parameters
    ----------
    X_runs : iterable of array-like
        Run design matrices with condition-major basis blocks.
    pairs : sequence of (task, condition) pairs
        Ordered labels corresponding to the design blocks.
    basis : array-like, shape (n_times, n_basis)
        Basis used to construct the design blocks.
    times : array-like, shape (n_times,)
        Strictly increasing finite basis sample times.
    run_conditions : iterable of pair iterables
        Event-derived condition support for every run.

    Returns
    -------
    dict
        Singular values, numerical rank and condition number, per-condition
        energy, block association, run support/co-occurrence, unsupported pairs,
        and diagnostic warnings. Block association is a normalized Frobenius
        product, not canonical correlation.

    Raises
    ------
    ValueError
        If the arrays or event support fail validation.

    Examples
    --------
    >>> pairs = [("TaskA", "Face")]
    >>> result = design_diagnostics(
    ...     [np.ones((4, 1))], pairs, np.ones((2, 1)), [0., 1.], [pairs]
    ... )
    >>> result["rank"], result["support_runs"].tolist()
    (1, [1])
    """
    X, pairs, B, _, _, conditions, _ = _inputs(
        X_runs, pairs, basis, times, run_conditions=run_conditions
    )
    assert conditions is not None
    stacked = np.vstack(X)
    singular_values = np.linalg.svd(stacked, compute_uv=False)
    threshold = (
        (singular_values[0] if singular_values.size else 0.0)
        * max(stacked.shape)
        * np.finfo(float).eps
    )
    rank = int(np.sum(singular_values > threshold))
    k = B.shape[1]
    energy = np.array(
        [
            sum(np.sum(x[:, i * k : (i + 1) * k] ** 2) for x in X)
            for i in range(len(pairs))
        ]
    )
    association = np.full((len(pairs), len(pairs)), np.nan)
    blocks = [stacked[:, i * k : (i + 1) * k] for i in range(len(pairs))]
    for i in range(len(pairs)):
        for j in range(i, len(pairs)):
            denominator = np.sqrt(energy[i] * energy[j])
            if denominator > 0:
                value = np.linalg.norm(blocks[i].T @ blocks[j], "fro") / denominator
                association[i, j] = association[j, i] = value
    support = np.array(
        [sum(pair in present for present in conditions) for pair in pairs]
    )
    cooccurrence = np.array(
        [
            [
                sum(a in present and b in present for present in conditions)
                for b in pairs
            ]
            for a in pairs
        ]
    )
    notices = []
    if rank < stacked.shape[1]:
        notices.append(
            "Task design is rank deficient; coefficients may not be identifiable"
        )
    if np.any(support == 0) or np.any(energy == 0):
        notices.append(
            "At least one condition has no event support or sampled design energy"
        )
    return {
        "pairs": pairs,
        "singular_values": singular_values,
        "rank": rank,
        "rank_threshold": float(threshold),
        "n_columns": stacked.shape[1],
        "condition_number": float(singular_values[0] / singular_values[-1])
        if rank == stacked.shape[1] and singular_values[-1] > 0
        else float("inf"),
        "condition_energy": energy,
        "block_association": association,
        "support_runs": support,
        "cooccurrence_runs": cooccurrence,
        "unsupported_pairs": [pair for pair, count in zip(pairs, support) if not count],
        "warnings": notices,
    }


def whole_run_splits(
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]],
    pairs: Sequence[Pair | Sequence[str]],
    n_splits: int = 5,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Create deterministic run-level folds and validate training coverage.

    Parameters
    ----------
    run_conditions : iterable of pair iterables
        Conditions present in each run, in stable run order.
    pairs : sequence of (task, condition) pairs
        Complete set of modeled pairs required in each training partition.
    n_splits : int, default=5
        Number of folds; must be between two and the number of runs.
    seed : int, default=0
        Seed for the deterministic NumPy permutation.

    Returns
    -------
    list of dict
        Fold records containing sorted ``train`` and ``validation`` indices, a
        ``valid`` flag, and any ``missing_training_pairs``. Invalid folds remain
        visible and are not silently repaired.

    Raises
    ------
    ValueError
        If the split count is invalid or a run contains an unknown pair.

    Examples
    --------
    >>> pairs = [("TaskA", "Face")]
    >>> folds = whole_run_splits([pairs, pairs, pairs], pairs, n_splits=3, seed=2)
    >>> len(folds), all(fold["valid"] for fold in folds)
    (3, True)
    """
    pairs = _normalize_pairs(pairs)
    conditions = [set(map(tuple, values)) for values in run_conditions]
    if not 2 <= n_splits <= len(conditions):
        raise ValueError("n_splits must be between 2 and the number of runs")
    if any(not values <= set(pairs) for values in conditions):
        raise ValueError("unknown condition in run_conditions")
    order = np.random.default_rng(seed).permutation(len(conditions))
    all_runs = set(range(len(conditions)))
    folds = []
    for validation in np.array_split(order, n_splits):
        validation_indices = sorted(map(int, validation))
        train = sorted(all_runs - set(validation_indices))
        covered = set().union(*(conditions[index] for index in train))
        missing = [pair for pair in pairs if pair not in covered]
        folds.append(
            {
                "train": train,
                "validation": validation_indices,
                "valid": not missing,
                "missing_training_pairs": missing,
            }
        )
    return folds


def _score_init(n_voxels: int) -> dict[str, Any]:
    """Allocate zeroed sufficient statistics for voxelwise R² scoring.

    Parameters
    ----------
    n_voxels : int
        Number of response columns to score.

    Returns
    -------
    dict
        Zeroed SSR, SST, raw-energy arrays, plus frame and run counters.

    Examples
    --------
    >>> score = _score_init(2)
    >>> score["ssr"].shape, score["frames"]
    ((2,), 0)
    """
    return {name: np.zeros(n_voxels) for name in ("ssr", "sst", "raw_energy")} | {
        "frames": 0,
        "runs": 0,
    }


def _score_finish(score: dict[str, Any]) -> dict[str, Any]:
    """Compute valid voxelwise R² values from accumulated score statistics.

    Parameters
    ----------
    score : dict
        Mutable score accumulator returned by :func:`_score_init` and populated
        with sums of squared residuals, centered responses, and raw responses.

    Returns
    -------
    dict
        The same mapping, augmented with an ``r2`` array (NaN for invalid
        voxels) and ``r2_valid_voxels`` count.

    Examples
    --------
    >>> score = _score_init(1)
    >>> score.update(ssr=np.array([1.]), sst=np.array([4.]), raw_energy=np.array([5.]), frames=3)
    >>> _score_finish(score)["r2"].tolist()
    [0.75]
    """
    threshold = np.finfo(float).eps * score["frames"] * score["raw_energy"]
    valid = score["sst"] > threshold
    score["r2"] = np.full_like(score["sst"], np.nan)
    score["r2"][valid] = 1.0 - score["ssr"][valid] / score["sst"][valid]
    score["r2_valid_voxels"] = int(valid.sum())
    return score


def _model_diagnostics(model: NuclearNormRegressor) -> dict[str, Any]:
    """Extract optimizer and coefficient-spectrum diagnostics from a fit.

    Parameters
    ----------
    model : NuclearNormRegressor
        Fitted estimator exposing singular values, iteration count, and rank
        methods.

    Returns
    -------
    dict
        Rank, effective rank, singular values, iteration count, and available
        objective history.

    Examples
    --------
    >>> model = NuclearNormRegressor(max_iter=2).fit(
    ...     np.eye(2), np.eye(2)
    ... )
    >>> _model_diagnostics(model)["n_iter"] <= 2
    True
    """
    singular_values = np.asarray(model.s_, dtype=float).copy()
    return {
        "rank": int(model.get_rank()),
        "effective_rank": float(model.get_effective_rank()),
        "singular_values": singular_values,
        "n_iter": int(model.n_iter_),
        "loss_history": np.asarray(getattr(model, "loss_history_", []), dtype=float),
    }


def lambda_sweep(
    X_runs: Iterable[ArrayLike],
    Y_runs: Iterable[ArrayLike],
    pairs: Sequence[Pair | Sequence[str]],
    basis: ArrayLike,
    times: ArrayLike,
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]],
    run_tasks: Iterable[Iterable[str]],
    lambdas_nuclear: Iterable[float],
    lambdas_l2: Iterable[float],
    n_splits: int = 5,
    seed: int = 0,
    estimator_factory: EstimatorFactory | None = None,
    estimator_options: Mapping[str, Any] | None = None,
    voxel_batch_size: int = 128,
    verbose: bool = False,
    *,
    lambdas_smooth: Iterable[float] = (0.0,),
    normalize_training_designs: bool = False,
    smoothness_duration_sec: float | None = None,
) -> dict[str, Any]:
    """Evaluate a Cartesian nuclear/L2/smoothness grid using whole-run CV.

    Every training fold is fit as one stacked multi-output problem, preserving
    the global nuclear norm across voxels. Held-out predictions are chunked only
    to control memory. R² pools residuals and within-run centered SST over runs.
    The roughness matrix has one basis-sized block per pair in the given order;
    its blocks are divided by the squares of the training design divisors, so
    the penalty measures roughness in raw-design coefficient coordinates.

    Parameters
    ----------
    X_runs : iterable of array-like
        Per-run design matrices with identical feature ordering.
    Y_runs : iterable of array-like
        Per-run responses aligned with their designs and sharing a voxel count.
    pairs : sequence of (task, condition) pairs
        Ordered condition blocks in each design.
    basis : array-like, shape (n_times, n_basis)
        Response basis used to define block width.
    times : array-like, shape (n_times,)
        Strictly increasing finite basis sample times.
    run_conditions : iterable of pair iterables
        Authoritative event support for each run.
    run_tasks : iterable of string iterables
        Authoritative task labels for each run; must include tasks in
        ``run_conditions``.
    lambdas_nuclear : iterable of float
        Nonempty grid of finite nonnegative nuclear-norm strengths.
    lambdas_l2 : iterable of float
        Nonempty grid of finite nonnegative L2 strengths.
    n_splits : int, default=5
        Number of deterministic whole-run folds.
    seed : int, default=0
        Random seed used for fold assignment.
    estimator_factory : callable, optional
        Factory accepting ``lambda_nuclear`` and ``lambda_l2`` plus estimator
        options, and returning a nuclear-norm estimator. For nonzero smoothing it
        must also accept ``lambda_smooth`` and ``fit(..., smoothness_matrix=...)``.
        The default is :class:`RowSpaceNuclearNormRegressor`.
    estimator_options : mapping, optional
        Additional keyword arguments passed to each estimator.
    voxel_batch_size : int, default=128
        Number of held-out voxel columns scored at once. Fitting is always global.
    verbose : bool, default=False
        Whether to print candidate and fold progress.
    lambdas_smooth : iterable of float, default=(0.0,)
        Finite nonnegative temporal roughness strengths. Zero does not construct
        a smoothness matrix or pass smoothing arguments to the estimator.
    normalize_training_designs : bool, default=False
        Treat designs as raw and divide each pair block by its Frobenius norm
        pooled over training runs only; apply those same divisors to validation.
        Folds with a zero or nonfinite training norm are reported and skipped.
    smoothness_duration_sec : float, optional
        Integration duration passed to the smoothness matrix builder. If omitted,
        the builder uses its default. Must be positive and finite when supplied.

    Returns
    -------
    dict
        Fold definitions and one result per Cartesian penalty triple. Each fold
        reports pair-keyed ``training_scales`` (unit divisors if normalization is
        disabled), pooled held-out voxelwise R² and model diagnostics when scored.

    Raises
    ------
    ValueError
        If the arrays/metadata do not align, penalty values are invalid, or the
        fold count is invalid.

    Examples
    --------
    >>> pairs = [("TaskA", "Face")]
    >>> X = [np.arange(3., dtype=float).reshape(3, 1) + i for i in range(4)]
    >>> Y = [x.copy() for x in X]
    >>> conditions = [set(pairs) for _ in X]
    >>> tasks = [{"TaskA"} for _ in X]
    >>> result = lambda_sweep(
    ...     X, Y, pairs, np.ones((2, 1)), [0., 1.], conditions, tasks,
    ...     [0.0], [0.1], n_splits=2, estimator_options={"max_iter": 5}
    ... )
    >>> len(result["results"])
    1
    """
    X, pairs, B, times, Y, conditions, _ = _inputs(
        X_runs, pairs, basis, times, Y_runs, run_conditions, run_tasks
    )
    assert Y is not None and conditions is not None
    if voxel_batch_size < 1:
        raise ValueError("voxel_batch_size must be positive")
    nuclear_values = [float(value) for value in lambdas_nuclear]
    l2_values = [float(value) for value in lambdas_l2]
    smooth_values = [float(value) for value in lambdas_smooth]
    if (
        not nuclear_values
        or not l2_values
        or not smooth_values
        or any(
            not np.isfinite(value) or value < 0
            for value in nuclear_values + l2_values + smooth_values
        )
    ):
        raise ValueError("penalty grids must be nonempty finite nonnegative values")
    if smoothness_duration_sec is not None and (
        not np.isfinite(smoothness_duration_sec) or smoothness_duration_sec <= 0
    ):
        raise ValueError("smoothness_duration_sec must be finite and positive")
    folds = whole_run_splits(conditions, pairs, n_splits, seed)
    k = B.shape[1]
    # Compute divisors once from raw training runs, never from validation runs.
    for fold in folds:
        if normalize_training_designs:
            with np.errstate(over="ignore", invalid="ignore"):
                scales = np.array(
                    [
                        np.sqrt(
                            sum(
                                np.sum(X[index][:, i * k : (i + 1) * k] ** 2)
                                for index in fold["train"]
                            )
                        )
                        for i in range(len(pairs))
                    ]
                )
            invalid = [
                pair
                for pair, scale in zip(pairs, scales)
                if not np.isfinite(scale) or scale <= 0
            ]
        else:
            scales = np.ones(len(pairs))
            invalid = []
        fold["training_scales"] = dict(zip(pairs, map(float, scales)))
        fold["invalid_training_scale_pairs"] = invalid
    if estimator_factory is None:
        from task_latent.model.nn_regression import RowSpaceNuclearNormRegressor

        estimator_factory = RowSpaceNuclearNormRegressor
    options = dict(estimator_options or {})
    n_voxels = Y[0].shape[1]
    results = []

    for candidate_index, (lambda_nuclear, lambda_l2, lambda_smooth) in enumerate(
        product(nuclear_values, l2_values, smooth_values), start=1
    ):
        if verbose:
            print(
                f"[lambda_sweep] candidate {candidate_index}/{len(nuclear_values) * len(l2_values) * len(smooth_values)} "
                f"lambda_nuclear={lambda_nuclear:g} lambda_l2={lambda_l2:g} "
                f"lambda_smooth={lambda_smooth:g}"
            )
        overall = _score_init(n_voxels)
        fold_results = []
        for fold_index, fold in enumerate(folds, start=1):
            if not fold["valid"]:
                if verbose:
                    print(
                        f"  fold {fold_index}/{len(folds)} skipped: missing training "
                        f"coverage {fold['missing_training_pairs']}"
                    )
                fold_results.append({**fold, "status": "missing_training_coverage"})
                continue
            if fold["invalid_training_scale_pairs"]:
                if verbose:
                    print(
                        f"  fold {fold_index}/{len(folds)} skipped: zero or nonfinite "
                        f"training scales {fold['invalid_training_scale_pairs']}"
                    )
                fold_results.append({**fold, "status": "invalid_training_scale"})
                continue
            train, validation = fold["train"], fold["validation"]
            scales = np.array([fold["training_scales"][pair] for pair in pairs])
            divisors = np.repeat(scales, k)
            smoothing_options = (
                {"lambda_smooth": lambda_smooth} if lambda_smooth else {}
            )
            model = estimator_factory(
                lambda_nuclear=lambda_nuclear,
                lambda_l2=lambda_l2,
                **smoothing_options,
                **options,
            )
            x_train = np.vstack([X[index] for index in train])
            if normalize_training_designs:
                x_train /= divisors
            y_train = np.vstack([Y[index] for index in train])
            if lambda_smooth:
                # Import lazily so old/custom estimators need no smoothing support.
                from task_latent.model.basis import build_smoothness_matrix

                penalty = build_smoothness_matrix(
                    B, times, scales, duration_sec=smoothness_duration_sec
                )
                model.fit(x_train, y_train, smoothness_matrix=penalty)
            else:
                model.fit(x_train, y_train)
            diagnostics = _model_diagnostics(model)
            fold_score = _score_init(n_voxels)
            for run_index in validation:
                x_val, y_val = X[run_index], Y[run_index]
                if normalize_training_designs:
                    x_val = x_val / divisors
                for start in range(0, n_voxels, voxel_batch_size):
                    sl = slice(start, min(n_voxels, start + voxel_batch_size))
                    y = y_val[:, sl]
                    predicted = x_val @ np.asarray(model.coef_)[:, sl]
                    if predicted.shape != y.shape or not np.isfinite(predicted).all():
                        raise ValueError("model produced invalid held-out predictions")
                    centered = y - y.mean(axis=0)
                    fold_score["ssr"][sl] += np.sum((y - predicted) ** 2, axis=0)
                    fold_score["sst"][sl] += np.sum(centered**2, axis=0)
                    fold_score["raw_energy"][sl] += np.sum(y**2, axis=0)
                    overall["ssr"][sl] += np.sum((y - predicted) ** 2, axis=0)
                    overall["sst"][sl] += np.sum(centered**2, axis=0)
                    overall["raw_energy"][sl] += np.sum(y**2, axis=0)
                fold_score["frames"] += y_val.shape[0]
                fold_score["runs"] += 1
                overall["frames"] += y_val.shape[0]
                overall["runs"] += 1
            finished_fold_score = _score_finish(fold_score)
            fold_results.append(
                {
                    **fold,
                    "status": "scored",
                    **finished_fold_score,
                    **diagnostics,
                }
            )
            if verbose:
                finite_r2 = finished_fold_score["r2"][
                    np.isfinite(finished_fold_score["r2"])
                ]
                percentiles = (5, 25, 50, 75, 95)
                percentile_values = (
                    np.percentile(finite_r2, percentiles)
                    if finite_r2.size
                    else np.full(len(percentiles), np.nan)
                )
                percentile_text = ", ".join(
                    f"p{percentile}={value:.6f}"
                    for percentile, value in zip(percentiles, percentile_values)
                )
                mean_r2 = float(finite_r2.mean()) if finite_r2.size else float("nan")
                print(
                    f"  fold {fold_index}/{len(folds)} rank={diagnostics['rank']} "
                    f"iterations={diagnostics['n_iter']} "
                    f"validation_runs={validation} mean_finite_r2={mean_r2:.6f} "
                    f"valid_voxels={finite_r2.size}/{n_voxels} "
                    f"R2_percentiles[{percentile_text}]"
                )
        results.append(
            {
                "lambda_nuclear": lambda_nuclear,
                "lambda_l2": lambda_l2,
                "lambda_smooth": lambda_smooth,
                "overall": _score_finish(overall),
                "folds": fold_results,
            }
        )
    return {
        "splits": folds,
        "results": results,
        "scoring": "held-out overall R2; pooled within-run centered SST",
        "grid_order": "Cartesian product in lambda_nuclear-major, lambda_l2-middle, lambda_smooth-minor order",
        "normalize_training_designs": normalize_training_designs,
        "smoothness_duration_sec": smoothness_duration_sec,
    }


def coefficient_spectrum(model: NuclearNormRegressor) -> dict[str, Any]:
    """Summarize rank, singular spectrum, and norms of fitted coefficients.

    Parameters
    ----------
    model : NuclearNormRegressor
        Fitted model whose ``s_`` contains coefficient singular values.

    Returns
    -------
    dict
        Iteration diagnostics together with spectral-energy fractions, nuclear
        norm, and Frobenius norm. This is a coefficient summary, not a measure
        of task-condition fusion.

    Examples
    --------
    >>> model = NuclearNormRegressor(
    ...     lambda_nuclear=0.0, lambda_l2=0.1, max_iter=5
    ... ).fit(np.eye(2), np.eye(2))
    >>> summary = coefficient_spectrum(model)
    >>> summary["rank"] == len(summary["singular_values"])
    True
    """
    diagnostics = _model_diagnostics(model)
    values = diagnostics["singular_values"]
    total = float(values.sum())
    diagnostics["spectral_energy_fraction"] = (
        (values**2 / np.sum(values**2)).tolist() if np.sum(values**2) > 0 else []
    )
    diagnostics["nuclear_norm"] = total
    diagnostics["frobenius_norm"] = float(np.linalg.norm(values))
    return diagnostics


def shared_specific_factor_diagnostics(
    model: Any,
    pairs: Sequence[Pair | Sequence[str]],
) -> dict[str, Any]:
    """Summarize structured factors, rather than coefficient SVD components.

    ``pairs`` must match the condition-major ordering used to fit the model.
    Returned HRF curves and energies use raw-design units, i.e. loadings are
    divided by the design divisors passed to fit. Factor maps are orthonormal;
    their signs and within-type ordering are arbitrary. A participation ratio of
    NaN denotes a numerically inactive factor, not evidence of sharing.
    """
    pairs = _normalize_pairs(pairs)
    if not hasattr(model, "structured_loadings_"):
        raise ValueError("model must be a fitted shared-specific estimator")
    A = np.asarray(model.structured_loadings_, dtype=float)
    basis = np.asarray(model.basis_, dtype=float)
    scales = np.asarray(model.condition_scales_, dtype=float)
    W = np.asarray(model.spatial_maps_, dtype=float)
    n_basis = basis.shape[1]
    if (
        A.ndim != 2
        or A.shape[0] != len(pairs) * n_basis
        or scales.shape != (len(pairs),)
        or W.ndim != 2
        or W.shape[1] != A.shape[1]
    ):
        raise ValueError("pairs and factor dimensions do not align")
    blocks = A.reshape(len(pairs), n_basis, -1) / scales[:, None, None]
    curves = np.einsum("tb,gbk->kgt", basis, blocks, optimize=True)
    grams = np.asarray(model.energy_grams_)
    fitted_blocks = A.reshape(len(pairs), n_basis, -1)
    energy = np.maximum(
        np.einsum(
            "gik,gij,gjk->gk", fitted_blocks, grams, fitted_blocks, optimize=True
        ),
        0.0,
    )
    totals = energy.sum(axis=0)
    shares = np.full_like(energy, np.nan)
    # Relative threshold avoids assigning participation to numerically null factors.
    threshold = (
        np.finfo(float).eps
        * max(energy.shape)
        * (float(totals.max()) if totals.size else 0.0)
    )
    active = totals > threshold
    shares[:, active] = energy[:, active] / totals[active]
    participation = np.full(A.shape[1], np.nan)
    participation[active] = 1.0 / np.sum(shares[:, active] ** 2, axis=0)
    return {
        "task_conditions": pairs,
        "times": np.asarray(model.times_).copy(),
        "factor_types": ["shared"] * model.shared_rank
        + ["specific"] * model.specific_rank,
        "curves": curves,
        "energy": energy,
        "total_energy": totals,
        "energy_shares": shares,
        "participation_ratio": participation,
        "spatial_maps": W.copy(),
        "interpretation": "Structured factors, not coefficient singular vectors; signs and within-type order are arbitrary.",
    }


def shared_specific_sweep(
    X_runs: Iterable[ArrayLike],
    Y_runs: Iterable[ArrayLike],
    pairs: Sequence[Pair | Sequence[str]],
    basis: ArrayLike,
    times: ArrayLike,
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]],
    run_tasks: Iterable[Iterable[str]],
    shared_ranks: Iterable[int],
    specific_ranks: Iterable[int],
    lambdas_shared: Iterable[float],
    lambdas_specific: Iterable[float],
    lambdas_l2: Iterable[float],
    *,
    lambdas_smooth: Iterable[float] = (0.0,),
    n_splits: int = 5,
    seed: int = 0,
    estimator_options: Mapping[str, Any] | None = None,
    voxel_batch_size: int = 128,
    normalize_training_designs: bool = False,
    smoothness_duration_sec: float | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Evaluate shared-specific factor models on deterministic whole-run folds.

    Inputs are aligned raw designs and responses, one per run. When normalization
    is enabled, pair divisors are computed from training runs only and used for
    both held-out designs and the physical-coordinate penalties. Each fit uses
    all voxels jointly; only held-out scoring is chunked. R² pools residuals
    against within-run centered SST. Coverage/scale failures are reported, as
    are convergence flags for scored fits. No candidate is automatically chosen.

    Grids are ordered as the Cartesian product of the arguments: shared rank,
    specific rank, shared penalty, specific penalty, L2, then smoothness.
    ``estimator_options`` contains solver options such as ``n_starts`` and
    ``random_state``; it must not override grid parameters. With normalization
    disabled, callers must pass raw designs to obtain raw-unit factor energies.
    """
    from task_latent.model.shared_specific_regression import SharedSpecificRegressor

    X, pairs, B, times, Y, conditions, _ = _inputs(
        X_runs, pairs, basis, times, Y_runs, run_conditions, run_tasks
    )
    assert Y is not None and conditions is not None
    if (
        isinstance(voxel_batch_size, (bool, np.bool_))
        or not isinstance(voxel_batch_size, (int, np.integer))
        or voxel_batch_size < 1
    ):
        raise ValueError("voxel_batch_size must be a positive integer")
    if smoothness_duration_sec is not None and (
        not np.isfinite(smoothness_duration_sec) or smoothness_duration_sec <= 0
    ):
        raise ValueError("smoothness_duration_sec must be finite and positive")
    shared_values, specific_values = list(shared_ranks), list(specific_ranks)
    penalty_grids = [
        [float(v) for v in grid]
        for grid in (lambdas_shared, lambdas_specific, lambdas_l2, lambdas_smooth)
    ]
    max_rank = min(X[0].shape[1], Y[0].shape[1])
    if (
        not shared_values
        or not specific_values
        or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, np.integer))
            or v < 0
            for v in shared_values + specific_values
        )
        or any(
            s + p == 0 or s + p > max_rank
            for s, p in product(shared_values, specific_values)
        )
    ):
        raise ValueError(
            "rank grids must contain valid nonnegative integer pairs with total rank in 1..min(P, V)"
        )
    if any(
        not grid or any(not np.isfinite(v) or v < 0 for v in grid)
        for grid in penalty_grids
    ):
        raise ValueError("penalty grids must be nonempty finite nonnegative values")
    options = dict(estimator_options or {})
    reserved = {
        "shared_rank",
        "specific_rank",
        "lambda_shared",
        "lambda_specific",
        "lambda_l2",
        "lambda_smooth",
    }
    if reserved & options.keys():
        raise ValueError("estimator_options cannot override grid parameters")
    folds = whole_run_splits(conditions, pairs, n_splits, seed)
    n_basis = B.shape[1]
    for fold in folds:
        if normalize_training_designs:
            with np.errstate(over="ignore", invalid="ignore"):
                scales = np.array(
                    [
                        np.sqrt(
                            sum(
                                np.sum(X[i][:, g * n_basis : (g + 1) * n_basis] ** 2)
                                for i in fold["train"]
                            )
                        )
                        for g in range(len(pairs))
                    ]
                )
        else:
            scales = np.ones(len(pairs))
        fold["training_scales"] = dict(zip(pairs, map(float, scales)))
        fold["invalid_training_scale_pairs"] = [
            pair
            for pair, scale in zip(pairs, scales)
            if not np.isfinite(scale) or scale <= 0
        ]

    n_voxels = Y[0].shape[1]
    results = []
    for candidate in product(shared_values, specific_values, *penalty_grids):
        (
            shared_rank,
            specific_rank,
            lambda_shared,
            lambda_specific,
            lambda_l2,
            lambda_smooth,
        ) = candidate
        params = {
            "shared_rank": int(shared_rank),
            "specific_rank": int(specific_rank),
            "lambda_shared": lambda_shared,
            "lambda_specific": lambda_specific,
            "lambda_l2": lambda_l2,
            "lambda_smooth": lambda_smooth,
        }
        if verbose:
            print(f"[shared_specific_sweep] {params}")
        overall = _score_init(n_voxels)
        fold_results = []
        for fold_index, fold in enumerate(folds):
            if not fold["valid"]:
                fold_results.append({**fold, "status": "missing_training_coverage"})
                continue
            if fold["invalid_training_scale_pairs"]:
                fold_results.append({**fold, "status": "invalid_training_scale"})
                continue
            scales = np.array([fold["training_scales"][pair] for pair in pairs])
            divisors = np.repeat(scales, n_basis)
            x_train = np.vstack([X[i] for i in fold["train"]]) / divisors
            y_train = np.vstack([Y[i] for i in fold["train"]])
            smoothness = None
            if lambda_smooth:
                from task_latent.model.basis import build_smoothness_matrix

                smoothness = build_smoothness_matrix(
                    B, times, scales, duration_sec=smoothness_duration_sec
                )
            model = SharedSpecificRegressor(**params, **options)
            model.fit(
                x_train,
                y_train,
                basis=B,
                times=times,
                condition_scales=scales,
                smoothness_matrix=smoothness,
            )
            factor_summary = shared_specific_factor_diagnostics(model, pairs)
            fold_score = _score_init(n_voxels)
            for run_index in fold["validation"]:
                x_val, y_val = X[run_index] / divisors, Y[run_index]
                for start in range(0, n_voxels, voxel_batch_size):
                    sl = slice(start, min(start + voxel_batch_size, n_voxels))
                    y = np.asarray(y_val[:, sl], dtype=float)
                    predicted = x_val @ model.coef_[:, sl]
                    if not np.isfinite(predicted).all():
                        raise ValueError("model produced invalid held-out predictions")
                    ssr = np.sum((y - predicted) ** 2, axis=0)
                    sst = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
                    raw = np.sum(y**2, axis=0)
                    for score in (fold_score, overall):
                        score["ssr"][sl] += ssr
                        score["sst"][sl] += sst
                        score["raw_energy"][sl] += raw
                for score in (fold_score, overall):
                    score["frames"] += y_val.shape[0]
                    score["runs"] += 1
            finished = _score_finish(fold_score)
            fold_results.append(
                {
                    **fold,
                    "status": "scored",
                    **finished,
                    **_model_diagnostics(model),
                    "converged": model.converged_,
                    "stationarity": model.stationarity_,
                    "optimizer_message": model.message_,
                    "start_results": model.start_results_,
                    "factor_types": factor_summary["factor_types"],
                    "factor_energy": factor_summary["energy"],
                    "factor_total_energy": factor_summary["total_energy"],
                    "factor_participation_ratio": factor_summary["participation_ratio"],
                }
            )
            if verbose:
                print(
                    f"  fold {fold_index + 1}/{len(folds)}: converged={model.converged_}, valid_voxels={finished['r2_valid_voxels']}/{n_voxels}"
                )
        results.append(
            {**params, "overall": _score_finish(overall), "folds": fold_results}
        )
    return {
        "splits": folds,
        "results": results,
        "scoring": "held-out overall R2; pooled within-run centered SST",
        "grid_order": "shared_rank, specific_rank, lambda_shared, lambda_specific, lambda_l2, lambda_smooth",
        "normalize_training_designs": normalize_training_designs,
        "smoothness_duration_sec": smoothness_duration_sec,
    }


def component_hemodynamic_responses(
    model: NuclearNormRegressor,
    feature_labels: Sequence[tuple[str, str, int]] | None = None,
    basis: ArrayLike | None = None,
    times: ArrayLike | None = None,
) -> dict[str, Any]:
    """Project coefficient-matrix left singular vectors into HRF curves.

    Each left singular vector is reshaped into task-condition by spline-basis
    coefficients, then projected through the HRF basis. The resulting values
    are component loadings in the fitted design coordinates: they do not
    include the component's singular value or its voxel-wise right singular
    vector. SVD component signs are arbitrary. If the design was condition-
    normalized, these loadings are in that normalized coefficient coordinate
    system and are not directly physical response amplitudes.

    Parameters
    ----------
    model : NuclearNormRegressor
        Fitted estimator with ``U_`` and ``s_`` from the coefficient SVD.
    feature_labels : sequence of (task, condition, basis_index), optional
        Ordered model feature mapping. Defaults to ``model.feature_labels_``.
    basis : array-like, shape (n_times, n_basis), optional
        HRF basis samples. Defaults to ``model.hrf_basis_.basis``.
    times : array-like, shape (n_times,), optional
        Physical basis sample times. Defaults to ``model.hrf_basis_.times``.

    Returns
    -------
    dict
        ``task_conditions`` in model pair order, basis ``times``, singular
        values, and ``curves`` with shape ``(n_components, n_pairs, n_times)``.
        ``curves[c, p]`` is the reconstructed time course for component ``c``
        and pair ``p``.

    Raises
    ------
    ValueError
        If model decomposition, feature mapping, basis, or times are
        inconsistent.
    AttributeError
        If required fit metadata is absent and no explicit argument is given.

    Examples
    --------
    >>> model = NuclearNormRegressor(
    ...     lambda_nuclear=0, lambda_l2=0, max_iter=5
    ... ).fit(np.eye(2), np.eye(2))
    >>> model.feature_labels_ = [("TaskA", "Face", 0), ("TaskB", "Scene", 0)]
    >>> model.hrf_basis_ = type("Basis", (), {
    ...     "basis": np.array([[1.], [0.5]]), "times": np.array([0., 1.])
    ... })()
    >>> result = component_hemodynamic_responses(model)
    >>> result["curves"].shape
    (2, 2, 2)
    """
    if feature_labels is None:
        feature_labels = getattr(model, "feature_labels_", None)
    if feature_labels is None:
        raise AttributeError("Provide feature_labels or save model.feature_labels_")
    hrf_basis = getattr(model, "hrf_basis_", None)
    if basis is None:
        if hrf_basis is None:
            raise AttributeError("Provide basis or save model.hrf_basis_")
        basis = hrf_basis.basis
    if times is None:
        if hrf_basis is None:
            raise AttributeError("Provide times or save model.hrf_basis_")
        times = hrf_basis.times

    labels = list(feature_labels)
    basis_array = np.asarray(basis, dtype=float)
    time_array = np.asarray(times, dtype=float)
    left = np.asarray(model.U_, dtype=float)
    singular_values = np.asarray(model.s_, dtype=float)
    if (
        basis_array.ndim != 2
        or basis_array.shape[1] == 0
        or time_array.shape != (basis_array.shape[0],)
        or not np.isfinite(basis_array).all()
        or not np.isfinite(time_array).all()
        or np.any(np.diff(time_array) <= 0)
    ):
        raise ValueError("basis and strictly increasing finite times must be aligned")
    n_basis = basis_array.shape[1]
    if (
        left.ndim != 2
        or singular_values.ndim != 1
        or left.shape[1] != singular_values.size
        or left.shape[0] != len(labels)
        or not np.isfinite(left).all()
        or not np.isfinite(singular_values).all()
    ):
        raise ValueError("model SVD dimensions do not align with feature labels")

    pairs: list[Pair] = []
    pair_indices: dict[Pair, list[int]] = {}
    for row, label in enumerate(labels):
        if (
            not isinstance(label, (tuple, list))
            or len(label) != 3
            or not isinstance(label[0], str)
            or not isinstance(label[1], str)
            or not isinstance(label[2], (int, np.integer))
        ):
            raise ValueError(
                "feature_labels must contain (task, condition, basis_index)"
            )
        pair = (label[0], label[1])
        if pair not in pair_indices:
            pairs.append(pair)
            pair_indices[pair] = []
        pair_indices[pair].append(row)
    for pair, indices in pair_indices.items():
        basis_indices = [labels[index][2] for index in indices]
        if basis_indices != list(range(n_basis)):
            raise ValueError(
                f"Feature labels for {pair} must contain ordered basis indices 0..{n_basis - 1}"
            )

    curves = np.empty((singular_values.size, len(pairs), len(time_array)))
    for pair_index, pair in enumerate(pairs):
        rows = pair_indices[pair]
        # rows are in basis-index order, matching the stored feature map.
        pair_loadings = left[rows, :].T
        curves[:, pair_index, :] = pair_loadings @ basis_array.T
    return {
        "task_conditions": pairs,
        "times": time_array.copy(),
        "singular_values": singular_values.copy(),
        "curves": curves,
        "interpretation": (
            "Left-singular-vector HRF loadings in fitted design coordinates; "
            "exclude singular-value and voxel right-vector scaling; component "
            "signs are arbitrary."
        ),
    }


def build_scoring_masks(data: Dataset) -> dict[str, NDArray[np.bool_]]:
    """Build independent Boolean masks for metadata scoring windows.

    Window bounds are half-open TR indices, already rounded and padded by the
    loader. Windows can overlap and approximate task/condition periods; they are
    not HRF-lag-corrected or isolated task contributions.

    Parameters
    ----------
    data : Dataset
        Loaded data with run metadata and corresponding fMRI frame counts.

    Returns
    -------
    dict of str to ndarray of bool
        One concatenated-frame mask per metadata window label. Overlapping
        windows are represented independently.

    Raises
    ------
    ValueError
        If scan metadata, frame counts, or window bounds are inconsistent.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> metadata = SimpleNamespace(
    ...     scan_index=0, n_frames=4, condition_onset_offsets={"TaskA": (1, 3)}
    ... )
    >>> data = SimpleNamespace(
    ...     scan_metadata=[metadata], fmri=[np.zeros((4, 2))]
    ... )
    >>> build_scoring_masks(data)["TaskA"].tolist()
    [False, True, True, False]
    """
    if len(data.scan_metadata) != len(data.fmri):
        raise ValueError("Scan metadata and fMRI lists must have equal length")
    total_frames = sum(meta.n_frames for meta in data.scan_metadata)
    masks: dict[str, np.ndarray] = {}
    offset = 0
    for meta, fmri in zip(data.scan_metadata, data.fmri):
        if fmri.ndim != 2 or fmri.shape[0] != meta.n_frames:
            raise ValueError(
                f"Run {meta.scan_index}: metadata frame count is inconsistent"
            )
        for label, (start, stop) in meta.condition_onset_offsets.items():
            if not np.isfinite(start) or not np.isfinite(stop) or start > stop:
                raise ValueError(f"Run {meta.scan_index}: invalid bounds for {label}")
            start_idx = max(0, min(meta.n_frames, int(np.floor(start))))
            stop_idx = max(0, min(meta.n_frames, int(np.ceil(stop))))
            mask = masks.setdefault(label, np.zeros(total_frames, dtype=bool))
            mask[offset + start_idx : offset + stop_idx] = True
        offset += meta.n_frames
    return masks


def score_scoring_masks(
    model: NuclearNormRegressor,
    X: ArrayLike,
    Y: ArrayLike,
    masks: Mapping[str, NDArray[np.bool_]],
    voxel_chunk_size: int = 20000,
) -> tuple[dict[str, float], dict[str, NDArray[np.float64]]]:
    """Score the full model independently within each metadata window.

    Each window's voxel-wise R² uses that window's own temporal mean as its
    baseline. Overlapping windows are intentionally scored independently.
    Windows containing fewer than two frames are omitted from the score maps.

    Parameters
    ----------
    model : NuclearNormRegressor
        Fitted model with coefficients aligned to the columns of ``X`` and
        :meth:`NuclearNormRegressor._r2_raw` available for per-voxel scoring.
    X : array-like, shape (n_frames, n_features)
        Concatenated run designs in the same order used to fit ``model``.
    Y : array-like, shape (n_frames, n_voxels)
        Concatenated observed responses aligned with ``X``.
    masks : mapping of str to array-like of bool
        Independent frame masks. They may overlap; each is scored separately.
    voxel_chunk_size : int, default=20000
        Number of voxel columns to predict and score per iteration.

    Returns
    -------
    tuple
        A mapping from window label to mean finite voxel R², and a mapping to
        each window's per-voxel R² array. Windows with fewer than two frames are
        omitted from both mappings.

    Raises
    ------
    ValueError
        If data dimensions, coefficient dimensions, chunk size, or mask shapes
        are invalid.

    Examples
    --------
    >>> model = NuclearNormRegressor(
    ...     lambda_nuclear=0, lambda_l2=0, max_iter=5
    ... ).fit(
    ...     np.eye(3), np.eye(3)
    ... )
    >>> means, voxel_scores = score_scoring_masks(
    ...     model, np.eye(3), np.eye(3), {"window": np.array([True, True, True])}
    ... )
    >>> round(means["window"], 6), voxel_scores["window"].shape
    (1.0, (3,))
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or voxel_chunk_size < 1:
        raise ValueError("X, Y, or voxel_chunk_size is invalid")
    if not hasattr(model, "coef_") or np.asarray(model.coef_).shape != (
        X.shape[1],
        Y.shape[1],
    ):
        raise ValueError("model coefficients do not align with X and Y")
    for label, mask in masks.items():
        if np.asarray(mask).dtype != np.bool_ or np.asarray(mask).shape != (
            Y.shape[0],
        ):
            raise ValueError(
                f"Scoring mask for {label} must be Boolean with shape ({Y.shape[0]},)"
            )

    voxel_scores = {
        label: np.empty(Y.shape[1])
        for label, mask in masks.items()
        if np.count_nonzero(mask) >= 2
    }
    for start in range(0, Y.shape[1], voxel_chunk_size):
        sl = slice(start, min(start + voxel_chunk_size, Y.shape[1]))
        actual = Y[:, sl]
        predicted = X @ np.asarray(model.coef_)[:, sl]
        for label, result in voxel_scores.items():
            mask = masks[label]
            result[sl] = model._r2_raw(actual[mask], predicted[mask])
    return {
        label: float(np.mean(values)) for label, values in voxel_scores.items()
    }, voxel_scores
