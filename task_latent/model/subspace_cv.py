"""Flat whole-run CV for an independently estimated spatial basis.

``cross_validate`` returns the following Python/NumPy result schema:

* ``config``: grids, split count, seed, block size, labels, run IDs and notes.
* ``splits``: global-index fold records with run IDs, coverage and scales.
* ``results``: one record per candidate, containing ``candidate``, ``folds``,
    pooled ``metrics``, ``by_condition`` and ``by_task``. Each fold contains
    ``split``, ``metrics``, ``per_run``, ``by_condition``, ``by_task`` and
    ``energy`` (per-feature ``in_energy`` and ``out_energy`` vectors). With
    HRF inputs it also contains ``response_energy`` from that training fit.
* ``selected`` and ``selected_by_model``: overall and family-specific winning
    candidate dictionaries.
* ``final_training``: all-run training indices, IDs, frame count, scales and
    coverage lists; ``final_model`` and ``final_diagnostics`` are the optional
    all-run refit and its coefficient diagnostics, or both are ``None``.
    ``final_response_energy`` is present and is ``None`` without HRF inputs or
    an all-run refit. ``config['response_energy']`` records availability,
    integration interval, threshold, and provenance when available.

Candidate pooled overall metrics retain voxel vectors ``sse``,
``sst``, ``raw_energy``, ``r2`` and ``mse``. Other metrics records are compact:
``r2_mean``, ``mse_mean``, ``r2_valid_voxels``, ``frames`` and ``runs``.
``mse_mean`` averages over all voxels, including those with undefined R².
Per-run, fold and candidate records also have ``by_condition``
and ``by_task`` dictionaries of metrics, keyed by (task, condition) and task.
The per-run condition windows consist of rows where any absolute raw design
value exceeds 1e-10 times the maximum absolute value in that run's condition
block; all-zero blocks are omitted. Task windows are unions of their condition
windows. Windows may overlap and contain HRF tails: they are not isolated
condition responses or event intervals. Full-model predictions are scored in
each window. Absent windows are omitted, and R² requires pooled within-run
window SST above a numerical tolerance; single-frame windows contribute SSE
and frames when pooled but no SST. These descriptive window scores do not
participate in selection. Voxelwise sufficient statistics are summed before
window records are compacted, so pooled means are not averages of run means.
A candidate is ``{'model': str, 'k': int, 'alpha': float}``. A split contains
``train``, ``validation`` (global indices), ``train_ids``, ``validation_ids``,
``train_frames``, ``validation_frames``, pair-keyed ``training_scales``,
per-feature ``column_scales``, ``valid``, ``missing_training_pairs`` and
``invalid_training_scale_pairs``. Each ``per_run`` entry contains ``run``,
``run_id``, ``metrics``, ``by_condition`` and ``by_task``. SST is centered
within each held-out run before pooling; MSE pools SSE over frames. Prediction
arrays are never retained. The same scores select the overall and family
winners, so their winning scores can be optimistic and are not independent
generalization estimates. No independent generalization assessment is provided.
The rest-derived Q is assumed independent of all task runs.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np

from .regression_diagnostics import (
    coefficient_diagnostics,
    response_energy_diagnostics,
    whole_run_splits,
)


def _validate(X_runs, Y_runs, Q, labels, k_values, alphas, block_size, run_ids):
    """Validate and normalize the inputs shared by all CV folds.

    Parameters
    ----------
    X_runs, Y_runs : iterable of array-like
        Aligned per-run designs of shape ``(T_i, P)`` and responses of shape
        ``(T_i, V)``. All runs must share feature and voxel counts.
    Q : array-like, shape (V, K_max)
        Finite orthonormal spatial basis estimated independently from rest.
    labels : iterable of tuple
        One unique ``(task, condition, basis_index)`` triple per feature.
    k_values : iterable of int
        Requested numbers of leading basis vectors, between zero and K_max.
    alphas : iterable of float
        Strictly positive complement-ridge penalties; OLS supplies alpha zero.
    block_size : int
        Positive voxel-block size used when fitting and scoring.
    run_ids : iterable of hashable, optional
        Unique run identifiers, or ``None`` to use positional indices.

    Returns
    -------
    tuple
        Validated ``(X, Y, Q, labels, ks, aa, ids)``. Runs and labels are
        lists, grids are sorted and deduplicated, and arrays are NumPy arrays.

    Raises
    ------
    ValueError
        If dimensions, values, basis orthogonality, grids, or IDs are invalid.
    """
    # Keep one array per run: stacking all fMRI responses could be very large.
    X = [np.asarray(x) for x in X_runs]
    Y = [np.asarray(y) for y in Y_runs]
    if not X or len(X) != len(Y):
        raise ValueError("X_runs and Y_runs must be nonempty and aligned")
    if any(
        x.ndim != 2
        or not x.shape[0]
        or not x.shape[1]
        or np.iscomplexobj(x)
        or not np.issubdtype(x.dtype, np.number)
        or not np.isfinite(x).all()
        for x in X
    ) or any(
        y.ndim != 2
        or not y.shape[1]
        or np.iscomplexobj(y)
        or not np.issubdtype(y.dtype, np.number)
        or not np.isfinite(y).all()
        for y in Y
    ):
        raise ValueError("runs must be finite real nonempty matrices")
    # Frame counts can differ by run, but every design and response must refer
    # to the same P features and the same ordered set of V voxels.
    p, v = X[0].shape[1], Y[0].shape[1]
    if any(x.shape[1] != p or y.shape != (x.shape[0], v) for x, y in zip(X, Y)):
        raise ValueError("run frames, feature counts and voxel counts must align")
    labels = [tuple(label) for label in labels]
    if (
        len(labels) != p
        or any(
            len(l) != 3
            or not all(isinstance(s, str) and s for s in l[:2])
            or isinstance(l[2], bool)
            or not isinstance(l[2], numbers.Integral)
            or l[2] < 0
            for l in labels
        )
        or len(set(labels)) != len(labels)
    ):
        raise ValueError(
            "feature_labels must be unique (task, condition, basis_index) triples"
        )
    # Projection formulas assume Q.T @ Q is identity; accepting an arbitrary
    # basis here would make the in/out decomposition and energy incorrect.
    Q = np.asarray(Q)
    if (
        Q.ndim != 2
        or Q.shape[0] != v
        or np.iscomplexobj(Q)
        or not np.issubdtype(Q.dtype, np.number)
        or not np.isfinite(Q).all()
        or not np.allclose(Q.T @ Q, np.eye(Q.shape[1]), rtol=1e-5, atol=1e-6)
    ):
        raise ValueError("Q must be a finite orthonormal voxels-by-components matrix")
    ks = list(k_values)
    if not ks or any(
        isinstance(k, bool)
        or not isinstance(k, numbers.Integral)
        or k < 0
        or k > Q.shape[1]
        for k in ks
    ):
        raise ValueError(
            "k_values must contain integers between 0 and the number of Q columns"
        )
    # Normalizing the grids makes candidate ordering and tie-breaking stable.
    ks = sorted(set(map(int, ks)))
    try:
        aa = [float(a) for a in alphas]
    except (TypeError, ValueError) as exc:
        raise ValueError("alphas must be positive finite numbers") from exc
    if not aa or any(not np.isfinite(a) or a <= 0 for a in aa):
        raise ValueError("alphas must be positive finite numbers")
    aa = sorted(set(aa))
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, numbers.Integral)
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer")
    ids = list(range(len(X))) if run_ids is None else list(run_ids)
    try:
        unique = len(set(ids)) == len(ids)
    except TypeError as exc:
        raise ValueError("run_ids must be hashable and unique") from exc
    if len(ids) != len(X) or not unique:
        raise ValueError("run_ids must be unique and aligned with runs")
    return X, Y, Q, labels, ks, aa, ids


def _groups(labels):
    """Map each task-condition pair to its design-column indices.

    Parameters
    ----------
    labels : sequence of tuple
        Feature labels ``(task, condition, basis_index)`` in column order.

    Returns
    -------
    dict
        Mapping from ``(task, condition)`` to the corresponding column indices.
        Columns need not be adjacent.
    """
    groups = {}
    for i, (task, condition, _) in enumerate(labels):
        groups.setdefault((task, condition), []).append(i)
    return groups


def _training(indices, X, groups, ids):
    """Calculate condition-block RMS divisors from training runs only.

    Parameters
    ----------
    indices : sequence of int
        Global indices of the training runs.
    X : sequence of ndarray
        Raw per-run designs, each with shape ``(T_i, P)``.
    groups : dict
        Task-condition pairs mapped to their feature-column indices.
    ids : sequence of hashable
        Run identifiers in the same order as ``X``.

    Returns
    -------
    dict
        Training indices, IDs, total frame count, pair-level RMS scales,
        per-column divisors, and empty coverage/invalid-scale lists.

    Raises
    ------
    ValueError
        If a condition block has zero or nonfinite training RMS.

    Notes
    -----
    The scale is ``sqrt(sum(X_block**2) / (training_frames * block_width))``.
    It is pooled across training runs, including their zero entries, and is
    shared by every basis column in a condition. The fitted model applies the
    resulting divisors to training designs and predicts using raw designs.
    """
    frames = sum(len(X[i]) for i in indices)
    scales = {}
    for pair, cols in groups.items():
        energy = sum(
            float(np.sum(np.asarray(X[i][:, cols], dtype=np.float64) ** 2))
            for i in indices
        )
        scales[pair] = float(np.sqrt(energy / (frames * len(cols))))
    # A missing or unusable block cannot be scaled or estimated reliably.
    # Reject the complete split rather than comparing candidates on different
    # subsets of folds or silently substituting a divisor.
    missing = [
        pair for pair, scale in scales.items() if not np.isfinite(scale) or scale <= 0
    ]
    if missing:
        raise ValueError(
            f"training runs {[ids[i] for i in indices]} have missing coverage or invalid training scales for {missing}"
        )
    # Expand each pair's single divisor to its individual feature columns.
    divisors = np.empty(X[0].shape[1])
    for pair, cols in groups.items():
        divisors[cols] = scales[pair]
    return {
        "train": list(indices),
        "train_ids": [ids[i] for i in indices],
        "train_frames": frames,
        "training_scales": scales,
        "column_scales": divisors,
        "missing_training_pairs": [],
        "invalid_training_scale_pairs": [],
    }


def _splits(indices, X, groups, ids, n_splits, seed):
    """Construct whole-run folds and attach training-only scales.

    Parameters
    ----------
    indices : sequence of int
        Global run indices available for cross-validation, in their current order.
    X : sequence of ndarray
        Raw designs for all runs, indexed globally.
    groups : dict
        Task-condition pairs mapped to design columns.
    ids : sequence of hashable
        Global run identifiers.
    n_splits : int
        Number of whole-run folds in this partition.
    seed : int
        Seed used by ``whole_run_splits`` to permute the available runs.

    Returns
    -------
    list of dict
        Fold records with global training/validation indices, IDs, frame
        counts, training scales, and coverage status.

    Raises
    ------
    ValueError
        If a fold lacks training coverage, has invalid scales, or cannot be
        constructed with the requested split count.
    """
    pairs = list(groups)
    # Presence is inferred from sampled design signal, not from held-out Y.
    # Splitting operates on local positions within ``indices``.
    conditions = [
        {pair for pair, cols in groups.items() if np.any(X[i][:, cols] != 0)}
        for i in indices
    ]
    local = whole_run_splits(conditions, pairs, n_splits, seed)
    folds = []
    for f in local:
        # Convert local positions back to global indices so folds refer
        # unambiguously to the original run lists and provenance IDs.
        train = [indices[i] for i in f["train"]]
        validation = [indices[i] for i in f["validation"]]
        if not f["valid"]:
            raise ValueError(
                f"fold validation runs {[ids[i] for i in validation]}: missing training coverage {f['missing_training_pairs']}"
            )
        fold = _training(train, X, groups, ids)
        fold.update(
            validation=validation,
            validation_ids=[ids[i] for i in validation],
            validation_frames=sum(len(X[i]) for i in validation),
            valid=True,
        )
        folds.append(fold)
    return folds


def _empty(v) -> dict[str, Any]:
    """Allocate zeroed voxelwise sufficient statistics for score pooling.

    Parameters
    ----------
    v : int
        Number of voxels.

    Returns
    -------
    dict
        Zeroed ``sse``, ``sst``, and ``raw_energy`` vectors of length ``v``,
        together with zero ``frames`` and ``runs`` counts.
    """
    return {
        "sse": np.zeros(v),
        "sst": np.zeros(v),
        "raw_energy": np.zeros(v),
        "frames": 0,
        "runs": 0,
    }


def _finish(stats):
    """Turn pooled sufficient statistics into voxelwise and mean scores.

    Parameters
    ----------
    stats : dict
        Accumulated ``sse``, within-run-centered ``sst``, ``raw_energy``,
        ``frames``, and ``runs``. The frame count must be positive.

    Returns
    -------
    dict
        Original statistics plus voxelwise ``r2`` and ``mse``, their means,
        and the number of voxels with defined R². MSE includes all voxels.

    Notes
    -----
    Voxels with negligible SST relative to raw energy are assigned NaN R².
    Pooling SSE and SST before division is not the same as averaging run R².
    """
    sse, sst = stats["sse"], stats["sst"]
    # Compare against a scale-dependent tolerance to avoid unstable division
    # for constant or numerically constant targets. Negative R² is retained.
    valid = sst > np.finfo(float).eps ** 2 * stats["frames"] * stats["raw_energy"]
    r2 = 1 - np.divide(sse, sst, out=np.full_like(sse, np.nan), where=valid)
    return {
        **stats,
        "r2": r2,
        "mse": sse / stats["frames"],
        "r2_mean": float(r2[valid].mean()) if np.any(valid) else float("nan"),
        "mse_mean": float(np.mean(sse) / stats["frames"]),
        "r2_valid_voxels": int(valid.sum()),
    }


def _accumulate(stats, record):
    """Add one record's unnormalized sufficient statistics in place.

    Parameters
    ----------
    stats : dict
        Mutable destination produced by ``_empty``.
    record : dict
        Source containing compatible voxel vectors and frame/run counts.

    Returns
    -------
    None
        ``stats`` is updated in place; derived R² and MSE are not added.
    """
    for key in ("sse", "sst", "raw_energy", "frames", "runs"):
        stats[key] += record[key]


def _accumulate_windows(accumulators, records):
    """Pool unnormalized statistics separately for each named window.

    Parameters
    ----------
    accumulators : dict
        Mutable mapping from window label to accumulated statistics.
    records : dict
        Mapping from window label to a compatible sufficient-statistics record.

    Returns
    -------
    None
        Missing destination records are created and then updated in place.
    """
    for name, record in records.items():
        if name not in accumulators:
            accumulators[name] = _empty(len(record["sse"]))
        _accumulate(accumulators[name], record)


def _compact(metrics):
    """Keep scalar score summaries while discarding voxel-length vectors.

    Parameters
    ----------
    metrics : dict
        Finished score record returned by ``_finish``.

    Returns
    -------
    dict
        Mean R², mean MSE, valid-voxel count, frame count, and run count.
    """
    return {
        key: metrics[key]
        for key in ("r2_mean", "mse_mean", "r2_valid_voxels", "frames", "runs")
    }


def _compact_scored(scored):
    """Compact a scored fold after its statistics have been pooled.

    Parameters
    ----------
    scored : dict
        Mutable ``_score`` result with overall metrics and unfinalized
        condition/task accumulators.

    Returns
    -------
    None
        Replaces overall and window metrics in place with scalar summaries.
    """
    scored["metrics"] = _compact(scored["metrics"])
    for key in ("by_condition", "by_task"):
        scored[key] = _finish_windows(scored[key])


def _finish_windows(accumulators):
    """Finalize and compact pooled statistics for every named window.

    Parameters
    ----------
    accumulators : dict
        Window labels mapped to accumulated sufficient statistics.

    Returns
    -------
    dict
        The same window labels mapped to compact score summaries.
    """
    return {name: _compact(_finish(stats)) for name, stats in accumulators.items()}


def _window_masks(X, groups):
    """Identify run-specific condition and task scoring windows.

    Parameters
    ----------
    X : sequence of ndarray
        Raw per-run designs, each of shape ``(T_i, P)``.
    groups : dict
        Task-condition pairs mapped to their design-column indices.

    Returns
    -------
    list of tuple of dict
        One ``(condition_masks, task_masks)`` pair per run. Each mask is a
        Boolean vector of length ``T_i``; task masks union their conditions.

    Notes
    -----
    A condition is active where any column exceeds ``1e-10`` times the
    largest absolute value in that run's condition block. This relative
    threshold suppresses tiny convolution roundoff; an all-zero block is
    inactive. Windows may overlap or include HRF tails and do not isolate
    the prediction attributable to a condition.
    """
    masks = []
    for x in X:
        conditions = {}
        for pair, cols in groups.items():
            # Compare with the run's own block maximum so the threshold is
            # invariant to the overall scale of that condition's regressors.
            block = np.abs(np.asarray(x[:, cols], dtype=np.float64))
            maximum = np.max(block)
            conditions[pair] = np.any(block > 1e-10 * maximum, axis=1)
        # A task is active wherever at least one of its conditions is active.
        tasks = {}
        for (task, _), mask in conditions.items():
            if task not in tasks:
                tasks[task] = mask.copy()
            else:
                tasks[task] |= mask
        masks.append((conditions, tasks))
    return masks


def _score(model, indices, X, Y, ids, block_size, masks):
    """Score held-out runs and their task/condition windows in voxel blocks.

    Parameters
    ----------
    model : SubspaceRegressor
        Fitted estimator whose ``coef_`` has shape ``(P, V)`` in raw-design
        units, so predictions are ``X[i] @ model.coef_``.
    indices : sequence of int
        Global indices of runs to score.
    X, Y : sequence of ndarray
        Per-run raw designs ``(T_i, P)`` and responses ``(T_i, V)``.
    ids : sequence of hashable
        Globally indexed run identifiers.
    block_size : int
        Maximum number of voxels processed in one prediction block.
    masks : list of tuple of dict
        Per-run condition and task masks produced by ``_window_masks``.

    Returns
    -------
    dict
        ``metrics`` contains finished pooled voxelwise scores; ``per_run``
        contains compact overall and window summaries. ``by_condition`` and
        ``by_task`` contain unfinalized pooled sufficient statistics so the
        caller can combine them across folds before compacting them.

    Raises
    ------
    ValueError
        If the coefficient shape or coefficients/predictions are nonfinite.

    Notes
    -----
    SST is centered separately within each held-out run or run/window, not
    around a grand mean. Every window scores full-model predictions. Window
    masks can overlap, so their scores are descriptive rather than additive.
    """
    coef = np.asarray(model.coef_)
    if coef.shape != (X[0].shape[1], Y[0].shape[1]) or not np.isfinite(coef).all():
        raise ValueError("estimator returned invalid raw-design coefficients")
    # Hold sufficient statistics, not a full time-by-voxel prediction array.
    per_run = []
    pooled = _empty(Y[0].shape[1])
    pooled_windows = [{}, {}]
    for i in indices:
        stat = _empty(Y[i].shape[1])
        # Skip absent windows; a present one-frame window still contributes
        # SSE and frames, but has zero within-window SST for this run.
        windows = [
            {
                key: (mask, _empty(Y[i].shape[1]))
                for key, mask in group.items()
                if mask.any()
            }
            for group in masks[i]
        ]
        for start in range(0, Y[i].shape[1], block_size):
            # Use the same raw design units as the stored coefficients. Each
            # block independently contributes to the same voxel positions.
            sl = slice(start, start + block_size)
            y = np.asarray(Y[i][:, sl], dtype=np.float64)
            pred = X[i] @ coef[:, sl]
            if not np.isfinite(pred).all():
                raise ValueError("estimator returned nonfinite predictions")
            # The run-specific target mean supplies the held-out R² baseline.
            # Raw energy is retained only for the near-zero SST tolerance.
            stat["sse"][sl] = np.sum((y - pred) ** 2, axis=0)
            stat["sst"][sl] = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
            stat["raw_energy"][sl] = np.sum(y * y, axis=0)
            for group in windows:
                for mask, window in group.values():
                    yw, pw = y[mask], pred[mask]
                    window["sse"][sl] = np.sum((yw - pw) ** 2, axis=0)
                    window["sst"][sl] = np.sum((yw - yw.mean(axis=0)) ** 2, axis=0)
                    window["raw_energy"][sl] = np.sum(yw * yw, axis=0)
        # Pool numerators and denominators before reducing results to scalars;
        # averaging per-run means would generally yield a different score.
        stat.update(frames=len(Y[i]), runs=1)
        _accumulate(pooled, stat)
        by_window = []
        for group, accumulated in zip(windows, pooled_windows):
            finished = {}
            for key, (mask, window) in group.items():
                window.update(frames=int(mask.sum()), runs=1)
                _accumulate_windows(accumulated, {key: window})
                finished[key] = _compact(_finish(window))
            by_window.append(finished)
        per_run.append(
            {
                "run": i,
                "run_id": ids[i],
                "metrics": _compact(_finish(stat)),
                "by_condition": by_window[0],
                "by_task": by_window[1],
            }
        )
    return {
        "metrics": _finish(pooled),
        "per_run": per_run,
        "by_condition": pooled_windows[0],
        "by_task": pooled_windows[1],
    }


def _design(train, X, scales):
    """Factor a scaled training design for reuse across model candidates.

    Parameters
    ----------
    train : sequence of int
        Global indices of training runs, in the order used by responses.
    X : sequence of ndarray
        Raw run designs.
    scales : ndarray, shape (P,)
        Positive training-derived column divisors.

    Returns
    -------
    DesignSVD
        Factorization of the stacked, scaled training design.
    """
    # Import locally so importing this module's reusable diagnostics does not
    # require constructing or importing an estimator ahead of time.
    from .subspace_regression import DesignSVD

    return DesignSVD([X[i] for i in train], scales=scales)


def _fit(candidate, train, design, Y, Q, block_size, projection=None):
    """Fit one candidate with a shared training-design factorization.

    Parameters
    ----------
    candidate : dict
        Model specification with ``model``, ``k``, and ``alpha`` keys.
    train : sequence of int
        Global indices of training runs.
    design : DesignSVD
        Factorization of those runs in the same order and with fold scales.
    Y : sequence of ndarray
        Globally indexed per-run responses.
    Q : ndarray, shape (V, K_max)
        Rest-derived spatial basis; the first ``k`` columns are used.
    block_size : int
        Voxel-block size for the estimator.
    projection : ResponseProjection, optional
        Cached ``U.T @ Y`` for this exact design and ordered training set.
        If absent, the estimator projects the training responses itself.

    Returns
    -------
    SubspaceRegressor
        Fitted estimator with coefficients in raw-design units.
    """
    # Import lazily so reusable diagnostics do not depend on the estimator.
    from .subspace_regression import SubspaceRegressor

    # Restrict the spatial basis by taking a prefix, never by constructing
    # the potentially enormous orthogonal-complement basis.
    model = SubspaceRegressor(
        Q[:, : candidate["k"]],
        alpha=candidate["alpha"],
        model=candidate["model"],
        block_size=block_size,
    )
    return model.fit(
        design, projection if projection is not None else [Y[i] for i in train]
    )


def _energy(model, block_size):
    """Compute raw-coefficient energy inside and outside the rest subspace.

    Parameters
    ----------
    model : SubspaceRegressor
        Fitted model with ``coef_in_`` and ``coef_out_`` of shape ``(P, V)``.
    block_size : int
        Number of voxels processed per accumulation block.

    Returns
    -------
    dict
        ``in_energy`` and ``out_energy``, each a length-P vector of squared
        coefficient norms. Values depend on the raw-design regressor units.

    Raises
    ------
    ValueError
        If the component coefficient matrices have incompatible shapes.
    """
    a, b = np.asarray(model.coef_in_), np.asarray(model.coef_out_)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("estimator returned invalid coefficient components")
    # Accumulate over voxels without making additional full-size squared maps.
    inside, outside = np.zeros(a.shape[0]), np.zeros(a.shape[0])
    for start in range(0, a.shape[1], block_size):
        ai, bi = (
            np.asarray(a[:, start : start + block_size], dtype=float),
            np.asarray(b[:, start : start + block_size], dtype=float),
        )
        inside += np.sum(ai * ai, axis=1)
        outside += np.sum(bi * bi, axis=1)
    return {"in_energy": inside, "out_energy": outside}


def _rank_key(result):
    """Return the deterministic sort key for a finished candidate result.

    Parameters
    ----------
    result : dict
        Candidate and pooled metrics containing finite ``r2_mean``.

    Returns
    -------
    tuple
        Sorts highest mean R² first; exact ties favor OLS, restricted, then
        regularized models, followed by smaller K and smaller alpha.
    """
    c, score = result["candidate"], result["metrics"]["r2_mean"]
    return (
        -score,
        {"ols": 0, "restricted": 1, "regularized": 2}[c["model"]],
        c["k"],
        c["alpha"],
    )


def _sweep(
    folds,
    candidates,
    X,
    Y,
    Q,
    ids,
    block_size,
    masks,
    progress_callback=None,
    labels=None,
    hrf_basis=None,
    hrf_times=None,
    min_response_energy=0.0,
) -> dict[str, Any]:
    """Evaluate every candidate on the same whole-run folds.

    Parameters
    ----------
    folds : list of dict
        Validated global-index folds with training-only column scales.
    candidates : list of dict
        Model/K/alpha specifications to compare on every fold.
    X, Y : sequence of ndarray
        Globally indexed raw designs and responses.
    Q : ndarray, shape (V, K_max)
        Independently estimated resting-state basis.
    ids : sequence of hashable
        Global run identifiers.
    block_size : int
        Number of voxels per fitting/scoring block.
    masks : list of tuple of dict
        Globally indexed condition/task scoring masks.
    progress_callback : callable, optional
        Receives progress event dictionaries during preparation and fitting.
    labels, hrf_basis, hrf_times, min_response_energy : optional
        Validated inputs for training-fit response diagnostics, when requested.

    Returns
    -------
    dict
        ``splits``, per-candidate ``results``, the overall ``selected``
        candidate, and ``selected_by_model`` family-specific candidates.
        Candidate metrics pool voxelwise statistics across validation runs;
        per-fold and per-window records are compact summaries.

    Raises
    ------
    ValueError
        If any candidate has no finite pooled held-out mean voxel R².

    Notes
    -----
    These scores select models and can be optimistic for the winners; they are
    not independent estimates of generalization. Window scores do not select
    models.
    """
    # Keep one design factorization per fold, but only one candidate's window
    # accumulators at a time; window vectors otherwise scale with grid size.
    if progress_callback is not None:
        progress_callback(
            {"event": "prepare", "folds": len(folds), "candidates": len(candidates)}
        )
    designs = [_design(f["train"], X, f["column_scales"]) for f in folds]
    # Bound persistent projection memory; when the snapshots fit the budget,
    # compute U.T @ Y once per fold and reuse it across candidates.
    cache_bytes = sum(len(d.singular_values_) * Y[0].shape[1] * 8 for d in designs)
    projections = (
        [
            d.project([Y[i] for i in fold["train"]], block_size=block_size)
            for fold, d in zip(folds, designs)
        ]
        if cache_bytes <= 256 * 1024**2
        else [None] * len(folds)
    )
    if progress_callback is not None:
        progress_callback({"event": "prepared", "cached": cache_bytes <= 256 * 1024**2})
    results = []
    for candidate_index, candidate in enumerate(candidates, start=1):
        # Keep one candidate's pooled window vectors at a time; the retained
        # fold/window records are compacted after their statistics are pooled.
        result = {"candidate": candidate.copy(), "folds": []}
        pooled = _empty(Y[0].shape[1])
        windows = {"by_condition": {}, "by_task": {}}
        for fold_index, (fold, design, projection) in enumerate(
            zip(folds, designs, projections), start=1
        ):
            # Fit only the fold's training runs and score only its validation
            # runs; the cached projection, if available, is also training-only.
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "fit_start",
                        "candidate": candidate.copy(),
                        "candidate_index": candidate_index,
                        "candidate_count": len(candidates),
                        "fold_index": fold_index,
                        "fold_count": len(folds),
                    }
                )
            fit_start = perf_counter()
            model = _fit(candidate, fold["train"], design, Y, Q, block_size, projection)
            fit_seconds = perf_counter() - fit_start
            score_start = perf_counter()
            scored = _score(model, fold["validation"], X, Y, ids, block_size, masks)
            score_seconds = perf_counter() - score_start
            _accumulate(pooled, scored["metrics"])
            for key in windows:
                _accumulate_windows(windows[key], scored[key])
            _compact_scored(scored)
            energy = _energy(model, block_size)
            response_energy = None
            if hrf_basis is not None:
                response_energy = response_energy_diagnostics(
                    model,
                    labels,
                    hrf_basis,
                    hrf_times,
                    block_size=block_size,
                    min_total_energy=min_response_energy,
                )
            if progress_callback is not None:
                event = {
                    "event": "fit_end",
                    "candidate": candidate.copy(),
                    "candidate_index": candidate_index,
                    "candidate_count": len(candidates),
                    "fold_index": fold_index,
                    "fold_count": len(folds),
                    "fit_seconds": fit_seconds,
                    "score_seconds": score_seconds,
                    "r2_mean": scored["metrics"]["r2_mean"],
                    "mse_mean": scored["metrics"]["mse_mean"],
                    "r2_valid_voxels": scored["metrics"]["r2_valid_voxels"],
                    "in_energy": float(np.sum(energy["in_energy"])),
                    "out_energy": float(np.sum(energy["out_energy"])),
                }
                if response_energy is not None:
                    event.update(
                        response_median_out_fraction=response_energy[
                            "median_out_fraction"
                        ],
                        response_valid_conditions=response_energy["valid_conditions"],
                        response_overall_out_fraction=response_energy[
                            "overall_out_fraction"
                        ],
                    )
                progress_callback(event)
            fold_result = dict(split=fold, **scored, energy=energy)
            if response_energy is not None:
                fold_result["response_energy"] = response_energy
            result["folds"].append(fold_result)
        result.update(
            metrics=_finish(pooled),
            by_condition=_finish_windows(windows["by_condition"]),
            by_task=_finish_windows(windows["by_task"]),
        )
        results.append(result)
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "candidate_end",
                    "candidate": candidate.copy(),
                    "candidate_index": candidate_index,
                    "candidate_count": len(candidates),
                    "r2_mean": result["metrics"]["r2_mean"],
                    "mse_mean": result["metrics"]["mse_mean"],
                    "r2_valid_voxels": result["metrics"]["r2_valid_voxels"],
                }
            )
    if any(not np.isfinite(r["metrics"]["r2_mean"]) for r in results):
        raise ValueError(
            "no finite pooled held-out voxel R² for at least one candidate; selection is undefined"
        )
    # Select both an overall winner and a winner within each family, using
    # the same pooled held-out runs for every candidate.
    best = min(results, key=_rank_key)
    by_model = {
        family: min(
            (r for r in results if r["candidate"]["model"] == family), key=_rank_key
        )["candidate"].copy()
        for family in ("ols", "restricted", "regularized")
    }
    return {
        "splits": folds,
        "results": results,
        "selected": best["candidate"].copy(),
        "selected_by_model": by_model,
    }


def cross_validate(
    X_runs,
    Y_runs,
    Q,
    feature_labels,
    k_values,
    alphas,
    n_splits=5,
    seed=0,
    block_size=2048,
    run_ids=None,
    refit=True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    *,
    hrf_basis=None,
    hrf_times=None,
    min_response_energy=0.0,
):
    """Select among three model families using disjoint complete task runs.

    Parameters
    ----------
    X_runs : iterable of array-like, each shape (T_i, P)
        Raw task-design matrices for independent runs. Feature columns must
        have the same ordering across runs; no intercept is added implicitly.
    Y_runs : iterable of array-like, each shape (T_i, V)
        Task responses aligned frame-by-frame with ``X_runs`` and using a
        common voxel mask and ordering. The number of frames may vary by run.
    Q : array-like, shape (V, K_max)
        Orthonormal spatial basis estimated from rest data independent of all
        task runs. Candidate K values select prefixes of its columns.
    feature_labels : iterable of tuple
        Unique ``(task, condition, basis_index)`` labels in design-column order.
        Columns sharing a task-condition pair use the same training scale.
    k_values : iterable of int
        Nonnegative component counts no larger than K_max. Restricted and
        regularized candidates are evaluated for each distinct K.
    alphas : iterable of float
        Nonempty grid of finite, strictly positive complement-ridge penalties.
        The separate OLS candidate represents the zero-penalty baseline.
    n_splits : int, default=5
        Number of whole-run folds shared by all candidates.
    seed : int, default=0
        Seed for the whole-run partition.
    block_size : int, default=2048
        Maximum number of voxels processed in each fitting or scoring block.
    run_ids : iterable of hashable, optional
        Unique identifiers in run order. Positional indices are used if absent.
    refit : bool, default=True
        If true, fit the final all-run selected model and compute its
        coefficient diagnostics. If false, both corresponding results are
        ``None``; selection and full-data training scales are still returned.
    progress_callback : callable, optional
        Called with progress event dictionaries as preparations and candidate
        folds finish. Timing and summary events are not stored in the report.
        With HRF inputs, fit-end events also contain
        ``response_median_out_fraction``, ``response_valid_conditions`` and
        ``response_overall_out_fraction``.
    hrf_basis : array-like, shape (n_times, n_basis), optional
        Sampled HRF basis; every condition must contain each basis index once.
        Must be supplied together with ``hrf_times``.
    hrf_times : array-like, shape (n_times,), optional
        Strictly increasing sample times, possibly nonuniform.
    min_response_energy : float, default=0.0
        Absolute integrated-energy threshold for valid condition fractions;
        used only when HRF inputs are supplied.

    Returns
    -------
    dict
        A flat report with ``config``, ``splits``, ``results``, ``selected``,
        ``selected_by_model``, ``final_training``, ``final_model``, and
        ``final_diagnostics`` and ``final_response_energy``. The latter is
        None when no refit or HRF inputs are supplied. With HRF inputs each
        fold additionally contains ``response_energy``. Candidate pools retain voxelwise SSE, SST, R²,
        and MSE; per-run, fold, and window scores are compact summaries. See
        the module docstring for the full record schema.

    Raises
    ------
    ValueError
        If inputs or split counts are invalid, any training partition lacks
        usable condition coverage, or candidate selection has no finite R².

    Notes
    -----
    Each fold divides design columns by condition-block RMS values computed
    from training runs only. The same divisors apply to validation predictions,
    and coefficients returned by the estimator are in raw-design units. The
    objective uses unnormalized squared error plus alpha times squared
    complement-coefficient norm in the scaled-design parameterization; alpha's
    effective strength can therefore vary with training-set size.

    OLS is evaluated once per fold with the largest requested K for its energy
    decomposition; its predictions do not depend on K. Restricted models
    set the complement to zero, while regularized models use positive alpha.
    All candidates use identical folds. Exact score ties favor OLS, restricted,
    then regularized models, followed by smaller K and alpha.

    The same CV scores select the overall and family-specific winners. Their
    winning scores can be optimistic due to selection and are not independent
    generalization estimates; no independent assessment is provided. Design
    SVDs are reused across candidates. Training-response projections
    ``U.T @ Y`` are cached when their combined size fits the 256 MiB budget,
    otherwise they are recomputed.

    Response-energy diagnostics describe reconstructed HRFs from each fold's
    training fit, not held-out predictions or predictive accuracy. They do
    not participate in selection. Raw coefficient energy is retained separately.
    The overall response fraction is weighted by total energy across all
    conditions, including those excluded by the validity threshold.
    """
    # Validate once before building any folds. All indices throughout the report
    # refer to the original input run order.
    X, Y, Q, labels, ks, aa, ids = _validate(
        X_runs, Y_runs, Q, feature_labels, k_values, alphas, block_size, run_ids
    )
    block_size = int(block_size)
    if (hrf_basis is None) != (hrf_times is None):
        raise ValueError("hrf_basis and hrf_times must be supplied together")
    response_config = {"available": False}
    if hrf_basis is not None:
        # Validate before splitting or fitting, without allocating P-by-V maps
        # or consuming random state. The helper also validates the threshold.
        zeros = np.zeros((len(labels), 1))
        validation = response_energy_diagnostics(
            SimpleNamespace(coef_in_=zeros, coef_out_=zeros),
            labels,
            hrf_basis,
            hrf_times,
            block_size=block_size,
            min_total_energy=min_response_energy,
        )
        hrf_basis = np.array(hrf_basis, dtype=float, copy=True)
        hrf_times = np.array(hrf_times, dtype=float, copy=True)
        min_response_energy = validation["min_total_energy"]
        response_config = {
            "available": True,
            "time_start": validation["time_start"],
            "time_end": validation["time_end"],
            "min_total_energy": min_response_energy,
            "integration": validation["integration"],
            "provenance": (
                "Externally supplied HRF basis and sample times; fold diagnostics "
                "use training-fit raw-design coefficients, not held-out responses. "
                "Final diagnostics use the all-run refit."
            ),
        }
    groups = _groups(labels)
    masks = _window_masks(X, groups)
    # OLS is spatially unrestricted, so only one OLS fit is needed. Its K
    # determines how that same fit is decomposed for energy diagnostics.
    candidates = [{"model": "ols", "k": ks[-1], "alpha": 0.0}]
    candidates += [{"model": "restricted", "k": k, "alpha": 0.0} for k in ks]
    candidates += [{"model": "regularized", "k": k, "alpha": a} for k in ks for a in aa]
    all_indices = list(range(len(X)))
    # Validate all folds before fitting so every candidate uses exactly the
    # same partitions and missing training coverage cannot produce partial CV.
    folds = _splits(all_indices, X, groups, ids, n_splits, seed)
    final_training = _training(all_indices, X, groups, ids)
    # Scores are pooled from out-of-fold predictions, but the winning score
    # is also used for selection and is not an independent performance estimate.
    sweep = _sweep(
        folds,
        candidates,
        X,
        Y,
        Q,
        ids,
        block_size,
        masks,
        progress_callback,
        labels,
        hrf_basis,
        hrf_times,
        min_response_energy,
    )
    selected = sweep["selected"]
    final_model = None
    final_diagnostics = None
    final_response_energy = None
    if refit:
        # Recompute the final design factorization using all-run scales rather
        # than reusing a factorization from any smaller training partition.
        design = _design(all_indices, X, final_training["column_scales"])
        final_model = _fit(selected, all_indices, design, Y, Q, block_size)
        setattr(final_model, "feature_labels_", labels)
        final_diagnostics = coefficient_diagnostics(
            final_model, leading_rank=3, block_size=block_size
        )
        if hrf_basis is not None:
            final_response_energy = response_energy_diagnostics(
                final_model,
                labels,
                hrf_basis,
                hrf_times,
                block_size=block_size,
                min_total_energy=min_response_energy,
            )
    return {
        "config": {
            "k_values": ks,
            "alphas": aa,
            "n_splits": n_splits,
            "seed": seed,
            "block_size": block_size,
            "feature_labels": labels,
            "run_ids": ids,
            "scaling": "training condition-block RMS over all training frames and basis columns",
            "objective": "unnormalized squared error plus alpha times complement squared coefficient norm",
            "scoring": "SSE and run-centered SST pooled over held-out frames; finite voxel mean R²",
            "selection_note": (
                "Overall and family winners are selected on these same CV scores; "
                "winning scores can be optimistic and are not independent "
                "generalization estimates. No independent assessment is provided."
            ),
            "window_scoring": (
                "Rows above 1e-10 times each run's condition-block maximum absolute "
                "design value; all-zero blocks omitted; task masks are unions. "
                "Full predictions scored; windows may overlap and include HRF tails. "
                "SST centered within each run/window before pooling; absent windows omitted."
            ),
            "spectrum_note": (
                "Complement coefficient diagnostics use a Gram eigenspectrum; "
                "rank tolerance can discard weak singular directions near sqrt(machine precision)."
            ),
            "basis_provenance": "Q supplied externally; must be independent of task runs",
            "response_energy": response_config,
        },
        "splits": sweep["splits"],
        "results": sweep["results"],
        "selected": selected,
        "selected_by_model": sweep["selected_by_model"],
        "final_training": final_training,
        "final_model": final_model,
        "final_diagnostics": final_diagnostics,
        "final_response_energy": final_response_energy,
    }
