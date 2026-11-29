"""Opt-in diagnostics for graph-fused response regression.

Pair order is the order of the contiguous K-column blocks in every X run.
Presence is supplied from events, not inferred from design columns. The lambda
sweep can optionally normalize condition blocks using training runs only.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np


Pair = tuple[str, str]
Array = np.ndarray[Any, np.dtype[Any]]
PairSequence = Sequence[Pair | Sequence[str]]
EstimatorFactory = Callable[..., Any]


def _inputs(
    X_runs: Iterable[Array | Sequence[Sequence[float]]],
    pairs: PairSequence,
    basis: Array | Sequence[Sequence[float]],
    times: Array | Sequence[float],
    Y_runs: Iterable[Array | Sequence[Sequence[float]]] | None = None,
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]] | None = None,
    run_tasks: Iterable[Iterable[str]] | None = None,
) -> tuple[
    list[Array],
    list[Pair],
    Array,
    Array,
    list[Array] | None,
    list[set[Pair]] | None,
    list[set[str]] | None,
]:
    X = [np.asarray(x, dtype=float) for x in X_runs]
    pairs = [tuple(p) for p in pairs]
    B = np.asarray(basis, dtype=float)
    t = np.asarray(times, dtype=float)
    if not X:
        raise ValueError("X_runs must be nonempty")
    if (
        not pairs
        or any(
            len(p) != 2 or any(not isinstance(s, str) or not s for s in p)
            for p in pairs
        )
        or len(set(pairs)) != len(pairs)
    ):
        raise ValueError("pairs must contain unique nonempty (task, condition) strings")
    if (
        B.ndim != 2
        or B.shape[1] == 0
        or t.ndim != 1
        or len(t) != B.shape[0]
        or len(t) < 2
        or not np.isfinite(B).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("basis and strictly increasing finite times must be aligned")
    k = B.shape[1]
    for x in X:
        if (
            x.ndim != 2
            or x.shape[0] == 0
            or x.shape[1] != len(pairs) * k
            or not np.isfinite(x).all()
        ):
            raise ValueError("invalid or nonfinite run design arrays")
    Y = None
    if Y_runs is not None:
        # Preserve input dtype; fMRI can be much larger than the designs.
        Y = [np.asarray(y) for y in Y_runs]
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
            raise ValueError("Y_runs must be finite aligned frames by common voxels")
    conditions = None
    if run_conditions is not None:
        if len(run_conditions) != len(X):
            raise ValueError("run_conditions must align with runs")
        conditions = [set(map(tuple, values)) for values in run_conditions]
        known = set(pairs)
        for x, present in zip(X, conditions):
            if not present <= known:
                raise ValueError("run_conditions contains unknown pairs")
            for i, pair in enumerate(pairs):
                if pair not in present and np.any(x[:, i * k : (i + 1) * k] != 0):
                    raise ValueError("nonzero block absent from run_conditions")
    tasks = None
    if run_tasks is not None:
        if len(run_tasks) != len(X):
            raise ValueError("run_tasks must align with runs")
        tasks = [set(v) for v in run_tasks]
        if any(any(not isinstance(s, str) or not s for s in v) for v in tasks):
            raise ValueError("run_tasks must contain nonempty task strings")
        if conditions is not None and any(
            not {p[0] for p in c} <= task for c, task in zip(conditions, tasks)
        ):
            raise ValueError("run_tasks must include every task in run_conditions")
    return X, pairs, B, t, Y, conditions, tasks


def design_diagnostics(
    X_runs: Iterable[Array | Sequence[Sequence[float]]],
    pairs: PairSequence,
    basis: Array | Sequence[Sequence[float]],
    times: Array | Sequence[float],
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]],
) -> dict[str, Any]:
    """Report raw-design rank, event support, and block association.

    Parameters
    ----------
    X_runs : iterable of array-like
        Run design matrices. Each matrix has ``len(pairs) * basis.shape[1]`` columns.
    pairs : sequence of (str, str)
        Ordered ``(task, condition)`` blocks, matching the columns in every design.
    basis : array-like of shape (n_times, n_basis)
        Basis matrix used to construct the design blocks.
    times : array-like of shape (n_times,)
        Strictly increasing finite physical times corresponding to ``basis`` rows.
    run_conditions : iterable of iterable of (str, str)
        Authoritative condition presence for each run.

    Returns
    -------
    dict
        Singular values, rank information, block energy, association, coverage,
        unsupported pairs, and diagnostic warnings.

    Notes
    -----
    Block association is
    ``||X_i.T X_j||_F / (||X_i||_F ||X_j||_F)``, not canonical correlation.

    Examples
    --------
    >>> import numpy as np
    >>> basis = np.eye(2)
    >>> pairs = [("TaskA", "Face")]
    >>> X = np.ones((4, 2))
    >>> result = design_diagnostics([X], pairs, basis, [0.0, 1.0], [[pairs[0]]])
    >>> result["rank"] >= 1
    True
    """
    if run_conditions is None:
        raise ValueError("run_conditions is required for event-based coverage")
    X, pairs, B, _, _, conditions, _ = _inputs(
        X_runs, pairs, basis, times, run_conditions=run_conditions
    )
    k = B.shape[1]
    stacked = np.vstack(X)
    s = np.linalg.svd(stacked, compute_uv=False)
    raw_norm = np.sqrt(sum(np.sum(x * x) for x in X))
    threshold = (
        max(s[0] if s.size else 0.0, raw_norm)
        * max(stacked.shape)
        * np.finfo(float).eps
    )
    rank = int(np.sum(s > threshold))
    energy = np.array(
        [
            sum(np.sum(x[:, i * k : (i + 1) * k] ** 2) for x in X)
            for i in range(len(pairs))
        ]
    )
    association = np.full((len(pairs), len(pairs)), np.nan)
    for i, j in combinations(range(len(pairs)), 2):
        if energy[i] > threshold**2 and energy[j] > threshold**2:
            value = np.linalg.norm(
                stacked[:, i * k : (i + 1) * k].T @ stacked[:, j * k : (j + 1) * k],
                "fro",
            ) / np.sqrt(energy[i] * energy[j])
            association[i, j] = association[j, i] = value
    for i in range(len(pairs)):
        if energy[i] > threshold**2:
            association[i, i] = (
                np.linalg.norm(
                    stacked[:, i * k : (i + 1) * k].T @ stacked[:, i * k : (i + 1) * k],
                    "fro",
                )
                / energy[i]
            )
    support = np.array([sum(pair in c for c in conditions) for pair in pairs])
    cooccurrence = np.array(
        [[sum(a in c and b in c for c in conditions) for b in pairs] for a in pairs]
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
        "singular_values": s,
        "rank": rank,
        "rank_threshold": float(threshold),
        "n_columns": stacked.shape[1],
        "condition_number": float(s[0] / s[-1])
        if rank == stacked.shape[1]
        else float("inf"),
        "raw_energy": energy,
        "association": association,
        "support_runs": support,
        "cooccurrence_runs": cooccurrence,
        "graph_edge_count": len(pairs) * (len(pairs) - 1) // 2,
        "unsupported_pairs": [p for p, count in zip(pairs, support) if not count],
        "warnings": notices,
    }


def whole_run_splits(
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]],
    pairs: PairSequence,
    n_splits: int = 5,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Partition runs deterministically and validate training coverage.

    Parameters
    ----------
    run_conditions : iterable of iterable of (str, str)
        Authoritative condition presence for each run.
    pairs : sequence of (str, str)
        Complete set of condition pairs that must occur in training folds.
    n_splits : int, default=5
        Number of cross-validation folds. Must be between 2 and the run count.
    seed : int, default=0
        Random seed used to generate the deterministic partition.

    Returns
    -------
    list of dict
        Training and validation run indices plus coverage status and missing pairs.

    Notes
    -----
    Input run ordering must be stable. Rejected folds are returned explicitly and
    are never repaired or silently scored with validation responses.

    Examples
    --------
    >>> pairs = [("TaskA", "Face"), ("TaskA", "Scene")]
    >>> conditions = [[pairs[0], pairs[1]], [pairs[0], pairs[1]], [pairs[0], pairs[1]]]
    >>> folds = whole_run_splits(conditions, pairs, n_splits=3, seed=7)
    >>> len(folds)
    3
    """
    pairs = [tuple(p) for p in pairs]
    if len(set(pairs)) != len(pairs) or not pairs:
        raise ValueError("pairs must be nonempty and unique")
    conditions = [set(map(tuple, c)) for c in run_conditions]
    if not 2 <= n_splits <= len(conditions):
        raise ValueError("n_splits must be between 2 and the number of runs")
    if any(not c <= set(pairs) for c in conditions):
        raise ValueError("unknown condition in run_conditions")
    order = np.random.default_rng(seed).permutation(len(conditions))
    all_runs = set(range(len(conditions)))
    folds = []
    for val in np.array_split(order, n_splits):
        validation = sorted(map(int, val))
        train = sorted(all_runs - set(validation))
        covered = set().union(*(conditions[i] for i in train))
        missing = [p for p in pairs if p not in covered]
        folds.append(
            {
                "train": train,
                "validation": validation,
                "valid": not missing,
                "missing_training_pairs": missing,
            }
        )
    return folds


def _factory(factory):
    if factory is None:
        try:
            from task_latent.model.fused_regression import (
                FusedResponseRegressorSCS,
            )
        except ImportError as exc:
            raise ImportError(
                "FusedResponseRegressorSCS is not available; supply estimator_factory or install the fused estimator"
            ) from exc
        return FusedResponseRegressorSCS
    return factory


def _fit(factory, lam, B, t, X, Y, options):
    model = factory(lambda_fusion=lam, basis=B, times=t, **options)
    model.fit(X, Y)
    if np.asarray(model.coef_).shape != (X[0].shape[1], Y[0].shape[1]):
        raise ValueError("estimator coef_ does not match design and voxel dimensions")
    return model


def _converged(model, n_voxels):
    value = np.asarray(model.converged_, dtype=bool)
    if value.ndim == 0:
        return np.full(n_voxels, bool(value))
    if value.shape != (n_voxels,):
        raise ValueError("converged_ must be scalar or one value per voxel")
    return value.copy()


def _informative(Y, indices, batch_size):
    v = Y[0].shape[1]
    centered_energy = np.zeros(v)
    raw_energy = np.zeros(v)
    n = 0
    for i in indices:
        n += Y[i].shape[0]
        for start in range(0, v, batch_size):
            sl = slice(start, min(v, start + batch_size))
            y = Y[i][:, sl]
            centered = y - y.mean(axis=0)
            centered_energy[sl] += np.sum(centered**2, axis=0)
            raw_energy[sl] += np.sum(y**2, axis=0)
    return centered_energy > np.finfo(float).eps * n * raw_energy


def _weights(times):
    d = np.diff(times)
    return np.r_[d[0] / 2, (d[:-1] + d[1:]) / 2, d[-1] / 2]


def _curve_factor(basis, times):
    # QR gives R.T @ R = basis.T @ W @ basis, including singular bases,
    # without forming the Gram matrix or requiring an estimator attribute.
    weighted_basis = np.sqrt(_weights(times))[:, None] * basis
    return np.linalg.qr(weighted_basis, mode="r")


def _voxel_roi(v, voxel_indices):
    roi = np.zeros(v, dtype=bool)
    if voxel_indices is None:
        roi[:] = True
    else:
        idx = np.asarray(voxel_indices)
        if (
            idx.ndim != 1
            or (idx.size and not np.issubdtype(idx.dtype, np.integer))
            or (idx.size and np.any(idx < 0))
            or (idx.size and np.any(idx >= v))
            or len(np.unique(idx)) != len(idx)
        ):
            raise ValueError("voxel_indices must be unique valid integer indices")
        roi[idx.astype(int)] = True
    return roi


def _distances(coef, factor, i, j, k, sl):
    diff = coef[i * k : (i + 1) * k, sl] - coef[j * k : (j + 1) * k, sl]
    return np.linalg.norm(factor @ diff, axis=0)


def fusion_summary(
    model: Any,
    pairs: PairSequence,
    basis: Array | Sequence[Sequence[float]],
    times: Array | Sequence[float],
    informative_mask: Array | Sequence[bool],
    fusion_tolerance: float,
    voxel_batch_size: int = 128,
    voxel_indices: Array | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Summarize physical-space distances between fitted response curves.

    Parameters
    ----------
    model : object
        Fitted estimator exposing ``coef_``, ``converged_``, and pair-block columns.
    pairs : sequence of (str, str)
        Ordered pair blocks in ``model.coef_``.
    basis : array-like of shape (n_times, n_basis)
        Basis used to construct coefficient curves.
    times : array-like of shape (n_times,)
        Strictly increasing physical times.
    informative_mask : array-like of shape (n_voxels,)
        Boolean mask identifying voxels with usable response variation.
    fusion_tolerance : float
        Maximum integrated curve distance counted as fused.
    voxel_batch_size : int, default=128
        Number of voxels processed in each batch.
    voxel_indices : array-like of int, optional
        Optional ROI voxel indices. ``None`` selects all voxels.

    Returns
    -------
    dict
        Tolerance, eligible voxel count, and per-edge fusion statistics.

    Examples
    --------
    >>> # An estimator with coefficient and convergence arrays may be used directly.
    >>> class Model:
    ...     coef_ = np.ones((4, 2))
    ...     converged_ = True
    >>> basis = np.eye(2)
    >>> summary = fusion_summary(Model(), [("A", "x"), ("B", "y")], basis,
    ...                         [0.0, 1.0], [True, True], 1e-4)
    >>> summary["informative_converged_voxels"]
    2
    """
    B, t = np.asarray(basis, float), np.asarray(times, float)
    coef = np.asarray(model.coef_)
    if B.ndim != 2 or coef.ndim != 2:
        raise ValueError("basis and coefficients must be two-dimensional")
    v, k = coef.shape[1], B.shape[1]
    mask = np.asarray(informative_mask, dtype=bool)
    if (
        mask.shape != (v,)
        or fusion_tolerance < 0
        or not np.isfinite(fusion_tolerance)
        or voxel_batch_size < 1
    ):
        raise ValueError("invalid informative mask, tolerance, or batch size")
    if (
        coef.shape[0] != len(pairs) * k
        or t.shape != (B.shape[0],)
        or len(t) < 2
        or not np.isfinite(B).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("incompatible coefficients, basis, pairs, or times")
    mask = mask & _converged(model, v) & _voxel_roi(v, voxel_indices)
    count = int(mask.sum())
    factor = _curve_factor(B, t)
    edges = []
    for i, j in combinations(range(len(pairs)), 2):
        total, fused = 0.0, 0
        for start in range(0, v, voxel_batch_size):
            sl = slice(start, min(v, start + voxel_batch_size))
            if not np.any(mask[sl]):
                continue
            d = _distances(coef, factor, i, j, k, sl)[mask[sl]]
            total += float(d.sum())
            fused += int(np.sum(d <= fusion_tolerance))
        edges.append(
            {
                "pair_i": pairs[i],
                "pair_j": pairs[j],
                "n_voxels": count,
                "fused_count": fused,
                "fused_fraction": fused / count if count else np.nan,
                "mean_distance": total / count if count else np.nan,
            }
        )
    return {
        "tolerance": fusion_tolerance,
        "informative_converged_voxels": count,
        "edges": edges,
    }


def _score_init(v: int) -> dict[str, Any]:
    return {key: np.zeros(v) for key in ("ssr", "sst", "raw_energy")} | {
        "frames": 0,
        "runs": 0,
    }


def _score_finish(score: dict[str, Any]) -> dict[str, Any]:
    threshold = np.finfo(float).eps * score["frames"] * score["raw_energy"]
    valid = score["sst"] > threshold
    score["r2"] = np.full_like(score["sst"], np.nan)
    score["r2"][valid] = 1 - score["ssr"][valid] / score["sst"][valid]
    score["r2_valid_voxels"] = int(valid.sum())
    return score


def lambda_sweep(
    X_runs: Iterable[Array | Sequence[Sequence[float]]],
    Y_runs: Iterable[Array | Sequence[Sequence[float]]],
    pairs: PairSequence,
    basis: Array | Sequence[Sequence[float]],
    times: Array | Sequence[float],
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]],
    run_tasks: Iterable[Iterable[str]],
    lambdas: Iterable[float],
    n_splits: int = 5,
    seed: int = 0,
    estimator_factory: EstimatorFactory | None = None,
    estimator_options: Mapping[str, Any] | None = None,
    voxel_batch_size: int = 128,
    fusion_tolerance: float = 1e-4,
    verbose: bool = False,
    normalize_train_design: bool = False,
) -> dict[str, Any]:
    """Evaluate graph-fusion strengths with whole-run cross-validation.

    Parameters
    ----------
    X_runs : iterable of array-like
        Run design matrices.
    Y_runs : iterable of array-like
        Run response matrices, with one common voxel column count.
    pairs : sequence of (str, str)
        Ordered pair blocks in each design matrix.
    basis : array-like of shape (n_times, n_basis)
        Response basis.
    times : array-like of shape (n_times,)
        Strictly increasing physical times.
    run_conditions : iterable of iterable of (str, str)
        Authoritative condition presence for each run.
    run_tasks : iterable of iterable of str
        Authoritative task identities for each run.
    lambdas : iterable of float
        Nonnegative fusion strengths to evaluate.
    n_splits : int, default=5
        Number of whole-run validation folds.
    seed : int, default=0
        Deterministic split seed.
    estimator_factory : callable, optional
        Estimator class or factory used for fitting.
    estimator_options : mapping, optional
        Additional keyword arguments passed to the estimator factory.
    voxel_batch_size : int, default=128
        Number of voxels processed per batch.
    fusion_tolerance : float, default=1e-4
        Integrated curve-distance threshold for fusion summaries.
    verbose : bool, default=False
        Print lambda, fold, run, convergence, fusion, and R-squared progress.
    normalize_train_design : bool, default=False
        Normalize each condition block by its pooled training-run Frobenius
        norm; apply those same scales to held-out runs. This works for raw
        designs or designs already scaled by a common per-condition factor.

    Returns
    -------
    dict
        Split records and held-out pooled R-squared results for every lambda.

    Notes
    -----
    Supplied runs are assumed to have already received any desired preprocessing.
    R-squared uses response energy centered within each held-out run.

    Examples
    --------
    >>> # Requires a fitted-estimator factory in practice.
    >>> lambdas = [0.0, 1.0]
    >>> all(x >= 0 for x in lambdas)
    True
    """
    if run_conditions is None or run_tasks is None:
        raise ValueError("run_conditions and run_tasks are required")
    X, pairs, B, t, Y, conditions, _ = _inputs(
        X_runs, pairs, basis, times, Y_runs, run_conditions, run_tasks
    )
    assert Y is not None and conditions is not None
    if (
        voxel_batch_size < 1
        or not np.isfinite(fusion_tolerance)
        or fusion_tolerance < 0
    ):
        raise ValueError("invalid voxel_batch_size or fusion_tolerance")
    lambdas = [float(x) for x in lambdas]
    if not lambdas or any(not np.isfinite(x) or x < 0 for x in lambdas):
        raise ValueError("lambdas must be finite and nonnegative")
    folds = whole_run_splits(conditions, pairs, n_splits, seed)
    energies = None
    if normalize_train_design:
        k = B.shape[1]
        energies = np.array(
            [
                [np.sum(x[:, i * k : (i + 1) * k] ** 2) for i in range(len(pairs))]
                for x in X
            ]
        )
    factory = _factory(estimator_factory)
    options = dict(estimator_options or {})
    v = Y[0].shape[1]
    results = []
    for lam_index, lam in enumerate(lambdas, start=1):
        if verbose:
            print(
                f"[lambda_sweep] lambda {lam_index}/{len(lambdas)}: lambda_fusion={lam:g}"
            )
        overall = _score_init(v)
        fold_results = []
        for fold_index, fold in enumerate(folds, start=1):
            if verbose:
                print(
                    f"  fold {fold_index}/{len(folds)} "
                    f"train={fold['train']} validation={fold['validation']}"
                )
            if not fold["valid"]:
                if verbose:
                    print(
                        "    skipped: missing training coverage "
                        f"{fold['missing_training_pairs']}"
                    )
                fold_results.append({**fold, "status": "missing_training_coverage"})
                continue
            train, val = fold["train"], fold["validation"]
            column_scales = None
            scales = None
            if energies is not None:
                scales = np.sqrt(energies[train].sum(axis=0))
                if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
                    fold_results.append(
                        {**fold, "status": "zero_training_design_energy"}
                    )
                    continue
                column_scales = np.repeat(scales, B.shape[1])
            train_X = (
                [X[i] / column_scales for i in train]
                if column_scales is not None
                else [X[i] for i in train]
            )
            model = _fit(
                factory,
                lam,
                B,
                t,
                train_X,
                [Y[i] for i in train],
                options,
            )
            converged = _converged(model, v)
            informative = _informative(Y, train, voxel_batch_size)
            fusion = fusion_summary(
                model, pairs, B, t, informative, fusion_tolerance, voxel_batch_size
            )
            for i in val:
                if verbose:
                    print(f"    validation_run={i} evaluating {Y[i].shape[0]} frames")
                run_ssr = np.zeros(v)
                run_sst = np.zeros(v)
                run_raw = np.zeros(v)
                validation_X = (
                    X[i] / column_scales if column_scales is not None else X[i]
                )
                overall["frames"] += Y[i].shape[0]
                overall["runs"] += 1
                for start in range(0, v, voxel_batch_size):
                    sl = slice(start, min(v, start + voxel_batch_size))
                    y = Y[i][:, sl]
                    pred = np.asarray(model.predict_task(validation_X, voxel_slice=sl))
                    if pred.shape != y.shape or not np.isfinite(pred).all():
                        raise ValueError("predict_task returned invalid predictions")
                    centered = y - y.mean(axis=0)
                    ssr = np.sum((y - pred) ** 2, axis=0)
                    sst = np.sum(centered**2, axis=0)
                    raw = np.sum(y**2, axis=0)
                    overall["ssr"][sl] += ssr
                    overall["sst"][sl] += sst
                    overall["raw_energy"][sl] += raw
                    run_ssr[sl] += ssr
                    run_sst[sl] += sst
                    run_raw[sl] += raw
                run_threshold = np.finfo(float).eps * Y[i].shape[0] * run_raw
                run_valid = run_sst > run_threshold
                run_r2 = np.full(v, np.nan)
                run_r2[run_valid] = 1 - run_ssr[run_valid] / run_sst[run_valid]
                finite_run_r2 = run_r2[np.isfinite(run_r2)]
                mean_run_r2 = (
                    float(finite_run_r2.mean()) if finite_run_r2.size else float("nan")
                )
                if verbose:
                    print(
                        f"      mean_finite_r2={mean_run_r2:.6f} "
                        f"valid_voxels={int(run_valid.sum())}/{v}"
                    )
            if verbose:
                fused_fraction = [
                    edge["fused_fraction"]
                    for edge in fusion["edges"]
                    if np.isfinite(edge["fused_fraction"])
                ]
                mean_fused = (
                    float(np.mean(fused_fraction)) if fused_fraction else float("nan")
                )
                print(
                    f"    fold_stats converged={int(converged.sum())}/{v} "
                    f"nonconverged={int((~converged).sum())}/{v} "
                    f"mean_edge_fused_fraction={mean_fused:.6f}"
                )
            fold_results.append(
                {
                    **fold,
                    "status": "scored",
                    "converged_voxels": int(converged.sum()),
                    "nonconverged_voxels": int((~converged).sum()),
                    "fusion": fusion,
                    **(
                        {"training_design_scales": scales} if scales is not None else {}
                    ),
                }
            )
        finished = _score_finish(overall)
        if verbose:
            r2 = np.asarray(finished["r2"], dtype=float)
            finite = r2[np.isfinite(r2)]
            mean_r2 = float(finite.mean()) if finite.size else float("nan")
            print(
                f"  lambda_stats mean_finite_r2={mean_r2:.6f} "
                f"valid_voxels={finished['r2_valid_voxels']}/{v} "
                f"runs={finished['runs']}"
            )
        results.append(
            {
                "lambda_fusion": lam,
                "overall": finished,
                "folds": fold_results,
            }
        )
    return {
        "splits": folds,
        "results": results,
        "scoring": "held-out overall R2; pooled within-run centered SST",
        "normalize_train_design": normalize_train_design,
    }


def infer_task_families(
    tasks: Iterable[str],
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Infer exploratory task families from first CamelCase tokens.

    Parameters
    ----------
    tasks : iterable of str
        Task labels to group.
    overrides : mapping of str to str, optional
        Explicit family names for known tasks.

    Returns
    -------
    dict
        Mapping from each task label to its inferred or overridden family.

    Notes
    -----
    Digits are removed before matching CamelCase tokens. The result is exploratory
    and not evidence of an externally defined task ontology.

    Examples
    --------
    >>> infer_task_families(["ArchiSpatial1", "ArchiSocial2"])
    {'ArchiSocial': 'archi', 'ArchiSpatial': 'archi'}
    """
    tasks = sorted(set(tasks))
    overrides = dict(overrides or {})
    if set(overrides) - set(tasks) or any(
        not isinstance(x, str) or not x.strip() for x in overrides.values()
    ):
        raise ValueError("family overrides must map known tasks to nonempty strings")
    result = {}
    for task in tasks:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task labels must be nonempty strings")
        cleaned = re.sub(r"\d+", "", task.strip())
        tokens = re.findall(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[A-Z]+", cleaned)
        inferred = tokens[0].casefold() if tokens else task.casefold()
        result[task] = overrides.get(task, inferred)
    return result


def composition_stability(
    X_runs: Iterable[Array | Sequence[Sequence[float]]],
    Y_runs: Iterable[Array | Sequence[Sequence[float]]],
    pairs: PairSequence,
    basis: Array | Sequence[Sequence[float]],
    times: Array | Sequence[float],
    run_conditions: Iterable[Iterable[Pair | Sequence[str]]] | None,
    run_tasks: Iterable[Iterable[str]] | None,
    lambdas: Iterable[float],
    level: str = "task",
    family_overrides: Mapping[str, str] | None = None,
    estimator_factory: EstimatorFactory | None = None,
    estimator_options: Mapping[str, Any] | None = None,
    voxel_batch_size: int = 128,
    fusion_tolerance: float = 1e-4,
    voxel_indices: Array | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Measure curve sensitivity to removing each task or task family.

    Each lambda is evaluated by refitting the full composition and every
    in-sample holdout composition. Comparisons are not held-out predictions.

    Parameters
    ----------
    X_runs : iterable of array-like
        Run design matrices.
    Y_runs : iterable of array-like
        Run response matrices with a common voxel dimension.
    pairs : sequence of (str, str)
        Ordered pair blocks in each design matrix.
    basis : array-like of shape (n_times, n_basis)
        Response basis.
    times : array-like of shape (n_times,)
        Strictly increasing physical times.
    run_conditions : iterable of iterable of (str, str)
        Authoritative condition presence for each run.
    run_tasks : iterable of iterable of str
        Authoritative task identities for each run.
    lambdas : iterable of float
        Nonnegative fusion strengths to evaluate.
    level : {"task", "family"}, default="task"
        Unit used for composition holdouts.
    family_overrides : mapping of str to str, optional
        Explicit family mapping for family-level analysis.
    estimator_factory : callable, optional
        Estimator class or factory used for fitting.
    estimator_options : mapping, optional
        Additional keyword arguments passed to the estimator factory.
    voxel_batch_size : int, default=128
        Number of voxels processed per batch.
    fusion_tolerance : float, default=1e-4
        Integrated curve-distance threshold for fusion summaries.
    voxel_indices : array-like of int, optional
        Optional ROI voxel indices. ``None`` selects all voxels.

    Returns
    -------
    dict
        Status, family mapping, ROI count, and per-lambda holdout comparisons.

    Notes
    -----
    The function requires complete, authoritative run-task identities and cannot
    detect missing identities. Family inference is exploratory when enabled.

    Examples
    --------
    >>> # Composition stability is intended for a fitted response design.
    >>> family_map = infer_task_families(["ArchiSpatial", "ArchiSocial"])
    >>> sorted(family_map)
    ['ArchiSocial', 'ArchiSpatial']
    """
    if run_conditions is None or run_tasks is None:
        raise ValueError("run_conditions and run_tasks are required")
    X, pairs, B, t, Y, conditions, tasks = _inputs(
        X_runs, pairs, basis, times, Y_runs, run_conditions, run_tasks
    )
    if (
        level not in ("task", "family")
        or voxel_batch_size < 1
        or not np.isfinite(fusion_tolerance)
        or fusion_tolerance < 0
    ):
        raise ValueError("invalid level, voxel_batch_size, or fusion_tolerance")
    lambdas = [float(x) for x in lambdas]
    if not lambdas or any(not np.isfinite(x) or x < 0 for x in lambdas):
        raise ValueError("lambdas must be finite and nonnegative")
    all_tasks = sorted(set().union(*tasks))
    families = infer_task_families(all_tasks, family_overrides)
    groups = {
        name: {
            task
            for task in all_tasks
            if (task if level == "task" else families[task]) == name
        }
        for name in sorted(set(all_tasks if level == "task" else families.values()))
    }
    if len(all_tasks) < 2:
        return {
            "status": "unavailable",
            "reason": "fewer than two tasks",
            "family_mapping": families,
            "results": [],
        }
    v, k = Y[0].shape[1], B.shape[1]
    roi = _voxel_roi(v, voxel_indices)
    all_indices = list(range(len(X)))
    unavailable = []
    for group, removed_tasks in groups.items():
        kept = [i for i, task in enumerate(tasks) if not task & removed_tasks]
        retained = set().union(*(conditions[i] for i in kept)) if kept else set()
        if retained:
            break
        unavailable.append(
            {
                "group": group,
                "removed_tasks": sorted(removed_tasks),
                "retained_runs": kept,
                "removed_runs": sorted(set(all_indices) - set(kept)),
                "retained_pairs": [],
                "status": "unavailable",
                "reason": "no viable retained runs or conditions",
            }
        )
    else:
        return {
            "status": "unavailable",
            "reason": "no viable retained runs or conditions",
            "level": level,
            "family_mapping": families,
            "family_mapping_is_exploratory": True,
            "fusion_tolerance": fusion_tolerance,
            "roi_voxel_count": int(roi.sum()),
            "results": [
                {"lambda_fusion": lam, "holdouts": [dict(h) for h in unavailable]}
                for lam in lambdas
            ],
        }
    factory = _factory(estimator_factory)
    options = dict(estimator_options or {})
    factor = _curve_factor(B, t)
    results = []
    for lam in lambdas:
        full = _fit(factory, lam, B, t, X, Y, options)
        full_conv = _converged(full, v)
        full_info = _informative(Y, all_indices, voxel_batch_size)
        full_coef = np.asarray(full.coef_)
        holdouts = []
        for group, removed_tasks in groups.items():
            kept = [i for i, task in enumerate(tasks) if not task & removed_tasks]
            retained = set().union(*(conditions[i] for i in kept)) if kept else set()
            retained_indices = [i for i, p in enumerate(pairs) if p in retained]
            record = {
                "group": group,
                "removed_tasks": sorted(removed_tasks),
                "retained_runs": kept,
                "removed_runs": sorted(set(all_indices) - set(kept)),
                "retained_pairs": [pairs[i] for i in retained_indices],
            }
            if not kept or not retained_indices:
                holdouts.append(
                    {
                        **record,
                        "status": "unavailable",
                        "reason": "no viable retained runs or conditions",
                    }
                )
                continue
            columns = np.concatenate(
                [np.arange(i * k, (i + 1) * k) for i in retained_indices]
            )
            reduced = _fit(
                factory,
                lam,
                B,
                t,
                [X[i][:, columns] for i in kept],
                [Y[i] for i in kept],
                options,
            )
            reduced_coef = np.asarray(reduced.coef_)
            reduced_conv = _converged(reduced, v)
            mask = (
                roi
                & full_conv
                & reduced_conv
                & full_info
                & _informative(Y, kept, voxel_batch_size)
            )
            count = int(mask.sum())
            curve_changes = []
            for local, original in enumerate(retained_indices):
                total = 0.0
                for start in range(0, v, voxel_batch_size):
                    sl = slice(start, min(v, start + voxel_batch_size))
                    if not np.any(mask[sl]):
                        continue
                    diff = factor @ (
                        full_coef[original * k : (original + 1) * k, sl]
                        - reduced_coef[local * k : (local + 1) * k, sl]
                    )
                    d = np.linalg.norm(diff, axis=0)
                    total += float(d[mask[sl]].sum())
                curve_changes.append(
                    {
                        "pair": pairs[original],
                        "mean_curve_distance": total / count if count else np.nan,
                    }
                )
            edge_changes = []
            for a, b in combinations(range(len(retained_indices)), 2):
                full_fused = reduced_fused = changed = 0
                full_distance = reduced_distance = 0.0
                for start in range(0, v, voxel_batch_size):
                    sl = slice(start, min(v, start + voxel_batch_size))
                    if not np.any(mask[sl]):
                        continue
                    d1 = _distances(
                        full_coef,
                        factor,
                        retained_indices[a],
                        retained_indices[b],
                        k,
                        sl,
                    )[mask[sl]]
                    d2 = _distances(reduced_coef, factor, a, b, k, sl)[mask[sl]]
                    f1, f2 = d1 <= fusion_tolerance, d2 <= fusion_tolerance
                    full_fused += int(f1.sum())
                    reduced_fused += int(f2.sum())
                    changed += int((f1 != f2).sum())
                    full_distance += float(d1.sum())
                    reduced_distance += float(d2.sum())
                edge_changes.append(
                    {
                        "pair_i": pairs[retained_indices[a]],
                        "pair_j": pairs[retained_indices[b]],
                        "full_fused_fraction": full_fused / count if count else np.nan,
                        "retained_fused_fraction": reduced_fused / count
                        if count
                        else np.nan,
                        "changed_fraction": changed / count if count else np.nan,
                        "full_mean_distance": full_distance / count
                        if count
                        else np.nan,
                        "retained_mean_distance": reduced_distance / count
                        if count
                        else np.nan,
                    }
                )
            holdouts.append(
                {
                    **record,
                    "status": "compared",
                    "eligible_voxels": count,
                    "full_nonconverged_voxels": int((~full_conv).sum()),
                    "retained_nonconverged_voxels": int((~reduced_conv).sum()),
                    "curve_changes": curve_changes,
                    "edge_changes": edge_changes,
                }
            )
        results.append({"lambda_fusion": lam, "holdouts": holdouts})
    viable = any(
        h["status"] == "compared" for result in results for h in result["holdouts"]
    )
    return {
        "status": "ok" if viable else "unavailable",
        "reason": None if viable else "no viable retained runs or conditions",
        "level": level,
        "family_mapping": families,
        "family_mapping_is_exploratory": True,
        "fusion_tolerance": fusion_tolerance,
        "roi_voxel_count": int(roi.sum()),
        "results": results,
    }
