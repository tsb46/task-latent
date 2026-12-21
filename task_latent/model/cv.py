"""Model-agnostic whole-run cross-validation for stacked fMRI responses.

Any estimator with ``fit(X, Y)`` and ``predict(X)`` can be tuned: pass a
factory (usually the class) and a hyperparameter grid whose keys are the
factory's keyword arguments. Runs are never split across folds, and R² is
centered within each held-out run before pooling.

``cross_validate`` returns ``config``, ``splits``, ``results`` (one record per
candidate with ``params``, pooled ``metrics``, ``folds`` and ``by_window``) and
``selected`` (the best ``params``). Scores used for selection are optimistic
for the winner and are not an independent estimate of generalization.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any, TypeVar

import numpy as np

WindowKey = TypeVar("WindowKey", bound=Hashable)
Windows = Mapping[WindowKey, Sequence["np.ndarray | None"]]


def param_candidates(param_grid: Mapping[str, Any] | Sequence[Mapping[str, Any]]):
    """Expand a grid ``{name: values}`` (Cartesian product) or explicit dict list."""
    if isinstance(param_grid, Mapping):
        values = [
            list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]
            for v in param_grid.values()
        ]
        if any(not v for v in values):
            raise ValueError("every hyperparameter needs at least one value")
        return [dict(zip(param_grid, combo)) for combo in itertools.product(*values)]
    candidates = [dict(p) for p in param_grid]
    if not candidates:
        raise ValueError("param_grid must contain at least one candidate")
    return candidates


def run_splits(n_runs: int, n_splits: int, seed: int = 0) -> list[dict[str, list[int]]]:
    """Randomly partition run indices into ``n_splits`` disjoint validation folds."""
    if not 2 <= n_splits <= n_runs:
        raise ValueError(f"n_splits must be between 2 and the {n_runs} runs")
    order = np.random.default_rng(seed).permutation(n_runs)
    return [
        {
            "train": sorted(int(i) for i in np.setdiff1d(order, fold)),
            "validation": sorted(int(i) for i in fold),
        }
        for fold in np.array_split(order, n_splits)
    ]


def _empty(n_voxels: int) -> dict[str, Any]:
    return {
        "sse": np.zeros(n_voxels),
        "sst": np.zeros(n_voxels),
        "energy": np.zeros(n_voxels),
        "frames": 0,
        "runs": 0,
    }


def _add(stats: dict[str, Any], y: np.ndarray, pred: np.ndarray) -> None:
    stats["sse"] += np.sum((y - pred) ** 2, axis=0)
    stats["sst"] += np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    stats["energy"] += np.sum(y * y, axis=0)
    stats["frames"] += len(y)
    stats["runs"] += 1


def _merge(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key in dst:
        dst[key] += src[key]


def _finish(stats: dict[str, Any], keep_voxels: bool = True) -> dict[str, Any]:
    """Turn pooled sums into R²/MSE; voxels with negligible SST get NaN R²."""
    sse, sst = stats["sse"], stats["sst"]
    valid = sst > np.finfo(float).eps ** 2 * stats["frames"] * stats["energy"]
    r2 = 1 - np.divide(sse, sst, out=np.full_like(sse, np.nan), where=valid)
    out = {
        "r2_mean": float(r2[valid].mean()) if valid.any() else float("nan"),
        "mse_mean": float(sse.mean() / stats["frames"]),
        "r2_valid_voxels": int(valid.sum()),
        "frames": stats["frames"],
        "runs": stats["runs"],
    }
    return {**out, "r2": r2, "mse": sse / stats["frames"]} if keep_voxels else out


def _accumulate_runs(predict, X_runs, Y_runs, indices, windows, overall, by_window):
    for i in indices:
        y = np.asarray(Y_runs[i], dtype=np.float64)
        pred = np.asarray(predict(X_runs[i]), dtype=np.float64)
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError("predict returned invalid predictions")
        _add(overall, y, pred)
        for name, masks in windows.items():
            mask = masks[i]
            if mask is not None and mask.any():
                stats = by_window.setdefault(name, _empty(y.shape[1]))
                _add(stats, y[mask], pred[mask])


def score_runs(
    predict: Callable[[np.ndarray], np.ndarray],
    X_runs: Sequence[np.ndarray],
    Y_runs: Sequence[np.ndarray],
    windows: Windows[WindowKey] | None = None,
    indices: Sequence[int] | None = None,
) -> tuple[dict[str, Any], dict[WindowKey, dict[str, Any]]]:
    """Score ``predict`` on runs; returns overall and per-window R²/MSE.

    ``windows`` maps a label to one boolean frame mask (or ``None``) per run.
    Window SST is centered within each run's window, so windows may overlap.
    """
    indices = range(len(X_runs)) if indices is None else indices
    overall = _empty(Y_runs[0].shape[1])
    by_window: dict[WindowKey, dict[str, Any]] = {}
    _accumulate_runs(
        predict, X_runs, Y_runs, indices, windows or {}, overall, by_window
    )
    return _finish(overall), {k: _finish(v) for k, v in by_window.items()}


def _validate(X_runs, Y_runs, windows, run_ids):
    X = [np.asarray(x) for x in X_runs]
    Y = [np.asarray(y) for y in Y_runs]
    if not X or len(X) != len(Y):
        raise ValueError("X_runs and Y_runs must be nonempty and aligned")
    p, v = X[0].shape[1], Y[0].shape[1]
    for x, y in zip(X, Y):
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != p or y.shape != (len(x), v):
            raise ValueError("runs must be 2D with matching frames, features, voxels")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("runs must be finite")
    windows = dict(windows or {})
    if any(len(masks) != len(X) for masks in windows.values()):
        raise ValueError("each window needs one mask (or None) per run")
    ids = list(range(len(X))) if run_ids is None else list(run_ids)
    if len(ids) != len(X) or len(set(ids)) != len(ids):
        raise ValueError("run_ids must be unique and aligned with runs")
    return X, Y, windows, ids


def cross_validate(
    model_factory: Callable[..., Any],
    param_grid: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    X_runs: Sequence[np.ndarray],
    Y_runs: Sequence[np.ndarray],
    *,
    n_splits: int = 5,
    seed: int = 0,
    run_ids: Sequence[Hashable] | None = None,
    windows: Windows[WindowKey] | None = None,
    diagnostics: Callable[[Any], Mapping[str, Any]] | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Select hyperparameters by whole-run CV on pooled held-out voxel R².

    Parameters
    ----------
    model_factory : callable
        Called as ``model_factory(**params)``; the result needs ``fit(X, Y)``
        (on stacked training runs) and ``predict(X)``.
    param_grid : mapping or sequence of mappings
        ``{name: values}`` expands to a Cartesian product; a list of dicts is
        used as given. Exact ties go to the earliest candidate.
    X_runs, Y_runs : sequences of arrays
        Per-run designs ``(T_i, P)`` and fMRI ``(T_i, V)``.
    windows : mapping, optional
        Label -> per-run boolean frame masks for descriptive window scores.
    diagnostics : callable, optional
        Called with each fitted model; its returned dict is stored in the fold
        record and passed to ``progress``.
    progress : callable, optional
        Receives one event dict after each fit.
    """
    X, Y, windows, ids = _validate(X_runs, Y_runs, windows, run_ids)
    candidates = param_candidates(param_grid)
    splits = run_splits(len(X), n_splits, seed)
    for split in splits:
        split["train_ids"] = [ids[i] for i in split["train"]]
        split["validation_ids"] = [ids[i] for i in split["validation"]]
    n_voxels = Y[0].shape[1]

    results = []
    for c, params in enumerate(candidates, start=1):
        pooled, by_window, folds = _empty(n_voxels), {}, []
        for f, split in enumerate(splits, start=1):
            model = model_factory(**params)
            model.fit(
                np.vstack([X[i] for i in split["train"]]),
                np.vstack([Y[i] for i in split["train"]]),
            )
            fold = _empty(n_voxels)
            _accumulate_runs(
                model.predict, X, Y, split["validation"], windows, fold, by_window
            )
            _merge(pooled, fold)
            metrics = _finish(fold, keep_voxels=False)
            if diagnostics is not None:
                metrics.update(diagnostics(model))
            folds.append({"validation": split["validation"], **metrics})
            if progress is not None:
                progress(
                    {
                        "candidate": c,
                        "n_candidates": len(candidates),
                        "params": params,
                        "fold": f,
                        "n_folds": len(splits),
                        **metrics,
                    }
                )
        results.append(
            {
                "params": params,
                "metrics": _finish(pooled),
                "folds": folds,
                "by_window": {
                    k: _finish(v, keep_voxels=False) for k, v in by_window.items()
                },
            }
        )

    scores = [r["metrics"]["r2_mean"] for r in results]
    if not np.isfinite(scores).all():
        raise ValueError("a candidate has no finite pooled held-out R²")
    return {
        "config": {
            "n_splits": n_splits,
            "seed": seed,
            "param_grid": candidates,
            "run_ids": ids,
            "scoring": "pooled held-out voxel R²; SST centered within each run",
        },
        "splits": splits,
        "results": results,
        "selected": dict(results[int(np.argmax(scores))]["params"]),
    }
