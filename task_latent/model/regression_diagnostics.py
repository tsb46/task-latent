"""Design, prediction-window and raw-coefficient diagnostics.

Window scores describe full-model predictions, not isolated regressor effects.
Coefficient energies and spectra depend on regressor units and correlations;
neither energy nor rank alone establishes new neural dimensions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np


def _normalize_pairs(pairs):
    result = [tuple(pair) for pair in pairs]
    if (
        not result
        or any(
            len(p) != 2 or any(not isinstance(s, str) or not s for s in p)
            for p in result
        )
        or len(set(result)) != len(result)
    ):
        raise ValueError("pairs must contain unique nonempty (task, condition) strings")
    return result


def whole_run_splits(run_conditions, pairs, n_splits=5, seed=0):
    """Partition whole runs; invalid training coverage remains explicitly visible."""
    pairs = _normalize_pairs(pairs)
    conditions = [set(map(tuple, values)) for values in run_conditions]
    if (
        isinstance(n_splits, bool)
        or not isinstance(n_splits, (int, np.integer))
        or not 2 <= n_splits <= len(conditions)
    ):
        raise ValueError("n_splits must be between 2 and the number of runs")
    if any(not c <= set(pairs) for c in conditions):
        raise ValueError("unknown condition in run_conditions")
    order = np.random.default_rng(seed).permutation(len(conditions))
    folds = []
    for val in np.array_split(order, n_splits):
        validation = sorted(map(int, val))
        train = sorted(set(range(len(conditions))) - set(validation))
        covered = set().union(*(conditions[i] for i in train))
        missing = [p for p in pairs if p not in covered]
        folds.append(
            dict(
                train=train,
                validation=validation,
                valid=not missing,
                missing_training_pairs=missing,
            )
        )
    return folds


def design_diagnostics(X_runs, pairs, basis, times, run_conditions):
    """Summarize rank, condition-block energy, association, and run support."""
    pairs = _normalize_pairs(pairs)
    X = [np.asarray(x, dtype=float) for x in X_runs]
    basis, times = np.asarray(basis, dtype=float), np.asarray(times, dtype=float)
    conditions = [set(map(tuple, c)) for c in run_conditions]
    if (
        not X
        or basis.ndim != 2
        or not basis.shape[1]
        or times.shape != (basis.shape[0],)
        or len(times) < 2
        or not np.isfinite(basis).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or len(conditions) != len(X)
    ):
        raise ValueError("invalid basis, times, designs, or run conditions")
    k = basis.shape[1]
    if any(
        x.ndim != 2
        or not x.shape[0]
        or x.shape[1] != len(pairs) * k
        or not np.isfinite(x).all()
        for x in X
    ):
        raise ValueError("invalid run design dimensions or values")
    if any(not c <= set(pairs) for c in conditions):
        raise ValueError("unknown condition in run_conditions")
    for x, c in zip(X, conditions):
        if any(
            p not in c and np.any(x[:, i * k : (i + 1) * k])
            for i, p in enumerate(pairs)
        ):
            raise ValueError("nonzero design block absent from run_conditions")
    stacked = np.vstack(X)
    s = np.linalg.svd(stacked, compute_uv=False)
    threshold = (s[0] if s.size else 0.0) * max(stacked.shape) * np.finfo(float).eps
    rank = int(np.sum(s > threshold))
    blocks = [stacked[:, i * k : (i + 1) * k] for i in range(len(pairs))]
    energy = np.array([np.sum(b * b) for b in blocks])
    association = np.full((len(pairs), len(pairs)), np.nan)
    for i, a in enumerate(blocks):
        for j, b in enumerate(blocks):
            if energy[i] > 0 and energy[j] > 0:
                association[i, j] = np.linalg.norm(a.T @ b, "fro") / np.sqrt(
                    energy[i] * energy[j]
                )
    support = np.array([sum(p in c for c in conditions) for p in pairs])
    cooccurrence = np.array(
        [[sum(a in c and b in c for c in conditions) for b in pairs] for a in pairs]
    )
    warnings = []
    if rank < stacked.shape[1]:
        warnings.append(
            "Task design is rank deficient; coefficients may not be identifiable"
        )
    if np.any(support == 0) or np.any(energy == 0):
        warnings.append(
            "At least one condition has no event support or sampled design energy"
        )
    return dict(
        pairs=pairs,
        singular_values=s,
        rank=rank,
        rank_threshold=float(threshold),
        n_columns=stacked.shape[1],
        condition_number=float(s[0] / s[-1])
        if rank == stacked.shape[1]
        else float("inf"),
        condition_energy=energy,
        block_association=association,
        support_runs=support,
        cooccurrence_runs=cooccurrence,
        unsupported_pairs=[p for p, n in zip(pairs, support) if not n],
        warnings=warnings,
    )


def build_scoring_masks(data):
    """Build independent concatenated-frame metadata masks; bounds are TR indices."""
    if len(data.scan_metadata) != len(data.fmri):
        raise ValueError("Scan metadata and fMRI lists must have equal length")
    total = sum(meta.n_frames for meta in data.scan_metadata)
    masks = {}
    offset = 0
    for meta, y in zip(data.scan_metadata, data.fmri):
        if np.asarray(y).ndim != 2 or y.shape[0] != meta.n_frames:
            raise ValueError(f"Run {meta.scan_index}: inconsistent frame count")
        for label, (start, stop) in meta.condition_onset_offsets.items():
            if not np.isfinite(start) or not np.isfinite(stop) or start > stop:
                raise ValueError(f"Run {meta.scan_index}: invalid bounds for {label}")
            mask = masks.setdefault(label, np.zeros(total, dtype=bool))
            a = max(0, min(meta.n_frames, int(np.floor(start))))
            b = max(0, min(meta.n_frames, int(np.ceil(stop))))
            mask[offset + a : offset + b] = True
        offset += meta.n_frames
    return masks


def score_scoring_masks(
    model,
    X,
    Y,
    masks: Mapping,
    voxel_chunk_size=20000,
    *,
    run_lengths=None,
    return_details=False,
):
    """Return mean finite and voxelwise R² for full predictions in each window.

    With ``run_lengths``, SST is centered separately in each run/window. Masks
    under two frames are omitted; constant targets yield NaN. Set
    ``return_details=True`` for a label-keyed mapping containing SSE, SST,
    MSE, R², finite voxel count, mean R² and window frame/run counts instead.
    """
    X, Y, coef = np.asarray(X), np.asarray(Y), np.asarray(model.coef_)
    if (
        X.ndim != 2
        or Y.ndim != 2
        or X.shape[0] != Y.shape[0]
        or coef.shape != (X.shape[1], Y.shape[1])
        or voxel_chunk_size < 1
    ):
        raise ValueError("X, Y, coefficients, or voxel_chunk_size is invalid")
    lengths = [len(Y)] if run_lengths is None else list(run_lengths)
    if any(not isinstance(n, (int, np.integer)) or n <= 0 for n in lengths) or sum(
        lengths
    ) != len(Y):
        raise ValueError("run_lengths must be positive and sum to the frame count")
    checked = {}
    for label, mask in masks.items():
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (len(Y),):
            raise ValueError(f"invalid scoring mask for {label}")
        if mask.sum() >= 2:
            checked[label] = mask
    scores = {label: np.full(Y.shape[1], np.nan) for label in checked}
    errors = {label: np.zeros(Y.shape[1]) for label in checked}
    totals = {label: np.zeros(Y.shape[1]) for label in checked}
    bounds = np.cumsum([0] + lengths)
    for start in range(0, Y.shape[1], voxel_chunk_size):
        sl = slice(start, min(start + voxel_chunk_size, Y.shape[1]))
        y = np.asarray(Y[:, sl], dtype=float)
        pred = X @ coef[:, sl]
        for label, mask in checked.items():
            sse = np.sum((y[mask] - pred[mask]) ** 2, axis=0)
            sst = np.zeros(y.shape[1])
            for a, b in zip(bounds[:-1], bounds[1:]):
                part = y[a:b][mask[a:b]]
                if len(part):
                    sst += np.sum((part - part.mean(axis=0)) ** 2, axis=0)
            valid = sst > np.finfo(float).eps ** 2 * mask.sum() * np.sum(
                y[mask] ** 2, axis=0
            )
            scores[label][sl] = 1 - np.divide(
                sse, sst, out=np.full_like(sse, np.nan), where=valid
            )
            errors[label][sl] = sse
            totals[label][sl] = sst
    means = {
        label: float(np.mean(v[np.isfinite(v)]))
        if np.isfinite(v).any()
        else float("nan")
        for label, v in scores.items()
    }
    if return_details:
        return {
            label: {
                "sse": errors[label],
                "sst": totals[label],
                "mse": errors[label] / int(mask.sum()),
                "r2": scores[label],
                "r2_mean": means[label],
                "r2_valid_voxels": int(np.isfinite(scores[label]).sum()),
                "frames": int(mask.sum()),
                "runs": sum(
                    bool(np.any(mask[a:b])) for a, b in zip(bounds[:-1], bounds[1:])
                ),
            }
            for label, mask in checked.items()
        }
    return means, scores


def response_energy_diagnostics(
    model, feature_labels, basis, times, *, block_size=2048, min_total_energy=0.0
):
    """Measure condition-level reconstructed HRF energy inside and outside Q.

    Parameters
    ----------
    model : object
        Fitted model with real, finite ``coef_in_`` and ``coef_out_`` arrays,
        both of shape (n_features, n_voxels), in raw-design units. The spatial
        components are assumed orthogonal, as in ``SubspaceRegressor``.
    feature_labels : iterable of tuple
        One (task, condition, basis_index) triple per coefficient row. Task
        and condition are nonempty strings; every pair must contain each
        integer basis index from 0 to n_basis - 1 exactly once.
    basis : array-like, shape (n_times, n_basis)
        Real, finite sampled HRF basis matrix, with at least one column.
    times : array-like, shape (n_times,)
        Finite, strictly increasing sample times; at least two are required.
    block_size : int, default=2048
        Positive maximum number of voxel columns processed at once.
    min_total_energy : float, default=0.0
        Finite nonnegative absolute threshold in integrated response-energy
        units. A condition is valid only when its total exceeds this value.

    Returns
    -------
    dict
        ``conditions`` lists (task, condition) pairs in first-appearance
        order. ``in_energy``, ``out_energy``, ``total_energy`` and
        ``out_fraction`` are arrays aligned with that list; ``valid`` is a
        Boolean array. Energies sum over voxels and integrate over time.
        Invalid condition fractions are NaN. ``valid_conditions`` is the
        number of valid conditions; ``mean_out_fraction`` and
        ``median_out_fraction`` summarize their fractions, or are NaN if none
        are valid. ``overall_in_energy`` and ``overall_out_energy`` sum over
        *all* conditions, including those below the threshold;
        ``overall_out_fraction`` is their ratio, or NaN if their sum is zero.
        The dict also contains ``min_total_energy``, ``time_start``,
        ``time_end``, and an ``integration`` description.

    Raises
    ------
    ValueError
        If inputs, labels, dimensions, or computed energies are invalid or
        nonfinite, or if a quadratic form is materially negative.

    Notes
    -----
    Trapezoidal weights on the supplied grid define ``G = H.T @ W @ H``.
    For each voxel block, energies are sums of ``(G @ b) * b``. This includes
    cross-terms between correlated HRF basis functions without constructing
    time-by-voxel responses. Total energy is the sum of the two component
    energies, using their spatial orthogonality; orthogonality is assumed, not
    rechecked. This is reconstructed response energy, not predictive accuracy
    or evidence of new neural dimensions. Rescaling the design changes raw
    coefficient units and therefore the energy.
    """
    if isinstance(block_size, (bool, np.bool_)) or not isinstance(
        block_size, (int, np.integer)
    ) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if isinstance(min_total_energy, (bool, np.bool_)) or not np.isscalar(
        min_total_energy
    ) or np.iscomplexobj(min_total_energy):
        raise ValueError("min_total_energy must be a finite nonnegative number")
    try:
        min_total_energy = float(cast(Any, min_total_energy))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_total_energy must be a finite nonnegative number") from exc
    if not np.isfinite(min_total_energy) or min_total_energy < 0:
        raise ValueError("min_total_energy must be a finite nonnegative number")

    def real_array(value, name):
        # Reject complex values rather than silently discarding their imaginary
        # part; never cast a full P-by-V coefficient matrix to float64 here.
        try:
            array = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a real numeric array") from exc
        if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
            raise ValueError(f"{name} must be a real numeric array")
        return array

    h = real_array(basis, "basis")
    t = real_array(times, "times")
    if h.ndim != 2 or h.shape[1] == 0 or t.ndim != 1 or t.size < 2 or h.shape[0] != t.size:
        raise ValueError("basis and times must have shapes (n_times, n_basis) and (n_times,)")
    h, t = np.asarray(h, dtype=np.float64), np.asarray(t, dtype=np.float64)
    if not np.isfinite(h).all() or not np.isfinite(t).all():
        raise ValueError("basis and times must contain only finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        dt = np.diff(t)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("times must be strictly increasing with finite intervals")

    try:
        inside = real_array(model.coef_in_, "coef_in_")
        outside = real_array(model.coef_out_, "coef_out_")
    except AttributeError as exc:
        raise ValueError("model must provide coef_in_ and coef_out_") from exc
    if inside.ndim != 2 or inside.shape != outside.shape or not all(inside.shape):
        raise ValueError("coefficient components must have matching nonempty (features, voxels) shapes")
    try:
        labels = list(feature_labels)
    except TypeError as exc:
        raise ValueError("feature_labels must contain one triple per feature") from exc
    if len(labels) != inside.shape[0]:
        raise ValueError("feature_labels must contain one triple per feature")
    groups = {}
    n_basis = h.shape[1]
    for row, label in enumerate(labels):
        if not isinstance(label, (tuple, list)) or len(label) != 3:
            raise ValueError("feature_labels must contain (task, condition, basis_index) triples")
        task, condition, index = label
        if (not isinstance(task, str) or not task or not isinstance(condition, str)
                or not condition or isinstance(index, (bool, np.bool_))
                or not isinstance(index, (int, np.integer)) or not 0 <= index < n_basis):
            raise ValueError("feature labels require nonempty strings and an in-range integer basis index")
        rows = groups.setdefault((task, condition), {})
        if index in rows:
            raise ValueError("each condition must contain each basis index exactly once")
        rows[index] = row
    if any(len(rows) != n_basis for rows in groups.values()):
        raise ValueError("each condition must contain each basis index exactly once")

    # Each interval contributes half its width to each endpoint. Unlike a
    # constant-dt shortcut this also exactly handles irregularly spaced grids.
    weights = np.zeros(t.size, dtype=np.float64)
    weights[:-1] += dt / 2
    weights[1:] += dt / 2
    with np.errstate(over="ignore", invalid="ignore"):
        gram = h.T @ (weights[:, None] * h)
    if not np.isfinite(gram).all():
        raise ValueError("basis Gram matrix exceeds float64 range")

    in_energy = np.zeros(len(groups), dtype=np.float64)
    out_energy = np.zeros(len(groups), dtype=np.float64)
    for i, rows in enumerate(groups.values()):
        ordered_rows = [rows[k] for k in range(n_basis)]
        for start in range(0, inside.shape[1], block_size):
            stop = min(start + block_size, inside.shape[1])
            for coef, energy in ((inside, in_energy), (outside, out_energy)):
                b = np.asarray(coef[ordered_rows, start:stop], dtype=np.float64)
                if not np.isfinite(b).all():
                    raise ValueError("coefficient components must contain only finite values")
                with np.errstate(over="ignore", invalid="ignore"):
                    terms = (gram @ b) * b
                    voxel_energy = np.sum(terms, axis=0)
                    # Bound error before cancellation in both the matrix
                    # product and the final sum, not just the latter.
                    abs_b = np.abs(b)
                    magnitude = np.sum((np.abs(gram) @ abs_b) * abs_b, axis=0)
                if not np.isfinite(voxel_energy).all() or not np.isfinite(magnitude).all():
                    raise ValueError("response energy exceeds float64 range")
                # PSD quadratic forms can round slightly below zero when
                # correlated basis terms cancel. Never hide a larger error.
                tolerance = 16 * np.finfo(np.float64).eps * n_basis * magnitude
                if np.any(voxel_energy < -tolerance):
                    raise ValueError("response energy quadratic form is materially negative")
                with np.errstate(over="ignore", invalid="ignore"):
                    energy[i] += np.maximum(voxel_energy, 0).sum()
                if not np.isfinite(energy[i]):
                    raise ValueError("response energy exceeds float64 range")

    with np.errstate(over="ignore", invalid="ignore"):
        total = in_energy + out_energy
        overall_in = float(in_energy.sum())
        overall_out = float(out_energy.sum())
        overall_total = overall_in + overall_out
    if not np.isfinite(total).all() or not np.isfinite(overall_total):
        raise ValueError("total response energy exceeds float64 range")
    valid = total > min_total_energy
    fraction = np.full(total.shape, np.nan)
    np.divide(out_energy, total, out=fraction, where=valid)
    return {
        "conditions": list(groups),
        "in_energy": in_energy,
        "out_energy": out_energy,
        "total_energy": total,
        "out_fraction": fraction,
        "valid": valid,
        "median_out_fraction": float(np.median(fraction[valid])) if valid.any() else float("nan"),
        "mean_out_fraction": float(np.mean(fraction[valid])) if valid.any() else float("nan"),
        "valid_conditions": int(valid.sum()),
        "overall_in_energy": overall_in,
        "overall_out_energy": overall_out,
        "overall_out_fraction": overall_out / overall_total if overall_total > 0 else float("nan"),
        "min_total_energy": min_total_energy,
        "time_start": float(t[0]),
        "time_end": float(t[-1]),
        "integration": "Trapezoidal integration on the supplied time grid",
    }


def coefficient_diagnostics(model, *, leading_rank=5, block_size=2048):
    """Summarize raw-design energy and the complement spatial SVD.

    Returns singular values, spectral energy, entropy effective rank, leading
    spatial maps (rows) and regressor loadings (columns). Only a P-by-P Gram
    matrix and requested leading maps are formed, never a V-by-V matrix.
    """
    inside, outside = np.asarray(model.coef_in_), np.asarray(model.coef_out_)
    if (
        inside.ndim != 2
        or inside.shape != outside.shape
        or not np.isfinite(inside).all()
        or not np.isfinite(outside).all()
        or not isinstance(block_size, int)
        or block_size < 1
        or not isinstance(leading_rank, int)
        or leading_rank < 0
    ):
        raise ValueError("invalid coefficients, leading_rank, or block_size")
    p, v = outside.shape
    ein, eout = np.zeros(p), np.zeros(p)
    gram = np.zeros((p, p))
    for start in range(0, v, block_size):
        a = np.asarray(inside[:, start : start + block_size], dtype=float)
        b = np.asarray(outside[:, start : start + block_size], dtype=float)
        ein += np.sum(a * a, axis=1)
        eout += np.sum(b * b, axis=1)
        gram += b @ b.T
    eig, u = np.linalg.eigh(gram)
    order = np.argsort(eig)[::-1]
    eig, u = np.maximum(eig[order], 0), u[:, order]
    # Gram eigensolvers cannot reliably resolve singular values below sqrt(eps).
    tol = (eig[0] if eig.size else 0.0) * max(p, 1) * np.finfo(float).eps
    rank = int(np.sum(eig > tol))
    s = np.sqrt(eig[:rank])
    fractions = eig[:rank] / eig[:rank].sum() if rank else np.empty(0)
    effective = float(np.exp(-np.sum(fractions * np.log(fractions)))) if rank else 0.0
    n = min(rank, leading_rank)
    maps = np.empty((n, v))
    for start in range(0, v, block_size):
        maps[:, start : start + block_size] = (
            u[:, :n].T @ outside[:, start : start + block_size]
        ) / s[:n, None]
    total = ein + eout
    ratio = np.divide(eout, total, out=np.full(p, np.nan), where=total > 0)
    overall = float(eout.sum() / total.sum()) if total.sum() > 0 else float("nan")
    return {
        "feature_labels": getattr(model, "feature_labels_", None),
        "in_energy": ein,
        "out_energy": eout,
        "total_energy": total,
        "out_fraction": ratio,
        "overall_in_energy": float(ein.sum()),
        "overall_out_energy": float(eout.sum()),
        "overall_total_energy": float(total.sum()),
        "overall_out_fraction": overall,
        "singular_values": s,
        "spectral_energy_fraction": fractions,
        "rank": rank,
        "effective_rank": effective,
        "spatial_maps": maps,
        "loadings": u[:, :n],
        "rank_tolerance": float(np.sqrt(tol)),
        "stability": {
            "available": False,
            "reason": "A single fit cannot establish stability; compare independently fitted subspaces.",
        },
        "interpretation": "Raw-design coefficient units; correlated regressors may be unidentifiable. Rank and energy do not establish new neural dimensions.",
    }
