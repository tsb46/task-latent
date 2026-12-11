"""Task-aligned rotations of an independently estimated spatial subspace."""

from collections import Counter

import numpy as np


def task_aligned_rotation(model, feature_labels, basis, times, *, block_size=2048):
    """Rotate the rest basis by uncentered, task-balanced response energy.

    Each task has equal weight, divided equally among its conditions. The
    modeled response of each condition is reconstructed on the supplied HRF
    grid in raw-design units. Its squared amplitude is integrated using the
    trapezoidal rule; no centering or per-condition energy normalization is
    applied. The returned condition energies and curves are *unweighted*.

    The rotation is descriptive and does not change the fitted model. Columns
    of ``spatial_maps`` are orthonormal, including arbitrary zero-energy axes;
    degenerate or near-degenerate eigenvalues do not identify individual axes.
    Fractions are NaN if all response energy is zero. K=0 is supported.
    """
    if (
        isinstance(block_size, (bool, np.bool_))
        or not isinstance(block_size, (int, np.integer))
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer")

    def real_array(value, name):
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
            raise ValueError(f"{name} must be real and numeric")
        return array

    q = real_array(model.Q, "Q")
    coef = real_array(model.coef_in_, "coef_in_")
    h = np.asarray(real_array(basis, "basis"), dtype=np.float64)
    t = np.asarray(real_array(times, "times"), dtype=np.float64)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] > q.shape[0]:
        raise ValueError("Q must have shape (voxels, components)")
    q = np.asarray(q, dtype=np.float64)
    if not np.isfinite(q).all() or not np.allclose(
        q.T @ q, np.eye(q.shape[1]), rtol=1e-5, atol=1e-6
    ):
        raise ValueError("Q must be finite and orthonormal")
    if coef.ndim != 2 or coef.shape[1] != q.shape[0] or coef.shape[0] == 0:
        raise ValueError("coef_in_ must have shape (features, voxels)")
    if (
        h.ndim != 2
        or h.shape[1] == 0
        or t.ndim != 1
        or t.size < 2
        or h.shape[0] != t.size
    ):
        raise ValueError("basis and times must have shapes (times, basis) and (times,)")
    with np.errstate(over="ignore", invalid="ignore"):
        dt = np.diff(t)
    if (
        not np.isfinite(h).all()
        or not np.isfinite(t).all()
        or not np.isfinite(dt).all()
        or np.any(dt <= 0)
    ):
        raise ValueError("basis and strictly increasing times must be finite")

    labels = list(feature_labels)
    if len(labels) != coef.shape[0]:
        raise ValueError("feature_labels must contain one triple per feature")
    groups = {}
    for row, label in enumerate(labels):
        if not isinstance(label, (tuple, list)) or len(label) != 3:
            raise ValueError(
                "feature_labels must contain (task, condition, basis_index) triples"
            )
        task, condition, index = label
        if (
            not isinstance(task, str)
            or not task
            or not isinstance(condition, str)
            or not condition
            or isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < h.shape[1]
        ):
            raise ValueError("invalid task, condition, or basis index")
        rows = groups.setdefault((task, condition), {})
        if index in rows:
            raise ValueError(
                "each condition must contain each basis index exactly once"
            )
        rows[index] = row
    if any(len(rows) != h.shape[1] for rows in groups.values()):
        raise ValueError("each condition must contain each basis index exactly once")

    # Project in voxel blocks instead of constructing a V-by-V projector.
    coordinates = np.zeros((coef.shape[0], q.shape[1]), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, q.shape[0], block_size):
            block = np.asarray(coef[:, start : start + block_size], dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError("coef_in_ must contain only finite values")
            coordinates += block @ q[start : start + block_size]
    if not np.isfinite(coordinates).all():
        raise ValueError("coefficient projection exceeds float64 range")

    pairs = list(groups)
    counts = Counter(task for task, _ in pairs)
    weights = np.array([1.0 / (len(counts) * counts[task]) for task, _ in pairs])
    time_weights = np.zeros(t.size)
    time_weights[:-1] += dt / 2
    time_weights[1:] += dt / 2
    with np.errstate(over="ignore", invalid="ignore"):
        curves = np.stack(
            [
                h @ coordinates[[rows[k] for k in range(h.shape[1])]]
                for rows in groups.values()
            ]
        )
        moment = np.einsum("c,cti,t,ctj->ij", weights, curves, time_weights, curves)
    if not np.isfinite(curves).all() or not np.isfinite(moment).all():
        raise ValueError("response energy exceeds float64 range")
    moment = moment / 2 + moment.T / 2
    if q.shape[1]:
        values, rotation = np.linalg.eigh(moment)
        order = np.argsort(values)[::-1]
        values = np.maximum(values[order], 0)
        rotation = rotation[:, order]
        maps = q @ rotation
        # Fix signs using voxel coordinates, not arbitrary original PCA signs.
        signs = np.where(
            maps[np.argmax(np.abs(maps), axis=0), np.arange(q.shape[1])] < 0, -1.0, 1.0
        )
        rotation *= signs
        maps *= signs
    else:
        values = np.empty(0)
        rotation = np.empty((0, 0))
        maps = np.empty((q.shape[0], 0))
    rotated_curves = curves @ rotation
    with np.errstate(over="ignore", invalid="ignore"):
        energy = np.einsum(
            "ctk,t,ctk->ck", rotated_curves, time_weights, rotated_curves
        )
    if not np.isfinite(energy).all():
        raise ValueError("condition energy exceeds float64 range")
    with np.errstate(over="ignore", invalid="ignore"):
        total = values.sum()
    if not np.isfinite(total):
        raise ValueError("total response energy exceeds float64 range")
    fractions = values / total if total > 0 else np.full(values.shape, np.nan)
    return {
        "conditions": pairs,
        "weights": weights,
        "times": t.copy(),
        "rotation": rotation,
        "spatial_maps": maps,
        "eigenvalues": values,
        "energy_fractions": fractions,
        "condition_energy": energy,
        "condition_curves": rotated_curves,
        "weighting": "Equal task weight, divided equally among conditions within each task",
        "centering": "None; energy is relative to the modeled zero response",
        "integration": "Trapezoidal integration on the supplied HRF grid",
        "scope": "In-sample descriptive diagnostic; not held-out predictive performance",
    }
