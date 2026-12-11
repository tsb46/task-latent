"""Design-matrix construction shared by the fitting and tuning CLIs."""

from __future__ import annotations

import numpy as np

from task_latent.constants import SLICE_TIMING_REF
from task_latent.dataset.loader import Dataset
from task_latent.model.basis import HRFBasis, convolve_event_with_basis


def default_hrf() -> HRFBasis:
    return HRFBasis(
        duration_sec=30.0,
        knots_per_sec=0.5,
        knot_spacing="uniform",
        basis_type="cr",
        zero_at_onset=True,
    ).create()


def build_run_designs(
    data: Dataset, hrf_basis: HRFBasis, regressor_type: str = "duration"
) -> tuple[list[np.ndarray], list[tuple[str, str, int]], dict[tuple[str, str], float]]:
    """Per-run designs with columns ordered by (task, condition, basis index).

    Each task-condition block is divided by one Frobenius norm pooled over all
    runs (design only, never fMRI), so coefficients are shared across runs.
    Returns the designs, feature labels and the applied scales.
    """
    n_basis = hrf_basis.basis.shape[1]
    pairs = sorted(
        {
            p
            for ev in data.events
            if not ev.empty
            for p in zip(ev["task"], ev["trial_type"])
        }
    )
    if not pairs:
        raise ValueError("No modeled task events were found")
    labels = [(task, cond, k) for task, cond in pairs for k in range(n_basis)]
    cols = {pair: slice(i * n_basis, (i + 1) * n_basis) for i, pair in enumerate(pairs)}

    X_runs = []
    for meta, events in zip(data.scan_metadata, data.events):
        X = np.zeros((meta.n_frames, len(labels)))
        if not events.empty:
            for pair, group in events.groupby(["task", "trial_type"]):
                X[:, cols[pair]], _ = convolve_event_with_basis(  # type: ignore[index]
                    event_df=group,
                    tr=meta.tr,
                    n_frames=meta.n_frames,
                    basis=hrf_basis,
                    slicetime_ref=SLICE_TIMING_REF,
                    regressor_type=regressor_type,  # type: ignore[arg-type]
                )
        X_runs.append(X)

    scales = {
        pair: float(np.sqrt(sum(np.sum(X[:, sl] ** 2) for X in X_runs)))
        for pair, sl in cols.items()
    }
    for pair, scale in scales.items():
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f"No finite design signal for task-condition {pair}")
        for X in X_runs:
            X[:, cols[pair]] /= scale
    return X_runs, labels, scales


def window_masks(
    X_runs: list[np.ndarray], labels: list[tuple[str, str, int]]
) -> dict[tuple[str, ...], list[np.ndarray | None]]:
    """Per-run frame masks where a condition's (or task's) regressors are active.

    Keys are ``(task, condition)`` and ``(task,)``. Windows include HRF tails
    and may overlap, so their scores are descriptive, not additive.
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for i, (task, cond, _) in enumerate(labels):
        groups.setdefault((task, cond), []).append(i)
    windows: dict[tuple[str, ...], list[np.ndarray | None]] = {}
    for run, X in enumerate(X_runs):
        for pair, cols in groups.items():
            block = np.abs(X[:, cols])
            if block.max() == 0:
                continue
            mask = (block > 1e-10 * block.max()).any(axis=1)
            for key in (pair, pair[:1]):
                masks = windows.setdefault(key, [None] * len(X_runs))
                masks[run] = mask if masks[run] is None else masks[run] | mask
    return windows


def condition_responses(
    model,
    hrf_basis: HRFBasis,
    labels: list[tuple[str, str, int]],
    scales: dict[tuple[str, str], float],
    dt: float,
) -> dict[tuple[str, str], np.ndarray]:
    """Predicted (time, voxel) response to a unit-area impulse for each condition."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("response dt must be positive and finite")
    n_times = len(np.arange(0, hrf_basis.duration_sec + dt, dt))
    delta = np.zeros(n_times)
    delta[0] = 1.0
    delta_basis = hrf_basis.project(delta, tr=dt)
    position = {label: i for i, label in enumerate(labels)}
    responses = {}
    for pair, scale in scales.items():
        X_unit = np.zeros((n_times, len(labels)))
        cols = [position[(*pair, k)] for k in range(delta_basis.shape[1])]
        X_unit[:, cols] = delta_basis / scale
        responses[pair] = model.predict(X_unit)
    return responses
