"""Test whether task/rest subspace similarity reflects ongoing activity.

Compares per-run task betas with (1) a pseudo-task null, where task designs are
fit to held-out rest runs, and (2) a cross-run estimate that is free of ongoing
activity. Only load trusted fit directories: they contain pickles.

Shapes in docstrings: T frames, V voxels, P regressors, R runs, K rest PCs,
Q measures (or, for compressed data, dimensions).
"""

import argparse
import csv
import json
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")  # write files without a display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy.optimize import linear_sum_assignment
from scipy.stats import zscore

from task_latent.dataset.loader import DataLoader, Dataset, ScanMetadata
from task_latent.io.spatial import mask_geometry
from task_latent.model import evoked as ev
from task_latent.model.basis import HRFBasis
from task_latent.model.design import build_run_designs, default_hrf
from task_latent.model.nn_regression import NuclearNormRegressor
from task_latent.model.pca import SpatialPCA

# Numbers of rest PCs to report, and the one used for headline results.
KS = (1, 3, 5, 10, 20)
PRIMARY_K = 10
# Fitted-signal energy is primary; raw betas are a sensitivity check.
UNITS = ("signal", "beta")
# Fewest runs that give usable cross-run pairs and split-half rest PCs.
MIN_TASK_RUNS = 5
MIN_HALF_RUNS = 3
# Name of the group that combines all tasks.
JOINT = "all"
# Figure colors: real task, pseudo-task, cross-run; then text and grid lines.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

Label = tuple[str, str, int]  # (task, condition, basis index)
Scales = dict[tuple[str, str], float]  # (task, condition) -> design norm
Key = tuple[str, str]  # (units, task group)
RunInfo = ScanMetadata | SimpleNamespace


@dataclass
class TaskDesign:
    """Designs of one task, restricted to the regressors it uses.

    Attributes
    ----------
    name : str
        Task label.
    runs : list of int
        Indices of the task's runs in the loaded dataset.
    cols : ndarray, shape (P,)
        Indices of the task's regressors in the full design.
    maps : list of ndarray, shape (P, T)
        Per-run matrices that turn BOLD data into OLS betas.
    L : ndarray, shape (P, P)
        Signal metric: ``||L.T @ B||**2`` is the mean squared fitted signal.
    distinct : ndarray of bool, shape (R, R)
        Run pairs that do not share near-identical trial timing.
    """

    name: str
    runs: list[int]
    cols: np.ndarray
    maps: list[np.ndarray]
    L: np.ndarray
    distinct: np.ndarray


# ------------------------------------------------------------------ designs


def task_designs(
    X_runs: Sequence[np.ndarray],
    metas: Sequence[RunInfo],
    drift_cutoff: float | None,
    max_condition: float,
) -> list[TaskDesign]:
    """Group runs by task and precompute what is needed to estimate their betas.

    Parameters
    ----------
    X_runs : sequence of ndarray, shape (T, P)
        Design matrix of every run, with columns for all tasks.
    metas : sequence of ScanMetadata or SimpleNamespace
        Matching run information; ``label`` and ``tr`` are used.
    drift_cutoff : float or None
        Remove cosine drifts below this frequency in Hz. None removes only an
        intercept.
    max_condition : float
        Largest accepted condition number of a single-run design.

    Returns
    -------
    list of TaskDesign
        One entry per task, in order of first appearance.

    Raises
    ------
    ValueError
        If a task has too few runs, or a single-run design is rank-deficient or
        badly conditioned.
    """
    out = []
    for name in dict.fromkeys(m.label for m in metas):
        runs = [i for i, m in enumerate(metas) if m.label == name]
        if len(runs) < MIN_TASK_RUNS:
            raise ValueError(
                f"too few runs for task {name!r}: {len(runs)}, need {MIN_TASK_RUNS}"
            )
        # Keep only the regressors that are active in at least one of these runs.
        cols = np.flatnonzero(np.any([np.any(X_runs[i] != 0, 0) for i in runs], axis=0))
        X = [X_runs[i][:, cols] for i in runs]
        Q = [
            ev.nuisance_basis(len(x), metas[i].tr, drift_cutoff)
            for x, i in zip(X, runs)
        ]
        try:
            maps = [ev.ols_map(x, q, max_condition) for x, q in zip(X, Q)]
        except ValueError as error:
            raise ValueError(f"task {name!r}: {error}") from error
        out.append(
            TaskDesign(
                name, runs, cols, maps, ev.signal_metric(X, Q), ev.distinct_pairs(X, Q)
            )
        )
    return out


def _physical(labels: Sequence[Label], scales: Scales) -> np.ndarray:
    """Return column factors that undo the scaling of ``build_run_designs``.

    Parameters
    ----------
    labels : list of tuple
        ``(task, condition, basis index)`` of every design column.
    scales : dict
        ``(task, condition)`` to the norm its regressors were divided by.

    Returns
    -------
    ndarray, shape (P,)
        Multiply design columns by these, or divide betas by them.
    """
    return np.array([scales[lab[:2]] for lab in labels])


def common_designs(
    X_runs: Sequence[np.ndarray], labels: Sequence[Label], scales: Scales
) -> list[np.ndarray]:
    """Build one HRF basis per task by summing its conditions' unscaled regressors.

    Parameters
    ----------
    X_runs : sequence of ndarray, shape (T, P)
        Condition-specific design of every run.
    labels : list of tuple
        ``(task, condition, basis index)`` of every design column.
    scales : dict
        ``(task, condition)`` to the norm its regressors were divided by.

    Returns
    -------
    list of ndarray, shape (T, n_tasks * n_basis)
        Common-response design of every run.

    Notes
    -----
    Equivalent to labelling every trial of a task as one condition, so each
    voxel has a single response shared by all conditions.
    """
    n_basis = max(k for *_, k in labels) + 1
    factors = _physical(labels, scales)
    out = []
    for X in X_runs:
        blocks = []
        for task in dict.fromkeys(lab[0] for lab in labels):
            cols = [i for i, lab in enumerate(labels) if lab[0] == task]
            # Conditions are contiguous blocks of n_basis columns: sum matching columns.
            block = (X * factors)[:, cols]
            blocks.append(block.reshape(len(X), -1, n_basis).sum(axis=1))
        out.append(np.hstack(blocks))
    return out


def rest_designs(
    data: Dataset,
    hrf: HRFBasis,
    regressor_type: str,
    scales: Scales,
    labels: Sequence[Label],
    rest_tr: float,
    rest_frames: int,
) -> tuple[list[np.ndarray], list[SimpleNamespace], int]:
    """Rebuild the task designs on the rest sampling grid.

    Parameters
    ----------
    data : Dataset
        Loaded task runs; only events and run information are used.
    hrf : HRFBasis
        HRF basis of the task designs.
    regressor_type : {'duration', 'onset'}
        How events are turned into regressors.
    scales : dict
        ``(task, condition)`` to the norm its regressors were divided by.
    labels : list of tuple
        ``(task, condition, basis index)`` of every design column.
    rest_tr : float
        Repetition time of the rest runs, in seconds.
    rest_frames : int
        Number of frames available in every rest run.

    Returns
    -------
    X_runs : list of ndarray, shape (n_frames, P)
        Designs whose betas have the same units as those of the task runs.
    metas : list of SimpleNamespace
        Run information (``label``, ``tr``, ``n_frames``) on the rest grid.
    n_frames : int
        Number of rest frames to use, after cropping to the task duration.
    """
    # Crop rest to the shortest task run. The small constant guards against
    # floating-point error when the durations match exactly.
    seconds = min(m.n_frames * m.tr for m in data.scan_metadata)
    n_frames = min(rest_frames, int(np.floor(seconds / rest_tr + 1e-6)))
    metas = [
        SimpleNamespace(label=m.label, tr=rest_tr, n_frames=n_frames)
        for m in data.scan_metadata
    ]
    # Only the events and run information are used to build designs.
    rest_grid = cast(Dataset, SimpleNamespace(events=data.events, scan_metadata=metas))
    X_runs, _, new = build_run_designs(rest_grid, hrf, regressor_type)
    # The rebuilt designs have their own scales; convert to those of the task.
    ratio = np.array([new[lab[:2]] / scales[lab[:2]] for lab in labels])
    return [X * ratio for X in X_runs], metas, n_frames


def split_rest(metas: Sequence[RunInfo]) -> list[list[int]]:
    """Split rest runs into two halves.

    Parameters
    ----------
    metas : sequence of ScanMetadata or SimpleNamespace
        Rest run information; ``session`` is used.

    Returns
    -------
    list of list of int
        Run indices of each half.

    Raises
    ------
    ValueError
        If either half has too few runs.

    Notes
    -----
    Whole sessions alternate between halves, so that runs of one session are never
    in both. With a single session, runs alternate instead.
    """
    sessions = list(dict.fromkeys(m.session for m in metas))
    if len(sessions) > 1:
        side = [sessions.index(m.session) % 2 for m in metas]
    else:
        side = [i % 2 for i in range(len(metas))]
    halves = [[i for i, s in enumerate(side) if s == h] for h in (0, 1)]
    if min(map(len, halves)) < MIN_HALF_RUNS:
        raise ValueError(f"too few rest runs: need {MIN_HALF_RUNS} in each half")
    return halves


# --------------------------------------------------------------- estimation


def component_stats(
    means: Sequence[np.ndarray], Ws: Sequence[np.ndarray]
) -> dict[str, np.ndarray]:
    """Compare the leading spatial components of mean betas with the rest PCs.

    Parameters
    ----------
    means : sequence of ndarray, shape (P, V)
        Run-averaged betas, one array per task; they are stacked.
    Ws : list of ndarray, shape (V, K)
        Orthonormal rest PCs, one array per rest half.

    Returns
    -------
    dict
        ``sv``: leading singular values, zero-padded; ``cosines``: principal-angle
        cosines of the top ``PRIMARY_K`` components; ``mean_cosine_by_k``: mean cosine
        for every K in ``KS``. Cosines are averaged over the entries of ``Ws``.
    """
    # Directions that matter spatially are the right singular vectors.
    s, V = ev.top_components(np.vstack(means), max(KS))
    cos = np.mean(
        [
            ev.principal_cosines(V[:, :PRIMARY_K], W[:, :PRIMARY_K], PRIMARY_K)
            for W in Ws
        ],
        0,
    )
    by_k = [
        np.mean([ev.principal_cosines(V[:, :k], W[:, :k], k).mean() for W in Ws])
        for k in KS
    ]
    # A small design can have fewer components than max(KS).
    sv = np.zeros(max(KS))
    sv[: len(s)] = s[: max(KS)]
    return {"sv": sv, "cosines": cos, "mean_cosine_by_k": np.array(by_k)}


def in_units(B: np.ndarray, L: np.ndarray, unit: str) -> np.ndarray:
    """Express betas in fitted-signal or raw-beta units.

    Parameters
    ----------
    B : ndarray, shape (R, P, V)
        Per-run betas.
    L : ndarray, shape (P, P)
        Signal metric from ``signal_metric``.
    unit : {'signal', 'beta'}
        ``'signal'`` applies ``L.T``; ``'beta'`` returns ``B`` unchanged.

    Returns
    -------
    ndarray, shape (R, P, V)
        Betas whose squared norm is the energy in the requested units.
    """
    return np.einsum("qp,rpv->rqv", L.T, B, optimize=True) if unit == "signal" else B


def run_betas(
    designs: Sequence[TaskDesign], fmri: Sequence[np.ndarray]
) -> list[np.ndarray]:
    """Estimate OLS betas separately for every run.

    Parameters
    ----------
    designs : list of TaskDesign
        One entry per task.
    fmri : sequence of ndarray, shape (T, V)
        BOLD data of all runs, indexed by ``TaskDesign.runs``.

    Returns
    -------
    list of ndarray, shape (R, P, V)
        Per-run betas of each task, in single precision.
    """
    return [
        np.array([(C @ fmri[i]).astype(np.float32) for C, i in zip(d.maps, d.runs)])
        for d in designs
    ]


def sharing(
    designs: Sequence[TaskDesign],
    commons: Sequence[TaskDesign],
    betas: Sequence[np.ndarray],
    labels: Sequence[Label],
    scales: Scales,
    Ws: Sequence[np.ndarray],
    orders: Sequence[np.ndarray],
    n_voxels: int,
) -> dict[str, dict[str, Any]]:
    """Measure how similar responses are across the conditions of each task.

    Parameters
    ----------
    designs : list of TaskDesign
        Condition-specific designs, one per task.
    commons : list of TaskDesign
        Common-response designs of the same tasks. Only their metric is used.
    betas : list of ndarray, shape (R, P, V)
        Condition-specific per-run betas of each task.
    labels : list of tuple
        ``(task, condition, basis index)`` of every design column.
    scales : dict
        ``(task, condition)`` to the norm its regressors were divided by.
    Ws : list of ndarray, shape (V, K)
        Orthonormal rest PCs, one array per rest half.
    orders : list of ndarray, shape (K,)
        Per half, the order that matches its rest PCs to those of the first half.
    n_voxels : int
        Number of voxels, used to express energy per voxel.

    Returns
    -------
    dict
        Per task: ``n_conditions``; ``same``, ``different`` and ``ratio`` as
        ``(estimate, SE)``; and ``p_different``, the sign-flip p-values of
        ``different``. Measures are those of ``measure_names`` followed by the energy
        outside the top ``PRIMARY_K`` rest PCs.

    Notes
    -----
    The common metric weights every condition's HRF coefficients identically.
    Tasks with one condition are skipped.
    """
    factors = _physical(labels, scales)
    n_basis = max(k for *_, k in labels) + 1
    index = ev.measure_names(max(KS), KS).index(f"subspace_{PRIMARY_K}")
    out = {}
    for d, common, B in zip(designs, commons, betas):
        n_conditions = len(d.cols) // n_basis
        if n_conditions < 2:
            continue
        # Treat every (run, condition) pair as one entry with n_basis coefficients,
        # in physical units so that conditions are comparable.
        single = (B / factors[d.cols][:, None].astype(B.dtype)).reshape(
            -1, n_basis, n_voxels
        )
        single = in_units(single, common.L.astype(B.dtype), "signal")
        gram = np.mean(
            [ev.run_grams(single, W, KS, o) for W, o in zip(Ws, orders)], axis=0
        )
        # Append the energy outside the rest subspace: total minus subspace.
        gram = np.concatenate([gram, gram[:1] - gram[[index]]]) / n_voxels
        same, different = ev.condition_grams(gram, n_conditions)
        out[d.name] = {
            "n_conditions": n_conditions,
            **ev.sharing_ratio(same, different),
            "p_different": ev.sign_flip_test([different]),
        }
    return out


def ratio_is_reliable(result: dict[str, Any], i: int) -> bool:
    """Check that a sharing ratio has a denominator clearly above zero.

    Parameters
    ----------
    result : dict
        One task's entry from ``sharing``.
    i : int
        Index of the measure.

    Returns
    -------
    bool
        True if the same-condition energy exceeds two standard errors.
    """
    value, se = result["same"]
    return value[i] > 2 * se[i]


def groups_of(designs: Sequence[TaskDesign]) -> dict[str, list[int]]:
    """List the task groups to analyze: each task, then all tasks together.

    Parameters
    ----------
    designs : list of TaskDesign
        One entry per task.

    Returns
    -------
    dict
        Group name to indices into ``designs``. The joint group comes last and is
        omitted when there is only one task.
    """
    groups = {d.name: [i] for i, d in enumerate(designs)}
    if len(designs) > 1:
        groups[JOINT] = list(range(len(designs)))
    return groups


def fit_penalized(
    X_runs: Sequence[np.ndarray],
    Y_runs: Sequence[np.ndarray],
    designs: Sequence[TaskDesign],
    labels: Sequence[Label],
    params: dict[str, Any],
    Ws: Sequence[np.ndarray],
    orders: Sequence[np.ndarray],
    n_voxels: int,
) -> tuple[dict[str, Any], NuclearNormRegressor]:
    """Fit the penalized model of ``cli.main`` and compare it with the rest PCs.

    Parameters
    ----------
    X_runs : sequence of ndarray, shape (T, P)
        Designs of the runs in use, with columns for all tasks.
    Y_runs : sequence of ndarray, shape (T, V)
        Matching data, in voxels or in the space returned by ``compress``.
    designs : list of TaskDesign
        One entry per task.
    labels : list of tuple
        ``(task, condition, basis index)`` of every design column.
    params : dict
        Keyword arguments of ``NuclearNormRegressor``.
    Ws : list of ndarray, shape (V, K)
        Orthonormal rest PCs, one array per rest half.
    orders : list of ndarray, shape (K,)
        Per half, the order that matches its rest PCs to those of the first half.
    n_voxels : int
        Number of voxels, used to express energy per voxel.

    Returns
    -------
    stats : dict
        ``energy``, ``sv``, ``cosines`` and ``rank`` of the fit.
    model : NuclearNormRegressor
        The fitted model.
    """
    X = np.vstack(X_runs)
    # Rescale each condition to unit norm over the runs in use, so that fixed
    # penalties mean the same for real and pseudo-task fits.
    _, block = np.unique([f"{a}\0{b}" for a, b, _ in labels], return_inverse=True)
    norms = np.sqrt(np.bincount(block, weights=(X**2).sum(0)))[block]
    model = NuclearNormRegressor(**params).fit(X / norms, np.vstack(Y_runs))
    # Undo that rescaling before measuring energy in signal units.
    coef = model.coef_ / norms[:, None]
    signal = np.vstack([d.L.T @ coef[d.cols] for d in designs])[None]
    energy = np.mean(
        [ev.run_grams(signal, W, KS, o)[:, 0, 0] for W, o in zip(Ws, orders)], 0
    )
    V = model.Vt_.T
    cos = [
        ev.principal_cosines(V[:, :PRIMARY_K], W[:, :PRIMARY_K], PRIMARY_K) for W in Ws
    ]
    sv = np.zeros(max(KS))
    sv[: min(len(sv), len(model.s_))] = model.s_[: len(sv)]
    return {
        "energy": energy / n_voxels,
        "sv": sv,
        "cosines": np.mean(cos, axis=0),
        "rank": model.get_rank(),
    }, model


def collect(records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Stack a list of result dictionaries into one dictionary of arrays.

    Parameters
    ----------
    records : sequence of dict
        Dictionaries with identical keys and array shapes.

    Returns
    -------
    dict
        Each key's values stacked along a new first axis.
    """
    return {k: np.array([r[k] for r in records]) for k in records[0]}


def pseudo_null(
    designs: Sequence[TaskDesign],
    Yc: Sequence[np.ndarray],
    Wc: np.ndarray,
    order: np.ndarray,
    n_match: Sequence[int],
    n_draws: int,
    n_frames: int,
    drift: float | None,
    rng: np.random.Generator,
    n_voxels: int,
) -> dict[Key, list[dict[str, Any]]]:
    """Draw unpenalized pseudo-task estimates from one held-out rest half.

    Parameters
    ----------
    designs : list of TaskDesign
        Task designs on the rest sampling grid.
    Yc : sequence of ndarray, shape (n_frames, Q)
        Held-out rest runs, compressed.
    Wc : ndarray, shape (Q, K)
        Rest PCs of the other half, in the same compressed space.
    order : ndarray, shape (K,)
        Order that matches these PCs to those of the first half.
    n_match : sequence of int
        Number of runs to draw for each task.
    n_draws : int
        Number of draws.
    n_frames : int
        Number of frames per run, which bounds the circular shifts.
    drift : float or None
        Drift cutoff used for the designs.
    rng : numpy.random.Generator
        Source of randomness; advanced in place.
    n_voxels : int
        Number of voxels, used to express energy per voxel.

    Returns
    -------
    dict
        ``(units, group)`` to one record per draw, with the energies ``naive``,
        ``cross`` and ``within`` (single-run), sign-flip ``p`` and the output of
        ``component_stats``.
    """
    groups = groups_of(designs)
    records = {(u, g): [] for u in UNITS for g in groups}
    for _ in range(n_draws):
        draw = ev.pseudo_assignment(
            [len(d.runs) for d in designs], len(Yc), n_match, n_frames, rng
        )
        betas = []
        for d, triples in zip(designs, draw):
            # Shifting the design permutes its OLS map when only an intercept is
            # removed; with drift terms, shift the rest run instead.
            betas.append(
                np.array(
                    [
                        np.roll(d.maps[i], s, axis=1) @ Yc[r]
                        if drift is None
                        else d.maps[i] @ np.roll(Yc[r], -s, axis=0)
                        for i, r, s in triples
                    ]
                )
            )
        for unit in UNITS:
            B = [in_units(b, d.L, unit) for b, d in zip(betas, designs)]
            # All energies and tests below follow from these small run-by-run matrices.
            grams = [ev.run_grams(b, Wc, KS, order) / n_voxels for b in B]
            means = [b.mean(0) / np.sqrt(n_voxels) for b in B]
            for g, idx in groups.items():
                chosen = [grams[i] for i in idx]
                records[unit, g].append(
                    {
                        "naive": sum(ev.naive_energy(x) for x in chosen),
                        "cross": sum(ev.cross_run_energy(x) for x in chosen),
                        "within": sum(ev.naive_energy(x, 1) for x in chosen),
                        "p": ev.sign_flip_test(
                            chosen, n_samples=500, seed=int(rng.integers(2**31))
                        ),
                        **component_stats([means[i] for i in idx], [Wc]),
                    }
                )
    return records


def real_estimates(
    designs: Sequence[TaskDesign],
    betas: Sequence[np.ndarray],
    Ws: Sequence[np.ndarray],
    orders: Sequence[np.ndarray],
    n_match: Sequence[int],
    n_subsets: int,
    rng: np.random.Generator,
    n_voxels: int,
) -> dict[Key, dict[str, Any]]:
    """Compute naive and cross-run estimates from the real task betas.

    Parameters
    ----------
    designs : list of TaskDesign
        One entry per task.
    betas : list of ndarray, shape (R, P, V)
        Per-run betas of each task.
    Ws : list of ndarray, shape (V, K)
        Orthonormal rest PCs, one array per rest half.
    orders : list of ndarray, shape (K,)
        Per half, the order that matches its rest PCs to those of the first half.
    n_match : sequence of int
        Runs per task used in the pseudo-task null.
    n_subsets : int
        Random run subsets to average when ``n_match`` is below the runs available.
    rng : numpy.random.Generator
        Source of randomness; advanced in place.
    n_voxels : int
        Number of voxels, used to express energy per voxel.

    Returns
    -------
    dict
        ``(units, group)`` to a dictionary with all runs (``summary``, ``p``), pairs
        with distinct timing (``distinct``, ``distinct_p``), estimates matched to the
        null (``naive_matched``, ``matched``), cross-run components
        (``cross_eigenvalues``, ``cross_cosines``, ``cross_maps``) and ``grams``.
    """
    groups = groups_of(designs)
    out = {}
    for unit in UNITS:
        B = [in_units(b, d.L, unit) for b, d in zip(betas, designs)]
        # Every energy is linear in the Grams, so halves can be averaged here.
        grams = [
            np.mean([ev.run_grams(b, W, KS, o) for W, o in zip(Ws, orders)], 0)
            / n_voxels
            for b in B
        ]
        for g, idx in groups.items():
            chosen = [grams[i] for i in idx]
            masks = [designs[i].distinct for i in idx]
            # Match the null's number of runs. With all runs in use there is only one
            # possible subset.
            full = all(n_match[i] == len(B[i]) for i in idx)
            subsets = []
            for _ in range(1 if full else n_subsets):
                means = [
                    B[i][rng.permutation(len(B[i]))[: n_match[i]]].mean(0)
                    / np.sqrt(n_voxels)
                    for i in idx
                ]
                subsets.append(component_stats(means, Ws))
            evals, V = ev.cross_run_components([B[i] for i in idx], max(KS))
            cross_cos = np.mean(
                [
                    ev.principal_cosines(V[:, :PRIMARY_K], W[:, :PRIMARY_K], PRIMARY_K)
                    for W in Ws
                ],
                0,
            )
            # Repeat without run pairs that share near-identical trial timing.
            distinct = ev.energy_summary(chosen, masks)["cross"]
            out[unit, g] = {
                "summary": ev.energy_summary(chosen),
                "p": ev.sign_flip_test(chosen),
                "distinct": distinct,
                "distinct_p": ev.sign_flip_test(chosen, masks),
                "naive_matched": sum(
                    ev.naive_energy(x, n_match[i]) for x, i in zip(chosen, idx)
                ),
                "matched": {k: v.mean(0) for k, v in collect(subsets).items()},
                "cross_eigenvalues": evals / n_voxels,
                "cross_cosines": cross_cos,
                "grams": chosen,
                # Maps are large, so keep them only for the last (joint) group.
                "cross_maps": V[:, :PRIMARY_K]
                if unit == "signal" and g == list(groups)[-1]
                else None,
            }
    return out


# ------------------------------------------------------------------ outputs


def result_rows(
    subject: str,
    dataset: str,
    real: dict[Key, dict[str, Any]],
    pseudo: dict[Key, dict[str, np.ndarray]],
    penalized: dict[str, dict[str, Any]],
    model: str = "condition",
) -> list[dict[str, Any]]:
    """Flatten estimates into long-format rows for ``results.csv``.

    Parameters
    ----------
    subject : str
        Subject label.
    dataset : str
        Dataset name.
    real : dict
        Output of ``real_estimates``.
    pseudo : dict
        ``(units, group)`` to stacked pseudo-task draws, from ``pseudo_null`` and
        ``collect``.
    penalized : dict
        ``real`` and ``pseudo`` results of the penalized fits; empty to skip them.
    model : {'condition', 'common'}, default='condition'
        Response model the estimates come from.

    Returns
    -------
    list of dict
        One row per task, units, metric and measure.
    """
    names = ev.measure_names(max(KS), KS)
    rows = []

    def add(
        task: str,
        units: str,
        metric: str,
        measure: str,
        value: float,
        se: float = np.nan,
        p: float = np.nan,
    ) -> None:
        """Append one row.

        Parameters
        ----------
        task : str
            Task group.
        units : str
            Units of the estimate.
        metric : str
            Name of the quantity.
        measure : str
            Part of the brain space it refers to, such as ``subspace_10`` or ``pc_1``.
        value : float
            Estimate.
        se : float, optional
            Standard error, or standard deviation of the null draws.
        p : float, optional
            P-value.
        """
        kind, _, number = measure.partition("_")
        rows.append(
            {
                "subject": subject,
                "dataset": dataset,
                "model": model,
                "task": task,
                "units": units,
                "metric": metric,
                "K": number if kind == "subspace" else "",
                "PC": number if kind == "pc" else "",
                "measure": measure,
                "value": float(value),
                "se": float(se),
                "p": float(p),
            }
        )

    def add_null(
        task: str,
        units: str,
        metric: str,
        measure: str,
        observed: float,
        null: np.ndarray,
    ) -> None:
        """Append a real estimate and a summary of its pseudo-task distribution.

        Parameters
        ----------
        task : str
            Task group.
        units : str
            Units of the estimate.
        metric : str
            Name of the quantity, used as a prefix.
        measure : str
            Part of the brain space it refers to.
        observed : float
            Real estimate from a matched number of runs.
        null : ndarray, shape (n_draws,)
            Pseudo-task draws.
        """
        add(task, units, f"{metric}_real_matched", measure, observed)
        add(
            task, units, f"{metric}_pseudo_mean", measure, null.mean(), null.std(ddof=1)
        )
        add(task, units, f"{metric}_pseudo_p2.5", measure, np.percentile(null, 2.5))
        add(task, units, f"{metric}_pseudo_p97.5", measure, np.percentile(null, 97.5))
        add(task, units, f"{metric}_pseudo_ge_real", measure, (null >= observed).mean())

    for (unit, task), r in real.items():
        null = pseudo[unit, task]
        # A share is meaningless unless the total energy is above zero.
        reliable = r["p"][0] < 0.05
        for i, name in enumerate(names):
            s = r["summary"]
            add(task, unit, "naive_energy", name, s["naive"][0][i], s["naive"][1][i])
            add(
                task,
                unit,
                "cross_run_energy",
                name,
                s["cross"][0][i],
                s["cross"][1][i],
                r["p"][i],
            )
            add(
                task,
                unit,
                "cross_run_energy_distinct_timing",
                name,
                r["distinct"][0][i],
                r["distinct"][1][i],
                r["distinct_p"][i],
            )
            add(
                task,
                unit,
                "bias_fraction",
                name,
                s["bias_fraction"][0][i],
                s["bias_fraction"][1][i],
            )
            # Index 0 is the total, whose share is 1 by definition.
            if i:
                add(
                    task,
                    unit,
                    "naive_share",
                    name,
                    s["naive_share"][0][i],
                    s["naive_share"][1][i],
                )
                if reliable:
                    add(
                        task,
                        unit,
                        "cross_run_share",
                        name,
                        s["share"][0][i],
                        s["share"][1][i],
                    )
            add_null(
                task,
                unit,
                "naive_energy",
                name,
                r["naive_matched"][i],
                null["naive"][:, i],
            )
            c = null["cross"][:, i]
            add(task, unit, "pseudo_cross_run_energy", name, c.mean(), c.std(ddof=1))
            add(
                task,
                unit,
                "pseudo_false_positive_rate",
                name,
                (null["p"][:, i] <= 0.05).mean(),
            )
        for i in range(PRIMARY_K):
            add_null(
                task,
                unit,
                "cosine",
                f"pair_{i + 1}",
                r["matched"]["cosines"][i],
                null["cosines"][:, i],
            )
            add(task, unit, "cosine_cross_run", f"pair_{i + 1}", r["cross_cosines"][i])
        for i in range(max(KS)):
            add_null(
                task,
                unit,
                "singular_value",
                f"component_{i + 1}",
                r["matched"]["sv"][i],
                null["sv"][:, i],
            )
        for i, k in enumerate(KS):
            add_null(
                task,
                unit,
                "mean_cosine",
                f"subspace_{k}",
                r["matched"]["mean_cosine_by_k"][i],
                null["mean_cosine_by_k"][:, i],
            )
    if penalized:
        # The penalized model is fit to all tasks jointly.
        task = list(real)[-1][1]
        r, null = penalized["real"], penalized["pseudo"]
        for i, name in enumerate(names):
            add_null(
                task,
                "penalized_signal",
                "naive_energy",
                name,
                r["energy"][i],
                null["energy"][:, i],
            )
        for i in range(PRIMARY_K):
            add_null(
                task,
                "penalized_signal",
                "cosine",
                f"pair_{i + 1}",
                r["cosines"][i],
                null["cosines"][:, i],
            )
        for i in range(max(KS)):
            add_null(
                task,
                "penalized_signal",
                "singular_value",
                f"component_{i + 1}",
                r["sv"][i],
                null["sv"][:, i],
            )
        add_null(task, "penalized_signal", "rank", "rank", r["rank"], null["rank"])
    return rows


def sharing_rows(
    subject: str, dataset: str, shared: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Flatten sharing ratios into rows with the columns of ``result_rows``.

    Parameters
    ----------
    subject : str
        Subject label.
    dataset : str
        Dataset name.
    shared : dict
        Output of ``sharing``.

    Returns
    -------
    list of dict
        One row per task, metric and measure. Unreliable ratios are left out.
    """
    names = [*ev.measure_names(max(KS), KS), f"outside_{PRIMARY_K}"]
    rows = []
    for task, result in shared.items():
        for i, name in enumerate(names):
            kind, _, number = name.partition("_")
            for key in ("same", "different", "ratio"):
                if key == "ratio" and not ratio_is_reliable(result, i):
                    continue
                metric = {
                    "same": "cross_run_same_condition",
                    "different": "cross_run_different_condition",
                    "ratio": "sharing_ratio",
                }[key]
                rows.append(
                    {
                        "subject": subject,
                        "dataset": dataset,
                        "model": "sharing",
                        "task": task,
                        "units": "signal",
                        "metric": metric,
                        "K": number if kind in ("subspace", "outside") else "",
                        "PC": number if kind == "pc" else "",
                        "measure": name,
                        "value": float(result[key][0][i]),
                        "se": float(result[key][1][i]),
                        "p": float(result["p_different"][i])
                        if key == "different"
                        else np.nan,
                    }
                )
    return rows


def energy_table(
    real: dict[Key, dict[str, Any]], pseudo: dict[Key, dict[str, np.ndarray]]
) -> list[str]:
    """Format rest-subspace energies as a Markdown table.

    Parameters
    ----------
    real : dict
        Output of ``real_estimates``.
    pseudo : dict
        ``(units, group)`` to stacked pseudo-task draws, from ``pseudo_null`` and
        ``collect``.

    Returns
    -------
    list of str
        Lines of the table, one row per task group.
    """
    i10 = ev.measure_names(max(KS), KS).index(f"subspace_{PRIMARY_K}")
    lines = [
        "| Task | Naive energy in rest subspace | Pseudo-task (mean) | Cross-run | "
        "p (cross-run > 0) | Bias fraction | Cross-run share in rest subspace | "
        "Naive share | Pseudo share |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (unit, task), r in real.items():
        if unit != "signal":
            continue
        s, null = r["summary"], pseudo[unit, task]["naive"]
        share = (
            f"{s['share'][0][i10]:.2f} ± {s['share'][1][i10]:.2f}"
            if r["p"][0] < 0.05
            else "not reported"
        )
        lines.append(
            f"| {task} | {100 * r['naive_matched'][i10]:.3f} | "
            f"{100 * null[:, i10].mean():.3f} | "
            f"{100 * s['cross'][0][i10]:.3f} ± {100 * s['cross'][1][i10]:.3f} | "
            f"{r['p'][i10]:.3g} | "
            f"{s['bias_fraction'][0][i10]:.2f} ± {s['bias_fraction'][1][i10]:.2f} | "
            f"{share} | {s['naive_share'][0][i10]:.2f} | "
            f"{(null[:, i10] / null[:, 0]).mean():.2f} |"
        )
    return lines


def common_section(
    real: dict[Key, dict[str, Any]], pseudo: dict[Key, dict[str, np.ndarray]]
) -> list[str]:
    """Format the common-response section of the summary.

    Parameters
    ----------
    real : dict
        Output of ``real_estimates`` for the common designs.
    pseudo : dict
        Matching pseudo-task draws.

    Returns
    -------
    list of str
        Markdown lines.
    """
    return [
        "",
        "## Common response",
        "",
        "One response per task, shared by all its conditions. Shares refer to this "
        "common response only, not to the whole evoked response.",
        "",
        *energy_table(real, pseudo),
    ]


def sharing_section(shared: dict[str, dict[str, Any]]) -> list[str]:
    """Format the sharing ratios of the summary.

    Parameters
    ----------
    shared : dict
        Output of ``sharing``.

    Returns
    -------
    list of str
        Markdown lines.
    """
    names = [*ev.measure_names(max(KS), KS), f"outside_{PRIMARY_K}"]
    columns = ("total", f"subspace_{PRIMARY_K}", f"outside_{PRIMARY_K}")
    lines = [
        "",
        "## Sharing across conditions",
        "",
        "Cross-run similarity of different conditions relative to the same condition "
        "(1 = one response for all conditions, 0 = unrelated). Not reported where the "
        "same-condition energy is within 2 SE of zero.",
        "",
        "| Task | Conditions | Whole brain | Inside rest subspace | Outside |",
        "|---|---|---|---|---|",
    ]
    for task, result in shared.items():
        cells = []
        for name in columns:
            i = names.index(name)
            value, se = result["ratio"]
            cells.append(
                f"{value[i]:.2f} ± {se[i]:.2f}"
                if ratio_is_reliable(result, i)
                else "not reported"
            )
        lines.append(f"| {task} | {result['n_conditions']} | {' | '.join(cells)} |")
    return lines


def write_summary(
    path: Path,
    args: argparse.Namespace,
    info: dict[str, Any],
    real: dict[Key, dict[str, Any]],
    pseudo: dict[Key, dict[str, np.ndarray]],
    penalized: dict[str, dict[str, Any]],
    common: dict[str, dict] | None = None,
    shared: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Write the readable summary of one subject.

    Parameters
    ----------
    path : pathlib.Path
        Output file.
    args : argparse.Namespace
        Command-line arguments; ``subject`` and ``dataset`` are used.
    info : dict
        Settings and deviations to list.
    real : dict
        Output of ``real_estimates``.
    pseudo : dict
        ``(units, group)`` to stacked pseudo-task draws, from ``pseudo_null`` and
        ``collect``.
    penalized : dict
        ``real`` and ``pseudo`` results of the penalized fits, or empty.
    common : dict, optional
        ``real`` and ``pseudo`` results of the common-response model.
    shared : dict, optional
        Output of ``sharing``.
    """
    i10 = ev.measure_names(max(KS), KS).index(f"subspace_{PRIMARY_K}")
    lines = [
        f"# Evoked vs. ongoing activity: {args.dataset} sub-{args.subject}",
        "",
        "Energies are the mean squared fitted signal, as % of BOLD variance. "
        f"The rest subspace is the top {PRIMARY_K} rest PCs, averaged over two rest "
        "halves. ± is a jackknife SE. The row `all` sums over tasks, so it is not a "
        "percentage of one task's variance.",
        "",
        *energy_table(real, pseudo),
    ]
    lines += [
        "",
        f"## Mean principal-angle cosine, top {PRIMARY_K} components vs. rest PCs",
        "",
        "| Task | Real | Pseudo-task | Cross-run |",
        "|---|---|---|---|",
    ]
    for (unit, task), r in real.items():
        if unit == "signal":
            lines.append(
                f"| {task} | {r['matched']['cosines'].mean():.3f} | "
                f"{pseudo[unit, task]['cosines'].mean():.3f} | "
                f"{r['cross_cosines'].mean():.3f} |"
            )
    if penalized:
        lines.append(
            f"| penalized fit | {penalized['real']['cosines'].mean():.3f} | "
            f"{penalized['pseudo']['cosines'].mean():.3f} | - |"
        )
    if common:
        lines += common_section(common["real"], common["pseudo"])
    if shared:
        lines += sharing_section(shared)
    lines += ["", "## Negative control: cross-run estimate on pseudo-task data", ""]
    for (unit, task), null in pseudo.items():
        if unit == "signal":
            c = null["cross"][:, i10]
            lines.append(
                f"- {task}: energy {100 * c.mean():.4f} (SD {100 * c.std(ddof=1):.4f}), "
                f"false-positive rate {(null['p'][:, i10] <= 0.05).mean():.3f}"
            )
    lines += ["", "## Settings and deviations", ""]
    lines += [f"- {k}: {v}" for k, v in info.items()]
    lines += [
        "",
        "Cross-run energy is time-locked to the task, not necessarily neural. Pseudo "
        "draws reuse the same rest runs, so they are a reference, not exact p-values.",
        "",
    ]
    path.write_text("\n".join(lines))


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply the shared look of all line and point charts.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to style.
    title : str
        Left-aligned title.
    xlabel : str
        Label of the x-axis.
    ylabel : str
        Label of the y-axis.
    """
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def ylabel(task: str) -> str:
    """Return the energy axis label of a task group.

    Parameters
    ----------
    task : str
        Task group.

    Returns
    -------
    str
        Label; the joint group is a sum over tasks, not a percentage.
    """
    return "Sum over tasks of % variance" if task == JOINT else "% of BOLD variance"


def plot_null(
    path: Path,
    real: dict[Key, dict[str, Any]],
    pseudo: dict[Key, dict[str, np.ndarray]],
    title: str,
) -> None:
    """Plot real against pseudo-task singular values and energies.

    Parameters
    ----------
    path : pathlib.Path
        Output file.
    real : dict
        Output of ``real_estimates``.
    pseudo : dict
        ``(units, group)`` to stacked pseudo-task draws, from ``pseudo_null`` and
        ``collect``.
    title : str
        Figure title.
    """
    tasks = [g for u, g in real if u == "signal"]
    names = ev.measure_names(max(KS), KS)
    first = names.index("pc_1")
    fig, axes = plt.subplots(
        len(tasks),
        2,
        figsize=(10, 2.8 * len(tasks)),
        squeeze=False,
        layout="constrained",
    )
    for row, task in zip(axes, tasks):
        r, null = real["signal", task], pseudo["signal", task]
        x = np.arange(1, max(KS) + 1)
        band = np.percentile(null["sv"], [2.5, 97.5], axis=0)
        row[0].fill_between(x, *band, color=ORANGE, alpha=0.25, linewidth=0)
        row[0].plot(
            x, null["sv"].mean(0), color=ORANGE, lw=2, label="Pseudo-task (rest data)"
        )
        row[0].plot(
            x, r["matched"]["sv"], color=BLUE, lw=2, marker="o", ms=4, label="Real task"
        )
        row[0].set_ylim(bottom=0)
        row[0].set_xticks([1, 5, 10, 15, 20])
        _style(row[0], f"{task}: singular values", "Component", "Singular value")
        x = np.arange(1, PRIMARY_K + 1)
        sl = slice(first, first + PRIMARY_K)
        values = 100 * null["naive"][:, sl]
        low, high = np.percentile(values, [2.5, 97.5], axis=0)
        mean = values.mean(0)
        # Percentile intervals can exclude the mean of a skewed distribution.
        err = np.maximum([mean - low, high - mean], 0)
        row[1].errorbar(
            x - 0.2,
            mean,
            err,
            fmt="s",
            ms=5,
            lw=2,
            color=ORANGE,
            label="Pseudo-task (rest data)",
        )
        row[1].plot(
            x, 100 * r["naive_matched"][sl], "o", ms=6, color=BLUE, label="Real task"
        )
        cross, se = r["summary"]["cross"]
        row[1].errorbar(
            x + 0.2,
            100 * cross[sl],
            200 * se[sl],
            fmt="D",
            ms=5,
            lw=2,
            color=AQUA,
            label="Real task, cross-run (±2 SE)",
        )
        row[1].axhline(0, color=MUTED, lw=0.8)
        row[1].set_xticks(x)
        _style(row[1], f"{task}: energy along each rest PC", "Rest PC", ylabel(task))
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper right", ncols=3, frameon=False, fontsize=9
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def energy_curves(
    grams: Sequence[np.ndarray],
    null: dict[str, np.ndarray],
    index: int,
    n_match: int,
    n_subsets: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute energy as a function of the number of runs averaged.

    Parameters
    ----------
    grams : sequence of ndarray, shape (Q, R, R)
        Run-by-run Gram matrices of each task in the group.
    null : dict
        Pseudo-task draws of the group.
    index : int
        Index of the measure to follow.
    n_match : int
        Largest number of runs in the pseudo-task curve.
    n_subsets : int
        Random run subsets behind each 10-90% band.
    rng : numpy.random.Generator
        Source of randomness; advanced in place.

    Returns
    -------
    dict
        Run counts ``n`` and ``pseudo_n``, the mean curves ``naive``, ``cross`` and
        ``pseudo``, and percentile ``bands``.

    Notes
    -----
    Mean curves are exact; only the bands come from random subsets.
    """
    n_max = min(g.shape[-1] for g in grams)
    n = np.arange(1, n_max + 1)
    bands = {"naive": np.full((2, n_max), np.nan), "cross": np.full((2, n_max), np.nan)}
    for m in n:
        naive, cross = [], []
        for _ in range(n_subsets):
            subs = []
            for g in grams:
                keep = rng.permutation(g.shape[-1])[:m]
                subs.append(g[index][np.ix_(keep, keep)])
            naive.append(sum(ev.naive_energy(s) for s in subs))
            if m > 1:
                cross.append(sum(ev.cross_run_energy(s) for s in subs))
        bands["naive"][:, m - 1] = np.percentile(naive, [10, 90])
        if m > 1:
            bands["cross"][:, m - 1] = np.percentile(cross, [10, 90])
    pseudo_n = np.arange(1, n_match + 1)
    # Averaging n runs leaves 1/n of the single-run energy plus the cross-run part.
    w, c = null["within"][:, index].mean(), null["cross"][:, index].mean()
    return {
        "n": n,
        "naive": np.array(
            [sum(ev.naive_energy(g[index], m) for g in grams) for m in n]
        ),
        "cross": np.full(n_max, sum(ev.cross_run_energy(g[index]) for g in grams)),
        "bands": bands,
        "pseudo_n": pseudo_n,
        "pseudo": w / pseudo_n + (pseudo_n - 1) / pseudo_n * c,
    }


def plot_curves(path: Path, curves: dict[str, dict[str, Any]], title: str) -> None:
    """Plot energy in the rest subspace against the number of runs.

    Parameters
    ----------
    path : pathlib.Path
        Output file.
    curves : dict
        Task group to the output of ``energy_curves``.
    title : str
        Figure title.
    """
    fig, axes = plt.subplots(
        1,
        len(curves),
        figsize=(3.6 * len(curves) + 0.6, 3.6),
        squeeze=False,
        layout="constrained",
    )
    for ax, (task, c) in zip(axes[0], curves.items()):
        for key, color, label, start in (
            ("naive", BLUE, "Real task", 0),
            ("cross", AQUA, "Real task, cross-run", 1),
        ):
            low, high = 100 * c["bands"][key][:, start:]
            ax.fill_between(c["n"][start:], low, high, color=color, alpha=0.18, lw=0)
            ax.plot(
                c["n"][start:], 100 * c[key][start:], color=color, lw=2, label=label
            )
        ax.plot(
            c["pseudo_n"],
            100 * c["pseudo"],
            color=ORANGE,
            lw=2,
            label="Pseudo-task (rest data)",
        )
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(c["n"])
        _style(
            ax,
            task,
            "Runs averaged per task",
            f"{ylabel(task)}, top {PRIMARY_K} rest PCs",
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_maps(
    path: Path,
    loader: DataLoader,
    maps: dict[str, np.ndarray],
    title: str,
    n_show: int = 5,
) -> None:
    """Plot rest PCs above the best-matching component of each estimate.

    Parameters
    ----------
    path : pathlib.Path
        Output file.
    loader : DataLoader
        Provides ``to_4d`` to turn voxel vectors into images.
    maps : dict
        Row name to components, shape (V, k). Must include ``'rest'``.
    title : str
        Figure title.
    n_show : int, default=5
        Number of rest PCs to show.
    """
    from nilearn.plotting import plot_stat_map

    rest = maps["rest"]
    fig, axes = plt.subplots(len(maps), n_show, figsize=(2.6 * n_show, 2.5 * len(maps)))
    # Set spacing first: nilearn fixes its axes when it draws.
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.92, wspace=0.05, hspace=0.15)
    for row, (name, V) in zip(axes, maps.items()):
        # Pair components one-to-one with rest PCs, maximizing |correlation|.
        similarity = rest[:, :n_show].T @ V
        match = linear_sum_assignment(-np.abs(similarity))[1]
        for i, (ax, j) in enumerate(zip(row, match)):
            r = similarity[i, j]
            # Component signs are arbitrary; flip them to agree with the rest PC.
            values = V[:, j] * (np.sign(r) or 1.0)
            label = (
                f"Rest PC {i + 1}"
                if name == "rest"
                else f"{name} {j + 1}, r={abs(r):.2f}"
            )
            plot_stat_map(
                loader.to_4d(values[None].astype(np.float32)).slicer[..., 0],
                display_mode="z", cut_coords=[25], axes=ax, colorbar=False,
                annotate=False, vmax=float(np.percentile(np.abs(values), 99)), bg_img=None,
                black_bg=False, cmap="RdBu_r",
            )  # fmt: skip
            ax.set_title(label, fontsize=9, color=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------- main


def load_params(
    args: argparse.Namespace, scales: Scales
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Get the penalties, from an existing fit if one is given.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.
    scales : dict
        Scales of the current designs, compared with those of the saved fit.

    Returns
    -------
    params : dict
        Keyword arguments of ``NuclearNormRegressor``.
    singular_values : ndarray or None
        Singular values of the saved fit, or None without ``--fit-dir``.

    Raises
    ------
    ValueError
        If the saved fit is for other data or used different designs.
    """
    if args.fit_dir is None:
        return {
            "lambda_nuclear": args.lambda_nuclear,
            "lambda_l2": args.lambda_l2,
            "gamma": args.gamma,
        }, None
    with (args.fit_dir / "r2_scores.pkl").open("rb") as f:
        saved = pickle.load(f)
    for key in ("subject", "dataset"):
        if key in saved and saved[key] != getattr(args, key):
            raise ValueError(f"saved fit is for {key} {saved[key]!r}")
    # Scales depend on the runs, events and regressor type, so equal scales mean
    # the saved fit used the same designs.
    old = saved["condition_scales"]
    if old.keys() != scales.keys() or any(
        not np.isclose(old[k], scales[k], rtol=1e-6) for k in scales
    ):
        raise ValueError(
            "designs differ from the saved fit; check --regressor-type and the runs"
        )
    return saved["params"], np.asarray(saved["singular_values"])


def simulate(
    args: argparse.Namespace, X_runs: Sequence[np.ndarray], metas: Sequence[RunInfo]
) -> bool:
    """Validate the estimators on simulated BOLD and report each check.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments; ``n_sims``, ``random_state`` and ``out_dir`` are used.
    X_runs : sequence of ndarray, shape (T, P)
        Real design of every task run.
    metas : sequence of ScanMetadata or SimpleNamespace
        Matching run information.

    Returns
    -------
    bool
        True if every check passed.
    """
    names = dict.fromkeys(m.label for m in metas)
    X_tasks = []
    for name in names:
        X = [x for x, m in zip(X_runs, metas) if m.label == name]
        # Drop the columns of other tasks.
        X_tasks.append([x[:, np.any(np.vstack(X) != 0, axis=0)] for x in X])
    checks = ev.simulate_checks(
        X_tasks, metas[0].tr, n_sims=args.n_sims, seed=args.random_state
    )
    for name, result in checks.items():
        print(f"[{'PASS' if result['passed'] else 'FAIL'}] {name}")
        print(
            "      " + ", ".join(f"{k}={v}" for k, v in result.items() if k != "passed")
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "simulation_checks.json").write_text(json.dumps(checks, indent=2))
    return all(r["passed"] for r in checks.values())


def main(args: argparse.Namespace) -> None:
    """Run the full analysis for one subject and write its outputs.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments from ``build_parser``.

    Raises
    ------
    ValueError
        If the options, runs, designs or saved fit are unsuitable.
    SystemExit
        If ``--simulate`` is given and a check fails.
    """
    if (
        not args.simulate
        and args.n_penalized
        and args.fit_dir is None
        and args.lambda_nuclear is None
    ):
        raise ValueError("give --fit-dir or --lambda-nuclear, or set --n-penalized 0")
    if args.n_draws < 4 or args.n_penalized == 1 or args.n_penalized < 0:
        raise ValueError("--n-draws must be at least 4 and --n-penalized 0 or >= 2")
    # Checks and setup
    rng = np.random.default_rng(args.random_state)
    verbose = bool(args.verbose)
    loader = DataLoader(args.dataset, args.subject, exclude_rest=False)
    if "rest" not in loader.tasks:
        raise ValueError(f"No rest task is available for subject {args.subject!r}")

    # Task runs: designs, per-run betas and the penalized reference fit.
    data = loader.load(
        tasks=[t for t in loader.tasks if t != "rest"], normalize=True, verbose=verbose
    )
    hrf = default_hrf()
    X_runs, labels, scales = build_run_designs(data, hrf, args.regressor_type)
    if args.simulate:
        if not simulate(args, X_runs, data.scan_metadata):
            raise SystemExit("simulation checks failed")
        return
    designs = task_designs(
        X_runs, data.scan_metadata, args.drift_cutoff, args.max_condition
    )
    n_voxels = data.fmri[0].shape[1]
    _, coordinates = mask_geometry(loader.mask)
    if n_voxels != len(coordinates):
        raise ValueError("task voxel count does not match the loader mask")
    # Penalties are only needed if penalized fits were requested.
    params, saved_sv = load_params(args, scales) if args.n_penalized else (None, None)
    betas = run_betas(designs, data.fmri)
    # One response per task, shared by its conditions. The designs also define the
    # metric of the sharing ratio; the common test itself is optional.
    commons = task_designs(
        common_designs(X_runs, labels, scales),
        data.scan_metadata,
        args.drift_cutoff,
        args.max_condition,
    )
    common_betas = run_betas(commons, data.fmri) if args.common_response else []
    # A separate stream keeps other results identical with or without the flag.
    common_rng = np.random.default_rng([args.random_state, 1])

    # Rest runs: split-half PCs, and the held-out half compressed.
    rest = loader.load(tasks=["rest"], normalize=True, verbose=verbose)
    rest_tr = rest.scan_metadata[0].tr
    rest_frames = min(len(y) for y in rest.fmri)
    # The pseudo-task uses the task designs, sampled at the rest TR.
    X_rest, rest_metas, n_frames = rest_designs(
        data, hrf, args.regressor_type, scales, labels, rest_tr, rest_frames
    )
    pseudo_designs = task_designs(
        X_rest, rest_metas, args.drift_cutoff, args.max_condition
    )
    for p, d in zip(pseudo_designs, designs):
        p.L = d.L  # one energy scale for real and pseudo betas
    pseudo_commons = task_designs(
        common_designs(X_rest, labels, scales),
        rest_metas,
        args.drift_cutoff,
        args.max_condition,
    )
    for p, d in zip(pseudo_commons, commons):
        p.L = d.L
    halves = split_rest(rest.scan_metadata)
    Ws = [
        SpatialPCA(max(KS), random_state=args.random_state)
        .fit([rest.fmri[i] for i in half])
        .basis_
        for half in halves
    ]
    # PC order can differ between halves; match them one-to-one.
    similarity = np.abs(Ws[0].T @ Ws[1])
    match = linear_sum_assignment(-similarity)[1]
    orders = [np.arange(max(KS)), match]
    # Real and pseudo estimates must average the same number of runs.
    n_match = [min(len(d.runs), min(map(len, halves))) for d in designs]
    held_out = []
    for half in halves[::-1]:  # held_out[h] is disjoint from the runs behind Ws[h]
        held_out.append(
            [
                np.nan_to_num(
                    np.asarray(zscore(rest.fmri[i][:n_frames], axis=0))
                ).astype(np.float32)
                for i in half
            ]
        )
    # Free the full rest data before the memory-heavy steps.
    n_rest_runs = len(rest.fmri)
    del rest

    # Settings and deviations, printed and saved with the results.
    info = {
        "task TR / rest TR (s)": f"{data.scan_metadata[0].tr} / {rest_tr}",
        "TR mismatch": "none"
        if np.isclose(data.scan_metadata[0].tr, rest_tr)
        else "YES: designs rebuilt at the rest TR; real vs. pseudo is approximate",
        "rest frames used": f"{n_frames} of {rest_frames}",
        "task runs": {d.name: len(d.runs) for d in designs},
        "rest runs (total, halves)": f"{n_rest_runs}, {[len(h) for h in halves]}",
        "runs matched, real vs. pseudo": {d.name: n for d, n in zip(designs, n_match)},
        "run pairs with near-identical timing": {
            d.name: int((~d.distinct).sum() - len(d.runs)) // 2 for d in designs
        },
        "regressor type": args.regressor_type,
        "drift cutoff (Hz)": args.drift_cutoff,
        "penalties": params,
        "draws (unpenalized, penalized)": f"{args.n_draws}, {args.n_penalized}",
        "|r| of rest PCs matched across halves": np.round(
            similarity[np.arange(PRIMARY_K), match[:PRIMARY_K]], 2
        ).tolist(),
        "random state": args.random_state,
    }
    for key, value in info.items():
        print(f"{key}: {value}")

    # One pseudo-task example in voxel space, for the maps.
    example = ev.pseudo_assignment(
        [len(d.runs) for d in designs], len(held_out[0]), n_match, n_frames, rng
    )
    example_maps = ev.top_components(
        np.vstack(
            [
                d.L.T
                @ np.mean(
                    [d.maps[i] @ np.roll(held_out[0][r], -s, axis=0) for i, r, s in t],
                    axis=0,
                )
                for d, t in zip(pseudo_designs, example)
            ]
        ),
        PRIMARY_K,
    )[1]

    print("Drawing the pseudo-task null...")
    records: dict = {}
    common_records: dict = {}
    penalized_draws = []
    for h, (W, order) in enumerate(zip(Ws, orders)):
        Yc, Wc = ev.compress(held_out[h], W)
        # The compressed copy replaces the voxel data.
        held_out[h] = None  # type: ignore[call-overload]
        # Split the draws between halves; the first takes any odd one.
        n_draws = args.n_draws // 2 + (h < args.n_draws % 2)
        half_records = pseudo_null(
            pseudo_designs, Yc, Wc, order, n_match, n_draws, n_frames,
            args.drift_cutoff, rng, n_voxels,
        )  # fmt: skip
        for key, values in half_records.items():
            records.setdefault(key, []).extend(values)
        if args.common_response:
            half_records = pseudo_null(
                pseudo_commons, Yc, Wc, order, n_match, n_draws, n_frames,
                args.drift_cutoff, common_rng, n_voxels,
            )  # fmt: skip
            for key, values in half_records.items():
                common_records.setdefault(key, []).extend(values)
        for _ in range(args.n_penalized // 2 + (h < args.n_penalized % 2)):
            assert params is not None  # loaded whenever n_penalized > 0
            # Shift designs, not data, and fit all tasks jointly as cli.main does.
            draw = ev.pseudo_assignment(
                [len(d.runs) for d in designs], len(Yc), n_match, n_frames, rng
            )
            X = [
                np.roll(X_rest[d.runs[i]], s, axis=0)
                for d, t in zip(designs, draw)
                for i, _, s in t
            ]
            Y = [Yc[r] for t in draw for _, r, _ in t]
            penalized_draws.append(
                fit_penalized(X, Y, designs, labels, params, [Wc], [order], n_voxels)[0]
            )
        del Yc, Wc
    pseudo = {k: collect(v) for k, v in records.items()}

    print("Estimating cross-run energies...")
    real = real_estimates(
        designs, betas, Ws, orders, n_match, args.n_subsets, rng, n_voxels
    )

    # The sharing ratio uses the condition-specific betas, not the common fit.
    shared = sharing(designs, commons, betas, labels, scales, Ws, orders, n_voxels)
    common: dict = {}
    if args.common_response:
        common = {
            "real": real_estimates(
                commons, common_betas, Ws, orders, n_match, args.n_subsets,
                common_rng, n_voxels,
            ),
            "pseudo": {k: collect(v) for k, v in common_records.items()},
        }  # fmt: skip

    penalized: dict = {}
    if params is not None:  # loaded whenever n_penalized > 0
        full = all(n == len(d.runs) for n, d in zip(n_match, designs))
        real_fits = []
        model = None
        for _ in range(1 if full else args.n_penalized_subsets):
            keep = [
                i
                for n, d in zip(n_match, designs)
                for i in np.array(d.runs)[np.sort(rng.permutation(len(d.runs))[:n])]
            ]
            fit, model = fit_penalized(
                [X_runs[i] for i in keep], [data.fmri[i] for i in keep],
                designs, labels, params, Ws, orders, n_voxels,
            )  # fmt: skip
            real_fits.append(fit)
        # With every run in use, this must reproduce the fit from cli.main.
        if full and model is not None and saved_sv is not None:
            same = len(model.s_) == len(saved_sv) and np.allclose(
                model.s_, saved_sv, rtol=1e-4
            )
            info["penalized refit reproduces saved singular values"] = same
            print(f"penalized refit reproduces saved singular values: {same}")
        penalized = {
            "real": {k: v.mean(0) for k, v in collect(real_fits).items()},
            "pseudo": collect(penalized_draws),
        }
    data.fmri.clear()

    # Outputs.
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    # The last group is all tasks, or the only task.
    joint = list(groups_of(designs))[-1]
    naive_maps = ev.top_components(
        np.vstack([d.L.T @ b.mean(0) for d, b in zip(designs, betas)]), PRIMARY_K
    )[1]
    maps = {
        "rest": Ws[0][:, :PRIMARY_K],
        "pseudo-task": example_maps,
        "naive task": naive_maps,
        "cross-run": real["signal", joint].pop("cross_maps"),
    }
    if common:
        saved = {
            **maps,
            "common cross-run": common["real"]["signal", joint].pop("cross_maps"),
        }
    else:
        saved = maps
    for name, V in saved.items():
        if V.shape[1]:
            loader.to_4d(V.T.astype(np.float32)).to_filename(
                out / f"maps_{name.replace(' ', '_').replace('-', '_')}.nii.gz"
            )
    index = ev.measure_names(max(KS), KS).index(f"subspace_{PRIMARY_K}")
    curves = {
        g: energy_curves(
            real["signal", g]["grams"], pseudo["signal", g], index,
            min(n_match[i] for i in idx), args.n_subsets, rng,
        )
        for g, idx in groups_of(designs).items()
    }  # fmt: skip
    rows = result_rows(args.subject, args.dataset, real, pseudo, penalized)
    if common:
        rows += result_rows(
            args.subject, args.dataset, common["real"], common["pseudo"], {}, "common"
        )
    rows += sharing_rows(args.subject, args.dataset, shared)
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "results.pkl").open("wb") as f:
        pickle.dump(
            {
                "args": vars(args),
                "info": info,
                "measures": ev.measure_names(max(KS), KS),
                "real": real,
                "pseudo": pseudo,
                "penalized": penalized,
                "common": common,
                "sharing": shared,
                "curves": curves,
            },
            f,
        )
    if args.save_betas:
        arrays: dict[str, Any] = {
            **{d.name: b for d, b in zip(designs, betas)},
            **{f"{d.name}_columns": d.cols for d in designs},
        }
        np.savez(out / "run_betas.npz", **arrays)
    title = f"{args.dataset} sub-{args.subject}"
    plot_null(out / "real_vs_pseudo.png", real, pseudo, title)
    if common:
        plot_null(
            out / "real_vs_pseudo_common.png", common["real"], common["pseudo"],
            f"{title}: common response",
        )  # fmt: skip
    plot_curves(out / "energy_vs_runs.png", curves, title)
    plot_maps(out / "component_maps.png", loader, maps, title)
    write_summary(
        out / "summary.md", args, info, real, pseudo, penalized, common, shared
    )
    print(f"Saved results to {out}")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser with all options of this command.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-s", "--subject", required=True)
    p.add_argument(
        "-d",
        "--dataset",
        required=True,
        choices=("multitask", "language", "euskalibur"),
    )
    p.add_argument(
        "-o", "--out-dir", "--out_dir", type=Path, default=Path("outputs/evoked_bias")
    )
    p.add_argument(
        "--fit-dir",
        "--fit_dir",
        type=Path,
        help="cli.main output; its penalties are reused",
    )
    p.add_argument(
        "--lambda-nuclear",
        "--lambda_nuclear",
        type=float,
        help="used without --fit-dir",
    )
    p.add_argument("--lambda-l2", "--lambda_l2", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument(
        "--regressor-type",
        "--regressor_type",
        choices=("duration", "onset"),
        default="duration",
    )
    p.add_argument(
        "--common-response",
        "--common_response",
        action="store_true",
        help="also test one response per task, shared by its conditions",
    )
    p.add_argument(
        "--drift-cutoff",
        "--drift_cutoff",
        type=float,
        help="Hz; default removes only an intercept",
    )
    p.add_argument(
        "--max-condition", "--max_condition", type=float, default=ev.MAX_CONDITION
    )
    p.add_argument(
        "--n-draws", "--n_draws", type=int, default=1000, help="pseudo-task draws"
    )
    p.add_argument(
        "--n-penalized",
        "--n_penalized",
        type=int,
        default=100,
        help="penalized pseudo-task draws",
    )
    p.add_argument(
        "--n-subsets",
        "--n_subsets",
        type=int,
        default=50,
        help="random subsets of real runs",
    )
    p.add_argument(
        "--n-penalized-subsets", "--n_penalized_subsets", type=int, default=10
    )
    p.add_argument(
        "--simulate",
        action="store_true",
        help="only validate the estimators on simulated BOLD",
    )
    p.add_argument("--n-sims", "--n_sims", type=int, default=200)
    p.add_argument("--save-betas", "--save_betas", action="store_true")
    p.add_argument("--random-state", "--random_state", type=int, default=0)
    p.add_argument("-v", "--verbose", type=int, nargs="?", const=1, default=0)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
