"""Fit a regression to a task battery and save R² and brain maps."""

import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from task_latent.constants import SLICE_TIMING_REF
from task_latent.dataset.loader import DataLoader, Dataset
from task_latent.model.basis import HRFBasis, convolve_event_with_basis
from task_latent.model.nn_regression import RowSpaceNuclearNormRegressor


def predict_condition_responses(
    model: RowSpaceNuclearNormRegressor,
    hrf_basis: HRFBasis,
    feature_labels: list[tuple[str, str, int]],
    condition_scales: dict[tuple[str, str], float],
    dt: float,
) -> dict[tuple[str, str], np.ndarray]:
    """Response to a unit-area impulse, using the fitted design's column scales."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("response dt must be positive and finite")
    n_times = len(np.arange(0, hrf_basis.duration_sec + dt, dt))
    delta = np.zeros(n_times)
    delta[0] = 1.0
    delta_basis = hrf_basis.project(delta, tr=dt)
    n_basis = delta_basis.shape[1]
    positions = {label: i for i, label in enumerate(feature_labels)}
    responses: dict[tuple[str, str], np.ndarray] = {}
    for (task, condition), scale in condition_scales.items():
        cols = [positions[(task, condition, k)] for k in range(n_basis)]
        X_unit = np.zeros((n_times, len(feature_labels)))
        X_unit[:, cols] = delta_basis / scale
        responses[(task, condition)] = model.predict(X_unit)
    return responses


def build_run_designs(
    data: Dataset, hrf_basis: HRFBasis, normalize_condition_groups: bool = False
) -> tuple[
    dict[int, np.ndarray], list[tuple[str, str, int]], dict[tuple[str, str], float]
]:
    """Align task-condition-basis columns, optionally normalizing each pair.

    When enabled, divide the entire basis block for each task-condition pair
    by its Frobenius norm pooled across runs. When disabled, return raw design
    blocks and unit scales. Returned scales always describe the divisors
    actually applied, so they can be used to recover raw-design coefficients.
    Pooled rather than run-specific scales preserve shared coefficients.
    """
    if len(data.scan_metadata) != len(data.events) or len(data.events) != len(
        data.fmri
    ):
        raise ValueError("Scan metadata, events, and fMRI lists must have equal length")
    if not hasattr(hrf_basis, "basis"):
        raise RuntimeError("Call basis.create() before building designs")
    n_basis = hrf_basis.basis.shape[1]
    pairs: set[tuple[str, str]] = set()
    for run_idx, (metadata, events, fmri) in enumerate(
        zip(data.scan_metadata, data.events, data.fmri)
    ):
        if metadata.scan_index != run_idx or fmri.shape[0] != metadata.n_frames:
            raise ValueError(
                f"Run {run_idx}: scan index or frame count is inconsistent"
            )
        if events.empty:
            continue
        if events[["task", "trial_type"]].isnull().any().any():
            raise ValueError(f"Run {run_idx} contains null task or trial type labels")
        if not all(
            isinstance(value, str)
            for value in events[["task", "trial_type"]].to_numpy().flat
        ):
            raise TypeError(
                f"Run {run_idx} contains non-string task or trial type labels"
            )
        pairs.update(zip(events["task"], events["trial_type"]))

    feature_labels = [
        (task, cond, k) for task, cond in sorted(pairs) for k in range(n_basis)
    ]
    positions = {label: i for i, label in enumerate(feature_labels)}
    X_runs: dict[int, np.ndarray] = {}
    squared_norms = {pair: 0.0 for pair in pairs}
    for metadata, events in zip(data.scan_metadata, data.events):
        run_idx = metadata.scan_index
        print(f"Projecting run {run_idx} to shared HRF basis...")
        X_run = np.zeros((metadata.n_frames, len(feature_labels)))
        if not events.empty:
            for (task, condition), group in events.groupby(
                ["task", "trial_type"], sort=True
            ):
                if not isinstance(task, str) or not isinstance(condition, str):
                    raise TypeError(f"Run {run_idx} contains non-string labels")
                block, _ = convolve_event_with_basis(
                    event_df=group,
                    tr=metadata.tr,
                    basis=hrf_basis,
                    n_frames=metadata.n_frames,
                    per_condition_normalization=False,
                    per_task_normalization=False,
                    slicetime_ref=SLICE_TIMING_REF,
                )
                if not np.isfinite(block).all():
                    raise ValueError(
                        f"No finite design signal for task-condition {(task, condition)}"
                    )
                cols = [positions[(task, condition, k)] for k in range(n_basis)]
                X_run[:, cols] = block
                if normalize_condition_groups:
                    squared_norms[(task, condition)] += float(np.sum(block**2))
        X_runs[run_idx] = X_run

    condition_scales = {
        pair: float(np.sqrt(squared_norms[pair])) if normalize_condition_groups else 1.0
        for pair in sorted(pairs)
    }
    for pair, scale in condition_scales.items():
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f"No finite design signal for task-condition {pair}")
        if normalize_condition_groups:
            cols = [positions[(*pair, k)] for k in range(n_basis)]
            for X_run in X_runs.values():
                X_run[:, cols] /= scale
    return X_runs, feature_labels, condition_scales


def build_scoring_masks(data: Dataset) -> dict[str, np.ndarray]:
    """Build independent masks for possibly overlapping metadata windows.

    Metadata bounds are half-open TR indices, already rounded and padded by the
    loader. Each label's first-to-last-event window is an approximation, not an
    HRF-lag-corrected or isolated task contribution.
    """
    total_frames = sum(meta.n_frames for meta in data.scan_metadata)
    masks: dict[str, np.ndarray] = {}
    offset = 0
    for meta in data.scan_metadata:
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
    model: RowSpaceNuclearNormRegressor,
    X: np.ndarray,
    Y: np.ndarray,
    masks: dict[str, np.ndarray],
    voxel_chunk_size: int = 20000,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Score the full model independently in each metadata window."""
    voxel_scores = {
        label: np.empty(Y.shape[1]) for label, mask in masks.items() if mask.sum() >= 2
    }
    for start in range(0, Y.shape[1], voxel_chunk_size):
        sl = slice(start, min(start + voxel_chunk_size, Y.shape[1]))
        actual = Y[:, sl]
        predicted = X @ model.coef_[:, sl]
        for label, result in voxel_scores.items():
            mask = masks[label]
            result[sl] = model._r2_raw(actual[mask], predicted[mask])
    return {
        label: float(np.mean(r2)) for label, r2 in voxel_scores.items()
    }, voxel_scores


def build_fused_designs(data, hrf_basis):
    """Return condition-normalized designs aligned to all task-condition pairs."""
    if not data.fmri:
        raise ValueError("No fMRI runs were found")
    if not (len(data.fmri) == len(data.events) == len(data.scan_metadata)):
        raise ValueError("Scan metadata, events, and fMRI lists must have equal length")
    n_voxels = data.fmri[0].shape[1] if data.fmri[0].ndim == 2 else 0
    if n_voxels == 0:
        raise ValueError("fMRI runs must be 2D and contain voxels")
    for i, run in enumerate(data.fmri):
        if run.ndim != 2 or run.shape[1] != n_voxels:
            raise ValueError(f"Run {i}: inconsistent fMRI voxel dimensions")
    for i, (meta, events) in enumerate(zip(data.scan_metadata, data.events)):
        if not np.isfinite(meta.tr) or meta.tr <= 0:
            raise ValueError(f"Run {i}: TR must be positive and finite")
        if not events.empty:
            values = events[["onset", "duration"]].to_numpy(dtype=float)
            if not np.isfinite(values).all() or np.any(values[:, 1] < 0):
                raise ValueError(f"Run {i}: invalid event onset or duration")
            ordered = values[np.argsort(values[:, 0])]
            if len(ordered) > 1 and np.any(
                ordered[1:, 0]
                < np.maximum.accumulate(ordered[:-1, 0] + ordered[:-1, 1])
            ):
                warnings.warn(
                    f"Run {i}: overlapping grouped events; inspect durations",
                    stacklevel=2,
                )

    normalized, _, scales = build_run_designs(data, hrf_basis)
    condition_pairs = sorted(scales)
    X_runs = [normalized[run_idx] for run_idx in range(len(data.fmri))]
    return X_runs, condition_pairs, scales


def score_fused_runs(model, X_runs, Y_runs, masks, voxel_chunk_size):
    """Pooled task-model R², using at most one run and voxel chunk at a time.

    Legacy scores use force-finite semantics. Informative summaries exclude
    constant targets; empty subsets have count zero and NaN mean and percentiles.
    """
    if len(X_runs) != len(Y_runs) or not Y_runs:
        raise ValueError("Run designs and data must have equal nonzero length")
    if voxel_chunk_size <= 0:
        raise ValueError("voxel_chunk_size must be positive")
    n_voxels = Y_runs[0].shape[1]
    n_frames = sum(y.shape[0] for y in Y_runs)
    if n_frames < 2:
        raise ValueError("At least two frames are required for R²")
    for mask in masks.values():
        if mask.shape != (n_frames,):
            raise ValueError("Scoring mask length does not match the runs")
    valid_masks = {key: mask for key, mask in masks.items() if mask.sum() >= 2}
    results = {key: np.empty(n_voxels) for key in valid_masks}
    overall = np.empty(n_voxels)
    informative = np.empty(n_voxels, dtype=bool)
    informative_by_task = {key: np.empty(n_voxels, dtype=bool) for key in valid_masks}
    for start in range(0, n_voxels, voxel_chunk_size):
        sl = slice(start, min(start + voxel_chunk_size, n_voxels))
        width = sl.stop - sl.start
        sums = {key: np.zeros(width) for key in valid_masks}
        total_sum = np.zeros(width)
        total_min = np.full(width, np.inf)
        total_max = np.full(width, -np.inf)
        window_min = {key: np.full(width, np.inf) for key in valid_masks}
        window_max = {key: np.full(width, -np.inf) for key in valid_masks}
        offset = 0
        for Y in Y_runs:
            actual = Y[:, sl]
            total_sum += actual.sum(axis=0)
            if len(Y):
                total_min = np.minimum(total_min, actual.min(axis=0))
                total_max = np.maximum(total_max, actual.max(axis=0))
            for key, mask in valid_masks.items():
                selected = actual[mask[offset : offset + len(Y)]]
                sums[key] += selected.sum(axis=0)
                if len(selected):
                    window_min[key] = np.minimum(window_min[key], selected.min(axis=0))
                    window_max[key] = np.maximum(window_max[key], selected.max(axis=0))
            offset += len(Y)
        total_mean = total_sum / n_frames
        means = {key: sums[key] / mask.sum() for key, mask in valid_masks.items()}
        ss_res = np.zeros(width)
        ss_tot = np.zeros(width)
        window_res = {key: np.zeros(width) for key in valid_masks}
        window_tot = {key: np.zeros(width) for key in valid_masks}
        offset = 0
        for i, (X, Y) in enumerate(zip(X_runs, Y_runs)):
            actual = Y[:, sl]
            pred = model.predict_task(X, voxel_slice=sl)
            if pred.shape != actual.shape:
                raise ValueError(f"Run {i}: prediction shape does not match fMRI")
            residual_sq = (actual - pred) ** 2
            ss_res += residual_sq.sum(axis=0)
            ss_tot += ((actual - total_mean) ** 2).sum(axis=0)
            for key, mask in valid_masks.items():
                part = mask[offset : offset + len(Y)]
                window_res[key] += residual_sq[part].sum(axis=0)
                window_tot[key] += ((actual[part] - means[key]) ** 2).sum(axis=0)
            offset += len(Y)

        def finish(res, tot, varying):
            result = np.zeros_like(res)
            nonzero = varying & (tot > 0)
            result[nonzero] = 1 - res[nonzero] / tot[nonzero]
            result[~nonzero & (res == 0)] = 1.0
            return result

        informative[sl] = total_min != total_max
        overall[sl] = finish(ss_res, ss_tot, informative[sl])
        for key in valid_masks:
            informative_by_task[key][sl] = window_min[key] != window_max[key]
            results[key][sl] = finish(
                window_res[key], window_tot[key], informative_by_task[key][sl]
            )
    percentiles = (5, 25, 50, 75, 90, 95, 99)

    def informative_summary(values, mask):
        selected = values[mask]
        if not len(selected):
            return float("nan"), {p: float("nan") for p in percentiles}
        return float(np.mean(selected)), dict(
            zip(percentiles, np.percentile(selected, percentiles).tolist())
        )

    informative_mean, informative_percentiles = informative_summary(
        overall, informative
    )
    window_summaries = {
        key: informative_summary(value, informative_by_task[key])
        for key, value in results.items()
    }
    return {
        "r2_mean": float(np.mean(overall)),
        "r2_voxel": overall,
        "r2_percentiles": dict(
            zip(percentiles, np.percentile(overall, percentiles).tolist())
        ),
        "r2_by_task": {key: float(np.mean(value)) for key, value in results.items()},
        "r2_voxel_by_task": results,
        "r2_informative_mask": informative,
        "r2_mean_informative": informative_mean,
        "r2_percentiles_informative": informative_percentiles,
        "n_voxels_informative": int(informative.sum()),
        "r2_informative_mask_by_task": informative_by_task,
        "r2_mean_informative_by_task": {
            key: value[0] for key, value in window_summaries.items()
        },
        "r2_percentiles_informative_by_task": {
            key: value[1] for key, value in window_summaries.items()
        },
        "n_voxels_informative_by_task": {
            key: int(mask.sum()) for key, mask in informative_by_task.items()
        },
        "n_frames_by_task": {key: int(mask.sum()) for key, mask in masks.items()},
    }


def run_fused(args, loader, data, hrf_basis, out_dir):
    """Fit and save the fused model on condition-normalized designs."""
    if getattr(args, "lambda_fusion", None) is None:
        raise ValueError("--model fused requires an explicit --lambda_fusion")
    # Reserve the whole fit directory atomically; never reuse optional artifacts.
    out_dir.mkdir(parents=True, exist_ok=True)
    from task_latent.model.fused_regression import FusedResponseRegressorSCS

    batch_size = getattr(args, "voxel_batch_size", 128)
    n_jobs = getattr(args, "n_jobs", 1)
    adaptive_fusion = getattr(args, "adaptive_fusion", False)
    adaptive_ridge_alpha = getattr(args, "adaptive_ridge_alpha", 1.0)
    X_runs, pairs, scales = build_fused_designs(data, hrf_basis)
    model = FusedResponseRegressorSCS(
        lambda_fusion=args.lambda_fusion,
        basis=hrf_basis.basis,
        times=hrf_basis.times,
        max_iter=args.max_iter,
        tol=args.tol,
        voxel_batch_size=batch_size,
        n_jobs=n_jobs,
        verbose=args.verbose,
        **(
            {"adaptive_fusion": True, "adaptive_ridge_alpha": adaptive_ridge_alpha}
            if adaptive_fusion
            else {}
        ),
    )
    model.fit(X_runs, data.fmri)
    # The current estimator exposes task-only predictions as predict(); keep
    # scoring on the explicit predict_task interface used by this workflow.
    if not callable(getattr(model, "predict_task", None)):
        model.predict_task = model.predict  # type: ignore[attr-defined]
    n_basis = hrf_basis.basis.shape[1]
    if model.coef_.shape != (len(pairs) * n_basis, data.fmri[0].shape[1]):
        raise ValueError(
            "Fused coefficient shape does not match task labels and voxels"
        )
    feature_labels = [(*pair, k) for pair in pairs for k in range(n_basis)]
    model.feature_labels_ = feature_labels  # type: ignore[attr-defined]
    model.condition_scales_ = scales  # type: ignore[attr-defined]
    model.hrf_basis_ = hrf_basis  # type: ignore[attr-defined]
    masks = build_scoring_masks(data)
    scores = score_fused_runs(model, X_runs, data.fmri, masks, batch_size)
    for label in masks.keys() - scores["r2_by_task"].keys():
        print(f"Skipping R2 for {label}: fewer than two frames in its window")
    scores.update(
        {
            "model": "fused",
            "subject": args.subject,
            "dataset": args.dataset,
            "condition_labels": pairs,
            "feature_labels": feature_labels,
            "condition_scales": scales,
            "params": {
                "lambda_fusion": args.lambda_fusion,
                "max_iter": args.max_iter,
                "tol": args.tol,
                "voxel_batch_size": batch_size,
                "n_jobs": n_jobs,
                "adaptive_fusion": adaptive_fusion,
                "adaptive_ridge_alpha": adaptive_ridge_alpha,
            },
            "graph_edges": model.graph_edges_,
            "converged": model.converged_,
            "n_iter": model.n_iter_,
            "curve_transform": model.curve_transform_,
            "basis": hrf_basis.basis,
            "basis_times": hrf_basis.times,
            "basis_dt_seconds": hrf_basis.dt,
            "n_voxels": data.fmri[0].shape[1],
            "run_metadata": [
                {
                    "scan_index": meta.scan_index,
                    "label": meta.label,
                    "session": meta.session,
                    "run": meta.run,
                    "tr_seconds": meta.tr,
                    "n_frames": meta.n_frames,
                    "event_task_labels": sorted(set(events["task"]))
                    if not events.empty
                    else [],
                }
                for meta, events in zip(data.scan_metadata, data.events)
            ],
            "coefficient_units": "condition-normalized design coefficients for per-run z-scored fMRI; divide each condition block by condition_scales for raw-design coefficients",
            "score_description": "in-sample task-model R²; windows may overlap; legacy scores use force-finite semantics for constant targets; informative summaries exclude constant targets, with NaN summaries if none vary",
            "event_description": "loader-grouped events after loader rest filtering; all event pairs are modeled as ordinary conditions; zero-duration events occupy one basis.dt sample",
        }
    )
    for name in ("primal_residual_", "dual_residual_"):
        if hasattr(model, name):
            scores[name.removesuffix("_")] = getattr(model, name)
    if args.save_responses:
        dt = args.response_dt
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("response dt must be positive and finite")
        times = np.arange(0, hrf_basis.duration_sec, dt)
        # Include the endpoint only when it lies on the regular grid.
        if np.isclose(len(times) * dt, hrf_basis.duration_sec, rtol=0, atol=1e-10):
            times = np.append(times, hrf_basis.duration_sec)
        phi = interp1d(hrf_basis.times, hrf_basis.basis, axis=0, bounds_error=True)(
            times
        )
        scores["response_times_seconds"] = times
        scores["response_dt_seconds"] = dt
        scores["response_description"] = (
            "sampled Phi(t) beta for condition-normalized designs; divide by condition scale for the raw-design kernel; not a boxcar prediction"
        )
        scores["response_paths"] = {
            pair: str(Path("responses") / pair[0] / f"{pair[1]}.nii.gz")
            for pair in pairs
        }
        for i, pair in enumerate(pairs):
            task, condition = pair
            path = out_dir / "responses" / task / f"{condition}.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            response = phi @ model.coef_[i * n_basis : (i + 1) * n_basis]
            image = loader.to_4d(response.astype(np.float32))
            image.header.set_xyzt_units(t="sec")
            zooms = image.header.get_zooms()
            image.header.set_zooms((*zooms[:3], dt))
            image.to_filename(path)
    with open(out_dir / "r2_scores.pkl", "wb") as f:
        pickle.dump(scores, f)
    if args.save_model:
        with open(out_dir / "model.pkl", "wb") as f:
            pickle.dump(model, f)
    print(
        f"Fused mean R2 across informative (nonconstant) voxels: {scores['r2_mean_informative']:.4f} ({scores['n_voxels_informative']} voxels); saved scores to {out_dir}"
    )


def main(args: argparse.Namespace) -> None:
    if (
        getattr(args, "model", "nuclear") == "fused"
        and getattr(args, "lambda_fusion", None) is None
    ):
        raise ValueError("--model fused requires an explicit --lambda_fusion")
    out_dir = Path(args.out_dir) / args.dataset / f"sub-{args.subject}"
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(args.dataset, args.subject)
    data = loader.load(normalize=True)

    hrf_basis = HRFBasis(
        duration_sec=30.0,
        # place knots every 4 seconds (1 / 0.25)
        knots_per_sec=0.25,
        knot_spacing="uniform",
        basis_type="cr",
        # constrain the HRF to be zero at onset
        zero_at_onset=True,
    )
    hrf_basis.create()

    if getattr(args, "model", "fused") == "fused":
        run_fused(
            args,
            loader,
            data,
            hrf_basis,
            out_dir=Path(args.out_dir) / args.dataset / f"sub-{args.subject}",
        )
        return

    X_runs, feature_labels, condition_scales = build_run_designs(data, hrf_basis)
    if not X_runs or not feature_labels:
        raise ValueError("No modeled task events were found")

    # Release the run designs before allocating the much larger fMRI stack.
    X = np.vstack([X_run for X_run in X_runs.values()])
    del X_runs
    Y = np.vstack(data.fmri)

    model = RowSpaceNuclearNormRegressor(
        lambda_nuclear=args.lambda_nuclear,
        lambda_l2=args.lambda_l2,
        rank_k=args.rank_k,
        max_iter=args.max_iter,
        tol=args.tol,
        verbose=args.verbose,
    )
    model.fit(X, Y)
    # Preserve the feature mapping and scales with any saved model.
    model.feature_labels_ = feature_labels  # type: ignore[attr-defined]
    model.condition_scales_ = condition_scales  # type: ignore[attr-defined]
    model.hrf_basis_ = hrf_basis  # type: ignore[attr-defined]

    # in-sample scores: the model is fit on every run
    scores = model.score_detailed(X, Y)
    masks = build_scoring_masks(data)
    scores["r2_by_task"], scores["r2_voxel_by_task"] = score_scoring_masks(
        model, X, Y, masks
    )
    for label in masks.keys() - scores["r2_by_task"].keys():
        print(f"Skipping R2 for {label}: fewer than two frames in its window")
    scores["n_frames_by_task"] = {
        label: int(mask.sum()) for label, mask in masks.items()
    }
    scores["feature_labels"] = feature_labels
    scores["condition_scales"] = condition_scales
    scores["params"] = {
        "lambda_nuclear": args.lambda_nuclear,
        "lambda_l2": args.lambda_l2,
        "rank_k": args.rank_k,
        "max_iter": args.max_iter,
        "tol": args.tol,
    }
    scores["subject"] = args.subject
    scores["dataset"] = args.dataset
    scores["singular_values"] = model.s_
    scores["rank"] = model.get_rank()
    scores["n_iter"] = model.n_iter_

    r2_path = out_dir / "r2_scores.pkl"
    with open(r2_path, "wb") as f:
        pickle.dump(scores, f)

    # brain maps: one volume per latent component
    vt_path = out_dir / "vt_maps.nii.gz"
    loader.to_4d(model.Vt_).to_filename(vt_path)

    resp_dir = out_dir / "responses"
    responses: dict[tuple[str, str], np.ndarray] = {}
    if args.save_responses:
        responses = predict_condition_responses(
            model, hrf_basis, feature_labels, condition_scales, args.response_dt
        )
        for (task, condition), resp in responses.items():
            task_dir = resp_dir / task
            task_dir.mkdir(parents=True, exist_ok=True)
            safe_name = condition.replace("/", "_")
            loader.to_4d(resp.astype(np.float32)).to_filename(
                task_dir / f"{safe_name}.nii.gz"
            )

    if args.save_model:
        model_path = out_dir / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
    else:
        model_path = None

    print(f"\nSubject {args.subject} | {len(masks)} scoring blocks | X {X.shape}")
    print(
        f"Rank: {scores['rank']} | effective rank: {model.get_effective_rank():.2f} "
        f"| iterations: {scores['n_iter']}"
    )
    print(f"Mean voxel R2: {scores['r2_mean']:.4f}")
    print("R2 percentiles across voxels:")
    for p, v in scores["r2_percentiles"].items():
        print(f"  p{p:g}: {v:.4f}")
    print("Mean R2 by task/condition window (full-model predictions):")
    for task, r2 in sorted(scores["r2_by_task"].items(), key=lambda kv: -kv[1]):
        print(f"  {task:<24s} {r2: .4f}")
    print(f"\nSaved R2 scores to {r2_path}")
    print(f"Saved brain maps to {vt_path}")

    if args.save_responses:
        print(
            f"Saved {len(responses)} condition responses to {resp_dir} "
            f"(dt={args.response_dt:g}s)"
        )
    if args.save_model:
        print(f"Saved model to {model_path}")
    else:
        print("Model not saved")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_float(value):
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        description="Fit a task-battery regression and save R2 and brain maps."
    )
    parser.add_argument(
        "-s", "--subject", type=str, required=True, help="Subject ID (e.g., '04')"
    )
    parser.add_argument(
        "-d",
        "--dataset",
        choices=("multitask", "language"),
        required=True,
        help="OpenNeuro task battery to load",
    )
    parser.add_argument(
        "-o",
        "--out_dir",
        type=str,
        default="outputs",
        help="Output directory (default: outputs)",
    )
    parser.add_argument(
        "-v", "--verbose", type=int, default=1, help="Verbosity level (default: 1)"
    )
    parser.add_argument("--lambda_nuclear", type=float, default=1e2)
    parser.add_argument("--model", choices=("nuclear", "fused"), default="nuclear")
    parser.add_argument(
        "--lambda_fusion",
        type=float,
        default=None,
        help="Required for fused: graph-fusion penalty strength",
    )
    parser.add_argument(
        "--adaptive_fusion",
        "--adaptive-fusion",
        action="store_true",
        help="Use per-voxel ridge-pilot adaptive fusion weights (fused model)",
    )
    parser.add_argument(
        "--adaptive_ridge_alpha",
        "--adaptive-ridge-alpha",
        type=nonnegative_float,
        default=1.0,
        help="Ridge strength in curve coordinates for the adaptive pilot (default: 1)",
    )
    parser.add_argument(
        "--voxel_batch_size",
        type=int,
        default=516,
        help="Fused solver and scoring voxel chunk size",
    )
    parser.add_argument(
        "--n_jobs",
        type=positive_int,
        default=1,
        help="Fused voxel-batch worker count (1 keeps serial behavior)",
    )
    parser.add_argument("--lambda_l2", type=float, default=0.01)
    parser.add_argument("--rank_k", type=int, default=None)
    parser.add_argument("--max_iter", type=int, default=1000)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--save_responses", action="store_true")
    parser.add_argument("--response_dt", type=float, default=1.0)
    parser.add_argument("--save_model", action="store_true")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    main(parser.parse_args())
