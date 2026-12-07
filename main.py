"""Fit a regression to a task battery and save R² and brain maps."""

import argparse
import pickle
from pathlib import Path
from typing import Literal

import numpy as np

from task_latent.constants import SLICE_TIMING_REF
from task_latent.dataset.loader import DataLoader, Dataset
from task_latent.model.basis import (
    HRFBasis,
    build_smoothness_matrix,
    convolve_event_with_basis,
)
from task_latent.model.nn_regression import (
    RowSpaceNuclearNormRegressor,
)
from task_latent.model.regression_diagnostics import (
    build_scoring_masks,
    score_scoring_masks,
)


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
    data: Dataset,
    hrf_basis: HRFBasis,
    normalize_condition_groups: bool = True,
    regressor_type: Literal["duration", "onset"] = "duration",
) -> tuple[
    dict[int, np.ndarray], list[tuple[str, str, int]], dict[tuple[str, str], float]
]:
    """Align task-condition-basis columns, optionally normalizing each pair.

    When enabled, divide the entire basis block for each task-condition pair
    by its Frobenius norm pooled across runs. When disabled, return raw design
    blocks and unit scales. Returned scales always describe the divisors
    actually applied, so they can be used to recover raw-design coefficients.
    Pooled rather than run-specific scales preserve shared coefficients.
    ``regressor_type`` selects duration boxcars or unit-area onset impulses.
    """
    if regressor_type not in ("duration", "onset"):
        raise ValueError("regressor_type must be 'duration' or 'onset'")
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
                    slicetime_ref=SLICE_TIMING_REF,
                    regressor_type=regressor_type,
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


def main(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir) / args.dataset / f"sub-{args.subject}"
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(args.dataset, args.subject)
    data = loader.load(normalize=True)

    hrf_basis = HRFBasis(
        duration_sec=30.0,
        # place knots every 2 seconds (1 / 0.5)
        knots_per_sec=0.5,
        knot_spacing="uniform",
        basis_type="cr",
        # constrain the HRF to be zero at onset
        zero_at_onset=True,
    )
    hrf_basis.create()

    X_runs, feature_labels, condition_scales = build_run_designs(
        data,
        hrf_basis,
        normalize_condition_groups=True,
        regressor_type=args.regressor_type,
    )
    if not X_runs or not feature_labels:
        raise ValueError("No modeled task events were found")

    # Release the run designs before allocating the much larger fMRI stack.
    X = np.vstack([X_run for X_run in X_runs.values()])
    del X_runs
    Y = np.vstack(data.fmri)

    model = RowSpaceNuclearNormRegressor(
        lambda_nuclear=args.lambda_nuclear,
        lambda_l2=args.lambda_l2,
        lambda_smooth=args.lambda_smooth,
        rank_k=args.rank_k,
        max_iter=args.max_iter,
        tol=args.tol,
        verbose=args.verbose,
    )

    # model = AdaptiveNuclearNormRegressor(
    #     lambda_nuclear=args.lambda_nuclear,
    #     lambda_l2=args.lambda_l2,
    #     gamma=2.0,
    #     rank_k=args.rank_k,
    #     verbose=args.verbose,
    # )
    if args.lambda_smooth:
        scales = [condition_scales[pair] for pair in condition_scales]
        penalty = build_smoothness_matrix(
            hrf_basis.basis,
            hrf_basis.times,
            np.asarray(scales),
            duration_sec=hrf_basis.duration_sec,
        )
        model.fit(X, Y, smoothness_matrix=penalty)
    else:
        model.fit(X, Y)
    # Preserve the feature mapping and scales with any saved model.
    model.feature_labels_ = feature_labels  # type: ignore[attr-defined]
    model.condition_scales_ = condition_scales  # type: ignore[attr-defined]
    model.hrf_basis_ = hrf_basis  # type: ignore[attr-defined]
    model.regressor_type_ = args.regressor_type  # type: ignore[attr-defined]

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
        "lambda_smooth": args.lambda_smooth,
        "regressor_type": args.regressor_type,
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
        model_path = out_dir / f"{args.model_filename}.pkl"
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
        print(f"Model filename prefix: {args.model_filename}")
    else:
        print("Model not saved")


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
    parser.add_argument(
        "--regressor-type",
        "--regressor_type",
        choices=("duration", "onset"),
        default="duration",
        help="Use full event durations or unit-area onset impulses (default: duration)",
    )
    parser.add_argument(
        "--lambda_nuclear",
        type=float,
        default=1e2,
        help="Nuclear norm penalty strength",
    )
    parser.add_argument(
        "--lambda_l2", type=float, default=0.01, help="L2 penalty strength"
    )
    parser.add_argument(
        "--lambda_smooth",
        "--lambda-smooth",
        type=float,
        default=0.0,
        help="Integrated response-curvature penalty strength (default: 0, disabled)",
    )
    parser.add_argument(
        "--rank_k",
        type=int,
        default=None,
        help="Rank for low-rank approximation (default: None)",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=1000,
        help="Maximum number of iterations for the solver",
    )
    parser.add_argument(
        "--tol", type=float, default=1e-4, help="Tolerance for convergence"
    )
    parser.add_argument(
        "--save_responses", action="store_true", help="Save condition responses"
    )
    parser.add_argument(
        "--response_dt",
        type=float,
        default=1.0,
        help="Time resolution for saved responses (in seconds)",
    )
    parser.add_argument(
        "--save_model", action="store_true", help="Save the fitted model"
    )
    parser.add_argument(
        "--model_filename",
        type=str,
        default="model",
        help="Prefix for the saved model files",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    main(parser.parse_args())
