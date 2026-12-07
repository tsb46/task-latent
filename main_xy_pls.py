"""Fit unregularized simultaneous XY-PLS to an fMRI task battery."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from main import build_run_designs
from task_latent.dataset.loader import DataLoader
from task_latent.model.basis import HRFBasis
from task_latent.model.regression_diagnostics import build_scoring_masks
from task_latent.model.xy_pls import XYPLSRegressor


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def predict_responses(
    model: XYPLSRegressor,
    basis: HRFBasis,
    feature_labels: list[tuple[str, str, int]],
    condition_scales: dict[tuple[str, str], float],
    dt: float,
) -> dict[tuple[str, str], np.ndarray]:
    n_times = len(np.arange(0.0, basis.duration_sec + dt, dt))
    delta = np.zeros(n_times)
    delta[0] = 1.0
    delta_basis = basis.project(delta, tr=dt)
    positions = {label: i for i, label in enumerate(feature_labels)}
    n_basis = basis.basis.shape[1]
    zero = np.zeros((n_times, len(feature_labels)))
    baseline = model.predict(zero)
    responses = {}
    for pair, scale in condition_scales.items():
        unit = zero.copy()
        cols = [positions[(*pair, k)] for k in range(n_basis)]
        unit[:, cols] = delta_basis / scale
        responses[pair] = model.predict(unit) - baseline
    return responses


def pooled_r2(
    X: np.ndarray,
    Y: np.ndarray,
    model: XYPLSRegressor,
    voxel_chunk_size: int = 20000,
) -> tuple[float, np.ndarray]:
    ss_res = np.zeros(Y.shape[1])
    ss_tot = np.zeros(Y.shape[1])
    for start in range(0, Y.shape[1], voxel_chunk_size):
        stop = min(Y.shape[1], start + voxel_chunk_size)
        actual = Y[:, start:stop]
        predicted = model.predict_chunk(X, voxel_slice=slice(start, stop))
        ss_res[start:stop] = np.sum((actual - predicted) ** 2, axis=0)
        ss_tot[start:stop] = np.sum((actual - actual.mean(axis=0)) ** 2, axis=0)
    r2 = np.full(Y.shape[1], np.nan)
    threshold = np.finfo(float).eps * Y.shape[0]
    valid = ss_tot > threshold
    r2[valid] = 1.0 - ss_res[valid] / ss_tot[valid]
    finite = r2[np.isfinite(r2)]
    mean = float(finite.mean()) if finite.size else float("nan")
    return mean, r2


def window_scores(
    model: XYPLSRegressor,
    X: np.ndarray,
    Y: np.ndarray,
    masks: dict[str, np.ndarray],
    voxel_chunk_size: int = 20000,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    voxel_scores = {}
    for label, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (Y.shape[0],) or mask.sum() < 2:
            continue
        values = np.empty(Y.shape[1])
        for start in range(0, Y.shape[1], voxel_chunk_size):
            stop = min(Y.shape[1], start + voxel_chunk_size)
            pred = model.predict_chunk(X, voxel_slice=slice(start, stop))
            values[start:stop] = model._r2_raw(Y[mask, start:stop], pred[mask])
        voxel_scores[label] = values
    means = {label: float(np.mean(values)) for label, values in voxel_scores.items()}
    return means, voxel_scores


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit unregularized simultaneous XY-PLS"
    )
    parser.add_argument("-s", "--subject", required=True)
    parser.add_argument(
        "-d", "--dataset", required=True, choices=("multitask", "language")
    )
    parser.add_argument("-o", "--out_dir", default="outputs")
    parser.add_argument(
        "--n-predictor-components",
        "--n_predictor_components",
        "--q",
        dest="n_predictor_components",
        type=positive_int,
        default=10,
        help="Number of predictor latent components",
    )
    parser.add_argument(
        "--n-response-components",
        "--n_response_components",
        "--u",
        dest="n_response_components",
        type=positive_int,
        default=10,
        help="Number of response latent components",
    )
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--save-responses", action="store_true")
    parser.add_argument(
        "--regressor-type", "--regressor_type",
        choices=("duration", "onset"), default="duration",
        help="Use full event durations or unit-area onset impulses (default: duration)",
    )
    parser.add_argument("--response-dt", type=float, default=2.0)
    parser.add_argument("--voxel-chunk-size", type=positive_int, default=20000)
    parser.add_argument("-v", "--verbose", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.response_dt <= 0:
        raise ValueError("response_dt must be positive")

    out_dir = Path(args.out_dir) / args.dataset / f"sub-{args.subject}"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = DataLoader(args.dataset, args.subject).load(normalize=True)
    basis = HRFBasis(
        duration_sec=30.0,
        knots_per_sec=0.5,
        knot_spacing="uniform",
        basis_type="cr",
        zero_at_onset=True,
    ).create()
    X_runs, feature_labels, scales = build_run_designs(
        data, basis, normalize_condition_groups=True, regressor_type=args.regressor_type
    )
    if not X_runs:
        raise ValueError("No modeled task events were found")
    X = np.vstack([X_runs[index] for index in sorted(X_runs)]).astype(
        np.float32, copy=False
    )
    Y = np.vstack([run.astype(np.float32, copy=False) for run in data.fmri])
    masks = build_scoring_masks(data)

    # Release duplicate per-run fMRI views now that Y and the task masks exist.
    data.fmri.clear()

    model = XYPLSRegressor(
        n_predictor_components=args.n_predictor_components,
        n_response_components=args.n_response_components,
    ).fit(X, Y)
    model.feature_labels_ = feature_labels
    model.condition_scales_ = scales
    model.hrf_basis_ = basis
    model.regressor_type_ = args.regressor_type

    mean_r2, r2_voxel = pooled_r2(X, Y, model, args.voxel_chunk_size)
    r2_by_window, voxel_by_window = window_scores(
        model, X, Y, masks, args.voxel_chunk_size
    )
    scores = {
        "r2_mean": mean_r2,
        "r2_voxel": r2_voxel,
        "r2_percentiles": {
            p: float(v)
            for p, v in zip(
                (5, 25, 50, 75, 90, 95, 99),
                np.nanpercentile(r2_voxel, (5, 25, 50, 75, 90, 95, 99)),
            )
        },
        "r2_by_task": r2_by_window,
        "r2_voxel_by_task": voxel_by_window,
        "feature_labels": feature_labels,
        "condition_scales": scales,
        "subject": args.subject,
        "dataset": args.dataset,
        "n_predictor_components": model.n_predictor_components,
        "n_response_components": model.n_response_components,
        "reduced_rank": model.reduced_rank_,
        "params": {
            "n_predictor_components": args.n_predictor_components,
            "n_response_components": args.n_response_components,
            "model": "simultaneous_xy_pls",
            "regressor_type": args.regressor_type,
        },
    }

    r2_path = out_dir / "r2_scores.pkl"
    with r2_path.open("wb") as stream:
        pickle.dump(scores, stream, protocol=pickle.HIGHEST_PROTOCOL)

    response_weight_path = out_dir / "response_weights.nii.gz"
    DataLoader(args.dataset, args.subject).to_4d(model.G_.T).to_filename(
        response_weight_path
    )

    if args.save_model:
        with (out_dir / "xy_pls_model.pkl").open("xb") as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)

    if args.save_responses:
        responses = predict_responses(
            model, basis, feature_labels, scales, args.response_dt
        )
        loader = DataLoader(args.dataset, args.subject)
        response_dir = out_dir / "responses"
        for (task, condition), response in responses.items():
            task_dir = response_dir / task
            task_dir.mkdir(parents=True, exist_ok=True)
            loader.to_4d(response.astype(np.float32)).to_filename(
                task_dir / f"{condition.replace('/', '_')}.nii.gz"
            )

    print(
        "XY-PLS: "
        f"predictor_components={model.n_predictor_components}, "
        f"response_components={model.n_response_components}, "
        f"in-sample mean finite R²={mean_r2:.4f}"
    )
    print(f"Saved R² scores to {r2_path}")
    print(f"Saved response weight maps to {response_weight_path}")


if __name__ == "__main__":
    main()
