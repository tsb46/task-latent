"""Fit the adaptive nuclear-norm regressor to a task battery and save the results."""

import argparse
import pickle
from pathlib import Path

import numpy as np

from task_latent.dataset.loader import DataLoader
from task_latent.io.spatial import mask_geometry
from task_latent.model.cv import score_runs
from task_latent.model.design import (
    build_run_designs,
    condition_responses,
    default_hrf,
    window_masks,
)
from task_latent.model.nn_regression import NuclearNormRegressor


def main(args: argparse.Namespace) -> None:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(args.dataset, args.subject)
    data = loader.load(normalize=True)
    hrf = default_hrf()
    X_runs, labels, scales = build_run_designs(data, hrf, args.regressor_type)

    params = {
        "lambda_nuclear": args.lambda_nuclear,
        "lambda_l2": args.lambda_l2,
        "gamma": args.gamma,
        "rank_k": args.rank_k,
    }
    model = NuclearNormRegressor(**params, verbose=args.verbose)
    model.fit(np.vstack(X_runs), np.vstack(data.fmri))
    model.feature_labels_ = labels  # type: ignore[attr-defined]
    model.condition_scales_ = scales  # type: ignore[attr-defined]
    model.hrf_basis_ = hrf  # type: ignore[attr-defined]
    if args.save_model:
        fingerprint, coordinates = mask_geometry(loader.mask)
        if model.Vt_.shape[1] != len(coordinates):
            raise ValueError("model voxel count does not match the loader mask")
        model.subject_ = args.subject  # type: ignore[attr-defined]
        model.dataset_ = args.dataset  # type: ignore[attr-defined]
        model.mask_fingerprint_ = fingerprint  # type: ignore[attr-defined]
        model.normalize_ = True  # type: ignore[attr-defined]

    # In-sample: the model is fit on every run.
    overall, windows = score_runs(
        model.predict, X_runs, data.fmri, window_masks(X_runs, labels)
    )
    tasks = {k[0]: v for k, v in windows.items() if len(k) == 1}
    conditions = {k: v for k, v in windows.items() if len(k) == 2}
    scores = {
        "r2_voxel": overall["r2"],
        "r2_mean": overall["r2_mean"],
        "r2_by_task": {t: v["r2_mean"] for t, v in tasks.items()},
        "r2_voxel_by_task": {t: v["r2"] for t, v in tasks.items()},
        "r2_by_condition": {c: v["r2_mean"] for c, v in conditions.items()},
        "n_frames_by_task": {t: v["frames"] for t, v in tasks.items()},
        "n_frames_by_condition": {c: v["frames"] for c, v in conditions.items()},
        "params": params,
        "feature_labels": labels,
        "condition_scales": scales,
        "singular_values": model.s_,
        "rank": model.get_rank(),
        "effective_rank": model.get_effective_rank(),
        "subject": args.subject,
        "dataset": args.dataset,
    }
    with (out_dir / "r2_scores.pkl").open("wb") as f:
        pickle.dump(scores, f)

    if len(model.Vt_):
        loader.to_4d(model.Vt_).to_filename(out_dir / "vt_maps.nii.gz")

    if args.save_responses:
        responses = condition_responses(model, hrf, labels, scales, args.response_dt)
        for (task, condition), resp in responses.items():
            task_dir = out_dir / "responses" / task
            task_dir.mkdir(parents=True, exist_ok=True)
            loader.to_4d(resp.astype(np.float32)).to_filename(
                task_dir / f"{condition.replace('/', '_')}.nii.gz"
            )

    if args.save_model:
        with (out_dir / f"{args.model_filename}.pkl").open("wb") as f:
            pickle.dump(model, f)

    print(
        f"Saved fit to {out_dir}: in-sample mean R²={overall['r2_mean']:.4g}, "
        f"rank={scores['rank']}, effective rank={scores['effective_rank']:.2f}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-s", "--subject", required=True)
    p.add_argument(
        "-d",
        "--dataset",
        required=True,
        choices=("multitask", "language", "euskalibur"),
    )
    p.add_argument("-o", "--out-dir", "--out_dir", type=Path, default=Path("outputs"))
    p.add_argument("--lambda-nuclear", "--lambda_nuclear", type=float, default=10.0)
    p.add_argument("--lambda-l2", "--lambda_l2", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=2.0, help="adaptive weight exponent")
    p.add_argument("--rank-k", "--rank_k", type=int, default=None)
    p.add_argument(
        "--regressor-type",
        "--regressor_type",
        choices=("duration", "onset"),
        default="duration",
    )
    p.add_argument("--save-model", "--save_model", action="store_true")
    p.add_argument("--model-filename", "--model_filename", default="model")
    p.add_argument("--save-responses", "--save_responses", action="store_true")
    p.add_argument("--response-dt", "--response_dt", type=float, default=1.0)
    p.add_argument("-v", "--verbose", type=int, nargs="?", const=1, default=0)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
