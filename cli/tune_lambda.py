"""Tune nuclear-norm regression hyperparameters with whole-run cross-validation.

Writes a standalone pickle report; the fitting command does not read it.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

from task_latent.dataset.loader import DataLoader
from task_latent.model.cv import cross_validate
from task_latent.model.design import (
    build_run_designs,
    default_hrf,
    window_masks,
)
from task_latent.model.nn_regression import NuclearNormRegressor


def _progress(event: dict) -> None:
    print(
        f"[{event['candidate']}/{event['n_candidates']}] {event['params']} "
        f"fold {event['fold']}/{event['n_folds']} R²={event['r2_mean']:.4g} "
        f"rank={event['rank']} effective rank={event['effective_rank']:.2f}",
        flush=True,
    )


def _rank_diagnostics(model: NuclearNormRegressor) -> dict:
    return {"rank": model.get_rank(), "effective_rank": model.get_effective_rank()}


def run(args: argparse.Namespace) -> dict:
    if args.out.exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    data = DataLoader(args.dataset, args.subject).load(normalize=True)
    X_runs, labels, _ = build_run_designs(data, default_hrf(), args.regressor_type)
    run_ids = [(m.label, str(m.session), str(m.run)) for m in data.scan_metadata]

    grid = {
        "lambda_nuclear": args.lambda_nuclear,
        "lambda_l2": args.lambda_l2,
        "gamma": args.gamma,
    }
    cv = cross_validate(
        NuclearNormRegressor,
        grid,
        X_runs,
        data.fmri,
        n_splits=args.n_splits,
        seed=args.seed,
        run_ids=run_ids,
        windows=window_masks(X_runs, labels),
        diagnostics=_rank_diagnostics,
        progress=_progress if args.verbose else None,
    )
    report = {
        "subject": args.subject,
        "dataset": args.dataset,
        "regressor_type": args.regressor_type,
        "feature_labels": labels,
        "param_grid": grid,
        "cv": cv,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        pickle.dump(report, f)

    print("\nCandidates by pooled held-out mean R² (selection scores are optimistic):")
    for r in sorted(cv["results"], key=lambda r: -r["metrics"]["r2_mean"]):
        eff = np.mean([f["effective_rank"] for f in r["folds"]])
        print(
            f"  {r['metrics']['r2_mean']:.6g}  mean effective rank={eff:.2f}  {r['params']}"
        )
    print(f"Selected: {cv['selected']}\nSaved report: {args.out}")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-s", "--subject", required=True)
    p.add_argument(
        "-d",
        "--dataset",
        required=True,
        choices=("multitask", "language", "euskalibur"),
    )
    p.add_argument(
        "--lambda-nuclear",
        "--lambda_nuclear",
        nargs="+",
        type=float,
        default=[10.0, 100.0, 1000.0],
    )
    p.add_argument(
        "--lambda-l2", "--lambda_l2", nargs="+", type=float, default=[0.001, 0.01, 0.1]
    )
    p.add_argument("--gamma", nargs="+", type=float, default=[1.0])
    p.add_argument("--n-splits", "--n_splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--regressor-type",
        "--regressor_type",
        choices=("duration", "onset"),
        default="duration",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--out", type=Path, required=True, help="new pickle report path")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
