"""Cross-validated tuning runner for the fused graph-fusion penalty."""

from __future__ import annotations

import argparse
import numbers
import pickle
import platform
from pathlib import Path
from typing import Any

import numpy as np

from main import build_fused_designs
from task_latent.dataset.loader import DataLoader
from task_latent.model.basis import HRFBasis
from task_latent.model.fused_diagnostics import lambda_sweep


def positive_int(value: str) -> int:
    """Parse a positive integer command-line value."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_float(value: str) -> float:
    """Parse a finite nonnegative floating-point command-line value."""
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def positive_float(value: str) -> float:
    """Parse a finite positive floating-point command-line value."""
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Build the lambda-tuning command-line parser."""
    parser = argparse.ArgumentParser(
        description="Tune lambda_fusion with whole-run cross-validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-s", "--subject", required=True, help="Subject ID, for example 02"
    )
    parser.add_argument(
        "-d", "--dataset", required=True, choices=("multitask", "language")
    )
    parser.add_argument(
        "--lambdas",
        required=True,
        nargs="+",
        type=nonnegative_float,
        help="Fusion penalty grid, for example 0 0.01 0.1 1 10",
    )
    parser.add_argument(
        "--adaptive_fusion",
        "--adaptive-fusion",
        action="store_true",
        help="Use per-voxel ridge-pilot adaptive fusion weights",
    )
    parser.add_argument(
        "--adaptive_ridge_alpha",
        "--adaptive-ridge-alpha",
        type=nonnegative_float,
        default=1.0,
        help="Ridge strength in curve coordinates for the adaptive pilot",
    )
    parser.add_argument("--n_splits", "--n-splits", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_voxels", "--max-voxels", type=positive_int)
    parser.add_argument(
        "--voxel_batch_size", "--voxel-batch-size", type=positive_int, default=516
    )
    parser.add_argument("--n_jobs", "--n-jobs", type=positive_int, default=1)
    parser.add_argument("--max_iter", "--max-iter", type=positive_int, default=1000)
    parser.add_argument("--tol", type=positive_float, default=1e-4)
    parser.add_argument(
        "--fusion_tolerance", "--fusion-tolerance", type=nonnegative_float, default=1e-4
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print tuning and cross-validation progress",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New pickle report path"
    )
    return parser


def event_run_metadata(
    events: list[Any], pairs: list[tuple[str, str]]
) -> tuple[list[set[tuple[str, str]]], list[set[str]]]:
    """Return modeled condition coverage and event task identities for runs."""
    pair_set = set(pairs)
    conditions: list[set[tuple[str, str]]] = []
    tasks: list[set[str]] = []
    for frame in events:
        observed = (
            set(zip(frame["task"], frame["trial_type"])) if not frame.empty else set()
        )
        conditions.append(observed & pair_set)
        tasks.append({task for task, _ in observed})
    return conditions, tasks


def run_id(
    label: str, session: str, run: str | int | None
) -> tuple[str, str, str | None]:
    """Return a JSON/pickle-safe physical run identity."""
    if any(
        not isinstance(value, str) or not value.strip() for value in (label, session)
    ):
        raise ValueError("Run identity label and session must be nonempty strings")
    if (
        isinstance(run, bool)
        or not (run is None or isinstance(run, (str, numbers.Integral)))
        or (isinstance(run, str) and not run.strip())
    ):
        raise ValueError("Run identity run must be a nonempty string, integer, or null")
    return (label, session, None if run is None else str(run))


def run_sort_key(identity: tuple[str, str, str | None]) -> tuple[str, str, bool, str]:
    """Return a deterministic sort key for physical run identities."""
    label, session, run = identity
    return label, session, run is not None, run or ""


def mean_finite_r2(result: dict[str, Any]) -> float:
    """Return mean finite held-out voxel R-squared for one lambda result."""
    r2 = np.asarray(result["overall"]["r2"], dtype=float)
    finite = r2[np.isfinite(r2)]
    return float(finite.mean()) if finite.size else float("nan")


def rank_lambda_results(sweep: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank lambda candidates and report the mean finite held-out R-squared."""
    ranked: list[dict[str, Any]] = []
    for result in sweep["results"]:
        r2 = mean_finite_r2(result)
        ranked.append(
            {
                "lambda_fusion": result["lambda_fusion"],
                "mean_finite_r2": r2,
                "r2_valid_voxels": result["overall"]["r2_valid_voxels"],
                "converged_voxels": sum(
                    fold.get("converged_voxels", 0)
                    for fold in result["folds"]
                    if fold.get("status") == "scored"
                ),
            }
        )
    ranked.sort(
        key=lambda row: (
            np.isnan(row["mean_finite_r2"]),
            -(
                row["mean_finite_r2"]
                if np.isfinite(row["mean_finite_r2"])
                else float("-inf")
            ),
            row["lambda_fusion"],
        )
    )
    return ranked


def select_best_lambda(ranked: list[dict[str, Any]]) -> float | None:
    """Select the highest finite mean-R-squared lambda; return the smallest tie."""
    finite = [row for row in ranked if np.isfinite(row["mean_finite_r2"])]
    return finite[0]["lambda_fusion"] if finite else None


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load data, execute ``lambda_sweep``, and save a tuning report."""
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Output already exists: {args.out}")
    if not args.out.parent.is_dir():
        raise ValueError("Output parent directory does not exist")
    if args.n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")

    data = DataLoader(args.dataset, args.subject).load(normalize=True)
    basis = HRFBasis(
        duration_sec=30.0,
        knots_per_sec=0.25,
        knot_spacing="uniform",
        basis_type="cr",
        zero_at_onset=True,
    ).create()
    X_runs, pairs, scales = build_fused_designs(data, basis)
    run_conditions, event_tasks = event_run_metadata(data.events, pairs)

    if args.n_splits > len(X_runs):
        raise ValueError("n_splits cannot exceed the number of loaded runs")
    if not X_runs:
        raise ValueError("No modeled runs were found")

    ids = [run_id(meta.label, meta.session, meta.run) for meta in data.scan_metadata]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate physical run identity")
    order = sorted(range(len(ids)), key=lambda i: run_sort_key(ids[i]))

    total_voxels = data.fmri[0].shape[1]
    n_voxels = min(args.max_voxels or total_voxels, total_voxels)
    X = [X_runs[i] for i in order]
    Y = [data.fmri[i][:, :n_voxels] for i in order]
    run_conditions = [run_conditions[i] for i in order]
    event_tasks = [event_tasks[i] for i in order]

    estimator_options = {
        "max_iter": args.max_iter,
        "tol": args.tol,
        "voxel_batch_size": args.voxel_batch_size,
        "n_jobs": args.n_jobs,
        "verbose": 1 if args.verbose else 0,
        "adaptive_fusion": getattr(args, "adaptive_fusion", False),
        "adaptive_ridge_alpha": getattr(args, "adaptive_ridge_alpha", 1.0),
    }
    sweep = lambda_sweep(
        X,
        Y,
        pairs,
        basis.basis,
        basis.times,
        run_conditions,
        event_tasks,
        args.lambdas,
        n_splits=args.n_splits,
        seed=args.seed,
        estimator_options=estimator_options,
        voxel_batch_size=args.voxel_batch_size,
        fusion_tolerance=args.fusion_tolerance,
        verbose=args.verbose,
        normalize_train_design=False,
    )
    ranked = rank_lambda_results(sweep)
    best = select_best_lambda(ranked)

    report = {
        "provenance": {
            "subject": args.subject,
            "dataset": args.dataset,
            "normalize": False,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "lambdas": list(args.lambdas),
            "n_splits": args.n_splits,
            "seed": args.seed,
            "estimator_options": estimator_options,
            "design_normalization": (
                "condition norms from training runs, applied to validation runs"
                if getattr(args, "adaptive_fusion", False)
                else "condition norms computed across all runs"
            ),
            "fusion_tolerance": args.fusion_tolerance,
            "voxel_selection": {
                "kind": "first_n",
                "indices": np.arange(n_voxels),
                "total_voxels": total_voxels,
                "requested_max_voxels": args.max_voxels,
            },
            "runs": [dict(zip(("label", "session", "run"), ids[i])) for i in order],
        },
        "scoring_description": "Whole-run CV; pooled within-run centered SST; candidate ranking uses mean finite voxel R-squared.",
        "basis": basis.basis,
        "basis_times": basis.times,
        "condition_scales": scales,
        "ranked_lambdas": ranked,
        "best_lambda_fusion": best,
        "lambda_sweep": sweep,
    }

    with args.out.open("xb") as stream:
        pickle.dump(report, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("Lambda tuning results:")
    for rank, row in enumerate(ranked, start=1):
        print(
            f"  {rank}. lambda={row['lambda_fusion']:g} mean_finite_r2={row['mean_finite_r2']:.6f}"
        )
    if best is None:
        print("No finite R-squared result; no lambda could be selected.")
    else:
        print(f"Selected lambda_fusion: {best:g}")
    print(f"Saved tuning report to {args.out}")
    return report


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run lambda tuning."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
