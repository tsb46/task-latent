"""Tune nuclear-norm, L2, and temporal-smoothness penalties by whole-run CV.

Raw designs are normalized independently in each fold using only its training
runs. Fold divisors are saved with the sweep; they are not full-data refit scales.
"""

from __future__ import annotations

import argparse
import numbers
import pickle
import platform
from pathlib import Path
from typing import Any

import numpy as np

from main import build_run_designs
from task_latent.dataset.loader import DataLoader
from task_latent.model.basis import HRFBasis
from task_latent.model.regression_diagnostics import lambda_sweep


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
    """Build the nuclear-norm tuning command-line parser."""
    parser = argparse.ArgumentParser(
        description="Tune nuclear, L2, and temporal-smoothness penalties with whole-run cross-validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-s", "--subject", required=True, help="Subject ID, for example 02"
    )
    parser.add_argument(
        "-d", "--dataset", required=True, choices=("multitask", "language")
    )
    parser.add_argument(
        "--regressor-type",
        "--regressor_type",
        choices=("duration", "onset"),
        default="duration",
        help="Use full event durations or unit-area onset impulses",
    )
    parser.add_argument(
        "--lambda-nuclear",
        "--lambda_nuclear",
        required=True,
        nargs="+",
        type=nonnegative_float,
        help="Nuclear-norm penalty grid",
    )
    parser.add_argument(
        "--lambda-l2",
        "--lambda_l2",
        required=True,
        nargs="+",
        type=nonnegative_float,
        help="L2 penalty grid",
    )
    parser.add_argument(
        "--lambda-smooth",
        "--lambda_smooth",
        nargs="+",
        type=nonnegative_float,
        default=[0.0],
        help="Temporal roughness penalty grid (0 disables smoothing)",
    )
    parser.add_argument(
        "--smoothness-duration-sec",
        "--smoothness_duration_sec",
        type=positive_float,
        default=None,
        help="Optional integration duration for temporal roughness in seconds",
    )
    parser.add_argument("--rank-k", "--rank_k", type=positive_int)
    parser.add_argument("--n-splits", "--n_splits", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-voxels", "--max_voxels", type=positive_int)
    parser.add_argument(
        "--voxel-batch-size", "--voxel_batch_size", type=positive_int, default=516
    )
    parser.add_argument("--max-iter", "--max_iter", type=positive_int, default=1000)
    parser.add_argument("--tol", type=positive_float, default=1e-4)
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Print CV progress"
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
    return label, session, None if run is None else str(run)


def run_sort_key(identity: tuple[str, str, str | None]) -> tuple[str, str, bool, str]:
    """Return a deterministic sort key for physical run identities."""
    label, session, run = identity
    return label, session, run is not None, run or ""


def mean_finite_r2(result: dict[str, Any]) -> float:
    """Return mean finite held-out voxel R-squared for one penalty triple."""
    values = np.asarray(result["overall"]["r2"], dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def summarize_r2(values: Any) -> dict[str, Any]:
    """Summarize finite voxelwise R² values with mean and distribution percentiles.

    Parameters
    ----------
    values : array-like
        Voxelwise R² scores. Non-finite entries are excluded.

    Returns
    -------
    dict
        Finite voxel count, mean, and the 5th, 25th, 50th, 75th, and 95th
        percentiles. Scores are not clipped, so negative R² values remain visible.

    Examples
    --------
    >>> summary = summarize_r2([0.1, 0.2, 0.3, float("nan")])
    >>> summary["mean"], summary["percentiles"]["p50"]
    (0.2, 0.2)
    """
    scores = np.asarray(values, dtype=float)
    finite = scores[np.isfinite(scores)]
    percentiles = (5, 25, 50, 75, 95)
    return {
        "valid_voxels": int(finite.size),
        "mean": float(finite.mean()) if finite.size else float("nan"),
        "percentiles": {
            f"p{percentile}": float(value)
            for percentile, value in zip(
                percentiles,
                np.percentile(finite, percentiles)
                if finite.size
                else [np.nan] * len(percentiles),
            )
        },
    }


def rank_lambda_results(sweep: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank penalty triples by mean finite held-out voxel R-squared."""
    ranked = []
    for result in sweep["results"]:
        r2 = mean_finite_r2(result)
        split_diagnostics = []
        for split_index, fold in enumerate(result["folds"], start=1):
            diagnostic = {
                "split": split_index,
                "status": fold.get("status", "unknown"),
                "validation_runs": fold.get("validation", []),
                "training_scales": fold.get("training_scales"),
            }
            if diagnostic["status"] == "scored":
                diagnostic.update(summarize_r2(fold["r2"]))
            else:
                diagnostic["missing_training_pairs"] = fold.get(
                    "missing_training_pairs", []
                )
                diagnostic["invalid_training_scale_pairs"] = fold.get(
                    "invalid_training_scale_pairs", []
                )
            split_diagnostics.append(diagnostic)
        scored_splits = [
            split for split in split_diagnostics if split["status"] == "scored"
        ]
        mean_fold_r2 = (
            float(np.mean([split["mean"] for split in scored_splits]))
            if scored_splits
            else float("nan")
        )
        mean_fold_percentiles = {
            percentile: (
                float(
                    np.mean(
                        [split["percentiles"][percentile] for split in scored_splits]
                    )
                )
                if scored_splits
                else float("nan")
            )
            for percentile in ("p5", "p25", "p50", "p75", "p95")
        }
        ranked.append(
            {
                "lambda_nuclear": result["lambda_nuclear"],
                "lambda_l2": result["lambda_l2"],
                "lambda_smooth": result.get("lambda_smooth", 0.0),
                "mean_finite_r2": r2,
                "r2_valid_voxels": result["overall"]["r2_valid_voxels"],
                "scored_folds": sum(
                    fold.get("status") == "scored" for fold in result["folds"]
                ),
                "mean_fold_r2": mean_fold_r2,
                "mean_fold_percentiles": mean_fold_percentiles,
                "split_diagnostics": split_diagnostics,
            }
        )
    ranked.sort(
        key=lambda row: (
            not np.isfinite(row["mean_finite_r2"]),
            -row["mean_finite_r2"] if np.isfinite(row["mean_finite_r2"]) else 0.0,
            row["lambda_nuclear"],
            row["lambda_l2"],
            row["lambda_smooth"],
        )
    )
    return ranked


def select_best_lambda(
    ranked: list[dict[str, Any]],
) -> tuple[float, float, float] | None:
    """Select the best finite-R² triple, with smallest penalties breaking ties."""
    if not ranked or not np.isfinite(ranked[0]["mean_finite_r2"]):
        return None
    return (
        ranked[0]["lambda_nuclear"],
        ranked[0]["lambda_l2"],
        ranked[0].get("lambda_smooth", 0.0),
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load data, execute the nuclear penalty sweep, and save a report."""
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Output already exists: {args.out}")
    if not args.out.parent.is_dir():
        raise ValueError("Output parent directory does not exist")
    if args.n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")

    data = DataLoader(args.dataset, args.subject).load(normalize=True)
    if not data.fmri:
        raise ValueError("No fMRI runs were found")
    basis = HRFBasis(
        duration_sec=30.0,
        knots_per_sec=0.5,
        knot_spacing="uniform",
        basis_type="cr",
        zero_at_onset=True,
    ).create()
    X_by_run, feature_labels, _ = build_run_designs(
        data,
        basis,
        normalize_condition_groups=False,
        regressor_type=args.regressor_type,
    )
    if not X_by_run or not feature_labels:
        raise ValueError("No modeled task events were found")
    pairs = list(
        dict.fromkeys((task, condition) for task, condition, _ in feature_labels)
    )
    run_conditions, run_tasks = event_run_metadata(data.events, pairs)

    ids = [run_id(meta.label, meta.session, meta.run) for meta in data.scan_metadata]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate physical run identity")
    order = sorted(range(len(ids)), key=lambda index: run_sort_key(ids[index]))
    if args.n_splits > len(order):
        raise ValueError("n_splits cannot exceed the number of loaded runs")

    total_voxels = data.fmri[0].shape[1]
    n_voxels = min(args.max_voxels or total_voxels, total_voxels)
    X = [X_by_run[index] for index in order]
    Y = [data.fmri[index][:, :n_voxels] for index in order]
    run_conditions = [run_conditions[index] for index in order]
    run_tasks = [run_tasks[index] for index in order]
    ordered_ids = [ids[index] for index in order]
    estimator_options = {
        "rank_k": args.rank_k,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "verbose": 1 if args.verbose else 0,
    }
    sweep = lambda_sweep(
        X,
        Y,
        pairs,
        basis.basis,
        basis.times,
        run_conditions,
        run_tasks,
        args.lambda_nuclear,
        args.lambda_l2,
        n_splits=args.n_splits,
        seed=args.seed,
        estimator_options=estimator_options,
        voxel_batch_size=args.voxel_batch_size,
        verbose=args.verbose,
        lambdas_smooth=getattr(args, "lambda_smooth", [0.0]),
        normalize_training_designs=True,
        smoothness_duration_sec=getattr(args, "smoothness_duration_sec", None),
    )
    ranked = rank_lambda_results(sweep)
    best = select_best_lambda(ranked)
    report = {
        "provenance": {
            "subject": args.subject,
            "dataset": args.dataset,
            "normalize": True,
            "regressor_type": args.regressor_type,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "lambda_nuclear_grid": list(args.lambda_nuclear),
            "lambda_l2_grid": list(args.lambda_l2),
            "lambda_smooth_grid": list(getattr(args, "lambda_smooth", [0.0])),
            "smoothness_duration_sec": getattr(args, "smoothness_duration_sec", None),
            "n_splits": args.n_splits,
            "seed": args.seed,
            "estimator_options": estimator_options,
            "design_normalization": "condition Frobenius norms computed from training runs separately for each fold and applied to training and validation",
            "voxel_selection": {
                "kind": "first_n",
                "indices": np.arange(n_voxels),
                "total_voxels": total_voxels,
                "requested_max_voxels": args.max_voxels,
            },
            "runs": [
                dict(zip(("label", "session", "run"), identity))
                for identity in ordered_ids
            ],
        },
        "scoring_description": "Whole-run CV; residual sums pooled across held-out runs; SST centered within each held-out run; candidates ranked by mean finite voxel R-squared.",
        "basis": basis.basis,
        "basis_times": basis.times,
        "condition_scales": None,
        "condition_scales_description": "Fold-specific training scales are recorded in lambda_sweep; no full-data refit scales were computed.",
        "ranked_candidates": ranked,
        "best_parameters": (
            {"lambda_nuclear": best[0], "lambda_l2": best[1], "lambda_smooth": best[2]}
            if best is not None
            else None
        ),
        "lambda_sweep": sweep,
    }

    with args.out.open("xb") as stream:
        pickle.dump(report, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("Nuclear-norm tuning results:")
    print(
        "Candidates ranked by pooled R²; displayed R² summaries are averages over scored folds."
    )
    for rank, row in enumerate(ranked, start=1):
        percentiles = row["mean_fold_percentiles"]
        print(
            f"  {rank}. lambda_nuclear={row['lambda_nuclear']:g} "
            f"lambda_l2={row['lambda_l2']:g} "
            f"lambda_smooth={row['lambda_smooth']:g} "
            f"mean_fold_r2={row['mean_fold_r2']:.6f} "
            f"folds={row['scored_folds']} "
            f"R²[p05={percentiles['p5']:.6f}, p25={percentiles['p25']:.6f}, "
            f"p50={percentiles['p50']:.6f}, p75={percentiles['p75']:.6f}, "
            f"p95={percentiles['p95']:.6f}]"
        )
        for split in row["split_diagnostics"]:
            if split["status"] != "scored":
                print(
                    f"     fold {split['split']} skipped: {split['status']}; "
                    f"missing={split.get('missing_training_pairs', [])}; "
                    f"invalid_scales={split.get('invalid_training_scale_pairs', [])}"
                )
    if best is None:
        print("No finite R-squared result; no penalty triple could be selected.")
    else:
        print(
            f"Selected parameters: lambda_nuclear={best[0]:g}, lambda_l2={best[1]:g}, lambda_smooth={best[2]:g}"
        )
    print(f"Saved tuning report to {args.out}")
    return report


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run penalty tuning."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
