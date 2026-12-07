"""Tune predictor and response component counts for simultaneous XY-PLS."""

from __future__ import annotations

import argparse
import pickle
import platform
from itertools import product
from pathlib import Path

import numpy as np

from main import build_run_designs
from task_latent.dataset.loader import DataLoader
from task_latent.model.basis import HRFBasis
from task_latent.model.regression_diagnostics import whole_run_splits
from task_latent.model.xy_pls import XYPLSRegressor


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def component_grid(values: list[str]) -> list[int]:
    parsed = [positive_int(value) for value in values]
    if len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError("component grids must not contain duplicates")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Whole-run CV for simultaneous XY-PLS")
    parser.add_argument("-s", "--subject", required=True)
    parser.add_argument(
        "-d", "--dataset", required=True, choices=("multitask", "language")
    )
    parser.add_argument(
        "--n-predictor-components",
        "--n_predictor_components",
        "--predictor-components",
        "--q",
        "--q-grid",
        dest="n_predictor_components",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--n-response-components",
        "--n_response_components",
        "--response-components",
        "--u",
        "--u-grid",
        dest="n_response_components",
        nargs="+",
        required=True,
    )
    parser.add_argument("--n-splits", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-voxels", type=positive_int)
    parser.add_argument("--voxel-batch-size", type=positive_int, default=516)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def score_fold(
    model: XYPLSRegressor, X: np.ndarray, Y: np.ndarray, voxel_batch_size: int
) -> dict:
    ssr = np.zeros(Y.shape[1])
    sst = np.zeros(Y.shape[1])
    energy = np.zeros(Y.shape[1])
    for start in range(0, Y.shape[1], voxel_batch_size):
        stop = min(Y.shape[1], start + voxel_batch_size)
        actual = Y[:, start:stop]
        predicted = model.predict(X)[:, start:stop]
        ssr[start:stop] += np.sum((actual - predicted) ** 2, axis=0)
        centered = actual - actual.mean(axis=0)
        sst[start:stop] += np.sum(centered**2, axis=0)
        energy[start:stop] += np.sum(actual**2, axis=0)
    threshold = np.finfo(float).eps * Y.shape[0] * energy
    valid = sst > threshold
    r2 = np.full(Y.shape[1], np.nan)
    r2[valid] = 1.0 - ssr[valid] / sst[valid]
    return {"r2": r2, "valid_voxels": int(valid.sum()), "frames": Y.shape[0]}


def mean_finite(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        predictor_component_grid = component_grid(args.n_predictor_components)
        response_component_grid = component_grid(args.n_response_components)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if args.seed < 0:
        parser.error("seed must be nonnegative")

    data = DataLoader(args.dataset, args.subject).load(normalize=True)
    basis = HRFBasis(
        duration_sec=30.0,
        knots_per_sec=0.5,
        knot_spacing="uniform",
        basis_type="cr",
        zero_at_onset=True,
    ).create()
    X_runs, feature_labels, _ = build_run_designs(
        data, basis, normalize_condition_groups=False
    )
    if not X_runs:
        parser.error("No modeled task events were found")

    pairs = list(
        dict.fromkeys((task, condition) for task, condition, _ in feature_labels)
    )
    pair_set = set(pairs)
    run_conditions = []
    for events in data.events:
        run_conditions.append(
            set(zip(events["task"], events["trial_type"])) & pair_set
            if not events.empty
            else set()
        )

    order = sorted(
        range(len(data.fmri)),
        key=lambda i: (
            data.scan_metadata[i].label,
            data.scan_metadata[i].session,
            str(data.scan_metadata[i].run or ""),
        ),
    )
    X_runs = {i: X_runs[i] for i in order}
    Y_runs = [
        data.fmri[i][:, : args.max_voxels] if args.max_voxels else data.fmri[i]
        for i in order
    ]
    X_list = [X_runs[i] for i in order]
    run_conditions = [run_conditions[i] for i in order]

    if args.n_splits > len(order):
        parser.error("n_splits cannot exceed the number of loaded runs")
    folds = whole_run_splits(run_conditions, pairs, args.n_splits, args.seed)
    k = basis.basis.shape[1]

    for fold in folds:
        scales = []
        invalid = []
        for i, pair in enumerate(pairs):
            scale = float(
                np.sqrt(
                    sum(
                        np.sum(X_list[j][:, i * k : (i + 1) * k] ** 2)
                        for j in fold["train"]
                    )
                )
            )
            scales.append(scale)
            if not np.isfinite(scale) or scale <= 0:
                invalid.append(pair)
        fold["training_scales"] = dict(zip(pairs, scales))
        fold["invalid_training_scale_pairs"] = invalid

    results = []
    for n_predictor_components, n_response_components in product(
        predictor_component_grid, response_component_grid
    ):
        overall_ssr = np.zeros(Y_runs[0].shape[1])
        overall_sst = np.zeros(Y_runs[0].shape[1])
        overall_energy = np.zeros(Y_runs[0].shape[1])
        overall_frames = 0
        fold_results = []
        for split, fold in enumerate(folds, start=1):
            status = (
                "missing_training_coverage"
                if not fold["valid"]
                else (
                    "invalid_training_scale"
                    if fold["invalid_training_scale_pairs"]
                    else "scored"
                )
            )
            if status != "scored":
                fold_results.append({**fold, "status": status, "split": split})
                continue

            divisors = np.repeat(
                np.asarray([fold["training_scales"][pair] for pair in pairs]), k
            )
            X_train = np.vstack([X_list[j] / divisors for j in fold["train"]])
            Y_train = np.vstack([Y_runs[j] for j in fold["train"]])
            try:
                model = XYPLSRegressor(
                    n_predictor_components=n_predictor_components,
                    n_response_components=n_response_components,
                ).fit(X_train, Y_train)
            except ValueError as exc:
                fold_results.append(
                    {**fold, "status": "fit_error", "message": str(exc), "split": split}
                )
                continue

            ssr = np.zeros(Y_runs[0].shape[1])
            sst = np.zeros(Y_runs[0].shape[1])
            energy = np.zeros(Y_runs[0].shape[1])
            frames = 0
            for j in fold["validation"]:
                X_val = X_list[j] / divisors
                Y_val = Y_runs[j]
                pred = model.predict(X_val)
                ssr += np.sum((Y_val - pred) ** 2, axis=0)
                centered = Y_val - Y_val.mean(axis=0)
                sst += np.sum(centered**2, axis=0)
                energy += np.sum(Y_val**2, axis=0)
                overall_ssr += np.sum((Y_val - pred) ** 2, axis=0)
                overall_sst += np.sum(centered**2, axis=0)
                overall_energy += np.sum(Y_val**2, axis=0)
                frames += Y_val.shape[0]
                overall_frames += Y_val.shape[0]

            threshold = np.finfo(float).eps * frames * energy
            valid = sst > threshold
            r2 = np.full(Y_runs[0].shape[1], np.nan)
            r2[valid] = 1.0 - ssr[valid] / sst[valid]
            fold_results.append(
                {
                    **fold,
                    "status": "scored",
                    "r2": r2,
                    "valid_voxels": int(valid.sum()),
                    "split": split,
                    "reduced_rank": model.reduced_rank_,
                }
            )

        threshold = np.finfo(float).eps * overall_frames * overall_energy
        valid = overall_sst > threshold
        overall_r2 = np.full(Y_runs[0].shape[1], np.nan)
        overall_r2[valid] = 1.0 - overall_ssr[valid] / overall_sst[valid]
        results.append(
            {
                "n_predictor_components": n_predictor_components,
                "n_response_components": n_response_components,
                "overall_r2": overall_r2,
                "folds": fold_results,
                "scored_folds": sum(f["status"] == "scored" for f in fold_results),
            }
        )

    eligible = [r for r in results if r["scored_folds"] > 0]
    ranked = sorted(
        eligible,
        key=lambda r: (
            -mean_finite(r["overall_r2"]),
            r["n_predictor_components"],
            r["n_response_components"],
        ),
    )
    report = {
        "provenance": {
            "subject": args.subject,
            "dataset": args.dataset,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "n_splits": args.n_splits,
            "seed": args.seed,
            "n_predictor_component_grid": predictor_component_grid,
            "n_response_component_grid": response_component_grid,
            "voxel_selection": "all" if args.max_voxels is None else "first_n",
            "max_voxels": args.max_voxels,
        },
        "basis": basis.basis,
        "basis_times": basis.times,
        "feature_labels": feature_labels,
        "folds": folds,
        "results": results,
        "ranked": ranked,
        "best": ranked[0] if ranked else None,
        "scoring": "pooled held-out residuals and within-run centered SST",
    }

    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        pickle.dump(report, stream, protocol=pickle.HIGHEST_PROTOCOL)

    if ranked:
        print("XY-PLS CV candidates ranked by pooled finite held-out R²:")
        for index, row in enumerate(ranked, start=1):
            print(
                f"  {index}. predictor_components="
                f"{row['n_predictor_components']} "
                f"response_components={row['n_response_components']} "
                f"mean_r2={mean_finite(row['overall_r2']):.6f} "
                f"folds={row['scored_folds']}"
            )
    else:
        print("No candidate had a scored fold")
    print(f"Saved tuning report to {args.out}")


if __name__ == "__main__":
    main()
