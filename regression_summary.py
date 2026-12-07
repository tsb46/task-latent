"""Summarize rank, spectrum, and fit quality of a saved nuclear-norm model."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
from pathlib import Path
from typing import Any

import numpy as np

from main import build_run_designs
from task_latent.dataset.loader import DataLoader
from task_latent.model.regression_diagnostics import (
    build_scoring_masks,
    coefficient_spectrum,
    component_hemodynamic_responses,
    score_scoring_masks,
)


def positive_int(value: str) -> int:
    """Parse a positive integer command-line value."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Build the nuclear-model summary parser."""
    parser = argparse.ArgumentParser(
        description="Summarize the spectrum and in-sample fit of a saved nuclear-norm model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", required=True, type=Path, help="Saved fitted model pickle"
    )
    parser.add_argument("--dataset", required=True, choices=("multitask", "language"))
    parser.add_argument(
        "--subject", required=True, help="Subject used to reload responses"
    )
    parser.add_argument("--voxel-batch-size", type=positive_int, default=2048)
    parser.add_argument(
        "--out", type=Path, required=True, help="New pickle report path"
    )
    parser.add_argument("--csv", type=Path, help="Optional singular-spectrum CSV path")
    parser.add_argument("--json", type=Path, help="Optional JSON report path")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def serialize_report(report: Any) -> Any:
    """Convert NumPy values and non-finite floats to JSON-compatible values."""
    if isinstance(report, dict):
        return {str(key): serialize_report(value) for key, value in report.items()}
    if isinstance(report, (list, tuple)):
        return [serialize_report(value) for value in report]
    if isinstance(report, np.ndarray):
        return serialize_report(report.tolist())
    if isinstance(report, (np.bool_, np.integer)):
        return report.item()
    if isinstance(report, (np.floating, float)):
        number = float(report)
        return number if np.isfinite(number) else None
    return report


def _check_output(path: Path, label: str) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{label} already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError(f"{label} parent directory does not exist")


def _score_model(
    model: Any, X: np.ndarray, Y: np.ndarray, batch_size: int
) -> dict[str, Any]:
    """Return compact in-sample voxel R² summaries using the fitted coefficients."""
    n_voxels = Y.shape[1]
    scores = np.empty(n_voxels)
    for start in range(0, n_voxels, batch_size):
        sl = slice(start, min(n_voxels, start + batch_size))
        y = Y[:, sl]
        prediction = X @ np.asarray(model.coef_)[:, sl]
        scores[sl] = model._r2_raw(y, prediction)
    finite = scores[np.isfinite(scores)]
    return {
        "r2_mean": float(finite.mean()) if finite.size else float("nan"),
        "r2_valid_voxels": int(finite.size),
        "r2_voxel_percentiles": {
            str(percentile): float(value)
            for percentile, value in zip(
                (5, 25, 50, 75, 90, 95, 99),
                np.percentile(finite, (5, 25, 50, 75, 90, 95, 99))
                if finite.size
                else [np.nan] * 7,
            )
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Reload the fitted subject data and save nuclear-norm diagnostics."""
    output_paths = [
        path for path in (args.out, args.csv, args.json) if path is not None
    ]
    if len({path.resolve() for path in output_paths}) != len(output_paths):
        raise ValueError("Report output paths must be distinct")
    _check_output(args.out, "Output")
    for optional in (args.csv, args.json):
        if optional is not None:
            _check_output(optional, "Optional output")
    if args.model.resolve() in {
        args.out.resolve(),
        *(path.resolve() for path in (args.csv, args.json) if path is not None),
    }:
        raise ValueError("An output path cannot replace the saved model")

    with args.model.open("rb") as stream:
        model = pickle.load(stream)
    if not hasattr(model, "coef_") or not hasattr(model, "s_"):
        raise ValueError("Saved object is not a fitted nuclear-norm model")
    coef = np.asarray(model.coef_)
    if coef.ndim != 2 or coef.shape[0] == 0 or coef.shape[1] == 0:
        raise ValueError("Saved model coef_ must be a nonempty 2D array")
    feature_labels = getattr(model, "feature_labels_", None)
    hrf_basis = getattr(model, "hrf_basis_", None)
    if feature_labels is None or hrf_basis is None:
        raise ValueError(
            "Saved model must contain feature_labels_ and hrf_basis_ metadata"
        )

    data = DataLoader(args.dataset, args.subject).load(normalize=True)
    if not data.fmri:
        raise ValueError("No fMRI runs were found")
    X_by_run, reloaded_labels, _ = build_run_designs(
        data, hrf_basis, normalize_condition_groups=False,
        regressor_type=getattr(model, "regressor_type_", "duration"),
    )
    if list(feature_labels) != reloaded_labels:
        raise ValueError("Reloaded design feature labels do not match the saved model")
    saved_scales = getattr(model, "condition_scales_", None)
    if saved_scales is None:
        # Older models used pooled design normalization without storing scales.
        saved_scales = {}
        for task, condition, _ in feature_labels:
            pair = (task, condition)
            if pair not in saved_scales:
                columns = [
                    i for i, label in enumerate(feature_labels) if label[:2] == pair
                ]
                saved_scales[pair] = np.sqrt(
                    sum(np.sum(design[:, columns] ** 2) for design in X_by_run.values())
                )
    expected_pairs = {(task, condition) for task, condition, _ in feature_labels}
    if set(saved_scales) != expected_pairs:
        raise ValueError("Saved condition scales do not match the model feature labels")
    for pair, scale in saved_scales.items():
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                f"Saved condition scale for {pair} must be finite and positive"
            )
        columns = [
            index
            for index, (task, condition, _) in enumerate(feature_labels)
            if (task, condition) == pair
        ]
        for design in X_by_run.values():
            design[:, columns] /= scale
    X = np.vstack([X_by_run[index] for index in sorted(X_by_run)])
    if X.shape[1] != coef.shape[0]:
        raise ValueError(
            "Reloaded design feature count does not match model coefficients"
        )
    if any(run.shape[1] != coef.shape[1] for run in data.fmri):
        raise ValueError("Reloaded voxel count does not match the saved model")
    Y = np.vstack(data.fmri)

    spectrum = coefficient_spectrum(model)
    component_responses = component_hemodynamic_responses(
        model,
        feature_labels=feature_labels,
        basis=hrf_basis.basis,
        times=hrf_basis.times,
    )
    fit = _score_model(model, X, Y, args.voxel_batch_size)
    scoring_masks = build_scoring_masks(data)
    r2_by_window, r2_voxel_by_window = score_scoring_masks(
        model, X, Y, scoring_masks, args.voxel_batch_size
    )
    frames_by_window = {
        label: int(np.count_nonzero(mask)) for label, mask in scoring_masks.items()
    }
    report = {
        "model": str(args.model),
        "dataset": args.dataset,
        "subject": args.subject,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "n_frames": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_voxels": int(Y.shape[1]),
        "parameters": {
            name: getattr(model, name, None)
            for name in ("lambda_nuclear", "lambda_l2", "rank_k", "max_iter", "tol")
        },
        "spectrum": spectrum,
        "component_hemodynamic_responses": component_responses,
        "fit": {
            **fit,
            "r2_by_task_condition": r2_by_window,
            "r2_voxel_by_task_condition": r2_voxel_by_window,
            "n_frames_by_task_condition": frames_by_window,
            "task_condition_scoring_note": (
                "Metadata-window scores are computed independently. Windows can "
                "overlap; they are first-to-last-event approximations and do not "
                "isolate HRF-lagged task contributions. Loader labels represent "
                "task windows for multitask data and trial-type windows for language data."
            ),
        },
        "fit_scope": "in-sample; model refit diagnostics are not held-out estimates",
    }

    print(
        f"Nuclear-norm model: rank={spectrum['rank']} "
        f"effective_rank={spectrum['effective_rank']:.3f} "
        f"iterations={spectrum['n_iter']}"
    )
    print(f"In-sample mean voxel R²: {fit['r2_mean']:.6f}")
    if args.verbose:
        print(
            f"Singular values: {np.array2string(spectrum['singular_values'], precision=5)}"
        )
        history = np.asarray(spectrum["loss_history"], dtype=float)
        finite_history = history[np.isfinite(history)]
        print(
            "Objective history: "
            + (
                f"{len(finite_history)} finite values; final={finite_history[-1]:.6g}"
                if finite_history.size
                else "not recorded (fit with verbose > 1 to record)"
            )
        )

    with args.out.open("xb") as stream:
        pickle.dump(report, stream, protocol=pickle.HIGHEST_PROTOCOL)
    if args.csv is not None:
        singular_values = np.asarray(spectrum["singular_values"], dtype=float)
        energy = np.asarray(spectrum["spectral_energy_fraction"], dtype=float)
        with args.csv.open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("component", "singular_value", "spectral_energy_fraction"),
            )
            writer.writeheader()
            for index, value in enumerate(singular_values):
                writer.writerow(
                    {
                        "component": index + 1,
                        "singular_value": value,
                        "spectral_energy_fraction": energy[index],
                    }
                )
    if args.json is not None:
        with args.json.open("x") as stream:
            json.dump(serialize_report(report), stream, indent=2, allow_nan=False)
    print(f"Saved nuclear-model summary to {args.out}")
    return report


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run model summarization."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
