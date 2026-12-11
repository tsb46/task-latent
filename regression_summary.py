"""Summarize a saved independent-subspace model without refitting it."""

from __future__ import annotations

import argparse
import json
import pickle
import platform
from pathlib import Path
from typing import Any

import numpy as np

# Large voxel maps and loadings belong in the pickle, not expanded JSON.
JSON_MAX_ARRAY_ELEMENTS = 4096


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize coefficient diagnostics from a saved subspace model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Saved fitted model pickle"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New pickle report path"
    )
    parser.add_argument("--json", type=Path, help="Optional compact JSON report path")
    parser.add_argument(
        "--dataset",
        choices=("multitask", "language"),
        help="Check or supply missing model dataset metadata",
    )
    parser.add_argument(
        "--subject", help="Check or supply missing model subject metadata"
    )
    return parser


def serialize_report(value: Any) -> Any:
    """Produce strict JSON, replacing large arrays/sequences with descriptors.

    The pickle remains the authoritative source for omitted maps and loadings.
    """
    if isinstance(value, np.ndarray):
        if value.size > JSON_MAX_ARRAY_ELEMENTS:
            return {
                "omitted": True,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "reason": "large array; see pickle report",
            }
        return serialize_report(value.tolist())
    if isinstance(value, np.generic):
        return serialize_report(value.item())
    if isinstance(value, dict):
        return {str(key): serialize_report(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > JSON_MAX_ARRAY_ELEMENTS:
            return {
                "omitted": True,
                "length": len(value),
                "reason": "large sequence; see pickle report",
            }
        return [serialize_report(item) for item in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def _check_output(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError(f"Output parent directory does not exist: {path.parent}")


def _metadata(model: Any, name: str, supplied: str | None) -> Any:
    saved = getattr(model, name + "_", None)
    if saved is not None and supplied is not None and str(saved) != supplied:
        raise ValueError(f"{name} does not match the saved model metadata")
    return saved if saved is not None else supplied


def _print_diagnostics(values: dict[str, Any], prefix: str = "") -> None:
    """Print scalar metrics and small vectors without dumping voxel maps."""
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            _print_diagnostics(value, name)
        elif isinstance(value, np.ndarray):
            if value.ndim <= 1 and value.size <= 20:
                print(f"  {name}: {np.array2string(value, precision=5)}")
            else:
                print(f"  {name}: array shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, (list, tuple)):
            if len(value) <= 20 and all(np.isscalar(item) for item in value):
                print(f"  {name}: {value}")
            else:
                print(f"  {name}: sequence length={len(value)}")
        else:
            print(f"  {name}: {value}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load a fitted model and save its collaborator-provided diagnostics."""
    paths = [path for path in (args.out, args.json) if path is not None]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Report output paths must be distinct")
    if args.model.resolve() in {path.resolve() for path in paths}:
        raise ValueError("An output path cannot replace the saved model")
    for path in paths:
        _check_output(path)

    # Unpickling requires the exact model class and its module to be installed.
    with args.model.open("rb") as stream:
        model = pickle.load(stream)
    if not hasattr(model, "coef_") or model.coef_ is None:
        raise ValueError("Saved object has no fitted coef_")
    coef = np.asarray(model.coef_)
    if coef.ndim != 2 or not all(coef.shape):
        raise ValueError("Saved model coef_ must be a nonempty 2D array")
    labels = getattr(model, "feature_labels_", None)
    if labels is not None and len(labels) != coef.shape[0]:
        raise ValueError("Saved feature_labels_ do not match coef_ rows")

    try:
        from task_latent.model.regression_diagnostics import coefficient_diagnostics
    except ImportError as exc:
        raise ImportError(
            "The independent-subspace coefficient_diagnostics implementation is "
            "not available; install the collaborator's updated model and diagnostics modules."
        ) from exc
    diagnostics = coefficient_diagnostics(model)
    if not isinstance(diagnostics, dict):
        raise TypeError("coefficient_diagnostics(model) must return a dictionary")

    q = getattr(model, "Q", None)
    report = {
        "model_path": str(args.model),
        "dataset": _metadata(model, "dataset", args.dataset),
        "subject": _metadata(model, "subject", args.subject),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "n_features": coef.shape[0],
        "n_voxels": coef.shape[1],
        "parameters": {
            "model": getattr(model, "model", None),
            "alpha": getattr(model, "alpha", None),
            "Q_shape": None if q is None else np.shape(q),
        },
        "feature_labels": labels,
        "scales": getattr(model, "scales_", None),
        "diagnostics": diagnostics,
        "diagnostics_scope": (
            "Coefficient diagnostics only; not a held-out or in-sample fit score. "
            "Coefficient energies describe raw coefficients, not explained variance."
        ),
        "json_note": "Large arrays and sequences are omitted from JSON; see the pickle report.",
    }
    # Validate JSON before writing either output, so unsupported values do not
    # leave behind a successful-looking pickle with a missing JSON companion.
    json_report = serialize_report(report) if args.json is not None else None
    print(
        f"Subspace model: {report['parameters']['model']} | "
        f"features={coef.shape[0]} | voxels={coef.shape[1]}"
    )
    print("Coefficient diagnostics:")
    _print_diagnostics(diagnostics)
    print(report["diagnostics_scope"])
    with args.out.open("xb") as stream:
        pickle.dump(report, stream, protocol=pickle.HIGHEST_PROTOCOL)
    if args.json is not None:
        with args.json.open("x", encoding="utf-8") as stream:
            json.dump(json_report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Saved summary to {args.out}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, FileExistsError, ImportError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
