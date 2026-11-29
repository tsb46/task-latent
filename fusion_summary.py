"""Summarize voxelwise fusion in a saved graph-fused response model."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from task_latent.dataset.loader import DataLoader
from task_latent.model.fused_diagnostics import fusion_summary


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


def build_parser() -> argparse.ArgumentParser:
    """Build the fusion-summary command-line parser."""
    parser = argparse.ArgumentParser(
        description="Summarize curve fusion in a saved fused-lasso model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", required=True, type=Path, help="Saved fitted model pickle"
    )
    parser.add_argument(
        "--dataset",
        choices=("multitask", "language"),
        help="Dataset used to reload informative responses",
    )
    parser.add_argument(
        "--subject", help="Subject used to reload informative responses"
    )
    parser.add_argument(
        "--informative-mask",
        type=Path,
        help="Boolean .npy or .npz mask; NPZ must contain 'mask'",
    )
    parser.add_argument(
        "--voxel-indices", type=Path, help="Unique integer ROI indices stored as .npy"
    )
    parser.add_argument(
        "--fusion-tolerance",
        type=nonnegative_float,
        default=1e-4,
        help="Integrated curve-distance threshold",
    )
    parser.add_argument("--voxel-batch-size", type=positive_int, default=516)
    parser.add_argument(
        "--out", type=Path, required=True, help="New pickle report path"
    )
    parser.add_argument("--csv", type=Path, help="Optional new edge-summary CSV path")
    parser.add_argument("--json", type=Path, help="Optional new JSON report path")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def extract_pairs(model: Any) -> list[tuple[str, str]]:
    """Recover the condition-major pair order from saved model metadata."""
    labels = getattr(model, "feature_labels_", None)
    if labels is not None:
        pairs: list[tuple[str, str]] = []
        for label in labels:
            if not isinstance(label, (tuple, list)) or len(label) < 2:
                raise ValueError(
                    "feature_labels_ entries must contain (task, condition)"
                )
            pair = (str(label[0]), str(label[1]))
            if pair not in pairs:
                pairs.append(pair)
        if pairs:
            return pairs

    if hasattr(model, "condition_labels"):
        pairs = [tuple(pair) for pair in model.condition_labels]
        if pairs and all(
            len(pair) == 2 and isinstance(pair[0], str) and isinstance(pair[1], str)
            for pair in pairs
        ):
            return pairs

    raise ValueError("Saved model has no recoverable condition pair metadata")


def extract_basis(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Recover basis samples and physical times from the saved model."""
    hrf_basis = getattr(model, "hrf_basis_", None)
    if hrf_basis is not None:
        basis = np.asarray(hrf_basis.basis, dtype=float)
        times = np.asarray(hrf_basis.times, dtype=float)
        if basis.ndim == 2 and times.ndim == 1:
            return basis, times

    basis = getattr(model, "basis", None)
    times = getattr(model, "times", None)
    if basis is not None and times is not None:
        return np.asarray(basis, dtype=float), np.asarray(times, dtype=float)

    raise ValueError("Saved model contains no recoverable basis and times")


def load_mask_file(path: Path, n_voxels: int) -> np.ndarray:
    """Load a finite Boolean informative mask of one fitted voxel dimension."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "mask" not in archive:
                raise ValueError("NPZ informative mask must contain a 'mask' array")
            raw = archive["mask"]
    else:
        raw = np.load(path, allow_pickle=False)

    mask = np.asarray(raw)
    if mask.shape != (n_voxels,) or mask.dtype != np.bool_:
        raise ValueError(f"Informative mask must be Boolean with shape ({n_voxels},)")
    return mask


def load_voxel_indices(path: Path, n_voxels: int) -> np.ndarray:
    """Load and validate unique integer ROI voxel indices."""
    indices = np.asarray(np.load(path, allow_pickle=False))
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or len(np.unique(indices)) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= n_voxels)
    ):
        raise ValueError("Voxel indices must be unique valid integer indices")
    return indices


def informative_mask_from_data(
    dataset: str,
    subject: str,
    n_voxels: int,
    batch_size: int,
) -> np.ndarray:
    """Reload runs and construct the loader-aligned informative voxel mask."""
    dataset_literal = cast(Literal["multitask", "language"], dataset)
    data = DataLoader(dataset_literal, subject).load(normalize=True)
    if not data.fmri:
        raise ValueError("No fMRI runs were found")

    centered_energy = np.zeros(n_voxels)
    raw_energy = np.zeros(n_voxels)
    n_frames = 0

    for run_index, run in enumerate(data.fmri):
        if run.ndim != 2:
            raise ValueError(f"Reloaded fMRI run {run_index} must be 2D")
        if run.shape[1] < n_voxels:
            raise ValueError("Reloaded fMRI has fewer voxels than the saved model")

        y = run[:, :n_voxels]
        n_frames += y.shape[0]
        for start in range(0, n_voxels, batch_size):
            sl = slice(start, min(n_voxels, start + batch_size))
            centered = y[:, sl] - y[:, sl].mean(axis=0)
            centered_energy[sl] += np.sum(centered**2, axis=0)
            raw_energy[sl] += np.sum(y[:, sl] ** 2, axis=0)

    threshold = float(np.finfo(float).eps * n_frames) * raw_energy
    return centered_energy > threshold


def serialize_report(report: dict[str, Any]) -> dict[str, Any]:
    """Convert NumPy values in an exported JSON-compatible report."""

    def convert(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.bool_, np.integer)):
            return value.item()
        if isinstance(value, (np.floating, float)):
            return float(value)
        return value

    return convert(report)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load a fitted model, calculate fusion summary, and save reports."""
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Output already exists: {args.out}")
    if not args.out.parent.is_dir():
        raise ValueError("Output parent directory does not exist")
    if (args.dataset is None) != (args.subject is None):
        raise ValueError("--subject and --dataset must be supplied together")
    if args.model.resolve() == args.out.resolve():
        raise ValueError("Output path cannot replace the saved model")

    for optional in (args.csv, args.json):
        if optional is not None:
            if optional.exists() or optional.is_symlink():
                raise FileExistsError(f"Output already exists: {optional}")
            if not optional.parent.is_dir():
                raise ValueError("Optional output parent directory does not exist")

    with args.model.open("rb") as stream:
        model = pickle.load(stream)

    if not hasattr(model, "coef_"):
        raise ValueError("Saved object has no fitted coef_")

    coef = np.asarray(model.coef_)
    if coef.ndim != 2 or coef.shape[1] == 0:
        raise ValueError("Saved model coef_ must be 2D with at least one voxel")

    n_voxels = coef.shape[1]
    pairs = extract_pairs(model)
    basis, times = extract_basis(model)

    if args.informative_mask is not None:
        informative = load_mask_file(args.informative_mask, n_voxels)
    elif args.dataset is not None:
        informative = informative_mask_from_data(
            args.dataset,
            args.subject,
            n_voxels,
            args.voxel_batch_size,
        )
    else:
        informative = np.ones(n_voxels, dtype=bool)
        if args.verbose:
            print(
                "Warning: no response runs or informative mask supplied; "
                "all voxels are included as informative"
            )

    voxel_indices = None
    if args.voxel_indices is not None:
        voxel_indices = load_voxel_indices(args.voxel_indices, n_voxels)

    summary = fusion_summary(
        model=model,
        pairs=pairs,
        basis=basis,
        times=times,
        informative_mask=informative,
        fusion_tolerance=args.fusion_tolerance,
        voxel_batch_size=args.voxel_batch_size,
        voxel_indices=voxel_indices,
    )

    report = {
        "model": str(args.model),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "fusion_tolerance": args.fusion_tolerance,
        "n_voxels": n_voxels,
        "pairs": pairs,
        "informative_voxel_count": int(informative.sum()),
        "voxel_indices": voxel_indices.tolist() if voxel_indices is not None else None,
        "summary": summary,
    }

    print(
        f"Fusion summary: {summary['informative_converged_voxels']} "
        "informative, converged voxels"
    )
    print(f"Tolerance: {summary['tolerance']:g}")
    for edge in summary["edges"]:
        print(
            f"  {edge['pair_i']} -- {edge['pair_j']}: "
            f"fused={edge['fused_fraction']:.3f} "
            f"mean_distance={edge['mean_distance']:.6g}"
        )

    with args.out.open("xb") as stream:
        pickle.dump(report, stream, protocol=pickle.HIGHEST_PROTOCOL)

    if args.csv is not None:
        with args.csv.open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "pair_i",
                    "pair_j",
                    "n_voxels",
                    "fused_count",
                    "fused_fraction",
                    "mean_distance",
                ],
            )
            writer.writeheader()
            for edge in summary["edges"]:
                writer.writerow(serialize_report(edge))

    if args.json is not None:
        with args.json.open("x") as stream:
            json.dump(serialize_report(report), stream, indent=2)

    print(f"Saved fusion summary to {args.out}")
    return report


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run fusion-summary reporting."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
