"""Compare saved regression and rest PCA subspaces across graph weights.

Only load trusted model pickles: unpickling arbitrary files can execute code.
"""

import argparse
import csv
import json
import pickle
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
from nilearn.masking import unmask

from task_latent.constants import MASKS
from task_latent.io.spatial import mask_geometry
from task_latent.model.subspace import compare_subspaces


def _weights(args):
    if args.weight_range is not None:
        start, stop, count_value = args.weight_range
        if (
            not np.isfinite(count_value)
            or count_value < 1
            or not count_value.is_integer()
        ):
            raise ValueError("weight range count must be a positive integer")
        count = int(count_value)
        if not np.isfinite(start) or not np.isfinite(stop) or start < 0 or stop < start:
            raise ValueError("weight range must have finite 0 <= start <= stop")
        if args.spacing == "log":
            if start <= 0:
                raise ValueError("log-spaced weight range requires positive endpoints")
            values = np.geomspace(start, stop, count)
        else:
            values = np.linspace(start, stop, count)
    else:
        values = np.asarray(
            args.weights if args.weights is not None else [0, 1, 10, 100],
            dtype=float,
        )
    if len(values) == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("weights must be finite and nonnegative")
    return values


def _components(model, name, count):
    if name == "task":
        if not hasattr(model, "Vt_") or not hasattr(model, "s_"):
            raise ValueError("task model must be fitted and contain Vt_ and s_")
        vt = np.asarray(model.Vt_)
        singular = np.asarray(model.s_)
        if vt.ndim != 2 or singular.ndim != 1 or len(singular) != vt.shape[0]:
            raise ValueError("task model has inconsistent coefficient SVD shapes")
        if not np.isfinite(singular).all() or np.any(singular < 0):
            raise ValueError("task singular values must be finite and nonnegative")
        if len(singular) > 1 and np.any(singular[:-1] < singular[1:]):
            raise ValueError(
                "task singular values must be ordered from largest to smallest"
            )
        # Exclude null or numerically unsupported coefficient modes, not the
        # prediction-space singular vectors of the regression estimator.
        eps = np.finfo(
            singular.dtype if np.issubdtype(singular.dtype, np.floating) else float
        ).eps
        tol = eps * max(vt.shape) * singular[0] if singular.size else 0
        available = int(np.sum(singular > tol))
        basis = vt[:available].T
    else:
        if not hasattr(model, "basis_"):
            raise ValueError("PCA model must be fitted and contain basis_")
        basis = np.asarray(model.basis_)
        if basis.ndim != 2:
            raise ValueError("PCA basis must be a two-dimensional array")
        available = basis.shape[1]
    if available == 0:
        raise ValueError(f"{name} model has no supported components")
    if count is not None and not 1 <= count <= available:
        raise ValueError(f"{name} component count must be between 1 and {available}")
    return basis[:, :count] if count is not None else basis


def main(args: argparse.Namespace) -> None:
    weights = _weights(args)
    with args.task_model.open("rb") as f:
        task_model = pickle.load(f)
    with args.pca_model.open("rb") as f:
        pca_model = pickle.load(f)
    a = _components(task_model, "task", args.task_components)
    b = _components(pca_model, "pca", args.pca_components)

    for field in ("subject_", "dataset_", "mask_fingerprint_", "normalize_"):
        task_value = getattr(task_model, field, None)
        pca_value = getattr(pca_model, field, None)
        if task_value is not None and pca_value is not None and task_value != pca_value:
            raise ValueError(
                f"model provenance mismatch for {field}: {task_value!r} != {pca_value!r}"
            )
        if task_value is None or pca_value is None:
            warnings.warn(
                f"Cannot verify {field} for both models; ensure their subject and spatial alignment match",
                RuntimeWarning,
            )

    dataset = getattr(pca_model, "dataset_", None) or getattr(
        task_model, "dataset_", None
    )
    if args.mask is None and dataset not in MASKS:
        raise ValueError("cannot determine mask from model metadata; provide --mask")
    mask_path = args.mask if args.mask is not None else Path(MASKS[dataset])  # type: ignore[index]
    mask_img = nib.load(mask_path)
    if not isinstance(mask_img, nib.Nifti1Image):
        raise TypeError("mask must be a NIfTI-1 image")
    fingerprint, coordinates = mask_geometry(mask_img)
    for name, model in (("task", task_model), ("PCA", pca_model)):
        expected = getattr(model, "mask_fingerprint_", None)
        if expected is not None and expected != fingerprint:
            raise ValueError(f"{name} model mask does not match the selected mask")
    if a.shape[0] != len(coordinates) or b.shape[0] != len(coordinates):
        raise ValueError("model voxel counts do not match the selected mask")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    files = []
    for index, weight in enumerate(weights):
        result = compare_subspaces(
            a,
            b,
            coordinates,
            n_neighbors=args.n_neighbors,
            laplacian_weight=float(weight),
            remove_constant=not args.keep_constant,
            rtol=args.rtol,
            maxiter=args.maxiter,
            singular_value_threshold=args.singular_value_threshold,
            verbose=args.verbose,
            varimax=args.varimax,
        )
        stem = f"weight_{index:03d}"
        filename = f"{stem}.npz"
        np.savez_compressed(
            args.out_dir / filename,
            weight=weight,
            angles=result.angles,
            cosines=result.cosines,
            dimension_cosines=result.dimension_cosines,
            task_residual_basis=result.task_residual_basis,
            task_residual_singular_values=result.task_residual_singular_values,
            task_residual_rank=result.task_residual_rank,
            vectors_task=result.vectors_a,
            vectors_pca=result.vectors_b,
            rank_task=result.rank_a,
            rank_pca=result.rank_b,
            n_graph_components=result.n_graph_components,
        )
        if args.save_maps:
            for label, vectors in (
                ("task", result.vectors_a),
                ("pca", result.vectors_b),
                ("task_residual", result.task_residual_basis),
            ):
                image = unmask(vectors.T.astype(np.float32), mask_img)
                image.to_filename(args.out_dir / f"{stem}_{label}_vectors.nii.gz")
        for pair, (angle, cosine) in enumerate(
            zip(result.angles, result.cosines), start=1
        ):
            rows.append(
                (
                    index,
                    float(weight),
                    pair,
                    float(angle),
                    float(np.degrees(angle)),
                    float(cosine),
                )
            )
        files.append(filename)
        print(
            f"weight={weight:g}: {len(result.angles)} pairs, mean cos²={np.mean(result.cosines**2):.4g}"
        )

    with (args.out_dir / "angles.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "weight_index",
                "laplacian_weight",
                "pair",
                "angle_radians",
                "angle_degrees",
                "cosine",
            )
        )
        writer.writerows(rows)
    metadata = {
        "task_model": str(args.task_model.resolve()),
        "pca_model": str(args.pca_model.resolve()),
        "subject": getattr(pca_model, "subject_", None),
        "dataset": dataset,
        "mask": str(mask_path.resolve()),
        "mask_fingerprint": fingerprint,
        "task_components": a.shape[1],
        "pca_components": b.shape[1],
        "n_neighbors": args.n_neighbors,
        "keep_constant": args.keep_constant,
        "rtol": args.rtol,
        "maxiter": args.maxiter,
        "singular_value_threshold": args.singular_value_threshold,
        "varimax": args.varimax,
        "weights": weights.tolist(),
        "result_files": files,
        "metric": "(I + laplacian_weight * L)^-1",
    }
    with (args.out_dir / "comparison.json").open("w") as f:
        json.dump(metadata, f, indent=2, allow_nan=False)
    print(f"Saved comparison to {args.out_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-model", "--task_model", type=Path, required=True)
    p.add_argument("--pca-model", "--pca_model", type=Path, required=True)
    p.add_argument(
        "-o", "--out-dir", "--out_dir", type=Path, default=Path("outputs/subspace")
    )
    p.add_argument(
        "--mask",
        type=Path,
        help="mask NIfTI; defaults to the PCA dataset's standard mask",
    )
    p.add_argument("--task-components", "--task_components", type=int, default=None)
    p.add_argument("--pca-components", "--pca_components", type=int, default=None)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--weights", type=float, nargs="+", default=None)
    group.add_argument(
        "--weight-range",
        "--weight_range",
        type=float,
        nargs=3,
        metavar=("START", "STOP", "COUNT"),
    )
    p.add_argument(
        "--spacing",
        choices=("linear", "log"),
        default="linear",
        help="spacing for --weight-range",
    )
    p.add_argument("--n-neighbors", "--n_neighbors", type=int, default=6)
    p.add_argument("--keep-constant", "--keep_constant", action="store_true")
    p.add_argument("--rtol", type=float, default=1e-10)
    p.add_argument("--maxiter", type=int, default=None)
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="print additional subspace comparison diagnostics",
    )
    p.add_argument(
        "--singular-value-threshold",
        "--singular_value_threshold",
        type=float,
        default=None,
        help="absolute cutoff for task-residual singular values; defaults to a numerical rank tolerance",
    )
    p.add_argument(
        "--varimax",
        action="store_true",
        help="apply varimax rotation to the task-residual basis",
    )
    p.add_argument(
        "--save-maps",
        "--save_maps",
        action="store_true",
        help="also save paired vectors as 4D NIfTI images",
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
