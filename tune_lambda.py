"""Tune rest-subspace regressions using flat whole-task-run CV.

The report contains provenance, rest_pca and cv. Reuse the exact
rest_pca['basis'] (voxels by components) for subsequent fits. Load only
trusted pickle reports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import numbers
import pickle
import platform
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from main import build_run_designs
from task_latent.constants import MASK, SLICE_TIMING_REF
from task_latent.dataset.loader import DataLoader
from task_latent.model.basis import HRFBasis
from task_latent.model.rest_pca import RestPCA
from task_latent.model.subspace_cv import cross_validate


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("-s", "--subject", required=True)
    parser.add_argument(
        "-d", "--dataset", required=True, choices=("multitask", "language")
    )
    parser.add_argument("--k", nargs="+", type=nonnegative_int, default=[5, 10, 20])
    parser.add_argument(
        "--lambdas",
        nargs="+",
        type=nonnegative_float,
        default=[0.0, 0.01, 0.1, 1.0, 10.0, 100.0],
        help="Complement-ridge alpha grid; zero is represented by OLS",
    )
    parser.add_argument("--n-splits", type=positive_int, default=5)
    parser.add_argument("--seed", type=nonnegative_int, default=0)
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print live per-candidate and per-fold fit statistics",
    )
    parser.add_argument("--voxel-batch-size", type=positive_int, default=2048)
    parser.add_argument(
        "--min-response-energy",
        type=nonnegative_float,
        default=0.0,
        help="Absolute integrated response-energy threshold for condition ratios only",
    )
    parser.add_argument(
        "--regressor-type", choices=("duration", "onset"), default="duration"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New pickle report path"
    )
    return parser


def run_id(metadata: Any) -> tuple[str, str, str | None]:
    label, session, run = metadata.label, metadata.session, metadata.run
    if any(not isinstance(x, str) or not x.strip() for x in (label, session)):
        raise ValueError("Run label and session must be nonempty strings")
    if (
        isinstance(run, bool)
        or not isinstance(run, (str, numbers.Integral, type(None)))
        or isinstance(run, str)
        and not run.strip()
    ):
        raise ValueError("Run must be a nonempty string, integer, or None")
    return label, session, None if run is None else str(run)


def _run_records(data: Any, name: str) -> list[tuple[tuple[str, str, str | None], int]]:
    if (
        not data.fmri
        or len(data.fmri) != len(data.events)
        or len(data.fmri) != len(data.scan_metadata)
    ):
        raise ValueError(
            f"{name} runs, events and metadata must be nonempty and aligned"
        )
    records = []
    for index, (meta, y) in enumerate(zip(data.scan_metadata, data.fmri)):
        if meta.scan_index != index:
            raise ValueError(f"{name} metadata scan_index does not match data order")
        if np.asarray(y).ndim != 2 or not all(y.shape) or y.shape[0] != meta.n_frames:
            raise ValueError(
                f"{name} run {index} has invalid dimensions or frame count"
            )
        records.append((run_id(meta), index))
    if len({identity for identity, _ in records}) != len(records):
        raise ValueError(f"{name} run identities must be unique")
    return sorted(
        records,
        key=lambda item: (
            item[0][0],
            item[0][1],
            item[0][2] is not None,
            item[0][2] or "",
        ),
    )


def _mask_info(rest_mask: Any, task_mask: Any) -> dict[str, Any]:
    if (
        len(rest_mask.shape) != 3
        or len(task_mask.shape) != 3
        or rest_mask.shape != task_mask.shape
    ):
        raise ValueError("Rest and task masks must have identical 3D shapes")
    affine = np.asarray(rest_mask.affine, dtype=np.float64)
    other = np.asarray(task_mask.affine, dtype=np.float64)
    if (
        affine.shape != (4, 4)
        or other.shape != (4, 4)
        or not np.isfinite(affine).all()
        or not np.isfinite(other).all()
        or not np.allclose(affine, other, rtol=0, atol=1e-6)
    ):
        raise ValueError("Rest and task mask affines differ or are invalid")
    a, b = np.asarray(rest_mask.dataobj), np.asarray(task_mask.dataobj)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Masks must be finite")
    a, b = a != 0, b != 0
    if not np.array_equal(a, b) or not np.any(a):
        raise ValueError(
            "Rest and task masks must contain the same nonempty voxel support"
        )
    return {
        "path": str(MASK),
        "shape": tuple(rest_mask.shape),
        "affine": affine.copy(),
        "n_voxels": int(a.sum()),
        "support_sha256": hashlib.sha256(
            np.ascontiguousarray(a, dtype=np.uint8).tobytes()
        ).hexdigest(),
        "hash_description": "SHA-256 of C-order uint8 nonzero mask support; shape and affine stored separately",
    }


def _plot_paths(out: Path) -> dict[str, Path]:
    return {
        name: out.with_name(f"{out.stem}_{name}.png")
        for name in ("cv_lambda", "cv_k", "energy_k", "response_energy_k")
    }


def _response_energy_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}_response_energy.csv")


def _write_response_energy_csv(cv: dict[str, Any], stream: Any) -> None:
    """Write every candidate/fold/condition, including invalid ratios."""
    writer = csv.writer(stream)
    writer.writerow(
        [
            "model",
            "k",
            "alpha",
            "fold",
            "task",
            "condition",
            "in_energy",
            "out_energy",
            "total_energy",
            "out_fraction",
            "valid",
        ]
    )
    for result in cv["results"]:
        candidate = result["candidate"]
        for fold_index, fold in enumerate(result["folds"], start=1):
            energy = fold["response_energy"]
            for i, (task, condition) in enumerate(energy["conditions"]):
                writer.writerow(
                    [
                        candidate["model"],
                        candidate["k"],
                        candidate["alpha"],
                        fold_index,
                        task,
                        condition,
                        energy["in_energy"][i],
                        energy["out_energy"][i],
                        energy["total_energy"][i],
                        energy["out_fraction"][i],
                        bool(energy["valid"][i]),
                    ]
                )


def _print_progress(event: dict[str, Any]) -> None:
    """Print live CV preparation, fold statistics, and pooled candidate scores."""
    kind = event["event"]
    if kind == "prepare":
        print(
            f"Preparing {event['folds']} folds for {event['candidates']} candidates...",
            flush=True,
        )
    elif kind == "prepared":
        cache = (
            "cached"
            if event["cached"]
            else "recomputed per fit (cache exceeds 256 MiB)"
        )
        print(f"Fold designs ready; response projections {cache}.", flush=True)
    else:
        candidate = event["candidate"]
        label = (
            f"[{event['candidate_index']}/{event['candidate_count']}] "
            f"model={candidate['model']} K={candidate['k']} alpha={candidate['alpha']:g}"
        )
        if kind == "fit_start":
            print(
                f"{label} fold={event['fold_index']}/{event['fold_count']} starting",
                flush=True,
            )
        elif kind == "fit_end":
            response_summary = ""
            if "response_median_out_fraction" in event:
                response_summary += f" training response median out fraction={event['response_median_out_fraction']:.6g}"
            if "response_valid_conditions" in event:
                response_summary += (
                    f" valid conditions={event['response_valid_conditions']}"
                )
            print(
                f"{label} fold={event['fold_index']}/{event['fold_count']} "
                f"held-out mean R²={event['r2_mean']:.6g} mean MSE={event['mse_mean']:.6g} "
                f"valid voxels={event['r2_valid_voxels']} "
                f"training coefficient energy in={event['in_energy']:.6g} out={event['out_energy']:.6g} "
                f"fit={event['fit_seconds']:.2f}s score={event['score_seconds']:.2f}s"
                f"{response_summary}",
                flush=True,
            )
        elif kind == "candidate_end":
            print(
                f"{label} pooled held-out mean R²={event['r2_mean']:.6g} "
                f"mean MSE={event['mse_mean']:.6g} valid voxels={event['r2_valid_voxels']}",
                flush=True,
            )


def _plot_reports(cv: dict[str, Any], files: dict[str, Any]) -> None:
    """Plot selection CV scores, which are not independent test estimates."""
    results = cv["results"]
    regularized = [r for r in results if r["candidate"]["model"] == "regularized"]
    restricted = sorted(
        (r for r in results if r["candidate"]["model"] == "restricted"),
        key=lambda r: r["candidate"]["k"],
    )
    ols = next(r for r in results if r["candidate"]["model"] == "ols")
    ks = sorted({r["candidate"]["k"] for r in regularized})
    best = [
        max(
            (r for r in regularized if r["candidate"]["k"] == k),
            key=lambda r: (r["metrics"]["r2_mean"], -r["candidate"]["alpha"]),
        )
        for k in ks
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for k in ks:
        rows = sorted(
            (r for r in regularized if r["candidate"]["k"] == k),
            key=lambda r: r["candidate"]["alpha"],
        )
        ax.plot(
            [r["candidate"]["alpha"] for r in rows],
            [r["metrics"]["r2_mean"] for r in rows],
            marker="o",
            label=f"K={k}",
        )
    ax.axhline(
        ols["metrics"]["r2_mean"], color="black", linestyle="--", label="OLS (alpha=0)"
    )
    ax.set_xscale("log")
    ax.set(
        xlabel="Complement ridge alpha",
        ylabel="Pooled held-out mean voxel R²",
        title="Selection CV: alpha",
    )
    ax.legend()
    fig.savefig(files["cv_lambda"], format="png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.plot(
        ks,
        [r["metrics"]["r2_mean"] for r in best],
        marker="o",
        label="Regularized (best alpha per K)",
    )
    ax.plot(
        [r["candidate"]["k"] for r in restricted],
        [r["metrics"]["r2_mean"] for r in restricted],
        marker="o",
        label="Restricted",
    )
    ax.axhline(ols["metrics"]["r2_mean"], color="black", linestyle="--", label="OLS")
    ax.set(
        xlabel="Rest components K",
        ylabel="Pooled held-out mean voxel R²",
        title="Selection CV: K",
    )
    ax.legend()
    fig.savefig(files["cv_k"], format="png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for family, rows in (
        ("Regularized (best alpha per K)", best),
        ("Restricted", restricted),
    ):
        inside = [
            np.mean([np.sum(f["energy"]["in_energy"]) for f in r["folds"]])
            for r in rows
        ]
        outside = [
            np.mean([np.sum(f["energy"]["out_energy"]) for f in r["folds"]])
            for r in rows
        ]
        x = [r["candidate"]["k"] for r in rows]
        ax.plot(x, inside, marker="o", label=f"{family}: in")
        ax.plot(x, outside, marker="x", linestyle="--", label=f"{family}: out")
    ax.set(
        xlabel="Rest components K",
        ylabel="Mean training-fold coefficient energy",
        title="Selection CV: raw-design coefficient energy",
    )
    ax.legend(fontsize="small")
    fig.savefig(files["energy_k"], format="png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for family, rows in (
        ("Regularized (best alpha per K)", best),
        ("Restricted", restricted),
    ):
        means = []
        for result in rows:
            medians = np.asarray(
                [
                    fold["response_energy"]["median_out_fraction"]
                    for fold in result["folds"]
                ],
                dtype=float,
            )
            finite = medians[np.isfinite(medians)]
            means.append(float(np.mean(finite)) if finite.size else float("nan"))
        ax.plot([r["candidate"]["k"] for r in rows], means, marker="o", label=family)
    ax.set(
        xlabel="Rest components K",
        ylabel="Mean across folds of median condition out fraction",
        title="Selection CV: training reconstructed response energy",
    )
    ax.legend(fontsize="small")
    fig.savefig(files["response_energy_k"], format="png", dpi=150)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.out)
    paths = _plot_paths(out)
    response_energy_path = _response_energy_path(out)
    for path in [out, *paths.values(), response_energy_path]:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}")
    if args.n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if args.seed < 0 or args.voxel_batch_size < 1:
        raise ValueError("seed must be nonnegative and voxel batch size positive")
    if (
        isinstance(args.min_response_energy, (bool, np.bool_))
        or not isinstance(args.min_response_energy, numbers.Real)
        or not np.isfinite(float(args.min_response_energy))
        or args.min_response_energy < 0
    ):
        raise ValueError("min_response_energy must be finite and nonnegative")
    ks = sorted(set(args.k))
    lambdas = sorted(set(args.lambdas))
    if not ks or any(
        isinstance(k, bool) or not isinstance(k, numbers.Integral) or k < 0 for k in ks
    ):
        raise ValueError("K values must be nonnegative integers")
    if not lambdas or any(not np.isfinite(a) or a < 0 for a in lambdas):
        raise ValueError("lambdas must be finite and nonnegative")
    alphas = [float(a) for a in lambdas if a > 0]
    if not alphas:
        raise ValueError(
            "At least one positive lambda is required; zero is represented by OLS"
        )

    rest_loader = DataLoader(args.dataset, args.subject, exclude_rest=False)
    rest = rest_loader.load(tasks=["rest"], normalize=True)
    rest_records = _run_records(rest, "Rest")
    if any(identity[0] != "rest" for identity, _ in rest_records):
        raise ValueError("Dedicated rest load returned a non-rest run")
    task_loader = DataLoader(args.dataset, args.subject)
    data = task_loader.load(normalize=True)
    records = _run_records(data, "Task")
    if any(identity[0] == "rest" for identity, _ in records):
        raise ValueError("Task load unexpectedly includes a dedicated rest run")
    if len(records) < args.n_splits:
        raise ValueError("Not enough task runs for the requested splits")
    mask = _mask_info(rest_loader.mask, task_loader.mask)
    rest_runs = [rest.fmri[i] for _, i in rest_records]
    y_runs = [data.fmri[i] for _, i in records]
    if any(y.shape[1] != mask["n_voxels"] for y in rest_runs + y_runs):
        raise ValueError("Rest/task voxel counts do not match the shared mask")

    if args.verbose:
        print(
            f"Fitting rest PCA: {len(rest_runs)} runs, {sum(len(y) for y in rest_runs)} frames, {mask['n_voxels']} voxels, K={max(ks)}...",
            flush=True,
        )
    pca = RestPCA(
        max(ks), block_size=args.voxel_batch_size, random_state=args.seed
    ).fit(rest_runs)
    if args.verbose:
        print(
            f"Rest PCA complete: solver={pca.solver_}, retained variance={pca.explained_variance_ratio_.sum():.6g}.",
            flush=True,
        )
    q = pca.basis_
    if (
        q.shape != (mask["n_voxels"], max(ks))
        or not np.isfinite(q).all()
        or not np.allclose(q.T @ q, np.eye(max(ks)), rtol=1e-5, atol=1e-6)
    ):
        raise ValueError("Rest PCA returned an invalid voxel basis")
    hrf_options: dict[str, Any] = {
        "duration_sec": 30.0,
        "knots_per_sec": 0.5,
        "knot_spacing": "uniform",
        "basis_type": "cr",
        "zero_at_onset": True,
    }
    hrf = HRFBasis(**hrf_options).create()
    designs, labels, _ = build_run_designs(
        data, hrf, normalize_condition_groups=False, regressor_type=args.regressor_type
    )
    if not labels or set(designs) != {i for _, i in records}:
        raise ValueError(
            "No modeled task events or run design indices do not match metadata"
        )
    x_runs = [designs[i] for _, i in records]
    ids = [identity for identity, _ in records]
    cv = cross_validate(
        x_runs,
        y_runs,
        q,
        labels,
        ks,
        alphas,
        n_splits=args.n_splits,
        seed=args.seed,
        block_size=args.voxel_batch_size,
        run_ids=ids,
        refit=False,
        progress_callback=_print_progress if args.verbose else None,
        hrf_basis=hrf.basis,
        hrf_times=hrf.times,
        min_response_energy=float(args.min_response_energy),
    )
    cv.pop("final_model", None)
    report = {
        "provenance": {
            "dataset": args.dataset,
            "subject": args.subject,
            "rest_run_ids": [identity for identity, _ in rest_records],
            "task_run_ids": ids,
            "task_scan_indices": [i for _, i in records],
            "rest_scan_indices": [i for _, i in rest_records],
            "rest_frames": [rest.fmri[i].shape[0] for _, i in rest_records],
            "task_frames": [data.fmri[i].shape[0] for _, i in records],
            "mask": mask,
            "regressor_type": args.regressor_type,
            "hrf_options": hrf_options,
            "min_response_energy": float(args.min_response_energy),
            "slice_timing_ref": SLICE_TIMING_REF,
            "preprocessing": {
                "loader_normalize": True,
                "loader_normalization": "per-run voxelwise scipy zscore (ddof=0); NaNs replaced by zero",
                "source": "preprocfinal; upstream preprocessing parameters are not inferred",
                "design": "raw condition blocks; CV computes training-only block RMS scales",
            },
            "lambda_grid_requested": lambdas,
            "zero_lambda": "represented by the OLS candidate, not passed as an alpha",
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "rest_pca": {
            "basis": q,
            "mean": pca.mean_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "singular_values": pca.singular_values_,
            "total_variance": pca.total_variance_,
            "n_components": pca.n_components_,
            "solver": pca.solver_,
            "backend": pca.backend_,
            "sklearn_version": pca.sklearn_version_,
            "n_oversamples": pca.n_oversamples_,
            "n_iter": pca.n_iter_,
            "random_state": args.seed,
            "block_size": args.voxel_batch_size,
            "centering": "pooled across dedicated rest frames, independently for each voxel",
            "basis_orientation": "voxels by components; columns ordered by decreasing rest variance",
        },
        "cv": cv,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        # Exclusive opens prevent overwrites even if another process races us.
        with ExitStack() as stack:
            files = {}
            for name, path in {
                "report": out,
                **paths,
                "response_energy_csv": response_energy_path,
            }.items():
                files[name] = stack.enter_context(path.open("xb"))
                created.append(path)
            _plot_reports(cv, files)
            csv_stream = stack.enter_context(
                io.TextIOWrapper(
                    files["response_energy_csv"], encoding="utf-8", newline=""
                )
            )
            _write_response_energy_csv(cv, csv_stream)
            pickle.dump(report, files["report"], protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print("\nWhole-run selection CV (pooled mean voxel R²):")
    print("Winning scores can be optimistic; no independent test estimate is provided.")
    for family, candidate in cv["selected_by_model"].items():
        result = next(r for r in cv["results"] if r["candidate"] == candidate)
        print(f"  {family}: {result['metrics']['r2_mean']:.6g} {candidate}")
    print(f"Selected model: {cv['selected']}")
    print(f"Saved report: {out}")
    print(f"Saved response energy CSV: {response_energy_path}")
    for path in paths.values():
        print(f"Saved plot: {path}")
    return report


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
