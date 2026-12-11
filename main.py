"""Fit a rest-informed spatial subspace regression to a task battery."""

import argparse
import csv
import hashlib
import pickle
import tempfile
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from task_latent.constants import MASK, SLICE_TIMING_REF
from task_latent.dataset.loader import DataLoader, Dataset
from task_latent.model.basis import HRFBasis, convolve_event_with_basis
from task_latent.model.regression_diagnostics import (
    coefficient_diagnostics,
    response_energy_diagnostics,
)
from task_latent.model.rest_pca import RestPCA
from task_latent.model.rotation import task_aligned_rotation
from task_latent.model.subspace_cv import _groups, _training
from task_latent.model.subspace_regression import SubspaceRegressor


def predict_condition_responses(
    model: SubspaceRegressor,
    hrf_basis: HRFBasis,
    feature_labels: list[tuple[str, str, int]],
    condition_scales: dict[tuple[str, str], float],
    dt: float,
) -> dict[tuple[str, str], np.ndarray]:
    """Response to a unit-area impulse using raw-design coefficients.

    ``condition_scales`` supplies the condition labels; its values are not
    divisors because the estimator already converts coefficients to raw units.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("response dt must be positive and finite")
    n_times = len(np.arange(0, hrf_basis.duration_sec + dt, dt))
    delta = np.zeros(n_times)
    delta[0] = 1.0
    delta_basis = hrf_basis.project(delta, tr=dt)
    n_basis = delta_basis.shape[1]
    positions = {label: i for i, label in enumerate(feature_labels)}
    responses: dict[tuple[str, str], np.ndarray] = {}
    for task, condition in condition_scales:
        cols = [positions[(task, condition, k)] for k in range(n_basis)]
        X_unit = np.zeros((n_times, len(feature_labels)))
        X_unit[:, cols] = delta_basis
        responses[(task, condition)] = model.predict(X_unit)
    return responses


def build_run_designs(
    data: Dataset,
    hrf_basis: HRFBasis,
    normalize_condition_groups: bool = True,
    regressor_type: Literal["duration", "onset"] = "duration",
) -> tuple[
    dict[int, np.ndarray], list[tuple[str, str, int]], dict[tuple[str, str], float]
]:
    """Align task-condition-basis columns, optionally normalizing each pair.

    When enabled, divide the entire basis block for each task-condition pair
    by its Frobenius norm pooled across runs. When disabled, return raw design
    blocks and unit scales. Returned scales always describe the divisors
    actually applied, so they can be used to recover raw-design coefficients.
    Pooled rather than run-specific scales preserve shared coefficients.
    ``regressor_type`` selects duration boxcars or unit-area onset impulses.
    """
    if regressor_type not in ("duration", "onset"):
        raise ValueError("regressor_type must be 'duration' or 'onset'")
    if len(data.scan_metadata) != len(data.events) or len(data.events) != len(
        data.fmri
    ):
        raise ValueError("Scan metadata, events, and fMRI lists must have equal length")
    if not hasattr(hrf_basis, "basis"):
        raise RuntimeError("Call basis.create() before building designs")
    n_basis = hrf_basis.basis.shape[1]
    pairs: set[tuple[str, str]] = set()
    for run_idx, (metadata, events, fmri) in enumerate(
        zip(data.scan_metadata, data.events, data.fmri)
    ):
        if metadata.scan_index != run_idx or fmri.shape[0] != metadata.n_frames:
            raise ValueError(
                f"Run {run_idx}: scan index or frame count is inconsistent"
            )
        if events.empty:
            continue
        if events[["task", "trial_type"]].isnull().any().any():
            raise ValueError(f"Run {run_idx} contains null task or trial type labels")
        if not all(
            isinstance(value, str)
            for value in events[["task", "trial_type"]].to_numpy().flat
        ):
            raise TypeError(
                f"Run {run_idx} contains non-string task or trial type labels"
            )
        pairs.update(zip(events["task"], events["trial_type"]))

    feature_labels = [
        (task, cond, k) for task, cond in sorted(pairs) for k in range(n_basis)
    ]
    positions = {label: i for i, label in enumerate(feature_labels)}
    X_runs: dict[int, np.ndarray] = {}
    squared_norms = {pair: 0.0 for pair in pairs}
    for metadata, events in zip(data.scan_metadata, data.events):
        run_idx = metadata.scan_index
        print(f"Projecting run {run_idx} to shared HRF basis...")
        X_run = np.zeros((metadata.n_frames, len(feature_labels)))
        if not events.empty:
            for (task, condition), group in events.groupby(
                ["task", "trial_type"], sort=True
            ):
                if not isinstance(task, str) or not isinstance(condition, str):
                    raise TypeError(f"Run {run_idx} contains non-string labels")
                block, _ = convolve_event_with_basis(
                    event_df=group,
                    tr=metadata.tr,
                    basis=hrf_basis,
                    n_frames=metadata.n_frames,
                    slicetime_ref=SLICE_TIMING_REF,
                    regressor_type=regressor_type,
                )
                if not np.isfinite(block).all():
                    raise ValueError(
                        f"No finite design signal for task-condition {(task, condition)}"
                    )
                cols = [positions[(task, condition, k)] for k in range(n_basis)]
                X_run[:, cols] = block
                if normalize_condition_groups:
                    squared_norms[(task, condition)] += float(np.sum(block**2))
        X_runs[run_idx] = X_run

    condition_scales = {
        pair: float(np.sqrt(squared_norms[pair])) if normalize_condition_groups else 1.0
        for pair in sorted(pairs)
    }
    for pair, scale in condition_scales.items():
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f"No finite design signal for task-condition {pair}")
        if normalize_condition_groups:
            cols = [positions[(*pair, k)] for k in range(n_basis)]
            for X_run in X_runs.values():
                X_run[:, cols] /= scale
    return X_runs, feature_labels, condition_scales


def _mask_info(mask):
    raw = np.asarray(mask.dataobj)
    if not np.isfinite(raw).all() or not np.isfinite(mask.affine).all():
        raise ValueError("The brain mask and its affine must be finite")
    values = raw != 0
    if values.ndim != 3 or not values.any():
        raise ValueError("The brain mask must be a nonempty 3D image")
    return {
        "path": str(Path(MASK)),
        "shape": tuple(values.shape),
        "affine": np.asarray(mask.affine),
        "n_voxels": int(values.sum()),
        "sha256": hashlib.sha256(values.astype(np.uint8).tobytes()).hexdigest(),
    }


def _run_ids(data):
    ids = [
        (m.label, str(m.session), None if m.run is None else str(m.run))
        for m in data.scan_metadata
    ]
    if len(set(ids)) != len(ids):
        raise ValueError(
            "Duplicate task run identities; cannot safely match a tuning report"
        )
    return ids


def _selection(candidate):
    if (
        not isinstance(candidate, dict)
        or not {"model", "k", "alpha"} <= candidate.keys()
    ):
        raise ValueError("Selection must contain model, k and alpha")
    model, k, alpha = candidate["model"], candidate["k"], candidate["alpha"]
    if model not in ("restricted", "regularized", "ols"):
        raise ValueError("model must be restricted, regularized, or ols")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if (
        isinstance(alpha, (bool, np.bool_))
        or not isinstance(alpha, (int, float, np.number))
        or np.iscomplexobj(alpha)
    ):
        raise TypeError("alpha must be a finite nonnegative number")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite nonnegative number")
    return {"model": model, "k": int(k), "alpha": alpha}


def _check_report(report, args, mask_info, basis):
    if not isinstance(report, dict) or not all(
        isinstance(report.get(k), dict) for k in ("provenance", "rest_pca", "cv")
    ):
        raise ValueError(
            "Tuning report must contain provenance, rest_pca and cv dictionaries"
        )
    provenance = report["provenance"]
    for key, expected in (
        ("subject", args.subject),
        ("dataset", args.dataset),
        ("regressor_type", args.regressor_type),
    ):
        if provenance.get(key) != expected:
            raise ValueError(
                f"Tuning report {key} mismatch: expected {expected!r}, got {provenance.get(key)!r}"
            )
    if "normalize" in provenance and provenance["normalize"] is not True:
        raise ValueError("Tuning report used different fMRI normalization")
    mask = provenance.get("mask", provenance.get("mask_provenance"))
    if (
        not isinstance(mask, dict)
        or not {"shape", "affine"} <= mask.keys()
        or not ({"sha256", "support_sha256"} & mask.keys())
    ):
        raise ValueError(
            "Tuning report must include mask shape, affine, and support SHA-256"
        )
    if mask is not None:
        if isinstance(mask, (str, Path)):
            if Path(mask).name != Path(mask_info["path"]).name:
                raise ValueError("Tuning report mask path does not match")
        elif isinstance(mask, dict):
            for key in ("shape", "affine", "n_voxels", "sha256", "support_sha256"):
                if key in mask:
                    expected_mask = mask_info[
                        "sha256" if key == "support_sha256" else key
                    ]
                    same = (
                        np.allclose(mask[key], expected_mask, rtol=0, atol=1e-6)
                        if key == "affine"
                        else np.array_equal(mask[key], expected_mask)
                    )
                    if not same:
                        raise ValueError(f"Tuning report mask {key} does not match")
            if (
                "path" in mask
                and Path(mask["path"]).name != Path(mask_info["path"]).name
            ):
                raise ValueError("Tuning report mask path does not match")
        else:
            raise ValueError("Invalid tuning report mask provenance")
    else:
        print(
            "Warning: report has no mask identity; voxel count alone cannot verify voxel ordering"
        )
    preprocessing = provenance.get("preprocessing", {})
    if (
        not isinstance(preprocessing, dict)
        or preprocessing.get("loader_normalize", True) is not True
    ):
        raise ValueError("Tuning report used different fMRI normalization")
    if provenance.get("slice_timing_ref", SLICE_TIMING_REF) != SLICE_TIMING_REF:
        raise ValueError("Tuning report slice timing reference mismatch")
    hrf = provenance.get(
        "hrf_options",
        provenance.get("hrf", provenance.get("hrf_basis", report.get("hrf_basis"))),
    )
    if (
        not isinstance(hrf, dict)
        or not {
            "duration_sec",
            "knots_per_sec",
            "knot_spacing",
            "basis_type",
            "zero_at_onset",
        }
        <= hrf.keys()
    ):
        raise ValueError("Tuning report must include the complete HRF configuration")
    if hrf is not None:
        if not isinstance(hrf, dict):
            raise ValueError("Tuning report HRF provenance must be a dictionary")
        expected = {
            "duration_sec": basis.duration_sec,
            "knots_per_sec": basis.knots_per_sec,
            "knot_spacing": basis.knot_spacing,
            "basis_type": basis.basis_type,
            "zero_at_onset": basis.zero_at_onset,
            "dt": basis.dt,
            "extrapolation": basis.extrapolation,
            "slicetime_ref": SLICE_TIMING_REF,
        }
        for key, value in expected.items():
            if key in hrf and hrf[key] != value:
                raise ValueError(f"Tuning report HRF {key} mismatch")
        for key, value in (("basis", basis.basis), ("times", basis.times)):
            if key in hrf and (
                np.shape(hrf[key]) != value.shape or not np.allclose(hrf[key], value)
            ):
                raise ValueError(f"Tuning report HRF {key} mismatch")
    else:
        print("Warning: report has no HRF provenance; HRF settings cannot be verified")
    for key, value in (("basis", basis.basis), ("basis_times", basis.times)):
        if key in report and (
            np.shape(report[key]) != value.shape or not np.allclose(report[key], value)
        ):
            raise ValueError(f"Tuning report HRF {key} mismatch")
    return _selection(report["cv"].get("selected"))


def _check_training(report, labels, ids, training):
    cv = report["cv"]
    config = cv.get("config", {})
    if (
        "feature_labels" in config
        and [tuple(x) for x in config["feature_labels"]] != labels
    ):
        raise ValueError(
            "Tuning report feature labels do not match the current designs"
        )
    saved = cv.get("final_training", {})
    if not isinstance(saved, dict):
        raise TypeError("Invalid final_training in tuning report")
    saved_ids = saved.get("train_ids", config.get("run_ids"))
    if saved_ids is not None:

        def identity(item):
            if isinstance(item, dict):
                item = (item["label"], item["session"], item.get("run"))
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError(
                    "Tuning report run IDs must be physical (label, session, run) identities"
                )
            return (
                str(item[0]),
                str(item[1]),
                None if item[2] is None else str(item[2]),
            )

        saved_ids = [identity(x) for x in saved_ids]
        if len(saved_ids) != len(ids) or set(saved_ids) != set(ids):
            raise ValueError("Tuning report training run identities do not match")
    if "train_frames" in saved and saved["train_frames"] != training["train_frames"]:
        raise ValueError("Tuning report training frame count does not match")
    if "column_scales" in saved:
        saved_scales = np.asarray(saved["column_scales"])
        if saved_scales.shape != training["column_scales"].shape or not np.allclose(
            saved_scales, training["column_scales"], rtol=1e-7, atol=1e-12
        ):
            raise ValueError(
                "Tuning report training scales do not match the current designs"
            )


def _response_filenames(pairs):
    """Return safe, unique filename prefixes for task-condition pairs.

    Labels are UTF-8 percent-encoded, keeping common alphanumeric, dash,
    and underscore labels readable. Long labels are truncated and receive a
    stable digest; case-insensitive or delimiter collisions are also suffixed.
    The response index remains the authoritative source of original labels.
    """
    pairs = list(pairs)
    if len(set(pairs)) != len(pairs):
        raise ValueError("Response task-condition labels must be unique")
    prefixes = []
    truncated = []
    for task, condition in pairs:
        if (
            not isinstance(task, str)
            or not task
            or not isinstance(condition, str)
            or not condition
        ):
            raise ValueError(
                "Response task and condition labels must be nonempty strings"
            )
        task_part = quote(task, safe="-_")
        condition_part = quote(condition, safe="-_")
        truncated.append(len(task_part) > 80 or len(condition_part) > 80)
        prefixes.append(f"task-{task_part[:80]}_condition-{condition_part[:80]}")
    counts = {}
    for prefix in prefixes:
        counts[prefix.casefold()] = counts.get(prefix.casefold(), 0) + 1
    result = []
    for pair, prefix, is_truncated in zip(pairs, prefixes, truncated):
        if is_truncated or counts[prefix.casefold()] > 1:
            # Length-prefix labels before hashing so delimiter-containing
            # labels cannot create an ambiguous task-condition identity.
            digest = hashlib.sha256()
            for label in pair:
                encoded = label.encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
            prefix += f"_{digest.hexdigest()[:16]}"
        result.append(prefix)
    if len({prefix.casefold() for prefix in result}) != len(result):
        raise ValueError("Response filenames collide after encoding")
    return result


def _write_maps(path, rows, mask, *, temporal_resolution=None):
    """Write maps through a disk-backed 4D array, without a second 4D RAM copy."""
    rows = np.asarray(rows)
    if rows.ndim != 2:
        raise ValueError("Brain maps must be a matrix of maps by voxels")
    if not len(rows):
        return False
    mask_data = np.asarray(mask.dataobj) != 0
    if rows.shape[1] != int(mask_data.sum()):
        raise ValueError("Brain map voxel count does not match the mask")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        volume = np.memmap(
            Path(tmp) / "maps.dat",
            dtype=np.float32,
            mode="w+",
            shape=(*mask_data.shape, len(rows)),
        )
        volume[:] = 0
        for i in range(len(rows)):
            # One map at a time; the estimator's outputs remain in raw units.
            volume[..., i][mask_data] = rows[i]
        volume.flush()
        header = mask.header.copy()
        header.set_data_dtype(np.float32)
        img = nib.Nifti1Image(volume, mask.affine, header=header)
        if temporal_resolution is not None:
            zooms = img.header.get_zooms()
            img.header.set_zooms((*zooms[:3], temporal_resolution))
            img.header.set_xyzt_units(t="sec")
        img.to_filename(str(path))
        del volume
    return True


def _fit_metrics(model, xs, ys, ids, block_size):
    """Score all runs in voxel blocks, centering SST separately per run."""
    v = model.coef_.shape[1]
    sse, sst, energy = np.zeros(v), np.zeros(v), np.zeros(v)
    per_run = []
    frames = 0
    for x, y, run_id in zip(xs, ys, ids):
        run_sse, run_sst, run_energy = np.zeros(v), np.zeros(v), np.zeros(v)
        for start in range(0, v, block_size):
            sl = slice(start, min(start + block_size, v))
            block = np.asarray(y[:, sl], dtype=np.float64)
            residual = block - x @ model.coef_[:, sl]
            run_sse[sl] = np.sum(residual * residual, axis=0)
            run_sst[sl] = np.sum((block - block.mean(axis=0)) ** 2, axis=0)
            run_energy[sl] = np.sum(block * block, axis=0)
        sse += run_sse
        sst += run_sst
        energy += run_energy
        frames += len(y)
        valid = run_sst > np.finfo(float).eps ** 2 * len(y) * run_energy
        r2 = 1 - np.divide(run_sse, run_sst, out=np.full(v, np.nan), where=valid)
        per_run.append(
            {
                "run_id": run_id,
                "frames": len(y),
                "r2_mean": float(r2[valid].mean()) if valid.any() else float("nan"),
                "r2_valid_voxels": int(valid.sum()),
            }
        )
    valid = sst > np.finfo(float).eps ** 2 * frames * energy
    r2 = 1 - np.divide(sse, sst, out=np.full(v, np.nan), where=valid)
    return {
        "sse": sse,
        "sst": sst,
        "r2": r2,
        "mse": sse / frames,
        "r2_mean": float(r2[valid].mean()) if valid.any() else float("nan"),
        "r2_valid_voxels": int(valid.sum()),
        "frames": frames,
        "runs": len(xs),
    }, per_run


def _plots(out_dir, diagnostic):
    s = diagnostic["singular_values"]
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(s):
        ax.plot(np.arange(1, len(s) + 1), s, marker=".")
        ax.set_yscale("log")
    else:
        ax.text(
            0.5,
            0.5,
            "Zero complement rank",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set(
        xlabel="Component",
        ylabel="Singular value",
        title="Complement coefficient spectrum",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "spectrum.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    loadings = diagnostic["loadings"]
    if loadings.shape[1]:
        im = ax.imshow(
            loadings, aspect="auto", interpolation="nearest", cmap="coolwarm"
        )
        fig.colorbar(im, ax=ax, label="Loading")
    else:
        ax.text(
            0.5,
            0.5,
            "No nonzero complement components",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set(
        xlabel="Leading component (zero-based)",
        ylabel="Feature index (see CSV)",
        title="Complement feature loadings",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "loadings.png", dpi=150)
    plt.close(fig)


def main(args: argparse.Namespace) -> None:
    if (
        not args.subject
        or args.subject in (".", "..")
        or "/" in args.subject
        or "\\" in args.subject
    ):
        raise ValueError("subject must be a nonempty subject label, not a path")
    if args.voxel_batch_size < 1:
        raise ValueError("voxel-batch-size must be positive")
    if not np.isfinite(args.response_dt) or args.response_dt <= 0:
        raise ValueError("response-dt must be finite and positive")
    if not np.isfinite(args.min_response_energy) or args.min_response_energy < 0:
        raise ValueError("min-response-energy must be finite and nonnegative")
    explicit = (args.model, args.k, args.alpha)
    if args.tuning_report is not None and any(x is not None for x in explicit):
        raise ValueError(
            "Use either --tuning-report or --model, --k and --alpha, not both"
        )
    if args.tuning_report is None and any(x is None for x in explicit):
        raise ValueError("Specify --tuning-report or all of --model, --k and --alpha")
    out_dir = Path(args.out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise FileExistsError(
            f"Output directory is not empty: {out_dir}; choose a new output root"
        )
    report = None
    selected = None
    if args.tuning_report is not None:
        with args.tuning_report.open("rb") as stream:
            report = pickle.load(
                stream
            )  # Only load trusted reports: pickle executes code.
    else:
        selected = _selection({"model": args.model, "k": args.k, "alpha": args.alpha})

    loader = DataLoader(args.dataset, args.subject)
    mask_info = _mask_info(loader.mask)
    hrf = HRFBasis(
        duration_sec=30.0,
        knots_per_sec=0.5,
        knot_spacing="uniform",
        basis_type="cr",
        zero_at_onset=True,
    ).create()
    if report is not None:
        selected = _check_report(report, args, mask_info, hrf)
    if selected is None:
        raise ValueError("No valid model selection was supplied")
    data = loader.load(normalize=True)
    if not data.fmri:
        raise ValueError("No task fMRI runs were found")
    if any(y.ndim != 2 or y.shape[1] != mask_info["n_voxels"] for y in data.fmri):
        raise ValueError("Task run voxel count does not match the brain mask")
    ids = _run_ids(data)
    designs, labels, _ = build_run_designs(
        data, hrf, normalize_condition_groups=False, regressor_type=args.regressor_type
    )
    if not designs or not labels:
        raise ValueError("No modeled task events were found")
    xs = [designs[i] for i in range(len(data.fmri))]
    training: dict[str, Any] = _training(list(range(len(xs))), xs, _groups(labels), ids)
    if report is not None:
        _check_training(report, labels, ids, training)
        rest = report["rest_pca"].copy()
        if not all(
            key in rest
            for key in ("basis", "singular_values", "explained_variance_ratio")
        ):
            raise ValueError(
                "Report rest_pca must contain basis, singular_values and explained_variance_ratio"
            )
    else:
        rest_loader = DataLoader(args.dataset, args.subject, exclude_rest=False)
        rest_mask = _mask_info(rest_loader.mask)
        if rest_mask["sha256"] != mask_info["sha256"] or not np.allclose(
            rest_mask["affine"], mask_info["affine"]
        ):
            raise ValueError("Task and rest masks differ")
        if "rest" not in rest_loader.tasks:
            raise ValueError("No independent rest task is available for this subject")
        rest_data = rest_loader.load(tasks=["rest"], normalize=True)
        if not rest_data.fmri or any(
            m.label != "rest" for m in rest_data.scan_metadata
        ):
            raise ValueError("No independent rest runs were found")
        if any(
            y.ndim != 2 or y.shape[1] != mask_info["n_voxels"] for y in rest_data.fmri
        ):
            raise ValueError("Rest run voxel count does not match the task mask")
        pca = RestPCA(selected["k"], block_size=args.voxel_batch_size).fit(
            rest_data.fmri
        )
        rest = {
            "basis": pca.basis_,
            "singular_values": pca.singular_values_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "mean": pca.mean_,
            "total_variance": pca.total_variance_,
            "solver": pca.solver_,
            "backend": pca.backend_,
            "sklearn_version": pca.sklearn_version_,
            "n_oversamples": pca.n_oversamples_,
            "n_iter": pca.n_iter_,
            "random_state": pca.random_state,
            "run_ids": _run_ids(rest_data),
        }
        del rest_data
    q = np.asarray(rest["basis"])
    if q.ndim != 2 or q.shape[0] != mask_info["n_voxels"] or selected["k"] > q.shape[1]:
        raise ValueError(
            "Rest basis voxel count or available components do not match the selection"
        )
    if (
        not np.issubdtype(q.dtype, np.number)
        or np.iscomplexobj(q)
        or not np.isfinite(q).all()
        or not np.allclose(q.T @ q, np.eye(q.shape[1]), rtol=1e-5, atol=1e-6)
    ):
        raise ValueError("Rest basis must have finite orthonormal columns")
    for key in ("singular_values", "explained_variance_ratio"):
        values = np.asarray(rest[key])
        if (
            values.ndim != 1
            or len(values) != q.shape[1]
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError(f"Invalid rest PCA {key}")
    model = SubspaceRegressor(
        q[:, : selected["k"]],
        alpha=selected["alpha"],
        model=selected["model"],
        block_size=args.voxel_batch_size,
    )
    model.fit(xs, data.fmri, scales=training["column_scales"])
    for name, value in (
        ("subject_", args.subject),
        ("dataset_", args.dataset),
        ("feature_labels_", labels),
        ("hrf_basis_", hrf),
        ("regressor_type_", args.regressor_type),
        ("condition_scales_", training["training_scales"]),
    ):
        setattr(model, name, value)
    diagnostic: dict[str, Any] = coefficient_diagnostics(
        model, leading_rank=5, block_size=args.voxel_batch_size
    )
    response_energy = response_energy_diagnostics(
        model,
        labels,
        hrf.basis,
        hrf.times,
        block_size=args.voxel_batch_size,
        min_total_energy=args.min_response_energy,
    )
    rotation = task_aligned_rotation(
        model, labels, hrf.basis, hrf.times, block_size=args.voxel_batch_size
    )
    scores, per_run = _fit_metrics(model, xs, data.fmri, ids, args.voxel_batch_size)
    metadata = {
        "subject": args.subject,
        "dataset": args.dataset,
        "regressor_type": args.regressor_type,
        "selection": selected,
        "mask": mask_info,
        "feature_labels": labels,
        "training": training,
        "coefficient_diagnostics": diagnostic,
        "response_energy": response_energy,
        "task_aligned_rotation": rotation,
        "fit_metrics": scores,
        "fit_per_run": per_run,
        "fit_scope": "In-sample; not an independent estimate of generalization.",
        "cv": None
        if report is None
        else {
            key: report["cv"].get(key)
            for key in (
                "config",
                "selected",
                "selected_by_model",
                "final_training",
                "splits",
                "results",
            )
        },
        "rest_provenance": {
            key: value for key, value in rest.items() if key != "basis"
        },
        "hrf": {
            "duration_sec": hrf.duration_sec,
            "knots_per_sec": hrf.knots_per_sec,
            "knot_spacing": hrf.knot_spacing,
            "basis_type": hrf.basis_type,
            "zero_at_onset": hrf.zero_at_onset,
            "dt": hrf.dt,
            "slicetime_ref": SLICE_TIMING_REF,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "model.pkl").open("wb") as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "diagnostics.pkl").open("wb") as stream:
        pickle.dump(metadata, stream, protocol=pickle.HIGHEST_PROTOCOL)
    np.savez_compressed(
        out_dir / "rest_pca.npz",
        basis=q,
        singular_values=np.asarray(rest["singular_values"]),
        explained_variance_ratio=np.asarray(rest["explained_variance_ratio"]),
        subject=args.subject,
        dataset=args.dataset,
        mask_sha256=mask_info["sha256"],
        mask_affine=mask_info["affine"],
    )
    for name, rows in (
        ("rest_basis", q.T),
        ("leading_components", diagnostic["spatial_maps"]),
        ("task_aligned_basis", rotation["spatial_maps"].T),
    ):
        _write_maps(out_dir / f"{name}.nii.gz", rows, loader.mask)
    with (out_dir / "task_aligned_spectrum.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["direction", "weighted_energy", "energy_fraction"])
        for i, (energy, fraction) in enumerate(
            zip(rotation["eigenvalues"], rotation["energy_fractions"]), start=1
        ):
            writer.writerow([i, energy, fraction])
    with (out_dir / "task_aligned_condition_energy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "condition", "weight", "direction", "energy", "fraction_of_condition_in_energy"])
        for pair, weight, energies in zip(
            rotation["conditions"], rotation["weights"], rotation["condition_energy"]
        ):
            total = energies.sum()
            for i, energy in enumerate(energies, start=1):
                writer.writerow([*pair, weight, i, energy, energy / total if total > 0 else float("nan")])
    with (out_dir / "coefficient_energy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "task",
                "condition",
                "in_energy",
                "out_energy",
                "total_energy",
                "out_fraction",
                "valid",
            ]
        )
        for i, (task, condition) in enumerate(response_energy["conditions"]):
            writer.writerow(
                [
                    task,
                    condition,
                    response_energy["in_energy"][i],
                    response_energy["out_energy"][i],
                    response_energy["total_energy"][i],
                    response_energy["out_fraction"][i],
                    response_energy["valid"][i],
                ]
            )
    with (out_dir / "response_energy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "task",
                "condition",
                "in_energy",
                "out_energy",
                "total_energy",
                "out_fraction",
                "valid",
            ]
        )
        for i, pair in enumerate(response_energy["conditions"]):
            writer.writerow(
                [
                    *pair,
                    response_energy["in_energy"][i],
                    response_energy["out_energy"][i],
                    response_energy["total_energy"][i],
                    response_energy["out_fraction"][i],
                    response_energy["valid"][i],
                ]
            )
    _plots(out_dir, diagnostic)
    # Reconstruct each condition using the same raw-design HRF basis as the
    # response-energy diagnostic, sampled at the requested output interval.
    # Keep one time-by-voxel component in memory at a time; the index preserves
    # original task and condition labels even when filenames require escaping.
    response_dir = out_dir / "responses"
    response_dir.mkdir()
    n_times = int(np.floor(hrf.duration_sec / args.response_dt)) + 1
    response_times = np.arange(n_times) * args.response_dt
    response_basis = np.column_stack(
        [
            np.interp(response_times, hrf.times, hrf.basis[:, k])
            for k in range(hrf.basis.shape[1])
        ]
    )
    positions = {label: i for i, label in enumerate(labels)}
    pairs = list(training["training_scales"])
    prefixes = _response_filenames(pairs)
    with (response_dir / "index.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["file", "file_in", "file_out", "task", "condition", "dt_seconds"]
        )
        for pair, prefix in zip(pairs, prefixes):
            cols = [positions[(*pair, k)] for k in range(hrf.basis.shape[1])]
            filenames = [
                f"{prefix}_{component}.nii.gz" for component in ("full", "in", "out")
            ]
            for filename, coefficients in zip(
                filenames, (model.coef_, model.coef_in_, model.coef_out_)
            ):
                response = response_basis @ coefficients[cols, :]
                _write_maps(
                    response_dir / filename,
                    response,
                    loader.mask,
                    temporal_resolution=args.response_dt,
                )
            writer.writerow([*filenames, *pair, args.response_dt])
    print(
        f"Saved {selected['model']} fit for subject {args.subject} to {out_dir}; in-sample mean R²={scores['r2_mean']:.6g}"
    )
    print(
        "Response out-of-subspace energy fraction: "
        f"median={response_energy['median_out_fraction']:.6g}, "
        f"energy-weighted overall={response_energy['overall_out_fraction']:.6g}, "
        f"valid conditions={response_energy['valid_conditions']}/{len(response_energy['conditions'])} "
        "(overall includes all conditions)"
    )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Fit a rest-informed spatial subspace regression."
    )
    parser.add_argument("-s", "--subject", required=True)
    parser.add_argument(
        "-d", "--dataset", required=True, choices=("multitask", "language")
    )
    parser.add_argument(
        "-o", "--out-dir", "--out_dir", type=Path, default=Path("outputs")
    )
    parser.add_argument(
        "--tuning-report", type=Path, help="Trusted pickle tuning report"
    )
    parser.add_argument("--model", choices=("restricted", "regularized", "ols"))
    parser.add_argument("--k", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument(
        "--regressor-type",
        "--regressor_type",
        choices=("duration", "onset"),
        default="duration",
    )
    parser.add_argument("--voxel-batch-size", type=int, default=2048)
    parser.add_argument(
        "--save-responses",
        "--save_responses",
        action="store_true",
        help="Retained for compatibility; response curves are always saved",
    )
    parser.add_argument(
        "--response-dt",
        "--response_dt",
        type=float,
        default=1.0,
        help="Response curve sampling interval in seconds (default: 1)",
    )
    parser.add_argument(
        "--min-response-energy",
        type=float,
        default=0.0,
        help="Absolute integrated response-energy threshold; a condition is valid only above this finite nonnegative value (default: 0).",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    try:
        main(parser.parse_args())
    except (ValueError, TypeError, OSError, EOFError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))
