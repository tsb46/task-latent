"""Fit pooled spatial PCA to the resting-state runs of one subject."""

import argparse
import pickle
from pathlib import Path

from task_latent.dataset.loader import DataLoader
from task_latent.io.spatial import mask_geometry
from task_latent.model.pca import SpatialPCA


def main(args: argparse.Namespace) -> None:
    if args.n_components < 1:
        raise ValueError("n_components must be positive")
    loader = DataLoader(args.dataset, args.subject, exclude_rest=False)
    if "rest" not in loader.tasks:
        raise ValueError(f"No rest task is available for subject {args.subject!r}")
    data = loader.load(tasks=["rest"], normalize=True, verbose=bool(args.verbose))
    if not data.fmri:
        raise ValueError("No resting-state runs were loaded")
    model = SpatialPCA(
        args.n_components, block_size=args.block_size, random_state=args.random_state
    ).fit(data.fmri)
    fingerprint, coordinates = mask_geometry(loader.mask)
    if model.basis_.shape[0] != len(coordinates):
        raise ValueError("PCA voxel count does not match the loader mask")
    model.subject_ = args.subject  # type: ignore[attr-defined]
    model.dataset_ = args.dataset  # type: ignore[attr-defined]
    model.mask_fingerprint_ = fingerprint  # type: ignore[attr-defined]
    model.normalize_ = True  # type: ignore[attr-defined]
    model.rest_runs_ = [(m.session, m.run) for m in data.scan_metadata]  # type: ignore[attr-defined]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    destination = args.out_dir / "pca_model.pkl"
    with destination.open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    maps_destination = args.out_dir / "pca_maps.nii.gz"
    loader.to_4d(model.basis_.T).to_filename(maps_destination)
    print(
        f"Saved PCA model to {destination}: {len(data.fmri)} rest runs, "
        f"{model.n_components_} components, "
        f"{model.explained_variance_ratio_.sum():.2%} variance explained"
    )
    print(f"Saved PCA maps to {maps_destination}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-s", "--subject", required=True)
    p.add_argument(
        "-d",
        "--dataset",
        required=True,
        choices=("multitask", "language", "euskalibur"),
    )
    p.add_argument("-o", "--out-dir", "--out_dir", type=Path, default=Path("outputs"))
    p.add_argument("-k", "--n-components", "--n_components", type=int, required=True)
    p.add_argument("--block-size", "--block_size", type=int, default=2048)
    p.add_argument("--random-state", "--random_state", type=int, default=0)
    p.add_argument("-v", "--verbose", type=int, nargs="?", const=1, default=0)
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
