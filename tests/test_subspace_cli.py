"""Synthetic integration tests for the PCA and subspace comparison CLIs."""

import csv
import json
import pickle
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from nilearn.masking import apply_mask, unmask

from cli import compare_subspaces as cli
from cli import fit_pca
from cli import main as fit_task
from task_latent.io.spatial import mask_geometry
from task_latent.model.nn_regression import NuclearNormRegressor
from task_latent.model.pca import SpatialPCA
from task_latent.model.subspace import compare_subspaces


class SubspaceCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        data = np.zeros((3, 3, 3), dtype=np.uint8)
        data[0:2, :, :] = 1
        data[1, 1, 1] = 0
        self.affine = np.diag([2.0, 3.0, 4.0, 1.0])
        self.mask = nib.Nifti1Image(data, self.affine)
        self.mask_path = self.root / "mask.nii.gz"
        nib.save(self.mask, self.mask_path)
        self.fingerprint, self.coords = mask_geometry(self.mask)
        self.rng = np.random.default_rng(42)
        self.runs = [
            self.rng.normal(size=(8, len(self.coords))),
            self.rng.normal(size=(7, len(self.coords))),
        ]

    def fit_pca(self, n_components=4):
        data = SimpleNamespace(
            fmri=self.runs,
            scan_metadata=[
                SimpleNamespace(session="1", run="1"),
                SimpleNamespace(session="1", run="2"),
            ],
        )
        loader = SimpleNamespace(
            mask=self.mask,
            tasks=["other", "rest"],
            load=Mock(return_value=data),
            to_4d=lambda values: unmask(values, self.mask),
        )
        args = fit_pca.build_parser().parse_args(
            [
                "-s",
                "001",
                "-d",
                "euskalibur",
                "-o",
                str(self.root),
                "-k",
                str(n_components),
            ]
        )
        with patch.object(fit_pca, "DataLoader", return_value=loader) as constructor:
            fit_pca.main(args)
        constructor.assert_called_once_with("euskalibur", "001", exclude_rest=False)
        loader.load.assert_called_once_with(
            tasks=["rest"], normalize=True, verbose=False
        )
        with (self.root / "pca_model.pkl").open("rb") as f:
            model = pickle.load(f)
        self.assertIsInstance(model, SpatialPCA)
        self.assertEqual(model.basis_.shape, (len(self.coords), n_components))
        self.assertEqual(model.mask_fingerprint_, self.fingerprint)
        maps = nib.load(self.root / "pca_maps.nii.gz")
        assert isinstance(maps, nib.Nifti1Image)
        self.assertEqual(maps.shape, (*self.mask.shape, n_components))
        np.testing.assert_array_equal(maps.affine, self.affine)
        np.testing.assert_allclose(apply_mask(maps, self.mask).T, model.basis_)
        self.assertTrue(np.all(maps.get_fdata()[self.mask.get_fdata() == 0] == 0))
        return model

    def test_pca_saves_single_component_map(self):
        self.fit_pca(n_components=1)

    def task_model(self) -> Any:
        x = self.rng.normal(size=(20, 3))
        y = self.rng.normal(size=(20, len(self.coords)))
        model: Any = NuclearNormRegressor(lambda_nuclear=0, lambda_l2=1).fit(x, y)
        model.dataset_, model.subject_, model.mask_fingerprint_ = (
            "euskalibur",
            "001",
            self.fingerprint,
        )
        model.normalize_ = True
        with (self.root / "task.pkl").open("wb") as f:
            pickle.dump(model, f)
        return model

    def args(self, *extra):
        return cli.build_parser().parse_args(
            [
                "--task-model",
                str(self.root / "task.pkl"),
                "--pca-model",
                str(self.root / "pca_model.pkl"),
                "--mask",
                str(self.mask_path),
                "-o",
                str(self.root / "result"),
                "--n-neighbors",
                "2",
                *extra,
            ]
        )

    def test_mask_coordinates_follow_nilearn_order(self):
        x = np.arange(27, dtype=float).reshape(3, 3, 3)
        masked = apply_mask(nib.Nifti1Image(x, self.affine), self.mask)
        indices = np.rint(apply_affine(np.linalg.inv(self.affine), self.coords)).astype(
            int
        )
        np.testing.assert_array_equal(masked, x[tuple(indices.T)])
        changed = nib.Nifti1Image(self.mask.get_fdata(), np.diag([2.0, 3.0, 5.0, 1.0]))
        self.assertNotEqual(mask_geometry(changed)[0], self.fingerprint)

    def test_end_to_end_sweep_persists_paired_maps(self):
        pca = self.fit_pca()
        task = self.task_model()
        args = self.args(
            "--weight-range",
            "0",
            "4",
            "3",
            "--task-components",
            "2",
            "--pca-components",
            "3",
            "--save-maps",
        )
        cli.main(args)
        out = self.root / "result"
        metadata = json.loads((out / "comparison.json").read_text())
        self.assertEqual(metadata["weights"], [0, 2, 4])
        self.assertEqual(
            (metadata["task_components"], metadata["pca_components"]), (2, 3)
        )
        with (out / "angles.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        for index, weight in enumerate(metadata["weights"]):
            with np.load(out / metadata["result_files"][index]) as saved:
                expected = compare_subspaces(
                    task.Vt_[:2].T,
                    pca.basis_[:, :3],
                    self.coords,
                    n_neighbors=2,
                    laplacian_weight=weight,
                    remove_constant=True,
                )
                np.testing.assert_allclose(saved["angles"], expected.angles, atol=1e-10)
                np.testing.assert_allclose(
                    saved["dimension_cosines"],
                    expected.dimension_cosines,
                    equal_nan=True,
                )
                np.testing.assert_allclose(
                    saved["task_residual_basis"],
                    expected.task_residual_basis,
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    saved["task_residual_singular_values"],
                    expected.task_residual_singular_values,
                    atol=1e-10,
                )
                self.assertEqual(
                    int(saved["task_residual_rank"]), expected.task_residual_rank
                )
                np.testing.assert_allclose(
                    saved["vectors_task"], expected.vectors_a, atol=1e-10
                )
                image = nib.load(out / f"weight_{index:03d}_task_vectors.nii.gz")
                np.testing.assert_allclose(
                    apply_mask(image, self.mask).T, saved["vectors_task"], atol=1e-6
                )
                residual_image = nib.load(
                    out / f"weight_{index:03d}_task_residual_vectors.nii.gz"
                )
                np.testing.assert_allclose(
                    apply_mask(residual_image, self.mask).T,
                    saved["task_residual_basis"],
                    atol=1e-6,
                )
                self.assertEqual(int(saved["rank_pca"]), 3)

    def test_singular_value_threshold_is_optional_and_configurable(self):
        pca = self.fit_pca()
        task = self.task_model()
        args = self.args("--singular-value-threshold", "2")
        self.assertIsNone(self.args().singular_value_threshold)
        self.assertFalse(self.args().verbose)
        self.assertTrue(self.args("-v").verbose)
        cli.main(args)
        with np.load(self.root / "result" / "weight_000.npz") as saved:
            expected = compare_subspaces(
                task.Vt_.T,
                pca.basis_,
                self.coords,
                n_neighbors=2,
                remove_constant=True,
                singular_value_threshold=2,
            )
            self.assertEqual(expected.task_residual_rank, 0)
            self.assertEqual(int(saved["task_residual_rank"]), 0)
            self.assertEqual(saved["task_residual_basis"].shape[1], 0)
            np.testing.assert_allclose(
                saved["task_residual_singular_values"],
                expected.task_residual_singular_values,
            )

    def test_varimax_flag_is_forwarded_and_recorded(self):
        self.fit_pca()
        self.task_model()
        args = self.args("--varimax")
        self.assertTrue(args.varimax)
        cli.main(args)
        metadata = json.loads((self.root / "result" / "comparison.json").read_text())
        self.assertTrue(metadata["varimax"])

    def test_regression_cli_saves_comparable_provenance(self):
        self.fit_pca()
        design = self.rng.normal(size=(8, 3))
        data = SimpleNamespace(fmri=[self.runs[0]])
        loader = SimpleNamespace(mask=self.mask, load=Mock(return_value=data))
        loader.to_4d = Mock(
            return_value=SimpleNamespace(to_filename=lambda _path: None)
        )
        args = fit_task.build_parser().parse_args(
            [
                "-s",
                "001",
                "-d",
                "euskalibur",
                "-o",
                str(self.root),
                "--save-model",
                "--model-filename",
                "task",
                "--lambda-nuclear",
                "0",
            ]
        )
        scores = {"r2": np.zeros(len(self.coords)), "r2_mean": 0.0}
        with (
            patch.object(fit_task, "DataLoader", return_value=loader),
            patch.object(fit_task, "default_hrf", return_value=SimpleNamespace()),
            patch.object(
                fit_task, "build_run_designs", return_value=([design], [], {})
            ),
            patch.object(fit_task, "window_masks", return_value={}),
            patch.object(fit_task, "score_runs", return_value=(scores, {})),
        ):
            fit_task.main(args)
        with (self.root / "task.pkl").open("rb") as f:
            task = pickle.load(f)
        self.assertEqual(task.mask_fingerprint_, self.fingerprint)
        self.assertEqual(
            (task.subject_, task.dataset_, task.normalize_), ("001", "euskalibur", True)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cli.main(self.args("--weights", "0"))
        self.assertEqual(len(caught), 0)

    def test_mismatch_and_legacy_provenance(self):
        pca = self.fit_pca()
        task = self.task_model()
        task.subject_ = "002"
        with (self.root / "task.pkl").open("wb") as f:
            pickle.dump(task, f)
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            cli.main(self.args("--weights", "0"))
        task.subject_ = "001"
        task.mask_fingerprint_ = "incorrect"
        with (self.root / "task.pkl").open("wb") as f:
            pickle.dump(task, f)
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            cli.main(self.args("--weights", "0"))
        task.mask_fingerprint_ = self.fingerprint
        task.normalize_ = False
        with (self.root / "task.pkl").open("wb") as f:
            pickle.dump(task, f)
        with self.assertRaisesRegex(ValueError, "normalize_"):
            cli.main(self.args("--weights", "0"))
        del task.subject_, task.dataset_, task.mask_fingerprint_, task.normalize_
        with (self.root / "task.pkl").open("wb") as f:
            pickle.dump(task, f)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cli.main(self.args("--weights", "0"))
        self.assertEqual(len(caught), 4)
        self.assertEqual(pca.dataset_, "euskalibur")

    def test_invalid_inputs_and_zero_rank(self):
        self.fit_pca()
        task = self.task_model()
        for extra in (
            ("--weights", "-1"),
            ("--weight-range", "0", "1", "2.5"),
            ("--weight-range", "0", "1", "3", "--spacing", "log"),
            ("--task-components", "100"),
            ("--pca-components", "0"),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                cli.main(self.args(*extra))
        task.s_[:] = 0
        with (self.root / "task.pkl").open("wb") as f:
            pickle.dump(task, f)
        with self.assertRaisesRegex(ValueError, "no supported components"):
            cli.main(self.args("--weights", "0"))

    def test_log_range_and_missing_rest(self):
        args = self.args("--weight-range", "0.1", "10", "3", "--spacing", "log")
        np.testing.assert_allclose(cli._weights(args), [0.1, 1, 10])
        loader = SimpleNamespace(tasks=["task"], mask=self.mask)
        pca_args = fit_pca.build_parser().parse_args(
            ["-s", "001", "-d", "multitask", "-k", "2"]
        )
        with (
            patch.object(fit_pca, "DataLoader", return_value=loader),
            self.assertRaisesRegex(ValueError, "No rest"),
        ):
            fit_pca.main(pca_args)


if __name__ == "__main__":
    unittest.main()
