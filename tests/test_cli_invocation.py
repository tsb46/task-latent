"""Smoke tests for running CLI modules from the repository root."""

import os
import subprocess
import sys
import unittest
from pathlib import Path


class CliInvocationTests(unittest.TestCase):
    def test_module_help_from_repository_root(self):
        root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        for module in (
            "main",
            "fit_pca",
            "tune_lambda",
            "compare_subspaces",
            "evoked_bias",
        ):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", f"cli.{module}", "--help"],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
