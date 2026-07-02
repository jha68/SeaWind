from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_ldaps_2023_background.sh"


class LdapsBackgroundScriptTests(unittest.TestCase):
    def test_background_script_supports_dry_run_without_starting_collection(self) -> None:
        self.assertTrue(SCRIPT.exists(), f"missing script: {SCRIPT}")
        self.assertTrue(os.access(SCRIPT, os.X_OK), f"script is not executable: {SCRIPT}")

        result = subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--dry-run",
                "--",
                "--variable-set",
                "wind_surface",
            ],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )

        self.assertIn("nohup", result.stdout)
        self.assertIn("scripts/fetch_ldaps_2023.py", result.stdout)
        self.assertIn("--variable-set wind_surface", result.stdout)
        self.assertIn("logs/ldaps", result.stdout)
        self.assertIn("Retry seconds: 60", result.stdout)
        self.assertIn("Temporary failure exit code: 75", result.stdout)


if __name__ == "__main__":
    unittest.main()
