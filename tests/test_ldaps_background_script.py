from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_ldaps_background.sh"
STOP_SCRIPT = ROOT / "scripts" / "stop_ldaps_background.sh"
MANAGER_SCRIPT = ROOT / "scripts" / "ldaps_collection.sh"


class LdapsBackgroundScriptTests(unittest.TestCase):
    def test_manager_dry_run_passes_year_and_variable_set(self) -> None:
        self.assertTrue(MANAGER_SCRIPT.exists(), f"missing script: {MANAGER_SCRIPT}")
        self.assertTrue(
            os.access(MANAGER_SCRIPT, os.X_OK),
            f"script is not executable: {MANAGER_SCRIPT}",
        )

        result = subprocess.run(
            ["bash", str(MANAGER_SCRIPT), "dry-run", "2021"],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )

        self.assertIn("scripts/fetch_ldaps.py", result.stdout)
        self.assertIn("--year 2021", result.stdout)
        self.assertIn("--variable-set wind_surface", result.stdout)

    def test_manager_status_prints_configured_progress_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            status_file = Path(tmp_dir) / "progress.md"
            status_file.write_text("# test progress\n", encoding="utf-8")
            result = subprocess.run(
                ["bash", str(MANAGER_SCRIPT), "status"],
                cwd=ROOT,
                check=True,
                text=True,
                capture_output=True,
                env={**os.environ, "LDAPS_STATUS_FILE": str(status_file)},
            )

        self.assertEqual("# test progress\n", result.stdout)

    def test_background_script_supports_dry_run_without_starting_collection(self) -> None:
        self.assertTrue(SCRIPT.exists(), f"missing script: {SCRIPT}")
        self.assertTrue(os.access(SCRIPT, os.X_OK), f"script is not executable: {SCRIPT}")

        result = subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--dry-run",
                "--",
                "--year",
                "2021",
                "--variable-set",
                "wind_surface",
            ],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )

        self.assertIn("nohup", result.stdout)
        self.assertIn("scripts/fetch_ldaps.py", result.stdout)
        self.assertIn("--year 2021", result.stdout)
        self.assertIn("--variable-set wind_surface", result.stdout)
        self.assertIn("logs/ldaps", result.stdout)
        self.assertIn("Retry seconds: 60", result.stdout)
        self.assertNotIn("Temporary failure exit code", result.stdout)

    def test_background_script_passes_retry_seconds_to_collector(self) -> None:
        result = subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--dry-run",
                "--retry-seconds",
                "7",
                "--",
                "--year",
                "2021",
                "--variable-set",
                "wind_surface",
            ],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )

        self.assertIn("KMA_LDAPS_RETRY_SECONDS=7", result.stdout)
        self.assertIn("Retry seconds: 7", result.stdout)

    def test_stop_script_stops_pid_and_removes_pid_file(self) -> None:
        self.assertTrue(STOP_SCRIPT.exists(), f"missing script: {STOP_SCRIPT}")
        self.assertTrue(os.access(STOP_SCRIPT, os.X_OK), f"script is not executable: {STOP_SCRIPT}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            pid_file = Path(tmp_dir) / "fetch_ldaps.pid"
            process = subprocess.Popen(
                [
                    "python3",
                    "-c",
                    "import time; time.sleep(30)",
                    str(ROOT / "scripts" / "fetch_ldaps.py"),
                ]
            )
            pid_file.write_text(f"{process.pid}\n", encoding="utf-8")

            try:
                result = subprocess.run(
                    [
                        "bash",
                        str(STOP_SCRIPT),
                        "--pid-file",
                        str(pid_file),
                        "--timeout-seconds",
                        "3",
                    ],
                    cwd=ROOT,
                    check=True,
                    text=True,
                    capture_output=True,
                )

                process.wait(timeout=3)
                self.assertIn(f"Stopped LDAPS collection with PID {process.pid}", result.stdout)
                self.assertFalse(pid_file.exists())
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=3)

    def test_stop_script_refuses_unexpected_pid_without_removing_pid_file(self) -> None:
        self.assertTrue(STOP_SCRIPT.exists(), f"missing script: {STOP_SCRIPT}")
        self.assertTrue(os.access(STOP_SCRIPT, os.X_OK), f"script is not executable: {STOP_SCRIPT}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            pid_file = Path(tmp_dir) / "fetch_ldaps.pid"
            process = subprocess.Popen(["sleep", "30"])
            pid_file.write_text(f"{process.pid}\n", encoding="utf-8")

            try:
                result = subprocess.run(
                    [
                        "bash",
                        str(STOP_SCRIPT),
                        "--pid-file",
                        str(pid_file),
                        "--timeout-seconds",
                        "1",
                    ],
                    cwd=ROOT,
                    check=False,
                    text=True,
                    capture_output=True,
                )

                self.assertNotEqual(0, result.returncode)
                self.assertIn("does not look like LDAPS collection process", result.stderr)
                self.assertTrue(pid_file.exists())
                self.assertIsNone(process.poll())
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=3)


if __name__ == "__main__":
    unittest.main()
