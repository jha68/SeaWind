from __future__ import annotations

import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRACKED_LIMIT_BYTES = 150 * 1024 * 1024


def tracked_paths() -> list[str]:
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [item for item in output.decode().split("\0") if item]


def tracked_payload_bytes() -> int:
    return sum((ROOT / path).stat().st_size for path in tracked_paths())


class RepositoryArtifactPolicyTests(unittest.TestCase):
    def test_model_directories_are_not_tracked(self) -> None:
        offenders = [path for path in tracked_paths() if path.startswith("open/") and "_models/" in path]
        self.assertEqual(offenders, [])

    def test_tracked_payload_fits_deployment_budget(self) -> None:
        self.assertLessEqual(tracked_payload_bytes(), TRACKED_LIMIT_BYTES)
