from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_portfolio_package_is_importable_outside_pytest_pythonpath() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import seawind_data, seawind_portfolio; "
                "print(seawind_data.__name__, seawind_portfolio.__name__)"
            ),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "seawind_data seawind_portfolio"
