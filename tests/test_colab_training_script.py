from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_colab_launcher_makes_repository_modules_importable(monkeypatch) -> None:
    script = ROOT / "scripts" / "colab_train.py"
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != str(ROOT)])
    spec = importlib.util.spec_from_file_location("seawind_colab_train", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert str(ROOT) in module.sys.path
