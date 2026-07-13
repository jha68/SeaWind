#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_PYTHON = Path("/config/workspace/.tools/seawind-lgbm/bin/python")
BACKENDS = ("local-cpu", "colab-cpu", "colab-gpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one SeaWind training command on a selected backend.")
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument(
        "--local-python",
        default=os.environ.get(
            "SEAWIND_LOCAL_PYTHON",
            str(DEFAULT_LOCAL_PYTHON if DEFAULT_LOCAL_PYTHON.exists() else Path(sys.executable)),
        ),
        help="Python executable used by local-cpu and by the local Colab launcher.",
    )
    parser.add_argument("--session", default="seawind-train", help="Colab session name.")
    parser.add_argument("--gpu", default="T4", help="GPU type for colab-gpu.")
    parser.add_argument("--keep", action="store_true", help="Keep a newly created Colab session.")
    parser.add_argument("--force-new", action="store_true", help="Replace an existing Colab session.")
    parser.add_argument("--include-existing-outputs", action="store_true")
    parser.add_argument("--include-reports", action="store_true")
    parser.add_argument("--no-merge-results", action="store_true")
    parser.add_argument("--exec-timeout", type=float, default=7200.0)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Training command after --.")
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("A training command is required after --")
    return args


def local_command(command: list[str], python_executable: str) -> list[str]:
    if command[0] in {"python", "python3"}:
        return [python_executable, *command[1:]]
    return command


def run_local(args: argparse.Namespace) -> int:
    command = local_command(args.command, args.local_python)
    env = os.environ.copy()
    env["SEAWIND_USE_GPU"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    print(f"Backend: local-cpu", flush=True)
    print("+ " + shlex.join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


def run_colab(args: argparse.Namespace) -> int:
    launcher = [args.local_python, str(ROOT / "scripts" / "colab_train.py"), "--session", args.session]
    if args.backend == "colab-gpu":
        launcher.extend(["--gpu", args.gpu])
    if not args.no_merge_results:
        launcher.append("--merge-results")
    if args.keep:
        launcher.append("--keep")
    if args.force_new:
        launcher.append("--force-new")
    if args.include_existing_outputs:
        launcher.append("--include-existing-outputs")
    if args.include_reports:
        launcher.append("--include-reports")
    launcher.extend(["--exec-timeout", str(args.exec_timeout), "--", *args.command])
    print(f"Backend: {args.backend}", flush=True)
    print("+ " + shlex.join(launcher), flush=True)
    return subprocess.run(launcher, cwd=ROOT, check=False).returncode


def main() -> None:
    args = parse_args()
    exit_code = run_local(args) if args.backend == "local-cpu" else run_colab(args)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
