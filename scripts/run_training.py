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
BACKENDS = ("local-cpu",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one SeaWind training command on local CPU.")
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument(
        "--local-python",
        default=os.environ.get(
            "SEAWIND_LOCAL_PYTHON",
            str(DEFAULT_LOCAL_PYTHON if DEFAULT_LOCAL_PYTHON.exists() else Path(sys.executable)),
        ),
        help="Python executable used by local-cpu.",
    )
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


def main() -> None:
    args = parse_args()
    raise SystemExit(run_local(args))


if __name__ == "__main__":
    main()
