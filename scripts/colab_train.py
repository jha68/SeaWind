#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
import textwrap
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = ROOT / ".colab"
REMOTE_ROOT = "/content"
REMOTE_ARCHIVE = f"{REMOTE_ROOT}/seawind_payload.tar.gz"
REMOTE_RESULT_ARCHIVE = f"{REMOTE_ROOT}/seawind_results.tar.gz"
DEFAULT_COMMAND = ["python", "train_gbdt_candidates_v2.py", "--candidates", "minimal"]
TRAINING_PACKAGES = [
    "lightgbm",
    "catboost",
    "xgboost",
    "scikit-learn",
    "joblib",
    "openpyxl",
]
REQUIRED_INPUTS = [
    Path("open/train/gfs_train.csv"),
    Path("open/train/ldaps_train.csv"),
    Path("open/train/scada_vestas_train.csv"),
    Path("open/train/scada_unison_train.csv"),
    Path("open/train/train_labels.csv"),
    Path("open/test/gfs_test.csv"),
    Path("open/test/ldaps_test.csv"),
    Path("open/sample_submission.csv"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SeaWind training on a Google Colab CLI runtime."
    )
    parser.add_argument("--session", default="seawind-train", help="Colab session name.")
    parser.add_argument("--gpu", help="GPU type for a new session, for example T4, L4, A100, or H100.")
    parser.add_argument("--tpu", help="TPU type for a new session.")
    parser.add_argument("--keep", action="store_true", help="Keep a session created by this script after the run.")
    parser.add_argument(
        "--force-new",
        action="store_true",
        help="Stop any existing session with the same name before creating a fresh runtime.",
    )
    parser.add_argument(
        "--include-existing-outputs",
        action="store_true",
        help="Include existing open/*_models and open/*_submit.csv files in the payload.",
    )
    parser.add_argument(
        "--include-reports",
        action="store_true",
        help="Include the current reports/ directory in the payload.",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=COLAB_DIR / "results",
        help="Local directory for downloaded result archives.",
    )
    parser.add_argument(
        "--merge-results",
        action="store_true",
        help="Extract downloaded results into the repository root instead of a timestamped result directory.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Leave the result archive on the Colab VM and skip local download.",
    )
    parser.add_argument(
        "--upload-chunk-mb",
        type=int,
        default=40,
        help="Split payload uploads into chunks of this size in MiB. Use 0 to disable chunking.",
    )
    parser.add_argument(
        "--exec-timeout",
        type=float,
        default=7200.0,
        help="Timeout in seconds for colab exec. Training jobs need a much larger value than the CLI default.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Training command after --. Defaults to: python train_gbdt_candidates_v2.py --candidates minimal",
    )
    args = parser.parse_args()
    if args.gpu and args.tpu:
        parser.error("--gpu and --tpu are mutually exclusive.")
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        args.command = DEFAULT_COMMAND
    return args


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+ " + shlex.join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=check, text=True)


def ensure_colab_cli() -> None:
    if shutil.which("colab"):
        return
    raise SystemExit(
        "colab command not found. Install Google Colab CLI first, for example: "
        "python -m pip install google-colab-cli"
    )


def ensure_required_inputs() -> None:
    missing = [str(path) for path in REQUIRED_INPUTS if not (ROOT / path).exists()]
    if missing:
        joined = "\n  - ".join(missing)
        raise SystemExit(f"Missing required training inputs:\n  - {joined}")


def should_exclude(path: Path) -> bool:
    excluded_names = {
        ".git",
        ".colab",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
    }
    return any(part in excluded_names for part in path.parts)


def add_path(tar: tarfile.TarFile, path: Path, arcname: Path) -> None:
    if not path.exists() or should_exclude(path.relative_to(ROOT)):
        return
    if path.is_file():
        tar.add(path, arcname=str(arcname))
        return
    for child in sorted(path.rglob("*")):
        rel = child.relative_to(ROOT)
        if should_exclude(rel):
            continue
        tar.add(child, arcname=str(Path("SeaWind") / rel))


def create_payload(args: argparse.Namespace) -> Path:
    ensure_required_inputs()
    payload_dir = COLAB_DIR / "payloads"
    payload_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = payload_dir / f"seawind_payload_{stamp}.tar.gz"

    with tarfile.open(payload, "w:gz") as tar:
        for file_path in sorted(ROOT.glob("*.py")):
            add_path(tar, file_path, Path("SeaWind") / file_path.name)
        for name in ["pyproject.toml", "README.md", "nixpacks.toml"]:
            add_path(tar, ROOT / name, Path("SeaWind") / name)
        for name in ["src", "scripts", "config", "docs"]:
            add_path(tar, ROOT / name, Path("SeaWind") / name)

        for rel in REQUIRED_INPUTS:
            add_path(tar, ROOT / rel, Path("SeaWind") / rel)
        for rel in [Path("open/info.xlsx"), Path("open/data_description.md")]:
            add_path(tar, ROOT / rel, Path("SeaWind") / rel)

        if args.include_existing_outputs:
            for path in sorted((ROOT / "open").glob("*_submit.csv")):
                add_path(tar, path, Path("SeaWind") / path.relative_to(ROOT))
            for path in sorted((ROOT / "open").glob("*_models")):
                add_path(tar, path, Path("SeaWind") / path.relative_to(ROOT))
        if args.include_reports:
            add_path(tar, ROOT / "reports", Path("SeaWind") / "reports")

    print(f"Created payload: {payload}", flush=True)
    return payload


def remote_runner_code(config: dict[str, object]) -> str:
    encoded_config = json.dumps(config, ensure_ascii=False)
    return textwrap.dedent(
        f"""
        from __future__ import annotations

        import json
        import os
        import shlex
        import shutil
        import subprocess
        import sys
        import tarfile
        from pathlib import Path


        CONFIG = json.loads({encoded_config!r})


        def run(cmd, *, cwd=None, env=None, check=True):
            print("+ " + shlex.join([str(item) for item in cmd]), flush=True)
            return subprocess.run(cmd, cwd=cwd, env=env, check=check)


        def add_tree(tar, path, arcname):
            if not path.exists():
                return
            if path.is_file():
                tar.add(path, arcname=str(arcname))
                return
            for child in sorted(path.rglob("*")):
                if "__pycache__" in child.parts or ".ipynb_checkpoints" in child.parts:
                    continue
                tar.add(child, arcname=str(arcname / child.relative_to(path)))


        def build_result_archive(workdir, archive_path):
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive_path, "w:gz") as tar:
                add_tree(tar, workdir / "reports", Path("reports"))
                open_dir = workdir / "open"
                for path in sorted(open_dir.glob("*_submit.csv")):
                    tar.add(path, arcname=str(Path("open") / path.name))
                for path in sorted(open_dir.glob("*_models")):
                    add_tree(tar, path, Path("open") / path.name)
            print(f"Created result archive: {{archive_path}}", flush=True)


        def main():
            remote_root = Path(CONFIG["remote_root"])
            archive_path = Path(CONFIG["remote_archive"])
            payload_parts = [Path(path) for path in CONFIG.get("payload_parts", [])]
            if payload_parts:
                print(f"Reconstructing payload from {{len(payload_parts)}} chunks", flush=True)
                with archive_path.open("wb") as output:
                    for part in payload_parts:
                        with part.open("rb") as source:
                            shutil.copyfileobj(source, output)
            workdir = remote_root / "SeaWind"
            if workdir.exists():
                shutil.rmtree(workdir)
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(remote_root)

            print(f"Remote workdir: {{workdir}}", flush=True)
            print(f"Python: {{sys.version}}", flush=True)
            if shutil.which("nvidia-smi"):
                run(["nvidia-smi"], check=False)

            run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
            run([sys.executable, "-m", "pip", "install", "-e", ".", *CONFIG["packages"]], cwd=workdir)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if CONFIG["use_gpu"]:
                env["SEAWIND_USE_GPU"] = "1"
            run(CONFIG["command"], cwd=workdir, env=env)
            build_result_archive(workdir, Path(CONFIG["remote_result_archive"]))


        main()
        """
    ).lstrip()


def split_payload(payload: Path, chunk_mb: int) -> list[Path]:
    if chunk_mb <= 0:
        return [payload]
    chunk_size = chunk_mb * 1024 * 1024
    if payload.stat().st_size <= chunk_size:
        return [payload]

    chunk_dir = payload.parent / f"{payload.stem}_chunks"
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    parts: list[Path] = []
    with payload.open("rb") as source:
        index = 0
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            part = chunk_dir / f"{payload.name}.part{index:03d}"
            part.write_bytes(chunk)
            parts.append(part)
            index += 1

    print(f"Split payload into {len(parts)} chunks under: {chunk_dir}", flush=True)
    return parts


def write_remote_runner(args: argparse.Namespace, remote_payload_parts: list[str]) -> Path:
    runner_dir = COLAB_DIR / "runners"
    runner_dir.mkdir(parents=True, exist_ok=True)
    runner = runner_dir / f"remote_runner_{args.session}_{int(time.time())}.py"
    config = {
        "remote_root": REMOTE_ROOT,
        "remote_archive": REMOTE_ARCHIVE,
        "payload_parts": remote_payload_parts,
        "remote_result_archive": REMOTE_RESULT_ARCHIVE,
        "packages": TRAINING_PACKAGES,
        "command": args.command,
        "use_gpu": bool(args.gpu),
    }
    runner.write_text(remote_runner_code(config), encoding="utf-8")
    return runner


def session_active(session: str) -> bool:
    cmd = ["colab", "status", "-s", session]
    print("+ " + shlex.join(cmd), flush=True)
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.stdout:
        print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", flush=True)
    output = f"{result.stdout}\n{result.stderr}".lower()
    return result.returncode == 0 and "session" in output and "not found" not in output


def start_session(args: argparse.Namespace) -> bool:
    if args.force_new:
        run(["colab", "stop", "-s", args.session], check=False)
    elif session_active(args.session):
        print(f"Reusing active Colab session: {args.session}", flush=True)
        return False

    cmd = ["colab", "new", "-s", args.session]
    if args.gpu:
        cmd.extend(["--gpu", args.gpu])
    if args.tpu:
        cmd.extend(["--tpu", args.tpu])
    run(cmd)
    return True


def safe_extract(archive_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not target.is_relative_to(dest_root):
                raise RuntimeError(f"Unsafe archive member: {member.name}")
        tar.extractall(dest)


def download_results(args: argparse.Namespace) -> None:
    args.result_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    archive_path = args.result_dir / f"{args.session}_{stamp}_results.tar.gz"
    run(["colab", "download", "-s", args.session, REMOTE_RESULT_ARCHIVE, str(archive_path)])
    if args.merge_results:
        safe_extract(archive_path, ROOT)
        from report_results import build_dashboard

        build_dashboard()
        print(f"Merged results into: {ROOT}", flush=True)
    else:
        extract_dir = args.result_dir / f"{args.session}_{stamp}"
        safe_extract(archive_path, extract_dir)
        print(f"Extracted results to: {extract_dir}", flush=True)


def main() -> None:
    args = parse_args()
    ensure_colab_cli()
    payload = create_payload(args)
    payload_parts = split_payload(payload, args.upload_chunk_mb)
    if len(payload_parts) == 1 and payload_parts[0] == payload:
        remote_payload_parts: list[str] = []
    else:
        remote_payload_parts = [
            f"{REMOTE_ROOT}/{part.name}"
            for part in payload_parts
        ]
    runner = write_remote_runner(args, remote_payload_parts)
    created_session = False
    exec_failed = False
    downloaded = False
    try:
        created_session = start_session(args)
        if remote_payload_parts:
            for local_part, remote_part in zip(payload_parts, remote_payload_parts):
                run(["colab", "upload", "-s", args.session, str(local_part), remote_part])
        else:
            run(["colab", "upload", "-s", args.session, str(payload), REMOTE_ARCHIVE])
        try:
            run([
                "colab",
                "exec",
                "-s",
                args.session,
                "-f",
                str(runner),
                "--timeout",
                str(args.exec_timeout),
            ])
        except subprocess.CalledProcessError:
            exec_failed = True
            if args.skip_download:
                raise
            print("colab exec failed; attempting to download any result archive before stopping.", flush=True)
            download_results(args)
            downloaded = True
            raise
        if not args.skip_download:
            download_results(args)
            downloaded = True
    finally:
        if created_session and not args.keep and (not exec_failed or downloaded):
            run(["colab", "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
