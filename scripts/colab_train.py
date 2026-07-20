#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
COLAB_DIR = ROOT / ".colab"
REMOTE_ROOT = "/content"
REMOTE_ARCHIVE = f"{REMOTE_ROOT}/seawind_payload.tar.gz"
REMOTE_RESULT_ARCHIVE = f"{REMOTE_ROOT}/seawind_results.tar.gz"
REMOTE_RESULT_CHUNK_DIR = f"{REMOTE_ROOT}/seawind_result_chunks"
REMOTE_RESULT_MANIFEST = f"{REMOTE_ROOT}/seawind_result_chunks_manifest.json"
RESULT_CHUNK_MB = 20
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
V7_REQUIRED_INPUTS = [
    Path("data/processed/api_checks/external_data"),
    Path(
        "open/lgb_spatial_l1_mixed_a225_b025_v3_models/candidate_config.json"
    ),
    Path(
        "open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv"
    ),
    Path("reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv"),
    Path("reports/analysis_runs/gbdt_v7_external_source_selection.csv"),
]
G3A_REQUIRED_INPUTS = [
    Path("configs/gbdt_g3_version_a_catalog.json"),
    Path("configs/gbdt_v6_external_data_contract.json"),
    Path("reports/analysis_runs/gbdt_v6_external_source_audit.csv"),
    Path("open/cat_g3_genw_a275_v3_models/candidate_config.json"),
    Path("open/cat_g3_genw_a275_v3_models/feature_schema.csv"),
    Path("open/cat_g3_genw_a275_v3_models/oof_predictions.csv"),
    Path("open/xgb_g3_genw_a275_v3_models/candidate_config.json"),
    Path("open/xgb_g3_genw_a275_v3_models/feature_schema.csv"),
    Path("open/xgb_g3_genw_a275_v3_models/oof_predictions.csv"),
]
G3A_OPTIONAL_INPUTS = [
    Path("reports/analysis_runs/gbdt_g3_version_a_replay_metrics.csv"),
]
G3A_PHASE_ALIASES = {
    "g3a-lgb-replay": "lgb-replay",
    "g3a-lgb-atomic": "lgb-atomic",
    "g3a-lgb-packages": "lgb-packages",
    "g3a-lgb-interaction": "lgb-interaction",
    "g3a-family-transfer": "family-transfer",
    "g3a-confirm": "confirm",
}
V9_PHASE_COMMANDS = {
    "v9-phase0": [
        "python",
        "audit_gbdt_v9_sources.py",
        "--root",
        ".",
        "--write-config",
        "configs/gbdt_v9_feature_manifest.json",
        "--report-dir",
        "reports/analysis_runs",
    ],
    "v9-controls": [
        "python",
        "train_gbdt_v9.py",
        "--candidates",
        "C0",
        "C1",
        "--folds",
        "F1",
        "--output-root",
        "reports/artifacts",
    ],
    "v9-source": [
        "python",
        "train_gbdt_v9.py",
        "--candidates",
        "C2",
        "C3",
        "C4",
        "--folds",
        "F1",
        "--surface-control-from",
        "reports/analysis_runs/gbdt_v9_surface_decision.json",
        "--output-root",
        "reports/artifacts",
    ],
    "v9-interaction": [
        "python",
        "train_gbdt_v9.py",
        "--candidates",
        "C5",
        "--folds",
        "F1",
        "--surface-control-from",
        "reports/analysis_runs/gbdt_v9_surface_decision.json",
        "--output-root",
        "reports/artifacts",
    ],
    "v9-mos": [
        "python",
        "mos_gbdt_v9.py",
        "--forward-selection",
        "reports/analysis_runs/gbdt_v9_forward_selection.json",
        "--surface-control-from",
        "reports/analysis_runs/gbdt_v9_surface_decision.json",
        "--fold",
        "F3",
        "--output-root",
        "reports/artifacts/gbdt_v9_c6_mos",
    ],
    "v9-compose": [
        "python",
        "compose_gbdt_v9.py",
        "--selection",
        "reports/analysis_runs/gbdt_v9_forward_selection.json",
        "--report-dir",
        "reports/analysis_runs",
    ],
    "v9-confirmation": [
        "python",
        "confirm_gbdt_v9.py",
        "--seed",
        "20260719",
        "--report-dir",
        "reports/analysis_runs",
    ],
    "v9-closeout": [
        "python",
        "closeout_gbdt_v9.py",
        "--report-dir",
        "reports/analysis_runs",
    ],
}
V8_RESIDUAL_CONTRACT_SHA256 = (
    "84e716f29a90673df70386a0b2b4cc58742a60438c28fe1ccdea84534d1f5d9f"
)
V8_CANDIDATE_CATALOG_SHA256 = (
    "2bb6a6427b88e1335db02201677d97c17f2230c60dc32d205830232f425dd98c"
)
V8_RESIDUAL_REQUIRED_INPUTS = [
    Path("configs/gbdt_v8_residual_contract.json"),
    Path("configs/gbdt_v8_hard_row_contract.json"),
    Path("configs/gbdt_v8_external_candidate_catalog.json"),
    Path("reports/analysis_runs/gbdt_v8_integrity_audit.json"),
    Path("reports/artifacts/gbdt_weighted_ensemble_v3/oof_predictions.csv"),
    Path("open/cat_g3_genw_a275_v3_models/oof_predictions.csv"),
    Path("open/xgb_g3_genw_a275_v3_models/oof_predictions.csv"),
    Path("open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv"),
    Path(
        "reports/artifacts/g3a_lgb_native_replay/models/"
        "feature_schema_kpx_group_3.csv"
    ),
    Path("reports/artifacts/g3a_lgb_both_ecmwf_det/feature_lineage.csv"),
    Path("reports/artifacts/g3a_lgb_both_ecmwf_det_enfo/feature_lineage.csv"),
]


def expand_command_alias(command: list[str]) -> list[str]:
    if command and command[0] in V9_PHASE_COMMANDS:
        if len(command) != 1:
            raise ValueError(
                "V9 Colab phase aliases do not accept trailing arguments; "
                "use an explicit Python command for a different bounded stage."
            )
        return list(V9_PHASE_COMMANDS[command[0]])
    if command and command[0] == "v8-residual-pairs":
        if len(command) != 1:
            raise ValueError(
                "V8 residual Colab alias does not accept trailing arguments."
            )
        return [
            "python",
            "train_gbdt_v8_residual_pairs.py",
            "--root",
            ".",
            "--survivors",
            "reports/analysis_runs/gbdt_v8_integrity_audit.json",
            "--residual-contract-sha256",
            V8_RESIDUAL_CONTRACT_SHA256,
            "--candidate-catalog-sha256",
            V8_CANDIDATE_CATALOG_SHA256,
        ]
    if not command or command[0] not in G3A_PHASE_ALIASES:
        return command
    if len(command) != 1:
        raise ValueError(
            "G3 Version A Colab phase aliases do not accept trailing arguments; "
            "pass the explicit Python command when run filtering is required."
        )
    return [
        "python",
        "train_g3_external_version_a.py",
        "--phase",
        G3A_PHASE_ALIASES[command[0]],
        "--catalog",
        "configs/gbdt_g3_version_a_catalog.json",
    ]


def validate_v9_phase_transfer(
    alias: str,
    *,
    include_reports: bool,
    merge_results: bool,
    skip_download: bool = False,
) -> None:
    """Require the report round trip that makes every bounded V9 phase usable."""

    if alias not in V9_PHASE_COMMANDS:
        return
    if not include_reports:
        raise ValueError(
            f"{alias} requires --include-reports so its frozen inputs are uploaded"
        )
    if not merge_results:
        raise ValueError(
            f"{alias} requires --merge-results so its outputs feed the next phase"
        )
    if skip_download:
        raise ValueError(f"{alias} cannot be used with --skip-download")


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
    alias = args.command[0]
    try:
        validate_v9_phase_transfer(
            alias,
            include_reports=args.include_reports,
            merge_results=args.merge_results,
            skip_download=args.skip_download,
        )
    except ValueError as error:
        parser.error(str(error))
    args.command = expand_command_alias(list(args.command))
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


def _is_v8_residual_command(command: object) -> bool:
    return bool(
        isinstance(command, list)
        and len(command) >= 2
        and command[1] == "train_gbdt_v8_residual_pairs.py"
    )


def ensure_v8_residual_catalog_clean() -> None:
    from train_gbdt_v8_residual_pairs import verify_residual_execution_contract

    verify_residual_execution_contract(
        ROOT,
        V8_RESIDUAL_CONTRACT_SHA256,
        V8_CANDIDATE_CATALOG_SHA256,
    )
    command = [
        "git",
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "configs/gbdt_v8_residual_contract.json",
        "configs/gbdt_v8_external_candidate_catalog.json",
        "reports/analysis_runs/gbdt_v8_integrity_audit.json",
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError("unable to verify frozen V8 residual catalog cleanliness")
    if result.stdout.strip():
        raise ValueError("V8 residual catalog is dirty; refusing Colab training")


def ensure_required_inputs(extra_required: list[Path] | None = None) -> None:
    extra_required = extra_required or []
    missing = [
        str(path)
        for path in [
            *REQUIRED_INPUTS,
            *V7_REQUIRED_INPUTS,
            *G3A_REQUIRED_INPUTS,
            *extra_required,
        ]
        if not (ROOT / path).exists()
    ]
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
    if any(part in excluded_names for part in path.parts):
        return True
    return any(_is_open_meteo_part(part) for part in path.parts)


def _is_open_meteo_part(part: str) -> bool:
    normalized = part.lower().replace("-", "_").replace(" ", "_")
    return "open_meteo" in normalized or "openmeteo" in normalized


def source_is_open_meteo(path: Path) -> bool:
    """Reject forbidden data even when a safe-looking symlink points to it."""

    try:
        resolved = path.resolve(strict=True)
    except OSError:
        resolved = path
    return any(_is_open_meteo_part(part) for part in resolved.parts)


def add_path(tar: tarfile.TarFile, path: Path, arcname: Path) -> None:
    if (
        not path.exists()
        or should_exclude(path.relative_to(ROOT))
        or source_is_open_meteo(path)
    ):
        return
    if path.is_file():
        tar.add(path, arcname=str(arcname), recursive=False)
        return
    for child in sorted(path.rglob("*")):
        rel = child.relative_to(ROOT)
        if should_exclude(rel) or source_is_open_meteo(child):
            continue
        tar.add(
            child,
            arcname=str(Path("SeaWind") / rel),
            recursive=False,
        )


def create_payload(args: argparse.Namespace) -> Path:
    v8_inputs = (
        V8_RESIDUAL_REQUIRED_INPUTS
        if _is_v8_residual_command(getattr(args, "command", None))
        else []
    )
    ensure_required_inputs(v8_inputs)
    payload_dir = COLAB_DIR / "payloads"
    payload_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    payload = payload_dir / f"seawind_payload_{stamp}.tar.gz"

    with tarfile.open(payload, "w:gz", dereference=True) as tar:
        for file_path in sorted(ROOT.glob("*.py")):
            add_path(tar, file_path, Path("SeaWind") / file_path.name)
        for name in ["pyproject.toml", "README.md", "nixpacks.toml"]:
            add_path(tar, ROOT / name, Path("SeaWind") / name)
        for name in ["src", "scripts", "config", "configs", "docs"]:
            add_path(tar, ROOT / name, Path("SeaWind") / name)

        for rel in REQUIRED_INPUTS:
            add_path(tar, ROOT / rel, Path("SeaWind") / rel)
        for rel in V7_REQUIRED_INPUTS:
            add_path(tar, ROOT / rel, Path("SeaWind") / rel)
        for rel in G3A_REQUIRED_INPUTS:
            add_path(tar, ROOT / rel, Path("SeaWind") / rel)
        for rel in G3A_OPTIONAL_INPUTS:
            if (ROOT / rel).exists():
                add_path(tar, ROOT / rel, Path("SeaWind") / rel)
        for rel in v8_inputs:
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

        import hashlib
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


        def result_files(workdir):
            candidates = []
            reports_dir = workdir / "reports"
            if reports_dir.exists():
                candidates.extend(reports_dir.rglob("*"))
            configs_dir = workdir / "configs"
            if configs_dir.exists():
                candidates.extend(configs_dir.glob("gbdt_v7*.json"))
                candidates.extend(configs_dir.glob("gbdt_g3_version_a*.json"))
                candidates.extend(configs_dir.glob("gbdt_v9*.json"))
            open_dir = workdir / "open"
            if open_dir.exists():
                candidates.extend(open_dir.glob("*_submit.csv"))
                for model_dir in sorted(open_dir.glob("*_models")):
                    candidates.extend(model_dir.rglob("*"))
            return sorted({{
                path
                for path in candidates
                if path.is_file()
                and "__pycache__" not in path.parts
                and ".ipynb_checkpoints" not in path.parts
            }})


        def file_sha256(path):
            digest = hashlib.sha256()
            with path.open("rb") as source:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
            return digest.hexdigest()


        def snapshot_result_files(workdir):
            return {{
                str(path.relative_to(workdir)): file_sha256(path)
                for path in result_files(workdir)
            }}


        def build_result_archive(workdir, archive_path, baseline=None):
            baseline = baseline or {{}}
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive_path, "w:gz") as tar:
                for path in result_files(workdir):
                    relative = path.relative_to(workdir)
                    if baseline.get(str(relative)) == file_sha256(path):
                        continue
                    tar.add(path, arcname=str(relative), recursive=False)
            print(f"Created result archive: {{archive_path}}", flush=True)


        def split_result_archive(archive_path):
            chunk_dir = Path(CONFIG["remote_result_chunk_dir"])
            if chunk_dir.exists():
                shutil.rmtree(chunk_dir)
            chunk_dir.mkdir(parents=True, exist_ok=True)
            chunk_size = int(CONFIG["result_chunk_mb"]) * 1024 * 1024
            parts = []
            with archive_path.open("rb") as source:
                index = 0
                while True:
                    chunk = source.read(chunk_size)
                    if not chunk:
                        break
                    part = chunk_dir / f"{{archive_path.name}}.part{{index:03d}}"
                    part.write_bytes(chunk)
                    parts.append({{
                        "name": part.name,
                        "path": str(part),
                        "size": part.stat().st_size,
                        "sha256": file_sha256(part),
                    }})
                    index += 1
            manifest = {{
                "archive_name": archive_path.name,
                "archive_size": archive_path.stat().st_size,
                "archive_sha256": file_sha256(archive_path),
                "chunk_dir": str(chunk_dir),
                "parts": parts,
            }}
            manifest_path = Path(CONFIG["remote_result_manifest"])
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(
                f"Created result chunks: {{len(parts)}} files under {{chunk_dir}}; "
                f"manifest={{manifest_path}}",
                flush=True,
            )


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
            result_baseline = snapshot_result_files(workdir)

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
            result_archive = Path(CONFIG["remote_result_archive"])
            build_result_archive(workdir, result_archive, result_baseline)
            split_result_archive(result_archive)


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
        "remote_result_chunk_dir": REMOTE_RESULT_CHUNK_DIR,
        "remote_result_manifest": REMOTE_RESULT_MANIFEST,
        "result_chunk_mb": RESULT_CHUNK_MB,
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
    return (
        result.returncode == 0
        and "not found" not in output
        and "appears to be lost" not in output
    )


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download_with_candidates(
    session: str,
    remote_candidates: list[str],
    local_path: Path,
    *,
    attempts: int = 3,
) -> None:
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(1, attempts + 1):
        for remote_path in remote_candidates:
            try:
                run(["colab", "download", "-s", session, remote_path, str(local_path)])
                return
            except subprocess.CalledProcessError as exc:
                last_error = exc
        if attempt < attempts:
            print(f"Download attempt {attempt} failed; retrying shortly.", flush=True)
            time.sleep(5)
    if last_error is not None:
        raise last_error
    raise RuntimeError("No remote download candidates were provided.")


def download_chunked_results(args: argparse.Namespace, archive_path: Path) -> None:
    manifest_path = archive_path.with_suffix(archive_path.suffix + ".manifest.json")
    manifest_candidates = [
        REMOTE_RESULT_MANIFEST,
        Path(REMOTE_RESULT_MANIFEST).name,
        str(Path(REMOTE_RESULT_MANIFEST).relative_to(REMOTE_ROOT)),
    ]
    download_with_candidates(args.session, manifest_candidates, manifest_path, attempts=5)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parts = manifest.get("parts", [])
    if not parts:
        raise RuntimeError("Remote result chunk manifest has no parts.")

    chunk_dir = archive_path.parent / f"{archive_path.stem}_chunks"
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    local_parts: list[Path] = []
    for part in parts:
        name = str(part["name"])
        remote_path = str(part["path"])
        local_part = chunk_dir / name
        remote_candidates = [
            remote_path,
            name,
            str(Path(remote_path).relative_to(REMOTE_ROOT)),
        ]
        download_with_candidates(args.session, remote_candidates, local_part, attempts=5)
        expected_size = int(part["size"])
        if local_part.stat().st_size != expected_size:
            raise RuntimeError(
                f"Downloaded chunk size mismatch for {name}: "
                f"{local_part.stat().st_size} != {expected_size}"
            )
        expected_sha = str(part.get("sha256", ""))
        if expected_sha and sha256_file(local_part) != expected_sha:
            raise RuntimeError(f"Downloaded chunk checksum mismatch for {name}")
        local_parts.append(local_part)

    with archive_path.open("wb") as output:
        for part in local_parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output)

    if archive_path.stat().st_size != int(manifest["archive_size"]):
        raise RuntimeError(
            f"Reassembled archive size mismatch: "
            f"{archive_path.stat().st_size} != {manifest['archive_size']}"
        )
    expected_archive_sha = str(manifest.get("archive_sha256", ""))
    if expected_archive_sha and sha256_file(archive_path) != expected_archive_sha:
        raise RuntimeError("Reassembled archive checksum mismatch.")


def download_results(args: argparse.Namespace) -> None:
    args.result_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    archive_path = args.result_dir / f"{args.session}_{stamp}_results.tar.gz"
    remote_candidates = [
        REMOTE_RESULT_ARCHIVE,
        Path(REMOTE_RESULT_ARCHIVE).name,
        str(Path(REMOTE_RESULT_ARCHIVE).relative_to(REMOTE_ROOT)),
    ]
    try:
        download_with_candidates(args.session, remote_candidates, archive_path, attempts=5)
    except subprocess.CalledProcessError:
        print("Whole result archive download failed; trying chunked download.", flush=True)
        download_chunked_results(args, archive_path)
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
    if _is_v8_residual_command(args.command):
        ensure_v8_residual_catalog_clean()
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
    download_failed = False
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
            try:
                download_results(args)
                downloaded = True
            except subprocess.CalledProcessError:
                download_failed = True
                print(
                    "Result download failed. Keeping the Colab session alive for manual recovery.",
                    flush=True,
                )
                raise
    finally:
        if created_session and not args.keep and not download_failed and (downloaded or args.skip_download):
            run(["colab", "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
