#!/usr/bin/env python3
"""Local command-line interface for the BARAM GPU runner."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
import uuid

if __package__ in {None, ""}:
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "scripts" / "gpu").is_dir():
        sys.path.insert(0, str(package_root))

from scripts.gpu.baram_contract import (
    BaramConfig,
    load_baram_config,
    safe_relative_path,
    validate_run_id,
)
from scripts.gpu.baram_remote import RemoteClient, RsyncTransport, TarScpTransport
from scripts.gpu.baram_source import (
    NO_GIT_COMMIT,
    build_source_identity,
    source_manifest_payload,
)
from scripts.gpu.remote_state import (
    MAX_ARTIFACT_BYTES,
    MAX_DEFAULT_ARTIFACT_BYTES,
    RunRequest,
)


DEFAULT_ENV_PATH = Path("/config/gpu/baram.env")
REMOTE_CANDIDATES = (
    "/home/work/baram2026",
    "/home/work/261b0654-b88c-416a-ba5a-a0fc8229e820",
)
LOG_CHUNK_BYTES = 262144


def _json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _print_result(value: object, *, as_json: bool = False) -> None:
    if as_json or not isinstance(value, Mapping):
        print(_json(value))
        return
    print(_json(value))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("BARAM_GPU_ENV", str(DEFAULT_ENV_PATH))),
        help="literal BARAM env file (never sourced as shell code)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    bootstrap = commands.add_parser("bootstrap")
    mode = bootstrap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory-only", action="store_true")
    mode.add_argument("--init", action="store_true")

    check = commands.add_parser("check")
    check.add_argument("--json", action="store_true")

    push = commands.add_parser("push")
    push.add_argument("--dry-run", action="store_true")

    run = commands.add_parser("run")
    run.add_argument("--run-id")
    run.add_argument("--env", action="append", default=[])
    run.add_argument("argv", nargs=argparse.REMAINDER)

    status = commands.add_parser("status")
    status.add_argument("run_id")
    status.add_argument("--json", action="store_true")
    status.add_argument("--wait", action="store_true")
    status.add_argument("--timeout", type=float, default=300.0)

    log = commands.add_parser("log")
    log.add_argument("run_id")
    log.add_argument("--follow", action="store_true")
    log.add_argument("--lines", type=int, default=50)

    pull = commands.add_parser("pull")
    pull.add_argument("run_id")
    pull.add_argument("--full", action="store_true")
    pull.add_argument("--confirm", action="store_true")

    listing = commands.add_parser("list")
    listing.add_argument("--json", action="store_true")

    reconcile = commands.add_parser("reconcile")
    reconcile.add_argument("run_id")

    unlock = commands.add_parser("unlock")
    unlock.add_argument("--stale", action="store_true", required=True)
    unlock.add_argument("run_id")
    return parser


def _load_config(args: argparse.Namespace, injected: BaramConfig | None) -> BaramConfig:
    if injected is not None:
        return injected
    require_base = not (
        args.command == "bootstrap" and bool(args.inventory_only)
    )
    return load_baram_config(args.config, require_remote_base=require_base)


def _remote_probe(client: RemoteClient, config: BaramConfig) -> dict[str, object]:
    return client.bootstrap(
        "probe",
        {"team_user": config.team_user, "candidates": list(REMOTE_CANDIDATES)},
    )


def _local_check(config: BaramConfig, client: RemoteClient) -> dict[str, object]:
    key = Path("/config/.ssh/id_container")
    metadata = key.stat(follow_symlinks=False)
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("SSH identity must be a regular file")
    if stat.S_IMODE(metadata.st_mode) != 0o600:
        raise ValueError("SSH identity mode must be 0600")
    probe = _remote_probe(client, config)
    approved = config.remote_base.as_posix() if config.remote_base else None
    if approved is not None:
        records = probe.get("candidates")
        if not isinstance(records, list) or not any(
            isinstance(record, dict)
            and record.get("realpath") == approved
            and record.get("is_dir") is True
            for record in records
        ):
            raise ValueError("approved REMOTE_BASE is absent from the read-only probe")
    return {
        "status": "OK",
        "team_user": config.team_user,
        "remote_host": config.remote_host,
        "remote_base": approved,
        "local": {
            "ssh": shutil.which("ssh") is not None,
            "scp": shutil.which("scp") is not None,
            "rsync": shutil.which("rsync") is not None,
            "identity_mode": "0600",
        },
        "remote": probe,
    }


def _parse_env(values: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise ValueError("--env must be literal KEY=VALUE")
        key, value = item.split("=", 1)
        if key in result:
            raise ValueError(f"duplicate environment key: {key}")
        result[key] = value
    return result


def _generated_run_id(team_user: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{team_user}_{timestamp}_{uuid.uuid4().hex[:8]}"


def _push(
    args: argparse.Namespace,
    config: BaramConfig,
    client: RemoteClient,
    local_root: Path,
) -> int:
    ignore = local_root / "scripts/gpu/.gpuignore"
    identity = build_source_identity(local_root, ignore)
    summary = source_manifest_payload(identity)
    public_summary = {
        key: summary[key]
        for key in ("source_id", "commit_id", "entry_count", "total_bytes")
    }
    print(_json(public_summary))
    if identity.commit_id == NO_GIT_COMMIT:
        raise ValueError("push refuses a non-Git zero commit identity")
    if args.dry_run:
        return 0
    if client.current_source_id() == identity.source_id:
        print(_json({"status": "ALREADY_PRESENT", "source_id": identity.source_id}))
        return 0

    staging_name = f".staging-{uuid.uuid4().hex}"
    remote_staging = config.remote_user_root / "releases" / staging_name
    capabilities = client.control({"action": "probe"})
    tools = capabilities.get("tools")
    remote_rsync = isinstance(tools, dict) and tools.get("rsync") is True
    remote_tar = isinstance(tools, dict) and tools.get("tar") is True
    if shutil.which("rsync") and remote_rsync:
        transport = RsyncTransport(config)
        transport.push(
            identity=identity,
            local_root=local_root,
            remote_staging=remote_staging,
            ignore_path=ignore,
        )
        client.upload_release_metadata(identity, remote_staging)
    elif shutil.which("scp") and remote_tar:
        TarScpTransport(config, client=client).push(
            identity=identity,
            local_root=local_root,
            remote_staging=remote_staging,
            ignore_path=ignore,
        )
    else:
        raise RuntimeError("neither verified rsync nor tar/scp transport is available")
    result = client.control({"action": "publish", "staging": staging_name})
    if result.get("source_id") != identity.source_id:
        raise RuntimeError("published source identity differs from local source")
    _print_result(result)
    return 0


def _run_command(
    args: argparse.Namespace, config: BaramConfig, client: RemoteClient
) -> int:
    argv = list(args.argv)
    if argv and argv[0] == "--":
        argv.pop(0)
    source_id = client.current_source_id()
    if source_id is None:
        raise RuntimeError("no published current source exists")
    if config.remote_data is None:
        raise ValueError("REMOTE_DATA has not been approved")
    payload = {
        "run_id": args.run_id or _generated_run_id(config.team_user),
        "team_user": config.team_user,
        "gpu_id": config.gpu_id,
        "source_id": source_id,
        "argv": argv,
        "env": _parse_env(args.env),
    }
    request = RunRequest.from_dict(payload)
    result = client.start(
        {
            "run_id": request.run_id,
            "team_user": request.team_user,
            "gpu_id": request.gpu_id,
            "source_id": request.source_id,
            "remote_data": config.remote_data.as_posix(),
            "argv": list(request.argv),
            "env": dict(request.env),
        }
    )
    _print_result(result)
    return 0


def _status(args: argparse.Namespace, client: RemoteClient) -> int:
    run_id = validate_run_id(args.run_id)
    if args.timeout < 0:
        raise ValueError("--timeout must be non-negative")
    deadline = time.monotonic() + args.timeout
    while True:
        result = client.status(run_id)
        if not args.wait or result.get("terminal") is True:
            _print_result(result, as_json=args.json)
            return 0
        if time.monotonic() >= deadline:
            raise TimeoutError(f"status wait timed out for {run_id}")
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))


def _log(args: argparse.Namespace, client: RemoteClient) -> int:
    run_id = validate_run_id(args.run_id)
    if args.lines < 0:
        raise ValueError("--lines must be non-negative")
    cursor = 0
    buffered = ""
    while True:
        prior_cursor = cursor
        result = client.log(run_id, cursor, LOG_CHUNK_BYTES)
        next_cursor = result.get("cursor")
        text = result.get("text")
        if type(next_cursor) is not int or next_cursor < cursor or not isinstance(text, str):
            raise RuntimeError("remote log response is invalid")
        if args.follow:
            if text:
                print(text, end="", flush=True)
        else:
            buffered += text
        progressed = next_cursor > cursor
        cursor = next_cursor
        terminal = result.get("terminal") is True
        if not args.follow and (next_cursor - prior_cursor < LOG_CHUNK_BYTES or not progressed):
            break
        if args.follow and terminal and not progressed:
            break
        if args.follow and not progressed:
            time.sleep(2.0)
    if not args.follow:
        lines = buffered.splitlines(keepends=True)
        print("" if args.lines == 0 else "".join(lines[-args.lines :]), end="")
    return 0


def _pull(args: argparse.Namespace, config: BaramConfig, client: RemoteClient) -> int:
    run_id = validate_run_id(args.run_id)
    if args.full and not args.confirm:
        raise ValueError("--full requires --confirm")
    manifest = client.pull_manifest(run_id, full=args.full)
    raw_entries = manifest.get("artifacts")
    if not isinstance(raw_entries, list):
        raise RuntimeError("remote pull manifest has no artifact list")
    total = 0
    for entry in raw_entries:
        if not isinstance(entry, dict):
            raise RuntimeError("remote pull manifest entry is invalid")
        size = entry.get("size_bytes")
        if type(size) is not int or size < 0 or size > MAX_ARTIFACT_BYTES:
            raise ValueError("artifact exceeds the local per-file bound")
        total += size
    if not args.full and total > MAX_DEFAULT_ARTIFACT_BYTES:
        raise ValueError("default artifacts exceed the local total bound")
    print(_json({"run_id": run_id, "artifact_count": len(raw_entries), "total_bytes": total}))

    destination_root = config.local_results / run_id
    destination_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for entry in raw_entries:
        assert isinstance(entry, dict)
        relative_value = entry.get("path")
        digest = entry.get("sha256")
        size = entry.get("size_bytes")
        if not isinstance(relative_value, str) or not isinstance(digest, str):
            raise RuntimeError("remote artifact identity is invalid")
        relative = safe_relative_path(relative_value)
        destination = destination_root.joinpath(*relative.parts)
        client.download_artifact(
            run_id,
            relative.as_posix(),
            destination,
            size_bytes=int(size),
            sha256=digest,
        )
    print(_json({"status": "PULLED", "run_id": run_id, "destination": str(destination_root)}))
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    config: BaramConfig | None = None,
    client: RemoteClient | None = None,
    local_root: Path | None = None,
) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = _parser()
    args = parser.parse_args(raw_argv)
    if args.command == "run" and "--" not in raw_argv:
        parser.error("run requires -- before the training argv")
    effective_config = _load_config(args, config)
    effective_client = client or RemoteClient(effective_config)
    root = (local_root or Path(__file__).resolve().parents[2]).resolve(strict=True)

    if args.command == "bootstrap":
        probe = _remote_probe(effective_client, effective_config)
        if args.inventory_only:
            _print_result(probe)
            return 0
        if effective_config.remote_base is None:
            raise ValueError("REMOTE_BASE has not been approved")
        initialized = effective_client.bootstrap(
            "init",
            {
                "team_user": effective_config.team_user,
                "candidate": effective_config.remote_base.as_posix(),
                "remote_base_realpath": effective_config.remote_base.as_posix(),
            },
        )
        installed = effective_client.install_tools()
        locks = effective_client.control(
            {"action": "init", "gpu_id": effective_config.gpu_id}
        )
        _print_result({"probe": probe, "workspace": initialized, "tools": installed, "locks": locks})
        return 0
    if args.command == "check":
        _print_result(_local_check(effective_config, effective_client), as_json=args.json)
        return 0
    if args.command == "push":
        return _push(args, effective_config, effective_client, root)
    if args.command == "run":
        return _run_command(args, effective_config, effective_client)
    if args.command == "status":
        return _status(args, effective_client)
    if args.command == "log":
        return _log(args, effective_client)
    if args.command == "pull":
        return _pull(args, effective_config, effective_client)
    if args.command == "list":
        _print_result(effective_client.control({"action": "list"}), as_json=args.json)
        return 0
    if args.command == "reconcile":
        _print_result(
            effective_client.control(
                {"action": "reconcile", "run_id": validate_run_id(args.run_id)}
            )
        )
        return 0
    if args.command == "unlock":
        _print_result(
            effective_client.control(
                {
                    "action": "unlock",
                    "run_id": validate_run_id(args.run_id),
                    "stale": args.stale,
                }
            )
        )
        return 0
    raise AssertionError("unreachable command")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)


__all__ = ["DEFAULT_ENV_PATH", "REMOTE_CANDIDATES", "main"]
