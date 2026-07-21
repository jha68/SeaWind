"""Local SSH and file transports for the BARAM GPU runner."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import subprocess
import tarfile
import tempfile
import uuid

from scripts.gpu.baram_contract import (
    BaramConfig,
    assert_remote_child,
    canonical_sha256,
    safe_relative_path,
    validate_run_id,
    validate_source_id,
)
from scripts.gpu.baram_source import (
    ManifestEntry,
    SourceIdentity,
    source_manifest_payload,
    write_files_from,
)


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]
_BOOTSTRAP_ACTIONS = frozenset({"probe", "init", "install-tools"})
_BASE64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STAGING_RE = re.compile(r"^\.staging-[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_TOOLS_FILES = (
    "__init__.py",
    "baram_contract.py",
    "baram_source.py",
    "remote_control.py",
    "remote_runner.py",
    "remote_state.py",
)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _json_no_duplicates(raw: str) -> object:
    def build(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=build)


def _parse_one_response(completed: subprocess.CompletedProcess[str], label: str) -> dict[str, object]:
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        if completed.returncode != 0 and completed.stderr.strip():
            raise RuntimeError(f"{label} failed: {completed.stderr.strip()}")
        raise RuntimeError(f"{label} must return exactly one JSON document")
    try:
        value = _json_no_duplicates(lines[0])
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"{label} returned invalid JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} response must be a JSON object")
    if completed.returncode != 0 or value.get("status") == "ERROR":
        detail = completed.stderr.strip() or str(value.get("error") or "remote failure")
        raise RuntimeError(f"{label} failed: {detail}")
    return value


def _remote_spec(host: str, path: PurePosixPath) -> str:
    # scp still reconstructs a remote command on some OpenSSH versions. The host
    # alias is validated by BaramConfig and the path is quoted as one literal.
    return f"{host}:{shlex.quote(path.as_posix())}"


class RemoteClient:
    """Static-command SSH client for the installed BARAM control plane."""

    def __init__(self, config: BaramConfig, run: CommandRunner = subprocess.run) -> None:
        self.config = config
        self.run = run

    @property
    def user_root(self) -> PurePosixPath:
        return self.config.remote_user_root

    @property
    def control_path(self) -> PurePosixPath:
        return self.user_root / "tools/current/scripts/gpu/remote_control.py"

    def control(self, payload: Mapping[str, object]) -> dict[str, object]:
        completed = self.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                self.config.remote_host,
                "python3",
                self.control_path.as_posix(),
            ],
            input=_canonical_json(dict(payload)),
            text=True,
            capture_output=True,
            shell=False,
            check=False,
        )
        return _parse_one_response(completed, "remote control")

    def bootstrap(self, action: str, payload: Mapping[str, object]) -> dict[str, object]:
        if action not in _BOOTSTRAP_ACTIONS:
            raise ValueError("bootstrap action must be probe, init, or install-tools")
        encoded = base64.urlsafe_b64encode(
            _canonical_json(dict(payload)).encode("utf-8")
        ).decode("ascii").rstrip("=")
        if not encoded or _BASE64URL_RE.fullmatch(encoded) is None:
            raise ValueError("bootstrap payload did not encode as safe base64url")
        script = Path(__file__).with_name("remote_bootstrap.py")
        completed = self.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                self.config.remote_host,
                "python3",
                "-",
                action,
                encoded,
            ],
            input=script.read_text(encoding="utf-8"),
            text=True,
            capture_output=True,
            shell=False,
            check=False,
        )
        return _parse_one_response(completed, f"bootstrap {action}")

    def install_tools(self) -> dict[str, object]:
        if self.config.remote_base is None:
            raise ValueError("REMOTE_BASE has not been approved")
        staging_name = f".staging-{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory(prefix="baram-tools-") as temporary:
            staging = Path(temporary) / staging_name
            package = staging / "scripts/gpu"
            package.mkdir(parents=True)
            files: list[dict[str, object]] = []
            for name in _TOOLS_FILES:
                source = Path(__file__).with_name(name)
                destination = package / name
                shutil.copyfile(source, destination)
                mode = stat.S_IMODE(source.stat().st_mode)
                os.chmod(destination, mode)
                raw = destination.read_bytes()
                files.append(
                    {
                        "path": f"scripts/gpu/{name}",
                        "mode": mode,
                        "size_bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
            files.sort(key=lambda entry: str(entry["path"]).encode("utf-8"))
            identity = {"schema_version": 1, "files": files}
            tools_id = canonical_sha256(identity)
            manifest = {**identity, "tools_id": tools_id}
            (staging / ".baram-tools.json").write_text(
                _canonical_json(manifest) + "\n", encoding="utf-8"
            )
            remote_staging = self.user_root / "tools" / staging_name
            completed = self.run(
                [
                    "scp",
                    "-q",
                    "-r",
                    "--",
                    str(staging),
                    _remote_spec(self.config.remote_host, remote_staging),
                ],
                text=True,
                capture_output=True,
                shell=False,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "tool upload failed: " + (completed.stderr.strip() or "scp failed")
                )
        result = self.bootstrap(
            "install-tools",
            {
                "team_user": self.config.team_user,
                "remote_base_realpath": self.config.remote_base.as_posix(),
                "staging_name": staging_name,
            },
        )
        if result.get("tools_id") != tools_id:
            raise RuntimeError("installed tools identity differs from local package")
        return result

    def current_source_id(self) -> str | None:
        result = self.control({"action": "current"})
        value = result.get("source_id")
        if value is None:
            return None
        if not isinstance(value, str):
            raise RuntimeError("remote current source_id is not a string")
        return validate_source_id(value)

    def start(self, payload: Mapping[str, object]) -> dict[str, object]:
        return self.control({"action": "start", **dict(payload)})

    def status(self, run_id: str) -> dict[str, object]:
        return self.control({"action": "status", "run_id": validate_run_id(run_id)})

    def log(self, run_id: str, cursor: int, max_bytes: int = 262144) -> dict[str, object]:
        return self.control(
            {
                "action": "log",
                "run_id": validate_run_id(run_id),
                "cursor": cursor,
                "max_bytes": max_bytes,
            }
        )

    def pull_manifest(self, run_id: str, *, full: bool = False) -> dict[str, object]:
        action = "pull-manifest-full" if full else "pull-manifest"
        return self.control({"action": action, "run_id": validate_run_id(run_id)})

    def upload_release_metadata(
        self, identity: SourceIdentity, remote_staging: PurePosixPath
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="baram-release-meta-") as temporary:
            root = Path(temporary)
            manifest = root / ".baram-release.json"
            complete = root / ".baram-release-complete"
            manifest.write_text(
                _canonical_json(source_manifest_payload(identity)) + "\n",
                encoding="utf-8",
            )
            complete.write_text(identity.source_id + "\n", encoding="ascii")
            for source in (manifest, complete):
                destination = remote_staging / source.name
                completed = self.run(
                    [
                        "scp",
                        "-q",
                        "--",
                        str(source),
                        _remote_spec(self.config.remote_host, destination),
                    ],
                    text=True,
                    capture_output=True,
                    shell=False,
                    check=False,
                )
                if completed.returncode != 0:
                    raise RuntimeError(
                        "release metadata upload failed: "
                        + (completed.stderr.strip() or "scp failed")
                    )

    def download_artifact(
        self,
        run_id: str,
        relative: str,
        destination: Path,
        *,
        size_bytes: int,
        sha256: str,
    ) -> None:
        run_id = validate_run_id(run_id)
        safe = safe_relative_path(relative)
        remote = self.user_root / "runs" / run_id / safe
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
            completed = self.run(
                [
                    "scp",
                    "-q",
                    "--",
                    _remote_spec(self.config.remote_host, remote),
                    str(temporary),
                ],
                text=True,
                capture_output=True,
                shell=False,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "artifact download failed: "
                    + (completed.stderr.strip() or "scp failed")
                )
            self.verify_download(temporary, size_bytes=size_bytes, sha256=sha256)
            os.replace(temporary, destination)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def verify_download(path: Path, *, size_bytes: int, sha256: str) -> None:
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError("download size is invalid")
        if not isinstance(sha256, str) or _SHA256_RE.fullmatch(sha256) is None:
            raise ValueError("download hash is invalid")
        metadata = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size_bytes:
            raise ValueError("download size does not match manifest")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError("download hash does not match manifest")


class RsyncTransport:
    def __init__(self, config: BaramConfig, run: CommandRunner = subprocess.run) -> None:
        self.config = config
        self.run = run

    def push(
        self,
        *,
        identity: SourceIdentity,
        local_root: Path,
        remote_staging: PurePosixPath,
        ignore_path: Path,
    ) -> None:
        releases = self.config.remote_user_root / "releases"
        assert_remote_child(remote_staging, releases)
        if _STAGING_RE.fullmatch(remote_staging.name) is None:
            raise ValueError("remote staging must be one .staging-* directory")
        with tempfile.NamedTemporaryFile(prefix="baram-files-", delete=False) as handle:
            files_from = Path(handle.name)
        try:
            write_files_from(identity, files_from)
            completed = self.run(
                [
                    "rsync",
                    "-a",
                    "--from0",
                    f"--files-from={files_from}",
                    "--relative",
                    "--links",
                    "--safe-links",
                    f"--exclude-from={ignore_path}",
                    "--partial",
                    "--info=progress2",
                    "--protect-args",
                    "--",
                    str(local_root) + "/",
                    f"{self.config.remote_host}:{remote_staging.as_posix()}/",
                ],
                text=True,
                capture_output=True,
                shell=False,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "rsync push failed: " + (completed.stderr.strip() or "rsync failed")
                )
        finally:
            files_from.unlink(missing_ok=True)


def _verify_manifest_entry(root: Path, entry: ManifestEntry) -> None:
    path = root / Path(entry.path)
    metadata = path.lstat()
    if stat.S_IMODE(metadata.st_mode) != entry.mode:
        raise ValueError(f"source changed from manifest: {entry.path}")
    if entry.kind == "symlink":
        if not stat.S_ISLNK(metadata.st_mode) or os.readlink(path) != entry.symlink_target:
            raise ValueError(f"source changed from manifest: {entry.path}")
        return
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != entry.size_bytes:
        raise ValueError(f"source changed from manifest: {entry.path}")
    digest_hash = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest_hash.update(chunk)
    digest = digest_hash.hexdigest()
    if digest != entry.sha256:
        raise ValueError(f"source changed from manifest: {entry.path}")


def build_tar_archive(
    identity: SourceIdentity, local_root: Path, archive_path: Path
) -> Path:
    """Create a tar containing exactly the already-validated manifest entries."""
    root = local_root.resolve(strict=True)
    with tarfile.open(archive_path, mode="w", dereference=False) as handle:
        for entry in identity.entries:
            _verify_manifest_entry(root, entry)
            handle.add(root / entry.path, arcname=entry.path, recursive=False)
            _verify_manifest_entry(root, entry)
    return archive_path


class TarScpTransport:
    def __init__(
        self,
        config: BaramConfig,
        run: CommandRunner = subprocess.run,
        client: RemoteClient | None = None,
    ) -> None:
        self.config = config
        self.run = run
        self.client = client or RemoteClient(config, run=run)

    def push(
        self,
        *,
        identity: SourceIdentity,
        local_root: Path,
        remote_staging: PurePosixPath,
        ignore_path: Path,
    ) -> None:
        del ignore_path
        releases = self.config.remote_user_root / "releases"
        assert_remote_child(remote_staging, releases)
        if _STAGING_RE.fullmatch(remote_staging.name) is None:
            raise ValueError("remote staging must be one .staging-* directory")
        incoming_name = f"{uuid.uuid4().hex}.tar"
        remote_archive = self.config.remote_user_root / "incoming" / incoming_name
        with tempfile.TemporaryDirectory(prefix="baram-release-tar-") as temporary:
            archive = build_tar_archive(
                identity, local_root, Path(temporary) / "release.tar"
            )
            completed = self.run(
                [
                    "scp",
                    "-q",
                    "--",
                    str(archive),
                    _remote_spec(self.config.remote_host, remote_archive),
                ],
                text=True,
                capture_output=True,
                shell=False,
                check=False,
            )
            if completed.returncode != 0:
                try:
                    self.client.control(
                        {"action": "cleanup-incoming", "incoming": incoming_name}
                    )
                except RuntimeError:
                    pass
                raise RuntimeError(
                    "tar upload failed: " + (completed.stderr.strip() or "scp failed")
                )
        try:
            self.client.control(
                {
                    "action": "extract",
                    "incoming": incoming_name,
                    "staging": remote_staging.name,
                    "manifest": source_manifest_payload(identity),
                }
            )
        finally:
            try:
                self.client.control(
                    {"action": "cleanup-incoming", "incoming": incoming_name}
                )
            except RuntimeError:
                pass


__all__ = [
    "CommandRunner",
    "RemoteClient",
    "RsyncTransport",
    "TarScpTransport",
    "build_tar_archive",
]
