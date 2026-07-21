#!/usr/bin/env python3
"""Fail-closed installed control plane for BARAM GPU releases and runs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import time
import uuid

if __package__ in {None, ""}:
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "scripts" / "gpu").is_dir():
        sys.path.insert(0, str(package_root))

from scripts.gpu.baram_contract import (
    safe_relative_path,
    validate_gpu_id,
    validate_run_id,
    validate_source_id,
    validate_team_user,
)
from scripts.gpu.baram_source import SourceIdentity, validate_release_manifest
from scripts.gpu.remote_state import (
    MAX_ARTIFACT_BYTES,
    MAX_DEFAULT_ARTIFACT_BYTES,
    RUN_STATES,
    TERMINAL_STATES,
    FlockLock,
    LockOwner,
    PinnedDirectory,
    RunRequest,
    StateDiagnosis,
    atomic_write_json_at,
    atomic_write_text_at,
    can_unlock_stale,
    diagnose_state,
    probe_lock_backends,
    read_bounded_file_at,
    read_bounded_json_at,
    utc_now,
    _rename_exchange_at,
)


RELEASE_MANIFEST = ".baram-release.json"
RELEASE_COMPLETE = ".baram-release-complete"
MAX_LOG_BYTES = 262144
START_TIMEOUT_SECONDS = 5.0
START_POLL_SECONDS = 0.05
_JSON_LIMIT_BYTES = 1024 * 1024
_STAGING_RE = re.compile(r"^\.staging-[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_INCOMING_RE = re.compile(r"^[0-9a-f]{32}\.tar$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ACTION_KEYS: dict[str, frozenset[str]] = {
    "probe": frozenset({"action"}),
    "init": frozenset({"action", "gpu_id"}),
    "current": frozenset({"action"}),
    "extract": frozenset({"action", "incoming", "staging", "manifest"}),
    "cleanup-incoming": frozenset({"action", "incoming"}),
    "publish": frozenset({"action", "staging"}),
    "start": frozenset(
        {
            "action",
            "run_id",
            "team_user",
            "gpu_id",
            "source_id",
            "remote_data",
            "argv",
            "env",
        }
    ),
    "status": frozenset({"action", "run_id"}),
    "log": frozenset({"action", "run_id", "cursor", "max_bytes"}),
    "reconcile": frozenset({"action", "run_id"}),
    "list": frozenset({"action"}),
    "unlock": frozenset({"action", "run_id", "stale"}),
    "pull-manifest": frozenset({"action", "run_id"}),
    "pull-manifest-full": frozenset({"action", "run_id"}),
}
_STATE_KEYS = frozenset(
    {
        "schema_version",
        "state",
        "run_id",
        "team_user",
        "gpu_id",
        "source_id",
        "session_name",
        "hostname",
        "runner_pid",
        "child_pid",
        "lock_backend",
        "started_at",
        "updated_at",
        "finished_at",
        "exit_code",
        "error",
        "artifact_error",
    }
)
_ARTIFACT_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "team_user",
        "source_id",
        "generated_at",
        "artifacts",
        "default_total_size_bytes",
    }
)
_ARTIFACT_KEYS = frozenset(
    {"path", "kind", "size_bytes", "sha256", "pull_default"}
)
_ARTIFACT_KINDS = frozenset(
    {"metrics", "submission", "model", "row_predictions", "other", "metadata", "state", "log"}
)
_NONDEFAULT_ARTIFACT_KINDS = frozenset({"model", "row_predictions"})


@dataclass(frozen=True)
class RemoteLayout:
    user_root: Path
    tools: Path
    releases: Path
    current: Path
    runs: Path
    envs: Path
    locks: Path
    incoming: Path

    @classmethod
    def from_user_root(cls, user_root: Path) -> "RemoteLayout":
        return cls(
            user_root=user_root,
            tools=user_root / "tools",
            releases=user_root / "releases",
            current=user_root / "releases" / "current",
            runs=user_root / "runs",
            envs=user_root / "envs",
            locks=user_root / "locks",
            incoming=user_root / "incoming",
        )


@dataclass(frozen=True)
class ControlContext:
    layout: RemoteLayout
    remote_base: Path
    team_user: str
    python_executable: str


def _require_exact_keys(
    payload: Mapping[str, object], expected: frozenset[str], label: str
) -> None:
    actual = set(payload)
    if actual != expected:
        raise ValueError(
            f"{label} keys do not match exact schema "
            f"(missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)})"
        )


def _read_run_state(directory: PinnedDirectory) -> dict[str, object]:
    payload = read_bounded_json_at(directory, "state.json", label="run state")
    keys = set(payload)
    if keys != _STATE_KEYS and keys != {"state"}:
        raise ValueError("run state keys do not match the exact schema")
    state_name = payload.get("state")
    if not isinstance(state_name, str) or state_name not in RUN_STATES:
        raise ValueError("run state is invalid")
    return payload


def _canonical_existing_directory(path: Path, label: str) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise ValueError(f"{label} must be an absolute Path")
    if any(part in {"", ".", ".."} for part in path.parts[1:]):
        raise ValueError(f"{label} must be lexically canonical")
    try:
        resolved = path.resolve(strict=True)
    except (FileNotFoundError, RuntimeError) as exc:
        raise ValueError(f"{label} must be an existing directory") from exc
    if resolved != path or not path.is_dir():
        raise ValueError(f"{label} must be a canonical non-symlink directory")
    return path


def _resolve_beneath(path: Path, root: Path, label: str) -> Path:
    """Resolve a derived path and prove it remains strictly below user_root."""
    resolved_root = root.resolve(strict=True)
    try:
        resolved = path.resolve(strict=False)
        resolved.relative_to(resolved_root)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"{label} resolves outside the approved user root") from exc
    if resolved == resolved_root:
        raise ValueError(f"{label} must be below the approved user root")
    return resolved


def _validate_context(context: ControlContext) -> None:
    if not isinstance(context, ControlContext):
        raise ValueError("context must be a ControlContext")
    team_user = validate_team_user(context.team_user)
    remote_base = _canonical_existing_directory(context.remote_base, "remote_base")
    expected_user = remote_base / "workspaces" / team_user
    if context.layout != RemoteLayout.from_user_root(expected_user):
        raise ValueError("remote layout does not match remote_base and team_user")
    _canonical_existing_directory(context.layout.user_root, "user_root")
    for label in (
        "tools",
        "releases",
        "current",
        "runs",
        "envs",
        "locks",
        "incoming",
    ):
        _resolve_beneath(
            getattr(context.layout, label), context.layout.user_root, label
        )
    if not isinstance(context.python_executable, str) or not context.python_executable:
        raise ValueError("python_executable must be a non-empty string")


@contextmanager
def _pinned_layout(
    context: ControlContext,
) -> Iterator[tuple[PinnedDirectory, PinnedDirectory]]:
    _validate_context(context)
    base = PinnedDirectory.open_absolute(context.remote_base)
    user: PinnedDirectory | None = None
    try:
        user = base.open_dir(f"workspaces/{context.team_user}")
        yield base, user
    finally:
        if user is not None:
            user.close()
        base.close()


@contextmanager
def deployment_lock(layout: RemoteLayout) -> Iterator[None]:
    """Hold the personal deployment lock, separate from shared GPU locks."""
    _resolve_beneath(layout.locks, layout.user_root, "deployment locks")
    _canonical_existing_directory(layout.locks, "deployment locks")
    with PinnedDirectory.open_absolute(layout.locks) as parent:
        with FlockLock(
            layout.locks / "deployment.flock", directory=parent
        ):
            yield None


def validate_staging_release(path: Path) -> SourceIdentity:
    """Validate exact generated release metadata and the manifested tree."""
    staging = _canonical_existing_directory(path, "release staging")
    with PinnedDirectory.open_absolute(staging) as directory:
        manifest = read_bounded_json_at(
            directory, RELEASE_MANIFEST, label="baram-release manifest"
        )
        complete = read_bounded_file_at(
            directory,
            RELEASE_COMPLETE,
            label="baram-release completion sentinel",
            max_bytes=27,
        )
    identity = validate_release_manifest(staging, manifest)
    expected = f"{identity.source_id}\n".encode("ascii")
    if complete != expected:
        raise ValueError("baram-release completion sentinel does not match source_id")
    return identity


def _current(context: ControlContext) -> dict[str, object]:
    """Resolve the personal current symlink without accepting a mutable path."""
    with PinnedDirectory.open_absolute(context.layout.releases) as releases:
        try:
            metadata = os.stat("current", dir_fd=releases.fd, follow_symlinks=False)
        except FileNotFoundError:
            return {"status": "EMPTY", "source_id": None}
        if not stat.S_ISLNK(metadata.st_mode):
            raise ValueError("release current must be a symbolic link")
        target = os.readlink("current", dir_fd=releases.fd)
        source_id = validate_source_id(target)
        if PurePosixPath(target).name != target:
            raise ValueError("release current target must be one source_id")
        target_directory = releases.open_dir(source_id)
        try:
            identity = validate_staging_release(
                context.layout.releases / source_id
            )
            _assert_directory_entry(
                releases,
                source_id,
                target_directory,
                label="current immutable release",
            )
        finally:
            target_directory.close()
        if identity.source_id != source_id:
            raise ValueError("current release identity does not match its target")
        current = os.stat("current", dir_fd=releases.fd, follow_symlinks=False)
        if (
            current.st_dev,
            current.st_ino,
            current.st_mtime_ns,
            current.st_ctime_ns,
        ) != (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        ):
            raise ValueError("release current changed while resolving")
    return {"status": "OK", "source_id": source_id}


def _extract(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    """Extract one uploaded manifest-only tar into a new release staging path."""
    incoming_name = payload["incoming"]
    staging_name = payload["staging"]
    manifest = payload["manifest"]
    if not isinstance(incoming_name, str) or _INCOMING_RE.fullmatch(incoming_name) is None:
        raise ValueError("incoming must be one safe UUID tar name")
    if not isinstance(staging_name, str) or _STAGING_RE.fullmatch(staging_name) is None:
        raise ValueError("staging must be one safe .staging-* directory name")
    if not isinstance(manifest, dict):
        raise ValueError("release manifest must be a JSON object")
    raw_entries = manifest.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) > 100_000:
        raise ValueError("release manifest entries must be a bounded list")
    expected: dict[str, Mapping[str, object]] = {}
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, Mapping):
            raise ValueError("release manifest entry must be an object")
        raw_path = raw_entry.get("path")
        if not isinstance(raw_path, str):
            raise ValueError("release manifest entry path must be a string")
        relative = safe_relative_path(raw_path).as_posix()
        if relative in expected:
            raise ValueError("release manifest paths must be unique")
        expected[relative] = raw_entry
    symlink_paths = {
        path for path, entry in expected.items() if entry.get("kind") == "symlink"
    }
    for path in expected:
        parts = PurePosixPath(path).parts
        if any("/".join(parts[:index]) in symlink_paths for index in range(1, len(parts))):
            raise ValueError("release manifest cannot place entries below a symlink")

    archive = context.layout.incoming / incoming_name
    staging = context.layout.releases / staging_name
    archive_fd: int | None = None
    created = False
    try:
        archive_fd = os.open(
            archive,
            os.O_RDONLY
            | os.O_CLOEXEC
            | os.O_NONBLOCK
            | getattr(os, "O_NOFOLLOW", 0),
        )
        archive_before = os.fstat(archive_fd)
        if not stat.S_ISREG(archive_before.st_mode):
            raise ValueError("incoming archive must be a regular file")
        if archive_before.st_size > 512 * 1024 * 1024:
            raise ValueError("incoming archive exceeds 512 MiB")
        os.mkdir(staging, 0o700)
        created = True
        with os.fdopen(os.dup(archive_fd), "rb") as archive_handle:
            with tarfile.open(fileobj=archive_handle, mode="r:*") as tar:
                members = tar.getmembers()
                if len(members) != len(expected):
                    raise ValueError("tar member set differs from release manifest")
                by_name: dict[str, tarfile.TarInfo] = {}
                for member in members:
                    relative = safe_relative_path(member.name).as_posix()
                    if relative in by_name or relative not in expected:
                        raise ValueError("tar member set differs from release manifest")
                    if not (member.isfile() or member.issym()):
                        raise ValueError("tar contains a directory, hardlink, or special file")
                    by_name[relative] = member
                if set(by_name) != set(expected):
                    raise ValueError("tar member set differs from release manifest")

                # Materialize regular files first so no later path traversal can
                # pass through a symlink created from another member.
                for relative in sorted(by_name, key=lambda value: value.encode("utf-8")):
                    member = by_name[relative]
                    if not member.isfile():
                        continue
                    entry = expected[relative]
                    entry_size = entry.get("size_bytes")
                    entry_mode = entry.get("mode")
                    if (
                        entry.get("kind") != "file"
                        or type(entry_size) is not int
                        or entry_size < 0
                        or member.size != entry_size
                        or type(entry_mode) is not int
                        or not 0 <= entry_mode <= 0o7777
                    ):
                        raise ValueError(f"tar member differs from manifest: {relative}")
                    destination = staging / Path(relative)
                    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    source = tar.extractfile(member)
                    if source is None:
                        raise ValueError(f"tar file has no content: {relative}")
                    fd = os.open(
                        destination,
                        os.O_WRONLY
                        | os.O_CREAT
                        | os.O_EXCL
                        | os.O_CLOEXEC
                        | getattr(os, "O_NOFOLLOW", 0),
                        entry_mode,
                    )
                    try:
                        remaining = member.size
                        while remaining:
                            chunk = source.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError(f"tar file is truncated: {relative}")
                            view = memoryview(chunk)
                            while view:
                                written = os.write(fd, view)
                                if written <= 0:
                                    raise OSError("short write while extracting tar")
                                view = view[written:]
                            remaining -= len(chunk)
                        if source.read(1):
                            raise ValueError(f"tar file exceeds declared size: {relative}")
                        os.fchmod(fd, entry_mode)
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                        source.close()
                for relative in sorted(by_name, key=lambda value: value.encode("utf-8")):
                    member = by_name[relative]
                    if not member.issym():
                        continue
                    entry = expected[relative]
                    if (
                        entry.get("kind") != "symlink"
                        or not isinstance(member.linkname, str)
                        or member.linkname != entry.get("symlink_target")
                        or os.path.isabs(member.linkname)
                        or "\0" in member.linkname
                    ):
                        raise ValueError(f"tar symlink differs from manifest: {relative}")
                    destination = staging / Path(relative)
                    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    os.symlink(member.linkname, destination)
        archive_after = os.fstat(archive_fd)
        if (
            archive_before.st_dev,
            archive_before.st_ino,
            archive_before.st_size,
            archive_before.st_mtime_ns,
            archive_before.st_ctime_ns,
        ) != (
            archive_after.st_dev,
            archive_after.st_ino,
            archive_after.st_size,
            archive_after.st_mtime_ns,
            archive_after.st_ctime_ns,
        ):
            raise ValueError("incoming archive changed during extraction")
        with PinnedDirectory.open_absolute(staging) as directory:
            atomic_write_json_at(directory, RELEASE_MANIFEST, manifest)
            source_id = manifest.get("source_id")
            if not isinstance(source_id, str):
                raise ValueError("release manifest source_id must be a string")
            atomic_write_text_at(directory, RELEASE_COMPLETE, source_id + "\n")
        identity = validate_staging_release(staging)
        return {
            "status": "EXTRACTED",
            "source_id": identity.source_id,
            "staging": staging_name,
        }
    except BaseException:
        if created:
            try:
                metadata = os.stat(staging, follow_symlinks=False)
                if stat.S_ISDIR(metadata.st_mode):
                    shutil.rmtree(staging)
            except FileNotFoundError:
                pass
        raise
    finally:
        if archive_fd is not None:
            os.close(archive_fd)
        try:
            metadata = os.stat(archive, follow_symlinks=False)
            if stat.S_ISREG(metadata.st_mode):
                os.unlink(archive)
        except FileNotFoundError:
            pass


def _cleanup_incoming(
    payload: Mapping[str, object], context: ControlContext
) -> dict[str, object]:
    incoming_name = payload["incoming"]
    if not isinstance(incoming_name, str) or _INCOMING_RE.fullmatch(incoming_name) is None:
        raise ValueError("incoming must be one safe UUID tar name")
    with PinnedDirectory.open_absolute(context.layout.incoming) as incoming:
        try:
            metadata = os.stat(
                incoming_name, dir_fd=incoming.fd, follow_symlinks=False
            )
        except FileNotFoundError:
            return {"status": "ABSENT", "incoming": incoming_name}
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("incoming cleanup target must be a regular file")
        os.unlink(incoming_name, dir_fd=incoming.fd)
        os.fsync(incoming.fd)
    return {"status": "REMOVED", "incoming": incoming_name}


def _publish(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    staging_name = payload["staging"]
    if not isinstance(staging_name, str) or _STAGING_RE.fullmatch(staging_name) is None:
        raise ValueError("staging must be one safe .staging-* directory name")
    _canonical_existing_directory(context.layout.releases, "releases")
    staging = context.layout.releases / staging_name
    with PinnedDirectory.open_absolute(context.layout.releases) as releases:
        try:
            staging_directory = releases.open_dir(staging_name)
        except OSError as exc:
            raise ValueError(
                "release staging must be an existing non-symlink directory"
            ) from exc
        try:
            with deployment_lock(context.layout):
                identity = validate_staging_release(staging)
                _assert_directory_entry(
                    releases,
                    staging_name,
                    staging_directory,
                    label="release staging",
                )
                source_id = validate_source_id(identity.source_id)
                release = context.layout.releases / source_id
                status_value = "PUBLISHED"
                try:
                    target_metadata = os.stat(
                        source_id,
                        dir_fd=releases.fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    _assert_directory_entry(
                        releases,
                        staging_name,
                        staging_directory,
                        label="release staging",
                    )
                    os.replace(
                        staging_name,
                        source_id,
                        src_dir_fd=releases.fd,
                        dst_dir_fd=releases.fd,
                    )
                    _assert_directory_entry(
                        releases,
                        source_id,
                        staging_directory,
                        label="published release",
                    )
                else:
                    if not stat.S_ISDIR(target_metadata.st_mode):
                        raise ValueError(
                            "immutable release target is not a real directory"
                        )
                    target_directory = releases.open_dir(source_id)
                    try:
                        if target_directory.identity != (
                            target_metadata.st_dev,
                            target_metadata.st_ino,
                        ):
                            raise ValueError(
                                "immutable release target identity changed"
                            )
                        existing = validate_staging_release(release)
                        _assert_directory_entry(
                            releases,
                            source_id,
                            target_directory,
                            label="immutable release target",
                        )
                    finally:
                        target_directory.close()
                    if existing != identity:
                        raise ValueError(
                            "immutable release target differs from staging"
                        )
                    status_value = "ALREADY_PRESENT"
                temporary = f".current-{uuid.uuid4().hex}"
                try:
                    os.symlink(source_id, temporary, dir_fd=releases.fd)
                    os.replace(
                        temporary,
                        "current",
                        src_dir_fd=releases.fd,
                        dst_dir_fd=releases.fd,
                    )
                    os.fsync(releases.fd)
                finally:
                    try:
                        os.unlink(temporary, dir_fd=releases.fd)
                    except FileNotFoundError:
                        pass
                return {
                    "status": status_value,
                    "source_id": source_id,
                    "release": str(release),
                    "current": str(context.layout.current),
                }
        finally:
            staging_directory.close()


def _copy_file_at(
    source_fd: int,
    destination_fd: int,
    name: str,
    metadata: os.stat_result,
) -> None:
    source = os.open(
        name,
        os.O_RDONLY
        | os.O_CLOEXEC
        | os.O_NONBLOCK
        | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=source_fd,
    )
    destination: int | None = None
    try:
        before = os.fstat(source)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"release entry is not a regular file: {name}")
        source_identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )
        if source_identity(metadata) != source_identity(before):
            raise ValueError(f"release file was replaced before snapshot: {name}")
        destination = os.open(
            name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_CLOEXEC
            | getattr(os, "O_NOFOLLOW", 0),
            stat.S_IMODE(metadata.st_mode),
            dir_fd=destination_fd,
        )
        while True:
            chunk = os.read(source, 1024 * 1024)
            if not chunk:
                break
            view = memoryview(chunk)
            while view:
                written = os.write(destination, view)
                if written <= 0:
                    raise OSError("short snapshot write")
                view = view[written:]
        os.fchmod(destination, stat.S_IMODE(metadata.st_mode))
        os.fsync(destination)
        after = os.fstat(source)
        current = os.stat(
            name, dir_fd=source_fd, follow_symlinks=False
        )
        if (
            source_identity(before) != source_identity(after)
            or source_identity(after) != source_identity(current)
        ):
            raise ValueError(f"release file changed during snapshot: {name}")
    finally:
        if destination is not None:
            os.close(destination)
        os.close(source)


def _copy_tree_at(
    source: PinnedDirectory,
    destination: PinnedDirectory,
    *,
    source_root: Path,
    prefix: PurePosixPath = PurePosixPath(),
) -> None:
    for name in sorted(os.listdir(source.fd), key=lambda value: value.encode("utf-8")):
        relative = prefix / name
        metadata = os.stat(name, dir_fd=source.fd, follow_symlinks=False)
        if stat.S_ISDIR(metadata.st_mode):
            os.mkdir(name, stat.S_IMODE(metadata.st_mode), dir_fd=destination.fd)
            child_source = source.open_dir(name)
            child_destination = destination.open_dir(name)
            try:
                if child_source.identity != (metadata.st_dev, metadata.st_ino):
                    raise ValueError(
                        f"release directory was replaced: {relative.as_posix()}"
                    )
                _copy_tree_at(
                    child_source,
                    child_destination,
                    source_root=source_root,
                    prefix=relative,
                )
            finally:
                child_destination.close()
                child_source.close()
        elif stat.S_ISREG(metadata.st_mode):
            _copy_file_at(source.fd, destination.fd, name, metadata)
        elif stat.S_ISLNK(metadata.st_mode):
            target = os.readlink(name, dir_fd=source.fd)
            current = os.stat(name, dir_fd=source.fd, follow_symlinks=False)
            if (
                current.st_dev,
                current.st_ino,
                current.st_mode,
                current.st_size,
                current.st_ctime_ns,
            ) != (
                metadata.st_dev,
                metadata.st_ino,
                metadata.st_mode,
                metadata.st_size,
                metadata.st_ctime_ns,
            ):
                raise ValueError(
                    f"release symlink was replaced: {relative.as_posix()}"
                )
            if os.path.isabs(target) or "\0" in target:
                raise ValueError(f"release symlink is unsafe: {relative.as_posix()}")
            resolved = (source_root / relative.parent / target).resolve(strict=False)
            try:
                resolved.relative_to(source_root)
            except ValueError as exc:
                raise ValueError(
                    f"release symlink escapes snapshot: {relative.as_posix()}"
                ) from exc
            os.symlink(target, name, dir_fd=destination.fd)
        else:
            raise ValueError(f"release contains a special file: {relative.as_posix()}")
    os.fsync(destination.fd)


def _assert_directory_entry(
    parent: PinnedDirectory,
    name: str,
    directory: PinnedDirectory,
    *,
    label: str,
) -> None:
    try:
        current = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise ValueError(f"{label} was removed") from exc
    if (
        not stat.S_ISDIR(current.st_mode)
        or (current.st_dev, current.st_ino) != directory.identity
    ):
        raise ValueError(f"{label} identity was replaced")


def _remove_owned_directory_entry(
    parent: PinnedDirectory,
    name: str,
    owned: PinnedDirectory,
    *,
    expected_files: frozenset[str],
    expected_json: Mapping[str, object] | None,
) -> None:
    """Remove only the pinned directory by exchanging a verified placeholder."""
    quarantine = f".{name}.{uuid.uuid4().hex}.release"
    os.mkdir(quarantine, 0o700, dir_fd=parent.fd)
    placeholder = parent.open_dir(quarantine)
    exchanged = False
    try:
        try:
            _rename_exchange_at(parent.fd, name, quarantine)
            exchanged = True
        except BaseException:
            current = os.stat(
                quarantine, dir_fd=parent.fd, follow_symlinks=False
            )
            if (current.st_dev, current.st_ino) == placeholder.identity:
                os.rmdir(quarantine, dir_fd=parent.fd)
            raise
        moved = os.stat(quarantine, dir_fd=parent.fd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(moved.st_mode)
            or (moved.st_dev, moved.st_ino) != owned.identity
        ):
            _rename_exchange_at(parent.fd, name, quarantine)
            exchanged = False
            restored_placeholder = os.stat(
                quarantine, dir_fd=parent.fd, follow_symlinks=False
            )
            if (
                stat.S_ISDIR(restored_placeholder.st_mode)
                and (restored_placeholder.st_dev, restored_placeholder.st_ino)
                == placeholder.identity
            ):
                os.rmdir(quarantine, dir_fd=parent.fd)
            raise RuntimeError(f"{name} identity was replaced")
        if set(os.listdir(owned.fd)) != set(expected_files):
            raise RuntimeError(f"{name} contents changed")
        if expected_json is not None:
            stored = read_bounded_json_at(
                owned, "owner.json", label="lock owner"
            )
            if stored != dict(expected_json):
                raise RuntimeError(f"{name} owner metadata changed")
        for file_name in expected_files:
            os.unlink(file_name, dir_fd=owned.fd)
        os.rmdir(quarantine, dir_fd=parent.fd)
        exchanged = False
        canonical = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(canonical.st_mode)
            or (canonical.st_dev, canonical.st_ino) != placeholder.identity
            or os.listdir(placeholder.fd)
        ):
            raise RuntimeError(f"{name} release placeholder changed")
        os.rmdir(name, dir_fd=parent.fd)
        os.fsync(parent.fd)
    finally:
        if exchanged:
            try:
                _rename_exchange_at(parent.fd, name, quarantine)
            except OSError:
                pass
        placeholder.close()


@contextmanager
def _pinned_run(
    context: ControlContext, run_id: str
) -> Iterator[tuple[PinnedDirectory, PinnedDirectory]]:
    with _pinned_layout(context) as (_base, user):
        runs = user.open_dir("runs")
        run: PinnedDirectory | None = None
        try:
            run = runs.open_dir(run_id)
            yield runs, run
        finally:
            if run is not None:
                run.close()
            runs.close()


def _selected_lock_backend(context: ControlContext, gpu_id: int) -> str:
    lock_root = context.remote_base / ".gpu-locks"
    try:
        with PinnedDirectory.open_absolute(lock_root) as directory:
            payload = read_bounded_json_at(
                directory, "backend.json", label="verified lock backend"
            )
    except FileNotFoundError:
        return "flock"
    expected = {"lock_root", "backend", "gpu_id"}
    if set(payload) != expected:
        raise ValueError("verified lock backend keys do not match exact schema")
    if payload["lock_root"] != str(lock_root) or payload["gpu_id"] != gpu_id:
        raise ValueError("verified lock backend does not match the run")
    backend = payload["backend"]
    if backend not in {"flock", "mkdir"}:
        raise ValueError("verified lock backend is invalid")
    return str(backend)


def _starting_state(request: RunRequest, session_name: str, backend: str) -> dict[str, object]:
    timestamp = utc_now()
    return {
        "schema_version": 1,
        "state": "STARTING",
        "run_id": request.run_id,
        "team_user": request.team_user,
        "gpu_id": request.gpu_id,
        "source_id": request.source_id,
        "session_name": session_name,
        "hostname": socket.gethostname(),
        "runner_pid": 0,
        "child_pid": None,
        "lock_backend": backend,
        "started_at": timestamp,
        "updated_at": timestamp,
        "finished_at": None,
        "exit_code": None,
        "error": None,
        "artifact_error": None,
    }


def _approved_remote_data(value: object, context: ControlContext) -> Path:
    if not isinstance(value, str):
        raise ValueError("remote_data must be an absolute path string")
    remote_data = _canonical_existing_directory(Path(value), "remote_data")
    try:
        remote_data.relative_to(context.remote_base)
    except ValueError as exc:
        raise ValueError("remote_data must be below remote_base") from exc
    for name in ("train", "test"):
        _canonical_existing_directory(remote_data / name, f"remote_data/{name}")
    return remote_data


def _attach_remote_data(
    code_directory: PinnedDirectory, remote_data: Path
) -> None:
    open_directory = code_directory.ensure_dir("open")
    try:
        targets = {
            name: _canonical_existing_directory(
                remote_data / name, f"remote_data/{name}"
            )
            for name in ("train", "test")
        }
        for name in targets:
            try:
                os.stat(name, dir_fd=open_directory.fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise ValueError(f"run snapshot open/{name} already exists")
        for name, target in targets.items():
            os.symlink(str(target), name, dir_fd=open_directory.fd)
            if os.readlink(name, dir_fd=open_directory.fd) != str(target):
                raise RuntimeError(f"run snapshot open/{name} link changed")
        os.fsync(open_directory.fd)
    finally:
        open_directory.close()


def _start(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    request_payload = {
        key: payload[key]
        for key in payload
        if key not in {"action", "remote_data"}
    }
    request = RunRequest.from_dict(request_payload)
    if request.team_user != context.team_user:
        raise ValueError("start team_user does not match control context")
    remote_data = _approved_remote_data(payload["remote_data"], context)
    session_name = f"baram-{request.run_id}"
    release_path = context.layout.releases / request.source_id
    _canonical_existing_directory(release_path, "immutable release")
    release_identity: SourceIdentity | None = None
    if (release_path / RELEASE_MANIFEST).exists():
        release_identity = validate_staging_release(release_path)
        if release_identity.source_id != request.source_id:
            raise ValueError("immutable release source_id differs from request")
    backend = _selected_lock_backend(context, request.gpu_id)

    with _pinned_layout(context) as (_base, user):
        releases = user.open_dir("releases")
        runs = user.open_dir("runs")
        run_directory: PinnedDirectory | None = None
        source_directory: PinnedDirectory | None = None
        code_directory: PinnedDirectory | None = None
        try:
            source_directory = releases.open_dir(request.source_id)
            try:
                os.mkdir(request.run_id, 0o700, dir_fd=runs.fd)
            except FileExistsError as exc:
                raise FileExistsError(f"run already exists: {request.run_id}") from exc
            run_directory = runs.open_dir(request.run_id)
            code_directory = run_directory.ensure_dir("code")
            _copy_tree_at(
                source_directory,
                code_directory,
                source_root=release_path,
            )
            if release_identity is not None:
                snapshot_identity = validate_staging_release(
                    context.layout.runs / request.run_id / "code"
                )
                final_release_identity = validate_staging_release(release_path)
                if (
                    snapshot_identity != release_identity
                    or final_release_identity != release_identity
                ):
                    raise ValueError(
                        "immutable release changed while the run snapshot was copied"
                    )
            _attach_remote_data(code_directory, remote_data)
            request_dict = {
                "run_id": request.run_id,
                "team_user": request.team_user,
                "gpu_id": request.gpu_id,
                "source_id": request.source_id,
                "argv": list(request.argv),
                "env": dict(request.env),
            }
            run_path = context.layout.runs / request.run_id
            runtime = {
                "schema_version": 1,
                "remote_base": str(context.remote_base),
                "user_root": str(context.layout.user_root),
                "run_dir": str(run_path),
                "run_code": str(run_path / "code"),
                "lock_root": str(context.remote_base / ".gpu-locks"),
                "lock_backend": backend,
                "session_name": session_name,
            }
            atomic_write_json_at(run_directory, "request.json", request_dict)
            atomic_write_json_at(run_directory, "runner_runtime.json", runtime)
            atomic_write_json_at(
                run_directory,
                "run_meta.json",
                {
                    "schema_version": 1,
                    **request_dict,
                    "remote_data": str(remote_data),
                    "session_name": session_name,
                    "created_at": utc_now(),
                },
            )
            atomic_write_json_at(
                run_directory,
                "state.json",
                _starting_state(request, session_name, backend),
            )
            request_path = context.layout.runs / request.run_id / "request.json"
            start_detached_runner(context, request_path, session_name)
            _assert_directory_entry(
                runs,
                request.run_id,
                run_directory,
                label="run directory",
            )
            deadline = time.monotonic() + START_TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                state_payload = _read_run_state(run_directory)
                _assert_directory_entry(
                    runs,
                    request.run_id,
                    run_directory,
                    label="run directory",
                )
                state_name = state_payload.get("state")
                if state_name == "RUNNING" or state_name in TERMINAL_STATES:
                    return {
                        "status": (
                            "STARTED" if state_name == "RUNNING" else "TERMINAL"
                        ),
                        "run_id": request.run_id,
                        "source_id": request.source_id,
                        "state": state_name,
                        "session_name": session_name,
                    }
                time.sleep(START_POLL_SECONDS)
            raise RuntimeError(
                "detached runner did not report RUNNING or terminal state in time"
            )
        finally:
            if code_directory is not None:
                code_directory.close()
            if source_directory is not None:
                source_directory.close()
            if run_directory is not None:
                run_directory.close()
            runs.close()
            releases.close()


def start_detached_runner(
    context: ControlContext, request_path: Path, session_name: str
) -> None:
    """Start only the installed runner argv, without a shell or inherited session."""
    remote_runner = Path(__file__).resolve().with_name("remote_runner.py")
    argv = [
        context.python_executable,
        str(remote_runner),
        "--request",
        str(request_path),
    ]
    if shutil.which("tmux") is not None:
        completed = subprocess.run(
            ["tmux", "new-session", "-d", "-s", session_name, *argv],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            shell=False,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"tmux failed to start runner: {completed.stderr.strip()}")
        return
    subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        start_new_session=True,
        close_fds=True,
    )


def _pid_alive(pid: object) -> bool:
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _tmux_alive(session_name: object) -> bool:
    if not isinstance(session_name, str) or not session_name.startswith("baram-"):
        return False
    if shutil.which("tmux") is None:
        return False
    completed = subprocess.run(
        ["tmux", "has-session", "-t", session_name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        check=False,
    )
    return completed.returncode == 0


def _gpu_pid_alive(child_pid: object) -> bool:
    if type(child_pid) is not int or child_pid <= 0 or shutil.which("nvidia-smi") is None:
        return False
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if completed.returncode != 0:
        return False
    return str(child_pid) in {line.strip() for line in completed.stdout.splitlines()}


def _read_exit_code(run_directory: PinnedDirectory, state: Mapping[str, object]) -> int | None:
    state_exit = state.get("exit_code")
    if type(state_exit) is int:
        return state_exit
    try:
        raw = read_bounded_file_at(
            run_directory, "exit_code.txt", label="run exit code", max_bytes=64
        )
    except FileNotFoundError:
        return None
    try:
        text = raw.decode("ascii").strip()
        value = int(text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("run exit code is invalid") from exc
    return value


def _flock_owned(lock_root: PinnedDirectory, gpu_id: int) -> bool:
    name = f"gpu{gpu_id}.lock"
    try:
        fd = os.open(
            name,
            os.O_RDWR
            | os.O_CLOEXEC
            | os.O_NONBLOCK
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=lock_root.fd,
        )
    except FileNotFoundError:
        return False
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("GPU flock path is not a regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
    finally:
        os.close(fd)


def _lock_owned(context: ControlContext, state: Mapping[str, object]) -> bool:
    gpu_id = state.get("gpu_id")
    if type(gpu_id) is not int or gpu_id < 0:
        return False
    try:
        with PinnedDirectory.open_absolute(context.remote_base / ".gpu-locks") as root:
            if state.get("lock_backend") == "mkdir":
                try:
                    lock = root.open_dir(f"gpu{gpu_id}.lockdir")
                except FileNotFoundError:
                    return False
                try:
                    owner = read_bounded_json_at(lock, "owner.json", label="lock owner")
                    return owner.get("run_id") == state.get("run_id")
                finally:
                    lock.close()
            return _flock_owned(root, gpu_id)
    except FileNotFoundError:
        return False


def diagnose_run(
    context: ControlContext,
    run_id: str,
    *,
    run_directory: PinnedDirectory | None = None,
) -> StateDiagnosis:
    """Diagnose stored state against live evidence without mutating it."""
    validated = validate_run_id(run_id)
    if run_directory is None:
        with _pinned_run(context, validated) as (runs, directory):
            diagnosis = diagnose_run(
                context, validated, run_directory=directory
            )
            _assert_directory_entry(
                runs, validated, directory, label="run directory"
            )
            return diagnosis
    state_payload = _read_run_state(run_directory)
    stored = state_payload.get("state")
    if not isinstance(stored, str) or stored not in RUN_STATES:
        raise ValueError("run state is invalid")
    return diagnose_state(
        stored_state=stored,
        pid_alive=_pid_alive(state_payload.get("runner_pid")),
        tmux_alive=_tmux_alive(state_payload.get("session_name")),
        gpu_pid_alive=_gpu_pid_alive(state_payload.get("child_pid")),
        lock_owned=_lock_owned(context, state_payload),
        exit_code=_read_exit_code(run_directory, state_payload),
    )


def _status_with_directory(
    context: ControlContext, run_id: str, directory: PinnedDirectory
) -> dict[str, object]:
    state_payload = _read_run_state(directory)
    diagnosis = diagnose_run(context, run_id, run_directory=directory)
    result = dict(state_payload)
    result.update(
        {
            "status": "OK",
            "run_id": run_id,
            "persisted_state": diagnosis.persisted_state,
            "state": diagnosis.effective_state,
            "effective_state": diagnosis.effective_state,
            "terminal": diagnosis.effective_state in TERMINAL_STATES,
            "liveness": {
                "pid_alive": diagnosis.pid_alive,
                "tmux_alive": diagnosis.tmux_alive,
                "gpu_pid_alive": diagnosis.gpu_pid_alive,
                "lock_owned": diagnosis.lock_owned,
            },
            "reasons": list(diagnosis.reasons),
        }
    )
    return result


def _status(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    run_id = validate_run_id(payload["run_id"])
    with _pinned_run(context, run_id) as (runs, directory):
        result = _status_with_directory(context, run_id, directory)
        _assert_directory_entry(runs, run_id, directory, label="run directory")
        return result


def _validate_nonnegative_integer(value: object, label: str, maximum: int | None = None) -> int:
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        suffix = f" no greater than {maximum}" if maximum is not None else ""
        raise ValueError(f"{label} must be a non-negative integer{suffix}")
    return value


def _log(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    run_id = validate_run_id(payload["run_id"])
    cursor = _validate_nonnegative_integer(payload["cursor"], "cursor")
    max_bytes = _validate_nonnegative_integer(
        payload["max_bytes"], "max_bytes", MAX_LOG_BYTES
    )
    with _pinned_run(context, run_id) as (runs, run_directory):
        logs = run_directory.open_dir("logs")
        try:
            fd = os.open(
                "train.log",
                os.O_RDONLY
                | os.O_CLOEXEC
                | os.O_NONBLOCK
                | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=logs.fd,
            )
            try:
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("train log must be a regular file")
                if cursor > before.st_size:
                    raise ValueError("cursor is beyond the current log size")
                raw = os.pread(fd, max_bytes, cursor)
                after = os.fstat(fd)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise ValueError("train log changed identity while reading")
            finally:
                os.close(fd)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise ValueError("train log is a symlink or non-regular path") from exc
            raise
        status_payload = _status_with_directory(context, run_id, run_directory)
        _assert_directory_entry(
            runs, run_id, run_directory, label="run directory"
        )
    return {
        "status": "OK",
        "run_id": run_id,
        "text": raw.decode("utf-8", errors="replace"),
        "cursor": cursor + len(raw),
        "terminal": status_payload["terminal"],
        "state": status_payload["state"],
        "effective_state": status_payload["effective_state"],
    }


def _reconcile(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    run_id = validate_run_id(payload["run_id"])
    with _pinned_run(context, run_id) as (runs, directory):
        diagnosis = diagnose_run(context, run_id, run_directory=directory)
        if diagnosis.effective_state != "LOST":
            raise ValueError("run is still live or has terminal evidence; refusing reconcile")
        _assert_directory_entry(runs, run_id, directory, label="run directory")
        state_payload = _read_run_state(directory)
        confirmation = diagnose_run(
            context, run_id, run_directory=directory
        )
        if confirmation.effective_state != "LOST":
            raise ValueError(
                "run liveness evidence changed; refusing reconcile"
            )
        timestamp = utc_now()
        state_payload["state"] = "LOST"
        if set(state_payload) == _STATE_KEYS:
            state_payload["updated_at"] = timestamp
            state_payload["finished_at"] = timestamp
            state_payload["error"] = "active run has no liveness or exit evidence"
        atomic_write_json_at(directory, "state.json", state_payload)
        _assert_directory_entry(runs, run_id, directory, label="run directory")
    return {"status": "RECONCILED", "run_id": run_id, "state": "LOST"}


def _list_runs(context: ControlContext) -> dict[str, object]:
    records: list[dict[str, object]] = []
    with PinnedDirectory.open_absolute(context.layout.runs) as runs:
        for name in sorted(os.listdir(runs.fd), key=lambda value: value.encode("utf-8")):
            try:
                run_id = validate_run_id(name)
                directory = runs.open_dir(name)
            except (FileNotFoundError, ValueError):
                continue
            try:
                records.append(_status_with_directory(context, run_id, directory))
                _assert_directory_entry(
                    runs, run_id, directory, label="run directory"
                )
            except (FileNotFoundError, ValueError):
                continue
            finally:
                directory.close()
    return {"status": "OK", "runs": records, "count": len(records)}


def _owner_from_payload(payload: Mapping[str, object]) -> LockOwner:
    expected = {"run_id", "team_user", "hostname", "pid", "started_at", "gpu_id"}
    if set(payload) != expected:
        raise ValueError("lock owner keys do not match exact schema")
    run_id = validate_run_id(payload["run_id"])
    team_user = validate_team_user(payload["team_user"])
    hostname = payload["hostname"]
    pid = payload["pid"]
    started_at = payload["started_at"]
    gpu_id = payload["gpu_id"]
    if not isinstance(hostname, str) or not hostname:
        raise ValueError("lock owner hostname is invalid")
    if type(pid) is not int or pid <= 0:
        raise ValueError("lock owner pid is invalid")
    if not isinstance(started_at, str) or not started_at:
        raise ValueError("lock owner started_at is invalid")
    if type(gpu_id) is not int:
        raise ValueError("lock owner gpu_id is invalid")
    validate_gpu_id(gpu_id)
    return LockOwner(run_id, team_user, hostname, pid, started_at, gpu_id)


def _unlock(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    run_id = validate_run_id(payload["run_id"])
    if payload["stale"] is not True:
        raise ValueError("unlock requires stale=true")
    with _pinned_run(context, run_id) as (runs, run_directory):
        state_payload = _read_run_state(run_directory)
        _assert_directory_entry(
            runs, run_id, run_directory, label="run directory"
        )
        gpu_id = state_payload.get("gpu_id")
        if type(gpu_id) is not int:
            raise ValueError("run state lacks a valid gpu_id")
        backend = state_payload.get("lock_backend")
        if backend != "mkdir":
            raise ValueError("only a stale mkdir lock has removable state")
        with _pinned_layout(context) as (base, _user):
            lock_root = base.open_dir(".gpu-locks")
            try:
                lock_name = f"gpu{gpu_id}.lockdir"
                lock = lock_root.open_dir(lock_name)
                try:
                    owner = _owner_from_payload(
                        read_bounded_json_at(
                            lock, "owner.json", label="lock owner"
                        )
                    )
                    if (
                        owner.run_id != run_id
                        or owner.team_user != context.team_user
                    ):
                        raise ValueError(
                            "stale lock owner does not match requested run"
                        )
                    if not can_unlock_stale(
                        owner,
                        current_hostname=socket.gethostname(),
                        pid_alive=_pid_alive(owner.pid),
                        tmux_alive=_tmux_alive(
                            state_payload.get("session_name")
                        ),
                        stored_state=str(state_payload.get("state")),
                    ):
                        raise ValueError("stale lock evidence is incomplete")
                    _assert_directory_entry(
                        runs,
                        run_id,
                        run_directory,
                        label="run directory",
                    )
                    confirmed_state = _read_run_state(run_directory)
                    if confirmed_state != state_payload:
                        raise ValueError(
                            "run state changed while stale evidence was checked"
                        )
                    if not can_unlock_stale(
                        owner,
                        current_hostname=socket.gethostname(),
                        pid_alive=_pid_alive(owner.pid),
                        tmux_alive=_tmux_alive(
                            confirmed_state.get("session_name")
                        ),
                        stored_state=str(confirmed_state.get("state")),
                    ):
                        raise ValueError("stale lock evidence changed")
                    if _read_run_state(run_directory) != confirmed_state:
                        raise ValueError(
                            "run state changed immediately before unlock"
                        )
                    _remove_owned_directory_entry(
                        lock_root,
                        lock_name,
                        lock,
                        expected_files=frozenset({"owner.json"}),
                        expected_json=owner.to_dict(),
                    )
                finally:
                    lock.close()
            finally:
                lock_root.close()
    return {"status": "UNLOCKED", "run_id": run_id, "gpu_id": gpu_id}


def _hash_artifact(directory: PinnedDirectory, relative: str) -> tuple[int, str]:
    fd = _open_relative_regular(directory, relative)
    try:
        before = os.fstat(fd)
        if before.st_size > MAX_ARTIFACT_BYTES:
            raise ValueError(f"artifact exceeds 64 MiB: {relative}")
        digest = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            if size > MAX_ARTIFACT_BYTES:
                raise ValueError(f"artifact exceeds 64 MiB: {relative}")
        after = os.fstat(fd)
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError(f"artifact changed while hashing: {relative}")
        return size, digest.hexdigest()
    finally:
        os.close(fd)


def _open_relative_regular(directory: PinnedDirectory, relative: str) -> int:
    parts = safe_relative_path(relative).parts
    current = os.dup(directory.fd)
    try:
        for part in parts[:-1]:
            next_fd = os.open(
                part,
                os.O_RDONLY
                | os.O_CLOEXEC
                | os.O_DIRECTORY
                | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=current,
            )
            os.close(current)
            current = next_fd
        fd = os.open(
            parts[-1],
            os.O_RDONLY
            | os.O_CLOEXEC
            | os.O_NONBLOCK
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=current,
        )
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            os.close(fd)
            raise ValueError(f"artifact is not a regular file: {relative}")
        return fd
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise ValueError(f"artifact path contains a symlink: {relative}") from exc
        raise
    finally:
        os.close(current)


def _pull_manifest(
    payload: Mapping[str, object],
    context: ControlContext,
    *,
    include_all: bool = False,
) -> dict[str, object]:
    run_id = validate_run_id(payload["run_id"])
    with _pinned_run(context, run_id) as (runs, directory):
        manifest = read_bounded_json_at(
            directory, "artifact_manifest.json", label="artifact manifest"
        )
        _require_exact_keys(manifest, _ARTIFACT_MANIFEST_KEYS, "artifact manifest")
        if (
            type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != 1
            or manifest["run_id"] != run_id
        ):
            raise ValueError("artifact manifest identity does not match run")
        if manifest["team_user"] != context.team_user:
            raise ValueError("artifact manifest team_user does not match context")
        validate_source_id(manifest["source_id"])
        generated_at = manifest["generated_at"]
        if not isinstance(generated_at, str) or not generated_at:
            raise ValueError("artifact manifest generated_at is invalid")
        raw_entries = manifest["artifacts"]
        if not isinstance(raw_entries, list) or len(raw_entries) > 1024:
            raise ValueError("artifact manifest entries must be a bounded list")
        defaults: list[dict[str, object]] = []
        selected: list[dict[str, object]] = []
        prior: bytes | None = None
        seen: set[str] = set()
        for entry in raw_entries:
            if not isinstance(entry, dict):
                raise ValueError("artifact manifest entry must be an object")
            _require_exact_keys(entry, _ARTIFACT_KEYS, "artifact manifest entry")
            path_value = entry["path"]
            if not isinstance(path_value, str):
                raise ValueError("artifact path must be a string")
            relative = safe_relative_path(path_value).as_posix()
            encoded = relative.encode("utf-8")
            if relative in seen or (prior is not None and encoded <= prior):
                raise ValueError("artifact paths must be unique and UTF-8 sorted")
            prior = encoded
            seen.add(relative)
            size = entry["size_bytes"]
            digest = entry["sha256"]
            kind = entry["kind"]
            pull_default = entry["pull_default"]
            if type(size) is not int or not 0 <= size <= MAX_ARTIFACT_BYTES:
                raise ValueError("artifact size is invalid")
            if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
                raise ValueError("artifact SHA-256 is invalid")
            if not isinstance(kind, str) or kind not in _ARTIFACT_KINDS:
                raise ValueError("artifact kind is invalid")
            if not isinstance(pull_default, bool):
                raise ValueError("artifact pull_default is invalid")
            if pull_default and kind in _NONDEFAULT_ARTIFACT_KINDS:
                raise ValueError(f"artifact kind cannot be pulled by default: {kind}")
            if pull_default:
                actual_size, actual_digest = _hash_artifact(directory, relative)
                if actual_size != size or actual_digest != digest:
                    raise ValueError(f"default artifact does not match manifest: {relative}")
                defaults.append(dict(entry))
            if include_all and not pull_default:
                actual_size, actual_digest = _hash_artifact(directory, relative)
                if actual_size != size or actual_digest != digest:
                    raise ValueError(f"full artifact does not match manifest: {relative}")
            if include_all or pull_default:
                selected.append(dict(entry))
        total = sum(int(entry["size_bytes"]) for entry in defaults)
        claimed = manifest["default_total_size_bytes"]
        if type(claimed) is not int or claimed != total:
            raise ValueError("artifact default total does not match entries")
        if total > MAX_DEFAULT_ARTIFACT_BYTES:
            raise ValueError("default artifacts exceed the 128 MiB total bound")
        _assert_directory_entry(runs, run_id, directory, label="run directory")
    return {
        "status": "OK",
        "run_id": run_id,
        "source_id": manifest["source_id"],
        "artifacts": selected,
        "default_total_size_bytes": total,
        "total_size_bytes": sum(int(entry["size_bytes"]) for entry in selected),
    }


def _probe_control(context: ControlContext) -> dict[str, object]:
    return {
        "status": "PROBED",
        "team_user": context.team_user,
        "remote_base": str(context.remote_base),
        "user_root": str(context.layout.user_root),
        "hostname": socket.gethostname(),
        "python": context.python_executable,
        "tools": {
            name: shutil.which(name) is not None
            for name in ("rsync", "tar", "tmux", "flock", "nvidia-smi")
        },
    }


def _init_control(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]:
    gpu_id_value = payload["gpu_id"]
    if type(gpu_id_value) is not int:
        raise ValueError("gpu_id must be a non-negative integer")
    gpu_id = validate_gpu_id(gpu_id_value)
    config = probe_lock_backends(context.remote_base, gpu_id)
    return {
        "status": "INITIALIZED",
        "lock_root": str(config.lock_root),
        "lock_backend": config.backend,
        "gpu_id": config.gpu_id,
    }


def dispatch(
    payload: Mapping[str, object], *, context: ControlContext
) -> dict[str, object]:
    """Validate one exact action payload and dispatch it fail closed."""
    if not isinstance(payload, Mapping):
        raise ValueError("control payload must be a JSON object")
    action = payload.get("action")
    if not isinstance(action, str) or action not in _ACTION_KEYS:
        raise ValueError(f"unknown action: {action!r}")
    _require_exact_keys(payload, _ACTION_KEYS[action], f"{action} payload")
    _validate_context(context)
    if action == "probe":
        return _probe_control(context)
    if action == "init":
        return _init_control(payload, context)
    if action == "current":
        return _current(context)
    if action == "extract":
        return _extract(payload, context)
    if action == "cleanup-incoming":
        return _cleanup_incoming(payload, context)
    if action == "publish":
        return _publish(payload, context)
    if action == "start":
        return _start(payload, context)
    if action == "status":
        return _status(payload, context)
    if action == "log":
        return _log(payload, context)
    if action == "reconcile":
        return _reconcile(payload, context)
    if action == "list":
        return _list_runs(context)
    if action == "unlock":
        return _unlock(payload, context)
    if action == "pull-manifest":
        return _pull_manifest(payload, context)
    if action == "pull-manifest-full":
        return _pull_manifest(payload, context, include_all=True)
    raise AssertionError("unreachable action")


def _json_no_duplicates(value: str) -> object:
    def build(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = item
        return result

    return json.loads(value, object_pairs_hook=build)


def _installed_context() -> ControlContext:
    installed_file = Path(__file__).resolve()
    if (
        len(installed_file.parents) < 7
        or installed_file.parent.name != "gpu"
        or installed_file.parents[1].name != "scripts"
        or installed_file.parents[3].name != "tools"
    ):
        raise ValueError("control context must be supplied outside an installed tools tree")
    package_root = installed_file.parents[2]
    if not (package_root / "scripts" / "gpu").is_dir():
        raise ValueError("installed control package root is incomplete")
    user_root = installed_file.parents[4]
    if user_root.parent.name != "workspaces":
        raise ValueError("installed control path is outside workspaces/<team_user>")
    remote_base = installed_file.parents[6]
    return ControlContext(
        layout=RemoteLayout.from_user_root(user_root),
        remote_base=remote_base,
        team_user=user_root.name,
        python_executable=sys.executable,
    )


def _context_from_payload(payload: dict[str, object]) -> tuple[dict[str, object], ControlContext]:
    has_base = "remote_base" in payload
    has_team = "team_user" in payload and payload.get("action") != "start"
    if has_base or has_team:
        if not (has_base and has_team):
            raise ValueError("remote_base and team_user must be supplied together")
        raw_base = payload.pop("remote_base")
        raw_team = payload.pop("team_user")
        if not isinstance(raw_base, str):
            raise ValueError("remote_base must be an absolute path string")
        team_user = validate_team_user(raw_team)
        remote_base = Path(raw_base)
        context = ControlContext(
            layout=RemoteLayout.from_user_root(
                remote_base / "workspaces" / team_user
            ),
            remote_base=remote_base,
            team_user=team_user,
            python_executable=sys.executable,
        )
        return payload, context
    return payload, _installed_context()


def main() -> int:
    try:
        raw = sys.stdin.buffer.read(_JSON_LIMIT_BYTES + 1)
        if len(raw) > _JSON_LIMIT_BYTES:
            raise ValueError("control payload exceeds the JSON size bound")
        value = _json_no_duplicates(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("control input must be exactly one JSON object")
        payload, context = _context_from_payload(value)
        result = dispatch(payload, context=context)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        print(
            json.dumps(
                {"status": "ERROR", "error": str(exc)},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 2
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ControlContext",
    "RemoteLayout",
    "deployment_lock",
    "diagnose_run",
    "dispatch",
    "main",
    "start_detached_runner",
    "validate_staging_release",
]
