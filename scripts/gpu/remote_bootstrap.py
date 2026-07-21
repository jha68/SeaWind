#!/usr/bin/env python3
"""Standalone pre-install bootstrap for the BARAM GPU control package."""

from __future__ import annotations

import base64
import binascii
import ctypes
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import subprocess
import sys
import uuid


_TEAM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
_ENCODED_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TOOLS_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STAGING_RE = re.compile(r"^\.staging-[0-9a-f]{32}$")
_SENTINEL = ".baram-user-root.json"
_TOOLS_MANIFEST = ".baram-tools.json"
_MAX_JSON_BYTES = 1024 * 1024
_MAX_TOOL_BYTES = 64 * 1024 * 1024


def _exact_keys(payload: dict[str, object], expected: set[str], label: str) -> None:
    actual = set(payload)
    if actual != expected:
        raise ValueError(
            f"{label} keys do not match exact schema "
            f"(missing={sorted(expected - actual)}, "
            f"unknown={sorted(actual - expected)})"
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


def _decode_payload(value: str) -> dict[str, object]:
    if _ENCODED_RE.fullmatch(value) is None:
        raise ValueError("payload must be unpadded base64url")
    try:
        raw = base64.b64decode(
            value + "=" * (-len(value) % 4), altchars=b"-_", validate=True
        )
    except (binascii.Error, ValueError) as exc:
        raise ValueError("payload is not valid base64url") from exc
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError("payload exceeds the JSON size bound")
    try:
        payload = _json_no_duplicates(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("payload is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    return payload


def _team_user(value: object) -> str:
    if not isinstance(value, str) or _TEAM_RE.fullmatch(value) is None:
        raise ValueError("team_user is not a safe team identifier")
    return value


def _absolute_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{label} must be an absolute path string")
    path = Path(value)
    if (
        not path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts[1:])
        or str(path) != value
    ):
        raise ValueError(f"{label} must be a canonical absolute path")
    return path


def _filesystem_type(path: Path) -> str | None:
    completed = subprocess.run(
        ["stat", "-f", "-c", "%T", str(path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    return value or None


def _probe(payload: dict[str, object]) -> dict[str, object]:
    _exact_keys(payload, {"team_user", "candidates"}, "probe payload")
    team_user = _team_user(payload["team_user"])
    candidates = payload["candidates"]
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 8:
        raise ValueError("candidates must contain between 1 and 8 paths")
    records: list[dict[str, object]] = []
    for raw in candidates:
        candidate = _absolute_path(raw, "candidate")
        exists = candidate.exists()
        realpath = candidate.resolve(strict=True) if exists else None
        is_directory = candidate.is_dir() if exists else False
        free_bytes: int | None = None
        if exists:
            filesystem = os.statvfs(realpath)
            free_bytes = filesystem.f_bavail * filesystem.f_frsize
        records.append(
            {
                "path": str(candidate),
                "realpath": str(realpath) if realpath is not None else None,
                "exists": exists,
                "is_dir": is_directory,
                "writable": bool(
                    is_directory and realpath is not None and os.access(realpath, os.W_OK)
                ),
                "filesystem_type": (
                    _filesystem_type(realpath)
                    if realpath is not None
                    else None
                ),
                "free_bytes": free_bytes,
            }
        )
    tools = {
        name: shutil.which(name) is not None
        for name in ("rsync", "tar", "tmux", "flock", "nvidia-smi")
    }
    return {
        "status": "PROBED",
        "team_user": team_user,
        "hostname": socket.gethostname(),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "tools": tools,
        "candidates": records,
    }


def _directory_flags() -> int:
    return (
        os.O_RDONLY
        | os.O_CLOEXEC
        | os.O_DIRECTORY
        | getattr(os, "O_NOFOLLOW", 0)
    )


def _open_absolute_directory(path: Path) -> int:
    fd = os.open("/", _directory_flags())
    try:
        for component in path.parts[1:]:
            next_fd = os.open(component, _directory_flags(), dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _ensure_child_directory(parent_fd: int, name: str) -> int:
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        pass
    try:
        return os.open(name, _directory_flags(), dir_fd=parent_fd)
    except OSError as exc:
        raise ValueError(f"approved directory is a symlink or non-directory: {name}") from exc


def _json_bytes(payload: dict[str, object]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _validate_personal_sentinel(
    sentinel: object,
    *,
    team_user: str,
    remote_base: Path,
    user_root: Path,
) -> None:
    if not isinstance(sentinel, dict):
        raise ValueError("personal root sentinel must be an object")
    _exact_keys(
        sentinel,
        {
            "schema_version",
            "team_user",
            "remote_base_realpath",
            "user_root",
            "created_at",
        },
        "personal root sentinel",
    )
    if type(sentinel["schema_version"]) is not int or sentinel["schema_version"] != 1:
        raise ValueError("personal root sentinel schema_version must be 1")
    expected = {
        "team_user": team_user,
        "remote_base_realpath": str(remote_base),
        "user_root": str(user_root),
    }
    if any(sentinel[key] != value for key, value in expected.items()):
        raise ValueError("personal root sentinel identity differs")
    if not isinstance(sentinel["created_at"], str) or not sentinel["created_at"]:
        raise ValueError("personal root sentinel created_at is invalid")


def _atomic_write_at(directory_fd: int, name: str, value: bytes) -> None:
    temporary = f".{name}.{uuid.uuid4().hex}.tmp"
    fd: int | None = None
    try:
        fd = os.open(
            temporary,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_CLOEXEC
            | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=directory_fd,
        )
        view = memoryview(value)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short atomic write")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
        os.fsync(directory_fd)
    finally:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass


def _init(payload: dict[str, object]) -> dict[str, object]:
    _exact_keys(
        payload,
        {"team_user", "candidate", "remote_base_realpath"},
        "init payload",
    )
    team_user = _team_user(payload["team_user"])
    candidate = _absolute_path(payload["candidate"], "candidate")
    approved = _absolute_path(payload["remote_base_realpath"], "remote_base_realpath")
    try:
        current = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError("candidate no longer exists") from exc
    if current != approved or not approved.is_dir() or not os.access(approved, os.W_OK):
        raise ValueError("candidate realpath changed since probe")
    if approved.resolve(strict=True) != approved:
        raise ValueError("remote_base_realpath is not canonical")

    base_fd = _open_absolute_directory(approved)
    workspaces_fd: int | None = None
    user_fd: int | None = None
    try:
        workspaces_fd = _ensure_child_directory(base_fd, "workspaces")
        user_fd = _ensure_child_directory(workspaces_fd, team_user)
        user_root = approved / "workspaces" / team_user
        sentinel_identity = {
            "schema_version": 1,
            "team_user": team_user,
            "remote_base_realpath": str(approved),
            "user_root": str(user_root),
        }
        new_sentinel: dict[str, object] | None = None
        try:
            existing_raw = _read_regular_at(
                user_fd, _SENTINEL, limit=_MAX_JSON_BYTES
            )
        except FileNotFoundError:
            new_sentinel = {
                **sentinel_identity,
                "created_at": datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
            }
        else:
            existing = _json_no_duplicates(existing_raw.decode("utf-8"))
            _validate_personal_sentinel(
                existing,
                team_user=team_user,
                remote_base=approved,
                user_root=user_root,
            )
        for name in ("tools", "releases", "runs", "envs", "locks", "incoming"):
            child_fd = _ensure_child_directory(user_fd, name)
            os.close(child_fd)
        if new_sentinel is not None:
            _atomic_write_at(user_fd, _SENTINEL, _json_bytes(new_sentinel))
        return {
            "status": "INITIALIZED",
            "team_user": team_user,
            "remote_base_realpath": str(approved),
            "user_root": str(user_root),
        }
    finally:
        if user_fd is not None:
            os.close(user_fd)
        if workspaces_fd is not None:
            os.close(workspaces_fd)
        os.close(base_fd)


def _read_regular_at(directory_fd: int, name: str, *, limit: int) -> bytes:
    try:
        fd = os.open(
            name,
            os.O_RDONLY
            | os.O_CLOEXEC
            | os.O_NONBLOCK
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=directory_fd,
        )
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"required regular file is unavailable: {name}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError(f"file is not a bounded regular file: {name}")
        chunks: list[bytes] = []
        remaining = limit + 1
        while remaining:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(fd)
        if len(raw) > limit or (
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
            raise ValueError(f"file changed or exceeded its bound: {name}")
        return raw
    finally:
        os.close(fd)


def _safe_relative(value: object) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("tool path must be a relative string")
    path = Path(value)
    if (
        path.is_absolute()
        or not value
        or "\\" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or path.as_posix() != value
    ):
        raise ValueError(f"unsafe tool path: {value!r}")
    return value


def _hash_file_at(directory_fd: int, name: str) -> tuple[int, str]:
    fd = os.open(
        name,
        os.O_RDONLY
        | os.O_CLOEXEC
        | os.O_NONBLOCK
        | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=directory_fd,
    )
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_TOOL_BYTES:
            raise ValueError(f"tool file is not a bounded regular file: {name}")
        digest = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            if size > _MAX_TOOL_BYTES:
                raise ValueError(f"tool file exceeds the size bound: {name}")
        after = os.fstat(fd)
        current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        identity = lambda value: (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )
        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ValueError(f"tool file changed while hashing: {name}")
        return size, digest.hexdigest()
    finally:
        os.close(fd)


def _scan_tool_tree(directory_fd: int, prefix: str = "") -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for name in sorted(os.listdir(directory_fd), key=lambda value: value.encode("utf-8")):
        relative = f"{prefix}/{name}" if prefix else name
        if relative == _TOOLS_MANIFEST:
            continue
        metadata = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISDIR(metadata.st_mode):
            child_fd = os.open(name, _directory_flags(), dir_fd=directory_fd)
            try:
                opened = os.fstat(child_fd)
                if (opened.st_dev, opened.st_ino, opened.st_mode) != (
                    metadata.st_dev,
                    metadata.st_ino,
                    metadata.st_mode,
                ):
                    raise ValueError(f"tool directory changed while scanning: {relative}")
                entries.extend(_scan_tool_tree(child_fd, relative))
                current = os.stat(
                    name, dir_fd=directory_fd, follow_symlinks=False
                )
                if (
                    current.st_dev,
                    current.st_ino,
                    current.st_mode,
                    current.st_mtime_ns,
                    current.st_ctime_ns,
                ) != (
                    metadata.st_dev,
                    metadata.st_ino,
                    metadata.st_mode,
                    metadata.st_mtime_ns,
                    metadata.st_ctime_ns,
                ):
                    raise ValueError(f"tool directory changed while scanning: {relative}")
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(metadata.st_mode):
            size, digest = _hash_file_at(directory_fd, name)
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if (
                current.st_dev,
                current.st_ino,
                current.st_mode,
                current.st_size,
                current.st_mtime_ns,
                current.st_ctime_ns,
            ) != (
                metadata.st_dev,
                metadata.st_ino,
                metadata.st_mode,
                metadata.st_size,
                metadata.st_mtime_ns,
                metadata.st_ctime_ns,
            ):
                raise ValueError(f"tool file changed while scanning: {relative}")
            entries.append(
                {
                    "path": relative,
                    "mode": stat.S_IMODE(metadata.st_mode),
                    "size_bytes": size,
                    "sha256": digest,
                }
            )
        else:
            raise ValueError(f"tool staging contains a symlink or special file: {relative}")
    entries.sort(key=lambda entry: str(entry["path"]).encode("utf-8"))
    return entries


def _validate_tool_manifest(staging_fd: int) -> tuple[str, dict[str, object]]:
    raw = _read_regular_at(staging_fd, _TOOLS_MANIFEST, limit=_MAX_JSON_BYTES)
    try:
        payload = _json_no_duplicates(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("tool manifest is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("tool manifest must be an object")
    _exact_keys(payload, {"schema_version", "tools_id", "files"}, "tool manifest")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("tool manifest schema_version must be 1")
    tools_id = payload["tools_id"]
    if not isinstance(tools_id, str) or _TOOLS_ID_RE.fullmatch(tools_id) is None:
        raise ValueError("tools_id is invalid")
    files = payload["files"]
    if not isinstance(files, list) or not files or len(files) > 1024:
        raise ValueError("tool manifest files must be a bounded non-empty list")
    normalized: list[dict[str, object]] = []
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("tool manifest file entry must be an object")
        _exact_keys(
            entry,
            {"path", "mode", "size_bytes", "sha256"},
            "tool manifest file",
        )
        path = _safe_relative(entry["path"])
        mode = entry["mode"]
        size = entry["size_bytes"]
        digest = entry["sha256"]
        if type(mode) is not int or not 0 <= mode <= 0o777:
            raise ValueError(f"tool manifest mode is invalid: {path}")
        if type(size) is not int or not 0 <= size <= _MAX_TOOL_BYTES:
            raise ValueError(f"tool manifest size is invalid: {path}")
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise ValueError(f"tool manifest hash is invalid: {path}")
        normalized.append(
            {"path": path, "mode": mode, "size_bytes": size, "sha256": digest}
        )
    ordered = sorted(normalized, key=lambda entry: str(entry["path"]).encode("utf-8"))
    if normalized != ordered or len({entry["path"] for entry in normalized}) != len(normalized):
        raise ValueError("tool manifest paths must be unique and UTF-8 sorted")
    identity = {"schema_version": 1, "files": normalized}
    expected_tools_id = hashlib.sha256(
        json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    if tools_id != expected_tools_id:
        raise ValueError("tools_id does not match the canonical tool manifest")
    actual = _scan_tool_tree(staging_fd)
    if actual != normalized:
        raise ValueError("tool staging file set, size, or hash does not match manifest")
    if _read_regular_at(
        staging_fd, _TOOLS_MANIFEST, limit=_MAX_JSON_BYTES
    ) != raw:
        raise ValueError("tool manifest changed during staging validation")
    return tools_id, payload


def _rename_noreplace_at(directory_fd: int, source: str, destination: str) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(library, "renameat2", None)
    if renameat2 is None:
        _rename_noreplace_fallback_at(directory_fd, source, destination)
        return
    result = renameat2(
        directory_fd,
        os.fsencode(source),
        directory_fd,
        os.fsencode(destination),
        1,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.ENOENT:
            raise FileNotFoundError(source)
        if error_number == errno.EEXIST:
            raise FileExistsError(destination)
        if error_number in {
            errno.EINVAL,
            errno.ENOSYS,
            getattr(errno, "EOPNOTSUPP", errno.EINVAL),
        }:
            _rename_noreplace_fallback_at(directory_fd, source, destination)
            return
        raise OSError(error_number, os.strerror(error_number))


def _rename_noreplace_fallback_at(
    directory_fd: int, source: str, destination: str
) -> None:
    """Publish a non-empty directory on filesystems lacking renameat2 flags."""
    try:
        os.stat(destination, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(destination)
    try:
        os.rename(
            source,
            destination,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
    except OSError as exc:
        if exc.errno in {errno.EEXIST, errno.ENOTEMPTY}:
            raise FileExistsError(destination) from exc
        raise


def _install_tools(payload: dict[str, object]) -> dict[str, object]:
    _exact_keys(
        payload,
        {"team_user", "remote_base_realpath", "staging_name"},
        "install-tools payload",
    )
    team_user = _team_user(payload["team_user"])
    base = _absolute_path(payload["remote_base_realpath"], "remote_base_realpath")
    if base.resolve(strict=True) != base:
        raise ValueError("remote_base_realpath must be canonical and existing")
    staging_name = payload["staging_name"]
    if not isinstance(staging_name, str) or _STAGING_RE.fullmatch(staging_name) is None:
        raise ValueError("staging_name must be .staging- plus 32 lowercase hex digits")
    user_root = base / "workspaces" / team_user
    staging = user_root / "tools" / staging_name

    user_fd = _open_absolute_directory(user_root)
    tools_fd: int | None = None
    staging_fd: int | None = None
    try:
        sentinel_raw = _read_regular_at(user_fd, _SENTINEL, limit=_MAX_JSON_BYTES)
        sentinel = _json_no_duplicates(sentinel_raw.decode("utf-8"))
        _validate_personal_sentinel(
            sentinel,
            team_user=team_user,
            remote_base=base,
            user_root=user_root,
        )
        assert isinstance(sentinel, dict)
        sentinel_base = _absolute_path(
            sentinel["remote_base_realpath"], "sentinel remote base"
        )
        if sentinel_base != base or user_root != base / "workspaces" / team_user:
            raise ValueError("user_root is outside the sentinel-approved base")

        tools_fd = os.open("tools", _directory_flags(), dir_fd=user_fd)
        staging_fd = os.open(staging_name, _directory_flags(), dir_fd=tools_fd)
        tools_id, _manifest = _validate_tool_manifest(staging_fd)
        try:
            os.stat(tools_id, dir_fd=tools_fd, follow_symlinks=False)
        except FileNotFoundError:
            current_staging = os.stat(
                staging_name, dir_fd=tools_fd, follow_symlinks=False
            )
            if (
                not stat.S_ISDIR(current_staging.st_mode)
                or (current_staging.st_dev, current_staging.st_ino)
                != (os.fstat(staging_fd).st_dev, os.fstat(staging_fd).st_ino)
            ):
                raise ValueError("tool staging identity changed before publication")
            _rename_noreplace_at(tools_fd, staging_name, tools_id)
            published = os.stat(
                tools_id, dir_fd=tools_fd, follow_symlinks=False
            )
            if (
                not stat.S_ISDIR(published.st_mode)
                or (published.st_dev, published.st_ino)
                != (os.fstat(staging_fd).st_dev, os.fstat(staging_fd).st_ino)
            ):
                raise RuntimeError("tool publication moved an unexpected directory")
            _validate_tool_manifest(staging_fd)
            published_identity = (published.st_dev, published.st_ino)
            status_value = "INSTALLED"
        else:
            target_fd = os.open(tools_id, _directory_flags(), dir_fd=tools_fd)
            try:
                existing_id, _existing_manifest = _validate_tool_manifest(target_fd)
                target_metadata = os.fstat(target_fd)
                published_identity = (
                    target_metadata.st_dev,
                    target_metadata.st_ino,
                )
            finally:
                os.close(target_fd)
            if existing_id != tools_id:
                raise ValueError("existing tools target does not match tools_id")
            status_value = "ALREADY_PRESENT"
        current_target = os.stat(
            tools_id, dir_fd=tools_fd, follow_symlinks=False
        )
        if (
            not stat.S_ISDIR(current_target.st_mode)
            or (current_target.st_dev, current_target.st_ino)
            != published_identity
        ):
            raise ValueError("published tools target identity changed")
        temporary = f".current-{uuid.uuid4().hex}"
        try:
            os.symlink(tools_id, temporary, dir_fd=tools_fd)
            os.replace(temporary, "current", src_dir_fd=tools_fd, dst_dir_fd=tools_fd)
            os.fsync(tools_fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=tools_fd)
            except FileNotFoundError:
                pass
        return {
            "status": status_value,
            "tools_id": tools_id,
            "current": str(user_root / "tools" / "current"),
        }
    finally:
        if staging_fd is not None:
            os.close(staging_fd)
        if tools_fd is not None:
            os.close(tools_fd)
        os.close(user_fd)


def _run(action: str, payload: dict[str, object]) -> dict[str, object]:
    if action == "probe":
        return _probe(payload)
    if action == "init":
        return _init(payload)
    if action == "install-tools":
        return _install_tools(payload)
    raise ValueError("action must be probe, init, or install-tools")


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: remote_bootstrap.py ACTION BASE64URL_JSON", file=sys.stderr)
        return 2
    action, encoded = sys.argv[1:]
    try:
        result = _run(action, _decode_payload(encoded))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        print(json.dumps({"status": "ERROR", "error": str(exc)}, separators=(",", ":")))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
