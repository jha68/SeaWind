"""Atomic run state, artifact, and cross-process GPU lock contracts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import time
from types import MappingProxyType
from typing import Literal, TypeAlias
import uuid

from scripts.gpu.baram_contract import (
    safe_relative_path,
    validate_gpu_id,
    validate_run_id,
    validate_source_id,
    validate_team_user,
)


RUN_STATES = frozenset(
    {
        "PENDING",
        "STARTING",
        "RUNNING",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "LOST",
    }
)
TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "LOST"})
RESERVED_ENV = frozenset(
    {
        "PATH",
        "PYTHONPATH",
        "LD_PRELOAD",
        "CUDA_VISIBLE_DEVICES",
        "OUTPUT_DIR",
    }
)

MAX_ARG_COUNT = 256
MAX_ARG_BYTES = 16 * 1024
MAX_ARG_TOTAL_BYTES = 64 * 1024
MAX_ENV_COUNT = 128
MAX_ENV_VALUE_BYTES = 16 * 1024
MAX_ENV_TOTAL_BYTES = 64 * 1024
MAX_ERROR_CHARS = 4096
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_DEFAULT_ARTIFACT_BYTES = 128 * 1024 * 1024

_REQUEST_KEYS = frozenset(
    {"run_id", "team_user", "gpu_id", "source_id", "argv", "env"}
)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_EXPLICIT_ARTIFACT_KINDS = frozenset(
    {"metrics", "submission", "model", "row_predictions", "other"}
)
_RUNNER_ARTIFACTS = (
    ("run_meta.json", "metadata", True),
    ("state.json", "state", True),
    ("logs/train.log", "log", True),
    ("exit_code.txt", "state", True),
)
_ARTIFACT_REQUEST_KEYS = frozenset({"artifacts"})
_ARTIFACT_ENTRY_KEYS = frozenset({"path", "kind", "pull_default"})
_LOCK_BACKEND_KEYS = frozenset({"lock_root", "backend", "gpu_id"})
_JSON_LIMIT_BYTES = 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024

RunStateName: TypeAlias = Literal[
    "PENDING",
    "STARTING",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "CANCELLED",
    "LOST",
]
ArtifactKind: TypeAlias = Literal[
    "metrics",
    "submission",
    "model",
    "row_predictions",
    "other",
    "metadata",
    "state",
    "log",
]


@dataclass(frozen=True)
class RunRequest:
    run_id: str
    team_user: str
    gpu_id: int
    source_id: str
    argv: tuple[str, ...]
    env: Mapping[str, str]

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "RunRequest":
        if not isinstance(payload, Mapping):
            raise ValueError("run request must be a JSON object")
        _require_exact_keys(payload, _REQUEST_KEYS, "run request")

        team_user = validate_team_user(payload["team_user"])
        run_id = validate_run_id(payload["run_id"])
        if not run_id.startswith(team_user + "_"):
            raise ValueError("run_id must match team_user")
        source_id = validate_source_id(payload["source_id"])
        raw_gpu_id = payload["gpu_id"]
        if not isinstance(raw_gpu_id, int) or isinstance(raw_gpu_id, bool):
            raise ValueError("GPU_ID must be a non-negative integer")
        gpu_id = validate_gpu_id(raw_gpu_id)

        raw_argv = payload["argv"]
        if not isinstance(raw_argv, list):
            raise ValueError("argv must be a string list")
        if not 1 <= len(raw_argv) <= MAX_ARG_COUNT:
            raise ValueError("argv must contain between 1 and 256 elements")
        argv: list[str] = []
        argv_total = 0
        for index, value in enumerate(raw_argv):
            if not isinstance(value, str):
                raise ValueError(f"argv[{index}] must be a string")
            if "\0" in value:
                raise ValueError(f"argv[{index}] contains NUL")
            encoded = value.encode("utf-8")
            if len(encoded) > MAX_ARG_BYTES:
                raise ValueError(f"argv[{index}] exceeds 16 KiB")
            if index == 0 and not value:
                raise ValueError("argv[0] must be non-empty")
            argv_total += len(encoded)
            argv.append(value)
        if argv_total > MAX_ARG_TOTAL_BYTES:
            raise ValueError("argv exceeds the 64 KiB total bound")

        raw_env = payload["env"]
        if not isinstance(raw_env, dict):
            raise ValueError("environment must be a JSON object")
        if len(raw_env) > MAX_ENV_COUNT:
            raise ValueError("environment exceeds 128 entries")
        env: dict[str, str] = {}
        env_total = 0
        for key, value in raw_env.items():
            if not isinstance(key, str) or _ENV_KEY_RE.fullmatch(key) is None:
                raise ValueError("environment key is invalid")
            if key in RESERVED_ENV:
                raise ValueError(f"reserved environment key is forbidden: {key}")
            if not isinstance(value, str):
                raise ValueError(f"environment value for {key} must be a string")
            if "\0" in value:
                raise ValueError(f"environment value for {key} contains NUL")
            encoded_value = value.encode("utf-8")
            if len(encoded_value) > MAX_ENV_VALUE_BYTES:
                raise ValueError(f"environment value for {key} exceeds 16 KiB")
            env_total += len(key.encode("utf-8")) + len(encoded_value)
            env[key] = value
        if env_total > MAX_ENV_TOTAL_BYTES:
            raise ValueError("environment exceeds the 64 KiB total bound")

        return cls(
            run_id=run_id,
            team_user=team_user,
            gpu_id=gpu_id,
            source_id=source_id,
            argv=tuple(argv),
            env=MappingProxyType(env),
        )


@dataclass(frozen=True)
class LockConfig:
    lock_root: Path
    backend: Literal["flock", "mkdir"]
    gpu_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.lock_root, Path):
            raise ValueError("lock_root must be a Path")
        if self.backend not in {"flock", "mkdir"}:
            raise ValueError("lock backend must be flock or mkdir")
        if not isinstance(self.gpu_id, int) or isinstance(self.gpu_id, bool):
            raise ValueError("GPU_ID must be a non-negative integer")
        validate_gpu_id(self.gpu_id)


@dataclass(frozen=True)
class LockOwner:
    run_id: str
    team_user: str
    hostname: str
    pid: int
    started_at: str
    gpu_id: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RunState:
    schema_version: Literal[1]
    state: RunStateName
    run_id: str
    team_user: str
    gpu_id: int
    source_id: str
    session_name: str
    hostname: str
    runner_pid: int
    child_pid: int | None
    lock_backend: Literal["flock", "mkdir"]
    started_at: str
    updated_at: str
    finished_at: str | None
    exit_code: int | None
    error: str | None
    artifact_error: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StateDiagnosis:
    persisted_state: RunStateName
    effective_state: RunStateName
    reasons: tuple[str, ...]
    pid_alive: bool
    tmux_alive: bool
    gpu_pid_alive: bool
    lock_owned: bool
    exit_code: int | None


@dataclass(frozen=True)
class ArtifactEntry:
    path: str
    kind: ArtifactKind
    size_bytes: int
    sha256: str
    pull_default: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def utc_now() -> str:
    """Return a canonical UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class PinnedDirectory:
    """An opened directory whose identity survives ancestor renames."""

    def __init__(self, path: Path, fd: int) -> None:
        metadata = os.fstat(fd)
        if not stat.S_ISDIR(metadata.st_mode):
            os.close(fd)
            raise ValueError(f"pinned path is not a directory: {path}")
        self.path = path
        self.fd = fd
        self.identity = (metadata.st_dev, metadata.st_ino)

    @classmethod
    def open_absolute(cls, path: Path) -> "PinnedDirectory":
        """Open every component without following symlinks and retain the leaf."""
        if not isinstance(path, Path) or not path.is_absolute():
            raise ValueError("directory path must be an absolute Path")
        parts = path.parts
        if any(part in {"", ".", ".."} for part in parts[1:]):
            raise ValueError("directory path must be lexically canonical")
        flags = (
            os.O_RDONLY
            | os.O_CLOEXEC
            | os.O_DIRECTORY
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.open("/", flags)
        try:
            for component in parts[1:]:
                try:
                    next_fd = os.open(component, flags, dir_fd=fd)
                except OSError as exc:
                    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                        raise ValueError(
                            f"directory path contains a symlink or non-directory: {path}"
                        ) from exc
                    raise
                os.close(fd)
                fd = next_fd
        except BaseException:
            os.close(fd)
            raise
        return cls(path, fd)

    def open_dir(self, relative: str) -> "PinnedDirectory":
        """Open a descendant directory relative to this retained descriptor."""
        parts = safe_relative_path(relative).parts
        flags = (
            os.O_RDONLY
            | os.O_CLOEXEC
            | os.O_DIRECTORY
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.dup(self.fd)
        try:
            for component in parts:
                try:
                    next_fd = os.open(component, flags, dir_fd=fd)
                except OSError as exc:
                    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                        raise ValueError(
                            "directory path contains a symlink or non-directory: "
                            f"{relative}"
                        ) from exc
                    raise
                os.close(fd)
                fd = next_fd
        except BaseException:
            os.close(fd)
            raise
        return type(self)(self.path.joinpath(*parts), fd)

    def ensure_dir(self, name: str, mode: int = 0o700) -> "PinnedDirectory":
        """Create, then pin, one direct non-symlink child directory."""
        _require_leaf_name(name)
        try:
            os.mkdir(name, mode=mode, dir_fd=self.fd)
        except FileExistsError:
            pass
        return self.open_dir(name)

    @property
    def proc_path(self) -> str:
        return f"/proc/self/fd/{self.fd}"

    def same_identity(self, other: "PinnedDirectory") -> bool:
        return self.identity == other.identity

    def close(self) -> None:
        fd = self.fd
        if fd < 0:
            return
        self.fd = -1
        os.close(fd)

    def __enter__(self) -> "PinnedDirectory":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self.close()


def read_bounded_file_at(
    directory: PinnedDirectory,
    relative: str,
    *,
    label: str,
    max_bytes: int,
) -> bytes:
    """Read a stable regular file through a pinned directory descriptor."""
    fd = _open_relative_file_at(directory.fd, relative)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} must be a regular file")
        if before.st_size > max_bytes:
            raise ValueError(f"{label} exceeds the size bound")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining:
            chunk = os.read(fd, min(_HASH_CHUNK_BYTES, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if len(raw) > max_bytes:
            raise ValueError(f"{label} exceeds the size bound")
        after = os.fstat(fd)
        if _file_identity(before) != _file_identity(after):
            raise ValueError(f"{label} changed while it was read")
        return raw
    finally:
        os.close(fd)


def read_bounded_json_at(
    directory: PinnedDirectory,
    relative: str,
    *,
    label: str,
    max_bytes: int = _JSON_LIMIT_BYTES,
) -> dict[str, object]:
    """Read one exact bounded UTF-8 JSON object from a pinned directory."""
    raw = read_bounded_file_at(
        directory, relative, label=label, max_bytes=max_bytes
    )
    try:
        payload = _json_loads_no_duplicates(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def atomic_write_file_at(
    directory: PinnedDirectory,
    name: str,
    value: bytes,
    *,
    mode: int = 0o600,
) -> None:
    """Atomically replace one direct child of a pinned directory."""
    _require_leaf_name(name)
    temporary = f".{name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    fd: int | None = None
    try:
        fd = os.open(
            temporary,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_CLOEXEC
            | getattr(os, "O_NOFOLLOW", 0),
            mode,
            dir_fd=directory.fd,
        )
        view = memoryview(value)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short atomic file write")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.rename(temporary, name, src_dir_fd=directory.fd, dst_dir_fd=directory.fd)
        os.fsync(directory.fd)
    finally:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(temporary, dir_fd=directory.fd)
        except FileNotFoundError:
            pass


def atomic_write_json_at(
    directory: PinnedDirectory, name: str, payload: Mapping[str, object]
) -> None:
    """Atomically write JSON relative to a pinned directory."""
    atomic_write_file_at(directory, name, _json_bytes(payload))


def atomic_write_text_at(
    directory: PinnedDirectory, name: str, value: str
) -> None:
    """Atomically write UTF-8 text relative to a pinned directory."""
    atomic_write_file_at(directory, name, value.encode("utf-8"))


def load_run_request(path: Path) -> RunRequest:
    """Load one exact, bounded request JSON document without following a symlink."""
    with PinnedDirectory.open_absolute(path.parent) as directory:
        return RunRequest.from_dict(
            read_bounded_json_at(
                directory,
                path.name,
                label="run request",
                max_bytes=_JSON_LIMIT_BYTES,
            )
        )


def diagnose_state(
    *,
    stored_state: str,
    pid_alive: bool,
    tmux_alive: bool,
    gpu_pid_alive: bool,
    lock_owned: bool,
    exit_code: int | None,
) -> StateDiagnosis:
    """Derive an effective state from evidence without mutating persisted state."""
    if stored_state not in RUN_STATES:
        raise ValueError(f"unknown run state: {stored_state!r}")
    if any(
        not isinstance(value, bool)
        for value in (pid_alive, tmux_alive, gpu_pid_alive, lock_owned)
    ):
        raise ValueError("liveness evidence must be boolean")
    if exit_code is not None and (
        not isinstance(exit_code, int) or isinstance(exit_code, bool)
    ):
        raise ValueError("exit_code must be an integer or null")

    persisted = stored_state
    effective = persisted
    reasons: list[str] = []
    if persisted in TERMINAL_STATES:
        reasons.append("persisted state is terminal")
    elif exit_code is not None:
        effective = "SUCCEEDED" if exit_code == 0 else "FAILED"
        reasons.append("exit code provides terminal evidence")
    elif pid_alive or tmux_alive or gpu_pid_alive or lock_owned:
        reasons.append("at least one liveness signal is present")
    else:
        effective = "LOST"
        reasons.append("active state has no liveness or exit evidence")
    return StateDiagnosis(
        persisted_state=persisted,  # type: ignore[arg-type]
        effective_state=effective,  # type: ignore[arg-type]
        reasons=tuple(reasons),
        pid_alive=pid_alive,
        tmux_alive=tmux_alive,
        gpu_pid_alive=gpu_pid_alive,
        lock_owned=lock_owned,
        exit_code=exit_code,
    )


class FlockLock:
    """A non-blocking advisory file lock, optionally carrying owner metadata."""

    def __init__(
        self,
        path: Path,
        owner: LockOwner | None = None,
        *,
        directory: PinnedDirectory | None = None,
    ) -> None:
        self.path = path
        self.owner = owner
        self._handle = None
        self._provided_directory = directory
        self._directory: PinnedDirectory | None = None

    def __enter__(self) -> "FlockLock":
        _require_leaf_name(self.path.name)
        if self._provided_directory is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            directory = PinnedDirectory.open_absolute(self.path.parent)
        else:
            directory = PinnedDirectory(
                self._provided_directory.path,
                os.dup(self._provided_directory.fd),
            )
        self._directory = directory
        try:
            fd = os.open(
                self.path.name,
                os.O_RDWR
                | os.O_CREAT
                | os.O_CLOEXEC
                | os.O_NONBLOCK
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=directory.fd,
            )
        except BaseException:
            directory.close()
            self._directory = None
            raise
        opened = os.fstat(fd)
        try:
            current = os.stat(
                self.path.name, dir_fd=directory.fd, follow_symlinks=False
            )
        except OSError:
            os.close(fd)
            directory.close()
            self._directory = None
            raise
        if (
            not stat.S_ISREG(opened.st_mode)
            or not stat.S_ISREG(current.st_mode)
            or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
        ):
            os.close(fd)
            directory.close()
            self._directory = None
            raise ValueError("flock path must be one stable regular file")
        handle = os.fdopen(fd, "r+b", buffering=0)
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            directory.close()
            self._directory = None
            raise
        self._handle = handle
        if self.owner is not None:
            try:
                payload = _json_bytes(self.owner.to_dict())
                handle.seek(0)
                handle.truncate()
                handle.write(payload)
                os.fsync(handle.fileno())
            except BaseException:
                self._handle = None
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                finally:
                    handle.close()
                    directory.close()
                    self._directory = None
                raise
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            if self.owner is not None:
                handle.seek(0)
                handle.truncate()
                os.fsync(handle.fileno())
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
            directory = self._directory
            self._directory = None
            if directory is not None:
                directory.close()


class MkdirLock:
    """A non-blocking atomic-directory lock that never clears prior state."""

    def __init__(
        self,
        path: Path,
        owner: LockOwner,
        *,
        directory: PinnedDirectory | None = None,
    ) -> None:
        self.path = path
        self.owner = owner
        self._acquired = False
        self._provided_directory = directory
        self._parent: PinnedDirectory | None = None
        self._lock_directory: PinnedDirectory | None = None
        self._created_identity: tuple[int, int] | None = None

    def __enter__(self) -> "MkdirLock":
        _require_leaf_name(self.path.name)
        if self._provided_directory is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            parent = PinnedDirectory.open_absolute(self.path.parent)
        else:
            parent = PinnedDirectory(
                self._provided_directory.path,
                os.dup(self._provided_directory.fd),
            )
        self._parent = parent
        try:
            os.mkdir(self.path.name, 0o700, dir_fd=parent.fd)
        except FileExistsError as exc:
            parent.close()
            self._parent = None
            raise BlockingIOError(
                errno.EWOULDBLOCK, "GPU lock is already owned", str(self.path)
            ) from exc
        except BaseException:
            parent.close()
            self._parent = None
            raise
        self._acquired = True
        try:
            lock_fd = os.open(
                self.path.name,
                os.O_RDONLY
                | os.O_CLOEXEC
                | os.O_DIRECTORY
                | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=parent.fd,
            )
            lock_directory = PinnedDirectory(self.path, lock_fd)
            self._lock_directory = lock_directory
            self._created_identity = lock_directory.identity
            atomic_write_json_at(
                lock_directory, "owner.json", self.owner.to_dict()
            )
        except BaseException as primary_error:
            try:
                self._remove_created_lock_if_still_linked()
            except BaseException as cleanup_error:
                raise primary_error from cleanup_error
            finally:
                self._acquired = False
                self._close_descriptors()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        active_exception = exc_type is not None
        if not self._acquired:
            return
        try:
            lock_directory = self._required_lock_directory()
            stored = read_bounded_json_at(
                lock_directory, "owner.json", label="lock owner"
            )
            if stored != self.owner.to_dict():
                if not active_exception:
                    raise RuntimeError("mkdir lock owner metadata changed")
                return
            names = set(os.listdir(lock_directory.fd))
            if names != {"owner.json"}:
                if not active_exception:
                    raise RuntimeError("mkdir lock directory contents changed")
                return
            exchange = self._exchange_created_entry()
            if exchange is None:
                if not active_exception:
                    raise RuntimeError("mkdir lock directory identity was replaced")
                return
            quarantine, placeholder = exchange
            self._complete_owned_release(quarantine, placeholder)
        except FileNotFoundError:
            if not active_exception:
                raise RuntimeError("mkdir lock disappeared while owned")
        finally:
            self._acquired = False
            self._close_descriptors()

    def _remove_created_lock_if_still_linked(self) -> None:
        if not self._acquired:
            return
        exchange = self._exchange_created_entry()
        if exchange is None:
            self._acquired = False
            return
        quarantine, placeholder = exchange
        lock_directory = self._lock_directory
        if lock_directory is not None:
            try:
                os.unlink("owner.json", dir_fd=lock_directory.fd)
            except FileNotFoundError:
                pass
        parent = self._required_parent()
        try:
            os.rmdir(quarantine, dir_fd=parent.fd)
            self._remove_empty_directory_if_identity(
                self.path.name, placeholder
            )
        finally:
            placeholder.close()
        self._acquired = False

    def _exchange_created_entry(
        self,
    ) -> tuple[str, PinnedDirectory] | None:
        """Exchange the canonical entry with a placeholder without a name gap."""
        parent = self._required_parent()
        quarantine = f".{self.path.name}.{uuid.uuid4().hex}.release"
        os.mkdir(quarantine, 0o700, dir_fd=parent.fd)
        placeholder = parent.open_dir(quarantine)
        try:
            _rename_exchange_at(parent.fd, self.path.name, quarantine)
        except BaseException as exchange_error:
            cleanup_error: BaseException | None = None
            try:
                try:
                    _rename_noreplace_at(
                        parent.fd, quarantine, self.path.name
                    )
                except FileExistsError:
                    self._remove_empty_directory_if_identity(
                        quarantine, placeholder
                    )
            except BaseException as error:
                cleanup_error = error
            finally:
                placeholder.close()
            failure = RuntimeError("mkdir lock exchange failed")
            if cleanup_error is not None:
                raise failure from cleanup_error
            raise failure from exchange_error
        try:
            current = os.stat(
                quarantine, dir_fd=parent.fd, follow_symlinks=False
            )
            if (
                stat.S_ISDIR(current.st_mode)
                and (current.st_dev, current.st_ino) == self._created_identity
            ):
                return quarantine, placeholder
            try:
                _rename_exchange_at(parent.fd, self.path.name, quarantine)
            except BaseException as restoration_error:
                raise OSError(
                    errno.EIO,
                    "mkdir lock replacement restore exchange failed",
                ) from restoration_error
            self._remove_empty_directory_if_identity(
                quarantine, placeholder
            )
            placeholder.close()
            return None
        except BaseException:
            placeholder.close()
            raise

    def _complete_owned_release(
        self, quarantine: str, placeholder: PinnedDirectory
    ) -> None:
        lock_directory = self._required_lock_directory()
        parent = self._required_parent()
        try:
            os.unlink("owner.json", dir_fd=lock_directory.fd)
            os.rmdir(quarantine, dir_fd=parent.fd)
            try:
                self._remove_empty_directory_if_identity(
                    self.path.name, placeholder
                )
            except BaseException as release_error:
                raise RuntimeError(
                    "mkdir canonical placeholder release failed"
                ) from release_error
        finally:
            placeholder.close()

    def _remove_empty_directory_if_identity(
        self, name: str, directory: PinnedDirectory
    ) -> None:
        parent = self._required_parent()
        current = os.stat(name, dir_fd=parent.fd, follow_symlinks=False)
        if (
            not stat.S_ISDIR(current.st_mode)
            or (current.st_dev, current.st_ino) != directory.identity
        ):
            raise RuntimeError("mkdir release placeholder identity changed")
        if os.listdir(directory.fd):
            raise RuntimeError("mkdir release placeholder contents changed")
        os.rmdir(name, dir_fd=parent.fd)

    def _required_parent(self) -> PinnedDirectory:
        if self._parent is None:
            raise RuntimeError("mkdir lock parent descriptor is unavailable")
        return self._parent

    def _required_lock_directory(self) -> PinnedDirectory:
        if self._lock_directory is None:
            raise RuntimeError("mkdir lock directory descriptor is unavailable")
        return self._lock_directory

    def _close_descriptors(self) -> None:
        if self._lock_directory is not None:
            self._lock_directory.close()
            self._lock_directory = None
        if self._parent is not None:
            self._parent.close()
            self._parent = None


@contextmanager
def acquire_gpu_lock(
    config: LockConfig,
    request: RunRequest,
    *,
    lock_directory: PinnedDirectory | None = None,
) -> Iterator[LockOwner]:
    """Acquire the selected shared-GPU lock and yield its exact owner record."""
    if config.gpu_id != request.gpu_id:
        raise ValueError("lock GPU_ID does not match run request")
    if lock_directory is None:
        config.lock_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        _require_real_directory(config.lock_root, "lock_root")
    owner = LockOwner(
        run_id=request.run_id,
        team_user=request.team_user,
        hostname=socket.gethostname(),
        pid=os.getpid(),
        started_at=utc_now(),
        gpu_id=request.gpu_id,
    )
    if config.backend == "flock":
        lock = FlockLock(
            config.lock_root / f"gpu{config.gpu_id}.lock",
            owner,
            directory=lock_directory,
        )
    else:
        lock = MkdirLock(
            config.lock_root / f"gpu{config.gpu_id}.lockdir",
            owner,
            directory=lock_directory,
        )
    with lock:
        yield owner


def can_unlock_stale(
    owner: LockOwner,
    *,
    current_hostname: str,
    pid_alive: bool,
    tmux_alive: bool,
    stored_state: str,
) -> bool:
    """Return true only for the complete fail-closed stale-lock evidence set."""
    return (
        owner.hostname == current_hostname
        and not pid_alive
        and not tmux_alive
        and stored_state in TERMINAL_STATES
    )


def verify_lock_backend_identity(
    lock_directory: PinnedDirectory, config: LockConfig
) -> None:
    """Authenticate ``backend.json`` against the exact selected lock identity."""
    payload = read_bounded_json_at(
        lock_directory, "backend.json", label="verified lock backend"
    )
    _require_exact_keys(payload, _LOCK_BACKEND_KEYS, "verified lock backend")
    if (
        not isinstance(payload["lock_root"], str)
        or not isinstance(payload["backend"], str)
        or not isinstance(payload["gpu_id"], int)
        or isinstance(payload["gpu_id"], bool)
    ):
        raise ValueError("verified lock backend has invalid field types")
    expected: dict[str, object] = {
        "lock_root": str(config.lock_root),
        "backend": config.backend,
        "gpu_id": config.gpu_id,
    }
    if payload != expected:
        raise ValueError("verified lock backend identity does not match runtime")


def probe_lock_backends(base: Path, gpu_id: int = 0) -> LockConfig:
    """Verify a lock backend with two independent contenders on ``base``."""
    if not isinstance(base, Path):
        raise ValueError("base must be a Path")
    if not base.is_absolute() or base.resolve(strict=True) != base:
        raise ValueError("base must be an existing canonical absolute directory")
    if not base.is_dir():
        raise ValueError("base must be a directory")
    if not isinstance(gpu_id, int) or isinstance(gpu_id, bool):
        raise ValueError("GPU_ID must be a non-negative integer")
    validate_gpu_id(gpu_id)
    lock_root = base / ".gpu-locks"
    lock_root.mkdir(mode=0o700, exist_ok=True)
    _require_real_directory(lock_root, "lock_root")
    for backend in ("flock", "mkdir"):
        if backend == "mkdir" and not _supports_safe_mkdir_exchange(lock_root):
            continue
        if _probe_backend(lock_root, backend):
            config = LockConfig(lock_root, backend, gpu_id)  # type: ignore[arg-type]
            with PinnedDirectory.open_absolute(lock_root) as directory:
                atomic_write_json_at(
                    directory,
                    "backend.json",
                    {
                        "lock_root": str(config.lock_root),
                        "backend": config.backend,
                        "gpu_id": config.gpu_id,
                    },
                )
            return config
    raise RuntimeError("no verified GPU lock backend")


def write_artifact_manifest(
    run_dir: Path,
    request: RunRequest,
    *,
    run_directory: PinnedDirectory | None = None,
) -> dict[str, object]:
    """Hash the exact runner and explicitly registered artifact file set."""
    owned_directory = run_directory is None
    directory = run_directory or PinnedDirectory.open_absolute(run_dir)
    try:
        entries: list[ArtifactEntry] = []
        for relative, kind, pull_default in _RUNNER_ARTIFACTS:
            try:
                entry = _artifact_entry(
                    directory,
                    relative,
                    kind=kind,
                    pull_default=pull_default,
                )
            except FileNotFoundError:
                continue
            entries.append(entry)

        artifact_request = _load_artifact_request(directory)
        seen: set[str] = set()
        for raw_entry in artifact_request:
            _require_exact_keys(raw_entry, _ARTIFACT_ENTRY_KEYS, "artifact entry")
            raw_path = raw_entry["path"]
            if not isinstance(raw_path, str):
                raise ValueError("artifact path must be a string")
            relative = safe_relative_path(raw_path).as_posix()
            if not relative.startswith("outputs/"):
                raise ValueError("experiment artifact path must be below outputs")
            if relative == "outputs/artifacts.request.json":
                raise ValueError("artifacts.request.json cannot list itself")
            if relative in seen:
                raise ValueError(f"duplicate artifact path: {relative}")
            seen.add(relative)
            kind = raw_entry["kind"]
            if not isinstance(kind, str) or kind not in _EXPLICIT_ARTIFACT_KINDS:
                raise ValueError("artifact kind is invalid")
            pull_default = raw_entry["pull_default"]
            if not isinstance(pull_default, bool):
                raise ValueError("artifact pull_default must be boolean")
            if pull_default and kind in {"model", "row_predictions"}:
                raise ValueError(f"{kind} cannot set pull_default true")
            entries.append(
                _artifact_entry(
                    directory,
                    relative,
                    kind=kind,
                    pull_default=pull_default,
                )
            )

        entries.sort(key=lambda entry: entry.path.encode("utf-8"))
        default_total = sum(
            entry.size_bytes for entry in entries if entry.pull_default
        )
        if default_total > MAX_DEFAULT_ARTIFACT_BYTES:
            raise ValueError("default artifacts exceed the 128 MiB total bound")
        payload: dict[str, object] = {
            "schema_version": 1,
            "run_id": request.run_id,
            "team_user": request.team_user,
            "source_id": request.source_id,
            "generated_at": utc_now(),
            "artifacts": [entry.to_dict() for entry in entries],
            "default_total_size_bytes": default_total,
        }
        atomic_write_json_at(directory, "artifact_manifest.json", payload)
        return payload
    finally:
        if owned_directory:
            directory.close()


def _load_artifact_request(
    run_directory: PinnedDirectory,
) -> list[Mapping[str, object]]:
    try:
        raw = read_bounded_file_at(
            run_directory,
            "outputs/artifacts.request.json",
            label="artifact request",
            max_bytes=_JSON_LIMIT_BYTES,
        )
    except FileNotFoundError:
        return []
    try:
        payload = _json_loads_no_duplicates(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("artifact request is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("artifact request must be a JSON object")
    _require_exact_keys(payload, _ARTIFACT_REQUEST_KEYS, "artifact request")
    entries = payload["artifacts"]
    if not isinstance(entries, list):
        raise ValueError("artifacts must be a list")
    if len(entries) > 1024:
        raise ValueError("artifact request exceeds 1024 entries")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("artifact entry must be an object")
    return entries


def _artifact_entry(
    run_directory: PinnedDirectory,
    relative: str,
    *,
    kind: str,
    pull_default: bool,
) -> ArtifactEntry:
    canonical = safe_relative_path(relative).as_posix()
    fd = _open_relative_file_at(run_directory.fd, canonical)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"artifact is not a regular file: {canonical}")
        if before.st_size > MAX_ARTIFACT_BYTES:
            raise ValueError(f"artifact exceeds 64 MiB: {canonical}")
        digest = hashlib.sha256()
        bytes_read = 0
        remaining = MAX_ARTIFACT_BYTES + 1
        while remaining:
            chunk = os.read(fd, min(_HASH_CHUNK_BYTES, remaining))
            if not chunk:
                break
            digest.update(chunk)
            bytes_read += len(chunk)
            remaining -= len(chunk)
        if bytes_read > MAX_ARTIFACT_BYTES:
            raise ValueError(f"artifact exceeds 64 MiB: {canonical}")
        after = os.fstat(fd)
        identity_before = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        identity_after = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if identity_before != identity_after:
            raise ValueError(f"artifact changed while hashing: {canonical}")
        return ArtifactEntry(
            path=canonical,
            kind=kind,  # type: ignore[arg-type]
            size_bytes=before.st_size,
            sha256=digest.hexdigest(),
            pull_default=pull_default,
        )
    finally:
        os.close(fd)


def _open_relative_file_at(root_fd: int, relative: str) -> int:
    parts = safe_relative_path(relative).parts
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory_flags = flags | os.O_DIRECTORY | nofollow
    directory_fd = os.dup(root_fd)
    try:
        for component in parts[:-1]:
            try:
                child_fd = os.open(
                    component,
                    directory_flags,
                    dir_fd=directory_fd,
                )
            except OSError as exc:
                if exc.errno == errno.ENOENT:
                    raise FileNotFoundError(relative) from exc
                raise ValueError(
                    f"artifact path contains a symlink or non-directory: {relative}"
                ) from exc
            os.close(directory_fd)
            directory_fd = child_fd
        try:
            return os.open(
                parts[-1], flags | nofollow, dir_fd=directory_fd
            )
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                raise FileNotFoundError(relative) from exc
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise ValueError(f"artifact path is a symlink: {relative}") from exc
            raise ValueError(f"cannot open artifact: {relative}") from exc
    finally:
        os.close(directory_fd)


def _file_identity(metadata: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _require_leaf_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\0" in name
    ):
        raise ValueError("file name must be one safe path component")


def _rename_noreplace_at(
    directory_fd: int, source: str, destination: str
) -> None:
    """Linux renameat2(RENAME_NOREPLACE), used for identity-safe cleanup."""
    _renameat2_at(directory_fd, source, destination, flags=1)


def _rename_exchange_at(
    directory_fd: int, source: str, destination: str
) -> None:
    """Atomically exchange two same-parent names without a vacancy window."""
    _renameat2_at(directory_fd, source, destination, flags=2)


def _renameat2_at(
    directory_fd: int, source: str, destination: str, *, flags: int
) -> None:
    _require_leaf_name(source)
    _require_leaf_name(destination)
    library = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(library, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOSYS, "renameat2 is unavailable")
    result = renameat2(
        directory_fd,
        os.fsencode(source),
        directory_fd,
        os.fsencode(destination),
        flags,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.ENOENT:
            raise FileNotFoundError(source)
        if error_number == errno.EEXIST:
            raise FileExistsError(destination)
        raise OSError(error_number, os.strerror(error_number))


def _supports_safe_mkdir_exchange(lock_root: Path) -> bool:
    """Verify same-filesystem RENAME_EXCHANGE support for mkdir lock release."""
    first = f".exchange-probe-{uuid.uuid4().hex}-a"
    second = f".exchange-probe-{uuid.uuid4().hex}-b"
    try:
        with PinnedDirectory.open_absolute(lock_root) as directory:
            os.mkdir(first, 0o700, dir_fd=directory.fd)
            try:
                os.mkdir(second, 0o700, dir_fd=directory.fd)
                first_before = os.stat(
                    first, dir_fd=directory.fd, follow_symlinks=False
                )
                second_before = os.stat(
                    second, dir_fd=directory.fd, follow_symlinks=False
                )
                _rename_exchange_at(directory.fd, first, second)
                first_after = os.stat(
                    first, dir_fd=directory.fd, follow_symlinks=False
                )
                second_after = os.stat(
                    second, dir_fd=directory.fd, follow_symlinks=False
                )
                return (
                    (first_after.st_dev, first_after.st_ino)
                    == (second_before.st_dev, second_before.st_ino)
                    and (second_after.st_dev, second_after.st_ino)
                    == (first_before.st_dev, first_before.st_ino)
                )
            finally:
                for name in (first, second):
                    try:
                        os.rmdir(name, dir_fd=directory.fd)
                    except FileNotFoundError:
                        pass
    except OSError:
        return False


def _require_exact_keys(
    payload: Mapping[str, object], expected: frozenset[str], label: str
) -> None:
    actual = set(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(
            f"{label} keys do not match exact schema "
            f"(missing={missing}, unknown={unknown})"
        )


def _json_loads_no_duplicates(value: str) -> object:
    def build_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = item
        return result

    return json.loads(value, object_pairs_hook=build_object)


def _require_real_directory(path: Path, label: str) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"{label} does not exist") from exc
    if not stat.S_ISDIR(metadata.st_mode) or path.resolve(strict=True) != path:
        raise ValueError(f"{label} must be a canonical non-symlink directory")


def _json_bytes(payload: Mapping[str, object]) -> bytes:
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


def _probe_backend(
    lock_root: Path, backend: Literal["flock", "mkdir"]
) -> bool:
    token = uuid.uuid4().hex
    suffix = "lock" if backend == "flock" else "lockdir"
    lock_path = lock_root / f".probe-{token}.{suffix}"
    gate = lock_root / f".probe-{token}.go"
    inside = lock_root / f".probe-{token}.inside"
    ready_paths = [lock_root / f".probe-{token}.ready-{index}" for index in range(2)]
    code = r"""
import os, sys, time
from pathlib import Path
from scripts.gpu.remote_state import FlockLock, LockOwner, MkdirLock
backend, lock_path, gate, inside, ready = sys.argv[1:]
lock_path, gate, inside, ready = map(Path, (lock_path, gate, inside, ready))
owner = LockOwner(
    "probe_20260720", "probe", "probe-host", os.getpid(),
    "2026-07-20T00:00:00Z", 0,
)
ready.write_text("ready", encoding="utf-8")
while not gate.exists(): time.sleep(0.005)
lock = (
    FlockLock(lock_path, owner)
    if backend == "flock"
    else MkdirLock(lock_path, owner)
)
try:
    with lock:
        try:
            fd = os.open(inside, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise SystemExit(76)
        os.close(fd)
        time.sleep(1.0)
        inside.unlink()
except BlockingIOError:
    raise SystemExit(75)
raise SystemExit(0)
"""
    processes: list[subprocess.Popen[bytes]] = []
    try:
        for ready in ready_paths:
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        code,
                        backend,
                        str(lock_path),
                        str(gate),
                        str(inside),
                        str(ready),
                    ],
                    cwd=Path(__file__).resolve().parents[2],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                )
            )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if all(path.exists() for path in ready_paths):
                break
            if any(process.poll() is not None for process in processes):
                break
            time.sleep(0.01)
        if not all(path.exists() for path in ready_paths):
            return False
        gate.write_text("go", encoding="utf-8")
        return_codes = []
        for process in processes:
            try:
                return_codes.append(process.wait(timeout=5))
            except subprocess.TimeoutExpired:
                return False
        return sorted(return_codes) == [0, 75]
    except OSError:
        return False
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        for path in (*ready_paths, gate, inside, lock_path):
            try:
                if path.is_dir():
                    owner_path = path / "owner.json"
                    if owner_path.exists():
                        owner_path.unlink()
                    path.rmdir()
                else:
                    path.unlink()
            except FileNotFoundError:
                pass


__all__ = [
    "ArtifactEntry",
    "FlockLock",
    "LockConfig",
    "LockOwner",
    "MAX_ARTIFACT_BYTES",
    "MAX_DEFAULT_ARTIFACT_BYTES",
    "MAX_ERROR_CHARS",
    "MkdirLock",
    "PinnedDirectory",
    "RESERVED_ENV",
    "RUN_STATES",
    "RunRequest",
    "RunState",
    "StateDiagnosis",
    "TERMINAL_STATES",
    "acquire_gpu_lock",
    "atomic_write_file_at",
    "atomic_write_json_at",
    "atomic_write_text_at",
    "can_unlock_stale",
    "diagnose_state",
    "load_run_request",
    "probe_lock_backends",
    "read_bounded_file_at",
    "read_bounded_json_at",
    "utc_now",
    "verify_lock_backend_identity",
    "write_artifact_manifest",
]
