"""Shared configuration and safety contracts for the BARAM GPU runner."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any


TEAM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
SOURCE_RE = re.compile(r"^[0-9a-f]{12}-[0-9a-f]{12}$")

_REMOTE_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$")
_GPU_ID_RE = re.compile(r"^[0-9]+$")
_ENV_KEYS = frozenset(
    {
        "TEAM_USER",
        "REMOTE_HOST",
        "REMOTE_BASE",
        "REMOTE_DATA",
        "GPU_ID",
        "LOCAL_RESULTS",
    }
)


@dataclass(frozen=True)
class BaramConfig:
    team_user: str
    remote_host: str
    remote_base: PurePosixPath | None
    remote_data: PurePosixPath | None
    gpu_id: int
    local_results: Path

    @property
    def remote_user_root(self) -> PurePosixPath:
        if self.remote_base is None:
            raise ValueError("REMOTE_BASE has not been approved")
        return self.remote_base / "workspaces" / self.team_user


def validate_team_user(value: str) -> str:
    """Return a valid team identifier or fail closed."""
    if not isinstance(value, str) or TEAM_RE.fullmatch(value) is None:
        raise ValueError("TEAM_USER is not a safe team identifier")
    return value


def validate_run_id(value: str) -> str:
    """Return a valid run identifier or fail closed."""
    if not isinstance(value, str) or RUN_RE.fullmatch(value) is None:
        raise ValueError("RUN_ID is not a safe run identifier")
    return value


def validate_source_id(value: str) -> str:
    """Return a valid content-addressed source identifier or fail closed."""
    if not isinstance(value, str) or SOURCE_RE.fullmatch(value) is None:
        raise ValueError("SOURCE_ID is not a valid source identifier")
    return value


def validate_gpu_id(value: int | str) -> int:
    """Return a non-negative decimal GPU index."""
    if isinstance(value, bool):
        raise ValueError("GPU_ID must be a non-negative integer")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("GPU_ID must be a non-negative integer")
        return value
    if isinstance(value, str) and _GPU_ID_RE.fullmatch(value) is not None:
        return int(value)
    raise ValueError("GPU_ID must be a non-negative integer")


def safe_relative_path(value: str | PurePosixPath) -> PurePosixPath:
    """Validate and return a canonical, non-empty relative POSIX path."""
    raw = _posix_text(value, "relative path")
    parts = raw.split("/")
    if (
        PurePosixPath(raw).is_absolute()
        or "\0" in raw
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise ValueError(f"unsafe relative path: {raw!r}")
    return PurePosixPath(*parts)


def assert_remote_child(
    path: str | PurePosixPath, root: str | PurePosixPath
) -> PurePosixPath:
    """Return ``path`` only when it is strictly below an approved remote root."""
    child = _absolute_posix_path(path, "remote child")
    approved_root = _absolute_posix_path(root, "approved remote root")
    if child == approved_root or not child.is_relative_to(approved_root):
        raise ValueError(f"remote path is not a child of {approved_root}: {child}")
    return child


def canonical_sha256(value: Any) -> str:
    """Hash a value's compact, key-sorted UTF-8 JSON representation."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Durably replace ``path`` with one complete JSON document."""
    destination = Path(path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(
                value,
                handle,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    except BaseException:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
        raise


def load_baram_config(
    path: str | Path, require_remote_base: bool = True
) -> BaramConfig:
    """Parse a literal BARAM env file without invoking or emulating a shell."""
    values = _parse_literal_env(Path(path))

    team_user = validate_team_user(_required_value(values, "TEAM_USER"))
    remote_host = _validate_remote_host(_required_value(values, "REMOTE_HOST"))

    remote_base_value = values.get("REMOTE_BASE", "")
    remote_base = (
        _absolute_posix_path(remote_base_value, "REMOTE_BASE")
        if remote_base_value
        else None
    )
    if require_remote_base and remote_base is None:
        raise ValueError("REMOTE_BASE has not been approved")

    remote_data_value = values.get("REMOTE_DATA", "")
    remote_data = (
        _absolute_posix_path(remote_data_value, "REMOTE_DATA")
        if remote_data_value
        else None
    )
    gpu_id = validate_gpu_id(_required_value(values, "GPU_ID"))
    local_results = _absolute_local_path(
        _required_value(values, "LOCAL_RESULTS"), "LOCAL_RESULTS"
    )

    return BaramConfig(
        team_user=team_user,
        remote_host=remote_host,
        remote_base=remote_base,
        remote_data=remote_data,
        gpu_id=gpu_id,
        local_results=local_results,
    )


def _parse_literal_env(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        content = handle.read()
    if "\0" in content:
        raise ValueError("NUL is not allowed in the BARAM environment file")

    values: dict[str, str] = {}
    for line_number, line in enumerate(content.split("\n"), start=1):
        if "\r" in line:
            raise ValueError(f"newline is not allowed within line {line_number}")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"line {line_number} must be literal KEY=VALUE")
        key, value = line.split("=", 1)
        if key not in _ENV_KEYS:
            raise ValueError(f"unknown configuration key {key or '<empty>'}")
        if key in values:
            raise ValueError(f"duplicate configuration key {key}")
        if "'" in value or '"' in value or "$(" in value or "`" in value:
            raise ValueError(f"{key} must be a literal value without shell syntax")
        values[key] = value
    return values


def _required_value(values: dict[str, str], key: str) -> str:
    value = values.get(key)
    if value is None or value == "":
        raise ValueError(f"{key} is required")
    return value


def _validate_remote_host(value: str) -> str:
    if _REMOTE_HOST_RE.fullmatch(value) is None:
        raise ValueError("REMOTE_HOST must be a safe SSH host alias")
    return value


def _posix_text(value: str | PurePosixPath, label: str) -> str:
    if isinstance(value, PurePosixPath):
        return value.as_posix()
    if isinstance(value, str):
        return value
    raise ValueError(f"{label} must be a POSIX path string")


def _absolute_posix_path(
    value: str | PurePosixPath, label: str
) -> PurePosixPath:
    raw = _posix_text(value, label)
    path = PurePosixPath(raw)
    parts = raw.split("/")
    if (
        "\0" in raw
        or not path.is_absolute()
        or len(parts) < 2
        or any(part in {"", ".", ".."} for part in parts[1:])
    ):
        raise ValueError(f"{label} must be a canonical absolute POSIX path")
    return path


def _absolute_local_path(value: str, label: str) -> Path:
    path = Path(value)
    parts = value.split("/")
    if (
        "\0" in value
        or not path.is_absolute()
        or len(parts) < 2
        or any(part in {"", ".", ".."} for part in parts[1:])
    ):
        raise ValueError(f"{label} must be a canonical absolute local path")
    return path


__all__ = [
    "BaramConfig",
    "TEAM_RE",
    "RUN_RE",
    "SOURCE_RE",
    "assert_remote_child",
    "atomic_write_json",
    "canonical_sha256",
    "load_baram_config",
    "safe_relative_path",
    "validate_gpu_id",
    "validate_run_id",
    "validate_source_id",
    "validate_team_user",
]
