"""Deterministic, fail-closed source manifests for BARAM GPU releases."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from typing import BinaryIO, Literal

from scripts.gpu.baram_contract import (
    canonical_sha256,
    safe_relative_path,
    validate_source_id,
)


NO_GIT_COMMIT = "0" * 40
_LOWER_HEX_40_RE = re.compile(r"^[0-9a-f]{40}$")
_LOWER_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_ENTRY_KEYS = frozenset(
    {
        "path",
        "kind",
        "mode",
        "size_bytes",
        "sha256",
        "symlink_target",
    }
)
_PAYLOAD_KEYS = frozenset(
    {
        "schema_version",
        "commit_id",
        "tracked_patch_sha256",
        "untracked_sha256",
        "source_manifest_sha256",
        "source_id",
        "total_bytes",
        "entry_count",
        "entries",
    }
)
_RELEASE_METADATA_PATHS = frozenset(
    {".baram-release.json", ".baram-release-complete"}
)
_HASH_CHUNK_BYTES = 1024 * 1024
_GLOB_METACHARACTERS = frozenset("*?[")


@dataclass(frozen=True)
class IgnoreRule:
    """One supported, non-negated ``.gpuignore`` pattern."""

    pattern: str


@dataclass(frozen=True)
class ManifestEntry:
    path: str
    kind: Literal["file", "symlink"]
    mode: int
    size_bytes: int
    sha256: str | None
    symlink_target: str | None


@dataclass(frozen=True)
class SourceIdentity:
    commit_id: str
    tracked_patch_sha256: str
    untracked_sha256: str
    source_manifest_sha256: str
    source_id: str
    entries: tuple[ManifestEntry, ...]


def load_ignore_rules(path: Path) -> tuple[IgnoreRule, ...]:
    """Load the deliberately small, non-negated ignore-rule subset."""
    content = path.read_text(encoding="utf-8")
    if "\0" in content:
        raise ValueError("NUL is not allowed in .gpuignore")
    rules: list[IgnoreRule] = []
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        pattern = raw_line.strip()
        if not pattern or pattern.startswith("#"):
            continue
        if pattern.startswith("!"):
            raise ValueError(
                f"negated .gpuignore rule is not supported on line {line_number}"
            )
        rules.append(IgnoreRule(pattern=pattern))
    return tuple(rules)


def build_source_identity(
    root: Path, ignore_path: Path, commit_id: str | None = None
) -> SourceIdentity:
    """Walk ``root`` safely and derive its content-addressed source identity."""
    root_spelling = root.absolute()
    repository = _canonical_root(root)
    if commit_id is not None:
        _validate_commit_id(commit_id)
    rules = load_ignore_rules(ignore_path)
    ignore_relative = _relative_path_below_root(
        repository, root_spelling, ignore_path
    )
    entries = _walk_entries(
        repository,
        rules=rules,
        forced_path=ignore_relative,
        excluded_paths=frozenset(),
    )

    git_source = _is_git_source(repository)
    if git_source:
        effective_commit = commit_id or _git_commit_id(repository)
        tracked_patch_sha256, untracked_sha256 = _git_evidence(
            repository, entries
        )
    else:
        effective_commit = commit_id or NO_GIT_COMMIT
        tracked_patch_sha256 = hashlib.sha256(b"").hexdigest()
        untracked_sha256 = _untracked_hash(
            entries,
            frozenset(
                entry.path for entry in entries if entry.kind == "file"
            ),
        )
    _validate_commit_id(effective_commit)
    entry_payloads = [asdict(entry) for entry in entries]
    manifest_sha256 = canonical_sha256(entry_payloads)
    source_id = effective_commit[:12] + "-" + manifest_sha256[:12]
    validate_source_id(source_id)
    return SourceIdentity(
        commit_id=effective_commit,
        tracked_patch_sha256=tracked_patch_sha256,
        untracked_sha256=untracked_sha256,
        source_manifest_sha256=manifest_sha256,
        source_id=source_id,
        entries=entries,
    )


def source_manifest_payload(identity: SourceIdentity) -> dict[str, object]:
    """Return the exact schema-v1 JSON-ready source manifest."""
    entries = [asdict(entry) for entry in identity.entries]
    return {
        "schema_version": 1,
        "commit_id": identity.commit_id,
        "tracked_patch_sha256": identity.tracked_patch_sha256,
        "untracked_sha256": identity.untracked_sha256,
        "source_manifest_sha256": identity.source_manifest_sha256,
        "source_id": identity.source_id,
        "total_bytes": sum(entry.size_bytes for entry in identity.entries),
        "entry_count": len(identity.entries),
        "entries": entries,
    }


def write_files_from(identity: SourceIdentity, path: Path) -> None:
    """Write the ordered NUL-delimited path list consumed by rsync."""
    with path.open("wb") as handle:
        for entry in identity.entries:
            handle.write(entry.path.encode("utf-8"))
            handle.write(b"\0")


def validate_release_manifest(
    root: Path, payload: Mapping[str, object]
) -> SourceIdentity:
    """Validate a release tree against one exact schema-v1 manifest."""
    expected = _identity_from_payload(payload)
    release_root = _canonical_root(root)
    actual_entries = _walk_entries(
        release_root,
        rules=(),
        forced_path=None,
        excluded_paths=_RELEASE_METADATA_PATHS,
    )
    expected_paths = {entry.path for entry in expected.entries}
    actual_paths = {entry.path for entry in actual_entries}
    extra = sorted(actual_paths - expected_paths, key=_utf8_key)
    missing = sorted(expected_paths - actual_paths, key=_utf8_key)
    if extra or missing:
        details = []
        if extra:
            details.append("extra files: " + ", ".join(repr(path) for path in extra))
        if missing:
            details.append(
                "missing files: " + ", ".join(repr(path) for path in missing)
            )
        raise ValueError("release file set mismatch (" + "; ".join(details) + ")")
    for expected_entry, actual_entry in zip(expected.entries, actual_entries):
        if actual_entry != expected_entry:
            raise ValueError(
                f"release manifest entry mismatch for {expected_entry.path!r}"
            )
    return expected


def _canonical_root(root: Path) -> Path:
    try:
        resolved = root.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"source root cannot be resolved: {root}") from exc
    if not resolved.is_dir():
        raise ValueError(f"source root is not a directory: {root}")
    return resolved


def _relative_path_below_root(
    root: Path, root_spelling: Path, path: Path
) -> str | None:
    candidates = ((path.absolute(), root_spelling),)
    try:
        candidates += ((path.resolve(strict=False), root),)
    except (OSError, RuntimeError):
        pass
    for candidate, candidate_root in candidates:
        try:
            relative = candidate.relative_to(candidate_root)
        except ValueError:
            continue
        if relative.parts:
            return safe_relative_path(PurePosixPath(*relative.parts)).as_posix()
    return None


def _walk_entries(
    root: Path,
    *,
    rules: Sequence[IgnoreRule],
    forced_path: str | None,
    excluded_paths: frozenset[str],
) -> tuple[ManifestEntry, ...]:
    entries: list[ManifestEntry] = []

    def visit(directory_fd: int, relative_directory: str) -> None:
        try:
            with os.scandir(directory_fd) as scanner:
                children = [child.name for child in scanner]
        except OSError as exc:
            label = relative_directory or "."
            raise ValueError(f"cannot scan source directory: {label!r}") from exc
        children.sort(key=_utf8_key)
        for child_name in children:
            relative = (
                f"{relative_directory}/{child_name}"
                if relative_directory
                else child_name
            )
            try:
                canonical_relative = safe_relative_path(relative).as_posix()
                relative_bytes = canonical_relative.encode("utf-8")
            except (UnicodeEncodeError, ValueError) as exc:
                raise ValueError(f"source path is not canonical UTF-8: {relative!r}") from exc
            del relative_bytes

            forced = canonical_relative == forced_path
            ignored = not forced and _is_ignored(
                canonical_relative, is_directory=False, rules=rules
            )
            if ignored:
                if forced_path is not None and forced_path.startswith(
                    canonical_relative + "/"
                ):
                    child_fd = _open_directory_at(
                        directory_fd, child_name, canonical_relative
                    )
                    try:
                        visit(child_fd, canonical_relative)
                    finally:
                        os.close(child_fd)
                continue

            metadata = _stat_at(directory_fd, child_name, canonical_relative)
            mode_type = metadata.st_mode
            if canonical_relative in excluded_paths:
                _verify_excluded_metadata_file(
                    directory_fd, child_name, canonical_relative
                )
            elif stat.S_ISDIR(mode_type):
                child_fd = _open_directory_at(
                    directory_fd, child_name, canonical_relative
                )
                opened_metadata = os.fstat(child_fd)
                try:
                    visit(child_fd, canonical_relative)
                finally:
                    os.close(child_fd)
                _assert_same_path(
                    directory_fd,
                    child_name,
                    canonical_relative,
                    opened_metadata,
                )
            elif stat.S_ISREG(mode_type):
                entries.append(
                    _file_entry_at(
                        directory_fd, child_name, canonical_relative
                    )
                )
            elif stat.S_ISLNK(mode_type):
                entries.append(
                    _symlink_entry_at(
                        root,
                        directory_fd,
                        child_name,
                        canonical_relative,
                        metadata,
                    )
                )
            else:
                raise ValueError(f"special file is not allowed: {canonical_relative!r}")

    root_fd = _open_root_directory(root)
    try:
        visit(root_fd, "")
    finally:
        os.close(root_fd)
    entries.sort(key=lambda entry: _utf8_key(entry.path))
    return tuple(entries)


def _is_ignored(
    relative: str, *, is_directory: bool, rules: Sequence[IgnoreRule]
) -> bool:
    del is_directory
    path = PurePosixPath(relative)
    components = path.parts
    for rule in rules:
        pattern = rule.pattern
        if pattern == "**/__pycache__/":
            if "__pycache__" in components:
                return True
            continue
        if pattern.endswith("/"):
            directory_pattern = PurePosixPath(pattern[:-1])
            ancestors = (path, *path.parents)
            if any(
                ancestor != PurePosixPath(".")
                and len(ancestor.parts) == len(directory_pattern.parts)
                and ancestor.match(directory_pattern)
                for ancestor in ancestors
            ):
                return True
            continue
        if "/" in pattern and not any(
            character in _GLOB_METACHARACTERS for character in pattern
        ):
            if relative == pattern:
                return True
            continue
        if path.match(pattern):
            return True
    return False


def _required_open_flag(name: str) -> int:
    value = getattr(os, name, None)
    if not isinstance(value, int):
        raise ValueError(f"safe source walking requires os.{name}")
    return value


def _directory_open_flags() -> int:
    return (
        os.O_RDONLY
        | _required_open_flag("O_DIRECTORY")
        | _required_open_flag("O_NOFOLLOW")
        | getattr(os, "O_CLOEXEC", 0)
    )


def _file_open_flags() -> int:
    return (
        os.O_RDONLY
        | _required_open_flag("O_NOFOLLOW")
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )


def _open_root_directory(root: Path) -> int:
    try:
        return os.open(root, _directory_open_flags())
    except OSError as exc:
        raise ValueError(
            "source root changed or cannot be opened without following symlinks"
        ) from exc


def _open_directory_at(directory_fd: int, name: str, relative: str) -> int:
    try:
        return os.open(
            name, _directory_open_flags(), dir_fd=directory_fd
        )
    except OSError as exc:
        raise ValueError(
            f"source path changed or cannot be opened without following symlinks: {relative!r}"
        ) from exc


def _open_file_at(directory_fd: int, name: str, relative: str) -> int:
    try:
        return os.open(name, _file_open_flags(), dir_fd=directory_fd)
    except OSError as exc:
        raise ValueError(
            f"source path changed or cannot be opened without following symlinks: {relative!r}"
        ) from exc


def _stat_at(directory_fd: int, name: str, relative: str) -> os.stat_result:
    try:
        return os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise ValueError(f"source path changed while walking: {relative!r}") from exc


def _metadata_signature(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _assert_same_path(
    directory_fd: int,
    name: str,
    relative: str,
    expected: os.stat_result,
) -> None:
    current = _stat_at(directory_fd, name, relative)
    if _metadata_signature(current) != _metadata_signature(expected):
        raise ValueError(f"source path changed while walking: {relative!r}")


def _verify_excluded_metadata_file(
    directory_fd: int, name: str, relative: str
) -> None:
    file_fd = _open_file_at(directory_fd, name, relative)
    try:
        metadata = os.fstat(file_fd)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(
                f"release metadata path must be a regular file: {relative!r}"
            )
    finally:
        os.close(file_fd)
    _assert_same_path(directory_fd, name, relative, metadata)


def _file_entry_at(
    directory_fd: int, name: str, relative: str
) -> ManifestEntry:
    file_fd = _open_file_at(directory_fd, name, relative)
    try:
        try:
            handle = os.fdopen(file_fd, "rb")
        except BaseException:
            os.close(file_fd)
            raise
        with handle:
            metadata = os.fstat(handle.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError(
                    f"source path changed while walking: {relative!r}"
                )
            digest = _hash_open_file(handle, relative)
            after_hash = os.fstat(handle.fileno())
            if _metadata_signature(after_hash) != _metadata_signature(metadata):
                raise ValueError(
                    f"source file changed while hashing: {relative!r}"
                )
    except OSError as exc:
        raise ValueError(f"cannot hash source file: {relative!r}") from exc
    _assert_same_path(directory_fd, name, relative, after_hash)
    return ManifestEntry(
        path=relative,
        kind="file",
        mode=stat.S_IMODE(after_hash.st_mode),
        size_bytes=after_hash.st_size,
        sha256=digest,
        symlink_target=None,
    )


def _symlink_entry_at(
    root: Path,
    directory_fd: int,
    name: str,
    relative: str,
    metadata: os.stat_result,
) -> ManifestEntry:
    try:
        target = os.readlink(name, dir_fd=directory_fd)
        target_bytes = target.encode("utf-8")
    except (OSError, UnicodeEncodeError) as exc:
        raise ValueError(f"cannot read UTF-8 symlink target: {relative!r}") from exc
    relative_parent = PurePosixPath(relative).parent
    parent = root.joinpath(*relative_parent.parts)
    try:
        resolved_target = (parent / target).resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot resolve symlink target: {relative!r}") from exc
    if not resolved_target.is_relative_to(root):
        raise ValueError(f"symlink points outside repository: {relative!r}")
    if os.path.isabs(target):
        raise ValueError(f"absolute symlink is not allowed: {relative!r}")
    try:
        if os.readlink(name, dir_fd=directory_fd) != target:
            raise ValueError(f"source symlink changed while walking: {relative!r}")
    except OSError as exc:
        raise ValueError(f"source symlink changed while walking: {relative!r}") from exc
    _assert_same_path(directory_fd, name, relative, metadata)
    return ManifestEntry(
        path=relative,
        kind="symlink",
        mode=stat.S_IMODE(metadata.st_mode),
        size_bytes=len(target_bytes),
        sha256=None,
        symlink_target=target,
    )


def _hash_open_file(handle: BinaryIO, relative: str) -> str:
    digest = hashlib.sha256()
    try:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"cannot hash source file: {relative!r}") from exc
    return digest.hexdigest()


def _validate_commit_id(value: str) -> str:
    if not isinstance(value, str) or _LOWER_HEX_40_RE.fullmatch(value) is None:
        raise ValueError("commit_id must be exactly 40 lowercase hexadecimal characters")
    return value


def _run_git(
    root: Path, argv: Sequence[str], *, check: bool = True
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *argv],
        shell=False,
        check=check,
        capture_output=True,
    )


def _is_git_source(root: Path) -> bool:
    result = _run_git(root, ["rev-parse", "--show-toplevel"], check=False)
    if result.returncode != 0:
        return False
    try:
        top_level = Path(os.fsdecode(result.stdout.strip())).resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return top_level == root


def _git_commit_id(root: Path) -> str:
    try:
        value = _run_git(root, ["rev-parse", "HEAD"]).stdout.decode(
            "ascii"
        ).strip()
    except (subprocess.CalledProcessError, UnicodeDecodeError) as exc:
        raise ValueError("Git source has no readable HEAD commit") from exc
    return _validate_commit_id(value)


def _git_evidence(
    root: Path, entries: tuple[ManifestEntry, ...]
) -> tuple[str, str]:
    manifest_paths = {entry.path for entry in entries}
    try:
        tracked_output = _run_git(root, ["ls-files", "-z"]).stdout
        tracked_paths = {
            _decode_git_path(record)
            for record in tracked_output.split(b"\0")
            if record
        }
        tracked_manifest_paths = sorted(
            tracked_paths & manifest_paths, key=_utf8_key
        )
        tracked_patch_records = []
        for path in tracked_manifest_paths:
            patch = _run_git(
                root, ["diff", "--binary", "HEAD", "--", path]
            ).stdout
            tracked_patch_records.append(
                path.encode("utf-8")
                + b"\0"
                + len(patch).to_bytes(8, "big")
                + patch
            )
        status_output = _run_git(
            root,
            ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
        ).stdout
        untracked_paths = _parse_untracked_paths(status_output) & manifest_paths
    except subprocess.CalledProcessError as exc:
        raise ValueError("cannot collect Git source evidence") from exc
    tracked_hash = hashlib.sha256(b"".join(tracked_patch_records)).hexdigest()
    return tracked_hash, _untracked_hash(entries, frozenset(untracked_paths))


def _decode_git_path(value: bytes) -> str:
    try:
        decoded = value.decode("utf-8")
        return safe_relative_path(decoded).as_posix()
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Git reported a non-canonical UTF-8 path") from exc


def _parse_untracked_paths(output: bytes) -> set[str]:
    records = output.split(b"\0")
    untracked: set[str] = set()
    index = 0
    while index < len(records):
        record = records[index]
        if not record:
            index += 1
            continue
        if len(record) < 4 or record[2:3] != b" ":
            raise ValueError("Git status produced a malformed porcelain record")
        status_code = record[:2]
        path = _decode_git_path(record[3:])
        if status_code == b"??":
            untracked.add(path)
        index += 1
        if b"R" in status_code or b"C" in status_code:
            if index >= len(records) or not records[index]:
                raise ValueError("Git status produced a truncated rename record")
            _decode_git_path(records[index])
            index += 1
    return untracked


def _untracked_hash(
    entries: tuple[ManifestEntry, ...], untracked_paths: frozenset[str]
) -> str:
    records = [
        entry.path.encode("utf-8")
        + b"\0"
        + bytes.fromhex(entry.sha256 or "")
        + b"\0"
        for entry in entries
        if entry.kind == "file" and entry.path in untracked_paths
    ]
    return hashlib.sha256(b"".join(records)).hexdigest()


def _identity_from_payload(payload: Mapping[str, object]) -> SourceIdentity:
    if not isinstance(payload, Mapping) or set(payload) != _PAYLOAD_KEYS:
        raise ValueError("release manifest has invalid top-level keys")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("release manifest schema_version must be 1")
    commit_id = _validate_commit_id(payload["commit_id"])  # type: ignore[arg-type]
    tracked_patch_sha256 = _manifest_hash_field(payload, "tracked_patch_sha256")
    untracked_sha256 = _manifest_hash_field(payload, "untracked_sha256")
    claimed_manifest_sha256 = _manifest_hash_field(
        payload, "source_manifest_sha256"
    )
    source_id_value = payload["source_id"]
    if not isinstance(source_id_value, str):
        raise ValueError("release manifest source_id must be a string")
    source_id = validate_source_id(source_id_value)
    raw_entries = payload["entries"]
    if not isinstance(raw_entries, list):
        raise ValueError("release manifest entries must be a list")
    entries = tuple(_entry_from_payload(item) for item in raw_entries)
    paths = [entry.path for entry in entries]
    if paths != sorted(paths, key=_utf8_key) or len(paths) != len(set(paths)):
        raise ValueError("release manifest entries must have unique UTF-8 path order")

    entry_count = payload["entry_count"]
    if type(entry_count) is not int or entry_count != len(entries):
        raise ValueError("release manifest entry_count does not match entries")
    total_bytes = payload["total_bytes"]
    if type(total_bytes) is not int or total_bytes != sum(
        entry.size_bytes for entry in entries
    ):
        raise ValueError("release manifest total_bytes does not match entries")
    computed_manifest_sha256 = canonical_sha256(
        [asdict(entry) for entry in entries]
    )
    if claimed_manifest_sha256 != computed_manifest_sha256:
        raise ValueError("release manifest hash does not match entries")
    expected_source_id = commit_id[:12] + "-" + computed_manifest_sha256[:12]
    if source_id != expected_source_id:
        raise ValueError("release manifest source_id does not match content")
    return SourceIdentity(
        commit_id=commit_id,
        tracked_patch_sha256=tracked_patch_sha256,
        untracked_sha256=untracked_sha256,
        source_manifest_sha256=computed_manifest_sha256,
        source_id=source_id,
        entries=entries,
    )


def _manifest_hash_field(payload: Mapping[str, object], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str) or _LOWER_HEX_64_RE.fullmatch(value) is None:
        raise ValueError(f"release manifest {key} must be a SHA-256 digest")
    return value


def _entry_from_payload(value: object) -> ManifestEntry:
    if not isinstance(value, Mapping) or set(value) != _ENTRY_KEYS:
        raise ValueError("release manifest entry has invalid keys")
    path_value = value["path"]
    if not isinstance(path_value, str):
        raise ValueError("release manifest entry path must be a string")
    path = safe_relative_path(path_value).as_posix()
    kind = value["kind"]
    if not isinstance(kind, str) or kind not in {"file", "symlink"}:
        raise ValueError(f"release manifest entry has invalid kind: {path!r}")
    mode = value["mode"]
    if type(mode) is not int or not 0 <= mode <= 0o7777:
        raise ValueError(f"release manifest entry has invalid mode: {path!r}")
    size_bytes = value["size_bytes"]
    if type(size_bytes) is not int or size_bytes < 0:
        raise ValueError(f"release manifest entry has invalid size: {path!r}")
    sha256_value = value["sha256"]
    target_value = value["symlink_target"]
    if kind == "file":
        if (
            not isinstance(sha256_value, str)
            or _LOWER_HEX_64_RE.fullmatch(sha256_value) is None
            or target_value is not None
        ):
            raise ValueError(f"release manifest file entry is invalid: {path!r}")
        return ManifestEntry(
            path=path,
            kind="file",
            mode=mode,
            size_bytes=size_bytes,
            sha256=sha256_value,
            symlink_target=None,
        )
    if sha256_value is not None or not isinstance(target_value, str):
        raise ValueError(f"release manifest symlink entry is invalid: {path!r}")
    try:
        target_bytes = target_value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"release manifest symlink target is not UTF-8: {path!r}"
        ) from exc
    if (
        "\0" in target_value
        or os.path.isabs(target_value)
        or size_bytes != len(target_bytes)
    ):
        raise ValueError(f"release manifest symlink entry is invalid: {path!r}")
    return ManifestEntry(
        path=path,
        kind="symlink",
        mode=mode,
        size_bytes=size_bytes,
        sha256=None,
        symlink_target=target_value,
    )


def _utf8_key(value: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"path is not valid UTF-8: {value!r}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ignore", type=Path, required=True)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    identity = build_source_identity(args.root, args.ignore)
    payload = source_manifest_payload(identity)
    if args.summary:
        payload = {key: value for key, value in payload.items() if key != "entries"}
    print(
        json.dumps(
            payload,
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
    "IgnoreRule",
    "ManifestEntry",
    "NO_GIT_COMMIT",
    "SourceIdentity",
    "build_source_identity",
    "load_ignore_rules",
    "main",
    "source_manifest_payload",
    "validate_release_manifest",
    "write_files_from",
]
