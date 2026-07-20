from dataclasses import asdict
from pathlib import Path
import hashlib
import os
import shutil
import stat
import subprocess

import pytest

from scripts.gpu.baram_contract import canonical_sha256
from scripts.gpu.baram_source import (
    NO_GIT_COMMIT,
    build_source_identity,
    load_ignore_rules,
    source_manifest_payload,
    validate_release_manifest,
    write_files_from,
)


def test_manifest_excludes_large_and_secret_paths(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/config").write_text("secret")
    (tmp_path / ".colab").mkdir()
    (tmp_path / ".colab/payload.tar.gz").write_bytes(b"large")
    (tmp_path / "reports/artifacts").mkdir(parents=True)
    (tmp_path / "reports/artifacts/model.txt").write_text("model")
    (tmp_path / "train.py").write_text("print('ok')")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text(".git/\n.colab/\nreports/artifacts/\n*.key\n")
    identity = build_source_identity(tmp_path, ignore)
    assert [entry.path for entry in identity.entries] == [
        ".gpuignore",
        "train.py",
    ]


def test_external_symlink_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("secret")
    (tmp_path / "link").symlink_to(outside)
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("")
    with pytest.raises(ValueError, match="outside repository"):
        build_source_identity(tmp_path, ignore)


def test_trailing_slash_rule_excludes_matching_external_symlink(
    tmp_path: Path,
) -> None:
    outside = tmp_path.parent / "external-venv"
    outside.mkdir(exist_ok=True)
    (tmp_path / ".venv").symlink_to(outside)
    (tmp_path / "keep.py").write_text("keep\n", encoding="utf-8")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text(".venv/\n", encoding="utf-8")

    identity = build_source_identity(tmp_path, ignore)

    assert [entry.path for entry in identity.entries] == [
        ".gpuignore",
        "keep.py",
    ]


def test_same_content_has_same_source_id(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("")
    first = build_source_identity(tmp_path, ignore, commit_id="a" * 40)
    os.utime(tmp_path / "a.py", None)
    second = build_source_identity(tmp_path, ignore, commit_id="a" * 40)
    assert first.source_id == second.source_id


def test_non_git_source_has_deterministic_fallback_evidence(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")

    identity = build_source_identity(tmp_path, ignore)

    expected_untracked = b"".join(
        entry.path.encode("utf-8")
        + b"\0"
        + bytes.fromhex(entry.sha256 or "")
        + b"\0"
        for entry in identity.entries
        if entry.kind == "file"
    )
    assert identity.commit_id == NO_GIT_COMMIT == "0" * 40
    assert identity.tracked_patch_sha256 == hashlib.sha256(b"").hexdigest()
    assert identity.untracked_sha256 == hashlib.sha256(
        expected_untracked
    ).hexdigest()


@pytest.mark.parametrize(
    "commit_id",
    ["", "a" * 39, "a" * 41, "A" * 40, "g" * 40],
)
def test_malformed_explicit_commit_id_is_rejected(
    tmp_path: Path, commit_id: str
) -> None:
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="commit_id"):
        build_source_identity(tmp_path, ignore, commit_id=commit_id)


def test_ignore_rules_use_prefix_component_and_posix_match_semantics(
    tmp_path: Path,
) -> None:
    for relative in (
        "cache/keep.txt",
        "pkg/__pycache__/module.py",
        "nested/secret.key",
        "nested/keep.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text(
        "# transfer policy\ncache/\n**/__pycache__/\n*.key\n",
        encoding="utf-8",
    )

    identity = build_source_identity(tmp_path, ignore)

    assert [entry.path for entry in identity.entries] == [
        ".gpuignore",
        "nested/keep.py",
    ]
    assert len(load_ignore_rules(ignore)) == 3


def test_negated_ignore_rule_is_rejected(tmp_path: Path) -> None:
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("*.key\n!important.key\n", encoding="utf-8")
    with pytest.raises(ValueError, match="negated"):
        load_ignore_rules(ignore)


def test_ignore_file_below_root_always_participates(tmp_path: Path) -> None:
    ignore = tmp_path / ".gpuignore"
    ignore.write_text(".gpuignore\n", encoding="utf-8")
    identity = build_source_identity(tmp_path, ignore)
    assert [entry.path for entry in identity.entries] == [".gpuignore"]


def test_ignore_file_participates_when_root_uses_symlink_spelling(
    tmp_path: Path,
) -> None:
    real_root = tmp_path / "real-root"
    real_root.mkdir()
    root_alias = tmp_path / "root-alias"
    root_alias.symlink_to(real_root, target_is_directory=True)
    ignore = root_alias / ".gpuignore"
    ignore.write_text(".gpuignore\n", encoding="utf-8")

    identity = build_source_identity(root_alias, ignore, commit_id="a" * 40)

    assert [entry.path for entry in identity.entries] == [".gpuignore"]


def test_file_replaced_by_external_symlink_during_open_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"public")
    outside = tmp_path.parent / "outside-payload.bin"
    outside.write_bytes(b"secret")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    original_path_open = Path.open
    original_os_open = os.open
    armed = True

    def replace_payload() -> None:
        nonlocal armed
        armed = False
        payload.unlink()
        payload.symlink_to(outside)

    def racing_path_open(path: Path, *args, **kwargs):
        if armed and path == payload:
            replace_payload()
        return original_path_open(path, *args, **kwargs)

    def racing_os_open(path, flags, *args, dir_fd=None, **kwargs):
        if armed and path == payload.name and dir_fd is not None:
            replace_payload()
        return original_os_open(
            path, flags, *args, dir_fd=dir_fd, **kwargs
        )

    monkeypatch.setattr(Path, "open", racing_path_open)
    monkeypatch.setattr(os, "open", racing_os_open)

    with pytest.raises(ValueError, match="changed|without following symlinks"):
        build_source_identity(tmp_path, ignore, commit_id="a" * 40)


def test_project_policy_excludes_only_local_api_check_symlink(
    tmp_path: Path,
) -> None:
    api_checks = tmp_path / "data/processed/api_checks"
    api_checks.mkdir(parents=True)
    outside = tmp_path.parent / "external-api-check-data"
    outside.mkdir(exist_ok=True)
    (api_checks / "external_data").symlink_to(outside)
    (api_checks / "tracked_check.csv").write_text("value\n", encoding="utf-8")

    identity = build_source_identity(
        tmp_path, Path("scripts/gpu/.gpuignore"), commit_id="a" * 40
    )

    assert [entry.path for entry in identity.entries] == [
        "data/processed/api_checks/tracked_check.csv"
    ]


def test_literal_multicomponent_rule_does_not_exclude_nested_suffix(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested/data/processed/api_checks/external_data"
    nested.parent.mkdir(parents=True)
    nested.write_text("eligible\n", encoding="utf-8")

    identity = build_source_identity(
        tmp_path, Path("scripts/gpu/.gpuignore"), commit_id="a" * 40
    )

    assert [entry.path for entry in identity.entries] == [
        "nested/data/processed/api_checks/external_data"
    ]


def test_nested_suffix_external_symlink_still_fails_closed(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested/data/processed/api_checks/external_data"
    nested.parent.mkdir(parents=True)
    outside = tmp_path.parent / "nested-external-api-check-data"
    outside.mkdir(exist_ok=True)
    nested.symlink_to(outside)

    with pytest.raises(ValueError, match="outside repository"):
        build_source_identity(
            tmp_path, Path("scripts/gpu/.gpuignore"), commit_id="a" * 40
        )


def test_project_policy_excludes_model_artifact_directories_only(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "open/foo_models"
    model_dir.mkdir(parents=True)
    outside = tmp_path.parent / "external-model-config.json"
    outside.write_text("external", encoding="utf-8")
    (model_dir / "candidate_config.json").symlink_to(outside)
    (tmp_path / "open/keep.py").write_text("keep\n", encoding="utf-8")

    identity = build_source_identity(
        tmp_path, Path("scripts/gpu/.gpuignore"), commit_id="a" * 40
    )

    assert [entry.path for entry in identity.entries] == ["open/keep.py"]


def test_internal_relative_symlink_is_manifested_without_following(
    tmp_path: Path,
) -> None:
    (tmp_path / "target.txt").write_text("target", encoding="utf-8")
    (tmp_path / "link.txt").symlink_to("target.txt")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")

    identity = build_source_identity(tmp_path, ignore)

    link = next(entry for entry in identity.entries if entry.path == "link.txt")
    assert link.kind == "symlink"
    assert link.symlink_target == "target.txt"
    assert link.sha256 is None
    assert link.size_bytes == len("target.txt".encode("utf-8"))


def test_absolute_symlink_is_rejected_even_when_target_is_internal(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.txt"
    target.write_text("target", encoding="utf-8")
    (tmp_path / "link.txt").symlink_to(target)
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="absolute symlink"):
        build_source_identity(tmp_path, ignore)


def test_special_file_is_rejected(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="special file"):
        build_source_identity(tmp_path, ignore)


def test_manifest_order_hash_payload_and_file_list_are_canonical(
    tmp_path: Path,
) -> None:
    (tmp_path / "z.py").write_bytes(b"z")
    (tmp_path / "é.py").write_bytes(b"unicode")
    (tmp_path / "a.py").write_bytes(b"aa")
    os.chmod(tmp_path / "a.py", 0o750)
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")

    identity = build_source_identity(tmp_path, ignore, commit_id="a" * 40)
    payload = source_manifest_payload(identity)
    files_from = tmp_path.parent / f"{tmp_path.name}-files-from"
    write_files_from(identity, files_from)

    entry_payloads = [asdict(entry) for entry in identity.entries]
    assert [entry.path for entry in identity.entries] == [
        ".gpuignore",
        "a.py",
        "z.py",
        "é.py",
    ]
    assert identity.source_manifest_sha256 == canonical_sha256(entry_payloads)
    assert identity.source_id == (
        identity.commit_id[:12]
        + "-"
        + identity.source_manifest_sha256[:12]
    )
    assert payload == {
        "schema_version": 1,
        "commit_id": identity.commit_id,
        "tracked_patch_sha256": identity.tracked_patch_sha256,
        "untracked_sha256": identity.untracked_sha256,
        "source_manifest_sha256": identity.source_manifest_sha256,
        "source_id": identity.source_id,
        "total_bytes": sum(entry.size_bytes for entry in identity.entries),
        "entry_count": len(identity.entries),
        "entries": entry_payloads,
    }
    assert files_from.read_bytes() == b"".join(
        entry.path.encode("utf-8") + b"\0" for entry in identity.entries
    )
    assert next(entry for entry in identity.entries if entry.path == "a.py").mode == 0o750


def _git(root: Path, *argv: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *argv],
        shell=False,
        check=True,
        capture_output=True,
    )


def test_git_evidence_hashes_only_manifested_paths_with_nul_parsing(
    tmp_path: Path,
) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "Test User")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("ignored/\n", encoding="utf-8")
    tracked = tmp_path / "tracked.py"
    tracked.write_text("before\n", encoding="utf-8")
    _git(tmp_path, "add", ".gpuignore", "tracked.py")
    _git(tmp_path, "commit", "-qm", "fixture")
    tracked.write_text("after\n", encoding="utf-8")
    untracked = tmp_path / "untracked\nname.py"
    untracked.write_text("new\n", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored/large.bin").write_bytes(b"ignored")

    identity = build_source_identity(tmp_path, ignore)

    tracked_records = []
    for path in (".gpuignore", "tracked.py"):
        patch = _git(tmp_path, "diff", "--binary", "HEAD", "--", path).stdout
        tracked_records.append(
            path.encode("utf-8") + b"\0" + len(patch).to_bytes(8, "big") + patch
        )
    untracked_entry = next(
        entry for entry in identity.entries if entry.path == "untracked\nname.py"
    )
    expected_untracked = (
        untracked_entry.path.encode("utf-8")
        + b"\0"
        + bytes.fromhex(untracked_entry.sha256 or "")
        + b"\0"
    )
    assert identity.commit_id == _git(tmp_path, "rev-parse", "HEAD").stdout.decode().strip()
    assert identity.tracked_patch_sha256 == hashlib.sha256(
        b"".join(tracked_records)
    ).hexdigest()
    assert identity.untracked_sha256 == hashlib.sha256(
        expected_untracked
    ).hexdigest()
    assert all(not entry.path.startswith("ignored/") for entry in identity.entries)


def _copy_manifest_tree(source: Path, release: Path) -> None:
    shutil.copytree(source, release, symlinks=True)


def test_release_manifest_allows_exactly_generated_metadata_files(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("print('ok')\n", encoding="utf-8")
    ignore = source / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    identity = build_source_identity(source, ignore, commit_id="a" * 40)
    payload = source_manifest_payload(identity)
    release = tmp_path / "release"
    _copy_manifest_tree(source, release)
    (release / ".baram-release.json").write_text("{}\n", encoding="utf-8")
    (release / ".baram-release-complete").write_text(
        identity.source_id + "\n", encoding="utf-8"
    )

    assert validate_release_manifest(release, payload) == identity

    (release / "unexpected.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="extra"):
        validate_release_manifest(release, payload)


def test_release_metadata_special_file_is_rejected_without_blocking(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    ignore = source / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    identity = build_source_identity(source, ignore, commit_id="a" * 40)
    payload = source_manifest_payload(identity)
    release = tmp_path / "release"
    _copy_manifest_tree(source, release)
    os.mkfifo(release / ".baram-release-complete")

    with pytest.raises(ValueError, match="regular file"):
        validate_release_manifest(release, payload)


def test_release_manifest_rejects_missing_or_changed_entries(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("print('ok')\n", encoding="utf-8")
    ignore = source / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    identity = build_source_identity(source, ignore, commit_id="a" * 40)
    payload = source_manifest_payload(identity)
    release = tmp_path / "release"
    _copy_manifest_tree(source, release)

    (release / "train.py").unlink()
    with pytest.raises(ValueError, match="missing"):
        validate_release_manifest(release, payload)

    (release / "train.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest entry"):
        validate_release_manifest(release, payload)


def test_release_manifest_rejects_payload_hash_or_schema_tampering(
    tmp_path: Path,
) -> None:
    (tmp_path / "train.py").write_text("print('ok')\n", encoding="utf-8")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    identity = build_source_identity(tmp_path, ignore, commit_id="a" * 40)
    payload = source_manifest_payload(identity)

    tampered_hash = dict(payload)
    tampered_hash["source_manifest_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="manifest hash"):
        validate_release_manifest(tmp_path, tampered_hash)

    extra_key = dict(payload)
    extra_key["unexpected"] = True
    with pytest.raises(ValueError, match="keys"):
        validate_release_manifest(tmp_path, extra_key)

    malformed_entry = dict(payload)
    entries = [dict(entry) for entry in payload["entries"]]  # type: ignore[union-attr]
    entries[0]["kind"] = []
    malformed_entry["entries"] = entries
    with pytest.raises(ValueError, match="kind"):
        validate_release_manifest(tmp_path, malformed_entry)


def test_release_validation_rejects_external_symlink(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    ignore = source / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    identity = build_source_identity(source, ignore, commit_id="a" * 40)
    payload = source_manifest_payload(identity)
    outside = tmp_path / "outside"
    outside.write_text("secret", encoding="utf-8")
    (source / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="outside repository"):
        validate_release_manifest(source, payload)
