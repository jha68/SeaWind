from __future__ import annotations

import base64
from contextlib import contextmanager
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import sys

import pytest

from scripts.gpu import remote_bootstrap, remote_control
from scripts.gpu.baram_contract import atomic_write_json
from scripts.gpu.baram_remote import build_tar_archive
from scripts.gpu.baram_source import (
    build_source_identity,
    source_manifest_payload,
)
from scripts.gpu.remote_control import ControlContext, RemoteLayout, dispatch
from scripts.gpu.remote_runner import load_runner_runtime


SOURCE_ID = "a" * 12 + "-" + "b" * 12
SECOND_SOURCE_ID = "a" * 12 + "-" + "c" * 12
RUN_ID = "hajunseo_20260720_190000"


def make_context(tmp_path: Path) -> ControlContext:
    base = tmp_path / "baram2026"
    user_root = base / "workspaces" / "hajunseo"
    remote_data = base / "shared_data/open"
    (remote_data / "train").mkdir(parents=True)
    (remote_data / "test").mkdir()
    layout = RemoteLayout.from_user_root(user_root)
    for path in (
        layout.tools,
        layout.releases,
        layout.runs,
        layout.locks,
        layout.incoming,
    ):
        path.mkdir(parents=True, exist_ok=True)
    return ControlContext(
        layout=layout,
        remote_base=base,
        team_user="hajunseo",
        python_executable=sys.executable,
    )


@contextmanager
def unlocked(*_args, **_kwargs):
    yield None


def _bootstrap(
    action: str, payload: dict[str, object], *, cwd: Path
) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).parents[1] / "scripts/gpu/remote_bootstrap.py"
    encoded = base64.urlsafe_b64encode(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).decode("ascii").rstrip("=")
    return subprocess.run(
        [sys.executable, script, action, encoded],
        cwd=cwd,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )


def test_publish_renames_verified_staging_and_switches_current(
    tmp_path: Path, monkeypatch,
) -> None:
    context = make_context(tmp_path)
    staging = context.layout.releases / ".staging-test"
    staging.mkdir()
    (staging / "marker").write_text("payload", encoding="utf-8")
    monkeypatch.setattr(remote_control, "deployment_lock", unlocked)
    monkeypatch.setattr(
        remote_control,
        "validate_staging_release",
        lambda _path: SimpleNamespace(source_id=SOURCE_ID),
    )
    result = dispatch(
        {"action": "publish", "staging": staging.name}, context=context
    )
    release = context.layout.releases / SOURCE_ID
    assert release.is_dir()
    assert context.layout.current.resolve() == release.resolve()
    assert result["status"] == "PUBLISHED"


def test_publish_rejects_staging_name_replacement_during_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    staging = context.layout.releases / ".staging-test"
    staging.mkdir()
    (staging / "marker").write_text("verified", encoding="utf-8")
    moved = context.layout.releases / ".moved-staging"

    def replace_staging(_path: Path) -> SimpleNamespace:
        staging.rename(moved)
        staging.mkdir()
        (staging / "marker").write_text("replacement", encoding="utf-8")
        return SimpleNamespace(source_id=SOURCE_ID)

    monkeypatch.setattr(remote_control, "deployment_lock", unlocked)
    monkeypatch.setattr(remote_control, "validate_staging_release", replace_staging)
    with pytest.raises(ValueError, match="replaced|identity"):
        dispatch(
            {"action": "publish", "staging": staging.name}, context=context
        )
    assert not (context.layout.releases / SOURCE_ID).exists()
    assert (moved / "marker").read_text(encoding="utf-8") == "verified"


def test_run_binds_source_id_not_mutable_current(tmp_path: Path, monkeypatch) -> None:
    context = make_context(tmp_path)
    first = context.layout.releases / SOURCE_ID
    second = context.layout.releases / SECOND_SOURCE_ID
    first.mkdir()
    second.mkdir()
    (first / "marker").write_text("old", encoding="utf-8")
    (second / "marker").write_text("new", encoding="utf-8")
    context.layout.current.symlink_to(second.name)
    captured = {}

    def fake_start(_context, request_path: Path, _session_name: str) -> None:
        captured["request"] = json.loads(request_path.read_text(encoding="utf-8"))
        run_dir = request_path.parent
        captured["runtime"] = json.loads(
            (run_dir / "runner_runtime.json").read_text(encoding="utf-8")
        )
        captured["run_code"] = run_dir / "code"
        atomic_write_json(run_dir / "state.json", {"state": "RUNNING"})

    monkeypatch.setattr(remote_control, "start_detached_runner", fake_start)
    result = dispatch(
        {
            "action": "start",
            "run_id": RUN_ID,
            "team_user": "hajunseo",
            "gpu_id": 0,
            "source_id": SOURCE_ID,
            "remote_data": str(context.remote_base / "shared_data/open"),
            "argv": ["python", "train.py"],
            "env": {},
        },
        context=context,
    )
    assert result["state"] == "RUNNING"
    assert captured["request"]["source_id"] == SOURCE_ID
    assert (captured["run_code"] / "marker").read_text() == "old"
    assert (captured["run_code"] / "open/train").is_symlink()
    assert (captured["run_code"] / "open/test").is_symlink()
    assert (captured["run_code"] / "open/train").resolve() == (
        context.remote_base / "shared_data/open/train"
    )
    assert json.loads(
        (captured["run_code"].parent / "run_meta.json").read_text()
    )["remote_data"] == str(context.remote_base / "shared_data/open")
    assert captured["runtime"] == {
        "schema_version": 1,
        "remote_base": str(context.remote_base),
        "user_root": str(context.layout.user_root),
        "run_dir": str(context.layout.runs / RUN_ID),
        "run_code": str(context.layout.runs / RUN_ID / "code"),
        "lock_root": str(context.remote_base / ".gpu-locks"),
        "lock_backend": "flock",
        "session_name": f"baram-{RUN_ID}",
    }


def test_start_rejects_remote_data_outside_approved_base(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    outside = tmp_path / "outside/open"
    (outside / "train").mkdir(parents=True)
    (outside / "test").mkdir()

    with pytest.raises(ValueError, match="below remote_base"):
        remote_control._approved_remote_data(str(outside), context)


def test_reconcile_requires_lost_diagnosis(tmp_path: Path, monkeypatch) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    atomic_write_json(run_dir / "state.json", {"state": "RUNNING"})
    monkeypatch.setattr(
        remote_control,
        "diagnose_run",
        lambda *_args, **_kwargs: SimpleNamespace(effective_state="RUNNING"),
    )
    with pytest.raises(ValueError, match="still live"):
        dispatch({"action": "reconcile", "run_id": RUN_ID}, context=context)


def test_dispatch_rejects_unknown_actions_and_keys(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    with pytest.raises(ValueError, match="unknown action"):
        dispatch({"action": "remove"}, context=context)
    with pytest.raises(ValueError, match="keys"):
        dispatch({"action": "list", "surprise": True}, context=context)


def test_log_is_bounded_cursor_based_and_rejects_symlinks(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    atomic_write_json(run_dir / "state.json", {"state": "SUCCEEDED"})
    (logs / "train.log").write_bytes("가나다\nsecond\n".encode("utf-8"))

    first = dispatch(
        {"action": "log", "run_id": RUN_ID, "cursor": 0, "max_bytes": 5},
        context=context,
    )
    assert first["cursor"] == 5
    assert first["text"] == "가�"
    assert first["terminal"] is True
    with pytest.raises(ValueError, match="max_bytes"):
        dispatch(
            {
                "action": "log",
                "run_id": RUN_ID,
                "cursor": 0,
                "max_bytes": 262145,
            },
            context=context,
        )

    outside = tmp_path / "outside.log"
    outside.write_text("secret", encoding="utf-8")
    (logs / "train.log").unlink()
    (logs / "train.log").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink|regular"):
        dispatch(
            {"action": "log", "run_id": RUN_ID, "cursor": 0, "max_bytes": 32},
            context=context,
        )


def test_bootstrap_probe_is_read_only(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    marker = candidate / "marker"
    marker.write_text("keep", encoding="utf-8")
    before = sorted(
        (str(path.relative_to(tmp_path)), path.lstat().st_mode, path.is_symlink())
        for path in tmp_path.rglob("*")
    )
    completed = _bootstrap(
        "probe",
        {"team_user": "hajunseo", "candidates": [str(candidate)]},
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["status"] == "PROBED"
    assert result["candidates"][0]["realpath"] == str(candidate)
    assert set(result["candidates"][0]) == {
        "path",
        "realpath",
        "exists",
        "is_dir",
        "writable",
        "filesystem_type",
        "free_bytes",
    }
    after = sorted(
        (str(path.relative_to(tmp_path)), path.lstat().st_mode, path.is_symlink())
        for path in tmp_path.rglob("*")
    )
    assert after == before
    assert marker.read_text(encoding="utf-8") == "keep"


def test_bootstrap_init_uses_only_reverified_approved_base(tmp_path: Path) -> None:
    approved = tmp_path / "approved"
    approved.mkdir()
    escaped = tmp_path / "escaped"
    completed = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(approved),
            "remote_base_realpath": str(approved.resolve()),
        },
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    user_root = approved / "workspaces/hajunseo"
    assert Path(result["user_root"]) == user_root
    assert {path.name for path in user_root.iterdir()} == {
        ".baram-user-root.json",
        "tools",
        "releases",
        "runs",
        "envs",
        "locks",
        "incoming",
    }
    sentinel = json.loads(
        (user_root / ".baram-user-root.json").read_text(encoding="utf-8")
    )
    assert set(sentinel) == {
        "schema_version",
        "team_user",
        "remote_base_realpath",
        "user_root",
        "created_at",
    }
    assert not escaped.exists()


def test_bootstrap_init_rejects_changed_probe_realpath(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    completed = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(candidate),
            "remote_base_realpath": str(other),
        },
        cwd=tmp_path,
    )
    assert completed.returncode != 0
    assert not (candidate / "workspaces").exists()
    assert not (other / "workspaces").exists()


def test_bootstrap_install_tools_rejects_hash_mismatch(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    initialized = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(base),
            "remote_base_realpath": str(base),
        },
        cwd=tmp_path,
    )
    assert initialized.returncode == 0, initialized.stderr
    user_root = base / "workspaces/hajunseo"
    staging_name = ".staging-" + "1" * 32
    staging = user_root / "tools" / staging_name
    staging.mkdir()
    tool = staging / "remote_control.py"
    tool.write_text("print('safe')\n", encoding="utf-8")
    files = [
        {
            "path": "remote_control.py",
            "mode": tool.stat().st_mode & 0o777,
            "size_bytes": tool.stat().st_size,
            "sha256": hashlib.sha256(b"wrong").hexdigest(),
        }
    ]
    tools_id = hashlib.sha256(
        json.dumps(
            {"schema_version": 1, "files": files},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": 1,
        "tools_id": tools_id,
        "files": files,
    }
    (staging / ".baram-tools.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    completed = _bootstrap(
        "install-tools",
        {
            "team_user": "hajunseo",
            "remote_base_realpath": str(base),
            "staging_name": staging_name,
        },
        cwd=tmp_path,
    )
    assert completed.returncode != 0
    assert "hash" in completed.stderr.lower()
    assert staging.is_dir()
    assert not (user_root / "tools" / manifest["tools_id"]).exists()


def _write_tools_staging(
    base: Path, *, staging_token: str, extra: bool = False, symlink: bool = False
) -> tuple[Path, str]:
    user_root = base / "workspaces/hajunseo"
    staging = user_root / "tools" / f".staging-{staging_token}"
    staging.mkdir()
    tool = staging / "remote_control.py"
    tool.write_text("print('safe')\n", encoding="utf-8")
    tool.chmod(0o640)
    files = [
        {
            "path": "remote_control.py",
            "mode": 0o640,
            "size_bytes": tool.stat().st_size,
            "sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
        }
    ]
    tools_id = hashlib.sha256(
        json.dumps(
            {"schema_version": 1, "files": files},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest = {"schema_version": 1, "tools_id": tools_id, "files": files}
    (staging / ".baram-tools.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    if extra:
        (staging / "extra.py").write_text("extra\n", encoding="utf-8")
    if symlink:
        (staging / "linked.py").symlink_to(tool)
    return staging, tools_id


def test_bootstrap_install_tools_is_content_addressed_and_idempotent(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    initialized = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(base),
            "remote_base_realpath": str(base),
        },
        cwd=tmp_path,
    )
    assert initialized.returncode == 0, initialized.stderr
    first_staging, tools_id = _write_tools_staging(base, staging_token="2" * 32)
    first = _bootstrap(
        "install-tools",
        {
            "team_user": "hajunseo",
            "remote_base_realpath": str(base),
            "staging_name": first_staging.name,
        },
        cwd=tmp_path,
    )
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["status"] == "INSTALLED"
    current = base / "workspaces/hajunseo/tools/current"
    assert current.resolve() == current.parent / tools_id

    second_staging, second_id = _write_tools_staging(base, staging_token="3" * 32)
    assert second_id == tools_id
    second = _bootstrap(
        "install-tools",
        {
            "team_user": "hajunseo",
            "remote_base_realpath": str(base),
            "staging_name": second_staging.name,
        },
        cwd=tmp_path,
    )
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["status"] == "ALREADY_PRESENT"


def test_bootstrap_tool_publish_falls_back_when_nfs_rejects_renameat2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "staging"
    source.mkdir()
    (source / "manifest").write_text("verified", encoding="utf-8")

    class UnsupportedRenameat2:
        @staticmethod
        def renameat2(*_args: object) -> int:
            ctypes.set_errno(errno.EINVAL)
            return -1

    monkeypatch.setattr(
        remote_bootstrap.ctypes,
        "CDLL",
        lambda *_args, **_kwargs: UnsupportedRenameat2(),
    )
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        remote_bootstrap._rename_noreplace_at(
            directory_fd, source.name, "published"
        )
    finally:
        os.close(directory_fd)

    assert not source.exists()
    assert (tmp_path / "published/manifest").read_text(encoding="utf-8") == "verified"


def test_bootstrap_tool_publish_fallback_never_replaces_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "staging"
    source.mkdir()
    (source / "manifest").write_text("new", encoding="utf-8")
    target = tmp_path / "published"
    target.mkdir()
    (target / "manifest").write_text("existing", encoding="utf-8")

    monkeypatch.setattr(remote_bootstrap.ctypes, "CDLL", lambda *_a, **_k: object())
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(FileExistsError):
            remote_bootstrap._rename_noreplace_at(
                directory_fd, source.name, target.name
            )
    finally:
        os.close(directory_fd)

    assert source.is_dir()
    assert (target / "manifest").read_text(encoding="utf-8") == "existing"


@pytest.mark.parametrize("kind", ["extra", "symlink"])
def test_bootstrap_install_tools_rejects_unmanifested_or_nonregular_files(
    tmp_path: Path, kind: str
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    initialized = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(base),
            "remote_base_realpath": str(base),
        },
        cwd=tmp_path,
    )
    assert initialized.returncode == 0, initialized.stderr
    staging, tools_id = _write_tools_staging(
        base,
        staging_token=("4" if kind == "extra" else "5") * 32,
        extra=kind == "extra",
        symlink=kind == "symlink",
    )
    completed = _bootstrap(
        "install-tools",
        {
            "team_user": "hajunseo",
            "remote_base_realpath": str(base),
            "staging_name": staging.name,
        },
        cwd=tmp_path,
    )
    assert completed.returncode != 0
    assert not (staging.parent / tools_id).exists()


def test_start_detached_runner_never_uses_a_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    request_path = run_dir / "request.json"
    request_path.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    class FakePopen:
        pid = 1234

        def __init__(self, argv, **kwargs):
            captured["argv"] = list(argv)
            captured.update(kwargs)

        def poll(self):
            return None

    monkeypatch.setattr(remote_control.shutil, "which", lambda _name: None)
    monkeypatch.setattr(remote_control.subprocess, "Popen", FakePopen)
    remote_control.start_detached_runner(context, request_path, f"baram-{RUN_ID}")
    assert captured["argv"][-2:] == ["--request", str(request_path)]
    assert captured["shell"] is False
    assert captured["start_new_session"] is True


def test_detached_fallback_leaves_fast_terminal_state_to_bounded_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    request_path = run_dir / "request.json"
    request_path.write_text("{}", encoding="utf-8")

    class FastTerminalPopen:
        def __init__(self, *_args, **_kwargs):
            pass

        def poll(self):
            return 75

    monkeypatch.setattr(remote_control.shutil, "which", lambda _name: None)
    monkeypatch.setattr(remote_control.subprocess, "Popen", FastTerminalPopen)
    remote_control.start_detached_runner(
        context, request_path, f"baram-{RUN_ID}"
    )


def test_layout_is_exact_and_deployment_lock_is_personal(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    assert context.layout.locks == context.layout.user_root / "locks"
    assert context.remote_base / ".gpu-locks" != context.layout.locks
    with remote_control.deployment_lock(context.layout):
        assert (context.layout.locks / "deployment.flock").is_file()
        with pytest.raises(BlockingIOError):
            with remote_control.deployment_lock(context.layout):
                pass
    assert (context.layout.locks / "deployment.flock").read_bytes() == b""


def test_publish_requires_frozen_metadata_names(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    staging = context.layout.releases / ".staging-real"
    staging.mkdir()
    (staging / "marker").write_text("payload", encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError), match="baram-release|manifest"):
        remote_control.validate_staging_release(staging)


def test_control_main_writes_one_json_response(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    script = Path(remote_control.__file__)
    payload = {
        "action": "probe",
        "remote_base": str(context.remote_base),
        "team_user": context.team_user,
    }
    completed = subprocess.run(
        [sys.executable, script],
        input=json.dumps(payload),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["status"] == "PROBED"
    assert completed.stdout.count("\n") == 1


def test_bootstrap_rejects_unknown_keys_and_non_base64_payload(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    unknown = _bootstrap(
        "probe",
        {
            "team_user": "hajunseo",
            "candidates": [str(candidate)],
            "unknown": True,
        },
        cwd=tmp_path,
    )
    assert unknown.returncode != 0
    script = Path(__file__).parents[1] / "scripts/gpu/remote_bootstrap.py"
    malformed = subprocess.run(
        [sys.executable, script, "probe", "bad+payload"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert malformed.returncode != 0


def test_bootstrap_tool_scan_rejects_file_mode_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = tmp_path / "remote_control.py"
    tool.write_text("print('ok')\n", encoding="utf-8")
    tool.chmod(0o644)
    original_hash = remote_bootstrap._hash_file_at

    def change_mode_before_hash(directory_fd: int, name: str) -> tuple[int, str]:
        os.chmod(name, 0o600, dir_fd=directory_fd, follow_symlinks=False)
        return original_hash(directory_fd, name)

    monkeypatch.setattr(remote_bootstrap, "_hash_file_at", change_mode_before_hash)
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(ValueError, match="changed"):
            remote_bootstrap._scan_tool_tree(directory_fd)
    finally:
        os.close(directory_fd)


def test_run_path_symlink_is_rejected_without_touching_target(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    release = context.layout.releases / SOURCE_ID
    release.mkdir()
    (release / "marker").write_text("source", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (context.layout.runs / RUN_ID).symlink_to(outside, target_is_directory=True)
    with pytest.raises((FileExistsError, ValueError), match="exists|symlink"):
        dispatch(
            {
                "action": "start",
                "run_id": RUN_ID,
                "team_user": "hajunseo",
                "gpu_id": 0,
                "source_id": SOURCE_ID,
                "remote_data": str(context.remote_base / "shared_data/open"),
                "argv": ["python", "train.py"],
                "env": {},
            },
            context=context,
        )
    assert list(outside.iterdir()) == []


def test_start_rejects_malformed_verified_lock_backend(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    lock_root = context.remote_base / ".gpu-locks"
    lock_root.mkdir()
    atomic_write_json(
        lock_root / "backend.json",
        {"lock_root": str(lock_root), "backend": "unsafe", "gpu_id": 0},
    )
    with pytest.raises(ValueError, match="backend"):
        remote_control._selected_lock_backend(context, 0)


def test_start_never_falls_back_from_corrupt_lock_backend_json(
    tmp_path: Path,
) -> None:
    context = make_context(tmp_path)
    lock_root = context.remote_base / ".gpu-locks"
    lock_root.mkdir()
    (lock_root / "backend.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON|backend"):
        remote_control._selected_lock_backend(context, 0)


def test_installed_context_derives_layout_from_packaged_scripts_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = (
        tmp_path
        / "baram2026/workspaces/hajunseo/tools"
        / ("f" * 64)
        / "scripts/gpu/remote_control.py"
    )
    installed.parent.mkdir(parents=True)
    installed.write_text("# installed\n", encoding="utf-8")
    monkeypatch.setattr(remote_control, "__file__", str(installed))
    context = remote_control._installed_context()
    assert context.remote_base == tmp_path / "baram2026"
    assert context.layout.user_root == tmp_path / "baram2026/workspaces/hajunseo"
    assert context.team_user == "hajunseo"


def _real_release_staging(context: ControlContext, name: str) -> tuple[Path, str]:
    staging = context.layout.releases / name
    staging.mkdir()
    ignore = staging / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    (staging / "train.py").write_text("print('train')\n", encoding="utf-8")
    identity = build_source_identity(staging, ignore, commit_id="a" * 40)
    atomic_write_json(
        staging / ".baram-release.json", source_manifest_payload(identity)
    )
    (staging / ".baram-release-complete").write_text(
        identity.source_id + "\n", encoding="ascii"
    )
    return staging, identity.source_id


def test_publish_validates_frozen_metadata_and_is_idempotent(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    staging, source_id = _real_release_staging(context, ".staging-one")
    first = dispatch(
        {"action": "publish", "staging": staging.name}, context=context
    )
    assert first["status"] == "PUBLISHED"
    assert first["source_id"] == source_id

    second_staging, second_id = _real_release_staging(context, ".staging-two")
    assert second_id == source_id
    second = dispatch(
        {"action": "publish", "staging": second_staging.name}, context=context
    )
    assert second["status"] == "ALREADY_PRESENT"
    assert context.layout.current.readlink() == Path(source_id)


def test_tar_extract_publish_and_current_are_content_bound(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    ignore = source / ".gpuignore"
    ignore.write_text("", encoding="utf-8")
    (source / "train.py").write_text("print('ok')\n", encoding="utf-8")
    identity = build_source_identity(source, ignore, commit_id="a" * 40)
    incoming_name = "1" * 32 + ".tar"
    archive = context.layout.incoming / incoming_name
    build_tar_archive(identity, source, archive)

    extracted = dispatch(
        {
            "action": "extract",
            "incoming": incoming_name,
            "staging": ".staging-tar",
            "manifest": source_manifest_payload(identity),
        },
        context=context,
    )
    assert extracted["status"] == "EXTRACTED"
    assert not archive.exists()
    published = dispatch(
        {"action": "publish", "staging": ".staging-tar"}, context=context
    )
    assert published["source_id"] == identity.source_id
    assert dispatch({"action": "current"}, context=context) == {
        "status": "OK",
        "source_id": identity.source_id,
    }


def test_cleanup_incoming_is_bounded_and_idempotent(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    name = "2" * 32 + ".tar"
    archive = context.layout.incoming / name
    archive.write_bytes(b"partial")
    assert dispatch(
        {"action": "cleanup-incoming", "incoming": name}, context=context
    )["status"] == "REMOVED"
    assert dispatch(
        {"action": "cleanup-incoming", "incoming": name}, context=context
    )["status"] == "ABSENT"


def test_publish_rejects_wrong_completion_sentinel(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    staging, _source_id = _real_release_staging(context, ".staging-bad")
    (staging / ".baram-release-complete").write_text(
        SECOND_SOURCE_ID + "\n", encoding="ascii"
    )
    with pytest.raises(ValueError, match="completion sentinel"):
        dispatch({"action": "publish", "staging": staging.name}, context=context)
    assert staging.is_dir()
    assert not context.layout.current.exists()


def test_task3_loads_exact_runtime_written_before_detached_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    release = context.layout.releases / SOURCE_ID
    release.mkdir()
    (release / "train.py").write_text("print('ok')\n", encoding="utf-8")
    lock_root = context.remote_base / ".gpu-locks"
    lock_root.mkdir()
    atomic_write_json(
        lock_root / "backend.json",
        {"lock_root": str(lock_root), "backend": "flock", "gpu_id": 0},
    )
    captured: dict[str, object] = {}

    def fake_start(_context, request_path: Path, _session_name: str) -> None:
        runtime = load_runner_runtime(request_path)
        try:
            captured["runtime"] = runtime
        finally:
            assert runtime.filesystem is not None
            runtime.filesystem.close()
        atomic_write_json(request_path.parent / "state.json", {"state": "RUNNING"})

    monkeypatch.setattr(remote_control, "start_detached_runner", fake_start)
    result = dispatch(
        {
            "action": "start",
            "run_id": RUN_ID,
            "team_user": "hajunseo",
            "gpu_id": 0,
            "source_id": SOURCE_ID,
            "remote_data": str(context.remote_base / "shared_data/open"),
            "argv": ["python", "train.py"],
            "env": {},
        },
        context=context,
    )
    runtime = captured["runtime"]
    assert result["state"] == "RUNNING"
    assert runtime.lock_config.lock_root == lock_root
    assert runtime.run_code == context.layout.runs / RUN_ID / "code"


def test_start_fails_if_run_name_is_replaced_during_detach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    release = context.layout.releases / SOURCE_ID
    release.mkdir()
    (release / "train.py").write_text("print('ok')\n", encoding="utf-8")
    moved = context.layout.runs / "moved-original"

    def replacing_start(_context, request_path: Path, _session_name: str) -> None:
        request_path.parent.rename(moved)
        request_path.parent.mkdir()
        atomic_write_json(request_path.parent / "state.json", {"state": "RUNNING"})

    monkeypatch.setattr(remote_control, "start_detached_runner", replacing_start)
    with pytest.raises(ValueError, match="identity|replaced"):
        dispatch(
            {
                "action": "start",
                "run_id": RUN_ID,
                "team_user": "hajunseo",
                "gpu_id": 0,
                "source_id": SOURCE_ID,
                "remote_data": str(context.remote_base / "shared_data/open"),
                "argv": ["python", "train.py"],
                "env": {},
            },
            context=context,
        )
    assert json.loads((moved / "state.json").read_text())["state"] == "STARTING"
    assert json.loads(
        (context.layout.runs / RUN_ID / "state.json").read_text()
    )["state"] == "RUNNING"


def test_snapshot_rejects_regular_file_replaced_after_classification(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    source_file = source / "train.py"
    source_file.write_text("original\n", encoding="utf-8")
    classified = source_file.lstat()
    replacement = source / "replacement.py"
    replacement.write_text("replacement\n", encoding="utf-8")
    os.replace(replacement, source_file)
    source_fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY)
    destination_fd = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(ValueError, match="changed|replaced"):
            remote_control._copy_file_at(
                source_fd, destination_fd, "train.py", classified
            )
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def test_status_is_read_only_and_reconcile_is_explicit(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    atomic_write_json(run_dir / "state.json", {"state": "RUNNING"})
    before = (run_dir / "state.json").read_bytes()
    status_result = dispatch(
        {"action": "status", "run_id": RUN_ID}, context=context
    )
    assert status_result["persisted_state"] == "RUNNING"
    assert status_result["effective_state"] == "LOST"
    assert (run_dir / "state.json").read_bytes() == before

    reconciled = dispatch(
        {"action": "reconcile", "run_id": RUN_ID}, context=context
    )
    assert reconciled["state"] == "LOST"
    assert json.loads((run_dir / "state.json").read_text())["state"] == "LOST"


def test_status_rejects_run_name_replacement_after_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    atomic_write_json(run_dir / "state.json", {"state": "RUNNING"})
    moved = context.layout.runs / "moved-status"
    real_read = remote_control.read_bounded_json_at
    armed = True

    def replacing_read(directory, relative, **kwargs):
        nonlocal armed
        result = real_read(directory, relative, **kwargs)
        if armed and relative == "state.json":
            armed = False
            run_dir.rename(moved)
            run_dir.mkdir()
            atomic_write_json(run_dir / "state.json", {"state": "SUCCEEDED"})
        return result

    monkeypatch.setattr(remote_control, "read_bounded_json_at", replacing_read)
    with pytest.raises(ValueError, match="identity|replaced"):
        dispatch({"action": "status", "run_id": RUN_ID}, context=context)


def test_status_rejects_unknown_persisted_state_keys(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    atomic_write_json(
        run_dir / "state.json", {"state": "RUNNING", "unknown": True}
    )
    with pytest.raises(ValueError, match="state.*keys|keys.*state"):
        dispatch({"action": "status", "run_id": RUN_ID}, context=context)


def test_reconcile_checks_pinned_run_identity_before_state_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    atomic_write_json(run_dir / "state.json", {"state": "RUNNING"})
    moved = context.layout.runs / "moved-reconcile"

    def replacing_diagnosis(*_args, **_kwargs):
        run_dir.rename(moved)
        run_dir.mkdir()
        atomic_write_json(run_dir / "state.json", {"state": "RUNNING"})
        return SimpleNamespace(effective_state="LOST")

    monkeypatch.setattr(remote_control, "diagnose_run", replacing_diagnosis)
    with pytest.raises(ValueError, match="identity|replaced"):
        dispatch({"action": "reconcile", "run_id": RUN_ID}, context=context)
    assert json.loads((moved / "state.json").read_text())["state"] == "RUNNING"
    assert json.loads((run_dir / "state.json").read_text())["state"] == "RUNNING"


def test_reconcile_rechecks_lost_evidence_immediately_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    atomic_write_json(run_dir / "state.json", {"state": "RUNNING"})
    diagnoses = iter(
        [
            SimpleNamespace(effective_state="LOST"),
            SimpleNamespace(effective_state="RUNNING"),
        ]
    )
    monkeypatch.setattr(
        remote_control,
        "diagnose_run",
        lambda *_args, **_kwargs: next(diagnoses),
    )
    with pytest.raises(ValueError, match="still live|changed"):
        dispatch({"action": "reconcile", "run_id": RUN_ID}, context=context)
    assert json.loads((run_dir / "state.json").read_text())["state"] == "RUNNING"


def test_pull_manifest_returns_only_hash_verified_defaults(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    outputs = run_dir / "outputs"
    outputs.mkdir(parents=True)
    compact = run_dir / "run_meta.json"
    compact.write_text("{}\n", encoding="utf-8")
    model = outputs / "model.bin"
    model.write_bytes(b"model")

    def entry(path: str, *, pull_default: bool) -> dict[str, object]:
        file_path = run_dir / path
        raw = file_path.read_bytes()
        return {
            "path": path,
            "kind": "metadata" if pull_default else "model",
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "pull_default": pull_default,
        }

    entries = [
        entry("outputs/model.bin", pull_default=False),
        entry("run_meta.json", pull_default=True),
    ]
    entries.sort(key=lambda item: str(item["path"]).encode("utf-8"))
    manifest = {
        "schema_version": 1,
        "run_id": RUN_ID,
        "team_user": "hajunseo",
        "source_id": SOURCE_ID,
        "generated_at": "2026-07-20T19:00:00Z",
        "artifacts": entries,
        "default_total_size_bytes": compact.stat().st_size,
    }
    atomic_write_json(run_dir / "artifact_manifest.json", manifest)
    result = dispatch(
        {"action": "pull-manifest", "run_id": RUN_ID}, context=context
    )
    assert [item["path"] for item in result["artifacts"]] == ["run_meta.json"]
    assert result["default_total_size_bytes"] == compact.stat().st_size
    full = dispatch(
        {"action": "pull-manifest-full", "run_id": RUN_ID}, context=context
    )
    assert [item["path"] for item in full["artifacts"]] == [
        "outputs/model.bin",
        "run_meta.json",
    ]

    compact.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        dispatch({"action": "pull-manifest", "run_id": RUN_ID}, context=context)

    compact.write_text("{}\n", encoding="utf-8")
    for item in entries:
        if item["path"] == "run_meta.json":
            item["kind"] = "model"
    atomic_write_json(run_dir / "artifact_manifest.json", manifest)
    with pytest.raises(ValueError, match="kind|default"):
        dispatch({"action": "pull-manifest", "run_id": RUN_ID}, context=context)

    for item in entries:
        if item["path"] == "run_meta.json":
            item["kind"] = "metadata"
    manifest["schema_version"] = True
    atomic_write_json(run_dir / "artifact_manifest.json", manifest)
    with pytest.raises(ValueError, match="schema|identity"):
        dispatch({"action": "pull-manifest", "run_id": RUN_ID}, context=context)

    manifest["schema_version"] = 1
    manifest["generated_at"] = 1
    atomic_write_json(run_dir / "artifact_manifest.json", manifest)
    with pytest.raises(ValueError, match="generated_at"):
        dispatch({"action": "pull-manifest", "run_id": RUN_ID}, context=context)


def test_unlock_requires_complete_stale_evidence(tmp_path: Path) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    atomic_write_json(
        run_dir / "state.json",
        {
            "schema_version": 1,
            "state": "FAILED",
            "run_id": RUN_ID,
            "team_user": "hajunseo",
            "gpu_id": 0,
            "source_id": SOURCE_ID,
            "session_name": f"baram-{RUN_ID}",
            "hostname": os.uname().nodename,
            "runner_pid": 999_999_999,
            "child_pid": None,
            "lock_backend": "mkdir",
            "started_at": "2026-07-20T19:00:00Z",
            "updated_at": "2026-07-20T19:01:00Z",
            "finished_at": "2026-07-20T19:01:00Z",
            "exit_code": 1,
            "error": None,
            "artifact_error": None,
        },
    )
    lock_dir = context.remote_base / ".gpu-locks/gpu0.lockdir"
    lock_dir.mkdir(parents=True)
    atomic_write_json(
        lock_dir / "owner.json",
        {
            "run_id": RUN_ID,
            "team_user": "hajunseo",
            "hostname": os.uname().nodename,
            "pid": 999_999_999,
            "started_at": "2026-07-20T19:00:00Z",
            "gpu_id": 0,
        },
    )
    with pytest.raises(ValueError, match="stale=true"):
        dispatch(
            {"action": "unlock", "run_id": RUN_ID, "stale": False},
            context=context,
        )
    result = dispatch(
        {"action": "unlock", "run_id": RUN_ID, "stale": True},
        context=context,
    )
    assert result["status"] == "UNLOCKED"
    assert not lock_dir.exists()


def test_unlock_rechecks_run_state_immediately_before_lock_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = make_context(tmp_path)
    run_dir = context.layout.runs / RUN_ID
    run_dir.mkdir()
    state = {
        "schema_version": 1,
        "state": "FAILED",
        "run_id": RUN_ID,
        "team_user": "hajunseo",
        "gpu_id": 0,
        "source_id": SOURCE_ID,
        "session_name": f"baram-{RUN_ID}",
        "hostname": os.uname().nodename,
        "runner_pid": 999_999_999,
        "child_pid": None,
        "lock_backend": "mkdir",
        "started_at": "2026-07-20T19:00:00Z",
        "updated_at": "2026-07-20T19:01:00Z",
        "finished_at": "2026-07-20T19:01:00Z",
        "exit_code": 1,
        "error": None,
        "artifact_error": None,
    }
    atomic_write_json(run_dir / "state.json", state)
    lock_dir = context.remote_base / ".gpu-locks/gpu0.lockdir"
    lock_dir.mkdir(parents=True)
    atomic_write_json(
        lock_dir / "owner.json",
        {
            "run_id": RUN_ID,
            "team_user": "hajunseo",
            "hostname": os.uname().nodename,
            "pid": 999_999_999,
            "started_at": "2026-07-20T19:00:00Z",
            "gpu_id": 0,
        },
    )
    original_check = remote_control.can_unlock_stale

    def change_state_after_check(*args, **kwargs) -> bool:
        allowed = original_check(*args, **kwargs)
        changed = dict(state)
        changed["state"] = "RUNNING"
        atomic_write_json(run_dir / "state.json", changed)
        return allowed

    monkeypatch.setattr(
        remote_control, "can_unlock_stale", change_state_after_check
    )
    with pytest.raises(ValueError, match="state|evidence|changed"):
        dispatch(
            {"action": "unlock", "run_id": RUN_ID, "stale": True},
            context=context,
        )
    assert lock_dir.is_dir()


def test_bootstrap_init_is_idempotent_and_never_overwrites_sentinel(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    payload = {
        "team_user": "hajunseo",
        "candidate": str(base),
        "remote_base_realpath": str(base),
    }
    first = _bootstrap("init", payload, cwd=tmp_path)
    assert first.returncode == 0, first.stderr
    sentinel = base / "workspaces/hajunseo/.baram-user-root.json"
    before = sentinel.read_bytes()
    second = _bootstrap("init", payload, cwd=tmp_path)
    assert second.returncode == 0, second.stderr
    assert sentinel.read_bytes() == before

    changed = json.loads(before)
    changed["team_user"] = "attacker"
    sentinel.write_text(json.dumps(changed), encoding="utf-8")
    poisoned = sentinel.read_bytes()
    rejected = _bootstrap("init", payload, cwd=tmp_path)
    assert rejected.returncode != 0
    assert sentinel.read_bytes() == poisoned


def test_bootstrap_init_checks_existing_sentinel_before_creating_children(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    user_root = base / "workspaces/hajunseo"
    user_root.mkdir(parents=True)
    sentinel = user_root / ".baram-user-root.json"
    sentinel.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "team_user": "attacker",
                "remote_base_realpath": str(base),
                "user_root": str(user_root),
                "created_at": "2026-07-20T19:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    completed = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(base),
            "remote_base_realpath": str(base),
        },
        cwd=tmp_path,
    )
    assert completed.returncode != 0
    assert {path.name for path in user_root.iterdir()} == {
        ".baram-user-root.json"
    }


def test_bootstrap_init_rejects_symlinked_existing_sentinel(tmp_path: Path) -> None:
    base = tmp_path / "base"
    user_root = base / "workspaces/hajunseo"
    user_root.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("keep\n", encoding="utf-8")
    sentinel = user_root / ".baram-user-root.json"
    sentinel.symlink_to(outside)
    completed = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(base),
            "remote_base_realpath": str(base),
        },
        cwd=tmp_path,
    )
    assert completed.returncode != 0
    assert sentinel.is_symlink()
    assert outside.read_text(encoding="utf-8") == "keep\n"
    assert {path.name for path in user_root.iterdir()} == {
        ".baram-user-root.json"
    }


def test_bootstrap_init_rejects_boolean_sentinel_schema(tmp_path: Path) -> None:
    base = tmp_path / "base"
    user_root = base / "workspaces/hajunseo"
    user_root.mkdir(parents=True)
    sentinel = user_root / ".baram-user-root.json"
    sentinel.write_text(
        json.dumps(
            {
                "schema_version": True,
                "team_user": "hajunseo",
                "remote_base_realpath": str(base),
                "user_root": str(user_root),
                "created_at": "2026-07-20T19:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    completed = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(base),
            "remote_base_realpath": str(base),
        },
        cwd=tmp_path,
    )
    assert completed.returncode != 0


@pytest.mark.parametrize("mutation", ["mode", "tools_id"])
def test_bootstrap_install_tools_rejects_invalid_mode_or_identity(
    tmp_path: Path, mutation: str
) -> None:
    base = tmp_path / "base"
    base.mkdir()
    initialized = _bootstrap(
        "init",
        {
            "team_user": "hajunseo",
            "candidate": str(base),
            "remote_base_realpath": str(base),
        },
        cwd=tmp_path,
    )
    assert initialized.returncode == 0, initialized.stderr
    staging, tools_id = _write_tools_staging(
        base, staging_token=("6" if mutation == "mode" else "7") * 32
    )
    manifest_path = staging / ".baram-tools.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "mode":
        manifest["files"][0]["mode"] = 0o1000
    else:
        manifest["tools_id"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    completed = _bootstrap(
        "install-tools",
        {
            "team_user": "hajunseo",
            "remote_base_realpath": str(base),
            "staging_name": staging.name,
        },
        cwd=tmp_path,
    )
    assert completed.returncode != 0
    assert not (staging.parent / tools_id).exists()
