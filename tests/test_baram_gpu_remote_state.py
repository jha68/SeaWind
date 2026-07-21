from __future__ import annotations

from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from scripts.gpu import remote_runner
from scripts.gpu.remote_runner import (
    RunnerRuntime,
    load_runner_runtime,
    run_request,
)
from scripts.gpu.remote_state import (
    ArtifactEntry,
    FlockLock,
    LockConfig,
    LockOwner,
    MkdirLock,
    RunRequest,
    acquire_gpu_lock,
    can_unlock_stale,
    diagnose_state,
    load_run_request,
    probe_lock_backends,
    write_artifact_manifest,
)
from scripts.gpu import remote_state


RUN_ID = "hajunseo_20260720_190000"
SOURCE_ID = "a" * 12 + "-" + "b" * 12


def request_payload(source_id: str = SOURCE_ID) -> dict[str, object]:
    return {
        "run_id": RUN_ID,
        "team_user": "hajunseo",
        "gpu_id": 0,
        "source_id": source_id,
        "argv": ["python", "-c", "print('ok')"],
        "env": {"EXPERIMENT_NAME": "smoke"},
    }


def make_runtime_fixture(tmp_path: Path, payload: dict[str, object]) -> RunnerRuntime:
    run_dir = tmp_path / "run"
    run_code = run_dir / "code"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "outputs").mkdir()
    run_code.mkdir()
    request_path = run_dir / "request.json"
    request_path.write_text(json.dumps(payload), encoding="utf-8")
    lock_root = tmp_path / "locks"
    lock_root.mkdir()
    (lock_root / "backend.json").write_text(
        json.dumps(
            {"lock_root": str(lock_root), "backend": "flock", "gpu_id": 0}
        ),
        encoding="utf-8",
    )
    return RunnerRuntime(
        request_path=request_path,
        run_dir=run_dir,
        run_code=run_code,
        lock_config=LockConfig(
            lock_root=lock_root, backend="flock", gpu_id=0
        ),
        session_name=f"baram-{payload['run_id']}",
        request=RunRequest.from_dict(payload),
    )


def make_layout_runtime_fixture(tmp_path: Path) -> RunnerRuntime:
    remote_base = tmp_path / "baram2026"
    user_root = remote_base / "workspaces" / "hajunseo"
    run_dir = user_root / "runs" / RUN_ID
    run_code = run_dir / "code"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "outputs").mkdir()
    run_code.mkdir()
    lock_root = remote_base / ".gpu-locks"
    lock_root.mkdir()
    (lock_root / "backend.json").write_text(
        json.dumps(
            {"lock_root": str(lock_root), "backend": "flock", "gpu_id": 0}
        ),
        encoding="utf-8",
    )
    request_path = run_dir / "request.json"
    request_path.write_text(json.dumps(request_payload()), encoding="utf-8")
    runtime_payload = {
        "schema_version": 1,
        "remote_base": str(remote_base),
        "user_root": str(user_root),
        "run_dir": str(run_dir),
        "run_code": str(run_code),
        "lock_root": str(lock_root),
        "lock_backend": "flock",
        "session_name": f"baram-{RUN_ID}",
    }
    (run_dir / "runner_runtime.json").write_text(
        json.dumps(runtime_payload), encoding="utf-8"
    )
    return load_runner_runtime(request_path)


def test_request_rejects_shell_and_reserved_env(tmp_path: Path) -> None:
    payload = request_payload()
    payload["argv"] = "python train.py; id"
    path = tmp_path / "request.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="argv"):
        load_run_request(path)
    payload = request_payload()
    payload["env"] = {"LD_PRELOAD": "/tmp/x.so"}
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="reserved"):
        load_run_request(path)


def test_request_contract_is_exact_bounded_and_immutable(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    payload = request_payload()
    path.write_text(json.dumps(payload), encoding="utf-8")

    request = load_run_request(path)

    assert request == RunRequest.from_dict(payload)
    assert request.argv == ("python", "-c", "print('ok')")
    assert dict(request.env) == {"EXPERIMENT_NAME": "smoke"}
    with pytest.raises(FrozenInstanceError):
        request.gpu_id = 1  # type: ignore[misc]

    for key, value, message in (
        ("extra", True, "keys"),
        ("gpu_id", True, "GPU_ID"),
        ("run_id", "other_20260720", "team_user"),
        ("argv", [""], r"argv\[0\]"),
        ("argv", ["python", "x" * (16 * 1024 + 1)], "argv"),
        ("argv", ["python"] * 257, "argv"),
        ("env", {"BAD-KEY": "x"}, "environment key"),
        ("env", {f"K{i}": "x" for i in range(129)}, "environment"),
        ("env", {"OK": "x" * (16 * 1024 + 1)}, "environment"),
    ):
        invalid = request_payload()
        invalid[key] = value
        path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_run_request(path)


def test_request_replaced_by_symlink_during_open_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request_payload()), encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(request_payload()), encoding="utf-8")
    original_path_open = Path.open
    original_os_open = os.open
    armed = True

    def replace_request() -> None:
        nonlocal armed
        armed = False
        request_path.unlink()
        request_path.symlink_to(outside)

    def racing_path_open(path: Path, *args, **kwargs):
        if armed and path == request_path:
            replace_request()
        return original_path_open(path, *args, **kwargs)

    def racing_os_open(path, flags, *args, **kwargs):
        if armed and path == request_path.name and kwargs.get("dir_fd") is not None:
            replace_request()
        return original_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(Path, "open", racing_path_open)
    monkeypatch.setattr(os, "open", racing_os_open)
    with pytest.raises(ValueError, match="symlink|without following"):
        load_run_request(request_path)


def test_request_growth_after_open_is_rejected_without_unbounded_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request_payload()), encoding="utf-8")
    limit = request_path.stat().st_size + 16
    monkeypatch.setattr(remote_state, "_JSON_LIMIT_BYTES", limit)
    original_open = os.open
    original_read = os.read
    original_json_load = remote_state.json.load
    consumed: list[int] = []
    armed = True

    def growing_open(path, flags, *args, **kwargs):
        nonlocal armed
        fd = original_open(path, flags, *args, **kwargs)
        if armed and path == request_path.name and kwargs.get("dir_fd") is not None:
            armed = False
            with request_path.open("ab") as handle:
                handle.write(b" " * (limit * 4))
        return fd

    def tracking_read(fd, size):
        data = original_read(fd, size)
        consumed.append(len(data))
        return data

    def tracking_json_load(handle):
        data = handle.read()
        consumed.append(len(data.encode("utf-8")))
        return remote_state.json.loads(data)

    monkeypatch.setattr(os, "open", growing_open)
    monkeypatch.setattr(os, "read", tracking_read)
    monkeypatch.setattr(remote_state.json, "load", tracking_json_load)
    with pytest.raises(ValueError, match="size|changed|bound"):
        load_run_request(request_path)
    assert max(consumed, default=0) <= limit + 1
    monkeypatch.setattr(remote_state.json, "load", original_json_load)


def test_request_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    path.write_text(
        "{"
        f'"run_id":"{RUN_ID}",'
        '"team_user":"hajunseo",'
        '"gpu_id":0,"gpu_id":1,'
        f'"source_id":"{SOURCE_ID}",'
        '"argv":["python"],"env":{}'
        "}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate.*gpu_id"):
        load_run_request(path)


def test_load_runner_runtime_revalidates_shared_layout(tmp_path: Path) -> None:
    runtime = make_layout_runtime_fixture(tmp_path)
    assert runtime.session_name == f"baram-{RUN_ID}"
    assert runtime.lock_config.lock_root == tmp_path / "baram2026/.gpu-locks"
    assert runtime.lock_config.gpu_id == 0

    runtime_path = runtime.run_dir / "runner_runtime.json"
    valid = json.loads(runtime_path.read_text(encoding="utf-8"))
    for key, replacement, message in (
        ("lock_root", str(runtime.run_dir / "locks"), "lock_root"),
        ("run_dir", str(runtime.run_dir.parent / "escaped"), "run_dir"),
        ("run_code", str(runtime.run_dir / "other-code"), "run_code"),
        ("session_name", "baram-not-the-run", "session_name"),
    ):
        broken = dict(valid)
        broken[key] = replacement
        runtime_path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_runner_runtime(runtime.request_path)
    broken = dict(valid)
    broken["unknown"] = True
    runtime_path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        load_runner_runtime(runtime.request_path)


def test_load_runner_runtime_rejects_symlink_component(tmp_path: Path) -> None:
    runtime = make_layout_runtime_fixture(tmp_path)
    real_code = runtime.run_dir / "real-code"
    runtime.run_code.rename(real_code)
    runtime.run_code.symlink_to(real_code, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|canonical"):
        load_runner_runtime(runtime.request_path)


def test_loaded_runtime_executes_only_the_validated_request_after_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_layout_runtime_fixture(tmp_path)
    original = request_payload()
    replacement = request_payload("c" * 12 + "-" + "d" * 12)
    replacement["argv"] = ["replacement-command", "--must-not-run"]
    temporary = runtime.request_path.with_name("replacement.json")
    temporary.write_text(json.dumps(replacement), encoding="utf-8")
    os.replace(temporary, runtime.request_path)
    captured: dict[str, object] = {}

    class FakePopen:
        pid = 3011
        returncode = None

        def __init__(self, argv, **_kwargs):
            captured["argv"] = argv

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    monkeypatch.setattr(remote_runner.subprocess, "Popen", FakePopen)

    assert run_request(runtime) == 0
    state = json.loads((runtime.run_dir / "state.json").read_text())
    assert captured["argv"] == original["argv"]
    assert state["source_id"] == original["source_id"]
    assert state["run_id"] == original["run_id"]
    assert state["session_name"] == f"baram-{original['run_id']}"


def test_runner_script_can_start_by_path_outside_repository(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, str(Path(remote_runner.__file__)), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--request" in completed.stdout


def test_missing_liveness_is_diagnosed_lost() -> None:
    diagnosis = diagnose_state(
        stored_state="RUNNING",
        pid_alive=False,
        tmux_alive=False,
        gpu_pid_alive=False,
        lock_owned=False,
        exit_code=None,
    )
    assert diagnosis.effective_state == "LOST"
    assert diagnosis.persisted_state == "RUNNING"
    assert diagnosis.reasons


def test_diagnosis_preserves_terminal_state_and_uses_exit_evidence() -> None:
    terminal = diagnose_state(
        stored_state="CANCELLED",
        pid_alive=False,
        tmux_alive=False,
        gpu_pid_alive=False,
        lock_owned=False,
        exit_code=-15,
    )
    completed = diagnose_state(
        stored_state="RUNNING",
        pid_alive=False,
        tmux_alive=False,
        gpu_pid_alive=False,
        lock_owned=False,
        exit_code=0,
    )
    assert terminal.effective_state == "CANCELLED"
    assert completed.effective_state == "SUCCEEDED"


def test_runner_uses_shell_false_and_lock_covers_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    events: list[str] = []

    @contextmanager
    def fake_lock(*_args, **_kwargs):
        events.append("acquired")
        try:
            yield None
        finally:
            events.append("released")

    class FakePopen:
        pid = 4242

        def __init__(self, argv, **kwargs):
            captured["argv"] = argv
            captured.update(kwargs)
            events.append("spawned")
            self.returncode = None

        def wait(self, timeout=None):
            assert "released" not in events
            events.append("waited")
            self.returncode = 0
            return 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", fake_lock)
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    monkeypatch.setattr(remote_runner.subprocess, "Popen", FakePopen)
    result = run_request(make_runtime_fixture(tmp_path, request_payload()))
    assert result == 0
    assert captured["shell"] is False
    assert captured["start_new_session"] is True
    assert captured["argv"] == ["python", "-c", "print('ok')"]
    assert events == ["acquired", "spawned", "waited", "released"]
    state = json.loads((tmp_path / "run/state.json").read_text())
    assert state["state"] == "SUCCEEDED"
    assert state["exit_code"] == 0
    assert state["child_pid"] == 4242
    assert set(state) == {
        "schema_version", "state", "run_id", "team_user", "gpu_id",
        "source_id", "session_name", "hostname", "runner_pid", "child_pid",
        "lock_backend", "started_at", "updated_at", "finished_at",
        "exit_code", "error", "artifact_error",
    }


def test_artifact_failure_preserves_child_terminal_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def fake_lock(*_args, **_kwargs):
        yield None

    class FakePopen:
        pid = 4243
        returncode = None

        def __init__(self, *_args, **_kwargs):
            pass

        def wait(self, timeout=None):
            self.returncode = 7
            return 7

        def poll(self):
            return self.returncode

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", fake_lock)
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    monkeypatch.setattr(remote_runner.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        remote_runner,
        "write_artifact_manifest",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("x" * 5000)),
    )
    result = run_request(make_runtime_fixture(tmp_path, request_payload()))
    state = json.loads((tmp_path / "run/state.json").read_text())
    assert result == 7
    assert state["state"] == "FAILED"
    assert state["exit_code"] == 7
    assert len(state["artifact_error"]) == 4096


def test_post_spawn_failure_terminates_child_before_releasing_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    @contextmanager
    def fake_lock(*_args, **_kwargs):
        events.append("acquired")
        try:
            yield None
        finally:
            events.append("released")

    class FakePopen:
        pid = 5252
        returncode = None

        def __init__(self, *_args, **_kwargs):
            events.append("spawned")

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            events.append("reaped")
            return self.returncode

    writes = 0
    real_atomic_write_json_at = remote_runner.atomic_write_json_at

    def fail_running_state(directory, name, payload):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("state write failed after spawn")
        real_atomic_write_json_at(directory, name, payload)

    def fake_group_signal(process, signum):
        events.append(f"signal-{signum.name}")
        process.returncode = -int(signum)

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", fake_lock)
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    monkeypatch.setattr(remote_runner.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(remote_runner, "atomic_write_json_at", fail_running_state)
    monkeypatch.setattr(remote_runner, "_signal_child_process_group", fake_group_signal)

    run_request(make_runtime_fixture(tmp_path, request_payload()))

    assert "signal-SIGTERM" in events
    assert "reaped" in events
    assert events.index("signal-SIGTERM") < events.index("released")
    assert events.index("reaped") < events.index("released")
    state = json.loads((tmp_path / "run/state.json").read_text())
    assert state["state"] == "FAILED"
    assert "state write failed after spawn" in state["error"]


def test_runner_rejects_symlinked_log_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime_fixture(tmp_path, request_payload())
    outside = tmp_path / "outside-logs"
    outside.mkdir()
    runtime.run_dir.joinpath("logs").rmdir()
    runtime.run_dir.joinpath("logs").symlink_to(
        outside, target_is_directory=True
    )
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    with pytest.raises(ValueError, match="logs|symlink"):
        run_request(runtime)
    assert not (outside / "train.log").exists()


def test_runner_rejects_symlinked_log_file_without_touching_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime_fixture(tmp_path, request_payload())
    outside = tmp_path / "outside.log"
    outside.write_text("keep\n", encoding="utf-8")
    (runtime.run_dir / "logs/train.log").symlink_to(outside)

    @contextmanager
    def fake_lock(*_args, **_kwargs):
        yield None

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", fake_lock)
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    result = run_request(runtime)
    assert result == 1
    assert outside.read_text(encoding="utf-8") == "keep\n"
    state = json.loads((runtime.run_dir / "state.json").read_text())
    assert state["state"] == "FAILED"
    assert "symlink" in state["error"]


def test_gpu_check_uses_static_argv_and_rejects_compute_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []
    responses = [
        subprocess.CompletedProcess([], 0, stdout="2\n", stderr=""),
        subprocess.CompletedProcess([], 0, stdout="", stderr=""),
    ]

    def fake_run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return responses.pop(0)

    monkeypatch.setattr(remote_runner.subprocess, "run", fake_run)
    remote_runner.verify_gpu_available(2)
    assert calls[0][0] == [
        "nvidia-smi", "--id=2", "--query-gpu=index",
        "--format=csv,noheader,nounits",
    ]
    assert calls[1][0] == [
        "nvidia-smi", "--id=2", "--query-compute-apps=pid",
        "--format=csv,noheader,nounits",
    ]
    assert all(kwargs["shell"] is False for _, kwargs in calls)

    responses.extend(
        [
            subprocess.CompletedProcess([], 0, stdout="2\n", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="9812\n", stderr=""),
        ]
    )
    with pytest.raises(RuntimeError, match="compute processes"):
        remote_runner.verify_gpu_available(2)


def test_run_environment_owns_reserved_values(tmp_path: Path, monkeypatch) -> None:
    runtime = make_runtime_fixture(tmp_path, request_payload())
    request = load_run_request(runtime.request_path)
    monkeypatch.setenv("LD_PRELOAD", "/tmp/untrusted.so")
    monkeypatch.setenv("PYTHONPATH", "/tmp/untrusted")
    environment = remote_runner.build_run_env(request, runtime)
    assert "LD_PRELOAD" not in environment
    assert environment["PYTHONPATH"] == str(runtime.run_code)
    assert environment["CUDA_VISIBLE_DEVICES"] == "0"
    assert environment["OUTPUT_DIR"] == str(runtime.run_dir / "outputs")


def test_flock_blocks_an_independent_process(tmp_path: Path) -> None:
    lock_path = tmp_path / "gpu0.lock"
    ready = tmp_path / "ready"
    holder_code = """
import sys, time
from pathlib import Path
from scripts.gpu.remote_state import FlockLock
with FlockLock(Path(sys.argv[1])):
    Path(sys.argv[2]).write_text("ready", encoding="utf-8")
    time.sleep(30)
"""
    contender_code = """
import sys
from pathlib import Path
from scripts.gpu.remote_state import FlockLock
try:
    with FlockLock(Path(sys.argv[1])):
        raise SystemExit(0)
except BlockingIOError:
    raise SystemExit(75)
"""
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_path), str(ready)]
    )
    try:
        for _ in range(100):
            if ready.exists():
                break
            time.sleep(0.02)
        assert ready.exists(), "holder did not acquire the lock"
        contender = subprocess.run(
            [sys.executable, "-c", contender_code, str(lock_path)],
            check=False,
        )
        assert contender.returncode == 75
    finally:
        holder.terminate()
        holder.wait(timeout=5)


def test_mkdir_lock_writes_exact_owner_and_never_removes_stale(
    tmp_path: Path,
) -> None:
    owner = LockOwner(
        run_id=RUN_ID,
        team_user="hajunseo",
        hostname=socket.gethostname(),
        pid=os.getpid(),
        started_at="2026-07-20T19:00:00Z",
        gpu_id=0,
    )
    lockdir = tmp_path / "gpu0.lockdir"
    with MkdirLock(lockdir, owner):
        metadata = json.loads((lockdir / "owner.json").read_text())
        assert metadata == {
            "run_id": RUN_ID,
            "team_user": "hajunseo",
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": "2026-07-20T19:00:00Z",
            "gpu_id": 0,
        }
        with pytest.raises(BlockingIOError):
            with MkdirLock(lockdir, owner):
                pass
    assert not lockdir.exists()

    lockdir.mkdir()
    (lockdir / "owner.json").write_text("{}", encoding="utf-8")
    with pytest.raises(BlockingIOError):
        with MkdirLock(lockdir, owner):
            pass
    assert lockdir.exists()


def test_flock_releases_if_owner_metadata_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = LockOwner(
        run_id=RUN_ID,
        team_user="hajunseo",
        hostname=socket.gethostname(),
        pid=os.getpid(),
        started_at="2026-07-20T19:00:00Z",
        gpu_id=0,
    )
    path = tmp_path / "gpu0.lock"
    monkeypatch.setattr(
        remote_state,
        "_json_bytes",
        lambda _payload: (_ for _ in ()).throw(RuntimeError("encode failed")),
    )
    failing_lock = FlockLock(path, owner)
    with pytest.raises(RuntimeError, match="encode failed"):
        with failing_lock:
            pass
    with FlockLock(path):
        pass


def test_flock_rejects_symlink_without_modifying_target(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_text("do not truncate", encoding="utf-8")
    lock_path = tmp_path / "gpu0.lock"
    lock_path.symlink_to(outside)
    with pytest.raises(OSError):
        with FlockLock(lock_path):
            pass
    assert outside.read_text(encoding="utf-8") == "do not truncate"


def test_mkdir_release_keeps_owner_metadata_if_directory_was_modified(
    tmp_path: Path,
) -> None:
    owner = LockOwner(
        run_id=RUN_ID,
        team_user="hajunseo",
        hostname=socket.gethostname(),
        pid=os.getpid(),
        started_at="2026-07-20T19:00:00Z",
        gpu_id=0,
    )
    lockdir = tmp_path / "gpu0.lockdir"
    lock = MkdirLock(lockdir, owner)
    lock.__enter__()
    (lockdir / "unexpected").write_text("do not delete", encoding="utf-8")
    with pytest.raises(RuntimeError, match="contents changed"):
        lock.__exit__(None, None, None)
    assert json.loads((lockdir / "owner.json").read_text()) == owner.to_dict()


def test_mkdir_release_keeps_canonical_name_occupied_during_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = LockOwner(
        RUN_ID,
        "hajunseo",
        socket.gethostname(),
        os.getpid(),
        "2026-07-20T19:00:00Z",
        0,
    )
    lockdir = tmp_path / "gpu0.lockdir"
    lock = MkdirLock(lockdir, owner)
    lock.__enter__()
    original_stat = os.stat
    contender_blocked: list[bool] = []

    def inspect_while_releasing(path, *args, **kwargs):
        if (
            isinstance(path, str)
            and path.startswith(".gpu0.lockdir.")
            and kwargs.get("dir_fd") is not None
        ):
            try:
                os.mkdir("gpu0.lockdir", dir_fd=kwargs["dir_fd"])
            except FileExistsError:
                contender_blocked.append(True)
            else:
                contender_blocked.append(False)
                os.rmdir("gpu0.lockdir", dir_fd=kwargs["dir_fd"])
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", inspect_while_releasing)
    lock.__exit__(None, None, None)
    assert contender_blocked == [True]
    assert not lockdir.exists()


def test_mkdir_failed_replacement_restore_leaves_canonical_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = LockOwner(
        RUN_ID,
        "hajunseo",
        socket.gethostname(),
        os.getpid(),
        "2026-07-20T19:00:00Z",
        0,
    )
    replacement_owner = LockOwner(
        "hajunseo_20260720_190001",
        "hajunseo",
        socket.gethostname(),
        os.getpid() + 1,
        "2026-07-20T19:00:01Z",
        0,
    )
    lockdir = tmp_path / "gpu0.lockdir"
    moved = tmp_path / "moved.lockdir"
    lock = MkdirLock(lockdir, owner)
    lock.__enter__()
    lockdir.rename(moved)
    lockdir.mkdir()
    (lockdir / "owner.json").write_text(
        json.dumps(replacement_owner.to_dict()), encoding="utf-8"
    )
    exchanges = 0

    def fail_second_exchange(directory_fd: int, source: str, destination: str):
        nonlocal exchanges
        exchanges += 1
        if exchanges == 2:
            raise OSError("restore exchange failed")
        library = remote_state.ctypes.CDLL(None, use_errno=True)
        result = library.renameat2(
            directory_fd,
            os.fsencode(source),
            directory_fd,
            os.fsencode(destination),
            2,
        )
        if result != 0:
            error_number = remote_state.ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number))

    monkeypatch.setattr(
        remote_state, "_rename_exchange_at", fail_second_exchange, raising=False
    )
    with pytest.raises(OSError, match="restore exchange failed"):
        lock.__exit__(None, None, None)
    assert exchanges == 2
    assert lockdir.is_dir(), "canonical lock name must remain fail-closed"
    with pytest.raises(BlockingIOError):
        with MkdirLock(lockdir, replacement_owner):
            pass


def test_mkdir_owner_failure_closes_descriptors_when_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = LockOwner(
        RUN_ID,
        "hajunseo",
        socket.gethostname(),
        os.getpid(),
        "2026-07-20T19:00:00Z",
        0,
    )
    lock = MkdirLock(tmp_path / "gpu0.lockdir", owner)
    opened_fds: list[int] = []

    def fail_owner_write(directory, _name: str, _payload) -> None:
        opened_fds.extend([directory.fd, lock._required_parent().fd])
        raise RuntimeError("primary owner write failure")

    def fail_cleanup(_self) -> None:
        raise OSError("secondary cleanup failure")

    monkeypatch.setattr(remote_state, "atomic_write_json_at", fail_owner_write)
    monkeypatch.setattr(
        MkdirLock, "_remove_created_lock_if_still_linked", fail_cleanup
    )
    with pytest.raises(RuntimeError, match="primary owner write failure") as raised:
        lock.__enter__()
    assert isinstance(raised.value.__cause__, OSError)
    assert "secondary cleanup failure" in str(raised.value.__cause__)
    assert lock._parent is None
    assert lock._lock_directory is None
    for fd in opened_fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_stale_unlock_requires_all_evidence() -> None:
    owner = LockOwner(
        run_id=RUN_ID,
        team_user="hajunseo",
        hostname="gpu-host",
        pid=123,
        started_at="2026-07-20T19:00:00Z",
        gpu_id=0,
    )
    assert can_unlock_stale(
        owner,
        current_hostname="gpu-host",
        pid_alive=False,
        tmux_alive=False,
        stored_state="FAILED",
    )
    assert not can_unlock_stale(
        owner,
        current_hostname="other-host",
        pid_alive=False,
        tmux_alive=False,
        stored_state="FAILED",
    )
    assert not can_unlock_stale(
        owner,
        current_hostname="gpu-host",
        pid_alive=False,
        tmux_alive=True,
        stored_state="FAILED",
    )
    assert not can_unlock_stale(
        owner,
        current_hostname="gpu-host",
        pid_alive=False,
        tmux_alive=False,
        stored_state="RUNNING",
    )


def test_acquire_gpu_lock_uses_shared_gpu_path(tmp_path: Path) -> None:
    request = RunRequest.from_dict(request_payload())
    config = LockConfig(tmp_path / ".gpu-locks", "mkdir", 0)
    with acquire_gpu_lock(config, request) as owner:
        assert owner.run_id == RUN_ID
        assert (config.lock_root / "gpu0.lockdir/owner.json").is_file()
    assert not (config.lock_root / "gpu0.lockdir").exists()


def test_runner_records_non_contention_lock_setup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def broken_lock(*_args, **_kwargs):
        raise RuntimeError("backend setup failed")
        yield

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", broken_lock)
    result = run_request(make_runtime_fixture(tmp_path, request_payload()))
    state = json.loads((tmp_path / "run/state.json").read_text())
    assert result == 1
    assert state["state"] == "FAILED"
    assert state["exit_code"] == 1
    assert "backend setup failed" in state["error"]


def test_probe_lock_backends_runs_real_contention_and_persists(
    tmp_path: Path,
) -> None:
    config = probe_lock_backends(tmp_path, gpu_id=3)
    assert config.lock_root == tmp_path / ".gpu-locks"
    assert config.backend in {"flock", "mkdir"}
    assert config.gpu_id == 3
    payload = json.loads((config.lock_root / "backend.json").read_text())
    assert payload == {
        "lock_root": str(config.lock_root),
        "backend": config.backend,
        "gpu_id": 3,
    }


def test_probe_falls_back_to_real_two_process_mkdir_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_probe = remote_state._probe_backend
    calls: list[str] = []

    def force_flock_failure(lock_root: Path, backend: str) -> bool:
        calls.append(backend)
        if backend == "flock":
            return False
        return original_probe(lock_root, backend)

    monkeypatch.setattr(remote_state, "_probe_backend", force_flock_failure)
    config = probe_lock_backends(tmp_path)
    assert config.backend == "mkdir"
    assert calls == ["flock", "mkdir"]


def test_probe_rejects_mkdir_when_safe_exchange_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[str] = []

    def only_mkdir_would_contend(_root: Path, backend: str) -> bool:
        probed.append(backend)
        return backend == "mkdir"

    monkeypatch.setattr(remote_state, "_probe_backend", only_mkdir_would_contend)
    monkeypatch.setattr(
        remote_state,
        "_supports_safe_mkdir_exchange",
        lambda _root: False,
        raising=False,
    )
    with pytest.raises(RuntimeError, match="verified|backend"):
        probe_lock_backends(tmp_path)
    assert probed == ["flock"]


def test_probe_cleans_first_contender_if_second_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FirstProcess:
        returncode = None

        def __init__(self) -> None:
            self.killed = False
            self.waited = False

        def poll(self):
            return self.returncode

        def kill(self):
            self.killed = True
            self.returncode = -9

        def wait(self, timeout=None):
            self.waited = True
            return self.returncode

    first = FirstProcess()
    calls = 0

    def fail_second(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return first
        raise OSError("cannot fork")

    monkeypatch.setattr(remote_state.subprocess, "Popen", fail_second)
    assert remote_state._probe_backend(tmp_path, "flock") is False
    assert first.killed
    assert first.waited


def test_artifact_manifest_is_explicit_bounded_and_canonical(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "outputs").mkdir()
    (run_dir / "state.json").write_text('{"state":"SUCCEEDED"}\n')
    (run_dir / "run_meta.json").write_text('{"python":"3"}\n')
    (run_dir / "logs/train.log").write_text("ok\n")
    (run_dir / "exit_code.txt").write_text("0\n")
    (run_dir / "outputs/metrics.json").write_text('{"score":1}\n')
    (run_dir / "outputs/model.bin").write_bytes(b"model")
    (run_dir / "outputs/artifacts.request.json").write_text(
        json.dumps(
            {
                "artifacts": [
                    {
                        "path": "outputs/model.bin",
                        "kind": "model",
                        "pull_default": False,
                    },
                    {
                        "path": "outputs/metrics.json",
                        "kind": "metrics",
                        "pull_default": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    request = RunRequest.from_dict(request_payload())

    manifest = write_artifact_manifest(run_dir, request)

    assert set(manifest) == {
        "schema_version", "run_id", "team_user", "source_id",
        "generated_at", "artifacts", "default_total_size_bytes",
    }
    paths = [entry["path"] for entry in manifest["artifacts"]]
    assert paths == sorted(paths, key=lambda path: path.encode("utf-8"))
    assert "artifact_manifest.json" not in paths
    assert "request.json" not in paths
    assert "outputs/artifacts.request.json" not in paths
    model = next(
        entry for entry in manifest["artifacts"]
        if entry["path"] == "outputs/model.bin"
    )
    assert model["pull_default"] is False
    assert len(model["sha256"]) == 64
    assert ArtifactEntry(**model).kind == "model"
    assert json.loads((run_dir / "artifact_manifest.json").read_text()) == manifest


@pytest.mark.parametrize(
    "artifact_request, message",
    [
        ({"artifacts": [], "unknown": True}, "keys"),
        (
            {
                "artifacts": [
                    {
                        "path": "../secret",
                        "kind": "other",
                        "pull_default": False,
                    }
                ]
            },
            "relative|outputs",
        ),
        (
            {
                "artifacts": [
                    {"path": "outputs/a", "kind": "other", "pull_default": False},
                    {"path": "outputs/a", "kind": "other", "pull_default": False},
                ]
            },
            "duplicate",
        ),
        (
            {
                "artifacts": [
                    {
                        "path": "outputs/a",
                        "kind": "model",
                        "pull_default": True,
                    }
                ]
            },
            "pull_default",
        ),
    ],
)
def test_artifact_request_rejects_unsafe_contracts(
    tmp_path: Path, artifact_request: dict[str, object], message: str
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "outputs").mkdir(parents=True)
    (run_dir / "outputs/a").write_text("a", encoding="utf-8")
    (run_dir / "outputs/artifacts.request.json").write_text(
        json.dumps(artifact_request), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=message):
        write_artifact_manifest(run_dir, RunRequest.from_dict(request_payload()))


def test_artifact_manifest_rejects_symlink_and_oversize(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "outputs").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.write_text("secret", encoding="utf-8")
    linked = run_dir / "outputs/linked"
    linked.symlink_to(outside)
    request_path = run_dir / "outputs/artifacts.request.json"
    request_path.write_text(
        json.dumps(
            {
                "artifacts": [
                    {
                        "path": "outputs/linked",
                        "kind": "other",
                        "pull_default": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink"):
        write_artifact_manifest(run_dir, RunRequest.from_dict(request_payload()))

    linked.unlink()
    linked.touch()
    with linked.open("r+b") as handle:
        handle.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="64 MiB"):
        write_artifact_manifest(run_dir, RunRequest.from_dict(request_payload()))


def test_artifact_growth_while_hashing_stays_within_individual_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "outputs").mkdir(parents=True)
    artifact = run_dir / "outputs/growing.bin"
    artifact.write_bytes(b"initial")
    request_file = run_dir / "outputs/artifacts.request.json"
    request_file.write_text(
        json.dumps(
            {
                "artifacts": [
                    {
                        "path": "outputs/growing.bin",
                        "kind": "other",
                        "pull_default": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    limit = artifact.stat().st_size + 16
    monkeypatch.setattr(remote_state, "MAX_ARTIFACT_BYTES", limit)
    original_fstat = os.fstat
    original_read = os.read
    armed = True
    consumed = 0

    def fd_targets_artifact(fd: int) -> bool:
        try:
            return Path(f"/proc/self/fd/{fd}").resolve() == artifact
        except OSError:
            return False

    def growing_fstat(fd: int):
        nonlocal armed
        metadata = original_fstat(fd)
        if armed and fd_targets_artifact(fd):
            armed = False
            with artifact.open("ab") as handle:
                handle.write(b"x" * (limit * 4))
        return metadata

    def tracking_read(fd: int, size: int):
        nonlocal consumed
        data = original_read(fd, size)
        if fd_targets_artifact(fd):
            consumed += len(data)
        return data

    monkeypatch.setattr(os, "fstat", growing_fstat)
    monkeypatch.setattr(os, "read", tracking_read)
    with pytest.raises(ValueError, match="64 MiB|changed"):
        write_artifact_manifest(
            run_dir, RunRequest.from_dict(request_payload())
        )
    assert consumed <= limit + 1


def test_sigterm_cancels_child_process_group_and_records_state(tmp_path: Path) -> None:
    runtime = make_runtime_fixture(tmp_path, request_payload())
    child_term = tmp_path / "child-term"
    grandchild_ready = tmp_path / "grandchild-ready"
    grandchild_term = tmp_path / "grandchild-term"
    grandchild_code = r"""
import signal, sys, time
from pathlib import Path
ready, terminated = map(Path, sys.argv[1:])
def stop(_signum, _frame):
    terminated.write_text("term", encoding="utf-8")
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
ready.write_text("ready", encoding="utf-8")
while True: time.sleep(0.1)
"""
    child_code = r"""
import signal, subprocess, sys, time
from pathlib import Path
child_term, grandchild_ready, grandchild_term, grandchild_code = sys.argv[1:]
def stop(_signum, _frame):
    Path(child_term).write_text("term", encoding="utf-8")
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
subprocess.Popen([
    sys.executable, "-c", grandchild_code,
    grandchild_ready, grandchild_term,
])
while not Path(grandchild_ready).exists(): time.sleep(0.02)
while True: time.sleep(0.1)
"""
    payload = request_payload()
    payload["argv"] = [
        sys.executable,
        "-c",
        child_code,
        str(child_term),
        str(grandchild_ready),
        str(grandchild_term),
        grandchild_code,
    ]
    runtime.request_path.write_text(json.dumps(payload), encoding="utf-8")
    runner_code = r"""
import sys
from pathlib import Path
from scripts.gpu import remote_runner
from scripts.gpu.remote_runner import RunnerRuntime, run_request
from scripts.gpu.remote_state import LockConfig, load_run_request
request, run_dir, lock_root = map(Path, sys.argv[1:])
remote_runner.verify_gpu_available = lambda _gpu_id: None
validated_request = load_run_request(request)
runtime = RunnerRuntime(
    request, run_dir, run_dir / "code",
    LockConfig(lock_root, "flock", 0),
    f"baram-{validated_request.run_id}", validated_request,
)
run_request(runtime)
"""
    runner = subprocess.Popen(
        [
            sys.executable,
            "-c",
            runner_code,
            str(runtime.request_path),
            str(runtime.run_dir),
            str(runtime.lock_config.lock_root),
        ]
    )
    try:
        for _ in range(250):
            if grandchild_ready.exists():
                break
            if runner.poll() is not None:
                break
            time.sleep(0.02)
        assert grandchild_ready.exists(), "nested child did not become ready"
        runner.send_signal(signal.SIGTERM)
        assert runner.wait(timeout=15) == 0
        for _ in range(100):
            if child_term.exists() and grandchild_term.exists():
                break
            time.sleep(0.02)
        state = json.loads((runtime.run_dir / "state.json").read_text())
        assert child_term.exists()
        assert grandchild_term.exists()
        assert state["state"] == "CANCELLED"
        assert state["exit_code"] is not None
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait(timeout=5)


def test_terminal_state_and_signal_forwarding_share_one_linearization_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def fake_lock(*_args, **_kwargs):
        yield None

    class FakePopen:
        pid = 6262
        returncode = None

        def __init__(self, *_args, **_kwargs):
            pass

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    forwarded: list[signal.Signals] = []
    writes = 0
    real_atomic_write_json_at = remote_runner.atomic_write_json_at

    def racing_terminal_write(directory, name, payload):
        nonlocal writes
        writes += 1
        if writes == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        real_atomic_write_json_at(directory, name, payload)

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", fake_lock)
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    monkeypatch.setattr(remote_runner.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        remote_runner, "atomic_write_json_at", racing_terminal_write
    )
    monkeypatch.setattr(
        remote_runner,
        "_signal_child_process_group",
        lambda _child, signum: forwarded.append(signum),
    )

    run_request(make_runtime_fixture(tmp_path, request_payload()))

    state = json.loads((tmp_path / "run/state.json").read_text())
    assert (signal.SIGTERM in forwarded) == (state["state"] == "CANCELLED")


def test_sigint_cancels_and_timeout_escalates_to_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def fake_lock(*_args, **_kwargs):
        yield None

    class FakePopen:
        pid = 6263
        returncode = None

        def __init__(self, *_args, **_kwargs):
            self.waits = 0

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                os.kill(os.getpid(), signal.SIGINT)
                raise subprocess.TimeoutExpired([], timeout)
            if self.returncode is None:
                raise subprocess.TimeoutExpired([], timeout)
            return self.returncode

    sent: list[signal.Signals] = []

    def fake_group_signal(process, signum):
        sent.append(signum)
        if signum == signal.SIGKILL:
            process.returncode = -int(signal.SIGKILL)

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", fake_lock)
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    monkeypatch.setattr(remote_runner.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(remote_runner, "_SIGNAL_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(remote_runner, "_signal_child_process_group", fake_group_signal)
    monkeypatch.setattr(
        remote_runner, "_finish_cancelled_process_group", lambda *_args: None
    )

    result = run_request(make_runtime_fixture(tmp_path, request_payload()))

    state = json.loads((tmp_path / "run/state.json").read_text())
    assert signal.SIGTERM in sent
    assert signal.SIGKILL in sent
    assert result == -int(signal.SIGKILL)
    assert state["state"] == "CANCELLED"


@pytest.mark.parametrize(
    "backend_payload",
    [
        None,
        {"lock_root": "WRONG", "backend": "flock", "gpu_id": 0},
        {"lock_root": "EXPECTED", "backend": "mkdir", "gpu_id": 0},
        {"lock_root": "EXPECTED", "backend": "flock", "gpu_id": 1},
        {"lock_root": "EXPECTED", "backend": "flock", "gpu_id": False},
        {
            "lock_root": "EXPECTED",
            "backend": "flock",
            "gpu_id": 0,
            "unknown": True,
        },
    ],
)
def test_runtime_requires_exact_verified_backend_identity(
    tmp_path: Path, backend_payload: dict[str, object] | None
) -> None:
    runtime = make_layout_runtime_fixture(tmp_path)
    backend_path = runtime.lock_config.lock_root / "backend.json"
    if backend_payload is None:
        backend_path.unlink()
    else:
        payload = dict(backend_payload)
        if payload.get("lock_root") == "EXPECTED":
            payload["lock_root"] = str(runtime.lock_config.lock_root)
        backend_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError), match="backend|verified|lock"):
        load_runner_runtime(runtime.request_path)


def test_normal_leader_exit_drains_lingering_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime_fixture(tmp_path, request_payload())
    ready = tmp_path / "lingering-ready"
    terminated = tmp_path / "lingering-terminated"
    pgid_path = tmp_path / "lingering-pgid"
    grandchild_code = r"""
import os, signal, sys, time
from pathlib import Path
ready, terminated, pgid_path = map(Path, sys.argv[1:])
def stop(_signum, _frame):
    terminated.write_text("term", encoding="utf-8")
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
pgid_path.write_text(str(os.getpgrp()), encoding="utf-8")
ready.write_text("ready", encoding="utf-8")
while True: time.sleep(0.05)
"""
    leader_code = r"""
import subprocess, sys, time
from pathlib import Path
ready, terminated, pgid_path, code = sys.argv[1:]
subprocess.Popen([sys.executable, "-c", code, ready, terminated, pgid_path])
while not Path(ready).exists(): time.sleep(0.01)
"""
    payload = request_payload()
    payload["argv"] = [
        sys.executable,
        "-c",
        leader_code,
        str(ready),
        str(terminated),
        str(pgid_path),
        grandchild_code,
    ]
    runtime.request_path.write_text(json.dumps(payload), encoding="utf-8")
    runtime = replace(runtime, request=RunRequest.from_dict(payload))
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    try:
        result = run_request(runtime)
        assert result == 0
        assert terminated.exists(), "runner released lock with a live descendant"
        state = json.loads((runtime.run_dir / "state.json").read_text())
        assert state["state"] == "SUCCEEDED"
    finally:
        if pgid_path.exists():
            try:
                os.killpg(int(pgid_path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_group_drain_waits_until_absent_after_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existence = iter([True, True, True, False])
    checks: list[bool] = []
    signals: list[signal.Signals] = []

    def group_exists(_pgid: int) -> bool:
        value = next(existence)
        checks.append(value)
        return value

    monkeypatch.setattr(remote_runner, "_process_group_exists", group_exists)
    monkeypatch.setattr(
        remote_runner,
        "_signal_process_group_id",
        lambda _pgid, signum: signals.append(signum),
    )
    monkeypatch.setattr(remote_runner.time, "sleep", lambda _seconds: None)
    remote_runner._drain_process_group(1234, grace_seconds=0)
    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert checks[-2:] == [True, False]


def test_mkdir_lock_replacement_identity_is_never_deleted(tmp_path: Path) -> None:
    owner = LockOwner(
        RUN_ID,
        "hajunseo",
        socket.gethostname(),
        os.getpid(),
        "2026-07-20T19:00:00Z",
        0,
    )
    lockdir = tmp_path / "gpu0.lockdir"
    moved = tmp_path / "moved.lockdir"
    lock = MkdirLock(lockdir, owner)
    lock.__enter__()
    lockdir.rename(moved)
    lockdir.mkdir()
    (lockdir / "owner.json").write_text(
        json.dumps(owner.to_dict()), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="identity|replaced|changed"):
        lock.__exit__(None, None, None)
    assert (lockdir / "owner.json").exists()
    assert (moved / "owner.json").exists()


def test_mkdir_owner_write_failure_does_not_delete_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = LockOwner(
        RUN_ID,
        "hajunseo",
        socket.gethostname(),
        os.getpid(),
        "2026-07-20T19:00:00Z",
        0,
    )
    lockdir = tmp_path / "gpu0.lockdir"
    moved = tmp_path / "moved.lockdir"

    def replace_then_fail(_directory, _name: str, _payload) -> None:
        lockdir.rename(moved)
        lockdir.mkdir()
        raise RuntimeError("owner write failed")

    monkeypatch.setattr(remote_state, "atomic_write_json_at", replace_then_fail)
    with pytest.raises(RuntimeError, match="owner write failed"):
        with MkdirLock(lockdir, owner):
            pass
    assert lockdir.is_dir(), "replacement lock was deleted"
    assert moved.is_dir(), "original pinned lock directory was deleted"


def test_artifact_request_same_size_mutation_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "outputs").mkdir(parents=True)
    (run_dir / "outputs/a.bin").write_bytes(b"a")
    (run_dir / "outputs/b.bin").write_bytes(b"b")
    request_path = run_dir / "outputs/artifacts.request.json"
    first = json.dumps(
        {
            "artifacts": [
                {"path": "outputs/a.bin", "kind": "other", "pull_default": False}
            ]
        }
    )
    second = first.replace("a.bin", "b.bin")
    assert len(first) == len(second)
    request_path.write_text(first, encoding="utf-8")
    original_times = request_path.stat()
    original_read = os.read
    mutated = False

    def racing_read(fd: int, size: int):
        nonlocal mutated
        data = original_read(fd, size)
        try:
            target = Path(f"/proc/self/fd/{fd}").resolve()
        except OSError:
            target = None
        if not mutated and target == request_path:
            mutated = True
            request_path.write_text(second, encoding="utf-8")
            os.utime(
                request_path,
                ns=(original_times.st_atime_ns, original_times.st_mtime_ns),
            )
        return data

    monkeypatch.setattr(os, "read", racing_read)
    with pytest.raises(ValueError, match="changed|mutation"):
        write_artifact_manifest(run_dir, RunRequest.from_dict(request_payload()))


def test_pinned_run_directory_prevents_ancestor_swap_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = make_runtime_fixture(tmp_path, request_payload())
    moved = tmp_path / "original-run"
    replacement = runtime.run_dir
    swapped = False

    def swap_after_lock(_gpu_id: int) -> None:
        nonlocal swapped
        runtime.run_dir.rename(moved)
        replacement.mkdir()
        (replacement / "code").mkdir()
        (replacement / "logs").mkdir()
        (replacement / "outputs").mkdir()
        swapped = True

    class FakePopen:
        pid = 7001
        returncode = None

        def __init__(self, *_args, **_kwargs):
            pass

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(remote_runner, "verify_gpu_available", swap_after_lock)
    monkeypatch.setattr(remote_runner.subprocess, "Popen", FakePopen)
    result = run_request(runtime)
    assert swapped and result == 0
    assert (moved / "state.json").is_file()
    assert (moved / "logs/train.log").is_file()
    assert not (replacement / "state.json").exists()
    assert not (replacement / "logs/train.log").exists()
    assert replacement.is_dir()


def test_pinned_lock_root_prevents_ancestor_swap_escape(tmp_path: Path) -> None:
    request = RunRequest.from_dict(request_payload())
    lock_root = tmp_path / ".gpu-locks"
    lock_root.mkdir()
    moved = tmp_path / "original-locks"
    pinned = remote_state.PinnedDirectory.open_absolute(lock_root)
    try:
        lock_root.rename(moved)
        lock_root.mkdir()
        config = LockConfig(lock_root=lock_root, backend="flock", gpu_id=0)
        with acquire_gpu_lock(config, request, lock_directory=pinned):
            assert (moved / "gpu0.lock").is_file()
            assert not (lock_root / "gpu0.lock").exists()
        assert lock_root.is_dir()
    finally:
        pinned.close()


@pytest.mark.parametrize("failure", [BlockingIOError("busy"), RuntimeError("setup")])
def test_signal_during_lock_acquisition_failure_records_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    @contextmanager
    def signalled_failure(*_args, **_kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        raise failure
        yield

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", signalled_failure)
    result = run_request(make_runtime_fixture(tmp_path, request_payload()))
    state = json.loads((tmp_path / "run/state.json").read_text())
    assert state["state"] == "CANCELLED"
    assert result == 128 + signal.SIGTERM
