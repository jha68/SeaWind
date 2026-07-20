"""Detached, lock-owning BARAM GPU training runner."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
import errno
import os
from pathlib import Path, PurePosixPath
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Literal, Sequence

if __package__ in {None, ""}:
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "scripts" / "gpu").is_dir():
        sys.path.insert(0, str(package_root))

from scripts.gpu.baram_contract import atomic_write_json
from scripts.gpu.remote_state import (
    LockConfig,
    MAX_ERROR_CHARS,
    RunRequest,
    RunState,
    _load_json_object as _load_state_json_object,
    acquire_gpu_lock,
    load_run_request,
    utc_now,
    write_artifact_manifest,
)


_RUNTIME_KEYS = frozenset(
    {
        "schema_version",
        "remote_base",
        "user_root",
        "run_dir",
        "run_code",
        "lock_root",
        "lock_backend",
        "session_name",
    }
)
_SIGNAL_TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class RunnerRuntime:
    request_path: Path
    run_dir: Path
    run_code: Path
    lock_config: LockConfig
    session_name: str


def load_runner_runtime(request_path: Path) -> RunnerRuntime:
    """Load and revalidate Task 4's exact detached-runner handoff file."""
    request_path = _canonical_input_path(request_path, "request_path")
    request = load_run_request(request_path)
    runtime_path = request_path.with_name("runner_runtime.json")
    payload = _load_state_json_object(runtime_path, "runner runtime")
    actual_keys = set(payload)
    if actual_keys != _RUNTIME_KEYS:
        raise ValueError(
            "runner runtime keys do not match exact schema "
            f"(missing={sorted(_RUNTIME_KEYS - actual_keys)}, "
            f"unknown={sorted(actual_keys - _RUNTIME_KEYS)})"
        )
    if payload["schema_version"] != 1 or isinstance(
        payload["schema_version"], bool
    ):
        raise ValueError("runner runtime schema_version must be 1")

    remote_base = _absolute_canonical_path(payload["remote_base"], "remote_base")
    user_root = _absolute_canonical_path(payload["user_root"], "user_root")
    run_dir = _absolute_canonical_path(payload["run_dir"], "run_dir")
    run_code = _absolute_canonical_path(payload["run_code"], "run_code")
    lock_root = _absolute_canonical_path(payload["lock_root"], "lock_root")
    backend = payload["lock_backend"]
    if backend not in {"flock", "mkdir"}:
        raise ValueError("lock_backend must be flock or mkdir")
    session_name = payload["session_name"]
    expected_session = f"baram-{request.run_id}"
    if not isinstance(session_name, str) or session_name != expected_session:
        raise ValueError("session_name must be derived as baram-<run_id>")

    expected_user_root = remote_base / "workspaces" / request.team_user
    expected_run_dir = expected_user_root / "runs" / request.run_id
    relationships = (
        (user_root, expected_user_root, "user_root"),
        (run_dir, expected_run_dir, "run_dir"),
        (run_code, run_dir / "code", "run_code"),
        (lock_root, remote_base / ".gpu-locks", "lock_root"),
        (request_path, run_dir / "request.json", "request_path"),
    )
    for actual, expected, label in relationships:
        if actual != expected:
            raise ValueError(f"{label} does not match the approved runtime layout")

    for path, label in (
        (remote_base, "remote_base"),
        (user_root, "user_root"),
        (run_dir, "run_dir"),
        (run_code, "run_code"),
        (lock_root, "lock_root"),
    ):
        try:
            metadata = path.lstat()
        except FileNotFoundError as exc:
            raise ValueError(f"{label} does not exist") from exc
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or path.resolve(strict=True) != path
        ):
            raise ValueError(f"{label} contains a symlink or is not canonical")

    return RunnerRuntime(
        request_path=request_path,
        run_dir=run_dir,
        run_code=run_code,
        lock_config=LockConfig(
            lock_root=lock_root,
            backend=backend,  # type: ignore[arg-type]
            gpu_id=request.gpu_id,
        ),
        session_name=session_name,
    )


def build_run_env(
    request: RunRequest, runtime: RunnerRuntime
) -> dict[str, str]:
    """Build the child environment with runner-owned values applied last."""
    environment = dict(os.environ)
    environment.pop("LD_PRELOAD", None)
    environment.update(request.env)
    environment["PYTHONPATH"] = str(runtime.run_code)
    environment["CUDA_VISIBLE_DEVICES"] = str(request.gpu_id)
    environment["OUTPUT_DIR"] = str(runtime.run_dir / "outputs")
    return environment


def verify_gpu_available(gpu_id: int) -> None:
    """Fail closed unless the selected GPU exists and has no compute PID."""
    gpu = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu_id}",
            "--query-gpu=index",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if gpu.returncode != 0 or str(gpu.stdout).strip() != str(gpu_id):
        raise RuntimeError(f"GPU {gpu_id} is unavailable")
    processes = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu_id}",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if processes.returncode != 0:
        raise RuntimeError(f"cannot inspect compute processes on GPU {gpu_id}")
    compute_pids = [
        line.strip()
        for line in str(processes.stdout).splitlines()
        if line.strip()
    ]
    if compute_pids:
        raise RuntimeError(f"GPU {gpu_id} already has compute processes")


def run_request(runtime: RunnerRuntime) -> int:
    """Own the selected GPU lock until the shell-free child has exited."""
    request = load_run_request(runtime.request_path)
    _validate_runtime_for_request(runtime, request)
    _ensure_run_subdirectory(runtime.run_dir, "logs")
    _ensure_run_subdirectory(runtime.run_dir, "outputs")
    state_path = runtime.run_dir / "state.json"
    exit_code_path = runtime.run_dir / "exit_code.txt"
    started_at = utc_now()
    child: subprocess.Popen[bytes] | None = None
    cancelled = False
    cancellation_started_at: float | None = None
    previous_handlers: dict[int, signal.Handlers] = {}

    def cancel_child(_signum: int, _frame: object) -> None:
        nonlocal cancelled, cancellation_started_at
        cancelled = True
        if cancellation_started_at is None:
            cancellation_started_at = time.monotonic()
        if child is not None:
            _signal_child_process_group(child, signal.SIGTERM)

    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, cancel_child)

    base_state = RunState(
        schema_version=1,
        state="RUNNING",
        run_id=request.run_id,
        team_user=request.team_user,
        gpu_id=request.gpu_id,
        source_id=request.source_id,
        session_name=runtime.session_name,
        hostname=socket.gethostname(),
        runner_pid=os.getpid(),
        child_pid=None,
        lock_backend=runtime.lock_config.backend,
        started_at=started_at,
        updated_at=started_at,
        finished_at=None,
        exit_code=None,
        error=None,
        artifact_error=None,
    )

    try:
        lock_stack = ExitStack()
        try:
            lock_stack.enter_context(
                acquire_gpu_lock(runtime.lock_config, request)
            )
        except BlockingIOError as exc:
            failed = _terminal_state(
                base_state,
                state="FAILED",
                exit_code=75,
                error=_capped_error(exc),
            )
            atomic_write_json(state_path, failed.to_dict())
            _atomic_write_text(exit_code_path, "75\n")
            return 75
        except Exception as exc:
            failed = _terminal_state(
                base_state,
                state="FAILED",
                exit_code=1,
                error=_capped_error(exc),
            )
            atomic_write_json(state_path, failed.to_dict())
            _atomic_write_text(exit_code_path, "1\n")
            return 1
        try:
            verify_gpu_available(request.gpu_id)
            if cancelled:
                terminal = _terminal_state(
                    base_state,
                    state="CANCELLED",
                    exit_code=128 + signal.SIGTERM,
                )
                atomic_write_json(state_path, terminal.to_dict())
                _atomic_write_text(exit_code_path, f"{terminal.exit_code}\n")
                return terminal.exit_code or 1
            atomic_write_json(state_path, base_state.to_dict())
            with _open_train_log(runtime.run_dir) as log:
                child = subprocess.Popen(
                    list(request.argv),
                    cwd=runtime.run_code,
                    env=build_run_env(request, runtime),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    shell=False,
                    start_new_session=True,
                )
                running = replace(
                    base_state,
                    child_pid=child.pid,
                    updated_at=utc_now(),
                )
                atomic_write_json(state_path, running.to_dict())
                if cancelled:
                    _signal_child_process_group(child, signal.SIGTERM)
                exit_code = _wait_for_child(
                    child,
                    cancellation_requested=lambda: cancelled,
                    cancellation_started=lambda: cancellation_started_at,
                )
                _disarm_cancellation_handlers(previous_handlers)
                run_was_cancelled = cancelled
                if run_was_cancelled:
                    _finish_cancelled_process_group(
                        child.pid, cancellation_started_at
                    )

            terminal_name: Literal["SUCCEEDED", "FAILED", "CANCELLED"]
            if run_was_cancelled:
                terminal_name = "CANCELLED"
            elif exit_code == 0:
                terminal_name = "SUCCEEDED"
            else:
                terminal_name = "FAILED"
            terminal = _terminal_state(
                running,
                state=terminal_name,
                exit_code=exit_code,
            )
            atomic_write_json(state_path, terminal.to_dict())
            _atomic_write_text(exit_code_path, f"{exit_code}\n")
            try:
                write_artifact_manifest(runtime.run_dir, request)
            except Exception as exc:
                terminal = replace(
                    terminal,
                    updated_at=utc_now(),
                    artifact_error=_capped_error(exc),
                )
                atomic_write_json(state_path, terminal.to_dict())
            return exit_code
        except Exception as exc:
            _disarm_cancellation_handlers(previous_handlers)
            run_was_cancelled = cancelled
            if child is not None:
                _terminate_child_after_failure(child)
            failed = _terminal_state(
                replace(
                    base_state,
                    child_pid=child.pid if child is not None else None,
                ),
                state="CANCELLED" if run_was_cancelled else "FAILED",
                exit_code=(
                    child.returncode
                    if child is not None and child.returncode is not None
                    else 1
                ),
                error=_capped_error(exc),
            )
            atomic_write_json(state_path, failed.to_dict())
            _atomic_write_text(exit_code_path, f"{failed.exit_code}\n")
            return failed.exit_code or 1
        finally:
            lock_stack.close()
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


def _signal_child_process_group(
    child: subprocess.Popen[bytes], signum: signal.Signals
) -> None:
    try:
        os.killpg(child.pid, signum)
    except ProcessLookupError:
        pass


def _disarm_cancellation_handlers(
    previous_handlers: dict[int, signal.Handlers]
) -> None:
    for signum in previous_handlers:
        signal.signal(signum, signal.SIG_IGN)


def _wait_for_child(
    child: subprocess.Popen[bytes],
    *,
    cancellation_requested,
    cancellation_started,
) -> int:
    killed = False
    while True:
        try:
            return child.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            started_at = cancellation_started()
            if (
                cancellation_requested()
                and started_at is not None
                and not killed
                and time.monotonic() - started_at >= _SIGNAL_TIMEOUT_SECONDS
            ):
                _signal_child_process_group(child, signal.SIGKILL)
                killed = True


def _finish_cancelled_process_group(
    process_group_id: int, cancellation_started_at: float | None
) -> None:
    started_at = cancellation_started_at or time.monotonic()
    deadline = started_at + _SIGNAL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(process_group_id, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _terminate_child_after_failure(child: subprocess.Popen[bytes]) -> None:
    started_at = time.monotonic()
    _signal_child_process_group(child, signal.SIGTERM)
    try:
        child.wait(timeout=_SIGNAL_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_child_process_group(child, signal.SIGKILL)
        child.wait()
    _finish_cancelled_process_group(child.pid, started_at)


def _terminal_state(
    base: RunState,
    *,
    state: Literal["SUCCEEDED", "FAILED", "CANCELLED"],
    exit_code: int,
    error: str | None = None,
) -> RunState:
    finished_at = utc_now()
    return replace(
        base,
        state=state,
        updated_at=finished_at,
        finished_at=finished_at,
        exit_code=exit_code,
        error=error,
    )


def _validate_runtime_for_request(
    runtime: RunnerRuntime, request: RunRequest
) -> None:
    if runtime.request_path != runtime.run_dir / "request.json":
        raise ValueError("request_path must equal run_dir/request.json")
    if runtime.run_code != runtime.run_dir / "code":
        raise ValueError("run_code must equal run_dir/code")
    if runtime.lock_config.gpu_id != request.gpu_id:
        raise ValueError("lock GPU_ID does not match request GPU_ID")
    for path, label in (
        (runtime.run_dir, "run_dir"),
        (runtime.run_code, "run_code"),
    ):
        try:
            metadata = path.lstat()
        except FileNotFoundError as exc:
            raise ValueError(f"{label} does not exist") from exc
        if not stat.S_ISDIR(metadata.st_mode):
            raise ValueError(f"{label} must be a non-symlink directory")
        if path.resolve(strict=True) != path:
            raise ValueError(f"{label} contains a symlink")


def _ensure_run_subdirectory(run_dir: Path, name: str) -> None:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory_flags = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | nofollow
    root_fd = os.open(run_dir, directory_flags)
    try:
        try:
            os.mkdir(name, mode=0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
        try:
            child_fd = os.open(name, directory_flags, dir_fd=root_fd)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise ValueError(
                    f"{name} must be a non-symlink directory"
                ) from exc
            raise
        try:
            if not stat.S_ISDIR(os.fstat(child_fd).st_mode):
                raise ValueError(f"{name} must be a directory")
        finally:
            os.close(child_fd)
    finally:
        os.close(root_fd)


def _open_train_log(run_dir: Path):
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    directory_flags = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | nofollow
    root_fd = os.open(run_dir, directory_flags)
    logs_fd: int | None = None
    log_fd: int | None = None
    try:
        logs_fd = os.open("logs", directory_flags, dir_fd=root_fd)
        try:
            log_fd = os.open(
                "train.log",
                os.O_WRONLY
                | os.O_APPEND
                | os.O_CREAT
                | os.O_CLOEXEC
                | nofollow,
                0o600,
                dir_fd=logs_fd,
            )
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise ValueError("logs/train.log must not be a symlink") from exc
            raise
        if not stat.S_ISREG(os.fstat(log_fd).st_mode):
            raise ValueError("logs/train.log must be a regular file")
        handle = os.fdopen(log_fd, "ab", buffering=0)
        log_fd = None
        return handle
    finally:
        if log_fd is not None:
            os.close(log_fd)
        if logs_fd is not None:
            os.close(logs_fd)
        os.close(root_fd)


def _capped_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text[:MAX_ERROR_CHARS]


def _atomic_write_text(path: Path, value: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _canonical_input_path(path: Path, label: str) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise ValueError(f"{label} must be an absolute Path")
    if path.resolve(strict=False) != path:
        raise ValueError(f"{label} contains a symlink or is not canonical")
    return path


def _absolute_canonical_path(value: object, label: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an absolute POSIX string")
    pure = PurePosixPath(value)
    parts = value.split("/")
    if (
        "\0" in value
        or not pure.is_absolute()
        or len(parts) < 2
        or any(part in {"", ".", ".."} for part in parts[1:])
    ):
        raise ValueError(f"{label} must be a canonical absolute POSIX path")
    return Path(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    runtime = load_runner_runtime(arguments.request)
    result = run_request(runtime)
    return result if result >= 0 else 128 + abs(result)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RunnerRuntime",
    "build_run_env",
    "load_runner_runtime",
    "main",
    "run_request",
    "verify_gpu_available",
]
