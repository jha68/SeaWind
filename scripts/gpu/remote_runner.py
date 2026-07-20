"""Detached, lock-owning BARAM GPU training runner."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass, replace
import errno
import os
from pathlib import Path, PurePosixPath
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from typing import Literal, Sequence

if __package__ in {None, ""}:
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "scripts" / "gpu").is_dir():
        sys.path.insert(0, str(package_root))

from scripts.gpu.remote_state import (
    LockConfig,
    MAX_ERROR_CHARS,
    PinnedDirectory,
    RunRequest,
    RunState,
    acquire_gpu_lock,
    atomic_write_json_at,
    atomic_write_text_at,
    read_bounded_json_at,
    utc_now,
    verify_lock_backend_identity,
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
    filesystem: "RunnerFilesystem | None" = None


@dataclass
class RunnerFilesystem:
    """All filesystem capabilities retained for one runner lifetime."""

    run_dir: PinnedDirectory
    run_code: PinnedDirectory
    lock_root: PinnedDirectory
    logs: PinnedDirectory | None = None
    outputs: PinnedDirectory | None = None

    def prepare_outputs(self) -> None:
        if self.logs is None:
            self.logs = self.run_dir.ensure_dir("logs")
        if self.outputs is None:
            self.outputs = self.run_dir.ensure_dir("outputs")

    def close(self) -> None:
        for name in ("outputs", "logs", "lock_root", "run_code", "run_dir"):
            directory = getattr(self, name)
            if directory is not None:
                directory.close()
                setattr(self, name, None)


def load_runner_runtime(request_path: Path) -> RunnerRuntime:
    """Load and revalidate Task 4's exact detached-runner handoff file."""
    request_path = _canonical_input_path(request_path, "request_path")
    request_parent = PinnedDirectory.open_absolute(request_path.parent)
    filesystem: RunnerFilesystem | None = None
    try:
        request = RunRequest.from_dict(
            read_bounded_json_at(
                request_parent, request_path.name, label="run request"
            )
        )
        payload = read_bounded_json_at(
            request_parent, "runner_runtime.json", label="runner runtime"
        )
        runtime = _runtime_from_payload(request_path, request, payload)

        remote_base = _absolute_canonical_path(
            payload["remote_base"], "remote_base"
        )
        remote_directory = PinnedDirectory.open_absolute(remote_base)
        user_directory: PinnedDirectory | None = None
        runs_directory: PinnedDirectory | None = None
        run_directory: PinnedDirectory | None = None
        run_code: PinnedDirectory | None = None
        lock_root: PinnedDirectory | None = None
        try:
            user_directory = remote_directory.open_dir(
                f"workspaces/{request.team_user}"
            )
            runs_directory = user_directory.open_dir("runs")
            run_directory = runs_directory.open_dir(request.run_id)
            run_code = run_directory.open_dir("code")
            lock_root = remote_directory.open_dir(".gpu-locks")
            filesystem = RunnerFilesystem(
                run_dir=run_directory,
                run_code=run_code,
                lock_root=lock_root,
            )
        finally:
            if filesystem is None:
                if lock_root is not None:
                    lock_root.close()
                if run_code is not None:
                    run_code.close()
                if run_directory is not None:
                    run_directory.close()
            if runs_directory is not None:
                runs_directory.close()
            if user_directory is not None:
                user_directory.close()
            remote_directory.close()

        if not filesystem.run_dir.same_identity(request_parent):
            raise ValueError("request run directory changed during validation")
        verify_lock_backend_identity(filesystem.lock_root, runtime.lock_config)
        return replace(runtime, filesystem=filesystem)
    except BaseException:
        if filesystem is not None:
            filesystem.close()
        raise
    finally:
        request_parent.close()


def _runtime_from_payload(
    request_path: Path,
    request: RunRequest,
    payload: dict[str, object],
) -> RunnerRuntime:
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
    if not isinstance(backend, str) or backend not in {"flock", "mkdir"}:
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
    request: RunRequest,
    runtime: RunnerRuntime,
    *,
    filesystem: RunnerFilesystem | None = None,
) -> dict[str, str]:
    """Build the child environment with runner-owned values applied last."""
    environment = dict(os.environ)
    environment.pop("LD_PRELOAD", None)
    environment.update(request.env)
    environment["PYTHONPATH"] = (
        "." if filesystem is not None else str(runtime.run_code)
    )
    environment["CUDA_VISIBLE_DEVICES"] = str(request.gpu_id)
    environment["OUTPUT_DIR"] = (
        filesystem.outputs.proc_path
        if filesystem is not None and filesystem.outputs is not None
        else str(runtime.run_dir / "outputs")
    )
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
    filesystem = _pin_runtime_filesystem(runtime)
    try:
        request = RunRequest.from_dict(
            read_bounded_json_at(
                filesystem.run_dir,
                runtime.request_path.name,
                label="run request",
            )
        )
        _validate_runtime_for_request(runtime, request)
        verify_lock_backend_identity(filesystem.lock_root, runtime.lock_config)
        filesystem.prepare_outputs()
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
                    acquire_gpu_lock(
                        runtime.lock_config,
                        request,
                        lock_directory=filesystem.lock_root,
                    )
                )
            except Exception as exc:
                _disarm_cancellation_handlers(previous_handlers)
                run_was_cancelled = cancelled
                terminal_code = (
                    128 + signal.SIGTERM
                    if run_was_cancelled
                    else 75 if isinstance(exc, BlockingIOError) else 1
                )
                failed = _terminal_state(
                    base_state,
                    state="CANCELLED" if run_was_cancelled else "FAILED",
                    exit_code=terminal_code,
                    error=None if run_was_cancelled else _capped_error(exc),
                )
                atomic_write_json_at(filesystem.run_dir, "state.json", failed.to_dict())
                atomic_write_text_at(
                    filesystem.run_dir, "exit_code.txt", f"{terminal_code}\n"
                )
                return terminal_code
            try:
                verify_gpu_available(request.gpu_id)
                if cancelled:
                    terminal = _terminal_state(
                        base_state,
                        state="CANCELLED",
                        exit_code=128 + signal.SIGTERM,
                    )
                    atomic_write_json_at(
                        filesystem.run_dir, "state.json", terminal.to_dict()
                    )
                    atomic_write_text_at(
                        filesystem.run_dir,
                        "exit_code.txt",
                        f"{terminal.exit_code}\n",
                    )
                    return terminal.exit_code or 1
                atomic_write_json_at(
                    filesystem.run_dir, "state.json", base_state.to_dict()
                )
                _enable_child_subreaper()
                with _open_train_log(filesystem.logs) as log:
                    inherited_fds = (
                        filesystem.run_code.fd,
                        filesystem.outputs.fd,
                    )
                    child = subprocess.Popen(
                        list(request.argv),
                        cwd=filesystem.run_code.proc_path,
                        env=build_run_env(
                            request, runtime, filesystem=filesystem
                        ),
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        shell=False,
                        start_new_session=True,
                        pass_fds=inherited_fds,
                    )
                    running = replace(
                        base_state,
                        child_pid=child.pid,
                        updated_at=utc_now(),
                    )
                    atomic_write_json_at(
                        filesystem.run_dir, "state.json", running.to_dict()
                    )
                    if cancelled:
                        _signal_child_process_group(child, signal.SIGTERM)
                    exit_code = _wait_for_child(
                        child,
                        cancellation_requested=lambda: cancelled,
                        cancellation_started=lambda: cancellation_started_at,
                    )
                    _disarm_cancellation_handlers(previous_handlers)
                    run_was_cancelled = cancelled
                    grace_seconds = _remaining_signal_grace(
                        cancellation_started_at if run_was_cancelled else None
                    )
                    _drain_process_group(
                        child.pid, grace_seconds=grace_seconds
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
                atomic_write_json_at(
                    filesystem.run_dir, "state.json", terminal.to_dict()
                )
                atomic_write_text_at(
                    filesystem.run_dir, "exit_code.txt", f"{exit_code}\n"
                )
                try:
                    write_artifact_manifest(
                        runtime.run_dir,
                        request,
                        run_directory=filesystem.run_dir,
                    )
                except Exception as exc:
                    terminal = replace(
                        terminal,
                        updated_at=utc_now(),
                        artifact_error=_capped_error(exc),
                    )
                    atomic_write_json_at(
                        filesystem.run_dir, "state.json", terminal.to_dict()
                    )
                return exit_code
            except Exception as exc:
                _disarm_cancellation_handlers(previous_handlers)
                run_was_cancelled = cancelled
                if child is not None:
                    _terminate_child_after_failure(child)
                failure_code = (
                    128 + signal.SIGTERM
                    if run_was_cancelled and child is None
                    else child.returncode
                    if child is not None and child.returncode is not None
                    else 1
                )
                failed = _terminal_state(
                    replace(
                        base_state,
                        child_pid=child.pid if child is not None else None,
                    ),
                    state="CANCELLED" if run_was_cancelled else "FAILED",
                    exit_code=failure_code,
                    error=_capped_error(exc),
                )
                atomic_write_json_at(
                    filesystem.run_dir, "state.json", failed.to_dict()
                )
                atomic_write_text_at(
                    filesystem.run_dir,
                    "exit_code.txt",
                    f"{failed.exit_code}\n",
                )
                return failed.exit_code or 1
            finally:
                lock_stack.close()
        finally:
            for signum, previous in previous_handlers.items():
                signal.signal(signum, previous)
    finally:
        filesystem.close()


def _signal_child_process_group(
    child: subprocess.Popen[bytes], signum: signal.Signals
) -> None:
    _signal_process_group_id(child.pid, signum)


def _signal_process_group_id(
    process_group_id: int, signum: signal.Signals
) -> None:
    try:
        os.killpg(process_group_id, signum)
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


def _process_group_exists(process_group_id: int) -> bool:
    while True:
        try:
            reaped, _status = os.waitpid(-process_group_id, os.WNOHANG)
        except (ChildProcessError, ProcessLookupError):
            break
        if reaped == 0:
            break
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    return True


def _drain_process_group(
    process_group_id: int, *, grace_seconds: float = _SIGNAL_TIMEOUT_SECONDS
) -> None:
    """Terminate and reap every process before the caller releases its lock."""
    if not _process_group_exists(process_group_id):
        return
    _signal_process_group_id(process_group_id, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline:
        if not _process_group_exists(process_group_id):
            return
        time.sleep(0.05)
    if not _process_group_exists(process_group_id):
        return
    _signal_process_group_id(process_group_id, signal.SIGKILL)
    while _process_group_exists(process_group_id):
        time.sleep(0.05)


def _finish_cancelled_process_group(
    process_group_id: int, cancellation_started_at: float | None
) -> None:
    """Compatibility wrapper for the process-group drain contract."""
    _drain_process_group(
        process_group_id,
        grace_seconds=_remaining_signal_grace(cancellation_started_at),
    )


def _terminate_child_after_failure(child: subprocess.Popen[bytes]) -> None:
    started_at = time.monotonic()
    _signal_child_process_group(child, signal.SIGTERM)
    try:
        child.wait(timeout=_SIGNAL_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_child_process_group(child, signal.SIGKILL)
        child.wait()
    _drain_process_group(
        child.pid, grace_seconds=_remaining_signal_grace(started_at)
    )


def _remaining_signal_grace(started_at: float | None) -> float:
    if started_at is None:
        return _SIGNAL_TIMEOUT_SECONDS
    return max(
        0.0,
        _SIGNAL_TIMEOUT_SECONDS - (time.monotonic() - started_at),
    )


def _enable_child_subreaper() -> None:
    """Ensure orphaned descendants remain reapable by this runner on Linux."""
    library = ctypes.CDLL(None, use_errno=True)
    result = library.prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, "cannot enable child subreaper")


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


def _pin_runtime_filesystem(runtime: RunnerRuntime) -> RunnerFilesystem:
    if runtime.filesystem is not None:
        return runtime.filesystem
    _canonical_input_path(runtime.run_dir, "run_dir")
    _canonical_input_path(runtime.run_code, "run_code")
    _canonical_input_path(runtime.lock_config.lock_root, "lock_root")
    if runtime.request_path != runtime.run_dir / "request.json":
        raise ValueError("request_path must equal run_dir/request.json")
    if runtime.run_code != runtime.run_dir / "code":
        raise ValueError("run_code must equal run_dir/code")
    run_directory = PinnedDirectory.open_absolute(runtime.run_dir)
    run_code: PinnedDirectory | None = None
    lock_root: PinnedDirectory | None = None
    try:
        run_code = run_directory.open_dir("code")
        lock_root = PinnedDirectory.open_absolute(runtime.lock_config.lock_root)
        return RunnerFilesystem(run_directory, run_code, lock_root)
    except BaseException:
        if lock_root is not None:
            lock_root.close()
        if run_code is not None:
            run_code.close()
        run_directory.close()
        raise


def _open_train_log(logs: PinnedDirectory | None):
    if logs is None:
        raise RuntimeError("logs directory was not prepared")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    log_fd: int | None = None
    try:
        try:
            log_fd = os.open(
                "train.log",
                os.O_WRONLY
                | os.O_APPEND
                | os.O_CREAT
                | os.O_CLOEXEC
                | nofollow,
                0o600,
                dir_fd=logs.fd,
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


def _capped_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text[:MAX_ERROR_CHARS]


def _canonical_input_path(path: Path, label: str) -> Path:
    if not isinstance(path, Path) or not path.is_absolute():
        raise ValueError(f"{label} must be an absolute Path")
    if any(part in {"", ".", ".."} for part in path.parts[1:]):
        raise ValueError(f"{label} is not lexically canonical")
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
    "RunnerFilesystem",
    "RunnerRuntime",
    "build_run_env",
    "load_runner_runtime",
    "main",
    "run_request",
    "verify_gpu_available",
]
