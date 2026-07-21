# BARAM 2026 GPU Remote Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Coolify code-server의 SeaWind worktree를 코드 기준으로 유지하면서 BARAM GPU 서버에 immutable source를 배포하고, 검증된 GPU lock 아래 JSON argv 학습을 실행·감시·회수하는 안전한 원격 runner를 구축한다.

**Architecture:** 로컬 Python CLI가 설정·source manifest·transport를 담당하고, 검증된 Python control/runner 모듈을 개인 원격 workspace에 설치한다. Source는 content-addressed immutable release로 게시하고 run은 고정 `SOURCE_ID`를 참조한다. 실제 학습 runner가 NAS에서 검증된 lock을 학습 종료까지 보유하며 모든 상태와 artifact metadata를 atomic JSON으로 기록한다.

**Tech Stack:** Python 3.10+ standard library, Bash, OpenSSH 9.6, rsync 또는 Python tarfile+SCP fallback, tmux/nohup, flock/atomic mkdir, pytest, LinuxServer code-server `4.129.0-ls352`.

## Global Constraints

- 기준 설계: `docs/superpowers/specs/2026-07-20-baram-gpu-remote-runner-design.md`.
- 작업 디렉터리: `/config/workspace/SeaWind/.worktrees/gbdt-v7-sdd`.
- 기존 사용자 변경과 untracked artifact는 건드리지 않는다.
- 개인키는 `/config/.ssh/id_container` mode `0600`으로만 유지하며 Git, 환경변수, 로그, 테스트 fixture에 넣지 않는다.
- `/config`는 이미 persistent volume이다. 같은 destination에 새 volume을 만들지 않는다.
- 로컬 팀 ID는 `hajunseo`, SSH alias는 `baram-gpu`, endpoint는 `work@proxy3.ainexus.ktcloud.com:10759`다.
- 최초 원격 path probe 전에는 원격 디렉터리를 생성하지 않는다.
- `StrictHostKeyChecking=no`, `UserKnownHostsFile=/dev/null`, arbitrary shell command, `eval`, 공용 루트 `--delete`를 사용하지 않는다.
- 학습 명령은 JSON string-array argv와 Python `shell=False`로만 실행한다.
- Source publish는 개인 `.staging-<UUID>`에서 검증 후 immutable `releases/<SOURCE_ID>`로 atomic rename한다.
- GPU lock은 detached runner가 획득하고 child 종료까지 보유한다. 실제 `REMOTE_BASE` filesystem의 contention test를 통과하지 않은 backend는 사용하지 않는다.
- 기본 결과는 `/config/gpu/results/<RUN_ID>`로만 pull하며 Git 저장소 안에 대형 결과를 만들지 않는다.
- 원격 Python/GPU 환경은 먼저 inventory하고 `torch`, `nvidia-*`, CUDA wheel을 자동 재설치하지 않는다.
- 로컬 테스트는 `.venv/bin/pytest`와 `bash -n`을 사용한다. ShellCheck는 custom image 재배포 후 실행한다.
- 각 task는 RED → minimal GREEN → focused regression → 해당 task 파일만 commit 순서로 끝낸다.

## File Map

**Create:**

- `scripts/gpu/__init__.py` — GPU package marker.
- `scripts/gpu/baram_contract.py` — config, identifier/path validation, canonical JSON, atomic writes.
- `scripts/gpu/baram_source.py` — ignore rules, safe symlink walk, source manifest and `SOURCE_ID`.
- `scripts/gpu/baram_remote.py` — SSH, rsync, SCP/tar fallback and remote control client.
- `scripts/gpu/remote_state.py` — run request/state/artifact contracts and lock backends.
- `scripts/gpu/remote_runner.py` — detached lock-owning `shell=False` training runner.
- `scripts/gpu/remote_bootstrap.py` — 설치 전 stdin으로 실행되는 최소 probe/init/tool-install bootstrap.
- `scripts/gpu/remote_control.py` — probe, init, publish, start, status, reconcile, list, unlock APIs.
- `scripts/gpu/baram_gpu.py` — local CLI command routing.
- `scripts/gpu/common.sh` and `scripts/gpu/gpu-{bootstrap,check,push,run,status,log,pull,list,reconcile,unlock}` — thin executable wrappers.
- `scripts/gpu/.gpuignore` — one canonical source exclusion list.
- `scripts/gpu/baram.env.example` — non-secret local configuration example.
- `scripts/gpu/Dockerfile.code-server` — pinned code-server image with rsync.
- `tests/test_baram_gpu_contract.py`
- `tests/test_baram_gpu_source.py`
- `tests/test_baram_gpu_remote_state.py`
- `tests/test_baram_gpu_remote_control.py`
- `tests/test_baram_gpu_cli.py`
- `tests/test_baram_gpu_packaging.py`
- `docs/baram_gpu_runner_usage.md`

**Modify:**

- `.gitignore` — ignore `gpu_results/`, GPU local env/results, keys and private env files defensively.
- `README.md` — link the runner usage guide.

**Runtime only, never commit:**

- `/config/.ssh/config`, `/config/.ssh/known_hosts`, `/config/gpu/baram.env`, `/config/gpu/results/`.
- Remote `workspaces/hajunseo/{tools,releases,runs,envs,locks,incoming}`.

---

### Task 1: Freeze local configuration and safety contracts

**Files:**

- Create: `scripts/gpu/__init__.py`
- Create: `scripts/gpu/baram_contract.py`
- Create: `scripts/gpu/baram.env.example`
- Create: `tests/test_baram_gpu_contract.py`
- Modify: `.gitignore`

**Interfaces:**

- Produces: `BaramConfig`, `load_baram_config(path, require_remote_base=True)`, `validate_team_user`, `validate_run_id`, `validate_source_id`, `validate_gpu_id`, `safe_relative_path`, `assert_remote_child`, `canonical_sha256`, `atomic_write_json`.
- Consumers: Tasks 2~5 local and remote modules.

- [ ] **Step 1: Write failing contract tests**

```python
from pathlib import Path
import json
import pytest

from scripts.gpu.baram_contract import (
    atomic_write_json,
    load_baram_config,
    safe_relative_path,
    validate_run_id,
)


def test_env_parser_does_not_execute_shell(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    env = tmp_path / "baram.env"
    env.write_text(
        "TEAM_USER=$(touch " + str(marker) + ")\n"
        "REMOTE_HOST=baram-gpu\nGPU_ID=0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="TEAM_USER"):
        load_baram_config(env, require_remote_base=False)
    assert not marker.exists()


@pytest.mark.parametrize("value", ["../run", "run/name", "a b", "x;id", ""])
def test_run_id_rejects_unsafe_values(value: str) -> None:
    with pytest.raises(ValueError):
        validate_run_id(value)


def test_safe_relative_path_rejects_escape() -> None:
    with pytest.raises(ValueError, match="relative"):
        safe_relative_path("outputs/../../secret")


def test_atomic_json_is_valid_and_replaces(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    atomic_write_json(path, {"state": "PENDING"})
    atomic_write_json(path, {"state": "RUNNING"})
    assert json.loads(path.read_text()) == {"state": "RUNNING"}
    assert not list(tmp_path.glob(".state.json.*"))
```

- [ ] **Step 2: Run focused tests and confirm RED**

Run:

```bash
.venv/bin/pytest tests/test_baram_gpu_contract.py -q
```

Expected: collection fails with `ModuleNotFoundError: scripts.gpu.baram_contract`.

- [ ] **Step 3: Implement immutable config and validation**

Implement these exact contracts in `baram_contract.py`:

```python
TEAM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
SOURCE_RE = re.compile(r"^[0-9a-f]{12}-[0-9a-f]{12}$")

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
```

Parse only blank/comment lines or literal `KEY=VALUE`; reject duplicate/unknown keys, quotes requiring shell evaluation, command substitution, newline and NUL. Resolve no paths during parsing. `safe_relative_path` must reject absolute paths, `.`/`..`, empty parts and NUL. `atomic_write_json` uses `tempfile.NamedTemporaryFile(dir=path.parent, delete=False)`, `flush`, `os.fsync`, `os.replace` and cleanup on error.

Use this non-secret example:

```dotenv
TEAM_USER=hajunseo
REMOTE_HOST=baram-gpu
REMOTE_BASE=
REMOTE_DATA=
GPU_ID=0
LOCAL_RESULTS=/config/gpu/results
```

Append these defensive ignores:

```gitignore
# BARAM GPU local state and secrets
gpu_results/
id_container
*.pem
*.key
.env
.env.*
!/scripts/gpu/baram.env.example
```

- [ ] **Step 4: Run focused tests and security scans**

```bash
.venv/bin/pytest tests/test_baram_gpu_contract.py -q
git check-ignore -v config/id_container 2>/dev/null || true
test ! -e config/id_container
test "$(stat -c %a /config/.ssh/id_container)" = 600
```

Expected: tests pass, repository key path is absent, persistent key is mode `600`.

- [ ] **Step 5: Commit Task 1**

```bash
git add .gitignore scripts/gpu/__init__.py scripts/gpu/baram_contract.py \
  scripts/gpu/baram.env.example tests/test_baram_gpu_contract.py
git commit -m "feat: freeze BARAM GPU safety contracts"
```

---

### Task 2: Build deterministic safe source manifests

**Files:**

- Create: `scripts/gpu/baram_source.py`
- Create: `scripts/gpu/.gpuignore`
- Create: `tests/test_baram_gpu_source.py`

**Interfaces:**

- Consumes: Task 1 `canonical_sha256` and path validators.
- Produces: `ManifestEntry`, `SourceIdentity`, `load_ignore_rules(path: Path) -> tuple[IgnoreRule, ...]`, `build_source_identity(root: Path, ignore_path: Path, commit_id: str | None = None) -> SourceIdentity`, `source_manifest_payload(identity: SourceIdentity) -> dict[str, object]`, `write_files_from(identity: SourceIdentity, path: Path) -> None`, `validate_release_manifest(root: Path, payload: Mapping[str, object]) -> SourceIdentity`.
- Consumers: Tasks 4~5 transports and publish flow.

- [ ] **Step 1: Write failing manifest tests**

```python
from pathlib import Path
import os
import pytest

from scripts.gpu.baram_source import build_source_identity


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
    assert [entry.path for entry in identity.entries] == [".gpuignore", "train.py"]


def test_external_symlink_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("secret")
    (tmp_path / "link").symlink_to(outside)
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("")
    with pytest.raises(ValueError, match="outside repository"):
        build_source_identity(tmp_path, ignore)


def test_same_content_has_same_source_id(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text("")
    first = build_source_identity(tmp_path, ignore, commit_id="a" * 40)
    os.utime(tmp_path / "a.py", None)
    second = build_source_identity(tmp_path, ignore, commit_id="a" * 40)
    assert first.source_id == second.source_id
```

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_baram_gpu_source.py -q
```

Expected: missing `baram_source` import.

- [ ] **Step 3: Implement canonical walk and identity**

Use `os.scandir` recursively without following symlinks. Support only non-negated `.gpuignore` patterns. Directory rules ending `/` match that root-relative prefix; `**/__pycache__/` matches any `__pycache__` path component; remaining rules use `PurePosixPath.match`. Reject special files, absolute symlinks and relative symlinks whose resolved target leaves `root`.

Define:

```python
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
```

`SOURCE_ID` is `commit_id[:12] + "-" + source_manifest_sha256[:12]`. Hash file bytes in chunks. Manifest ordering is lexical UTF-8 path order. The ignore file participates in the manifest when it is below `root`, so changing transfer policy changes `SOURCE_ID`. `write_files_from` writes NUL-delimited manifest paths for rsync `--from0 --files-from`.

Calculate Git evidence without invoking a shell:

```python
commit_id = run_git(["rev-parse", "HEAD"]).stdout.strip()
tracked_patch_records = []
for path in sorted(git_tracked_manifest_paths):
    patch = run_git(["diff", "--binary", "HEAD", "--", path]).stdout_bytes
    tracked_patch_records.append(
        path.encode() + b"\0" + len(patch).to_bytes(8, "big") + patch
    )
tracked_patch_sha256 = hashlib.sha256(
    b"".join(tracked_patch_records)
).hexdigest()
untracked_records = [
    entry.path.encode() + b"\0" + bytes.fromhex(entry.sha256) + b"\0"
    for entry in entries
    if entry.kind == "file" and entry.path in git_untracked_paths
]
untracked_sha256 = hashlib.sha256(b"".join(untracked_records)).hexdigest()
```

`run_git` is `subprocess.run(["git", "-C", str(root), *argv], shell=False, check=True, capture_output=True)`. Build `git_tracked_manifest_paths` by intersecting the NUL-parsed `git ls-files -z` result with manifest entries. Parse `git status --porcelain=v1 -z --untracked-files=all` without line splitting, retain only paths in the transfer manifest, and sort by UTF-8 relative path before hashing. `source_manifest_payload` includes schema version `1`, all four hashes, `source_id`, total bytes, entry count and the complete ordered entry list; `validate_release_manifest` recomputes every path/type/mode/size/hash and rejects extra or missing files except the release sentinel itself.

Create `.gpuignore` with exact rules:

```text
.git/
.venv/
venv/
.colab/
.worktrees/
.superpowers/
**/__pycache__/
*.pyc
.pytest_cache/
.mypy_cache/
.ruff_cache/
open/train/
open/test/
reports/artifacts/
gpu_results/
id_container
*.pem
*.key
.env
.env.*
```

- [ ] **Step 4: Run focused tests and real-tree size gate**

```bash
.venv/bin/pytest tests/test_baram_gpu_source.py -q
.venv/bin/python -m scripts.gpu.baram_source \
  --root . --ignore scripts/gpu/.gpuignore --summary
```

Expected: tests pass; summary contains no `.colab`, `reports/artifacts`, `open/train`, key or external symlink and reports a bounded transfer size before live push.

- [ ] **Step 5: Commit Task 2**

```bash
git add scripts/gpu/baram_source.py scripts/gpu/.gpuignore \
  tests/test_baram_gpu_source.py
git commit -m "feat: fingerprint safe GPU source releases"
```

---

### Task 3: Implement atomic state, artifact contracts, and lock-owning runner

**Files:**

- Create: `scripts/gpu/remote_state.py`
- Create: `scripts/gpu/remote_runner.py`
- Create: `tests/test_baram_gpu_remote_state.py`

**Interfaces:**

- Consumes: Task 1 validators and atomic JSON.
- Produces: `RunRequest`, `RunnerRuntime`, `LockOwner`, `LockConfig`, `RunState`, `StateDiagnosis`, `ArtifactEntry`, `load_run_request(path: Path) -> RunRequest`, `diagnose_state(...) -> StateDiagnosis`, `probe_lock_backends(base: Path) -> LockConfig`, `acquire_gpu_lock(config: LockConfig, request: RunRequest) -> ContextManager[LockOwner]`, `write_artifact_manifest(run_dir: Path, request: RunRequest) -> dict[str, object]`, `run_request(runtime: RunnerRuntime) -> int`.
- Consumers: Task 4 remote control and Task 5 local CLI.

- [ ] **Step 1: Write failing runner tests**

```python
from contextlib import contextmanager
from pathlib import Path
import json
import subprocess
import sys
import time
import pytest

from scripts.gpu import remote_runner
from scripts.gpu.remote_runner import RunnerRuntime, run_request
from scripts.gpu.remote_state import LockConfig, diagnose_state, load_run_request


def request_payload(source_id: str = "a" * 12 + "-" + "b" * 12) -> dict:
    return {
        "run_id": "hajunseo_20260720_190000",
        "team_user": "hajunseo",
        "gpu_id": 0,
        "source_id": source_id,
        "argv": ["python", "-c", "print('ok')"],
        "env": {"EXPERIMENT_NAME": "smoke"},
    }


def make_runtime_fixture(tmp_path: Path, payload: dict) -> RunnerRuntime:
    run_dir = tmp_path / "run"
    run_code = run_dir / "code"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "outputs").mkdir()
    run_code.mkdir()
    request_path = run_dir / "request.json"
    request_path.write_text(json.dumps(payload), encoding="utf-8")
    return RunnerRuntime(
        request_path=request_path,
        run_dir=run_dir,
        run_code=run_code,
        lock_config=LockConfig(
            lock_root=tmp_path / "locks", backend="flock", gpu_id=0
        ),
        session_name="baram-hajunseo-test",
    )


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


def test_runner_uses_shell_false_and_records_success(tmp_path: Path, monkeypatch) -> None:
    captured = {}

    @contextmanager
    def fake_lock(*_args, **_kwargs):
        yield None

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured.update(kwargs)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(remote_runner, "acquire_gpu_lock", fake_lock)
    monkeypatch.setattr(remote_runner, "verify_gpu_available", lambda _gpu_id: None)
    monkeypatch.setattr(remote_runner.subprocess, "run", fake_run)
    result = run_request(make_runtime_fixture(tmp_path, request_payload()))
    assert result == 0
    assert captured["shell"] is False
    assert captured["argv"] == ["python", "-c", "print('ok')"]
    state = json.loads((tmp_path / "run/state.json").read_text())
    assert state["state"] == "SUCCEEDED"
    assert state["exit_code"] == 0


def test_missing_liveness_is_diagnosed_lost() -> None:
    diagnosis = diagnose_state(
        stored_state="RUNNING", pid_alive=False, tmux_alive=False,
        gpu_pid_alive=False, lock_owned=False, exit_code=None,
    )
    assert diagnosis.effective_state == "LOST"
    assert diagnosis.persisted_state == "RUNNING"
```

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_baram_gpu_remote_state.py -q
```

Expected: missing remote modules.

- [ ] **Step 3: Implement state and request contracts**

Freeze states and reserved environment:

```python
RUN_STATES = frozenset({
    "PENDING", "STARTING", "RUNNING", "SUCCEEDED", "FAILED",
    "CANCELLED", "LOST",
})
TERMINAL_STATES = frozenset({"SUCCEEDED", "FAILED", "CANCELLED", "LOST"})
RESERVED_ENV = frozenset({
    "PATH", "PYTHONPATH", "LD_PRELOAD", "CUDA_VISIBLE_DEVICES", "OUTPUT_DIR",
})

@dataclass(frozen=True)
class LockConfig:
    lock_root: Path
    backend: Literal["flock", "mkdir"]
    gpu_id: int

@dataclass(frozen=True)
class RunnerRuntime:
    request_path: Path
    run_dir: Path
    run_code: Path
    lock_config: LockConfig
    session_name: str
```

`RunRequest.from_dict` requires exact keys, string-list argv, bounded string env, matching team/run/source IDs and integer GPU ID. `diagnose_state` never writes. Active stored state with no PID, tmux, GPU, lock or exit evidence returns effective `LOST`.

- [ ] **Step 4: Implement and test lock backends**

Implement `FlockLock` and `MkdirLock` context managers. The runner owns the context while calling the child. `probe_lock_backends(base)` spawns two independent Python processes against a lock on `base`; exactly one must return acquisition success. Probe flock first and mkdir second, persist the chosen backend in `locks/backend.json`, otherwise raise `RuntimeError("no verified GPU lock backend")`.

For mkdir metadata write exact keys `run_id`, `team_user`, `hostname`, `pid`, `started_at`, `gpu_id`. Never auto-remove stale locks. `can_unlock_stale` requires matching hostname, dead PID, absent tmux and terminal state.

Add this real contention test; it uses two independent interpreters and therefore does not accidentally validate only in-process locking:

```python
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
```

- [ ] **Step 5: Implement runner execution and artifacts**

`run_request` performs:

```python
with acquire_gpu_lock(runtime.lock_config, request):
    verify_gpu_available(request.gpu_id)
    atomic_write_json(state_path, running_state)
    with log_path.open("ab", buffering=0) as log:
        completed = subprocess.run(
            request.argv,
            cwd=runtime.run_code,
            env=build_run_env(request, runtime),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            shell=False,
            check=False,
        )
    write_terminal_state(completed.returncode)
    write_artifact_manifest(runtime.run_dir, request)
```

Use signal handlers for SIGTERM/SIGINT to terminate the child and record `CANCELLED`. SIGKILL cannot be trapped and is handled by status/reconcile. Artifact entries use relative normalized non-symlink files, size and SHA-256. Runner-owned state/meta/logs are default; experiment artifacts require an explicit `outputs/artifacts.request.json` with this exact schema:

```json
{
  "artifacts": [
    {
      "path": "outputs/metrics.json",
      "kind": "metrics",
      "pull_default": true
    }
  ]
}
```

Reject unknown keys, absolute/escaping paths, symlinks and duplicate paths. Enforce individual 64 MiB and default total 128 MiB bounds.

- [ ] **Step 6: Run focused tests and commit**

```bash
.venv/bin/pytest tests/test_baram_gpu_remote_state.py -q
git add scripts/gpu/remote_state.py scripts/gpu/remote_runner.py \
  tests/test_baram_gpu_remote_state.py
git commit -m "feat: add lock-owning BARAM remote runner"
```

---

### Task 4: Implement remote control and immutable release publication

**Files:**

- Create: `scripts/gpu/remote_bootstrap.py`
- Create: `scripts/gpu/remote_control.py`
- Create: `tests/test_baram_gpu_remote_control.py`

**Interfaces:**

- Consumes: Tasks 1~3 contracts, source manifests and runner.
- Produces: standalone `remote_bootstrap.py` actions `probe`/`init`/`install-tools`; `RemoteLayout.from_user_root(user_root: Path) -> RemoteLayout`, `ControlContext`, `dispatch(payload: Mapping[str, object], context: ControlContext) -> dict[str, object]`, and installed stdin JSON actions `probe`, `init`, `publish`, `start`, `status`, `log`, `reconcile`, `list`, `unlock`, `pull-manifest`.
- Consumers: Task 5 `RemoteClient`.

- [ ] **Step 1: Write failing control tests**

```python
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import pytest

from scripts.gpu import remote_control
from scripts.gpu.baram_contract import atomic_write_json
from scripts.gpu.remote_control import ControlContext, RemoteLayout, dispatch

SOURCE_ID = "a" * 12 + "-" + "b" * 12
SECOND_SOURCE_ID = "a" * 12 + "-" + "c" * 12
RUN_ID = "hajunseo_20260720_190000"


def make_context(tmp_path: Path) -> ControlContext:
    base = tmp_path / "baram2026"
    user_root = base / "workspaces" / "hajunseo"
    layout = RemoteLayout.from_user_root(user_root)
    for path in (
        layout.tools, layout.releases, layout.runs, layout.locks,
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
            "argv": ["python", "train.py"],
            "env": {},
        },
        context=context,
    )
    assert result["state"] == "RUNNING"
    assert captured["request"]["source_id"] == SOURCE_ID
    assert (captured["run_code"] / "marker").read_text() == "old"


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
```

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_baram_gpu_remote_control.py -q
```

Expected: missing control module.

- [ ] **Step 3: Implement fail-closed action dispatcher**

`main()` reads exactly one JSON object from stdin and writes exactly one JSON object to stdout. Diagnostics go to stderr. Resolve every path beneath the configured user root with `Path.resolve(strict=False)` plus `relative_to`. Reject unknown action/keys.

`remote_bootstrap.py` must be self-contained (standard library only and no imports from `scripts.gpu`). It reads one base64url-encoded JSON argument from `sys.argv[2]`, accepts only `probe`, `init`, or `install-tools` in `sys.argv[1]`, validates `team_user`, absolute candidate paths and exact keys, and prints one JSON response. `probe` performs no writes. `init` accepts only the exact `remote_base_realpath` returned by a prior local read-only probe, verifies it again, then creates `workspaces/hajunseo/{tools,releases,runs,envs,locks,incoming}` and a personal root sentinel. `install-tools` requires that sentinel, validates a tools staging directory and manifest under the personal root, then atomically renames it to `tools/<TOOLS_ID>` and switches `tools/current`. Add tests invoking it through `subprocess.run([sys.executable, script, "probe", encoded_payload], shell=False)` and asserting probe leaves the tree unchanged, init never creates a path outside the approved base, and install-tools rejects a hash mismatch.

Use these exact context contracts:

```python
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
```

`probe` is read-only and reports candidate realpaths, filesystem type, writability, hostname, Python, rsync/tar/tmux/flock and `nvidia-smi` without mkdir. `init` creates only approved personal directories and sentinel. Staging metadata names are frozen as `.baram-release.json` and `.baram-release-complete`; the latter contains exactly `<SOURCE_ID>\n`. `publish` requires a separate personal deployment lock implemented by atomic `mkdir(layout.locks / "deployment.lock")`, exact staging sentinel/manifest/hash/file set, absent or identical target release, atomic `os.replace(staging, release)` and temporary-symlink `os.replace` for `current`. Release validation excludes only those two generated metadata files from the source file-set comparison. The deployment lock is held only for publish and is never reused as the public GPU execution lock.

- [ ] **Step 4: Implement detached start and state actions**

`start` copies from exact immutable `SOURCE_ID` into a new run snapshot, writes request/meta and `STARTING`, then starts one of:

```python
["tmux", "new-session", "-d", "-s", session_name,
 sys.executable, str(remote_runner), "--request", str(request_path)]
```

or verified nohup-style `subprocess.Popen` with `start_new_session=True`; both use `shell=False`. Bounded-poll state until `RUNNING` or terminal and fail if timeout. `status` combines stored state and liveness without writing. `log` accepts validated `run_id`, non-negative byte `cursor`, and `max_bytes <= 262144`, then returns UTF-8 replacement-decoded text, next cursor, terminal flag and effective state without invoking `tail`. `reconcile` writes LOST only if diagnosis is LOST. `unlock` requires `--stale` evidence. `pull-manifest` returns only verified default entries and total sizes.

- [ ] **Step 5: Run focused tests and commit**

```bash
.venv/bin/pytest tests/test_baram_gpu_remote_control.py \
  tests/test_baram_gpu_remote_state.py -q
git add scripts/gpu/remote_bootstrap.py scripts/gpu/remote_control.py \
  tests/test_baram_gpu_remote_control.py
git commit -m "feat: control immutable BARAM GPU runs"
```

---

### Task 5: Implement transports, local CLI, and command wrappers

**Files:**

- Create: `scripts/gpu/baram_remote.py`
- Create: `scripts/gpu/baram_gpu.py`
- Create: `scripts/gpu/common.sh`
- Create: `scripts/gpu/gpu-bootstrap`
- Create: `scripts/gpu/gpu-check`
- Create: `scripts/gpu/gpu-push`
- Create: `scripts/gpu/gpu-run`
- Create: `scripts/gpu/gpu-status`
- Create: `scripts/gpu/gpu-log`
- Create: `scripts/gpu/gpu-pull`
- Create: `scripts/gpu/gpu-list`
- Create: `scripts/gpu/gpu-reconcile`
- Create: `scripts/gpu/gpu-unlock`
- Create: `tests/test_baram_gpu_cli.py`

**Interfaces:**

- Consumes: Tasks 1~4.
- Produces: `RemoteClient(config: BaramConfig, run: CommandRunner = subprocess.run)`, `RsyncTransport(config: BaramConfig, run: CommandRunner = subprocess.run)`, `TarScpTransport(config: BaramConfig, run: CommandRunner = subprocess.run)`, `build_tar_archive(identity: SourceIdentity, local_root: Path, archive_path: Path) -> Path`, `main(argv: Sequence[str] | None = None, *, config: BaramConfig | None = None, client: RemoteClient | None = None, local_root: Path | None = None) -> int`, and CLI commands matching wrapper names.

- [ ] **Step 1: Write failing transport and CLI tests**

```python
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from scripts.gpu.baram_contract import BaramConfig
from scripts.gpu.baram_gpu import main
from scripts.gpu.baram_remote import RsyncTransport, build_tar_archive
from scripts.gpu.baram_source import build_source_identity

SOURCE_ID = "a" * 12 + "-" + "b" * 12


class FakeProcess:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def make_config(tmp_path: Path) -> BaramConfig:
    return BaramConfig(
        team_user="hajunseo",
        remote_host="baram-gpu",
        remote_base=PurePosixPath("/home/work/baram2026"),
        remote_data=PurePosixPath("/home/work/baram2026/data"),
        gpu_id=0,
        local_results=tmp_path / "results",
    )


def make_identity(tmp_path: Path):
    (tmp_path / "train.py").write_text("print('ok')\n", encoding="utf-8")
    ignore = tmp_path / ".gpuignore"
    ignore.write_text(".git/\n", encoding="utf-8")
    return build_source_identity(tmp_path, ignore, commit_id="a" * 40), ignore


def test_rsync_uses_manifest_and_exclude_file(tmp_path: Path) -> None:
    process = FakeProcess()
    identity, ignore = make_identity(tmp_path)
    transport = RsyncTransport(config=make_config(tmp_path), run=process)
    transport.push(
        identity=identity,
        local_root=tmp_path,
        remote_staging=PurePosixPath(
            "/home/work/baram2026/workspaces/hajunseo/releases/.staging-test"
        ),
        ignore_path=ignore,
    )
    argv = process.calls[0][0]
    assert "--from0" in argv
    assert any(arg.startswith("--files-from=") for arg in argv)
    assert any(arg.startswith("--exclude-from=") for arg in argv)
    assert "--copy-links" not in argv


def test_tar_fallback_archives_only_manifest_entries(tmp_path: Path) -> None:
    identity, _ignore = make_identity(tmp_path)
    archive = build_tar_archive(identity, tmp_path, tmp_path / "release.tar")
    with tarfile.open(archive) as handle:
        assert handle.getnames() == [".gpuignore", "train.py"]


class FakeRemoteClient:
    def __init__(self) -> None:
        self.start_payload = None

    def current_source_id(self) -> str:
        return SOURCE_ID

    def start(self, payload):
        self.start_payload = payload
        return {"state": "RUNNING", "run_id": payload["run_id"]}


def test_run_cli_writes_json_argv_not_shell(tmp_path: Path) -> None:
    client = FakeRemoteClient()
    exit_code = main(
        ["run", "--run-id", "hajunseo_test", "--",
         "python", "train.py", "--name", "a b"],
        config=make_config(tmp_path),
        client=client,
        local_root=tmp_path,
    )
    assert exit_code == 0
    assert client.start_payload["argv"] == ["python", "train.py", "--name", "a b"]
```

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_baram_gpu_cli.py -q
```

Expected: missing CLI/remote modules.

- [ ] **Step 3: Implement static SSH control transport**

`RemoteClient.control(payload)` runs a static command only:

```python
subprocess.run(
    ["ssh", "-o", "BatchMode=yes", config.remote_host,
     "python3", remote_control_path],
    input=json.dumps(payload), text=True, capture_output=True,
    shell=False, check=False,
)
```

No dynamic path or training command appears in the SSH command string. Parse exactly one JSON response and surface stderr on failure.

Before `remote_control.py` is installed, `RemoteClient.bootstrap(action, payload)` base64url-encodes canonical JSON and runs:

```python
subprocess.run(
    ["ssh", "-o", "BatchMode=yes", config.remote_host,
     "python3", "-", action, encoded_payload],
    input=bootstrap_script.read_text(encoding="utf-8"),
    text=True,
    capture_output=True,
    shell=False,
    check=False,
)
```

`action` is locally restricted to `probe`, `init`, or `install-tools`; `encoded_payload` matches `^[A-Za-z0-9_-]+$`, so OpenSSH's remote command reconstruction receives no shell metacharacters. After successful init, upload the exact versioned control package to `tools/.staging-<UUID>`, validate its file hashes through `install-tools`, atomically rename it to `tools/<TOOLS_ID>`, and switch `tools/current`. All later calls use the installed static `remote_control.py` path.

`RsyncTransport` uses canonical NUL file list, `--from0`, `--files-from`, `--relative`, `--links`, `--safe-links`, `--exclude-from`, `--partial`, `--info=progress2`. `TarScpTransport` builds a Python `tarfile` archive from manifest entries only, SCPs it to validated `incoming/<UUID>.tar`, and asks remote control to extract into a new staging path with member/path/symlink validation. Delete the incoming archive after success or failure.

- [ ] **Step 4: Implement CLI semantics**

Freeze commands:

```text
bootstrap [--inventory-only|--init]
check [--json]
push [--dry-run]
run [--run-id ID] [--env KEY=VALUE ...] -- argv...
status RUN_ID [--json] [--wait] [--timeout SECONDS]
log RUN_ID [--follow] [--lines N]
pull RUN_ID [--full] [--confirm]
list [--json]
reconcile RUN_ID
unlock --stale RUN_ID
```

`push` always prints source ID, count and bytes before transfer. `--dry-run` performs no remote write. `run` requires an existing published source ID and writes JSON argv. `status --wait` polls the read-only status action at two-second intervals until a terminal state or the bounded timeout. `log --follow` repeatedly calls the bounded cursor-based `log` action and never embeds a path or shell fragment in SSH argv. `pull` asks control for verified manifest, enforces 64/128 MiB defaults locally again, then transfers only exact files to `/config/gpu/results/<RUN_ID>` and rechecks hashes.

- [ ] **Step 5: Add thin wrappers and syntax tests**

Every wrapper has this complete form, with only the command name changed:

```bash
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${SCRIPT_DIR}/baram_gpu.py" check "$@"
```

`common.sh` only resolves `SCRIPT_DIR` and default `BARAM_GPU_ENV`; it never sources the env file. Make wrappers executable. Run:

```bash
for script in scripts/gpu/common.sh scripts/gpu/gpu-*; do bash -n "$script"; done
```

- [ ] **Step 6: Run focused and combined tests, then commit**

```bash
.venv/bin/pytest tests/test_baram_gpu_contract.py tests/test_baram_gpu_source.py \
  tests/test_baram_gpu_remote_state.py tests/test_baram_gpu_remote_control.py \
  tests/test_baram_gpu_cli.py -q
git add scripts/gpu tests/test_baram_gpu_cli.py
git commit -m "feat: add BARAM GPU control CLI"
```

---

### Task 6: Package code-server dependencies and document operations

**Files:**

- Create: `scripts/gpu/Dockerfile.code-server`
- Create: `tests/test_baram_gpu_packaging.py`
- Create: `docs/baram_gpu_runner_usage.md`
- Modify: `README.md`

**Interfaces:**

- Consumes: Task 5 CLI.
- Produces: pinned Coolify image recipe and exact user handoff.

- [ ] **Step 1: Write failing packaging tests**

```python
def test_code_server_image_is_pinned_and_installs_rsync() -> None:
    text = (ROOT / "scripts/gpu/Dockerfile.code-server").read_text()
    assert "FROM lscr.io/linuxserver/code-server:4.129.0-ls352" in text
    assert "rsync" in text
    assert ":latest" not in text


def test_all_wrappers_are_executable_and_syntax_valid() -> None:
    for path in sorted((ROOT / "scripts/gpu").glob("gpu-*")):
        assert path.stat().st_mode & 0o111
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_docs_never_disable_host_key_checking() -> None:
    text = (ROOT / "docs/baram_gpu_runner_usage.md").read_text()
    assert "StrictHostKeyChecking no" not in text
    assert "UserKnownHostsFile /dev/null" not in text
```

- [ ] **Step 2: Run focused tests and confirm RED**

```bash
.venv/bin/pytest tests/test_baram_gpu_packaging.py -q
```

Expected: Dockerfile and usage guide missing.

- [ ] **Step 3: Add pinned image recipe**

```dockerfile
FROM lscr.io/linuxserver/code-server:4.129.0-ls352

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client rsync \
    && rm -rf /var/lib/apt/lists/*
```

Document that existing Coolify `/config` volume must be reused and user must not add a second `/config` mount. The user performs redeploy because it terminates the active code-server session.

- [ ] **Step 4: Write exact setup and recovery guide**

Document: key location/modes; temporary `accept-new`; fingerprint display and approval; switch to `yes`; env file creation; read-only probe; marker verification; bootstrap; dry-run/publish/run/status/log/pull; `LOST` reconciliation; stale unlock evidence; default size limits; no public-root delete; no automatic GPU package replacement.

Add README link under operational documentation.

- [ ] **Step 5: Run packaging tests and commit**

```bash
.venv/bin/pytest tests/test_baram_gpu_packaging.py -q
git add scripts/gpu/Dockerfile.code-server tests/test_baram_gpu_packaging.py \
  docs/baram_gpu_runner_usage.md README.md
git commit -m "docs: package BARAM GPU runner operations"
```

---

### Task 7: Configure local SSH and perform read-only remote discovery

**Files:**

- Runtime create: `/config/.ssh/config`
- Runtime create: `/config/.ssh/known_hosts`
- Runtime create: `/config/gpu/baram.env`
- Runtime create: `/config/gpu/path_probe.json`
- No Git files modified.

**Interfaces:**

- Consumes: Tasks 1~6 commands and the existing private key.
- Produces: approved host key, frozen `REMOTE_BASE`/`REMOTE_DATA`, remote inventory.

- [ ] **Step 1: Verify the key and write temporary TOFU config**

```bash
test -f /config/.ssh/id_container
test "$(stat -c %a /config/.ssh/id_container)" = 600
ssh-keygen -y -f /config/.ssh/id_container >/dev/null
```

Write config mode `0600` with `IdentityFile`, `IdentitiesOnly yes`,
`StrictHostKeyChecking accept-new`, persistent known_hosts, port 10759 and keepalive.

- [ ] **Step 2: Connect read-only and display the recorded fingerprint**

```bash
ssh -o BatchMode=yes baram-gpu 'printf "connected\n"; id; hostname; pwd'
ssh-keygen -lf /config/.ssh/known_hosts
```

Expected: key authentication succeeds. Show the fingerprint to the user; do not claim identity verification without organizer/out-of-band confirmation.

- [ ] **Step 3: Pin strict host checking after user approval**

Change only `StrictHostKeyChecking accept-new` to `StrictHostKeyChecking yes`, chmod `0600`, and verify a second BatchMode connection succeeds.

- [ ] **Step 4: Run read-only path/tool/GPU probe**

Probe both candidate paths for `readlink -f`, filesystem type, write bit, free space; inventory Python, rsync, tar, tmux, flock, nvidia-smi and GPU list. Do not mkdir. Save the non-secret JSON under `/config/gpu/path_probe.json`.

- [ ] **Step 5: Freeze local env only after path evidence**

Write `/config/gpu/baram.env` mode `0600` with `TEAM_USER=hajunseo`, host alias, approved base/data realpaths, GPU ID and local results. If SSH/Jupyter shared storage matters, request the user-created marker, verify exact content over SSH, then remove only that named marker.

- [ ] **Step 6: Run local check**

```bash
scripts/gpu/gpu-check --json
if git status --short | rg 'id_container|baram.env|known_hosts'; then
  echo "secret or runtime SSH state appeared in Git status" >&2
  exit 1
fi
```

Expected: read-only check passes and no secret/runtime file appears in Git status.

---

### Task 8: Redeploy, initialize the remote workspace, and run end-to-end smoke tests

**Files:**

- Runtime remote: approved personal workspace only.
- Runtime local: `/config/gpu/results/<SMOKE_RUN_ID>`.
- No source change unless a test exposes a defect; any defect returns to the owning task with RED/GREEN test and focused commit.

**Interfaces:**

- Consumes: completed runner and approved live configuration.
- Produces: verified deployment/lock/run/pull evidence.

- [ ] **Step 1: User redeploys the pinned custom image**

After user redeploy, verify:

```bash
code-server --version
command -v ssh
command -v rsync
test -f /config/.ssh/id_container
test "$(stat -c %a /config/.ssh/id_container)" = 600
ssh -o BatchMode=yes baram-gpu 'true'
```

Expected: pinned code-server is live, rsync exists locally, `/config` files persist.

- [ ] **Step 2: Run inventory-only bootstrap, then initialize personal paths**

```bash
scripts/gpu/gpu-bootstrap --inventory-only
scripts/gpu/gpu-bootstrap --init
```

Expected: no GPU packages are changed during inventory; init creates only approved `workspaces/hajunseo` children and installs versioned control tools.

- [ ] **Step 3: Verify lock semantics on actual storage**

Bootstrap must run two-process contention tests for flock and, if needed, mkdir. Run a detached holder smoke and verify a contender exits 75 while the parent SSH shell has already ended. Record the selected backend in remote `locks/backend.json`.

- [ ] **Step 4: Dry-run and publish one immutable release**

```bash
scripts/gpu/gpu-push --dry-run
scripts/gpu/gpu-push
scripts/gpu/gpu-list --json
```

Expected: dry-run performs no remote write; publish creates one content-addressed release, excludes all forbidden paths, and repeat push reports `ALREADY_PRESENT`.

- [ ] **Step 5: Run success and failure smoke requests**

```bash
RUN_ID=hajunseo_smoke_success_$(date +%Y%m%d_%H%M%S)
scripts/gpu/gpu-run --run-id "$RUN_ID" -- \
  python -c 'from pathlib import Path; p=Path("outputs"); p.mkdir(exist_ok=True); (p/"metrics.json").write_text("{\"ok\":true}"); (p/"artifacts.request.json").write_text("{\"artifacts\":[{\"path\":\"outputs/metrics.json\",\"kind\":\"metrics\",\"pull_default\":true}]}")'
scripts/gpu/gpu-status "$RUN_ID" --json --wait --timeout 120

FAIL_ID=hajunseo_smoke_failure_$(date +%Y%m%d_%H%M%S)
scripts/gpu/gpu-run --run-id "$FAIL_ID" -- python -c 'raise SystemExit(7)'
scripts/gpu/gpu-status "$FAIL_ID" --json --wait --timeout 120
```

Expected: first is `SUCCEEDED/0`, second is `FAILED/7`; both release GPU lock.

- [ ] **Step 6: Verify GPU visibility without replacing packages**

Run `nvidia-smi` and existing-framework probes from bootstrap inventory. If PyTorch exists, execute a tiny tensor allocation on selected GPU and record version/CUDA/device; if absent, report it and do not install it automatically. Only install project-specific non-CUDA dependencies after explicit inventory review.

- [ ] **Step 7: Pull compact results and verify bounds/hashes**

```bash
scripts/gpu/gpu-pull "$RUN_ID"
find "/config/gpu/results/$RUN_ID" -maxdepth 3 -type f -printf '%P %s\n' | sort
```

Expected: state, meta, log, manifest and compact metrics only; no release snapshot, model or row predictions; local SHA-256 matches manifest.

- [ ] **Step 8: Run full local regression and final safety audit**

```bash
.venv/bin/pytest tests/test_baram_gpu_contract.py tests/test_baram_gpu_source.py \
  tests/test_baram_gpu_remote_state.py tests/test_baram_gpu_remote_control.py \
  tests/test_baram_gpu_cli.py tests/test_baram_gpu_packaging.py -q
for script in scripts/gpu/common.sh scripts/gpu/gpu-*; do bash -n "$script"; done
shellcheck scripts/gpu/common.sh scripts/gpu/gpu-*
git diff --check
if git status --short | rg 'id_container|baram.env|known_hosts|gpu/results'; then
  echo "secret or runtime GPU state appeared in Git status" >&2
  exit 1
fi
```

Expected: all tests and shell checks pass; no secret/runtime output is tracked; only pre-existing unrelated untracked artifacts remain.
