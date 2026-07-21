from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

import pytest

from scripts.gpu.baram_contract import BaramConfig
from scripts.gpu.baram_gpu import main
from scripts.gpu.baram_remote import RemoteClient, RsyncTransport, build_tar_archive
from scripts.gpu.baram_source import build_source_identity


SOURCE_ID = "a" * 12 + "-" + "b" * 12


class FakeProcess:
    def __init__(self, responses: list[subprocess.CompletedProcess[str]] | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []
        self.responses = list(responses or [])

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        if self.responses:
            return self.responses.pop(0)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def make_config(tmp_path: Path, *, remote_base: bool = True) -> BaramConfig:
    return BaramConfig(
        team_user="hajunseo",
        remote_host="baram-gpu",
        remote_base=(
            PurePosixPath("/home/work/baram2026") if remote_base else None
        ),
        remote_data=(
            PurePosixPath("/home/work/baram2026/data") if remote_base else None
        ),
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
    assert "--delete" not in argv
    assert process.calls[0][1]["shell"] is False


def test_tar_fallback_archives_only_manifest_entries(tmp_path: Path) -> None:
    identity, _ignore = make_identity(tmp_path)
    archive = build_tar_archive(identity, tmp_path, tmp_path / "release.tar")
    with tarfile.open(archive) as handle:
        assert handle.getnames() == [".gpuignore", "train.py"]


def test_tar_archive_rejects_changed_source(tmp_path: Path) -> None:
    identity, _ignore = make_identity(tmp_path)
    (tmp_path / "train.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed|manifest"):
        build_tar_archive(identity, tmp_path, tmp_path / "release.tar")


def test_remote_control_uses_one_static_ssh_command(tmp_path: Path) -> None:
    response = subprocess.CompletedProcess(
        ["ssh"], 0, stdout='{"status":"OK"}\n', stderr=""
    )
    process = FakeProcess([response])
    client = RemoteClient(make_config(tmp_path), run=process)
    assert client.control({"action": "list"}) == {"status": "OK"}
    argv, kwargs = process.calls[0]
    assert argv == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "baram-gpu",
        "python3",
        "/home/work/baram2026/workspaces/hajunseo/tools/current/scripts/gpu/remote_control.py",
    ]
    assert json.loads(str(kwargs["input"])) == {"action": "list"}
    assert kwargs["shell"] is False


def test_remote_control_rejects_multiple_json_documents(tmp_path: Path) -> None:
    response = subprocess.CompletedProcess(
        ["ssh"], 0, stdout='{"status":"OK"}\n{"status":"OK"}\n', stderr=""
    )
    client = RemoteClient(make_config(tmp_path), run=FakeProcess([response]))
    with pytest.raises(RuntimeError, match="one JSON"):
        client.control({"action": "list"})


class FakeRemoteClient:
    def __init__(self) -> None:
        self.start_payload = None
        self.calls: list[tuple[str, object]] = []

    def current_source_id(self) -> str:
        return SOURCE_ID

    def start(self, payload):
        self.start_payload = payload
        return {"state": "RUNNING", "run_id": payload["run_id"]}

    def status(self, run_id: str):
        self.calls.append(("status", run_id))
        return {"status": "OK", "run_id": run_id, "state": "SUCCEEDED", "terminal": True}


def test_run_cli_writes_json_argv_not_shell(tmp_path: Path) -> None:
    client = FakeRemoteClient()
    exit_code = main(
        [
            "run",
            "--run-id",
            "hajunseo_test",
            "--",
            "python",
            "train.py",
            "--name",
            "a b",
        ],
        config=make_config(tmp_path),
        client=client,
        local_root=tmp_path,
    )
    assert exit_code == 0
    assert client.start_payload["argv"] == ["python", "train.py", "--name", "a b"]
    assert client.start_payload["source_id"] == SOURCE_ID
    assert client.start_payload["remote_data"] == "/home/work/baram2026/data"


def test_run_cli_rejects_shell_text_and_reserved_env(tmp_path: Path) -> None:
    client = FakeRemoteClient()
    with pytest.raises(SystemExit):
        main(
            ["run", "--run-id", "hajunseo_test", "python train.py"],
            config=make_config(tmp_path),
            client=client,
            local_root=tmp_path,
        )
    with pytest.raises(ValueError, match="reserved"):
        main(
            [
                "run",
                "--run-id",
                "hajunseo_test",
                "--env",
                "PATH=/tmp",
                "--",
                "python",
                "train.py",
            ],
            config=make_config(tmp_path),
            client=client,
            local_root=tmp_path,
        )


def test_status_wait_stops_at_terminal_state(tmp_path: Path) -> None:
    client = FakeRemoteClient()
    assert (
        main(
            ["status", "hajunseo_test", "--wait", "--timeout", "1", "--json"],
            config=make_config(tmp_path),
            client=client,
            local_root=tmp_path,
        )
        == 0
    )
    assert client.calls == [("status", "hajunseo_test")]


def test_wrappers_are_thin_executable_and_shell_valid() -> None:
    root = Path(__file__).parents[1]
    expected = {
        "gpu-bootstrap",
        "gpu-check",
        "gpu-push",
        "gpu-run",
        "gpu-status",
        "gpu-log",
        "gpu-pull",
        "gpu-list",
        "gpu-reconcile",
        "gpu-unlock",
    }
    wrappers = {path.name: path for path in (root / "scripts/gpu").glob("gpu-*")}
    assert set(wrappers) == expected
    for path in wrappers.values():
        assert path.stat().st_mode & 0o111
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_download_rechecks_size_and_hash(tmp_path: Path) -> None:
    content = b"verified"
    digest = hashlib.sha256(content).hexdigest()
    client = RemoteClient(make_config(tmp_path))
    destination = tmp_path / "result.json"
    destination.write_bytes(content)
    client.verify_download(destination, size_bytes=len(content), sha256=digest)
    with pytest.raises(ValueError, match="hash"):
        client.verify_download(destination, size_bytes=len(content), sha256="0" * 64)
