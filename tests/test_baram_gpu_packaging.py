from __future__ import annotations

from pathlib import Path
import subprocess


ROOT = Path(__file__).parents[1]


def test_code_server_image_is_pinned_and_installs_rsync() -> None:
    text = (ROOT / "scripts/gpu/Dockerfile.code-server").read_text()
    assert "FROM lscr.io/linuxserver/code-server:4.129.0-ls352" in text
    assert "openssh-client" in text
    assert "rsync" in text
    assert ":latest" not in text


def test_all_wrappers_are_executable_and_syntax_valid() -> None:
    wrappers = sorted((ROOT / "scripts/gpu").glob("gpu-*"))
    assert wrappers
    for path in wrappers:
        assert path.stat().st_mode & 0o111
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_wrapper_resolves_the_persistent_repository_python() -> None:
    completed = subprocess.run(
        [str(ROOT / "scripts/gpu/gpu-check"), "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout


def test_docs_never_disable_host_key_checking() -> None:
    text = (ROOT / "docs/baram_gpu_runner_usage.md").read_text()
    assert "StrictHostKeyChecking no" not in text
    assert "UserKnownHostsFile /dev/null" not in text
    assert "StrictHostKeyChecking=accept-new" in text
    assert "StrictHostKeyChecking=yes" in text


def test_docs_freeze_persistent_volume_and_user_boundaries() -> None:
    text = (ROOT / "docs/baram_gpu_runner_usage.md").read_text()
    assert "/config" in text
    assert "두 번째" in text or "추가" in text
    assert "/config/.ssh/id_container" in text
    assert "/config/gpu/baram.env" in text
    assert "사용자" in text and "재배포" in text


def test_docs_cover_every_operator_command_and_recovery() -> None:
    text = (ROOT / "docs/baram_gpu_runner_usage.md").read_text()
    for command in (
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
    ):
        assert command in text
    assert "LOST" in text
    assert "64 MiB" in text
    assert "128 MiB" in text


def test_readme_links_the_baram_operations_guide() -> None:
    text = (ROOT / "README.md").read_text()
    assert "docs/baram_gpu_runner_usage.md" in text
