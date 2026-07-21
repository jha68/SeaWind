from pathlib import Path
from pathlib import PurePosixPath
from dataclasses import FrozenInstanceError
import hashlib
import json
import pytest

from scripts.gpu.baram_contract import (
    BaramConfig,
    assert_remote_child,
    atomic_write_json,
    canonical_sha256,
    load_baram_config,
    safe_relative_path,
    validate_gpu_id,
    validate_run_id,
    validate_source_id,
    validate_team_user,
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


def test_loads_literal_example_without_resolving_paths(tmp_path: Path) -> None:
    env = tmp_path / "baram.env"
    env.write_text(
        "TEAM_USER=hajunseo\n"
        "REMOTE_HOST=baram-gpu\n"
        "REMOTE_BASE=/home/work/baram2026\n"
        "REMOTE_DATA=/home/work/baram2026/data\n"
        "GPU_ID=0\n"
        "LOCAL_RESULTS=/config/gpu/results\n",
        encoding="utf-8",
    )

    config = load_baram_config(env)

    assert config == BaramConfig(
        team_user="hajunseo",
        remote_host="baram-gpu",
        remote_base=PurePosixPath("/home/work/baram2026"),
        remote_data=PurePosixPath("/home/work/baram2026/data"),
        gpu_id=0,
        local_results=Path("/config/gpu/results"),
    )
    assert config.remote_user_root == PurePosixPath(
        "/home/work/baram2026/workspaces/hajunseo"
    )


def test_config_is_frozen_and_unapproved_base_has_no_user_root(
    tmp_path: Path,
) -> None:
    config = BaramConfig(
        team_user="hajunseo",
        remote_host="baram-gpu",
        remote_base=None,
        remote_data=None,
        gpu_id=0,
        local_results=tmp_path,
    )
    with pytest.raises(FrozenInstanceError):
        config.gpu_id = 1  # type: ignore[misc]
    with pytest.raises(ValueError, match="REMOTE_BASE has not been approved"):
        config.remote_user_root


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (
            "TEAM_USER=hajunseo\nTEAM_USER=other\nREMOTE_HOST=baram-gpu\n"
            "GPU_ID=0\nLOCAL_RESULTS=/config/gpu/results\n",
            "duplicate.*TEAM_USER",
        ),
        (
            "TEAM_USER=hajunseo\nREMOTE_HOST=baram-gpu\nGPU_ID=0\n"
            "LOCAL_RESULTS=/config/gpu/results\nUNEXPECTED=value\n",
            "unknown.*UNEXPECTED",
        ),
        (
            'TEAM_USER="hajunseo"\nREMOTE_HOST=baram-gpu\nGPU_ID=0\n'
            "LOCAL_RESULTS=/config/gpu/results\n",
            "TEAM_USER",
        ),
    ],
)
def test_env_parser_rejects_nonliteral_or_ambiguous_entries(
    tmp_path: Path, contents: str, message: str
) -> None:
    env = tmp_path / "baram.env"
    env.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_baram_config(env, require_remote_base=False)


def test_remote_base_is_required_after_approval(tmp_path: Path) -> None:
    env = tmp_path / "baram.env"
    env.write_text(
        "TEAM_USER=hajunseo\nREMOTE_HOST=baram-gpu\nGPU_ID=0\n"
        "LOCAL_RESULTS=/config/gpu/results\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="REMOTE_BASE"):
        load_baram_config(env)
    assert load_baram_config(env, require_remote_base=False).remote_base is None


@pytest.mark.parametrize(
    ("validator", "valid"),
    [
        (validate_team_user, "hajunseo"),
        (validate_run_id, "Run_2026.07-20"),
        (validate_source_id, "0123456789ab-cdef01234567"),
    ],
)
def test_identifier_validators_preserve_valid_values(validator, valid: str) -> None:
    assert validator(valid) == valid


@pytest.mark.parametrize(
    ("validator", "invalid"),
    [
        (validate_team_user, "A-team"),
        (validate_run_id, "../run"),
        (validate_source_id, "0123456789AB-cdef01234567"),
    ],
)
def test_identifier_validators_reject_values_outside_contract(
    validator, invalid: str
) -> None:
    with pytest.raises(ValueError):
        validator(invalid)


def test_gpu_id_accepts_only_nonnegative_integer_values() -> None:
    assert validate_gpu_id(0) == 0
    assert validate_gpu_id("12") == 12
    for value in (-1, "-1", "1.5", True):
        with pytest.raises(ValueError, match="GPU_ID"):
            validate_gpu_id(value)


@pytest.mark.parametrize("value", ["", ".", "a/./b", "a//b", "a/", "/a", "a/../b", "a\0b"])
def test_safe_relative_path_rejects_noncanonical_values(value: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        safe_relative_path(value)


def test_remote_child_must_be_strictly_below_approved_root() -> None:
    root = PurePosixPath("/home/work/baram2026/workspaces/hajunseo")
    child = root / "runs" / "run-1"
    assert assert_remote_child(child, root) == child
    for unsafe in (root, root.parent / "other", root / "runs" / ".." / "secret"):
        with pytest.raises(ValueError, match="child"):
            assert_remote_child(unsafe, root)


def test_canonical_sha256_uses_sorted_compact_utf8_json() -> None:
    expected = hashlib.sha256('{"a":"é","b":2}'.encode()).hexdigest()
    assert canonical_sha256({"b": 2, "a": "é"}) == expected
