from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from seawind_portfolio.graft_contract import load_g1_graft_contract
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.providers import (
    ProviderRequest,
    ProviderSpec,
    inspect_provider,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inventory artifact-independent G1 prediction providers."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--local-artifact-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    parser.add_argument("--environment-lock", type=Path, default=Path("uv.lock"))
    return parser.parse_args()


def _commit(repository_root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _feature_schema_hash(repository_root: Path) -> str:
    paths = (
        repository_root / "features_gbdt_v2.py",
        repository_root / "feature_selection_gbdt.py",
    )
    payload = {
        str(path): file_sha256(path)
        for path in paths
        if path.is_file()
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _spec(
    raw: dict[str, object],
    *,
    priority: int,
    repository_root: Path,
    local_artifact_root: Path,
) -> ProviderSpec:
    fidelity = str(raw["reconstruction_fidelity"])
    return ProviderSpec(
        provider_id=str(raw["provider_id"]),
        family=str(raw["family"]),
        priority=priority,
        required_code_paths=tuple(
            repository_root / str(path)
            for path in raw["required_code_paths"]
        ),
        required_config_paths=tuple(
            repository_root / str(path)
            for path in raw["required_config_paths"]
        ),
        required_python_modules=tuple(
            str(value) for value in raw["required_python_modules"]
        ),
        reconstruction_command=tuple(
            str(value) for value in raw["reconstruction_command"]
        ),
        exact_artifact_path=(
            local_artifact_root / str(raw["exact_artifact_path"])
            if raw.get("exact_artifact_path")
            else None
        ),
        exact_manifest_path=(
            local_artifact_root / str(raw["exact_manifest_path"])
            if raw.get("exact_manifest_path")
            else None
        ),
        artifact_optional=bool(raw["artifact_optional"]),
        exact_config_recoverable=fidelity == "EXACT_CONFIG",
    )


def main() -> None:
    args = parse_args()
    contract = load_g1_graft_contract(args.config)
    repository_root = args.repository_root.resolve()
    environment_hash = file_sha256(args.environment_lock)
    code_commit = _commit(repository_root)
    feature_hash = _feature_schema_hash(repository_root)
    evidence = [
        inspect_provider(
            ProviderRequest(
                spec=_spec(
                    dict(raw),
                    priority=index,
                    repository_root=repository_root,
                    local_artifact_root=args.local_artifact_root.resolve(),
                ),
                code_commit=code_commit,
                environment_lock_hash=environment_hash,
                feature_schema_hash=feature_hash,
                fold_schema_version=contract.fold_schema_version,
            )
        )
        for index, raw in enumerate(contract.providers, start=1)
    ]
    data_inputs = (
        args.data_root / "train" / "train_labels.csv",
        args.data_root / "train" / "gfs_train.csv",
        args.data_root / "train" / "ldaps_train.csv",
    )
    payload = {
        "schema_version": contract.schema_version,
        "lineage_id": contract.lineage_id,
        "artifact_independent": contract.artifact_independent,
        "team_artifact_used": False,
        "inventory_only": True,
        "materialized_stages": [],
        "provider_priority": list(contract.provider_priority),
        "providers": [asdict(item) for item in evidence],
        "code_commit": code_commit,
        "environment_lock_hash": environment_hash,
        "feature_schema_hash": feature_hash,
        "fold_schema_version": contract.fold_schema_version,
        "input_data_hashes": {
            str(path): file_sha256(path)
            for path in data_inputs
            if path.is_file()
        },
        "local_artifact_root": str(args.local_artifact_root.resolve()),
        "optional_artifact_policy": (
            "NOT_USED_IN_ARTIFACT_INDEPENDENT_INVENTORY"
        ),
    }
    output = (
        args.cycle_root / "g1_graft" / "provider_inventory.json"
    )
    atomic_write_json(output, payload)
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
