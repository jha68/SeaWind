from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from evaluate_portfolio_tabm_base_stage import (
    _evaluation_access,
    _write_parquet_immutable,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_stability import (
    evaluate_tabm_dual_stability,
)


def evaluate_dual(
    *,
    cycle_root: Path,
    config_path: Path,
    data_root: Path,
) -> dict[str, object]:
    cycle_root = Path(cycle_root)
    sealed_batch_path = (
        cycle_root
        / "registries"
        / "evaluation_batches"
        / "cycle_005_dual_sealed.json"
    )
    batch = json.loads(sealed_batch_path.read_text(encoding="utf-8"))
    if (
        batch.get("stage_id") != "DUAL_STABILITY"
        or batch.get("batch_status") != "BATCH_SEALED"
        or len(batch.get("produced_artifact_ids", ())) != 4
    ):
        raise RuntimeError("dual metrics require the complete sealed batch")
    config = load_tabm_base_config(config_path)
    parent_paths = {
        protocol_id: (
            cycle_root
            / "predictions"
            / "sealed"
            / f"parent_{protocol_id}_stability.parquet"
        )
        for protocol_id in ("canonical", "recent")
    }
    candidate_paths = {
        protocol_id: (
            cycle_root
            / "predictions"
            / "sealed"
            / f"tabm_{protocol_id}_stability.parquet"
        )
        for protocol_id in ("canonical", "recent")
    }
    parent_source = pd.concat(
        [
            pd.read_parquet(parent_paths[protocol_id])
            for protocol_id in ("canonical", "recent")
        ],
        ignore_index=True,
    )
    candidate_source = pd.concat(
        [
            pd.read_parquet(candidate_paths[protocol_id])
            for protocol_id in ("canonical", "recent")
        ],
        ignore_index=True,
    )
    context, restricted = _evaluation_access(parent_source, data_root)
    context_path = (
        cycle_root
        / "inference_context"
        / "authorized"
        / "tabm_dual_evaluation_context.parquet"
    )
    restricted_path = (
        cycle_root
        / "evaluation_labels"
        / "restricted"
        / "tabm_dual_labels.parquet"
    )
    _write_parquet_immutable(context, context_path)
    _write_parquet_immutable(restricted, restricted_path)
    parent, candidate, report, diagnostics = (
        evaluate_tabm_dual_stability(
            parent_source,
            candidate_source,
            context,
            restricted,
            primary_target=config.target_scope[0],
        )
    )
    full_policy_paths: dict[str, Path] = {}
    parent_core_paths: dict[str, Path] = {}
    for protocol_id in ("canonical", "recent"):
        parent_path = (
            cycle_root
            / "predictions"
            / "sealed"
            / f"parent_{protocol_id}_core.parquet"
        )
        candidate_path = (
            cycle_root
            / "predictions"
            / "sealed"
            / f"tabm_{protocol_id}_full_policy.parquet"
        )
        _write_parquet_immutable(
            parent.loc[
                parent["protocol_id"].astype(str).eq(protocol_id)
            ].reset_index(drop=True),
            parent_path,
        )
        _write_parquet_immutable(
            candidate.loc[
                candidate["protocol_id"].astype(str).eq(protocol_id)
            ].reset_index(drop=True),
            candidate_path,
        )
        parent_core_paths[protocol_id] = parent_path
        full_policy_paths[protocol_id] = candidate_path
    diagnostic_root = cycle_root / "diagnostics" / "tabm_dual"
    diagnostic_paths = {}
    for role, frame in diagnostics.items():
        path = diagnostic_root / f"{role}.parquet"
        _write_parquet_immutable(frame, path)
        diagnostic_paths[role] = path
    report["artifact_hashes"] = {
        "sealed_batch": file_sha256(sealed_batch_path),
        "authorized_context": file_sha256(context_path),
        "restricted_labels": file_sha256(restricted_path),
        **{
            f"{protocol_id}_parent_component": file_sha256(
                parent_paths[protocol_id]
            )
            for protocol_id in ("canonical", "recent")
        },
        **{
            f"{protocol_id}_candidate_component": file_sha256(
                candidate_paths[protocol_id]
            )
            for protocol_id in ("canonical", "recent")
        },
        **{
            f"{protocol_id}_parent_full_policy": file_sha256(
                parent_core_paths[protocol_id]
            )
            for protocol_id in ("canonical", "recent")
        },
        **{
            f"{protocol_id}_candidate_full_policy": file_sha256(
                full_policy_paths[protocol_id]
            )
            for protocol_id in ("canonical", "recent")
        },
        **{
            f"diagnostic_{role}": file_sha256(path)
            for role, path in diagnostic_paths.items()
        },
    }
    metric_path = (
        cycle_root
        / "metrics"
        / "released"
        / "tabm_dual_stability.json"
    )
    atomic_write_json(metric_path, report)
    released = {
        **batch,
        "batch_status": "METRICS_RELEASED",
        "metrics_released_at": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "metrics_hash": file_sha256(metric_path),
    }
    released["batch_release_hash"] = hashlib.sha256(
        canonical_json_bytes(released)
    ).hexdigest()
    atomic_write_json(
        sealed_batch_path.with_name("cycle_005_dual_released.json"),
        released,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Release Cycle 5 TabM dual metrics after batch sealing."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            evaluate_dual(
                cycle_root=args.cycle_root,
                config_path=args.config,
                data_root=args.data_root,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
