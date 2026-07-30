from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare restricted labels and signed prior-label access."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--capacity-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
    parser.add_argument("--f2-release", type=Path)
    return parser.parse_args()


def _signed(unsigned: dict[str, object]) -> dict[str, object]:
    return {
        **unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(unsigned)
        ).hexdigest(),
    }


def _write_parquet_immutable(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        existing = pd.read_parquet(path)
        if not existing.equals(frame):
            raise FileExistsError(f"immutable label artifact differs: {path}")
        return
    frame.to_parquet(path, index=False)


def main() -> None:
    args = parse_args()
    if args.stage == "F3" and args.f2_release is None:
        raise ValueError("F3 access requires the released F2 batch")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    if selection.get("status") != "SURVIVOR_FROZEN":
        raise ValueError("confirmation access requires a frozen survivor")
    release_hash: str | None = None
    if args.stage == "F3":
        release = json.loads(args.f2_release.read_text(encoding="utf-8"))
        if (
            release.get("stage_id") != "F2"
            or release.get("batch_status") != "METRICS_RELEASED"
        ):
            raise PermissionError(
                "F2 batch metrics must be released before F3 label access"
            )
        release_hash = file_sha256(args.f2_release)

    parent = pd.read_csv(
        args.parent_oof,
        usecols=["target", "fold_id", "forecast_kst_dtm", "actual"],
    )
    parent["stage_id"] = (
        parent["fold_id"].astype(str).str.rsplit("-", n=1).str[-1]
    )
    parent["forecast_kst_dtm"] = pd.to_datetime(
        parent["forecast_kst_dtm"],
        errors="raise",
    ).dt.tz_localize("Asia/Seoul")
    capacities = json.loads(
        args.capacity_config.read_text(encoding="utf-8")
    )["target_capacity"]
    capacity = parent["target"].map(capacities)
    if capacity.isna().any():
        raise ValueError("residual label target is missing authorized capacity")
    parent["capacity"] = capacity
    parent["protocol_id"] = "nested"
    parent["is_official"] = (
        parent["actual"].to_numpy(dtype=float)
        >= 0.10 * parent["capacity"].to_numpy(dtype=float)
    )
    keys = ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    restricted = parent.loc[
        parent["stage_id"].eq(args.stage),
        [*keys, "actual", "is_official"],
    ].copy()
    restricted_path = (
        args.cycle_root
        / "evaluation_labels"
        / "restricted"
        / f"residual_{args.stage.lower()}_labels.parquet"
    )
    restricted_path.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet_immutable(restricted, restricted_path)

    history_stages = ("F1",) if args.stage == "F2" else ("F1", "F2")
    history = parent.loc[
        parent["stage_id"].isin(history_stages)
        & parent["target"].eq("kpx_group_1"),
        [*keys, "actual", "capacity", "is_official"],
    ].copy()
    history["actual_cf"] = (
        history["actual"].to_numpy(dtype=float)
        / history["capacity"].to_numpy(dtype=float)
    )
    authorized = history.loc[:, [*keys, "actual_cf", "is_official"]]
    authorized_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / f"residual_{'_'.join(history_stages).lower()}.parquet"
    )
    authorized_path.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet_immutable(authorized, authorized_path)

    f3_contract_path: Path | None = None
    f3_contract_hash: str | None = None
    if args.stage == "F3":
        contract_unsigned = {
            "cycle_id": "cycle_002",
            "stage_id": "F3",
            "candidate_policy_id": selection["candidate_policy_id"],
            "frozen_policy_hash": selection["frozen_policy_hash"],
            "variant": selection["variant"],
            "target_scope": selection["target_scope"],
            "correction_cap_cf": selection["correction_cap_cf"],
            "feature_order": selection["feature_order"],
            "update_rule": "NO_POLICY_CHANGE_REFIT_ON_F1_PLUS_F2",
            "source_f2_release_sha256": release_hash,
        }
        f3_contract_hash = hashlib.sha256(
            canonical_json_bytes(contract_unsigned)
        ).hexdigest()
        f3_contract = {
            **contract_unsigned,
            "f3_contract_hash": f3_contract_hash,
            "sealed": True,
        }
        f3_contract_path = (
            args.cycle_root
            / "residual"
            / "contracts"
            / "f3_contract_frozen.json"
        )
        atomic_write_json(f3_contract_path, f3_contract)

    manifest = _signed(
        {
            "manifest_id": (
                f"CYCLE_002_RESIDUAL_{args.stage}_LABEL_ACCESS_V1"
            ),
            "training_stage_id": args.stage,
            "granted_stage_ids": list(history_stages),
            "authorized_label_sha256": file_sha256(authorized_path),
            "restricted_label_sha256": file_sha256(restricted_path),
            "config_sha256": file_sha256(args.config),
            "selection_contract_sha256": file_sha256(
                args.selection_contract
            ),
            "source_f2_release_sha256": release_hash,
            "target_contract_hash": f3_contract_hash,
            "chronology_contract": "VALIDATION_USES_ONLY_PRIOR_NESTED_FOLDS",
        }
    )
    manifest_path = (
        args.cycle_root
        / "training_labels"
        / "authorized"
        / f"residual_{args.stage.lower()}_label_access_manifest.json"
    )
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "stage_id": args.stage,
                "restricted_rows": int(len(restricted)),
                "authorized_primary_rows": int(len(authorized)),
                "authorized_stages": list(history_stages),
                "authorized_labels": str(authorized_path),
                "restricted_labels": str(restricted_path),
                "label_access_manifest": str(manifest_path),
                "f3_contract": (
                    None if f3_contract_path is None else str(f3_contract_path)
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
