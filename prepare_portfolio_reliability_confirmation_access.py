from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.predictions import PREDICTION_KEY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Cycle 3 nested reliability stage artifacts."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--parent-oof", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--f1-component", type=Path, required=True)
    parser.add_argument("--f2-component", type=Path, required=True)
    parser.add_argument("--f3-component", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--selection-contract", type=Path, required=True)
    parser.add_argument("--stage", choices=("F2", "F3"), required=True)
    parser.add_argument("--f2-release", type=Path)
    return parser.parse_args()


def _write_parquet_immutable(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        pd.testing.assert_frame_equal(
            pd.read_parquet(path),
            frame,
            check_dtype=True,
            check_like=False,
        )
        return
    frame.to_parquet(path, index=False)


def main() -> None:
    args = parse_args()
    if args.stage == "F3" and args.f2_release is None:
        raise ValueError("Cycle 3 F3 access requires released F2")
    selection = json.loads(
        args.selection_contract.read_text(encoding="utf-8")
    )
    if selection.get("status") != "SURVIVOR_FROZEN":
        raise ValueError("Cycle 3 confirmation requires F1 survivor")
    release_hash: str | None = None
    if args.stage == "F3":
        release = json.loads(args.f2_release.read_text(encoding="utf-8"))
        if (
            release.get("stage_id") != "F2"
            or release.get("batch_status") != "METRICS_RELEASED"
        ):
            raise PermissionError("Cycle 3 F2 must be released before F3")
        release_hash = file_sha256(args.f2_release)
    blueprint = json.loads(args.blueprint.read_text(encoding="utf-8"))
    component_contract = blueprint["local_component_contract"]
    component_paths = {
        "F1": args.f1_component,
        "F2": args.f2_component,
        "F3": args.f3_component,
    }
    for stage_id, key in (
        ("F1", "f1_prediction_sha256"),
        ("F2", "f2_prediction_sha256"),
        ("F3", "f3_prediction_sha256"),
    ):
        if file_sha256(component_paths[stage_id]) != component_contract[key]:
            raise ValueError(f"Cycle 3 {stage_id} component hash differs")
    history_stages = ("F1",) if args.stage == "F2" else ("F1", "F2")
    history_component = pd.concat(
        [pd.read_parquet(component_paths[stage]) for stage in history_stages],
        ignore_index=True,
    )
    current_component = pd.read_parquet(component_paths[args.stage])
    state = pd.read_parquet(args.state)
    state["stage_id"] = (
        state["fold_id"].astype(str).str.rsplit("-", n=1).str[-1]
    )
    history_context = state.loc[
        state["stage_id"].isin(history_stages),
        [
            *PREDICTION_KEY,
            "capacity",
            "operational_day_id",
            "parent_cf",
        ],
    ].copy()
    current_context = state.loc[
        state["stage_id"].eq(args.stage),
        [
            *PREDICTION_KEY,
            "capacity",
            "operational_day_id",
            "parent_cf",
        ],
    ].copy()
    evaluation_context = current_context.loc[
        :, [*PREDICTION_KEY, "capacity"]
    ]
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
    capacity = state.loc[:, [*PREDICTION_KEY, "capacity"]]
    labels = parent.copy()
    labels.insert(0, "protocol_id", "nested")
    labels = labels.merge(
        capacity,
        on=list(PREDICTION_KEY),
        how="inner",
        validate="one_to_one",
    )
    labels["is_official"] = (
        labels["actual"].to_numpy(dtype=float)
        >= 0.10 * labels["capacity"].to_numpy(dtype=float)
    )
    training = labels.loc[
        labels["stage_id"].isin(history_stages)
        & labels["target"].eq("kpx_group_1"),
        [*PREDICTION_KEY, "actual", "capacity", "is_official"],
    ].copy()
    training["actual_cf"] = (
        training["actual"].to_numpy(dtype=float)
        / training["capacity"].to_numpy(dtype=float)
    )
    training = training.loc[
        :, [*PREDICTION_KEY, "actual_cf", "is_official"]
    ]
    restricted = labels.loc[
        labels["stage_id"].eq(args.stage),
        [*PREDICTION_KEY, "actual", "is_official"],
    ].copy()
    context_root = args.cycle_root / "inference_context" / "authorized"
    training_root = args.cycle_root / "training_labels" / "authorized"
    restricted_root = args.cycle_root / "evaluation_labels" / "restricted"
    slug = args.stage.lower()
    paths = {
        "history_component": context_root
        / f"reliability_{slug}_history_component.parquet",
        "current_component": context_root
        / f"reliability_{slug}_current_component.parquet",
        "history_context": context_root
        / f"reliability_{slug}_history_context.parquet",
        "current_context": context_root
        / f"reliability_{slug}_current_context.parquet",
        "evaluation_context": context_root
        / f"reliability_{slug}_evaluation_context.parquet",
        "training": training_root / f"reliability_{'_'.join(history_stages).lower()}.parquet",
        "restricted": restricted_root / f"reliability_{slug}_labels.parquet",
    }
    frames = {
        "history_component": history_component,
        "current_component": current_component,
        "history_context": history_context,
        "current_context": current_context,
        "evaluation_context": evaluation_context,
        "training": training,
        "restricted": restricted,
    }
    for role, path in paths.items():
        _write_parquet_immutable(frames[role], path)
    f3_contract_hash: str | None = None
    f3_contract_path: Path | None = None
    if args.stage == "F3":
        contract_unsigned = {
            "cycle_id": "cycle_003",
            "stage_id": "F3",
            "candidate_policy_id": selection["candidate_policy_id"],
            "frozen_policy_hash": selection["frozen_policy_hash"],
            "component_subset": ["SEASONAL_RELIABILITY_SHRINKAGE_V1"],
            "update_rule": "REFIT_SAME_FORMULA_ON_F1_PLUS_F2",
            "source_f2_release_sha256": release_hash,
        }
        f3_contract_hash = hashlib.sha256(
            canonical_json_bytes(contract_unsigned)
        ).hexdigest()
        f3_contract_path = (
            args.cycle_root
            / "reliability"
            / "contracts"
            / "f3_contract_frozen.json"
        )
        atomic_write_json(
            f3_contract_path,
            {
                **contract_unsigned,
                "f3_contract_hash": f3_contract_hash,
                "sealed": True,
            },
        )
    unsigned = {
        "manifest_id": f"CYCLE_003_RELIABILITY_{args.stage}_ACCESS_V1",
        "cycle_id": "cycle_003",
        "training_stage_id": args.stage,
        "granted_stage_ids": list(history_stages),
        "artifact_hashes": {
            role: file_sha256(path) for role, path in paths.items()
        },
        "config_sha256": file_sha256(args.config),
        "selection_contract_sha256": file_sha256(args.selection_contract),
        "source_f2_release_sha256": release_hash,
        "target_contract_hash": f3_contract_hash,
        "chronology_contract": "VALIDATION_USES_PRIOR_CROSS_FITTED_COMPONENT_ONLY",
    }
    manifest = {
        **unsigned,
        "signature_hash": hashlib.sha256(
            canonical_json_bytes(unsigned)
        ).hexdigest(),
    }
    manifest_path = (
        training_root / f"reliability_{slug}_label_access_manifest.json"
    )
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "stage_id": args.stage,
                "authorized_history_stages": list(history_stages),
                "training_rows": int(len(training)),
                "restricted_rows": int(len(restricted)),
                "paths": {key: str(value) for key, value in paths.items()},
                "manifest_path": str(manifest_path),
                "f3_contract_path": (
                    None
                    if f3_contract_path is None
                    else str(f3_contract_path)
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
