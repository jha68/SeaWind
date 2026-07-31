from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pandas as pd

from seawind_portfolio.contracts import (
    BatchStatus,
    CycleRecord,
    EvaluationBatchRecord,
    ExecutionStatus,
    ExpectedPredictionSlot,
)
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import canonical_json_bytes
from seawind_portfolio.parents import (
    ParentMaterialization,
    ParentRequest,
    materialize_parent,
)
from seawind_portfolio.protocols import expected_nested_keys
from seawind_portfolio.registry import RegistryStore


@dataclass(frozen=True)
class CycleInitialization:
    cycle: CycleRecord
    parent: ParentMaterialization
    batch_records: dict[str, EvaluationBatchRecord]


def _hash(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _resolve(path: str | None, base: Path) -> Path | None:
    if path is None:
        return None
    candidate = Path(path)
    return candidate if candidate.is_absolute() else base / candidate


def _expected_keys(
    blueprint: dict[str, object],
    data_root: Path | None,
    base: Path,
) -> pd.DataFrame:
    path_value = blueprint.get("expected_oof_keys_path")
    if path_value is not None:
        path = _resolve(str(path_value), base)
        assert path is not None
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if data_root is None:
        raise ValueError("data_root is required to derive nested OOF keys")
    labels = pd.read_csv(data_root / "train" / "train_labels.csv")
    return expected_nested_keys(labels)


def _runtime_layout(root: Path) -> None:
    directories = (
        "predictions/unsealed",
        "predictions/sealed",
        "inference_context/authorized",
        "training_labels/authorized",
        "evaluation_labels/restricted",
        "metrics/released",
        "diagnostics",
        "full_refit",
        "submissions",
    )
    for directory in directories:
        (root / directory).mkdir(parents=True, exist_ok=True)


def initialize_cycle(
    blueprint: Path,
    gate_calibration: Path,
    *,
    output_root: Path,
    data_root: Path | None = None,
    local_artifact_root: Path | None = None,
) -> CycleInitialization:
    blueprint = Path(blueprint)
    config = json.loads(blueprint.read_text(encoding="utf-8"))
    gates = json.loads(Path(gate_calibration).read_text(encoding="utf-8"))
    if not gates.get("sealed", False):
        raise ValueError("gate calibration must be sealed before cycle initialization")
    eligible = tuple(str(value) for value in config["eligible_hypothesis_ids"])
    if len(eligible) > int(config["max_independent_hypotheses"]):
        raise ValueError("cycle exceeds the independent hypothesis budget")
    base = Path(local_artifact_root) if local_artifact_root else blueprint.parent
    expected = _expected_keys(config, data_root, base)
    request = ParentRequest(
        cycle_id=str(config["cycle_id"]),
        expected_oof_keys=expected,
        exact_package_root=_resolve(config.get("exact_parent_package"), base),
        reconstructed_oof_path=_resolve(
            config.get("reconstructed_oof_path"), base
        ),
        reconstructed_test_path=_resolve(
            config.get("reconstructed_test_path"), base
        ),
        exact_policy_reconstructible=bool(
            config.get("exact_policy_reconstructible", False)
        ),
        code_commit=str(config["code_commit"]),
        environment_lock_hash=str(config["environment_lock_hash"]),
        feature_schema_hash=str(config["feature_schema_hash"]),
        fold_schema_version=str(config["fold_schema_version"]),
        scorer_version=str(config["scorer_version"]),
        original_run_id=str(config["immutable_benchmark_id"]),
    )
    parent = materialize_parent(request)
    source_parent_policy_id = config.get("source_parent_policy_id")
    if source_parent_policy_id is not None:
        parent = replace(
            parent,
            policy=replace(
                parent.policy,
                parent_policy_id=str(source_parent_policy_id),
            ),
        )
    cycle_contract_hash = _hash(config)
    cycle = CycleRecord(
        cycle_id=str(config["cycle_id"]),
        cycle_contract_hash=cycle_contract_hash,
        frozen_parent_policy_id=parent.policy.candidate_policy_id,
        eligible_hypothesis_ids=eligible,
        fold_schema_version=str(config["fold_schema_version"]),
        scorer_version=str(config["scorer_version"]),
        gate_calibration_hash=file_sha256(gate_calibration),
        metric_schema_version=str(config["metric_schema_version"]),
        cohort_schema_version=str(config["cohort_schema_version"]),
        operational_day_schema_version=str(
            config["operational_day_schema_version"]
        ),
        pre_f3_selection_rule_hash=_hash(config["pre_f3_selection_rule"]),
        parent_selection_rule_hash=_hash(config["parent_selection_rule"]),
        combination_policy_hash=_hash(config["combination_policy"]),
        label_access_manifest_hash="NOT_ISSUED_BEFORE_F2_RELEASE",
        status=ExecutionStatus.CONTRACT_FROZEN,
    )
    output_root = Path(output_root)
    _runtime_layout(output_root)
    store = RegistryStore(output_root)
    store.create(cycle)
    store.create(parent.policy)
    batch_records: dict[str, EvaluationBatchRecord] = {}
    construction_candidate = config.get("construction_candidate")
    if construction_candidate is not None:
        if not isinstance(construction_candidate, dict):
            raise ValueError("construction_candidate must be an object")
        required = {
            "candidate_policy_id",
            "protocol_id",
            "fold_ids",
            "target_scope",
            "seed_or_aggregate",
        }
        actual = set(construction_candidate)
        if actual != required:
            raise ValueError(
                "construction_candidate keys mismatch: "
                f"missing={sorted(required - actual)}, "
                f"extra={sorted(actual - required)}"
            )
        fold_ids = construction_candidate["fold_ids"]
        if not isinstance(fold_ids, dict) or set(fold_ids) != {
            "F1",
            "F2",
            "F3",
        }:
            raise ValueError(
                "construction_candidate fold_ids must define F1/F2/F3"
            )
    for stage in ("F1", "F2", "F3"):
        parent_slot = ExpectedPredictionSlot(
            candidate_policy_id=parent.policy.candidate_policy_id,
            protocol_id="nested",
            fold_id=stage,
            target_scope=parent.policy.target_scope,
            seed_or_aggregate="frozen_parent",
        )
        slots = [parent_slot]
        if construction_candidate is not None:
            fold_ids = construction_candidate["fold_ids"]
            assert isinstance(fold_ids, dict)
            target_scope = construction_candidate["target_scope"]
            if not isinstance(target_scope, list) or not target_scope:
                raise ValueError(
                    "construction_candidate target_scope must be non-empty"
                )
            slots.append(
                ExpectedPredictionSlot(
                    candidate_policy_id=str(
                        construction_candidate["candidate_policy_id"]
                    ),
                    protocol_id=str(
                        construction_candidate["protocol_id"]
                    ),
                    fold_id=str(fold_ids[stage]),
                    target_scope=tuple(str(value) for value in target_scope),
                    seed_or_aggregate=str(
                        construction_candidate["seed_or_aggregate"]
                    ),
                )
            )
        record = EvaluationBatchRecord(
            evaluation_batch_id=f"{cycle.cycle_id}_{stage.lower()}",
            cycle_id=cycle.cycle_id,
            stage_id=stage,
            expected_prediction_slots=tuple(slots),
            produced_artifact_ids=(),
            terminal_slot_statuses={},
            unavailable_policy_ids=(),
            not_eligible_policy_ids=(),
            batch_status=BatchStatus.CONTRACT_FROZEN,
            batch_sealed_at=None,
            metrics_released_at=None,
        )
        store.create(record)
        batch_records[stage] = record
    store.seal_root_manifest(cycle.cycle_id)
    return CycleInitialization(cycle, parent, batch_records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize Portfolio Cycle 1.")
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--local-artifact-root", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    initialized = initialize_cycle(
        args.blueprint,
        args.gate_calibration,
        output_root=args.output_root,
        data_root=args.data_root,
        local_artifact_root=args.local_artifact_root,
    )
    print(json.dumps(asdict(initialized.cycle), default=str, indent=2))


if __name__ == "__main__":
    main()
