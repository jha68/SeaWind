from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import FROZEN_V5_CONSTANTS
from regime_context_gbdt_v5 import validate_inference_columns
from report_results import write_strict_json


ACTUAL_CLOSURES: tuple[dict[str, Any], ...] = (
    {
        "hypothesis_id": "G2_LGB_GLOBAL_REMOVAL_CURRENT_V3_BLEND",
        "status": "CLOSED_BY_ACTUAL",
        "target_scope": "kpx_group_2",
        "actual_scope": "current V3 G2 blend; LGB Mixed 50% global removal",
        "incumbent": "LGB Mixed 50%",
        "reopening_rule": "inference-safe conditional regime weighting only",
    },
    {
        "hypothesis_id": "G2_CAT_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT25",
        "status": "CLOSED_BY_ACTUAL_NO_MATERIAL",
        "target_scope": "kpx_group_2",
        "actual_scope": "CatBoost current backbone at 25% component weight",
        "incumbent": "A2.25",
        "reopening_rule": "new backbone/objective/weighting mechanism lineage only",
    },
    {
        "hypothesis_id": "G3_XGB_GLOBAL_ALPHA_CURRENT_BACKBONE_WEIGHT35",
        "status": "CLOSED_BY_ACTUAL_NO_MATERIAL",
        "target_scope": "kpx_group_3",
        "actual_scope": "XGBoost current backbone at 35% component weight",
        "incumbent": "A2.75",
        "reopening_rule": "new regime-specific mechanism or backbone lineage only",
    },
)

BRANCH_REQUIRED_FIELDS = {
    "branch_id",
    "target_scope",
    "audit_cohorts",
    "label_rule",
    "correction_direction",
    "feature_allowlist",
    "cap_grid",
    "primary_metric",
    "correction_budgets",
    "score_guards",
    "migration_guard",
    "distribution_guards",
    "cheap_policy_result",
    "authorized_complexity",
    "actual_status",
    "actual_scope",
    "reopening_rule",
    "evidence_sha256",
}


def _canonical_sha(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decide_complexity(
    oracle_gain: float,
    cheap_gain: float,
    guards_pass: bool,
    detector_status: str,
) -> str:
    if oracle_gain < FROZEN_V5_CONSTANTS["minimum_material_oracle_gain"]:
        return "closed"
    capture = cheap_gain / oracle_gain if oracle_gain > 0 else 0.0
    if (
        guards_pass
        and cheap_gain >= FROZEN_V5_CONSTANTS["ficr_material_gain"]
        and capture >= 0.80
    ):
        return "cheap_only"
    if (
        guards_pass
        and oracle_gain - cheap_gain >= FROZEN_V5_CONSTANTS["ficr_material_gain"]
        and detector_status == "strong_pass"
    ):
        return "complex_allowed"
    return "closed"


def hypothesis_allowed(candidate: Mapping[str, object]) -> bool:
    target = str(candidate.get("target_scope", ""))
    mechanism = str(candidate.get("mechanism_family", ""))
    component = str(candidate.get("component", "")).lower()
    if target == "kpx_group_2" and mechanism == "family_removal" and "lgb" in component:
        return False
    if target == "kpx_group_2" and mechanism == "global_alpha" and "cat" in component:
        return False
    if target == "kpx_group_3" and mechanism == "global_alpha" and "xgb" in component:
        return False
    if mechanism in {"boundary_risk", "event_expert", "conditional_regime_weighting"}:
        return bool(candidate.get("inference_safe"))
    return True


def _base_branch(
    *,
    branch_id: str,
    target: str,
    label_rule: str,
    direction: str,
    features: list[str],
    caps: list[float],
    cheap_result: Mapping[str, object],
    authorized: str,
    evidence: Any,
) -> dict[str, Any]:
    validate_inference_columns(features)
    return {
        "branch_id": branch_id,
        "target_scope": target,
        "audit_cohorts": ["all_official", "peak_hard_cohorts"],
        "label_rule": label_rule,
        "correction_direction": direction,
        "feature_allowlist": features,
        "cap_grid": caps,
        "primary_metric": "official_total_score_with_ficr_migration_guard",
        "correction_budgets": [0.05, 0.10],
        "score_guards": {
            key: FROZEN_V5_CONSTANTS[key]
            for key in (
                "robust_score_tolerance",
                "mean_score_material_gain",
                "ficr_material_gain",
                "worst_target_score_tolerance",
                "worst_hard_cohort_score_tolerance",
            )
        },
        "migration_guard": "actual_weighted_migration_net > 0",
        "distribution_guards": {
            "volume_warn": FROZEN_V5_CONSTANTS["prediction_volume_warning_fraction"],
            "volume_block": FROZEN_V5_CONSTANTS["prediction_volume_block_fraction"],
            "gate_coverage_shift": "WARN/BLOCK OR rule from V5 metric contract",
        },
        "cheap_policy_result": dict(cheap_result),
        "authorized_complexity": authorized,
        "actual_status": "NOT_APPLICABLE",
        "actual_scope": None,
        "reopening_rule": None,
        "evidence_sha256": _canonical_sha(evidence),
    }


def _closure_branch(closure: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "branch_id": closure["hypothesis_id"],
        "target_scope": closure["target_scope"],
        "audit_cohorts": ["public_actual_target_only_contrast"],
        "label_rule": "actual public contrast",
        "correction_direction": "closed_scope",
        "feature_allowlist": [],
        "cap_grid": [],
        "primary_metric": "public_total_and_components",
        "correction_budgets": [],
        "score_guards": {},
        "migration_guard": "not_applicable",
        "distribution_guards": {},
        "cheap_policy_result": {},
        "authorized_complexity": "closed",
        "actual_status": closure["status"],
        "actual_scope": closure["actual_scope"],
        "reopening_rule": closure["reopening_rule"],
        "evidence_sha256": _canonical_sha(closure),
    }


def build_freeze(analysis_dir: Path) -> dict[str, Any]:
    analysis_dir = Path(analysis_dir)
    detector_path = analysis_dir / "gbdt_v5_detector_operating_points.csv"
    cheap_path = analysis_dir / "gbdt_v5_cheap_policy_bounds.csv"
    high_wind_path = analysis_dir / "gbdt_v5_high_wind_proxy.csv"
    event_path = analysis_dir / "gbdt_v5_event_detectability.csv"
    temporal_path = analysis_dir / "gbdt_v5_temporal_transfer.csv"
    source_paths = (detector_path, cheap_path, high_wind_path, event_path, temporal_path)
    for path in source_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    detector = pd.read_csv(detector_path)
    cheap = pd.read_csv(cheap_path)
    high_wind = pd.read_csv(high_wind_path)
    event = pd.read_csv(event_path)
    branches: list[dict[str, Any]] = []

    for branch_id, group in detector.groupby("branch_id", sort=True):
        first = group.iloc[0]
        target = str(first["target"])
        branch_type = str(first["branch_type"])
        features = [value for value in str(first["feature_columns"]).split("|") if value]
        detector_status = str(first["gate_status"])
        cap = float(first["cap_fraction"])
        direction = str(first["direction"])
        cheap_result: dict[str, object] = {"detector_status": detector_status}
        oracle_gain = 0.0
        cheap_gain = 0.0
        guards_pass = True
        if branch_type == "boundary_risk":
            matching = cheap.loc[(cheap["target"] == target) & np.isclose(cheap["cap_fraction"], cap)]
            if len(matching):
                oracle_gain = float(matching["oracle_gain_under_cap"].max())
                alternatives = matching.loc[matching["policy_level"].isin(["constant", "linear"])]
                if len(alternatives):
                    best = alternatives.sort_values("official_ficr_gain", ascending=False).iloc[0]
                    cheap_gain = float(best["cross_fitted_feasible_gain"])
                    guards_pass = bool(best["guard_pass"])
                    cheap_result.update(
                        {
                            "selected_policy_level": str(best["policy_level"]),
                            "cross_fitted_feasible_gain": cheap_gain,
                            "oracle_gain_under_cap": oracle_gain,
                            "capture_ratio": cheap_gain / oracle_gain if oracle_gain > 0 else 0.0,
                            "guard_pass": guards_pass,
                        }
                    )
            authorized = decide_complexity(oracle_gain, cheap_gain, guards_pass, detector_status)
            label_rule = f"recoverable_failure_under_cap_{cap:.2f}_{direction}"
            caps = [cap]
        else:
            authorized = "complex_allowed" if detector_status == "strong_pass" else "closed"
            label_rule = "outer-training residual state; fixed threshold contract"
            caps = []
        branches.append(
            _base_branch(
                branch_id=str(branch_id),
                target=target,
                label_rule=label_rule,
                direction=direction,
                features=features,
                caps=caps,
                cheap_result=cheap_result,
                authorized=authorized,
                evidence=group.to_dict("records"),
            )
        )

    if len(event):
        features = [value for value in str(event.iloc[0]["feature_columns"]).split("|") if value]
        status = "strong_pass" if event["gate_status"].eq("strong_pass").all() else "exploratory_only"
        branches.append(
            _base_branch(
                branch_id="g2_event_consensus",
                target="kpx_group_2",
                label_rule="outer-training eligible day plus 2-of-3 family/cluster consensus",
                direction="conditional",
                features=features,
                caps=[0.01, 0.02, 0.03],
                cheap_result={"detector_status": status},
                authorized="complex_allowed" if status == "strong_pass" else "closed",
                evidence=event.to_dict("records"),
            )
        )

    for target, group in high_wind.groupby("target", sort=True):
        features = [value for value in str(group.iloc[0]["feature_columns"]).split("|") if value]
        branches.append(
            _base_branch(
                branch_id=f"high_wind_proxy_{target[-1]}",
                target=str(target),
                label_rule="SCADA high-wind teacher label; NWP-only proxy detector",
                direction="diagnostic_only",
                features=features,
                caps=[],
                cheap_result={"detector_status": str(group.iloc[0]["gate_status"])},
                authorized="diagnostic_only",
                evidence=group.to_dict("records"),
            )
        )

    branches.extend(_closure_branch(closure) for closure in ACTUAL_CLOSURES)
    source_hashes = {path.name: _file_sha(path) for path in source_paths}
    artifact: dict[str, Any] = {
        "freeze_version": "gbdt-v5-r3-phase2",
        "catalog_version": "v5-r3-phase2",
        "status": "frozen",
        "actual_closures": list(ACTUAL_CLOSURES),
        "source_evidence_sha256": source_hashes,
        "branches": branches,
        "summary": {
            "branch_count": len(branches),
            "complex_allowed": sum(branch["authorized_complexity"] == "complex_allowed" for branch in branches),
            "cheap_only": sum(branch["authorized_complexity"] == "cheap_only" for branch in branches),
            "closed": sum(branch["authorized_complexity"] == "closed" for branch in branches),
            "diagnostic_only": sum(branch["authorized_complexity"] == "diagnostic_only" for branch in branches),
        },
    }
    artifact["freeze_sha256"] = _canonical_sha(artifact)
    return artifact


def validate_freeze_artifact(artifact: Mapping[str, Any]) -> None:
    if artifact.get("status") != "frozen":
        raise ValueError("Freeze artifact status must be frozen")
    branches = artifact.get("branches")
    if not isinstance(branches, list) or not branches:
        raise ValueError("Freeze artifact requires branches")
    for branch in branches:
        missing = BRANCH_REQUIRED_FIELDS.difference(branch)
        if missing:
            raise ValueError(f"Freeze branch is missing fields: {sorted(missing)}")
        validate_inference_columns(branch["feature_allowlist"])
    expected = dict(artifact)
    supplied_hash = expected.pop("freeze_sha256", None)
    if supplied_hash != _canonical_sha(expected):
        raise ValueError("Freeze artifact self hash mismatch")
    actual = {record["hypothesis_id"]: record["status"] for record in artifact.get("actual_closures", [])}
    expected_actual = {record["hypothesis_id"]: record["status"] for record in ACTUAL_CLOSURES}
    if actual != expected_actual:
        raise ValueError("Actual closure contract mismatch")


def assert_freeze_immutable(original: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
    if original.get("catalog_version") != candidate.get("catalog_version"):
        if candidate.get("status") != "exploratory":
            raise ValueError("New catalog versions must be exploratory")
        return
    if _canonical_sha(original.get("branches")) != _canonical_sha(candidate.get("branches")):
        raise ValueError("Frozen branch contract is immutable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze evidence-backed GBDT V5 Phase 2 hypotheses")
    parser.add_argument("--analysis-dir", type=Path, default=Path("reports/analysis_runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/analysis_runs/gbdt_v5_hypothesis_freeze.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = build_freeze(args.analysis_dir)
    validate_freeze_artifact(artifact)
    write_strict_json(args.output, artifact)
    print(json.dumps(artifact["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
