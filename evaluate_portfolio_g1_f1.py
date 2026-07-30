from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from seawind_portfolio.context import join_for_evaluation
from seawind_portfolio.g1_evaluation import g1_f1_period_masks
from seawind_portfolio.grafting import GraftEvidence, select_g1_survivor
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json, canonical_json_bytes
from seawind_portfolio.scoring import score_official


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Release G1 F1 graft metrics after the stage batch seal."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--batch-contract", type=Path, required=True)
    parser.add_argument("--authorized-context", type=Path, required=True)
    parser.add_argument("--restricted-labels", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    return parser.parse_args()


def _delta(candidate: object, parent: object) -> dict[str, float]:
    return {
        "total_delta": candidate.official_total - parent.official_total,
        "one_minus_nmae_delta": (
            candidate.official_one_minus_nmae
            - parent.official_one_minus_nmae
        ),
        "ficr_delta": candidate.official_ficr - parent.official_ficr,
    }


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _period_day_sets(parent: pd.DataFrame) -> tuple[set[str], set[str]]:
    g1 = parent.loc[parent["target"].eq("kpx_group_1")].copy()
    screen, discovery = g1_f1_period_masks(g1)
    shifted = (
        pd.to_datetime(g1["forecast_kst_dtm"], errors="raise")
        - pd.Timedelta(hours=1)
    )
    day_id = shifted.dt.strftime("%Y-%m-%d")
    return set(day_id.loc[screen]), set(day_id.loc[discovery])


def _period(frame: pd.DataFrame, days: set[str]) -> pd.DataFrame:
    timestamp = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
    day_id = (timestamp - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d")
    return frame.loc[day_id.isin(days)].copy()


def _released_record(
    batch: dict[str, object],
    released_at: str,
) -> dict[str, object]:
    if batch.get("batch_status") != "BATCH_SEALED":
        raise ValueError("only a sealed G1 batch can release metrics")
    released = copy.deepcopy(batch)
    released["batch_status"] = "METRICS_RELEASED"
    released["metrics_released_at"] = released_at
    return released


def main() -> None:
    args = parse_args()
    contract = json.loads(args.batch_contract.read_text(encoding="utf-8"))
    batch = contract["batch_record"]
    if batch["batch_status"] != "BATCH_SEALED":
        raise RuntimeError("G1 metrics require a complete sealed batch")
    if contract.get("contains_labels") is not False:
        raise ValueError("sealed G1 prediction contract contains labels")
    for role, expected_hash in contract["artifact_hashes"].items():
        if file_sha256(Path(contract["artifact_paths"][role])) != expected_hash:
            raise ValueError(f"sealed G1 F1 artifact hash changed: {role}")

    calibration_payload = json.loads(
        args.gate_calibration.read_text(encoding="utf-8")
    )
    if not calibration_payload.get("sealed", False):
        raise ValueError("G1 evaluator requires sealed gate calibration")
    calibration = SimpleNamespace(**calibration_payload)
    context = pd.read_parquet(args.authorized_context)
    labels = pd.read_parquet(args.restricted_labels)
    evaluated = {
        role: join_for_evaluation(
            pd.read_parquet(path),
            context,
            labels,
        )
        for role, path in contract["artifact_paths"].items()
    }
    parent = evaluated["P0"]
    screen_days, discovery_days = _period_day_sets(parent)
    parent_screen = _period(parent, screen_days)
    parent_discovery = _period(parent, discovery_days)
    if parent_screen.empty or parent_discovery.empty:
        raise ValueError("G1 F1 screen/discovery period is empty")
    parent_screen_metrics = score_official(parent_screen)
    parent_discovery_metrics = score_official(parent_discovery)
    parent_g1_discovery = parent_discovery.loc[
        parent_discovery["target"].eq("kpx_group_1")
    ].copy()
    parent_g1_metrics = score_official(parent_g1_discovery)

    provider_priority = {
        provider_id: index
        for index, provider_id in enumerate(
            contract["provider_priority"],
            start=1,
        )
    }
    metrics: dict[str, object] = {}
    evidence: list[GraftEvidence] = []
    for policy_id, candidate in evaluated.items():
        if policy_id == "P0":
            continue
        slot = next(
            item
            for item in batch["expected_prediction_slots"]
            if item["candidate_policy_id"] == policy_id
        )
        provider_id = policy_id.removeprefix("P1_").split("_w", 1)[0]
        weight = int(policy_id.rsplit("_w", 1)[1].split("_", 1)[0]) / 100.0
        candidate_screen = _period(candidate, screen_days)
        candidate_discovery = _period(candidate, discovery_days)
        candidate_g1 = candidate_discovery.loc[
            candidate_discovery["target"].eq("kpx_group_1")
        ].copy()
        screen_candidate_metrics = score_official(candidate_screen)
        discovery_candidate_metrics = score_official(candidate_discovery)
        candidate_g1_metrics = score_official(candidate_g1)
        screen_delta = _delta(
            screen_candidate_metrics,
            parent_screen_metrics,
        )
        portfolio_delta = _delta(
            discovery_candidate_metrics,
            parent_discovery_metrics,
        )
        g1_delta = _delta(candidate_g1_metrics, parent_g1_metrics)

        official = candidate_g1["is_official"].astype(bool).to_numpy()
        candidate_prediction = candidate_g1["final_prediction"].to_numpy(
            dtype=np.float64
        )[official]
        parent_prediction = parent_g1_discovery["final_prediction"].to_numpy(
            dtype=np.float64
        )[official]
        actual = candidate_g1["actual"].to_numpy(dtype=np.float64)[official]
        prediction_correlation = _correlation(
            candidate_prediction,
            parent_prediction,
        )
        residual_correlation = _correlation(
            actual - candidate_prediction,
            actual - parent_prediction,
        )
        total_parent_volume = float(
            parent_g1_discovery["final_prediction"].sum()
        )
        volume_delta = float(
            (
                candidate_g1["final_prediction"].sum()
                - total_parent_volume
            )
            / total_parent_volume
        )
        screen_guard = (
            screen_delta["total_delta"]
            >= -float(calibration.material_regression_limit)
        )
        volume_reject_guard = (
            abs(volume_delta)
            <= float(calibration.specialist_volume_reject_limit)
        )
        hard_guard = screen_guard and volume_reject_guard
        evidence.append(
            GraftEvidence(
                provider_id=provider_id,
                weight=weight,
                stage_id="F1",
                portfolio_total_delta=float(portfolio_delta["total_delta"]),
                g1_total_delta=float(g1_delta["total_delta"]),
                ficr_delta=float(g1_delta["ficr_delta"]),
                hard_cohort_guard_pass=hard_guard,
                provider_priority=provider_priority[provider_id],
            )
        )
        correction = candidate_g1["effective_correction"].to_numpy(
            dtype=np.float64
        )
        metrics[policy_id] = {
            "slot": slot,
            "provider_id": provider_id,
            "weight": weight,
            "screen": {
                "candidate": asdict(screen_candidate_metrics),
                "parent": asdict(parent_screen_metrics),
                **screen_delta,
                "material_regression_guard_pass": screen_guard,
            },
            "discovery_portfolio": {
                "candidate": asdict(discovery_candidate_metrics),
                "parent": asdict(parent_discovery_metrics),
                **portfolio_delta,
            },
            "discovery_g1": {
                "candidate": asdict(candidate_g1_metrics),
                "parent": asdict(parent_g1_metrics),
                **g1_delta,
            },
            "diversity": {
                "prediction_correlation": prediction_correlation,
                "residual_correlation_official_rows": residual_correlation,
                "mean_absolute_effective_correction_mw": float(
                    np.mean(np.abs(correction))
                ),
                "correction_sign_positive_rate": float(
                    np.mean(correction > 0.0)
                ),
                "parent_internal_tabm_comparison": (
                    "PARENT_INTERNAL_COMPONENT_UNAVAILABLE"
                ),
            },
            "volume": {
                "g1_all_prediction_rows_delta": volume_delta,
                "automatic_promotion_limit": float(
                    calibration.specialist_volume_auto_limit
                ),
                "reject_limit": float(
                    calibration.specialist_volume_reject_limit
                ),
                "reject_guard_pass": volume_reject_guard,
            },
            "hard_guard_pass": hard_guard,
        }

    selection = select_g1_survivor(tuple(evidence), calibration)
    released_at = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    released_path = (
        args.cycle_root
        / "g1_graft"
        / "contracts"
        / "f1_batch_released.json"
    )
    atomic_write_json(
        released_path,
        {
            "batch_record": _released_record(batch, released_at),
            "sealed_batch_contract_sha256": file_sha256(
                args.batch_contract
            ),
        },
    )
    report = {
        "stage_id": "F1",
        "batch_id": batch["evaluation_batch_id"],
        "batch_status_before_release": batch["batch_status"],
        "screen_contract": "FIRST_30_COMPLETE_G1_F1_OPERATIONAL_DAYS",
        "discovery_contract": "REMAINING_COMPLETE_G1_F1_OPERATIONAL_DAYS",
        "comparison_policy": "FROZEN_CYCLE_PARENT",
        "metrics": metrics,
        "selection": asdict(selection),
        "minimum_material_gain": float(calibration.minimum_material_gain),
        "material_regression_limit": float(
            calibration.material_regression_limit
        ),
        "artifact_hashes": contract["artifact_hashes"],
        "authorized_context_sha256": file_sha256(args.authorized_context),
        "restricted_labels_sha256": file_sha256(args.restricted_labels),
        "batch_contract_sha256": file_sha256(args.batch_contract),
        "released_batch_record_sha256": file_sha256(released_path),
        "metrics_released": True,
    }
    output = (
        args.cycle_root
        / "metrics"
        / "released"
        / "g1_graft_f1_discovery.json"
    )
    atomic_write_json(output, report)
    if selection.provider_id is not None and selection.weight is not None:
        selected_id = (
            f"P1_{selection.provider_id}_"
            f"w{int(round(selection.weight * 100)):02d}_candidate"
        )
        policy = {
            "candidate_policy_id": "P1_candidate",
            "candidate_policy_hash": (
                __import__("hashlib")
                .sha256(
                    canonical_json_bytes(
                        {
                            "selected_artifact_hash": contract[
                                "artifact_hashes"
                            ][selected_id],
                            "provider_id": selection.provider_id,
                            "weight": selection.weight,
                            "parent_policy_id": contract[
                                "frozen_parent_policy_id"
                            ],
                        }
                    )
                )
                .hexdigest()
            ),
            "hypothesis_id": "T1_G1_DIVERSITY_GRAFT",
            "lineage_id": "ARTIFACT_INDEPENDENT_G1_DIVERSITY_GRAFT",
            "provider_id": selection.provider_id,
            "weight": selection.weight,
            "target_scope": ["kpx_group_1"],
            "parent_policy_id": contract["frozen_parent_policy_id"],
            "component_artifact_ids": [selected_id],
            "comparison_policy_id": contract["frozen_parent_policy_id"],
            "source_metric_artifact_sha256": file_sha256(output),
            "status": selection.status,
        }
        atomic_write_json(
            args.cycle_root
            / "g1_graft"
            / "contracts"
            / "f1_selection_contract.json",
            policy,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
