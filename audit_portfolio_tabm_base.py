from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.jsonio import atomic_write_json
from seawind_portfolio.tabm_base_stability import matched_cutoff_replay

FORBIDDEN_PREDICTION_COLUMNS = {
    "actual",
    "actual_cf",
    "is_official",
    "residual",
    "abs_error",
    "error_rate",
}


def _strict_chronology(
    labels_path: Path,
    manifest_path: Path,
) -> dict[str, object]:
    labels = pd.read_parquet(labels_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = pd.to_datetime(
        labels["forecast_kst_dtm"], errors="raise"
    )
    cutoff = pd.Timestamp(str(manifest["cutoff"]))
    passed = bool(timestamps.max() < cutoff)
    return {
        "label_manifest_sha256": file_sha256(manifest_path),
        "label_file_sha256": file_sha256(labels_path),
        "row_count": len(labels),
        "maximum_label_timestamp": timestamps.max().isoformat(),
        "cutoff": cutoff.isoformat(),
        "strictly_prior": passed,
    }


def build_audit(
    *,
    cycle_root: Path,
    f2_run_root: Path,
    f3_run_root: Path,
    dual_run_root: Path,
) -> dict[str, object]:
    cycle_root = Path(cycle_root)
    f2 = pd.read_parquet(
        cycle_root / "predictions" / "sealed" / "tabm_f2_seed42.parquet"
    )
    f3 = pd.read_parquet(
        cycle_root / "predictions" / "sealed" / "tabm_f3_seed42.parquet"
    )
    dual = pd.concat(
        [
            pd.read_parquet(
                cycle_root
                / "predictions"
                / "sealed"
                / "tabm_canonical_stability.parquet"
            ),
            pd.read_parquet(
                cycle_root
                / "predictions"
                / "sealed"
                / "tabm_recent_stability.parquet"
            ),
        ],
        ignore_index=True,
    )
    prediction_schema_pass = not FORBIDDEN_PREDICTION_COLUMNS.intersection(
        set(f2) | set(f3) | set(dual)
    )
    replay = {
        "F2_vs_C1": matched_cutoff_replay(
            f2, dual, fold_id="C1"
        ),
        "F3_vs_C3": matched_cutoff_replay(
            f3, dual, fold_id="C3"
        ),
    }
    nested_chronology = {}
    for stage_id in ("f2", "f3"):
        root = cycle_root / "training_labels" / "authorized"
        nested_chronology[stage_id.upper()] = _strict_chronology(
            root / f"tabm_{stage_id}_training.parquet",
            root / f"tabm_{stage_id}_label_access_manifest.json",
        )
    dual_contract_path = (
        cycle_root / "contracts" / "tabm_dual_execution_contract.json"
    )
    dual_contract = json.loads(
        dual_contract_path.read_text(encoding="utf-8")
    )
    dual_chronology = {}
    for raw in dual_contract["windows"]:
        key = f"{raw['protocol_id']}/{raw['fold_id']}"
        dual_chronology[key] = _strict_chronology(
            Path(str(raw["training_labels_path"])),
            Path(str(raw["label_access_manifest_path"])),
        )
    f2_metrics_path = (
        cycle_root
        / "metrics"
        / "released"
        / "tabm_f2_confirmation.json"
    )
    f3_metrics_path = (
        cycle_root
        / "metrics"
        / "released"
        / "tabm_f3_confirmation.json"
    )
    dual_metrics_path = (
        cycle_root
        / "metrics"
        / "released"
        / "tabm_dual_stability.json"
    )
    reports = {
        "F2": json.loads(f2_metrics_path.read_text(encoding="utf-8")),
        "F3": json.loads(f3_metrics_path.read_text(encoding="utf-8")),
        "DUAL": json.loads(dual_metrics_path.read_text(encoding="utf-8")),
    }
    identity_pass = all(
        reports[stage]["identity"]["exact"] is True
        for stage in ("F2", "F3")
    ) and all(
        reports["DUAL"]["protocols"][protocol]["identity"]["exact"] is True
        for protocol in ("canonical", "recent")
    )
    migration_differences = {
        "F2": reports["F2"]["ficr_migration_parity"][
            "absolute_difference"
        ],
        "F3": reports["F3"]["ficr_migration_parity"][
            "absolute_difference"
        ],
        "canonical": reports["DUAL"]["protocols"]["canonical"][
            "ficr_migration_parity"
        ]["absolute_difference"],
        "recent": reports["DUAL"]["protocols"]["recent"][
            "ficr_migration_parity"
        ]["absolute_difference"],
    }
    numeric_tolerance = 2e-13
    run_roots = {
        "F2": Path(f2_run_root),
        "F3": Path(f3_run_root),
        "DUAL": Path(dual_run_root),
    }
    run_hash_parity = {}
    for stage, root in run_roots.items():
        summary_path = root / "outputs" / "summary.json"
        prediction_path = root / "outputs" / "predictions.parquet"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        declared = (
            summary["prediction_sha256"]
            if stage == "DUAL"
            else summary["files"]["predictions.parquet"]
        )
        run_hash_parity[stage] = {
            "summary_sha256": file_sha256(summary_path),
            "prediction_sha256": file_sha256(prediction_path),
            "declared_prediction_sha256": declared,
            "passed": file_sha256(prediction_path) == declared,
        }
    checks = {
        "prediction_schema_label_free": prediction_schema_pass,
        "identity_exact": identity_pass,
        "matched_cutoff_replay": all(
            item["passed"] for item in replay.values()
        ),
        "chronology": all(
            item["strictly_prior"]
            for item in (
                *nested_chronology.values(),
                *dual_chronology.values(),
            )
        ),
        "migration_parity": all(
            float(value) <= numeric_tolerance
            for value in migration_differences.values()
        ),
        "run_hash_parity": all(
            item["passed"] for item in run_hash_parity.values()
        ),
    }
    return {
        "audit_id": "CYCLE_005_TABM_BASE_INDEPENDENT_AUDIT_V1",
        "cycle_id": "cycle_005",
        "candidate_policy_id": "P1_tabm_base_8f30444b9343",
        "frozen_policy_hash": (
            "cd30cb25b9f964061d67491c103f6f2943bca90c4861b069cf9cc5414ee3e971"
        ),
        "replay_contract": {
            "mode": "TOLERANCE_REPLAY_SAME_ENVIRONMENT_MATCHED_CUTOFF",
            "prediction_atol": 1e-10,
            "prediction_rtol": 0.0,
            "matched_training_cutoffs": {
                "F2": "canonical/C1",
                "F3": "canonical/C3",
            },
            "full_window_replay": False,
        },
        "matched_cutoff_replay": replay,
        "nested_chronology": nested_chronology,
        "dual_chronology": dual_chronology,
        "migration_absolute_differences": migration_differences,
        "numeric_score_tolerance": numeric_tolerance,
        "run_hash_parity": run_hash_parity,
        "source_metric_hashes": {
            "F2": file_sha256(f2_metrics_path),
            "F3": file_sha256(f3_metrics_path),
            "DUAL": file_sha256(dual_metrics_path),
        },
        "source_dual_contract_sha256": file_sha256(dual_contract_path),
        "checks": checks,
        "passed": all(checks.values()),
        "leaderboard_evidence_used": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Cycle 5 TabM nested and dual artifacts."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--f2-run-root", type=Path, required=True)
    parser.add_argument("--f3-run-root", type=Path, required=True)
    parser.add_argument("--dual-run-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_audit(
        cycle_root=args.cycle_root,
        f2_run_root=args.f2_run_root,
        f3_run_root=args.f3_run_root,
        dual_run_root=args.dual_run_root,
    )
    output_path = (
        args.cycle_root
        / "audits"
        / "tabm_independent_audit.json"
    )
    atomic_write_json(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
