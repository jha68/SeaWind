from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from analyze_gbdt_v91 import pooled_metric_delta, reconstruct_lgb_slot_portfolio
from closeout_gbdt_v91 import (
    build_v91_closeout,
    render_v91_markdown,
    validate_v91_closeout_manifest,
    write_v91_closeout_manifest,
)


AUDIT_CONTRAST = "G1_MOS_MINUS_C5_FOLD_AUDIT"
TARGET = "kpx_group_1"
STAGES = ("F1", "F2", "F3")
KEYS = ("target", "fold_id", "forecast_kst_dtm")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stage(frame: pd.DataFrame) -> str:
    values = frame["fold_id"].astype(str).str.extract(r"(F[123])$", expand=False)
    unique = values.dropna().unique().tolist()
    if len(unique) != 1 or values.isna().any():
        raise ValueError("prediction frame does not contain exactly one F1/F2/F3 stage")
    return str(unique[0])


def _normalize_prediction(frame: pd.DataFrame, expected_stage: str) -> pd.DataFrame:
    required = {*KEYS, "actual", "prediction", "capacity"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"prediction frame is missing columns: {missing}")
    result = frame.loc[:, [*KEYS, "actual", "prediction", "capacity"]].copy()
    result["target"] = result["target"].astype(str)
    result["fold_id"] = result["fold_id"].astype(str)
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if not result["target"].eq(TARGET).all() or _stage(result) != expected_stage:
        raise ValueError("prediction frame target/stage differs from G1 audit contract")
    if result.duplicated(list(KEYS)).any():
        raise ValueError("prediction frame contains duplicate canonical keys")
    numeric = result[["actual", "prediction", "capacity"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (result["capacity"] <= 0).any():
        raise ValueError("prediction frame contains invalid numeric values")
    result.sort_values(list(KEYS), kind="stable", inplace=True)
    result.reset_index(drop=True, inplace=True)
    return result


def reconstruct_g1_portfolio_frame(
    context: pd.DataFrame, component: pd.DataFrame
) -> pd.DataFrame:
    stage = _stage(component)
    raw = _normalize_prediction(component, stage).rename(
        columns={"prediction": "candidate_lgb_prediction"}
    )
    required = {
        *KEYS,
        "actual",
        "capacity",
        "anchor_prediction",
        "incumbent_lgb_prediction",
    }
    missing = sorted(required.difference(context.columns))
    if missing:
        raise ValueError(f"portfolio context is missing columns: {missing}")
    base = context.loc[:, list(required)].copy()
    base["target"] = base["target"].astype(str)
    base["fold_id"] = base["fold_id"].astype(str)
    base["forecast_kst_dtm"] = pd.to_datetime(
        base["forecast_kst_dtm"], errors="raise"
    )
    base = base.loc[
        base["target"].eq(TARGET)
        & base["fold_id"].astype(str).str.endswith(stage)
    ].copy()
    base.sort_values(list(KEYS), kind="stable", inplace=True)
    base.reset_index(drop=True, inplace=True)
    if not base.loc[:, list(KEYS)].equals(raw.loc[:, list(KEYS)]):
        raise ValueError("component and portfolio context canonical keys differ")
    if not np.array_equal(
        base[["actual", "capacity"]].to_numpy(dtype=float),
        raw[["actual", "capacity"]].to_numpy(dtype=float),
    ):
        raise ValueError("component and portfolio context labels differ")
    base["candidate_lgb_prediction"] = raw[
        "candidate_lgb_prediction"
    ].to_numpy(dtype=float)
    result = base.loc[:, [*KEYS, "actual", "capacity"]].copy()
    result["prediction"] = reconstruct_lgb_slot_portfolio(
        base, "candidate_lgb_prediction"
    ).to_numpy(dtype=float)
    return result.loc[:, [*KEYS, "actual", "prediction", "capacity"]]


def build_g1_mos_audit_rows(
    reference_frames: Mapping[str, pd.DataFrame],
    candidate_frames: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    if set(reference_frames) != set(STAGES) or set(candidate_frames) != set(STAGES):
        raise ValueError("G1 MOS audit requires exact F1/F2/F3 frame mappings")
    records: list[dict[str, Any]] = []
    for stage in STAGES:
        before = _normalize_prediction(reference_frames[stage], stage)
        after = _normalize_prediction(candidate_frames[stage], stage)
        if not before.loc[:, list(KEYS)].equals(after.loc[:, list(KEYS)]):
            raise ValueError(f"G1 MOS {stage} canonical keys differ")
        if not np.array_equal(
            before[["actual", "capacity"]].to_numpy(dtype=float),
            after[["actual", "capacity"]].to_numpy(dtype=float),
        ):
            raise ValueError(f"G1 MOS {stage} label/capacity rows differ")
        comparison = before.loc[:, [*KEYS, "actual", "capacity"]].copy()
        comparison["before_prediction"] = before["prediction"].to_numpy(dtype=float)
        comparison["after_prediction"] = after["prediction"].to_numpy(dtype=float)
        records.append(
            {
                "contrast": AUDIT_CONTRAST,
                "scope_type": "target_fold",
                "scope_value": f"{TARGET}:{stage}",
                "external_lgb_source": "C6_FOLD_SAFE_MOS",
                "policy_lineage": "G1_FOLD_SAFE_C6_MINUS_C5_DIAGNOSTIC",
                "all_row_count": int(len(comparison)),
                **pooled_metric_delta(comparison),
            }
        )
    return pd.DataFrame(records)


def classify_g1_mos_audit(rows: pd.DataFrame) -> dict[str, Any]:
    expected = {f"{TARGET}:{stage}" for stage in STAGES}
    if set(rows["scope_value"].astype(str)) != expected or len(rows) != len(STAGES):
        raise ValueError("G1 MOS decision requires exact F1/F2/F3 metric rows")
    positive = rows.loc[
        rows["official_score_delta"].gt(0.0)
        & rows["official_ficr_delta"].gt(0.0),
        "scope_value",
    ].astype(str)
    positive_folds = sorted(value.rsplit(":", 1)[1] for value in positive)
    count = len(positive_folds)
    state = (
        "G1_MOS_TRANSFER_CANDIDATE"
        if count == 3
        else "G1_MOS_TARGET_SCOPED_HOLD"
        if count >= 1
        else "G1_MOS_DO_NOT_TRANSFER"
    )
    return {
        "state": state,
        "selection_eligible": False,
        "evidence_type": "DIAGNOSTIC_POST_V91",
        "fold_positive_rule": {
            "official_score_delta_strict_min": 0.0,
            "official_ficr_delta_strict_min": 0.0,
        },
        "positive_fold_count": count,
        "positive_folds": positive_folds,
        "evaluated_folds": list(STAGES),
        "contrast": AUDIT_CONTRAST,
    }


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def merge_attribution_csv_text(
    original_text: str, metric_rows: pd.DataFrame, columns: list[str]
) -> str:
    lines = original_text.splitlines()
    if not lines or next(csv.reader([lines[0]])) != columns:
        raise ValueError("existing attribution CSV header differs from metric schema")
    kept = [lines[0]]
    for line in lines[1:]:
        if line and next(csv.reader([line]))[0] != AUDIT_CONTRAST:
            kept.append(line)
    additions = metric_rows.loc[:, columns].to_csv(index=False, header=False).splitlines()
    return "\n".join([*kept, *additions]) + "\n"


def _manifest_hashes(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row["logical_role"]): str(row["expected_sha256"])
        for row in payload["artifacts"]
    }


def _verified_upstream_path(
    audit: Mapping[str, Any], expected_hashes: Mapping[str, str], role: str
) -> Path:
    path = Path(audit["artifacts"][role]["selected_path"])
    if not path.is_file() or _sha256(path) != expected_hashes[role]:
        raise ValueError(f"upstream artifact hash mismatch: {role}")
    return path


def _read_generation_prediction(artifact_root: Path, ledger: Mapping[str, Any], stage: str) -> pd.DataFrame:
    matches = [
        row
        for row in ledger["generation_artifacts"]
        if str(row["consumer_fold"]).endswith(stage)
    ]
    if len(matches) != 1:
        raise ValueError(f"diagnostic ledger lacks exactly one {stage} generation artifact")
    path = artifact_root / matches[0]["prediction_path"]
    if not path.is_file() or _sha256(path) != matches[0]["prediction_sha256"]:
        raise ValueError(f"diagnostic prediction hash mismatch: {stage}")
    return pd.read_parquet(path)


def merge_g1_mos_audit(root: Path, artifact_root: Path) -> Mapping[str, Any]:
    root = Path(root).resolve()
    artifact_root = Path(artifact_root).resolve()
    analysis = root / "reports/analysis_runs"
    ledger = json.loads((artifact_root / "diagnostic_ledger.json").read_text(encoding="utf-8"))
    if (
        ledger.get("state") != "DIAGNOSTIC_ONLY"
        or ledger.get("selection_eligible") is not False
        or ledger.get("fit_counts") != {"mos_auxiliary": 20, "generation": 2}
    ):
        raise ValueError("diagnostic ledger differs from frozen 20+2 contract")
    audit = json.loads((analysis / "gbdt_v91_integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("integrity_state") != "PASS":
        raise ValueError("V9.1 upstream integrity audit is not PASS")
    expected_hashes = _manifest_hashes(root / "configs/gbdt_v91_artifact_manifest.json")
    raw_references = {
        stage: pd.read_parquet(
            _verified_upstream_path(audit, expected_hashes, f"c5_{stage.lower()}_g1_prediction")
        )
        for stage in STAGES
    }
    raw_candidates = {
        "F1": _read_generation_prediction(artifact_root, ledger, "F1"),
        "F2": _read_generation_prediction(artifact_root, ledger, "F2"),
        "F3": pd.read_parquet(
            _verified_upstream_path(audit, expected_hashes, "c6_f3_g1_prediction")
        ),
    }
    portfolio_path = _verified_upstream_path(
        audit, expected_hashes, "portfolio_rows"
    )
    portfolio_context = pd.read_parquet(portfolio_path).rename(
        columns={
            "lgb_spatial_l1_mixed_a225_b025_v3_prediction": "incumbent_lgb_prediction"
        }
    )
    references = {
        stage: reconstruct_g1_portfolio_frame(portfolio_context, raw_references[stage])
        for stage in STAGES
    }
    candidates = {
        stage: reconstruct_g1_portfolio_frame(portfolio_context, raw_candidates[stage])
        for stage in STAGES
    }
    metric_rows = build_g1_mos_audit_rows(references, candidates)
    attribution_path = analysis / "gbdt_v91_attribution_metrics.csv"
    attribution_text = attribution_path.read_text(encoding="utf-8")
    attribution = pd.read_csv(attribution_path)
    f3_existing = attribution.loc[
        attribution["contrast"].eq("C6_MINUS_C5")
        & attribution["scope_type"].eq("target_fold")
        & attribution["scope_value"].eq(f"{TARGET}:F3")
    ]
    f3_new = metric_rows.loc[metric_rows["scope_value"].eq(f"{TARGET}:F3")]
    if len(f3_existing) != 1 or len(f3_new) != 1:
        raise ValueError("F3 parity rows are not unique")
    metric_columns = [
        "all_row_count",
        "before_official_score",
        "after_official_score",
        "official_score_delta",
        "before_official_one_minus_nmae",
        "after_official_one_minus_nmae",
        "official_one_minus_nmae_delta",
        "before_official_ficr",
        "after_official_ficr",
        "official_ficr_delta",
        "official_eval_rows",
        "prediction_volume_ratio",
        "clipping_count_before",
        "clipping_count_after",
    ]
    if not np.allclose(
        f3_existing.iloc[0][metric_columns].to_numpy(dtype=float),
        f3_new.iloc[0][metric_columns].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("G1 F3 MOS audit does not reproduce existing C6-minus-C5 evidence")
    if set(metric_rows.columns) != set(attribution.columns):
        raise ValueError("G1 MOS rows differ from existing attribution schema")
    merged = pd.concat(
        [attribution.loc[~attribution["contrast"].eq(AUDIT_CONTRAST)], metric_rows],
        ignore_index=True,
    ).loc[:, attribution.columns]
    decision_path = analysis / "gbdt_v91_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    original_screen = json.dumps(decision["screen"], sort_keys=True)
    decision["g1_mos_fold_audit"] = classify_g1_mos_audit(metric_rows)
    if json.dumps(decision["screen"], sort_keys=True) != original_screen:
        raise ValueError("diagnostic audit changed the primary V9.1 selection")
    _atomic_text(
        attribution_path,
        merge_attribution_csv_text(
            attribution_text, metric_rows, list(attribution.columns)
        ),
    )
    _atomic_text(
        decision_path,
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n",
    )

    migration_path = analysis / "gbdt_v91_ficr_migration.csv"
    conditions_path = analysis / "gbdt_v91_condition_slices.csv"
    composition_path = analysis / "gbdt_v91_composition_metrics.csv"
    sensitivity_path = analysis / "gbdt_v91_sensitivity_metrics.csv"
    report_path = root / "reports/gbdt_v91_composition_repair_report_ko.md"
    closeout_path = analysis / "gbdt_v91_closeout.md"
    closeout = build_v91_closeout(
        audit,
        merged,
        pd.read_csv(migration_path),
        pd.read_csv(conditions_path),
        pd.read_csv(composition_path),
        pd.read_csv(sensitivity_path),
        decision,
    )
    render_v91_markdown(closeout, report_path, detailed=True)
    render_v91_markdown(closeout, closeout_path, detailed=False)
    manifest_path = analysis / "gbdt_v91_closeout_manifest.json"
    sidecar_path = analysis / "gbdt_v91_closeout_manifest.sha256"
    write_v91_closeout_manifest(
        root=root,
        artifact_paths=[
            analysis / "gbdt_v91_integrity_audit.json",
            attribution_path,
            migration_path,
            conditions_path,
            composition_path,
            sensitivity_path,
            decision_path,
            report_path,
            closeout_path,
        ],
        manifest_path=manifest_path,
        sidecar_path=sidecar_path,
        states={
            "predictive_state": str(closeout["predictive_state"]),
            "operational_state": str(closeout["operational_state"]),
            "provenance_state": str(closeout["provenance_state"]),
        },
    )
    validate_v91_closeout_manifest(manifest_path, sidecar_path, root=root)
    return decision["g1_mos_fold_audit"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge G1 MOS fold audit into V9.1")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    args = parser.parse_args()
    result = merge_g1_mos_audit(args.root, args.artifact_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
