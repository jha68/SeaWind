from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from gbdt_v91 import assert_zero_fit_module


def _one(
    rows: pd.DataFrame, *, contrast: str | None = None, candidate: str | None = None,
    scope_type: str, scope_value: str, baseline: str | None = None
) -> pd.Series:
    mask = rows["scope_type"].eq(scope_type) & rows["scope_value"].eq(scope_value)
    if contrast is not None:
        mask &= rows["contrast"].eq(contrast)
    if candidate is not None:
        mask &= rows["candidate_id"].eq(candidate)
    if baseline is not None:
        mask &= rows["comparison_baseline"].eq(baseline)
    selected = rows.loc[mask]
    if len(selected) != 1:
        raise ValueError("closeout expected exactly one source row")
    return selected.iloc[0]


def _delta_record(row: pd.Series) -> dict[str, float]:
    return {
        "official_score_delta": float(row["official_score_delta"]),
        "official_one_minus_nmae_delta": float(
            row["official_one_minus_nmae_delta"]
        ),
        "official_ficr_delta": float(row["official_ficr_delta"]),
        "prediction_volume_ratio": float(row["prediction_volume_ratio"]),
    }


def build_v91_closeout(
    audit: Mapping[str, Any],
    attribution: pd.DataFrame,
    migration: pd.DataFrame,
    conditions: pd.DataFrame,
    composition: pd.DataFrame,
    sensitivity: pd.DataFrame,
    decision: Mapping[str, Any],
) -> dict[str, Any]:
    if audit.get("integrity_state") != "PASS":
        raise ValueError("V9.1 integrity evidence is not PASS")
    if set(composition["candidate_id"].astype(str)) != {"P0", "P1", "P2", "P3"}:
        raise ValueError("V9.1 closeout requires exactly P0-P3")
    if decision.get("operational_state") != "PASS_ZERO_FIT_BUDGET":
        raise ValueError("V9.1 closeout requires zero-fit budget PASS")
    axes = dict(decision["decision_axes"])
    selected = decision["screen"]["selected_primary_candidate"]

    attribution_summary = {
        contrast: _delta_record(
            _one(
                attribution,
                contrast=contrast,
                scope_type="all",
                scope_value="all",
            )
        )
        for contrast in (
            "C5_MINUS_V3",
            "C6_MINUS_C5",
            "PREQUENTIAL_MINUS_V3",
        )
    }
    c5_target_fold = attribution.loc[
        attribution["contrast"].eq("C5_MINUS_V3")
        & attribution["scope_type"].eq("target_fold")
    ].copy()
    c5_target_fold.sort_values("scope_value", inplace=True)
    target_fold_summary = [
        {
            "scope_value": str(row["scope_value"]),
            **_delta_record(row),
        }
        for _, row in c5_target_fold.iterrows()
    ]
    g1_mos_rows = attribution.loc[
        attribution["contrast"].eq("G1_MOS_MINUS_C5_FOLD_AUDIT")
        & attribution["scope_type"].eq("target_fold")
    ].copy()
    g1_mos_rows.sort_values("scope_value", inplace=True)
    g1_mos_decision = dict(
        decision.get(
            "g1_mos_fold_audit",
            {
                "state": "NOT_RUN",
                "selection_eligible": False,
                "positive_fold_count": 0,
                "positive_folds": [],
            },
        )
    )
    g1_mos_decision["fold_metrics"] = [
        {
            "scope_value": str(row["scope_value"]),
            **_delta_record(row),
        }
        for _, row in g1_mos_rows.iterrows()
    ]
    composition_summary = {
        candidate: {
            "all": _delta_record(
                _one(
                    composition,
                    candidate=candidate,
                    scope_type="all",
                    scope_value="all",
                )
            ),
            "pooled_f2_f3": _delta_record(
                _one(
                    composition,
                    candidate=candidate,
                    scope_type="pooled_confirmatory",
                    scope_value="F2_F3",
                )
            ),
            "g2_2023_12": _delta_record(
                _one(
                    composition,
                    candidate=candidate,
                    scope_type="hard_cohort",
                    scope_value="g2_2023_12",
                )
            ),
        }
        for candidate in ("P0", "P1", "P2", "P3")
    }
    s1_vs_full = _delta_record(
        _one(
            sensitivity,
            candidate="S1_G3_MOS_OFF",
            scope_type="all",
            scope_value="all",
            baseline="PREQUENTIAL_FULL_EXTERNAL",
        )
    )
    s1_g3_f3 = _delta_record(
        _one(
            sensitivity,
            candidate="S1_G3_MOS_OFF",
            scope_type="target_fold",
            scope_value="kpx_group_3:F3",
            baseline="PREQUENTIAL_FULL_EXTERNAL",
        )
    )

    g2_migration = migration.loc[
        migration["contrast"].eq("C5_MINUS_V3")
        & migration["scope_type"].eq("hard_cohort")
        & migration["scope_value"].eq("g2_2023_12")
    ]
    harmful_names = {"4->3", "4->0", "3->0"}
    recovery_names = {"3->4", "0->3", "0->4"}
    migration_summary = {
        "harmful_ficr_delta": float(
            g2_migration.loc[
                g2_migration["migration"].isin(harmful_names),
                "ficr_delta_contribution",
            ].sum()
        ),
        "recovered_ficr_delta": float(
            g2_migration.loc[
                g2_migration["migration"].isin(recovery_names),
                "ficr_delta_contribution",
            ].sum()
        ),
        "harmful_actual_mass": float(
            g2_migration.loc[
                g2_migration["migration"].isin(harmful_names),
                "actual_generation_sum",
            ].sum()
        ),
        "recovered_actual_mass": float(
            g2_migration.loc[
                g2_migration["migration"].isin(recovery_names),
                "actual_generation_sum",
            ].sum()
        ),
    }
    supported = conditions.loc[conditions["support_state"].eq("SUPPORTED")].copy()
    supported.sort_values("official_score_delta", inplace=True)
    condition_summary = supported.loc[
        :,
        [
            "condition_name",
            "condition_value",
            "row_count",
            "actual_mass_fraction",
            "official_score_delta",
            "official_ficr_delta",
        ],
    ].head(8).to_dict(orient="records")

    return {
        "version": "gbdt_v91_closeout_v2",
        "run_id": "gbdt_v91_composition_repair",
        "analysis_type": "gbdt_v91_composition_repair",
        "lifecycle_state": "ANALYSIS_COMPLETE_EXPLORATORY_ONLY",
        "predictive_state": str(decision["predictive_state"]),
        "operational_state": "PASS_ZERO_FIT_BUDGET",
        "provenance_state": "HOLD_KMA_PROVENANCE",
        "submission_eligible": False,
        "selected_primary_candidate": selected,
        "chronology": {
            "C5": list(audit["coverage"]["c5_partitions"]),
            "C6": list(audit["coverage"]["c6_partitions"]),
            "g2_2023_12_source": "C5",
        },
        "row_universe": dict(audit["row_universe"]),
        "attribution_summary": attribution_summary,
        "c5_target_fold_summary": target_fold_summary,
        "g1_mos_fold_audit": g1_mos_decision,
        "composition_summary": composition_summary,
        "s1_sensitivity": {
            "state": "EXPLORATORY_NEXT_LINEAGE",
            "selection_eligible": False,
            "all_vs_full_external": s1_vs_full,
            "g3_f3_vs_full_external": s1_g3_f3,
        },
        "g2_2023_12_migration": migration_summary,
        "worst_supported_conditions": condition_summary,
        "screen": decision["screen"],
        "decision_axes": axes,
        "limitations": [
            "P1-P3 were designed after observing V9 evidence and are exploratory only.",
            "C6-minus-C5 is available on F3 only; G2 2023-12 is not MOS evidence.",
            "KMA provenance remains HOLD and no submission/test prediction is authorized.",
        ],
    }


def _fmt(value: float) -> str:
    return f"{value:+.6f}"


def render_v91_markdown(
    closeout: Mapping[str, Any], output: Path, *, detailed: bool
) -> None:
    title = (
        "# GBDT V9.1 Zero-Fit Composition Repair 결과 보고서"
        if detailed
        else "# GBDT V9.1 Closeout"
    )
    attribution = closeout["attribution_summary"]
    composition = closeout["composition_summary"]
    axes = closeout["decision_axes"]
    lines = [
        title,
        "",
        "## 결론",
        "",
        f"- Primary exploratory survivor: `{closeout['selected_primary_candidate']}`",
        f"- Predictive state: `{closeout['predictive_state']}`",
        f"- Operational state: `{closeout['operational_state']}`",
        f"- Provenance state: `{closeout['provenance_state']}`",
        "- Submission/test prediction: 생성 및 승격 불가",
        "",
        "## Chronology 계약",
        "",
        "C5는 F1/F2/F3에 존재하지만 C6는 F3에만 존재합니다. 따라서 "
        "G2 2023-12는 C5 interaction 문제이며 C6 MOS의 증거가 아닙니다.",
        "",
        "## Attribution",
        "",
        "| Contrast | Total Δ | 1-nMAE Δ | FiCR Δ |",
        "|---|---:|---:|---:|",
    ]
    for contrast in ("C5_MINUS_V3", "C6_MINUS_C5", "PREQUENTIAL_MINUS_V3"):
        row = attribution[contrast]
        lines.append(
            f"| {contrast} | {_fmt(row['official_score_delta'])} | "
            f"{_fmt(row['official_one_minus_nmae_delta'])} | "
            f"{_fmt(row['official_ficr_delta'])} |"
        )
    if detailed:
        lines.extend(
            [
                "",
                "## C5 target×fold interaction",
                "",
                "| Target×fold | Total Δ | 1-nMAE Δ | FiCR Δ |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in closeout["c5_target_fold_summary"]:
            lines.append(
                f"| {row['scope_value']} | {_fmt(row['official_score_delta'])} | "
                f"{_fmt(row['official_one_minus_nmae_delta'])} | "
                f"{_fmt(row['official_ficr_delta'])} |"
            )
    lines.extend(
        [
            "",
            "## P0–P3 고정 composition",
            "",
            "| Candidate | All Total Δ | F2+F3 Total Δ | F2+F3 FiCR Δ | G2 2023-12 Total Δ |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    g1_mos = closeout["g1_mos_fold_audit"]
    if g1_mos["fold_metrics"]:
        lines.extend(
            [
                "",
                "## G1 fold-safe MOS audit",
                "",
                "G1에 동일한 C6 MOS 6개 컬럼을 fold-safe하게 추가한 진단입니다. "
                "F1은 G3 history가 없어 G3 MOS를 결측 처리했고, F2는 G3 F1 history를 사용했습니다.",
                "",
                "| Target×fold | Total Δ | 1-nMAE Δ | FiCR Δ |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in g1_mos["fold_metrics"]:
            lines.append(
                f"| {row['scope_value']} | {_fmt(row['official_score_delta'])} | "
                f"{_fmt(row['official_one_minus_nmae_delta'])} | "
                f"{_fmt(row['official_ficr_delta'])} |"
            )
        lines.extend(
            [
                "",
                f"- Diagnostic state: `{g1_mos['state']}`",
                f"- Positive folds: `{g1_mos['positive_fold_count']}/3` "
                f"({', '.join(g1_mos['positive_folds']) or 'none'})",
                "- Selection eligible: `false`; 기존 P0–P3 선택과 P1 결론은 변경하지 않음",
            ]
        )
    for candidate in ("P0", "P1", "P2", "P3"):
        row = composition[candidate]
        lines.append(
            f"| {candidate} | {_fmt(row['all']['official_score_delta'])} | "
            f"{_fmt(row['pooled_f2_f3']['official_score_delta'])} | "
            f"{_fmt(row['pooled_f2_f3']['official_ficr_delta'])} | "
            f"{_fmt(row['g2_2023_12']['official_score_delta'])} |"
        )
    migration = closeout["g2_2023_12_migration"]
    sensitivity = closeout["s1_sensitivity"]
    lines.extend(
        [
            "",
            "P1만 모든 frozen guard를 통과했습니다. P2/P3는 전체 pooled 이득은 더 컸지만 "
            "G2 2023-12 FiCR 및 hard-cohort guard를 통과하지 못했습니다.",
            "",
            "## G2 2023-12 FiCR migration",
            "",
            f"- Harmful migration contribution: `{_fmt(migration['harmful_ficr_delta'])}`",
            f"- Recovery migration contribution: `{_fmt(migration['recovered_ficr_delta'])}`",
            f"- Harmful actual mass: `{migration['harmful_actual_mass']:.3f}`",
            f"- Recovered actual mass: `{migration['recovered_actual_mass']:.3f}`",
        ]
    )
    if detailed:
        lines.extend(
            [
                "",
                "## Inference-safe G2 condition diagnostics",
                "",
                "| Condition | Value | Rows | Actual mass share | Total Δ | FiCR Δ |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in closeout["worst_supported_conditions"]:
            lines.append(
                f"| {row['condition_name']} | {row['condition_value']} | "
                f"{int(row['row_count'])} | {float(row['actual_mass_fraction']):.4f} | "
                f"{_fmt(float(row['official_score_delta']))} | "
                f"{_fmt(float(row['official_ficr_delta']))} |"
            )
    lines.extend(
        [
            "",
            "## S1 G3 MOS-off sensitivity",
            "",
            f"- Full population vs prequential external: `{_fmt(sensitivity['all_vs_full_external']['official_score_delta'])}`",
            f"- G3 F3 vs prequential external: `{_fmt(sensitivity['g3_f3_vs_full_external']['official_score_delta'])}`",
            "- 상태: `EXPLORATORY_NEXT_LINEAGE`; P0–P3 selection에는 참여하지 않음",
            "",
            "## V9.2 decision axes",
            "",
            f"- Interaction: `{axes['interaction_transfer_state']}`",
            f"- MOS: `{axes['mos_transfer_state']}`",
            f"- G2 repair: `{axes['g2_repair_state']}`",
            f"- Recommendation: `{axes['v92_transfer_recommendation']}`",
            "",
            "## 한계",
            "",
            "- 이 결과는 F3를 이미 본 뒤 설계한 exploratory repair evidence입니다.",
            "- 독립 confirmation, final refit, test prediction 또는 submission 승격 근거가 아닙니다.",
            "- 외부데이터 provenance는 `HOLD_KMA_PROVENANCE`입니다.",
            "- Closeout manifest: `reports/analysis_runs/gbdt_v91_closeout_manifest.json`",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_v91_closeout_manifest(
    *,
    root: Path,
    artifact_paths: Sequence[Path],
    manifest_path: Path,
    sidecar_path: Path,
    states: Mapping[str, str],
) -> None:
    root = root.resolve()
    records = []
    for raw_path in artifact_paths:
        path = raw_path.resolve()
        relative = path.relative_to(root)
        if path in {manifest_path.resolve(), sidecar_path.resolve()}:
            raise ValueError("manifest and sidecar cannot self-reference")
        records.append(
            {
                "path": relative.as_posix(),
                "sha256": _sha256(path),
                "size_bytes": int(path.stat().st_size),
            }
        )
    payload = {
        "version": "gbdt_v91_closeout_manifest_v1",
        "run_id": "gbdt_v91_composition_repair",
        "terminal_state": "ANALYSIS_COMPLETE_EXPLORATORY_ONLY",
        **dict(states),
        "artifacts": sorted(records, key=lambda row: row["path"]),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    sidecar_path.write_text(_sha256(manifest_path) + "\n", encoding="utf-8")


def validate_v91_closeout_manifest(
    manifest_path: Path, sidecar_path: Path, *, root: Path
) -> None:
    expected = sidecar_path.read_text(encoding="utf-8").strip()
    if expected != _sha256(manifest_path):
        raise ValueError("V9.1 closeout manifest sidecar mismatch")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("version") != "gbdt_v91_closeout_manifest_v1":
        raise ValueError("V9.1 closeout manifest version mismatch")
    root = root.resolve()
    for row in payload.get("artifacts", []):
        path = (root / row["path"]).resolve()
        path.relative_to(root)
        if path in {manifest_path.resolve(), sidecar_path.resolve()}:
            raise ValueError("V9.1 closeout manifest self-reference")
        if not path.is_file() or _sha256(path) != row["sha256"]:
            raise ValueError(f"V9.1 closeout artifact mismatch: {row['path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Close out GBDT V9.1")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--migration", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--closeout", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", type=Path, required=True)
    args = parser.parse_args()
    assert_zero_fit_module(Path(__file__))
    closeout = build_v91_closeout(
        json.loads(args.audit.read_text(encoding="utf-8")),
        pd.read_csv(args.attribution),
        pd.read_csv(args.migration),
        pd.read_csv(args.conditions),
        pd.read_csv(args.composition),
        pd.read_csv(args.sensitivity),
        json.loads(args.decision.read_text(encoding="utf-8")),
    )
    render_v91_markdown(closeout, args.report, detailed=True)
    render_v91_markdown(closeout, args.closeout, detailed=False)
    inputs_outputs = [
        args.audit,
        args.attribution,
        args.migration,
        args.conditions,
        args.composition,
        args.sensitivity,
        args.decision,
        args.report,
        args.closeout,
    ]
    write_v91_closeout_manifest(
        root=args.root,
        artifact_paths=inputs_outputs,
        manifest_path=args.manifest,
        sidecar_path=args.manifest_sha256,
        states={
            "predictive_state": str(closeout["predictive_state"]),
            "operational_state": str(closeout["operational_state"]),
            "provenance_state": str(closeout["provenance_state"]),
        },
    )
    validate_v91_closeout_manifest(
        args.manifest, args.manifest_sha256, root=args.root
    )
    print(json.dumps(closeout, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
