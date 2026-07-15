from __future__ import annotations

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from report_results import write_strict_json


LINEAGE_FIELDS = (
    "root_ancestor_submission_sha256",
    "base_model_family",
    "target_scope",
    "mechanism_family",
    "feature_lineage",
    "training_data_lineage",
)
REVISION3_RUNS = (
    "gbdt_v4_info_g2_no_lgb_mixed",
    "gbdt_v4_confirm_g3_xgb_a250",
    "gbdt_v4_confirm_g2_cat_a185",
)
TARGET_COLUMNS = ("kpx_group_1", "kpx_group_2", "kpx_group_3")


def _present(value: object) -> bool:
    return value is not None and not (isinstance(value, float) and np.isnan(value)) and str(value).strip() != ""


def build_lineage_id(record: Mapping[str, object]) -> str | None:
    if any(not _present(record.get(field)) for field in LINEAGE_FIELDS):
        return None
    canonical = "|".join(str(record[field]).strip() for field in LINEAGE_FIELDS)
    return "lin_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def cluster_prediction_deltas(
    predictions: pd.DataFrame,
    threshold: float = 0.995,
) -> pd.DataFrame:
    columns = [column for column in predictions.columns if column != "row_id"]
    parent = {column: column for column in columns}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    correlations: dict[tuple[str, str], float] = {}
    for index, left in enumerate(columns):
        for right in columns[index + 1 :]:
            corr = predictions[left].corr(predictions[right])
            corr_value = 0.0 if pd.isna(corr) else float(corr)
            correlations[(left, right)] = corr_value
            if abs(corr_value) >= threshold:
                union(left, right)

    roots = sorted({find(column) for column in columns})
    cluster_ids = {root: f"delta_cluster_{index:03d}" for index, root in enumerate(roots, start=1)}
    rows: list[dict[str, Any]] = []
    for column in columns:
        peer_corrs = [abs(value) for pair, value in correlations.items() if column in pair]
        rows.append(
            {
                "lineage_id": column,
                "delta_cluster_id": cluster_ids[find(column)],
                "max_abs_delta_correlation": max(peer_corrs, default=0.0),
            }
        )
    return pd.DataFrame(rows)


def effective_independent_count(lineages: pd.DataFrame) -> int:
    if lineages.empty:
        return 0
    traceable = lineages.dropna(subset=["lineage_id", "delta_cluster_id"])
    return int(min(traceable["lineage_id"].nunique(), traceable["delta_cluster_id"].nunique()))


def _spearman(frame: pd.DataFrame) -> float:
    valid = frame.dropna(subset=["local_metric", "public_score"])
    if len(valid) < 3:
        return float("nan")
    return float(valid["local_metric"].rank(method="average").corr(valid["public_score"].rank(method="average")))


def lineage_bootstrap_spearman(
    frame: pd.DataFrame,
    n_bootstrap: int = 2000,
    random_state: int = 20260715,
) -> dict[str, float]:
    valid = frame.dropna(subset=["lineage_id", "local_metric", "public_score"]).copy()
    point = _spearman(valid)
    if len(valid) < 3 or not np.isfinite(point):
        return {
            "spearman": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "rank_direction_consistency": float("nan"),
        }
    rng = np.random.default_rng(random_state)
    lineage_ids = valid["lineage_id"].unique()
    samples: list[float] = []
    for _ in range(n_bootstrap):
        selected = rng.choice(lineage_ids, size=len(lineage_ids), replace=True)
        sampled = pd.concat([valid.loc[valid["lineage_id"] == lineage] for lineage in selected], ignore_index=True)
        value = _spearman(sampled)
        if np.isfinite(value):
            samples.append(value)
    if not samples:
        low = high = consistency = float("nan")
    else:
        low, high = np.quantile(samples, [0.025, 0.975])
        sign = 1 if point > 0 else -1 if point < 0 else 0
        consistency = float(np.mean([(1 if value > 0 else -1 if value < 0 else 0) == sign for value in samples]))
    return {
        "spearman": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "rank_direction_consistency": consistency,
    }


def leave_one_lineage_out_sign(frame: pd.DataFrame) -> pd.DataFrame:
    valid = frame.dropna(subset=["lineage_id", "local_metric", "public_score"]).copy()
    full = _spearman(valid)
    full_sign = 1 if full > 0 else -1 if full < 0 else 0
    rows = []
    for lineage in sorted(valid["lineage_id"].unique()):
        value = _spearman(valid.loc[valid["lineage_id"] != lineage])
        value_sign = 1 if value > 0 else -1 if value < 0 else 0
        rows.append(
            {
                "excluded_lineage_id": lineage,
                "spearman": value,
                "same_sign_as_full": bool(np.isfinite(value) and value_sign == full_sign),
            }
        )
    return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _submission_path(workspace: Path, run_id: str) -> Path:
    return workspace / "open" / f"{run_id}_submit.csv"


def _reconcile_evidence(workspace: Path, record: Mapping[str, Any], anchor: pd.DataFrame) -> dict[str, Any]:
    run_id = str(record["run_id"])
    evidence_path = workspace / "reports/submissions" / f"{run_id}_actual_result.json"
    submission_path = _submission_path(workspace, run_id)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    candidate = pd.read_csv(submission_path)
    target = str(evidence["target_scope"])
    non_targets = [column for column in TARGET_COLUMNS if column != target]
    non_target_max = float((candidate[non_targets] - anchor[non_targets]).abs().to_numpy().max())
    formula_error = float(
        abs(
            Decimal(str(evidence["actual_total_score"]))
            - (Decimal(str(evidence["actual_one_minus_nmae"])) + Decimal(str(evidence["actual_ficr"]))) / Decimal("2")
        )
    )
    total_delta_error = abs(
        float(evidence["actual_total_delta"])
        - (float(evidence["actual_total_score"]) - float(evidence["parent_actual_total_score"]))
    ) if "actual_total_delta" in evidence else abs(
        float(record["actual_total_delta"])
        - (float(evidence["actual_total_score"]) - float(evidence["parent_actual_total_score"]))
    )
    checks = {
        "run_id": run_id,
        "submission_sha_matches": _sha256(submission_path) == evidence["submission_sha256"],
        "registry_sha_matches": str(record["submission_sha256"]) == evidence["submission_sha256"],
        "parent_sha_matches": evidence["parent_submission_sha256"] == _sha256(workspace / "open/gbdt_weighted_ensemble_v3_submit.csv"),
        "formula_error": formula_error,
        "delta_error": total_delta_error,
        "non_target_max_abs_delta": non_target_max,
        "non_target_contract_matches": abs(non_target_max - float(evidence["non_target_max_abs_delta"])) <= 1e-9,
    }
    checks["status"] = "PASS" if (
        checks["submission_sha_matches"]
        and checks["registry_sha_matches"]
        and checks["parent_sha_matches"]
        and formula_error <= 5e-11
        and total_delta_error <= 5e-11
        and checks["non_target_contract_matches"]
    ) else "FAIL"
    return checks


def build_dual_benchmark_registry(workspace: Path) -> dict[str, object]:
    anchor_path = workspace / "open/gbdt_weighted_ensemble_v3_submit.csv"
    team_candidates = list((workspace / "open").glob("NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30*.csv"))
    team_path = team_candidates[0] if team_candidates else None
    return {
        "internal_causal_anchor": {
            "run_id": "gbdt_weighted_ensemble_v3",
            "public_total_score": 0.6291529638,
            "public_one_minus_nmae": 0.86983366,
            "public_ficr": 0.3884722676,
            "status": "reproducible" if anchor_path.exists() else "missing",
            "path": str(anchor_path.relative_to(workspace)) if anchor_path.exists() else None,
            "submission_sha256": _sha256(anchor_path) if anchor_path.exists() else None,
        },
        "team_leaderboard_benchmark": {
            "run_id": "NEXT_SUBMIT_coordinate_spatial_gridcoords_w0p30",
            "public_total_score": 0.6337835672,
            "public_one_minus_nmae": 0.8685602854,
            "public_ficr": 0.399006849,
            "status": "artifact_available" if team_path else "metadata_only",
            "path": str(team_path.relative_to(workspace)) if team_path else None,
            "submission_sha256": _sha256(team_path) if team_path else None,
            "diversity_analysis_allowed": bool(team_path),
            "restriction": None if team_path else "Exact prediction file and provenance are required before correlation, diversity, or blending.",
        },
    }


def analyze_registry(
    registry_path: Path,
    workspace: Path,
    anchor_run_id: str,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    registry = pd.read_csv(registry_path)
    registry["lineage_id"] = [build_lineage_id(row) for row in registry.to_dict("records")]
    registry["traceability_status"] = np.where(registry["lineage_id"].notna(), "traceable", "untraceable")

    anchor_path = _submission_path(workspace, anchor_run_id)
    anchor = pd.read_csv(anchor_path)
    delta_vectors: dict[str, np.ndarray] = {}
    run_to_lineage: dict[str, str] = {}
    for row in registry.loc[registry["lineage_id"].notna()].to_dict("records"):
        path = _submission_path(workspace, str(row["run_id"]))
        if not path.exists():
            continue
        candidate = pd.read_csv(path)
        vector = (candidate[list(TARGET_COLUMNS)] - anchor[list(TARGET_COLUMNS)]).to_numpy().ravel()
        lineage = str(row["lineage_id"])
        delta_vectors[lineage] = vector
        run_to_lineage[str(row["run_id"])] = lineage

    delta_frame = pd.DataFrame({"row_id": np.arange(len(next(iter(delta_vectors.values()))))}) if delta_vectors else pd.DataFrame({"row_id": []})
    for lineage, vector in delta_vectors.items():
        delta_frame[lineage] = vector
    clusters = cluster_prediction_deltas(delta_frame)
    registry = registry.merge(clusters, on="lineage_id", how="left")

    evidence_checks = []
    for run_id in REVISION3_RUNS:
        record = registry.loc[registry["run_id"] == run_id].iloc[0].to_dict()
        evidence_checks.append(_reconcile_evidence(workspace, record, anchor))

    revision_lineages = [run_to_lineage[run_id] for run_id in REVISION3_RUNS]
    max_revision_corr = 0.0
    for index, left in enumerate(revision_lineages):
        for right in revision_lineages[index + 1 :]:
            corr = pd.Series(delta_vectors[left]).corr(pd.Series(delta_vectors[right]))
            max_revision_corr = max(max_revision_corr, abs(0.0 if pd.isna(corr) else float(corr)))

    effective_count = effective_independent_count(registry)
    if effective_count < 8:
        usage = "warning_only"
    elif effective_count < 15:
        usage = "directional_only"
    else:
        usage = "stable_metric_tiebreak_only"

    # The registry lacks a common, frozen local metric for all traceable lineages.
    # Keep alignment statistics explicitly unavailable instead of fitting to public.
    alignment_frame = registry[["lineage_id", "actual_total_score"]].rename(columns={"actual_total_score": "public_score"})
    alignment_frame["local_metric"] = np.nan
    bootstrap = lineage_bootstrap_spearman(alignment_frame, n_bootstrap=n_bootstrap)
    summary = {
        "raw_scored_count": int(registry["actual_total_score"].notna().sum()),
        "traceable_lineage_count": int(registry["lineage_id"].nunique()),
        "delta_cluster_count": int(registry["delta_cluster_id"].nunique()),
        "effective_independent_count": effective_count,
        "public_usage": usage,
        "fitted_public_selection_allowed": False,
        "max_revision3_abs_delta_correlation": max_revision_corr,
        **bootstrap,
    }
    return {
        "summary": summary,
        "lineages": registry,
        "evidence_checks": evidence_checks,
        "leave_one_lineage_out": leave_one_lineage_out_sign(alignment_frame),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit GBDT V5 public-score lineage independence.")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--anchor-run-id", required=True)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/analysis_runs"))
    parser.add_argument("--benchmark-output", type=Path, default=Path("reports/benchmarks/gbdt_v5_dual_benchmark.json"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    workspace = args.workspace.resolve()
    result = analyze_registry(args.registry, workspace, args.anchor_run_id)
    output_dir = args.output_dir if args.output_dir.is_absolute() else workspace / args.output_dir
    benchmark_output = args.benchmark_output if args.benchmark_output.is_absolute() else workspace / args.benchmark_output
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result["summary"]]).to_csv(output_dir / "gbdt_v5_public_alignment.csv", index=False)
    result["lineages"].to_csv(output_dir / "gbdt_v5_public_lineages.csv", index=False)
    write_strict_json(benchmark_output, build_dual_benchmark_registry(workspace))
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
