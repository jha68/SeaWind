from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from validation_gbdt_v2 import official_group_metrics


@dataclass(frozen=True)
class BoundedPolicy:
    candidate_id: str
    blend_weight: float
    correction_cap_fraction: float


@dataclass(frozen=True)
class BoundedContract:
    schema_version: int
    run_id: str
    anchor_run_id: str
    primary: BoundedPolicy
    shadow: BoundedPolicy
    clipping_order: tuple[str, ...]
    robust_std_penalty: float
    primary_role: str
    shadow_role: str

    @classmethod
    def from_path(cls, path: Path) -> "BoundedContract":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "schema_version",
            "run_id",
            "anchor_run_id",
            "primary",
            "shadow",
            "clipping_order",
            "robust_std_penalty",
            "selection_role",
        }
        if not isinstance(payload, dict) or set(payload) != expected:
            raise ValueError("bounded contract keys mismatch")
        if payload["schema_version"] != 1:
            raise ValueError("unsupported bounded contract schema")
        policy_keys = {
            "candidate_id",
            "blend_weight",
            "correction_cap_fraction",
        }

        def policy(name: str) -> BoundedPolicy:
            value = payload[name]
            if not isinstance(value, dict) or set(value) != policy_keys:
                raise ValueError(f"{name} policy keys mismatch")
            result = BoundedPolicy(
                candidate_id=str(value["candidate_id"]),
                blend_weight=float(value["blend_weight"]),
                correction_cap_fraction=float(value["correction_cap_fraction"]),
            )
            if not result.candidate_id:
                raise ValueError(f"{name} candidate_id is empty")
            if not 0.0 <= result.blend_weight <= 1.0:
                raise ValueError(f"{name} blend_weight is outside [0, 1]")
            if not 0.0 < result.correction_cap_fraction <= 1.0:
                raise ValueError(f"{name} correction_cap_fraction is outside (0, 1]")
            return result

        roles = payload["selection_role"]
        if not isinstance(roles, dict) or set(roles) != {"primary", "shadow"}:
            raise ValueError("selection_role keys mismatch")
        result = cls(
            schema_version=1,
            run_id=str(payload["run_id"]),
            anchor_run_id=str(payload["anchor_run_id"]),
            primary=policy("primary"),
            shadow=policy("shadow"),
            clipping_order=tuple(str(item) for item in payload["clipping_order"]),
            robust_std_penalty=float(payload["robust_std_penalty"]),
            primary_role=str(roles["primary"]),
            shadow_role=str(roles["shadow"]),
        )
        if result.primary.candidate_id == result.shadow.candidate_id:
            raise ValueError("primary and shadow candidate IDs must differ")
        if result.primary_role != "promotion_decision":
            raise ValueError("primary must own the promotion decision")
        if result.shadow_role != "diagnostic_only":
            raise ValueError("shadow must remain diagnostic_only")
        if result.robust_std_penalty < 0.0:
            raise ValueError("robust_std_penalty must be non-negative")
        expected_order = (
            "capacity_clipped_tabm_prediction",
            "tabm_minus_v3_delta",
            "symmetric_capacity_fraction_delta_clip",
            "blend_weight_multiplication",
            "final_capacity_clip",
        )
        if result.clipping_order != expected_order:
            raise ValueError("clipping_order differs from the frozen contract")
        return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def prediction_sha256(frame: pd.DataFrame, prediction_column: str) -> str:
    ordered = frame.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(
        drop=True
    )
    digest = hashlib.sha256()
    for row in ordered.itertuples(index=False):
        payload = (
            f"{row.target}|{row.fold_id}|{row.forecast_kst_dtm}|"
            f"{float(getattr(row, prediction_column)):.12g}\n"
        )
        digest.update(payload.encode("utf-8"))
    return digest.hexdigest()


def apply_bounded_policy(
    v3_prediction: np.ndarray,
    tabm_prediction: np.ndarray,
    *,
    capacity: float,
    policy: BoundedPolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v3 = np.asarray(v3_prediction, dtype=np.float64)
    tabm = np.asarray(tabm_prediction, dtype=np.float64)
    if v3.shape != tabm.shape:
        raise ValueError("V3 and TabM predictions must have identical shapes")
    if not np.isfinite(v3).all() or not np.isfinite(tabm).all():
        raise ValueError("predictions must be finite")
    if ((v3 < 0.0) | (v3 > capacity)).any():
        raise ValueError("V3 input prediction is not capacity-clipped")
    if ((tabm < 0.0) | (tabm > capacity)).any():
        raise ValueError("TabM input prediction is not capacity-clipped")
    raw_delta = tabm - v3
    bounded_delta = np.clip(
        raw_delta,
        -policy.correction_cap_fraction * capacity,
        policy.correction_cap_fraction * capacity,
    )
    prediction = np.clip(
        v3 + policy.blend_weight * bounded_delta,
        0.0,
        capacity,
    )
    return prediction, raw_delta, bounded_delta


def _validate_source_frame(
    frame: pd.DataFrame,
    *,
    label: str,
    prediction_column: str = "prediction",
) -> pd.DataFrame:
    required = {
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        prediction_column,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    result = frame.loc[:, list(required)].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if result[["target", "fold_id", "forecast_kst_dtm"]].duplicated().any():
        raise ValueError(f"{label} contains duplicate OOF keys")
    if result[["actual", prediction_column]].isna().any().any():
        raise ValueError(f"{label} contains missing actual/prediction values")
    return result.sort_values(["target", "fold_id", "forecast_kst_dtm"]).reset_index(
        drop=True
    )


def merge_oof_sources(
    anchor: pd.DataFrame,
    tabm_frames: Iterable[pd.DataFrame],
    *,
    target: str,
) -> pd.DataFrame:
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    anchor_valid = _validate_source_frame(anchor, label="anchor")
    anchor_valid = anchor_valid.loc[anchor_valid["target"].eq(target)].copy()
    tabm_parts = [
        _validate_source_frame(frame, label=f"tabm[{index}]")
        for index, frame in enumerate(tabm_frames)
    ]
    if not tabm_parts:
        raise ValueError("at least one TabM OOF frame is required")
    tabm = pd.concat(tabm_parts, ignore_index=True)
    tabm = _validate_source_frame(tabm, label="combined TabM")
    if set(tabm["target"]) != {target}:
        raise ValueError("TabM sources contain unexpected targets")
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    merged = tabm.merge(
        anchor_valid,
        on=keys,
        how="left",
        suffixes=("_tabm", "_v3"),
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("TabM OOF keys are absent from the V3 anchor")
    if not np.allclose(merged["actual_tabm"], merged["actual_v3"], rtol=0.0, atol=1e-8):
        raise ValueError("actual labels differ between TabM and V3 OOF")
    result = merged.drop(columns=["_merge", "actual_v3"]).rename(
        columns={
            "actual_tabm": "actual",
            "prediction_tabm": "tabm_prediction",
            "prediction_v3": "v3_prediction",
        }
    )
    for fold_id, rows in result.groupby("fold_id", sort=True):
        if not rows["forecast_kst_dtm"].is_monotonic_increasing:
            raise ValueError(f"timestamps are not monotonic for {fold_id}")
    return result.reset_index(drop=True)


def _metrics(target: str, frame: pd.DataFrame, column: str) -> dict[str, Any]:
    result = official_group_metrics(
        target,
        frame["actual"].to_numpy(dtype=np.float64),
        frame[column].to_numpy(dtype=np.float64),
    )
    return {
        "official_score": result["official_score"],
        "official_one_minus_nmae": result["official_one_minus_nmae"],
        "official_ficr": result["official_ficr"],
        "mae_kwh": result["mae"],
        "official_eval_rows": result["official_eval_rows"],
    }


def _ficr_class(
    actual: np.ndarray, prediction: np.ndarray, capacity: float
) -> np.ndarray:
    error_rate = np.abs(prediction - actual) / capacity
    return np.select(
        [error_rate <= 0.06, error_rate <= 0.08], [4, 3], default=0
    ).astype(np.int8)


def evaluate(
    merged: pd.DataFrame,
    *,
    target: str,
    contract: BoundedContract,
) -> dict[str, Any]:
    capacity = float(CAPACITY_KWH[target])
    frame = merged.copy()
    frame["unbounded_l030"] = np.clip(
        frame["v3_prediction"]
        + contract.primary.blend_weight
        * (frame["tabm_prediction"] - frame["v3_prediction"]),
        0.0,
        capacity,
    )
    policies = (contract.primary, contract.shadow)
    raw_delta = frame["tabm_prediction"].to_numpy() - frame["v3_prediction"].to_numpy()
    for policy in policies:
        prediction, _, bounded_delta = apply_bounded_policy(
            frame["v3_prediction"].to_numpy(),
            frame["tabm_prediction"].to_numpy(),
            capacity=capacity,
            policy=policy,
        )
        frame[policy.candidate_id] = prediction
        frame[f"{policy.candidate_id}__bounded_delta"] = bounded_delta

    candidates = [
        ("v3", "v3_prediction"),
        ("tabm", "tabm_prediction"),
        ("unbounded_l030", "unbounded_l030"),
        (contract.primary.candidate_id, contract.primary.candidate_id),
        (contract.shadow.candidate_id, contract.shadow.candidate_id),
    ]
    fold_rows: list[dict[str, Any]] = []
    base_by_fold = {
        fold_id: _metrics(target, rows, "v3_prediction")
        for fold_id, rows in frame.groupby("fold_id", sort=True)
    }
    for fold_id, rows in frame.groupby("fold_id", sort=True):
        base = base_by_fold[fold_id]
        v3_volume = float(rows["v3_prediction"].sum())
        for candidate, column in candidates:
            metrics = _metrics(target, rows, column)
            fold_rows.append(
                {
                    "target": target,
                    "fold_id": fold_id,
                    "candidate": candidate,
                    **metrics,
                    "score_delta_vs_v3": (
                        metrics["official_score"] - base["official_score"]
                    ),
                    "volume_ratio_vs_v3": (float(rows[column].sum()) / v3_volume - 1.0),
                }
            )
    fold_metrics = pd.DataFrame(fold_rows)

    robust_rows: list[dict[str, Any]] = []
    for candidate, rows in fold_metrics.groupby("candidate", sort=False):
        values = rows["official_score"].to_numpy(dtype=np.float64)
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        robust_rows.append(
            {
                "candidate": candidate,
                "mean_score": mean,
                "score_std": std,
                "robust_score": mean - contract.robust_std_penalty * std,
                "positive_fold_count": int((rows["score_delta_vs_v3"] > 0.0).sum()),
                "fold_count": int(len(rows)),
                "minimum_fold_delta": float(rows["score_delta_vs_v3"].min()),
            }
        )
    robust_metrics = pd.DataFrame(robust_rows)
    base_robust = float(
        robust_metrics.loc[robust_metrics["candidate"].eq("v3"), "robust_score"].iloc[0]
    )
    robust_metrics["robust_delta_vs_v3"] = robust_metrics["robust_score"] - base_robust

    pooled_rows: list[dict[str, Any]] = []
    v3_pooled = _metrics(target, frame, "v3_prediction")
    v3_volume = float(frame["v3_prediction"].sum())
    for candidate, column in candidates:
        metrics = _metrics(target, frame, column)
        pooled_rows.append(
            {
                "target": target,
                "candidate": candidate,
                **metrics,
                "score_delta_vs_v3": (
                    metrics["official_score"] - v3_pooled["official_score"]
                ),
                "mae_delta_vs_v3_kwh": metrics["mae_kwh"] - v3_pooled["mae_kwh"],
                "volume_ratio_vs_v3": (float(frame[column].sum()) / v3_volume - 1.0),
            }
        )
    pooled_metrics = pd.DataFrame(pooled_rows)

    correction_rows: list[dict[str, Any]] = []
    for fold_id, rows in frame.groupby("fold_id", sort=True):
        fold_delta = rows["tabm_prediction"] - rows["v3_prediction"]
        for policy in policies:
            clipped = fold_delta.abs() > policy.correction_cap_fraction * capacity
            final_column = policy.candidate_id
            correction_rows.append(
                {
                    "target": target,
                    "fold_id": fold_id,
                    "candidate": policy.candidate_id,
                    "raw_delta_mean_kwh": float(fold_delta.mean()),
                    "raw_delta_abs_mean_kwh": float(fold_delta.abs().mean()),
                    "bounded_row_count": int(clipped.sum()),
                    "bounded_row_fraction": float(clipped.mean()),
                    "final_zero_count": int((rows[final_column] <= 0.0).sum()),
                    "final_capacity_count": int((rows[final_column] >= capacity).sum()),
                }
            )
    correction_diagnostics = pd.DataFrame(correction_rows)

    transition_rows: list[dict[str, Any]] = []
    for fold_id, rows in frame.groupby("fold_id", sort=True):
        official = rows.loc[rows["actual"] >= 0.10 * capacity]
        before = _ficr_class(
            official["actual"].to_numpy(),
            official["v3_prediction"].to_numpy(),
            capacity,
        )
        for policy in policies:
            after = _ficr_class(
                official["actual"].to_numpy(),
                official[policy.candidate_id].to_numpy(),
                capacity,
            )
            for source_price in (4, 3, 0):
                for target_price in (4, 3, 0):
                    if source_price == target_price:
                        continue
                    mask = (before == source_price) & (after == target_price)
                    transition_rows.append(
                        {
                            "target": target,
                            "fold_id": fold_id,
                            "candidate": policy.candidate_id,
                            "transition": f"{source_price}_to_{target_price}",
                            "row_count": int(mask.sum()),
                            "actual_mass_kwh": float(
                                official.loc[mask, "actual"].sum()
                            ),
                        }
                    )
    ficr_transitions = pd.DataFrame(transition_rows)
    return {
        "predictions": frame,
        "fold_metrics": fold_metrics,
        "robust_metrics": robust_metrics,
        "pooled_metrics": pooled_metrics,
        "correction_diagnostics": correction_diagnostics,
        "ficr_transitions": ficr_transitions,
        "raw_delta": raw_delta,
    }


def write_results(
    result: dict[str, Any],
    *,
    target: str,
    contract: BoundedContract,
    contract_path: Path,
    anchor_path: Path,
    tabm_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_keys = (
        "fold_metrics",
        "robust_metrics",
        "pooled_metrics",
        "correction_diagnostics",
        "ficr_transitions",
    )
    output_names = {
        "fold_metrics": "fold_metrics.csv",
        "robust_metrics": "robust_metrics.csv",
        "pooled_metrics": "pooled_metrics.csv",
        "correction_diagnostics": "correction_diagnostics.csv",
        "ficr_transitions": "ficr_transitions.csv",
    }
    for key in csv_keys:
        result[key].to_csv(output_dir / output_names[key], index=False)
    robust = result["robust_metrics"].set_index("candidate")
    pooled = result["pooled_metrics"].set_index("candidate")
    primary = contract.primary.candidate_id
    shadow = contract.shadow.candidate_id
    summary = {
        "run_id": f"{contract.run_id}_{target}",
        "analysis_type": "tabm_v11_bounded_review",
        "status": "RETROSPECTIVE_PORTFOLIO_CANDIDATE_NO_SUBMISSION",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "target": target,
        "anchor_run_id": contract.anchor_run_id,
        "contract": {
            "schema_version": contract.schema_version,
            "primary": asdict(contract.primary),
            "shadow": asdict(contract.shadow),
            "clipping_order": list(contract.clipping_order),
            "robust_std_penalty": contract.robust_std_penalty,
            "selection_role": {
                "primary": contract.primary_role,
                "shadow": contract.shadow_role,
            },
        },
        "primary_result": {
            "robust_score": float(robust.loc[primary, "robust_score"]),
            "robust_delta_vs_v3": float(robust.loc[primary, "robust_delta_vs_v3"]),
            "positive_fold_count": int(robust.loc[primary, "positive_fold_count"]),
            "fold_count": int(robust.loc[primary, "fold_count"]),
            "minimum_fold_delta": float(robust.loc[primary, "minimum_fold_delta"]),
            "pooled_score": float(pooled.loc[primary, "official_score"]),
            "pooled_score_delta_vs_v3": float(pooled.loc[primary, "score_delta_vs_v3"]),
            "pooled_mae_delta_vs_v3_kwh": float(
                pooled.loc[primary, "mae_delta_vs_v3_kwh"]
            ),
            "pooled_volume_ratio_vs_v3": float(
                pooled.loc[primary, "volume_ratio_vs_v3"]
            ),
        },
        "shadow_result": {
            "robust_score": float(robust.loc[shadow, "robust_score"]),
            "robust_delta_vs_v3": float(robust.loc[shadow, "robust_delta_vs_v3"]),
            "positive_fold_count": int(robust.loc[shadow, "positive_fold_count"]),
            "minimum_fold_delta": float(robust.loc[shadow, "minimum_fold_delta"]),
        },
        "input_sha256": {
            "evaluator_source": file_sha256(Path(__file__).resolve()),
            "contract": file_sha256(contract_path),
            "anchor_oof": file_sha256(anchor_path),
            "tabm_oof": {path.as_posix(): file_sha256(path) for path in tabm_paths},
        },
        "prediction_sha256": {
            policy.candidate_id: prediction_sha256(
                result["predictions"], policy.candidate_id
            )
            for policy in (contract.primary, contract.shadow)
        },
        "git_commit": git_commit(),
        "artifacts": {key: output_names[key] for key in csv_keys},
        "submission_created": False,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records", double_precision=15))


def _candidate_label(candidate: str, contract: BoundedContract) -> str:
    labels = {
        "v3": "V3",
        "tabm": "TabM V1",
        "unbounded_l030": "Unbounded λ=.30",
        contract.primary.candidate_id: "Primary bounded λ=.30, c=.08",
        contract.shadow.candidate_id: "Shadow bounded λ=.30, c=.06",
    }
    return labels[candidate]


def build_publication_payload(
    result: dict[str, Any],
    summary: dict[str, Any],
    *,
    contract: BoundedContract,
    report_path: Path,
    fold_metrics_path: Path,
) -> dict[str, Any]:
    fold_metrics = result["fold_metrics"].copy()
    robust_metrics = result["robust_metrics"].copy()
    pooled_metrics = result["pooled_metrics"].copy()
    for frame in (fold_metrics, robust_metrics, pooled_metrics):
        frame["candidate_label"] = frame["candidate"].map(
            lambda value: _candidate_label(value, contract)
        )
    primary_id = contract.primary.candidate_id
    primary_fold = fold_metrics.loc[fold_metrics["candidate"].eq(primary_id)]
    f3 = primary_fold.loc[primary_fold["fold_id"].eq("G12-F3")]
    f3_delta = None if f3.empty else float(f3.iloc[0]["score_delta_vs_v3"])
    primary = summary["primary_result"]
    return {
        "run_id": "tabm_v11_bounded_review",
        "run_name": "TabM V1.1 Bounded Correction G1 Retrospective",
        "run_type": "analysis",
        "analysis_type": "tabm_v11_bounded_review",
        "created_at_utc": summary["created_at_utc"],
        "status": (
            "RETROSPECTIVE_STABLE_PORTFOLIO_CANDIDATE_G2_G3_CONFIRMATION_PENDING"
        ),
        "description": (
            "저장된 G1 OOF를 zero-fit으로 재조합한 V1.1 결과입니다. "
            "λ=.30, c=.08 primary는 3/3 fold 양수이지만 G1을 본 뒤 고정한 "
            "retrospective candidate이므로 G2/G3 확인 전 승격하지 않습니다."
        ),
        "summary": {
            "target": summary["target"],
            "anchor_run_id": summary["anchor_run_id"],
            "primary_candidate_id": primary_id,
            "shadow_candidate_id": contract.shadow.candidate_id,
            **primary,
            "submission_created": False,
        },
        "summary_cards": [
            {
                "label": "Decision",
                "value": "CONFIRMATION PENDING",
                "note": "G1 retrospective; G2/G3 frozen confirmation required",
            },
            {
                "label": "Primary Robust Δ",
                "value": primary["robust_delta_vs_v3"],
                "format": "number",
                "note": "λ=.30, c=.08 vs V3",
            },
            {
                "label": "Positive Folds",
                "value": (
                    f"{primary['positive_fold_count']} / {primary['fold_count']}"
                ),
                "note": f"minimum fold Δ {primary['minimum_fold_delta']:.6f}",
            },
            {
                "label": "F3 Δ",
                "value": f3_delta,
                "format": "number",
                "note": "unbounded 음수에서 bounded 양수로 전환",
            },
            {
                "label": "Submission",
                "value": "NOT CREATED",
                "note": "V3 remains incumbent",
            },
        ],
        "contract": summary["contract"],
        "robust_metrics": _records(robust_metrics),
        "fold_metrics": _records(fold_metrics),
        "pooled_metrics": _records(pooled_metrics),
        "correction_diagnostics": _records(result["correction_diagnostics"]),
        "ficr_transitions": _records(result["ficr_transitions"]),
        "decision": {
            "component_state": "STABLE_PORTFOLIO_CANDIDATE",
            "promotion_state": "G2_G3_CONFIRMATION_PENDING",
            "incumbent_run_id": summary["anchor_run_id"],
            "primary_candidate_id": primary_id,
            "shadow_candidate_id": contract.shadow.candidate_id,
            "reason": "G1에서 정책을 고정했으므로 독립 target 확인이 필요",
            "next_action": ("λ=.30, c=.08과 모든 학습 축을 고정해 G2/G3 확인"),
            "submission_authorized": False,
        },
        "integrity_checks": [
            {
                "check": "zero_fit_recomposition",
                "status": "PASS",
                "detail": "저장된 V3/TabM OOF만 사용; 신규 model fit 0회",
            },
            {
                "check": "primary_shadow_role",
                "status": "PASS",
                "detail": "c=.08만 판정, c=.06은 diagnostic shadow",
            },
            {
                "check": "clipping_order",
                "status": "PASS",
                "detail": "TabM clip → delta → cap → λ → final clip",
            },
            {
                "check": "input_prediction_bounds",
                "status": "PASS",
                "detail": "V3와 TabM 입력 prediction 모두 target capacity 범위",
            },
            {
                "check": "submission_guard",
                "status": "PASS",
                "detail": "test prediction·submission 미생성",
            },
        ],
        "input_sha256": summary["input_sha256"],
        "prediction_sha256": summary["prediction_sha256"],
        "artifacts": {
            "report_path": report_path.as_posix(),
            "report_ko_path": report_path.as_posix(),
            "fold_metrics_path": fold_metrics_path.as_posix(),
            "evaluator_path": "evaluate_tabm_v11_bounded.py",
            "contract_path": "configs/tabm_v11_bounded_contract.json",
            "artifact_dir": "reports/artifacts/tabm_v11_bounded_g1",
            "submission_path": None,
        },
        "report_path": report_path.as_posix(),
        "report_ko_path": report_path.as_posix(),
    }


def build_markdown_report(
    result: dict[str, Any],
    summary: dict[str, Any],
    *,
    contract: BoundedContract,
) -> str:
    fold = result["fold_metrics"].copy()
    robust = result["robust_metrics"].copy()
    pooled = result["pooled_metrics"].copy()
    correction = result["correction_diagnostics"].copy()
    primary = contract.primary.candidate_id
    shadow = contract.shadow.candidate_id

    lines = [
        "# TabM V1.1 Bounded Correction G1 Retrospective",
        "",
        "## 결론",
        "",
        "- 상태: `STABLE_PORTFOLIO_CANDIDATE / G2_G3_CONFIRMATION_PENDING / NO_SUBMISSION`",
        "- Primary: `λ=0.30`, `c=0.08`",
        "- Shadow: `λ=0.30`, `c=0.06` (`diagnostic_only`)",
        f"- Primary robust: `{summary['primary_result']['robust_score']:.6f}` "
        f"(V3 대비 `{summary['primary_result']['robust_delta_vs_v3']:+.6f}`)",
        f"- Positive fold: `{summary['primary_result']['positive_fold_count']}/"
        f"{summary['primary_result']['fold_count']}`",
        "",
        "저장된 G1 V3·TabM OOF만 재조합한 zero-fit 결과다. Primary는 unbounded "
        "30% blend보다 robust 절대값은 낮지만 F3 손실을 양수로 전환하고 세 fold의 "
        "방향을 모두 양수로 맞춘 안정성 후보다. G1 결과를 본 뒤 고정했으므로 G2/G3 "
        "확인 전에는 승격하거나 submission을 만들지 않는다.",
        "",
        "## 동결 정책",
        "",
        "```text",
        "P = clip(V3 + 0.30 × clip(TabM - V3, -0.08C, +0.08C), 0, C)",
        "```",
        "",
        "입력 TabM prediction은 seed별/모델별 capacity clip이 끝난 값으로 간주한다. "
        "그 뒤 V3 delta를 만들고 capacity fraction으로 대칭 제한한 다음 λ를 곱하고 "
        "마지막 capacity clip을 적용한다.",
        "",
        "## Fold별 결과",
        "",
        "| Fold | Candidate | Score | 1-nMAE | FiCR | MAE kWh | V3 Δ | Volume Δ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    order = ["v3", "unbounded_l030", primary, shadow]
    labels = {
        "v3": "V3",
        "unbounded_l030": "Unbounded λ=.30",
        primary: "Primary c=.08",
        shadow: "Shadow c=.06",
    }
    for fold_id in sorted(fold["fold_id"].unique()):
        rows = fold.loc[fold["fold_id"].eq(fold_id)].set_index("candidate")
        for candidate in order:
            row = rows.loc[candidate]
            lines.append(
                f"| {fold_id} | {labels[candidate]} | "
                f"{row['official_score']:.6f} | "
                f"{row['official_one_minus_nmae']:.6f} | "
                f"{row['official_ficr']:.6f} | {row['mae_kwh']:.2f} | "
                f"{row['score_delta_vs_v3']:+.6f} | "
                f"{100.0 * row['volume_ratio_vs_v3']:+.3f}% |"
            )
    lines.extend(
        [
            "",
            "## Robust 및 pooled",
            "",
            "| Candidate | Robust | Robust Δ | Positive folds | Minimum fold Δ | Pooled score | Pooled MAE kWh |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    robust_index = robust.set_index("candidate")
    pooled_index = pooled.set_index("candidate")
    for candidate in order:
        robust_row = robust_index.loc[candidate]
        pooled_row = pooled_index.loc[candidate]
        lines.append(
            f"| {labels[candidate]} | {robust_row['robust_score']:.6f} | "
            f"{robust_row['robust_delta_vs_v3']:+.6f} | "
            f"{int(robust_row['positive_fold_count'])}/{int(robust_row['fold_count'])} | "
            f"{robust_row['minimum_fold_delta']:+.6f} | "
            f"{pooled_row['official_score']:.6f} | {pooled_row['mae_kwh']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Correction 제한 진단",
            "",
            "| Fold | Candidate | Bound 적용 row | 비율 | Raw |delta| mean kWh |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in correction.itertuples(index=False):
        lines.append(
            f"| {row.fold_id} | {labels[row.candidate]} | "
            f"{row.bounded_row_count} | {100.0 * row.bounded_row_fraction:.3f}% | "
            f"{row.raw_delta_abs_mean_kwh:.2f} |"
        )
    primary_f3 = fold.loc[
        fold["fold_id"].eq("G12-F3") & fold["candidate"].eq(primary)
    ].iloc[0]
    unbounded_f3 = fold.loc[
        fold["fold_id"].eq("G12-F3") & fold["candidate"].eq("unbounded_l030")
    ].iloc[0]
    lines.extend(
        [
            "",
            "F3에서 unbounded는 score delta "
            f"`{unbounded_f3['score_delta_vs_v3']:+.6f}`, FiCR "
            f"`{unbounded_f3['official_ficr']:.6f}`이었고, primary는 score delta "
            f"`{primary_f3['score_delta_vs_v3']:+.6f}`, FiCR "
            f"`{primary_f3['official_ficr']:.6f}`으로 회복됐다.",
            "",
            "## Confirmation 계약",
            "",
            "G2/G3에서는 λ, c, clipping 순서, target capacity, TabM architecture, "
            "alpha, seed, epoch policy, V3 anchor와 V3 weight를 변경하지 않는다. "
            "Primary `c=.08`만 승격 판정에 사용하고 shadow `c=.06`은 결과와 관계없이 "
            "진단용으로 유지한다.",
            "",
            "다음 학습 단계는 alpha sweep이 아니라 S0 단일-window selector와 S1 "
            "3-window prequential robust selector 비교다. Calibration과 residual TabM은 "
            "이번 V2 실행 범위에서 제외한다.",
            "",
            "## 무결성",
            "",
            f"- Contract SHA-256: `{summary['input_sha256']['contract']}`",
            f"- Primary prediction SHA-256: `{summary['prediction_sha256'][primary]}`",
            f"- Shadow prediction SHA-256: `{summary['prediction_sha256'][shadow]}`",
            "- 신규 model fit: `0`",
            "- submission 생성: `false`",
            "",
        ]
    )
    return "\n".join(lines)


def write_publication(
    result: dict[str, Any],
    summary: dict[str, Any],
    *,
    contract: BoundedContract,
    report_path: Path,
    analysis_json_path: Path,
    fold_metrics_path: Path,
) -> None:
    for path in (report_path, analysis_json_path, fold_metrics_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    result["fold_metrics"].to_csv(fold_metrics_path, index=False)
    report_path.write_text(
        build_markdown_report(result, summary, contract=contract),
        encoding="utf-8",
    )
    payload = build_publication_payload(
        result,
        summary,
        contract=contract,
        report_path=report_path,
        fold_metrics_path=fold_metrics_path,
    )
    analysis_json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen zero-fit TabM V1.1 bounded portfolio."
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/tabm_v11_bounded_contract.json"),
    )
    parser.add_argument(
        "--anchor-oof",
        type=Path,
        default=Path("open/gbdt_weighted_ensemble_v3_models/oof_predictions.csv"),
    )
    parser.add_argument("--tabm-oof", type=Path, action="append", required=True)
    parser.add_argument("--target", choices=TARGET_COLS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-path", type=Path)
    parser.add_argument("--analysis-json-path", type=Path)
    parser.add_argument("--fold-metrics-path", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = BoundedContract.from_path(args.contract)
    anchor = pd.read_csv(args.anchor_oof, encoding="utf-8-sig")
    tabm_frames = [pd.read_csv(path) for path in args.tabm_oof]
    merged = merge_oof_sources(anchor, tabm_frames, target=args.target)
    result = evaluate(merged, target=args.target, contract=contract)
    summary = write_results(
        result,
        target=args.target,
        contract=contract,
        contract_path=args.contract,
        anchor_path=args.anchor_oof,
        tabm_paths=args.tabm_oof,
        output_dir=args.output_dir,
    )
    publication_paths = (
        args.report_path,
        args.analysis_json_path,
        args.fold_metrics_path,
    )
    if any(path is not None for path in publication_paths):
        if not all(path is not None for path in publication_paths):
            raise ValueError(
                "report, analysis JSON, and fold metrics publication paths "
                "must be supplied together"
            )
        write_publication(
            result,
            summary,
            contract=contract,
            report_path=args.report_path,
            analysis_json_path=args.analysis_json_path,
            fold_metrics_path=args.fold_metrics_path,
        )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
