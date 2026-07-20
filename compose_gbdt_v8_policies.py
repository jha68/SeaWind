from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import reconcile_migration_delta, summarize_official_metrics
from validation_gbdt_v2 import CAPACITY_KWH
from v8_selective_external_rescue import V8Contract, load_v8_contract


KEY_COLUMNS = ["target", "fold_id", "forecast_kst_dtm"]
F2_CONFIRMATION_HISTORY_START = pd.Timestamp("2024-01-01 00:00:00")
F2_CONFIRMATION_HISTORY_END = pd.Timestamp("2024-07-01 00:00:00")
F3_CONFIRMATION_START = pd.Timestamp("2024-07-01 00:00:00")
F3_CONFIRMATION_END = pd.Timestamp("2025-01-01 00:00:00")
POLICY_METRICS_COLUMNS = [
    "policy_id",
    "stage",
    "stage_role",
    "arm",
    "contrast",
    "official_rows",
    "official_score",
    "one_minus_nmae",
    "ficr",
    "delta",
    "selection_eligible",
]
POLICY_MIGRATION_COLUMNS = [
    "policy_id",
    "stage",
    "from_price",
    "to_price",
    "row_count",
    "actual_mass",
    "settlement_delta",
    "selection_eligible",
]


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    weight: float
    cap: float
    coverage: float
    contract_sha256: str
    detector_decision_sha256: str
    survivor_selection_sha256: str
    allowed_history_role: str = "F2_DETECTOR_VALID"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: Mapping[str, Any], hash_field: str) -> str:
    canonical = {key: value for key, value in payload.items() if key != hash_field}
    return hashlib.sha256(
        json.dumps(
            canonical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def canonical_evaluation_key_sha256(rows: pd.DataFrame) -> str:
    missing = set(KEY_COLUMNS).difference(rows.columns)
    if missing:
        raise ValueError(f"evaluation keys are missing: {sorted(missing)}")
    if rows.empty:
        raise ValueError("evaluation keys must not be empty")
    keys = rows.loc[:, KEY_COLUMNS].copy()
    for column in ("target", "fold_id"):
        if keys[column].isna().any() or keys[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"evaluation key {column} must be populated")
        keys[column] = keys[column].astype(str)
    keys["forecast_kst_dtm"] = pd.to_datetime(
        keys["forecast_kst_dtm"], errors="raise"
    )
    if keys["forecast_kst_dtm"].isna().any():
        raise ValueError("evaluation key timestamps must be populated")
    if keys.duplicated(KEY_COLUMNS).any():
        raise ValueError("evaluation keys contain duplicate rows")
    keys = keys.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)
    records = [
        {
            "target": str(row.target),
            "fold_id": str(row.fold_id),
            "forecast_kst_dtm": pd.Timestamp(row.forecast_kst_dtm).isoformat(),
        }
        for row in keys.itertuples(index=False)
    ]
    return hashlib.sha256(
        json.dumps(
            records,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_remove(path: Path) -> None:
    path = Path(path)
    if not path.exists():
        return
    tombstone = path.with_name(f".{path.name}.stale.{os.getpid()}")
    os.replace(path, tombstone)
    tombstone.unlink()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )


def _write_empty_csv(path: Path, columns: Sequence[str]) -> None:
    _atomic_write_text(path, pd.DataFrame(columns=list(columns)).to_csv(index=False))


def _validate_policy(policy: PolicySpec, contract: V8Contract | None = None) -> None:
    policy_values = (
        ("weight", policy.weight, {0.05, 0.10, 0.15, 0.20}),
        ("cap", policy.cap, {0.10, 0.15, 0.20}),
        ("coverage", policy.coverage, {0.05, 0.10, 0.20}),
    )
    if contract is not None:
        policy_values = (
            ("weight", policy.weight, set(contract.policy["weights"])),
            ("cap", policy.cap, set(contract.policy["caps"])),
            ("coverage", policy.coverage, set(contract.policy["coverage"])),
        )
        if policy.contract_sha256 != contract.config_sha256:
            raise ValueError("policy contract hash does not match frozen V8 contract")
    for label, value, allowed in policy_values:
        if not np.isfinite(value) or float(value) not in allowed:
            raise ValueError(f"policy {label} is outside the frozen domain")
    if not policy.policy_id.strip():
        raise ValueError("policy_id must be non-empty")
    if policy.allowed_history_role != "F2_DETECTOR_VALID":
        raise ValueError("policy may use only the F2 detector-valid role")
    for label, value in (
        ("contract", policy.contract_sha256),
        ("detector decision", policy.detector_decision_sha256),
        ("survivor selection", policy.survivor_selection_sha256),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"policy {label} hash must be non-empty")


def _ranked_application_mask(
    frame: pd.DataFrame,
    *,
    score_column: str,
    coverage: float,
) -> np.ndarray:
    score = pd.to_numeric(frame[score_column], errors="raise").astype(float)
    timestamps = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
    if not np.isfinite(score.to_numpy()).all():
        raise ValueError(f"{score_column} must be finite")
    count = max(1, int(np.ceil(len(frame) * coverage))) if len(frame) else 0
    ranked = pd.DataFrame(
        {"score": score.to_numpy(), "timestamp": timestamps.to_numpy(), "position": np.arange(len(frame))}
    ).sort_values(["score", "timestamp", "position"], ascending=[False, True, True], kind="stable")
    mask = np.zeros(len(frame), dtype=bool)
    mask[ranked.head(count)["position"].to_numpy(dtype=int)] = True
    return mask


def _bounded_prediction(
    anchor: np.ndarray,
    candidate: np.ndarray,
    capacity: np.ndarray,
    gate: np.ndarray,
    mask: np.ndarray,
    *,
    weight: float,
    cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_shift = candidate - anchor
    bounded_shift = np.clip(raw_shift, -cap * capacity, cap * capacity)
    applied_shift = mask.astype(float) * gate * weight * bounded_shift
    prediction = np.clip(anchor + applied_shift, 0.0, capacity)
    return prediction, bounded_shift, applied_shift


def compose_policy_arms(
    frame: pd.DataFrame,
    policy: PolicySpec,
    *,
    application_masks: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    _validate_policy(policy)
    required = {
        *KEY_COLUMNS,
        "capacity",
        "actual",
        "anchor_prediction",
        "base_only_prediction",
        "external_prediction",
        "native_gate_score",
        "external_gate_score",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"policy frame is missing columns: {sorted(missing)}")
    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError("policy frame contains duplicate evaluation keys")
    result = frame.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(result["forecast_kst_dtm"], errors="raise")
    numeric_columns = [
        "capacity",
        "actual",
        "anchor_prediction",
        "base_only_prediction",
        "external_prediction",
        "native_gate_score",
        "external_gate_score",
    ]
    numeric = result[numeric_columns].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("policy frame numeric inputs must be finite")
    if (numeric["capacity"] <= 0.0).any():
        raise ValueError("capacity must be positive")
    if (numeric[["native_gate_score", "external_gate_score"]] < 0.0).any().any() or (
        numeric[["native_gate_score", "external_gate_score"]] > 1.0
    ).any().any():
        raise ValueError("gate scores must be probabilities in [0,1]")

    if application_masks is None:
        native_mask = _ranked_application_mask(
            result, score_column="native_gate_score", coverage=policy.coverage
        )
        external_mask = _ranked_application_mask(
            result, score_column="external_gate_score", coverage=policy.coverage
        )
    else:
        if set(application_masks) != {"native", "external"}:
            raise ValueError("application_masks must contain native and external")
        native_mask = np.asarray(application_masks["native"])
        external_mask = np.asarray(application_masks["external"])
        if native_mask.dtype != bool or external_mask.dtype != bool:
            raise ValueError("application masks must be boolean")
        if native_mask.shape != (len(result),) or external_mask.shape != (len(result),):
            raise ValueError("application masks must align with policy rows")

    anchor = numeric["anchor_prediction"].to_numpy()
    capacity = numeric["capacity"].to_numpy()
    base = numeric["base_only_prediction"].to_numpy()
    external = numeric["external_prediction"].to_numpy()
    native_gate = numeric["native_gate_score"].to_numpy()
    external_gate = numeric["external_gate_score"].to_numpy()

    prediction_b, bounded_b, applied_b = _bounded_prediction(
        anchor,
        base,
        capacity,
        native_gate,
        native_mask,
        weight=policy.weight,
        cap=policy.cap,
    )
    prediction_c, bounded_c, applied_c = _bounded_prediction(
        anchor,
        base,
        capacity,
        external_gate,
        external_mask,
        weight=policy.weight,
        cap=policy.cap,
    )
    prediction_d, bounded_d, applied_d = _bounded_prediction(
        anchor,
        external,
        capacity,
        external_gate,
        external_mask,
        weight=policy.weight,
        cap=policy.cap,
    )
    result["policy_id"] = policy.policy_id
    result["prediction_A"] = anchor
    result["prediction_B"] = prediction_b
    result["prediction_C"] = prediction_c
    result["prediction_D"] = prediction_d
    result["bounded_shift_B"] = bounded_b
    result["bounded_shift_C"] = bounded_c
    result["bounded_shift_D"] = bounded_d
    result["applied_shift_B"] = applied_b
    result["applied_shift_C"] = applied_c
    result["applied_shift_D"] = applied_d
    result["active_B"] = native_mask
    result["active_C"] = external_mask
    result["active_D"] = external_mask
    result["arm_A_lineage"] = "FROZEN_ANCHOR"
    result["arm_B_lineage"] = "NATIVE_GATE+BASE_ONLY_RESIDUAL"
    result["arm_C_lineage"] = "EXTERNAL_GATE+BASE_ONLY_RESIDUAL"
    result["arm_D_lineage"] = "EXTERNAL_GATE+EXTERNAL_RESIDUAL"
    return result


def _metric_frame(rows: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    columns = ["target", "actual", prediction_column]
    if "capacity" in rows.columns:
        columns.insert(2, "capacity")
    return rows[columns].rename(
        columns={prediction_column: "prediction"}
    )


def paired_arm_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    required = {*KEY_COLUMNS, "actual", *(f"prediction_{arm}" for arm in "ABCD")}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"arm rows are missing columns: {sorted(missing)}")
    if rows.duplicated(KEY_COLUMNS).any():
        raise ValueError("arm rows contain duplicate evaluation keys")
    arm_metrics: dict[str, dict[str, float]] = {}
    records: list[dict[str, Any]] = []
    for arm in "ABCD":
        metrics = summarize_official_metrics(_metric_frame(rows, f"prediction_{arm}"))
        arm_metrics[arm] = metrics
        records.append(
            {
                "record_type": "ARM",
                "arm": arm,
                "contrast": None,
                "official_rows": int(metrics["official_eval_rows"]),
                "official_score": float(metrics["official_score"]),
                "one_minus_nmae": float(metrics["official_one_minus_nmae"]),
                "ficr": float(metrics["official_ficr"]),
                "official_score_delta": 0.0,
                "one_minus_nmae_delta": 0.0,
                "ficr_delta": 0.0,
                "ficr_migration_delta": 0.0,
            }
        )
    for contrast, after, before in (
        ("C-B", "C", "B"),
        ("D-C", "D", "C"),
        ("D-B", "D", "B"),
        ("D-A", "D", "A"),
    ):
        before_frame = _metric_frame(rows, f"prediction_{before}")
        after_frame = _metric_frame(rows, f"prediction_{after}")
        records.append(
            {
                "record_type": "CONTRAST",
                "arm": None,
                "contrast": contrast,
                "official_rows": int(arm_metrics[after]["official_eval_rows"]),
                "official_score": float(arm_metrics[after]["official_score"]),
                "one_minus_nmae": float(arm_metrics[after]["official_one_minus_nmae"]),
                "ficr": float(arm_metrics[after]["official_ficr"]),
                "official_score_delta": float(
                    arm_metrics[after]["official_score"]
                    - arm_metrics[before]["official_score"]
                ),
                "one_minus_nmae_delta": float(
                    arm_metrics[after]["official_one_minus_nmae"]
                    - arm_metrics[before]["official_one_minus_nmae"]
                ),
                "ficr_delta": float(
                    arm_metrics[after]["official_ficr"]
                    - arm_metrics[before]["official_ficr"]
                ),
                "ficr_migration_delta": float(
                    reconcile_migration_delta(before_frame, after_frame)
                ),
            }
        )
    return pd.DataFrame(records)


def select_single_policy(
    history: pd.DataFrame,
    catalog: Sequence[PolicySpec],
    contract: V8Contract,
) -> PolicySpec:
    required = {
        "policy_id",
        "stage",
        "stage_role",
        "d_minus_b_total",
        "d_minus_a_total",
        "ficr_migration_value",
        "correction_magnitude",
        "external_coverage",
    }
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"selection history is missing columns: {sorted(missing)}")
    if history.empty or not history["stage"].eq("F2").all():
        raise ValueError("policy selection may use F2 history only")
    if not history["stage_role"].eq("F2_DETECTOR_VALID").all():
        raise ValueError("policy selection may use F2 detector-valid history only")
    by_id = {policy.policy_id: policy for policy in catalog}
    if len(by_id) != len(catalog) or set(history["policy_id"]) != set(by_id):
        raise ValueError("selection history must contain exactly one row per catalog policy")
    if history["policy_id"].duplicated().any():
        raise ValueError("selection history contains duplicate policy rows")
    for policy in catalog:
        _validate_policy(policy, contract)
    numeric_columns = [
        "d_minus_b_total",
        "d_minus_a_total",
        "ficr_migration_value",
        "correction_magnitude",
        "external_coverage",
    ]
    numeric = history[numeric_columns].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("policy selection metrics must be finite")
    ranked = history.assign(**{column: numeric[column] for column in numeric_columns}).sort_values(
        [
            "d_minus_b_total",
            "d_minus_a_total",
            "ficr_migration_value",
            "correction_magnitude",
            "external_coverage",
            "policy_id",
        ],
        ascending=[False, False, False, True, True, True],
        kind="stable",
    )
    return by_id[str(ranked.iloc[0]["policy_id"])]


def _validated_inference_key_frame(
    rows: pd.DataFrame,
    *,
    label: str,
    expected_targets: set[str],
) -> pd.DataFrame:
    required = [*KEY_COLUMNS, "capacity"]
    if set(rows.columns) != set(required):
        raise ValueError(
            f"{label} must be inference-safe and contain exactly {required}"
        )
    result = rows.loc[:, required].copy()
    canonical_evaluation_key_sha256(result)
    targets = result["target"].astype(str)
    if set(targets) != expected_targets:
        expected = "G1/G2" if expected_targets == {"kpx_group_1", "kpx_group_2"} else "G3"
        raise ValueError(f"{label} must contain exactly {expected} targets")
    if not result["fold_id"].astype(str).eq("F3").all():
        raise ValueError(f"{label} must contain F3 rows only")
    capacity = pd.to_numeric(result["capacity"], errors="raise").astype(float)
    if not np.isfinite(capacity.to_numpy()).all():
        raise ValueError(f"{label} capacity must be finite")
    expected_capacity = targets.map(CAPACITY_KWH).astype(float)
    if not np.array_equal(capacity.to_numpy(), expected_capacity.to_numpy()):
        raise ValueError(f"{label} capacity must match canonical target capacity")
    result["capacity"] = capacity
    result["forecast_kst_dtm"] = _frozen_naive_timestamps(
        result["forecast_kst_dtm"],
        label=label,
        start=F3_CONFIRMATION_START,
        end=F3_CONFIRMATION_END,
        calendar_label="frozen F3 calendar",
    )
    return result


def _frozen_naive_timestamps(
    values: pd.Series,
    *,
    label: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    calendar_label: str,
) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.isna().any():
        raise ValueError(f"{label} timestamps must be populated")
    if timestamps.dt.tz is not None:
        raise ValueError(f"{label} timezone-aware timestamps are not allowed")
    if timestamps.lt(start).any() or timestamps.ge(end).any():
        raise ValueError(
            f"{label} must satisfy {calendar_label} [{start}, {end})"
        )
    return timestamps


def _validate_portfolio_alignment(
    f3_keys: pd.DataFrame,
    portfolio_keys: pd.DataFrame,
) -> None:
    expected_timestamps = set(f3_keys["forecast_kst_dtm"])
    for target in ("kpx_group_1", "kpx_group_2"):
        observed = set(
            portfolio_keys.loc[
                portfolio_keys["target"].astype(str).eq(target), "forecast_kst_dtm"
            ]
        )
        if observed != expected_timestamps:
            raise ValueError(
                "G1/G2 portfolio context keys must align exactly with G3 F3 timestamps"
            )


def _row_count_quantile_contract(
    rows: pd.DataFrame,
    *,
    loss: pd.Series,
    definition: str,
) -> dict[str, Any]:
    if len(rows) == 0:
        raise ValueError("F2 hard-cohort rows must not be empty")
    values = pd.to_numeric(loss, errors="raise").astype(float)
    if not np.isfinite(values.to_numpy()).all() or (values < 0.0).any():
        raise ValueError("F2 hard-cohort loss must be finite and non-negative")
    selected_count = max(1, int(np.ceil(len(rows) * 0.20)))
    ranked = pd.DataFrame(
        {
            "loss": values.to_numpy(),
            "forecast_kst_dtm": pd.to_datetime(
                rows["forecast_kst_dtm"], errors="raise"
            ).to_numpy(),
            "position": np.arange(len(rows)),
        }
    ).sort_values(
        ["loss", "forecast_kst_dtm", "position"],
        ascending=[False, True, True],
        kind="stable",
    )
    threshold = float(ranked.iloc[selected_count - 1]["loss"])
    greater_count = int(values.gt(threshold).sum())
    tie_count = int(values.eq(threshold).sum())
    return {
        "definition": definition,
        "threshold": threshold,
        "selected_row_count": selected_count,
        "greater_than_threshold_row_count": greater_count,
        "threshold_tie_row_count": tie_count,
        "selected_threshold_tie_row_count": selected_count - greater_count,
        "comparison": "loss_desc_then_timestamp_asc_top_row_count",
    }


def _freeze_hard_cohort_contract(rows: pd.DataFrame) -> dict[str, Any]:
    required = [*KEY_COLUMNS, "capacity", "actual", "anchor_prediction"]
    missing = set(required).difference(rows.columns)
    if missing:
        raise ValueError(f"F2 hard-cohort rows are missing: {sorted(missing)}")
    if set(rows.columns) != set(required):
        raise ValueError(f"F2 hard-cohort rows must contain exactly {required}")
    result = rows.loc[:, required].copy()
    if not result["target"].astype(str).eq("kpx_group_3").all():
        raise ValueError("F2 hard-cohort rows must contain G3 only")
    if not result["fold_id"].astype(str).eq("F2").all():
        raise ValueError("F2 hard-cohort rows must contain F2 only")
    result["forecast_kst_dtm"] = _frozen_naive_timestamps(
        result["forecast_kst_dtm"],
        label="F2 hard-cohort rows",
        start=F2_CONFIRMATION_HISTORY_START,
        end=F2_CONFIRMATION_HISTORY_END,
        calendar_label="frozen F2 calendar",
    )
    source_key_sha256 = canonical_evaluation_key_sha256(result)
    numeric_columns = ["capacity", "actual", "anchor_prediction"]
    numeric = result[numeric_columns].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("F2 hard-cohort numeric values must be finite")
    if not numeric["capacity"].eq(float(CAPACITY_KWH["kpx_group_3"])).all():
        raise ValueError("F2 hard-cohort capacity must match canonical G3 capacity")
    if (numeric["actual"] < 0.10 * numeric["capacity"]).any():
        raise ValueError("F2 hard-cohort rows must all be official evaluation rows")
    if (numeric["actual"] > numeric["capacity"]).any():
        raise ValueError("F2 hard-cohort actual must not exceed capacity")
    if (
        (numeric["anchor_prediction"] < 0.0).any()
        or (numeric["anchor_prediction"] > numeric["capacity"]).any()
    ):
        raise ValueError("F2 anchor prediction must be capacity clipped")
    error_rate = (
        numeric["anchor_prediction"] - numeric["actual"]
    ).abs() / numeric["capacity"]
    anchor_unit_price = np.select(
        [error_rate.to_numpy() <= 0.06, error_rate.to_numpy() <= 0.08],
        [4, 3],
        default=0,
    )
    ficr_loss = numeric["actual"] * (4 - anchor_unit_price)
    return {
        "version": "gbdt_v8_hard_cohort_contract_v1",
        "source_stage": "F2",
        "source_target": "kpx_group_3",
        "source_key_sha256": source_key_sha256,
        "source_row_count": int(len(result)),
        "quantile": 0.8,
        "tie_break": ["loss_desc", "forecast_kst_dtm_asc"],
        "nmae_loss": _row_count_quantile_contract(
            result,
            loss=error_rate,
            definition="abs(anchor_prediction-actual)/capacity",
        ),
        "ficr_loss": _row_count_quantile_contract(
            result,
            loss=ficr_loss,
            definition="actual*(4-anchor_unit_price)",
        ),
    }


def freeze_stage_catalog(
    stage: str,
    history_folds: tuple[str, ...],
    policy: PolicySpec,
    output: Path,
    *,
    contract: V8Contract,
    f3_evaluation_keys: pd.DataFrame,
    portfolio_context_keys: pd.DataFrame,
    f2_hard_cohort_rows: pd.DataFrame,
) -> Path:
    if stage != "F3":
        raise ValueError("only an F3 policy catalog may be frozen")
    if history_folds != ("F2",):
        raise ValueError("F3 catalog history must contain F2 only")
    _validate_policy(policy, contract)
    f3_keys = _validated_inference_key_frame(
        f3_evaluation_keys,
        label="F3 evaluation keys",
        expected_targets={"kpx_group_3"},
    )
    portfolio_keys = _validated_inference_key_frame(
        portfolio_context_keys,
        label="portfolio context keys",
        expected_targets={"kpx_group_1", "kpx_group_2"},
    )
    _validate_portfolio_alignment(f3_keys, portfolio_keys)
    hard_cohort_contract = _freeze_hard_cohort_contract(f2_hard_cohort_rows)
    payload: dict[str, Any] = {
        "version": "gbdt_v8_f3_policy_catalog_v1",
        "stage": "F3",
        "history_folds": ["F2"],
        "allowed_history_role": policy.allowed_history_role,
        "policy_count": 1,
        "f3_evaluation_key_sha256": canonical_evaluation_key_sha256(f3_keys),
        "portfolio_context_key_sha256": canonical_evaluation_key_sha256(
            portfolio_keys
        ),
        "hard_cohort_contract": hard_cohort_contract,
        "policy": asdict(policy),
    }
    payload["catalog_sha256"] = _canonical_sha256(payload, "catalog_sha256")
    _write_json(Path(output), payload)
    return Path(output)


def load_frozen_stage_catalog(path: Path, contract: V8Contract) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "version",
        "stage",
        "history_folds",
        "allowed_history_role",
        "policy_count",
        "f3_evaluation_key_sha256",
        "portfolio_context_key_sha256",
        "hard_cohort_contract",
        "policy",
        "catalog_sha256",
    }
    if type(payload) is not dict or set(payload) != required:
        raise ValueError("frozen stage catalog schema mismatch")
    if payload.get("catalog_sha256") != _canonical_sha256(payload, "catalog_sha256"):
        raise ValueError("frozen stage catalog canonical SHA mismatch")
    if (
        payload["version"] != "gbdt_v8_f3_policy_catalog_v1"
        or payload["stage"] != "F3"
        or payload["history_folds"] != ["F2"]
        or payload["allowed_history_role"] != "F2_DETECTOR_VALID"
        or type(payload["policy_count"]) is not int
        or payload["policy_count"] != 1
    ):
        raise ValueError("frozen stage catalog chronology mismatch")
    for field in ("f3_evaluation_key_sha256", "portfolio_context_key_sha256"):
        if not isinstance(payload[field], str) or len(payload[field]) != 64:
            raise ValueError(f"frozen stage catalog {field} is invalid")
    hard = payload["hard_cohort_contract"]
    hard_required = {
        "version",
        "source_stage",
        "source_target",
        "source_key_sha256",
        "source_row_count",
        "quantile",
        "tie_break",
        "nmae_loss",
        "ficr_loss",
    }
    if type(hard) is not dict or set(hard) != hard_required:
        raise ValueError("frozen hard-cohort contract schema mismatch")
    if (
        hard["version"] != "gbdt_v8_hard_cohort_contract_v1"
        or hard["source_stage"] != "F2"
        or hard["source_target"] != "kpx_group_3"
        or hard["quantile"] != 0.8
        or hard["tie_break"] != ["loss_desc", "forecast_kst_dtm_asc"]
        or type(hard["source_row_count"]) is not int
        or hard["source_row_count"] <= 0
        or not isinstance(hard["source_key_sha256"], str)
        or len(hard["source_key_sha256"]) != 64
    ):
        raise ValueError("frozen hard-cohort contract values are invalid")
    policy_payload = payload["policy"]
    if type(policy_payload) is not dict:
        raise ValueError("frozen stage policy must be an object")
    try:
        policy = PolicySpec(**policy_payload)
    except TypeError as exc:
        raise ValueError("frozen stage policy schema mismatch") from exc
    _validate_policy(policy, contract)
    return payload


def derive_phase3_execution(
    detector_decision_path: Path,
    survivor_manifest_path: Path,
    contract: V8Contract,
    *,
    output_dir: Path,
    config_dir: Path,
    f3_loader: Callable[[], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    detector_path = Path(detector_decision_path)
    survivor_path = Path(survivor_manifest_path)
    detector = json.loads(detector_path.read_text(encoding="utf-8"))
    survivor = json.loads(survivor_path.read_text(encoding="utf-8"))
    detector_selection = detector.get("phase2_selection_sha256")
    survivor_selection = survivor.get("selection_sha256")
    if (
        not isinstance(detector_selection, str)
        or not detector_selection
        or detector_selection != survivor_selection
    ):
        raise ValueError("Task 4/Task 5 selection SHA mismatch")
    is_open = detector.get("phase3_opened") is True and isinstance(
        detector.get("selected_detector"), str
    ) and bool(detector["selected_detector"].strip())
    if is_open:
        raise RuntimeError("open Phase 3 policy evaluation is not a closed-path lifecycle")

    output_dir = Path(output_dir)
    config_dir = Path(config_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    for name in ("gbdt_v8_f2_policy_catalog.json", "gbdt_v8_f3_policy_catalog.json"):
        _atomic_remove(config_dir / name)

    metrics_path = output_dir / "gbdt_v8_policy_metrics.csv"
    migration_path = output_dir / "gbdt_v8_policy_migration.csv"
    decision_path = output_dir / "gbdt_v8_phase3_decision.json"
    _write_empty_csv(metrics_path, POLICY_METRICS_COLUMNS)
    _write_empty_csv(migration_path, POLICY_MIGRATION_COLUMNS)
    output_hashes = {
        "policy_metrics": _file_sha256(metrics_path),
        "policy_migration": _file_sha256(migration_path),
    }
    upstream_status = detector.get("status")
    if upstream_status == "INSUFFICIENT_CONFIRMATORY_EVIDENCE":
        closeout_status = "CLOSED_INSUFFICIENT_CONFIRMATORY_EVIDENCE"
        closeout_reason = "UPSTREAM_F2_POSITIVE_ROW_FLOOR_FAILED"
    else:
        closeout_status = "CLOSED_UPSTREAM_PHASE2_NOT_OPENED"
        closeout_reason = "UPSTREAM_DETECTOR_NOT_SELECTED"
    upstream_hashes = {
        "contract_sha256": contract.config_sha256,
        "phase2_survivor_file_sha256": _file_sha256(survivor_path),
        "phase2_survivor_selection_sha256": survivor.get("selection_sha256"),
        "detector_decision_file_sha256": _file_sha256(detector_path),
        "detector_catalog_sha256": detector.get("catalog_sha256"),
        "detector_phase2_selection_sha256": detector.get("phase2_selection_sha256"),
        "detector_source_artifact_hashes": detector.get("source_artifact_hashes", {}),
        "detector_output_artifact_hashes": detector.get("output_artifact_hashes", {}),
    }
    decision: dict[str, Any] = {
        "version": "gbdt_v8_phase3_decision_v1",
        "phase": "PHASE3",
        "execution_state": "EXECUTED_NOT_OPENED",
        "status": "NOT_OPENED_NO_SELECTED_DETECTOR",
        "upstream_status": upstream_status,
        "upstream_evidence_floor": detector.get("evidence_floor", {}),
        "phase3_opened": False,
        "selected_detector": None,
        "evaluated_policy_count": 0,
        "f3_policy_count": 0,
        "f3_actual_accessed": False,
        "policy_catalog_created": False,
        "promotion_eligible": False,
        "submission_authorized": False,
        "closeout_status": closeout_status,
        "closeout_reason": closeout_reason,
        "upstream_hashes": upstream_hashes,
        "output_artifact_hashes": output_hashes,
    }
    _write_json(decision_path, decision)
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description="Compose or close V8 Phase 3 policies")
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/gbdt_v8_hard_row_contract.json"),
    )
    parser.add_argument(
        "--detector-decision",
        type=Path,
        default=Path("reports/analysis_runs/gbdt_v8_detector_decision.json"),
    )
    parser.add_argument(
        "--survivors",
        type=Path,
        default=Path("configs/gbdt_v8_phase2_survivors.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/analysis_runs")
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    args = parser.parse_args()
    decision = derive_phase3_execution(
        args.detector_decision,
        args.survivors,
        load_v8_contract(args.contract),
        output_dir=args.output_dir,
        config_dir=args.config_dir,
    )
    print(json.dumps(decision, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "POLICY_METRICS_COLUMNS",
    "POLICY_MIGRATION_COLUMNS",
    "PolicySpec",
    "canonical_evaluation_key_sha256",
    "compose_policy_arms",
    "derive_phase3_execution",
    "freeze_stage_catalog",
    "load_frozen_stage_catalog",
    "paired_arm_metrics",
    "select_single_policy",
]
