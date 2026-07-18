from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from compose_gbdt_v8_policies import (
    KEY_COLUMNS,
    PolicySpec,
    canonical_evaluation_key_sha256,
    compose_policy_arms,
    load_frozen_stage_catalog,
    paired_arm_metrics,
)
from metrics_gbdt_v5 import summarize_official_metrics
from validation_gbdt_v2 import CAPACITY_KWH
from v8_selective_external_rescue import V8Contract


CONFIRMATION_METRIC_COLUMNS = (
    "policy_id",
    "seed",
    "stage",
    "contrast",
    "official_rows",
    "official_score_delta",
    "one_minus_nmae_delta",
    "ficr_delta",
    "worst_hard_cohort_delta",
    "eligible",
)

BOOTSTRAP_COLUMNS = (
    "policy_id",
    "seed",
    "replicate",
    "contrast",
    "delta",
)

CONFIRMATION_MIGRATION_COLUMNS = (
    "policy_id",
    "seed",
    "from_price",
    "to_price",
    "row_count",
    "actual_mass",
    "settlement_delta",
)

_BOOTSTRAP_RUNTIME_COLUMNS = (
    "policy_id",
    "seed",
    "replicate",
    "stage",
    "stage_role",
    "contrast",
    "policy_hash",
    "sampled_day_count",
    "sampled_row_count",
    "delta",
)
_FROZEN_BOOTSTRAP_REPETITIONS = 1000
_FROZEN_BOOTSTRAP_SEED = 20260718

_CONFIRMATION_REQUIRED_COLUMNS = {
    "policy_id",
    "seed",
    "stage",
    "stage_role",
    "contrast",
    "policy_hash",
    "frozen_policy_hash",
    "duplicate_key_count",
    "mismatched_arm_key_count",
    "official_score_delta",
    "one_minus_nmae_delta",
    "ficr_delta",
    "worst_hard_cohort_delta",
    "actual_weighted_migration_net",
}

_RAW_CONTEXT_COLUMNS = (
    *KEY_COLUMNS,
    "capacity",
    "actual",
    "anchor_prediction",
    "base_only_prediction",
    "external_prediction",
    "native_gate_score",
    "external_gate_score",
    "stage",
    "stage_role",
)


@dataclass(frozen=True)
class FrozenF3PolicyCatalog:
    policy: PolicySpec
    catalog_sha256: str
    file_sha256: str
    f3_evaluation_key_sha256: str
    portfolio_context_key_sha256: str
    hard_cohort_contract: Mapping[str, Any]


def _single_non_null_string(values: pd.Series, name: str) -> str:
    if values.empty or values.isna().any():
        raise ValueError(f"{name} must be populated")
    unique = values.astype(str).unique()
    if len(unique) != 1 or not unique[0]:
        raise ValueError(f"{name} must contain one non-empty value")
    return str(unique[0])


def _require_finite(values: pd.Series, name: str) -> None:
    numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name} must be finite")


def _canonical_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        dict(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def f3_evaluation_key_sha256(rows: pd.DataFrame) -> str:
    return canonical_evaluation_key_sha256(rows)


def _load_frozen_f3_catalog(
    path: Path,
    trusted_file_sha256: str,
    contract: V8Contract,
) -> FrozenF3PolicyCatalog:
    path = Path(path)
    if not isinstance(trusted_file_sha256, str) or len(trusted_file_sha256) != 64:
        raise ValueError("trusted catalog file SHA-256 must be supplied independently")
    actual_file_sha = _file_sha256(path)
    if actual_file_sha != trusted_file_sha256:
        raise ValueError("frozen catalog file SHA-256 mismatch")
    payload = load_frozen_stage_catalog(path, contract)
    supplied_catalog_sha = payload["catalog_sha256"]
    key_sha = payload["f3_evaluation_key_sha256"]
    policy_payload = payload["policy"]
    if type(policy_payload) is not dict:
        raise ValueError("frozen catalog policy payload must be an object")
    expected_policy_fields = {
        "policy_id",
        "weight",
        "cap",
        "coverage",
        "contract_sha256",
        "detector_decision_sha256",
        "survivor_selection_sha256",
        "allowed_history_role",
    }
    if set(policy_payload) != expected_policy_fields:
        raise ValueError("frozen catalog policy schema mismatch")
    policy = PolicySpec(**policy_payload)
    if policy.contract_sha256 != contract.config_sha256:
        raise ValueError("frozen catalog contract SHA-256 mismatch")
    # compose_policy_arms performs the frozen weight/cap/coverage/domain checks.
    return FrozenF3PolicyCatalog(
        policy=policy,
        catalog_sha256=supplied_catalog_sha,
        file_sha256=actual_file_sha,
        f3_evaluation_key_sha256=key_sha,
        portfolio_context_key_sha256=payload["portfolio_context_key_sha256"],
        hard_cohort_contract=payload["hard_cohort_contract"],
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_header(path: Path, columns: tuple[str, ...]) -> None:
    _atomic_write_text(path, ",".join(columns) + "\n")


def paired_day_block_bootstrap(
    rows: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """Recompute the D-B official-score delta after whole-day resampling."""

    required = {
        "target",
        "forecast_kst_dtm",
        "actual",
        "prediction_b",
        "prediction_d",
        "stage",
        "stage_role",
        "policy_id",
        "policy_hash",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"missing bootstrap columns: {sorted(missing)}")
    if (
        int(repetitions) != _FROZEN_BOOTSTRAP_REPETITIONS
        or int(seed) != _FROZEN_BOOTSTRAP_SEED
    ):
        raise ValueError("bootstrap budget and seed must match the frozen V8 contract")
    if rows.empty:
        raise ValueError("bootstrap rows must not be empty")
    if not rows["stage"].eq("F3").all():
        raise ValueError("bootstrap accepts F3 rows only")
    if not rows["stage_role"].eq("heldout_confirmation").all():
        raise ValueError("bootstrap accepts held-out confirmation rows only")

    policy_id = _single_non_null_string(rows["policy_id"], "policy_id")
    policy_hash = _single_non_null_string(rows["policy_hash"], "policy_hash")
    timestamp = pd.to_datetime(rows["forecast_kst_dtm"], errors="raise")
    if timestamp.isna().any():
        raise ValueError("forecast_kst_dtm must not contain missing values")
    working = rows.copy()
    working["_day"] = timestamp.dt.normalize()
    days = tuple(sorted(working["_day"].unique()))
    if not days:
        raise ValueError("bootstrap requires at least one day")
    capacity = working["target"].map(CAPACITY_KWH)
    if capacity.isna().any():
        raise ValueError("bootstrap target capacity is unknown")
    actual = pd.to_numeric(working["actual"], errors="raise").to_numpy(dtype=float)
    prediction_b = pd.to_numeric(
        working["prediction_b"], errors="raise"
    ).to_numpy(dtype=float)
    prediction_d = pd.to_numeric(
        working["prediction_d"], errors="raise"
    ).to_numpy(dtype=float)
    capacity_values = capacity.to_numpy(dtype=float)
    if not np.isfinite(
        np.column_stack([actual, prediction_b, prediction_d, capacity_values])
    ).all():
        raise ValueError("bootstrap numeric inputs must be finite")
    working["_official"] = actual >= 0.10 * capacity_values
    working["_error_b"] = np.abs(prediction_b - actual) / capacity_values
    working["_error_d"] = np.abs(prediction_d - actual) / capacity_values
    working["_price_b"] = np.select(
        [working["_error_b"].le(0.06), working["_error_b"].le(0.08)],
        [4.0, 3.0],
        default=0.0,
    )
    working["_price_d"] = np.select(
        [working["_error_d"].le(0.06), working["_error_d"].le(0.08)],
        [4.0, 3.0],
        default=0.0,
    )
    official = working.loc[working["_official"]].copy()
    if official.empty:
        raise ValueError("bootstrap rows contain no official evaluation rows")
    official["_actual_price_b"] = official["actual"] * official["_price_b"]
    official["_actual_price_d"] = official["actual"] * official["_price_d"]
    daily = (
        official.groupby("_day", sort=True)
        .agg(
            official_rows=("actual", "size"),
            actual_mass=("actual", "sum"),
            error_b=("_error_b", "sum"),
            error_d=("_error_d", "sum"),
            settlement_b=("_actual_price_b", "sum"),
            settlement_d=("_actual_price_d", "sum"),
        )
        .reindex(days, fill_value=0.0)
    )
    total_rows_by_day = working.groupby("_day", sort=True).size().reindex(days).to_numpy()

    rng = np.random.default_rng(int(seed))
    output: list[dict[str, object]] = []
    for replicate in range(int(repetitions)):
        sampled_indices = rng.integers(0, len(days), size=len(days))
        sampled_stats = daily.iloc[sampled_indices].sum(axis=0)
        official_rows = float(sampled_stats["official_rows"])
        actual_mass = float(sampled_stats["actual_mass"])
        if official_rows <= 0.0 or actual_mass <= 0.0:
            raise ValueError("bootstrap replicate has no valid official score")
        score_b = 0.5 * (
            1.0 - float(sampled_stats["error_b"]) / official_rows
        ) + 0.5 * float(sampled_stats["settlement_b"]) / (4.0 * actual_mass)
        score_d = 0.5 * (
            1.0 - float(sampled_stats["error_d"]) / official_rows
        ) + 0.5 * float(sampled_stats["settlement_d"]) / (4.0 * actual_mass)
        delta = score_d - score_b
        if not np.isfinite(delta):
            raise ValueError("bootstrap replicate has no valid official score")
        output.append(
            {
                "policy_id": policy_id,
                "seed": int(seed),
                "replicate": replicate,
                "stage": "F3",
                "stage_role": "heldout_confirmation",
                "contrast": "D-B",
                "policy_hash": policy_hash,
                "sampled_day_count": len(days),
                "sampled_row_count": int(total_rows_by_day[sampled_indices].sum()),
                "delta": float(delta),
            }
        )
    return pd.DataFrame(output, columns=_BOOTSTRAP_RUNTIME_COLUMNS)


def material_opposite(metrics: Mapping[str, float], contract: V8Contract) -> bool:
    required = (
        "d_b_official_score_delta",
        "d_b_ficr_delta",
        "worst_hard_cohort_delta",
    )
    if any(key not in metrics for key in required):
        raise ValueError("material-opposite metrics are incomplete")
    values = {key: float(metrics[key]) for key in required}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("material-opposite metrics must be finite")
    return bool(
        values["d_b_official_score_delta"]
        <= float(contract.material_opposite["portfolio"])
        or values["d_b_ficr_delta"] <= float(contract.material_opposite["ficr"])
        or values["worst_hard_cohort_delta"]
        <= float(contract.material_opposite["hard_cohort"])
    )


def _sort_arm_rows(rows: pd.DataFrame) -> pd.DataFrame:
    result = rows.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    return result.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)


def _recompose_trusted_arm_rows(
    raw_f3_arm_rows: pd.DataFrame,
    catalog: FrozenF3PolicyCatalog,
    contract: V8Contract,
) -> pd.DataFrame:
    required = {*_RAW_CONTEXT_COLUMNS, "arm", "prediction"}
    missing = required.difference(raw_f3_arm_rows.columns)
    if missing:
        raise ValueError(f"trusted raw F3 arm rows are missing: {sorted(missing)}")
    if raw_f3_arm_rows.empty:
        raise ValueError("trusted raw F3 arm rows must not be empty")
    if set(raw_f3_arm_rows["arm"].astype(str)) != set("ABCD"):
        raise ValueError("trusted raw F3 evidence must contain A/B/C/D arms")
    if not raw_f3_arm_rows["stage"].eq("F3").all():
        raise ValueError("trusted raw evidence must contain F3 rows only")
    if not raw_f3_arm_rows["stage_role"].eq("heldout_confirmation").all():
        raise ValueError("trusted raw evidence must be held-out confirmation rows")
    if not raw_f3_arm_rows["target"].eq(contract.target).all():
        raise ValueError("trusted raw evidence target differs from V8 contract")
    capacity_values = pd.to_numeric(
        raw_f3_arm_rows["capacity"], errors="raise"
    ).to_numpy(dtype=float)
    expected_capacity = float(CAPACITY_KWH[contract.target])
    if not np.isfinite(capacity_values).all() or not np.equal(
        capacity_values, expected_capacity
    ).all():
        raise ValueError("trusted raw G3 capacity must match canonical target capacity")

    arms: dict[str, pd.DataFrame] = {}
    for arm in "ABCD":
        part = _sort_arm_rows(raw_f3_arm_rows.loc[raw_f3_arm_rows["arm"].eq(arm)])
        if part.duplicated(KEY_COLUMNS).any():
            raise ValueError(f"trusted raw F3 arm {arm} contains duplicate keys")
        arms[arm] = part
    reference_keys = arms["A"][KEY_COLUMNS]
    for arm in "BCD":
        if not reference_keys.equals(arms[arm][KEY_COLUMNS]):
            raise ValueError("trusted raw F3 arm keys are not exactly aligned")
        left = arms["A"][list(_RAW_CONTEXT_COLUMNS)].copy()
        right = arms[arm][list(_RAW_CONTEXT_COLUMNS)].copy()
        if not left.equals(right):
            raise ValueError("trusted raw F3 arm context is not exactly aligned")
    key_sha = f3_evaluation_key_sha256(arms["A"])
    if key_sha != catalog.f3_evaluation_key_sha256:
        raise ValueError("trusted raw F3 key fingerprint differs from frozen catalog")

    source = arms["A"][list(_RAW_CONTEXT_COLUMNS)].drop(
        columns=["stage", "stage_role"]
    )
    composed = compose_policy_arms(source, catalog.policy)
    for arm in "ABCD":
        observed = pd.to_numeric(arms[arm]["prediction"], errors="raise").to_numpy(
            dtype=float
        )
        expected = pd.to_numeric(
            composed[f"prediction_{arm}"], errors="raise"
        ).to_numpy(dtype=float)
        if not np.isfinite(observed).all() or not np.allclose(
            observed, expected, rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"arm {arm} clipped prediction differs from recomputation")
    capacity = composed["capacity"].to_numpy(dtype=float)
    predictions = composed[[f"prediction_{arm}" for arm in "ABCD"]].to_numpy(
        dtype=float
    )
    if (predictions < 0.0).any() or (predictions > capacity[:, None]).any():
        raise ValueError("recomputed arm prediction violates capacity clipping")
    composed["stage"] = "F3"
    composed["stage_role"] = "heldout_confirmation"
    composed["policy_id"] = catalog.policy.policy_id
    composed["policy_hash"] = catalog.catalog_sha256
    return composed


def _validated_unchanged_portfolio_rows(
    rows: pd.DataFrame,
    catalog: FrozenF3PolicyCatalog,
    g3_rows: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        *KEY_COLUMNS,
        "capacity",
        "actual",
        "anchor_prediction",
        "stage",
        "stage_role",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"unchanged portfolio rows are missing: {sorted(missing)}")
    result = rows.loc[:, list(required)].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    )
    if result.duplicated(KEY_COLUMNS).any():
        raise ValueError("unchanged portfolio rows contain duplicate keys")
    if set(result["target"].astype(str)) != {"kpx_group_1", "kpx_group_2"}:
        raise ValueError("unchanged portfolio must contain exactly G1/G2")
    if not result["stage"].eq("F3").all() or not result["stage_role"].eq(
        "heldout_confirmation"
    ).all():
        raise ValueError("unchanged portfolio rows must be held-out F3 evidence")
    numeric_columns = ["capacity", "actual", "anchor_prediction"]
    numeric = result[numeric_columns].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("unchanged portfolio numeric values must be finite")
    expected_capacity = result["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    if not np.equal(numeric["capacity"].to_numpy(), expected_capacity).all():
        raise ValueError("unchanged portfolio capacity must match canonical target capacity")
    if (
        (numeric["actual"] < 0.0).any()
        or (numeric["actual"] > numeric["capacity"]).any()
        or (numeric["anchor_prediction"] < 0.0).any()
        or (numeric["anchor_prediction"] > numeric["capacity"]).any()
    ):
        raise ValueError("unchanged portfolio actual/prediction must be capacity bounded")
    result[numeric_columns] = numeric
    if (
        canonical_evaluation_key_sha256(result)
        != catalog.portfolio_context_key_sha256
    ):
        raise ValueError("unchanged portfolio key fingerprint differs from frozen catalog")
    g3_timestamps = set(pd.to_datetime(g3_rows["forecast_kst_dtm"]))
    for target in ("kpx_group_1", "kpx_group_2"):
        observed = set(
            result.loc[result["target"].eq(target), "forecast_kst_dtm"]
        )
        if observed != g3_timestamps:
            raise ValueError("unchanged portfolio keys are not aligned to G3 F3 timestamps")
    for arm in "ABCD":
        result[f"prediction_{arm}"] = numeric["anchor_prediction"].to_numpy()
    return result


def _metric_delta(rows: pd.DataFrame, after: str, before: str) -> float:
    before_frame = rows[["target", "capacity", "actual", before]].rename(
        columns={before: "prediction"}
    )
    after_frame = rows[["target", "capacity", "actual", after]].rename(
        columns={after: "prediction"}
    )
    return float(
        summarize_official_metrics(after_frame)["official_score"]
        - summarize_official_metrics(before_frame)["official_score"]
    )


def _worst_hard_cohort_delta(
    rows: pd.DataFrame,
    hard_contract: Mapping[str, Any],
) -> float:
    capacity = rows["capacity"].to_numpy(dtype=float)
    actual = rows["actual"].to_numpy(dtype=float)
    anchor = rows["prediction_A"].to_numpy(dtype=float)
    error = np.abs(anchor - actual) / capacity
    signed = (anchor - actual) / capacity
    official = actual >= 0.10 * capacity
    nmae_threshold = float(hard_contract["nmae_loss"]["threshold"])
    ficr_threshold = float(hard_contract["ficr_loss"]["threshold"])
    anchor_price = np.select(
        [error <= 0.06, error <= 0.08], [4.0, 3.0], default=0.0
    )
    ficr_loss = actual * (4.0 - anchor_price)
    cohorts = (
        official & (signed > 0.08),
        official & (signed < -0.08),
        official & (error > 0.07) & (error <= 0.09),
        official & (error > 0.12),
        official & (error >= nmae_threshold),
        official & (ficr_loss >= ficr_threshold),
    )
    deltas = [
        _metric_delta(rows.loc[mask], "prediction_D", "prediction_A")
        for mask in cohorts
        if bool(mask.any())
    ]
    return min(deltas) if deltas else 0.0


def recompute_trusted_confirmation_evidence(
    raw_f3_arm_rows: pd.DataFrame,
    unchanged_portfolio_rows: pd.DataFrame,
    frozen_catalog_path: Path,
    trusted_catalog_file_sha256: str,
    contract: V8Contract,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    catalog = _load_frozen_f3_catalog(
        frozen_catalog_path, trusted_catalog_file_sha256, contract
    )
    g3_rows = _recompose_trusted_arm_rows(raw_f3_arm_rows, catalog, contract)
    unchanged = _validated_unchanged_portfolio_rows(
        unchanged_portfolio_rows, catalog, g3_rows
    )
    unchanged["policy_id"] = catalog.policy.policy_id
    unchanged["policy_hash"] = catalog.catalog_sha256
    portfolio_rows = pd.concat(
        [g3_rows, unchanged], ignore_index=True, sort=False
    )
    portfolio_paired = paired_arm_metrics(portfolio_rows)
    g3_paired = paired_arm_metrics(g3_rows)
    worst_hard = _worst_hard_cohort_delta(
        g3_rows, catalog.hard_cohort_contract
    )
    records: list[dict[str, object]] = []
    for contrast in ("D-A", "D-B"):
        source = portfolio_paired.loc[
            portfolio_paired["record_type"].eq("CONTRAST")
            & portfolio_paired["contrast"].eq(contrast)
        ].iloc[0]
        g3_source = g3_paired.loc[
            g3_paired["record_type"].eq("CONTRAST")
            & g3_paired["contrast"].eq(contrast)
        ].iloc[0]
        records.append(
            {
                "policy_id": catalog.policy.policy_id,
                "seed": int(contract.bootstrap["seed"]),
                "stage": "F3",
                "stage_role": "heldout_confirmation",
                "policy_hash": catalog.catalog_sha256,
                "frozen_policy_hash": catalog.catalog_sha256,
                "duplicate_key_count": 0,
                "mismatched_arm_key_count": 0,
                "contrast": contrast,
                "official_score_delta": float(source["official_score_delta"]),
                "one_minus_nmae_delta": float(source["one_minus_nmae_delta"]),
                "ficr_delta": float(source["ficr_delta"]),
                "worst_hard_cohort_delta": worst_hard,
                "actual_weighted_migration_net": float(
                    source["ficr_migration_delta"]
                ),
                "g3_official_score_delta": float(
                    g3_source["official_score_delta"]
                ),
                "g3_one_minus_nmae_delta": float(
                    g3_source["one_minus_nmae_delta"]
                ),
                "g3_ficr_delta": float(g3_source["ficr_delta"]),
                "hard_cohort_source_stage": str(
                    catalog.hard_cohort_contract["source_stage"]
                ),
                "hard_cohort_nmae_threshold": float(
                    catalog.hard_cohort_contract["nmae_loss"]["threshold"]
                ),
                "hard_cohort_ficr_threshold": float(
                    catalog.hard_cohort_contract["ficr_loss"]["threshold"]
                ),
            }
        )
    metrics = pd.DataFrame(records)
    bootstrap_rows = portfolio_rows[
        [
            "target",
            "forecast_kst_dtm",
            "actual",
            "stage",
            "stage_role",
            "policy_id",
            "policy_hash",
        ]
    ].copy()
    bootstrap_rows["prediction_b"] = portfolio_rows["prediction_B"].to_numpy(
        dtype=float
    )
    bootstrap_rows["prediction_d"] = portfolio_rows["prediction_D"].to_numpy(
        dtype=float
    )
    bootstrap = paired_day_block_bootstrap(
        bootstrap_rows,
        repetitions=int(contract.bootstrap["repetitions"]),
        seed=int(contract.bootstrap["seed"]),
    )
    return metrics, bootstrap


def _assert_recomputed_metrics_match(
    supplied: pd.DataFrame,
    recomputed: pd.DataFrame,
) -> None:
    if set(supplied.columns) != set(recomputed.columns):
        raise ValueError("supplied confirmation metrics schema differs from recomputed evidence")
    left = supplied.sort_values("contrast", kind="stable").reset_index(drop=True)
    right = recomputed.sort_values("contrast", kind="stable").reset_index(drop=True)
    string_columns = {
        "policy_id",
        "stage",
        "stage_role",
        "policy_hash",
        "frozen_policy_hash",
        "contrast",
        "hard_cohort_source_stage",
    }
    for column in left.columns:
        if column in string_columns:
            if not left[column].equals(right[column]):
                raise ValueError(f"supplied {column} differs from frozen catalog evidence")
        else:
            observed = pd.to_numeric(left[column], errors="raise").to_numpy(dtype=float)
            expected = pd.to_numeric(right[column], errors="raise").to_numpy(dtype=float)
            if not np.allclose(observed, expected, rtol=0.0, atol=1e-12):
                raise ValueError(
                    f"supplied {column} differs from internally recomputed evidence"
                )


def _assert_recomputed_bootstrap_match(
    supplied: pd.DataFrame,
    recomputed: pd.DataFrame,
) -> None:
    required = {
        "policy_id",
        "seed",
        "replicate",
        "stage",
        "stage_role",
        "contrast",
        "policy_hash",
        "delta",
    }
    if not required.issubset(supplied.columns):
        raise ValueError("supplied bootstrap schema is incomplete")
    left = supplied.loc[:, list(required)].sort_values("replicate").reset_index(drop=True)
    right = recomputed.loc[:, list(required)].sort_values("replicate").reset_index(drop=True)
    if len(left) != len(right):
        raise ValueError("supplied bootstrap differs from internally recomputed evidence")
    for column in required.difference({"delta"}):
        if not left[column].equals(right[column]):
            raise ValueError(
                f"supplied bootstrap {column} differs from frozen raw evidence"
            )
    if not np.allclose(
        left["delta"].to_numpy(dtype=float),
        right["delta"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-15,
    ):
        raise ValueError("supplied bootstrap differs from internally recomputed evidence")


def _validate_confirmation_inputs(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    contract: V8Contract,
) -> tuple[pd.Series, pd.Series, str, str]:
    missing = _CONFIRMATION_REQUIRED_COLUMNS.difference(metrics.columns)
    if missing:
        raise ValueError(f"missing confirmation metric columns: {sorted(missing)}")
    if len(metrics) != 2 or set(metrics["contrast"]) != {"D-A", "D-B"}:
        raise ValueError("confirmation requires exactly one D-A and one D-B row")
    if metrics["contrast"].duplicated().any():
        raise ValueError("confirmation contrast rows must be unique")
    if not metrics["stage"].eq("F3").all():
        raise ValueError("confirmation accepts F3 metrics only")
    if not metrics["stage_role"].eq("heldout_confirmation").all():
        raise ValueError("pooled or selection evidence cannot enter confirmation")
    if not pd.to_numeric(metrics["duplicate_key_count"], errors="raise").eq(0).all():
        raise ValueError("confirmation keys contain duplicates")
    if not pd.to_numeric(metrics["mismatched_arm_key_count"], errors="raise").eq(0).all():
        raise ValueError("confirmation arm keys differ")
    if not pd.to_numeric(metrics["seed"], errors="raise").eq(
        int(contract.bootstrap["seed"])
    ).all():
        raise ValueError("confirmation seed differs from frozen contract")
    for column in (
        "official_score_delta",
        "one_minus_nmae_delta",
        "ficr_delta",
        "worst_hard_cohort_delta",
        "actual_weighted_migration_net",
    ):
        _require_finite(metrics[column], column)
    if not np.allclose(
        pd.to_numeric(metrics["actual_weighted_migration_net"]).to_numpy(dtype=float),
        pd.to_numeric(metrics["ficr_delta"]).to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("FiCR migration does not reconcile with direct FiCR delta")
    policy_id = _single_non_null_string(metrics["policy_id"], "policy_id")
    policy_hash = _single_non_null_string(metrics["policy_hash"], "policy_hash")
    frozen_hash = _single_non_null_string(
        metrics["frozen_policy_hash"], "frozen_policy_hash"
    )
    if policy_hash != frozen_hash:
        raise ValueError("confirmation policy hash differs from frozen F3 catalog")

    required_bootstrap = {
        "policy_id",
        "seed",
        "replicate",
        "stage",
        "stage_role",
        "contrast",
        "policy_hash",
        "delta",
    }
    missing_bootstrap = required_bootstrap.difference(bootstrap.columns)
    if missing_bootstrap:
        raise ValueError(f"missing bootstrap columns: {sorted(missing_bootstrap)}")
    repetitions = int(contract.bootstrap["repetitions"])
    expected_seed = int(contract.bootstrap["seed"])
    if len(bootstrap) != repetitions:
        raise ValueError("bootstrap repetition count differs from frozen contract")
    if list(pd.to_numeric(bootstrap["replicate"], errors="raise")) != list(
        range(repetitions)
    ):
        raise ValueError("bootstrap replicates must be contiguous and ordered")
    if not pd.to_numeric(bootstrap["seed"], errors="raise").eq(expected_seed).all():
        raise ValueError("bootstrap seed differs from frozen contract")
    if not bootstrap["stage"].eq("F3").all():
        raise ValueError("bootstrap accepts F3 rows only")
    if not bootstrap["stage_role"].eq("heldout_confirmation").all():
        raise ValueError("bootstrap accepts held-out confirmation rows only")
    if not bootstrap["contrast"].eq("D-B").all():
        raise ValueError("bootstrap must evaluate D-B only")
    if _single_non_null_string(bootstrap["policy_id"], "bootstrap policy_id") != policy_id:
        raise ValueError("bootstrap policy differs from metrics")
    if (
        _single_non_null_string(bootstrap["policy_hash"], "bootstrap policy_hash")
        != policy_hash
    ):
        raise ValueError("bootstrap policy hash differs from frozen F3 catalog")
    _require_finite(bootstrap["delta"], "bootstrap delta")
    return (
        metrics.loc[metrics["contrast"].eq("D-A")].iloc[0],
        metrics.loc[metrics["contrast"].eq("D-B")].iloc[0],
        policy_id,
        policy_hash,
    )


def confirmation_gate_from_recomputed_evidence(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    contract: V8Contract,
) -> dict[str, object]:
    d_a, d_b, policy_id, policy_hash = _validate_confirmation_inputs(
        metrics, bootstrap, contract
    )
    bootstrap_delta = pd.to_numeric(bootstrap["delta"], errors="raise").to_numpy(
        dtype=float
    )
    lower_95 = float(np.quantile(bootstrap_delta, 0.025))
    positive_rate = float(np.mean(bootstrap_delta > 0.0))

    opposite = material_opposite(
        {
            "d_b_official_score_delta": float(d_b["official_score_delta"]),
            "d_b_ficr_delta": float(d_b["ficr_delta"]),
            "worst_hard_cohort_delta": float(
                metrics["worst_hard_cohort_delta"].min()
            ),
        },
        contract,
    )
    gates = {
        "d_a_portfolio": float(d_a["official_score_delta"])
        >= float(contract.deployment_gain_min),
        "d_b_external_incremental": float(d_b["official_score_delta"])
        >= float(contract.external_incremental_gain_min),
        "d_a_ficr": float(d_a["ficr_delta"]) > 0.0,
        "d_b_ficr": float(d_b["ficr_delta"]) > 0.0,
        "d_a_one_minus_nmae": float(d_a["one_minus_nmae_delta"]) >= -0.0002,
        "worst_hard_cohort": float(metrics["worst_hard_cohort_delta"].min())
        >= -0.002,
        "bootstrap_lower_95": lower_95 > 0.0,
        "migration_net": float(metrics["actual_weighted_migration_net"].min())
        > 0.0,
    }
    eligible = bool(all(gates.values()) and not opposite)
    if opposite:
        status = "HOLD_UNSTABLE_CONFIRMATION"
    elif eligible:
        status = "PASS_F3_CONFIRMATION"
    else:
        status = "HOLD_F3_GATE"
    return {
        "version": "gbdt_v8_confirmation_decision_v1",
        "phase": "PHASE4",
        "execution_state": "EXECUTED",
        "status": status,
        "selected_policy_id": policy_id,
        "policy_hash": policy_hash,
        "promotion_gate_evaluated": True,
        "promotion_eligible": eligible,
        "bootstrap_repetitions_executed": len(bootstrap),
        "bootstrap_lower_95": lower_95,
        "bootstrap_positive_rate": positive_rate,
        "bootstrap_positive_rate_is_descriptive": True,
        "material_opposite": opposite,
        "gates": gates,
        "test_prediction_authorized": eligible,
        "submission_authorized": False,
        "contract_sha256": contract.config_sha256,
    }


def confirmation_decision(
    metrics: pd.DataFrame,
    bootstrap: pd.DataFrame,
    contract: V8Contract,
    *,
    raw_f3_arm_rows: pd.DataFrame | None = None,
    unchanged_portfolio_rows: pd.DataFrame | None = None,
    frozen_catalog_path: Path | None = None,
    trusted_catalog_file_sha256: str | None = None,
) -> dict[str, object]:
    """Authorize promotion only from independently bound raw F3 evidence."""

    if (
        raw_f3_arm_rows is None
        or unchanged_portfolio_rows is None
        or frozen_catalog_path is None
        or trusted_catalog_file_sha256 is None
    ):
        raise ValueError(
            "trusted raw F3 arm rows, unchanged portfolio rows, frozen catalog, and independent file SHA are required"
        )
    recomputed_metrics, recomputed_bootstrap = recompute_trusted_confirmation_evidence(
        raw_f3_arm_rows,
        unchanged_portfolio_rows,
        frozen_catalog_path,
        trusted_catalog_file_sha256,
        contract,
    )
    _assert_recomputed_metrics_match(metrics, recomputed_metrics)
    _assert_recomputed_bootstrap_match(bootstrap, recomputed_bootstrap)
    decision = confirmation_gate_from_recomputed_evidence(
        recomputed_metrics, recomputed_bootstrap, contract
    )
    decision["trusted_catalog_file_sha256"] = trusted_catalog_file_sha256
    decision["raw_f3_evaluation_key_sha256"] = f3_evaluation_key_sha256(
        raw_f3_arm_rows.loc[raw_f3_arm_rows["arm"].eq("A")]
    )
    decision["unchanged_portfolio_key_sha256"] = canonical_evaluation_key_sha256(
        unchanged_portfolio_rows
    )
    decision["raw_evidence_recomputed"] = True
    return decision


def execute_phase4_confirmation(
    phase3_decision: Mapping[str, object],
    contract: V8Contract,
    *,
    output_dir: Path,
    f3_loader: Callable[..., object],
    trainer: Callable[..., object],
) -> dict[str, object]:
    """Close Phase 4 without touching F3 when Phase 3 produced no policy."""

    selected_policy = phase3_decision.get("selected_policy_id")
    opened = phase3_decision.get("phase3_opened") is True
    if opened and isinstance(selected_policy, str) and selected_policy:
        raise NotImplementedError(
            "open-policy confirmation is executed by the frozen training pipeline"
        )

    upstream_status = phase3_decision.get("status")
    upstream_closeout = phase3_decision.get("closeout_status")
    if not isinstance(upstream_closeout, str) or not upstream_closeout.startswith(
        "CLOSED_"
    ):
        if upstream_status in {
            "INSUFFICIENT_CONFIRMATORY_EVIDENCE",
            "NOT_OPENED_NO_SELECTED_DETECTOR",
        }:
            upstream_closeout = "CLOSED_INSUFFICIENT_CONFIRMATORY_EVIDENCE"
        else:
            upstream_closeout = "CLOSED_UPSTREAM_PHASE3_NOT_OPENED"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": output_dir / "gbdt_v8_confirmation_metrics.csv",
        "bootstrap": output_dir / "gbdt_v8_confirmation_bootstrap.csv",
        "migration": output_dir / "gbdt_v8_confirmation_migration.csv",
    }
    _atomic_write_header(paths["metrics"], CONFIRMATION_METRIC_COLUMNS)
    _atomic_write_header(paths["bootstrap"], BOOTSTRAP_COLUMNS)
    _atomic_write_header(paths["migration"], CONFIRMATION_MIGRATION_COLUMNS)

    decision = {
        "version": "gbdt_v8_confirmation_decision_v1",
        "phase": "PHASE4",
        "execution_state": "EXECUTED_NOT_OPENED",
        "status": "NOT_OPENED_NO_FROZEN_F3_POLICY",
        "upstream_phase3_status": upstream_status,
        "selected_policy_id": None,
        "confirmation_fit_count": 0,
        "bootstrap_repetitions_executed": 0,
        "f3_actual_accessed": False,
        "promotion_gate_evaluated": False,
        "promotion_eligible": False,
        "test_prediction_authorized": False,
        "submission_authorized": False,
        "closeout_status": upstream_closeout,
        "contract_sha256": contract.config_sha256,
        "phase3_decision_sha256": _canonical_sha256(phase3_decision),
        "metrics_sha256": _file_sha256(paths["metrics"]),
        "bootstrap_sha256": _file_sha256(paths["bootstrap"]),
        "migration_sha256": _file_sha256(paths["migration"]),
    }
    decision_path = output_dir / "gbdt_v8_confirmation_decision.json"
    _atomic_write_text(
        decision_path,
        json.dumps(decision, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    return decision
