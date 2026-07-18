from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from metrics_gbdt_v5 import summarize_official_metrics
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
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    day_blocks = {
        day: working.loc[working["_day"].eq(day)].drop(columns="_day") for day in days
    }

    rng = np.random.default_rng(int(seed))
    output: list[dict[str, object]] = []
    for replicate in range(int(repetitions)):
        sampled_indices = rng.integers(0, len(days), size=len(days))
        sampled = pd.concat(
            [day_blocks[days[index]] for index in sampled_indices],
            ignore_index=True,
        )
        base = sampled[["target", "actual"]].copy()
        base["prediction"] = sampled["prediction_b"].to_numpy(dtype=float)
        external = sampled[["target", "actual"]].copy()
        external["prediction"] = sampled["prediction_d"].to_numpy(dtype=float)
        delta = (
            summarize_official_metrics(external)["official_score"]
            - summarize_official_metrics(base)["official_score"]
        )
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
                "sampled_row_count": len(sampled),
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


def confirmation_decision(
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
