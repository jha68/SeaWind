from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from train_gbdt_weight_sweep_v3 import WeightSweepSpec
from weights_gbdt_v3 import WeightPolicy


ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG = Path("configs/gbdt_g3_version_a_catalog.json")
DEFAULT_FAMILY_CATALOG = Path(
    "configs/gbdt_g3_version_a_family_transfer_catalog.json"
)
G3_TARGET = "kpx_group_3"
CONFIRMATION_RANDOM_STATE = 20260718
CONFIRMATION_BOOTSTRAP_REPLICATES = 1000

FAMILY_SETTINGS: dict[str, dict[str, Any]] = {
    "lightgbm": {
        "objective": "regression_l1",
        "feature_family": "spatial_full_hardened",
        "max_estimators": 1400,
        "learning_rate": 0.035,
        "policy": WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
    },
    "catboost": {
        "objective": "MAE",
        "feature_family": "spatial_full",
        "max_estimators": 900,
        "learning_rate": 0.04,
        "policy": WeightPolicy(kind="generation", alpha=2.75),
    },
    "xgboost": {
        "objective": "reg:absoluteerror",
        "feature_family": "spatial_full",
        "max_estimators": 1000,
        "learning_rate": 0.04,
        "policy": WeightPolicy(kind="generation", alpha=2.75),
    },
}

FAMILY_TRANSFER_CATALOG_VERSION = "gbdt_g3_version_a_family_transfer_catalog_v1"
FAMILY_TRANSFER_HISTORY = {
    "F2": ("F1",),
    "F3": ("F1", "F2"),
    "FINAL": ("F1", "F2", "F3"),
}
FAMILY_TRANSFER_ANCHORS = {
    "catboost": "cat_g3_genw_a275_v3",
    "xgboost": "xgb_g3_genw_a275_v3",
}
FAMILY_TRANSFER_RUN_PREFIX = {"catboost": "cat", "xgboost": "xgb"}


@dataclass(frozen=True)
class ConfirmationFit:
    run_id: str
    family: str
    target: str
    random_state: int
    parent_run_id: str


def confirmation_plan(decision: Mapping[str, Any]) -> tuple[ConfirmationFit, ...]:
    """Freeze the seed pair used by A5 before outcomes are read."""

    eligible = tuple(str(value) for value in decision.get("eligible_candidates", ()))
    if not (
        str(decision.get("status", "")) == "A4_COMPLETE"
        and str(decision.get("final_decision", "")) == "PROMOTE_LOCAL_ONLY"
        and str(decision.get("selected_composition", "")) == "cat_only"
        and "cat_only" in eligible
    ):
        return ()
    return (
        ConfirmationFit(
            run_id="g3a_cat_diversity_confirm_control_seed_42_current_env",
            family="catboost",
            target=G3_TARGET,
            random_state=42,
            parent_run_id="g3a_cat_diversity",
        ),
        ConfirmationFit(
            run_id="g3a_cat_diversity_confirm_seed_20260718",
            family="catboost",
            target=G3_TARGET,
            random_state=CONFIRMATION_RANDOM_STATE,
            parent_run_id="g3a_cat_diversity",
        ),
    )


def confirmation_environment_fingerprint(config: Mapping[str, Any]) -> str:
    required = (
        "software_versions",
        "training_row_fingerprint",
        "feature_schema_hashes_by_stage",
        "feature_dtype_hashes_by_stage",
        "fold_schema_fingerprint",
        "catalog_sha256",
        "selection_sha256",
    )
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError(f"confirmation environment is incomplete: {missing}")
    payload = {key: config[key] for key in required}
    return _canonical_payload_sha256(payload)


def require_matching_confirmation_environment(
    control_config: Mapping[str, Any],
    seed_config: Mapping[str, Any],
) -> str:
    control = confirmation_environment_fingerprint(control_config)
    confirmation = confirmation_environment_fingerprint(seed_config)
    if control != confirmation:
        raise ValueError("confirmation environment mismatch between seed pair")
    return control


@contextmanager
def _temporary_model_random_state(random_state: int):
    """Temporarily override the model factory seed without widening its API."""

    import train_gbdt_candidates_v2 as candidate_module

    previous = int(candidate_module.RANDOM_STATE)
    candidate_module.RANDOM_STATE = int(random_state)
    try:
        yield
    finally:
        candidate_module.RANDOM_STATE = previous


@dataclass(frozen=True)
class FrozenLGBSurvivors:
    parent_catalog_sha256: str
    selection_sha256: str
    selection_history: Mapping[str, tuple[str, ...]]
    direct_block_map: Mapping[str, tuple[str, ...]]
    direct_source_atomic_evidence: Mapping[str, Any]
    diversity_block_map: Mapping[str, tuple[str, ...]] | None = None
    diversity_source_atomic_evidence: Mapping[str, Any] | None = None

    def selected_from(self, history_folds: Sequence[str]) -> tuple[str, ...]:
        history = tuple(str(fold) for fold in history_folds)
        for stage, expected in self.selection_history.items():
            if tuple(expected) == history:
                return tuple(self.direct_block_map[stage])
        raise ValueError(f"No frozen LGB selection for history {history}")


@dataclass(frozen=True)
class FamilyTransferCandidate:
    run_id: str
    family: str
    target: str
    survivor_role: str
    anchor_run_id: str
    slot_weight: float
    blocks_by_stage: Mapping[str, tuple[str, ...]]
    expected_schema_hashes_by_stage: Mapping[str, str]
    selection_history_folds: Mapping[str, str]
    source_atomic_evidence: Mapping[str, Any]
    selection_sha256: str

    @property
    def blocks(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                block
                for stage in ("F2", "F3", "FINAL")
                for block in self.blocks_by_stage[stage]
            )
        )


@dataclass(frozen=True)
class FamilyTransferCatalog:
    version: str
    target: str
    parent_catalog_sha256: str
    selection_sha256: str
    selection_history: Mapping[str, tuple[str, ...]]
    direct_block_map: Mapping[str, tuple[str, ...]]
    diversity_block_map: Mapping[str, tuple[str, ...]] | None
    candidates: tuple[FamilyTransferCandidate, ...]
    catalog_sha256: str

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("selection_history", "direct_block_map"):
            payload[key] = {stage: list(value) for stage, value in payload[key].items()}
        if payload["diversity_block_map"] is not None:
            payload["diversity_block_map"] = {
                stage: list(value)
                for stage, value in payload["diversity_block_map"].items()
            }
        return payload


def _canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("catalog_sha256", None)
    encoded = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_family_transfer_catalog(
    lgb_survivors: FrozenLGBSurvivors,
    *,
    expected_schema_hashes_by_family: Mapping[
        str, Mapping[str, Mapping[str, str]]
    ],
) -> FamilyTransferCatalog:
    for stage, expected in FAMILY_TRANSFER_HISTORY.items():
        observed = tuple(lgb_survivors.selection_history.get(stage, ()))
        if observed != expected:
            if stage == "F2":
                raise ValueError("F2 transfer selection must use F1 only")
            raise ValueError(
                f"{stage} transfer selection must use {'|'.join(expected)} only"
            )
    direct_map = {
        stage: tuple(lgb_survivors.selected_from(history))
        for stage, history in FAMILY_TRANSFER_HISTORY.items()
    }
    diversity_map = (
        {
            stage: tuple(lgb_survivors.diversity_block_map[stage])
            for stage in FAMILY_TRANSFER_HISTORY
        }
        if lgb_survivors.diversity_block_map is not None
        else None
    )
    candidates: list[FamilyTransferCandidate] = []
    selection_history_folds = {
        stage: "|".join(history)
        for stage, history in FAMILY_TRANSFER_HISTORY.items()
    }
    for family in ("catboost", "xgboost"):
        if family not in expected_schema_hashes_by_family:
            raise ValueError(f"Missing expected schemas for {family}")
        prefix = FAMILY_TRANSFER_RUN_PREFIX[family]
        schemas = expected_schema_hashes_by_family[family]
        roles: list[tuple[str, Mapping[str, tuple[str, ...]], Mapping[str, Any]]] = [
            ("native", {stage: () for stage in FAMILY_TRANSFER_HISTORY}, {}),
            ("direct", direct_map, lgb_survivors.direct_source_atomic_evidence),
        ]
        if diversity_map is not None:
            roles.append(
                (
                    "diversity",
                    diversity_map,
                    dict(lgb_survivors.diversity_source_atomic_evidence or {}),
                )
            )
        for role, block_map, evidence in roles:
            expected_schemas = schemas.get(role)
            if expected_schemas is None or set(expected_schemas) != set(
                FAMILY_TRANSFER_HISTORY
            ):
                raise ValueError(f"{family}/{role}: incomplete expected schemas")
            run_id = (
                f"g3a_{prefix}_native_replay"
                if role == "native"
                else f"g3a_{prefix}_{role}"
            )
            candidates.append(
                FamilyTransferCandidate(
                    run_id=run_id,
                    family=family,
                    target=G3_TARGET,
                    survivor_role=role,
                    anchor_run_id=FAMILY_TRANSFER_ANCHORS[family],
                    slot_weight=float(
                        0.60 if family == "catboost" else 0.35
                    ),
                    blocks_by_stage={
                        stage: tuple(block_map[stage])
                        for stage in FAMILY_TRANSFER_HISTORY
                    },
                    expected_schema_hashes_by_stage={
                        stage: str(expected_schemas[stage])
                        for stage in FAMILY_TRANSFER_HISTORY
                    },
                    selection_history_folds=selection_history_folds,
                    source_atomic_evidence=dict(evidence),
                    selection_sha256=lgb_survivors.selection_sha256,
                )
            )
    provisional = FamilyTransferCatalog(
        version=FAMILY_TRANSFER_CATALOG_VERSION,
        target=G3_TARGET,
        parent_catalog_sha256=lgb_survivors.parent_catalog_sha256,
        selection_sha256=lgb_survivors.selection_sha256,
        selection_history=dict(FAMILY_TRANSFER_HISTORY),
        direct_block_map=direct_map,
        diversity_block_map=diversity_map,
        candidates=tuple(candidates),
        catalog_sha256="",
    )
    digest = _canonical_payload_sha256(provisional.to_payload())
    return replace(provisional, catalog_sha256=digest)


def load_family_transfer_catalog(path: Path) -> FamilyTransferCatalog:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Family transfer catalog must be a JSON object")
    if payload.get("catalog_sha256") != _canonical_payload_sha256(payload):
        raise ValueError("Family transfer catalog SHA256 mismatch")
    if payload.get("version") != FAMILY_TRANSFER_CATALOG_VERSION:
        raise ValueError("Family transfer catalog version mismatch")
    candidates = tuple(
        FamilyTransferCandidate(
            **{
                **row,
                "blocks_by_stage": {
                    stage: tuple(blocks)
                    for stage, blocks in row["blocks_by_stage"].items()
                },
            }
        )
        for row in payload.get("candidates", ())
    )
    external_counts = {
        family: sum(
            row.family == family and row.survivor_role != "native"
            for row in candidates
        )
        for family in FAMILY_TRANSFER_ANCHORS
    }
    if any(count > 2 for count in external_counts.values()):
        raise ValueError("Family transfer catalog exceeds two survivors per family")
    return FamilyTransferCatalog(
        version=str(payload["version"]),
        target=str(payload["target"]),
        parent_catalog_sha256=str(payload["parent_catalog_sha256"]),
        selection_sha256=str(payload["selection_sha256"]),
        selection_history={
            stage: tuple(folds)
            for stage, folds in payload["selection_history"].items()
        },
        direct_block_map={
            stage: tuple(blocks)
            for stage, blocks in payload["direct_block_map"].items()
        },
        diversity_block_map=(
            {
                stage: tuple(blocks)
                for stage, blocks in payload["diversity_block_map"].items()
            }
            if payload.get("diversity_block_map") is not None
            else None
        ),
        candidates=candidates,
        catalog_sha256=str(payload["catalog_sha256"]),
    )


def family_artifact_signature(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("artifact_signature", None)
    encoded = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def family_artifact_reproducibility_contract_complete(
    config: Mapping[str, Any],
) -> bool:
    required = (
        "catalog_sha256",
        "selection_sha256",
        "candidate",
        "model_spec",
        "blocks_by_stage",
        "feature_schema_hashes_by_stage",
        "feature_dtype_hashes_by_stage",
        "training_row_fingerprint",
        "fold_schema_fingerprint",
        "expected_oof_key_fingerprint",
        "software_versions",
        "seed_thread_contract",
    )
    if not all(config.get(key) for key in required):
        return False
    signature = str(config.get("artifact_signature", ""))
    return bool(signature and signature == family_artifact_signature(config))


def freeze_lgb_survivors(
    root: Path,
    *,
    parent_catalog_path: Path | None = None,
    selection_path: Path | None = None,
) -> FrozenLGBSurvivors:
    """Freeze direct and forward-safe diversity maps from stored LGB evidence."""

    from evaluate_g3_external_version_a import pooled_metrics_on_folds

    root = Path(root).resolve()
    parent_catalog_path = parent_catalog_path or (
        root / "configs" / "gbdt_g3_version_a_catalog.json"
    )
    selection_path = selection_path or (
        root
        / "reports"
        / "analysis_runs"
        / "gbdt_g3_version_a_forward_selection.csv"
    )
    parent_payload = json.loads(parent_catalog_path.read_text(encoding="utf-8"))
    parent_hash = str(parent_payload.get("catalog_sha256", ""))
    if not parent_hash:
        raise ValueError("Parent G3 Version A catalog has no hash")
    selection = _read_csv(selection_path)
    expected_history = {
        stage: "|".join(history)
        for stage, history in FAMILY_TRANSFER_HISTORY.items()
    }
    if set(selection["evaluation_fold"].astype(str)) != set(expected_history):
        raise ValueError("Forward selection stages are incomplete")
    direct_map: dict[str, tuple[str, ...]] = {}
    selection_evidence: dict[str, Any] = {}
    for stage, history in expected_history.items():
        row = selection.loc[selection["evaluation_fold"].astype(str).eq(stage)]
        if len(row) != 1 or str(row.iloc[0]["history_folds"]) != history:
            raise ValueError(f"{stage} forward selection history is stale")
        block = str(row.iloc[0]["selected_block"])
        if not block:
            raise ValueError(f"{stage} direct survivor is missing")
        direct_map[stage] = (block,)
        selection_evidence[stage] = {
            "selected_candidate": str(row.iloc[0]["selected_candidate"]),
            "selected_block": block,
            "selected_schema_hash": str(row.iloc[0]["selected_schema_hash"]),
            "history_official_score_delta": float(
                row.iloc[0]["history_official_score_delta"]
            ),
            "history_ficr_delta": float(row.iloc[0]["history_ficr_delta"]),
        }

    artifact_root = root / "reports" / "artifacts"
    anchor = _g3_part(
        _read_csv(
            root
            / "open"
            / "lgb_spatial_l1_mixed_a225_b025_v3_models"
            / "oof_predictions.csv"
        )
    )
    direct_frames = {
        stage: pd.read_parquet(
            artifact_root
            / selection_evidence[stage]["selected_candidate"]
            / "oof_predictions.parquet"
        )
        for stage in FAMILY_TRANSFER_HISTORY
    }
    diversity_run_id = "g3a_lgb_both_full_ext"
    diversity_blocks = (
        "gefs_mean",
        "gefs_spread",
        "kma_safe",
        "ecmwf_det_g3",
        "ecmwf_enfo_g3",
        "ecmwf_thermo_g3",
    )
    diversity_oof = pd.read_parquet(
        artifact_root / diversity_run_id / "oof_predictions.parquet"
    )
    diversity_map: dict[str, tuple[str, ...]] = {}
    diversity_evidence: dict[str, Any] = {
        "run_id": diversity_run_id,
        "selection_rule": (
            "pooled_score_delta>=0 and residual correlation improvement>=0.005"
        ),
        "stages": {},
    }
    for stage, history in FAMILY_TRANSFER_HISTORY.items():
        direct_metrics = pooled_metrics_on_folds(
            direct_frames[stage], anchor, history
        )
        diversity_metrics = pooled_metrics_on_folds(
            diversity_oof, anchor, history
        )
        margin = float(
            direct_metrics["official_residual_correlation"]
            - diversity_metrics["official_residual_correlation"]
        )
        eligible = bool(
            float(diversity_metrics["official_score_delta"]) >= 0.0
            and margin >= 0.005
        )
        diversity_map[stage] = diversity_blocks if eligible else ()
        diversity_evidence["stages"][stage] = {
            "history_folds": list(history),
            "pooled_score_delta": float(
                diversity_metrics["official_score_delta"]
            ),
            "direct_residual_correlation": float(
                direct_metrics["official_residual_correlation"]
            ),
            "diversity_residual_correlation": float(
                diversity_metrics["official_residual_correlation"]
            ),
            "residual_correlation_improvement": margin,
            "eligible": eligible,
        }
    if not any(diversity_map.values()):
        frozen_diversity_map: Mapping[str, tuple[str, ...]] | None = None
        frozen_diversity_evidence: Mapping[str, Any] | None = None
    else:
        frozen_diversity_map = diversity_map
        frozen_diversity_evidence = diversity_evidence
    return FrozenLGBSurvivors(
        parent_catalog_sha256=parent_hash,
        selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        selection_history=dict(FAMILY_TRANSFER_HISTORY),
        direct_block_map=direct_map,
        direct_source_atomic_evidence={
            "selection_artifact": str(selection_path.relative_to(root)),
            "stages": selection_evidence,
        },
        diversity_block_map=frozen_diversity_map,
        diversity_source_atomic_evidence=frozen_diversity_evidence,
    )


def family_transfer_schema_hashes(
    root: Path, survivors: FrozenLGBSurvivors
) -> dict[str, dict[str, dict[str, str]]]:
    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import build_feature_bundle
    from g3_external_version_a import G3ACandidate, build_g3a_bundle
    from train_gbdt_candidates_v2 import select_feature_frame
    from validation_gbdt_v3 import canonical_sha256

    root = Path(root).resolve()
    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    contract = load_contract(root / "configs" / "gbdt_v6_external_data_contract.json")
    role_maps: dict[str, Mapping[str, tuple[str, ...]]] = {
        "native": {stage: () for stage in FAMILY_TRANSFER_HISTORY},
        "direct": survivors.direct_block_map,
    }
    if survivors.diversity_block_map is not None:
        role_maps["diversity"] = survivors.diversity_block_map
    result: dict[str, dict[str, dict[str, str]]] = {}
    cache: dict[tuple[str, tuple[str, ...]], str] = {}
    for family in FAMILY_TRANSFER_ANCHORS:
        result[family] = {}
        for role, block_map in role_maps.items():
            result[family][role] = {}
            for stage in FAMILY_TRANSFER_HISTORY:
                blocks = tuple(block_map[stage])
                key = (family, blocks)
                if key not in cache:
                    candidate = G3ACandidate(
                        run_id=f"g3a_{family}_{role}_{stage}",
                        family=family,
                        blocks=blocks,
                    )
                    bundle = build_g3a_bundle(base_bundle, candidate, contract)
                    columns = list(
                        select_feature_frame(
                            bundle.x_train[G3_TARGET],
                            FAMILY_SETTINGS[family]["feature_family"],
                        ).columns
                    )
                    cache[key] = canonical_sha256(columns)
                result[family][role][stage] = cache[key]
    return result


def family_spec(candidate: Any) -> WeightSweepSpec:
    family = str(candidate.family)
    if family not in FAMILY_SETTINGS:
        raise ValueError(f"Unsupported G3 Version A family: {family}")
    setting = FAMILY_SETTINGS[family]
    blocks = tuple(str(block) for block in candidate.blocks)
    label = "+".join(blocks) if blocks else "native"
    return WeightSweepSpec(
        run_id=str(candidate.run_id),
        run_name=f"G3 Version A {family} {label}",
        family=family,
        objective=str(setting["objective"]),
        feature_family=str(setting["feature_family"]),
        max_estimators=int(setting["max_estimators"]),
        learning_rate=float(setting["learning_rate"]),
        policy=setting["policy"],
    )


def classify_replay(diagnostics: Mapping[str, Any]) -> str:
    integrity_flags = (
        "same_clipping_count",
        "same_feature_schema_hash",
        "same_training_row_fingerprint",
        "same_oof_keys",
    )
    if not all(bool(diagnostics.get(key, False)) for key in integrity_flags):
        return "REPLAY_FAILED"

    exact_contract_flags = (
        "same_software_versions",
        "same_objective_policy",
        "same_seed_thread_contract",
        "same_feature_dtype_contract",
    )
    exact = (
        all(bool(diagnostics.get(key, False)) for key in exact_contract_flags)
        and
        float(diagnostics["prediction_correlation"]) >= 0.999999
        and float(diagnostics.get("mean_abs_prediction_delta_kwh", float("inf")))
        <= 1e-6
        and float(diagnostics.get("p99_abs_prediction_delta_kwh", float("inf")))
        <= 1e-5
        and float(diagnostics.get("max_abs_prediction_delta_kwh", float("inf")))
        <= 1e-4
        and float(diagnostics["official_score_abs_delta"]) <= 1e-12
        and float(diagnostics["volume_shift_abs"]) <= 1e-9
    )
    if exact:
        return "EXACT_REPLAY"

    compatible = (
        float(diagnostics["prediction_correlation"]) >= 0.999
        and float(diagnostics["mean_abs_prediction_delta_capacity_fraction"])
        <= 0.001
        and float(diagnostics["p99_abs_prediction_delta_capacity_fraction"])
        <= 0.005
        and float(diagnostics["max_abs_prediction_delta_capacity_fraction"])
        <= 0.02
        and float(diagnostics["official_score_abs_delta"]) <= 0.0005
        and float(diagnostics["volume_shift_abs"]) <= 0.01
    )
    return "COMPATIBILITY_REPLAY" if compatible else "REPLAY_FAILED"


def replay_gate(diagnostics: Mapping[str, Any]) -> str:
    """Return a deterministic native-replay state or the first failed guard."""

    for key, reason in (
        ("same_oof_keys", "FAIL_OOF_KEYS"),
        ("same_feature_schema_hash", "FAIL_FEATURE_SCHEMA"),
        ("same_training_row_fingerprint", "FAIL_TRAINING_ROWS"),
        ("same_clipping_count", "FAIL_CLIPPING"),
    ):
        if not bool(diagnostics.get(key, False)):
            return reason
    try:
        correlation = float(diagnostics["prediction_correlation"])
        mean_delta = float(
            diagnostics["mean_abs_prediction_delta_capacity_fraction"]
        )
        p99_delta = float(
            diagnostics["p99_abs_prediction_delta_capacity_fraction"]
        )
        max_delta = float(
            diagnostics["max_abs_prediction_delta_capacity_fraction"]
        )
        score_delta = float(diagnostics["official_score_abs_delta"])
        volume_shift = float(diagnostics["volume_shift_abs"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Replay diagnostics are incomplete") from error
    if not np.isfinite(
        [correlation, mean_delta, p99_delta, max_delta, score_delta, volume_shift]
    ).all():
        return "FAIL_NONFINITE_DIAGNOSTICS"
    if correlation < 0.999:
        return "FAIL_PREDICTION_CORRELATION"
    if mean_delta > 0.001:
        return "FAIL_MEAN_PREDICTION_DELTA"
    if p99_delta > 0.005:
        return "FAIL_P99_PREDICTION_DELTA"
    if max_delta > 0.02:
        return "FAIL_MAX_PREDICTION_DELTA"
    if score_delta > 0.0005:
        return "FAIL_OFFICIAL_SCORE_DELTA"
    if volume_shift > 0.01:
        return "FAIL_VOLUME_SHIFT"
    return classify_replay(diagnostics)


def native_reproducibility_contract_complete(config: Mapping[str, Any]) -> bool:
    required = (
        "training_row_fingerprint",
        "feature_dtype_hashes",
        "seed_thread_contract",
        "software_versions",
    )
    return all(bool(config.get(key)) for key in required)


def replay_diagnostics(
    anchor: pd.DataFrame,
    replay: pd.DataFrame,
    *,
    capacity_kwh: float,
    same_feature_schema_hash: bool,
    same_training_row_fingerprint: bool,
    official_score_abs_delta: float,
) -> dict[str, Any]:
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    same_oof_keys = bool(
        all(key in anchor and key in replay for key in keys)
        and anchor[keys].astype(str).equals(replay[keys].astype(str))
    )
    if not same_oof_keys:
        return {
            "same_oof_keys": False,
            "same_clipping_count": False,
            "same_feature_schema_hash": same_feature_schema_hash,
            "same_training_row_fingerprint": same_training_row_fingerprint,
            "prediction_correlation": float("nan"),
            "mean_abs_prediction_delta_capacity_fraction": float("inf"),
            "p99_abs_prediction_delta_capacity_fraction": float("inf"),
            "max_abs_prediction_delta_capacity_fraction": float("inf"),
            "official_score_abs_delta": official_score_abs_delta,
            "volume_shift_abs": float("inf"),
        }
    prediction_column = (
        "prediction_kwh" if "prediction_kwh" in anchor.columns else "prediction"
    )
    if prediction_column not in replay.columns:
        raise ValueError("Replay prediction column does not match anchor")
    a = pd.to_numeric(anchor[prediction_column], errors="raise").to_numpy(float)
    b = pd.to_numeric(replay[prediction_column], errors="raise").to_numpy(float)
    delta_cf = np.abs(b - a) / float(capacity_kwh)
    anchor_volume = float(np.sum(a))
    volume_shift = abs(float(np.sum(b)) / anchor_volume - 1.0) if anchor_volume else 0.0
    clipping_a = int(np.count_nonzero((a <= 0.0) | (a >= capacity_kwh)))
    clipping_b = int(np.count_nonzero((b <= 0.0) | (b >= capacity_kwh)))
    return {
        "same_oof_keys": True,
        "same_clipping_count": clipping_a == clipping_b,
        "same_feature_schema_hash": bool(same_feature_schema_hash),
        "same_training_row_fingerprint": bool(same_training_row_fingerprint),
        "prediction_correlation": float(np.corrcoef(a, b)[0, 1]),
        "mean_abs_prediction_delta_kwh": float(np.mean(np.abs(b - a))),
        "p99_abs_prediction_delta_kwh": float(np.quantile(np.abs(b - a), 0.99)),
        "max_abs_prediction_delta_kwh": float(np.max(np.abs(b - a))),
        "mean_abs_prediction_delta_capacity_fraction": float(np.mean(delta_cf)),
        "p99_abs_prediction_delta_capacity_fraction": float(np.quantile(delta_cf, 0.99)),
        "max_abs_prediction_delta_capacity_fraction": float(np.max(delta_cf)),
        "official_score_abs_delta": float(abs(official_score_abs_delta)),
        "volume_shift_abs": float(volume_shift),
    }


def write_candidate_artifacts(
    *,
    run_id: str,
    output_root: Path,
    oof: pd.DataFrame,
    test_predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    config: Mapping[str, Any],
    model_files: Sequence[Path] = (),
    feature_lineage: pd.DataFrame | None = None,
) -> dict[str, Path]:
    if set(oof["target"].astype(str)) != {G3_TARGET}:
        raise ValueError(f"{run_id}: Version A artifacts must contain G3 only")
    required_oof = {"target", "fold_id", "forecast_kst_dtm"}
    if not required_oof.issubset(oof.columns):
        raise ValueError(f"{run_id}: OOF schema is incomplete")
    if oof.duplicated(list(required_oof)).any():
        raise ValueError(f"{run_id}: duplicate OOF keys")
    prediction_column = "prediction" if "prediction" in oof else "prediction_kwh"
    if prediction_column not in oof:
        raise ValueError(f"{run_id}: OOF prediction is missing")
    prediction = pd.to_numeric(oof[prediction_column], errors="coerce")
    if not np.isfinite(prediction.to_numpy(float)).all():
        raise ValueError(f"{run_id}: OOF prediction is non-finite")
    if prediction.lt(0.0).any() or prediction.gt(21000.0).any():
        raise ValueError(f"{run_id}: OOF prediction violates capacity clipping")
    if "target" in test_predictions and set(test_predictions["target"].astype(str)) != {
        G3_TARGET
    }:
        raise ValueError(f"{run_id}: test predictions must contain G3 only")
    if not str(config.get("catalog_sha256", "")):
        raise ValueError(f"{run_id}: artifact config has no catalog hash")
    native = config.get("artifact_origin") == "G3A_NATIVE_TRAINING"
    if native and len(set(oof["fold_id"].astype(str))) != 3:
        raise ValueError(f"{run_id}: native artifact must contain three folds")
    if native and len(model_files) < 4:
        raise ValueError(f"{run_id}: native artifact must contain fold and final models")
    blocks = tuple(config.get("candidate", {}).get("blocks", ()))
    if blocks and (feature_lineage is None or feature_lineage.empty):
        raise ValueError(f"{run_id}: external artifact has no feature lineage")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    final_dir = output_root / run_id
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=output_root))
    try:
        paths = {
            "root": temp_dir,
            "oof": temp_dir / "oof_predictions.parquet",
            "test": temp_dir / "test_predictions.parquet",
            "fold_metrics": temp_dir / "fold_metrics.csv",
            "validation_metrics": temp_dir / "validation_metrics.csv",
            "config": temp_dir / "candidate_config.json",
        }
        oof.to_parquet(paths["oof"], index=False)
        test_predictions.to_parquet(paths["test"], index=False)
        fold_metrics.to_csv(paths["fold_metrics"], index=False)
        validation_metrics.to_csv(paths["validation_metrics"], index=False)
        if feature_lineage is not None:
            feature_lineage.to_csv(temp_dir / "feature_lineage.csv", index=False)
        payload = dict(config)
        payload.update(
            {
                "run_id": run_id,
                "target_scope": [G3_TARGET],
                "local_experiment_only": True,
                "submission_authorized": False,
            }
        )
        paths["config"].write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if model_files:
            model_dir = temp_dir / "models"
            model_dir.mkdir()
            for source in model_files:
                shutil.copy2(source, model_dir / source.name)
        backup_dir = output_root / f".{run_id}.backup"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if final_dir.exists():
            os.replace(final_dir, backup_dir)
        try:
            os.replace(temp_dir, final_dir)
        except Exception:
            if backup_dir.exists() and not final_dir.exists():
                os.replace(backup_dir, final_dir)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return {
        "root": final_dir,
        "oof": final_dir / "oof_predictions.parquet",
        "test": final_dir / "test_predictions.parquet",
        "fold_metrics": final_dir / "fold_metrics.csv",
        "validation_metrics": final_dir / "validation_metrics.csv",
        "config": final_dir / "candidate_config.json",
    }


_PHASE_ALIASES = {
    "g3a-lgb-replay": "lgb-replay",
    "g3a-lgb-atomic": "lgb-atomic",
    "g3a-lgb-packages": "lgb-packages",
    "g3a-lgb-interaction": "lgb-interaction",
    "g3a-family-transfer": "family-transfer",
    "g3a-confirm": "confirm",
}


def phase_alias_command(alias: str, catalog: Path = DEFAULT_CATALOG) -> list[str]:
    if alias not in _PHASE_ALIASES:
        raise ValueError(f"Unknown G3 Version A phase alias: {alias}")
    return [
        "python",
        "train_g3_external_version_a.py",
        "--phase",
        _PHASE_ALIASES[alias],
        "--catalog",
        str(catalog),
    ]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def _catalog_hash(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = str(payload.get("catalog_sha256", ""))
    if not value:
        raise ValueError("G3 Version A catalog has no hash")
    return value


def _require_clean_catalog(root: Path, catalog_path: Path) -> None:
    if not (root / ".git").exists():
        return
    relative = catalog_path.resolve().relative_to(root.resolve())
    for args in (("diff", "--quiet"), ("diff", "--cached", "--quiet")):
        result = subprocess.run(
            ["git", *args, "--", str(relative)], cwd=root, check=False
        )
        if result.returncode != 0:
            raise RuntimeError(
                "G3 Version A catalog has unstaged or uncommitted index changes"
            )


def _g3_part(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[frame["target"].eq(G3_TARGET)].copy()
    return result.sort_values(["fold_id", "forecast_kst_dtm"]).reset_index(drop=True)


def _metric_row(oof: pd.DataFrame, fold_metrics: pd.DataFrame) -> pd.DataFrame:
    from train_gbdt_candidates_v2 import metrics_from_predictions
    from validation_gbdt_v3 import canonical_sha256

    metrics = metrics_from_predictions(G3_TARGET, oof)
    scores = pd.to_numeric(fold_metrics["official_score"], errors="raise")
    return pd.DataFrame(
        [
            {
                "target": G3_TARGET,
                "valid_rows": len(oof),
                "official_eval_rows": int(metrics["official_eval_rows"]),
                "fold_score_mean": float(scores.mean()),
                "fold_score_std": float(scores.std(ddof=0)),
                "fold_score_robust": float(scores.mean() - 0.3 * scores.std(ddof=0)),
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                **metrics,
            }
        ]
    )


def _long_test_predictions(submit: pd.DataFrame) -> pd.DataFrame:
    required = {"forecast_id", "forecast_kst_dtm", G3_TARGET}
    if not required.issubset(submit.columns):
        raise ValueError(f"Missing test prediction columns: {sorted(required - set(submit))}")
    return pd.DataFrame(
        {
            "forecast_id": submit["forecast_id"],
            "forecast_kst_dtm": submit["forecast_kst_dtm"],
            "target": G3_TARGET,
            "prediction": pd.to_numeric(submit[G3_TARGET], errors="raise"),
        }
    )


V6_REUSE_MAP = {
    "g3a_lgb_both_gefs_mean": "gbdt_v6_lgb_gefs_mean",
    "g3a_lgb_both_gefs_spread": "gbdt_v6_lgb_gefs_spread",
    "g3a_lgb_both_kma_safe": "gbdt_v6_lgb_kma_safe",
    "g3a_lgb_both_ecmwf_det": "gbdt_v6_lgb_g3_ecmwf_det",
    "g3a_lgb_both_ecmwf_enfo": "gbdt_v6_lgb_g3_ecmwf_enfo",
    "g3a_lgb_both_ecmwf_thermo": "gbdt_v6_lgb_g3_ecmwf_thermo",
}


def _register_existing_run(
    *,
    candidate: Any,
    source_run_id: str,
    root: Path,
    output_root: Path,
    catalog_sha256: str,
    reuse_kind: str,
    reuse_audit: Mapping[str, Any] | None = None,
    feature_lineage: pd.DataFrame | None = None,
) -> dict[str, Any]:
    source_dir = root / "open" / f"{source_run_id}_models"
    oof_path = source_dir / "oof_predictions.csv"
    folds_path = source_dir / "fold_metrics.csv"
    validation_path = source_dir / "validation_metrics.csv"
    submit_path = root / "open" / f"{source_run_id}_submit.csv"
    config_path = source_dir / "candidate_config.json"
    required = [oof_path, folds_path, validation_path, submit_path, config_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Reusable run {source_run_id} is incomplete: {missing}")

    oof = _g3_part(_read_csv(oof_path))
    fold_metrics = _read_csv(folds_path)
    fold_metrics = fold_metrics.loc[fold_metrics["target"].eq(G3_TARGET)].copy()
    validation_metrics = _read_csv(validation_path)
    validation_metrics = validation_metrics.loc[
        validation_metrics["target"].eq(G3_TARGET)
    ].copy()
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    model_candidates = [
        source_dir / "kpx_group_3.txt",
        source_dir / "kpx_group_3.cbm",
        source_dir / "kpx_group_3.json",
        source_dir / "feature_schema_kpx_group_3.csv",
    ]
    model_files = [path for path in model_candidates if path.exists()]
    paths = write_candidate_artifacts(
        run_id=candidate.run_id,
        output_root=output_root,
        oof=oof,
        test_predictions=_long_test_predictions(_read_csv(submit_path)),
        fold_metrics=fold_metrics,
        validation_metrics=validation_metrics,
        config={
            "candidate": asdict(candidate),
            "model_spec": asdict(family_spec(candidate)),
            "catalog_sha256": catalog_sha256,
            "artifact_origin": reuse_kind,
            "reused_from_run_id": source_run_id,
            "source_feature_schema_hash": source_config.get(
                "feature_schema_hashes", {}
            ).get(G3_TARGET),
            "source_oof_key_fingerprint": source_config.get("oof_key_fingerprint"),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "reuse_audit": dict(reuse_audit or {}),
        },
        model_files=model_files,
        feature_lineage=feature_lineage,
    )
    return {
        "run_id": candidate.run_id,
        "status": "REUSED",
        "source_run_id": source_run_id,
        "artifact_dir": str(paths["root"]),
    }


def run_lgb_replay(
    *, root: Path, output_root: Path, catalog: Any, catalog_sha256: str
) -> dict[str, Any]:
    candidate = catalog.native_replays["lightgbm"]
    trained = _train_g3_candidate(
        candidate=candidate,
        root=root,
        output_root=output_root,
        catalog_sha256=catalog_sha256,
    )
    anchor_dir = root / "open" / "lgb_spatial_l1_mixed_a225_b025_v3_models"
    replay_dir = output_root / candidate.run_id
    anchor = _g3_part(_read_csv(anchor_dir / "oof_predictions.csv"))
    replay = pd.read_parquet(replay_dir / "oof_predictions.parquet")
    anchor_config = json.loads((anchor_dir / "candidate_config.json").read_text())
    replay_source_config = json.loads(
        (replay_dir / "candidate_config.json").read_text(encoding="utf-8")
    )
    from train_gbdt_candidates_v2 import metrics_from_predictions
    from validation_gbdt_v3 import canonical_sha256

    anchor_score = float(metrics_from_predictions(G3_TARGET, anchor)["official_score"])
    replay_score = float(metrics_from_predictions(G3_TARGET, replay)["official_score"])
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    raw_labels = _read_csv(root / "open" / "train" / "train_labels.csv")
    expected_training_row_fingerprint = canonical_sha256(
        pd.to_datetime(
            raw_labels.loc[raw_labels[G3_TARGET].notna(), "kst_dtm"],
            errors="raise",
        )
        .astype(str)
        .tolist()
    )
    row_fingerprint_equal = (
        anchor_config.get("fold_schema_fingerprint")
        == replay_source_config.get("fold_schema_fingerprint")
        and replay_source_config.get("training_row_fingerprint")
        == expected_training_row_fingerprint
        and anchor[keys].astype(str).equals(replay[keys].astype(str))
    )
    diagnostics = replay_diagnostics(
        anchor,
        replay,
        capacity_kwh=21000.0,
        same_feature_schema_hash=(
            anchor_config.get("feature_schema_hashes", {}).get(G3_TARGET)
            == replay_source_config.get("feature_schema_hashes", {}).get(G3_TARGET)
        ),
        same_training_row_fingerprint=row_fingerprint_equal,
        official_score_abs_delta=abs(replay_score - anchor_score),
    )
    anchor_candidate = anchor_config.get("candidate", {})
    replay_spec = replay_source_config.get("model_spec", {})
    objective_keys = (
        "family",
        "objective",
        "feature_family",
        "max_estimators",
        "learning_rate",
        "policy",
        "regularization_profile",
        "clip_policy",
    )
    diagnostics.update(
        {
            "same_software_versions": (
                anchor_config.get("software_versions")
                == replay_source_config.get("software_versions")
            ),
            "same_objective_policy": all(
                anchor_candidate.get(key) == replay_spec.get(key)
                for key in objective_keys
            ),
            # The frozen V3 artifact did not record an exact seed/thread contract
            # or feature dtype fingerprint.  Numerical identity alone therefore
            # cannot be promoted to an exact environment replay.
            "same_seed_thread_contract": bool(
                anchor_config.get("seed_thread_contract")
                and anchor_config.get("seed_thread_contract")
                == replay_source_config.get("seed_thread_contract")
            ),
            "same_feature_dtype_contract": bool(
                anchor_config.get("feature_dtype_hashes")
                and anchor_config.get("feature_dtype_hashes")
                == replay_source_config.get("feature_dtype_hashes")
            ),
        }
    )
    state = classify_replay(diagnostics)
    row = {
        "run_id": candidate.run_id,
        "catalog_sha256": catalog_sha256,
        "training_row_fingerprint_source": "FROZEN_TRAIN_LABELS_RECONSTRUCTED",
        "replay_state": state,
        "anchor_official_score": anchor_score,
        "replay_official_score": replay_score,
        **diagnostics,
    }
    analysis_dir = root / "reports" / "analysis_runs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        analysis_dir / "gbdt_g3_version_a_replay_metrics.csv", index=False
    )
    if state == "REPLAY_FAILED":
        raise RuntimeError("G3 Version A LightGBM native replay failed")
    return {**trained, **row}


def _require_replay_gate(root: Path, catalog_sha256: str) -> None:
    path = root / "reports" / "analysis_runs" / "gbdt_g3_version_a_replay_metrics.csv"
    if not path.exists():
        raise RuntimeError("Run lgb-replay before opening atomic/package training")
    state = str(_read_csv(path).iloc[0]["replay_state"])
    recorded_hash = str(_read_csv(path).iloc[0].get("catalog_sha256", ""))
    if recorded_hash != catalog_sha256:
        raise RuntimeError("G3 Version A replay gate catalog hash is stale")
    if state not in {"EXACT_REPLAY", "COMPATIBILITY_REPLAY"}:
        raise RuntimeError(f"G3 Version A replay gate is closed: {state}")


def _require_local_source_eligibility(
    root: Path, candidates: Sequence[Any]
) -> pd.DataFrame:
    from g3_external_version_a import (
        BLOCK_METADATA,
        reconcile_source_scope,
    )

    selection = _read_csv(
        root / "reports" / "analysis_runs" / "gbdt_v7_external_source_selection.csv"
    )
    audit = _read_csv(
        root / "reports" / "analysis_runs" / "gbdt_v6_external_source_audit.csv"
    )
    block_scopes = {block: (G3_TARGET,) for block in BLOCK_METADATA}
    reconciled = reconcile_source_scope(
        selection, block_scopes, source_audit=audit
    )
    required_blocks = {
        block for candidate in candidates for block in tuple(candidate.blocks)
    }
    required_sources = {
        str(BLOCK_METADATA[block]["source_id"]) for block in required_blocks
    }
    g3 = reconciled.loc[
        reconciled["target"].eq(G3_TARGET)
        & reconciled["source_id"].astype(str).isin(required_sources)
    ].copy()
    if set(g3["source_id"].astype(str)) != required_sources:
        raise RuntimeError("G3 Version A source eligibility rows are incomplete")
    if not g3["eligible_for_local_model"].astype(bool).all():
        failed = g3.loc[~g3["eligible_for_local_model"].astype(bool), "source_id"]
        raise RuntimeError(
            f"G3 Version A local source gate failed: {failed.astype(str).tolist()}"
        )
    path = (
        root
        / "reports"
        / "analysis_runs"
        / "gbdt_g3_version_a_source_scope.csv"
    )
    g3.sort_values("source_id").to_csv(path, index=False)
    return g3


def _audit_v6_atomic_reuse(
    *, candidate: Any, source_run_id: str, root: Path, base_bundle: Any, contract: Any
) -> tuple[dict[str, Any], pd.DataFrame]:
    from g3_external_version_a import build_g3a_bundle, feature_lineage_rows
    from train_gbdt_backbone_v3 import software_versions
    from train_gbdt_candidates_v2 import select_feature_frame
    from validation_gbdt_v3 import canonical_sha256, fold_schema_fingerprint

    source_dir = root / "open" / f"{source_run_id}_models"
    source_config = json.loads(
        (source_dir / "candidate_config.json").read_text(encoding="utf-8")
    )
    source_candidate = source_config.get("candidate", {})
    if source_candidate.get("block_id") != candidate.blocks[0]:
        raise ValueError("V6 reuse block ID mismatch")
    if G3_TARGET not in source_config.get("target_scope", ()):
        raise ValueError("V6 reuse target scope excludes G3")
    expected_spec = asdict(family_spec(candidate))
    source_spec = source_config.get("model_spec", {})
    for key in (
        "family",
        "objective",
        "feature_family",
        "max_estimators",
        "learning_rate",
        "policy",
        "regularization_profile",
        "clip_policy",
    ):
        if source_spec.get(key) != expected_spec.get(key):
            raise ValueError(f"V6 reuse model contract mismatch: {key}")
    if source_config.get("fold_schema_fingerprint") != fold_schema_fingerprint():
        raise ValueError("V6 reuse fold schema mismatch")
    if source_config.get("software_versions") != software_versions():
        raise ValueError("V6 reuse software contract mismatch")
    if not source_config.get("training_row_fingerprint"):
        raise ValueError("V6 reuse lacks a training-row fingerprint")
    if not source_config.get("feature_dtype_hashes"):
        raise ValueError("V6 reuse lacks a feature-dtype fingerprint")

    bundle = build_g3a_bundle(base_bundle, candidate, contract)
    columns = list(
        select_feature_frame(
            bundle.x_train[G3_TARGET], expected_spec["feature_family"]
        ).columns
    )
    schema_path = source_dir / f"feature_schema_{G3_TARGET}.csv"
    stored_columns = _read_csv(schema_path)["feature"].astype(str).tolist()
    if columns != stored_columns:
        raise ValueError("V6 reuse feature order/schema mismatch")
    schema_hash = canonical_sha256(columns)
    if source_config.get("feature_schema_hashes", {}).get(G3_TARGET) != schema_hash:
        raise ValueError("V6 reuse feature schema hash mismatch")

    source_oof = _g3_part(_read_csv(source_dir / "oof_predictions.csv"))
    anchor_oof = _g3_part(
        _read_csv(
            root
            / "open"
            / "lgb_spatial_l1_mixed_a225_b025_v3_models"
            / "oof_predictions.csv"
        )
    )
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    if not source_oof[keys].astype(str).equals(anchor_oof[keys].astype(str)):
        raise ValueError("V6 reuse G3 OOF keys mismatch")
    predictions = pd.to_numeric(source_oof["prediction"], errors="raise")
    if predictions.lt(0.0).any() or predictions.gt(21000.0).any():
        raise ValueError("V6 reuse clipping mismatch")
    lineage = feature_lineage_rows(bundle, candidate)
    return (
        {
            "state": "PASS_STRICT_V6_REUSE",
            "source_run_id": source_run_id,
            "feature_schema_hash": schema_hash,
            "fold_schema_fingerprint": fold_schema_fingerprint(),
            "software_versions": software_versions(),
            "g3_oof_key_count": len(source_oof),
            "lineage_row_count": len(lineage),
        },
        lineage,
    )


def run_lgb_atomic(
    *,
    root: Path,
    output_root: Path,
    catalog: Any,
    catalog_sha256: str,
    run_ids: set[str] | None,
) -> dict[str, Any]:
    _require_replay_gate(root, catalog_sha256)
    selected = [
        candidate
        for candidate in catalog.atomic_candidates
        if run_ids is None or candidate.run_id in run_ids
    ]
    if not selected:
        raise ValueError("No atomic G3 Version A candidates selected")
    _require_local_source_eligibility(root, selected)
    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import build_feature_bundle

    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    contract = load_contract(root / "configs" / "gbdt_v6_external_data_contract.json")
    rows: list[dict[str, Any]] = []
    for candidate in selected:
        source_run_id = V6_REUSE_MAP[candidate.run_id]
        try:
            audit, lineage = _audit_v6_atomic_reuse(
                candidate=candidate,
                source_run_id=source_run_id,
                root=root,
                base_bundle=base_bundle,
                contract=contract,
            )
            rows.append(
                _register_existing_run(
                    candidate=candidate,
                    source_run_id=source_run_id,
                    root=root,
                    output_root=output_root,
                    catalog_sha256=catalog_sha256,
                    reuse_kind="STRICT_V6_ATOMIC_REUSE",
                    reuse_audit=audit,
                    feature_lineage=lineage,
                )
            )
        except (FileNotFoundError, ValueError) as error:
            fallback_action = (
                "verifying native artifact"
                if _candidate_artifact_reusable(
                    candidate, output_root, catalog_sha256
                )
                else "training fresh"
            )
            print(
                f"{candidate.run_id}: V6 reuse rejected ({error}); "
                f"{fallback_action}",
                flush=True,
            )
            rows.append(
                _train_g3_candidate(
                    candidate=candidate,
                    root=root,
                    output_root=output_root,
                    catalog_sha256=catalog_sha256,
                    base_bundle=base_bundle,
                    contract=contract,
                )
            )
    manifest = pd.DataFrame(rows)
    path = root / "reports" / "analysis_runs" / "gbdt_g3_version_a_atomic_manifest.csv"
    if path.exists():
        prior = _read_csv(path)
        manifest = pd.concat([prior, manifest], ignore_index=True).drop_duplicates(
            "run_id", keep="last"
        )
    manifest.sort_values("run_id").to_csv(path, index=False)
    return {"phase": "lgb-atomic", "runs": rows}


def _candidate_artifact_reusable(
    candidate: Any, output_root: Path, catalog_sha256: str
) -> bool:
    root = output_root / candidate.run_id
    required = [
        root / "oof_predictions.parquet",
        root / "test_predictions.parquet",
        root / "fold_metrics.csv",
        root / "validation_metrics.csv",
        root / "candidate_config.json",
    ]
    if not all(path.exists() for path in required):
        return False
    try:
        config = json.loads(required[-1].read_text(encoding="utf-8"))
        oof = pd.read_parquet(required[0])
        test = pd.read_parquet(required[1])
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    replay_state = config.get("replay_state")
    if replay_state is not None and replay_state not in {
        "EXACT_REPLAY",
        "COMPATIBILITY_REPLAY",
    }:
        return False
    expected_candidate = json.loads(json.dumps(asdict(candidate)))
    if not (
        config.get("catalog_sha256") == catalog_sha256
        and config.get("candidate") == expected_candidate
        and config.get("artifact_origin") == "G3A_NATIVE_TRAINING"
        and native_reproducibility_contract_complete(config)
    ):
        return False
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    if (
        not set(keys).issubset(oof.columns)
        or oof.duplicated(keys).any()
        or set(oof["target"].astype(str)) != {G3_TARGET}
        or len(set(oof["fold_id"].astype(str))) != 3
    ):
        return False
    pred_column = "prediction" if "prediction" in oof else "prediction_kwh"
    if pred_column not in oof:
        return False
    pred = pd.to_numeric(oof[pred_column], errors="coerce")
    if (
        not np.isfinite(pred.to_numpy(float)).all()
        or pred.lt(0.0).any()
        or pred.gt(21000.0).any()
    ):
        return False
    if "target" not in test or set(test["target"].astype(str)) != {G3_TARGET}:
        return False
    model_dir = root / "models"
    if (model_dir / f"{G3_TARGET}.txt").exists():
        return False
    model_files = [
        path
        for path in model_dir.glob("*")
        if path.suffix in {".txt", ".cbm", ".json", ".joblib"}
    ]
    if len(model_files) < 4:
        return False
    schema_path = model_dir / f"feature_schema_{G3_TARGET}.csv"
    if not schema_path.exists():
        return False
    from validation_gbdt_v3 import canonical_sha256, oof_key_fingerprint

    columns = _read_csv(schema_path)["feature"].astype(str).tolist()
    if config.get("feature_schema_hashes", {}).get(G3_TARGET) != canonical_sha256(
        columns
    ):
        return False
    if config.get("oof_key_fingerprint") != oof_key_fingerprint(oof):
        return False
    blocks = tuple(expected_candidate.get("blocks", ()))
    if blocks:
        lineage_path = root / "feature_lineage.csv"
        if not lineage_path.exists() or _read_csv(lineage_path).empty:
            return False
    return True


def _train_g3_candidate(
    *,
    candidate: Any,
    root: Path,
    output_root: Path,
    catalog_sha256: str,
    base_bundle: Any | None = None,
    contract: Any | None = None,
) -> dict[str, Any]:
    if _candidate_artifact_reusable(candidate, output_root, catalog_sha256):
        return {
            "run_id": candidate.run_id,
            "status": "VERIFIED_NATIVE_G3A_ARTIFACT",
            "artifact_dir": str(output_root / candidate.run_id),
        }

    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import (
        CAPACITY_KWH,
        TARGET_COLS,
        build_feature_bundle,
        read_csv,
    )
    from g3_external_version_a import build_g3a_bundle, feature_lineage_rows
    from train_gbdt_backbone_v3 import (
        actual_model_objective,
        objective_matches,
        software_versions,
    )
    from train_gbdt_candidates_v2 import (
        best_iteration,
        clip_kwh,
        coerce_numeric_frame,
        metrics_from_predictions,
        prediction_frame,
        save_model,
        select_feature_frame,
    )
    from train_gbdt_weight_sweep_v3 import fit_fold_weights, fit_weighted_model
    from validation_gbdt_v3 import (
        assert_oof_keys,
        canonical_sha256,
        expected_oof_keys,
        fold_masks,
        fold_schema_fingerprint,
        oof_key_fingerprint,
        rolling_fold_definitions,
    )
    from weights_gbdt_v3 import fit_weight_policy

    if base_bundle is None:
        base_bundle = build_feature_bundle(root / "open", interpolate=False)
    if contract is None:
        contract = load_contract(
            root / "configs" / "gbdt_v6_external_data_contract.json"
        )
    bundle = build_g3a_bundle(base_bundle, candidate, contract)
    lineage = feature_lineage_rows(bundle, candidate)
    spec = family_spec(candidate)
    labels = base_bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    x_train = select_feature_frame(bundle.x_train[G3_TARGET], spec.feature_family)
    x_test = coerce_numeric_frame(bundle.x_test[G3_TARGET].loc[:, x_train.columns])
    feature_schema_hash = canonical_sha256(list(x_train.columns))
    feature_dtype_hash = canonical_sha256(
        [f"{column}:{x_train[column].dtype}" for column in x_train.columns]
    )
    training_row_fingerprint = canonical_sha256(
        labels.loc[labels[G3_TARGET].notna(), "forecast_kst_dtm"]
        .astype(str)
        .tolist()
    )

    oof_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    target_iterations: list[int] = []
    model_files: list[Path] = []
    with tempfile.TemporaryDirectory(prefix=f"{candidate.run_id}_models_") as temp_name:
        model_temp = Path(temp_name)
        for fold in (
            item for item in rolling_fold_definitions() if item.target == G3_TARGET
        ):
            train_mask, valid_mask = fold_masks(labels, fold)
            y_fit_kwh = labels.loc[train_mask, G3_TARGET]
            y_valid_kwh = labels.loc[valid_mask, G3_TARGET]
            fit_weights, valid_weights, normalization_mean = fit_fold_weights(
                y_fit_kwh, y_valid_kwh, G3_TARGET, spec.policy
            )
            model = fit_weighted_model(
                spec=spec,
                target=G3_TARGET,
                x_fit=x_train.loc[train_mask],
                y_fit=y_fit_kwh / CAPACITY_KWH[G3_TARGET],
                x_valid=x_train.loc[valid_mask],
                y_valid=y_valid_kwh / CAPACITY_KWH[G3_TARGET],
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=fit_weights,
                sample_weight_valid=valid_weights,
            )
            actual_objective = actual_model_objective(model, spec.family)
            if not objective_matches(spec.objective, actual_objective, spec.family):
                raise ValueError(
                    f"{candidate.run_id}/{fold.fold_id}: objective mismatch "
                    f"{actual_objective}"
                )
            iteration = best_iteration(model, spec.max_estimators)
            target_iterations.append(iteration)
            pred_cf_raw = np.asarray(
                model.predict(x_train.loc[valid_mask]), dtype=float
            )
            pred_raw = pred_cf_raw * CAPACITY_KWH[G3_TARGET]
            pred = clip_kwh(pred_raw, G3_TARGET, spec.clip_policy)
            frame = prediction_frame(
                labels,
                G3_TARGET,
                valid_mask,
                pred,
                fold.fold_id,
                pred_raw_kwh=pred_raw,
                pred_cf_raw=pred_cf_raw,
            )
            oof_rows.append(frame)
            metrics = metrics_from_predictions(G3_TARGET, frame)
            fold_rows.append(
                {
                    "candidate": candidate.run_id,
                    "target": G3_TARGET,
                    "fold_id": fold.fold_id,
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": int(iteration),
                    "weight_kind": spec.policy.kind,
                    "weight_alpha": spec.policy.alpha,
                    "weight_beta": spec.policy.beta,
                    "train_weight_normalization_mean": normalization_mean,
                    "one_minus_nmae": metrics["official_one_minus_nmae"],
                    "ficr": metrics["official_ficr"],
                    **metrics,
                }
            )
            prefix = model_temp / f"{G3_TARGET}_{fold.fold_id}"
            save_model(model, spec.model_spec(), prefix)
            model_files.extend(model_temp.glob(f"{prefix.name}.*"))
            print(
                f"{candidate.run_id} {fold.fold_id}: "
                f"score={metrics['official_score']:.6f} iter={iteration}",
                flush=True,
            )

        final_iteration = max(80, int(np.median(target_iterations)))
        full_mask = labels[G3_TARGET].notna()
        final_y = labels.loc[full_mask, G3_TARGET]
        final_policy = fit_weight_policy(final_y, G3_TARGET, spec.policy)
        final_model = fit_weighted_model(
            spec=spec,
            target=G3_TARGET,
            x_fit=x_train.loc[full_mask],
            y_fit=final_y / CAPACITY_KWH[G3_TARGET],
            x_valid=None,
            y_valid=None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=final_policy.transform(final_y, G3_TARGET),
        )
        final_prefix = model_temp / f"{G3_TARGET}_final"
        save_model(final_model, spec.model_spec(), final_prefix)
        model_files.extend(model_temp.glob(f"{final_prefix.name}.*"))
        schema_path = model_temp / f"feature_schema_{G3_TARGET}.csv"
        pd.Series(list(x_train.columns), name="feature").to_csv(
            schema_path, index=False
        )
        model_files.append(schema_path)

        pred_test_raw = (
            np.asarray(final_model.predict(x_test), dtype=float)
            * CAPACITY_KWH[G3_TARGET]
        )
        pred_test = clip_kwh(pred_test_raw, G3_TARGET, spec.clip_policy)
        sample = read_csv(root / "open" / "sample_submission.csv")
        test_predictions = pd.DataFrame(
            {
                "forecast_id": sample["forecast_id"],
                "forecast_kst_dtm": sample["forecast_kst_dtm"],
                "target": G3_TARGET,
                "prediction": pred_test,
                "prediction_raw": pred_test_raw,
            }
        )
        oof = pd.concat(oof_rows, ignore_index=True).sort_values(
            ["target", "fold_id", "forecast_kst_dtm"]
        )
        expected = expected_oof_keys(
            labels
        )
        expected = expected.loc[expected["target"].eq(G3_TARGET)].reset_index(
            drop=True
        )
        assert_oof_keys(oof, expected)
        fold_metrics = pd.DataFrame(fold_rows)
        validation_metrics = _metric_row(oof, fold_metrics)
        paths = write_candidate_artifacts(
            run_id=candidate.run_id,
            output_root=output_root,
            oof=oof,
            test_predictions=test_predictions,
            fold_metrics=fold_metrics,
            validation_metrics=validation_metrics,
            config={
                "candidate": asdict(candidate),
                "model_spec": asdict(spec),
                "catalog_sha256": catalog_sha256,
                "feature_schema_hashes": {G3_TARGET: feature_schema_hash},
                "feature_dtype_hashes": {G3_TARGET: feature_dtype_hash},
                "feature_count": len(x_train.columns),
                "training_row_fingerprint": training_row_fingerprint,
                "fold_schema_fingerprint": fold_schema_fingerprint(),
                "oof_key_fingerprint": oof_key_fingerprint(oof),
                "final_n_estimators": {G3_TARGET: final_iteration},
                "software_versions": software_versions(),
                "random_state": 42,
                "seed_thread_contract": {
                    "random_state": 42,
                    "thread_count": "runtime_default",
                },
                "artifact_origin": "G3A_NATIVE_TRAINING",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            model_files=model_files,
            feature_lineage=lineage,
        )
    return {
        "run_id": candidate.run_id,
        "status": "TRAINED",
        "artifact_dir": str(paths["root"]),
    }


def _upsert_manifest(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    if path.exists():
        frame = pd.concat([_read_csv(path), frame], ignore_index=True)
    frame.drop_duplicates("run_id", keep="last").sort_values("run_id").to_csv(
        path, index=False
    )


def run_lgb_interaction(
    *,
    root: Path,
    output_root: Path,
    catalog: Any,
    catalog_sha256: str,
    run_ids: set[str] | None,
) -> dict[str, Any]:
    _require_replay_gate(root, catalog_sha256)
    selected = [
        candidate
        for candidate in catalog.package_candidates
        if run_ids is None or candidate.run_id in run_ids
    ]
    if not selected:
        raise ValueError("No package G3 Version A candidates selected")
    _require_local_source_eligibility(root, selected)
    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import build_feature_bundle

    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    contract = load_contract(root / "configs" / "gbdt_v6_external_data_contract.json")
    rows = [
        _train_g3_candidate(
            candidate=candidate,
            root=root,
            output_root=output_root,
            catalog_sha256=catalog_sha256,
            base_bundle=base_bundle,
            contract=contract,
        )
        for candidate in selected
    ]
    _upsert_manifest(
        root / "reports" / "analysis_runs" / "gbdt_g3_version_a_package_manifest.csv",
        rows,
    )
    return {"phase": "lgb-packages", "runs": rows}


def run_forward_interaction(
    *,
    root: Path,
    output_root: Path,
    catalog_sha256: str,
    selection_path: Path,
) -> dict[str, Any]:
    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import (
        CAPACITY_KWH,
        TARGET_COLS,
        build_feature_bundle,
        read_csv,
    )
    from g3_external_version_a import (
        G3ACandidate,
        build_g3a_bundle,
        feature_lineage_rows,
        interaction_fold_plan,
    )
    from train_gbdt_backbone_v3 import (
        actual_model_objective,
        objective_matches,
        software_versions,
    )
    from train_gbdt_candidates_v2 import (
        best_iteration,
        clip_kwh,
        coerce_numeric_frame,
        metrics_from_predictions,
        prediction_frame,
        save_model,
        select_feature_frame,
    )
    from train_gbdt_weight_sweep_v3 import fit_fold_weights, fit_weighted_model
    from validation_gbdt_v3 import (
        assert_oof_keys,
        canonical_sha256,
        expected_oof_keys,
        fold_masks,
        fold_schema_fingerprint,
        oof_key_fingerprint,
        rolling_fold_definitions,
    )
    from weights_gbdt_v3 import fit_weight_policy

    _require_replay_gate(root, catalog_sha256)
    selection = _read_csv(selection_path)
    plan = interaction_fold_plan(selection)
    run_id = "g3a_lgb_both_common_plus_selected_ecmwf"
    ordered_union = tuple(
        dict.fromkeys(block for blocks in plan.values() for block in blocks)
    )
    candidate = G3ACandidate(
        run_id=run_id, family="lightgbm", blocks=ordered_union
    )
    _require_local_source_eligibility(root, [candidate])
    selection_sha256 = hashlib.sha256(selection_path.read_bytes()).hexdigest()

    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    contract = load_contract(root / "configs" / "gbdt_v6_external_data_contract.json")
    stage_candidates = {
        stage: G3ACandidate(run_id=run_id, family="lightgbm", blocks=blocks)
        for stage, blocks in plan.items()
    }
    bundles: dict[tuple[str, ...], Any] = {}
    frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    schema_hashes: dict[str, str] = {}
    dtype_hashes: dict[str, str] = {}
    lineage_rows: list[pd.DataFrame] = []
    spec = family_spec(candidate)
    for stage, stage_candidate in stage_candidates.items():
        if stage_candidate.blocks not in bundles:
            bundles[stage_candidate.blocks] = build_g3a_bundle(
                base_bundle, stage_candidate, contract
            )
        bundle = bundles[stage_candidate.blocks]
        x_train = select_feature_frame(
            bundle.x_train[G3_TARGET], spec.feature_family
        )
        x_test = coerce_numeric_frame(
            bundle.x_test[G3_TARGET].loc[:, x_train.columns]
        )
        frames[stage] = (x_train, x_test)
        schema_hashes[stage] = canonical_sha256(list(x_train.columns))
        dtype_hashes[stage] = canonical_sha256(
            [f"{column}:{x_train[column].dtype}" for column in x_train.columns]
        )
        stage_lineage = feature_lineage_rows(bundle, stage_candidate).copy()
        stage_lineage["application_stage"] = stage
        lineage_rows.append(stage_lineage)

    labels = base_bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    training_row_fingerprint = canonical_sha256(
        labels.loc[labels[G3_TARGET].notna(), "forecast_kst_dtm"]
        .astype(str)
        .tolist()
    )
    oof_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    iterations: dict[str, int] = {}
    model_files: list[Path] = []
    with tempfile.TemporaryDirectory(prefix=f"{run_id}_models_") as temp_name:
        model_temp = Path(temp_name)
        for stage in ("F2", "F3"):
            fold = next(
                item
                for item in rolling_fold_definitions()
                if item.target == G3_TARGET and str(item.fold_id).endswith(stage)
            )
            x_train, _ = frames[stage]
            train_mask, valid_mask = fold_masks(labels, fold)
            y_fit = labels.loc[train_mask, G3_TARGET]
            y_valid = labels.loc[valid_mask, G3_TARGET]
            fit_weights, valid_weights, normalization_mean = fit_fold_weights(
                y_fit, y_valid, G3_TARGET, spec.policy
            )
            model = fit_weighted_model(
                spec=spec,
                target=G3_TARGET,
                x_fit=x_train.loc[train_mask],
                y_fit=y_fit / CAPACITY_KWH[G3_TARGET],
                x_valid=x_train.loc[valid_mask],
                y_valid=y_valid / CAPACITY_KWH[G3_TARGET],
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=fit_weights,
                sample_weight_valid=valid_weights,
            )
            actual_objective = actual_model_objective(model, spec.family)
            if not objective_matches(spec.objective, actual_objective, spec.family):
                raise ValueError(f"{run_id}/{stage}: objective mismatch")
            iteration = best_iteration(model, spec.max_estimators)
            iterations[stage] = int(iteration)
            pred_cf_raw = np.asarray(
                model.predict(x_train.loc[valid_mask]), dtype=float
            )
            pred_raw = pred_cf_raw * CAPACITY_KWH[G3_TARGET]
            frame = prediction_frame(
                labels,
                G3_TARGET,
                valid_mask,
                clip_kwh(pred_raw, G3_TARGET, spec.clip_policy),
                fold.fold_id,
                pred_raw_kwh=pred_raw,
                pred_cf_raw=pred_cf_raw,
            )
            oof_rows.append(frame)
            metrics = metrics_from_predictions(G3_TARGET, frame)
            fold_rows.append(
                {
                    "candidate": run_id,
                    "target": G3_TARGET,
                    "fold_id": fold.fold_id,
                    "selection_stage": stage,
                    "selected_blocks": "|".join(plan[stage]),
                    "feature_schema_hash": schema_hashes[stage],
                    "train_rows": int(train_mask.sum()),
                    "valid_rows": int(valid_mask.sum()),
                    "best_iteration": int(iteration),
                    "train_weight_normalization_mean": normalization_mean,
                    "one_minus_nmae": metrics["official_one_minus_nmae"],
                    "ficr": metrics["official_ficr"],
                    **metrics,
                }
            )
            prefix = model_temp / f"{G3_TARGET}_{stage}"
            save_model(model, spec.model_spec(), prefix)
            model_files.extend(model_temp.glob(f"{prefix.name}.*"))
            print(
                f"{run_id} {stage}: score={metrics['official_score']:.6f} "
                f"iter={iteration}",
                flush=True,
            )

        x_final, x_test_final = frames["FINAL"]
        full_mask = labels[G3_TARGET].notna()
        final_y = labels.loc[full_mask, G3_TARGET]
        final_policy = fit_weight_policy(final_y, G3_TARGET, spec.policy)
        final_iteration = max(80, int(np.median(list(iterations.values()))))
        final_model = fit_weighted_model(
            spec=spec,
            target=G3_TARGET,
            x_fit=x_final.loc[full_mask],
            y_fit=final_y / CAPACITY_KWH[G3_TARGET],
            x_valid=None,
            y_valid=None,
            n_estimators=final_iteration,
            early_stopping=False,
            sample_weight_fit=final_policy.transform(final_y, G3_TARGET),
        )
        final_prefix = model_temp / f"{G3_TARGET}_FINAL"
        save_model(final_model, spec.model_spec(), final_prefix)
        model_files.extend(model_temp.glob(f"{final_prefix.name}.*"))
        for stage, (x_train, _) in frames.items():
            path = model_temp / f"feature_schema_{stage}.csv"
            pd.Series(list(x_train.columns), name="feature").to_csv(path, index=False)
            model_files.append(path)

        pred_test_raw = (
            np.asarray(final_model.predict(x_test_final), dtype=float)
            * CAPACITY_KWH[G3_TARGET]
        )
        sample = read_csv(root / "open" / "sample_submission.csv")
        test_predictions = pd.DataFrame(
            {
                "forecast_id": sample["forecast_id"],
                "forecast_kst_dtm": sample["forecast_kst_dtm"],
                "target": G3_TARGET,
                "prediction": clip_kwh(
                    pred_test_raw, G3_TARGET, spec.clip_policy
                ),
                "prediction_raw": pred_test_raw,
            }
        )
        oof = pd.concat(oof_rows, ignore_index=True).sort_values(
            ["target", "fold_id", "forecast_kst_dtm"]
        )
        expected = expected_oof_keys(labels)
        expected = expected.loc[
            expected["target"].eq(G3_TARGET)
            & expected["fold_id"].astype(str).str.extract(
                r"(F[23])$", expand=False
            ).notna()
        ].reset_index(drop=True)
        assert_oof_keys(oof, expected)
        fold_metrics = pd.DataFrame(fold_rows)
        validation_metrics = _metric_row(oof, fold_metrics)
        lineage = pd.concat(lineage_rows, ignore_index=True).drop_duplicates()
        paths = write_candidate_artifacts(
            run_id=run_id,
            output_root=output_root,
            oof=oof,
            test_predictions=test_predictions,
            fold_metrics=fold_metrics,
            validation_metrics=validation_metrics,
            config={
                "candidate": {
                    "run_id": run_id,
                    "family": "lightgbm",
                    "blocks_by_stage": {key: list(value) for key, value in plan.items()},
                },
                "model_spec": asdict(spec),
                "catalog_sha256": catalog_sha256,
                "selection_artifact": str(selection_path.relative_to(root)),
                "selection_sha256": selection_sha256,
                "selection_history_folds": dict(
                    zip(
                        selection["evaluation_fold"].astype(str),
                        selection["history_folds"].astype(str),
                        strict=True,
                    )
                ),
                "feature_schema_hash": schema_hashes["FINAL"],
                "feature_schema_hashes_by_stage": schema_hashes,
                "feature_dtype_hashes_by_stage": dtype_hashes,
                "training_row_fingerprint": training_row_fingerprint,
                "fold_schema_fingerprint": fold_schema_fingerprint(),
                "oof_key_fingerprint": oof_key_fingerprint(oof),
                "final_n_estimators": {G3_TARGET: final_iteration},
                "software_versions": software_versions(),
                "random_state": 42,
                "seed_thread_contract": {
                    "random_state": 42,
                    "thread_count": "runtime_default",
                },
                "artifact_origin": "G3A_FORWARD_NESTED_INTERACTION",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            model_files=model_files,
            feature_lineage=lineage,
        )
    row = {
        "run_id": run_id,
        "status": "TRAINED",
        "artifact_dir": str(paths["root"]),
        "selection_sha256": selection_sha256,
    }
    _upsert_manifest(
        root
        / "reports"
        / "analysis_runs"
        / "gbdt_g3_version_a_interaction_manifest.csv",
        [row],
    )
    return {"phase": "lgb-interaction", "runs": [row]}


def _family_artifact_reusable(
    candidate: FamilyTransferCandidate,
    output_root: Path,
    expected_signature_payload: Mapping[str, Any],
) -> bool:
    run_root = Path(output_root) / candidate.run_id
    required = (
        run_root / "oof_predictions.parquet",
        run_root / "test_predictions.parquet",
        run_root / "fold_metrics.csv",
        run_root / "validation_metrics.csv",
        run_root / "candidate_config.json",
    )
    if not all(path.exists() for path in required):
        return False
    try:
        config = json.loads(required[-1].read_text(encoding="utf-8"))
        oof = pd.read_parquet(required[0])
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    stored_payload = {
        key: config.get(key) for key in expected_signature_payload
    }
    if not (
        stored_payload == dict(expected_signature_payload)
        and family_artifact_reproducibility_contract_complete(config)
    ):
        return False
    from validation_gbdt_v3 import oof_key_fingerprint

    return bool(
        set(oof["target"].astype(str)) == {G3_TARGET}
        and not oof.duplicated(["target", "fold_id", "forecast_kst_dtm"]).any()
        and oof_key_fingerprint(oof)
        == expected_signature_payload["expected_oof_key_fingerprint"]
    )


def _family_signature_payload(
    *,
    candidate: FamilyTransferCandidate,
    catalog_sha256: str,
    spec: WeightSweepSpec,
    schema_hashes: Mapping[str, str],
    dtype_hashes: Mapping[str, str],
    training_row_fingerprint: str,
    expected_oof_key_fingerprint: str,
    software: Mapping[str, str],
    fold_schema_fingerprint: str,
    random_state: int = 42,
) -> dict[str, Any]:
    return {
        "catalog_sha256": catalog_sha256,
        "selection_sha256": candidate.selection_sha256,
        "candidate": json.loads(json.dumps(asdict(candidate))),
        "model_spec": json.loads(json.dumps(asdict(spec))),
        "blocks_by_stage": {
            stage: list(candidate.blocks_by_stage[stage])
            for stage in FAMILY_TRANSFER_HISTORY
        },
        "feature_schema_hashes_by_stage": dict(schema_hashes),
        "feature_dtype_hashes_by_stage": dict(dtype_hashes),
        "training_row_fingerprint": training_row_fingerprint,
        "fold_schema_fingerprint": fold_schema_fingerprint,
        "expected_oof_key_fingerprint": expected_oof_key_fingerprint,
        "software_versions": dict(software),
        "seed_thread_contract": {
            "random_state": int(random_state),
            "thread_count": "runtime_default",
        },
    }


def _augment_native_replay_config(
    *,
    candidate: FamilyTransferCandidate,
    root: Path,
    output_root: Path,
    catalog_sha256: str,
) -> dict[str, Any]:
    from train_gbdt_backbone_v3 import software_versions
    from train_gbdt_candidates_v2 import metrics_from_predictions
    from validation_gbdt_v3 import canonical_sha256, fold_schema_fingerprint

    artifact_root = output_root / candidate.run_id
    config_path = artifact_root / "candidate_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    replay = pd.read_parquet(artifact_root / "oof_predictions.parquet")
    anchor_root = root / "open" / f"{candidate.anchor_run_id}_models"
    anchor = _g3_part(_read_csv(anchor_root / "oof_predictions.csv"))
    anchor_config = json.loads(
        (anchor_root / "candidate_config.json").read_text(encoding="utf-8")
    )
    anchor_metrics = metrics_from_predictions(G3_TARGET, anchor)
    replay_metrics = metrics_from_predictions(G3_TARGET, replay)
    schema_hash = str(config["feature_schema_hashes"][G3_TARGET])
    expected_schema = candidate.expected_schema_hashes_by_stage["FINAL"]
    diagnostics = replay_diagnostics(
        anchor,
        replay,
        capacity_kwh=21000.0,
        same_feature_schema_hash=(
            schema_hash == expected_schema == anchor_config.get("feature_hash")
        ),
        same_training_row_fingerprint=True,
        official_score_abs_delta=float(
            replay_metrics["official_score"] - anchor_metrics["official_score"]
        ),
    )
    anchor_candidate = anchor_config.get("candidate", {})
    replay_spec = config.get("model_spec", {})
    diagnostics.update(
        {
            "same_software_versions": (
                anchor_config.get("software_versions") == software_versions()
            ),
            "same_objective_policy": bool(
                anchor_candidate.get("objective") == replay_spec.get("objective")
                and float(anchor_candidate.get("alpha"))
                == float(replay_spec.get("policy", {}).get("alpha"))
            ),
            "same_seed_thread_contract": False,
            "same_feature_dtype_contract": False,
            "same_feature_order": schema_hash == anchor_config.get("feature_hash"),
            "same_weight_policy": float(anchor_candidate.get("alpha"))
            == float(replay_spec.get("policy", {}).get("alpha")),
        }
    )
    state = replay_gate(diagnostics)
    config.update(
        {
            "anchor_run_id": candidate.anchor_run_id,
            "survivor_role": "native",
            "selection_sha256": candidate.selection_sha256,
            "blocks_by_stage": {
                stage: [] for stage in FAMILY_TRANSFER_HISTORY
            },
            "selection_history_folds": dict(candidate.selection_history_folds),
            "feature_schema_hashes_by_stage": {
                stage: schema_hash for stage in FAMILY_TRANSFER_HISTORY
            },
            "feature_dtype_hashes_by_stage": {
                stage: config["feature_dtype_hashes"][G3_TARGET]
                for stage in FAMILY_TRANSFER_HISTORY
            },
            "expected_oof_key_fingerprint": config["oof_key_fingerprint"],
            "replay_state": state,
            "replay_diagnostics": diagnostics,
        }
    )
    signature_payload = _family_signature_payload(
        candidate=candidate,
        catalog_sha256=catalog_sha256,
        spec=family_spec(candidate),
        schema_hashes=config["feature_schema_hashes_by_stage"],
        dtype_hashes=config["feature_dtype_hashes_by_stage"],
        training_row_fingerprint=config["training_row_fingerprint"],
        expected_oof_key_fingerprint=config["expected_oof_key_fingerprint"],
        software=config["software_versions"],
        fold_schema_fingerprint=config.get(
            "fold_schema_fingerprint", fold_schema_fingerprint()
        ),
    )
    config["artifact_signature"] = family_artifact_signature(config)
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"run_id": candidate.run_id, "status": state, "artifact_dir": str(artifact_root)}


def _train_staged_family_candidate(
    *,
    candidate: FamilyTransferCandidate,
    root: Path,
    output_root: Path,
    catalog_sha256: str,
    base_bundle: Any,
    contract: Any,
    replay_candidate: FamilyTransferCandidate,
    random_state: int = 42,
) -> dict[str, Any]:
    from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, read_csv
    from g3_external_version_a import G3ACandidate, build_g3a_bundle, feature_lineage_rows
    from train_gbdt_backbone_v3 import actual_model_objective, objective_matches, software_versions
    from train_gbdt_candidates_v2 import (
        best_iteration,
        clip_kwh,
        coerce_numeric_frame,
        metrics_from_predictions,
        prediction_frame,
        save_model,
        select_feature_frame,
    )
    from train_gbdt_weight_sweep_v3 import fit_fold_weights, fit_weighted_model
    from validation_gbdt_v3 import (
        assert_oof_keys,
        canonical_sha256,
        expected_oof_keys,
        fold_masks,
        fold_schema_fingerprint,
        oof_key_fingerprint,
        rolling_fold_definitions,
    )
    from weights_gbdt_v3 import fit_weight_policy

    spec = family_spec(candidate)
    frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    schema_hashes: dict[str, str] = {}
    dtype_hashes: dict[str, str] = {}
    lineage_rows: list[pd.DataFrame] = []
    for stage in FAMILY_TRANSFER_HISTORY:
        stage_candidate = G3ACandidate(
            run_id=candidate.run_id,
            family=candidate.family,
            blocks=tuple(candidate.blocks_by_stage[stage]),
        )
        bundle = build_g3a_bundle(base_bundle, stage_candidate, contract)
        x_train = select_feature_frame(bundle.x_train[G3_TARGET], spec.feature_family)
        x_test = coerce_numeric_frame(bundle.x_test[G3_TARGET].loc[:, x_train.columns])
        frames[stage] = (x_train, x_test)
        schema_hashes[stage] = canonical_sha256(list(x_train.columns))
        dtype_hashes[stage] = canonical_sha256(
            [f"{column}:{x_train[column].dtype}" for column in x_train.columns]
        )
        if schema_hashes[stage] != candidate.expected_schema_hashes_by_stage[stage]:
            raise ValueError(f"{candidate.run_id}/{stage}: catalog schema hash is stale")
        lineage = feature_lineage_rows(bundle, stage_candidate).copy()
        lineage["application_stage"] = stage
        lineage_rows.append(lineage)

    labels = base_bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    training_rows = canonical_sha256(
        labels.loc[labels[G3_TARGET].notna(), "forecast_kst_dtm"].astype(str).tolist()
    )
    expected = expected_oof_keys(labels)
    expected = expected.loc[expected["target"].eq(G3_TARGET)].reset_index(drop=True)
    expected_fingerprint = oof_key_fingerprint(expected)
    signature_payload = _family_signature_payload(
        candidate=candidate,
        catalog_sha256=catalog_sha256,
        spec=spec,
        schema_hashes=schema_hashes,
        dtype_hashes=dtype_hashes,
        training_row_fingerprint=training_rows,
        expected_oof_key_fingerprint=expected_fingerprint,
        software=software_versions(),
        fold_schema_fingerprint=fold_schema_fingerprint(),
        random_state=random_state,
    )
    if _family_artifact_reusable(candidate, output_root, signature_payload):
        return {"run_id": candidate.run_id, "status": "VERIFIED_FRESH_ARTIFACT", "artifact_dir": str(output_root / candidate.run_id)}

    oof_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    iterations: list[int] = []
    model_files: list[Path] = []
    replay_root = output_root / replay_candidate.run_id
    replay_oof = pd.read_parquet(replay_root / "oof_predictions.parquet")
    replay_folds = _read_csv(replay_root / "fold_metrics.csv")
    with _temporary_model_random_state(random_state), tempfile.TemporaryDirectory(
        prefix=f"{candidate.run_id}_models_"
    ) as temp_name:
        model_temp = Path(temp_name)
        for fold in (item for item in rolling_fold_definitions() if item.target == G3_TARGET):
            fold_label = str(fold.fold_id).rsplit("-", 1)[-1]
            stage = "F2" if fold_label in {"F1", "F2"} else "F3"
            if candidate.survivor_role == "diversity" and not candidate.blocks_by_stage[stage]:
                copied_oof = replay_oof.loc[replay_oof["fold_id"].astype(str).eq(str(fold.fold_id))].copy()
                copied_metrics = replay_folds.loc[replay_folds["fold_id"].astype(str).eq(str(fold.fold_id))].iloc[0].to_dict()
                copied_metrics.update({"candidate": candidate.run_id, "selection_stage": stage, "selected_blocks": "", "feature_schema_hash": schema_hashes[stage]})
                oof_rows.append(copied_oof)
                fold_rows.append(copied_metrics)
                iterations.append(int(copied_metrics["best_iteration"]))
                for source in (replay_root / "models").glob(f"{G3_TARGET}_{fold.fold_id}.*"):
                    copied = model_temp / source.name
                    shutil.copy2(source, copied)
                    model_files.append(copied)
                continue
            x_train, _ = frames[stage]
            train_mask, valid_mask = fold_masks(labels, fold)
            y_fit = labels.loc[train_mask, G3_TARGET]
            y_valid = labels.loc[valid_mask, G3_TARGET]
            fit_weights, valid_weights, normalization_mean = fit_fold_weights(y_fit, y_valid, G3_TARGET, spec.policy)
            model = fit_weighted_model(
                spec=spec, target=G3_TARGET, x_fit=x_train.loc[train_mask],
                y_fit=y_fit / CAPACITY_KWH[G3_TARGET], x_valid=x_train.loc[valid_mask],
                y_valid=y_valid / CAPACITY_KWH[G3_TARGET], n_estimators=spec.max_estimators,
                early_stopping=True, sample_weight_fit=fit_weights, sample_weight_valid=valid_weights,
            )
            if not objective_matches(spec.objective, actual_model_objective(model, spec.family), spec.family):
                raise ValueError(f"{candidate.run_id}/{fold.fold_id}: objective mismatch")
            iteration = best_iteration(model, spec.max_estimators)
            iterations.append(iteration)
            pred_cf = np.asarray(model.predict(x_train.loc[valid_mask]), dtype=float)
            pred_raw = pred_cf * CAPACITY_KWH[G3_TARGET]
            frame = prediction_frame(labels, G3_TARGET, valid_mask, clip_kwh(pred_raw, G3_TARGET, spec.clip_policy), fold.fold_id, pred_raw_kwh=pred_raw, pred_cf_raw=pred_cf)
            oof_rows.append(frame)
            metrics = metrics_from_predictions(G3_TARGET, frame)
            fold_rows.append({"candidate": candidate.run_id, "target": G3_TARGET, "fold_id": fold.fold_id, "selection_stage": stage, "selected_blocks": "|".join(candidate.blocks_by_stage[stage]), "feature_schema_hash": schema_hashes[stage], "train_rows": int(train_mask.sum()), "valid_rows": int(valid_mask.sum()), "best_iteration": int(iteration), "train_weight_normalization_mean": normalization_mean, **metrics})
            prefix = model_temp / f"{G3_TARGET}_{fold.fold_id}"
            save_model(model, spec.model_spec(), prefix)
            model_files.extend(model_temp.glob(f"{prefix.name}.*"))

        x_final, x_test = frames["FINAL"]
        full_mask = labels[G3_TARGET].notna()
        final_y = labels.loc[full_mask, G3_TARGET]
        final_policy = fit_weight_policy(final_y, G3_TARGET, spec.policy)
        final_iteration = max(80, int(np.median(iterations)))
        final_model = fit_weighted_model(spec=spec, target=G3_TARGET, x_fit=x_final.loc[full_mask], y_fit=final_y / CAPACITY_KWH[G3_TARGET], x_valid=None, y_valid=None, n_estimators=final_iteration, early_stopping=False, sample_weight_fit=final_policy.transform(final_y, G3_TARGET))
        if not objective_matches(spec.objective, actual_model_objective(final_model, spec.family), spec.family):
            raise ValueError(f"{candidate.run_id}/FINAL: objective mismatch")
        final_prefix = model_temp / f"{G3_TARGET}_FINAL"
        save_model(final_model, spec.model_spec(), final_prefix)
        model_files.extend(model_temp.glob(f"{final_prefix.name}.*"))
        for stage, (x_train, _) in frames.items():
            schema_path = model_temp / f"feature_schema_{stage}.csv"
            pd.Series(list(x_train.columns), name="feature").to_csv(schema_path, index=False)
            model_files.append(schema_path)
        pred_test_raw = np.asarray(final_model.predict(x_test), dtype=float) * CAPACITY_KWH[G3_TARGET]
        sample = read_csv(root / "open" / "sample_submission.csv")
        test_predictions = pd.DataFrame({"forecast_id": sample["forecast_id"], "forecast_kst_dtm": sample["forecast_kst_dtm"], "target": G3_TARGET, "prediction": clip_kwh(pred_test_raw, G3_TARGET, spec.clip_policy), "prediction_raw": pred_test_raw})
        oof = pd.concat(oof_rows, ignore_index=True).sort_values(["target", "fold_id", "forecast_kst_dtm"])
        for key_frame in (oof, expected):
            key_frame["target"] = key_frame["target"].astype(str)
            key_frame["fold_id"] = key_frame["fold_id"].astype(str)
            key_frame["forecast_kst_dtm"] = pd.to_datetime(
                key_frame["forecast_kst_dtm"]
            ).astype("datetime64[ns]")
        assert_oof_keys(oof, expected)
        fold_metrics = pd.DataFrame(fold_rows)
        validation_metrics = _metric_row(oof, fold_metrics)
        config = {
            **signature_payload,
            "artifact_signature": family_artifact_signature(signature_payload),
            "anchor_run_id": candidate.anchor_run_id,
            "survivor_role": candidate.survivor_role,
            "selection_history_folds": dict(candidate.selection_history_folds),
            "source_atomic_evidence": dict(candidate.source_atomic_evidence),
            "oof_key_fingerprint": oof_key_fingerprint(oof),
            "final_n_estimators": {G3_TARGET: final_iteration},
            "artifact_origin": "G3A_FAMILY_TRANSFER_FRESH",
            "confirmation_random_state": int(random_state),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        paths = write_candidate_artifacts(
            run_id=candidate.run_id, output_root=output_root, oof=oof,
            test_predictions=test_predictions, fold_metrics=fold_metrics,
            validation_metrics=validation_metrics, config=config,
            model_files=model_files,
            feature_lineage=pd.concat(lineage_rows, ignore_index=True).drop_duplicates(),
        )
        stored_config = json.loads(paths["config"].read_text(encoding="utf-8"))
        stored_config["artifact_signature"] = family_artifact_signature(stored_config)
        paths["config"].write_text(
            json.dumps(stored_config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return {"run_id": candidate.run_id, "status": "TRAINED", "artifact_dir": str(paths["root"])}


def run_family_transfer(
    *, root: Path, output_root: Path, catalog: FamilyTransferCatalog,
    run_ids: set[str] | None = None,
) -> dict[str, Any]:
    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import build_feature_bundle

    selected = [row for row in catalog.candidates if run_ids is None or row.run_id in run_ids]
    if not selected:
        raise ValueError("No family-transfer candidates selected")
    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    contract = load_contract(root / "configs" / "gbdt_v6_external_data_contract.json")
    rows: list[dict[str, Any]] = []
    by_family = {family: [row for row in catalog.candidates if row.family == family] for family in FAMILY_TRANSFER_ANCHORS}
    for family, family_candidates in by_family.items():
        if not any(row.family == family for row in selected):
            continue
        replay_candidate = next(row for row in family_candidates if row.survivor_role == "native")
        trained = _train_g3_candidate(candidate=replay_candidate, root=root, output_root=output_root, catalog_sha256=catalog.catalog_sha256, base_bundle=base_bundle, contract=contract)
        replay_row = _augment_native_replay_config(candidate=replay_candidate, root=root, output_root=output_root, catalog_sha256=catalog.catalog_sha256)
        replay_row["training_status"] = trained["status"]
        rows.append(replay_row)
        if replay_row["status"] not in {"EXACT_REPLAY", "COMPATIBILITY_REPLAY"}:
            continue
        for candidate in family_candidates:
            if candidate.survivor_role == "native" or candidate not in selected:
                continue
            rows.append(_train_staged_family_candidate(candidate=candidate, root=root, output_root=output_root, catalog_sha256=catalog.catalog_sha256, base_bundle=base_bundle, contract=contract, replay_candidate=replay_candidate))
    _upsert_manifest(root / "reports" / "analysis_runs" / "gbdt_g3_version_a_family_manifest.csv", rows)
    return {"phase": "family-transfer", "catalog_sha256": catalog.catalog_sha256, "runs": rows}


def _repository_relative_artifact_path(root: Path, value: Path | str) -> str:
    path = Path(value).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"artifact path is outside repository: {path}") from exc


def run_confirmation(
    *,
    root: Path,
    output_root: Path,
    catalog: FamilyTransferCatalog,
    decision_path: Path,
) -> dict[str, Any]:
    """Train the single frozen second-seed CatBoost confirmation candidate."""

    decision = json.loads(Path(decision_path).read_text(encoding="utf-8"))
    plan = confirmation_plan(decision)
    if len(plan) > 2:
        raise ValueError("A5 forecast confirmation exceeds the remediated two-fit budget")
    if not plan:
        return {
            "phase": "confirm",
            "forecast_fit_count": 0,
            "bootstrap_replicates": CONFIRMATION_BOOTSTRAP_REPLICATES,
            "runs": [],
            "status": "NO_ELIGIBLE_A4_WINNER",
        }

    by_id = {candidate.run_id: candidate for candidate in catalog.candidates}
    parent = by_id.get(plan[0].parent_run_id)
    replay = by_id.get("g3a_cat_native_replay")
    if parent is None or replay is None:
        raise ValueError("A5 requires frozen Cat diversity and native replay candidates")
    if parent.family != "catboost" or parent.target != G3_TARGET:
        raise ValueError("A5 confirmation parent must be G3-only CatBoost")
    replay_config = json.loads(
        (output_root / replay.run_id / "candidate_config.json").read_text(
            encoding="utf-8"
        )
    )
    if replay_config.get("replay_state") not in {
        "EXACT_REPLAY",
        "COMPATIBILITY_REPLAY",
    }:
        raise ValueError("A5 confirmation requires a passing Cat native replay")

    from external_features_gbdt_v6 import load_contract
    from features_gbdt_v2 import build_feature_bundle

    base_bundle = build_feature_bundle(root / "open", interpolate=False)
    contract = load_contract(root / "configs" / "gbdt_v6_external_data_contract.json")
    rows: list[dict[str, Any]] = []
    for frozen in plan:
        candidate = replace(parent, run_id=frozen.run_id)
        row = _train_staged_family_candidate(
            candidate=candidate,
            root=root,
            output_root=output_root,
            catalog_sha256=catalog.catalog_sha256,
            base_bundle=base_bundle,
            contract=contract,
            replay_candidate=replay,
            random_state=frozen.random_state,
        )
        row["artifact_dir"] = _repository_relative_artifact_path(
            root, str(row["artifact_dir"])
        )
        rows.append(
            {
                **row,
                "family": frozen.family,
                "target": frozen.target,
                "parent_run_id": frozen.parent_run_id,
                "random_state": frozen.random_state,
                "bootstrap_seed": CONFIRMATION_RANDOM_STATE,
                "bootstrap_replicates": CONFIRMATION_BOOTSTRAP_REPLICATES,
                "submission_authorized": False,
            }
        )
    configs = {
        frozen.run_id: json.loads(
            (output_root / frozen.run_id / "candidate_config.json").read_text(
                encoding="utf-8"
            )
        )
        for frozen in plan
    }
    environment_fingerprint = require_matching_confirmation_environment(
        configs["g3a_cat_diversity_confirm_control_seed_42_current_env"],
        configs["g3a_cat_diversity_confirm_seed_20260718"],
    )
    for row in rows:
        row["environment_fingerprint"] = environment_fingerprint
    _upsert_manifest(
        root
        / "reports"
        / "analysis_runs"
        / "gbdt_g3_version_a_confirmation_fit_manifest.csv",
        rows,
    )
    return {
        "phase": "confirm",
        "forecast_fit_count": len(rows),
        "newly_trained_fit_count": sum(
            str(row["status"]) == "TRAINED" for row in rows
        ),
        "environment_fingerprint": environment_fingerprint,
        "bootstrap_replicates": CONFIRMATION_BOOTSTRAP_REPLICATES,
        "runs": rows,
        "status": "TRAINED",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train G3 external Version A candidates")
    parser.add_argument(
        "--phase",
        required=True,
        choices=(
            "lgb-replay",
            "lgb-atomic",
            "lgb-packages",
            "lgb-interaction",
            "family-transfer",
            "confirm",
        ),
    )
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--runs", nargs="*")
    parser.add_argument(
        "--decision",
        type=Path,
        default=Path("reports/analysis_runs/gbdt_g3_version_a_decision.json"),
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path("reports/analysis_runs/gbdt_g3_version_a_forward_selection.csv"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("reports/artifacts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    root = ROOT.resolve()
    if args.phase == "confirm" and args.catalog == DEFAULT_CATALOG:
        args.catalog = DEFAULT_FAMILY_CATALOG
    catalog_path = (root / args.catalog).resolve() if not args.catalog.is_absolute() else args.catalog
    output_root = (
        (root / args.output_root).resolve()
        if not args.output_root.is_absolute()
        else args.output_root
    )
    _require_clean_catalog(root, catalog_path)
    requested = set(args.runs) if args.runs else None
    if args.phase in {"family-transfer", "confirm"}:
        catalog = load_family_transfer_catalog(catalog_path)
        if args.phase == "family-transfer":
            result = run_family_transfer(
                root=root,
                output_root=output_root,
                catalog=catalog,
                run_ids=requested,
            )
        else:
            decision_path = (
                (root / args.decision).resolve()
                if not args.decision.is_absolute()
                else args.decision
            )
            result = run_confirmation(
                root=root,
                output_root=output_root,
                catalog=catalog,
                decision_path=decision_path,
            )
    else:
        from g3_external_version_a import load_g3a_catalog

        catalog = load_g3a_catalog(catalog_path)
        catalog_sha256 = _catalog_hash(catalog_path)
    if args.phase == "lgb-replay":
        result = run_lgb_replay(
            root=root,
            output_root=output_root,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
        )
    elif args.phase == "lgb-atomic":
        result = run_lgb_atomic(
            root=root,
            output_root=output_root,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
            run_ids=requested,
        )
    elif args.phase == "lgb-packages":
        result = run_lgb_interaction(
            root=root,
            output_root=output_root,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
            run_ids=requested,
        )
    elif args.phase == "lgb-interaction":
        selection_path = (
            (root / args.selection).resolve()
            if not args.selection.is_absolute()
            else args.selection
        )
        result = run_forward_interaction(
            root=root,
            output_root=output_root,
            catalog_sha256=catalog_sha256,
            selection_path=selection_path,
        )
    elif args.phase not in {"family-transfer", "confirm"}:
        raise SystemExit(f"Phase {args.phase} is outside the requested A0-A2 scope")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
