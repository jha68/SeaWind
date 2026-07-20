from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import lightgbm as lgb

from features_gbdt_v2 import (
    CAPACITY_KWH,
    TARGET_COLS,
    FeatureBundle,
    build_feature_bundle,
)
from features_gbdt_v9 import (
    build_v9_bundle,
    materialize_v9_candidate_target_schema,
)
from features_gbdt_v7 import feature_schema_hash as lineage_schema_hash
from mos_gbdt_v9 import MOS_COLUMNS
from gbdt_v9 import (
    V9Candidate,
    V9Catalog,
    V9Contract,
    V9MOSContract,
    canonical_sha256,
    load_v9_catalog,
    load_v9_contract,
    load_v9_mos_contract,
)
from metrics_gbdt_v5 import summarize_official_metrics
from train_gbdt_backbone_v3 import (
    actual_model_objective,
    feature_schema_hash,
    file_sha256,
    objective_matches,
    software_versions,
)
from train_gbdt_candidates_v2 import (
    best_iteration,
    clip_kwh,
    coerce_numeric_frame,
    select_feature_frame,
    target_hyperparams,
)
from train_gbdt_weight_sweep_v3 import (
    WeightSweepSpec,
    fit_fold_weights,
)
from validation_gbdt_v3 import (
    FoldDefinition,
    fold_masks,
    fold_schema_fingerprint,
    oof_key_fingerprint,
    rolling_fold_definitions,
)
from weights_gbdt_v3 import WeightPolicy


FORECAST_TIME_COLUMN = "forecast_kst_dtm"
TASK4_CANDIDATES = {
    "C0": "v9_lgb_native_replay",
    "C1": "v9_lgb_official_only_control",
}
TASK5_CANDIDATES = {
    "C2": "v9_lgb_kma_compact",
    "C3": "v9_lgb_kma_gefs",
    "C4": "v9_lgb_full_source",
    "C5": "v9_lgb_full_interaction",
}
DIRECT_CANDIDATES = {**TASK4_CANDIDATES, **TASK5_CANDIDATES, "C6": "v9_lgb_full_mos"}
FOLD_PARTITIONS = ("F1", "F2", "F3")
SURFACE_RUN_IDS = TASK4_CANDIDATES
V9_REPLAY_LIMITS = {
    "correlation_min": 0.999,
    "score_abs_delta_max": 0.0005,
    "mean_absolute_delta_capacity_max": 0.001,
    "p99_absolute_delta_capacity_max": 0.005,
    "max_absolute_delta_capacity_max": 0.02,
    "volume_abs_shift_max": 0.005,
}
MOS_CANDIDATE = {"C6": "v9_lgb_full_mos"}

SIGNATURE_FIELDS = frozenset(
    {
        "artifact_signature",
        "candidate_id",
        "run_id",
        "fold_id",
        "target",
        "contract_sha256",
        "catalog_sha256",
        "fold_schema",
        "fold_schema_fingerprint",
        "fold_definition",
        "source_manifest_sha256",
        "final_candidate_schema_sha256",
        "code_hashes",
        "software_versions",
        "training_row_fingerprint",
        "validation_key_fingerprint",
        "selected_columns",
        "objective",
        "seed",
        "verified_model_seed",
        "clipping_policy",
        "native_feature_hash",
        "final_feature_schema_hash",
        "candidate_spec",
        "artifact_contents",
    }
)


@dataclass(frozen=True)
class V9LGBSpec(WeightSweepSpec):
    seed: int = 42


@dataclass(frozen=True)
class FoldArtifact:
    candidate_id: str
    run_id: str
    fold_id: str
    target: str
    artifact_dir: Path
    prediction_path: Path
    signature_path: Path


@dataclass(frozen=True)
class CandidateArtifact:
    candidate_id: str
    run_id: str
    folds: tuple[FoldArtifact, ...]
    final_refit: bool = False


@dataclass(frozen=True)
class C6Authorization:
    selection_path: str
    root: str
    artifact_root: str
    surface_decision_path: str
    selected_parent_id: str
    evidence_json: str
    authorization_sha256: str

    @property
    def evidence(self) -> dict[str, Any]:
        payload = json.loads(self.evidence_json)
        if type(payload) is not dict:
            raise ValueError("C6 authorization evidence must be a JSON object")
        return payload


@dataclass(frozen=True)
class _TrainingGate:
    contract: V9Contract
    catalog: V9Catalog
    source_manifest: Mapping[str, Any]
    final_schema: Mapping[str, Any]


def _candidate_identity(
    candidate: V9Candidate | Mapping[str, Any] | str,
) -> tuple[str, str]:
    if isinstance(candidate, V9Candidate):
        identity = candidate.candidate_id, candidate.run_id
    elif isinstance(candidate, Mapping):
        identity = str(candidate.get("candidate_id", "")), str(
            candidate.get("run_id", "")
        )
    elif isinstance(candidate, str):
        if candidate in TASK4_CANDIDATES:
            identity = candidate, TASK4_CANDIDATES[candidate]
        else:
            matches = [
                (candidate_id, run_id)
                for candidate_id, run_id in TASK4_CANDIDATES.items()
                if run_id == candidate
            ]
            identity = matches[0] if len(matches) == 1 else ("", "")
    else:
        identity = "", ""
    if TASK4_CANDIDATES.get(identity[0]) != identity[1]:
        raise ValueError("Task 4 supports only the frozen C0/C1 candidates")
    return identity


def _direct_candidate_identity(
    candidate: V9Candidate | Mapping[str, Any] | str,
) -> tuple[str, str]:
    if isinstance(candidate, V9Candidate):
        identity = candidate.candidate_id, candidate.run_id
    elif isinstance(candidate, Mapping):
        identity = str(candidate.get("candidate_id", "")), str(
            candidate.get("run_id", "")
        )
    elif isinstance(candidate, str):
        if candidate in DIRECT_CANDIDATES:
            identity = candidate, DIRECT_CANDIDATES[candidate]
        else:
            matches = [
                (candidate_id, run_id)
                for candidate_id, run_id in DIRECT_CANDIDATES.items()
                if run_id == candidate
            ]
            identity = matches[0] if len(matches) == 1 else ("", "")
    else:
        identity = "", ""
    if DIRECT_CANDIDATES.get(identity[0]) != identity[1]:
        raise ValueError("V9 direct training supports only frozen C0-C6 candidates")
    return identity


def v9_lgb_spec(
    candidate: V9Candidate | Mapping[str, Any] | str,
    seed: int = 42,
) -> WeightSweepSpec:
    candidate_id, run_id = _candidate_identity(candidate)
    if type(seed) is not int or seed < 0:
        raise ValueError("V9 LightGBM seed must be a nonnegative integer")
    return V9LGBSpec(
        run_id=run_id,
        run_name=(
            "GBDT V9 native LightGBM replay"
            if candidate_id == "C0"
            else "GBDT V9 official-only fit-row control"
        ),
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
        reference_run_id=None,
        regularization_profile="default",
        clip_policy="capacity",
        seed=seed,
    )


def _v9_direct_lgb_spec(
    candidate: V9Candidate | Mapping[str, Any] | str,
    seed: int = 42,
) -> V9LGBSpec:
    candidate_id, run_id = _direct_candidate_identity(candidate)
    if candidate_id in TASK4_CANDIDATES:
        return v9_lgb_spec(candidate, seed=seed)
    if type(seed) is not int or seed < 0:
        raise ValueError("V9 LightGBM seed must be a nonnegative integer")
    return V9LGBSpec(
        run_id=run_id,
        run_name={
            "C2": "GBDT V9 compact KMA fusion",
            "C3": "GBDT V9 compact KMA and GEFS fusion",
            "C4": "GBDT V9 full target-scoped source fusion",
            "C5": "GBDT V9 full multi-source interaction fusion",
            "C6": "GBDT V9 conditional MOS extension",
        }[candidate_id],
        family="lightgbm",
        objective="regression_l1",
        feature_family="spatial_full_hardened",
        max_estimators=1400,
        learning_rate=0.035,
        policy=WeightPolicy(kind="mixed", alpha=2.25, beta=0.25),
        reference_run_id=None,
        regularization_profile="default",
        clip_policy="capacity",
        seed=seed,
    )


def _fold_payload(fold: FoldDefinition) -> dict[str, str]:
    return {
        key: value.isoformat() if isinstance(value, pd.Timestamp) else str(value)
        for key, value in asdict(fold).items()
    }


def resolve_frozen_fold(fold: FoldDefinition, target: str) -> FoldDefinition:
    """Resolve and compare the complete frozen definition before any data use."""
    if not isinstance(fold, FoldDefinition) or fold.target != target:
        raise ValueError("training requires an explicit matching frozen fold definition")
    matches = [
        expected
        for expected in rolling_fold_definitions()
        if expected.fold_id == fold.fold_id and expected.target == target
    ]
    if len(matches) != 1 or fold != matches[0]:
        raise ValueError("provided fold differs from the complete frozen fold definition")
    return matches[0]


def make_v9_lgb_model(
    spec: V9LGBSpec,
    target: str,
    n_estimators: int,
    early_stopping: bool,
) -> lgb.LGBMRegressor:
    """Construct V9 LightGBM locally so its frozen seed is actually applied."""
    del early_stopping  # callbacks are applied by fit_v9_weighted_model
    if not isinstance(spec, V9LGBSpec) or spec.family != "lightgbm":
        raise ValueError("V9 model construction requires a V9 LightGBM spec")
    params = target_hyperparams(target, spec.family, spec.regularization_profile)
    return lgb.LGBMRegressor(
        objective=spec.objective,
        metric="mae",
        boosting_type="gbdt",
        n_estimators=n_estimators,
        learning_rate=spec.learning_rate,
        max_depth=-1,
        subsample=0.9,
        subsample_freq=1,
        reg_alpha=0.05,
        random_state=spec.seed,
        n_jobs=-1,
        force_col_wise=True,
        verbosity=-1,
        **params,
    )


def fit_v9_weighted_model(
    spec: V9LGBSpec,
    target: str,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_valid: pd.DataFrame | None,
    y_valid: pd.Series | None,
    n_estimators: int,
    early_stopping: bool,
    sample_weight_fit: np.ndarray | None = None,
    sample_weight_valid: np.ndarray | None = None,
) -> lgb.LGBMRegressor:
    model = make_v9_lgb_model(spec, target, n_estimators, early_stopping)
    callbacks = []
    eval_set = None
    if early_stopping and x_valid is not None and y_valid is not None:
        callbacks = [lgb.early_stopping(80, verbose=False)]
        eval_set = [(x_valid, y_valid)]
    eval_sample_weight = (
        [sample_weight_valid]
        if eval_set is not None and sample_weight_valid is not None
        else None
    )
    model.fit(
        x_fit,
        y_fit,
        sample_weight=sample_weight_fit,
        eval_set=eval_set,
        eval_sample_weight=eval_sample_weight,
        eval_metric="mae",
        callbacks=callbacks,
    )
    return model


def _verified_model_seed(model: Any, expected: int) -> int:
    evidence: list[int] = []
    get_params = getattr(model, "get_params", None)
    if callable(get_params):
        value = get_params().get("random_state")
        if type(value) is int:
            evidence.append(value)
    booster_params = getattr(getattr(model, "booster_", None), "params", None)
    if isinstance(booster_params, Mapping):
        for field in ("random_state", "seed"):
            if field in booster_params:
                try:
                    evidence.append(int(booster_params[field]))
                except (TypeError, ValueError) as error:
                    raise ValueError("trained LightGBM seed evidence is malformed") from error
    if not evidence or any(value != expected for value in evidence):
        raise ValueError("trained LightGBM seed differs from the requested V9 seed")
    return expected


def fit_row_masks(
    labels: pd.DataFrame,
    fold: FoldDefinition,
    target: str,
    surface: V9Candidate | Mapping[str, Any] | str,
) -> tuple[pd.Series, pd.Series]:
    if not isinstance(labels, pd.DataFrame):
        raise TypeError("labels must be a DataFrame")
    if not isinstance(fold, FoldDefinition) or target != fold.target:
        raise ValueError("target must equal the explicit frozen fold target")
    if FORECAST_TIME_COLUMN not in labels or target not in labels:
        raise ValueError("labels lack the fold timestamp or target")
    candidate_id, _ = _candidate_identity(surface)
    normalized = labels.copy()
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    )
    train_mask, valid_mask = fold_masks(normalized, fold)
    if candidate_id == "C1":
        train_mask = train_mask & normalized[target].ge(0.10 * CAPACITY_KWH[target])
    return train_mask.astype(bool), valid_mask.astype(bool)


def _current_fold_target_evidence(
    labels: pd.DataFrame,
    fold: FoldDefinition,
    target: str,
    surface: V9Candidate | Mapping[str, Any] | str,
) -> tuple[pd.Series, pd.DataFrame]:
    train_mask, valid_mask = fit_row_masks(labels, fold, target, surface)
    current_fold = labels.loc[
        valid_mask, [FORECAST_TIME_COLUMN, target]
    ].copy()
    current_fold.sort_values(FORECAST_TIME_COLUMN, kind="stable", inplace=True)
    current_fold.reset_index(drop=True, inplace=True)
    return train_mask, current_fold


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label}: {path}") from error
    if type(payload) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _load_training_gate(root: Path) -> _TrainingGate:
    root = Path(root)
    config_dir = root / "configs"
    contract = load_v9_contract(config_dir / "gbdt_v9_contract.json")
    catalog = load_v9_catalog(
        config_dir / "gbdt_v9_candidate_catalog.json", contract
    )
    source = _read_json(
        config_dir / "gbdt_v9_feature_manifest.json", "source allowlist manifest"
    )
    if source.get("manifest_kind") != "SOURCE_ALLOWLIST_MANIFEST":
        raise ValueError("source manifest kind is not SOURCE_ALLOWLIST_MANIFEST")
    if source.get("config_sha256") != canonical_sha256(source):
        raise ValueError("source manifest self-hash mismatch")
    final = _read_json(
        config_dir / "gbdt_v9_final_feature_schema.json",
        "final candidate schema",
    )
    if final.get("manifest_kind") != "FINAL_CANDIDATE_SCHEMA":
        raise ValueError("final schema kind is not FINAL_CANDIDATE_SCHEMA")
    if final.get("gate_state") != "PASS":
        raise ValueError("final candidate schema gate is not PASS")
    if final.get("config_sha256") != canonical_sha256(final):
        raise ValueError("final candidate schema self-hash mismatch")
    if final.get("source_allowlist_manifest_sha256") != source.get(
        "config_sha256"
    ):
        raise ValueError("final schema/source manifest hash reference mismatch")
    # The public materializer validates every factorized definition, all C0-C5
    # references, the cumulative lattice, and the frozen Task 2 source hash.
    for target in TARGET_COLS:
        materialize_v9_candidate_target_schema(final, "C0", target)
    return _TrainingGate(
        contract=contract,
        catalog=catalog,
        source_manifest=source,
        final_schema=final,
    )


def _validate_candidate(
    candidate: V9Candidate | Mapping[str, Any] | str,
    gate: _TrainingGate,
) -> V9Candidate:
    candidate_id, run_id = _direct_candidate_identity(candidate)
    frozen = gate.catalog.by_id(candidate_id)
    if frozen.run_id != run_id or DIRECT_CANDIDATES.get(candidate_id) != run_id:
        raise ValueError("C0-C6 candidate differs from the frozen catalog")
    return frozen


def _surface_payload(source: Mapping[str, Any] | Path) -> dict[str, Any]:
    if isinstance(source, (str, Path)):
        payload = _read_json(Path(source), "surface authorization")
    elif isinstance(source, Mapping):
        payload = dict(source)
    else:
        raise TypeError("surface authorization must be a mapping or JSON path")
    if payload.get("config_sha256") != canonical_sha256(payload):
        raise ValueError("surface authorization canonical hash mismatch")
    return payload


def _all_finite(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value))
    return True


def mos_branch_open(
    parent_f1_f2: Mapping[str, Any],
    source_audit: Mapping[str, Any],
    contract: V9MOSContract,
) -> bool:
    """Fail closed unless every frozen pooled F1+F2 C6 opening gate passes."""

    if not isinstance(contract, V9MOSContract):
        raise TypeError("contract must be a V9MOSContract")
    if not isinstance(parent_f1_f2, Mapping) or not isinstance(
        source_audit, Mapping
    ):
        return False
    target_deltas = parent_f1_f2.get("target_deltas")
    if not isinstance(target_deltas, Mapping) or set(target_deltas) != set(TARGET_COLS):
        return False
    numeric = (
        parent_f1_f2.get("official_total_delta"),
        parent_f1_f2.get("ficr_delta"),
        *[target_deltas[target] for target in TARGET_COLS],
    )
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        for value in numeric
    ) or not np.isfinite(np.asarray(numeric, dtype=float)).all():
        return False
    gate = contract.opening_gate
    return bool(
        parent_f1_f2.get("selected_candidate_id") in {"C4", "C5"}
        and parent_f1_f2.get("selection_partition") == "POOLED_F1_F2"
        and float(parent_f1_f2["official_total_delta"])
        >= float(gate["pooled_f1_f2_total_min"])
        and float(parent_f1_f2["ficr_delta"]) >= float(gate["ficr_min"])
        and min(float(target_deltas[target]) for target in TARGET_COLS)
        >= float(gate["worst_target_min"])
        and (
            not bool(gate["source_availability_required"])
            or source_audit.get("source_availability") == "PASS"
        )
        and (
            not bool(gate["chronology_audit_required"])
            or source_audit.get("chronology_audit") == "PASS"
        )
    )


def _current_c6_source_audit(root: Path, manifest_sha256: str) -> dict[str, Any]:
    audit = _read_json(
        Path(root) / "reports/analysis_runs/gbdt_v9_integrity_audit.json",
        "V9 source integrity audit",
    )
    if (
        audit.get("config_sha256") != canonical_sha256(audit)
        or audit.get("status") != "PASS"
        or audit.get("teacher_blind") is not True
        or audit.get("manifest_config_sha256") != manifest_sha256
    ):
        raise PermissionError("C6 source availability audit is not current PASS evidence")
    return audit


def _build_c6_authorization_evidence(
    selection_path: Path,
    *,
    root: Path,
    artifact_root: Path,
    surface_decision_path: Path,
) -> dict[str, Any]:
    # Lazy import avoids a module cycle: the evaluator imports this trainer's
    # strict artifact definitions.
    import evaluate_gbdt_v9 as evaluator

    gate = _load_training_gate(root)
    mos_contract = load_v9_mos_contract(root / "configs/gbdt_v9_mos_contract.json")
    _f2, f3, _access, selection_payload = evaluator.load_forward_selection(
        Path(selection_path),
        root=root,
        artifact_root=artifact_root,
        surface_decision=surface_decision_path,
    )
    parent_id = str(f3.selected_candidate_id)
    if parent_id not in {"C4", "C5"}:
        raise PermissionError("C6 requires a signed forward-selected C4/C5 parent")
    signed = evaluator._build_forward_evidence_from_artifacts(
        artifact_root, surface_decision_path, root=root
    )
    partition = signed.get("f1_f2_partitions", {}).get(parent_id)
    if not isinstance(partition, Mapping):
        raise ValueError("signed forward evidence lacks selected parent F1+F2 rows")
    candidate_rows = pd.concat(
        [partition["candidate_rows"][stage] for stage in ("F1", "F2")],
        ignore_index=True,
    )
    control_rows = pd.concat(
        [partition["control_rows"][stage] for stage in ("F1", "F2")],
        ignore_index=True,
    )
    pooled = evaluator.pooled_official_delta(control_rows, candidate_rows)
    target_deltas = {
        target: float(
            evaluator.pooled_official_delta(
                control_rows.loc[control_rows["target"].eq(target)],
                candidate_rows.loc[candidate_rows["target"].eq(target)],
            )["official_score_delta"]
        )
        for target in TARGET_COLS
    }
    opening = {
        "selected_candidate_id": parent_id,
        "selection_partition": "POOLED_F1_F2",
        "official_total_delta": float(pooled["official_score_delta"]),
        "ficr_delta": float(pooled["official_ficr_delta"]),
        "target_deltas": target_deltas,
    }
    source_audit = _current_c6_source_audit(
        root, str(gate.source_manifest["config_sha256"])
    )
    audits = {"source_availability": "PASS", "chronology_audit": "PASS"}
    if not mos_branch_open(opening, audits, mos_contract):
        raise PermissionError("C6 signed opening gate is closed")
    surface_payload = _surface_payload(surface_decision_path)
    evidence = {
        "version": "gbdt_v9_c6_authorization_v1",
        "selected_parent_id": parent_id,
        "selected_parent_run_id": gate.catalog.by_id(parent_id).run_id,
        "selection_sha256": selection_payload["config_sha256"],
        "surface_decision_sha256": surface_payload["config_sha256"],
        "contract_sha256": gate.contract.config_sha256,
        "catalog_sha256": gate.catalog.config_sha256,
        "mos_contract_sha256": mos_contract.config_sha256,
        "source_manifest_sha256": gate.source_manifest["config_sha256"],
        "source_audit_sha256": source_audit["config_sha256"],
        "final_candidate_schema_sha256": gate.final_schema["config_sha256"],
        "opening_gate": opening,
        "audits": audits,
        "signed_artifacts": [dict(item) for item in signed["signed_artifacts"]],
        "row_fingerprints": dict(signed["row_fingerprints"]),
    }
    evidence["config_sha256"] = canonical_sha256(evidence)
    return evidence


def authorize_c6(
    selection_path: Path,
    *,
    root: Path,
    artifact_root: Path,
    surface_decision: Path,
) -> C6Authorization:
    paths = [selection_path, root, artifact_root, surface_decision]
    if any(not isinstance(path, Path) for path in paths):
        raise TypeError("C6 authorization requires explicit filesystem evidence paths")
    evidence = _build_c6_authorization_evidence(
        selection_path,
        root=root.resolve(),
        artifact_root=artifact_root.resolve(),
        surface_decision_path=surface_decision.resolve(),
    )
    evidence_json = json.dumps(
        evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return C6Authorization(
        selection_path=str(selection_path.resolve()),
        root=str(root.resolve()),
        artifact_root=str(artifact_root.resolve()),
        surface_decision_path=str(surface_decision.resolve()),
        selected_parent_id=str(evidence["selected_parent_id"]),
        evidence_json=evidence_json,
        authorization_sha256=str(evidence["config_sha256"]),
    )


def verify_c6_authorization(authorization: C6Authorization) -> C6Authorization:
    if not isinstance(authorization, C6Authorization):
        raise PermissionError("C6 requires a current signed authorization")
    supplied = authorization.evidence
    if (
        supplied.get("config_sha256") != canonical_sha256(supplied)
        or supplied.get("config_sha256") != authorization.authorization_sha256
        or supplied.get("selected_parent_id") != authorization.selected_parent_id
    ):
        raise PermissionError("C6 authorization content hash is invalid")
    rebuilt = _build_c6_authorization_evidence(
        Path(authorization.selection_path),
        root=Path(authorization.root),
        artifact_root=Path(authorization.artifact_root),
        surface_decision_path=Path(authorization.surface_decision_path),
    )
    rebuilt_json = json.dumps(
        rebuilt, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    if rebuilt_json != authorization.evidence_json:
        raise PermissionError("C6 authorization differs from current signed evidence")
    return authorization


def _normalize_mos_f3_rows(
    frame: pd.DataFrame,
    role: str,
    *,
    expected_targets: Sequence[str] = TARGET_COLS,
) -> pd.DataFrame:
    if isinstance(expected_targets, (str, bytes)) or not isinstance(
        expected_targets, Sequence
    ):
        raise TypeError("expected F3 targets must be an explicit sequence")
    target_scope = tuple(map(str, expected_targets))
    if (
        not target_scope
        or len(target_scope) != len(set(target_scope))
        or not set(target_scope).issubset(TARGET_COLS)
    ):
        raise ValueError("expected F3 target scope is invalid")
    required = {
        "candidate_id",
        "target",
        "fold_id",
        FORECAST_TIME_COLUMN,
        "actual",
        "prediction",
    }
    if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
        raise ValueError(f"{role} F3 rows lack canonical fields")
    normalized = frame.loc[:, list(required)].copy(deep=True)
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    )
    for column in ("actual", "prediction"):
        normalized[column] = pd.to_numeric(normalized[column], errors="raise").astype(
            float
        )
    if not np.isfinite(normalized[["actual", "prediction"]].to_numpy()).all():
        raise ValueError(f"{role} F3 rows contain non-finite values")
    expected_folds = {
        "kpx_group_1": "G12-F3",
        "kpx_group_2": "G12-F3",
        "kpx_group_3": "G3-F3",
    }
    if (
        set(normalized["target"]) != set(target_scope)
        or not normalized.apply(
            lambda row: row["fold_id"] == expected_folds[row["target"]], axis=1
        ).all()
    ):
        raise ValueError(f"{role} rows are not the exact F3 partition")
    keys = ["target", "fold_id", FORECAST_TIME_COLUMN]
    if normalized.duplicated(keys).any():
        raise ValueError(f"{role} F3 canonical key is duplicated")
    normalized.sort_values(keys, kind="stable", inplace=True)
    normalized.reset_index(drop=True, inplace=True)
    normalized["capacity"] = normalized["target"].map(CAPACITY_KWH).astype(float)
    if (
        normalized["prediction"].lt(0.0)
        | normalized["prediction"].gt(normalized["capacity"])
    ).any():
        raise ValueError(f"{role} F3 prediction violates the capacity clip")
    return normalized


def _validate_mos_f3_rows_match(
    c6_f3: pd.DataFrame, parent_f3: pd.DataFrame, selected_parent_id: str
) -> bool:
    if selected_parent_id not in {"C4", "C5"}:
        raise ValueError("C6 F3 requires a selected C4/C5 matched parent")
    canonical_keys = parent_f3.attrs.get("canonical_parent_keys")
    signatures = parent_f3.attrs.get("signed_artifact_signatures")
    if (
        not isinstance(canonical_keys, pd.DataFrame)
        or not isinstance(signatures, (list, tuple))
        or len(signatures) != len(TARGET_COLS)
        or any(
            not isinstance(signature, str)
            or len(signature) != 64
            or any(character not in "0123456789abcdef" for character in signature)
            for signature in signatures
        )
    ):
        raise ValueError("matched parent lacks complete canonical signed F3 evidence")
    candidate = _normalize_mos_f3_rows(c6_f3, "C6")
    parent = _normalize_mos_f3_rows(parent_f3, "matched parent")
    if set(candidate["candidate_id"]) != {"C6"} or set(parent["candidate_id"]) != {
        selected_parent_id
    }:
        raise ValueError("C6 F3 comparison differs from the matched parent lineage")
    keys = ["target", "fold_id", FORECAST_TIME_COLUMN]
    canonical = canonical_keys.loc[:, keys].copy(deep=True)
    canonical[FORECAST_TIME_COLUMN] = pd.to_datetime(
        canonical[FORECAST_TIME_COLUMN], errors="raise"
    )
    canonical.sort_values(keys, kind="stable", inplace=True)
    canonical.reset_index(drop=True, inplace=True)
    if canonical.duplicated(keys).any() or not parent.loc[:, keys].equals(canonical):
        raise ValueError("matched parent F3 is not the complete canonical signed partition")
    if not candidate.loc[:, keys].equals(parent.loc[:, keys]):
        raise ValueError("C6 and matched parent F3 canonical keys differ")
    if not np.array_equal(
        candidate["actual"].to_numpy(dtype=float),
        parent["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("C6 and matched parent F3 actual values differ")
    return True


def _load_signed_parent_f3(
    authorization: C6Authorization,
) -> pd.DataFrame:
    verified = verify_c6_authorization(authorization)
    import evaluate_gbdt_v9 as evaluator

    root = Path(verified.root)
    artifact_root = Path(verified.artifact_root)
    surface_decision = Path(verified.surface_decision_path)
    labels = evaluator._current_training_labels(root)
    parts: list[pd.DataFrame] = []
    signatures: list[str] = []
    for target in TARGET_COLS:
        frame, signature = evaluator._load_v9_fold_artifact_with_signature(
            artifact_root,
            verified.selected_parent_id,
            target,
            "F3",
            root=root,
            expected_keys=evaluator._forward_expected_keys(labels, target, "F3"),
            surface_decision=surface_decision,
        )
        parts.append(frame.assign(candidate_id=verified.selected_parent_id))
        signatures.append(str(signature["artifact_signature"]))
    parent = pd.concat(parts, ignore_index=True)
    parent.attrs["canonical_parent_keys"] = parent.loc[
        :, ["target", "fold_id", FORECAST_TIME_COLUMN]
    ].copy(deep=True)
    parent.attrs["signed_artifact_signatures"] = signatures
    return parent


def validate_mos_f3_match(
    c6_f3: pd.DataFrame,
    authorization: C6Authorization,
    selected_parent_id: str,
) -> bool:
    if not isinstance(authorization, C6Authorization):
        raise PermissionError("C6 F3 match requires current canonical signed parent evidence")
    if selected_parent_id != authorization.selected_parent_id:
        raise ValueError("C6 F3 selected parent differs from its authorization")
    parent = _load_signed_parent_f3(authorization)
    return _validate_mos_f3_rows_match(c6_f3, parent, selected_parent_id)


def _mos_metric_delta(reference: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, float]:
    official = reference["actual"].ge(0.10 * reference["capacity"])
    if not official.any():
        raise ValueError("MOS F3 diagnostic has an empty official population")
    reference_official = reference.loc[official]
    candidate_official = candidate.loc[official]
    reference_metrics = summarize_official_metrics(reference_official)
    candidate_metrics = summarize_official_metrics(candidate_official)
    reference_volume = float(reference_official["prediction"].sum())
    candidate_volume = float(candidate_official["prediction"].sum())
    if reference_volume <= 0.0 or not np.isfinite(
        [reference_volume, candidate_volume]
    ).all():
        raise ValueError("MOS F3 diagnostic volume is invalid")
    return {
        "official_score_delta": float(
            candidate_metrics["official_score"] - reference_metrics["official_score"]
        ),
        "official_ficr_delta": float(
            candidate_metrics["official_ficr"] - reference_metrics["official_ficr"]
        ),
        "prediction_volume_ratio": candidate_volume / reference_volume,
        "prediction_volume_abs_shift": abs(candidate_volume / reference_volume - 1.0),
    }


def classify_mos_availability_ablation_evidence(
    parent_f3: pd.DataFrame,
    primary_f3: pd.DataFrame,
    ablated_f3: pd.DataFrame,
    contract: V9Contract | None = None,
) -> dict[str, Any]:
    """Classify the exact matched quality-flag ablation for C6 F3."""

    parent_ids = set(parent_f3.get("candidate_id", pd.Series(dtype=str)).astype(str))
    if len(parent_ids) != 1:
        raise ValueError("availability ablation lacks one matched parent")
    selected_parent = next(iter(parent_ids))
    _validate_mos_f3_rows_match(primary_f3, parent_f3, selected_parent)
    _validate_mos_f3_rows_match(ablated_f3, parent_f3, selected_parent)
    parent = _normalize_mos_f3_rows(parent_f3, "matched parent")
    primary = _normalize_mos_f3_rows(primary_f3, "C6 primary")
    ablated = _normalize_mos_f3_rows(ablated_f3, "C6 availability ablation")
    limits = (
        contract.portfolio_gate
        if isinstance(contract, V9Contract)
        else {"worst_target_min": -0.0005, "volume_abs_max": 0.05}
    )
    primary_vs_parent = _mos_metric_delta(parent, primary)
    ablated_vs_parent = _mos_metric_delta(parent, ablated)
    stability = _mos_metric_delta(primary, ablated)
    target_stability = {
        target: _mos_metric_delta(
            primary.loc[primary["target"].eq(target)],
            ablated.loc[ablated["target"].eq(target)],
        )["official_score_delta"]
        for target in TARGET_COLS
    }
    guard = float(limits["worst_target_min"])
    primary_gate = primary_vs_parent["official_score_delta"] >= 0.0
    ablated_gate = ablated_vs_parent["official_score_delta"] >= 0.0
    gates = {
        "score": stability["official_score_delta"] >= guard,
        "worst_target": min(target_stability.values()) >= guard,
        "volume": stability["prediction_volume_abs_shift"]
        <= float(limits["volume_abs_max"]),
        "gate_behavior": not primary_gate or ablated_gate,
    }
    eligible = all(gates.values())
    return {
        "status": "PASS_STABLE" if eligible else "PERIOD_IDENTITY_DEPENDENT",
        "promotion_eligible": bool(eligible),
        "gates": {key: bool(value) for key, value in gates.items()},
        "primary_vs_parent": primary_vs_parent,
        "ablated_vs_parent": ablated_vs_parent,
        "ablated_vs_primary": stability,
        "target_stability": target_stability,
    }


def _fit_persisted_c6_ablation_variant(
    variant: str,
    bundle: FeatureBundle,
    authorization: C6Authorization,
    *,
    root: Path,
    output_root: Path,
    removed_columns: Mapping[str, frozenset[str]],
    actual_c6_identity_sha256: str,
    seed: int,
    fit_model_fn: Callable[..., Any] | None,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]],
    model_saver_fn: Callable[[Any, Path], None],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if variant != "availability_ablated":
        raise ValueError("unknown C6 ablation variant")
    gate = _load_training_gate(root)
    candidate = gate.catalog.by_id("C6")
    destination = Path(output_root) / f"gbdt_v9_c6_{variant}"
    if destination.exists():
        raise FileExistsError(f"C6 ablation variant already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".gbdt_v9_c6_{variant}.", suffix=".tmp", dir=destination.parent)
    )
    rows: list[pd.DataFrame] = []
    selected_by_target: dict[str, list[str]] = {}
    model_hashes: dict[str, str] = {}
    surface = _surface_payload(Path(authorization.surface_decision_path))
    surface_id = str(surface.get("selected_candidate_id", ""))
    validate_surface_authorization(surface, surface_id, root=root)
    surface_candidate = gate.catalog.by_id(surface_id)
    try:
        model_dir = staging / "model"
        model_dir.mkdir(parents=True)
        labels = bundle.base.train_df.loc[:, [FORECAST_TIME_COLUMN, *TARGET_COLS]].copy()
        labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
            labels[FORECAST_TIME_COLUMN], errors="raise"
        )
        for target in TARGET_COLS:
            fold = next(
                item
                for item in rolling_fold_definitions()
                if item.target == target and item.fold_id.endswith("-F3")
            )
            train_mask, valid_mask = fit_row_masks(
                labels, fold, target, surface_candidate
            )
            columns = [
                column
                for column in bundle.feature_columns[target]
                if column not in removed_columns[target]
            ]
            if not columns or not removed_columns[target]:
                raise ValueError("availability ablation did not remove signed quality flags")
            selected_by_target[target] = columns
            x_fit = coerce_numeric_frame(bundle.x_train[target].loc[train_mask, columns])
            x_valid = coerce_numeric_frame(bundle.x_train[target].loc[valid_mask, columns])
            y_fit = pd.to_numeric(labels.loc[train_mask, target], errors="raise")
            y_valid = pd.to_numeric(labels.loc[valid_mask, target], errors="raise")
            spec = _v9_direct_lgb_spec(candidate, seed=seed)
            fit_weights, valid_weights, _ = fit_weights_fn(
                y_fit, y_valid, target, spec.policy
            )
            fit_callable = fit_v9_weighted_model if fit_model_fn is None else fit_model_fn
            model = fit_callable(
                spec=spec,
                target=target,
                x_fit=x_fit,
                y_fit=y_fit / CAPACITY_KWH[target],
                x_valid=x_valid,
                y_valid=y_valid / CAPACITY_KWH[target],
                n_estimators=spec.max_estimators,
                early_stopping=True,
                sample_weight_fit=np.asarray(fit_weights, dtype=float),
                sample_weight_valid=np.asarray(valid_weights, dtype=float),
            )
            prediction_cf = np.asarray(model.predict(x_valid), dtype=float)
            if prediction_cf.shape != (int(valid_mask.sum()),) or not np.isfinite(prediction_cf).all():
                raise ValueError("C6 ablation model produced invalid predictions")
            model_path = model_dir / f"{target}.txt"
            model_saver_fn(model, model_path)
            model_hashes[target] = file_sha256(model_path)
            rows.append(
                pd.DataFrame(
                    {
                        "candidate_id": "C6",
                        "target": target,
                        "fold_id": fold.fold_id,
                        FORECAST_TIME_COLUMN: labels.loc[valid_mask, FORECAST_TIME_COLUMN].to_numpy(),
                        "actual": y_valid.to_numpy(dtype=float),
                        "prediction": clip_kwh(
                            prediction_cf * CAPACITY_KWH[target], target, spec.clip_policy
                        ),
                    }
                )
            )
        predictions = pd.concat(rows, ignore_index=True)
        predictions.to_parquet(staging / "prediction.parquet", index=False)
        signature = {
            "version": "gbdt_v9_c6_ablation_variant_v1",
            "variant": variant,
            "authorization_sha256": authorization.authorization_sha256,
            "selected_parent_id": authorization.selected_parent_id,
            "actual_c6_identity_sha256": actual_c6_identity_sha256,
            "contract_sha256": gate.contract.config_sha256,
            "catalog_sha256": gate.catalog.config_sha256,
            "final_candidate_schema_sha256": gate.final_schema["config_sha256"],
            "removed_columns": {
                target: sorted(removed_columns[target]) for target in TARGET_COLS
            },
            "selected_columns": selected_by_target,
            "prediction_sha256": file_sha256(staging / "prediction.parquet"),
            "model_sha256": model_hashes,
        }
        signature["config_sha256"] = canonical_sha256(signature)
        (staging / "signature.json").write_text(
            json.dumps(signature, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return predictions, signature


def _signed_c6_quality_flags(
    bundle: FeatureBundle,
    authorization: C6Authorization,
    *,
    root: Path,
) -> dict[str, frozenset[str]]:
    gate = _load_training_gate(root)
    if authorization.selected_parent_id not in {"C4", "C5"}:
        raise ValueError("C6 quality-flag derivation requires its signed C4/C5 parent")
    manifest_entries = gate.source_manifest.get("features")
    if type(manifest_entries) is not list:
        raise ValueError("signed source manifest lacks feature entries")
    result: dict[str, frozenset[str]] = {}
    for target in TARGET_COLS:
        parent_schema = materialize_v9_candidate_target_schema(
            gate.final_schema, authorization.selected_parent_id, target
        )
        parent_columns = {str(row["feature"]) for row in parent_schema}
        flags = frozenset(
            str(entry["feature"])
            for entry in manifest_entries
            if type(entry) is dict
            and entry.get("is_quality_flag") is True
            and entry.get("forbidden_reason") in {"", None}
            and target in entry.get("target_scope", [])
            and str(entry.get("feature", "")) in parent_columns
        )
        if not flags or not flags.issubset(bundle.feature_columns.get(target, ())):
            raise ValueError(
                f"C6 bundle lacks complete signed quality-flag schema for {target}"
            )
        result[target] = flags
    return result


def _load_actual_c6_f3(
    artifact: CandidateArtifact,
    bundle: FeatureBundle,
    authorization: C6Authorization,
    *,
    root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if (
        not isinstance(artifact, CandidateArtifact)
        or artifact.candidate_id != "C6"
        or artifact.run_id != MOS_CANDIDATE["C6"]
        or artifact.final_refit
        or len(artifact.folds) != len(TARGET_COLS)
    ):
        raise ValueError("availability ablation requires the exact actual C6 F3 artifact")
    gate = _load_training_gate(root)
    candidate = gate.catalog.by_id("C6")
    expected_by_target = {
        target: next(
            fold
            for fold in rolling_fold_definitions()
            if fold.target == target and fold.fold_id.endswith("-F3")
        )
        for target in TARGET_COLS
    }
    by_target = {fold.target: fold for fold in artifact.folds}
    if set(by_target) != set(TARGET_COLS):
        raise ValueError("actual C6 artifact lacks one F3 fold per target")
    current_labels = _current_training_labels(root)
    surface = _surface_payload(Path(authorization.surface_decision_path))
    surface_id = str(surface.get("selected_candidate_id", ""))
    validate_surface_authorization(surface, surface_id, root=root)
    surface_candidate = gate.catalog.by_id(surface_id)
    parts: list[pd.DataFrame] = []
    identities: dict[str, Any] = {}
    for target in TARGET_COLS:
        fold_artifact = by_target[target]
        fold = expected_by_target[target]
        expected_directory = _artifact_dir(
            Path(authorization.artifact_root), candidate.run_id, fold.fold_id, target
        ).resolve()
        if (
            fold_artifact.candidate_id != "C6"
            or fold_artifact.run_id != candidate.run_id
            or fold_artifact.fold_id != fold.fold_id
            or fold_artifact.artifact_dir.resolve() != expected_directory
            or fold_artifact.prediction_path.resolve()
            != (expected_directory / "prediction.parquet").resolve()
            or fold_artifact.signature_path.resolve()
            != (expected_directory / "artifact_signature.json").resolve()
        ):
            raise ValueError("actual C6 artifact path/partition identity mismatch")
        signature = _read_json(
            fold_artifact.signature_path, "actual C6 artifact signature"
        )
        schema = _validate_bundle_schema(bundle, candidate, target, gate)
        selected_columns = [str(row["feature"]) for row in schema]
        expected_spec = asdict(_v9_direct_lgb_spec(candidate, seed=42))
        expected_spec.update(
            {
                "c6_authorization_sha256": authorization.authorization_sha256,
                "selected_parent_id": authorization.selected_parent_id,
            }
        )
        lineage = bundle.audit["v9"]["lineage"][target]
        train_mask, current_fold = _current_fold_target_evidence(
            current_labels, fold, target, surface_candidate
        )
        if (
            set(signature) != SIGNATURE_FIELDS
            or signature.get("artifact_signature") != _signature_hash(signature)
            or signature.get("candidate_id") != "C6"
            or signature.get("run_id") != candidate.run_id
            or signature.get("target") != target
            or signature.get("fold_id") != fold.fold_id
            or signature.get("fold_definition") != _fold_payload(fold)
            or signature.get("contract_sha256") != gate.contract.config_sha256
            or signature.get("catalog_sha256") != gate.catalog.config_sha256
            or signature.get("source_manifest_sha256")
            != gate.source_manifest["config_sha256"]
            or signature.get("final_candidate_schema_sha256")
            != gate.final_schema["config_sha256"]
            or signature.get("fold_schema") != gate.contract.fold_schema
            or signature.get("fold_schema_fingerprint") != fold_schema_fingerprint()
            or signature.get("code_hashes") != _code_hashes()
            or signature.get("software_versions") != software_versions()
            or signature.get("selected_columns") != selected_columns
            or signature.get("native_feature_hash")
            != feature_schema_hash(selected_columns)
            or signature.get("final_feature_schema_hash")
            != lineage_schema_hash(bundle.x_train[target], lineage)
            or signature.get("candidate_spec") != expected_spec
            or signature.get("training_row_fingerprint")
            != _fingerprint_rows(current_labels, train_mask, target, fold.fold_id)
            or signature.get("objective") != "regression_l1"
            or signature.get("seed") != 42
            or signature.get("verified_model_seed") != 42
            or signature.get("clipping_policy") != "capacity"
        ):
            raise ValueError("actual C6 signature differs from current signed run evidence")
        manifest = signature.get("artifact_contents")
        if not isinstance(manifest, Mapping):
            raise ValueError("actual C6 content manifest is invalid")
        actual_files = {
            path.relative_to(expected_directory).as_posix()
            for path in expected_directory.rglob("*")
            if path.is_file()
            and path.name != "artifact_signature.json"
        }
        if set(manifest) != actual_files:
            raise ValueError("actual C6 artifact files differ from signed contents")
        for relative, evidence in manifest.items():
            path = expected_directory / relative
            if (
                not isinstance(evidence, Mapping)
                or evidence.get("sha256") != file_sha256(path)
                or evidence.get("size_bytes") != path.stat().st_size
            ):
                raise ValueError("actual C6 artifact content hash mismatch")
        prediction = pd.read_parquet(fold_artifact.prediction_path).assign(
            candidate_id="C6"
        )
        normalized = _normalize_mos_f3_rows(
            prediction, "actual C6", expected_targets=(target,)
        )
        expected_keys = pd.DataFrame(
            {
                "target": target,
                "fold_id": fold.fold_id,
                FORECAST_TIME_COLUMN: current_fold[FORECAST_TIME_COLUMN].to_numpy(),
            }
        ).sort_values(["target", "fold_id", FORECAST_TIME_COLUMN], kind="stable")
        expected_keys.reset_index(drop=True, inplace=True)
        if (
            not normalized.loc[
                :, ["target", "fold_id", FORECAST_TIME_COLUMN]
            ].equals(expected_keys)
            or not np.array_equal(
                normalized["actual"].to_numpy(dtype=float),
                current_fold[target].to_numpy(dtype=float),
            )
            or signature.get("validation_key_fingerprint")
            != oof_key_fingerprint(expected_keys)
        ):
            raise ValueError("actual C6 F3 keys/actuals differ from current labels")
        parts.append(normalized.drop(columns="capacity"))
        identities[target] = {
            "artifact_signature": signature["artifact_signature"],
            "validation_key_fingerprint": signature["validation_key_fingerprint"],
            "prediction_sha256": manifest["prediction.parquet"]["sha256"],
            "model_sha256": {
                relative: evidence["sha256"]
                for relative, evidence in manifest.items()
                if relative.startswith("model/")
            },
        }
    identity = {
        "version": "gbdt_v9_actual_c6_f3_identity_v1",
        "authorization_sha256": authorization.authorization_sha256,
        "selected_parent_id": authorization.selected_parent_id,
        "candidate_id": "C6",
        "run_id": candidate.run_id,
        "artifacts": identities,
    }
    identity["config_sha256"] = canonical_sha256(identity)
    return pd.concat(parts, ignore_index=True), identity


def evaluate_mos_availability_ablation(
    c6_bundle: FeatureBundle,
    *,
    c6_artifact: CandidateArtifact,
    c6_authorization: C6Authorization,
    root: Path,
    output_root: Path,
    seed: int = 42,
    fit_model_fn: Callable[..., Any] | None = None,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    model_saver_fn: Callable[[Any, Path], None] | None = None,
) -> dict[str, Any]:
    """Train, persist, and evaluate the matched primary/quality-flag C6 pair."""

    authorization = verify_c6_authorization(c6_authorization)
    parent_f3 = _load_signed_parent_f3(authorization)
    saver = _default_model_saver if model_saver_fn is None else model_saver_fn
    if not isinstance(c6_bundle, FeatureBundle):
        raise TypeError("C6 availability ablation requires a materialized FeatureBundle")
    gate = _load_training_gate(root)
    candidate = gate.catalog.by_id("C6")
    for target in TARGET_COLS:
        _validate_bundle_schema(c6_bundle, candidate, target, gate)
    quality_flags = _signed_c6_quality_flags(
        c6_bundle, authorization, root=root
    )
    primary, primary_identity = _load_actual_c6_f3(
        c6_artifact, c6_bundle, authorization, root=root
    )
    ablated, ablated_signature = _fit_persisted_c6_ablation_variant(
        "availability_ablated", c6_bundle, authorization, root=root,
        output_root=output_root, removed_columns=quality_flags,
        actual_c6_identity_sha256=primary_identity["config_sha256"], seed=seed,
        fit_model_fn=fit_model_fn, fit_weights_fn=fit_weights_fn,
        model_saver_fn=saver,
    )
    result = classify_mos_availability_ablation_evidence(
        parent_f3, primary, ablated, gate.contract
    )
    result.update(
        {
            "authorization_sha256": authorization.authorization_sha256,
            "removed_columns": sorted(
                {column for flags in quality_flags.values() for column in flags}
            ),
            "removed_columns_by_target": {
                target: sorted(quality_flags[target]) for target in TARGET_COLS
            },
            "primary_signature_sha256": primary_identity["config_sha256"],
            "ablated_signature_sha256": ablated_signature["config_sha256"],
        }
    )
    result["config_sha256"] = canonical_sha256(result)
    output_path = Path(output_root) / "gbdt_v9_c6_availability_ablation.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def _current_training_labels(root: Path) -> pd.DataFrame:
    path = Path(root) / "open/train/train_labels.csv"
    try:
        labels = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"invalid current training labels: {path}") from error
    labels = labels.rename(columns={"kst_dtm": FORECAST_TIME_COLUMN})
    required = {FORECAST_TIME_COLUMN, *TARGET_COLS}
    if not required.issubset(labels.columns):
        raise ValueError("current training labels lack frozen timestamp/targets")
    labels = labels.loc[:, [FORECAST_TIME_COLUMN, *TARGET_COLS]].copy()
    labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
        labels[FORECAST_TIME_COLUMN], errors="raise"
    )
    return labels


def _load_external_source_frames(root: Path) -> dict[str, pd.DataFrame]:
    root = Path(root)
    inventory_path = root / "reports/analysis_runs/gbdt_v9_source_inventory.csv"
    audit = _read_json(
        root / "reports/analysis_runs/gbdt_v9_integrity_audit.json",
        "V9 Phase 0 integrity audit",
    )
    inventory_key = inventory_path.relative_to(root).as_posix()
    artifact_sha256 = audit.get("artifact_sha256")
    if (
        audit.get("config_sha256") != canonical_sha256(audit)
        or audit.get("status") != "PASS"
        or audit.get("teacher_blind") is not True
        or not isinstance(artifact_sha256, Mapping)
        or artifact_sha256.get(inventory_key) != file_sha256(inventory_path)
    ):
        raise ValueError("V9 source inventory is not bound to current Phase 0 PASS evidence")
    external_contract = _read_json(
        root / "configs/gbdt_v6_external_data_contract.json",
        "external data contract",
    )
    external_root_value = external_contract.get("external_root")
    if not isinstance(external_root_value, str) or not external_root_value:
        raise ValueError("external data contract lacks its configured root")
    external_root = Path(external_root_value)
    if not external_root.is_absolute():
        external_root = root / external_root
    try:
        resolved_external_root = external_root.resolve(strict=True)
    except OSError as error:
        raise ValueError("configured external data root is unavailable") from error
    if not resolved_external_root.is_dir():
        raise ValueError("configured external data root is not a directory")
    try:
        inventory = pd.read_csv(inventory_path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"invalid V9 source inventory: {inventory_path}") from error
    required = {"source_id", "wide_path", "model_scope_state"}
    if not required.issubset(inventory.columns):
        raise ValueError("V9 source inventory lacks source path/scope evidence")
    frames: dict[str, pd.DataFrame] = {}
    for source_id in ("kma_safe", "gefs", "ecmwf_det"):
        eligible = inventory.loc[
            inventory["source_id"].eq(source_id)
            & inventory["model_scope_state"].eq("MODEL_ELIGIBLE")
        ]
        paths = tuple(dict.fromkeys(eligible["wide_path"].dropna().astype(str)))
        if len(paths) != 1:
            raise ValueError(f"{source_id} lacks one frozen model-eligible wide path")
        path = Path(paths[0])
        if not path.is_absolute():
            path = root / path
        try:
            resolved_path = path.resolve(strict=True)
        except OSError as error:
            raise ValueError(f"invalid {source_id} source frame: {path}") from error
        if (
            not resolved_path.is_file()
            or not resolved_path.is_relative_to(resolved_external_root)
        ):
            raise ValueError(
                f"{source_id} source frame is outside the configured external data root"
            )
        try:
            frame = pd.read_csv(resolved_path, encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
            raise ValueError(
                f"invalid {source_id} source frame: {resolved_path}"
            ) from error
        frames[source_id] = frame
    return frames


def _oof_content_identity(frame: pd.DataFrame) -> str:
    required = ["target", "fold_id", FORECAST_TIME_COLUMN, "actual", "prediction"]
    if not isinstance(frame, pd.DataFrame) or not set(required).issubset(frame.columns):
        raise ValueError("replay identity frame lacks canonical OOF content")
    normalized = frame.loc[:, required].copy()
    normalized[FORECAST_TIME_COLUMN] = pd.to_datetime(
        normalized[FORECAST_TIME_COLUMN], errors="raise"
    ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    normalized.sort_values(required[:3], kind="stable", inplace=True)
    for column in ("actual", "prediction"):
        normalized[column] = pd.to_numeric(normalized[column], errors="raise").astype(
            float
        )
    return canonical_sha256({"rows": normalized.to_dict("records")})


def _surface_artifact_entry(
    directory: Path,
    candidate_id: str,
    target: str,
    gate: _TrainingGate,
    labels: pd.DataFrame,
) -> dict[str, Any]:
    run_id = SURFACE_RUN_IDS[candidate_id]
    fold = next(
        item
        for item in rolling_fold_definitions()
        if item.target == target and item.fold_id.endswith("-F1")
    )
    _reject_symlink_components(directory, "surface artifact evidence")
    signature = _read_json(
        directory / "artifact_signature.json", "surface artifact signature"
    )
    if set(signature) != SIGNATURE_FIELDS or signature.get(
        "artifact_signature"
    ) != _signature_hash(signature):
        raise ValueError("surface artifact signature evidence is invalid")
    candidate = gate.catalog.by_id(candidate_id)
    spec = asdict(v9_lgb_spec(candidate, seed=42))
    train_mask, valid_mask = fit_row_masks(labels, fold, target, candidate)
    if not train_mask.any() or not valid_mask.any():
        raise ValueError("surface artifact evidence has empty current fold rows")
    selected_columns = [
        str(row["feature"])
        for row in materialize_v9_candidate_target_schema(
            gate.final_schema, candidate_id, target
        )
    ]
    target_schema = next(
        item
        for item in gate.final_schema["candidates"]
        if item["candidate_id"] == candidate_id
    )["targets"][target]
    validation_keys = pd.DataFrame(
        {
            "target": target,
            "fold_id": fold.fold_id,
            FORECAST_TIME_COLUMN: labels.loc[
                valid_mask, FORECAST_TIME_COLUMN
            ].to_numpy(),
        }
    )
    if (
        signature["candidate_id"] != candidate_id
        or signature["run_id"] != run_id
        or signature["target"] != target
        or signature["fold_id"] != fold.fold_id
        or signature["contract_sha256"] != gate.contract.config_sha256
        or signature["catalog_sha256"] != gate.catalog.config_sha256
        or signature["source_manifest_sha256"]
        != gate.source_manifest["config_sha256"]
        or signature["final_candidate_schema_sha256"]
        != gate.final_schema["config_sha256"]
        or signature["fold_schema"] != gate.contract.fold_schema
        or signature["fold_schema_fingerprint"] != fold_schema_fingerprint()
        or signature["fold_definition"] != _fold_payload(fold)
        or signature["code_hashes"] != _code_hashes()
        or signature["software_versions"] != software_versions()
        or signature["training_row_fingerprint"]
        != _fingerprint_rows(labels, train_mask, target, fold.fold_id)
        or signature["validation_key_fingerprint"]
        != oof_key_fingerprint(validation_keys)
        or signature["selected_columns"] != selected_columns
        or signature["objective"] != "regression_l1"
        or signature["seed"] != 42
        or signature["verified_model_seed"] != 42
        or signature["clipping_policy"] != "capacity"
        or signature["native_feature_hash"] != feature_schema_hash(selected_columns)
        or signature["final_feature_schema_hash"] != target_schema["schema_hash"]
        or signature["candidate_spec"] != spec
    ):
        raise ValueError("surface artifact signature differs from frozen current evidence")
    manifest = signature["artifact_contents"]
    actual_files = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
        and path.relative_to(directory).as_posix() != "artifact_signature.json"
    }
    if not isinstance(manifest, Mapping) or set(manifest) != actual_files:
        raise ValueError("surface artifact content identity set mismatch")
    for relative, evidence in manifest.items():
        path = directory / relative
        if (
            not isinstance(evidence, Mapping)
            or evidence.get("sha256") != file_sha256(path)
            or evidence.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError("surface artifact content identity mismatch")
    prediction_sha256 = manifest.get("prediction.parquet", {}).get("sha256")
    if not isinstance(prediction_sha256, str):
        raise ValueError("surface artifact lacks prediction content identity")
    return {
        "run_id": run_id,
        "fold_id": fold.fold_id,
        "target": target,
        "artifact_signature": signature["artifact_signature"],
        "prediction_sha256": prediction_sha256,
        "validation_key_fingerprint": signature["validation_key_fingerprint"],
        "training_row_fingerprint": signature["training_row_fingerprint"],
        "native_feature_hash": signature["native_feature_hash"],
    }


def build_surface_artifact_evidence(
    artifact_root: Path,
    root: Path,
    anchor_oof: pd.DataFrame,
    anchor_config: Mapping[str, Any],
) -> dict[str, Any]:
    artifact_root = Path(artifact_root).absolute()
    root = Path(root)
    gate = _load_training_gate(root)
    labels = _current_training_labels(root)
    controls: dict[str, dict[str, Any]] = {}
    for candidate_id, run_id in SURFACE_RUN_IDS.items():
        controls[candidate_id] = {}
        for target in TARGET_COLS:
            fold_id = "G3-F1" if target == "kpx_group_3" else "G12-F1"
            directory = (
                artifact_root / f"gbdt_v9_{run_id}" / fold_id / target
            )
            controls[candidate_id][target] = _surface_artifact_entry(
                directory, candidate_id, target, gate, labels
            )
    anchor_oof_path = (
        root
        / "open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv"
    )
    anchor_config_path = anchor_oof_path.with_name("candidate_config.json")
    return {
        "version": "gbdt_v9_surface_artifact_evidence_v1",
        "artifact_root": str(artifact_root),
        "controls": controls,
        "replay_inputs": {
            "anchor_run_id": "lgb_spatial_l1_mixed_a225_b025_v3",
            "anchor_oof_sha256": file_sha256(anchor_oof_path),
            "anchor_config_sha256": file_sha256(anchor_config_path),
            "anchor_artifact_signature": anchor_config.get("artifact_signature"),
            "anchor_f1_content_identity": _oof_content_identity(anchor_oof),
            "replay_run_id": SURFACE_RUN_IDS["C0"],
            "replay_artifact_signatures": {
                target: controls["C0"][target]["artifact_signature"]
                for target in TARGET_COLS
            },
        },
    }


def validate_surface_authorization(
    source: Mapping[str, Any] | Path,
    candidate_id: str,
    *,
    root: Path = Path("."),
) -> dict[str, Any]:
    """Validate the complete frozen F1 selection and replay authorization."""
    decision = _surface_payload(source)
    if decision.get("status") == "CLOSED_NATIVE_REPLAY_FAILED":
        raise PermissionError("native replay failure seals later surface authorization")
    expected_fields = {
        "version",
        "fold_schema",
        "status",
        "selected_candidate_id",
        "selected_run_id",
        "selection_partition",
        "metric_combination",
        "metrics",
        "deltas",
        "target_deltas",
        "prediction_volume_ratio",
        "gates",
        "surface_gate",
        "contract_sha256",
        "replay",
        "artifact_evidence",
        "config_sha256",
    }
    if set(decision) != expected_fields:
        raise ValueError(
            "surface authorization artifact evidence field set is incomplete or unexpected"
        )
    gate = _load_training_gate(Path(root))
    artifact_evidence = decision["artifact_evidence"]
    if (
        not isinstance(artifact_evidence, Mapping)
        or artifact_evidence.get("version")
        != "gbdt_v9_surface_artifact_evidence_v1"
        or not isinstance(artifact_evidence.get("artifact_root"), str)
    ):
        raise ValueError("surface artifact evidence is missing or malformed")
    anchor_oof_path = (
        Path(root)
        / "open/lgb_spatial_l1_mixed_a225_b025_v3_models/oof_predictions.csv"
    )
    anchor_config_path = anchor_oof_path.with_name("candidate_config.json")
    try:
        anchor_oof = pd.read_csv(anchor_oof_path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError("surface replay anchor evidence is unreadable") from error
    anchor_oof = anchor_oof.loc[
        anchor_oof["fold_id"].astype(str).str.endswith("-F1")
    ].copy()
    anchor_config = _read_json(anchor_config_path, "surface replay anchor config")
    rebuilt_evidence = build_surface_artifact_evidence(
        Path(artifact_evidence["artifact_root"]),
        Path(root),
        anchor_oof,
        anchor_config,
    )
    if dict(artifact_evidence) != rebuilt_evidence:
        raise ValueError("surface artifact/replay input evidence identity mismatch")
    if (
        decision["version"] != "gbdt_v9_surface_decision_v1"
        or decision["fold_schema"] != gate.contract.fold_schema
        or decision["contract_sha256"] != gate.contract.config_sha256
    ):
        raise ValueError("surface authorization contract identity mismatch")
    selected = decision["selected_candidate_id"]
    run_id = decision["selected_run_id"]
    if selected not in SURFACE_RUN_IDS or run_id != SURFACE_RUN_IDS[selected]:
        raise ValueError("surface authorization selects an invalid frozen identity")
    if selected != candidate_id:
        raise PermissionError("surface authorization does not select this candidate")
    gates = decision["gates"]
    expected_gates = {
        "official_total",
        "ficr",
        "one_minus_nmae",
        "worst_target",
        "volume",
    }
    if (
        decision["selection_partition"] != "F1"
        or decision["metric_combination"] != "POOLED_CANONICAL_ROWS"
        or not isinstance(gates, Mapping)
        or set(gates) != expected_gates
        or any(type(value) is not bool for value in gates.values())
        or dict(decision["surface_gate"]) != dict(gate.contract.surface_gate)
    ):
        raise ValueError("surface authorization has invalid F1 gate evidence")
    expected_selected = "C1" if all(gates.values()) else "C0"
    expected_status = (
        "SELECT_C1_TRAINING_SURFACE"
        if expected_selected == "C1"
        else "RETAIN_C0_TRAINING_SURFACE"
    )
    if selected != expected_selected or decision["status"] != expected_status:
        raise ValueError("surface authorization status conflicts with its gate result")
    if not _all_finite(
        {
            "metrics": decision["metrics"],
            "deltas": decision["deltas"],
            "target_deltas": decision["target_deltas"],
            "prediction_volume_ratio": decision["prediction_volume_ratio"],
        }
    ):
        raise ValueError("surface authorization contains non-finite metrics")
    metrics = decision["metrics"]
    deltas = decision["deltas"]
    target_deltas = decision["target_deltas"]
    metric_fields = {
        "official_eval_rows",
        "official_nmae",
        "official_one_minus_nmae",
        "official_ficr",
        "official_score",
    }
    if (
        not isinstance(metrics, Mapping)
        or set(metrics) != {"C0", "C1"}
        or any(
            not isinstance(value, Mapping) or set(value) != metric_fields
            for value in metrics.values()
        )
        or not isinstance(deltas, Mapping)
        or set(deltas) != {"official_total", "ficr", "one_minus_nmae"}
        or not isinstance(target_deltas, Mapping)
        or set(target_deltas) != set(TARGET_COLS)
        or type(decision["prediction_volume_ratio"]) not in {int, float}
    ):
        raise ValueError("surface authorization metric field set is invalid")
    derived_deltas = {
        "official_total": float(
            metrics["C1"]["official_score"] - metrics["C0"]["official_score"]
        ),
        "ficr": float(
            metrics["C1"]["official_ficr"] - metrics["C0"]["official_ficr"]
        ),
        "one_minus_nmae": float(
            metrics["C1"]["official_one_minus_nmae"]
            - metrics["C0"]["official_one_minus_nmae"]
        ),
    }
    if dict(deltas) != derived_deltas:
        raise ValueError("surface authorization deltas conflict with pooled metrics")
    surface_gate = gate.contract.surface_gate
    recomputed_gates = {
        "official_total": bool(deltas["official_total"] >= surface_gate["total_min"]),
        "ficr": bool(deltas["ficr"] >= surface_gate["ficr_min"]),
        "one_minus_nmae": bool(
            deltas["one_minus_nmae"] >= surface_gate["one_minus_nmae_min"]
        ),
        "worst_target": bool(
            min(target_deltas.values()) >= surface_gate["worst_target_min"]
        ),
        "volume": bool(
            abs(float(decision["prediction_volume_ratio"]) - 1.0)
            <= surface_gate["volume_abs_max"]
        ),
    }
    if dict(gates) != recomputed_gates:
        raise ValueError("surface authorization gates conflict with frozen thresholds")
    replay = decision["replay"]
    replay_gates = replay.get("gates") if isinstance(replay, Mapping) else None
    expected_replay_gates = {
        "correlation",
        "score_abs_delta",
        "mean_absolute_delta_capacity",
        "p99_absolute_delta_capacity",
        "max_absolute_delta_capacity",
        "volume_abs_shift",
    }
    if (
        not isinstance(replay, Mapping)
        or set(replay)
        != {
            "version",
            "status",
            "compatibility_status",
            "classification",
            "exact_deterministic_status",
            "exact_thresholds",
            "closure_state",
            "failure_reason",
            "metrics",
            "gates",
            "compatibility_limits",
            "config_sha256",
        }
        or replay.get("version") != "gbdt_v9_replay_parity_v1"
        or replay.get("status") != "PASS"
        or replay.get("compatibility_status") != "PASS"
        or replay.get("closure_state") is not None
        or replay.get("failure_reason") is not None
        or replay.get("compatibility_limits") != V9_REPLAY_LIMITS
        or not isinstance(replay_gates, Mapping)
        or set(replay_gates) != expected_replay_gates
        or any(type(value) is not bool or not value for value in replay_gates.values())
    ):
        raise PermissionError("surface authorization lacks passing native replay evidence")
    replay_metrics = replay.get("metrics")
    if (
        not isinstance(replay_metrics, Mapping)
        or set(replay_metrics)
        != {
            "correlation",
            "score_abs_delta",
            "mean_absolute_delta_capacity",
            "p99_absolute_delta_capacity",
            "max_absolute_delta_capacity",
            "volume_abs_shift",
            "max_absolute_delta_kwh",
        }
        or not _all_finite(replay_metrics)
    ):
        raise PermissionError("surface replay metric evidence is invalid")
    recomputed_replay_gates = {
        "correlation": bool(
            replay_metrics["correlation"] >= V9_REPLAY_LIMITS["correlation_min"]
        ),
        "score_abs_delta": bool(
            replay_metrics["score_abs_delta"]
            <= V9_REPLAY_LIMITS["score_abs_delta_max"]
        ),
        "mean_absolute_delta_capacity": bool(
            replay_metrics["mean_absolute_delta_capacity"]
            <= V9_REPLAY_LIMITS["mean_absolute_delta_capacity_max"]
        ),
        "p99_absolute_delta_capacity": bool(
            replay_metrics["p99_absolute_delta_capacity"]
            <= V9_REPLAY_LIMITS["p99_absolute_delta_capacity_max"]
        ),
        "max_absolute_delta_capacity": bool(
            replay_metrics["max_absolute_delta_capacity"]
            <= V9_REPLAY_LIMITS["max_absolute_delta_capacity_max"]
        ),
        "volume_abs_shift": bool(
            replay_metrics["volume_abs_shift"]
            <= V9_REPLAY_LIMITS["volume_abs_shift_max"]
        ),
    }
    if dict(replay_gates) != recomputed_replay_gates:
        raise PermissionError("surface replay gates conflict with frozen thresholds")
    replay_hash = replay.get("config_sha256")
    if replay_hash != canonical_sha256(replay):
        raise ValueError("surface replay evidence canonical hash mismatch")
    return decision


def _validate_bundle_schema(
    bundle: FeatureBundle,
    candidate: V9Candidate,
    target: str,
    gate: _TrainingGate,
) -> list[dict[str, Any]]:
    if not isinstance(bundle, FeatureBundle):
        raise TypeError("bundle must be a FeatureBundle")
    if target not in TARGET_COLS:
        raise ValueError(f"unknown target: {target}")
    if candidate.candidate_id == "C6":
        mos_audit = bundle.audit.get("v9_mos") if isinstance(bundle.audit, Mapping) else None
        if not isinstance(mos_audit, Mapping):
            raise ValueError("C6 bundle lacks MOS authorization/materialization audit")
        parent_id = str(mos_audit.get("parent_candidate_id", ""))
        if parent_id not in {"C4", "C5"}:
            raise ValueError("C6 bundle lacks its exact selected parent schema")
        parent_schema = materialize_v9_candidate_target_schema(
            gate.final_schema, parent_id, target
        )
        mos_contract = load_v9_mos_contract(
            Path(__file__).resolve().parent / "configs/gbdt_v9_mos_contract.json"
        )
        schema = [dict(row) for row in parent_schema]
        schema.extend(
            {
                "position": len(schema) + offset,
                "feature": column,
                "dtype": "float64",
                "source_lineage": list(mos_contract.feature_sources),
                "block_id": "mos",
            }
            for offset, column in enumerate(MOS_COLUMNS)
        )
        if (
            mos_audit.get("contract_sha256") != mos_contract.config_sha256
            or mos_audit.get("columns") != list(MOS_COLUMNS)
            or mos_audit.get("authorization_sha256") in {None, ""}
        ):
            raise ValueError("C6 bundle MOS contract/authorization audit mismatch")
    else:
        schema = materialize_v9_candidate_target_schema(
            gate.final_schema, candidate.candidate_id, target
        )
    columns = [str(row["feature"]) for row in schema]
    train = bundle.x_train.get(target)
    test = bundle.x_test.get(target)
    if not isinstance(train, pd.DataFrame) or not isinstance(test, pd.DataFrame):
        raise ValueError(f"bundle lacks train/test matrices for {target}")
    if list(train.columns) != columns or list(test.columns) != columns:
        raise ValueError("bundle selected column order differs from final schema")
    expected_dtypes = [str(row["dtype"]) for row in schema]
    if train.dtypes.astype(str).tolist() != expected_dtypes or test.dtypes.astype(
        str
    ).tolist() != expected_dtypes:
        raise ValueError("bundle dtype schema differs from final schema")
    if bundle.feature_columns.get(target) != columns:
        raise ValueError("bundle feature_columns differs from final schema")
    labels = bundle.base.train_df
    sample = bundle.base.test_df
    if len(train) != len(labels) or len(test) != len(sample):
        raise ValueError("bundle feature/key row parity mismatch")
    if not train.index.equals(labels.index) or not test.index.equals(sample.index):
        raise ValueError("bundle ordered feature/key index parity mismatch")
    audit = bundle.audit.get("v9") if isinstance(bundle.audit, Mapping) else None
    if not isinstance(audit, Mapping):
        raise ValueError("bundle lacks V9 materialization audit")
    if (
        audit.get("candidate_id") != candidate.candidate_id
        or audit.get("run_id") != candidate.run_id
        or audit.get("source_manifest_sha256")
        != gate.source_manifest.get("config_sha256")
    ):
        raise ValueError("bundle V9 candidate/source manifest audit mismatch")
    lineage = audit.get("lineage", {}).get(target)
    membership = audit.get("block_membership", {}).get(target)
    if not isinstance(lineage, Mapping) or not isinstance(membership, Mapping):
        raise ValueError("bundle lacks ordered lineage/block audit")
    for row in schema:
        column = str(row["feature"])
        if list(map(str, lineage.get(column, ()))) != list(row["source_lineage"]):
            raise ValueError(f"bundle source lineage differs for {column}")
        if membership.get(column) != row["block_id"]:
            raise ValueError(f"bundle block membership differs for {column}")
    expected_schema_hash = (
        lineage_schema_hash(train, lineage)
        if candidate.candidate_id == "C6"
        else next(
            item
            for item in gate.final_schema["candidates"]
            if item["candidate_id"] == candidate.candidate_id
        )["targets"][target]["schema_hash"]
    )
    if audit.get("schema_hashes", {}).get(target) != expected_schema_hash:
        raise ValueError("bundle final feature schema hash mismatch")
    return schema


def _fingerprint_rows(
    labels: pd.DataFrame,
    mask: pd.Series,
    target: str,
    fold_id: str,
) -> str:
    part = labels.loc[mask, [FORECAST_TIME_COLUMN, target]].copy()
    part[FORECAST_TIME_COLUMN] = pd.to_datetime(
        part[FORECAST_TIME_COLUMN], errors="raise"
    ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    records = [
        {
            "target": target,
            "fold_id": fold_id,
            FORECAST_TIME_COLUMN: row[FORECAST_TIME_COLUMN],
            "actual": float(row[target]),
        }
        for row in part.to_dict("records")
    ]
    return canonical_sha256({"rows": records})


def _code_hashes() -> dict[str, str]:
    paths = (
        Path(__file__),
        Path(__file__).with_name("gbdt_v9.py"),
        Path(__file__).with_name("features_gbdt_v9.py"),
        Path(__file__).with_name("mos_gbdt_v9.py"),
        Path(__file__).with_name("train_gbdt_weight_sweep_v3.py"),
        Path(__file__).with_name("validation_gbdt_v3.py"),
    )
    return {path.name: file_sha256(path) for path in paths}


def _signature_hash(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("artifact_signature", None)
    return canonical_sha256(canonical)


def _artifact_contents(
    staging: Path,
    prediction: pd.DataFrame,
    metrics: Mapping[str, Any],
    schema: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    files = sorted(
        path
        for path in staging.rglob("*")
        if path.is_file()
        and path.relative_to(staging).as_posix() != "artifact_signature.json"
    )
    relative = [path.relative_to(staging).as_posix() for path in files]
    required = {"prediction.parquet", "metrics.json", "feature_schema.csv"}
    model_files = [item for item in relative if item.startswith("model/")]
    if not required.issubset(relative) or not model_files:
        raise ValueError("staged V9 artifact content set is incomplete")
    if any(item not in required and not item.startswith("model/") for item in relative):
        raise ValueError("staged V9 artifact content set contains an unexpected file")
    contents: dict[str, dict[str, Any]] = {}
    for path, name in zip(files, relative, strict=True):
        contents[name] = {
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    contents["prediction.parquet"].update(
        {
            "row_count": len(prediction),
            "columns": list(map(str, prediction.columns)),
            "dtypes": prediction.dtypes.astype(str).tolist(),
        }
    )
    contents["metrics.json"].update({"json_keys": sorted(map(str, metrics))})
    contents["feature_schema.csv"].update(
        {
            "row_count": len(schema),
            "columns": list(map(str, schema.columns)),
            "dtypes": schema.dtypes.astype(str).tolist(),
        }
    )
    return contents


def _default_model_saver(model: Any, path: Path) -> None:
    booster = getattr(model, "booster_", None)
    if booster is None or not callable(getattr(booster, "save_model", None)):
        raise ValueError("trained LightGBM model lacks a saveable booster")
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))


def _artifact_dir(output_root: Path, run_id: str, fold_id: str, target: str) -> Path:
    return Path(output_root) / f"gbdt_v9_{run_id}" / fold_id / target


def _reject_symlink_components(path: Path, label: str) -> None:
    absolute = Path(path).absolute()
    for component in (absolute, *absolute.parents):
        if component.is_symlink():
            raise ValueError(f"{label} contains a symbolic-link path component")


def train_v9_fold(
    candidate: V9Candidate | Mapping[str, Any] | str,
    target: str,
    fold: FoldDefinition,
    bundle: FeatureBundle,
    output_root: Path,
    *,
    root: Path = Path("."),
    seed: int = 42,
    surface_decision: Mapping[str, Any] | Path | None = None,
    c6_authorization: C6Authorization | None = None,
    fit_model_fn: Callable[..., Any] | None = None,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    model_saver_fn: Callable[[Any, Path], None] = _default_model_saver,
) -> FoldArtifact:
    frozen_fold = resolve_frozen_fold(fold, target)
    gate = _load_training_gate(Path(root))
    frozen_candidate = _validate_candidate(candidate, gate)
    partition = frozen_fold.fold_id.rsplit("-", 1)[-1]
    if partition not in FOLD_PARTITIONS:
        raise ValueError("fold ID must end in F1, F2, or F3")
    verified_c6: C6Authorization | None = None
    if frozen_candidate.candidate_id == "C6":
        if partition != "F3":
            raise ValueError("C6 is restricted to the exact F3 partition")
        verified_c6 = verify_c6_authorization(c6_authorization)  # type: ignore[arg-type]
        mos_audit = bundle.audit.get("v9_mos") if isinstance(bundle.audit, Mapping) else None
        if (
            not isinstance(mos_audit, Mapping)
            or mos_audit.get("parent_candidate_id") != verified_c6.selected_parent_id
            or mos_audit.get("authorization_sha256")
            != verified_c6.authorization_sha256
        ):
            raise PermissionError("C6 bundle is not bound to the current signed authorization")
    surface_candidate = frozen_candidate
    if verified_c6 is not None:
        surface_payload = _surface_payload(Path(verified_c6.surface_decision_path))
        selected_surface_id = str(surface_payload.get("selected_candidate_id", ""))
        validate_surface_authorization(
            surface_payload, selected_surface_id, root=Path(root)
        )
        surface_candidate = gate.catalog.by_id(selected_surface_id)
    elif frozen_candidate.candidate_id in TASK5_CANDIDATES or partition != "F1":
        if surface_decision is None:
            raise PermissionError(
                "source/future fold training requires a frozen surface authorization"
            )
        surface_payload = _surface_payload(surface_decision)
        selected_surface_id = str(surface_payload.get("selected_candidate_id", ""))
        if frozen_candidate.candidate_id in TASK4_CANDIDATES:
            selected_surface_id = frozen_candidate.candidate_id
        validate_surface_authorization(
            surface_decision, selected_surface_id, root=Path(root)
        )
        surface_candidate = gate.catalog.by_id(selected_surface_id)
    schema = _validate_bundle_schema(bundle, frozen_candidate, target, gate)
    destination = _artifact_dir(
        output_root, frozen_candidate.run_id, frozen_fold.fold_id, target
    )
    _reject_symlink_components(destination, "V9 artifact destination")
    if destination.exists():
        raise FileExistsError(f"V9 fold artifact already exists: {destination}")

    labels = bundle.base.train_df.loc[:, [FORECAST_TIME_COLUMN, *TARGET_COLS]].copy()
    labels[FORECAST_TIME_COLUMN] = pd.to_datetime(
        labels[FORECAST_TIME_COLUMN], errors="raise"
    )
    train_mask, valid_mask = fit_row_masks(
        labels, frozen_fold, target, surface_candidate
    )
    if not train_mask.any() or not valid_mask.any():
        raise ValueError(f"{target}/{frozen_fold.fold_id} has an empty fit/valid partition")
    x_train = bundle.x_train[target]
    selected_columns = [str(row["feature"]) for row in schema]
    x_fit = coerce_numeric_frame(x_train.loc[train_mask, selected_columns])
    x_valid = coerce_numeric_frame(x_train.loc[valid_mask, selected_columns])
    y_fit = pd.to_numeric(labels.loc[train_mask, target], errors="raise")
    y_valid = pd.to_numeric(labels.loc[valid_mask, target], errors="raise")
    spec = _v9_direct_lgb_spec(frozen_candidate, seed=seed)
    fit_weights, valid_weights, normalization = fit_weights_fn(
        y_fit, y_valid, target, spec.policy
    )
    fit_weights = np.asarray(fit_weights, dtype=float)
    valid_weights = np.asarray(valid_weights, dtype=float)
    if (
        fit_weights.shape != (len(y_fit),)
        or valid_weights.shape != (len(y_valid),)
        or not np.isfinite(fit_weights).all()
        or not np.isfinite(valid_weights).all()
        or not np.isclose(fit_weights.mean(), 1.0, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("fold weights must be finite and train-mean-normalized to 1")
    fit_callable = fit_v9_weighted_model if fit_model_fn is None else fit_model_fn
    model = fit_callable(
        spec=spec,
        target=target,
        x_fit=x_fit,
        y_fit=y_fit / CAPACITY_KWH[target],
        x_valid=x_valid,
        y_valid=y_valid / CAPACITY_KWH[target],
        n_estimators=spec.max_estimators,
        early_stopping=True,
        sample_weight_fit=fit_weights,
        sample_weight_valid=valid_weights,
    )
    actual_objective = actual_model_objective(model, spec.family)
    if not objective_matches(spec.objective, actual_objective, spec.family):
        raise ValueError(
            f"{target}/{frozen_fold.fold_id} objective mismatch: {actual_objective}"
        )
    verified_seed = _verified_model_seed(model, spec.seed)
    prediction_cf = np.asarray(model.predict(x_valid), dtype=float)
    if prediction_cf.shape != (len(x_valid),) or not np.isfinite(
        prediction_cf
    ).all():
        raise ValueError("fold model produced invalid predictions")
    prediction = clip_kwh(
        prediction_cf * CAPACITY_KWH[target], target, spec.clip_policy
    )
    prediction_frame = pd.DataFrame(
        {
            "target": target,
            "fold_id": frozen_fold.fold_id,
            FORECAST_TIME_COLUMN: labels.loc[
                valid_mask, FORECAST_TIME_COLUMN
            ].to_numpy(),
            "actual": y_valid.to_numpy(dtype=float),
            "prediction": prediction,
            "capacity": float(CAPACITY_KWH[target]),
        }
    )
    validation_keys = prediction_frame.loc[
        :, ["target", "fold_id", FORECAST_TIME_COLUMN]
    ]
    if frozen_candidate.candidate_id == "C6":
        final_feature_schema_hash = lineage_schema_hash(
            bundle.x_train[target], bundle.audit["v9"]["lineage"][target]
        )
    else:
        target_schema = next(
            item
            for item in gate.final_schema["candidates"]
            if item["candidate_id"] == frozen_candidate.candidate_id
        )["targets"][target]
        final_feature_schema_hash = target_schema["schema_hash"]
    candidate_spec = asdict(spec)
    if verified_c6 is not None:
        candidate_spec["c6_authorization_sha256"] = verified_c6.authorization_sha256
        candidate_spec["selected_parent_id"] = verified_c6.selected_parent_id
    signature: dict[str, Any] = {
        "candidate_id": frozen_candidate.candidate_id,
        "run_id": frozen_candidate.run_id,
        "fold_id": frozen_fold.fold_id,
        "target": target,
        "contract_sha256": gate.contract.config_sha256,
        "catalog_sha256": gate.catalog.config_sha256,
        "fold_schema": gate.contract.fold_schema,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "fold_definition": _fold_payload(frozen_fold),
        "source_manifest_sha256": gate.source_manifest["config_sha256"],
        "final_candidate_schema_sha256": gate.final_schema["config_sha256"],
        "code_hashes": _code_hashes(),
        "software_versions": software_versions(),
        "training_row_fingerprint": _fingerprint_rows(
            labels, train_mask, target, frozen_fold.fold_id
        ),
        "validation_key_fingerprint": oof_key_fingerprint(validation_keys),
        "selected_columns": selected_columns,
        "objective": actual_objective,
        "seed": spec.seed,
        "verified_model_seed": verified_seed,
        "clipping_policy": spec.clip_policy,
        "native_feature_hash": feature_schema_hash(selected_columns),
        "final_feature_schema_hash": final_feature_schema_hash,
        "candidate_spec": candidate_spec,
    }
    metrics = {
        "version": "gbdt_v9_fold_metrics_v1",
        "candidate_id": frozen_candidate.candidate_id,
        "run_id": frozen_candidate.run_id,
        "fold_id": frozen_fold.fold_id,
        "target": target,
        "fit_rows": int(train_mask.sum()),
        "validation_rows": int(valid_mask.sum()),
        "best_iteration": int(best_iteration(model, spec.max_estimators)),
        "train_weight_normalization_mean": float(normalization),
        **summarize_official_metrics(prediction_frame),
    }
    schema_frame = pd.DataFrame(schema).loc[
        :, ["position", "feature", "dtype", "source_lineage", "block_id"]
    ]
    schema_frame["source_lineage"] = schema_frame["source_lineage"].map(
        lambda values: json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    )

    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target}.", suffix=".tmp", dir=parent)
    )
    try:
        prediction_frame.to_parquet(staging / "prediction.parquet", index=False)
        (staging / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        schema_frame.to_csv(staging / "feature_schema.csv", index=False)
        model_dir = staging / "model"
        model_dir.mkdir()
        model_saver_fn(model, model_dir / "model.txt")
        if any(path.is_symlink() for path in staging.rglob("*")):
            raise ValueError("staged V9 artifact contains a symbolic link")
        signature["artifact_contents"] = _artifact_contents(
            staging, prediction_frame, metrics, schema_frame
        )
        signature["artifact_signature"] = _signature_hash(signature)
        if set(signature) != SIGNATURE_FIELDS:
            raise ValueError("V9 artifact signature field set mismatch")
        (staging / "artifact_signature.json").write_text(
            json.dumps(signature, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        expected = {
            "prediction.parquet",
            "metrics.json",
            "feature_schema.csv",
            "model",
            "artifact_signature.json",
        }
        if {path.name for path in staging.iterdir()} != expected:
            raise ValueError("staged V9 fold artifact set mismatch")
        if not (model_dir / "model.txt").is_file():
            raise ValueError("staged V9 fold artifact lacks model/model.txt")
        if destination.exists():
            raise FileExistsError(
                f"V9 fold artifact appeared during staging: {destination}"
            )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return FoldArtifact(
        candidate_id=frozen_candidate.candidate_id,
        run_id=frozen_candidate.run_id,
        fold_id=frozen_fold.fold_id,
        target=target,
        artifact_dir=destination,
        prediction_path=destination / "prediction.parquet",
        signature_path=destination / "artifact_signature.json",
    )


def _normalize_partitions(folds: Sequence[str]) -> tuple[str, ...]:
    if isinstance(folds, (str, bytes)) or not isinstance(folds, Sequence) or not folds:
        raise ValueError("training requires explicit fold partitions")
    normalized = tuple(str(fold).upper() for fold in folds)
    if len(normalized) != len(set(normalized)) or any(
        fold not in FOLD_PARTITIONS for fold in normalized
    ):
        raise ValueError("folds must be unique explicit F1, F2, or F3 partitions")
    return normalized


def _prepare_native_v9_bundle(
    bundle: FeatureBundle,
    expected_schema: Mapping[str, Sequence[Mapping[str, Any]]],
) -> FeatureBundle:
    """Apply the frozen incumbent feature-family and numeric dtype contract."""

    if set(bundle.x_train) != set(TARGET_COLS) or set(bundle.x_test) != set(
        TARGET_COLS
    ):
        raise ValueError("native V9 bundle target scope mismatch")
    if set(expected_schema) != set(TARGET_COLS):
        raise ValueError("frozen native V9 schema target scope mismatch")
    family = v9_lgb_spec("C0").feature_family
    x_train: dict[str, pd.DataFrame] = {}
    x_test: dict[str, pd.DataFrame] = {}
    feature_columns: dict[str, list[str]] = {}
    for target in TARGET_COLS:
        train = select_feature_frame(bundle.x_train[target], family)
        schema_rows = list(expected_schema[target])
        columns = [str(row.get("feature", "")) for row in schema_rows]
        dtypes = [str(row.get("dtype", "")) for row in schema_rows]
        if not columns or len(columns) != len(set(columns)) or any(not dtype for dtype in dtypes):
            raise ValueError(f"{target} frozen native V9 schema is invalid")
        if list(train.columns) != columns:
            raise ValueError(f"{target} prepared native columns differ from frozen schema")
        missing_test = set(columns).difference(bundle.x_test[target].columns)
        if missing_test:
            raise ValueError(
                f"{target} native test frame lacks frozen columns: "
                + ", ".join(sorted(missing_test)[:8])
            )
        test = coerce_numeric_frame(bundle.x_test[target].loc[:, columns])
        for column, dtype in zip(columns, dtypes, strict=True):
            train[column] = train[column].astype(dtype)
            test[column] = test[column].astype(dtype)
        if train.dtypes.astype(str).tolist() != test.dtypes.astype(str).tolist():
            raise ValueError(f"{target} prepared native train/test dtype mismatch")
        x_train[target] = train
        x_test[target] = test
        feature_columns[target] = list(train.columns)
    return FeatureBundle(
        base=bundle.base,
        x_train=x_train,
        x_test=x_test,
        feature_columns=feature_columns,
        audit=copy.deepcopy(bundle.audit),
    )


def train_v9_candidate(
    candidate_id: str,
    folds: Sequence[str],
    final_refit: bool = False,
    *,
    root: Path = Path("."),
    output_root: Path | None = None,
    bundle: FeatureBundle | None = None,
    seed: int = 42,
    surface_decision: Mapping[str, Any] | Path | None = None,
    c6_authorization: C6Authorization | None = None,
    fit_model_fn: Callable[..., Any] | None = None,
    fit_weights_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] = fit_fold_weights,
    model_saver_fn: Callable[[Any, Path], None] = _default_model_saver,
) -> CandidateArtifact:
    partitions = _normalize_partitions(folds)
    if final_refit:
        raise PermissionError("final refit is forbidden before promotion authorization")
    gate = _load_training_gate(Path(root))
    verified_c6: C6Authorization | None = None
    if candidate_id == "C6":
        if partitions != ("F3",):
            raise ValueError("C6 training is restricted to exactly F3")
        verified_c6 = verify_c6_authorization(c6_authorization)  # type: ignore[arg-type]
    candidate = _validate_candidate(candidate_id, gate)
    if candidate.candidate_id != "C6" and (candidate.candidate_id in TASK5_CANDIDATES or any(
        partition != "F1" for partition in partitions
    )):
        if surface_decision is None:
            raise PermissionError(
                "source/future training requires a frozen surface authorization"
            )
        surface_payload = _surface_payload(surface_decision)
        selected_surface_id = str(surface_payload.get("selected_candidate_id", ""))
        if candidate.candidate_id in TASK4_CANDIDATES:
            selected_surface_id = candidate.candidate_id
        validate_surface_authorization(
            surface_decision, selected_surface_id, root=Path(root)
        )
    if bundle is None:
        native_schema = {
            target: materialize_v9_candidate_target_schema(
                gate.final_schema, "C0", target
            )
            for target in TARGET_COLS
        }
        native = _prepare_native_v9_bundle(
            build_feature_bundle(Path(root) / "open"), native_schema
        )
        source_frames = (
            _load_external_source_frames(Path(root))
            if candidate.candidate_id in TASK5_CANDIDATES
            else {}
        )
        bundle = build_v9_bundle(
            native, candidate, source_frames, gate.source_manifest
        )
    selected_folds = [
        fold
        for fold in rolling_fold_definitions()
        if fold.fold_id.rsplit("-", 1)[-1] in partitions
    ]
    if len(selected_folds) != 3 * len(partitions):
        raise ValueError("explicit fold partition did not resolve to three targets")
    artifact_root = (
        Path(output_root)
        if output_root is not None
        else Path(root) / "reports" / "artifacts"
    )
    artifacts = tuple(
        train_v9_fold(
            candidate,
            fold.target,
            fold,
            bundle,
            artifact_root,
            root=root,
            seed=seed,
            surface_decision=surface_decision,
            c6_authorization=verified_c6,
            fit_model_fn=fit_model_fn,
            fit_weights_fn=fit_weights_fn,
            model_saver_fn=model_saver_fn,
        )
        for fold in selected_folds
    )
    return CandidateArtifact(
        candidate_id=candidate.candidate_id,
        run_id=candidate.run_id,
        folds=artifacts,
        final_refit=False,
    )


def train_v9_stage(
    candidate_ids: Sequence[str],
    fold_ids: Sequence[str],
    selected_surface: Mapping[str, Any] | Path,
    root: Path,
    output_root: Path,
) -> list[CandidateArtifact]:
    """Train an explicit cumulative stage after validating the frozen surface."""

    partitions = _normalize_partitions(fold_ids)
    if isinstance(candidate_ids, (str, bytes)) or not isinstance(
        candidate_ids, Sequence
    ) or not candidate_ids:
        raise ValueError("stage training requires explicit candidate IDs")
    normalized_candidates = tuple(map(str, candidate_ids))
    if len(normalized_candidates) != len(set(normalized_candidates)) or any(
        candidate_id not in TASK5_CANDIDATES
        for candidate_id in normalized_candidates
    ):
        raise ValueError("stage training accepts unique frozen C2-C5 candidates")
    if any(stage != "F1" for stage in partitions) and len(
        normalized_candidates
    ) != 1:
        raise ValueError("F2/F3 training requires a single forward-selected candidate")
    if isinstance(selected_surface, Mapping):
        selected_surface_id = str(selected_surface.get("selected_candidate_id", ""))
    else:
        selected_surface_id = str(
            _surface_payload(Path(selected_surface)).get("selected_candidate_id", "")
        )
    if selected_surface_id not in TASK4_CANDIDATES:
        raise ValueError("selected surface must identify frozen C0 or C1")
    validate_surface_authorization(
        selected_surface, selected_surface_id, root=Path(root)
    )
    return [
        train_v9_candidate(
            candidate_id,
            partitions,
            root=Path(root),
            output_root=Path(output_root),
            surface_decision=selected_surface,
        )
        for candidate_id in normalized_candidates
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train explicit C0/C1 V9 LightGBM outer-fold controls"
    )
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--folds", nargs="+", required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-root", type=Path, default=Path("reports/artifacts")
    )
    parser.add_argument("--final-refit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--surface-control-from",
        type=Path,
        help="signed F1 surface decision required for F2/F3 training",
    )
    args = parser.parse_args(argv)
    for candidate_id in args.candidates:
        artifact = train_v9_candidate(
            candidate_id,
            args.folds,
            final_refit=args.final_refit,
            root=args.root,
            output_root=args.output_root,
            seed=args.seed,
            surface_decision=args.surface_control_from,
        )
        print(
            json.dumps(
                {
                    "candidate_id": artifact.candidate_id,
                    "run_id": artifact.run_id,
                    "fold_artifacts": len(artifact.folds),
                    "final_refit": artifact.final_refit,
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "C6Authorization",
    "CandidateArtifact",
    "FoldArtifact",
    "V9LGBSpec",
    "SIGNATURE_FIELDS",
    "authorize_c6",
    "classify_mos_availability_ablation_evidence",
    "fit_row_masks",
    "evaluate_mos_availability_ablation",
    "fit_v9_weighted_model",
    "make_v9_lgb_model",
    "mos_branch_open",
    "resolve_frozen_fold",
    "train_v9_candidate",
    "train_v9_fold",
    "train_v9_stage",
    "validate_surface_authorization",
    "validate_mos_f3_match",
    "verify_c6_authorization",
    "v9_lgb_spec",
]
