from __future__ import annotations

import hashlib
import json
import math
import argparse
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


EXPECTED_DETECTOR_CATALOG_SHA256 = (
    "af0c311dd6156eb84bd784c7b5234c74fb6ecd5d5577c3c4997290ca4163c113"
)


@dataclass(frozen=True)
class DetectorCatalog:
    version: str
    target: str
    capacity_kwh: float
    selected_external_candidate: str
    residual_contract_sha256: str
    phase2_selection_sha256: str
    primary_target: str
    help_label_source: str
    selection_train: tuple[str, str]
    selection_valid: tuple[str, str]
    confirmation: tuple[str, str]
    native_features: tuple[str, ...]
    external_physical_features: tuple[str, ...]
    external_prediction_features: tuple[str, ...]
    availability_ablation_features: tuple[str, ...]
    forbidden_feature_tokens: tuple[str, ...]
    families: Mapping[str, Mapping[str, object]]
    predicted_hard_control_state: str
    logistic_parameters: Mapping[str, object]
    shallow_lgb_parameters: Mapping[str, object]
    calibration: Mapping[str, object]
    operating_budgets: tuple[float, ...]
    gates: Mapping[str, object]
    selection_tie_break: tuple[str, ...]
    ranking_contract: Mapping[str, object]
    availability_ablation: Mapping[str, object]
    artifact_run_ceiling: int
    f3_prediction_state_if_floor_fails: str
    catalog_sha256: str

    @property
    def external_primary_features(self) -> tuple[str, ...]:
        return (
            *self.native_features,
            *self.external_physical_features,
            *self.external_prediction_features,
        )


@dataclass(frozen=True)
class DetectorSpec:
    model_id: str
    structure: str
    estimator: str
    native_features: tuple[str, ...]
    external_features: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.structure not in {"factorized", "joint"}:
            raise ValueError("detector structure must be factorized or joint")
        if self.estimator not in {"logistic", "shallow_lgb"}:
            raise ValueError("detector estimator must be logistic or shallow_lgb")


def detector_catalog_sha256(payload: Mapping[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("catalog_sha256", None)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _string_tuple(value: object, field: str) -> tuple[str, ...]:
    if type(value) is not list or not all(type(item) is str and item for item in value):
        raise ValueError(f"detector catalog {field} must be a non-null string list")
    return tuple(value)


def _window(payload: Mapping[str, Any], field: str) -> tuple[str, str]:
    value = payload.get(field)
    values = _string_tuple(value, f"chronology.{field}")
    if len(values) != 2 or values[0] >= values[1]:
        raise ValueError(f"detector catalog chronology.{field} is invalid")
    return values[0], values[1]


def load_detector_catalog(path: Path) -> DetectorCatalog:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if type(payload) is not dict:
        raise ValueError("detector catalog must be a JSON object")
    observed = detector_catalog_sha256(payload)
    if payload.get("catalog_sha256") != observed:
        raise ValueError("detector catalog SHA256 mismatch")
    if observed != EXPECTED_DETECTOR_CATALOG_SHA256:
        raise ValueError("detector catalog does not match pinned payload")
    chronology = payload.get("chronology")
    if type(chronology) is not dict:
        raise ValueError("detector catalog chronology is invalid")
    families = payload.get("families")
    if type(families) is not dict or tuple(families) != (
        "factorized_logistic",
        "factorized_shallow_lgb",
        "joint_logistic",
        "joint_shallow_lgb",
    ):
        raise ValueError("detector catalog primary families differ from frozen order")
    predicted_hard = payload.get("predicted_hard_control")
    if type(predicted_hard) is not dict:
        raise ValueError("detector catalog predicted-hard control is invalid")
    return DetectorCatalog(
        version=str(payload["version"]),
        target=str(payload["target"]),
        capacity_kwh=float(payload["capacity_kwh"]),
        selected_external_candidate=str(payload["selected_external_candidate"]),
        residual_contract_sha256=str(payload["residual_contract_sha256"]),
        phase2_selection_sha256=str(payload["phase2_selection_sha256"]),
        primary_target=str(payload["primary_target"]),
        help_label_source=str(payload["help_label_source"]),
        selection_train=_window(chronology, "selection_train"),
        selection_valid=_window(chronology, "selection_valid"),
        confirmation=_window(chronology, "confirmation"),
        native_features=_string_tuple(payload.get("native_features"), "native_features"),
        external_physical_features=_string_tuple(payload.get("external_physical_features"), "external_physical_features"),
        external_prediction_features=_string_tuple(payload.get("external_prediction_features"), "external_prediction_features"),
        availability_ablation_features=_string_tuple(payload.get("availability_ablation_features"), "availability_ablation_features"),
        forbidden_feature_tokens=_string_tuple(payload.get("forbidden_feature_tokens"), "forbidden_feature_tokens"),
        families=MappingProxyType({key: MappingProxyType(dict(value)) for key, value in families.items()}),
        predicted_hard_control_state=str(predicted_hard["state"]),
        logistic_parameters=MappingProxyType(dict(payload["logistic_parameters"])),
        shallow_lgb_parameters=MappingProxyType(dict(payload["shallow_lgb_parameters"])),
        calibration=MappingProxyType(dict(payload["calibration"])),
        operating_budgets=tuple(float(value) for value in payload["operating_budgets"]),
        gates=MappingProxyType(dict(payload["gates"])),
        selection_tie_break=_string_tuple(payload.get("selection_tie_break"), "selection_tie_break"),
        ranking_contract=MappingProxyType(dict(payload["ranking_contract"])),
        availability_ablation=MappingProxyType(dict(payload["availability_ablation"])),
        artifact_run_ceiling=int(payload["artifact_run_ceiling"]),
        f3_prediction_state_if_floor_fails=str(payload["f3_prediction_state_if_floor_fails"]),
        catalog_sha256=str(payload["catalog_sha256"]),
    )


def _validate_feature_names(columns: Sequence[str], forbidden: Sequence[str]) -> tuple[str, ...]:
    values = tuple(str(column) for column in columns)
    if len(values) != len(set(values)):
        raise ValueError("detector feature schema contains duplicates")
    for column in values:
        lowered = column.lower()
        if any(token in lowered for token in forbidden):
            raise ValueError(f"forbidden detector feature: {column}")
    return values


def native_detector_features(columns: Sequence[str]) -> tuple[str, ...]:
    catalog = load_detector_catalog(
        Path(__file__).resolve().parent / "configs" / "gbdt_v8_detector_catalog.json"
    )
    values = _validate_feature_names(columns, catalog.forbidden_feature_tokens)
    if values != catalog.native_features:
        raise ValueError("native detector schema differs from frozen exact allowlist")
    return values


def external_detector_features(
    columns: Sequence[str], include_availability: bool
) -> tuple[str, ...]:
    catalog = load_detector_catalog(
        Path(__file__).resolve().parent / "configs" / "gbdt_v8_detector_catalog.json"
    )
    values = _validate_feature_names(columns, catalog.forbidden_feature_tokens)
    expected = catalog.external_primary_features
    if include_availability:
        expected = (*expected, *catalog.availability_ablation_features)
    if values != expected:
        raise ValueError("external detector schema differs from frozen exact allowlist")
    return values


def _validate_spec_features(spec: DetectorSpec) -> None:
    catalog = load_detector_catalog(
        Path(__file__).resolve().parent / "configs" / "gbdt_v8_detector_catalog.json"
    )
    _validate_feature_names(spec.native_features, catalog.forbidden_feature_tokens)
    _validate_feature_names(spec.external_features, catalog.forbidden_feature_tokens)
    if spec.native_features != catalog.native_features:
        raise ValueError("native detector features differ from exact ordered allowlist")
    if spec.external_features != catalog.external_primary_features:
        raise ValueError("external detector features differ from exact ordered allowlist")


def _single_class_result(valid: pd.DataFrame, status: str) -> pd.DataFrame:
    result = valid.loc[:, ["forecast_kst_dtm"]].copy()
    result["gate_score"] = np.nan
    result["status"] = status
    return result


def _model_pipeline(catalog: DetectorCatalog) -> object:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    parameters = dict(catalog.logistic_parameters)
    return Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy=str(parameters["imputer_strategy"]),
                    add_indicator=bool(parameters["add_indicator"]),
                ),
            ),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=float(parameters["C"]),
                    solver=str(parameters["solver"]),
                    max_iter=int(parameters["max_iter"]),
                    class_weight=parameters["class_weight"],
                    random_state=int(parameters["random_state"]),
                ),
            ),
        ]
    )


def _fit_binary_probability(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: tuple[str, ...],
    target: str,
    estimator: str,
) -> tuple[np.ndarray | None, str]:
    missing = sorted({*features, target}.difference(train.columns))
    if missing:
        raise ValueError(f"detector fit frame lacks columns: {missing}")
    if any(column not in valid for column in features):
        raise ValueError("detector valid frame lacks frozen features")
    y = train[target].astype(bool).astype(int)
    if y.nunique(dropna=False) != 2:
        return None, "SKIPPED_SINGLE_CLASS_TRAIN"
    catalog = load_detector_catalog(
        Path(__file__).resolve().parent / "configs" / "gbdt_v8_detector_catalog.json"
    )
    x_train = train.loc[:, features].apply(pd.to_numeric, errors="raise")
    x_valid = valid.loc[:, features].apply(pd.to_numeric, errors="raise")
    if estimator == "logistic":
        model = _model_pipeline(catalog)
        model.fit(x_train, y)
        return np.asarray(model.predict_proba(x_valid)[:, 1], dtype=float), "OK"

    import lightgbm as lgb

    parameters = dict(catalog.shallow_lgb_parameters)
    model = lgb.LGBMClassifier(**parameters)
    model.fit(x_train, y)
    return np.asarray(model.predict_proba(x_valid)[:, 1], dtype=float), "OK_UNCALIBRATED_TEST_HELPER"


def fit_joint_gate(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    spec: DetectorSpec,
) -> pd.DataFrame:
    _validate_spec_features(spec)
    target = "incremental_external_help_vs_base_only_ficr_any"
    direct = [column for column in train if column.startswith("discovery_help_vs_anchor")]
    if direct:
        raise ValueError("direct discovery labels are forbidden detector inputs")
    probabilities, status = _fit_binary_probability(
        train,
        valid,
        spec.external_features,
        target,
        spec.estimator,
    )
    if probabilities is None:
        return _single_class_result(valid, status)
    result = valid.loc[:, ["forecast_kst_dtm"]].copy()
    result["gate_score"] = probabilities
    result["status"] = status
    return result


def fit_factorized_gate(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    spec: DetectorSpec,
) -> pd.DataFrame:
    _validate_spec_features(spec)
    direct = [column for column in train if column.startswith("discovery_help_vs_anchor")]
    if direct:
        raise ValueError("direct discovery labels are forbidden detector inputs")
    hard_probabilities, hard_status = _fit_binary_probability(
        train,
        valid,
        spec.native_features,
        "hard_primary",
        spec.estimator,
    )
    if hard_probabilities is None:
        return _single_class_result(valid, hard_status)
    hard_train = train.loc[train["hard_primary"].astype(bool)].copy()
    help_target = "incremental_external_help_vs_base_only_ficr_any"
    if hard_train.empty or hard_train[help_target].astype(bool).nunique() != 2:
        return _single_class_result(
            valid, "SKIPPED_SINGLE_CLASS_CONDITIONAL_HELP"
        )
    help_probabilities, help_status = _fit_binary_probability(
        hard_train,
        valid,
        spec.external_features,
        help_target,
        spec.estimator,
    )
    if help_probabilities is None:
        return _single_class_result(
            valid, "SKIPPED_SINGLE_CLASS_CONDITIONAL_HELP"
        )
    result = valid.loc[:, ["forecast_kst_dtm"]].copy()
    result["p_hard"] = hard_probabilities
    result["p_help_given_hard"] = help_probabilities
    result["gate_score"] = hard_probabilities * help_probabilities
    result["status"] = "OK" if hard_status == help_status == "OK" else help_status
    return result


def detector_evidence_floor(
    rows: pd.DataFrame,
    *,
    minimum_rows: int,
    minimum_days: int,
) -> dict[str, object]:
    target = "incremental_external_help_vs_base_only_ficr_any"
    required = {"forecast_kst_dtm", target}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"detector evidence frame lacks columns: {missing}")
    positive = rows.loc[rows[target].astype(bool)].copy()
    timestamps = pd.to_datetime(positive["forecast_kst_dtm"], errors="raise")
    positive_days = int(timestamps.dt.normalize().nunique())
    positive_rows = int(len(positive))
    return {
        "population_rows": int(len(rows)),
        "positive_rows": positive_rows,
        "positive_days": positive_days,
        "passed": bool(
            positive_rows >= int(minimum_rows)
            and positive_days >= int(minimum_days)
        ),
    }


def score_detector_operating_points(
    rows: pd.DataFrame,
    budgets: Sequence[float],
) -> pd.DataFrame:
    required = {
        "forecast_kst_dtm",
        "gate_score",
        "incremental_external_help_vs_base_only_ficr_any",
        "incremental_ficr_gain_mass",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"detector operating frame lacks columns: {missing}")
    if rows.empty or rows["gate_score"].isna().any():
        raise ValueError("detector operating scores must be finite and non-empty")
    working = rows.copy()
    working["forecast_kst_dtm"] = pd.to_datetime(
        working["forecast_kst_dtm"], errors="raise"
    )
    working = working.sort_values(
        ["gate_score", "forecast_kst_dtm"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    target = working[
        "incremental_external_help_vs_base_only_ficr_any"
    ].astype(bool)
    prevalence = float(target.mean())
    positive_gain = np.maximum(
        pd.to_numeric(working["incremental_ficr_gain_mass"], errors="raise").to_numpy(dtype=float),
        0.0,
    )
    denominator = float(positive_gain.sum())
    result: list[dict[str, object]] = []
    for budget in budgets:
        value = float(budget)
        if not 0.0 < value <= 1.0:
            raise ValueError("detector operating budgets must be in (0,1]")
        selected_rows = max(1, int(math.ceil(len(working) * value)))
        selected_target = target.iloc[:selected_rows]
        precision = float(selected_target.mean())
        captured = float(positive_gain[:selected_rows].sum())
        result.append(
            {
                "coverage_budget": value,
                "population_rows": int(len(working)),
                "selected_rows": selected_rows,
                "positive_rows": int(target.sum()),
                "prevalence": prevalence,
                "precision": precision,
                "precision_lift": precision / prevalence if prevalence > 0 else 0.0,
                "recall": float(selected_target.sum() / target.sum()) if target.sum() else 0.0,
                "threshold": float(working.iloc[selected_rows - 1]["gate_score"]),
                "gain_mass_denominator": denominator,
                "captured_gain_mass": captured,
                "gain_mass_capture": captured / denominator if denominator > 0 else 0.0,
            }
        )
    return pd.DataFrame(result)


def availability_dependence_decision(
    primary: Mapping[str, float | bool],
    ablation: Mapping[str, float | bool],
) -> str:
    primary_eligible = bool(primary.get("eligible", False))
    ablation_eligible = bool(ablation.get("eligible", False))
    primary_capture = float(primary.get("capture_10pct", 0.0))
    ablation_capture = float(ablation.get("capture_10pct", 0.0))
    if ablation_eligible and not primary_eligible:
        return "BLOCKED_AVAILABILITY_PATTERN_DEPENDENCE"
    if ablation_capture - primary_capture >= 0.10 - 1e-12:
        return "BLOCKED_AVAILABILITY_PATTERN_DEPENDENCE"
    return "PASS_NO_MATERIAL_AVAILABILITY_DEPENDENCE"


def validate_detector_label_frame(
    rows: pd.DataFrame,
    *,
    selected_candidate: str,
) -> pd.DataFrame:
    required = {
        "candidate",
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "stage",
        "help_label_source",
        "detector_target_eligible",
        "hard_primary",
        "official",
        "incremental_external_help_vs_base_only_ficr_any",
        "incremental_ficr_gain_mass",
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"detector label frame lacks columns: {missing}")
    direct = [column for column in rows if column.startswith("discovery_help_vs_anchor")]
    if direct:
        raise ValueError("direct discovery labels are forbidden in deployment labels")
    if not rows["candidate"].notna().all() or not rows["candidate"].eq(
        selected_candidate
    ).all():
        raise ValueError("detector labels differ from selected external candidate")
    if not rows["help_label_source"].notna().all() or not rows[
        "help_label_source"
    ].eq("matched_external_residual").all():
        raise ValueError("detector labels must use matched external residual source")
    if not rows["detector_target_eligible"].notna().all() or not rows[
        "detector_target_eligible"
    ].astype(bool).all():
        raise ValueError("detector label frame contains ineligible rows")
    if not rows["stage"].isin(["F2", "F3"]).all():
        raise ValueError("detector label frame may contain only F2/F3")
    result = rows.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    keys = ["candidate", "target", "fold_id", "forecast_kst_dtm"]
    if result.duplicated(keys).any():
        raise ValueError("detector label frame has duplicate keys")
    return result.sort_values(keys, kind="stable").reset_index(drop=True)


def normalize_detector_targets(rows: pd.DataFrame) -> pd.DataFrame:
    target = "incremental_external_help_vs_base_only_ficr_any"
    required = {"official", "hard_primary", target, "incremental_ficr_gain_mass"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"detector target frame lacks columns: {missing}")
    result = rows.copy()
    eligible = result["official"].astype(bool) & result["hard_primary"].astype(bool)
    result[target] = result[target].astype(bool) & eligible
    gain = pd.to_numeric(result["incremental_ficr_gain_mass"], errors="raise").astype(float)
    result["incremental_ficr_gain_mass"] = gain.where(eligible, 0.0)
    return result


def detector_input_fingerprint(
    rows: pd.DataFrame,
    features: tuple[str, ...],
) -> str:
    keys = ("target", "fold_id", "forecast_kst_dtm")
    missing = sorted({*keys, *features}.difference(rows.columns))
    if missing:
        raise ValueError(f"detector input fingerprint lacks columns: {missing}")
    canonical = rows.loc[:, [*keys, *features]].copy()
    canonical["forecast_kst_dtm"] = pd.to_datetime(
        canonical["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    canonical = canonical.sort_values(list(keys), kind="stable").reset_index(drop=True)
    schema = json.dumps(
        {
            "features": list(features),
            "dtypes": [str(canonical[column].dtype) for column in canonical],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(schema)
    digest.update(
        pd.util.hash_pandas_object(canonical, index=False).to_numpy().tobytes()
    )
    return digest.hexdigest()


def detector_selection_decision(
    metrics: pd.DataFrame,
    evidence: Mapping[str, object],
) -> dict[str, object]:
    required = {"positive_rows", "positive_days", "passed"}
    if not required.issubset(evidence):
        raise ValueError("detector selection evidence must contain the F2 floor")
    if not bool(evidence.get("passed", False)):
        return {
            "status": "INSUFFICIENT_CONFIRMATORY_EVIDENCE",
            "selected_detector": None,
            "phase3_opened": False,
            "f3_prediction_state": "NOT_RUN_INSUFFICIENT_CONFIRMATORY_EVIDENCE",
        }
    eligible = metrics.loc[metrics["eligible"].astype(bool)].copy()
    if eligible.empty:
        return {
            "status": "CLOSED_UNDETECTABLE_EXTERNAL_HELP",
            "selected_detector": None,
            "phase3_opened": False,
            "f3_prediction_state": "NOT_RUN_NO_ELIGIBLE_DETECTOR",
        }
    eligible = eligible.sort_values(
        [
            "gain_mass_capture_10pct",
            "precision_lift_10pct",
            "pr_auc_lift",
            "roc_auc",
            "brier",
            "ece",
            "model_id",
        ],
        ascending=[False, False, False, False, True, True, True],
        kind="stable",
    )
    selected = str(eligible.iloc[0]["model_id"])
    return {
        "status": "PHASE3_OPEN_SINGLE_F2_DETECTOR",
        "selected_detector": selected,
        "phase3_opened": True,
        "f3_prediction_state": "PENDING_SINGLE_FROZEN_APPLICATION",
    }


def resolve_detector_evidence(
    f2_selection_valid: pd.DataFrame,
    *,
    confirmation_loader: object,
    minimum_rows: int,
    minimum_days: int,
) -> dict[str, Mapping[str, object]]:
    if not callable(confirmation_loader):
        raise ValueError("confirmation loader must be callable")
    f2 = detector_evidence_floor(
        f2_selection_valid,
        minimum_rows=minimum_rows,
        minimum_days=minimum_days,
    )
    if not bool(f2["passed"]):
        return {
            "selection_valid": f2,
            "confirmation": {
                "state": "NOT_READ_F2_EVIDENCE_FLOOR_FAILED"
            },
        }
    # F3 labels are not a prerequisite for F2 detector selection. They can be
    # loaded only after exactly one F2 detector/policy is frozen and applied.
    return {
        "selection_valid": f2,
        "confirmation": {"state": "PENDING_NOT_READ_BEFORE_F2_SELECTION"},
    }


def _canonical_detector_input(
    rows: pd.DataFrame,
    *,
    required: Sequence[str],
    label: str,
) -> pd.DataFrame:
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    missing = sorted({*keys, *required}.difference(rows.columns))
    if missing:
        raise ValueError(f"{label} detector input lacks columns: {missing}")
    result = rows.copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    if result.duplicated(keys).any():
        raise ValueError(f"{label} detector input has duplicate keys")
    if not result["target"].notna().all() or not result["fold_id"].notna().all():
        raise ValueError(f"{label} detector input has null keys")
    return result.sort_values(keys, kind="stable").reset_index(drop=True)


def assemble_detector_frame(
    feature_frame: pd.DataFrame,
    base_predictions: pd.DataFrame,
    external_predictions: pd.DataFrame,
    labels: pd.DataFrame,
    catalog: DetectorCatalog,
) -> pd.DataFrame:
    physical_prefix = (
        *catalog.native_features[:-2],
        *catalog.external_physical_features,
    )
    features = _canonical_detector_input(
        feature_frame,
        required=("actual", "anchor_prediction", *physical_prefix),
        label="feature",
    )
    prediction_required = (
        "actual",
        "anchor_prediction",
        "delta_cf_raw",
        "prediction",
    )
    base = _canonical_detector_input(
        base_predictions, required=prediction_required, label="base-only prediction"
    )
    external = _canonical_detector_input(
        external_predictions, required=prediction_required, label="external prediction"
    )
    label_frame = validate_detector_label_frame(
        labels, selected_candidate=catalog.selected_external_candidate
    )
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    for label, frame in (
        ("base-only prediction", base),
        ("external prediction", external),
        ("matched labels", label_frame),
    ):
        if not features.loc[:, keys].equals(frame.loc[:, keys]):
            raise ValueError(f"{label} keys differ from detector feature keys")
    for label, frame in (("base-only", base), ("external", external)):
        for column in ("actual", "anchor_prediction"):
            if not np.allclose(
                pd.to_numeric(features[column], errors="raise").to_numpy(dtype=float),
                pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float),
                rtol=0.0,
                atol=1e-9,
            ):
                raise ValueError(f"{label} {column} differs from detector feature frame")
    result = features.copy()
    result["base_only_delta_cf_raw"] = pd.to_numeric(
        base["delta_cf_raw"], errors="raise"
    ).to_numpy(dtype=float)
    result["base_only_corrected_prediction_cf"] = (
        pd.to_numeric(base["prediction"], errors="raise").to_numpy(dtype=float)
        / catalog.capacity_kwh
    )
    result["external_delta_cf_raw"] = pd.to_numeric(
        external["delta_cf_raw"], errors="raise"
    ).to_numpy(dtype=float)
    result["external_corrected_prediction_cf"] = (
        pd.to_numeric(external["prediction"], errors="raise").to_numpy(dtype=float)
        / catalog.capacity_kwh
    )
    result["external_minus_base_delta_cf"] = (
        result["external_delta_cf_raw"] - result["base_only_delta_cf_raw"]
    )
    result["external_minus_base_prediction_cf"] = (
        pd.to_numeric(external["prediction"], errors="raise").to_numpy(dtype=float)
        - pd.to_numeric(base["prediction"], errors="raise").to_numpy(dtype=float)
    ) / catalog.capacity_kwh
    label_columns = [
        column
        for column in label_frame.columns
        if column not in {*keys, "actual", "anchor_prediction"}
    ]
    for column in label_columns:
        result[column] = label_frame[column].to_numpy()
    result = normalize_detector_targets(result)
    native_detector_features(tuple(result.loc[:, catalog.native_features].columns))
    external_detector_features(
        tuple(result.loc[:, catalog.external_primary_features].columns),
        include_availability=False,
    )
    return result


def detector_calibration_table(rows: pd.DataFrame, *, bins: int = 10) -> pd.DataFrame:
    if bins <= 1:
        raise ValueError("detector calibration bins must exceed one")
    target = "incremental_external_help_vs_base_only_ficr_any"
    required = {target, "gate_score"}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"detector calibration frame lacks columns: {missing}")
    probabilities = pd.to_numeric(rows["gate_score"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or not np.logical_and(
        probabilities >= 0.0, probabilities <= 1.0
    ).all():
        raise ValueError("detector probabilities must be finite and within [0,1]")
    labels = rows[target].astype(bool).to_numpy(dtype=bool)
    indices = np.minimum((probabilities * bins).astype(int), bins - 1)
    result: list[dict[str, object]] = []
    for index in range(bins):
        mask = indices == index
        count = int(mask.sum())
        result.append(
            {
                "bin": index,
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "row_count": count,
                "positive_rows": int(labels[mask].sum()),
                "mean_probability": float(probabilities[mask].mean()) if count else np.nan,
                "observed_rate": float(labels[mask].mean()) if count else np.nan,
            }
        )
    return pd.DataFrame(result)


def binary_detector_metrics(rows: pd.DataFrame) -> dict[str, float | int | None]:
    target = "incremental_external_help_vs_base_only_ficr_any"
    calibration = detector_calibration_table(rows, bins=10)
    labels = rows[target].astype(bool).astype(int).to_numpy()
    probabilities = pd.to_numeric(rows["gate_score"], errors="raise").to_numpy(dtype=float)
    prevalence = float(labels.mean()) if len(labels) else 0.0
    if len(np.unique(labels)) != 2:
        roc_auc = None
        average_precision = None
        pr_auc_lift = None
    else:
        from sklearn.metrics import average_precision_score, roc_auc_score

        roc_auc = float(roc_auc_score(labels, probabilities))
        average_precision = float(average_precision_score(labels, probabilities))
        pr_auc_lift = average_precision / prevalence if prevalence > 0 else None
    nonempty = calibration.loc[calibration["row_count"].gt(0)]
    ece = float(
        (
            nonempty["row_count"]
            * (nonempty["mean_probability"] - nonempty["observed_rate"]).abs()
        ).sum()
        / len(rows)
    ) if len(rows) else 0.0
    return {
        "row_count": int(len(rows)),
        "positive_rows": int(labels.sum()),
        "prevalence": prevalence,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "pr_auc_lift": pr_auc_lift,
        "brier": float(np.mean((probabilities - labels) ** 2)) if len(rows) else 0.0,
        "ece": ece,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_training_timestamps_only(path: Path) -> pd.DataFrame:
    result = pd.read_csv(
        Path(path),
        encoding="utf-8-sig",
        usecols=["kst_dtm"],
    ).rename(columns={"kst_dtm": "forecast_kst_dtm"})
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    if result["forecast_kst_dtm"].duplicated().any():
        raise ValueError("teacher-blind training timestamps contain duplicates")
    return result


def build_inference_only_base_feature_bundle(
    root: Path,
    *,
    bundle_builder: object | None = None,
) -> object:
    import features_gbdt_v2 as feature_module

    builder = bundle_builder or feature_module.build_feature_bundle
    if not callable(builder):
        raise ValueError("inference-only bundle builder must be callable")
    original_loader = feature_module.load_raw_data

    def teacher_blind_raw_loader(data_dir: Path = feature_module.DATA_DIR):
        data_dir = Path(data_dir)
        train_dir = data_dir / "train"
        test_dir = data_dir / "test"
        train_labels = read_training_timestamps_only(
            train_dir / "train_labels.csv"
        )
        for target in feature_module.TARGET_COLS:
            train_labels[target] = np.nan
        sample_submission = feature_module.read_csv(
            data_dir / "sample_submission.csv"
        )
        sample_submission["forecast_kst_dtm"] = pd.to_datetime(
            sample_submission["forecast_kst_dtm"], errors="raise"
        ).astype("datetime64[ns]")
        return feature_module.RawData(
            train_labels=train_labels,
            sample_submission=sample_submission,
            gfs_train=feature_module.read_csv(train_dir / "gfs_train.csv"),
            ldaps_train=feature_module.read_csv(train_dir / "ldaps_train.csv"),
            gfs_test=feature_module.read_csv(test_dir / "gfs_test.csv"),
            ldaps_test=feature_module.read_csv(test_dir / "ldaps_test.csv"),
            turbine_info=feature_module.load_turbine_info(data_dir / "info.xlsx"),
        )

    feature_module.load_raw_data = teacher_blind_raw_loader
    try:
        return builder(Path(root) / "open", interpolate=False)
    finally:
        feature_module.load_raw_data = original_loader


def load_f2_residual_predictions(path: Path) -> pd.DataFrame:
    columns = [
        "target",
        "fold_id",
        "forecast_kst_dtm",
        "actual",
        "anchor_prediction",
        "delta_cf_raw",
        "prediction",
    ]
    result = pd.read_parquet(
        Path(path),
        filters=[("stage", "==", "F2")],
        columns=columns,
    )
    return _canonical_detector_input(
        result,
        required=columns[3:],
        label="F2 residual prediction",
    )


def _json_safe(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(
            _json_safe(payload),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def _fit_lgb_sigmoid_probability(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: tuple[str, ...],
    target: str,
    catalog: DetectorCatalog,
) -> tuple[np.ndarray | None, str, int]:
    from sklearn.linear_model import LogisticRegression
    import lightgbm as lgb

    timestamp = pd.to_datetime(train["forecast_kst_dtm"], errors="raise")
    raw_start, raw_end = catalog.calibration["selection_raw_train"]
    cal_start, cal_end = catalog.calibration["selection_calibration"]
    raw_mask = timestamp.ge(pd.Timestamp(raw_start)) & timestamp.lt(pd.Timestamp(raw_end))
    calibration_mask = timestamp.ge(pd.Timestamp(cal_start)) & timestamp.lt(
        pd.Timestamp(cal_end)
    )
    raw = train.loc[raw_mask]
    calibration = train.loc[calibration_mask]
    if raw.empty or calibration.empty:
        return None, "CALIBRATION_UNAVAILABLE_EMPTY_CHRONOLOGY", 0
    if raw[target].astype(bool).nunique() != 2:
        return None, "SKIPPED_SINGLE_CLASS_TRAIN", 0
    if calibration[target].astype(bool).nunique() != 2:
        return None, "CALIBRATION_UNAVAILABLE_SINGLE_CLASS", 0
    parameters = dict(catalog.shallow_lgb_parameters)
    raw_model = lgb.LGBMClassifier(**parameters)
    raw_model.fit(
        raw.loc[:, features].apply(pd.to_numeric, errors="raise"),
        raw[target].astype(bool).astype(int),
    )
    calibration_raw_probability = raw_model.predict_proba(
        calibration.loc[:, features].apply(pd.to_numeric, errors="raise")
    )[:, 1]
    sigmoid = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        class_weight=None,
        random_state=42,
    )
    sigmoid.fit(
        _logit(calibration_raw_probability),
        calibration[target].astype(bool).astype(int),
    )
    refit = lgb.LGBMClassifier(**parameters)
    refit.fit(
        train.loc[:, features].apply(pd.to_numeric, errors="raise"),
        train[target].astype(bool).astype(int),
    )
    raw_valid_probability = refit.predict_proba(
        valid.loc[:, features].apply(pd.to_numeric, errors="raise")
    )[:, 1]
    probability = sigmoid.predict_proba(_logit(raw_valid_probability))[:, 1]
    return np.asarray(probability, dtype=float), "OK_CHRONOLOGICAL_SIGMOID", 3


def _fit_selection_spec(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    spec: DetectorSpec,
    catalog: DetectorCatalog,
) -> tuple[pd.DataFrame, int]:
    _validate_spec_features(spec)
    target = catalog.primary_target
    if spec.estimator == "logistic":
        result = (
            fit_factorized_gate(train, valid, spec)
            if spec.structure == "factorized"
            else fit_joint_gate(train, valid, spec)
        )
        fit_count = 2 if spec.structure == "factorized" else 1
        return result, fit_count if result["gate_score"].notna().all() else 0

    if train[target].astype(bool).nunique() != 2:
        return _single_class_result(valid, "SKIPPED_SINGLE_CLASS_TRAIN"), 0
    if spec.structure == "joint":
        probability, status, fits = _fit_lgb_sigmoid_probability(
            train, valid, spec.external_features, target, catalog
        )
        if probability is None:
            return _single_class_result(valid, status), fits
        result = valid.loc[:, ["forecast_kst_dtm"]].copy()
        result["gate_score"] = probability
        result["status"] = status
        return result, fits

    hard_probability, hard_status, hard_fits = _fit_lgb_sigmoid_probability(
        train, valid, spec.native_features, "hard_primary", catalog
    )
    if hard_probability is None:
        return _single_class_result(valid, hard_status), hard_fits
    hard_train = train.loc[train["hard_primary"].astype(bool)].copy()
    if hard_train.empty or hard_train[target].astype(bool).nunique() != 2:
        return _single_class_result(
            valid, "SKIPPED_SINGLE_CLASS_CONDITIONAL_HELP"
        ), hard_fits
    help_probability, help_status, help_fits = _fit_lgb_sigmoid_probability(
        hard_train, valid, spec.external_features, target, catalog
    )
    if help_probability is None:
        status = (
            "SKIPPED_SINGLE_CLASS_CONDITIONAL_HELP"
            if "SINGLE_CLASS" in help_status
            else help_status
        )
        return _single_class_result(valid, status), hard_fits + help_fits
    result = valid.loc[:, ["forecast_kst_dtm"]].copy()
    result["p_hard"] = hard_probability
    result["p_help_given_hard"] = help_probability
    result["gate_score"] = hard_probability * help_probability
    result["status"] = "OK_CHRONOLOGICAL_SIGMOID"
    return result, hard_fits + help_fits


def _selection_specs(catalog: DetectorCatalog) -> tuple[DetectorSpec, ...]:
    return tuple(
        DetectorSpec(
            model_id=model_id,
            structure=str(payload["structure"]),
            estimator=str(payload["estimator"]),
            native_features=catalog.native_features,
            external_features=catalog.external_primary_features,
        )
        for model_id, payload in catalog.families.items()
    )


def _stage_interval(
    rows: pd.DataFrame, window: tuple[str, str]
) -> pd.DataFrame:
    timestamp = pd.to_datetime(rows["forecast_kst_dtm"], errors="raise")
    return rows.loc[
        timestamp.ge(pd.Timestamp(window[0])) & timestamp.lt(pd.Timestamp(window[1]))
    ].copy()


def _build_f2_prediction_context_without_actual(
    root: Path,
    contract: object,
    f2_keys: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    expected = f2_keys.loc[:, keys].copy()
    expected["forecast_kst_dtm"] = pd.to_datetime(
        expected["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    expected = expected.sort_values(keys, kind="stable").reset_index(drop=True)
    if expected.duplicated(keys).any():
        raise ValueError("F2 detector keys are duplicated")
    role_frames: dict[str, pd.DataFrame] = {}
    for role, relative in contract.prediction_context_artifacts.items():
        frame = pd.read_csv(
            root / relative,
            encoding="utf-8-sig",
            usecols=[*keys, "prediction"],
        )
        frame["forecast_kst_dtm"] = pd.to_datetime(
            frame["forecast_kst_dtm"], errors="raise"
        ).astype("datetime64[ns]")
        frame = frame.loc[
            frame["target"].eq(contract.target) & frame["fold_id"].eq("G3-F2")
        ].sort_values(keys, kind="stable").reset_index(drop=True)
        if not expected.equals(frame.loc[:, keys]):
            raise ValueError(f"{role} F2 prediction context keys differ")
        prediction = pd.to_numeric(frame["prediction"], errors="raise").astype(float)
        if not np.isfinite(prediction.to_numpy()).all():
            raise ValueError(f"{role} F2 prediction context must be finite")
        role_frames[str(role)] = frame
    result = expected.copy()
    for role in ("anchor", "cat", "xgb", "lgb"):
        result[f"{role}_prediction_cf"] = (
            role_frames[role]["prediction"].to_numpy(dtype=float)
            / float(contract.capacity_kwh)
        )
    family = result[
        ["cat_prediction_cf", "xgb_prediction_cf", "lgb_prediction_cf"]
    ].to_numpy(dtype=float)
    result["family_mean_cf"] = family.mean(axis=1)
    result["family_std_cf"] = family.std(axis=1, ddof=0)
    result["family_range_cf"] = family.max(axis=1) - family.min(axis=1)
    result["cat_minus_xgb_cf"] = result["cat_prediction_cf"] - result["xgb_prediction_cf"]
    result["cat_minus_lgb_cf"] = result["cat_prediction_cf"] - result["lgb_prediction_cf"]
    result["xgb_minus_lgb_cf"] = result["xgb_prediction_cf"] - result["lgb_prediction_cf"]
    result["anchor_minus_family_mean_cf"] = (
        result["anchor_prediction_cf"] - result["family_mean_cf"]
    )
    if tuple(result.columns[3:]) != tuple(contract.prediction_context_columns):
        raise ValueError("F2 prediction context schema differs from frozen contract")
    return result


def _build_f2_inference_feature_frame(
    root: Path,
    catalog: DetectorCatalog,
    f2_labels: pd.DataFrame,
) -> pd.DataFrame:
    from train_gbdt_v8_residual_pairs import (
        load_residual_contract,
    )

    contract = load_residual_contract(root / "configs" / "gbdt_v8_residual_contract.json")
    if contract.contract_sha256 != catalog.residual_contract_sha256:
        raise ValueError("detector catalog residual contract hash differs")
    survivor = json.loads(
        (root / "configs" / "gbdt_v8_phase2_survivors.json").read_text(encoding="utf-8")
    )
    if survivor.get("selected_for_f3") != catalog.selected_external_candidate:
        raise ValueError("detector catalog selected candidate differs from Phase 2")
    if survivor.get("selection_sha256") != catalog.phase2_selection_sha256:
        raise ValueError("detector catalog Phase 2 selection hash differs")
    candidate_index = contract.external_candidates.index(
        catalog.selected_external_candidate
    )
    from external_features_gbdt_v6 import load_contract as load_external_contract
    from g3_external_version_a import G3ACandidate, build_g3a_bundle

    base_bundle = build_inference_only_base_feature_bundle(root)
    external_contract = load_external_contract(
        root / "configs" / "gbdt_v6_external_data_contract.json"
    )
    external_blocks = tuple(
        contract.external_blocks[catalog.selected_external_candidate]
    )
    candidate_bundle = build_g3a_bundle(
        base_bundle,
        G3ACandidate(
            run_id=contract.run_ids[candidate_index + 1],
            family="lightgbm",
            blocks=external_blocks,
        ),
        external_contract,
    )
    audit = getattr(candidate_bundle, "audit", None)
    if not isinstance(audit, Mapping):
        raise ValueError("detector feature bundle lacks lineage audit")
    raw_lineage = audit.get("g3a_feature_lineage")
    if not isinstance(raw_lineage, list):
        raise ValueError("detector feature bundle lacks G3A lineage")
    lineage = pd.DataFrame(raw_lineage)
    lineage = lineage.loc[
        lineage["block_id"].astype(str).isin(external_blocks)
        & ~lineage["feature"].astype(str).isin(contract.excluded_features)
    ].reset_index(drop=True)
    if tuple(lineage["feature"].astype(str)) != catalog.external_physical_features:
        raise ValueError("detector external lineage order differs from frozen contract")
    if not lineage["source_lineage"].astype(str).str.startswith(
        "EXTERNAL|EXTERNAL:ecmwf_det"
    ).all():
        raise ValueError("detector external physical lineage is invalid")

    train = candidate_bundle.x_train[contract.target]
    base_train = candidate_bundle.base.train_df
    if len(train) != len(base_train):
        raise ValueError("detector inference feature rows are misaligned")
    source_columns = [
        *contract.native_feature_columns,
        *catalog.external_physical_features,
    ]
    missing = sorted(set(source_columns).difference(train.columns))
    if missing:
        raise ValueError(f"detector inference feature bundle lacks columns: {missing}")
    source = train.loc[:, source_columns].copy()
    source.insert(
        0,
        "forecast_kst_dtm",
        pd.to_datetime(base_train["forecast_kst_dtm"], errors="raise").astype(
            "datetime64[ns]"
        ),
    )
    if source["forecast_kst_dtm"].duplicated().any():
        raise ValueError("detector inference feature timestamps are duplicated")
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    f2_keys = f2_labels.loc[:, keys].copy()
    context = _build_f2_prediction_context_without_actual(root, contract, f2_keys)
    source = f2_keys.merge(
        source, on="forecast_kst_dtm", how="left", validate="one_to_one", sort=False
    )
    if source.loc[:, source_columns].isna().all(axis=1).any():
        raise ValueError("detector F2 inference feature coverage is incomplete")
    result = context.merge(
        source,
        on=keys,
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    label_values = f2_labels.loc[:, [*keys, "actual"]].copy()
    result = result.merge(
        label_values,
        on=keys,
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    result["anchor_prediction"] = (
        result["anchor_prediction_cf"] * catalog.capacity_kwh
    )
    expected = [
        *keys,
        "actual",
        "anchor_prediction",
        *contract.native_feature_columns,
        *contract.prediction_context_columns,
        *catalog.external_physical_features,
    ]
    return result.loc[:, expected].copy()


def _load_detector_frame(
    root: Path,
    catalog: DetectorCatalog,
    f2_labels: pd.DataFrame,
) -> pd.DataFrame:
    from train_gbdt_v8_residual_pairs import load_residual_contract

    contract = load_residual_contract(root / "configs" / "gbdt_v8_residual_contract.json")
    feature_frame = _build_f2_inference_feature_frame(root, catalog, f2_labels)

    base_run = contract.run_ids[0]
    candidate_index = contract.external_candidates.index(
        catalog.selected_external_candidate
    )
    external_run = contract.run_ids[candidate_index + 1]
    base_predictions = load_f2_residual_predictions(
        root / "reports" / "artifacts" / base_run / "oof_predictions.parquet"
    )
    external_predictions = load_f2_residual_predictions(
        root / "reports" / "artifacts" / external_run / "oof_predictions.parquet"
    )
    return assemble_detector_frame(
        feature_frame,
        base_predictions,
        external_predictions,
        f2_labels,
        catalog,
    )


def run_detector_evaluation(root: Path) -> dict[str, object]:
    root = Path(root).resolve()
    catalog_path = root / "configs" / "gbdt_v8_detector_catalog.json"
    catalog = load_detector_catalog(catalog_path)
    labels_path = (
        root
        / "reports"
        / "analysis_runs"
        / "gbdt_v8_incremental_residual_help_labels.parquet"
    )
    all_labels = pd.read_parquet(
        labels_path,
        filters=[
            ("candidate", "==", catalog.selected_external_candidate),
            ("stage", "==", "F2"),
        ],
    )
    selected_labels = validate_detector_label_frame(
        all_labels,
        selected_candidate=catalog.selected_external_candidate,
    )
    valid_labels = _stage_interval(selected_labels, catalog.selection_valid)
    minimum_rows = int(catalog.gates["minimum_positive_rows"])
    minimum_days = int(catalog.gates["minimum_positive_days"])

    def load_confirmation_labels_after_f2_selection() -> pd.DataFrame:
        return pd.read_parquet(
            labels_path,
            filters=[
                ("candidate", "==", catalog.selected_external_candidate),
                ("stage", "==", "F3"),
            ],
        )

    evidence = resolve_detector_evidence(
        valid_labels,
        confirmation_loader=load_confirmation_labels_after_f2_selection,
        minimum_rows=minimum_rows,
        minimum_days=minimum_days,
    )

    frame = _load_detector_frame(root, catalog, selected_labels)
    train = _stage_interval(frame, catalog.selection_train)
    valid = _stage_interval(frame, catalog.selection_valid)
    if len(train) != 2904 or len(valid) != 1464:
        raise ValueError("detector selection chronology row counts differ from frozen contract")
    native_fingerprint = detector_input_fingerprint(train, catalog.native_features)
    external_fingerprint = detector_input_fingerprint(
        train, catalog.external_primary_features
    )
    valid_external_fingerprint = detector_input_fingerprint(
        valid, catalog.external_primary_features
    )

    operating_rows: list[pd.DataFrame] = []
    score_rows: list[pd.DataFrame] = []
    calibration_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    fit_count = 0
    for spec in _selection_specs(catalog):
        scores, fits = _fit_selection_spec(train, valid, spec, catalog)
        fit_count += fits
        scored = valid.loc[
            :,
            [
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "official",
                "hard_primary",
                catalog.primary_target,
                "incremental_ficr_gain_mass",
            ],
        ].copy()
        scored.insert(0, "model_id", spec.model_id)
        scored.insert(1, "interval", "F2_D1_VALID")
        scored["gate_score"] = scores["gate_score"].to_numpy()
        scored["fit_status"] = scores["status"].to_numpy()
        if "p_hard" in scores:
            scored["p_hard"] = scores["p_hard"].to_numpy()
            scored["p_help_given_hard"] = scores[
                "p_help_given_hard"
            ].to_numpy()
        else:
            scored["p_hard"] = np.nan
            scored["p_help_given_hard"] = np.nan
        score_rows.append(scored)
        if scored["gate_score"].isna().any():
            metric_rows.append(
                {
                    "model_id": spec.model_id,
                    "fit_status": str(scored["fit_status"].iloc[0]),
                    "eligible": False,
                    "technical_gate_pass": False,
                }
            )
            for budget in catalog.operating_budgets:
                operating_rows.append(
                    pd.DataFrame(
                        [
                            {
                                "model_id": spec.model_id,
                                "interval": "F2_D1_VALID",
                                "coverage_budget": budget,
                                "status": str(scored["fit_status"].iloc[0]),
                            }
                        ]
                    )
                )
            continue
        metrics = binary_detector_metrics(scored)
        operating = score_detector_operating_points(
            scored, catalog.operating_budgets
        )
        operating.insert(0, "model_id", spec.model_id)
        operating.insert(1, "interval", "F2_D1_VALID")
        operating["status"] = "DESCRIPTIVE_EVIDENCE_FLOOR_FAILED"
        operating_rows.append(operating)
        calibration = detector_calibration_table(scored, bins=10)
        calibration.insert(0, "model_id", spec.model_id)
        calibration.insert(1, "interval", "F2_D1_VALID")
        calibration_rows.append(calibration)
        op10 = operating.loc[np.isclose(operating["coverage_budget"], 0.10)].iloc[0]
        technical = bool(
            float(metrics["roc_auc"] or 0.0)
            >= float(catalog.gates["selection_roc_auc_min"])
            and float(metrics["pr_auc_lift"] or 0.0)
            >= float(catalog.gates["selection_pr_auc_lift_min"])
            and float(op10["gain_mass_capture"])
            >= float(catalog.gates["selection_capture_10pct_min"])
        )
        metric_rows.append(
            {
                "model_id": spec.model_id,
                "fit_status": str(scored["fit_status"].iloc[0]),
                **metrics,
                "precision_lift_10pct": float(op10["precision_lift"]),
                "gain_mass_capture_10pct": float(op10["gain_mass_capture"]),
                "technical_gate_pass": technical,
                "eligible": bool(
                    technical and evidence["selection_valid"]["passed"]
                ),
            }
        )

    row_scores = pd.concat(score_rows, ignore_index=True).sort_values(
        ["model_id", "forecast_kst_dtm"], kind="stable"
    )
    operating_points = pd.concat(operating_rows, ignore_index=True).sort_values(
        ["model_id", "coverage_budget"], kind="stable"
    )
    calibration_output = (
        pd.concat(calibration_rows, ignore_index=True).sort_values(
            ["model_id", "bin"], kind="stable"
        )
        if calibration_rows
        else pd.DataFrame(
            [{"model_id": "NONE", "interval": "F2_D1_VALID", "status": "NOT_RUN"}]
        )
    )
    metrics_frame = pd.DataFrame(metric_rows).sort_values("model_id", kind="stable")
    selection = detector_selection_decision(
        metrics_frame, evidence["selection_valid"]
    )
    if selection["selected_detector"] is not None:
        raise ValueError("evidence floor was expected to fail before F3 refit")

    analysis = root / "reports" / "analysis_runs"
    analysis.mkdir(parents=True, exist_ok=True)
    paths = {
        "operating_points": analysis / "gbdt_v8_detector_operating_points.csv",
        "row_scores": analysis / "gbdt_v8_detector_row_scores.parquet",
        "calibration": analysis / "gbdt_v8_detector_calibration.csv",
        "common_conditions": analysis / "gbdt_v8_common_condition_slices.csv",
        "availability_ablation": analysis / "gbdt_v8_availability_ablation.csv",
        "decision": analysis / "gbdt_v8_detector_decision.json",
    }
    operating_points.to_csv(paths["operating_points"], index=False)
    row_scores.to_parquet(paths["row_scores"], index=False)
    calibration_output.to_csv(paths["calibration"], index=False)
    pd.DataFrame(
        [
            {
                "status": "NOT_RUN_DESCRIPTIVE_DEFERRED",
                "help_label_source": "direct_external_forecast",
                "selection_eligible": False,
                "reason": "F1 common-condition slices are outside F2 detector selection evidence",
            }
        ]
    ).to_csv(paths["common_conditions"], index=False)
    pd.DataFrame(
        [
            {
                "status": "NOT_RUN_PRIMARY_EVIDENCE_FLOOR_FAILED",
                "primary_excludes_availability": True,
                "selection_eligible": False,
                "external_available_flag": "NOT_EVALUATED",
                "fallback_cycle_flag": "NOT_AVAILABLE_IN_FROZEN_LINEAGE",
                "bounded_forecast_lead_category": "NOT_AVAILABLE_IN_FROZEN_LINEAGE",
            }
        ]
    ).to_csv(paths["availability_ablation"], index=False)
    output_hashes = {
        key: _file_sha256(path)
        for key, path in paths.items()
        if key != "decision"
    }
    source_paths = {
        "catalog": catalog_path,
        "labels": labels_path,
        "survivors": root / "configs" / "gbdt_v8_phase2_survivors.json",
        "residual_contract": root / "configs" / "gbdt_v8_residual_contract.json",
        "base_only_oof": root
        / "reports"
        / "artifacts"
        / "v8_g3_residual_base_only_seed42"
        / "oof_predictions.parquet",
        "external_oof": root
        / "reports"
        / "artifacts"
        / "v8_g3_residual_ext_ecmwf_det_seed42"
        / "oof_predictions.parquet",
        "external_lineage": root
        / "reports"
        / "artifacts"
        / "v8_g3_residual_ext_ecmwf_det_seed42"
        / "feature_lineage.csv",
    }
    decision = {
        "version": "gbdt_v8_detector_decision_v1",
        **selection,
        "selected_external_candidate": catalog.selected_external_candidate,
        "catalog_sha256": catalog.catalog_sha256,
        "phase2_selection_sha256": catalog.phase2_selection_sha256,
        "target": catalog.primary_target,
        "help_label_source": catalog.help_label_source,
        "evidence_floor": evidence,
        "detector_artifact_runs": len(catalog.families),
        "classifier_fit_count": fit_count,
        "predicted_hard_control": catalog.predicted_hard_control_state,
        "availability_ablation_state": "NOT_RUN_PRIMARY_EVIDENCE_FLOOR_FAILED",
        "f3_actual_used_for_selection": False,
        "f3_metric_used_for_selection": False,
        "f3_model_refit": False,
        "f3_row_scores_created": False,
        "closed_path_outcome_reads": {
            "f3_matched_label_outcomes": False,
            "f3_residual_oof_rows": False,
            "f3_training_label_values": False,
            "base_feature_train_label_usecols": ["kst_dtm"],
            "residual_prediction_parquet_filter": [["stage", "==", "F2"]],
            "prediction_context_actual_column_read": False,
        },
        "native_train_input_fingerprint": native_fingerprint,
        "external_train_input_fingerprint": external_fingerprint,
        "external_valid_input_fingerprint": valid_external_fingerprint,
        "source_artifact_hashes": {
            key: _file_sha256(path) for key, path in source_paths.items()
        },
        "output_artifact_hashes": output_hashes,
        "f2_descriptive_metrics": metrics_frame.to_dict(orient="records"),
    }
    _write_json(paths["decision"], decision)
    decision["decision_sha256"] = _file_sha256(paths["decision"])
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen V8 external-help detectors")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    decision = run_detector_evaluation(args.root)
    print(json.dumps(_json_safe(decision), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
