"""Frozen contract for the local Cycle 5 TabM standalone base."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FROZEN_MISSING_INDICATORS = (
    "ldaps_ws50_high_wind_conditional_excess_mean_18",
    "ldaps_ws50_cutout_risk_score_18",
    "ldaps_ws50_high_wind_conditional_excess_mean_20",
    "ldaps_ws50_cutout_risk_score_20",
    "ldaps_ws50_high_wind_conditional_excess_mean_21",
    "ldaps_ws50_cutout_risk_score_21",
    "ldaps_ws50_high_wind_conditional_excess_mean_22",
    "ldaps_ws50_cutout_risk_score_22",
    "gfs_ws10_high_wind_conditional_excess_mean_18",
    "gfs_ws10_cutout_risk_score_18",
    "gfs_ws10_high_wind_conditional_excess_mean_20",
    "gfs_ws10_cutout_risk_score_20",
    "gfs_ws10_high_wind_conditional_excess_mean_21",
    "gfs_ws10_cutout_risk_score_21",
    "gfs_ws10_high_wind_conditional_excess_mean_22",
    "gfs_ws10_cutout_risk_score_22",
    "gfs_ws80_high_wind_conditional_excess_mean_18",
    "gfs_ws80_cutout_risk_score_18",
    "gfs_ws80_high_wind_conditional_excess_mean_20",
    "gfs_ws80_cutout_risk_score_20",
    "gfs_ws80_high_wind_conditional_excess_mean_21",
    "gfs_ws80_cutout_risk_score_21",
    "gfs_ws80_high_wind_conditional_excess_mean_22",
    "gfs_ws80_cutout_risk_score_22",
    "gfs_ws100_high_wind_conditional_excess_mean_18",
    "gfs_ws100_cutout_risk_score_18",
    "gfs_ws100_high_wind_conditional_excess_mean_20",
    "gfs_ws100_cutout_risk_score_20",
    "gfs_ws100_high_wind_conditional_excess_mean_21",
    "gfs_ws100_cutout_risk_score_21",
    "gfs_ws100_high_wind_conditional_excess_mean_22",
    "gfs_ws100_cutout_risk_score_22",
    "gfs_surface_0_gust_high_wind_conditional_excess_mean_18",
    "gfs_surface_0_gust_cutout_risk_score_18",
    "gfs_surface_0_gust_high_wind_conditional_excess_mean_20",
    "gfs_surface_0_gust_cutout_risk_score_20",
    "gfs_surface_0_gust_high_wind_conditional_excess_mean_21",
    "gfs_surface_0_gust_cutout_risk_score_21",
    "gfs_surface_0_gust_high_wind_conditional_excess_mean_22",
    "gfs_surface_0_gust_cutout_risk_score_22",
)

FROZEN_EXCLUDED_FEATURES = (
    "ldaps_ws10_high_wind_conditional_excess_mean_18",
    "ldaps_ws10_cutout_risk_score_18",
    "ldaps_ws10_high_wind_conditional_excess_mean_20",
)

ROOT_KEYS = frozenset(
    {
        "schema_version",
        "hypothesis_id",
        "lineage_id",
        "role",
        "target_scope",
        "identity_targets",
        "team_artifact_dependency",
        "source_artifact_paths",
        "feature",
        "model",
        "training",
        "epoch_selection",
        "standalone_policy",
        "stage1",
        "diagnostics",
        "artifact_contract",
    }
)
FEATURE_KEYS = frozenset(
    {
        "family",
        "raw_value_features",
        "expected_value_features",
        "frozen_excluded_features",
        "frozen_exclusion_source",
        "missing_indicator_policy",
        "missing_indicator_features",
        "missing_indicator_allowlist_source",
    }
)
MODEL_KEYS = frozenset({"arch_type", "k", "n_blocks", "d_block", "dropout"})
TRAINING_KEYS = frozenset(
    {
        "seeds",
        "seed_aggregation_contract",
        "execution_backend",
        "device",
        "gpu_id",
        "torch_num_threads",
        "deterministic_algorithms",
        "tf32",
        "mixed_precision",
        "batch_size",
        "eval_batch_size",
        "learning_rate",
        "weight_decay",
        "max_epochs",
        "min_epochs",
        "patience",
        "inner_valid_days",
        "gradient_clip_norm",
        "generation_alpha",
    }
)
EPOCH_KEYS = frozenset({"policy", "selection_metric", "tie_break"})
STANDALONE_KEYS = frozenset(
    {
        "parent_as_feature",
        "residual_target",
        "blend_weight",
        "preclip_formula",
        "final_formula",
    }
)
STAGE1_KEYS = frozenset(
    {
        "score_source",
        "screen_complete_days",
        "minimum_discovery_days",
        "screen_role",
        "screen_material_regression_limit_source",
    }
)
DIAGNOSTIC_KEYS = frozenset(
    {
        "graft_weights",
        "grafts_selection_eligible",
        "report_prediction_correlation",
        "report_residual_correlation",
        "report_target_month_cohort",
    }
)
ARTIFACT_KEYS = frozenset(
    {
        "required_policy_artifact_roles",
        "prediction_label_columns_forbidden",
        "capacity_source",
        "evaluation_label_source",
        "f2_f3_batch_barrier",
    }
)


@dataclass(frozen=True)
class TabMBaseConfig:
    hypothesis_id: str
    lineage_id: str
    role: str
    target_scope: tuple[str, ...]
    identity_targets: tuple[str, ...]
    feature_family: str
    raw_value_features: int
    expected_value_features: int
    frozen_excluded_features: tuple[str, ...]
    missing_indicator_features: tuple[str, ...]
    k: int
    n_blocks: int
    d_block: int
    dropout: float
    seeds: tuple[int, ...]
    seed_aggregation_contract: str
    execution_backend: str
    device: str
    gpu_id: int
    torch_num_threads: int
    deterministic_algorithms: bool
    mixed_precision: bool
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    weight_decay: float
    max_epochs: int
    min_epochs: int
    patience: int
    inner_valid_days: int
    gradient_clip_norm: float
    alpha: float
    parent_as_feature: bool
    residual_target: bool
    blend_weight: None
    screen_complete_days: int
    minimum_discovery_days: int
    diagnostic_graft_weights: tuple[float, ...]
    diagnostic_grafts_selection_eligible: bool
    required_policy_artifact_roles: tuple[str, ...]
    prediction_label_columns_forbidden: tuple[str, ...]


def _exact_keys(value: Any, expected: frozenset[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    actual = frozenset(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return value


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a scalar number")
    result = float(value)
    if positive and result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _assert_frozen(value: Any, expected: Any, label: str) -> None:
    if value != expected:
        raise ValueError(f"{label} changed from frozen contract")


def _validate_source_paths(paths: Any) -> None:
    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        raise ValueError("source_artifact_paths must be a string list")
    forbidden = [
        path
        for path in paths
        if "/config/gpu/results/hajunseo_" in path
        or "hajunseo_" in Path(path).name
    ]
    if forbidden:
        raise ValueError(f"team artifact path is forbidden: {forbidden}")
    if paths:
        raise ValueError("first local TabM lineage cannot import source artifacts")


def load_tabm_base_config(path: Path) -> TabMBaseConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    root = _exact_keys(payload, ROOT_KEYS, "config")
    feature = _exact_keys(root["feature"], FEATURE_KEYS, "feature")
    model = _exact_keys(root["model"], MODEL_KEYS, "model")
    training = _exact_keys(root["training"], TRAINING_KEYS, "training")
    epoch = _exact_keys(root["epoch_selection"], EPOCH_KEYS, "epoch_selection")
    standalone = _exact_keys(
        root["standalone_policy"], STANDALONE_KEYS, "standalone_policy"
    )
    stage1 = _exact_keys(root["stage1"], STAGE1_KEYS, "stage1")
    diagnostics = _exact_keys(
        root["diagnostics"], DIAGNOSTIC_KEYS, "diagnostics"
    )
    artifact = _exact_keys(
        root["artifact_contract"], ARTIFACT_KEYS, "artifact_contract"
    )

    _assert_frozen(root["schema_version"], 1, "schema_version")
    _assert_frozen(
        root["hypothesis_id"],
        "T3_A_LOCAL_TABM_STANDALONE_BASE",
        "hypothesis_id",
    )
    _assert_frozen(
        root["lineage_id"],
        "LOCAL_TABM_SPATIAL_G1_STANDALONE_V1",
        "lineage_id",
    )
    _assert_frozen(root["role"], "BASE", "role")
    _assert_frozen(root["target_scope"], ["kpx_group_1"], "target_scope")
    _assert_frozen(
        root["identity_targets"],
        ["kpx_group_2", "kpx_group_3"],
        "identity_targets",
    )
    _assert_frozen(
        root["team_artifact_dependency"],
        "FORBIDDEN",
        "team_artifact_dependency",
    )
    _validate_source_paths(root["source_artifact_paths"])

    _assert_frozen(feature["family"], "spatial_full", "feature family")
    _assert_frozen(
        feature["raw_value_features"], 1323, "raw_value_features"
    )
    _assert_frozen(
        feature["expected_value_features"], 1320, "expected_value_features"
    )
    excluded_features = tuple(feature["frozen_excluded_features"])
    _assert_frozen(
        excluded_features,
        FROZEN_EXCLUDED_FEATURES,
        "frozen excluded features",
    )
    if not str(feature["frozen_exclusion_source"]).strip():
        raise ValueError("frozen exclusion source is required")
    if (
        int(feature["raw_value_features"]) - len(excluded_features)
        != int(feature["expected_value_features"])
    ):
        raise ValueError("raw/excluded/effective feature counts do not reconcile")
    _assert_frozen(
        feature["missing_indicator_policy"],
        "F1_PREHISTORY_FIXED_ALLOWLIST",
        "missing_indicator_policy",
    )
    missing_indicators = tuple(feature["missing_indicator_features"])
    _assert_frozen(
        missing_indicators,
        FROZEN_MISSING_INDICATORS,
        "missing indicator allowlist",
    )
    if not str(feature["missing_indicator_allowlist_source"]).strip():
        raise ValueError("missing indicator allowlist source is required")

    frozen_model = {
        "arch_type": "tabm",
        "k": 16,
        "n_blocks": 2,
        "d_block": 256,
        "dropout": 0.1,
    }
    for key, value in frozen_model.items():
        _assert_frozen(model[key], value, key)
    for key, value in {
        "seeds": [42],
        "seed_aggregation_contract": "DETERMINISTIC_SEED_42",
        "execution_backend": "BARAM_GPU_RUNNER",
        "device": "cuda",
        "gpu_id": 1,
        "torch_num_threads": 8,
        "deterministic_algorithms": True,
        "tf32": False,
        "mixed_precision": True,
        "batch_size": 512,
        "eval_batch_size": 1024,
        "max_epochs": 80,
        "min_epochs": 10,
        "patience": 12,
        "inner_valid_days": 60,
    }.items():
        _assert_frozen(training[key], value, key)
    _assert_frozen(training["learning_rate"], 0.001, "learning_rate")
    _assert_frozen(training["weight_decay"], 0.0001, "weight_decay")
    _assert_frozen(training["gradient_clip_norm"], 1.0, "gradient_clip_norm")
    _assert_frozen(training["generation_alpha"], 2.25, "generation_alpha")
    _assert_frozen(
        epoch,
        {
            "policy": "single_window_official",
            "selection_metric": "OFFICIAL_TOTAL",
            "tie_break": "EARLIER_EFFECTIVE_EPOCH",
        },
        "epoch selection",
    )
    if (
        standalone["parent_as_feature"] is not False
        or standalone["residual_target"] is not False
        or standalone["blend_weight"] is not None
    ):
        raise ValueError("standalone policy cannot use parent, residual, or blend")
    _assert_frozen(
        standalone["preclip_formula"],
        "MODEL_RAW_PREDICTION",
        "preclip formula",
    )
    _assert_frozen(
        standalone["final_formula"],
        "CLIP_PRECLIP_ZERO_CAPACITY",
        "final formula",
    )
    _assert_frozen(stage1["score_source"], "G1_F1_ONLY", "score source")
    screen_days = _positive_int(
        stage1["screen_complete_days"], "screen_complete_days"
    )
    discovery_days = _positive_int(
        stage1["minimum_discovery_days"], "minimum_discovery_days"
    )
    _assert_frozen(screen_days, 30, "screen_complete_days")
    _assert_frozen(discovery_days, 30, "minimum_discovery_days")
    graft_weights = tuple(
        _number(value, "graft weight", positive=True)
        for value in diagnostics["graft_weights"]
    )
    _assert_frozen(graft_weights, (0.1, 0.2, 0.3), "diagnostic graft weights")
    _assert_frozen(
        diagnostics["grafts_selection_eligible"],
        False,
        "diagnostic graft eligibility",
    )
    _assert_frozen(artifact["f2_f3_batch_barrier"], True, "batch barrier")

    return TabMBaseConfig(
        hypothesis_id=str(root["hypothesis_id"]),
        lineage_id=str(root["lineage_id"]),
        role=str(root["role"]),
        target_scope=tuple(root["target_scope"]),
        identity_targets=tuple(root["identity_targets"]),
        feature_family=str(feature["family"]),
        raw_value_features=_positive_int(
            feature["raw_value_features"], "raw_value_features"
        ),
        expected_value_features=_positive_int(
            feature["expected_value_features"], "expected_value_features"
        ),
        frozen_excluded_features=excluded_features,
        missing_indicator_features=missing_indicators,
        k=_positive_int(model["k"], "k"),
        n_blocks=_positive_int(model["n_blocks"], "n_blocks"),
        d_block=_positive_int(model["d_block"], "d_block"),
        dropout=_number(model["dropout"], "dropout"),
        seeds=tuple(training["seeds"]),
        seed_aggregation_contract=str(
            training["seed_aggregation_contract"]
        ),
        execution_backend=str(training["execution_backend"]),
        device=str(training["device"]),
        gpu_id=int(training["gpu_id"]),
        torch_num_threads=_positive_int(
            training["torch_num_threads"], "torch_num_threads"
        ),
        deterministic_algorithms=bool(
            training["deterministic_algorithms"]
        ),
        mixed_precision=bool(training["mixed_precision"]),
        batch_size=_positive_int(training["batch_size"], "batch_size"),
        eval_batch_size=_positive_int(
            training["eval_batch_size"], "eval_batch_size"
        ),
        learning_rate=_number(
            training["learning_rate"], "learning_rate", positive=True
        ),
        weight_decay=_number(training["weight_decay"], "weight_decay"),
        max_epochs=_positive_int(training["max_epochs"], "max_epochs"),
        min_epochs=_positive_int(training["min_epochs"], "min_epochs"),
        patience=_positive_int(training["patience"], "patience"),
        inner_valid_days=_positive_int(
            training["inner_valid_days"], "inner_valid_days"
        ),
        gradient_clip_norm=_number(
            training["gradient_clip_norm"],
            "gradient_clip_norm",
            positive=True,
        ),
        alpha=_number(
            training["generation_alpha"], "generation_alpha", positive=True
        ),
        parent_as_feature=False,
        residual_target=False,
        blend_weight=None,
        screen_complete_days=screen_days,
        minimum_discovery_days=discovery_days,
        diagnostic_graft_weights=graft_weights,
        diagnostic_grafts_selection_eligible=False,
        required_policy_artifact_roles=tuple(
            artifact["required_policy_artifact_roles"]
        ),
        prediction_label_columns_forbidden=tuple(
            artifact["prediction_label_columns_forbidden"]
        ),
    )


__all__ = [
    "FROZEN_EXCLUDED_FEATURES",
    "FROZEN_MISSING_INDICATORS",
    "TabMBaseConfig",
    "load_tabm_base_config",
]
