from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from feature_selection_gbdt import feature_family_blocks
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS
from train_tabm_v1 import (
    NumericPreprocessor,
    _cuda_driver_version,
    _git_commit,
    _nonfinite_feature_names,
    _predict,
    _prepare_data,
    _prediction_diagnostics,
    _seed_everything,
    _software_versions,
    _source_hashes,
    _torch_state_to_cpu,
    _train_model,
    _utc_now,
    canonical_sha256,
    file_sha256,
)
from validation_gbdt_v2 import official_group_metrics
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    assert_oof_keys,
    expected_oof_keys,
    fold_schema_fingerprint,
    oof_key_fingerprint,
)
from weights_gbdt_v3 import WeightPolicy, fit_weight_policy


CONFIG_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "target",
        "fold_id",
        "feature_family",
        "weight_policy",
        "preprocessing",
        "model",
        "training",
        "epoch_selection",
        "portfolio",
    }
)
WEIGHT_KEYS = frozenset({"kind", "alpha"})
PREPROCESSING_SPATIAL_FULL_KEYS = frozenset({"kind", "append_missing_indicators"})
PREPROCESSING_COMPACT_KEYS = frozenset(
    {
        "kind",
        "missing_indicator_policy",
        "missing_indicator_features",
        "missing_indicator_allowlist_source",
    }
)
MODEL_KEYS = frozenset({"arch_type", "k", "n_blocks", "d_block", "dropout"})
TRAINING_KEYS = frozenset(
    {
        "seed",
        "batch_size",
        "eval_batch_size",
        "learning_rate",
        "weight_decay",
        "max_epochs",
        "min_epochs",
        "patience",
        "inner_valid_days",
        "gradient_clip_norm",
        "amp_bfloat16",
    }
)
EPOCH_SELECTION_KEYS = frozenset(
    {
        "policy",
        "window_count",
        "window_valid_days",
        "robust_std_penalty",
        "primary_tolerance",
    }
)
PORTFOLIO_KEYS = frozenset(
    {
        "anchor_run_id",
        "blend_weight",
        "primary_correction_cap_fraction",
        "shadow_correction_cap_fraction",
        "clipping_order",
    }
)
SELECTION_POLICIES = {"single_window_official", "prequential_robust"}
FROZEN_CLIPPING_ORDER = (
    "capacity_clipped_tabm_prediction",
    "tabm_minus_v3_delta",
    "symmetric_capacity_fraction_delta_clip",
    "blend_weight_multiplication",
    "final_capacity_clip",
)


def _require_exact_keys(
    value: Mapping[str, Any], expected: frozenset[str], label: str
) -> None:
    actual = frozenset(value)
    if actual != expected:
        raise ValueError(
            f"{label} keys mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _finite_float(value: Any, label: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not np.isfinite(result) or result < minimum:
        raise ValueError(f"{label} must be finite and >= {minimum}")
    return result


@dataclass(frozen=True)
class TabMV2Config:
    schema_version: int
    run_id: str
    target: str
    fold_id: str
    feature_family: str
    alpha: float
    preprocessing_kind: str
    append_missing_indicators: bool
    missing_indicator_policy: str
    missing_indicator_features: tuple[str, ...]
    missing_indicator_allowlist_source: str
    arch_type: str
    k: int
    n_blocks: int
    d_block: int
    dropout: float
    seed: int
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    weight_decay: float
    max_epochs: int
    min_epochs: int
    patience: int
    inner_valid_days: int
    gradient_clip_norm: float
    amp_bfloat16: bool
    epoch_selection_policy: str
    window_count: int
    window_valid_days: int
    robust_std_penalty: float
    primary_tolerance: float
    anchor_run_id: str
    blend_weight: float
    primary_correction_cap_fraction: float
    shadow_correction_cap_fraction: float
    clipping_order: tuple[str, ...]

    @classmethod
    def from_path(cls, path: Path) -> "TabMV2Config":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("config must be a JSON object")
        _require_exact_keys(payload, CONFIG_KEYS, "config")
        preprocessing_keys = (
            PREPROCESSING_COMPACT_KEYS
            if payload["feature_family"] == "neural_compact_v1"
            else PREPROCESSING_SPATIAL_FULL_KEYS
        )
        sections = (
            (payload["weight_policy"], WEIGHT_KEYS, "weight_policy"),
            (
                payload["preprocessing"],
                preprocessing_keys,
                "preprocessing",
            ),
            (payload["model"], MODEL_KEYS, "model"),
            (payload["training"], TRAINING_KEYS, "training"),
            (
                payload["epoch_selection"],
                EPOCH_SELECTION_KEYS,
                "epoch_selection",
            ),
            (payload["portfolio"], PORTFOLIO_KEYS, "portfolio"),
        )
        for value, keys, label in sections:
            if not isinstance(value, dict):
                raise ValueError(f"{label} must be a JSON object")
            _require_exact_keys(value, keys, label)
        if payload["schema_version"] != 2:
            raise ValueError("unsupported TabM V2 schema")
        weight = payload["weight_policy"]
        preprocessing = payload["preprocessing"]
        model = payload["model"]
        training = payload["training"]
        selection = payload["epoch_selection"]
        portfolio = payload["portfolio"]
        if payload["target"] not in TARGET_COLS:
            raise ValueError("target is invalid")
        if payload["feature_family"] not in {
            "spatial_full",
            "neural_compact_v1",
        }:
            raise ValueError("unsupported TabM V2 feature family")
        if weight["kind"] != "generation":
            raise ValueError("the S0/S1 ablation freezes generation weighting")
        if preprocessing["kind"] != "standard":
            raise ValueError("the S0/S1 ablation freezes standard preprocessing")
        if payload["feature_family"] == "spatial_full":
            if preprocessing["append_missing_indicators"] is not True:
                raise ValueError(
                    "the S0/S1 spatial-full ablation freezes all-feature indicators"
                )
            append_missing_indicators = True
            missing_indicator_policy = "fixed_all_features"
            missing_indicator_features: tuple[str, ...] = ()
            missing_indicator_allowlist_source = "spatial_full_v1_contract"
        else:
            if preprocessing["missing_indicator_policy"] != "fixed_allowlist":
                raise ValueError(
                    "neural_compact_v1 requires fixed_allowlist indicators"
                )
            raw_indicator_features = preprocessing["missing_indicator_features"]
            if not isinstance(raw_indicator_features, list) or any(
                not isinstance(feature, str) or not feature
                for feature in raw_indicator_features
            ):
                raise ValueError(
                    "missing_indicator_features must be a list of non-empty strings"
                )
            missing_indicator_features = tuple(raw_indicator_features)
            if len(set(missing_indicator_features)) != len(missing_indicator_features):
                raise ValueError("missing_indicator_features contains duplicates")
            missing_indicator_allowlist_source = str(
                preprocessing["missing_indicator_allowlist_source"]
            )
            if not missing_indicator_allowlist_source:
                raise ValueError("missing indicator allowlist source is required")
            append_missing_indicators = False
            missing_indicator_policy = "fixed_allowlist"
        if model["arch_type"] != "tabm":
            raise ValueError("arch_type must be tabm")
        if selection["policy"] not in SELECTION_POLICIES:
            raise ValueError("unknown epoch selection policy")
        if type(training["seed"]) is not int or training["seed"] < 0:
            raise ValueError("seed must be a non-negative integer")
        if type(training["amp_bfloat16"]) is not bool:
            raise ValueError("amp_bfloat16 must be boolean")
        result = cls(
            schema_version=2,
            run_id=str(payload["run_id"]),
            target=str(payload["target"]),
            fold_id=str(payload["fold_id"]),
            feature_family=str(payload["feature_family"]),
            alpha=_finite_float(weight["alpha"], "alpha"),
            preprocessing_kind=str(preprocessing["kind"]),
            append_missing_indicators=append_missing_indicators,
            missing_indicator_policy=missing_indicator_policy,
            missing_indicator_features=missing_indicator_features,
            missing_indicator_allowlist_source=(missing_indicator_allowlist_source),
            arch_type=str(model["arch_type"]),
            k=_positive_int(model["k"], "k"),
            n_blocks=_positive_int(model["n_blocks"], "n_blocks"),
            d_block=_positive_int(model["d_block"], "d_block"),
            dropout=_finite_float(model["dropout"], "dropout"),
            seed=training["seed"],
            batch_size=_positive_int(training["batch_size"], "batch_size"),
            eval_batch_size=_positive_int(
                training["eval_batch_size"], "eval_batch_size"
            ),
            learning_rate=_finite_float(
                training["learning_rate"],
                "learning_rate",
                minimum=1e-12,
            ),
            weight_decay=_finite_float(training["weight_decay"], "weight_decay"),
            max_epochs=_positive_int(training["max_epochs"], "max_epochs"),
            min_epochs=_positive_int(training["min_epochs"], "min_epochs"),
            patience=_positive_int(training["patience"], "patience"),
            inner_valid_days=_positive_int(
                training["inner_valid_days"], "inner_valid_days"
            ),
            gradient_clip_norm=_finite_float(
                training["gradient_clip_norm"],
                "gradient_clip_norm",
                minimum=1e-12,
            ),
            amp_bfloat16=training["amp_bfloat16"],
            epoch_selection_policy=str(selection["policy"]),
            window_count=_positive_int(selection["window_count"], "window_count"),
            window_valid_days=_positive_int(
                selection["window_valid_days"], "window_valid_days"
            ),
            robust_std_penalty=_finite_float(
                selection["robust_std_penalty"], "robust_std_penalty"
            ),
            primary_tolerance=_finite_float(
                selection["primary_tolerance"], "primary_tolerance"
            ),
            anchor_run_id=str(portfolio["anchor_run_id"]),
            blend_weight=_finite_float(portfolio["blend_weight"], "blend_weight"),
            primary_correction_cap_fraction=_finite_float(
                portfolio["primary_correction_cap_fraction"],
                "primary_correction_cap_fraction",
                minimum=1e-12,
            ),
            shadow_correction_cap_fraction=_finite_float(
                portfolio["shadow_correction_cap_fraction"],
                "shadow_correction_cap_fraction",
                minimum=1e-12,
            ),
            clipping_order=tuple(str(item) for item in portfolio["clipping_order"]),
        )
        if not result.run_id:
            raise ValueError("run_id must be non-empty")
        if result.dropout >= 1.0:
            raise ValueError("dropout must be < 1")
        if result.min_epochs > result.max_epochs:
            raise ValueError("min_epochs cannot exceed max_epochs")
        if result.inner_valid_days != result.window_valid_days:
            raise ValueError(
                "inner_valid_days and window_valid_days must match in the ablation"
            )
        expected_count = (
            1 if result.epoch_selection_policy == "single_window_official" else 3
        )
        if result.window_count != expected_count:
            raise ValueError(
                f"{result.epoch_selection_policy} requires window_count={expected_count}"
            )
        if result.anchor_run_id != "gbdt_weighted_ensemble_v3":
            raise ValueError("the ablation freezes the V3 anchor")
        if result.blend_weight != 0.30:
            raise ValueError("the ablation freezes blend_weight=0.30")
        if result.primary_correction_cap_fraction != 0.08:
            raise ValueError("the ablation freezes primary cap=0.08")
        if result.shadow_correction_cap_fraction != 0.06:
            raise ValueError("the ablation freezes shadow cap=0.06")
        if result.clipping_order != FROZEN_CLIPPING_ORDER:
            raise ValueError("portfolio clipping order is not frozen")
        return result

    def public_payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrequentialWindow:
    window_id: str
    fit_mask: pd.Series
    valid_mask: pd.Series
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp

    def manifest_row(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "fit_start": str(self.fit_start),
            "fit_end": str(self.fit_end),
            "valid_start": str(self.valid_start),
            "valid_end": str(self.valid_end),
            "fit_rows": int(self.fit_mask.sum()),
            "valid_rows": int(self.valid_mask.sum()),
        }


def expanding_prequential_windows(
    timestamps: pd.Series,
    outer_train_mask: pd.Series,
    *,
    outer_train_end: pd.Timestamp,
    window_count: int,
    valid_days: int,
) -> list[PrequentialWindow]:
    if window_count <= 0 or valid_days <= 0:
        raise ValueError("window_count and valid_days must be positive")
    windows: list[PrequentialWindow] = []
    fit_start = timestamps.loc[outer_train_mask].min()
    for index in range(window_count):
        remaining = window_count - index - 1
        valid_end = outer_train_end - pd.Timedelta(days=remaining * valid_days)
        valid_start = valid_end - pd.Timedelta(days=valid_days)
        fit_mask = outer_train_mask & timestamps.lt(valid_start)
        valid_mask = (
            outer_train_mask & timestamps.ge(valid_start) & timestamps.lt(valid_end)
        )
        if not fit_mask.any() or not valid_mask.any():
            raise ValueError(
                f"prequential window {index + 1} produced an empty partition"
            )
        if (fit_mask & valid_mask).any():
            raise ValueError("prequential fit/valid roles overlap")
        if timestamps.loc[fit_mask].max() >= timestamps.loc[valid_mask].min():
            raise ValueError("prequential window violates temporal ordering")
        windows.append(
            PrequentialWindow(
                window_id=f"W{index + 1}",
                fit_mask=fit_mask,
                valid_mask=valid_mask,
                fit_start=pd.Timestamp(fit_start),
                fit_end=valid_start,
                valid_start=valid_start,
                valid_end=valid_end,
            )
        )
    return windows


def aggregate_epoch_selection(
    history: pd.DataFrame,
    *,
    policy: str,
    capacity: float,
    robust_std_penalty: float,
    primary_tolerance: float,
) -> tuple[pd.DataFrame, int]:
    required = {
        "window_id",
        "epoch",
        "valid_official_score",
        "valid_one_minus_nmae",
        "valid_mean_bias_kwh",
        "valid_prediction_volume_kwh",
        "valid_actual_volume_kwh",
    }
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"selection history is missing: {sorted(missing)}")
    if history.empty:
        raise ValueError("selection history is empty")
    window_count = history["window_id"].nunique()
    epoch_counts = history.groupby("epoch")["window_id"].nunique()
    common_epochs = epoch_counts.loc[epoch_counts.eq(window_count)].index
    common = history.loc[history["epoch"].isin(common_epochs)].copy()
    if common.empty:
        raise ValueError("no epoch is available in every prequential window")

    rows: list[dict[str, Any]] = []
    for epoch, values in common.groupby("epoch", sort=True):
        scores = values["valid_official_score"].to_numpy(dtype=np.float64)
        volume_deviation = (
            values["valid_prediction_volume_kwh"] / values["valid_actual_volume_kwh"]
            - 1.0
        ).abs()
        rows.append(
            {
                "epoch": int(epoch),
                "window_count": int(len(values)),
                "mean_official_score": float(scores.mean()),
                "std_official_score": float(scores.std(ddof=0)),
                "robust_official_score": float(
                    scores.mean() - robust_std_penalty * scores.std(ddof=0)
                ),
                "mean_one_minus_nmae": float(values["valid_one_minus_nmae"].mean()),
                "mean_abs_bias_over_capacity": float(
                    (values["valid_mean_bias_kwh"].abs() / capacity).mean()
                ),
                "mean_abs_volume_deviation": float(volume_deviation.mean()),
            }
        )
    aggregate = pd.DataFrame(rows)
    aggregate["within_primary_tolerance"] = False
    aggregate["selected"] = False
    if policy == "single_window_official":
        ordered = aggregate.sort_values(
            ["mean_official_score", "epoch"],
            ascending=[False, True],
            kind="mergesort",
        )
        selected_epoch = int(ordered.iloc[0]["epoch"])
        aggregate.loc[
            aggregate["epoch"].eq(selected_epoch), "within_primary_tolerance"
        ] = True
    elif policy == "prequential_robust":
        maximum = float(aggregate["robust_official_score"].max())
        aggregate["within_primary_tolerance"] = (
            aggregate["robust_official_score"] >= maximum - primary_tolerance
        )
        candidates = aggregate.loc[aggregate["within_primary_tolerance"]].sort_values(
            [
                "mean_one_minus_nmae",
                "mean_abs_bias_over_capacity",
                "mean_abs_volume_deviation",
                "epoch",
            ],
            ascending=[False, True, True, True],
            kind="mergesort",
        )
        selected_epoch = int(candidates.iloc[0]["epoch"])
    else:
        raise ValueError(f"unknown epoch selection policy: {policy}")
    aggregate.loc[aggregate["epoch"].eq(selected_epoch), "selected"] = True
    return aggregate, selected_epoch


def artifact_request_payload_v2() -> dict[str, Any]:
    default = (
        "summary.json",
        "fold_metrics.csv",
        "training_history.csv",
        "epoch_selection.csv",
        "prequential_windows.csv",
        "effective_config.json",
        "feature_schema.csv",
        "feature_blocks.csv",
        "preprocessor.json",
    )
    entries = [
        {
            "path": f"outputs/{name}",
            "kind": "metrics" if name.endswith(".csv") else "other",
            "pull_default": True,
        }
        for name in default
    ]
    entries.extend(
        [
            {
                "path": "outputs/oof_predictions.csv",
                "kind": "row_predictions",
                "pull_default": False,
            },
            {
                "path": "outputs/model.pt",
                "kind": "model",
                "pull_default": False,
            },
            {
                "path": "outputs/preprocessor.npz",
                "kind": "model",
                "pull_default": False,
            },
        ]
    )
    return {"artifacts": entries}


def write_artifact_request_v2(output_dir: Path) -> bool:
    runner_output_dir = os.environ.get("OUTPUT_DIR")
    if runner_output_dir is None:
        return False
    if os.path.abspath(output_dir) != os.path.abspath(runner_output_dir):
        raise ValueError("output_dir must match runner-owned OUTPUT_DIR")
    (output_dir / "artifacts.request.json").write_text(
        json.dumps(artifact_request_payload_v2(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return True


def _run_selection_window(
    *,
    window: PrequentialWindow,
    features: pd.DataFrame,
    labels: pd.DataFrame,
    config: TabMV2Config,
    torch: Any,
    tabm: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    target = config.target
    preprocessor = _fit_numeric_preprocessor(features.loc[window.fit_mask], config)
    x_fit = preprocessor.transform(features.loc[window.fit_mask])
    x_valid = preprocessor.transform(features.loc[window.valid_mask])
    y_fit_kwh = labels.loc[window.fit_mask, target].to_numpy(dtype=np.float64)
    y_valid_kwh = labels.loc[window.valid_mask, target].to_numpy(dtype=np.float64)
    y_fit_cf = y_fit_kwh / CAPACITY_KWH[target]
    label_mean = float(y_fit_cf.mean())
    label_std = float(y_fit_cf.std())
    if not np.isfinite(label_std) or label_std <= 0.0:
        raise ValueError(f"invalid label std in {window.window_id}")
    y_fit_scaled = (y_fit_cf - label_mean) / label_std
    policy = WeightPolicy(kind="generation", alpha=config.alpha)
    fitted_policy = fit_weight_policy(y_fit_kwh, target, policy)
    weights = fitted_policy.transform(y_fit_kwh, target)
    _seed_everything(config.seed, torch)
    _, history, local_best_epoch, local_best_score = _train_model(
        x_fit=x_fit,
        y_fit=y_fit_scaled.astype(np.float32),
        weight_fit=weights.astype(np.float32),
        config=config,
        torch=torch,
        tabm=tabm,
        x_valid=x_valid,
        y_valid_kwh=y_valid_kwh,
        label_mean=label_mean,
        label_std=label_std,
        target=target,
    )
    actual_volume = float(y_valid_kwh.sum())
    enriched: list[dict[str, Any]] = []
    manifest = window.manifest_row()
    for row in history:
        enriched.append(
            {
                **row,
                "window_id": window.window_id,
                "fit_start": manifest["fit_start"],
                "fit_end": manifest["fit_end"],
                "valid_start": manifest["valid_start"],
                "valid_end": manifest["valid_end"],
                "fit_rows": manifest["fit_rows"],
                "valid_rows": manifest["valid_rows"],
                "valid_actual_volume_kwh": actual_volume,
            }
        )
    window_report = {
        **manifest,
        "local_best_epoch": local_best_epoch,
        "local_best_official_score": local_best_score,
        "input_feature_count": len(preprocessor.columns),
        "output_feature_count": preprocessor.output_dim,
        "fit_missing_feature_count": len(
            _nonfinite_feature_names(features.loc[window.fit_mask])
        ),
        "valid_only_missing_feature_count": len(
            set(_nonfinite_feature_names(features.loc[window.valid_mask]))
            - set(_nonfinite_feature_names(features.loc[window.fit_mask]))
        ),
        "preprocessing_schema_hash": canonical_sha256(preprocessor.schema_payload()),
    }
    return enriched, window_report


def _v2_source_hashes(config_path: Path | None) -> dict[str, str]:
    hashes = _source_hashes(None)
    root = Path(__file__).resolve().parent
    hashes["train_tabm_v2.py"] = file_sha256(root / "train_tabm_v2.py")
    if config_path is not None:
        hashes["config"] = file_sha256(config_path.resolve())
    return hashes


def _json_scalar_mapping(row: pd.Series) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in row.items():
        if pd.isna(value):
            result[str(key)] = None
        elif isinstance(value, np.generic):
            result[str(key)] = value.item()
        else:
            result[str(key)] = value
    return result


def _fit_numeric_preprocessor(
    frame: pd.DataFrame, config: TabMV2Config
) -> NumericPreprocessor:
    allowlist = (
        config.missing_indicator_features
        if config.missing_indicator_policy == "fixed_allowlist"
        else None
    )
    return NumericPreprocessor.fit(
        frame,
        append_missing_indicators=config.append_missing_indicators,
        missing_indicator_features=allowlist,
    )


def run(
    config: TabMV2Config,
    data_dir: Path,
    output_dir: Path,
    *,
    config_path: Path | None = None,
) -> dict[str, Any]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import tabm
        import torch
    except ImportError as exc:
        raise RuntimeError("TabM V2 requires torch and tabm") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("TabM V2 requires CUDA")
    _seed_everything(config.seed, torch)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = _prepare_data(config, data_dir)
    labels = prepared["labels"]
    features = prepared["features"]
    target = config.target
    fold = prepared["fold"]
    windows = expanding_prequential_windows(
        labels["forecast_kst_dtm"],
        prepared["outer_train"],
        outer_train_end=fold.train_end,
        window_count=config.window_count,
        valid_days=config.window_valid_days,
    )
    all_history: list[dict[str, Any]] = []
    window_reports: list[dict[str, Any]] = []
    for window in windows:
        history, report = _run_selection_window(
            window=window,
            features=features,
            labels=labels,
            config=config,
            torch=torch,
            tabm=tabm,
        )
        all_history.extend(history)
        window_reports.append(report)
    selection_history = pd.DataFrame(all_history)
    epoch_selection, selected_epoch = aggregate_epoch_selection(
        selection_history,
        policy=config.epoch_selection_policy,
        capacity=float(CAPACITY_KWH[target]),
        robust_std_penalty=config.robust_std_penalty,
        primary_tolerance=config.primary_tolerance,
    )
    selected_row = epoch_selection.loc[epoch_selection["selected"]].iloc[0]
    selected_row_payload = _json_scalar_mapping(selected_row)
    print(
        f"prequential selection complete: policy={config.epoch_selection_policy} "
        f"selected_epoch={selected_epoch} "
        f"robust={selected_row['robust_official_score']:.6f}",
        flush=True,
    )

    outer_preprocessor = _fit_numeric_preprocessor(
        features.loc[prepared["outer_train"]], config
    )
    outer_x_fit = outer_preprocessor.transform(features.loc[prepared["outer_train"]])
    outer_x_valid = outer_preprocessor.transform(features.loc[prepared["outer_valid"]])
    outer_y_fit_kwh = labels.loc[prepared["outer_train"], target].to_numpy(
        dtype=np.float64
    )
    outer_y_valid_kwh = labels.loc[prepared["outer_valid"], target].to_numpy(
        dtype=np.float64
    )
    outer_y_fit_cf = outer_y_fit_kwh / CAPACITY_KWH[target]
    outer_label_mean = float(outer_y_fit_cf.mean())
    outer_label_std = float(outer_y_fit_cf.std())
    if not np.isfinite(outer_label_std) or outer_label_std <= 0.0:
        raise ValueError("outer label standard deviation is invalid")
    outer_y_fit_scaled = (outer_y_fit_cf - outer_label_mean) / outer_label_std
    weight_policy = WeightPolicy(kind="generation", alpha=config.alpha)
    outer_fitted_policy = fit_weight_policy(outer_y_fit_kwh, target, weight_policy)
    outer_weights = outer_fitted_policy.transform(outer_y_fit_kwh, target)
    _seed_everything(config.seed, torch)
    outer_model, outer_history, _, _ = _train_model(
        x_fit=outer_x_fit,
        y_fit=outer_y_fit_scaled.astype(np.float32),
        weight_fit=outer_weights.astype(np.float32),
        label_mean=outer_label_mean,
        label_std=outer_label_std,
        target=target,
        config=config,
        torch=torch,
        tabm=tabm,
        fixed_epochs=selected_epoch,
    )
    outer_tensor = torch.as_tensor(outer_x_valid, dtype=torch.float32, device="cuda")
    amp_enabled = bool(config.amp_bfloat16 and torch.cuda.is_bf16_supported())
    prediction_scaled = _predict(
        outer_model,
        outer_tensor,
        batch_size=config.eval_batch_size,
        amp_enabled=amp_enabled,
        torch=torch,
    )
    prediction_cf = prediction_scaled * outer_label_std + outer_label_mean
    prediction_raw = prediction_cf * CAPACITY_KWH[target]
    prediction = np.clip(prediction_raw, 0.0, CAPACITY_KWH[target])
    metrics = official_group_metrics(target, outer_y_valid_kwh, prediction)

    oof = pd.DataFrame(
        {
            "fold_id": config.fold_id,
            "forecast_kst_dtm": labels.loc[
                prepared["outer_valid"], "forecast_kst_dtm"
            ].to_numpy(),
            "target": target,
            "actual": outer_y_valid_kwh,
            "prediction": prediction,
            "prediction_raw": prediction_raw,
        }
    )
    oof["residual"] = oof["prediction"] - oof["actual"]
    oof["abs_error"] = oof["residual"].abs()
    oof["error_rate"] = oof["abs_error"] / CAPACITY_KWH[target]
    oof["is_official_eval"] = oof["actual"] >= 0.10 * CAPACITY_KWH[target]
    expected_keys = expected_oof_keys(labels)
    expected_keys = expected_keys.loc[
        expected_keys["target"].eq(target) & expected_keys["fold_id"].eq(config.fold_id)
    ].reset_index(drop=True)
    assert_oof_keys(oof, expected_keys)
    oof_key_hash = oof_key_fingerprint(oof)
    expected_oof_key_hash = oof_key_fingerprint(expected_keys)
    if oof_key_hash != expected_oof_key_hash:
        raise ValueError("OOF key fingerprint mismatch")
    oof_prediction_hash = canonical_sha256(
        oof[
            [
                "target",
                "fold_id",
                "forecast_kst_dtm",
                "actual",
                "prediction",
                "prediction_raw",
            ]
        ].to_dict(orient="records")
    )
    oof_path = output_dir / "oof_predictions.csv"
    oof.to_csv(oof_path, index=False)

    outer_history_frame = pd.DataFrame(outer_history)
    outer_history_frame["window_id"] = "OUTER_REFIT"
    combined_history = pd.concat(
        [selection_history, outer_history_frame],
        ignore_index=True,
        sort=False,
    )
    combined_history.to_csv(output_dir / "training_history.csv", index=False)
    epoch_selection.to_csv(output_dir / "epoch_selection.csv", index=False)
    window_frame = pd.DataFrame(window_reports)
    window_frame.to_csv(output_dir / "prequential_windows.csv", index=False)
    fold_metrics = pd.DataFrame(
        [
            {
                "run_id": config.run_id,
                "target": target,
                "fold_id": config.fold_id,
                "selection_policy": config.epoch_selection_policy,
                "selection_window_count": config.window_count,
                "selected_epoch": selected_epoch,
                "train_rows": int(prepared["outer_train"].sum()),
                "valid_rows": int(prepared["outer_valid"].sum()),
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                **metrics,
                **_prediction_diagnostics(target, outer_y_valid_kwh, prediction_raw),
            }
        ]
    )
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.Series(features.columns, name="feature").to_csv(
        output_dir / "feature_schema.csv", index=False
    )
    feature_blocks = feature_family_blocks(
        list(features.columns), config.feature_family
    )
    if list(feature_blocks) != list(features.columns):
        raise ValueError("feature block contract does not match feature schema")
    feature_block_frame = pd.DataFrame(
        {
            "feature": list(feature_blocks),
            "block": list(feature_blocks.values()),
        }
    )
    feature_block_frame.to_csv(output_dir / "feature_blocks.csv", index=False)
    feature_block_counts = {
        str(block): int(count)
        for block, count in feature_block_frame["block"].value_counts().items()
    }
    outer_preprocessor.save(output_dir)

    source_hashes = _v2_source_hashes(config_path)
    feature_schema_hash = canonical_sha256(list(features.columns))
    preprocessing_schema_hash = canonical_sha256(outer_preprocessor.schema_payload())
    reproducibility = {
        "git_commit": _git_commit(),
        "source_id": os.environ.get("SEAWIND_SOURCE_ID", "unavailable"),
        "source_file_sha256": source_hashes,
        "config_sha256": source_hashes.get(
            "config", canonical_sha256(config.public_payload())
        ),
        "feature_schema_hash": feature_schema_hash,
        "preprocessing_schema_hash": preprocessing_schema_hash,
        "preprocessor_npz_sha256": file_sha256(output_dir / "preprocessor.npz"),
        "oof_key_fingerprint": oof_key_hash,
        "expected_oof_key_fingerprint": expected_oof_key_hash,
        "oof_prediction_sha256": oof_prediction_hash,
        "oof_file_sha256": file_sha256(oof_path),
    }
    effective_config = {
        **config.public_payload(),
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hash": feature_schema_hash,
        "feature_block_counts": feature_block_counts,
        "window_manifest": window_reports,
        "selected_epoch": selected_epoch,
        "selection_row": selected_row_payload,
        "reproducibility": reproducibility,
    }
    (output_dir / "effective_config.json").write_text(
        json.dumps(effective_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    torch.save(
        {
            "model_state_dict": _torch_state_to_cpu(outer_model),
            "model": {
                "n_num_features": outer_preprocessor.output_dim,
                "d_out": 1,
                "arch_type": config.arch_type,
                "k": config.k,
                "n_blocks": config.n_blocks,
                "d_block": config.d_block,
                "dropout": config.dropout,
            },
            "target": target,
            "fold_id": config.fold_id,
            "selection_policy": config.epoch_selection_policy,
            "selected_epoch": selected_epoch,
            "label_mean": outer_label_mean,
            "label_std": outer_label_std,
            "feature_schema_hash": feature_schema_hash,
            "preprocessing_schema_hash": preprocessing_schema_hash,
            "oof_prediction_sha256": oof_prediction_hash,
        },
        output_dir / "model.pt",
    )
    cuda_properties = torch.cuda.get_device_properties(0)
    summary = {
        "run_id": config.run_id,
        "status": "V2_EXPERIMENT_COMPLETE_NO_SUBMISSION",
        "created_at_utc": _utc_now(),
        "target": target,
        "fold_id": config.fold_id,
        "epoch_selection_policy": config.epoch_selection_policy,
        "window_count": config.window_count,
        "selected_epoch": selected_epoch,
        "selection_row": selected_row_payload,
        "metrics": metrics,
        "portfolio_contract": {
            "anchor_run_id": config.anchor_run_id,
            "blend_weight": config.blend_weight,
            "primary_correction_cap_fraction": (config.primary_correction_cap_fraction),
            "shadow_correction_cap_fraction": (config.shadow_correction_cap_fraction),
            "clipping_order": list(config.clipping_order),
            "evaluation_location": "post_pull_zero_fit_evaluator",
        },
        "window_manifest": window_reports,
        "feature_contract": {
            "feature_family": config.feature_family,
            "selected_feature_count": len(features.columns),
            "feature_block_counts": feature_block_counts,
            "missing_indicator_policy": config.missing_indicator_policy,
            "missing_indicator_count": len(
                outer_preprocessor.missing_indicator_indices
            ),
            "missing_indicator_allowlist_source": (
                config.missing_indicator_allowlist_source
            ),
            "output_feature_count": outer_preprocessor.output_dim,
        },
        "feature_schema_hash": feature_schema_hash,
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "software_versions": _software_versions(torch, tabm),
        "gpu": {
            "name": cuda_properties.name,
            "total_memory_bytes": cuda_properties.total_memory,
            "amp_bfloat16": amp_enabled,
            "driver_version": _cuda_driver_version(),
            "cudnn_version": torch.backends.cudnn.version(),
        },
        "reproducibility": reproducibility,
        "submission_created": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_artifact_request_v2(output_dir)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def prepare_only(config: TabMV2Config, data_dir: Path) -> dict[str, Any]:
    prepared = _prepare_data(config, data_dir)
    windows = expanding_prequential_windows(
        prepared["labels"]["forecast_kst_dtm"],
        prepared["outer_train"],
        outer_train_end=prepared["fold"].train_end,
        window_count=config.window_count,
        valid_days=config.window_valid_days,
    )
    feature_blocks = feature_family_blocks(
        list(prepared["features"].columns), config.feature_family
    )
    summary = {
        "run_id": config.run_id,
        "target": config.target,
        "fold_id": config.fold_id,
        "selection_policy": config.epoch_selection_policy,
        "feature_count": prepared["features"].shape[1],
        "feature_block_counts": pd.Series(feature_blocks.values())
        .value_counts()
        .to_dict(),
        "missing_indicator_policy": config.missing_indicator_policy,
        "missing_indicator_features": list(config.missing_indicator_features),
        "missing_indicator_allowlist_source": (
            config.missing_indicator_allowlist_source
        ),
        "outer_train_rows": int(prepared["outer_train"].sum()),
        "outer_valid_rows": int(prepared["outer_valid"].sum()),
        "windows": [window.manifest_row() for window in windows],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen TabM V2 epoch-selection ablation."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "reports/artifacts/tabm_v2")),
    )
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TabMV2Config.from_path(args.config)
    if args.prepare_only:
        prepare_only(config, args.data_dir)
        return
    run(config, args.data_dir, args.output_dir, config_path=args.config)


if __name__ == "__main__":
    main()
