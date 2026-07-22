from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from feature_selection_gbdt import select_feature_frame
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, build_feature_bundle
from train_tabm_v1 import (
    NumericPreprocessor,
    SmokeConfig,
    _all_nonfinite_feature_names,
    _assert_label_feature_alignment,
    _cuda_driver_version,
    _git_commit,
    _numeric_values,
    _predict,
    _seed_everything,
    _software_versions,
    _source_hashes,
    _torch_state_to_cpu,
    _train_model,
    _utc_now,
    canonical_sha256,
    file_sha256,
    inner_temporal_masks,
)
from weights_gbdt_v3 import WeightPolicy, fit_weight_policy


TARGET = "kpx_group_1"
FINAL_REFIT_FOLD_ID = "FULL_REFIT"


def _prepare_final_data(config: SmokeConfig, data_dir: Path) -> dict[str, Any]:
    if config.target != TARGET:
        raise ValueError(f"submission fit is frozen to target={TARGET}")
    if config.fold_id != FINAL_REFIT_FOLD_ID:
        raise ValueError(f"submission fit requires fold_id={FINAL_REFIT_FOLD_ID}")
    bundle = build_feature_bundle(data_dir=data_dir)
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    train_full = bundle.x_train[config.target]
    test_full = bundle.x_test[config.target]
    _assert_label_feature_alignment(labels, train_full)
    if tuple(train_full.columns) != tuple(test_full.columns):
        raise ValueError("train/test feature schemas differ")
    if len(test_full) != len(bundle.base.test_df):
        raise ValueError("test feature row count differs from test base frame")
    if not test_full.index.equals(bundle.base.test_df.index):
        raise ValueError("test feature index differs from test base frame")

    timestamps = labels["forecast_kst_dtm"]
    if not timestamps.is_monotonic_increasing or timestamps.duplicated().any():
        raise ValueError("training timestamps must be sorted and unique")
    full_train = labels[config.target].notna()
    if not full_train.any():
        raise ValueError("target has no labeled full-train rows")

    train_selected = select_feature_frame(train_full, config.feature_family).copy()
    test_selected = select_feature_frame(test_full, config.feature_family).copy()
    if tuple(train_selected.columns) != tuple(test_selected.columns):
        raise ValueError("selected train/test feature schemas differ")
    _numeric_values(train_selected)
    _numeric_values(test_selected)
    dropped = _all_nonfinite_feature_names(train_selected.loc[full_train])
    train_features = train_selected.drop(columns=dropped).copy()
    test_features = test_selected.drop(columns=dropped).copy()
    if train_features.empty:
        raise ValueError("all selected features are non-finite in full train")
    if _all_nonfinite_feature_names(train_features.loc[full_train]):
        raise ValueError("full-train feature schema still contains all-nonfinite columns")

    train_end_exclusive = (
        pd.Timestamp(timestamps.loc[full_train].max()) + pd.Timedelta(hours=1)
    )
    inner_fit, inner_valid, inner_boundary = inner_temporal_masks(
        timestamps,
        full_train,
        outer_train_end=train_end_exclusive,
        inner_valid_days=config.inner_valid_days,
    )
    if timestamps.loc[inner_fit].max() >= timestamps.loc[inner_valid].min():
        raise ValueError("final epoch-selection split violates temporal ordering")
    test_keys = bundle.base.test_df[["forecast_id", "forecast_kst_dtm"]].copy()
    test_keys["forecast_kst_dtm"] = pd.to_datetime(test_keys["forecast_kst_dtm"])
    if test_keys["forecast_id"].duplicated().any():
        raise ValueError("test forecast_id contains duplicates")
    return {
        "bundle": bundle,
        "labels": labels,
        "train_features": train_features,
        "test_features": test_features,
        "inner_fit": inner_fit,
        "inner_valid": inner_valid,
        "full_train": full_train,
        "inner_boundary": inner_boundary,
        "train_end_exclusive": train_end_exclusive,
        "test_keys": test_keys,
        "dropped_all_nonfinite_features": dropped,
    }


def _artifact_request() -> dict[str, Any]:
    return {
        "artifacts": [
            {
                "path": "outputs/summary.json",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/effective_config.json",
                "kind": "metadata",
                "pull_default": True,
            },
            {
                "path": "outputs/training_history.csv",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/tabm_test_predictions.csv",
                "kind": "row_predictions",
                "pull_default": True,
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
    }


def run_final_fit(
    config: SmokeConfig,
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
        raise RuntimeError("TabM final fit requires torch and tabm") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("TabM final fit requires CUDA")

    _seed_everything(config.seed, torch)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = _prepare_final_data(config, data_dir)
    labels = prepared["labels"]
    train_features = prepared["train_features"]
    test_features = prepared["test_features"]
    target = config.target
    capacity = float(CAPACITY_KWH[target])

    inner_preprocessor = NumericPreprocessor.fit(
        train_features.loc[prepared["inner_fit"]],
        append_missing_indicators=config.append_missing_indicators,
    )
    inner_x_fit = inner_preprocessor.transform(
        train_features.loc[prepared["inner_fit"]]
    )
    inner_x_valid = inner_preprocessor.transform(
        train_features.loc[prepared["inner_valid"]]
    )
    inner_y_fit_kwh = labels.loc[prepared["inner_fit"], target].to_numpy(
        dtype=np.float64
    )
    inner_y_valid_kwh = labels.loc[prepared["inner_valid"], target].to_numpy(
        dtype=np.float64
    )
    inner_y_fit_cf = inner_y_fit_kwh / capacity
    inner_label_mean = float(inner_y_fit_cf.mean())
    inner_label_std = float(inner_y_fit_cf.std())
    if not np.isfinite(inner_label_std) or inner_label_std <= 0.0:
        raise ValueError("inner label standard deviation is invalid")
    inner_y_fit_scaled = (inner_y_fit_cf - inner_label_mean) / inner_label_std
    policy = WeightPolicy(kind="generation", alpha=config.alpha)
    inner_fitted_policy = fit_weight_policy(inner_y_fit_kwh, target, policy)
    inner_weights = inner_fitted_policy.transform(inner_y_fit_kwh, target)
    _, inner_history, selected_epoch, selected_score = _train_model(
        x_fit=inner_x_fit,
        y_fit=inner_y_fit_scaled.astype(np.float32),
        weight_fit=inner_weights.astype(np.float32),
        config=config,
        torch=torch,
        tabm=tabm,
        x_valid=inner_x_valid,
        y_valid_kwh=inner_y_valid_kwh,
        label_mean=inner_label_mean,
        label_std=inner_label_std,
        target=target,
    )
    if selected_epoch <= 0 or selected_score is None:
        raise ValueError("final epoch-selection window did not select an epoch")
    print(
        f"final epoch selection complete: epoch={selected_epoch} "
        f"official_score={selected_score:.6f}",
        flush=True,
    )

    final_train_features = train_features.loc[prepared["full_train"]]
    final_preprocessor = NumericPreprocessor.fit(
        final_train_features,
        append_missing_indicators=config.append_missing_indicators,
    )
    final_x_fit = final_preprocessor.transform(final_train_features)
    final_x_test = final_preprocessor.transform(test_features)
    final_y_fit_kwh = labels.loc[prepared["full_train"], target].to_numpy(
        dtype=np.float64
    )
    final_y_fit_cf = final_y_fit_kwh / capacity
    final_label_mean = float(final_y_fit_cf.mean())
    final_label_std = float(final_y_fit_cf.std())
    if not np.isfinite(final_label_std) or final_label_std <= 0.0:
        raise ValueError("final label standard deviation is invalid")
    final_y_fit_scaled = (final_y_fit_cf - final_label_mean) / final_label_std
    final_fitted_policy = fit_weight_policy(final_y_fit_kwh, target, policy)
    final_weights = final_fitted_policy.transform(final_y_fit_kwh, target)
    _seed_everything(config.seed, torch)
    model, final_history, _, _ = _train_model(
        x_fit=final_x_fit,
        y_fit=final_y_fit_scaled.astype(np.float32),
        weight_fit=final_weights.astype(np.float32),
        config=config,
        torch=torch,
        tabm=tabm,
        label_mean=final_label_mean,
        label_std=final_label_std,
        target=target,
        fixed_epochs=selected_epoch,
    )
    test_tensor = torch.as_tensor(final_x_test, dtype=torch.float32, device="cuda")
    amp_enabled = bool(config.amp_bfloat16 and torch.cuda.is_bf16_supported())
    prediction_scaled = _predict(
        model,
        test_tensor,
        batch_size=config.eval_batch_size,
        amp_enabled=amp_enabled,
        torch=torch,
    )
    prediction_raw = (prediction_scaled * final_label_std + final_label_mean) * capacity
    prediction = np.clip(prediction_raw, 0.0, capacity)
    if len(prediction) != len(prepared["test_keys"]):
        raise ValueError("test prediction row count mismatch")
    if not np.isfinite(prediction).all():
        raise ValueError("test predictions contain non-finite values")

    test_predictions = prepared["test_keys"].copy()
    test_predictions["target"] = target
    test_predictions["prediction_raw"] = prediction_raw
    test_predictions["prediction"] = prediction
    prediction_path = output_dir / "tabm_test_predictions.csv"
    test_predictions.to_csv(prediction_path, index=False)
    history = pd.DataFrame([*inner_history, *final_history])
    history.to_csv(output_dir / "training_history.csv", index=False)
    final_preprocessor.save(output_dir)

    feature_schema_hash = canonical_sha256(list(train_features.columns))
    preprocessing_schema_hash = canonical_sha256(final_preprocessor.schema_payload())
    source_hashes = _source_hashes(config_path)
    source_hashes["train_tabm_submission.py"] = file_sha256(
        Path(__file__).resolve()
    )
    effective_config = {
        **config.public_payload(),
        "final_epoch_policy": "latest_60_day_official_score",
        "selected_epoch": selected_epoch,
        "selected_inner_official_score": selected_score,
        "inner_valid_start": str(prepared["inner_boundary"]),
        "full_train_end_exclusive": str(prepared["train_end_exclusive"]),
        "feature_schema_hash": feature_schema_hash,
        "preprocessing_schema_hash": preprocessing_schema_hash,
        "dropped_all_nonfinite_features": prepared[
            "dropped_all_nonfinite_features"
        ],
        "source_file_sha256": source_hashes,
        "git_commit": _git_commit(),
    }
    (output_dir / "effective_config.json").write_text(
        json.dumps(effective_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    torch.save(
        {
            "model_state_dict": _torch_state_to_cpu(model),
            "model": {
                "n_num_features": final_preprocessor.output_dim,
                "d_out": 1,
                "arch_type": config.arch_type,
                "k": config.k,
                "n_blocks": config.n_blocks,
                "d_block": config.d_block,
                "dropout": config.dropout,
            },
            "target": target,
            "fold_id": FINAL_REFIT_FOLD_ID,
            "selected_epoch": selected_epoch,
            "label_mean": final_label_mean,
            "label_std": final_label_std,
            "feature_schema_hash": feature_schema_hash,
            "preprocessing_schema_hash": preprocessing_schema_hash,
            "test_prediction_file_sha256": file_sha256(prediction_path),
        },
        output_dir / "model.pt",
    )
    cuda_properties = torch.cuda.get_device_properties(0)
    summary = {
        "run_id": config.run_id,
        "status": "FULL_REFIT_TEST_PREDICTION_COMPLETE",
        "created_at_utc": _utc_now(),
        "target": target,
        "seed": config.seed,
        "alpha": config.alpha,
        "feature_family": config.feature_family,
        "selected_epoch": selected_epoch,
        "selected_inner_official_score": selected_score,
        "inner_fit_rows": int(prepared["inner_fit"].sum()),
        "inner_valid_rows": int(prepared["inner_valid"].sum()),
        "full_train_rows": int(prepared["full_train"].sum()),
        "excluded_missing_label_rows": int((~prepared["full_train"]).sum()),
        "test_rows": len(test_predictions),
        "test_prediction_min": float(prediction.min()),
        "test_prediction_max": float(prediction.max()),
        "test_prediction_mean": float(prediction.mean()),
        "test_prediction_volume_kwh": float(prediction.sum()),
        "test_prediction_file_sha256": file_sha256(prediction_path),
        "feature_schema_hash": feature_schema_hash,
        "preprocessing_schema_hash": preprocessing_schema_hash,
        "software_versions": _software_versions(torch, tabm),
        "gpu": {
            "name": cuda_properties.name,
            "total_memory_bytes": cuda_properties.total_memory,
            "amp_bfloat16": amp_enabled,
            "driver_version": _cuda_driver_version(),
            "cudnn_version": torch.backends.cudnn.version(),
        },
        "portfolio_contract": {
            "anchor": "gbdt_weighted_ensemble_v3",
            "target_scope": [target],
            "blend_weight": 0.30,
            "correction_cap_fraction": 0.08,
            "clipping_order": [
                "capacity_clipped_tabm_prediction",
                "tabm_minus_v3_delta",
                "symmetric_capacity_fraction_delta_clip",
                "blend_weight_multiplication",
                "final_capacity_clip",
            ],
        },
        "submission_created": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    runner_output_dir = os.environ.get("OUTPUT_DIR")
    if runner_output_dir is not None:
        if os.path.abspath(output_dir) != os.path.abspath(runner_output_dir):
            raise ValueError("output_dir must match runner-owned OUTPUT_DIR")
        (output_dir / "artifacts.request.json").write_text(
            json.dumps(_artifact_request(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the frozen G1 TabM candidate on all train rows and predict test."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tabm_g1_submission_fit.json"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "reports/artifacts/tabm_g1_refit")),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SmokeConfig.from_path(args.config)
    run_final_fit(config, args.data_dir, args.output_dir, config_path=args.config)


if __name__ == "__main__":
    main()
