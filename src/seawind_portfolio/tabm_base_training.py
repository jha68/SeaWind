"""Deterministic, label-embargoed TabM stage training for Cycle 5."""

from __future__ import annotations

import json
import math
import os
import platform
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from train_tabm_v1 import NumericPreprocessor
from validation_gbdt_v2 import official_group_metrics

from .hashing import (
    ColumnSchema,
    TableSchema,
    canonical_content_hash,
    file_sha256,
)
from .jsonio import canonical_json_bytes
from .predictions import build_base_prediction
from .tabm_base_contract import TabMBaseConfig

FORBIDDEN_TRAINING_CONTEXT_COLUMNS = frozenset(
    {
        "actual",
        "actual_cf",
        "is_official",
        "residual",
        "abs_error",
        "error_rate",
    }
)

TABM_STAGE_PREDICTION_SCHEMA = TableSchema(
    schema_id="LOCAL_TABM_BASE_STAGE_PREDICTION_V1",
    key_columns=(
        "protocol_id",
        "target",
        "fold_id",
        "forecast_kst_dtm",
    ),
    columns=(
        ColumnSchema("protocol_id", "string"),
        ColumnSchema("target", "string"),
        ColumnSchema("fold_id", "string"),
        ColumnSchema("forecast_kst_dtm", "timestamp_kst"),
        ColumnSchema("model_raw_prediction", "float64"),
        ColumnSchema("preclip_prediction", "float64"),
        ColumnSchema("final_prediction", "float64"),
        ColumnSchema("clipping_delta", "float64"),
        ColumnSchema("fallback_reason", "string"),
    ),
)


@dataclass(frozen=True)
class TabMStageRequest:
    config: TabMBaseConfig
    stage_id: str
    protocol_id: str
    fold_id: str
    cutoff: pd.Timestamp
    feature_context: pd.DataFrame
    authorized_labels: pd.DataFrame
    prediction_context: pd.DataFrame
    feature_schema_hash: str
    label_access_manifest_hash: str
    production: bool
    output_dir: Path | None = None


@dataclass(frozen=True)
class TabMStageResult:
    prediction: pd.DataFrame
    training_history: pd.DataFrame
    selected_effective_epochs: int
    manifest: dict[str, Any]


def _kst(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.dt.tz is None:
        return timestamps.dt.tz_localize("Asia/Seoul")
    return timestamps.dt.tz_convert("Asia/Seoul")


def _kst_timestamp(value: pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Seoul")
    return timestamp.tz_convert("Asia/Seoul")


def _feature_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    forbidden = sorted(
        FORBIDDEN_TRAINING_CONTEXT_COLUMNS.intersection(frame.columns)
    )
    if forbidden:
        raise ValueError(f"feature context contains labels: {forbidden}")
    if "forecast_kst_dtm" not in frame:
        raise ValueError("feature context lacks forecast_kst_dtm")
    columns = tuple(
        str(column)
        for column in frame.columns
        if column != "forecast_kst_dtm"
    )
    if not columns:
        raise ValueError("feature context has no model features")
    non_numeric = [
        column
        for column in columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(f"feature context has non-numeric values: {non_numeric}")
    return columns


def _validate_production_runtime(config: TabMBaseConfig, torch: Any) -> None:
    if config.execution_backend != "BARAM_GPU_RUNNER":
        raise RuntimeError("production training requires BARAM_GPU_RUNNER")
    if config.device != "cuda":
        raise RuntimeError("production training requires logical cuda")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != str(config.gpu_id):
        raise RuntimeError(
            f"production runtime must expose physical GPU {config.gpu_id}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("BARAM CUDA runtime is unavailable")


def _configure_execution(
    config: TabMBaseConfig,
    *,
    production: bool,
    torch: Any,
) -> Any:
    if production:
        _validate_production_runtime(config, torch)
    elif config.device not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported test device: {config.device}")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA device is unavailable")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config.seeds[0])
    np.random.seed(config.seeds[0])
    torch.manual_seed(config.seeds[0])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seeds[0])
    torch.set_num_threads(config.torch_num_threads)
    torch.use_deterministic_algorithms(config.deterministic_algorithms)
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    return torch.device(config.device)


def _seed_model(config: TabMBaseConfig, torch: Any) -> None:
    seed = int(config.seeds[0])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_scaled(
    model: Any,
    values: np.ndarray,
    *,
    device: Any,
    batch_size: int,
    amp_enabled: bool,
    torch: Any,
) -> np.ndarray:
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
    predictions: list[Any] = []
    device_type = str(device).split(":", maxsplit=1)[0]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size]
            with torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                members = model(batch).squeeze(-1)
            predictions.append(members.float().mean(dim=1).cpu())
    result = torch.cat(predictions).numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("TabM prediction contains non-finite values")
    return result


def _fit_model(
    *,
    x_fit: np.ndarray,
    y_fit_scaled: np.ndarray,
    weights: np.ndarray,
    config: TabMBaseConfig,
    device: Any,
    torch: Any,
    tabm: Any,
    label_mean: float,
    label_std: float,
    target: str,
    x_valid: np.ndarray | None,
    y_valid_cf: np.ndarray | None,
    fixed_epochs: int | None,
) -> tuple[Any, list[dict[str, Any]], int, float | None]:
    _seed_model(config, torch)
    model = tabm.TabM.make(
        n_num_features=x_fit.shape[1],
        cat_cardinalities=None,
        d_out=1,
        arch_type="tabm",
        k=config.k,
        n_blocks=config.n_blocks,
        d_block=config.d_block,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    x_tensor = torch.as_tensor(x_fit, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(
        y_fit_scaled, dtype=torch.float32, device=device
    )
    weight_tensor = torch.as_tensor(
        weights, dtype=torch.float32, device=device
    )
    amp_enabled = bool(
        config.mixed_precision
        and str(device).startswith("cuda")
        and torch.cuda.is_bf16_supported()
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seeds[0])
    max_epochs = int(fixed_epochs or config.max_epochs)
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    best_epoch = 0
    best_score = -math.inf
    remaining_patience = config.patience
    history: list[dict[str, Any]] = []
    device_type = str(device).split(":", maxsplit=1)[0]

    for epoch in range(1, max_epochs + 1):
        model.train()
        permutation = torch.randperm(
            len(x_tensor), generator=generator, device=device
        )
        weighted_loss_sum = 0.0
        weight_sum = 0.0
        for indices in permutation.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                prediction = model(x_tensor[indices]).squeeze(-1)
                absolute_error = (
                    prediction - y_tensor[indices, None]
                ).abs()
                batch_weights = weight_tensor[indices, None]
                loss = (absolute_error * batch_weights).sum() / (
                    batch_weights.sum() * prediction.shape[1]
                )
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(
                    f"non-finite TabM loss at epoch {epoch}"
                )
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip_norm
            )
            if not bool(torch.isfinite(gradient_norm).item()):
                raise FloatingPointError(
                    f"non-finite TabM gradient at epoch {epoch}"
                )
            optimizer.step()
            batch_weight = float(weight_tensor[indices].sum().item())
            weighted_loss_sum += float(loss.detach().item()) * batch_weight
            weight_sum += batch_weight

        row: dict[str, Any] = {
            "stage": "refit" if fixed_epochs is not None else "inner_select",
            "epoch": epoch,
            "weighted_train_mae_scaled": weighted_loss_sum / weight_sum,
            "valid_official_score": None,
            "selected": False,
        }
        if x_valid is not None and y_valid_cf is not None:
            scaled = _predict_scaled(
                model,
                x_valid,
                device=device,
                batch_size=config.eval_batch_size,
                amp_enabled=amp_enabled,
                torch=torch,
            )
            prediction_kwh = np.clip(
                (scaled * label_std + label_mean)
                * CAPACITY_KWH[target],
                0.0,
                CAPACITY_KWH[target],
            )
            actual_kwh = y_valid_cf * CAPACITY_KWH[target]
            score = float(
                official_group_metrics(
                    target, actual_kwh, prediction_kwh
                )["official_score"]
            )
            row["valid_official_score"] = score
            if score > best_score + 1e-12:
                best_score = score
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                remaining_patience = config.patience
                row["selected"] = True
            else:
                remaining_patience -= 1
        else:
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        history.append(row)
        if (
            fixed_epochs is None
            and epoch >= config.min_epochs
            and remaining_patience <= 0
        ):
            break

    model.load_state_dict(best_state)
    return (
        model,
        history,
        best_epoch,
        None if best_score == -math.inf else best_score,
    )


def _fit_arrays(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    config: TabMBaseConfig,
) -> tuple[
    NumericPreprocessor,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
]:
    features = frame.loc[:, feature_columns]
    preprocessor = NumericPreprocessor.fit(
        features,
        append_missing_indicators=False,
        missing_indicator_features=config.missing_indicator_features,
    )
    values = preprocessor.transform(features)
    labels = frame["actual_cf"].to_numpy(dtype=np.float64)
    if not np.isfinite(labels).all():
        raise ValueError("authorized labels contain non-finite values")
    label_mean = float(labels.mean())
    label_std = float(labels.std(ddof=0))
    if not np.isfinite(label_std) or label_std < 1e-8:
        label_std = 1.0
    scaled_labels = ((labels - label_mean) / label_std).astype(np.float32)
    raw_weights = 1.0 + config.alpha * np.clip(labels, 0.0, 1.0)
    weights = (raw_weights / raw_weights.mean()).astype(np.float32)
    return (
        preprocessor,
        values,
        scaled_labels,
        weights,
        label_mean,
        label_std,
    )


def _join_training_rows(
    feature_context: pd.DataFrame,
    authorized_labels: pd.DataFrame,
    *,
    target: str,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    required = {
        "target",
        "forecast_kst_dtm",
        "actual_cf",
        "is_official",
    }
    missing = sorted(required - set(authorized_labels.columns))
    if missing:
        raise ValueError(f"authorized labels missing columns: {missing}")
    labels = authorized_labels.loc[
        authorized_labels["target"].astype(str).eq(target)
    ].copy()
    labels["forecast_kst_dtm"] = _kst(labels["forecast_kst_dtm"])
    if labels.empty or labels["forecast_kst_dtm"].ge(cutoff).any():
        raise ValueError("authorized labels are not strictly prior to cutoff")
    if labels["forecast_kst_dtm"].duplicated().any():
        raise ValueError("authorized labels contain duplicate row keys")
    features = feature_context.copy()
    features["forecast_kst_dtm"] = _kst(features["forecast_kst_dtm"])
    if features["forecast_kst_dtm"].duplicated().any():
        raise ValueError("feature context contains duplicate row keys")
    joined = labels.merge(
        features,
        on="forecast_kst_dtm",
        how="left",
        validate="one_to_one",
    )
    if len(joined) != len(labels):
        raise ValueError("authorized label/feature join lost rows")
    return joined.sort_values("forecast_kst_dtm", ignore_index=True)


def _prediction_frame(
    request: TabMStageRequest,
    feature_columns: tuple[str, ...],
    preprocessor: NumericPreprocessor,
    model: Any,
    *,
    label_mean: float,
    label_std: float,
    device: Any,
    torch: Any,
) -> pd.DataFrame:
    context = request.prediction_context.copy()
    required = {"forecast_kst_dtm", "capacity"}
    missing = sorted(required - set(context.columns))
    if missing:
        raise ValueError(f"prediction context missing columns: {missing}")
    forbidden = sorted(
        FORBIDDEN_TRAINING_CONTEXT_COLUMNS.intersection(context.columns)
    )
    if forbidden:
        raise ValueError(f"prediction context contains labels: {forbidden}")
    context["forecast_kst_dtm"] = _kst(context["forecast_kst_dtm"])
    features = request.feature_context.copy()
    features["forecast_kst_dtm"] = _kst(features["forecast_kst_dtm"])
    merged = context.merge(
        features.loc[:, ("forecast_kst_dtm", *feature_columns)],
        on="forecast_kst_dtm",
        how="left",
        validate="one_to_one",
    )
    if len(merged) != len(context):
        raise ValueError("prediction feature join lost rows")
    values = preprocessor.transform(merged.loc[:, feature_columns])
    scaled = _predict_scaled(
        model,
        values,
        device=device,
        batch_size=request.config.eval_batch_size,
        amp_enabled=bool(
            request.config.mixed_precision
            and str(device).startswith("cuda")
            and torch.cuda.is_bf16_supported()
        ),
        torch=torch,
    )
    raw_kwh = (
        scaled * label_std + label_mean
    ) * merged["capacity"].to_numpy(dtype=np.float64)
    base = pd.DataFrame(
        {
            "protocol_id": request.protocol_id,
            "target": request.config.target_scope[0],
            "fold_id": request.fold_id,
            "forecast_kst_dtm": merged["forecast_kst_dtm"],
            "model_raw_prediction": raw_kwh,
            "capacity": merged["capacity"].to_numpy(dtype=np.float64),
        }
    )
    prediction = build_base_prediction(base)
    prediction["fallback_reason"] = "NONE"
    return prediction.loc[:, TABM_STAGE_PREDICTION_SCHEMA.column_names]


def _environment_manifest(torch: Any, tabm: Any) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "tabm": str(tabm.__version__),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _persist_result(
    result: TabMStageResult,
    *,
    output_dir: Path,
    model: Any,
    preprocessor: NumericPreprocessor,
    torch: Any,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.parquet"
    history_path = output_dir / "training_history.csv"
    summary_path = output_dir / "summary.json"
    model_path = output_dir / "model.pt"
    result.prediction.to_parquet(prediction_path, index=False)
    result.training_history.to_csv(history_path, index=False)
    preprocessor.save(output_dir)
    torch.save(
        {
            "state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "manifest": result.manifest,
        },
        model_path,
    )
    files = {
        "predictions.parquet": file_sha256(prediction_path),
        "training_history.csv": file_sha256(history_path),
        "preprocessor.json": file_sha256(output_dir / "preprocessor.json"),
        "preprocessor.npz": file_sha256(output_dir / "preprocessor.npz"),
        "model.pt": file_sha256(model_path),
    }
    summary = {**result.manifest, "files": files}
    summary_path.write_bytes(canonical_json_bytes(summary))
    files["summary.json"] = file_sha256(summary_path)
    request = {
        "artifacts": [
            {
                "path": "outputs/summary.json",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/training_history.csv",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/preprocessor.json",
                "kind": "other",
                "pull_default": True,
            },
            {
                "path": "outputs/predictions.parquet",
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
    }
    (output_dir / "artifacts.request.json").write_bytes(
        canonical_json_bytes(request)
    )
    return files


def train_tabm_stage(request: TabMStageRequest) -> TabMStageResult:
    """Select an epoch on prior labels, refit, and emit label-free predictions."""

    try:
        import tabm
        import torch
    except ImportError as exc:  # pragma: no cover - environment contract
        raise RuntimeError("TabM stage requires torch and tabm") from exc

    config = request.config
    if len(config.seeds) != 1 or config.seeds[0] != 42:
        raise ValueError("Cycle 5 TabM stage requires deterministic seed 42")
    cutoff = _kst_timestamp(request.cutoff)
    device = _configure_execution(
        config, production=request.production, torch=torch
    )
    feature_context = request.feature_context.copy()
    feature_context["forecast_kst_dtm"] = _kst(
        feature_context["forecast_kst_dtm"]
    )
    feature_columns = _feature_columns(feature_context)
    if len(feature_columns) != config.expected_value_features:
        raise ValueError(
            f"model feature count mismatch: {len(feature_columns)} "
            f"!= {config.expected_value_features}"
        )
    unknown_indicators = sorted(
        set(config.missing_indicator_features) - set(feature_columns)
    )
    if unknown_indicators:
        raise ValueError(
            f"missing-indicator features absent: {unknown_indicators}"
        )
    training = _join_training_rows(
        feature_context,
        request.authorized_labels,
        target=config.target_scope[0],
        cutoff=cutoff,
    )
    inner_boundary = cutoff - pd.Timedelta(days=config.inner_valid_days)
    inner_fit = training["forecast_kst_dtm"].lt(inner_boundary)
    inner_valid = training["forecast_kst_dtm"].ge(inner_boundary)
    if not inner_fit.any() or not inner_valid.any():
        raise ValueError("inner temporal split contains an empty partition")
    if (
        training.loc[inner_fit, "forecast_kst_dtm"].max()
        >= training.loc[inner_valid, "forecast_kst_dtm"].min()
    ):
        raise ValueError("inner temporal split violates chronology")

    (
        selector_preprocessor,
        x_fit,
        y_fit,
        fit_weights,
        fit_mean,
        fit_std,
    ) = _fit_arrays(training.loc[inner_fit], feature_columns, config)
    x_valid = selector_preprocessor.transform(
        training.loc[inner_valid, feature_columns]
    )
    y_valid_cf = training.loc[inner_valid, "actual_cf"].to_numpy(
        dtype=np.float64
    )
    _, selection_history, selected_epochs, best_inner_score = _fit_model(
        x_fit=x_fit,
        y_fit_scaled=y_fit,
        weights=fit_weights,
        config=config,
        device=device,
        torch=torch,
        tabm=tabm,
        label_mean=fit_mean,
        label_std=fit_std,
        target=config.target_scope[0],
        x_valid=x_valid,
        y_valid_cf=y_valid_cf,
        fixed_epochs=None,
    )
    if selected_epochs < 1:
        raise RuntimeError("TabM epoch selection produced no usable epoch")

    (
        refit_preprocessor,
        x_refit,
        y_refit,
        refit_weights,
        refit_mean,
        refit_std,
    ) = _fit_arrays(training, feature_columns, config)
    model, refit_history, refit_epochs, _ = _fit_model(
        x_fit=x_refit,
        y_fit_scaled=y_refit,
        weights=refit_weights,
        config=config,
        device=device,
        torch=torch,
        tabm=tabm,
        label_mean=refit_mean,
        label_std=refit_std,
        target=config.target_scope[0],
        x_valid=None,
        y_valid_cf=None,
        fixed_epochs=selected_epochs,
    )
    if refit_epochs != selected_epochs:
        raise RuntimeError("refit epoch parity failed")
    prediction = _prediction_frame(
        request,
        feature_columns,
        refit_preprocessor,
        model,
        label_mean=refit_mean,
        label_std=refit_std,
        device=device,
        torch=torch,
    )
    prediction_hash = canonical_content_hash(
        prediction, TABM_STAGE_PREDICTION_SCHEMA
    )
    history = pd.DataFrame([*selection_history, *refit_history])
    manifest: dict[str, Any] = {
        "schema_version": "LOCAL_TABM_BASE_STAGE_RUN_V1",
        "hypothesis_id": config.hypothesis_id,
        "lineage_id": config.lineage_id,
        "stage_id": request.stage_id,
        "protocol_id": request.protocol_id,
        "fold_id": request.fold_id,
        "target_scope": list(config.target_scope),
        "cutoff": cutoff.isoformat(),
        "inner_boundary": inner_boundary.isoformat(),
        "training_rows": len(training),
        "inner_fit_rows": int(inner_fit.sum()),
        "inner_valid_rows": int(inner_valid.sum()),
        "prediction_rows": len(prediction),
        "selected_effective_epochs": selected_epochs,
        "refit_effective_epochs": refit_epochs,
        "best_inner_official_score": best_inner_score,
        "feature_schema_hash": request.feature_schema_hash,
        "feature_count": len(feature_columns),
        "preprocessor_output_features": refit_preprocessor.output_dim,
        "label_access_manifest_hash": request.label_access_manifest_hash,
        "prediction_content_hash": prediction_hash,
        "prediction_contains_labels": False,
        "seed_contract": config.seed_aggregation_contract,
        "logical_device": str(device),
        "physical_gpu_id": config.gpu_id if request.production else None,
        "deterministic_execution": config.deterministic_algorithms,
        "tf32": False,
        "mixed_precision": bool(config.mixed_precision),
        "environment": _environment_manifest(torch, tabm),
    }
    result = TabMStageResult(
        prediction=prediction,
        training_history=history,
        selected_effective_epochs=selected_epochs,
        manifest=manifest,
    )
    if request.output_dir is not None:
        _persist_result(
            result,
            output_dir=Path(request.output_dir),
            model=model,
            preprocessor=refit_preprocessor,
            torch=torch,
        )
    return result


__all__ = [
    "TABM_STAGE_PREDICTION_SCHEMA",
    "TabMStageRequest",
    "TabMStageResult",
    "train_tabm_stage",
]
