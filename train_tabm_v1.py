from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from feature_selection_gbdt import feature_family_columns, select_feature_frame
from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, build_feature_bundle
from validation_gbdt_v2 import official_group_metrics
from validation_gbdt_v3 import (
    FOLD_SCHEMA_VERSION,
    assert_oof_keys,
    expected_oof_keys,
    fold_masks,
    fold_schema_fingerprint,
    oof_key_fingerprint,
    rolling_fold_definitions,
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
    }
)
WEIGHT_KEYS = frozenset({"kind", "alpha"})
PREPROCESSING_KEYS = frozenset({"kind", "append_missing_indicators"})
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
class SmokeConfig:
    schema_version: int
    run_id: str
    target: str
    fold_id: str
    feature_family: str
    alpha: float
    preprocessing_kind: str
    append_missing_indicators: bool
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

    @classmethod
    def from_path(cls, path: Path) -> "SmokeConfig":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("config must be a JSON object")
        _require_exact_keys(payload, CONFIG_KEYS, "config")
        weight = payload["weight_policy"]
        preprocessing = payload["preprocessing"]
        model = payload["model"]
        training = payload["training"]
        for value, keys, label in (
            (weight, WEIGHT_KEYS, "weight_policy"),
            (preprocessing, PREPROCESSING_KEYS, "preprocessing"),
            (model, MODEL_KEYS, "model"),
            (training, TRAINING_KEYS, "training"),
        ):
            if not isinstance(value, dict):
                raise ValueError(f"{label} must be a JSON object")
            _require_exact_keys(value, keys, label)
        if payload["schema_version"] != 1:
            raise ValueError("unsupported schema_version")
        if not isinstance(payload["run_id"], str) or not payload["run_id"]:
            raise ValueError("run_id must be a non-empty string")
        if payload["target"] not in TARGET_COLS:
            raise ValueError("target is invalid")
        if payload["feature_family"] != "spatial_full":
            raise ValueError("the smoke contract requires spatial_full")
        if weight["kind"] != "generation":
            raise ValueError("the smoke contract requires generation weighting")
        if preprocessing["kind"] != "standard":
            raise ValueError("the smoke contract requires standard preprocessing")
        if type(preprocessing["append_missing_indicators"]) is not bool:
            raise ValueError("append_missing_indicators must be boolean")
        if model["arch_type"] != "tabm":
            raise ValueError("the smoke contract requires arch_type=tabm")
        if type(training["seed"]) is not int or training["seed"] < 0:
            raise ValueError("seed must be a non-negative integer")
        if type(training["amp_bfloat16"]) is not bool:
            raise ValueError("amp_bfloat16 must be boolean")
        result = cls(
            schema_version=1,
            run_id=payload["run_id"],
            target=payload["target"],
            fold_id=str(payload["fold_id"]),
            feature_family=payload["feature_family"],
            alpha=_finite_float(weight["alpha"], "alpha"),
            preprocessing_kind=preprocessing["kind"],
            append_missing_indicators=preprocessing["append_missing_indicators"],
            arch_type=model["arch_type"],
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
                training["learning_rate"], "learning_rate", minimum=1e-12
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
        )
        if result.dropout >= 1.0:
            raise ValueError("dropout must be < 1")
        if result.min_epochs > result.max_epochs:
            raise ValueError("min_epochs cannot exceed max_epochs")
        return result

    def public_payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NumericPreprocessor:
    columns: tuple[str, ...]
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    missing_indicator_indices: np.ndarray
    all_nan_feature_indices: np.ndarray

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        *,
        append_missing_indicators: bool,
        missing_indicator_features: tuple[str, ...] | None = None,
    ) -> "NumericPreprocessor":
        if append_missing_indicators and missing_indicator_features is not None:
            raise ValueError(
                "append_missing_indicators and missing_indicator_features "
                "cannot both be set"
            )
        values = _numeric_values(frame)
        missing = ~np.isfinite(values)
        all_nan_feature_indices = np.flatnonzero(missing.all(axis=0)).astype(np.int64)
        finite_counts = (~missing).sum(axis=0)
        medians = np.zeros(values.shape[1], dtype=np.float64)
        for index in np.flatnonzero(finite_counts):
            medians[index] = np.median(values[~missing[:, index], index])
        medians = np.where(np.isfinite(medians), medians, 0.0)
        imputed = np.where(missing, medians, values)
        means = imputed.mean(axis=0, dtype=np.float64)
        scales = imputed.std(axis=0, dtype=np.float64)
        scales = np.where(np.isfinite(scales) & (scales > 1e-12), scales, 1.0)
        if append_missing_indicators:
            indicator_indices = np.arange(values.shape[1], dtype=np.int64)
        elif missing_indicator_features is not None:
            if len(set(missing_indicator_features)) != len(missing_indicator_features):
                raise ValueError("missing indicator allowlist contains duplicates")
            column_indices = {
                str(column): index for index, column in enumerate(frame.columns)
            }
            unknown = sorted(set(missing_indicator_features) - set(column_indices))
            if unknown:
                raise ValueError(
                    f"missing indicator allowlist contains unknown features: {unknown}"
                )
            indicator_indices = np.asarray(
                [column_indices[name] for name in missing_indicator_features],
                dtype=np.int64,
            )
        else:
            indicator_indices = np.asarray([], dtype=np.int64)
        return cls(
            columns=tuple(str(column) for column in frame.columns),
            medians=medians.astype(np.float64),
            means=means.astype(np.float64),
            scales=scales.astype(np.float64),
            missing_indicator_indices=indicator_indices,
            all_nan_feature_indices=all_nan_feature_indices,
        )

    @property
    def output_dim(self) -> int:
        return len(self.columns) + len(self.missing_indicator_indices)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        actual_columns = tuple(str(column) for column in frame.columns)
        if actual_columns != self.columns:
            raise ValueError("feature schema mismatch during preprocessing")
        values = _numeric_values(frame)
        missing = ~np.isfinite(values)
        if len(self.all_nan_feature_indices):
            values[:, self.all_nan_feature_indices] = np.nan
            missing[:, self.all_nan_feature_indices] = True
        imputed = np.where(missing, self.medians, values)
        scaled = (imputed - self.means) / self.scales
        if len(self.missing_indicator_indices):
            indicators = missing[:, self.missing_indicator_indices].astype(np.float64)
            scaled = np.concatenate([scaled, indicators], axis=1)
        result = scaled.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("preprocessed features contain non-finite values")
        return result

    def metadata(self, *, include_feature_lists: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input_feature_count": len(self.columns),
            "missing_indicator_count": len(self.missing_indicator_indices),
            "output_feature_count": self.output_dim,
            "all_nan_feature_count": len(self.all_nan_feature_indices),
        }
        if include_feature_lists:
            payload["missing_indicator_features"] = [
                self.columns[index] for index in self.missing_indicator_indices.tolist()
            ]
            payload["all_nan_features"] = [
                self.columns[index] for index in self.all_nan_feature_indices.tolist()
            ]
        return payload

    def schema_payload(self) -> dict[str, Any]:
        return {
            "columns": list(self.columns),
            "missing_indicator_features": [
                self.columns[index] for index in self.missing_indicator_indices.tolist()
            ],
            "all_nan_features": [
                self.columns[index] for index in self.all_nan_feature_indices.tolist()
            ],
            "output_feature_count": self.output_dim,
        }

    def save(self, output_dir: Path) -> None:
        np.savez_compressed(
            output_dir / "preprocessor.npz",
            medians=self.medians,
            means=self.means,
            scales=self.scales,
            missing_indicator_indices=self.missing_indicator_indices,
            all_nan_feature_indices=self.all_nan_feature_indices,
        )
        (output_dir / "preprocessor.json").write_text(
            json.dumps(
                {
                    **self.metadata(include_feature_lists=True),
                    "columns": list(self.columns),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def _numeric_values(frame: pd.DataFrame) -> np.ndarray:
    non_numeric = [
        str(column)
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(f"non-numeric feature columns: {non_numeric}")
    return frame.to_numpy(dtype=np.float64, copy=True)


def inner_temporal_masks(
    timestamps: pd.Series,
    outer_train_mask: pd.Series,
    *,
    outer_train_end: pd.Timestamp,
    inner_valid_days: int,
) -> tuple[pd.Series, pd.Series, pd.Timestamp]:
    boundary = outer_train_end - pd.Timedelta(days=inner_valid_days)
    inner_fit = outer_train_mask & timestamps.lt(boundary)
    inner_valid = outer_train_mask & timestamps.ge(boundary)
    if not inner_fit.any() or not inner_valid.any():
        raise ValueError("inner temporal split produced an empty partition")
    if (inner_fit & inner_valid).any():
        raise ValueError("inner temporal split overlaps")
    if not (inner_fit | inner_valid).equals(outer_train_mask):
        raise ValueError("inner temporal split does not cover the outer train role")
    return inner_fit, inner_valid, boundary


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    declared = os.environ.get("SEAWIND_GIT_COMMIT")
    if declared:
        return declared
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _cuda_driver_version() -> str:
    try:
        versions = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        return versions[0].strip() if versions else "unavailable"
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def artifact_request_payload() -> dict[str, Any]:
    return {
        "artifacts": [
            {
                "path": "outputs/summary.json",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/fold_metrics.csv",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/training_history.csv",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/effective_config.json",
                "kind": "other",
                "pull_default": True,
            },
            {
                "path": "outputs/feature_schema.csv",
                "kind": "other",
                "pull_default": True,
            },
            {
                "path": "outputs/preprocessor.json",
                "kind": "other",
                "pull_default": True,
            },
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
    }


def write_artifact_request(output_dir: Path) -> bool:
    runner_output_dir = os.environ.get("OUTPUT_DIR")
    if runner_output_dir is None:
        return False
    actual = os.path.abspath(os.fspath(output_dir))
    expected = os.path.abspath(runner_output_dir)
    if actual != expected:
        raise ValueError(
            f"output_dir must match runner-owned OUTPUT_DIR: {actual} != {expected}"
        )
    (output_dir / "artifacts.request.json").write_text(
        json.dumps(artifact_request_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return True


def _assert_label_feature_alignment(
    labels: pd.DataFrame, features: pd.DataFrame
) -> None:
    if len(labels) != len(features):
        raise ValueError("label-feature row count mismatch")
    if not labels.index.equals(features.index):
        raise ValueError("label-feature index mismatch")
    timestamps = labels["forecast_kst_dtm"]
    if not timestamps.is_monotonic_increasing:
        raise ValueError("label timestamps are not monotonic increasing")
    if timestamps.duplicated().any():
        raise ValueError("label timestamps contain duplicates")


def _nonfinite_feature_names(frame: pd.DataFrame) -> list[str]:
    values = _numeric_values(frame)
    return [
        str(frame.columns[index])
        for index in np.flatnonzero((~np.isfinite(values)).any(axis=0))
    ]


def _all_nonfinite_feature_names(frame: pd.DataFrame) -> list[str]:
    values = _numeric_values(frame)
    return [
        str(frame.columns[index])
        for index in np.flatnonzero((~np.isfinite(values)).all(axis=0))
    ]


def _prediction_diagnostics(
    target: str,
    actual: np.ndarray,
    prediction_raw: np.ndarray,
) -> dict[str, Any]:
    capacity = CAPACITY_KWH[target]
    prediction = np.clip(prediction_raw, 0.0, capacity)
    metrics = official_group_metrics(target, actual, prediction)
    official_mask = actual >= capacity * 0.10
    error_rate = np.abs(prediction[official_mask] - actual[official_mask]) / capacity
    unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
    )
    actual_eval = actual[official_mask]
    result: dict[str, Any] = {
        "valid_one_minus_nmae": metrics["official_one_minus_nmae"],
        "valid_ficr": metrics["official_ficr"],
        "valid_official_eval_rows": metrics["official_eval_rows"],
        "valid_prediction_volume_kwh": float(prediction.sum()),
        "valid_mean_bias_kwh": float(np.mean(prediction - actual)),
        "valid_zero_clip_count": int((prediction_raw < 0.0).sum()),
        "valid_capacity_clip_count": int((prediction_raw > capacity).sum()),
    }
    for price in (4, 3, 0):
        mask = unit_price == float(price)
        result[f"valid_price_{price}_rows"] = int(mask.sum())
        result[f"valid_price_{price}_actual_mass_kwh"] = float(actual_eval[mask].sum())
    return result


def _select_fold(config: SmokeConfig):
    matches = [
        fold
        for fold in rolling_fold_definitions()
        if fold.target == config.target and fold.fold_id == config.fold_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one frozen fold for {config.target}/{config.fold_id}"
        )
    return matches[0]


def _seed_everything(seed: int, torch: Any) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")


def _torch_state_to_cpu(model: Any) -> dict[str, Any]:
    return {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }


def _predict(
    model: Any,
    x: Any,
    *,
    batch_size: int,
    amp_enabled: bool,
    torch: Any,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = x[start : start + batch_size]
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                member_predictions = model(batch).squeeze(-1)
            predictions.append(member_predictions.float().mean(dim=1).cpu())
    result = torch.cat(predictions).numpy()
    if not np.isfinite(result).all():
        raise ValueError("model predictions contain non-finite values")
    return result


def _train_model(
    *,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    weight_fit: np.ndarray,
    config: SmokeConfig,
    torch: Any,
    tabm: Any,
    x_valid: np.ndarray | None = None,
    y_valid_kwh: np.ndarray | None = None,
    label_mean: float,
    label_std: float,
    target: str,
    fixed_epochs: int | None = None,
) -> tuple[Any, list[dict[str, Any]], int, float | None]:
    device = torch.device("cuda")
    x_fit_tensor = torch.as_tensor(x_fit, dtype=torch.float32, device=device)
    y_fit_tensor = torch.as_tensor(y_fit, dtype=torch.float32, device=device)
    weight_tensor = torch.as_tensor(weight_fit, dtype=torch.float32, device=device)
    x_valid_tensor = (
        torch.as_tensor(x_valid, dtype=torch.float32, device=device)
        if x_valid is not None
        else None
    )
    model = tabm.TabM.make(
        n_num_features=x_fit.shape[1],
        cat_cardinalities=None,
        d_out=1,
        arch_type=config.arch_type,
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
    amp_enabled = bool(config.amp_bfloat16 and torch.cuda.is_bf16_supported())
    max_epochs = fixed_epochs or config.max_epochs
    best_state = _torch_state_to_cpu(model)
    best_epoch = 0
    best_score = -math.inf
    remaining_patience = config.patience
    history: list[dict[str, Any]] = []
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)

    for epoch in range(1, max_epochs + 1):
        model.train()
        permutation = torch.randperm(
            len(x_fit_tensor), generator=generator, device=device
        )
        weighted_loss_sum = 0.0
        weight_sum = 0.0
        gradient_norms: list[float] = []
        for indices in permutation.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=amp_enabled,
            ):
                prediction = model(x_fit_tensor[indices]).squeeze(-1)
                absolute_error = (prediction - y_fit_tensor[indices, None]).abs()
                batch_weights = weight_tensor[indices, None]
                loss = (absolute_error * batch_weights).sum() / (
                    batch_weights.sum() * prediction.shape[1]
                )
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"non-finite loss at epoch={epoch}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip_norm
            )
            if not bool(torch.isfinite(gradient_norm).item()):
                raise FloatingPointError(f"non-finite gradient norm at epoch={epoch}")
            gradient_norms.append(float(gradient_norm.item()))
            optimizer.step()
            batch_weight = float(weight_tensor[indices].sum().item())
            weighted_loss_sum += float(loss.detach().item()) * batch_weight
            weight_sum += batch_weight

        row: dict[str, Any] = {
            "stage": "outer_refit" if fixed_epochs is not None else "inner_select",
            "epoch": epoch,
            "weighted_train_mae_scaled": weighted_loss_sum / weight_sum,
            "gradient_norm_mean": float(np.mean(gradient_norms)),
            "gradient_norm_max": float(np.max(gradient_norms)),
            "valid_official_score": None,
            "valid_mae_kwh": None,
            "selected": False,
        }
        if x_valid_tensor is not None and y_valid_kwh is not None:
            predicted_scaled = _predict(
                model,
                x_valid_tensor,
                batch_size=config.eval_batch_size,
                amp_enabled=amp_enabled,
                torch=torch,
            )
            predicted_cf = predicted_scaled * label_std + label_mean
            prediction_raw_kwh = predicted_cf * CAPACITY_KWH[target]
            prediction_kwh = np.clip(
                prediction_raw_kwh,
                0.0,
                CAPACITY_KWH[target],
            )
            metrics = official_group_metrics(target, y_valid_kwh, prediction_kwh)
            score = float(metrics["official_score"])
            row["valid_official_score"] = score
            row["valid_mae_kwh"] = float(metrics["mae"])
            row.update(_prediction_diagnostics(target, y_valid_kwh, prediction_raw_kwh))
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = _torch_state_to_cpu(model)
                remaining_patience = config.patience
                row["selected"] = True
            else:
                remaining_patience -= 1
        else:
            best_epoch = epoch
            best_state = _torch_state_to_cpu(model)

        history.append(row)
        if row["selected"] or epoch == 1 or epoch % 5 == 0:
            score_text = (
                "n/a"
                if row["valid_official_score"] is None
                else f"{row['valid_official_score']:.6f}"
            )
            print(
                f"epoch={epoch:03d} train_mae_scaled="
                f"{row['weighted_train_mae_scaled']:.6f} "
                f"valid_score={score_text} selected={row['selected']}",
                flush=True,
            )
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


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _software_versions(torch: Any, tabm: Any) -> dict[str, str]:
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_cuda": str(torch.version.cuda),
        "tabm": str(tabm.__version__),
    }


def _source_hashes(config_path: Path | None) -> dict[str, str]:
    root = Path(__file__).resolve().parent
    names = (
        "train_tabm_v1.py",
        "feature_selection_gbdt.py",
        "features_gbdt_v2.py",
        "validation_gbdt_v2.py",
        "validation_gbdt_v3.py",
        "weights_gbdt_v3.py",
    )
    hashes = {name: file_sha256(root / name) for name in names}
    if config_path is not None:
        hashes["config"] = file_sha256(config_path.resolve())
    return hashes


def _prepare_data(config: SmokeConfig, data_dir: Path) -> dict[str, Any]:
    bundle = build_feature_bundle(data_dir=data_dir)
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    full_features = bundle.x_train[config.target]
    _assert_label_feature_alignment(labels, full_features)
    if list(full_features.columns) != bundle.feature_columns[config.target]:
        raise ValueError("feature bundle schema is internally inconsistent")
    selected_columns = feature_family_columns(
        list(full_features.columns), config.feature_family
    )
    _numeric_values(full_features.loc[:, selected_columns])
    selected_features = select_feature_frame(
        full_features, config.feature_family
    ).copy()
    _assert_label_feature_alignment(labels, selected_features)
    fold = _select_fold(config)
    outer_train, outer_valid = fold_masks(labels, fold)
    inner_fit, inner_valid, inner_boundary = inner_temporal_masks(
        labels["forecast_kst_dtm"],
        outer_train,
        outer_train_end=fold.train_end,
        inner_valid_days=config.inner_valid_days,
    )
    dropped_all_nonfinite = _all_nonfinite_feature_names(
        selected_features.loc[outer_train]
    )
    features = selected_features.drop(columns=dropped_all_nonfinite).copy()
    if features.empty:
        raise ValueError("all selected features are non-finite in outer train")
    inner_fit_missing = _nonfinite_feature_names(features.loc[inner_fit])
    inner_valid_missing = _nonfinite_feature_names(features.loc[inner_valid])
    outer_train_missing = _nonfinite_feature_names(features.loc[outer_train])
    outer_valid_missing = _nonfinite_feature_names(features.loc[outer_valid])
    return {
        "bundle": bundle,
        "labels": labels,
        "fold": fold,
        "features": features,
        "outer_train": outer_train,
        "outer_valid": outer_valid,
        "inner_fit": inner_fit,
        "inner_valid": inner_valid,
        "inner_boundary": inner_boundary,
        "selected_feature_count_before_drop": len(selected_columns),
        "selected_feature_schema_hash_before_drop": canonical_sha256(selected_columns),
        "dropped_all_nonfinite_features": dropped_all_nonfinite,
        "inner_fit_missing_features": inner_fit_missing,
        "inner_valid_only_missing_features": sorted(
            set(inner_valid_missing) - set(inner_fit_missing)
        ),
        "outer_train_missing_features": outer_train_missing,
        "outer_valid_only_missing_features": sorted(
            set(outer_valid_missing) - set(outer_train_missing)
        ),
    }


def run(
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
        raise RuntimeError(
            "TabM runtime requires torch, tabm, and rtdl_num_embeddings"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("the TabM smoke run requires CUDA")
    _seed_everything(config.seed, torch)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = _prepare_data(config, data_dir)
    labels = prepared["labels"]
    features = prepared["features"]
    target = config.target

    inner_preprocessor = NumericPreprocessor.fit(
        features.loc[prepared["inner_fit"]],
        append_missing_indicators=config.append_missing_indicators,
    )
    inner_x_fit = inner_preprocessor.transform(features.loc[prepared["inner_fit"]])
    inner_x_valid = inner_preprocessor.transform(features.loc[prepared["inner_valid"]])
    inner_y_fit_kwh = labels.loc[prepared["inner_fit"], target].to_numpy(
        dtype=np.float64
    )
    inner_y_valid_kwh = labels.loc[prepared["inner_valid"], target].to_numpy(
        dtype=np.float64
    )
    inner_y_fit_cf = inner_y_fit_kwh / CAPACITY_KWH[target]
    inner_label_mean = float(inner_y_fit_cf.mean())
    inner_label_std = float(inner_y_fit_cf.std())
    if not np.isfinite(inner_label_std) or inner_label_std <= 0:
        raise ValueError("inner label standard deviation is invalid")
    inner_y_fit_scaled = (inner_y_fit_cf - inner_label_mean) / inner_label_std
    policy = WeightPolicy(kind="generation", alpha=config.alpha)
    inner_weight_policy = fit_weight_policy(inner_y_fit_kwh, target, policy)
    inner_weights = inner_weight_policy.transform(inner_y_fit_kwh, target)

    _, inner_history, best_epoch, best_inner_score = _train_model(
        x_fit=inner_x_fit,
        y_fit=inner_y_fit_scaled.astype(np.float32),
        weight_fit=inner_weights.astype(np.float32),
        x_valid=inner_x_valid,
        y_valid_kwh=inner_y_valid_kwh,
        label_mean=inner_label_mean,
        label_std=inner_label_std,
        target=target,
        config=config,
        torch=torch,
        tabm=tabm,
    )
    if best_epoch <= 0:
        raise ValueError("inner model did not select an epoch")
    print(
        f"inner selection complete: best_epoch={best_epoch} "
        f"score={best_inner_score:.6f}",
        flush=True,
    )

    outer_preprocessor = NumericPreprocessor.fit(
        features.loc[prepared["outer_train"]],
        append_missing_indicators=config.append_missing_indicators,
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
    if not np.isfinite(outer_label_std) or outer_label_std <= 0:
        raise ValueError("outer label standard deviation is invalid")
    outer_y_fit_scaled = (outer_y_fit_cf - outer_label_mean) / outer_label_std
    outer_weight_policy = fit_weight_policy(outer_y_fit_kwh, target, policy)
    outer_weights = outer_weight_policy.transform(outer_y_fit_kwh, target)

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
        fixed_epochs=best_epoch,
    )
    outer_x_valid_tensor = torch.as_tensor(
        outer_x_valid, dtype=torch.float32, device="cuda"
    )
    amp_enabled = bool(config.amp_bfloat16 and torch.cuda.is_bf16_supported())
    outer_prediction_scaled = _predict(
        outer_model,
        outer_x_valid_tensor,
        batch_size=config.eval_batch_size,
        amp_enabled=amp_enabled,
        torch=torch,
    )
    outer_prediction_cf = outer_prediction_scaled * outer_label_std + outer_label_mean
    outer_prediction_raw = outer_prediction_cf * CAPACITY_KWH[target]
    outer_prediction = np.clip(outer_prediction_raw, 0.0, CAPACITY_KWH[target])
    metrics = official_group_metrics(target, outer_y_valid_kwh, outer_prediction)

    oof = pd.DataFrame(
        {
            "fold_id": config.fold_id,
            "forecast_kst_dtm": labels.loc[
                prepared["outer_valid"], "forecast_kst_dtm"
            ].to_numpy(),
            "target": target,
            "actual": outer_y_valid_kwh,
            "prediction": outer_prediction,
            "prediction_raw": outer_prediction_raw,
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
    oof_file_hash = file_sha256(oof_path)

    history = pd.DataFrame([*inner_history, *outer_history])
    history.to_csv(output_dir / "training_history.csv", index=False)
    fold_metrics = pd.DataFrame(
        [
            {
                "run_id": config.run_id,
                "target": target,
                "fold_id": config.fold_id,
                "train_rows": int(prepared["outer_train"].sum()),
                "valid_rows": int(prepared["outer_valid"].sum()),
                "inner_fit_rows": int(prepared["inner_fit"].sum()),
                "inner_valid_rows": int(prepared["inner_valid"].sum()),
                "best_epoch": best_epoch,
                "inner_official_score": best_inner_score,
                "one_minus_nmae": metrics["official_one_minus_nmae"],
                "ficr": metrics["official_ficr"],
                **metrics,
                **_prediction_diagnostics(
                    target, outer_y_valid_kwh, outer_prediction_raw
                ),
            }
        ]
    )
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.Series(features.columns, name="feature").to_csv(
        output_dir / "feature_schema.csv", index=False
    )
    outer_preprocessor.save(output_dir)
    source_hashes = _source_hashes(config_path)
    config_hash = source_hashes.get("config", canonical_sha256(config.public_payload()))
    feature_schema_hash = canonical_sha256(list(features.columns))
    inner_preprocessing_schema_hash = canonical_sha256(
        inner_preprocessor.schema_payload()
    )
    outer_preprocessing_schema_hash = canonical_sha256(
        outer_preprocessor.schema_payload()
    )
    preprocessing_output_schema_hash = canonical_sha256(
        {
            "columns": list(features.columns),
            "missing_indicator_columns": [
                str(features.columns[index])
                for index in outer_preprocessor.missing_indicator_indices.tolist()
            ],
        }
    )
    preprocessing_report = {
        "inner": inner_preprocessor.metadata(),
        "outer": outer_preprocessor.metadata(),
        "inner_input_dim": inner_preprocessor.output_dim,
        "outer_input_dim": outer_preprocessor.output_dim,
        "input_dimensions_match": (
            inner_preprocessor.output_dim == outer_preprocessor.output_dim
        ),
        "selected_feature_count_before_drop": prepared[
            "selected_feature_count_before_drop"
        ],
        "dropped_all_nonfinite_feature_count": len(
            prepared["dropped_all_nonfinite_features"]
        ),
        "dropped_all_nonfinite_features": prepared["dropped_all_nonfinite_features"],
        "inner_fit_missing_feature_count": len(prepared["inner_fit_missing_features"]),
        "inner_valid_only_missing_feature_count": len(
            prepared["inner_valid_only_missing_features"]
        ),
        "inner_valid_only_missing_features": prepared[
            "inner_valid_only_missing_features"
        ],
        "outer_train_missing_feature_count": len(
            prepared["outer_train_missing_features"]
        ),
        "outer_valid_only_missing_feature_count": len(
            prepared["outer_valid_only_missing_features"]
        ),
        "outer_valid_only_missing_features": prepared[
            "outer_valid_only_missing_features"
        ],
        "indicator_schema": (
            "all_modeled_features" if config.append_missing_indicators else "disabled"
        ),
        "inner_preprocessing_schema_hash": inner_preprocessing_schema_hash,
        "outer_preprocessing_schema_hash": outer_preprocessing_schema_hash,
        "output_schema_hash": preprocessing_output_schema_hash,
    }
    reproducibility = {
        "git_commit": _git_commit(),
        "source_id": os.environ.get("SEAWIND_SOURCE_ID", "unavailable"),
        "source_file_sha256": source_hashes,
        "config_sha256": config_hash,
        "feature_schema_hash": feature_schema_hash,
        "selected_feature_schema_hash_before_drop": prepared[
            "selected_feature_schema_hash_before_drop"
        ],
        "preprocessing_output_schema_hash": preprocessing_output_schema_hash,
        "inner_preprocessing_schema_hash": inner_preprocessing_schema_hash,
        "outer_preprocessing_schema_hash": outer_preprocessing_schema_hash,
        "preprocessor_npz_sha256": file_sha256(output_dir / "preprocessor.npz"),
        "oof_key_fingerprint": oof_key_hash,
        "expected_oof_key_fingerprint": expected_oof_key_hash,
        "oof_prediction_sha256": oof_prediction_hash,
        "oof_file_sha256": oof_file_hash,
    }
    config_payload = {
        **config.public_payload(),
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_schema_hash": feature_schema_hash,
        "preprocessing": preprocessing_report,
        "reproducibility": reproducibility,
    }
    (output_dir / "effective_config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2),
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
            "label_mean": outer_label_mean,
            "label_std": outer_label_std,
            "best_epoch": best_epoch,
            "feature_schema_hash": config_payload["feature_schema_hash"],
            "preprocessing_output_schema_hash": (preprocessing_output_schema_hash),
            "oof_prediction_sha256": oof_prediction_hash,
        },
        output_dir / "model.pt",
    )
    cuda_properties = torch.cuda.get_device_properties(0)
    summary = {
        "run_id": config.run_id,
        "status": "SMOKE_COMPLETE_NO_SUBMISSION",
        "created_at_utc": _utc_now(),
        "target": target,
        "fold_id": config.fold_id,
        "inner_valid_start": str(prepared["inner_boundary"]),
        "best_epoch": best_epoch,
        "best_inner_score": best_inner_score,
        "metrics": metrics,
        "preprocessing": preprocessing_report,
        "feature_schema_hash": config_payload["feature_schema_hash"],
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
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_artifact_request(output_dir)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def prepare_only(config: SmokeConfig, data_dir: Path) -> dict[str, Any]:
    prepared = _prepare_data(config, data_dir)
    features = prepared["features"]
    preprocessor = NumericPreprocessor.fit(
        features.loc[prepared["inner_fit"]],
        append_missing_indicators=config.append_missing_indicators,
    )
    summary = {
        "run_id": config.run_id,
        "target": config.target,
        "fold_id": config.fold_id,
        "feature_count": features.shape[1],
        "preprocessed_feature_count": preprocessor.output_dim,
        "selected_feature_count_before_drop": prepared[
            "selected_feature_count_before_drop"
        ],
        "dropped_all_nonfinite_features": prepared["dropped_all_nonfinite_features"],
        "outer_train_rows": int(prepared["outer_train"].sum()),
        "outer_valid_rows": int(prepared["outer_valid"].sum()),
        "inner_fit_rows": int(prepared["inner_fit"].sum()),
        "inner_valid_rows": int(prepared["inner_valid"].sum()),
        "inner_valid_start": str(prepared["inner_boundary"]),
        "feature_schema_hash": canonical_sha256(list(features.columns)),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a frozen TabM V1 single-target/single-fold experiment."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/tabm_v1_smoke.json")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "reports/artifacts/tabm_smoke")),
    )
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SmokeConfig.from_path(args.config)
    if args.prepare_only:
        prepare_only(config, args.data_dir)
        return
    run(config, args.data_dir, args.output_dir, config_path=args.config)


if __name__ == "__main__":
    main()
