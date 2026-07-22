from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH, TARGET_COLS, build_feature_bundle
from features_tabicl_v1 import (
    FoldFiniteContract,
    TABICL_COMPACT_V1_COLUMNS,
    select_tabicl_feature_frame,
)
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


CONFIG_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "target",
        "fold_id",
        "role",
        "stage",
        "feature_family",
        "validation_limit",
        "model",
        "reproducibility",
        "portfolio",
    }
)
MODEL_KEYS = frozenset(
    {
        "package_version",
        "model_manifest_path",
        "checkpoint_path",
        "n_estimators",
        "norm_methods",
        "feat_shuffle_method",
        "outlier_threshold",
        "batch_size",
        "kv_cache",
        "device",
        "use_amp",
        "use_fa3",
        "offload_mode",
        "disk_offload_dir",
        "random_state",
        "output_types",
    }
)
REPRODUCIBILITY_KEYS = frozenset(
    {
        "max_abs_diff_capacity_tolerance",
        "mean_abs_diff_capacity_tolerance",
        "official_score_abs_diff_tolerance",
        "prediction_round_decimals",
        "allow_tf32",
        "deterministic_algorithms",
        "cudnn_benchmark",
    }
)
PORTFOLIO_KEYS = frozenset(
    {
        "anchor_run_id",
        "blend_weight",
        "primary_correction_cap_fraction",
        "shadow_correction_cap_fraction",
        "robust_std_penalty",
        "tri_blend_promotable",
    }
)
MANIFEST_KEYS = frozenset(
    {"schema_version", "eligibility_cutoff_utc", "package", "checkpoint", "runtime"}
)
PACKAGE_MANIFEST_KEYS = frozenset(
    {
        "name",
        "version",
        "wheel_filename",
        "wheel_size_bytes",
        "wheel_sha256",
        "wheel_url",
        "pypi_upload_timestamp_utc",
        "git_repository",
        "git_tag",
        "git_tag_commit",
        "license",
        "license_url",
        "license_snapshot_sha256",
    }
)
CHECKPOINT_MANIFEST_KEYS = frozenset(
    {
        "repository",
        "repository_url",
        "commit",
        "filename",
        "file_size_bytes",
        "sha256",
        "download_url",
        "license",
        "model_card_url",
        "model_card_snapshot_sha256",
    }
)
RUNTIME_MANIFEST_KEYS = frozenset(
    {
        "allow_auto_download",
        "resolved_checkpoint_absolute_path",
        "resolved_wheel_absolute_path",
    }
)
STAGES = frozenset({"functionality_smoke", "scale_smoke", "pilot"})
FEATURE_ROLES = {
    "primary_compact": "tabicl_compact_v1",
    "shadow_full": "spatial_full",
}
OUTPUT_TYPES = ("mean", "median")


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{label} must be finite and >= {minimum}")
    return result


@dataclass(frozen=True)
class TabICLModelManifest:
    path: Path
    eligibility_cutoff_utc: str
    package: dict[str, Any]
    checkpoint: dict[str, Any]
    runtime: dict[str, Any]

    @classmethod
    def from_path(cls, path: Path) -> "TabICLModelManifest":
        path = Path(path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("TabICL model manifest must be an object")
        _require_exact_keys(payload, MANIFEST_KEYS, "model manifest")
        if payload["schema_version"] != 1:
            raise ValueError("unsupported TabICL model manifest schema")
        for key, expected in (
            ("package", PACKAGE_MANIFEST_KEYS),
            ("checkpoint", CHECKPOINT_MANIFEST_KEYS),
            ("runtime", RUNTIME_MANIFEST_KEYS),
        ):
            if not isinstance(payload[key], dict):
                raise ValueError(f"manifest {key} must be an object")
            _require_exact_keys(payload[key], expected, f"manifest {key}")
        package = dict(payload["package"])
        checkpoint = dict(payload["checkpoint"])
        runtime = dict(payload["runtime"])
        if package["name"] != "tabicl" or package["version"] != "2.1.1":
            raise ValueError("TabICL package identity is not frozen to 2.1.1")
        if package["license"] != "BSD-3-Clause":
            raise ValueError("TabICL package license mismatch")
        if checkpoint["license"] != "BSD-3-Clause":
            raise ValueError("TabICL checkpoint license mismatch")
        if runtime["allow_auto_download"] is not False:
            raise ValueError("automatic checkpoint download must remain disabled")
        for label in (
            "resolved_checkpoint_absolute_path",
            "resolved_wheel_absolute_path",
        ):
            if not Path(runtime[label]).is_absolute():
                raise ValueError(f"manifest {label} must be absolute")
        return cls(
            path=path,
            eligibility_cutoff_utc=str(payload["eligibility_cutoff_utc"]),
            package=package,
            checkpoint=checkpoint,
            runtime=runtime,
        )

    def verify_runtime_assets(self) -> dict[str, Any]:
        wheel_path = Path(self.runtime["resolved_wheel_absolute_path"])
        checkpoint_path = Path(self.runtime["resolved_checkpoint_absolute_path"])
        checks = (
            (
                wheel_path,
                int(self.package["wheel_size_bytes"]),
                str(self.package["wheel_sha256"]),
                "wheel",
            ),
            (
                checkpoint_path,
                int(self.checkpoint["file_size_bytes"]),
                str(self.checkpoint["sha256"]),
                "checkpoint",
            ),
        )
        result: dict[str, Any] = {}
        for path, expected_size, expected_sha, label in checks:
            if not path.is_file():
                raise ValueError(f"frozen {label} is absent: {path}")
            actual_size = path.stat().st_size
            if actual_size != expected_size:
                raise ValueError(
                    f"{label} size mismatch: {actual_size} != {expected_size}"
                )
            actual_sha = file_sha256(path)
            if actual_sha != expected_sha:
                raise ValueError(f"{label} SHA-256 mismatch")
            result[label] = {
                "path": str(path.resolve()),
                "size_bytes": actual_size,
                "sha256": actual_sha,
            }
        return result


@dataclass(frozen=True)
class TabICLRunConfig:
    schema_version: int
    run_id: str
    target: str
    fold_id: str
    role: str
    stage: str
    feature_family: str
    validation_limit: int | None
    package_version: str
    model_manifest_path: Path
    checkpoint_path: Path
    n_estimators: int
    norm_methods: tuple[str, ...]
    feat_shuffle_method: str
    outlier_threshold: float
    batch_size: int
    kv_cache: bool
    device: str
    use_amp: bool
    use_fa3: bool
    offload_mode: str
    disk_offload_dir: Path
    random_state: int
    output_types: tuple[str, ...]
    max_abs_diff_capacity_tolerance: float
    mean_abs_diff_capacity_tolerance: float
    official_score_abs_diff_tolerance: float
    prediction_round_decimals: int
    allow_tf32: bool
    deterministic_algorithms: bool
    cudnn_benchmark: bool
    anchor_run_id: str
    blend_weight: float
    primary_correction_cap_fraction: float
    shadow_correction_cap_fraction: float
    robust_std_penalty: float
    tri_blend_promotable: bool

    @classmethod
    def from_path(cls, path: Path) -> "TabICLRunConfig":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("TabICL config must be an object")
        _require_exact_keys(payload, CONFIG_KEYS, "config")
        for key, expected in (
            ("model", MODEL_KEYS),
            ("reproducibility", REPRODUCIBILITY_KEYS),
            ("portfolio", PORTFOLIO_KEYS),
        ):
            if not isinstance(payload[key], dict):
                raise ValueError(f"config {key} must be an object")
            _require_exact_keys(payload[key], expected, key)
        if payload["schema_version"] != 1:
            raise ValueError("unsupported TabICL config schema")
        if payload["target"] not in TARGET_COLS:
            raise ValueError("invalid TabICL target")
        if payload["stage"] not in STAGES:
            raise ValueError("invalid TabICL stage")
        expected_family = FEATURE_ROLES.get(payload["role"])
        if expected_family is None or payload["feature_family"] != expected_family:
            raise ValueError("TabICL role and feature family mismatch")
        model = payload["model"]
        reproducibility = payload["reproducibility"]
        portfolio = payload["portfolio"]
        if model["package_version"] != "2.1.1":
            raise ValueError("TabICL package must remain pinned to 2.1.1")
        if model["norm_methods"] not in (["none"], ["none", "power"]):
            raise ValueError("TabICL normalization methods are not frozen")
        if model["feat_shuffle_method"] != "latin":
            raise ValueError("TabICL feature shuffle must remain latin")
        if model["kv_cache"] is not False:
            raise ValueError("TabICL V1 disables KV cache")
        if model["device"] != "cuda:0":
            raise ValueError("TabICL V1 requires the runner-visible CUDA index 0")
        if model["use_amp"] is not True or model["use_fa3"] is not False:
            raise ValueError("TabICL V1 freezes AMP on and FA3 off")
        if model["offload_mode"] not in {"auto", "gpu", "cpu", "disk"}:
            raise ValueError("invalid TabICL offload mode")
        disk_path = Path(model["disk_offload_dir"])
        if not disk_path.is_absolute() or disk_path != Path("/tmp/tabicl") / str(
            payload["run_id"]
        ):
            raise ValueError("disk offload directory must be unique to run_id")
        if model["output_types"] != ["mean", "median"]:
            raise ValueError("mean and median must be requested in one predict call")
        validation_limit = payload["validation_limit"]
        if validation_limit is not None:
            validation_limit = _positive_int(validation_limit, "validation_limit")
        stage = str(payload["stage"])
        n_estimators = _positive_int(model["n_estimators"], "n_estimators")
        if stage == "functionality_smoke":
            if validation_limit != 128 or n_estimators != 1:
                raise ValueError("functionality smoke freezes 128 rows and one estimator")
            if model["offload_mode"] != "auto":
                raise ValueError("functionality smoke uses auto offload")
            if model["norm_methods"] != ["none"]:
                raise ValueError("functionality smoke freezes one normalization view")
        elif stage == "scale_smoke":
            if validation_limit is not None or n_estimators != 1:
                raise ValueError("scale smoke freezes full validation and one estimator")
            if model["offload_mode"] != "auto":
                raise ValueError("scale smoke uses auto offload")
            if model["norm_methods"] != ["none"]:
                raise ValueError("scale smoke freezes one normalization view")
        else:
            if validation_limit is not None or n_estimators != 8:
                raise ValueError("pilot freezes full validation and eight estimators")
            if model["offload_mode"] == "auto":
                raise ValueError("pilot requires an explicit offload mode")
            if model["norm_methods"] != ["none", "power"]:
                raise ValueError("pilot freezes none and power normalization views")
        if portfolio["anchor_run_id"] != "gbdt_weighted_ensemble_v3":
            raise ValueError("TabICL anchor must remain V3")
        if float(portfolio["blend_weight"]) != 0.30:
            raise ValueError("TabICL blend weight must remain 0.30")
        if float(portfolio["primary_correction_cap_fraction"]) != 0.08:
            raise ValueError("TabICL primary correction cap must remain 0.08")
        if float(portfolio["shadow_correction_cap_fraction"]) != 0.06:
            raise ValueError("TabICL shadow correction cap must remain 0.06")
        if portfolio["tri_blend_promotable"] is not False:
            raise ValueError("tri-blend diagnostics must remain non-promotable")
        if type(model["random_state"]) is not int or model["random_state"] < 0:
            raise ValueError("random_state must be a non-negative integer")
        if type(reproducibility["prediction_round_decimals"]) is not int:
            raise ValueError("prediction_round_decimals must be an integer")
        for key in ("allow_tf32", "deterministic_algorithms", "cudnn_benchmark"):
            if type(reproducibility[key]) is not bool:
                raise ValueError(f"{key} must be boolean")
        checkpoint_path = Path(model["checkpoint_path"])
        if not checkpoint_path.is_absolute():
            raise ValueError("checkpoint path must be absolute")
        result = cls(
            schema_version=1,
            run_id=str(payload["run_id"]),
            target=str(payload["target"]),
            fold_id=str(payload["fold_id"]),
            role=str(payload["role"]),
            stage=stage,
            feature_family=str(payload["feature_family"]),
            validation_limit=validation_limit,
            package_version=str(model["package_version"]),
            model_manifest_path=Path(model["model_manifest_path"]),
            checkpoint_path=checkpoint_path,
            n_estimators=n_estimators,
            norm_methods=tuple(str(item) for item in model["norm_methods"]),
            feat_shuffle_method=str(model["feat_shuffle_method"]),
            outlier_threshold=_finite_float(model["outlier_threshold"], "outlier_threshold"),
            batch_size=_positive_int(model["batch_size"], "batch_size"),
            kv_cache=False,
            device="cuda:0",
            use_amp=True,
            use_fa3=False,
            offload_mode=str(model["offload_mode"]),
            disk_offload_dir=disk_path,
            random_state=model["random_state"],
            output_types=tuple(model["output_types"]),
            max_abs_diff_capacity_tolerance=_finite_float(
                reproducibility["max_abs_diff_capacity_tolerance"],
                "max_abs_diff_capacity_tolerance",
            ),
            mean_abs_diff_capacity_tolerance=_finite_float(
                reproducibility["mean_abs_diff_capacity_tolerance"],
                "mean_abs_diff_capacity_tolerance",
            ),
            official_score_abs_diff_tolerance=_finite_float(
                reproducibility["official_score_abs_diff_tolerance"],
                "official_score_abs_diff_tolerance",
            ),
            prediction_round_decimals=reproducibility["prediction_round_decimals"],
            allow_tf32=reproducibility["allow_tf32"],
            deterministic_algorithms=reproducibility["deterministic_algorithms"],
            cudnn_benchmark=reproducibility["cudnn_benchmark"],
            anchor_run_id=str(portfolio["anchor_run_id"]),
            blend_weight=float(portfolio["blend_weight"]),
            primary_correction_cap_fraction=float(
                portfolio["primary_correction_cap_fraction"]
            ),
            shadow_correction_cap_fraction=float(
                portfolio["shadow_correction_cap_fraction"]
            ),
            robust_std_penalty=_finite_float(
                portfolio["robust_std_penalty"], "robust_std_penalty"
            ),
            tri_blend_promotable=False,
        )
        matching_folds = [
            fold
            for fold in rolling_fold_definitions()
            if fold.target == result.target and fold.fold_id == result.fold_id
        ]
        if len(matching_folds) != 1:
            raise ValueError("config does not select exactly one frozen fold")
        return result

    def public_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("model_manifest_path", "checkpoint_path", "disk_offload_dir"):
            payload[key] = str(payload[key])
        return payload


def _select_fold(config: TabICLRunConfig):
    matches = [
        fold
        for fold in rolling_fold_definitions()
        if fold.target == config.target and fold.fold_id == config.fold_id
    ]
    if len(matches) != 1:
        raise ValueError("expected one frozen fold")
    return matches[0]


def _assert_alignment(labels: pd.DataFrame, features: pd.DataFrame) -> None:
    if len(labels) != len(features) or not labels.index.equals(features.index):
        raise ValueError("label-feature alignment mismatch")
    timestamps = labels["forecast_kst_dtm"]
    if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("label timestamps must be unique and monotonic")


def prepare_data(config: TabICLRunConfig, data_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    bundle = build_feature_bundle(data_dir=Path(data_dir))
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    full_features = bundle.x_train[config.target]
    _assert_alignment(labels, full_features)
    if list(full_features.columns) != bundle.feature_columns[config.target]:
        raise ValueError("feature bundle schema mismatch")
    selected = select_tabicl_feature_frame(full_features, config.feature_family)
    _assert_alignment(labels, selected)
    fold = _select_fold(config)
    outer_train, outer_valid = fold_masks(labels, fold)
    if (outer_train & outer_valid).any():
        raise ValueError("outer train and validation overlap")
    if labels.loc[outer_train, "forecast_kst_dtm"].max() >= labels.loc[
        outer_valid, "forecast_kst_dtm"
    ].min():
        raise ValueError("fold is not forward-only")
    finite_contract = FoldFiniteContract.fit(selected.loc[outer_train])
    x_train = finite_contract.transform(selected.loc[outer_train])
    x_valid_full = finite_contract.transform(selected.loc[outer_valid])
    valid_index = x_valid_full.index
    if config.validation_limit is not None:
        valid_index = valid_index[: config.validation_limit]
    x_valid = x_valid_full.loc[valid_index].copy()
    y_train = labels.loc[outer_train, config.target].to_numpy(dtype=np.float32)
    y_valid = labels.loc[valid_index, config.target].to_numpy(dtype=np.float64)
    if not np.isfinite(y_train).all() or not np.isfinite(y_valid).all():
        raise ValueError("TabICL labels contain non-finite values")
    return {
        "bundle": bundle,
        "labels": labels,
        "fold": fold,
        "outer_train": outer_train,
        "outer_valid": outer_valid,
        "selected": selected,
        "finite_contract": finite_contract,
        "x_train": x_train,
        "x_valid": x_valid,
        "y_train": y_train,
        "y_valid": y_valid,
        "valid_index": valid_index,
        "prepare_wall_seconds": time.perf_counter() - started,
    }


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _driver_version() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unavailable"


def _jsonable_inference_config(model: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for section in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG"):
        config = getattr(model.inference_config_, section)
        result[section] = {
            str(key): str(value) if key in {"device", "disk_dtype"} else value
            for key, value in sorted(config.items())
        }
    return result


def _host_memory(torch_module: Any) -> dict[str, int]:
    peak_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        import psutil

        current = int(psutil.Process().memory_info().rss)
        available = int(psutil.virtual_memory().available)
        total = int(psutil.virtual_memory().total)
    except ImportError:
        current = -1
        available = -1
        total = -1
    return {
        "current_rss_bytes": current,
        "peak_rss_bytes": peak_kib * 1024,
        "host_available_bytes_at_capture": available,
        "host_total_bytes": total,
        "cuda_peak_allocated_bytes": int(torch_module.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch_module.cuda.max_memory_reserved()),
    }


def _rounded_prediction_hash(prediction: np.ndarray, capacity: float, decimals: int) -> str:
    normalized = np.round(np.asarray(prediction, dtype=np.float64) / capacity, decimals=decimals)
    return hashlib.sha256(normalized.astype("<f8", copy=False).tobytes()).hexdigest()


def artifact_request_payload() -> dict[str, Any]:
    return {
        "artifacts": [
            {"path": "outputs/summary.json", "kind": "metrics", "pull_default": True},
            {"path": "outputs/fold_metrics.csv", "kind": "metrics", "pull_default": True},
            {"path": "outputs/effective_config.json", "kind": "other", "pull_default": True},
            {"path": "outputs/runtime_environment.json", "kind": "other", "pull_default": True},
            {"path": "outputs/reproducibility.json", "kind": "other", "pull_default": True},
            {"path": "outputs/memory_telemetry.json", "kind": "metrics", "pull_default": True},
            {"path": "outputs/feature_schema.csv", "kind": "other", "pull_default": True},
            {"path": "outputs/oof_predictions.csv", "kind": "row_predictions", "pull_default": False},
        ]
    }


def write_artifact_request(output_dir: Path) -> bool:
    runner_output_dir = os.environ.get("OUTPUT_DIR")
    if runner_output_dir is None:
        return False
    if os.path.abspath(output_dir) != os.path.abspath(runner_output_dir):
        raise ValueError("output_dir must match runner-owned OUTPUT_DIR")
    (output_dir / "artifacts.request.json").write_text(
        json.dumps(artifact_request_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return True


def _source_hashes(config_path: Path, manifest_path: Path) -> dict[str, str]:
    root = Path(__file__).resolve().parent
    names = (
        "train_tabicl_v1.py",
        "features_tabicl_v1.py",
        "features_gbdt_v2.py",
        "validation_gbdt_v2.py",
        "validation_gbdt_v3.py",
    )
    result = {name: file_sha256(root / name) for name in names}
    result["config"] = file_sha256(config_path.resolve())
    result["model_manifest"] = file_sha256(manifest_path.resolve())
    return result


def _runtime_environment(torch_module: Any) -> dict[str, Any]:
    versions: dict[str, str] = {}
    for package in ("tabicl", "numpy", "scipy", "scikit-learn", "pandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    properties = torch_module.cuda.get_device_properties(0)
    return {
        "python": platform.python_version(),
        "packages": versions,
        "pytorch": torch_module.__version__,
        "cuda_runtime": str(torch_module.version.cuda),
        "nvidia_driver": _driver_version(),
        "cudnn": torch_module.backends.cudnn.version(),
        "gpu_model": properties.name,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "amp": True,
        "tf32_matmul": bool(torch_module.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch_module.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(torch_module.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch_module.backends.cudnn.benchmark),
    }


def run(
    config: TabICLRunConfig,
    data_dir: Path,
    output_dir: Path,
    *,
    config_path: Path,
) -> dict[str, Any]:
    manifest = TabICLModelManifest.from_path(config.model_manifest_path)
    if config.checkpoint_path != Path(
        manifest.runtime["resolved_checkpoint_absolute_path"]
    ):
        raise ValueError("config checkpoint path differs from frozen manifest")
    asset_evidence = manifest.verify_runtime_assets()
    if importlib.metadata.version("tabicl") != config.package_version:
        raise ValueError("installed TabICL version differs from frozen package")
    try:
        import torch
        from tabicl import TabICLRegressor
    except ImportError as exc:
        raise RuntimeError("TabICL runtime dependencies are unavailable") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("TabICL V1 requires CUDA")
    random.seed(config.random_state)
    np.random.seed(config.random_state)
    torch.manual_seed(config.random_state)
    torch.cuda.manual_seed_all(config.random_state)
    torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
    torch.backends.cudnn.allow_tf32 = config.allow_tf32
    torch.backends.cudnn.benchmark = config.cudnn_benchmark
    torch.use_deterministic_algorithms(config.deterministic_algorithms)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.disk_offload_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare_data(config, data_dir)
    contract: FoldFiniteContract = prepared["finite_contract"]
    x_train: pd.DataFrame = prepared["x_train"]
    x_valid: pd.DataFrame = prepared["x_valid"]
    y_train: np.ndarray = prepared["y_train"]
    y_valid: np.ndarray = prepared["y_valid"]
    capacity = float(CAPACITY_KWH[config.target])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = TabICLRegressor(
        n_estimators=config.n_estimators,
        norm_methods=list(config.norm_methods),
        feat_shuffle_method=config.feat_shuffle_method,
        outlier_threshold=config.outlier_threshold,
        batch_size=config.batch_size,
        kv_cache=config.kv_cache,
        model_path=str(config.checkpoint_path),
        allow_auto_download=False,
        checkpoint_version=str(manifest.checkpoint["filename"]),
        device=config.device,
        use_amp=config.use_amp,
        use_fa3=config.use_fa3,
        offload_mode=config.offload_mode,
        disk_offload_dir=str(config.disk_offload_dir),
        random_state=config.random_state,
        verbose=True,
    )
    fit_started = time.perf_counter()
    model.fit(x_train, y_train)
    fit_wall_seconds = time.perf_counter() - fit_started
    predict_started = time.perf_counter()
    prediction_result = model.predict(
        x_valid,
        output_type=list(config.output_types),
    )
    predict_wall_seconds = time.perf_counter() - predict_started
    if not isinstance(prediction_result, dict) or set(prediction_result) != set(
        OUTPUT_TYPES
    ):
        raise ValueError("TabICL did not return the frozen multi-output structure")
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for output_type in OUTPUT_TYPES:
        raw = np.asarray(prediction_result[output_type], dtype=np.float64)
        if raw.shape != y_valid.shape or not np.isfinite(raw).all():
            raise ValueError(f"TabICL {output_type} prediction is invalid")
        clipped = np.clip(raw, 0.0, capacity)
        predictions[output_type] = (raw, clipped)
        metrics[output_type] = official_group_metrics(
            config.target, y_valid, clipped
        )
    labels: pd.DataFrame = prepared["labels"]
    valid_index = prepared["valid_index"]
    mean_raw, mean_prediction = predictions["mean"]
    median_raw, median_prediction = predictions["median"]
    oof = pd.DataFrame(
        {
            "target": config.target,
            "fold_id": config.fold_id,
            "forecast_kst_dtm": labels.loc[
                valid_index, "forecast_kst_dtm"
            ].to_numpy(),
            "actual": y_valid,
            "prediction": mean_prediction,
            "prediction_raw": mean_raw,
            "prediction_mean": mean_prediction,
            "prediction_mean_raw": mean_raw,
            "prediction_median": median_prediction,
            "prediction_median_raw": median_raw,
        }
    )
    expected = expected_oof_keys(labels)
    expected = expected.loc[
        expected["target"].eq(config.target)
        & expected["fold_id"].eq(config.fold_id)
    ].reset_index(drop=True)
    if config.validation_limit is None:
        assert_oof_keys(oof, expected)
    else:
        assert_oof_keys(oof, expected.iloc[: config.validation_limit].copy())
    oof_key_hash = oof_key_fingerprint(oof)
    oof_path = output_dir / "oof_predictions.csv"
    oof.to_csv(oof_path, index=False)
    fold_metrics = pd.DataFrame(
        [
            {
                "target": config.target,
                "fold_id": config.fold_id,
                "role": config.role,
                "stage": config.stage,
                "output_type": output_type,
                "validation_rows": len(oof),
                "is_full_fold": config.validation_limit is None,
                "official_score": metrics[output_type]["official_score"],
                "official_one_minus_nmae": metrics[output_type][
                    "official_one_minus_nmae"
                ],
                "official_ficr": metrics[output_type]["official_ficr"],
                "mae_kwh": metrics[output_type]["mae"],
                "official_eval_rows": metrics[output_type]["official_eval_rows"],
                "prediction_volume_kwh": float(predictions[output_type][1].sum()),
                "zero_clip_count": int((predictions[output_type][0] < 0.0).sum()),
                "capacity_clip_count": int(
                    (predictions[output_type][0] > capacity).sum()
                ),
            }
            for output_type in OUTPUT_TYPES
        ]
    )
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    selected_set = set(contract.output_columns)
    no_finite_set = set(contract.dropped_no_finite)
    constant_set = set(contract.dropped_constant)
    pd.DataFrame(
        [
            {
                "position": index,
                "feature": column,
                "status": (
                    "kept"
                    if column in selected_set
                    else "dropped_no_finite"
                    if column in no_finite_set
                    else "dropped_constant"
                    if column in constant_set
                    else "unknown"
                ),
            }
            for index, column in enumerate(contract.input_columns)
        ]
    ).to_csv(output_dir / "feature_schema.csv", index=False)
    memory = {
        **_host_memory(torch),
        "prepare_wall_seconds": float(prepared["prepare_wall_seconds"]),
        "fit_wall_seconds": fit_wall_seconds,
        "predict_wall_seconds": predict_wall_seconds,
        "total_model_wall_seconds": fit_wall_seconds + predict_wall_seconds,
        "configured_offload_mode": config.offload_mode,
        "disk_offload_dir": str(config.disk_offload_dir),
        "inference_config": _jsonable_inference_config(model),
    }
    (output_dir / "memory_telemetry.json").write_text(
        json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    runtime_environment = _runtime_environment(torch)
    (output_dir / "runtime_environment.json").write_text(
        json.dumps(runtime_environment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    source_hashes = _source_hashes(config_path, manifest.path)
    train_timestamps = labels.loc[
        prepared["outer_train"], "forecast_kst_dtm"
    ].astype(str).tolist()
    valid_timestamps = oof["forecast_kst_dtm"].astype(str).tolist()
    reproducibility = {
        "exact_identity": {
            "checkpoint_sha256": asset_evidence["checkpoint"]["sha256"],
            "wheel_sha256": asset_evidence["wheel"]["sha256"],
            "config_sha256": file_sha256(config_path.resolve()),
            "feature_name_order_sha256": canonical_sha256(
                list(contract.output_columns)
            ),
            "train_key_sha256": canonical_sha256(train_timestamps),
            "validation_key_sha256": canonical_sha256(valid_timestamps),
            "fold_timestamp_sha256": canonical_sha256(
                {
                    "train": train_timestamps,
                    "validation": valid_timestamps,
                }
            ),
            "oof_key_fingerprint": oof_key_hash,
        },
        "numeric_tolerances": {
            "max_abs_diff_capacity": config.max_abs_diff_capacity_tolerance,
            "mean_abs_diff_capacity": config.mean_abs_diff_capacity_tolerance,
            "official_score_abs_diff": config.official_score_abs_diff_tolerance,
        },
        "rounded_prediction_sha256": {
            output_type: _rounded_prediction_hash(
                predictions[output_type][1],
                capacity,
                config.prediction_round_decimals,
            )
            for output_type in OUTPUT_TYPES
        },
        "prediction_round_decimals": config.prediction_round_decimals,
        "oof_file_sha256": file_sha256(oof_path),
        "source_file_sha256": source_hashes,
        "git_commit": _git_commit(),
        "source_id": os.environ.get("SEAWIND_SOURCE_ID", "unavailable"),
    }
    (output_dir / "reproducibility.json").write_text(
        json.dumps(reproducibility, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    effective_config = {
        **config.public_payload(),
        "fold_schema_version": FOLD_SCHEMA_VERSION,
        "fold_schema_fingerprint": fold_schema_fingerprint(),
        "feature_contract": contract.metadata(),
        "model_manifest_sha256": file_sha256(manifest.path),
        "objective": "unweighted_zero_shot",
        "sample_weight_supported": False,
        "external_x_standard_scaling": False,
    }
    (output_dir / "effective_config.json").write_text(
        json.dumps(effective_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "run_id": config.run_id,
        "status": f"{config.stage.upper()}_COMPLETE_NO_SUBMISSION",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "target": config.target,
        "fold_id": config.fold_id,
        "role": config.role,
        "feature_family": config.feature_family,
        "selected_feature_count": len(contract.input_columns),
        "modeled_feature_count": len(contract.output_columns),
        "train_rows": len(x_train),
        "validation_rows": len(x_valid),
        "is_full_fold": config.validation_limit is None,
        "n_estimators": config.n_estimators,
        "metrics": metrics,
        "memory": memory,
        "runtime_environment": runtime_environment,
        "asset_evidence": asset_evidence,
        "feature_contract": contract.metadata(),
        "reproducibility": reproducibility,
        "portfolio_contract": {
            "anchor_run_id": config.anchor_run_id,
            "blend_weight": config.blend_weight,
            "primary_correction_cap_fraction": config.primary_correction_cap_fraction,
            "shadow_correction_cap_fraction": config.shadow_correction_cap_fraction,
            "tri_blend_promotable": config.tri_blend_promotable,
        },
        "submission_created": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_artifact_request(output_dir)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def prepare_only(config: TabICLRunConfig, data_dir: Path) -> dict[str, Any]:
    prepared = prepare_data(config, data_dir)
    contract: FoldFiniteContract = prepared["finite_contract"]
    result = {
        "run_id": config.run_id,
        "target": config.target,
        "fold_id": config.fold_id,
        "role": config.role,
        "stage": config.stage,
        "selected_feature_count": len(contract.input_columns),
        "modeled_feature_count": len(contract.output_columns),
        "train_rows": len(prepared["x_train"]),
        "validation_rows": len(prepared["x_valid"]),
        "feature_schema_sha256": canonical_sha256(list(contract.output_columns)),
        "feature_contract": contract.metadata(),
        "prepare_wall_seconds": prepared["prepare_wall_seconds"],
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one frozen TabICLv2 target/fold experiment."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "reports/artifacts/tabicl_v1")),
    )
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TabICLRunConfig.from_path(args.config)
    if args.prepare_only:
        prepare_only(config, args.data_dir)
        return
    run(config, args.data_dir, args.output_dir, config_path=args.config)


if __name__ == "__main__":
    main()


__all__ = [
    "TabICLModelManifest",
    "TabICLRunConfig",
    "artifact_request_payload",
    "prepare_data",
    "prepare_only",
    "run",
    "write_artifact_request",
]
