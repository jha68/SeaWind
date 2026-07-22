from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from features_xrfm_v1 import XRFMFeaturePreprocessor
from validation_gbdt_v2 import official_group_metrics
from validation_gbdt_v3 import fold_masks, rolling_fold_definitions
from xrfm_v1_contract import canonical_sha256, file_sha256, mask_hash
from resolve_xrfm_runtime import _configured_for_target


PHASE_TO_MASKS = {
    "inner_w1": ("w1_train", "w1_tune", "w1_score"),
    "inner_w2": ("w2_train", "w2_tune", "w2_score"),
    "outer": ("outer_train_fit", "outer_tune", "outer_score"),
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


def _host_memory(torch_module: Any) -> dict[str, int]:
    peak_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        import psutil

        current = int(psutil.Process().memory_info().rss)
        available = int(psutil.virtual_memory().available)
        total = int(psutil.virtual_memory().total)
    except ImportError:
        current = available = total = -1
    return {
        "current_rss_bytes": current,
        "peak_rss_bytes": peak_kib * 1024,
        "host_available_bytes_at_capture": available,
        "host_total_bytes": total,
        "cuda_peak_allocated_bytes": int(torch_module.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch_module.cuda.max_memory_reserved()),
    }


def _runtime_environment(torch_module: Any) -> dict[str, Any]:
    versions = {}
    for package in (
        "xrfm",
        "kermac",
        "cuda-core",
        "numpy",
        "scipy",
        "scikit-learn",
        "pandas",
        "pyarrow",
    ):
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
        "tf32_matmul": bool(torch_module.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch_module.backends.cudnn.allow_tf32),
        "deterministic_algorithms": bool(
            torch_module.are_deterministic_algorithms_enabled()
        ),
        "cudnn_benchmark": bool(torch_module.backends.cudnn.benchmark),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _select_fold(target: str, fold_id: str):
    matches = [
        fold
        for fold in rolling_fold_definitions()
        if fold.target == target and fold.fold_id == fold_id
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one frozen fold for {target}/{fold_id}")
    return matches[0]


def _timestamp_mask(labels: pd.DataFrame, start: str | None, end: str) -> pd.Series:
    timestamps = pd.to_datetime(labels["forecast_kst_dtm"])
    mask = timestamps.lt(pd.Timestamp(end))
    if start is not None:
        mask &= timestamps.ge(pd.Timestamp(start))
    return mask


def _resolved_phase_masks(
    labels: pd.DataFrame,
    runtime: dict[str, Any],
    *,
    target: str,
    fold_id: str,
    phase: str,
) -> tuple[pd.Series, pd.Series, pd.Series, dict[str, str]]:
    key = f"{target}:{fold_id}"
    resolved = runtime.get("resolved_windows", {}).get(key)
    if not resolved:
        raise ValueError(f"runtime catalog has no frozen windows for {key}")
    boundaries = resolved["boundaries"]
    fold = _select_fold(target, fold_id)
    outer_train, outer_valid = fold_masks(labels, fold)
    masks: dict[str, pd.Series] = {}
    if phase in {"inner_w1", "inner_w2"}:
        masks.update({
        "w1_train": outer_train
        & _timestamp_mask(labels, None, boundaries["w1_train_end_exclusive"]),
        "w1_tune": outer_train
        & _timestamp_mask(
            labels,
            boundaries["w1_tune_start"],
            boundaries["w1_tune_end_exclusive"],
        ),
        "w1_score": outer_train
        & _timestamp_mask(
            labels,
            boundaries["w1_score_start"],
            boundaries["w1_score_end_exclusive"],
        ),
        "w2_train": outer_train
        & _timestamp_mask(labels, None, boundaries["w2_train_end_exclusive"]),
        "w2_tune": outer_train
        & _timestamp_mask(
            labels,
            boundaries["w2_tune_start"],
            boundaries["w2_tune_end_exclusive"],
        ),
        "w2_score": outer_train
        & _timestamp_mask(
            labels,
            boundaries["w2_score_start"],
            boundaries["w2_score_end_exclusive"],
        ),
        })
    if phase == "outer":
        masks.update({
        "outer_train_fit": outer_train
        & _timestamp_mask(
            labels, None, boundaries["outer_fit_train_end_exclusive"]
        ),
        "outer_tune": outer_train
        & _timestamp_mask(
            labels,
            boundaries["outer_fit_tune_start"],
            boundaries["outer_fit_tune_end_exclusive"],
        ),
        "outer_score": outer_valid,
        })
    for name, mask in masks.items():
        expected_hash = resolved["key_hashes"][name]
        actual_hash = mask_hash(labels, mask)
        if actual_hash != expected_hash:
            raise ValueError(f"frozen window key hash mismatch for {key}/{name}")
    train_name, tune_name, score_name = PHASE_TO_MASKS[phase]
    return masks[train_name], masks[tune_name], masks[score_name], boundaries


def _load_candidate(semantic: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    matches = [
        candidate
        for candidate in semantic["candidates"]
        if candidate["candidate_id"] == candidate_id
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one candidate {candidate_id}")
    return copy.deepcopy(matches[0])


def _build_model_contract(
    semantic: dict[str, Any],
    runtime: dict[str, Any],
    candidate: dict[str, Any],
    *,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = copy.deepcopy(semantic["profiles"][candidate["profile"]])
    shared = semantic["shared_constructor"]
    structure = runtime["structures"][candidate["structure"]]
    m_batch_key = f"{candidate['feature_family']}:{candidate['profile']}"
    m_batch_size = int(runtime["m_batch_size"][m_batch_key])
    model_params = {
        "kernel": profile["kernel"],
        "bandwidth": float(profile["bandwidth"]),
        "exponent": float(profile["exponent"]),
        "norm_p": float(profile["resolved_norm_p"]),
        "bandwidth_mode": profile["bandwidth_mode"],
        "diag": bool(profile["diag"]),
        "fast_categorical": True,
    }
    fit_params = {
        "reg": float(profile["reg"]),
        "iters": int(shared["rfm_iters"]),
        "verbose": True,
        "early_stop_rfm": True,
        "early_stop_multiplier": float(shared["early_stop_multiplier"]),
        "get_agop_best_model": bool(shared["get_agop_best_model"]),
        "return_best_params": bool(shared["return_best_params"]),
        "M_batch_size": m_batch_size,
    }
    split_rfm_params = {
        "model": copy.deepcopy(model_params),
        "fit": {
            "reg": float(profile["reg"]),
            "iters": 0,
            "verbose": True,
            "early_stop_rfm": False,
            "get_agop_best_model": True,
            "return_best_params": False,
            "M_batch_size": m_batch_size,
        },
    }
    constructor = {
        "max_leaf_size": int(
            structure.get(
                "configured_max_leaf_size_at_empty_gpu_calibration",
                structure.get("configured_max_leaf_size"),
            )
        ),
        "n_trees": int(shared["n_trees"]),
        "n_tree_iters": int(shared["n_tree_iters"]),
        "number_of_splits": shared["number_of_splits"],
        "split_method": shared["split_method"],
        "tuning_metric": shared["tuning_metric"],
        "refill_size": int(shared["refill_size"]),
        "overlap_fraction": float(shared["overlap_fraction"]),
        "use_temperature_tuning": bool(shared["use_temperature_tuning"]),
        "split_temperature": shared["split_temperature"],
        "time_limit_s": shared["time_limit_s"],
        "default_rfm_params": split_rfm_params,
        "random_state": int(seed),
        "verbose": True,
    }
    return {"model": model_params, "fit": fit_params}, constructor


def _resolve_leaf_constructor(
    constructor: dict[str, Any],
    semantic: dict[str, Any],
    candidate: dict[str, Any],
    device: Any,
) -> tuple[float, int]:
    """Set configured size at the exact construction point; freeze resolved size."""
    from xrfm.rfm_src.gpu_utils import memory_scaling_factor

    target = int(
        semantic["structures"][candidate["structure"]][
            "target_resolved_max_leaf_size"
        ]
    )
    scaling_factor = float(memory_scaling_factor(device, quadratic=True))
    configured = _configured_for_target(target, scaling_factor)
    constructor["max_leaf_size"] = configured
    return scaling_factor, configured


def _predict_chunked(model: Any, x: np.ndarray, chunk_size: int) -> np.ndarray:
    parts = [
        np.asarray(model.predict(x[start : start + chunk_size]), dtype=np.float64)
        for start in range(0, len(x), chunk_size)
    ]
    prediction = np.concatenate(parts, axis=0).reshape(-1)
    if len(prediction) != len(x):
        raise ValueError("xRFM chunked prediction length mismatch")
    return prediction


def _tree_diagnostics(
    model: Any, x_train: Any, x_tune: Any, output_columns: list[str]
) -> dict[str, Any]:
    import torch

    def agop_diagonal(matrix: Any) -> np.ndarray:
        tensor = matrix.detach().float().cpu()
        if tensor.ndim == 1:
            return tensor.numpy()
        if tensor.ndim == 2:
            return torch.diagonal(tensor).numpy()
        raise ValueError(f"unsupported AGOP rank for diagnostics: {tensor.ndim}")

    leaves: list[dict[str, Any]] = []
    splits: list[dict[str, Any]] = []

    def walk(node: dict[str, Any], train_idx: torch.Tensor, tune_idx: torch.Tensor, path: str) -> None:
        if node["type"] == "leaf":
            stored = node.get("train_indices")
            stored_cpu = (
                stored.detach().cpu().numpy().astype(np.int64)
                if torch.is_tensor(stored)
                else np.asarray([], dtype=np.int64)
            )
            routed = int(len(train_idx))
            post_train = int(len(stored_cpu))
            refilled = max(0, routed - post_train)
            leaves.append(
                {
                    "path": path,
                    "routed_train_rows": routed,
                    "post_refill_train_rows": post_train,
                    "refilled_rows": refilled,
                    "original_tune_rows": int(len(tune_idx)),
                    "final_tune_rows_estimate": int(len(tune_idx) + refilled),
                    "train_indices_sha256": hashlib.sha256(
                        stored_cpu.astype("<i8", copy=False).tobytes()
                    ).hexdigest(),
                }
            )
            return
        direction = node["split_direction"]
        point = node["split_point"]
        train_left = (x_train[train_idx] @ direction) <= point
        tune_left = (x_tune[tune_idx] @ direction) <= point
        absolute = direction.detach().abs().cpu().numpy()
        top = np.argsort(-absolute)[:10]
        splits.append(
            {
                "path": path,
                "direction_l2_norm": float(torch.linalg.vector_norm(direction).item()),
                "top_absolute_loadings": [
                    {
                        "feature": output_columns[int(index)],
                        "loading": float(direction[int(index)].detach().cpu().item()),
                    }
                    for index in top
                ],
            }
        )
        walk(
            node["left"],
            train_idx[train_left],
            tune_idx[tune_left],
            path + "L",
        )
        walk(
            node["right"],
            train_idx[~train_left],
            tune_idx[~tune_left],
            path + "R",
        )

    for tree_index, tree in enumerate(model.trees):
        walk(
            tree,
            torch.arange(len(x_train), device=x_train.device),
            torch.arange(len(x_tune), device=x_tune.device),
            f"T{tree_index}",
        )
    agops = []
    for index, matrix in enumerate(model.collect_best_agops()):
        diagonal = agop_diagonal(matrix)
        top = np.argsort(-diagonal)[:10]
        agops.append(
            {
                "leaf_index": index,
                "top_diagonal_features": [
                    {
                        "feature": output_columns[int(feature_index)],
                        "value": float(diagonal[int(feature_index)]),
                    }
                    for feature_index in top
                ],
            }
        )
    weights = np.asarray(
        [leaf["post_refill_train_rows"] for leaf in leaves], dtype=np.float64
    )
    global_importance: list[dict[str, Any]] = []
    if agops and len(agops) == len(leaves) and weights.sum() > 0:
        matrices = model.collect_best_agops()
        weighted = sum(
            agop_diagonal(matrix) * weight
            for matrix, weight in zip(matrices, weights, strict=True)
        ) / weights.sum()
        top = np.argsort(-weighted)[:30]
        global_importance = [
            {
                "feature": output_columns[int(feature_index)],
                "value": float(weighted[int(feature_index)]),
            }
            for feature_index in top
        ]
    return {
        "leaf_count": len(leaves),
        "split_count": len(splits),
        "leaves": leaves,
        "splits": splits,
        "leaf_agop_top_features": agops,
        "global_weighted_agop_diagonal_top_features": global_importance,
    }


def _tariff_band(actual: np.ndarray, prediction: np.ndarray, capacity: float) -> np.ndarray:
    error = np.abs(prediction - actual) / capacity
    return np.where(error <= 0.06, 4, np.where(error <= 0.08, 3, 0)).astype(int)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from xrfm import xRFM

    if not torch.cuda.is_available():
        raise RuntimeError("xRFM V1 requires CUDA")
    semantic = json.loads(args.semantic_catalog.read_text(encoding="utf-8"))
    runtime = json.loads(args.runtime_catalog.read_text(encoding="utf-8"))
    window_catalog_path = args.window_catalog or args.runtime_catalog
    window_runtime = json.loads(window_catalog_path.read_text(encoding="utf-8"))
    if runtime["semantic_catalog_sha256"] != file_sha256(args.semantic_catalog):
        raise ValueError("runtime and semantic catalog hashes do not match")
    if runtime.get("score_observed_before_resolution") is not False:
        raise ValueError("runtime catalog records score observation before resolution")
    candidate = _load_candidate(semantic, args.candidate_id)
    if args.window_catalog is not None:
        if args.phase != "outer":
            raise ValueError("an expansion window catalog is only valid for outer phase")
        if window_runtime.get("base_runtime_catalog_sha256") != file_sha256(
            args.runtime_catalog
        ):
            raise ValueError("expansion window catalog is bound to another runtime")
        if window_runtime.get("selected_candidate_id") != args.candidate_id:
            raise ValueError("expansion candidate differs from frozen G3 selection")
    labels = pd.read_parquet(args.feature_cache / "labels.parquet")
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    features = pd.read_parquet(
        args.feature_cache
        / f"{args.target}__{candidate['feature_family']}.parquet"
    )
    if len(labels) != len(features) or not labels.index.equals(features.index):
        raise ValueError("xRFM cached labels and features are not aligned")
    train_mask, tune_mask, score_mask, boundaries = _resolved_phase_masks(
        labels,
        window_runtime,
        target=args.target,
        fold_id=args.fold_id,
        phase=args.phase,
    )
    if not labels.loc[train_mask, args.target].notna().all():
        train_mask &= labels[args.target].notna()
    tune_mask &= labels[args.target].notna()
    score_mask &= labels[args.target].notna()
    if (train_mask & tune_mask).any() or (train_mask & score_mask).any() or (tune_mask & score_mask).any():
        raise ValueError("xRFM train/tune/score masks overlap")
    if labels.loc[tune_mask, "forecast_kst_dtm"].max() >= labels.loc[
        score_mask, "forecast_kst_dtm"
    ].min():
        raise ValueError("xRFM tune window is not strictly before score window")

    preprocessor = XRFMFeaturePreprocessor().fit(features.loc[train_mask])
    x_train_np = preprocessor.transform(features.loc[train_mask])
    x_tune_np = preprocessor.transform(features.loc[tune_mask])
    x_score_np = preprocessor.transform(features.loc[score_mask])
    y_train_raw = labels.loc[train_mask, args.target].to_numpy(dtype=np.float64)
    y_tune_raw = labels.loc[tune_mask, args.target].to_numpy(dtype=np.float64)
    y_score = labels.loc[score_mask, args.target].to_numpy(dtype=np.float64)
    y_mean = float(y_train_raw.mean())
    y_std = float(y_train_raw.std())
    if not np.isfinite(y_std) or y_std <= 0:
        raise ValueError("xRFM target standard deviation is invalid")
    y_train = ((y_train_raw - y_mean) / y_std).astype(np.float32)
    y_tune = ((y_tune_raw - y_mean) / y_std).astype(np.float32)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device(args.device)
    x_train = torch.tensor(x_train_np, dtype=torch.float32, device=device)
    x_tune = torch.tensor(x_tune_np, dtype=torch.float32, device=device)
    x_score = torch.tensor(x_score_np, dtype=torch.float32, device=device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32, device=device)
    y_tune_tensor = torch.tensor(y_tune, dtype=torch.float32, device=device)
    rfm_params, constructor = _build_model_contract(
        semantic, runtime, candidate, seed=args.seed
    )
    categorical_info = preprocessor.categorical_info(torch, device)
    construction_scaling_factor, configured_leaf_size = _resolve_leaf_constructor(
        constructor, semantic, candidate, device
    )
    model = xRFM(
        rfm_params=copy.deepcopy(rfm_params),
        device=device,
        categorical_info=categorical_info,
        **constructor,
    )
    expected_resolved = runtime["structures"][candidate["structure"]][
        "actual_resolved_max_leaf_size"
    ]
    if abs(int(model.max_leaf_size) - int(expected_resolved)) > 1:
        raise ValueError(
            "xRFM actual resolved leaf size differs from runtime catalog: "
            f"configured={configured_leaf_size}, factor={construction_scaling_factor}, "
            f"actual={model.max_leaf_size}, expected={expected_resolved}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fit_started = time.perf_counter()
    model.fit(x_train, y_train_tensor, x_tune, y_tune_tensor)
    fit_wall_seconds = time.perf_counter() - fit_started
    chunk_size = int(runtime["prediction_chunk_size"][candidate["feature_family"]])
    predict_started = time.perf_counter()
    prediction_mode = runtime.get("prediction_mode", "full")
    if prediction_mode == "chunked":
        prediction_standardized = _predict_chunked(model, x_score, chunk_size)
    elif prediction_mode == "full":
        prediction_standardized = np.asarray(
            model.predict(x_score), dtype=np.float64
        ).reshape(-1)
    else:
        raise ValueError(f"unsupported frozen prediction mode: {prediction_mode}")
    predict_wall_seconds = time.perf_counter() - predict_started
    equivalence_rows = min(128, len(x_score))
    full_equivalence = np.asarray(
        model.predict(x_score[:equivalence_rows]), dtype=np.float64
    ).reshape(-1)
    chunk_equivalence = _predict_chunked(
        model, x_score[:equivalence_rows], max(1, equivalence_rows // 3)
    )
    equivalence_max_abs = float(
        np.max(np.abs(full_equivalence - chunk_equivalence), initial=0.0)
    )
    if prediction_mode == "chunked" and equivalence_max_abs > 1e-7:
        raise ValueError("xRFM frozen chunk mode failed equivalence gate")
    raw_prediction = prediction_standardized * y_std + y_mean
    capacity = float(CAPACITY_KWH[args.target])
    prediction = np.clip(raw_prediction, 0.0, capacity)
    if not np.isfinite(prediction).all():
        raise ValueError("xRFM prediction contains non-finite values")
    metrics = official_group_metrics(args.target, y_score, prediction)
    tariff = _tariff_band(y_score, prediction, capacity)
    output = pd.DataFrame(
        {
            "target": args.target,
            "fold_id": args.fold_id,
            "phase": args.phase,
            "candidate_id": args.candidate_id,
            "seed": args.seed,
            "forecast_kst_dtm": labels.loc[score_mask, "forecast_kst_dtm"].to_numpy(),
            "actual": y_score,
            "prediction_raw": raw_prediction,
            "prediction": prediction,
            "tariff_band": tariff,
        }
    )
    output_path = args.output_dir / "predictions.csv"
    output.to_csv(output_path, index=False)
    tree_diagnostics = _tree_diagnostics(
        model, x_train, x_tune, preprocessor.output_columns
    )
    feature_metadata = preprocessor.metadata()
    pd.DataFrame(feature_metadata["feature_schema"]).to_json(
        args.output_dir / "feature_schema.json",
        orient="records",
        force_ascii=False,
        indent=2,
    )
    memory = {
        **_host_memory(torch),
        "fit_wall_seconds": fit_wall_seconds,
        "predict_wall_seconds": predict_wall_seconds,
        "total_model_wall_seconds": fit_wall_seconds + predict_wall_seconds,
    }
    runtime_environment = _runtime_environment(torch)
    reproducibility = {
        "exact_identity": {
            "semantic_catalog_sha256": file_sha256(args.semantic_catalog),
            "runtime_catalog_sha256": file_sha256(args.runtime_catalog),
            "window_catalog_sha256": file_sha256(window_catalog_path),
            "feature_cache_manifest_sha256": file_sha256(
                args.feature_cache / "manifest.json"
            ),
            "feature_name_order_sha256": feature_metadata[
                "feature_name_order_sha256"
            ],
            "feature_schema_sha256": feature_metadata["feature_schema_sha256"],
            "train_key_sha256": mask_hash(labels, train_mask),
            "tune_key_sha256": mask_hash(labels, tune_mask),
            "score_key_sha256": mask_hash(labels, score_mask),
        },
        "numeric_tolerances": {
            "prediction_max_abs_capacity": 1e-5,
            "official_score_abs_diff": 1e-7,
        },
        "rounded_prediction_sha256": hashlib.sha256(
            np.round(prediction / capacity, decimals=7)
            .astype("<f8", copy=False)
            .tobytes()
        ).hexdigest(),
        "full_chunk_equivalence_rows": equivalence_rows,
        "full_chunk_max_abs_diff_standardized": equivalence_max_abs,
        "tariff_band_sha256": hashlib.sha256(
            tariff.astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "score_row_key_sha256": canonical_sha256(
            output["forecast_kst_dtm"].astype(str).tolist()
        ),
    }
    summary = {
        "schema_version": 1,
        "run_id": args.run_id,
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "status": f"{args.phase.upper()}_COMPLETE_NO_SUBMISSION",
        "target": args.target,
        "fold_id": args.fold_id,
        "phase": args.phase,
        "candidate": candidate,
        "seed": args.seed,
        "rows": {
            "train": int(train_mask.sum()),
            "tune": int(tune_mask.sum()),
            "score": int(score_mask.sum()),
        },
        "window_boundaries": boundaries,
        "metrics": metrics,
        "prediction": {
            "zero_clip_count": int((raw_prediction < 0).sum()),
            "capacity_clip_count": int((raw_prediction > capacity).sum()),
            "volume_kwh": float(prediction.sum()),
            "tariff_band_counts": {
                str(band): int(count)
                for band, count in zip(
                    *np.unique(tariff, return_counts=True), strict=True
                )
            },
        },
        "model_contract": {
            "rfm_params": rfm_params,
            "constructor": constructor,
            "target_resolved_max_leaf_size": semantic["structures"][
                candidate["structure"]
            ]["target_resolved_max_leaf_size"],
            "actual_resolved_max_leaf_size": int(model.max_leaf_size),
            "configured_max_leaf_size_at_construction": configured_leaf_size,
            "memory_scaling_factor_at_construction": construction_scaling_factor,
            "prediction_chunk_size": chunk_size,
            "prediction_mode": prediction_mode,
            "target_mean": y_mean,
            "target_std": y_std,
        },
        "feature_contract": feature_metadata,
        "tree_diagnostics": tree_diagnostics,
        "memory": memory,
        "runtime_environment": runtime_environment,
        "reproducibility": reproducibility,
        "git_commit": _git_commit(),
        "submission_created": False,
    }
    for filename, payload in (
        ("summary.json", summary),
        ("memory_telemetry.json", memory),
        ("runtime_environment.json", runtime_environment),
        ("reproducibility.json", reproducibility),
        ("tree_diagnostics.json", tree_diagnostics),
    ):
        (args.output_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one frozen xRFM V1 fit.")
    parser.add_argument("--semantic-catalog", type=Path, required=True)
    parser.add_argument("--runtime-catalog", type=Path, required=True)
    parser.add_argument("--window-catalog", type=Path)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--fold-id", required=True)
    parser.add_argument("--phase", choices=sorted(PHASE_TO_MASKS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()


__all__ = [
    "PHASE_TO_MASKS",
    "_build_model_contract",
    "_load_candidate",
    "_resolved_phase_masks",
    "run",
]
