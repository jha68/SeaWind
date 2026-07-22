from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import resource
import time
from typing import Any

import numpy as np
import pandas as pd

from features_xrfm_v1 import XRFMFeaturePreprocessor
from train_xrfm_v1 import (
    _build_model_contract,
    _load_candidate,
    _predict_chunked,
    _resolve_leaf_constructor,
    _resolved_phase_masks,
)
from xrfm_v1_contract import file_sha256, mask_hash


def _directory_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    artifacts = []
    for artifact in sorted(item for item in path.rglob("*") if item.is_file()):
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        artifacts.append(
            {
                "path": str(artifact.relative_to(path)),
                "size_bytes": artifact.stat().st_size,
                "sha256": digest,
            }
        )
    return artifacts


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from xrfm import xRFM

    semantic = json.loads(args.semantic_catalog.read_text(encoding="utf-8"))
    runtime = json.loads(args.runtime_catalog.read_text(encoding="utf-8"))
    if runtime["semantic_catalog_sha256"] != file_sha256(args.semantic_catalog):
        raise ValueError("runtime and semantic catalog hashes do not match")
    if runtime.get("score_observed_before_resolution") is not False:
        raise ValueError("smoke must run before any score observation")
    candidate = _load_candidate(semantic, args.candidate_id)
    labels = pd.read_parquet(args.feature_cache / "labels.parquet")
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    features = pd.read_parquet(
        args.feature_cache / f"{args.target}__{candidate['feature_family']}.parquet"
    )
    train_mask, tune_mask, predict_mask, _ = _resolved_phase_masks(
        labels,
        runtime,
        target=args.target,
        fold_id=args.fold_id,
        phase="inner_w1",
    )
    train_mask &= labels[args.target].notna()
    tune_mask &= labels[args.target].notna()
    if args.kind == "functionality":
        predict_index = labels.index[predict_mask][:128]
    else:
        predict_index = labels.index[predict_mask]
    if not len(predict_index):
        raise ValueError("smoke prediction block is empty")

    preprocessor = XRFMFeaturePreprocessor().fit(features.loc[train_mask])
    x_train_np = preprocessor.transform(features.loc[train_mask])
    x_tune_np = preprocessor.transform(features.loc[tune_mask])
    x_predict_np = preprocessor.transform(features.loc[predict_index])
    y_train_raw = labels.loc[train_mask, args.target].to_numpy(dtype=np.float64)
    y_tune_raw = labels.loc[tune_mask, args.target].to_numpy(dtype=np.float64)
    y_mean = float(y_train_raw.mean())
    y_std = float(y_train_raw.std())
    y_train = ((y_train_raw - y_mean) / y_std).astype(np.float32)
    y_tune = ((y_tune_raw - y_mean) / y_std).astype(np.float32)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device(args.device)
    x_train = torch.tensor(x_train_np, dtype=torch.float32, device=device)
    x_tune = torch.tensor(x_tune_np, dtype=torch.float32, device=device)
    x_predict = torch.tensor(x_predict_np, dtype=torch.float32, device=device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32, device=device)
    y_tune_tensor = torch.tensor(y_tune, dtype=torch.float32, device=device)
    rfm_params, constructor = _build_model_contract(
        semantic, runtime, candidate, seed=args.seed
    )
    rfm_params["fit"]["iters"] = int(args.rfm_iters)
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
    expected_leaf_size = runtime["structures"][candidate["structure"]][
        "actual_resolved_max_leaf_size"
    ]
    if abs(int(model.max_leaf_size) - int(expected_leaf_size)) > 1:
        raise ValueError(
            "smoke resolved leaf size differs from runtime catalog: "
            f"configured={configured_leaf_size}, factor={construction_scaling_factor}, "
            f"actual={model.max_leaf_size}, expected={expected_leaf_size}"
        )

    started = time.perf_counter()
    model.fit(x_train, y_train_tensor, x_tune, y_tune_tensor)
    fit_seconds = time.perf_counter() - started
    chunk_size = int(runtime["prediction_chunk_size"][candidate["feature_family"]])
    started = time.perf_counter()
    prediction = np.asarray(model.predict(x_predict), dtype=np.float64).reshape(-1)
    predict_seconds = time.perf_counter() - started
    if not np.isfinite(prediction).all():
        raise ValueError("smoke prediction contains non-finite values")
    equivalence_rows = min(128, len(x_predict))
    full = np.asarray(model.predict(x_predict[:equivalence_rows])).reshape(-1)
    chunked = _predict_chunked(
        model, x_predict[:equivalence_rows], max(1, equivalence_rows // 3)
    )
    equivalence_max_abs = float(
        np.max(np.abs(full.astype(float) - chunked), initial=0.0)
    )

    peak_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "status": f"{args.kind.upper()}_SMOKE_COMPLETE_NO_SCORE",
        "kind": args.kind,
        "candidate_id": args.candidate_id,
        "target": args.target,
        "fold_id": args.fold_id,
        "seed": args.seed,
        "rows": {
            "train": int(train_mask.sum()),
            "tune": int(tune_mask.sum()),
            "predict": int(len(predict_index)),
        },
        "rfm_iters": int(args.rfm_iters),
        "output_features": int(x_train.shape[1]),
        "actual_resolved_max_leaf_size": int(model.max_leaf_size),
        "configured_max_leaf_size_at_construction": configured_leaf_size,
        "memory_scaling_factor_at_construction": construction_scaling_factor,
        "leaf_count": int(len(model.collect_best_agops())),
        "fit_wall_seconds": fit_seconds,
        "predict_wall_seconds": predict_seconds,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "host_peak_rss_bytes": peak_kib * 1024,
        "prediction_finite": True,
        "prediction_sha256": hashlib.sha256(
            prediction.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "full_chunk_equivalence_rows": equivalence_rows,
        "full_chunk_max_abs_diff": equivalence_max_abs,
        "full_chunk_equivalent_at_1e_7": equivalence_max_abs <= 1e-7,
        "train_key_sha256": mask_hash(labels, train_mask),
        "tune_key_sha256": mask_hash(labels, tune_mask),
        "prediction_key_sha256": hashlib.sha256(
            labels.loc[predict_index, "forecast_kst_dtm"]
            .astype(str)
            .str.cat(sep="\n")
            .encode("utf-8")
        ).hexdigest(),
        "semantic_catalog_sha256": file_sha256(args.semantic_catalog),
        "runtime_catalog_sha256": file_sha256(args.runtime_catalog),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "xrfm", "kermac", "cuda-core")
        },
        "torch_cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device),
        "jit_cache_root": str(args.jit_cache_root.resolve()),
        "jit_cache_manifest": _directory_manifest(args.jit_cache_root),
        "validation_labels_accessed_for_scoring": False,
        "score_metric": None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run score-blind xRFM smoke.")
    parser.add_argument("--kind", choices=("functionality", "scale"), required=True)
    parser.add_argument("--semantic-catalog", type=Path, required=True)
    parser.add_argument("--runtime-catalog", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--fold-id", required=True)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--rfm-iters", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--jit-cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())


__all__ = ["run"]
