from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configured_for_target(target: int, scaling_factor: float) -> int:
    center = max(1, round(target / scaling_factor))
    candidates = range(max(1, center - 8), center + 9)
    configured = min(
        candidates,
        key=lambda value: (abs(int(value * scaling_factor) - target), abs(value - center)),
    )
    resolved = int(configured * scaling_factor)
    if abs(resolved - target) > 1:
        raise RuntimeError(
            f"cannot resolve target leaf size {target}: configured={configured}, "
            f"factor={scaling_factor}, resolved={resolved}"
        )
    return configured


def resolve_runtime(
    semantic_path: Path,
    output_path: Path,
    *,
    device: str,
    jit_cache_path: Path,
) -> dict[str, Any]:
    import torch
    from xrfm import xRFM
    from xrfm.rfm_src.gpu_utils import memory_scaling_factor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen xRFM runtime")
    if torch.version.cuda is None or int(torch.version.cuda.split(".")[0]) != 12:
        raise RuntimeError(f"xRFM V1 requires a CUDA 12.x torch build, got {torch.version.cuda}")

    semantic = json.loads(Path(semantic_path).read_text(encoding="utf-8"))
    torch_device = torch.device(device)
    scaling_factor = float(memory_scaling_factor(torch_device, quadratic=True))
    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    structures: dict[str, Any] = {}
    constructor = semantic["shared_constructor"]
    for name, structure in semantic["structures"].items():
        target = int(structure["target_resolved_max_leaf_size"])
        configured = _configured_for_target(target, scaling_factor)
        probe = xRFM(
            rfm_params=copy.deepcopy(
                {
                    "model": {
                        "kernel": "l2",
                        "bandwidth": 10.0,
                        "exponent": 1.0,
                        "diag": True,
                        "bandwidth_mode": "constant",
                    },
                    "fit": {
                        "reg": 1e-3,
                        "iters": 0,
                        "M_batch_size": 64,
                        "verbose": False,
                        "early_stop_rfm": False,
                    },
                }
            ),
            max_leaf_size=configured,
            device=torch_device,
            n_trees=constructor["n_trees"],
            n_tree_iters=constructor["n_tree_iters"],
            number_of_splits=constructor["number_of_splits"],
            split_method=constructor["split_method"],
            tuning_metric=constructor["tuning_metric"],
            refill_size=constructor["refill_size"],
            overlap_fraction=constructor["overlap_fraction"],
            use_temperature_tuning=constructor["use_temperature_tuning"],
            split_temperature=constructor["split_temperature"],
            time_limit_s=constructor["time_limit_s"],
            random_state=0,
            verbose=False,
        )
        actual = int(probe.max_leaf_size)
        if abs(actual - target) > 1:
            raise RuntimeError(
                f"resolved leaf assertion failed for {name}: target={target}, "
                f"configured={configured}, actual={actual}"
            )
        structures[name] = {
            "target_resolved_max_leaf_size": target,
            "configured_max_leaf_size_at_empty_gpu_calibration": configured,
            "actual_resolved_max_leaf_size": actual,
            "scoring_constructor_strategy": "recalculate_configured_immediately_before_model_construction",
        }

    distributions = {
        distribution.metadata["Name"]: distribution.version
        for distribution in importlib.metadata.distributions()
        if distribution.metadata["Name"]
        in {"xrfm", "kermac", "cuda-core", "torch", "numpy", "scikit-learn"}
    }
    runtime = {
        "schema_version": 1,
        "semantic_catalog_path": str(semantic_path),
        "semantic_catalog_sha256": file_sha256(semantic_path),
        "resolved_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(torch_device),
        "cuda_runtime": torch.version.cuda,
        "torch_version": torch.__version__,
        "free_gpu_memory_bytes_at_resolution": int(free_bytes),
        "total_gpu_memory_bytes": int(total_bytes),
        "memory_scaling_factor": scaling_factor,
        "structures": structures,
        "m_batch_size": {
            "neural_compact_v1:l2_reference": 4096,
            "neural_compact_v1:lpq_reference": 256,
            "spatial_full:l2_reference": 2048,
            "spatial_full:lpq_reference": 128
        },
        "prediction_chunk_size": {
            "neural_compact_v1": 2048,
            "spatial_full": 1024
        },
        "gpu_process_batch": 1,
        "kermac_jit": {
            "cache_path": str(Path(jit_cache_path).resolve()),
            "precompiled_functionality_smoke": False,
            "cache_metadata": None
        },
        "resolved_distributions": distributions,
        "score_observed_before_resolution": False
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve xRFM GPU-dependent runtime catalog.")
    parser.add_argument(
        "--semantic-catalog",
        type=Path,
        default=Path("configs/xrfm_v1_candidate_catalog_semantic.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--jit-cache", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = resolve_runtime(
        args.semantic_catalog,
        args.output,
        device=args.device,
        jit_cache_path=args.jit_cache,
    )
    print(json.dumps(runtime, ensure_ascii=False))


if __name__ == "__main__":
    main()


__all__ = ["_configured_for_target", "file_sha256", "resolve_runtime"]
