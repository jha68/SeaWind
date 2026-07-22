from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from xrfm_v1_contract import file_sha256


REQUIRED_FUNCTIONALITY = {
    "compact_global_l2",
    "compact_global_lpq",
    "full_local_l2",
    "full_local_lpq",
}
REQUIRED_SCALE = {"full_local_lpq"}


def finalize(runtime_path: Path, smoke_paths: list[Path]) -> dict:
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    if runtime.get("score_observed_before_resolution") is not False:
        raise ValueError("runtime cannot be finalized after score observation")
    smokes = [json.loads(path.read_text(encoding="utf-8")) for path in smoke_paths]
    for path, smoke in zip(smoke_paths, smokes, strict=True):
        if smoke["runtime_catalog_sha256"] != file_sha256(runtime_path):
            raise ValueError(f"smoke is bound to a different runtime catalog: {path}")
        if not smoke["prediction_finite"] or smoke["score_metric"] is not None:
            raise ValueError(f"invalid score-blind smoke result: {path}")
    functionality = {
        smoke["candidate_id"] for smoke in smokes if smoke["kind"] == "functionality"
    }
    scale = {smoke["candidate_id"] for smoke in smokes if smoke["kind"] == "scale"}
    if not REQUIRED_FUNCTIONALITY.issubset(functionality):
        raise ValueError("required functionality smoke matrix is incomplete")
    if not REQUIRED_SCALE.issubset(scale):
        raise ValueError("required scale smoke is incomplete")
    scale_results = [smoke for smoke in smokes if smoke["kind"] == "scale"]
    worst_peak = max(smoke["cuda_peak_reserved_bytes"] for smoke in scale_results)
    total_gpu = int(runtime["total_gpu_memory_bytes"])
    if worst_peak >= int(total_gpu * 0.80):
        raise ValueError("scale smoke exceeds frozen 80% GPU-memory ceiling")
    runtime["kermac_jit"] = {
        "cache_path": smokes[-1]["jit_cache_root"],
        "precompiled_functionality_smoke": True,
        "cache_metadata": smokes[-1]["jit_cache_manifest"],
    }
    equivalence_max_abs = max(
        smoke["full_chunk_max_abs_diff"] for smoke in smokes
    )
    runtime["prediction_mode"] = (
        "chunked" if equivalence_max_abs <= 1e-7 else "full"
    )
    runtime["smoke_contract"] = {
        "finalized_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "score_blind": True,
        "functionality_candidates": sorted(functionality),
        "scale_candidates": sorted(scale),
        "worst_scale_cuda_peak_reserved_bytes": worst_peak,
        "worst_scale_host_peak_rss_bytes": max(
            smoke["host_peak_rss_bytes"] for smoke in scale_results
        ),
        "scale_parallelism_allowed": False,
        "full_chunk_equivalence_max_abs": equivalence_max_abs,
        "smoke_artifacts": [
            {"path": str(path), "sha256": file_sha256(path)}
            for path in smoke_paths
        ],
    }
    runtime["runtime_finalized_before_score"] = True
    runtime_path.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze xRFM runtime after smoke.")
    parser.add_argument("--runtime-catalog", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, nargs="+", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(
            finalize(args.runtime_catalog, args.smoke),
            ensure_ascii=False,
        )
    )


__all__ = ["finalize"]
