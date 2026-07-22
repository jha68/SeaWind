from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from xrfm_v1_contract import canonical_sha256, file_sha256


def _summaries(root: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        candidate_id = summary["candidate"]["candidate_id"]
        if candidate_id in found:
            raise ValueError(f"duplicate candidate summary: {candidate_id}")
        found[candidate_id] = (path, summary)
    return found


def _tie_key(summary: dict[str, Any]) -> tuple[Any, ...]:
    candidate = summary["candidate"]
    return (
        candidate["feature_family"] != "neural_compact_v1",
        not candidate["profile"].startswith("l2"),
        candidate["structure"] != "global",
        summary["memory"]["cuda_peak_reserved_bytes"],
        summary["memory"]["total_model_wall_seconds"],
        candidate["candidate_id"],
    )


def select_w1(
    semantic_path: Path, w1_root: Path, output_path: Path
) -> dict[str, Any]:
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    summaries = _summaries(w1_root)
    expected = {candidate["candidate_id"] for candidate in semantic["candidates"]}
    if set(summaries) != expected:
        raise ValueError("W1 must contain the complete frozen eight-candidate catalog")
    keep = int(semantic["selection_contract"]["w1_keep_top_k"])
    ranked = sorted(
        summaries,
        key=lambda candidate_id: (
            -summaries[candidate_id][1]["metrics"]["official_score"],
            _tie_key(summaries[candidate_id][1]),
        ),
    )
    payload = {
        "schema_version": 1,
        "stage": "w1",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "semantic_catalog_sha256": file_sha256(semantic_path),
        "source_root": str(w1_root),
        "ranked_candidates": [
            {
                "rank": index + 1,
                "candidate_id": candidate_id,
                "official_score": summaries[candidate_id][1]["metrics"][
                    "official_score"
                ],
                "summary_sha256": file_sha256(summaries[candidate_id][0]),
            }
            for index, candidate_id in enumerate(ranked)
        ],
        "kept_candidate_ids": ranked[:keep],
    }
    payload["selection_sha256"] = canonical_sha256(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return payload


def select_w2(
    semantic_path: Path,
    w1_root: Path,
    w2_root: Path,
    w1_selection_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    w1_selection = json.loads(w1_selection_path.read_text(encoding="utf-8"))
    w1 = _summaries(w1_root)
    w2 = _summaries(w2_root)
    kept = w1_selection["kept_candidate_ids"]
    if set(w2) != set(kept):
        raise ValueError("W2 summaries must equal the frozen W1 top-k")
    penalty = float(semantic["selection_contract"]["robust_std_penalty"])
    tolerance = float(semantic["selection_contract"]["selection_tolerance"])
    rows = []
    for candidate_id in kept:
        values = [
            float(w1[candidate_id][1]["metrics"]["official_score"]),
            float(w2[candidate_id][1]["metrics"]["official_score"]),
        ]
        rows.append(
            {
                "candidate_id": candidate_id,
                "w1_official_score": values[0],
                "w2_official_score": values[1],
                "mean_official_score": fmean(values),
                "std_official_score": pstdev(values),
                "robust_score": fmean(values) - penalty * pstdev(values),
                "w1_summary_sha256": file_sha256(w1[candidate_id][0]),
                "w2_summary_sha256": file_sha256(w2[candidate_id][0]),
            }
        )
    best_robust = max(row["robust_score"] for row in rows)
    within_tolerance = [
        row for row in rows if best_robust - row["robust_score"] <= tolerance
    ]
    selected = min(
        within_tolerance, key=lambda row: _tie_key(w2[row["candidate_id"]][1])
    )["candidate_id"]
    rows.sort(key=lambda row: (-row["robust_score"], row["candidate_id"]))
    payload = {
        "schema_version": 1,
        "stage": "w2",
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "semantic_catalog_sha256": file_sha256(semantic_path),
        "w1_selection_sha256": file_sha256(w1_selection_path),
        "robust_std_penalty": penalty,
        "selection_tolerance": tolerance,
        "candidate_rows": rows,
        "selected_candidate_id": selected,
    }
    payload["selection_sha256"] = canonical_sha256(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply frozen xRFM inner selection.")
    parser.add_argument("--stage", choices=("w1", "w2"), required=True)
    parser.add_argument("--semantic-catalog", type=Path, required=True)
    parser.add_argument("--w1-root", type=Path, required=True)
    parser.add_argument("--w2-root", type=Path)
    parser.add_argument("--w1-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.stage == "w1":
        result = select_w1(args.semantic_catalog, args.w1_root, args.output)
    else:
        if args.w2_root is None or args.w1_selection is None:
            raise ValueError("W2 selection requires --w2-root and --w1-selection")
        result = select_w2(
            args.semantic_catalog,
            args.w1_root,
            args.w2_root,
            args.w1_selection,
            args.output,
        )
    print(json.dumps(result, ensure_ascii=False))


__all__ = ["select_w1", "select_w2"]
