from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import pandas as pd

from features_gbdt_v2 import TARGET_COLS, build_feature_bundle
from features_xrfm_v1 import XRFM_FEATURE_FAMILIES, select_xrfm_feature_frame


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_cache(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_feature_bundle(data_dir=Path(data_dir))
    labels = bundle.base.train_df[["forecast_kst_dtm", *TARGET_COLS]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(labels["forecast_kst_dtm"])
    if labels["forecast_kst_dtm"].duplicated().any():
        raise ValueError("xRFM cache labels contain duplicate timestamps")
    labels_path = output_dir / "labels.parquet"
    labels.to_parquet(labels_path, index=False)
    artifacts: list[dict[str, Any]] = [
        {
            "path": labels_path.name,
            "rows": len(labels),
            "columns": len(labels.columns),
            "sha256": file_sha256(labels_path),
        }
    ]
    for target in TARGET_COLS:
        source = bundle.x_train[target]
        if len(source) != len(labels) or not source.index.equals(labels.index):
            raise ValueError(f"xRFM cache alignment mismatch for {target}")
        for family in sorted(XRFM_FEATURE_FAMILIES):
            selected = select_xrfm_feature_frame(source, family)
            path = output_dir / f"{target}__{family}.parquet"
            selected.to_parquet(path, index=False)
            artifacts.append(
                {
                    "path": path.name,
                    "target": target,
                    "feature_family": family,
                    "rows": len(selected),
                    "columns": len(selected.columns),
                    "sha256": file_sha256(path),
                }
            )
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "data_dir": str(Path(data_dir).resolve()),
        "prepare_wall_seconds": time.perf_counter() - started,
        "artifacts": artifacts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build reusable xRFM V1 feature cache.")
    parser.add_argument("--data-dir", type=Path, default=Path("open"))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            prepare_cache(args.data_dir, args.output_dir), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()


__all__ = ["file_sha256", "prepare_cache"]
