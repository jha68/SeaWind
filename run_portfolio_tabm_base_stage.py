from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import pandas as pd

_REPOSITORY_ROOT = Path(__file__).resolve().parent
for _source_root in (_REPOSITORY_ROOT, _REPOSITORY_ROOT / "src"):
    _source = str(_source_root)
    if _source not in sys.path:
        sys.path.insert(0, _source)

from seawind_portfolio.hashing import canonical_content_hash, file_sha256
from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_features import (
    AUTHORIZED_INFERENCE_CONTEXT_SCHEMA,
    AUTHORIZED_LABEL_SCHEMA,
    build_label_free_feature_context,
)
from seawind_portfolio.tabm_base_training import (
    TabMStageRequest,
    train_tabm_stage,
)

STAGE_SPEC = {
    "F1": {
        "protocol_id": "NESTED",
        "fold_id": "G12-F1",
        "cutoff": "2023-01-01 00:00:00+09:00",
        "feature_role": "train",
    },
    "F2": {
        "protocol_id": "NESTED",
        "fold_id": "G12-F2",
        "cutoff": "2023-07-01 00:00:00+09:00",
        "feature_role": "train",
    },
    "F3": {
        "protocol_id": "NESTED",
        "fold_id": "G12-F3",
        "cutoff": "2024-01-01 00:00:00+09:00",
        "feature_role": "train",
    },
    "FULL_REFIT": {
        "protocol_id": "TEST",
        "fold_id": "TEST",
        "cutoff": "2025-01-01 00:00:00+09:00",
        "feature_role": "both",
    },
}


def _read_manifest(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"manifest must be an object: {path}")
    return value


def _verify_file_content(
    frame: pd.DataFrame,
    path: Path,
    manifest: dict[str, object],
    *,
    file_hash_field: str,
    content_hash_field: str,
    schema: object,
) -> None:
    if file_sha256(path) != manifest.get(file_hash_field):
        raise ValueError(f"artifact file hash mismatch: {path}")
    actual_content_hash = canonical_content_hash(frame, schema)  # type: ignore[arg-type]
    if actual_content_hash != manifest.get(content_hash_field):
        raise ValueError(f"artifact content hash mismatch: {path}")


def run_stage(
    *,
    config_path: Path,
    cycle_root: Path,
    data_root: Path,
    output_dir: Path,
    stage_id: str,
) -> dict[str, object]:
    stage_id = stage_id.upper()
    if stage_id not in STAGE_SPEC:
        raise ValueError(f"unsupported TabM stage: {stage_id}")
    runner_output = os.environ.get("OUTPUT_DIR")
    if runner_output is None:
        raise RuntimeError("production stage requires runner-owned OUTPUT_DIR")
    if Path(runner_output).resolve() != Path(output_dir).resolve():
        raise RuntimeError("output_dir must equal runner-owned OUTPUT_DIR")

    config = load_tabm_base_config(config_path)
    spec = STAGE_SPEC[stage_id]
    label_root = Path(cycle_root) / "training_labels" / "authorized"
    inference_root = (
        Path(cycle_root) / "inference_context" / "authorized"
    )
    stem = stage_id.lower()
    labels_path = label_root / f"tabm_{stem}_training.parquet"
    label_manifest_path = (
        label_root / f"tabm_{stem}_label_access_manifest.json"
    )
    inference_path = (
        inference_root / f"tabm_{stem}_inference_context.parquet"
    )
    inference_manifest_path = (
        inference_root
        / f"tabm_{stem}_inference_context_manifest.json"
    )
    feature_manifest_path = (
        inference_root / "tabm_feature_context_manifest.json"
    )
    for path in (
        labels_path,
        label_manifest_path,
        inference_path,
        inference_manifest_path,
        feature_manifest_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required stage artifact missing: {path}")

    labels = pd.read_parquet(labels_path)
    inference = pd.read_parquet(inference_path)
    label_manifest = _read_manifest(label_manifest_path)
    inference_manifest = _read_manifest(inference_manifest_path)
    feature_manifest = _read_manifest(feature_manifest_path)
    _verify_file_content(
        labels,
        labels_path,
        label_manifest,
        file_hash_field="file_sha256",
        content_hash_field="label_content_hash",
        schema=AUTHORIZED_LABEL_SCHEMA,
    )
    _verify_file_content(
        inference,
        inference_path,
        inference_manifest,
        file_hash_field="file_sha256",
        content_hash_field="capacity_content_hash",
        schema=AUTHORIZED_INFERENCE_CONTEXT_SCHEMA,
    )
    if label_manifest.get("stage_id") != stage_id:
        raise ValueError("label access manifest stage mismatch")
    if inference_manifest.get("protocol_id") != spec["protocol_id"]:
        raise ValueError("inference context protocol mismatch")
    if inference_manifest.get("fold_id") != spec["fold_id"]:
        raise ValueError("inference context fold mismatch")
    if label_manifest.get("inference_context_manifest_hash") != file_sha256(
        inference_manifest_path
    ):
        raise ValueError("label/inference context manifest parity failed")

    context = build_label_free_feature_context(data_root, config)
    if context.feature_schema_hash != feature_manifest.get(
        "feature_schema_hash"
    ):
        raise ValueError("feature context schema hash mismatch")
    feature_context = (
        pd.concat([context.train, context.test], ignore_index=True)
        if spec["feature_role"] == "both"
        else context.train
    )
    result = train_tabm_stage(
        TabMStageRequest(
            config=config,
            stage_id=stage_id,
            protocol_id=str(spec["protocol_id"]),
            fold_id=str(spec["fold_id"]),
            cutoff=pd.Timestamp(str(spec["cutoff"])),
            feature_context=feature_context,
            authorized_labels=labels,
            prediction_context=inference,
            feature_schema_hash=context.feature_schema_hash,
            label_access_manifest_hash=file_sha256(label_manifest_path),
            production=True,
            output_dir=output_dir,
        )
    )
    return result.manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one governed Cycle 5 TabM stage on BARAM."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("open"))
    parser.add_argument("--stage", choices=tuple(STAGE_SPEC), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "outputs")),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_stage(
        config_path=args.config,
        cycle_root=args.cycle_root,
        data_root=args.data_root,
        output_dir=args.output_dir,
        stage_id=args.stage,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
