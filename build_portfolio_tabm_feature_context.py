from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from seawind_portfolio.hashing import file_sha256
from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_features import (
    build_authorized_training_labels,
    build_inference_context,
    build_label_free_feature_context,
)

STAGE_SPEC = {
    "F1": {
        "protocol_id": "NESTED",
        "fold_id": "G12-F1",
        "cutoff": "2023-01-01 00:00:00+09:00",
        "valid_end": "2023-07-01 00:00:00+09:00",
        "context_role": "train",
    },
    "F2": {
        "protocol_id": "NESTED",
        "fold_id": "G12-F2",
        "cutoff": "2023-07-01 00:00:00+09:00",
        "valid_end": "2024-01-01 00:00:00+09:00",
        "context_role": "train",
    },
    "F3": {
        "protocol_id": "NESTED",
        "fold_id": "G12-F3",
        "cutoff": "2024-01-01 00:00:00+09:00",
        "valid_end": "2025-01-01 00:00:00+09:00",
        "context_role": "train",
    },
    "FULL_REFIT": {
        "protocol_id": "TEST",
        "fold_id": "TEST",
        "cutoff": "2025-01-01 00:00:00+09:00",
        "valid_end": "2026-01-01 01:00:00+09:00",
        "context_role": "test",
    },
}


def stage_access_evidence(
    cycle_root: Path, stage_id: str
) -> dict[str, object]:
    """Require the preceding batch release before expanding training labels."""

    stage_id = stage_id.upper()
    if stage_id == "F1":
        return {
            "source_stage_id": None,
            "source_batch_release_hash": "CYCLE_CONTRACT_F1_INITIAL_ACCESS",
        }
    previous = {"F2": "F1", "F3": "F2"}.get(stage_id)
    if previous is None:
        if stage_id == "FULL_REFIT":
            decision_path = (
                Path(cycle_root)
                / "registries"
                / "decisions"
                / "cycle_005_stage4.json"
            )
            if not decision_path.is_file():
                raise RuntimeError(
                    "FULL_REFIT label access requires sealed Stage 4 decision"
                )
            decision = json.loads(
                decision_path.read_text(encoding="utf-8")
            )
            if decision.get("decision_outcome") != "CYCLE_APPROVED":
                raise RuntimeError(
                    "FULL_REFIT labels require CYCLE_APPROVED"
                )
            return {
                "source_stage_id": "STAGE4",
                "source_batch_release_hash": decision.get(
                    "decision_hash"
                ),
            }
        raise ValueError(f"unsupported TabM stage: {stage_id}")
    release_path = (
        Path(cycle_root)
        / "registries"
        / "evaluation_batches"
        / f"cycle_005_{previous.lower()}_released.json"
    )
    if not release_path.is_file():
        raise RuntimeError(
            f"{stage_id} label access requires released {previous} batch"
        )
    release = json.loads(release_path.read_text(encoding="utf-8"))
    if (
        release.get("cycle_id") != "cycle_005"
        or release.get("stage_id") != previous
        or release.get("batch_status") != "METRICS_RELEASED"
        or not release.get("batch_release_hash")
    ):
        raise RuntimeError(
            f"{stage_id} label access has invalid {previous} release"
        )
    return {
        "source_stage_id": previous,
        "source_batch_release_hash": release["batch_release_hash"],
        "source_batch_release_file_sha256": file_sha256(release_path),
    }


def prepare_context(
    *,
    config_path: Path,
    data_root: Path,
    cycle_root: Path,
    stage_id: str,
) -> dict[str, object]:
    stage_id = stage_id.upper()
    if stage_id not in STAGE_SPEC:
        raise ValueError(f"unsupported TabM stage: {stage_id}")
    spec = STAGE_SPEC[stage_id]
    access_evidence = stage_access_evidence(cycle_root, stage_id)
    config = load_tabm_base_config(config_path)
    context = build_label_free_feature_context(data_root, config)
    target = config.target_scope[0]
    labels = build_authorized_training_labels(
        data_root,
        target=target,
        stage_id=stage_id,
        cutoff=spec["cutoff"],
        capacity=float(CAPACITY_KWH[target]),
    )
    feature_keys = (
        context.train if spec["context_role"] == "train" else context.test
    )
    if stage_id in {"F1", "F2", "F3"}:
        parent_oof_path = (
            Path(cycle_root)
            / "parent_package"
            / "oof_predictions.parquet"
        )
        if not parent_oof_path.is_file():
            raise FileNotFoundError(
                f"exact parent OOF keys are unavailable: {parent_oof_path}"
            )
        parent_oof = pd.read_parquet(
            parent_oof_path,
            columns=["target", "fold_id", "forecast_kst_dtm"],
        )
        parent_keys = parent_oof.loc[
            parent_oof["target"].astype(str).eq(target)
            & parent_oof["fold_id"].astype(str).eq(str(spec["fold_id"])),
            ["forecast_kst_dtm"],
        ].copy()
        if parent_keys.empty:
            raise ValueError("exact parent package has no stage target keys")
        available = set(
            pd.to_datetime(feature_keys["forecast_kst_dtm"], errors="raise")
        )
        requested = set(
            pd.to_datetime(parent_keys["forecast_kst_dtm"], errors="raise")
        )
        if not requested.issubset(available):
            raise ValueError(
                "parent stage keys are absent from label-free feature context"
            )
        feature_keys = parent_keys
    inference = build_inference_context(
        feature_keys,
        target=target,
        protocol_id=str(spec["protocol_id"]),
        fold_id=str(spec["fold_id"]),
        valid_start=pd.Timestamp(str(spec["cutoff"])),
        valid_end=pd.Timestamp(str(spec["valid_end"])),
        capacity=float(CAPACITY_KWH[target]),
    )
    cycle_root = Path(cycle_root)
    label_root = cycle_root / "training_labels" / "authorized"
    inference_root = cycle_root / "inference_context" / "authorized"
    label_root.mkdir(parents=True, exist_ok=True)
    inference_root.mkdir(parents=True, exist_ok=True)
    labels_path = (
        label_root / f"tabm_{stage_id.lower()}_training.parquet"
    )
    label_manifest_path = (
        label_root
        / f"tabm_{stage_id.lower()}_label_access_manifest.json"
    )
    inference_path = (
        inference_root
        / f"tabm_{stage_id.lower()}_inference_context.parquet"
    )
    inference_manifest_path = (
        inference_root
        / f"tabm_{stage_id.lower()}_inference_context_manifest.json"
    )
    context_manifest_path = (
        inference_root / "tabm_feature_context_manifest.json"
    )
    labels.frame.to_parquet(labels_path, index=False)
    inference.frame.to_parquet(inference_path, index=False)
    inference_manifest = {
        **inference.manifest,
        "file_sha256": file_sha256(inference_path),
        "hypothesis_id": config.hypothesis_id,
        "lineage_id": config.lineage_id,
    }
    inference_manifest_path.write_text(
        json.dumps(
            inference_manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    label_manifest = {
        **labels.manifest,
        "file_sha256": file_sha256(labels_path),
        "hypothesis_id": config.hypothesis_id,
        "lineage_id": config.lineage_id,
        "inference_context_manifest_hash": file_sha256(
            inference_manifest_path
        ),
        "signed_stage_access": True,
        **access_evidence,
    }
    label_manifest_path.write_text(
        json.dumps(
            label_manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    context_manifest = {
        "schema_version": "LOCAL_TABM_SPATIAL_G1_CONTEXT_V1",
        "hypothesis_id": config.hypothesis_id,
        "target": target,
        "feature_schema_hash": context.feature_schema_hash,
        "feature_count": len(context.feature_columns),
        "raw_feature_count": config.raw_value_features,
        "frozen_excluded_features": list(
            config.frozen_excluded_features
        ),
        "missing_indicator_count": len(config.missing_indicator_features),
        "train_row_count": len(context.train),
        "test_row_count": len(context.test),
        "label_columns_present": False,
        "train_timestamp_min": context.train[
            "forecast_kst_dtm"
        ].min().isoformat(),
        "train_timestamp_max": context.train[
            "forecast_kst_dtm"
        ].max().isoformat(),
        "test_timestamp_min": context.test[
            "forecast_kst_dtm"
        ].min().isoformat(),
        "test_timestamp_max": context.test[
            "forecast_kst_dtm"
        ].max().isoformat(),
        "config_sha256": file_sha256(config_path),
    }
    context_manifest_path.write_text(
        json.dumps(
            context_manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {
        "feature_context_manifest": str(context_manifest_path),
        "feature_schema_hash": context.feature_schema_hash,
        "authorized_training_labels": str(labels_path),
        "authorized_label_manifest": str(label_manifest_path),
        "authorized_training_rows": len(labels.frame),
        "authorized_inference_context": str(inference_path),
        "authorized_inference_context_manifest": str(
            inference_manifest_path
        ),
        "authorized_inference_rows": len(inference.frame),
        "capacity_content_hash": inference.manifest[
            "capacity_content_hash"
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare label-free TabM context audit and stage labels."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=tuple(STAGE_SPEC),
        required=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = prepare_context(
        config_path=args.config,
        data_root=args.data_root,
        cycle_root=args.cycle_root,
        stage_id=args.stage,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
