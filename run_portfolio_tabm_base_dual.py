from __future__ import annotations

import argparse
import hashlib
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
from seawind_portfolio.jsonio import canonical_json_bytes
from seawind_portfolio.tabm_base_contract import load_tabm_base_config
from seawind_portfolio.tabm_base_features import (
    AUTHORIZED_INFERENCE_CONTEXT_SCHEMA,
    AUTHORIZED_LABEL_SCHEMA,
    build_label_free_feature_context,
)
from seawind_portfolio.tabm_base_training import (
    TABM_STAGE_PREDICTION_SCHEMA,
    TabMStageRequest,
    train_tabm_stage,
)


def _verify_self_hash(contract: dict[str, object]) -> None:
    expected = str(contract.get("execution_contract_hash", ""))
    unsigned = dict(contract)
    unsigned.pop("execution_contract_hash", None)
    actual = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    if not expected or actual != expected:
        raise ValueError("dual execution contract hash mismatch")


def _verified_frame(
    path: Path,
    *,
    file_hash: str,
    content_hash: str,
    schema: object,
) -> pd.DataFrame:
    if file_sha256(path) != file_hash:
        raise ValueError(f"dual input file hash mismatch: {path}")
    frame = pd.read_parquet(path)
    if canonical_content_hash(frame, schema) != content_hash:  # type: ignore[arg-type]
        raise ValueError(f"dual input content hash mismatch: {path}")
    return frame


def run_dual(
    *,
    config_path: Path,
    cycle_root: Path,
    data_root: Path,
    output_dir: Path,
) -> dict[str, object]:
    runner_output = os.environ.get("OUTPUT_DIR")
    if runner_output is None:
        raise RuntimeError("production dual run requires runner-owned OUTPUT_DIR")
    if Path(runner_output).resolve() != Path(output_dir).resolve():
        raise RuntimeError("output_dir must equal runner-owned OUTPUT_DIR")
    contract_path = (
        Path(cycle_root) / "contracts" / "tabm_dual_execution_contract.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    _verify_self_hash(contract)
    if (
        contract.get("cycle_id") != "cycle_005"
        or contract.get("stability_role")
        != "POST_FREEZE_STABILITY_GUARD"
        or int(contract.get("independent_confirmation_count", -1)) != 0
    ):
        raise ValueError("dual execution governance contract changed")
    if file_sha256(config_path) != contract.get("config_sha256"):
        raise ValueError("dual config differs from frozen contract")
    config = load_tabm_base_config(config_path)
    context = build_label_free_feature_context(data_root, config)
    if context.feature_schema_hash != contract.get("feature_schema_hash"):
        raise ValueError("dual feature schema differs from frozen contract")

    predictions: list[pd.DataFrame] = []
    window_summaries: list[dict[str, object]] = []
    for raw in contract["windows"]:
        record = dict(raw)
        protocol_id = str(record["protocol_id"])
        fold_id = str(record["fold_id"])
        label_path = Path(str(record["training_labels_path"]))
        label_manifest_path = Path(
            str(record["label_access_manifest_path"])
        )
        inference_path = Path(str(record["inference_context_path"]))
        inference_manifest_path = Path(
            str(record["inference_context_manifest_path"])
        )
        for path in (
            label_path,
            label_manifest_path,
            inference_path,
            inference_manifest_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
        label_manifest = json.loads(
            label_manifest_path.read_text(encoding="utf-8")
        )
        inference_manifest = json.loads(
            inference_manifest_path.read_text(encoding="utf-8")
        )
        labels = _verified_frame(
            label_path,
            file_hash=str(record["training_labels_sha256"]),
            content_hash=str(label_manifest["label_content_hash"]),
            schema=AUTHORIZED_LABEL_SCHEMA,
        )
        inference = _verified_frame(
            inference_path,
            file_hash=str(record["inference_context_sha256"]),
            content_hash=str(inference_manifest["capacity_content_hash"]),
            schema=AUTHORIZED_INFERENCE_CONTEXT_SCHEMA,
        )
        if (
            file_sha256(label_manifest_path)
            != record["label_access_manifest_sha256"]
            or file_sha256(inference_manifest_path)
            != record["inference_context_manifest_sha256"]
            or label_manifest.get("source_stage_id") != "F3"
            or label_manifest.get("protocol_id") != protocol_id
            or label_manifest.get("fold_id") != fold_id
        ):
            raise ValueError(
                f"dual access manifest mismatch: {protocol_id}/{fold_id}"
            )
        window_dir = (
            Path(output_dir) / "windows" / f"{protocol_id}_{fold_id.lower()}"
        )
        result = train_tabm_stage(
            TabMStageRequest(
                config=config,
                stage_id="DUAL_STABILITY",
                protocol_id=protocol_id,
                fold_id=fold_id,
                cutoff=pd.Timestamp(str(record["training_cutoff"])),
                feature_context=context.train,
                authorized_labels=labels,
                prediction_context=inference,
                feature_schema_hash=context.feature_schema_hash,
                label_access_manifest_hash=file_sha256(
                    label_manifest_path
                ),
                production=True,
                output_dir=window_dir,
            )
        )
        if (
            len(result.prediction) != int(record["prediction_rows"])
            or set(result.prediction["protocol_id"].astype(str))
            != {protocol_id}
            or set(result.prediction["fold_id"].astype(str)) != {fold_id}
        ):
            raise ValueError(
                f"dual prediction contract mismatch: "
                f"{protocol_id}/{fold_id}"
            )
        predictions.append(result.prediction)
        window_summaries.append(
            {
                **result.manifest,
                "window_output_dir": str(window_dir),
                "window_summary_sha256": file_sha256(
                    window_dir / "summary.json"
                ),
                "window_prediction_sha256": file_sha256(
                    window_dir / "predictions.parquet"
                ),
                "window_model_sha256": file_sha256(
                    window_dir / "model.pt"
                ),
            }
        )

    combined = pd.concat(predictions, ignore_index=True).sort_values(
        [
            "protocol_id",
            "target",
            "fold_id",
            "forecast_kst_dtm",
        ],
        kind="mergesort",
        ignore_index=True,
    )
    if combined.duplicated(
        ["protocol_id", "target", "fold_id", "forecast_kst_dtm"]
    ).any():
        raise ValueError("dual candidate contains duplicate keys")
    expected_rows = sum(
        int(record["prediction_rows"]) for record in contract["windows"]
    )
    if len(combined) != expected_rows:
        raise ValueError("dual candidate row count differs from contract")
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.parquet"
    combined.to_parquet(prediction_path, index=False)
    prediction_content_hash = canonical_content_hash(
        combined, TABM_STAGE_PREDICTION_SCHEMA
    )
    summary: dict[str, object] = {
        "schema_version": "LOCAL_TABM_BASE_DUAL_RUN_V1",
        "cycle_id": "cycle_005",
        "hypothesis_id": config.hypothesis_id,
        "lineage_id": config.lineage_id,
        "candidate_policy_id": contract["candidate_policy_id"],
        "frozen_policy_hash": contract["frozen_policy_hash"],
        "execution_contract_hash": contract["execution_contract_hash"],
        "execution_contract_file_sha256": file_sha256(contract_path),
        "stability_role": "POST_FREEZE_STABILITY_GUARD",
        "independent_confirmation_count": 0,
        "window_count": len(window_summaries),
        "prediction_rows": len(combined),
        "prediction_content_hash": prediction_content_hash,
        "prediction_sha256": file_sha256(prediction_path),
        "prediction_contains_labels": False,
        "physical_gpu_id": config.gpu_id,
        "logical_device": config.device,
        "seed_contract": config.seed_aggregation_contract,
        "windows": window_summaries,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_bytes(canonical_json_bytes(summary))
    artifact_request = {
        "artifacts": [
            {
                "path": "outputs/summary.json",
                "kind": "metrics",
                "pull_default": True,
            },
            {
                "path": "outputs/predictions.parquet",
                "kind": "row_predictions",
                "pull_default": False,
            },
        ]
    }
    (output_dir / "artifacts.request.json").write_bytes(
        canonical_json_bytes(artifact_request)
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all frozen Cycle 5 TabM dual windows on BARAM."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("open"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("OUTPUT_DIR", "outputs")),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_dual(
        config_path=args.config,
        cycle_root=args.cycle_root,
        data_root=args.data_root,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
