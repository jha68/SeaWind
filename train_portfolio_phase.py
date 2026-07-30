from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_model import fit_phase_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit one strictly-prior target phase classifier."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--authorized-action-labels", type=Path, required=True)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--label-access-manifest-hash", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_phase_config(args.config, args.gate_calibration)
    features = pd.read_parquet(args.features)
    labels = pd.read_parquet(args.authorized_action_labels)
    history = features.merge(
        labels.loc[:, ["operational_day_id", "action_label"]],
        on="operational_day_id",
        how="inner",
        validate="one_to_one",
    )
    fit = fit_phase_classifier(
        history,
        config,
        validation_start=pd.Timestamp(args.validation_start),
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit, args.output_root / "phase_fit.joblib")
    manifest = {
        "is_identity": fit.is_identity,
        "fallback_reason": fit.fallback_reason,
        "source_day_count": fit.source_day_count,
        "training_end": str(fit.training_end),
        "model_classes": fit.model_classes,
        "zero_variance_columns": fit.zero_variance_columns,
        "label_access_manifest_hash": args.label_access_manifest_hash,
    }
    (args.output_root / "phase_fit_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
