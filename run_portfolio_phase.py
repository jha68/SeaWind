from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from seawind_portfolio.phase_contract import load_phase_config
from seawind_portfolio.phase_model import predict_shift_probabilities
from seawind_portfolio.phase_prediction import (
    PhaseDayRequest,
    build_phase_day_prediction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate label-free phase specialist predictions."
    )
    parser.add_argument("--cycle-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gate-calibration", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("F1_SCREEN", "F1_DISCOVERY", "F2", "F3", "CANONICAL", "RECENT"),
        required=True,
    )
    parser.add_argument("--mode", choices=("rejection-only", "discovery", "prediction"))
    parser.add_argument("--policy-id")
    parser.add_argument("--label-access-manifest", type=Path)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "F3" and args.label_access_manifest is None:
        raise ValueError("F3 phase prediction requires signed label access manifest")
    config = load_phase_config(args.config, args.gate_calibration)
    profiles = pd.read_parquet(args.profiles)
    features = pd.read_parquet(args.features)
    fit = joblib.load(args.model)
    probability = predict_shift_probabilities(fit, features, config)
    predictions: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for index, profile in enumerate(profiles.itertuples(index=False)):
        fallback_reason = fit.fallback_reason if fit.is_identity else "NONE"
        request = PhaseDayRequest(
            protocol_id=profile.protocol_id,
            target=profile.target,
            fold_id=profile.fold_id,
            operational_day_id=profile.operational_day_id,
            timestamps=tuple(profile.timestamps),
            anchor_prediction=np.asarray(profile.anchor_prediction_profile),
            capacity=np.asarray(profile.capacity_profile),
            shift_probability=probability[index],
            source_day_count=fit.source_day_count,
            action_class_count=len(fit.model_classes),
            fallback_reason=fallback_reason,
        )
        prediction, diagnostic = build_phase_day_prediction(request, config)
        predictions.append(prediction)
        diagnostics.append(diagnostic)
    output_root = args.cycle_root / "phase" / "predictions" / "unsealed"
    diagnostic_root = args.cycle_root / "phase" / "diagnostics"
    output_root.mkdir(parents=True, exist_ok=True)
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_parquet(
        output_root / f"{args.stage.lower()}_predictions.parquet",
        index=False,
    )
    pd.DataFrame(diagnostics).to_parquet(
        diagnostic_root / f"{args.stage.lower()}_diagnostics.parquet",
        index=False,
    )
    print(
        json.dumps(
            {
                "stage": args.stage,
                "prediction_days": len(predictions),
                "metrics_read": False,
            }
        )
    )


if __name__ == "__main__":
    main()
