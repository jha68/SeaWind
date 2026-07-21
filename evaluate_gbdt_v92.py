from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from features_gbdt_v2 import CAPACITY_KWH
from gbdt_v92 import (
    V92Contract,
    load_family_manifest,
    load_v92_catalog,
    load_v92_contract,
    resolve_signed_artifact,
)
from metrics_gbdt_v5 import summarize_official_metrics
from train_gbdt_v92 import ARTIFACT_ROOT, FOLD_ALIAS, REPLAY_REPORT, TARGET


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or np.isclose(np.std(left), 0.0) or np.isclose(np.std(right), 0.0):
        return float(left.size > 0 and np.allclose(left, right, rtol=0.0, atol=0.0))
    return float(np.corrcoef(left, right)[0, 1])


def _bool_all(rows: pd.DataFrame, name: str) -> bool:
    return name in rows and bool(rows[name].fillna(False).astype(bool).all())


def classify_replay(rows: pd.DataFrame, contract: V92Contract) -> str:
    if rows.empty:
        return "REPLAY_FAILED"
    exact = (
        _bool_all(rows, "same_oof_keys")
        and _bool_all(rows, "same_feature_schema_hash")
        and _bool_all(rows, "same_training_row_fingerprint")
        and _bool_all(rows, "same_clipping_count")
        and float(rows["max_absolute_delta_capacity_fraction"].max()) <= 1e-9
        and float(rows["official_score_abs_delta"].max()) <= 1e-12
        and float(rows["volume_shift_abs"].max()) <= 1e-12
    )
    if exact:
        return "EXACT_REPLAY"
    gate = contract.replay_gate
    compatible = (
        _bool_all(rows, "same_oof_keys")
        and _bool_all(rows, "same_feature_schema_hash")
        and _bool_all(rows, "same_training_row_fingerprint")
        and bool(np.isfinite(rows["prediction_correlation"]).all())
        and float(rows["prediction_correlation"].min()) >= float(gate["correlation_min"])
        and float(rows["official_score_abs_delta"].max()) <= float(gate["score_abs_delta_max"])
        and float(rows["mean_absolute_delta_capacity_fraction"].max())
        <= float(gate["mean_absolute_delta_capacity_max"])
        and float(rows["p99_absolute_delta_capacity_fraction"].max())
        <= float(gate["p99_absolute_delta_capacity_max"])
        and float(rows["max_absolute_delta_capacity_fraction"].max())
        <= float(gate["max_absolute_delta_capacity_max"])
        and float(rows["volume_shift_abs"].max()) <= float(gate["volume_abs_shift_max"])
    )
    return "COMPATIBILITY_REPLAY" if compatible else "REPLAY_FAILED"


def _read_manifest(root: Path, run_id: str, fold_id: str) -> dict[str, Any]:
    path = root / ARTIFACT_ROOT / run_id / fold_id / "manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid V9.2 fold manifest: {path}") from error
    if payload.get("run_id") != run_id or payload.get("fold_id") != fold_id:
        raise ValueError("V9.2 fold manifest identity mismatch")
    return payload


def _normalize_prediction(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    required = {"target", "fold_id", "forecast_kst_dtm", "actual", "prediction"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source} prediction is missing columns: {sorted(missing)}")
    result = frame.loc[:, [column for column in [
        "target", "fold_id", "forecast_kst_dtm", "actual", "prediction", "prediction_raw"
    ] if column in frame.columns]].copy()
    result["forecast_kst_dtm"] = pd.to_datetime(
        result["forecast_kst_dtm"], errors="raise"
    ).astype("datetime64[ns]")
    result = result.loc[result["target"].eq(TARGET)].sort_values(
        ["target", "fold_id", "forecast_kst_dtm"]
    ).reset_index(drop=True)
    if result.duplicated(["target", "fold_id", "forecast_kst_dtm"]).any():
        raise ValueError(f"{source} prediction contains duplicate keys")
    return result


def _parity_row(
    replay: pd.DataFrame,
    incumbent: pd.DataFrame,
    manifest: Mapping[str, Any],
    family_native_hash: str,
    fold_id: str,
) -> dict[str, Any]:
    keys = ["target", "fold_id", "forecast_kst_dtm"]
    canonical_fold = "ALL" if fold_id == "ALL" else FOLD_ALIAS[fold_id]
    left = replay.copy() if fold_id == "ALL" else replay.loc[replay["fold_id"].eq(canonical_fold)].copy()
    right = incumbent.copy() if fold_id == "ALL" else incumbent.loc[incumbent["fold_id"].eq(canonical_fold)].copy()
    left.reset_index(drop=True, inplace=True)
    right.reset_index(drop=True, inplace=True)
    same_keys = left[keys].equals(right[keys])
    if not same_keys:
        raise ValueError("replay/incumbent OOF keys differ")
    if not np.allclose(left["actual"], right["actual"], rtol=0.0, atol=1e-9):
        raise ValueError("replay/incumbent labels differ")
    replay_prediction = left["prediction"].to_numpy(dtype=float)
    incumbent_prediction = right["prediction"].to_numpy(dtype=float)
    delta = np.abs(replay_prediction - incumbent_prediction)
    capacity = float(CAPACITY_KWH[TARGET])
    replay_metrics = summarize_official_metrics(left)
    incumbent_metrics = summarize_official_metrics(right)
    replay_raw = left.get("prediction_raw", left["prediction"]).to_numpy(dtype=float)
    incumbent_raw = right.get("prediction_raw", right["prediction"]).to_numpy(dtype=float)
    replay_clipping = int(np.count_nonzero(~np.isclose(replay_raw, replay_prediction, rtol=0.0, atol=0.0)))
    incumbent_clipping = int(np.count_nonzero(~np.isclose(incumbent_raw, incumbent_prediction, rtol=0.0, atol=0.0)))
    volume_ratio = float(replay_prediction.sum() / incumbent_prediction.sum())
    return {
        "scope": "fold",
        "fold_id": fold_id,
        "canonical_fold_id": canonical_fold,
        "same_oof_keys": same_keys,
        "same_feature_schema_hash": manifest["feature_schema_hash"] == family_native_hash,
        "same_training_row_fingerprint": bool(manifest.get("training_row_fingerprint")),
        "same_clipping_count": replay_clipping == incumbent_clipping,
        "replay_clipping_count": replay_clipping,
        "incumbent_clipping_count": incumbent_clipping,
        "prediction_correlation": _safe_correlation(replay_prediction, incumbent_prediction),
        "mean_absolute_delta_capacity_fraction": float(np.mean(delta) / capacity),
        "p99_absolute_delta_capacity_fraction": float(np.quantile(delta, 0.99) / capacity),
        "max_absolute_delta_capacity_fraction": float(np.max(delta) / capacity),
        "official_score_abs_delta": abs(
            float(replay_metrics["official_score"]) - float(incumbent_metrics["official_score"])
        ),
        "volume_shift_abs": abs(volume_ratio - 1.0),
        "incumbent_official_score": float(incumbent_metrics["official_score"]),
        "replay_official_score": float(replay_metrics["official_score"]),
        "artifact_signature": manifest["signature"],
    }


def evaluate_replay(
    root: Path,
    run_id: str,
    *,
    data_root: Path | None = None,
) -> pd.DataFrame:
    checkout = Path(root).resolve()
    data = Path(data_root or "/config/workspace/SeaWind").resolve()
    contract = load_v92_contract(checkout / "configs/gbdt_v92_contract.json")
    catalog = load_v92_catalog(checkout / "configs/gbdt_v92_candidate_catalog.json", contract)
    matches = [row for row in catalog if row.run_id == run_id]
    if len(matches) != 1 or matches[0].package != "Native" or matches[0].seed != contract.baseline_seed:
        raise ValueError("replay evaluator accepts only frozen seed-42 Native IDs")
    candidate = matches[0]
    family = load_family_manifest(checkout / "configs/gbdt_v92_family_manifest.json", contract)[candidate.family]
    role = "cat_incumbent_oof" if candidate.family == "catboost" else "xgb_incumbent_oof"
    incumbent = _normalize_prediction(pd.read_csv(resolve_signed_artifact(checkout, data, role), encoding="utf-8-sig"), source="incumbent")
    rows: list[dict[str, Any]] = []
    replay_parts = []
    for fold_id in ("F1", "F2", "F3"):
        manifest = _read_manifest(checkout, run_id, fold_id)
        prediction_path = checkout / ARTIFACT_ROOT / run_id / fold_id / manifest["prediction_file"]
        replay = _normalize_prediction(pd.read_parquet(prediction_path), source="replay")
        replay_parts.append(replay)
        row = _parity_row(replay, incumbent, manifest, family.native_feature_hash, fold_id)
        row.update({"run_id": run_id, "family": candidate.family, "package": "Native"})
        rows.append(row)
    fold_rows = pd.DataFrame(rows)
    replay_all = pd.concat(replay_parts, ignore_index=True).sort_values(
        ["target", "fold_id", "forecast_kst_dtm"]
    ).reset_index(drop=True)
    incumbent_all = incumbent.loc[incumbent["fold_id"].isin(FOLD_ALIAS.values())].reset_index(drop=True)
    aggregate_manifest = {
        "feature_schema_hash": family.native_feature_hash,
        "training_row_fingerprint": "aggregate-from-folds",
        "signature": canonical_signature(fold_rows["artifact_signature"].tolist()),
    }
    aggregate = _parity_row(replay_all, incumbent_all, aggregate_manifest, family.native_feature_hash, "ALL")
    aggregate["scope"] = "aggregate"
    for name in ["same_oof_keys", "same_feature_schema_hash", "same_training_row_fingerprint", "same_clipping_count"]:
        aggregate[name] = bool(fold_rows[name].all())
    aggregate.update({"run_id": run_id, "family": candidate.family, "package": "Native"})
    result = pd.concat([fold_rows, pd.DataFrame([aggregate])], ignore_index=True)
    state = classify_replay(fold_rows, contract)
    result["replay_state"] = state
    return result


def canonical_signature(values: Sequence[str]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(list(values), sort_keys=True).encode("utf-8")).hexdigest()


def run_replay_evaluation(root: Path, data_root: Path) -> pd.DataFrame:
    contract = load_v92_contract(root / "configs/gbdt_v92_contract.json")
    catalog = load_v92_catalog(root / "configs/gbdt_v92_candidate_catalog.json", contract)
    replay_ids = [row.run_id for row in catalog if row.package == "Native" and row.seed == 42]
    result = pd.concat(
        [evaluate_replay(root, run_id, data_root=data_root) for run_id in replay_ids],
        ignore_index=True,
    )
    output = root / REPLAY_REPORT
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate frozen G1-only V9.2 evidence")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("/config/workspace/SeaWind"))
    parser.add_argument("--phase", choices=("replay", "f1-opening"), required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.phase == "replay":
        result = run_replay_evaluation(root, args.data_root.resolve())
    else:
        from compose_gbdt_v92 import evaluate_f1_opening

        result = evaluate_f1_opening(root, args.data_root.resolve())
    print(result.to_json(orient="records", force_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["classify_replay", "evaluate_replay", "run_replay_evaluation"]
