from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from validation_gbdt_v3 import (
    CAPACITY_KWH,
    FOLD_SCHEMA_VERSION,
    fold_schema_fingerprint,
    official_group_metrics,
    oof_key_fingerprint,
)


FROZEN_OOF_ROWS = 48_265
FROZEN_OOF_KEY_FINGERPRINT = "25382f80b81c835dbfedf4713ce8375014cc9598d4cc74159db2d42c18dce100"
FROZEN_FOLD_SCHEMA_FINGERPRINT = "62acf769342a531958e093fe9aa7a734e1b5d29e61827a1f10eca3f1ddfbe61d"
OOF_KEY_COLUMNS = ("target", "fold_id", "forecast_kst_dtm")
OOF_REQUIRED_COLUMNS = (*OOF_KEY_COLUMNS, "actual", "prediction")


@dataclass(frozen=True)
class CandidateArtifact:
    candidate: str
    family: str
    role: str = "base"
    expected_oof_rows: int = FROZEN_OOF_ROWS
    expected_oof_key_fingerprint: str = FROZEN_OOF_KEY_FINGERPRINT
    config_fingerprint_field: str | None = "oof_key_fingerprint"
    require_frozen_config: bool = True
    directory: str | None = None
    config_file: str = "candidate_config.json"
    oof_file: str = "oof_predictions.csv"

    @property
    def model_dir(self) -> str:
        return self.directory or f"{self.candidate}_models"


def candidate_registry() -> tuple[CandidateArtifact, ...]:
    return (
        CandidateArtifact(
            "cat_group3_target_composed_v3",
            "catboost",
            "base",
            config_fingerprint_field="full_oof_key_fingerprint",
        ),
        CandidateArtifact(
            "xgb_group3_target_composed_v3",
            "xgboost",
            "base",
            config_fingerprint_field="full_oof_key_fingerprint",
        ),
        CandidateArtifact(
            "lgb_group3_target_composed_v3",
            "lightgbm",
            "base",
            config_fingerprint_field="full_oof_key_fingerprint",
        ),
        CandidateArtifact("lgb_spatial_l1_mixed_a225_b025_v3", "lightgbm", "base"),
        CandidateArtifact(
            "lgb_highwind_l1_v2",
            "lightgbm",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
        CandidateArtifact(
            "lgb_disagreement_l1_v2",
            "lightgbm",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
        CandidateArtifact(
            "xgb_highwind_abs_v2",
            "xgboost",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
        CandidateArtifact(
            "xgb_disagreement_abs_v2",
            "xgboost",
            "diagnostic",
            config_fingerprint_field=None,
            require_frozen_config=False,
        ),
    )


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _assert_finite_json(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"non-finite JSON constant at {path}")
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{index}]")


def _read_strict_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except OSError as exc:
        raise FileNotFoundError(f"Missing candidate config: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid candidate config JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Candidate config must be a JSON object: {path}")
    _assert_finite_json(payload)
    return payload


def _identity_values(config: Mapping[str, Any], key: str) -> list[Any]:
    values = []
    if key in config:
        values.append(config[key])
    nested = config.get("candidate")
    if isinstance(nested, Mapping) and key in nested:
        values.append(nested[key])
    return values


def _validate_config(config: Mapping[str, Any], artifact: CandidateArtifact) -> None:
    run_values = _identity_values(config, "run_id")
    if not run_values or any(value != artifact.candidate for value in run_values):
        raise ValueError(f"{artifact.candidate}: run identity mismatch")
    family_values = _identity_values(config, "family")
    if not family_values or any(value != artifact.family for value in family_values):
        raise ValueError(f"{artifact.candidate}: family identity mismatch")

    if artifact.require_frozen_config or "fold_schema_version" in config:
        if config.get("fold_schema_version") != FOLD_SCHEMA_VERSION:
            raise ValueError(f"{artifact.candidate}: fold schema version mismatch")
    if artifact.require_frozen_config or "fold_schema_fingerprint" in config:
        if config.get("fold_schema_fingerprint") != FROZEN_FOLD_SCHEMA_FINGERPRINT:
            raise ValueError(f"{artifact.candidate}: fold schema fingerprint mismatch")

    fingerprint_fields = {"oof_key_fingerprint", "full_oof_key_fingerprint"}
    configured_fields = fingerprint_fields.intersection(config)
    if artifact.config_fingerprint_field is not None:
        configured_fields.add(artifact.config_fingerprint_field)
    for field in sorted(configured_fields):
        if config.get(field) != artifact.expected_oof_key_fingerprint:
            raise ValueError(f"{artifact.candidate}: configured OOF fingerprint mismatch")


def _read_oof(path: Path, artifact: CandidateArtifact) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing candidate OOF predictions: {path}") from exc
    missing = [column for column in OOF_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{artifact.candidate}: missing OOF columns {missing}")

    frame = frame.copy()
    try:
        frame["forecast_kst_dtm"] = pd.to_datetime(frame["forecast_kst_dtm"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{artifact.candidate}: invalid OOF timestamps") from exc
    if frame[list(OOF_KEY_COLUMNS)].isna().any().any():
        raise ValueError(f"{artifact.candidate}: OOF keys contain null values")
    if frame.duplicated(list(OOF_KEY_COLUMNS)).any():
        raise ValueError(f"{artifact.candidate}: duplicate OOF keys")

    if len(frame) != artifact.expected_oof_rows:
        raise ValueError(
            f"{artifact.candidate}: OOF key fingerprint mismatch "
            f"(expected {artifact.expected_oof_rows} rows, found {len(frame)})"
        )
    unknown_targets = sorted(set(frame["target"].astype(str)).difference(CAPACITY_KWH))
    if unknown_targets:
        raise ValueError(f"{artifact.candidate}: unknown OOF targets {unknown_targets}")
    for column in ("actual", "prediction"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(frame["actual"].to_numpy(dtype=float)).all():
        raise ValueError(f"{artifact.candidate}: OOF requires finite actual values")
    if not np.isfinite(frame["prediction"].to_numpy(dtype=float)).all():
        raise ValueError(f"{artifact.candidate}: OOF requires finite predictions")

    capacities = frame["target"].map(CAPACITY_KWH).to_numpy(dtype=float)
    predictions = frame["prediction"].to_numpy(dtype=float)
    if ((predictions < 0.0) | (predictions > capacities)).any():
        raise ValueError(f"{artifact.candidate}: predictions outside capacity bounds")

    frame = frame.sort_values(list(OOF_KEY_COLUMNS)).reset_index(drop=True)
    actual_fingerprint = oof_key_fingerprint(frame)
    if actual_fingerprint != artifact.expected_oof_key_fingerprint:
        raise ValueError(
            f"{artifact.candidate}: OOF key fingerprint mismatch "
            f"(expected {artifact.expected_oof_key_fingerprint}, found {actual_fingerprint})"
        )
    return frame


def load_aligned_oof(
    registry: Sequence[CandidateArtifact],
    data_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    artifacts = tuple(registry)
    candidate_names = [artifact.candidate for artifact in artifacts]
    if len(candidate_names) != len(set(candidate_names)):
        raise ValueError("Candidate registry contains duplicate candidate identities")

    root = Path(data_dir)
    aligned: dict[str, pd.DataFrame] = {}
    reference_keys: pd.DataFrame | None = None
    reference_actual: np.ndarray | None = None
    reference_candidate: str | None = None
    for artifact in artifacts:
        model_dir = root / artifact.model_dir
        config = _read_strict_json(model_dir / artifact.config_file)
        _validate_config(config, artifact)
        frame = _read_oof(model_dir / artifact.oof_file, artifact)

        keys = frame.loc[:, list(OOF_KEY_COLUMNS)]
        actual = frame["actual"].to_numpy(dtype=float)
        if reference_keys is None:
            reference_keys = keys
            reference_actual = actual
            reference_candidate = artifact.candidate
        else:
            if not keys.equals(reference_keys):
                raise ValueError(f"{artifact.candidate}: OOF keys do not align with {reference_candidate}")
            if not np.array_equal(actual, reference_actual):
                raise ValueError(f"{artifact.candidate}: actual values do not match {reference_candidate}")

        capacities = frame["target"].map(CAPACITY_KWH).astype(float)
        frame["candidate"] = artifact.candidate
        frame["family"] = artifact.family
        frame["residual"] = frame["prediction"] - frame["actual"]
        frame["abs_error"] = frame["residual"].abs()
        frame["error_rate"] = frame["abs_error"] / capacities
        frame["is_official_eval"] = frame["actual"] >= capacities * 0.10
        aligned[artifact.candidate] = frame
    return aligned


def candidate_fold_scores(aligned: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candidate in sorted(aligned):
        frame = aligned[candidate]
        families = frame["family"].drop_duplicates().tolist()
        if len(families) != 1:
            raise ValueError(f"{candidate}: aligned OOF must contain exactly one family")
        family = str(families[0])
        for (target, fold_id), part in frame.groupby(["target", "fold_id"], sort=True):
            metrics = official_group_metrics(
                str(target),
                part["actual"].to_numpy(dtype=float),
                part["prediction"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "candidate": candidate,
                    "family": family,
                    "target": str(target),
                    "fold_id": str(fold_id),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def robust_score(values: Iterable[float]) -> float:
    scores = np.asarray(list(values), dtype=float)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Robust score requires finite fold scores")
    return float(scores.mean() - 0.3 * scores.std(ddof=0))


if fold_schema_fingerprint() != FROZEN_FOLD_SCHEMA_FINGERPRINT:
    raise RuntimeError("validation_gbdt_v3 fold schema fingerprint drifted from the frozen Phase 3 value")


__all__ = [
    "FROZEN_FOLD_SCHEMA_FINGERPRINT",
    "FROZEN_OOF_KEY_FINGERPRINT",
    "FROZEN_OOF_ROWS",
    "CandidateArtifact",
    "candidate_fold_scores",
    "candidate_registry",
    "load_aligned_oof",
    "robust_score",
]
