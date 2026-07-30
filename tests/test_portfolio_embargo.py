from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from seawind_portfolio.access import (
    PredictionWriterAccess,
    RuntimeRoots,
    TrainerAccess,
)
from seawind_portfolio.batches import LabelAccessManifest


def runtime_roots(tmp_path: Path) -> RuntimeRoots:
    roots = RuntimeRoots.under(tmp_path)
    for path in roots.all_roots():
        path.mkdir(parents=True, exist_ok=True)
    return roots


def signed_manifest() -> LabelAccessManifest:
    return LabelAccessManifest.create(
        manifest_id="labels_f3",
        training_stage_id="F3",
        granted_stage_ids=("F1", "F2"),
        source_batch_id="batch_f2",
        source_batch_hash="batch-hash",
        target_contract_hash="f3-contract",
    )


def raw_prediction_with_actual() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "protocol_id": ["nested"],
            "target": ["G3"],
            "fold_id": ["F3"],
            "forecast_kst_dtm": pd.to_datetime(
                ["2024-07-01 01:00"]
            ).tz_localize("Asia/Seoul"),
            "prediction": [100.0],
            "actual": [105.0],
            "is_official": [True],
        }
    )


def test_trainer_cannot_open_current_validation_labels(tmp_path: Path) -> None:
    roots = runtime_roots(tmp_path)
    restricted = roots.evaluation_labels_restricted / "F3.parquet"
    restricted.touch()
    trainer = TrainerAccess(roots)

    with pytest.raises(PermissionError, match="restricted"):
        trainer.open(restricted)


def test_trainer_can_open_only_manifest_authorized_history(tmp_path: Path) -> None:
    roots = runtime_roots(tmp_path)
    for stage in ("F1", "F2", "F3"):
        (roots.training_labels_authorized / f"{stage}.parquet").touch()
    trainer = TrainerAccess(roots)
    manifest = signed_manifest()

    assert trainer.open_training_actual("F2", manifest).name == "F2.parquet"
    with pytest.raises(PermissionError, match="manifest"):
        trainer.open_training_actual("F3", manifest)


def test_prediction_writer_strips_provider_label_columns(tmp_path: Path) -> None:
    writer = PredictionWriterAccess(runtime_roots(tmp_path))

    out = writer.normalize(raw_prediction_with_actual(), prediction_column="prediction")

    assert "actual" not in out.columns
    assert "is_official" not in out.columns
    assert out.loc[0, "preclip_prediction"] == 100.0


def test_prediction_artifact_with_label_columns_is_rejected(tmp_path: Path) -> None:
    roots = runtime_roots(tmp_path)
    writer = PredictionWriterAccess(roots)

    with pytest.raises(ValueError, match="actual|is_official"):
        writer.seal(
            raw_prediction_with_actual(),
            roots.predictions_sealed / "leaked.parquet",
        )


def test_selection_process_has_no_restricted_label_mount(tmp_path: Path) -> None:
    roots = runtime_roots(tmp_path)
    selection_roots = roots.for_selection()

    assert roots.evaluation_labels_restricted not in selection_roots
    assert roots.metrics_released in selection_roots

