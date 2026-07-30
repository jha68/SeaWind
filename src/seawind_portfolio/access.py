"""Process-scoped filesystem access contracts for label embargo."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .batches import LabelAccessManifest
from .predictions import PREDICTION_KEY, validate_prediction_core


@dataclass(frozen=True)
class RuntimeRoots:
    predictions_unsealed: Path
    predictions_sealed: Path
    inference_context_authorized: Path
    training_labels_authorized: Path
    evaluation_labels_restricted: Path
    metrics_released: Path

    @classmethod
    def under(cls, root: Path) -> "RuntimeRoots":
        root = Path(root)
        return cls(
            predictions_unsealed=root / "predictions" / "unsealed",
            predictions_sealed=root / "predictions" / "sealed",
            inference_context_authorized=root / "inference_context" / "authorized",
            training_labels_authorized=root / "training_labels" / "authorized",
            evaluation_labels_restricted=root
            / "evaluation_labels"
            / "restricted",
            metrics_released=root / "metrics" / "released",
        )

    def all_roots(self) -> tuple[Path, ...]:
        return (
            self.predictions_unsealed,
            self.predictions_sealed,
            self.inference_context_authorized,
            self.training_labels_authorized,
            self.evaluation_labels_restricted,
            self.metrics_released,
        )

    def for_selection(self) -> tuple[Path, ...]:
        return (
            self.predictions_sealed,
            self.inference_context_authorized,
            self.metrics_released,
        )


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


class TrainerAccess:
    def __init__(self, roots: RuntimeRoots) -> None:
        self.roots = roots

    def open(self, path: Path) -> Path:
        path = Path(path)
        if _within(path, self.roots.evaluation_labels_restricted):
            raise PermissionError("trainer cannot open restricted evaluation labels")
        allowed = (
            self.roots.training_labels_authorized,
            self.roots.inference_context_authorized,
        )
        if not any(_within(path, root) for root in allowed):
            raise PermissionError("trainer path is outside authorized mounts")
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    def open_training_actual(
        self,
        stage_id: str,
        manifest: LabelAccessManifest,
    ) -> Path:
        if not manifest.verify():
            raise PermissionError("training-label manifest signature is invalid")
        if stage_id not in manifest.granted_stage_ids:
            raise PermissionError(
                f"stage {stage_id} is not granted by the training-label manifest"
            )
        return self.open(self.roots.training_labels_authorized / f"{stage_id}.parquet")


class PredictionWriterAccess:
    def __init__(self, roots: RuntimeRoots) -> None:
        self.roots = roots

    def normalize(
        self,
        raw: pd.DataFrame,
        *,
        prediction_column: str,
    ) -> pd.DataFrame:
        required = {*PREDICTION_KEY, prediction_column}
        missing = sorted(required - set(raw.columns))
        if missing:
            raise ValueError(f"raw provider prediction missing columns: {missing}")
        output = raw.loc[:, (*PREDICTION_KEY, prediction_column)].copy()
        output = output.rename(columns={prediction_column: "preclip_prediction"})
        return output

    def seal(self, frame: pd.DataFrame, output: Path) -> Path:
        leaked = sorted({"actual", "is_official"}.intersection(frame.columns))
        if leaked:
            raise ValueError(f"prediction artifact contains label columns: {leaked}")
        validate_prediction_core(frame)
        output = Path(output)
        if not _within(output, self.roots.predictions_sealed):
            raise PermissionError("sealed prediction output is outside authorized root")
        if output.exists():
            raise FileExistsError(f"immutable prediction artifact exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output.name}.",
            suffix=".tmp.parquet",
            dir=output.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            frame.to_parquet(temporary, index=False)
            if output.exists():
                raise FileExistsError(
                    f"immutable prediction artifact exists: {output}"
                )
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        return output

