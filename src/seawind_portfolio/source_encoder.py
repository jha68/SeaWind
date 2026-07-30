"""Fold-local preprocessing and G1/G2 semantic source encoder."""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .g3_contract import G3AdapterConfig


@dataclass(frozen=True)
class TransformedSource:
    model_input: np.ndarray
    eligible: np.ndarray


@dataclass(frozen=True)
class SourceTrainingRequest:
    rows: pd.DataFrame
    config: G3AdapterConfig
    validation_start: pd.Timestamp
    source_cutoff: pd.Timestamp
    semantic_schema_hash: str
    label_access_manifest_hash: str
    environment_hash: str
    seed: int
    epochs: int
    batch_size: int
    device: str


@dataclass(frozen=True)
class SourceCheckpoint:
    checkpoint_id: str
    seed: int
    epoch_count: int
    training_row_count: int
    training_end: pd.Timestamp
    source_cutoff: pd.Timestamp
    semantic_schema_hash: str
    label_access_manifest_hash: str
    environment_hash: str
    preprocessor: "SourcePreprocessor"
    model_state: Mapping[str, torch.Tensor]
    final_training_loss: float


@dataclass(frozen=True)
class EncodedRows:
    embedding: np.ndarray
    source_head_cf: np.ndarray
    eligible: np.ndarray


@dataclass(frozen=True)
class SourcePreprocessor:
    feature_order: tuple[str, ...]
    calendar_features: tuple[str, ...]
    weather_features: tuple[str, ...]
    static_features: tuple[str, ...]
    missing_indicator_features: tuple[str, ...]
    weather_median: np.ndarray
    weather_scale: np.ndarray
    zero_scale_weather: tuple[str, ...]

    @classmethod
    def fit(
        cls,
        rows: pd.DataFrame,
        config: G3AdapterConfig,
    ) -> "SourcePreprocessor":
        feature_order = (
            *config.calendar_features,
            *config.weather_features,
            *config.static_features,
            *config.missing_indicator_features,
        )
        missing = sorted(set(feature_order) - set(rows.columns))
        if missing:
            raise ValueError(f"semantic source rows missing features: {missing}")
        weather = rows.loc[:, config.weather_features].to_numpy(
            dtype=np.float64,
            copy=True,
        )
        weather[~np.isfinite(weather)] = np.nan
        eligible = np.isfinite(weather).any(axis=1)
        if not eligible.any():
            raise ValueError("source preprocessor has no eligible weather rows")
        median = np.nanmedian(weather[eligible], axis=0)
        if not np.isfinite(median).all():
            raise ValueError("source weather column is entirely missing")
        q25 = np.nanquantile(weather[eligible], 0.25, axis=0)
        q75 = np.nanquantile(weather[eligible], 0.75, axis=0)
        scale = q75 - q25
        zero = ~np.isfinite(scale) | (scale < 1e-8)
        scale[zero] = 1.0
        return cls(
            feature_order=tuple(feature_order),
            calendar_features=config.calendar_features,
            weather_features=config.weather_features,
            static_features=config.static_features,
            missing_indicator_features=config.missing_indicator_features,
            weather_median=median,
            weather_scale=scale,
            zero_scale_weather=tuple(
                column
                for column, is_zero in zip(
                    config.weather_features,
                    zero,
                    strict=True,
                )
                if is_zero
            ),
        )

    def transform(self, rows: pd.DataFrame) -> TransformedSource:
        missing = sorted(set(self.feature_order) - set(rows.columns))
        if missing:
            raise ValueError(f"semantic source transform missing features: {missing}")
        calendar = rows.loc[:, self.calendar_features].to_numpy(dtype=np.float64)
        static = rows.loc[:, self.static_features].to_numpy(dtype=np.float64)
        mask = rows.loc[:, self.missing_indicator_features].to_numpy(
            dtype=np.float64
        )
        if (
            not np.isfinite(calendar).all()
            or not np.isfinite(static).all()
            or not np.isfinite(mask).all()
        ):
            raise ValueError("calendar/static/mask source state is non-finite")
        if np.any((mask < 0.0) | (mask > 1.0)):
            raise ValueError("weather missing indicator is outside [0,1]")
        weather = rows.loc[:, self.weather_features].to_numpy(
            dtype=np.float64,
            copy=True,
        )
        weather[~np.isfinite(weather)] = np.nan
        eligible = np.isfinite(weather).any(axis=1)
        imputed = np.where(np.isnan(weather), self.weather_median, weather)
        scaled_weather = (imputed - self.weather_median) / self.weather_scale
        model_input = np.concatenate(
            (calendar, scaled_weather, static, mask),
            axis=1,
        ).astype(np.float32)
        if model_input.shape[1] != 65 or not np.isfinite(model_input).all():
            raise ValueError("transformed semantic source is not finite 65-input")
        return TransformedSource(model_input=model_input, eligible=eligible)


class SourceEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(65, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
        )
        self.head = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(inputs)
        prediction = self.head(embedding).squeeze(-1)
        return embedding, prediction


def group_balanced_smooth_l1(
    prediction: torch.Tensor,
    actual: torch.Tensor,
    group: Sequence[str],
    *,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if prediction.shape != actual.shape or len(group) != prediction.shape[0]:
        raise ValueError("source loss inputs are not row-aligned")
    counts: dict[str, int] = {}
    for value in group:
        counts[str(value)] = counts.get(str(value), 0) + 1
    if set(counts) != {"kpx_group_1", "kpx_group_2"}:
        raise ValueError("source encoder loss accepts G1/G2 labels only")
    total = len(group)
    weights = torch.tensor(
        [total / (2.0 * counts[str(value)]) for value in group],
        dtype=prediction.dtype,
        device=prediction.device,
    )
    point = F.smooth_l1_loss(
        prediction,
        actual,
        beta=beta,
        reduction="none",
    )
    return (point * weights).sum() / weights.sum(), weights


def _normalized_timestamp(value: pd.Timestamp, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return timestamp.tz_convert("Asia/Seoul")


def build_authorized_source_labels(
    semantic_source: pd.DataFrame,
    train_labels: pd.DataFrame,
    *,
    validation_start: pd.Timestamp,
    capacity_by_target: Mapping[str, float],
) -> pd.DataFrame:
    """Create the strictly-prior G1/G2 label artifact used by the trainer."""

    required_source = {"split", "forecast_kst_dtm", "target"}
    missing_source = sorted(required_source - set(semantic_source.columns))
    if missing_source:
        raise ValueError(f"semantic source missing label keys: {missing_source}")
    required_label = {"kst_dtm", "kpx_group_1", "kpx_group_2"}
    missing_label = sorted(required_label - set(train_labels.columns))
    if missing_label:
        raise ValueError(f"raw training labels missing columns: {missing_label}")
    allowed_targets = ("kpx_group_1", "kpx_group_2")
    capacity = {
        target: float(capacity_by_target[target]) for target in allowed_targets
    }
    if not all(np.isfinite(value) and value > 0.0 for value in capacity.values()):
        raise ValueError("source-label capacity must be finite and positive")

    cutoff = _normalized_timestamp(validation_start, "validation_start")
    keys = semantic_source.loc[
        semantic_source["split"].eq("train")
        & semantic_source["target"].isin(allowed_targets),
        ["forecast_kst_dtm", "target"],
    ].copy()
    keys["forecast_kst_dtm"] = pd.to_datetime(
        keys["forecast_kst_dtm"], errors="raise"
    )
    if keys["forecast_kst_dtm"].dt.tz is None:
        raise ValueError("semantic source timestamps must be timezone-aware")
    keys["forecast_kst_dtm"] = keys["forecast_kst_dtm"].dt.tz_convert(
        "Asia/Seoul"
    )
    keys = keys.loc[keys["forecast_kst_dtm"] < cutoff]
    if keys.duplicated(["forecast_kst_dtm", "target"]).any():
        raise ValueError("semantic source has duplicate source-label keys")

    labels = train_labels.loc[:, ["kst_dtm", *allowed_targets]].copy()
    labels["forecast_kst_dtm"] = pd.to_datetime(
        labels.pop("kst_dtm"), errors="raise"
    )
    if labels["forecast_kst_dtm"].dt.tz is None:
        labels["forecast_kst_dtm"] = labels[
            "forecast_kst_dtm"
        ].dt.tz_localize("Asia/Seoul")
    else:
        labels["forecast_kst_dtm"] = labels[
            "forecast_kst_dtm"
        ].dt.tz_convert("Asia/Seoul")
    if labels.duplicated("forecast_kst_dtm").any():
        raise ValueError("raw training labels have duplicate timestamps")
    labels = labels.melt(
        id_vars="forecast_kst_dtm",
        value_vars=allowed_targets,
        var_name="target",
        value_name="actual",
    )
    joined = keys.merge(
        labels,
        on=["forecast_kst_dtm", "target"],
        how="left",
        validate="one_to_one",
    )
    joined["actual"] = pd.to_numeric(joined["actual"], errors="coerce")
    joined = joined.loc[np.isfinite(joined["actual"])].copy()
    joined["capacity"] = joined["target"].map(capacity).astype(float)
    joined["actual_cf"] = joined["actual"] / joined["capacity"]
    if not np.isfinite(joined["actual_cf"]).all():
        raise ValueError("authorized source label CF is non-finite")
    return joined.sort_values(
        ["forecast_kst_dtm", "target"],
        kind="mergesort",
        ignore_index=True,
    )


def _validate_training_request(
    request: SourceTrainingRequest,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    rows = request.rows.copy()
    required = {"target", "forecast_kst_dtm", "actual_cf"}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"source training rows missing columns: {missing}")
    if not request.label_access_manifest_hash:
        raise ValueError("signed label-access manifest hash is required")
    if not request.semantic_schema_hash or not request.environment_hash:
        raise ValueError("source checkpoint lineage hashes are required")
    if request.seed not in {
        *request.config.source_seeds_f1,
        *request.config.source_seeds_confirmation,
    }:
        raise ValueError("source encoder seed is outside frozen seed contract")
    if request.epochs <= 0 or request.batch_size <= 0:
        raise ValueError("source training epochs and batch size must be positive")
    if request.device not in {"cpu", "cuda"}:
        raise ValueError("source encoder device must be cpu or cuda")
    if request.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("frozen CUDA source encoder device is unavailable")

    target = rows["target"].astype(str)
    if not set(target).issubset({"kpx_group_1", "kpx_group_2"}):
        raise ValueError("source encoder training accepts G1/G2 labels only")
    if set(target) != {"kpx_group_1", "kpx_group_2"}:
        raise ValueError("source encoder training requires both G1/G2 support")
    actual = pd.to_numeric(rows["actual_cf"], errors="coerce")
    if not np.isfinite(actual.to_numpy(dtype=np.float64)).all():
        raise ValueError("source training actual_cf must be finite")
    if np.any((actual < 0.0) | (actual > 1.0)):
        raise ValueError("source training actual_cf is outside [0,1]")
    rows["actual_cf"] = actual

    timestamp = pd.to_datetime(rows["forecast_kst_dtm"], errors="raise")
    if timestamp.dt.tz is None:
        raise ValueError("source training forecast_kst_dtm must be timezone-aware")
    timestamp = timestamp.dt.tz_convert("Asia/Seoul")
    rows["forecast_kst_dtm"] = timestamp
    validation_start = _normalized_timestamp(
        request.validation_start, "validation_start"
    )
    source_cutoff = _normalized_timestamp(request.source_cutoff, "source_cutoff")
    if source_cutoff >= validation_start:
        raise ValueError("source cutoff must be strictly-prior to validation")
    if (timestamp >= validation_start).any() or (timestamp > source_cutoff).any():
        raise ValueError("source label rows are not strictly-prior to validation")
    return rows, validation_start, source_cutoff


def _global_group_weights(group: Sequence[str]) -> np.ndarray:
    values = np.asarray([str(value) for value in group], dtype=object)
    counts = {
        target: int(np.count_nonzero(values == target))
        for target in ("kpx_group_1", "kpx_group_2")
    }
    if any(count == 0 for count in counts.values()):
        raise ValueError("source encoder training requires both G1/G2 support")
    total = len(values)
    return np.asarray(
        [total / (2.0 * counts[str(value)]) for value in values],
        dtype=np.float32,
    )


def _checkpoint_hash(
    *,
    model_state: Mapping[str, torch.Tensor],
    preprocessor: SourcePreprocessor,
    request: SourceTrainingRequest,
    training_row_count: int,
    training_end: pd.Timestamp,
) -> str:
    digest = hashlib.sha256()
    contract = (
        request.config.input_schema_version,
        request.semantic_schema_hash,
        request.label_access_manifest_hash,
        request.environment_hash,
        str(request.seed),
        str(request.epochs),
        str(request.batch_size),
        str(training_row_count),
        training_end.isoformat(),
        request.source_cutoff.isoformat(),
    )
    for value in contract:
        encoded = value.encode("utf-8")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
    for array in (
        preprocessor.weather_median,
        preprocessor.weather_scale,
    ):
        contiguous = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(struct.pack("<Q", contiguous.size))
        digest.update(contiguous.tobytes())
    for name in sorted(model_state):
        encoded = name.encode("utf-8")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
        array = np.ascontiguousarray(model_state[name].detach().cpu().numpy())
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def train_source_seed(request: SourceTrainingRequest) -> SourceCheckpoint:
    """Fit one fixed-epoch G1/G2 source encoder under a signed stage grant."""

    rows, _, source_cutoff = _validate_training_request(request)
    preprocessor = SourcePreprocessor.fit(rows, request.config)
    transformed = preprocessor.transform(rows)
    eligible = transformed.eligible
    if not eligible.any():
        raise ValueError("source training has no eligible semantic rows")
    train_rows = rows.loc[eligible].reset_index(drop=True)
    inputs = transformed.model_input[eligible]
    actual = train_rows["actual_cf"].to_numpy(dtype=np.float32)
    weights = _global_group_weights(train_rows["target"].astype(str))

    torch.manual_seed(request.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(request.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(request.device)
    model = SourceEncoder().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(request.config.raw["source_training"]["learning_rate"]),
        weight_decay=float(
            request.config.raw["source_training"]["weight_decay"]
        ),
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(request.seed)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(inputs),
        torch.from_numpy(actual),
        torch.from_numpy(weights),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=request.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
    beta = float(request.config.raw["source_training"]["smooth_l1_beta"])
    gradient_cap = float(
        request.config.raw["source_training"]["gradient_norm_cap"]
    )
    final_loss = np.nan
    model.train()
    for _ in range(request.epochs):
        total_weighted_loss = 0.0
        total_weight = 0.0
        for batch_input, batch_actual, batch_weight in loader:
            batch_input = batch_input.to(device)
            batch_actual = batch_actual.to(device)
            batch_weight = batch_weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, prediction = model(batch_input)
            point = F.smooth_l1_loss(
                prediction,
                batch_actual,
                beta=beta,
                reduction="none",
            )
            loss = (point * batch_weight).sum() / batch_weight.sum()
            if not torch.isfinite(loss):
                raise RuntimeError("source encoder optimization produced non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), gradient_cap)
            optimizer.step()
            total_weighted_loss += float(
                (point.detach() * batch_weight).sum().cpu()
            )
            total_weight += float(batch_weight.sum().cpu())
        final_loss = total_weighted_loss / total_weight

    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    training_end = pd.Timestamp(train_rows["forecast_kst_dtm"].max())
    checkpoint_id = _checkpoint_hash(
        model_state=state,
        preprocessor=preprocessor,
        request=request,
        training_row_count=len(train_rows),
        training_end=training_end,
    )
    return SourceCheckpoint(
        checkpoint_id=checkpoint_id,
        seed=request.seed,
        epoch_count=request.epochs,
        training_row_count=len(train_rows),
        training_end=training_end,
        source_cutoff=source_cutoff,
        semantic_schema_hash=request.semantic_schema_hash,
        label_access_manifest_hash=request.label_access_manifest_hash,
        environment_hash=request.environment_hash,
        preprocessor=preprocessor,
        model_state=state,
        final_training_loss=float(final_loss),
    )


def encode_rows(
    checkpoint: SourceCheckpoint,
    rows: pd.DataFrame,
    *,
    batch_size: int = 4096,
) -> EncodedRows:
    transformed = checkpoint.preprocessor.transform(rows)
    model = SourceEncoder()
    model.load_state_dict(checkpoint.model_state, strict=True)
    model.eval()
    embeddings: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = torch.from_numpy(
                transformed.model_input[start : start + batch_size]
            )
            embedding, prediction = model(batch)
            embeddings.append(embedding.cpu().numpy())
            predictions.append(prediction.cpu().numpy())
    embedding = np.concatenate(embeddings, axis=0)
    source_head_cf = np.concatenate(predictions, axis=0)
    if (
        embedding.shape != (len(rows), 64)
        or source_head_cf.shape != (len(rows),)
        or not np.isfinite(embedding).all()
        or not np.isfinite(source_head_cf).all()
    ):
        raise RuntimeError("source encoder produced non-finite output")
    return EncodedRows(
        embedding=embedding,
        source_head_cf=source_head_cf,
        eligible=transformed.eligible,
    )


def save_source_checkpoint(
    checkpoint: SourceCheckpoint,
    path: Path,
) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"immutable source checkpoint exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    preprocessor = checkpoint.preprocessor
    payload = {
        "checkpoint_id": checkpoint.checkpoint_id,
        "seed": checkpoint.seed,
        "epoch_count": checkpoint.epoch_count,
        "training_row_count": checkpoint.training_row_count,
        "training_end": checkpoint.training_end.isoformat(),
        "source_cutoff": checkpoint.source_cutoff.isoformat(),
        "semantic_schema_hash": checkpoint.semantic_schema_hash,
        "label_access_manifest_hash": checkpoint.label_access_manifest_hash,
        "environment_hash": checkpoint.environment_hash,
        "final_training_loss": checkpoint.final_training_loss,
        "preprocessor": {
            "feature_order": preprocessor.feature_order,
            "calendar_features": preprocessor.calendar_features,
            "weather_features": preprocessor.weather_features,
            "static_features": preprocessor.static_features,
            "missing_indicator_features": (
                preprocessor.missing_indicator_features
            ),
            "weather_median": torch.from_numpy(
                np.asarray(preprocessor.weather_median, dtype=np.float64)
            ),
            "weather_scale": torch.from_numpy(
                np.asarray(preprocessor.weather_scale, dtype=np.float64)
            ),
            "zero_scale_weather": preprocessor.zero_scale_weather,
        },
        "model_state": dict(checkpoint.model_state),
    }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        if path.exists():
            raise FileExistsError(f"immutable source checkpoint exists: {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_source_checkpoint(path: Path) -> SourceCheckpoint:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    preprocessor_payload = payload["preprocessor"]
    preprocessor = SourcePreprocessor(
        feature_order=tuple(preprocessor_payload["feature_order"]),
        calendar_features=tuple(preprocessor_payload["calendar_features"]),
        weather_features=tuple(preprocessor_payload["weather_features"]),
        static_features=tuple(preprocessor_payload["static_features"]),
        missing_indicator_features=tuple(
            preprocessor_payload["missing_indicator_features"]
        ),
        weather_median=preprocessor_payload["weather_median"].numpy(),
        weather_scale=preprocessor_payload["weather_scale"].numpy(),
        zero_scale_weather=tuple(
            preprocessor_payload["zero_scale_weather"]
        ),
    )
    return SourceCheckpoint(
        checkpoint_id=str(payload["checkpoint_id"]),
        seed=int(payload["seed"]),
        epoch_count=int(payload["epoch_count"]),
        training_row_count=int(payload["training_row_count"]),
        training_end=pd.Timestamp(payload["training_end"]),
        source_cutoff=pd.Timestamp(payload["source_cutoff"]),
        semantic_schema_hash=str(payload["semantic_schema_hash"]),
        label_access_manifest_hash=str(payload["label_access_manifest_hash"]),
        environment_hash=str(payload["environment_hash"]),
        preprocessor=preprocessor,
        model_state={
            str(name): tensor.detach().cpu()
            for name, tensor in payload["model_state"].items()
        },
        final_training_loss=float(payload["final_training_loss"]),
    )
