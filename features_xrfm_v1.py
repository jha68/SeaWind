from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_selection_gbdt import feature_family_columns


XRFM_FEATURE_FAMILIES = frozenset({"neural_compact_v1", "spatial_full"})
RAW_CATEGORICAL_COLUMNS = frozenset({"month", "hour", "dayofweek", "season"})


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_xrfm_feature_frame(
    frame: pd.DataFrame, feature_family: str
) -> pd.DataFrame:
    if feature_family not in XRFM_FEATURE_FAMILIES:
        raise ValueError(f"unknown xRFM feature family: {feature_family}")
    columns = feature_family_columns(list(frame.columns), feature_family)
    return frame.loc[:, columns].copy()


def _is_binary(values: pd.Series) -> bool:
    finite = pd.to_numeric(values, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    unique = set(finite.dropna().astype(float).unique().tolist())
    return bool(unique) and unique.issubset({0.0, 1.0})


def classify_feature(column: str, values: pd.Series) -> str:
    if column in RAW_CATEGORICAL_COLUMNS:
        return "categorical_raw"
    if column.endswith(("_sin", "_cos")):
        return "cyclic_encoded"
    if _is_binary(values):
        return "binary"
    return "continuous"


@dataclass(frozen=True)
class FeatureSchemaRow:
    input_column: str
    feature_type: str
    imputation: str
    scaled: bool
    output_columns: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_column": self.input_column,
            "feature_type": self.feature_type,
            "imputation": self.imputation,
            "scaled": self.scaled,
            "output_columns": list(self.output_columns),
        }


class XRFMFeaturePreprocessor:
    """Fold-local typed preprocessing for xRFM distance kernels."""

    def __init__(self) -> None:
        self.input_columns: list[str] = []
        self.dropped_all_nonfinite: list[str] = []
        self.dropped_constant: list[str] = []
        self.feature_types: dict[str, str] = {}
        self.continuous_columns: list[str] = []
        self.cyclic_columns: list[str] = []
        self.binary_columns: list[str] = []
        self.categorical_columns: list[str] = []
        self.numeric_medians: dict[str, float] = {}
        self.binary_modes: dict[str, float] = {}
        self.scaler: StandardScaler | None = None
        self.encoder: OneHotEncoder | None = None
        self.output_columns: list[str] = []
        self.categorical_output_groups: list[list[int]] = []
        self.schema_rows: list[FeatureSchemaRow] = []

    @staticmethod
    def _numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        if not columns:
            return pd.DataFrame(index=frame.index)
        return (
            frame.loc[:, columns]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

    def fit(self, frame: pd.DataFrame) -> "XRFMFeaturePreprocessor":
        if frame.empty:
            raise ValueError("cannot fit xRFM preprocessor on an empty frame")
        numeric = self._numeric(frame, list(frame.columns))
        self.input_columns = list(frame.columns)
        self.dropped_all_nonfinite = [
            column for column in numeric if numeric[column].notna().sum() == 0
        ]
        candidates = [
            column for column in self.input_columns if column not in self.dropped_all_nonfinite
        ]
        self.dropped_constant = [
            column
            for column in candidates
            if numeric[column].dropna().nunique() <= 1
        ]
        kept = [
            column
            for column in candidates
            if column not in self.dropped_constant
        ]
        if not kept:
            raise ValueError("xRFM preprocessing removed every feature")

        self.feature_types = {
            column: classify_feature(column, frame[column]) for column in kept
        }
        self.continuous_columns = [
            column for column in kept if self.feature_types[column] == "continuous"
        ]
        self.cyclic_columns = [
            column for column in kept if self.feature_types[column] == "cyclic_encoded"
        ]
        self.binary_columns = [
            column for column in kept if self.feature_types[column] == "binary"
        ]
        self.categorical_columns = [
            column for column in kept if self.feature_types[column] == "categorical_raw"
        ]

        scaled_columns = self.continuous_columns + self.cyclic_columns
        scaled = self._numeric(frame, scaled_columns)
        self.numeric_medians = {
            column: float(scaled[column].median()) for column in scaled_columns
        }
        if scaled_columns:
            scaled = scaled.fillna(self.numeric_medians)
            self.scaler = StandardScaler().fit(scaled.to_numpy(dtype=np.float64))

        binary = self._numeric(frame, self.binary_columns)
        for column in self.binary_columns:
            modes = binary[column].dropna().mode()
            self.binary_modes[column] = float(modes.iloc[0]) if len(modes) else 0.0

        if self.categorical_columns:
            categorical = frame.loc[:, self.categorical_columns].copy()
            categorical = categorical.astype("string").fillna("__MISSING__")
            self.encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32,
            ).fit(categorical)

        self.output_columns = [*scaled_columns, *self.binary_columns]
        self.schema_rows = []
        for column in scaled_columns:
            self.schema_rows.append(
                FeatureSchemaRow(
                    input_column=column,
                    feature_type=self.feature_types[column],
                    imputation="train_median",
                    scaled=True,
                    output_columns=(column,),
                )
            )
        for column in self.binary_columns:
            self.schema_rows.append(
                FeatureSchemaRow(
                    input_column=column,
                    feature_type="binary",
                    imputation="train_mode",
                    scaled=False,
                    output_columns=(column,),
                )
            )

        self.categorical_output_groups = []
        offset = len(self.output_columns)
        if self.encoder is not None:
            encoded_names = self.encoder.get_feature_names_out(
                self.categorical_columns
            ).tolist()
            self.output_columns.extend(encoded_names)
            cursor = 0
            for column, categories in zip(
                self.categorical_columns, self.encoder.categories_, strict=True
            ):
                length = len(categories)
                names = tuple(encoded_names[cursor : cursor + length])
                indices = list(range(offset + cursor, offset + cursor + length))
                self.categorical_output_groups.append(indices)
                self.schema_rows.append(
                    FeatureSchemaRow(
                        input_column=column,
                        feature_type="categorical_raw",
                        imputation="missing_category",
                        scaled=False,
                        output_columns=names,
                    )
                )
                cursor += length
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        missing = sorted(set(self.input_columns) - set(frame.columns))
        if missing:
            raise ValueError(f"xRFM transform frame is missing columns: {missing}")
        scaled_columns = self.continuous_columns + self.cyclic_columns
        blocks: list[np.ndarray] = []
        if scaled_columns:
            if self.scaler is None:
                raise RuntimeError("xRFM scaler was not fitted")
            scaled = self._numeric(frame, scaled_columns).fillna(self.numeric_medians)
            blocks.append(
                self.scaler.transform(scaled.to_numpy(dtype=np.float64)).astype(
                    np.float32
                )
            )
        if self.binary_columns:
            binary = self._numeric(frame, self.binary_columns).fillna(
                self.binary_modes
            )
            blocks.append(binary.to_numpy(dtype=np.float32))
        if self.categorical_columns:
            if self.encoder is None:
                raise RuntimeError("xRFM categorical encoder was not fitted")
            categorical = (
                frame.loc[:, self.categorical_columns]
                .astype("string")
                .fillna("__MISSING__")
            )
            blocks.append(self.encoder.transform(categorical).astype(np.float32))
        if not blocks:
            raise RuntimeError("xRFM preprocessor has no output blocks")
        result = np.concatenate(blocks, axis=1)
        if result.shape[1] != len(self.output_columns):
            raise RuntimeError("xRFM output feature count does not match schema")
        if not np.isfinite(result).all():
            raise ValueError("xRFM transformed features contain non-finite values")
        return result

    def categorical_info(self, torch_module: Any, device: Any) -> dict[str, Any]:
        categorical = [
            torch_module.tensor(indices, dtype=torch_module.long, device=device)
            for indices in self.categorical_output_groups
        ]
        categorical_set = {index for group in self.categorical_output_groups for index in group}
        numerical = [
            index for index in range(len(self.output_columns)) if index not in categorical_set
        ]
        return {
            "numerical_indices": torch_module.tensor(
                numerical, dtype=torch_module.long, device=device
            ),
            "categorical_indices": categorical,
            "categorical_vectors": [
                torch_module.eye(len(indices), dtype=torch_module.float32, device=device)
                for indices in self.categorical_output_groups
            ],
        }

    def metadata(self) -> dict[str, Any]:
        rows = [row.as_dict() for row in self.schema_rows]
        payload = {
            "input_columns": self.input_columns,
            "dropped_all_nonfinite": self.dropped_all_nonfinite,
            "dropped_constant": self.dropped_constant,
            "feature_schema": rows,
            "output_columns": self.output_columns,
            "categorical_output_groups": self.categorical_output_groups,
        }
        payload["feature_name_order_sha256"] = canonical_sha256(self.output_columns)
        payload["feature_schema_sha256"] = canonical_sha256(rows)
        return payload


__all__ = [
    "FeatureSchemaRow",
    "RAW_CATEGORICAL_COLUMNS",
    "XRFMFeaturePreprocessor",
    "XRFM_FEATURE_FAMILIES",
    "canonical_sha256",
    "classify_feature",
    "select_xrfm_feature_frame",
]
