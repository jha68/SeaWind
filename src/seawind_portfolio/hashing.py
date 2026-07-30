"""File and canonical table hashing for immutable prediction artifacts."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .jsonio import canonical_json_bytes


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    dtype: str


@dataclass(frozen=True)
class TableSchema:
    schema_id: str
    key_columns: tuple[str, ...]
    columns: tuple[ColumnSchema, ...]

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _encode_string(value: object, column: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{column} must contain strings")
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _encode_timestamp(value: object, column: str) -> bytes:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{column} must be timezone-aware")
    return struct.pack("<q", timestamp.tz_convert("UTC").value)


def _encode_float(value: object, column: str) -> bytes:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} must contain float-compatible values") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite value in {column}")
    if number == 0.0:
        number = 0.0
    return struct.pack("<d", number)


def _encode_int(value: object, column: str) -> bytes:
    if isinstance(value, bool):
        raise ValueError(f"{column} must contain integers")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column} must contain integers") from exc
    if number != value:
        raise ValueError(f"non-integral value in {column}")
    return struct.pack("<q", number)


def _encode_bool(value: object, column: str) -> bytes:
    if not isinstance(value, bool):
        raise ValueError(f"{column} must contain booleans")
    return b"\x01" if value else b"\x00"


def _encode_value(value: object, column: ColumnSchema) -> bytes:
    encoders = {
        "string": _encode_string,
        "timestamp_kst": _encode_timestamp,
        "float64": _encode_float,
        "int64": _encode_int,
        "bool": _encode_bool,
    }
    try:
        encoder = encoders[column.dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported canonical dtype: {column.dtype}") from exc
    return encoder(value, column.name)


def canonical_content_hash(frame: pd.DataFrame, schema: TableSchema) -> str:
    """Hash logical table content independently of its physical file encoding."""

    expected = set(schema.column_names)
    actual = set(frame.columns)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise ValueError(f"missing schema columns: {missing}")
    if extra:
        raise ValueError(f"extra schema columns: {extra}")
    if frame.duplicated(list(schema.key_columns)).any():
        raise ValueError(f"duplicate canonical key: {schema.key_columns}")

    ordered = frame.loc[:, schema.column_names].sort_values(
        list(schema.key_columns),
        kind="mergesort",
        ignore_index=True,
    )
    header = {
        "schema_id": schema.schema_id,
        "key_columns": schema.key_columns,
        "columns": [
            {"name": column.name, "dtype": column.dtype}
            for column in schema.columns
        ],
        "row_count": len(ordered),
    }
    digest = hashlib.sha256()
    header_bytes = canonical_json_bytes(header)
    digest.update(struct.pack("<Q", len(header_bytes)))
    digest.update(header_bytes)
    for row in ordered.itertuples(index=False, name=None):
        for value, column in zip(row, schema.columns, strict=True):
            digest.update(_encode_value(value, column))
    return digest.hexdigest()

