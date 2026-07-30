"""Strict, canonical JSON I/O for immutable registry records."""

from __future__ import annotations

import json
import os
import tempfile
import types
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, TypeVar, Union, get_args, get_origin, get_type_hints

T = TypeVar("T")


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_json_bytes(value: object) -> bytes:
    """Return UTF-8 canonical JSON with stable keys and a trailing newline."""

    payload = json.dumps(
        _json_value(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (payload + "\n").encode("utf-8")


def _convert_value(value: object, annotation: object, field_name: str) -> object:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors: list[Exception] = []
        for option in args:
            if option is type(None):
                continue
            try:
                return _convert_value(value, option, field_name)
            except (TypeError, ValueError) as exc:
                errors.append(exc)
        raise ValueError(f"invalid value for {field_name}: {value!r}") from (
            errors[-1] if errors else None
        )

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        try:
            return annotation(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid enum for {field_name}: {value!r}") from exc

    if isinstance(annotation, type) and is_dataclass(annotation):
        if not isinstance(value, Mapping):
            raise TypeError(f"{field_name} must be an object")
        return _strict_from_mapping(value, annotation)

    if origin in (tuple, list):
        if not isinstance(value, list):
            raise TypeError(f"{field_name} must be a JSON array")
        item_type = args[0] if args else Any
        converted = [
            _convert_value(item, item_type, f"{field_name}[{index}]")
            for index, item in enumerate(value)
        ]
        if field_name.endswith("_ids") and all(
            isinstance(item, str) for item in converted
        ):
            if len(converted) != len(set(converted)):
                raise ValueError(f"duplicate identifiers in {field_name}")
        return tuple(converted) if origin is tuple else converted

    if origin is dict:
        if not isinstance(value, Mapping):
            raise TypeError(f"{field_name} must be a JSON object")
        key_type, value_type = args if args else (Any, Any)
        return {
            _convert_value(key, key_type, f"{field_name}.key"):
            _convert_value(item, value_type, f"{field_name}.{key}")
            for key, item in value.items()
        }

    if annotation is Any:
        return value
    if annotation is float and isinstance(value, (int, float)) and not isinstance(
        value, bool
    ):
        return float(value)
    if annotation is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if annotation is bool and isinstance(value, bool):
        return value
    if annotation is str and isinstance(value, str):
        return value
    if isinstance(annotation, type) and isinstance(value, annotation):
        return value
    raise TypeError(f"invalid type for {field_name}: expected {annotation!r}")


def _validate_identifier(field_name: str, value: object) -> None:
    if field_name.endswith("_id") and isinstance(value, str) and not value.strip():
        raise ValueError(f"{field_name} must be a non-empty identifier")


def _strict_from_mapping(value: Mapping[str, object], cls: type[T]) -> T:
    contract_fields = {field.name: field for field in fields(cls)}
    provided = set(value)
    expected = set(contract_fields)
    extra = sorted(provided - expected)
    missing = sorted(expected - provided)
    if extra:
        raise ValueError(f"extra contract keys for {cls.__name__}: {extra}")
    if missing:
        raise ValueError(f"missing contract keys for {cls.__name__}: {missing}")

    hints = get_type_hints(cls)
    converted: dict[str, object] = {}
    for name in contract_fields:
        item = _convert_value(value[name], hints[name], name)
        _validate_identifier(name, item)
        converted[name] = item
    return cls(**converted)


def load_strict_dataclass(path: Path, cls: type[T]) -> T:
    """Load exactly one frozen dataclass contract from JSON."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must contain a JSON object")
    return _strict_from_mapping(value, cls)


def atomic_write_json(path: Path, value: Mapping[str, object]) -> None:
    """Create an immutable JSON record atomically on the destination filesystem."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"immutable record already exists: {path}")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"immutable record already exists: {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
