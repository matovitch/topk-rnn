# Ported from lpap_v3 src/lpap/runtime/config.py
"""Strict TOML to frozen dataclass loader: unknown keys are errors; missing keys use field defaults when present."""

from __future__ import annotations

import dataclasses
import tomllib
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


class ConfigError(ValueError):
    pass


def _is_optional(annotation: Any) -> bool:
    return typing.get_origin(annotation) in (typing.Union, types.UnionType) and type(None) in typing.get_args(
        annotation
    )


def _convert(annotation: Any, value: Any, path: str) -> Any:
    if _is_optional(annotation):
        if value is None:
            return None
        (inner,) = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        return _convert(inner, value, path)
    if dataclasses.is_dataclass(annotation):
        return from_dict(annotation, value, path)
    origin = typing.get_origin(annotation)
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{path}: expected a list")
        (item, ellipsis) = typing.get_args(annotation)
        assert ellipsis is Ellipsis
        return tuple(_convert(item, element, f"{path}[{index}]") for index, element in enumerate(value))
    if annotation is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if annotation in (int, float, str, bool):
        if type(value) is not annotation:
            raise ConfigError(f"{path}: expected {annotation.__name__}, got {type(value).__name__}")
        return value
    raise ConfigError(f"{path}: unsupported type {annotation!r}")


def from_dict(cls: type[T], data: Any, path: str = "") -> T:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or cls.__name__}: expected a table")
    hints = typing.get_type_hints(cls)
    field_map = {field.name: field for field in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(field_map))
    if unknown:
        raise ConfigError(f"{path or cls.__name__}: unknown keys {unknown}")
    values = {}
    for name, field in field_map.items():
        where = f"{path}.{name}" if path else name
        if name not in data:
            if field.default is not dataclasses.MISSING:
                values[name] = field.default
                continue
            if field.default_factory is not dataclasses.MISSING:
                values[name] = field.default_factory()
                continue
            if _is_optional(hints[name]):
                values[name] = None
                continue
            raise ConfigError(f"{where}: missing")
        values[name] = _convert(hints[name], data[name], where)
    return cls(**values)


def apply_overrides(data: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Set dotted keys. New leaves are allowed (optional fields absent from the TOML); ``from_dict`` rejects typos."""
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        table = data
        for key in parents:
            if not isinstance(table.get(key), dict):
                raise ConfigError(f"{dotted}: no table {key!r}")
            table = table[key]
        table[leaf] = value
    return data


def load(cls: type[T], path: str | Path, overrides: dict[str, Any] | None = None) -> T:
    with Path(path).open("rb") as f:
        data = tomllib.load(f)
    return from_dict(cls, apply_overrides(data, overrides or {}))


def to_dict(config: Any) -> dict[str, Any]:
    return dataclasses.asdict(config)
