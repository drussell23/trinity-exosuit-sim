"""
config_schema.py -- the one validator for this repo's YAML configs: fail closed, name the key.

A schema is a nested mapping whose leaves are checks: callables that take the
value and return it typed, or raise ValueError saying what it must be. A section
with a missing or unknown key, or any failed check, raises the caller's error
class with the full dotted key, before anything is built from the config.
optional(check, default) lets a key be left out; list_of(schema) checks every
item of a list (a schema mapping or a check) and names the failing index.
values_sha256 identifies validated values independently of the file's comments and layout.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable, Mapping, Sequence

Check = Callable[[Any], Any]


def values_sha256(values: Any) -> str:
    """SHA-256 of validated values in canonical JSON (sorted keys, no spaces, no NaN)."""
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"must be a finite number, got {value!r}")
    return float(value)


def number(description: str, holds: Callable[[float], bool]) -> Check:
    """A finite number for which holds(value) is true."""
    def check(value: Any) -> float:
        result = _finite(value)
        if not holds(result):
            raise ValueError(f"must be {description}, got {value!r}")
        return result
    return check


def integer(low: int, high: int) -> Check:
    def check(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"must be an integer in [{low}, {high}], got {value!r}")
        return value
    return check


def choice(options: Sequence[str]) -> Check:
    def check(value: Any) -> str:
        if value not in options:
            raise ValueError(f"must be one of {list(options)}, got {value!r}")
        return value
    return check


def boolean(value: Any) -> bool:
    """true or false exactly: 1, 0 and "yes" are refused (1 == True in Python)."""
    if not isinstance(value, bool):
        raise ValueError(f"must be true or false, got {value!r}")
    return value


def text(description: str, holds: Callable[[str], bool]) -> Check:
    def check(value: Any) -> str:
        if not isinstance(value, str) or not holds(value):
            raise ValueError(f"must be {description}, got {value!r}")
        return value
    return check


class optional:
    """A key that may be left out: its default is used (and is not checked).

    When the default is None, an explicit null means the same as leaving the key out,
    so a checked result validates again unchanged."""

    def __init__(self, check: Any, default: Any = None):
        self.check, self.default = check, default


class _Nested(ValueError):
    """A failure inside a list item, already carrying its full dotted name."""


def list_of(item: Any, min_len: int = 0, max_len: int = 1_000_000) -> Check:
    """A list whose items each pass `item`: a schema mapping or a check."""
    def check(value: Any) -> list:
        if not isinstance(value, list) or not min_len <= len(value) <= max_len:
            raise ValueError(f"must be a list of {min_len}..{max_len} items, got {value!r:.80}")
        return [_item(item, element, f"[{index}]") for index, element in enumerate(value)]
    return check


def _item(item: Any, element: Any, where: str) -> Any:
    if isinstance(item, Mapping):
        return validate(element, item, _Nested, where)
    try:
        return item(element)
    except _Nested:
        raise
    except ValueError as problem:
        raise _Nested(f"{where} {problem}") from None


def vector(size: int, element: Check | None = None) -> Check:
    """A list of exactly `size` finite numbers (each also passing `element`, if given)."""
    def check(value: Any) -> list[float]:
        if not isinstance(value, list) or len(value) != size:
            raise ValueError(f"must be a list of {size} numbers, got {value!r:.80}")
        return [(element or _finite)(v) for v in value]
    return check


POSITIVE = number("> 0", lambda v: v > 0.0)
NON_NEGATIVE = number(">= 0", lambda v: v >= 0.0)
FRACTION = number("in [0, 1]", lambda v: 0.0 <= v <= 1.0)
FINITE = number("finite", lambda v: True)


def validate(values: Any, schema: Mapping[str, Any], error: type[Exception], prefix: str = "",
             what: str = "the config") -> dict[str, Any]:
    """values checked against schema, as plain typed data; `error` names the first problem."""
    if not isinstance(values, Mapping):
        raise error(f"{prefix or what} must be a mapping, got {type(values).__name__}")
    missing = [key for key, rule in schema.items() if key not in values and not isinstance(rule, optional)]
    unknown = sorted(set(values) - set(schema))
    if missing or unknown:
        raise error(f"{prefix or what} keys missing: {missing or 'none'}; unknown: {unknown or 'none'}")
    result: dict[str, Any] = {}
    for key, rule in schema.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(rule, optional):
            if key not in values or (values[key] is None and rule.default is None):
                result[key] = rule.default
                continue
            rule = rule.check
        result[key] = _checked(values[key], rule, error, name, what)
    return result


def _checked(value: Any, rule: Any, error: type[Exception], name: str, what: str) -> Any:
    if isinstance(rule, Mapping):
        return validate(value, rule, error, name, what)
    try:
        return rule(value)
    except _Nested as nested:  # "[3] ..." or "[3].key ...": joined onto this key's name
        text = str(nested)
        raise error(f"{name}{text if text.startswith('[') else ' ' + text}") from None
    except ValueError as problem:
        raise error(f"{name} {problem}") from None
