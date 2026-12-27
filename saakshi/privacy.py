"""Mask personal data before displaying, logging, or exporting reports."""

from __future__ import annotations

from dataclasses import replace

from saakshi.models import FieldReading


def mask_value(value: str | None, keep_tail: int = 4) -> str | None:
    """Hide all characters except a short suffix; fully mask short values; UNKNOWN -> None."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return ""
    if cleaned.upper() == "UNKNOWN":
        return None
    if len(cleaned) <= keep_tail + 2:
        return "*" * max(4, len(cleaned))
    return f"{'*' * (len(cleaned) - keep_tail)}{cleaned[-keep_tail:]}"


def mask_owner_name(name: str | None) -> str | None:
    """Keep only the first letter of each word in an owner name; UNKNOWN -> None."""
    if name is None:
        return None
    cleaned = name.strip()
    if not cleaned:
        return ""
    if cleaned.upper() == "UNKNOWN":
        return None
    parts = cleaned.split()
    return " ".join(f"{p[0]}{'*' * max(3, len(p) - 1)}" for p in parts)


def mask_fields(
    fields: dict[str, FieldReading],
    sensitive_keys: list[str],
) -> dict[str, FieldReading]:
    """Return a copy of fields with personal/identifying values masked."""
    sensitive = set(sensitive_keys)
    masked: dict[str, FieldReading] = {}
    for key, reading in fields.items():
        if key not in sensitive:
            masked[key] = reading
            continue
        mask_fn = mask_owner_name if key == "owner_name" else mask_value
        masked[key] = replace(
            reading,
            value=mask_fn(reading.value),
            raw_value=mask_fn(reading.raw_value),
            original_value=mask_fn(reading.original_value),
        )
    return masked
