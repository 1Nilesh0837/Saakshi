"""Core typed data structures for Saakshi evidence checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


def is_missing_value(value: Any) -> bool:
    """Treat None, blank strings, and literal 'UNKNOWN' (any case) as missing."""
    if value is None:
        return True
    text = str(value).strip()
    return not text or text.upper() == "UNKNOWN"


class Verdict(StrEnum):
    CONSISTENT = "Consistent"
    CONTRADICTION = "Contradiction found"
    INSUFFICIENT = "Not enough evidence"


@dataclass(frozen=True)
class FieldReading:
    """Single extracted claim linked back to its source image and crop box."""

    value: str | None
    confidence: float | None
    source_image: str | None
    crop_box: tuple[int, int, int, int] | None = None
    raw_value: str | None = None
    edited_by_user: bool = False
    original_value: str | None = None


@dataclass(frozen=True)
class RuleFinding:
    """One transparent trust-score adjustment produced by a rule."""

    rule_id: str
    label: str
    delta: int
    severity: str
    message: str
    source_image: str | None = None
    crop_box: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class NextPhotoRequest:
    """One targeted photo challenge to resolve the biggest remaining doubt."""

    code: str
    reason: str
    instruction: str


@dataclass(frozen=True)
class EvidencePassport:
    """Final masked report. Warnings support human review, never prove fraud."""

    verdict: Verdict
    trust_score: int | None
    score_note: str
    fields: dict[str, FieldReading] = field(default_factory=dict)
    findings: list[RuleFinding] = field(default_factory=list)
    next_photo: NextPhotoRequest | None = None
    missing_inputs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["verdict"] = self.verdict.value
        return data
