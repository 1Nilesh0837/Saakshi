"""Indian registration plate normalization, grammar validation, and state lookup.

Shared across Track 1B (RC Document AI rc_number) and Track 1A (ANPR).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STANDARD_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
BH_SERIES_REGEX = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-HJ-NP-Z]{1,2}$")
# Matches common candidate spans embedded inside noisy OCR lines.
CANDIDATE_SCAN_RE = re.compile(r"[A-Z0-9]{2}[\s\-]*[A-Z0-9]{1,2}[\s\-]*[A-Z0-9]{0,3}[\s\-]*[A-Z0-9]{4}")

STATE_CODES: dict[str, str] = {
    "AN": "ANDAMAN AND NICOBAR ISLANDS",
    "AP": "ANDHRA PRADESH",
    "AR": "ARUNACHAL PRADESH",
    "AS": "ASSAM",
    "BR": "BIHAR",
    "CG": "CHHATTISGARH",
    "CH": "CHANDIGARH",
    "DD": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "DL": "DELHI",
    "DN": "DADRA AND NAGAR HAVELI AND DAMAN AND DIU",
    "GA": "GOA",
    "GJ": "GUJARAT",
    "HP": "HIMACHAL PRADESH",
    "HR": "HARYANA",
    "JH": "JHARKHAND",
    "JK": "JAMMU AND KASHMIR",
    "KA": "KARNATAKA",
    "KL": "KERALA",
    "LA": "LADAKH",
    "LD": "LAKSHADWEEP",
    "MH": "MAHARASHTRA",
    "ML": "MEGHALAYA",
    "MN": "MANIPUR",
    "MP": "MADHYA PRADESH",
    "MZ": "MIZORAM",
    "NL": "NAGALAND",
    "OD": "ODISHA",
    "OR": "ODISHA",
    "PB": "PUNJAB",
    "PY": "PUDUCHERRY",
    "RJ": "RAJASTHAN",
    "SK": "SIKKIM",
    "TG": "TELANGANA",
    "TN": "TAMIL NADU",
    "TR": "TRIPURA",
    "TS": "TELANGANA",
    "UK": "UTTARAKHAND",
    "UA": "UTTARAKHAND",
    "UP": "UTTAR PRADESH",
    "WB": "WEST BENGAL",
}

_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "B": "8", "S": "5", "G": "6"})
_TO_LETTER = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"})


@dataclass(frozen=True)
class PlateParseResult:
    normalized: str | None
    raw: str
    plate_type: str | None  # "STANDARD", "BH_SERIES", or None
    is_valid: bool
    state: str | None
    corrections_applied: int


def clean_plate_text(text: str | None) -> str:
    """Uppercase and strip spaces/hyphens/symbols; drop optional leading IND marker."""
    if not text:
        return ""
    s = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    if s.startswith("IND") and len(s) >= 11:
        # Only strip IND if remainder starts like a state code or BH year.
        rest = s[3:]
        if rest[:2] in STATE_CODES or re.match(r"^[0-9]{2}BH", rest):
            s = rest
    return s


def _count_diff(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def _try_bh_series(raw: str) -> PlateParseResult | None:
    if len(raw) not in (9, 10):
        return None
    if BH_SERIES_REGEX.match(raw):
        return PlateParseResult(raw, raw, "BH_SERIES", True, None, 0)
    chars = list(raw)
    yr = raw[:2].translate(_TO_DIGIT)
    bh = raw[2:4].translate(str.maketrans({"8": "B", "0": "B"}))
    digits = raw[4:8].translate(_TO_DIGIT)
    series = raw[8:].translate(_TO_LETTER)
    if bh == "BH" and yr.isdigit() and digits.isdigit():
        cand = f"{yr}{bh}{digits}{series}"
        if BH_SERIES_REGEX.match(cand):
            return PlateParseResult(cand, raw, "BH_SERIES", True, None, _count_diff(raw, cand))
    return None


def _try_standard(raw: str) -> PlateParseResult | None:
    if not (7 <= len(raw) <= 11):
        return None
    if STANDARD_REGEX.match(raw) and raw[:2] in STATE_CODES:
        return PlateParseResult(raw, raw, "STANDARD", True, STATE_CODES[raw[:2]], 0)

    # Positional correction only where slot type is unambiguous:
    # [0:2]=state letters, [2:rto_end]=1-2 RTO digits, [-4:]=4 plate digits, middle=0-3 series letters.
    state_part = raw[:2].translate(_TO_LETTER)
    if state_part not in STATE_CODES:
        return None
    tail_digits = raw[-4:].translate(_TO_DIGIT)
    if not tail_digits.isdigit():
        return None

    middle = raw[2:-4]
    # Try 2-digit RTO first (most common in India, e.g. KA05, MH12), then 1-digit (legacy DL1).
    best: PlateParseResult | None = None
    for rto_len in (2, 1):
        if len(middle) < rto_len:
            continue
        rto = middle[:rto_len].translate(_TO_DIGIT)
        series = middle[rto_len:].translate(_TO_LETTER)
        if not rto.isdigit() or len(series) > 3 or (series and not series.isalpha()):
            continue
        cand = f"{state_part}{rto}{series}{tail_digits}"
        if STANDARD_REGEX.match(cand):
            edits = _count_diff(raw, cand)
            if edits <= 4 and (best is None or edits < best.corrections_applied):
                best = PlateParseResult(cand, raw, "STANDARD", True, STATE_CODES[state_part], edits)
    return best


def parse_plate(text: str | None) -> PlateParseResult:
    """Validate and optionally apply positional O/0, I/1, B/8, S/5 corrections."""
    raw = clean_plate_text(text)
    if not raw:
        return PlateParseResult(None, text or "", None, False, None, 0)

    bh = _try_bh_series(raw)
    std = _try_standard(raw)
    if bh and std:
        return bh if bh.corrections_applied <= std.corrections_applied else std
    if bh:
        return bh
    if std:
        return std
    # Valid syntax with unknown state code still rejected, keeping raw text intact.
    return PlateParseResult(None, raw, None, False, None, 0)


def extract_plate_from_text(text: str) -> PlateParseResult | None:
    """Scan noisy OCR text for the best valid Indian registration number."""
    best: PlateParseResult | None = None
    # Try full cleaned line first, then sliding regex windows.
    candidates = [text] + [m.group(0) for m in CANDIDATE_SCAN_RE.finditer(text.upper())]
    # Also try joining adjacent alphanumeric tokens (handles spaced "KA 05 MN 1234").
    tokens = re.findall(r"[A-Za-z0-9]+", text.upper())
    for i in range(len(tokens)):
        acc = ""
        for j in range(i, min(i + 5, len(tokens))):
            acc += tokens[j]
            if 7 <= len(acc) <= 14:
                candidates.append(acc)

    for cand in candidates:
        res = parse_plate(cand)
        if not res.is_valid:
            continue
        if best is None or res.corrections_applied < best.corrections_applied:
            best = res
            if res.corrections_applied == 0:
                return best
    return best
