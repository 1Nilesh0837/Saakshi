"""Track 1B: RC Document Intelligence (quality check, rotation, OCR, state/type, key-value fields).

No raw personal data is printed by the CLI; outputs go to E:/Saakshi/data/saakshi_meta/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from saakshi.config import load_config
from saakshi.env import configure_runtime_env
from saakshi.models import FieldReading, is_missing_value
from saakshi.plates import STATE_CODES, extract_plate_from_text

STATES_BY_ALIAS: list[tuple[str, str]] = sorted(
    [
        ("ANDAMAN AND NICOBAR", "ANDAMAN AND NICOBAR ISLANDS"),
        ("ANDHRA PRADESH", "ANDHRA PRADESH"),
        ("ARUNACHAL PRADESH", "ARUNACHAL PRADESH"),
        ("ASSAM", "ASSAM"),
        ("BIHAR", "BIHAR"),
        ("CHANDIGARH", "CHANDIGARH"),
        ("CHHATTISGARH", "CHHATTISGARH"),
        ("CHHATISGARH", "CHHATTISGARH"),
        ("DADRA AND NAGAR HAVELI", "DADRA AND NAGAR HAVELI AND DAMAN AND DIU"),
        ("DAMAN AND DIU", "DADRA AND NAGAR HAVELI AND DAMAN AND DIU"),
        ("NCT OF DELHI", "DELHI"),
        ("GOVT OF DELHI", "DELHI"),
        ("DELHI", "DELHI"),
        ("GOA", "GOA"),
        ("GUJARAT", "GUJARAT"),
        ("HARYANA", "HARYANA"),
        ("HIMACHAL PRADESH", "HIMACHAL PRADESH"),
        ("JAMMU AND KASHMIR", "JAMMU AND KASHMIR"),
        ("JHARKHAND", "JHARKHAND"),
        ("KARNATAKA", "KARNATAKA"),
        ("KERALA", "KERALA"),
        ("LADAKH", "LADAKH"),
        ("LAKSHADWEEP", "LAKSHADWEEP"),
        ("MADHYA PRADESH", "MADHYA PRADESH"),
        ("MAHARASHTRA", "MAHARASHTRA"),
        ("MANIPUR", "MANIPUR"),
        ("MEGHALAYA", "MEGHALAYA"),
        ("MIZORAM", "MIZORAM"),
        ("NAGALAND", "NAGALAND"),
        ("ODISHA", "ODISHA"),
        ("ORISSA", "ODISHA"),
        ("PUDUCHERRY", "PUDUCHERRY"),
        ("PONDICHERRY", "PUDUCHERRY"),
        ("PUNJAB", "PUNJAB"),
        ("RAJASTHAN", "RAJASTHAN"),
        ("SIKKIM", "SIKKIM"),
        ("TAMIL NADU", "TAMIL NADU"),
        ("TELANGANA", "TELANGANA"),
        ("TRIPURA", "TRIPURA"),
        ("UTTAR PRADESH", "UTTAR PRADESH"),
        ("UTTARAKHAND", "UTTARAKHAND"),
        ("UTTARANCHAL", "UTTARAKHAND"),
        ("WEST BENGAL", "WEST BENGAL"),
    ],
    key=lambda kv: -len(kv[0]),
)

MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

FUEL_RE = re.compile(
    r"\b(PETROL\s*/\s*CNG|PETROL\s*/\s*LPG|PETROL\s*/\s*HYBRID|DIESEL\s*/\s*HYBRID|"
    r"PURE\s*EV|ELECTRIC(?:\(BOV\))?|BOV|PETROL|DIESEL|CNG|LPG|HYBRID|ETHANOL|HYDROGEN)\b",
    re.I,
)
NORMS_RE = re.compile(
    r"\b(BHARAT\s*STAGE[\s\-]*(?:VI|IV|III|II|I|6|4|3|2|1|V1|1V)|"
    r"BS[\s\-]*(?:VI|IV|III|II|I|6|4|3|2|1|V1|1V)|"
    r"EURO[\s\-]*(?:VI|IV|III|II|I|6|4|3|2|1))\b",
    re.I,
)
CLASS_RE = re.compile(
    r"\b(MOTOR\s*CAR\s*\(LMV\)|LMV\s*\(CAR\)|MOTOR\s*CAR|LMV|MCWG|MCWOG|M-?CYCLE(?:/SCOOTER)?|SCOOTER|"
    r"2WN|3WT|THREE\s*WHEELER|AUTO\s*RICKSHAW|E-?RICKSHAW|LGV|HGV|MGV|GOODS\s*CARRIER|"
    r"TRACTOR|BUS|OMNIBUS|MAXI\s*CAB|MOTOR\s*CAB)(?=\s|$|[,;/])",
    re.I,
)

DATE_PATTERNS = [
    re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b"),
    re.compile(r"\b(\d{1,2})[\s\-/.]([A-Za-z]{3,4})[\s\-/.](\d{4})\b"),
]

# Anchors checked after label extraction; stop words prevent grabbing adjacent labels as values.
STOP_LABELS_RE = re.compile(
    r"\b(REGN\.?\s*NO|REG\.?\s*NO|REGISTRATION|DATE\s*OF\s*REG|REGN\.?\s*UPTO|VALID\s*UPTO|"
    r"CHASSIS|ENGINE|OWNER\s*NAME|OWNER\s*S[/.]?\s*N|S/W/D|SON/WIFE|FATHER|ADDRESS|"
    r"FUEL|MAKER|MODEL|CLASS|EMISSION|NORMS|HYPOTHEC|FINANC|COLOUR|COLOR|SEATING|"
    r"CUBIC|WHEEL\s*BASE|CYLINDER|UNLADEN|GROSS|MFG|SIGNATURE|REGISTERING\s*AUTH)\b",
    re.I,
)

ANCHOR_PATTERNS: dict[str, re.Pattern[str]] = {
    "rc_number": re.compile(r"\b(?:REGN\.?|REG\.?|REGD\.?|REGISTRATION)\s*(?:NO\.?|NUMBER|#)?\b", re.I),
    "registration_date": re.compile(r"\b(?:DATE\s*OF\s*REG(?:N|ISTRATION|\.)?|REGN\.?\s*(?:DT|DATE)|REG\.?\s*(?:DT|DATE)|REGD\.?\s*(?:DT|DATE|ON)|D\.?\s*O\.?\s*R\.?)\b", re.I),
    "registration_validity": re.compile(r"\b(?:REGN\.?\s*UPTO|REG\.?\s*VALID(?:ITY)?|VALID\s*UPTO|VALID\s*TILL|REGN\.?\s*VALIDITY|FITNESS\s*UPTO|TAX\s*UPTO|UP\s*TO|VALIDITY)\b", re.I),
    "chassis_number": re.compile(r"\b(?:CHASSIS\s*(?:NO\.?|NUMBER)?|CH\.?\s*NO\.?|CHNO|VIN)\b", re.I),
    "engine_number": re.compile(r"\b(?:ENGINE\s*(?:/\s*MOTOR)?\s*(?:NO\.?|NUMBER)?|ENG\.?\s*NO\.?|MOTOR\s*(?:NO\.?|NUMBER)?|ENO)\b", re.I),
    "owner_name": re.compile(
        r"\b(?:REGISTERED\s*OWNER|OWNER\s*NAME|OWNER'?S?\s*NAME|NAME\s*OF\s*(?:THE\s*)?OWNER|"
        r"(?<!MAKER'S\s)(?<!MAKERS\s)(?<!MAKER\s)(?<!MODEL\s)(?<!FATHER'S\s)(?<!FATHERS\s)(?<!FATHER\s)"
        r"(?<!HUSBAND'S\s)(?<!HUSBAND\s)(?<!BANK\s)(?<!FINANCER\s)(?<!DEALER\s)(?<!STATE\s)NAME)\b",
        re.I,
    ),
    "owner_serial": re.compile(r"\b(?:OWNER\s*(?:SR\.?|SRL\.?|SERIAL|NO\.?)|O\.?\s*S\.?\s*NO\.?|NO\.?\s*OF\s*OWNER|OWNERSHIP(?:\s*SR\.?)?|SR\.?\s*NO\.?|SERIAL\s*NO\.?)\b", re.I),
    "fuel": re.compile(r"\b(?:FUEL(?:\s*USED|\s*TYPE)?)\b", re.I),
    "maker_model": re.compile(r"\b(?:MAKER'?S?\s*NAME|MAKER\s*/\s*MODEL|MAKER\s*CLASS|MODEL(?:\s*NAME)?|MAKERS\s*CLASS|MFR\.?|MFG\.?\s*BY)\b", re.I),
    "vehicle_class": re.compile(r"\b(?:VEHICLE\s*CLASS|VEH\.?\s*CLASS|CLASS\s*OF\s*VEH(?:ICLE)?)\b", re.I),
    "emission_norms": re.compile(r"\b(?:EMISSION\s*NORMS?|NORMS?)\b", re.I),
    "financer": re.compile(r"\b(?:HYPOTHECATED\s*TO|HYPOTHECATION|HYPOTH\.?\s*DETAILS|FINANCER|FINANCIER|FINANCE|HPA|HYP\s*WITH|LEASED\s*TO)\b", re.I),
    "address": re.compile(r"\b(?:PRESENT\s*ADDRESS|PERMANENT\s*ADDRESS|ADDRESS|ADDR\.?)\b", re.I),
}

ANCHOR_KEYWORDS_RE = re.compile(
    r"(REGISTRATION|REGN|CHASSIS|ENGINE|OWNER|MAKER|MODEL|FUEL|HYPOTHEC|VAHAN|PARIVAHAN|ADDRESS|KARNATAKA|MAHARASHTRA|DELHI)",
    re.I,
)


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def height(self) -> int:
        return max(1, self.bbox[3] - self.bbox[1])

    @property
    def width(self) -> int:
        return max(1, self.bbox[2] - self.bbox[0])


@dataclass(frozen=True)
class ImageQuality:
    width: int
    height: int
    blur_score: float
    brightness: float
    glare_ratio: float
    warnings: list[str]


@dataclass(frozen=True)
class RcResult:
    source_image: str
    doc_type: str
    state: str | None
    is_screenshot: bool
    rotated_deg: int
    quality: ImageQuality
    fields: dict[str, FieldReading]
    latency_ms: float
    error: str | None = None

    def to_section7_rc(self) -> dict[str, Any]:
        """Convert to inspection schema `rc` object (unmasked — caller masks before display/logs)."""
        return {
            "doc_type": self.doc_type,
            "state": self.state or "UNKNOWN",
            "fields": {k: v.value for k, v in self.fields.items() if not is_missing_value(v.value)},
            "field_confidence": {
                k: round(float(v.confidence), 4)
                for k, v in self.fields.items()
                if not is_missing_value(v.value) and v.confidence is not None
            },
        }


def parse_date_iso(text: str | None) -> str | None:
    if not text:
        return None
    for idx, pat in enumerate(DATE_PATTERNS):
        m = pat.search(text)
        if not m:
            continue
        try:
            if idx == 0:
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            elif idx == 1:
                d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            else:
                d = int(m.group(1))
                mo = MONTHS.get(m.group(2).upper(), 0)
                y = int(m.group(3))
            if not (1950 <= y <= 2075) or mo == 0:
                continue
            return dt.date(y, mo, d).isoformat()
        except ValueError:
            continue
    return None


def _clean_after_label(text: str, match: re.Match[str]) -> str:
    tail = text[match.end():].lstrip(" :.-/=#\t")
    return tail.strip()


def _union_box(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int] | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def sort_lines(lines: list[OcrLine]) -> list[OcrLine]:
    if not lines:
        return []
    med_h = statistics.median(l.height for l in lines)
    band = max(8.0, med_h * 0.65)
    return sorted(lines, key=lambda l: (round(l.cy / band), l.bbox[0]))


def _find_value_candidates(lines: list[OcrLine], anchor_idx: int, match: re.Match[str]) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Return ordered (text, confidence, bbox) candidates from inline tail, right cell, or next line."""
    cur = lines[anchor_idx]
    out: list[tuple[str, float, tuple[int, int, int, int]]] = []
    inline = _clean_after_label(cur.text, match)
    if inline:
        out.append((inline, cur.confidence, cur.bbox))

    # Same row to the right (tabular RC smart cards / VAHAN printouts).
    row_tol = max(14.0, cur.height * 0.9)
    right = [
        l for j, l in enumerate(lines)
        if j != anchor_idx and abs(l.cy - cur.cy) <= row_tol and l.bbox[0] >= cur.bbox[2] - 10
    ]
    right.sort(key=lambda l: l.bbox[0])
    for r in right[:2]:
        if r.text.strip():
            out.append((r.text.strip(), r.confidence, r.bbox))

    # Immediate next 2 lines below (handles column gap or label-only line before value).
    for step in (1, 2):
        if anchor_idx + step < len(lines):
            nxt = lines[anchor_idx + step]
            if nxt.text.strip() and abs(nxt.bbox[0] - cur.bbox[0]) < max(350, cur.width * 4):
                out.append((nxt.text.strip(), nxt.confidence, nxt.bbox))
    return out


def _clean_alnum_token(text: str, min_len: int, max_len: int) -> str | None:
    for tok in re.findall(r"[A-Za-z0-9*~/\-]{5,25}", text.upper()):
        cleaned = re.sub(r"[^A-Z0-9]", "", tok)
        if min_len <= len(cleaned) <= max_len and any(c.isdigit() for c in cleaned):
            return cleaned
    return None


def _looks_like_screenshot(lines: list[OcrLine]) -> bool:
    full = " ".join(l.text for l in lines).upper()
    if any(k in full for k in ("MPARIVAHAN", "DIGILOCKER", "VIRTUAL RC", "NEXTGEN MPARIVAHAN", "TAP TO VIEW")):
        return True
    if lines:
        top_text = " ".join(l.text for l in lines[:3])
        if re.search(r"\b\d{1,2}:\d{2}\b", top_text) and re.search(r"\b(4G|5G|VOLTE|LTE|\d{1,3}%)\b", top_text, re.I):
            return True
    return False


def classify_doc_type(lines: list[OcrLine], width: int, height: int) -> tuple[str, bool]:
    full = " ".join(l.text for l in lines).upper()
    is_shot = _looks_like_screenshot(lines)
    if is_shot:
        return "MOBILE_SCREENSHOT", True
    if any(k in full for k in ("VEHICLE PARTICULARS", "VAHAN", "PARIVAHAN.GOV.IN", "REGISTRATION DETAILS")):
        return "VAHAN_PRINTOUT", False
    if "FORM 23" in full or "FORM-23" in full or "BOOK NO" in full or ("ORIGINAL" in full and "RC" in full):
        return "RC_BOOK", False

    has_front = any(k in full for k in ("OWNER NAME", "REGN", "CERTIFICATE OF REGISTRATION", "INDIAN UNION", "ADDRESS"))
    has_back = any(k in full for k in ("CUBIC CAPACITY", "WHEEL BASE", "SEATING CAP", "UNLADEN WT", "NO OF CYL", "NO. OF CYL", "BODY TYPE"))
    if has_back and not has_front:
        return "SMART_CARD_BACK", False
    if has_front:
        return "SMART_CARD_FRONT", False
    if height > width * 1.25 and len(lines) >= 12:
        return "VAHAN_PRINTOUT", False
    return "UNKNOWN", False


def detect_state(lines: list[OcrLine], rc_number: str | None) -> str | None:
    full = re.sub(r"[^A-Z0-9\s]", " ", " ".join(l.text for l in lines).upper())
    full = re.sub(r"\s+", " ", full)
    for alias, canonical in STATES_BY_ALIAS:
        if f" {alias} " in f" {full} ":
            return canonical
    if rc_number and len(rc_number) >= 2 and rc_number[:2] in STATE_CODES:
        return STATE_CODES[rc_number[:2]]
    return None


def extract_rc_fields(
    raw_lines: list[OcrLine],
    source_image: str,
) -> tuple[str, str | None, bool, dict[str, FieldReading]]:
    """Extract structured Track 1B fields from OCR lines, keeping raw values and crop boxes."""
    lines = sort_lines([l for l in raw_lines if l.text.strip()])
    width = max((l.bbox[2] for l in lines), default=1)
    height = max((l.bbox[3] for l in lines), default=1)
    doc_type, is_shot = classify_doc_type(lines, width, height)

    fields: dict[str, FieldReading] = {}

    def _put(key: str, val: str | None, conf: float | None, box: tuple[int, int, int, int] | None, raw: str | None) -> None:
        if is_missing_value(val):
            return
        existing = fields.get(key)
        if existing is None or (conf or 0.0) > (existing.confidence or 0.0):
            fields[key] = FieldReading(
                value=val,
                confidence=round(float(conf), 4) if conf is not None else None,
                source_image=source_image,
                crop_box=box,
                raw_value=raw,
            )

    # 1. Label-anchored extraction.
    for idx, line in enumerate(lines):
        for fname, pat in ANCHOR_PATTERNS.items():
            m = pat.search(line.text)
            if not m:
                continue
            cands = _find_value_candidates(lines, idx, m)
            if fname == "rc_number":
                for text, conf, box in cands:
                    parsed = extract_plate_from_text(text)
                    if parsed and parsed.is_valid:
                        adj_conf = max(0.0, conf - 0.05 * parsed.corrections_applied)
                        _put(fname, parsed.normalized, adj_conf, box, text)
                        break
            elif fname in ("registration_date", "registration_validity"):
                for text, conf, box in cands:
                    iso = parse_date_iso(text)
                    if iso:
                        _put(fname, iso, conf, box, text)
                        break
            elif fname == "chassis_number":
                for text, conf, box in cands:
                    if STOP_LABELS_RE.search(text) and text == cands[-1][0] and idx + 1 < len(lines) and text == lines[idx + 1].text.strip():
                        continue
                    tok = _clean_alnum_token(text, min_len=10, max_len=20)
                    if tok:
                        _put(fname, tok, conf, box, text)
                        break
            elif fname == "engine_number":
                for text, conf, box in cands:
                    if STOP_LABELS_RE.search(text) and re.search(r"CHASSIS|OWNER|FUEL|REGN", text, re.I):
                        continue
                    tok = _clean_alnum_token(text, min_len=6, max_len=20)
                    if tok:
                        _put(fname, tok, conf, box, text)
                        break
            elif fname == "owner_name":
                if re.search(r"\b(MAKER|MODEL|FATHER|HUSBAND|MOTHER|GUARDIAN|BANK|FINANC|DEALER|NOMINEE|AUTHORITY|INSURANCE)\b", line.text, re.I):
                    continue
                for text, conf, box in cands:
                    if re.search(r"\b(S/W/D|SON|WIFE|DAUGHTER|FATHER|ADDRESS|SERIAL|NO\.?|MARUTI|HYUNDAI|TATA|HONDA|SUZUKI|MAHINDRA|TOYOTA|HERO|BAJAJ|TVS)\b", text, re.I):
                        continue
                    cleaned = re.sub(r"[^A-Za-z.\s]", "", text).strip()
                    if len(cleaned) >= 2:
                        _put(fname, re.sub(r"\s+", " ", cleaned).upper(), conf, box, text)
                        break
            elif fname == "owner_serial":
                for text, conf, box in cands:
                    num = re.search(r"\b([1-9]|1[0-9]|20)\b", text)
                    if num:
                        _put(fname, num.group(1), conf, box, text)
                        break
            elif fname == "fuel":
                for text, conf, box in cands:
                    fm = FUEL_RE.search(text)
                    if fm:
                        _put(fname, re.sub(r"\s+", " ", fm.group(1)).upper(), conf, box, text)
                        break
            elif fname == "emission_norms":
                for text, conf, box in cands:
                    nm = NORMS_RE.search(text)
                    if nm:
                        val = re.sub(r"\s+", " ", nm.group(1)).upper().replace("V1", "VI").replace("1V", "IV")
                        _put(fname, val, conf, box, text)
                        break
            elif fname == "vehicle_class":
                for text, conf, box in cands:
                    cm = CLASS_RE.search(text)
                    val = re.sub(r"\s+", " ", cm.group(1)).upper() if cm else text.strip().upper()
                    if val and len(val) >= 2 and not STOP_LABELS_RE.match(val):
                        _put(fname, val[:60], conf, box, text)
                        break
            elif fname == "maker_model":
                for text, conf, box in cands:
                    cleaned = re.sub(r"\s+", " ", text).strip(" :.-").upper()
                    if len(cleaned) >= 2 and not STOP_LABELS_RE.match(cleaned):
                        _put(fname, cleaned[:80], conf, box, text)
                        break
            elif fname == "financer":
                for text, conf, box in cands:
                    cleaned = re.sub(r"\s+", " ", text).strip(" :.-").upper()
                    if cleaned in ("NA", "N/A", "NIL", "NONE", "NO", "NOT APPLICABLE", "-"):
                        _put(fname, "NONE", conf, box, text)
                        break
                    if len(cleaned) >= 3 and not STOP_LABELS_RE.match(cleaned):
                        _put(fname, cleaned[:80], conf, box, text)
                        break
            elif fname == "address":
                parts: list[str] = []
                boxes: list[tuple[int, int, int, int]] = []
                confs: list[float] = []
                inline = _clean_after_label(line.text, m)
                if inline and not STOP_LABELS_RE.match(inline):
                    parts.append(inline)
                    boxes.append(line.bbox)
                    confs.append(line.confidence)
                for j in range(idx + 1, min(idx + 4, len(lines))):
                    nxt = lines[j]
                    if STOP_LABELS_RE.search(nxt.text):
                        break
                    if nxt.text.strip():
                        parts.append(nxt.text.strip())
                        boxes.append(nxt.bbox)
                        confs.append(nxt.confidence)
                if parts:
                    joined = re.sub(r"\s+", " ", " ".join(parts)).strip(" ,.-")
                    _put(fname, joined.upper()[:160], sum(confs) / len(confs), _union_box(boxes), joined)

    # 2. Unanchored fallback scans for unambiguous patterns (rc_number, fuel, emission_norms, class).
    if "rc_number" not in fields:
        best_res = None
        for line in lines:
            parsed = extract_plate_from_text(line.text)
            if parsed and parsed.is_valid:
                score = (line.confidence - 0.08 * parsed.corrections_applied, -parsed.corrections_applied)
                if best_res is None or score > best_res[0]:
                    best_res = (score, parsed, line)
        if best_res is not None:
            _, parsed, line = best_res
            _put("rc_number", parsed.normalized, max(0.0, line.confidence - 0.05 * parsed.corrections_applied), line.bbox, line.text)

    for line in lines:
        if "fuel" not in fields:
            fm = FUEL_RE.search(line.text)
            if fm:
                _put("fuel", re.sub(r"\s+", " ", fm.group(1)).upper(), line.confidence, line.bbox, line.text)
        if "emission_norms" not in fields:
            nm = NORMS_RE.search(line.text)
            if nm:
                val = re.sub(r"\s+", " ", nm.group(1)).upper().replace("V1", "VI").replace("1V", "IV")
                _put("emission_norms", val, line.confidence, line.bbox, line.text)
        if "vehicle_class" not in fields:
            cm = CLASS_RE.search(line.text)
            if cm:
                _put("vehicle_class", re.sub(r"\s+", " ", cm.group(1)).upper(), line.confidence, line.bbox, line.text)

    # 3. Date fallback: if registration_date or validity still missing, map earliest/latest dates.
    if "registration_date" not in fields or "registration_validity" not in fields:
        dated: list[tuple[str, float, tuple[int, int, int, int], str]] = []
        for line in lines:
            iso = parse_date_iso(line.text)
            if iso:
                dated.append((iso, line.confidence, line.bbox, line.text))
        dated.sort(key=lambda x: x[0])
        if dated:
            # Prefer historical dates (<= current year + 1) for registration_date; future for validity.
            this_year = dt.date.today().year
            past = [d for d in dated if int(d[0][:4]) <= this_year]
            future = [d for d in dated if int(d[0][:4]) > this_year]
            if "registration_date" not in fields and past:
                iso, conf, box, raw = past[0]
                _put("registration_date", iso, conf * 0.75, box, raw)
            if "registration_validity" not in fields and future:
                iso, conf, box, raw = future[-1]
                _put("registration_validity", iso, conf * 0.75, box, raw)

    rc_num = fields["rc_number"].value if "rc_number" in fields else None
    state = detect_state(lines, rc_num)
    return doc_type, state, is_shot, fields


def assess_image_quality(bgr: Any) -> ImageQuality:
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    glare_ratio = float((gray >= 250).mean())
    std = float(gray.std())

    warnings: list[str] = []
    if min(w, h) < 350:
        warnings.append("too_small")
    if std < 8.0:
        warnings.append("blank_or_flat")
    elif blur < 60.0:
        warnings.append("blurry")
    if brightness < 55.0:
        warnings.append("dark")
    if glare_ratio > 0.18:
        warnings.append("overexposed_glare")
    return ImageQuality(w, h, round(blur, 2), round(brightness, 2), round(glare_ratio, 4), warnings)


def load_image_bgr(path: Path) -> Any:
    """Load with EXIF orientation fix (handles rotated RCBook photos)."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.array(im)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _resize_for_ocr(bgr: Any, max_side: int = 1024, min_side: int = 640) -> tuple[Any, float]:
    import cv2

    h, w = bgr.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
    elif min(h, w) < min_side and min(h, w) > 0:
        scale = min(2.0, min_side / min(h, w))
    if abs(scale - 1.0) < 1e-3:
        return bgr, 1.0
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(bgr, (nw, nh), interpolation=interp), scale


def _rotate_bgr(bgr: Any, deg_cw: int) -> Any:
    import cv2

    if deg_cw == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg_cw == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg_cw == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _ocr_orientation_score(lines: list[OcrLine]) -> float:
    if not lines:
        return 0.0
    conf_sum = sum(l.confidence for l in lines)
    text = " ".join(l.text for l in lines)
    anchors = len(ANCHOR_KEYWORDS_RE.findall(text))
    rc_bonus = 6.0 if extract_plate_from_text(text) else 0.0
    upright = sum(1 for l in lines if l.width >= l.height * 0.8)
    ratio = upright / len(lines)
    return (conf_sum * ratio) + (anchors * 1.5) + rc_bonus


_OCR_ENGINE: Any = None


def get_ocr_engine(init_env: bool = True) -> Any:
    """Lazy-init singleton RapidOCR (ONNX Runtime CPU, Apache-2.0 PP-OCRv4 mobile models)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    if init_env:
        configure_runtime_env()
    from rapidocr_onnxruntime import RapidOCR

    _OCR_ENGINE = RapidOCR(det_limit_side_len=800)
    return _OCR_ENGINE


def run_ocr(bgr: Any, engine: Any | None = None) -> list[OcrLine]:
    ocr = engine if engine is not None else get_ocr_engine()
    raw, _ = ocr(bgr, use_cls=False)
    lines: list[OcrLine] = []
    for item in raw or []:
        poly, txt, sc = item
        xs = [int(pt[0]) for pt in poly]
        ys = [int(pt[1]) for pt in poly]
        lines.append(OcrLine(str(txt), float(sc), (min(xs), min(ys), max(xs), max(ys))))
    return lines


def read_rc_image(
    path: Path | str,
    ocr_fn: Callable[[Any], list[OcrLine]] | None = None,
    source_label: str | None = None,
    allow_rotation_retry: bool = True,
) -> RcResult:
    """Process one RC image end-to-end; never raises on corrupt/blank images."""
    t0 = time.perf_counter()
    p = Path(path)
    label = source_label or p.name
    runner = ocr_fn or run_ocr

    try:
        bgr = load_image_bgr(p)
    except Exception as exc:
        return RcResult(
            source_image=label,
            doc_type="UNKNOWN",
            state=None,
            is_screenshot=False,
            rotated_deg=0,
            quality=ImageQuality(0, 0, 0.0, 0.0, 0.0, ["unreadable_image"]),
            fields={},
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            error=type(exc).__name__,
        )

    quality = assess_image_quality(bgr)
    if "blank_or_flat" in quality.warnings:
        return RcResult(
            source_image=label,
            doc_type="UNKNOWN",
            state=None,
            is_screenshot=False,
            rotated_deg=0,
            quality=quality,
            fields={},
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    resized, scale = _resize_for_ocr(bgr)
    if "dark" in quality.warnings:
        import cv2

        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
        resized = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    best_deg = 0
    best_lines = runner(resized)
    best_score = _ocr_orientation_score(best_lines)

    # Fast path skips extra rotations when 0° is clearly upright and already yields a valid RC or rich text.
    tall_boxes = sum(1 for l in best_lines if l.height > l.width * 1.3)
    text0 = " ".join(l.text for l in best_lines)
    clearly_upright = (
        len(best_lines) >= 5
        and (tall_boxes / len(best_lines)) <= 0.25
        and (extract_plate_from_text(text0) is not None or best_score >= 8.0)
    )
    needs_rotate = allow_rotation_retry and not clearly_upright and (
        not best_lines
        or best_score < 10.0
        or (len(best_lines) >= 3 and tall_boxes / len(best_lines) > 0.4)
    )
    if needs_rotate:
        for deg in (90, 270, 180):
            rot = _rotate_bgr(resized, deg)
            cand_lines = runner(rot)
            cand_score = _ocr_orientation_score(cand_lines)
            if cand_score > best_score:
                best_score = cand_score
                best_lines = cand_lines
                best_deg = deg
            # Early exit once a rotated pass reads a valid RC number + multiple anchors.
            cand_text = " ".join(l.text for l in cand_lines)
            if best_score >= 12.0 and extract_plate_from_text(cand_text):
                break

    # Scale boxes back to original pixel space when orientation matches 0°.
    inv = 1.0 / scale if scale > 0 else 1.0
    if best_deg == 0 and abs(inv - 1.0) > 1e-3:
        best_lines = [
            OcrLine(
                l.text,
                l.confidence,
                (int(l.bbox[0] * inv), int(l.bbox[1] * inv), int(l.bbox[2] * inv), int(l.bbox[3] * inv)),
            )
            for l in best_lines
        ]

    doc_type, state, is_shot, fields = extract_rc_fields(best_lines, label)
    return RcResult(
        source_image=label,
        doc_type=doc_type,
        state=state,
        is_screenshot=is_shot,
        rotated_deg=best_deg,
        quality=quality,
        fields=fields,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


def run_split_benchmark(
    split: str = "val",
    limit: int = 30,
) -> dict[str, Any]:
    """Run RC reader on canonical rows of `split` (defaults to val, never RCTest)."""
    configure_runtime_env()
    cfg = load_config()
    data_root = Path(cfg["paths"]["data_dir"])
    dataset_root = data_root / "Theme1 -Vehicle" / "dataset"
    meta_dir = data_root / "saakshi_meta"
    manifest_path = meta_dir / "manifest.csv"

    all_rows = [
        r for r in csv.DictReader(manifest_path.open(encoding="utf-8"))
        if r["split"] == split and r["is_canonical"] == "True"
    ]
    if split in ("val", "train"):
        # Round-robin across folders so RC Copy, RCBook, and RCFresh are all measured.
        by_folder: dict[str, list[dict[str, str]]] = {}
        for r in all_rows:
            by_folder.setdefault(r["folder"], []).append(r)
        rows = []
        fkeys = sorted(by_folder)
        while len(rows) < limit and any(by_folder[k] for k in fkeys):
            for k in fkeys:
                if by_folder[k] and len(rows) < limit:
                    rows.append(by_folder[k].pop(0))
    else:
        rows = all_rows[:limit]

    # Pre-warm singleton outside per-image timing.
    get_ocr_engine()

    preds: list[dict[str, Any]] = []
    latencies: list[float] = []
    doc_types: Counter[str] = Counter()
    states: Counter[str] = Counter()
    field_hits: Counter[str] = Counter()
    quality_warns: Counter[str] = Counter()
    rotated_counts: Counter[int] = Counter()
    errors = 0

    for i, row in enumerate(rows, start=1):
        img_path = dataset_root / row["rel_path"]
        res = read_rc_image(img_path, source_label=row["sample_id"], allow_rotation_retry=True)
        print(f"  [{i}/{len(rows)}] {row['sample_id']} ({row['folder']}): {res.latency_ms:.0f} ms, rot={res.rotated_deg}, doc={res.doc_type}, rc={'Y' if 'rc_number' in res.fields else 'N'}, fields={len(res.fields)}, warns={res.quality.warnings}", flush=True)
        latencies.append(res.latency_ms)
        doc_types[res.doc_type] += 1
        states[res.state or "UNKNOWN"] += 1
        rotated_counts[res.rotated_deg] += 1
        for w in res.quality.warnings:
            quality_warns[w] += 1
        for k, fr in res.fields.items():
            if fr.value is not None:
                field_hits[k] += 1
        if res.error:
            errors += 1
        preds.append(
            {
                "inspection_id": row["sample_id"],
                "folder": row["folder"],
                "rotated_deg": res.rotated_deg,
                "is_screenshot": res.is_screenshot,
                "latency_ms": res.latency_ms,
                "quality_warnings": res.quality.warnings,
                "rc": res.to_section7_rc(),
            }
        )

    out_path = meta_dir / f"phase3_{split}_preds.json"
    out_path.write_text(json.dumps(preds, indent=2), encoding="utf-8")

    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else None
    n = len(preds)
    summary = {
        "split": split,
        "n_images": n,
        "errors": errors,
        "latency_ms": {
            "median": round(statistics.median(latencies), 1) if latencies else None,
            "p95": round(p95, 1) if p95 is not None else None,
            "max": round(max(latencies), 1) if latencies else None,
        },
        "doc_types": dict(doc_types.most_common()),
        "states_top10": dict(states.most_common(10)),
        "states_distinct": len(states),
        "rotated_deg": {str(k): v for k, v in sorted(rotated_counts.items())},
        "quality_warnings": dict(quality_warns.most_common()),
        "field_fill_rate": {k: round(v / n, 3) for k, v in sorted(field_hits.items())} if n else {},
        "predictions_saved_to": str(out_path),
    }

    # If the user filled any ground-truth rows locally, score them automatically!
    gold_csv = meta_dir / "label_template_rc.csv"
    if gold_csv.is_file():
        gold_rows = []
        for g in csv.DictReader(gold_csv.open(encoding="utf-8")):
            if g.get("rc_number") or g.get("doc_type") or g.get("chassis_number"):
                gold_rows.append(
                    {
                        "inspection_id": g["sample_id"],
                        "rc": {
                            "doc_type": g.get("doc_type") or None,
                            "state": g.get("state") or None,
                            "fields": {
                                k: g[k] for k in ANCHOR_PATTERNS if g.get(k)
                            },
                        },
                    }
                )
        if gold_rows:
            from saakshi.evaluate import evaluate_predictions
            summary["labelled_eval"] = evaluate_predictions(preds, gold_rows)["rc"]
        else:
            summary["labelled_eval"] = "No filled rows in label_template_rc.csv yet."

    (meta_dir / f"phase3_{split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Track 1B RC Document AI on a split.")
    parser.add_argument("--split", default="val", choices=["val", "train", "test"])
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args(argv)
    print(json.dumps(run_split_benchmark(split=args.split, limit=args.limit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
