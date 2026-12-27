"""Track 1E: Inspection photo integrity checks.

Handles EXIF + burned-in geo-tag/timestamp parsing, coordinate/date sanity checks,
SHA-256 + rotation-aware perceptual dHash duplicate detection, screenshot detection,
slot/mis-file classification, and optional weak ELA hint (never decides a verdict).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from saakshi.rc_reader import OcrLine

GPS_TAG = next((k for k, v in ExifTags.TAGS.items() if v == "GPSInfo"), 34853)
DT_TAGS = [k for k, v in ExifTags.TAGS.items() if v in ("DateTimeOriginal", "DateTime")]

# India bounding box (approximate, used only as a soft review flag).
INDIA_LAT_RANGE = (6.0, 37.5)
INDIA_LON_RANGE = (68.0, 97.5)

LAT_RE = re.compile(r"\bL[A4]T(?:ITUDE)?\s*[:=.\-]?\s*(-?\d{1,2}(?:\.\d{3,}|\d{5,8}))", re.I)
LON_RE = re.compile(r"\b(?:L[O0D]NG?|LONGITUDE|LNG)\s*[:=.\-]?\s*(-?\d{1,3}(?:\.\d{3,}|\d{5,8}))", re.I)
BLANK_GEO_RE = re.compile(r"\b(?:LAT(?:ITUDE)?|L[O0D]NG?|LNG)\s*[:=]?\s*(?:[,;|]|$)", re.I)
PAIR_COORD_RE = re.compile(r"(-?\d{1,2}\.\d{4,})\s*[,;/\s]\s*(-?\d{1,3}\.\d{4,})")

TS_PATTERNS = [
    # YYYY-MM-DD HH:MM(:SS)(am/pm) — space optional (RapidOCR merges "2026" and "16:47:21pm")
    (re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})[T\s]*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(AM|PM)?", re.I), "ymd"),
    # DD/MM/YYYY HH:MM(:SS)(am/pm) — handles "30/07/202604:47:21pm"
    (re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})[T\s]*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(AM|PM)?", re.I), "dmy"),
    # DD Month YYYY (at) HH:MM(:SS)(am/pm) — handles "23August2026at09:15am"
    (re.compile(r"(\d{1,2})[\s\-/.]*([A-Za-z]{3,9})[\s\-/.]*(\d{4})[\s,]*(?:AT)?[\s]*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(AM|PM)?", re.I), "dMy"),
]
_MONTHS = {
    "JAN": 1, "JANUARY": 1, "FEB": 2, "FEBRUARY": 2, "MAR": 3, "MARCH": 3,
    "APR": 4, "APRIL": 4, "MAY": 5, "JUN": 6, "JUNE": 6, "JUL": 7, "JULY": 7,
    "AUG": 8, "AUGUST": 8, "SEP": 9, "SEPT": 9, "SEPTEMBER": 9,
    "OCT": 10, "OCTOBER": 10, "NOV": 11, "NOVEMBER": 11, "DEC": 12, "DECEMBER": 12,
}

RC_SLOT_RE = re.compile(
    r"\b(CERTIFICATE\s+OF\s+REGISTRATION|INDIAN\s+UNION|CHASSIS|ENGINE\s*NO|REGN\.?\s*NO|"
    r"OWNER\s*NAME|HYPOTHECATED|VAHAN|PARIVAHAN|VEHICLE\s+PARTICULARS|FORM\s*23)\b",
    re.I,
)
ODO_SLOT_RE = re.compile(r"(?:ODO(?:METER)?|TRIP|RPM\s*X?\d*|X\s*1000|KM\s*/?\s*H|KMPH|MPH|TOTAL\s*KM|HRS?|HOURS?|\bKM\b)", re.I)
SCREENSHOT_TEXT_RE = re.compile(r"\b(MPARIVAHAN|DIGILOCKER|VIRTUAL\s*RC|WHATSAPP|TAP\s+TO\s+VIEW)\b", re.I)


@dataclass(frozen=True)
class GeoTimeInfo:
    source: str  # "exif", "overlay", "none"
    geo_tag_present: bool
    lat: float | None
    lon: float | None
    timestamp: str | None
    blank_overlay_label: bool
    flags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DuplicateMatch:
    duplicate_of: str | None
    match_type: str | None  # "exact_sha256", "perceptual_dhash", "rotated_dhash"
    hamming_distance: int | None


@dataclass(frozen=True)
class SlotClassification:
    slot: str  # "odometer", "rc", "non_odometer_other"
    confidence: float
    reason: str


@dataclass(frozen=True)
class IntegrityReport:
    sha256: str
    dhash_hex: str
    geo_time: GeoTimeInfo
    is_screenshot: bool
    screenshot_reason: str | None
    slot: SlotClassification
    duplicate: DuplicateMatch
    ela_mean_diff: float | None
    ela_note: str
    flags: list[str]

    def to_section7_photo_checks(self) -> dict[str, Any]:
        return {
            "geo_tag_present": self.geo_time.geo_tag_present,
            "lat": round(self.geo_time.lat, 6) if self.geo_time.lat is not None else None,
            "long": round(self.geo_time.lon, 6) if self.geo_time.lon is not None else None,
            "timestamp": self.geo_time.timestamp,
            "is_screenshot": self.is_screenshot,
            "duplicate_of": self.duplicate.duplicate_of,
        }


def _rational_to_float(val: Any) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        return float(val[0]) / float(val[1]) if val[1] else 0.0
    return float(val)


def _dms_to_deg(dms: Any, ref: str | None) -> float | None:
    try:
        d, m, s = (_rational_to_float(x) for x in dms)
        deg = d + m / 60.0 + s / 3600.0
        if ref and ref.upper() in ("S", "W"):
            deg = -deg
        return deg
    except Exception:
        return None


def extract_exif_geo_time(path: Path) -> tuple[float | None, float | None, str | None]:
    """Extract GPS lat/lon and DateTime from EXIF if present; missing EXIF returns (None, None, None)."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None, None, None
            ts_raw = next((str(exif.get(t)).strip() for t in DT_TAGS if exif.get(t)), None)
            ts_iso: str | None = None
            if ts_raw:
                try:
                    ts_iso = dt.datetime.strptime(ts_raw[:19], "%Y:%m:%d %H:%M:%S").isoformat()
                except ValueError:
                    ts_iso = None
            lat = lon = None
            try:
                gps_ifd = exif.get_ifd(GPS_TAG)
            except Exception:
                gps_ifd = exif.get(GPS_TAG)
            if isinstance(gps_ifd, dict):
                if 2 in gps_ifd and 4 in gps_ifd:
                    lat = _dms_to_deg(gps_ifd[2], str(gps_ifd.get(1, "N")))
                    lon = _dms_to_deg(gps_ifd[4], str(gps_ifd.get(3, "E")))
            return lat, lon, ts_iso
    except Exception:
        return None, None, None


def _parse_overlay_timestamp(text: str) -> str | None:
    for pat, kind in TS_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        try:
            if kind == "ymd":
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            elif kind == "dmy":
                d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            else:
                d = int(m.group(1))
                mo = _MONTHS.get(m.group(2).upper(), 0)
                y = int(m.group(3))
            hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)
            ampm = (m.group(7) or "").upper()
            if ampm == "PM" and hh < 12:
                hh += 12
            elif ampm == "AM" and hh == 12:
                hh = 0
            if mo == 0 or not (1990 <= y <= 2100):
                continue
            return dt.datetime(y, mo, d, hh, mm, ss).isoformat()
        except ValueError:
            continue
    return None


def _restore_coord(raw: str, is_lat: bool) -> float | None:
    if "." in raw:
        return float(raw)
    # RapidOCR occasionally drops the decimal dot (e.g. "7539192" -> 75.39192 for India).
    digits = raw.lstrip("-")
    sign = -1.0 if raw.startswith("-") else 1.0
    if len(digits) < 6:
        return None
    if is_lat:
        val = sign * float(f"{digits[:2]}.{digits[2:]}")
        return val if abs(val) <= 90.0 else None
    val = sign * float(f"{digits[:2]}.{digits[2:]}")
    if 60.0 <= abs(val) <= 99.9:
        return val
    val3 = sign * float(f"{digits[:3]}.{digits[3:]}")
    return val3 if abs(val3) <= 180.0 else None


def parse_overlay_geo_time(lines: list[OcrLine]) -> tuple[float | None, float | None, str | None, bool]:
    """Parse burned-in Lat/Long and timestamp overlay text from inspection photos."""
    full = " | ".join(l.text.strip() for l in lines if l.text.strip())
    lat = lon = None
    m_lat = LAT_RE.search(full)
    m_lon = LON_RE.search(full)
    if m_lat:
        lat = _restore_coord(m_lat.group(1), is_lat=True)
    if m_lon:
        lon = _restore_coord(m_lon.group(1), is_lat=False)
    if lat is None and lon is None:
        m_pair = PAIR_COORD_RE.search(full)
        if m_pair:
            lat, lon = float(m_pair.group(1)), float(m_pair.group(2))
    ts = _parse_overlay_timestamp(full)
    blank_label = (lat is None or lon is None) and bool(BLANK_GEO_RE.search(full))
    return lat, lon, ts, blank_label


def validate_geo_time(
    lat: float | None,
    lon: float | None,
    timestamp: str | None,
    source: str,
    blank_overlay_label: bool,
    now: dt.datetime | None = None,
) -> GeoTimeInfo:
    """Validate coordinate & timestamp plausibility; missing metadata is 'unknown', never fraud."""
    ref_now = now or dt.datetime.now()
    flags: list[str] = []

    if blank_overlay_label:
        flags.append("BLANK_GEOTAG_OVERLAY")

    geo_present = lat is not None and lon is not None
    if geo_present:
        if abs(lat) > 90.0 or abs(lon) > 180.0 or (abs(lat) < 1e-4 and abs(lon) < 1e-4):
            flags.append("INVALID_COORDINATES")
        elif not (INDIA_LAT_RANGE[0] <= lat <= INDIA_LAT_RANGE[1] and INDIA_LON_RANGE[0] <= lon <= INDIA_LON_RANGE[1]):
            flags.append("OUTSIDE_INDIA_COORDS")
    else:
        flags.append("MISSING_GEOTAG_UNKNOWN")

    if timestamp:
        try:
            parsed = dt.datetime.fromisoformat(timestamp)
            if parsed > ref_now + dt.timedelta(hours=1):
                flags.append("FUTURE_TIMESTAMP")
            elif parsed.year < 2005:
                flags.append("IMPLAUSIBLE_OLD_TIMESTAMP")
        except ValueError:
            flags.append("UNPARSEABLE_TIMESTAMP")
    else:
        flags.append("MISSING_TIMESTAMP_UNKNOWN")

    return GeoTimeInfo(
        source=source,
        geo_tag_present=geo_present,
        lat=lat,
        lon=lon,
        timestamp=timestamp,
        blank_overlay_label=blank_overlay_label,
        flags=flags,
    )


def compute_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_dhash(bgr: np.ndarray, hash_size: int = 8) -> int:
    """64-bit horizontal difference perceptual hash (fast, zero extra deps)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class DuplicateIndex:
    """Tracks previously seen inspection photos by SHA-256 and 4-rotation dHash."""

    def __init__(self, max_hamming: int = 6) -> None:
        self.max_hamming = max_hamming
        self._by_sha: dict[str, str] = {}
        self._by_dhash: list[tuple[str, list[int]]] = []

    def check(self, sha256: str, bgr: np.ndarray) -> DuplicateMatch:
        if sha256 in self._by_sha:
            return DuplicateMatch(self._by_sha[sha256], "exact_sha256", 0)
        q_hash = compute_dhash(bgr)
        best: tuple[int, str, str] | None = None
        for sample_id, rot_hashes in self._by_dhash:
            for r_idx, ref_h in enumerate(rot_hashes):
                dist = hamming_distance(q_hash, ref_h)
                if dist <= self.max_hamming:
                    kind = "perceptual_dhash" if r_idx == 0 else "rotated_dhash"
                    if best is None or dist < best[0]:
                        best = (dist, sample_id, kind)
        if best is not None:
            return DuplicateMatch(best[1], best[2], best[0])
        return DuplicateMatch(None, None, None)

    def add(self, sample_id: str, sha256: str, bgr: np.ndarray) -> None:
        self._by_sha[sha256] = sample_id
        rots = [
            compute_dhash(bgr),
            compute_dhash(cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)),
            compute_dhash(cv2.rotate(bgr, cv2.ROTATE_180)),
            compute_dhash(cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ]
        self._by_dhash.append((sample_id, rots))


def detect_screenshot(bgr: np.ndarray, lines: list[OcrLine]) -> tuple[bool, str | None]:
    full = " ".join(l.text for l in lines)
    if SCREENSHOT_TEXT_RE.search(full):
        return True, "app_ui_text_marker"
    if lines:
        top_text = " ".join(l.text for l in lines[:3])
        if re.search(r"\b\d{1,2}:\d{2}\b", top_text) and re.search(r"\b(4G|5G|VOLTE|LTE|\d{1,3}%)\b", top_text, re.I):
            return True, "phone_status_bar_text"
    h, w = bgr.shape[:2]
    aspect = h / max(1, w)
    if aspect >= 1.9:
        top_std = float(np.std(bgr[: max(1, int(h * 0.04)), :]))
        bot_std = float(np.std(bgr[int(h * 0.96):, :]))
        if top_std < 12.0 and bot_std < 12.0:
            return True, "phone_aspect_with_flat_bars"
    return False, None


def classify_photo_slot(bgr: np.ndarray, lines: list[OcrLine]) -> SlotClassification:
    """Classify an uploaded photo into odometer / rc / non_odometer_other without using filename."""
    h_img = max(1, bgr.shape[0])
    # Exclude top/bottom burned-in geo-tag/timestamp strips so stamp digits never mimic dashboards.
    body_lines = [l for l in lines if 0.08 * h_img <= l.cy <= 0.90 * h_img]
    full = " ".join(l.text for l in body_lines)
    rc_hits = len(RC_SLOT_RE.findall(full))
    odo_hits = len(ODO_SLOT_RE.findall(full))
    text_chars = sum(len(l.text.strip()) for l in body_lines)

    if rc_hits >= 2:
        return SlotClassification("rc", min(0.95, 0.65 + 0.1 * rc_hits), f"rc_keywords:{rc_hits}")
    if rc_hits == 1 and odo_hits == 0 and text_chars >= 60:
        return SlotClassification("rc", 0.65, "rc_keyword_and_dense_text")

    # Visual gauge/cluster cues: require dial circles + dark cluster or explicit dashboard keywords.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    resized = cv2.resize(gray, (400, max(1, int(400 * h / max(1, w)))))
    dark_ratio = float((resized < 70).mean())
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(resized, (5, 5), 1.2),
        cv2.HOUGH_GRADIENT,
        dp=1.5,
        minDist=60,
        param1=120,
        param2=60,
        minRadius=30,
        maxRadius=170,
    )
    n_circles = 0 if circles is None else circles.shape[1]
    numeric_lines = sum(1 for l in body_lines if re.search(r"\d{3,}", l.text))

    score = 0.0
    if odo_hits >= 1:
        score += 0.50 + min(0.25, 0.10 * (odo_hits - 1))
    if n_circles >= 2:
        score += 0.35
    elif n_circles == 1:
        score += 0.20
    if 0.20 <= dark_ratio <= 0.85 and (odo_hits >= 1 or n_circles >= 1):
        score += 0.15
    if numeric_lines >= 1 and (odo_hits >= 1 or n_circles >= 1):
        score += 0.15

    if score >= 0.55:
        return SlotClassification("odometer", min(0.95, round(score, 2)), f"odo_hits={odo_hits},circles={n_circles},dark={dark_ratio:.2f}")
    return SlotClassification("non_odometer_other", round(max(0.45, 0.80 - score), 2), f"odo_hits={odo_hits},circles={n_circles},dark={dark_ratio:.2f}")


def compute_ela_hint(bgr: np.ndarray, jpeg_quality: int = 90) -> float | None:
    """Optional weak Error Level Analysis hint. NEVER decides a verdict on its own."""
    try:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            return None
        reloaded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if reloaded is None or reloaded.shape != bgr.shape:
            return None
        diff = cv2.absdiff(bgr, reloaded)
        return round(float(diff.mean()), 3)
    except Exception:
        return None


def analyze_photo_integrity(
    path: Path,
    bgr: np.ndarray,
    lines: list[OcrLine],
    dup_index: DuplicateIndex | None = None,
    sample_id: str | None = None,
    register_in_index: bool = False,
) -> IntegrityReport:
    raw_bytes = path.read_bytes()
    sha = compute_sha256(raw_bytes)
    dhash_val = compute_dhash(bgr)

    ex_lat, ex_lon, ex_ts = extract_exif_geo_time(path)
    ov_lat, ov_lon, ov_ts, blank_label = parse_overlay_geo_time(lines)

    if ov_lat is not None and ov_lon is not None:
        src = "overlay"
        lat, lon = ov_lat, ov_lon
    elif ex_lat is not None and ex_lon is not None:
        src = "exif"
        lat, lon = ex_lat, ex_lon
    else:
        src = "none"
        lat = lon = None
    ts = ov_ts or ex_ts
    geo_time = validate_geo_time(lat, lon, ts, source=src, blank_overlay_label=blank_label)

    is_shot, shot_reason = detect_screenshot(bgr, lines)
    slot = classify_photo_slot(bgr, lines)
    dup = dup_index.check(sha, bgr) if dup_index is not None else DuplicateMatch(None, None, None)
    if dup_index is not None and register_in_index and sample_id is not None:
        dup_index.add(sample_id, sha, bgr)

    ela = compute_ela_hint(bgr)
    flags = list(geo_time.flags)
    if is_shot:
        flags.append("SCREENSHOT_DETECTED")
    if dup.duplicate_of is not None:
        flags.append(f"REUSED_PHOTO:{dup.match_type}")

    return IntegrityReport(
        sha256=sha,
        dhash_hex=f"{dhash_val:016x}",
        geo_time=geo_time,
        is_screenshot=is_shot,
        screenshot_reason=shot_reason,
        slot=slot,
        duplicate=dup,
        ela_mean_diff=ela,
        ela_note="Weak forensic hint only; never decides a verdict.",
        flags=flags,
    )
