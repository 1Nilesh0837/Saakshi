"""Track 1D: Odometer & Dashboard reading + age plausibility check.

Reads analogue drums, digital LCD/LED clusters, trip meters, and tractor/equipment
hour meters while excluding burned-in geo-tag/timestamp overlays and speedometer ticks.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from saakshi.config import load_config
from saakshi.env import configure_runtime_env
from saakshi.integrity import DuplicateIndex, IntegrityReport, analyze_photo_integrity
from saakshi.rc_reader import OcrLine, _resize_for_ocr, load_image_bgr, run_ocr

OVERLAY_IGNORE_RE = re.compile(
    r"\b(LAT|LONG|LNG|GPS|GMT|IST|AM|PM|INDIA|STREET|ROAD|DIST|PIN|SECTOR|BLOCK|NAGAR)\b|\d{1,2}:\d{2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|-?\d{1,3}\.\d{4,}",
    re.I,
)
RPM_SPEED_IGNORE_RE = re.compile(r"\b(RPM|X\s*1000|KM\s*/\s*H|KMPH|MPH|VOLT|TEMP|BATT?|PSI|BAR)\b|°\s*C", re.I)
TRIP_RE = re.compile(r"\bTRIP\b", re.I)
HOUR_RE = re.compile(r"\b(?:HRS?|HOURS?|HOUR\s*METER)\b", re.I)
ODO_ANCHOR_RE = re.compile(r"\b(?:ODO(?:METER)?|TOTAL|KM)\b", re.I)
SPEED_TICKS = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 140, 160, 180, 200, 220, 240, 260}

_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "I": "1", "l": "1", "|": "1", "S": "5", "s": "5", "B": "8", "Z": "2"})


@dataclass(frozen=True)
class OdometerResult:
    reading_km: int | None
    trip_km: float | None
    hour_meter: float | None
    confidence: float
    meter_type: str  # "ANALOG", "DIGITAL", "HOUR_METER", "UNKNOWN"
    raw_text: str | None
    crop_box: tuple[int, int, int, int] | None
    age_review_flag: str | None
    integrity: IntegrityReport | None
    latency_ms: float
    error: str | None = None

    def to_section7_odometer(self) -> dict[str, Any]:
        return {
            "reading_km": self.reading_km,
            "confidence": round(float(self.confidence), 4),
            "type": self.meter_type,
        }


def _clean_digits_token(text: str) -> str | None:
    """Fix common O/0, I/1, B/8, S/5 OCR slips inside odometer digit clusters."""
    candidate = re.sub(r"[\s,]+", "", text.strip())
    if not candidate:
        return None
    # Reject strings containing mostly letters (e.g. words).
    alnum = re.sub(r"[^A-Za-z0-9]", "", candidate)
    if not alnum or len(alnum) > 8:
        return None
    fixed = alnum.translate(_DIGIT_FIX)
    if not fixed.isdigit():
        return None
    digit_ratio = sum(1 for c in alnum if c.isdigit()) / len(alnum)
    if digit_ratio < 0.65:
        return None
    return fixed


def extract_odometer_from_lines(
    lines: list[OcrLine],
    img_height: int,
    img_width: int,
) -> tuple[int | None, float | None, float | None, float, str, str | None, tuple[int, int, int, int] | None]:
    """Select best odometer reading from OCR lines while skipping overlays, clocks, and dial ticks."""
    if not lines:
        return None, None, None, 0.0, "UNKNOWN", None, None

    full_upper = " ".join(l.text for l in lines).upper()
    has_hour_marker = bool(HOUR_RE.search(full_upper))

    odo_cands: list[tuple[float, int, float, str, tuple[int, int, int, int]]] = []
    trip_km: float | None = None
    hour_meter: float | None = None

    for l in lines:
        txt = l.text.strip()
        if not txt:
            continue
        # Exclude burned-in GPS/timestamp overlay strips at very top/bottom edge (seen at y=0.02, 0.95).
        if l.cy < img_height * 0.08 or l.cy > img_height * 0.90:
            continue
        if OVERLAY_IGNORE_RE.search(txt):
            continue
        if RPM_SPEED_IGNORE_RE.search(txt) and not ODO_ANCHOR_RE.search(txt):
            continue

        # Handle Trip meter separately (e.g., "TRIP A 124.6").
        if TRIP_RE.search(txt):
            tm = re.search(r"(\d{1,4}(?:\.\d)?)", txt)
            if tm and trip_km is None:
                trip_km = float(tm.group(1))
            continue

        # Handle tractor / construction equipment hour meter.
        if HOUR_RE.search(txt):
            hm = re.search(r"(\d{1,5}(?:\.\d)?)", txt)
            if hm:
                hour_meter = float(hm.group(1))
                odo_cands.append((l.confidence + 0.3, int(round(hour_meter)), l.confidence, txt, l.bbox))
                continue

        # Scan for whole-number or spaced-drum digit clusters (e.g., "0 8 1 8 0 3", "ODO 45210 KM").
        chunks = re.findall(r"(?<![.\d])[0-9OoIl|SB]{1}(?:[\s,]*[0-9OoIl|SB]){2,6}(?![.\d])", txt)
        if not chunks:
            tok = _clean_digits_token(txt)
            if tok:
                chunks = [tok]

        for ch in chunks:
            fixed = _clean_digits_token(ch)
            if not fixed:
                continue
            val = int(fixed)
            if val <= 0 or val > 999_999:
                continue
            # Drop obvious speedometer/RPM tick marks unless anchored to ODO/KM.
            anchored = bool(ODO_ANCHOR_RE.search(txt))
            if not anchored and val in SPEED_TICKS:
                continue
            if not anchored and val < 100:
                continue
            # Drop bare 4-digit years near overlay edges.
            if not anchored and 2015 <= val <= 2030 and (l.cy > img_height * 0.78 or l.cy < img_height * 0.18):
                continue

            # Score prefers ODO/KM anchors, 4-6 digit mileage counts, center position, and OCR confidence.
            score = l.confidence
            if anchored:
                score += 0.45
            if 4 <= len(fixed.lstrip("0") or "0") <= 6:
                score += 0.25
            elif len(fixed) == 6 and fixed.startswith("0"):
                score += 0.30  # classic 6-drum analogue odometer e.g. "081803"
            if 0.15 * img_height <= l.cy <= 0.85 * img_height:
                score += 0.15
            if val > 500_000 and not anchored:
                score -= 0.25
            odo_cands.append((score, val, l.confidence, txt, l.bbox))

    if not odo_cands:
        return None, trip_km, hour_meter, 0.0, ("HOUR_METER" if has_hour_marker else "UNKNOWN"), None, None

    odo_cands.sort(key=lambda x: -x[0])
    _, best_val, best_conf, best_raw, best_box = odo_cands[0]
    if has_hour_marker and hour_meter is not None and best_val == int(round(hour_meter)):
        mtype = "HOUR_METER"
    elif len(re.sub(r"\D", "", best_raw)) == 6 and best_raw.replace(" ", "").startswith("0"):
        mtype = "ANALOG"
    else:
        mtype = "DIGITAL" if "ODO" in full_upper or "KM" in full_upper else "ANALOG"
    return best_val, trip_km, hour_meter, round(float(best_conf), 4), mtype, best_raw, best_box


def check_odometer_age_plausibility(
    reading_km: int | None,
    registration_date_iso: str | None,
    today: dt.date | None = None,
) -> str | None:
    """Flag unusually low/high km/year for human review (never proves rollback)."""
    if reading_km is None or not registration_date_iso:
        return None
    try:
        reg_dt = dt.date.fromisoformat(registration_date_iso)
    except ValueError:
        return None
    ref = today or dt.date.today()
    age_years = (ref - reg_dt).days / 365.25
    if age_years < 1.0:
        return None
    km_per_year = reading_km / age_years
    if age_years >= 3.0 and km_per_year < 1500.0:
        return "LOW_ODOMETER_FOR_AGE_REVIEW"
    if km_per_year > 60000.0:
        return "HIGH_ODOMETER_FOR_AGE_REVIEW"
    return None


def read_odometer_image(
    path: Path | str,
    ocr_fn: Callable[[np.ndarray], list[OcrLine]] | None = None,
    dup_index: DuplicateIndex | None = None,
    sample_id: str | None = None,
    register_in_index: bool = False,
    registration_date_iso: str | None = None,
) -> OdometerResult:
    t0 = time.perf_counter()
    p = Path(path)
    runner = ocr_fn or run_ocr
    try:
        bgr = load_image_bgr(p)
    except Exception as exc:
        return OdometerResult(None, None, None, 0.0, "UNKNOWN", None, None, None, None, round((time.perf_counter() - t0) * 1000, 1), error=type(exc).__name__)

    if float(np.std(bgr)) < 5.0:
        return OdometerResult(None, None, None, 0.0, "UNKNOWN", None, None, None, None, round((time.perf_counter() - t0) * 1000, 1))

    resized, scale = _resize_for_ocr(bgr, max_side=720, min_side=480)
    lines = runner(resized)
    # If low contrast LCD/drum gave no digits, retry once with CLAHE contrast enhancement.
    reading, trip_km, hour_m, conf, mtype, raw_txt, box = extract_odometer_from_lines(lines, resized.shape[0], resized.shape[1])
    if reading is None and ocr_fn is None:
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        alt_lines = runner(enhanced)
        alt_r = extract_odometer_from_lines(alt_lines, resized.shape[0], resized.shape[1])
        if alt_r[0] is not None:
            reading, trip_km, hour_m, conf, mtype, raw_txt, box = alt_r
            lines = alt_lines

    inv = 1.0 / scale if scale > 0 else 1.0
    if box is not None and abs(inv - 1.0) > 1e-3:
        box = (int(box[0] * inv), int(box[1] * inv), int(box[2] * inv), int(box[3] * inv))

    integrity = analyze_photo_integrity(
        p, bgr, lines, dup_index=dup_index, sample_id=sample_id or p.name, register_in_index=register_in_index
    )
    age_flag = check_odometer_age_plausibility(reading, registration_date_iso)
    return OdometerResult(
        reading_km=reading,
        trip_km=trip_km,
        hour_meter=hour_m,
        confidence=conf,
        meter_type=mtype,
        raw_text=raw_txt,
        crop_box=box,
        age_review_flag=age_flag,
        integrity=integrity,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


def run_odo_val_benchmark(limit: int = 25) -> dict[str, Any]:
    """Benchmark Tracks 1D + 1E on odo_val canonical photos (filename bucket is weak proxy only)."""
    from saakshi.rc_reader import get_ocr_engine

    configure_runtime_env()
    cfg = load_config()
    data_root = Path(cfg["paths"]["data_dir"])
    dataset_root = data_root / "Theme1 -Vehicle" / "dataset"
    meta_dir = data_root / "saakshi_meta"
    rows = [r for r in csv.DictReader((meta_dir / "manifest.csv").open(encoding="utf-8")) if r["split"] == "odo_val"][:limit]

    get_ocr_engine()
    dup_idx = DuplicateIndex()
    latencies: list[float] = []
    readings_ok = 0
    geo_ok = 0
    ts_ok = 0
    mtypes: Counter[str] = Counter()
    pred_slots: Counter[str] = Counter()
    proxy_tp = proxy_fp = proxy_fn = proxy_tn = 0
    dups_found = 0

    for i, r in enumerate(rows, start=1):
        res = read_odometer_image(
            dataset_root / r["rel_path"],
            dup_index=dup_idx,
            sample_id=r["sample_id"],
            register_in_index=True,
        )
        latencies.append(res.latency_ms)
        if res.reading_km is not None:
            readings_ok += 1
        mtypes[res.meter_type] += 1
        slot_pred = res.integrity.slot.slot if res.integrity else "unknown"
        pred_slots[slot_pred] += 1
        if res.integrity:
            if res.integrity.geo_time.geo_tag_present:
                geo_ok += 1
            if res.integrity.geo_time.timestamp:
                ts_ok += 1
            if res.integrity.duplicate.duplicate_of is not None:
                dups_found += 1
        gold_misfile = r["bucket"] in ("bonnet", "damage", "dicky", "rc", "other")
        pred_misfile = slot_pred != "odometer"
        if pred_misfile and gold_misfile:
            proxy_tp += 1
        elif pred_misfile and not gold_misfile:
            proxy_fp += 1
        elif not pred_misfile and gold_misfile:
            proxy_fn += 1
        else:
            proxy_tn += 1
        print(f"  [{i}/{len(rows)}] {r['sample_id']} proxy={r['bucket']:16s} slot={slot_pred:18s} odo={res.reading_km} type={res.meter_type} geo={'Y' if (res.integrity and res.integrity.geo_time.geo_tag_present) else 'N'} {res.latency_ms:.0f}ms", flush=True)

    n = len(rows)
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else None
    summary = {
        "split": "odo_val",
        "n_images": n,
        "odometer_read_rate": round(readings_ok / n, 3) if n else None,
        "geo_tag_overlay_rate": round(geo_ok / n, 3) if n else None,
        "timestamp_overlay_rate": round(ts_ok / n, 3) if n else None,
        "duplicates_detected": dups_found,
        "meter_types": dict(mtypes),
        "predicted_slots": dict(pred_slots),
        "misfile_vs_filename_proxy_weak": {"tp": proxy_tp, "fp": proxy_fp, "fn": proxy_fn, "tn": proxy_tn},
        "latency_ms": {
            "median": round(statistics.median(latencies), 1) if latencies else None,
            "p95": round(p95, 1) if p95 is not None else None,
            "max": round(max(latencies), 1) if latencies else None,
        },
    }
    (meta_dir / "phase5_odo_val_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tracks 1D & 1E: odometer and photo integrity.")
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args(argv)
    print(json.dumps(run_odo_val_benchmark(limit=args.limit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
