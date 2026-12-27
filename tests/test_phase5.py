"""Phase 5 offline unit tests for odometer reading, overlay parsing, reuse, mis-files, and ELA."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from saakshi.integrity import (
    DuplicateIndex,
    classify_photo_slot,
    compute_ela_hint,
    detect_screenshot,
    parse_overlay_geo_time,
    validate_geo_time,
)
from saakshi.odometer import (
    check_odometer_age_plausibility,
    extract_odometer_from_lines,
    read_odometer_image,
)
from saakshi.rc_reader import OcrLine


def test_overlay_geo_time_and_sanity_flags() -> None:
    lines = [
        OcrLine("Lat: 12.5584 Long: 75.3919", 0.94, (10, 520, 320, 550)),
        OcrLine("30/07/2026 16:47:21", 0.93, (10, 555, 250, 585)),
    ]
    lat, lon, ts, blank = parse_overlay_geo_time(lines)
    assert lat == pytest.approx(12.5584) and lon == pytest.approx(75.3919)
    assert ts == "2026-07-30T16:47:21" and not blank
    ok = validate_geo_time(lat, lon, ts, "overlay", blank, now=dt.datetime(2026, 12, 27, 12, 0))
    assert ok.geo_tag_present and ok.flags == []

    # Missing metadata is 'unknown', never fraud.
    miss = validate_geo_time(None, None, None, "none", blank_overlay_label=False)
    assert not miss.geo_tag_present and "MISSING_GEOTAG_UNKNOWN" in miss.flags

    # Future timestamp & impossible coords flagged.
    bad = validate_geo_time(123.4, 200.0, "2030-01-01T10:00:00", "overlay", blank_overlay_label=True, now=dt.datetime(2026, 12, 27))
    assert "INVALID_COORDINATES" in bad.flags
    assert "FUTURE_TIMESTAMP" in bad.flags
    assert "BLANK_GEOTAG_OVERLAY" in bad.flags

    # Space-stripped real RapidOCR overlay formats seen in odo_train (LDng, dropped decimal, merged am/pm).
    glued = [
        OcrLine("Lat:12.558412,LDng:7539192", 0.9, (10, 8, 280, 22)),
        OcrLine("30/07/202604:47:21pm", 0.9, (10, 565, 250, 588)),
    ]
    g_lat, g_lon, g_ts, g_blank = parse_overlay_geo_time(glued)
    assert g_lat == pytest.approx(12.558412)
    assert g_lon == pytest.approx(75.39192)
    assert g_ts == "2026-07-30T16:47:21" and not g_blank

    full_mo = [OcrLine("23August2026at09:15am", 0.9, (10, 565, 250, 588))]
    _, _, fm_ts, _ = parse_overlay_geo_time(full_mo)
    assert fm_ts == "2026-08-23T09:15:00"


def test_duplicate_index_catches_exact_resized_and_rotated_reuse() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(0, 255, size=(400, 600, 3), dtype=np.uint8)
    cv2.rectangle(base, (40, 40), (260, 220), (255, 255, 255), -1)
    cv2.circle(base, (450, 250), 90, (20, 40, 200), -1)

    idx = DuplicateIndex(max_hamming=6)
    idx.add("insp_001", "sha_a", base)

    # Exact SHA match
    assert idx.check("sha_a", base).duplicate_of == "insp_001"
    # Resized + slight compression copy (different SHA, matching dHash)
    resized = cv2.resize(base, (300, 200))
    m_res = idx.check("sha_b", resized)
    assert m_res.duplicate_of == "insp_001" and m_res.match_type == "perceptual_dhash"
    # 90-degree rotated copy
    rotated = cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)
    m_rot = idx.check("sha_c", rotated)
    assert m_rot.duplicate_of == "insp_001" and m_rot.match_type == "rotated_dhash"


def test_slot_classification_catches_rc_uploaded_in_odometer_slot() -> None:
    img = np.full((600, 800, 3), 240, dtype=np.uint8)
    rc_lines = [
        OcrLine("CERTIFICATE OF REGISTRATION", 0.96, (10, 10, 400, 40)),
        OcrLine("CHASSIS NO MA31234567890", 0.92, (10, 60, 300, 90)),
        OcrLine("ENGINE NO K12M123456", 0.91, (10, 100, 300, 130)),
    ]
    assert classify_photo_slot(img, rc_lines).slot == "rc"
    is_shot, _ = detect_screenshot(img, [OcrLine("mParivahan Virtual RC", 0.9, (10, 10, 200, 30))])
    assert is_shot


def test_extract_odometer_skips_overlay_and_speed_ticks() -> None:
    lines = [
        OcrLine("40", 0.95, (100, 150, 130, 175)),
        OcrLine("120", 0.95, (300, 150, 340, 175)),
        OcrLine("TRIP A 124.6", 0.92, (180, 320, 320, 345)),
        OcrLine("ODO 081803 km", 0.94, (180, 260, 350, 290)),
        OcrLine("Lat: 12.5584 Long: 75.3919", 0.96, (10, 540, 350, 570)),
        OcrLine("30/07/2026 16:47:21", 0.95, (10, 575, 250, 598)),
    ]
    reading, trip, hour_m, conf, mtype, raw, _ = extract_odometer_from_lines(lines, 600, 800)
    assert reading == 81803
    assert trip == pytest.approx(124.6)
    assert hour_m is None
    assert conf > 0.9 and mtype in ("ANALOG", "DIGITAL")
    assert "081803" in (raw or "")


def test_odometer_hour_meter_and_age_plausibility() -> None:
    lines = [OcrLine("HOURS 1425.6", 0.93, (100, 250, 280, 285))]
    reading, _, hour_m, _, mtype, _, _ = extract_odometer_from_lines(lines, 600, 800)
    assert reading == 1426 and hour_m == pytest.approx(1425.6) and mtype == "HOUR_METER"

    assert check_odometer_age_plausibility(4000, "2020-01-01", today=dt.date(2026, 12, 27)) == "LOW_ODOMETER_FOR_AGE_REVIEW"
    assert check_odometer_age_plausibility(65000, "2020-01-01", today=dt.date(2026, 12, 27)) is None
    assert check_odometer_age_plausibility(200000, "2025-01-01", today=dt.date(2026, 12, 27)) == "HIGH_ODOMETER_FOR_AGE_REVIEW"


def test_read_odometer_image_end_to_end_and_ela_hint(tmp_path: Path) -> None:
    arr = np.full((600, 800, 3), 40, dtype=np.uint8)
    cv2.rectangle(arr, (200, 220), (500, 320), (210, 210, 210), -1)
    p = tmp_path / "odo.jpg"
    Image.fromarray(arr).save(p, quality=92)

    lines = [
        OcrLine("ODO 45210 KM", 0.92, (220, 250, 460, 290)),
        OcrLine("Lat: 19.0760 Long: 72.8777", 0.95, (10, 540, 340, 570)),
    ]
    res = read_odometer_image(p, ocr_fn=lambda img: lines)
    assert res.reading_km == 45210
    assert res.integrity is not None and res.integrity.geo_time.geo_tag_present
    assert res.integrity.ela_mean_diff is not None and "Weak forensic hint" in res.integrity.ela_note
    assert compute_ela_hint(arr) is not None
