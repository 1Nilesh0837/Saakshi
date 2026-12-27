"""Phase 4 offline unit tests for ANPR color detection, HSRP masking, two-line stitching, and scenes."""

from __future__ import annotations

import numpy as np
import pytest

from saakshi.anpr import (
    _mask_blue_ind_strip,
    _stitch_ocr_lines,
    detect_plate_color,
    detect_plate_candidates,
    read_plate_bgr,
    rectify_plate,
)
from saakshi.rc_reader import OcrLine
from saakshi.synthetic_plates import PLATE_TYPES, synthesize_scene


@pytest.mark.parametrize(
    ("plate_type", "expected_color"),
    [
        ("STANDARD", "WHITE"),
        ("COMMERCIAL_YELLOW", "YELLOW"),
        ("EV_GREEN", "GREEN_EV"),
        ("RENTAL_BLACK", "BLACK_RENTAL"),
    ],
)
def test_detect_plate_color_and_candidates_on_synthetic_scenes(plate_type: str, expected_color: str) -> None:
    scene, meta = synthesize_scene(plate_type, seed=42 + PLATE_TYPES.index(plate_type))
    bx1, by1, bx2, by2 = meta["bbox"]
    crop = scene[by1:by2, bx1:bx2]
    assert detect_plate_color(crop) == expected_color
    cands = detect_plate_candidates(scene)
    assert len(cands) >= 1
    rect = rectify_plate(scene, (bx1, by1, bx2, by2))
    assert rect.size > 0


def test_mask_blue_ind_strip_whitens_left_band() -> None:
    patch = np.full((80, 360, 3), 240, dtype=np.uint8)
    patch[:, :50] = (180, 50, 15)  # blue BGR strip
    masked = _mask_blue_ind_strip(patch)
    assert masked[:, :40].mean() > 220


def test_stitch_two_line_and_bh_plates() -> None:
    two_lines = [
        OcrLine("MH 12", 0.94, (10, 10, 120, 50)),
        OcrLine("AB 1234", 0.92, (10, 62, 160, 102)),
    ]
    raw, parsed, conf, is_two = _stitch_ocr_lines(two_lines)
    assert parsed is not None and parsed.normalized == "MH12AB1234" and is_two and conf > 0.9

    bh_lines = [OcrLine("22 BH 1234 AA", 0.95, (10, 10, 260, 50))]
    _, parsed_bh, _, is_two_bh = _stitch_ocr_lines(bh_lines)
    assert parsed_bh is not None and parsed_bh.normalized == "22BH1234AA" and not is_two_bh


def test_blank_and_unreadable_plate_never_hallucinates() -> None:
    blank = np.full((480, 720, 3), 200, dtype=np.uint8)
    res = read_plate_bgr(blank, ocr_fn=lambda img: pytest.fail("OCR must not run on blank scene"))
    assert res.number is None and not res.is_valid and res.method == "skipped_blank"

    scene, _ = synthesize_scene("STANDARD", seed=99)
    res_bad = read_plate_bgr(scene, ocr_fn=lambda img: [OcrLine("RANDOM TEXT", 0.8, (5, 5, 100, 30))])
    assert res_bad.number is None and not res_bad.is_valid and res_bad.raw_text == "RANDOM TEXT"
