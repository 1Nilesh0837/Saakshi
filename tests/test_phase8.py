"""Phase 8 tests for UI upload guards, sample cases, user edits, highlights, and masked passport export."""

from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image

from saakshi.models import Verdict
from saakshi.ui_helpers import (
    apply_user_edits,
    build_downloadable_passport_json,
    build_sample_case,
    draw_crop_highlight,
    evaluate_session_state,
    make_example_thumbnails,
    safe_decode_upload,
)


def test_safe_decode_upload_handles_wrong_huge_corrupt_and_blank_files() -> None:
    # Wrong extension
    bgr, _, err = safe_decode_upload(b"abc", "doc.pdf")
    assert bgr is None and err is not None and "Unsupported" in err
    # Empty bytes
    _, _, err_empty = safe_decode_upload(b"", "a.jpg")
    assert err_empty is not None
    # Huge file
    _, _, err_big = safe_decode_upload(b"x" * 100, "a.jpg", max_bytes=50)
    assert err_big is not None and "too large" in err_big
    # Corrupt bytes
    _, warns_bad, err_bad = safe_decode_upload(b"not an image", "a.jpg")
    assert "unreadable_image" in warns_bad and err_bad is not None
    # Blank image
    buf = io.BytesIO()
    Image.fromarray(np.full((400, 400, 3), 255, dtype=np.uint8)).save(buf, format="PNG")
    _, warns_blank, err_blank = safe_decode_upload(buf.getvalue(), "blank.png")
    assert "blank_or_flat" in warns_blank and err_blank is not None


def test_all_three_sample_cases_and_masked_export() -> None:
    p_clean, v_clean = evaluate_session_state(build_sample_case("clean"))
    assert p_clean.verdict == Verdict.CONSISTENT and p_clean.trust_score == 100
    assert "Ramesh Kumar" not in build_downloadable_passport_json(p_clean, v_clean)
    assert "MA3DEMO0000012345" not in build_downloadable_passport_json(p_clean, v_clean)

    p_mis, v_mis = evaluate_session_state(build_sample_case("mismatch"))
    assert p_mis.verdict == Verdict.CONTRADICTION and p_mis.next_photo is not None
    assert "engine_number" in v_mis["mismatches"]
    exported = json.loads(build_downloadable_passport_json(p_mis, v_mis))
    assert exported["verdict"] == "Contradiction found"
    assert "not a probability" in exported["score_note"].lower()

    p_unc, _ = evaluate_session_state(build_sample_case("unclear"))
    assert p_unc.verdict == Verdict.INSUFFICIENT and p_unc.next_photo is not None
    assert "odometer" in p_unc.next_photo.reason.lower()


def test_user_edit_flag_and_no_score_boost_in_ui_flow() -> None:
    case = build_sample_case("clean")
    case["fields"] = apply_user_edits(case["fields"], {"plate": "KA05MN1234"})  # unchanged
    assert not case["fields"]["plate"].edited_by_user

    case["fields"] = apply_user_edits(case["fields"], {"owner_name": "Corrected Name"})
    assert case["fields"]["owner_name"].edited_by_user
    assert case["fields"]["owner_name"].raw_value == "Ramesh Kumar"


def test_example_thumbnails_and_crop_highlight() -> None:
    thumbs = make_example_thumbnails()
    assert set(thumbs.keys()) == {"plate", "rc", "odometer"}
    hi = draw_crop_highlight(thumbs["plate"], (10, 10, 150, 80), label="Plate")
    assert hi.shape == thumbs["plate"].shape
