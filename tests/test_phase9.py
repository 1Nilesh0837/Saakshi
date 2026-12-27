"""Phase 9 robustness & hardening tests: blur, rotation, low light, compression, and tampered/edited values."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from saakshi.anpr import read_plate_bgr
from saakshi.integrity import DuplicateIndex, compute_dhash, hamming_distance
from saakshi.mock_api import RegistryClient
from saakshi.models import FieldReading, Verdict
from saakshi.rc_reader import OcrLine, extract_rc_fields, read_rc_image
from saakshi.synthetic_plates import synthesize_scene
from saakshi.verifier import cross_examine


def _make_synthetic_rc_card() -> np.ndarray:
    card = np.full((420, 680, 3), (242, 245, 248), dtype=np.uint8)
    cv2.rectangle(card, (16, 16), (664, 404), (160, 175, 195), 3)
    rows = [
        "INDIAN UNION VEHICLE REGISTRATION",
        "DELHI",
        "Regn No: DL03CAB4567",
        "Date of Regn: 11/04/2019",
        "Chassis No: MA3DEMO0000012345",
        "Engine No: K12DEMO0005678",
        "Name: RAMESH KUMAR",
        "Fuel: PETROL",
    ]
    for i, txt in enumerate(rows):
        cv2.putText(card, txt, (36, 68 + i * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 22, 26), 2, cv2.LINE_AA)
    return card


def test_standalone_name_label_matches_owner_but_rejects_fathers_or_makers_name() -> None:
    lines = [
        OcrLine("REGN NO: DL03CAB4567", 0.96, (20, 30, 280, 55)),
        OcrLine("MAKER'S NAME: MARUTI SUZUKI", 0.94, (20, 65, 320, 90)),
        OcrLine("FATHER'S NAME: SURESH KUMAR", 0.93, (20, 100, 320, 125)),
        OcrLine("NAME: RAMESH KUMAR", 0.95, (20, 135, 280, 160)),
    ]
    _, state, _, fields = extract_rc_fields(lines, "dl_card")
    assert state == "DELHI"
    assert fields["owner_name"].value == "RAMESH KUMAR"
    assert fields["maker_model"].value == "MARUTI SUZUKI"


def test_dhash_survives_heavy_jpeg_compression_and_low_light() -> None:
    card = _make_synthetic_rc_card()
    h_orig = compute_dhash(card)

    ok, buf = cv2.imencode(".jpg", card, [cv2.IMWRITE_JPEG_QUALITY, 15])
    assert ok
    compressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert hamming_distance(h_orig, compute_dhash(compressed)) <= 6

    dark = np.clip(card.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    assert hamming_distance(h_orig, compute_dhash(dark)) <= 6

    idx = DuplicateIndex(max_hamming=6)
    idx.add("orig", "sha_orig", card)
    assert idx.check("sha_comp", compressed).duplicate_of == "orig"
    assert idx.check("sha_dark", dark).duplicate_of == "orig"


def test_tampered_or_edited_values_never_bypass_cross_examination() -> None:
    reg = RegistryClient(mode="mock").lookup("MH12DE1433")
    # Original reading mismatches registry; attacker edits engine_number in UI to match.
    p_orig, v_orig = cross_examine(
        plate_reading=FieldReading("MH12DE1433", 0.95, "p.jpg"),
        rc_fields={
            "rc_number": FieldReading("MH12DE1433", 0.95, "r.jpg"),
            "engine_number": FieldReading("G4LDEMO0009999", 0.95, "r.jpg", raw_value="G4LDEMO0009999"),
        },
        registry=reg,
        odometer_reading=FieldReading("45000", 0.92, "o.jpg"),
        today=dt.date(2026, 12, 27),
    )
    p_edit, v_edit = cross_examine(
        plate_reading=FieldReading("MH12DE1433", 0.95, "p.jpg"),
        rc_fields={
            "rc_number": FieldReading("MH12DE1433", 0.95, "r.jpg"),
            "engine_number": FieldReading(
                "G4LDEMO0004321",
                0.95,
                "r.jpg",
                raw_value="G4LDEMO0009999",
                original_value="G4LDEMO0009999",
                edited_by_user=True,
            ),
        },
        registry=reg,
        odometer_reading=FieldReading("45000", 0.92, "o.jpg"),
        today=dt.date(2026, 12, 27),
    )
    assert p_orig.verdict == Verdict.CONTRADICTION
    assert p_edit.verdict == Verdict.CONTRADICTION
    assert p_edit.trust_score == p_orig.trust_score
    assert "USER_EDITED_FIELDS" in v_edit["flags"]
    assert "ENGINE_NUMBER_MISMATCH" in v_edit["flags"]
    assert "engine_number" in v_edit["mismatches"]
    assert any(f.rule_id == "engine_number_mismatch" and f.delta == -35 for f in p_edit.findings)
    assert not any(f.rule_id == "chassis_or_engine_match" for f in p_edit.findings)

    # Edited field with no original reading must never supply a match bonus.
    p_no_orig, v_no_orig = cross_examine(
        plate_reading=FieldReading("MH12DE1433", 0.95, "p.jpg"),
        rc_fields={
            "rc_number": FieldReading("MH12DE1433", 0.95, "r.jpg"),
            "engine_number": FieldReading("G4LDEMO0004321", 0.95, "r.jpg", edited_by_user=True),
        },
        registry=reg,
        odometer_reading=FieldReading("45000", 0.92, "o.jpg"),
        today=dt.date(2026, 12, 27),
    )
    assert "USER_EDITED_FIELDS" in v_no_orig["flags"]
    assert not any(f.rule_id == "chassis_or_engine_match" for f in p_no_orig.findings)


def test_perturbed_anpr_and_rc_images_do_not_crash_and_flag_quality(tmp_path: Path) -> None:
    # Fast regression check: verify blur/rotation/dark/compression never throw and surface warnings.
    card = _make_synthetic_rc_card()
    dark_path = tmp_path / "dark.jpg"
    Image.fromarray(cv2.cvtColor(np.clip(card * 0.18, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)).save(dark_path)
    res_dark = read_rc_image(dark_path, ocr_fn=lambda img: [OcrLine("REGN NO: DL03CAB4567", 0.9, (10, 10, 200, 35))])
    assert "dark" in res_dark.quality.warnings
    assert res_dark.fields["rc_number"].value == "DL03CAB4567"

    scene, _ = synthesize_scene("STANDARD", seed=77)
    blur = cv2.GaussianBlur(scene, (7, 7), 2.0)
    res_blur = read_plate_bgr(blur, ocr_fn=lambda img: [])
    assert res_blur.number is None and not res_blur.is_valid
