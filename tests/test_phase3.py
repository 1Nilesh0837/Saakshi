"""Phase 3 offline unit tests for plate grammar, RC extraction, quality checks, and rotation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from saakshi.plates import extract_plate_from_text, parse_plate
from saakshi.rc_reader import OcrLine, assess_image_quality, extract_rc_fields, read_rc_image


def test_parse_plate_standard_bh_and_positional_fixes() -> None:
    std = parse_plate("KA 05 MN 1234")
    assert std.is_valid and std.normalized == "KA05MN1234" and std.state == "KARNATAKA" and std.plate_type == "STANDARD"

    bh = parse_plate("22 BH 1234 AA")
    assert bh.is_valid and bh.normalized == "22BH1234AA" and bh.plate_type == "BH_SERIES"

    # IND prefix stripped safely
    hsrp = parse_plate("IND MH-12-AB-1234")
    assert hsrp.is_valid and hsrp.normalized == "MH12AB1234"

    # Positional O/0, I/1, B/8, S/5 corrections
    noisy = parse_plate("MHO2BBI23S")  # MH 02 BB 1235
    assert noisy.is_valid and noisy.normalized == "MH02BB1235" and noisy.corrections_applied > 0

    bh_noisy = parse_plate("228H1234AA")  # 8 -> B
    assert bh_noisy.is_valid and bh_noisy.normalized == "22BH1234AA"

    # Reject unknown state code / garbage
    assert not parse_plate("ZZ12AB1234").is_valid
    assert not parse_plate("HELLO").is_valid

    found = extract_plate_from_text("REGN NO : DL 03 CAB 4567")
    assert found is not None and found.normalized == "DL03CAB4567" and found.state == "DELHI"


def test_extract_rc_fields_smart_card_front() -> None:
    lines = [
        OcrLine("INDIAN UNION VEHICLE REGISTRATION CERTIFICATE", 0.96, (20, 10, 500, 35)),
        OcrLine("KARNATAKA", 0.95, (20, 40, 160, 62)),
        OcrLine("Regn No: KA05MN1234", 0.98, (20, 80, 260, 105)),
        OcrLine("Date of Regn: 11/04/2019", 0.94, (280, 80, 500, 105)),
        OcrLine("Regn Validity: 10-APR-2034", 0.93, (280, 115, 500, 140)),
        OcrLine("Chassis No: MA3EYD81S00123456", 0.92, (20, 120, 260, 145)),
        OcrLine("Engine No: K12MN1234567", 0.91, (20, 155, 260, 180)),
        OcrLine("Owner Name", 0.97, (20, 190, 130, 215)),
        OcrLine("Ramesh Kumar", 0.95, (150, 190, 300, 215)),
        OcrLine("Owner Serial: 2", 0.90, (320, 190, 450, 215)),
        OcrLine("Fuel: PETROL/CNG", 0.96, (20, 225, 200, 250)),
        OcrLine("Maker/Model: MARUTI SWIFT VXI", 0.93, (20, 260, 340, 285)),
        OcrLine("Vehicle Class: Motor Car (LMV)", 0.94, (20, 295, 320, 320)),
        OcrLine("Emission Norms: BHARAT STAGE IV", 0.92, (20, 330, 340, 355)),
        OcrLine("Hypothecated To: XYZ BANK LTD", 0.91, (20, 365, 320, 390)),
        OcrLine("Address", 0.95, (20, 400, 110, 425)),
        OcrLine("12 MG Road, Indiranagar", 0.89, (20, 430, 280, 455)),
        OcrLine("Bengaluru 560038", 0.90, (20, 460, 220, 485)),
    ]
    doc_type, state, is_shot, fields = extract_rc_fields(lines, "rc_0001")
    assert doc_type == "SMART_CARD_FRONT"
    assert state == "KARNATAKA"
    assert not is_shot
    assert fields["rc_number"].value == "KA05MN1234"
    assert fields["registration_date"].value == "2019-04-11"
    assert fields["registration_validity"].value == "2034-04-10"
    assert fields["chassis_number"].value == "MA3EYD81S00123456"
    assert fields["engine_number"].value == "K12MN1234567"
    assert fields["owner_name"].value == "RAMESH KUMAR"
    assert fields["owner_serial"].value == "2"
    assert fields["fuel"].value == "PETROL/CNG"
    assert fields["maker_model"].value == "MARUTI SWIFT VXI"
    assert fields["vehicle_class"].value == "MOTOR CAR (LMV)"
    assert fields["emission_norms"].value == "BHARAT STAGE IV"
    assert fields["financer"].value == "XYZ BANK LTD"
    assert "BENGALURU 560038" in (fields["address"].value or "")
    assert fields["rc_number"].crop_box == (20, 80, 260, 105)
    assert fields["rc_number"].source_image == "rc_0001"


def test_screenshot_and_vahan_classification() -> None:
    shot_lines = [OcrLine("mParivahan Virtual RC", 0.9, (10, 10, 200, 30)), OcrLine("TS09AB1234", 0.95, (10, 50, 150, 80))]
    doc_type, state, is_shot, _ = extract_rc_fields(shot_lines, "shot1")
    assert doc_type == "MOBILE_SCREENSHOT" and is_shot and state == "TELANGANA"

    vahan_lines = [OcrLine("VEHICLE PARTICULARS", 0.95, (10, 10, 300, 35)), OcrLine("OR12AB1234", 0.9, (10, 50, 200, 80))]
    doc_type2, state2, is_shot2, _ = extract_rc_fields(vahan_lines, "v1")
    assert doc_type2 == "VAHAN_PRINTOUT" and not is_shot2 and state2 == "ODISHA"


def test_quality_and_blank_or_missing_image_handling(tmp_path: Path) -> None:
    blank = np.full((600, 800, 3), 255, dtype=np.uint8)
    q_blank = assess_image_quality(blank)
    assert "blank_or_flat" in q_blank.warnings

    blank_path = tmp_path / "blank.jpg"
    Image.fromarray(blank).save(blank_path)
    res_blank = read_rc_image(blank_path, ocr_fn=lambda img: pytest.fail("OCR must not run on blank image"))
    assert res_blank.fields == {} and "blank_or_flat" in res_blank.quality.warnings

    res_missing = read_rc_image(tmp_path / "does_not_exist.jpg", ocr_fn=lambda img: [])
    assert res_missing.error is not None and "unreadable_image" in res_missing.quality.warnings

    dark_tiny = np.full((200, 250, 3), 20, dtype=np.uint8)
    dark_tiny[50:150, 50:150] = 45  # slight variance so not blank_or_flat
    q_dark = assess_image_quality(dark_tiny)
    assert "too_small" in q_dark.warnings and "dark" in q_dark.warnings


def test_read_rc_image_retries_rotation_when_initial_ocr_weak(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    arr = rng.integers(30, 220, size=(500, 700, 3), dtype=np.uint8)
    img_path = tmp_path / "rot.jpg"
    Image.fromarray(arr).save(img_path)

    calls = {"n": 0}

    def fake_ocr(img: np.ndarray) -> list[OcrLine]:
        calls["n"] += 1
        if calls["n"] == 2:  # 90 deg CW succeeds
            return [
                OcrLine("CERTIFICATE OF REGISTRATION", 0.96, (10, 10, 300, 35)),
                OcrLine("REGN NO: TN01AB1234", 0.97, (10, 50, 280, 80)),
                OcrLine("CHASSIS NO: MA1234567890123", 0.93, (10, 90, 280, 120)),
                OcrLine("ENGINE NO: EN12345678", 0.92, (10, 130, 280, 160)),
            ]
        return [OcrLine("X", 0.2, (10, 10, 20, 80))]

    res = read_rc_image(img_path, ocr_fn=fake_ocr)
    assert res.rotated_deg == 90
    assert res.fields["rc_number"].value == "TN01AB1234"
    assert res.state == "TAMIL NADU"


def test_extract_rc_variant_labels_and_date_fallback() -> None:
    lines = [
        OcrLine("FORM 23A", 0.9, (10, 10, 150, 35)),
        OcrLine("MH12DE1433", 0.96, (10, 40, 200, 65)),
        OcrLine("REGN. DT: 15-03-2018", 0.92, (10, 70, 260, 95)),
        OcrLine("VALIDITY: 14-03-2033", 0.91, (10, 100, 260, 125)),
        OcrLine("REGISTERED OWNER: SITA DEVI", 0.94, (10, 130, 320, 155)),
        OcrLine("OWNERSHIP: 1", 0.90, (10, 160, 160, 185)),
        OcrLine("NORMS: BS1V", 0.89, (10, 190, 160, 215)),
        OcrLine("CH. NO.: MA3TEST12345678", 0.93, (10, 220, 300, 245)),
        OcrLine("ENG. NO.: G12B987654", 0.91, (10, 250, 280, 275)),
    ]
    doc_type, state, _, fields = extract_rc_fields(lines, "v_var")
    assert doc_type == "RC_BOOK" and state == "MAHARASHTRA"
    assert fields["registration_date"].value == "2018-03-15"
    assert fields["registration_validity"].value == "2033-03-14"
    assert fields["owner_name"].value == "SITA DEVI"
    assert fields["owner_serial"].value == "1"
    assert fields["emission_norms"].value == "BSIV"
    assert fields["chassis_number"].value == "MA3TEST12345678"
    assert fields["engine_number"].value == "G12B987654"

