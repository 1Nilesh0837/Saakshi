"""End-to-end regression tests for real integration bugs caught during final audit."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from saakshi.integrity import extract_exif_geo_time
from saakshi.synthetic_plates import synthesize_scene
from saakshi.ui_helpers import (
    build_sample_case,
    resolve_image_key,
    safe_decode_upload,
)


def test_resolve_image_key_maps_sample_odo_to_odometer() -> None:
    assert resolve_image_key("sample_odo.jpg") == "odometer"
    assert resolve_image_key("odometer_upload") == "odometer"
    assert resolve_image_key("sample_plate.jpg") == "plate"
    assert resolve_image_key("rc_upload") == "rc"
    assert resolve_image_key(None) is None


def test_sample_plate_bbox_and_reused_photo_challenge() -> None:
    import datetime as dt
    from saakshi.mock_api import RegistryClient
    from saakshi.models import FieldReading, Verdict
    from saakshi.verifier import cross_examine

    case = build_sample_case("clean")
    pb = case["fields"]["plate"].crop_box
    assert pb is not None and pb[2] > pb[0] and pb[3] > pb[1]
    assert case["fields"]["engine_number"].crop_box != case["fields"]["fuel"].crop_box

    # Even if engine_number is edited to match, REUSED_PHOTO must still trigger a live challenge card!
    reg = RegistryClient(mode="mock").lookup("MH12DE1433")
    p, v = cross_examine(
        plate_reading=FieldReading("MH12DE1433", 0.94, "p.jpg"),
        rc_fields={"rc_number": FieldReading("MH12DE1433", 0.93, "r.jpg"), "engine_number": FieldReading("G4LDEMO0004321", 0.91, "r.jpg", edited_by_user=True)},
        registry=reg,
        odometer_reading=FieldReading("41200", 0.9, "o.jpg"),
        duplicate_of="prev_insp_007",
        today=dt.date(2026, 12, 27),
    )
    assert p.verdict == Verdict.CONTRADICTION
    assert p.next_photo is not None and "earlier inspection photo" in p.next_photo.reason.lower()
    assert "PUC expired" in " ".join(f.message for f in p.findings)


def test_raw_bytes_preserve_exif_datetime(tmp_path: Path) -> None:
    from PIL import ImageDraw

    im = Image.new("RGB", (320, 240), (120, 140, 160))
    ImageDraw.Draw(im).rectangle([40, 40, 280, 200], fill=(240, 240, 240))
    exif = im.getexif()
    exif[306] = "2026:12:27 11:22:33"  # DateTime tag
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes())
    raw = buf.getvalue()

    # Decode validation succeeds on the uploaded bytes
    bgr, _, err = safe_decode_upload(raw, "phone.jpg")
    assert bgr is not None and err is None

    # Writing raw bytes preserves EXIF DateTime (unlike cv2.imwrite)
    out = tmp_path / "phone.jpg"
    out.write_bytes(raw)
    _, _, ts = extract_exif_geo_time(out)
    assert ts == "2026-12-27T11:22:33"


def test_engine_mismatch_edit_keeps_penalty_score_and_verdict() -> None:
    from saakshi.ui_helpers import apply_user_edits, build_downloadable_passport_json, evaluate_session_state
    from saakshi.models import Verdict

    case = build_sample_case("mismatch")
    # Remove duplicate_of so engine_number mismatch is the ONLY hard contradiction.
    case["duplicate_of"] = None
    p_before, v_before = evaluate_session_state(case)
    assert p_before.verdict == Verdict.CONTRADICTION
    assert "engine_number" in v_before["mismatches"]

    # Edit engine_number to match registry (G4LDEMO0004321), then edit a second time.
    case["fields"] = apply_user_edits(case["fields"], {"engine_number": "G4LDEMO0004321"})
    case["fields"] = apply_user_edits(case["fields"], {"engine_number": "G4LDEMO0004321"})
    p_after, v_after = evaluate_session_state(case)

    assert p_after.verdict == Verdict.CONTRADICTION
    assert p_after.trust_score == p_before.trust_score
    assert "ENGINE_NUMBER_MISMATCH" in v_after["flags"]
    assert "USER_EDITED_FIELDS" in v_after["flags"]
    assert "engine_number" in v_after["mismatches"]
    assert any(f.rule_id == "engine_number_mismatch" and f.delta == -35 for f in p_after.findings)

    # Masked export must hide raw original_value too.
    exported = build_downloadable_passport_json(p_after, v_after)
    assert "G4LDEMO0009999" not in exported
    assert "G4LDEMO0004321" not in exported


def test_step2_masks_sensitive_fields_and_hides_unknown() -> None:
    from saakshi.config import load_config
    from saakshi.models import FieldReading
    from saakshi.ui_helpers import step2_display_value

    sensitive = set(load_config()["privacy"]["sensitive_fields"])
    case = build_sample_case("clean")
    owner_shown = step2_display_value("owner_name", case["fields"]["owner_name"], sensitive)
    chassis_shown = step2_display_value("chassis_number", case["fields"]["chassis_number"], sensitive)
    engine_shown = step2_display_value("engine_number", case["fields"]["engine_number"], sensitive)

    assert owner_shown == "R***** K****" and "Ramesh" not in owner_shown
    assert chassis_shown == "*************2345" and "MA3DEMO" not in chassis_shown
    assert engine_shown == "**********5678" and "K12DEMO" not in engine_shown
    assert step2_display_value("engine_number", FieldReading("UNKNOWN", 0.5, "rc.jpg"), sensitive) == ""
    assert step2_display_value("fuel", FieldReading("unknown", 0.5, "rc.jpg"), sensitive) == ""


def test_unknown_is_treated_as_missing_everywhere() -> None:
    import datetime as dt
    from saakshi.evaluate import normalize_field
    from saakshi.mock_api import RegistryClient
    from saakshi.models import FieldReading, Verdict, is_missing_value
    from saakshi.privacy import mask_owner_name, mask_value
    from saakshi.ui_helpers import apply_user_edits
    from saakshi.verifier import cross_examine

    assert is_missing_value("UNKNOWN")
    assert is_missing_value("  unknown ")
    assert not is_missing_value("PETROL")
    assert mask_value("UNKNOWN") is None
    assert mask_owner_name("unknown") is None
    assert normalize_field("engine_number", "UNKNOWN") == ""

    edited = apply_user_edits(
        {"maker_model": FieldReading("SWIFT", 0.9, "rc.jpg")},
        {"maker_model": "UNKNOWN"},
    )
    assert edited["maker_model"].value is None
    assert edited["maker_model"].original_value == "SWIFT"

    # UNKNOWN plate/rc/odometer/engine must never count as present or match UNKNOWN==UNKNOWN.
    reg = RegistryClient(mode="mock").lookup("KA05MN1234")
    assert reg.record is not None
    reg_unk = type(reg)(status="OK", record={**reg.record, "engine_number": "UNKNOWN", "rc_status": "UNKNOWN", "financer": "UNKNOWN"})
    p, v = cross_examine(
        plate_reading=FieldReading("UNKNOWN", 0.99, "p.jpg"),
        rc_fields={
            "rc_number": FieldReading("UNKNOWN", 0.99, "r.jpg"),
            "engine_number": FieldReading("UNKNOWN", 0.99, "r.jpg"),
            "maker_model": FieldReading("UNKNOWN", 0.99, "r.jpg"),
        },
        registry=reg_unk,
        odometer_reading=FieldReading("UNKNOWN", 0.99, "o.jpg"),
        today=dt.date(2026, 12, 27),
    )
    assert p.verdict == Verdict.INSUFFICIENT
    assert set(["plate", "rc", "odometer"]).issubset(set(p.missing_inputs))
    assert "PLATE_RC_MISMATCH" not in v["flags"]
    assert "HYPOTHECATION_PRESENT" not in v["flags"]
    assert "RC_STATUS_UNKNOWN" not in v["flags"]
    assert not any(f.rule_id in ("plate_rc_match", "chassis_or_engine_match", "odometer_plausible") for f in p.findings)


def test_app_upload_passes_yolo_plate_onnx_path() -> None:
    from unittest.mock import patch
    from PIL import ImageDraw
    import app as saakshi_app
    from saakshi.integrity import DuplicateIndex

    im = Image.new("RGB", (360, 220), (100, 110, 120))
    ImageDraw.Draw(im).rectangle([40, 70, 320, 150], fill=(240, 240, 240))
    buf = io.BytesIO()
    im.save(buf, format="PNG")

    fake_res = type(
        "FakeAnpr",
        (),
        {
            "number": "KA05MN1234",
            "confidence": 0.95,
            "bbox": (40, 70, 320, 150),
            "raw_text": "KA05MN1234",
            "color_scheme": "WHITE",
        },
    )()
    seen: dict[str, object] = {}

    def _spy(_bgr, **kwargs):
        seen.update(kwargs)
        return fake_res

    fake_state = {"dup_index": DuplicateIndex(), "check_counter": 0}
    with patch.object(saakshi_app.st, "session_state", fake_state), patch.object(
        saakshi_app, "read_plate_bgr", side_effect=_spy
    ):
        saakshi_app._process_uploads((buf.getvalue(), "plate.png"), (None, None), (None, None))

    yolo_path = seen.get("yolo_path")
    assert isinstance(yolo_path, Path)
    assert yolo_path.with_suffix(".onnx").name == "yolo_plate.onnx"
    assert yolo_path.with_suffix(".onnx").is_file()


def test_ui_css_is_offline_accessible_and_escapes_html() -> None:
    import app as saakshi_app

    css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    css = css_path.read_text(encoding="utf-8")
    for token in ("#F8F7FF", "#1E1B4B", "#4F46E5", "#6D28D9", "#047857", "#B45309", "#BE123C", "prefers-reduced-motion: reduce"):
        assert token in css
    assert "http://" not in css and "https://" not in css and "@import" not in css
    assert saakshi_app._esc('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    assert "Not enough evidence" in saakshi_app.VERDICT_META
