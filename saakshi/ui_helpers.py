"""Pure-Python helpers for the Saakshi 3-step Streamlit UI (zero Streamlit imports, easy to test)."""

from __future__ import annotations

import datetime as dt
import io
import json
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from saakshi.mock_api import RegistryClient
from saakshi.models import EvidencePassport, FieldReading, is_missing_value
from saakshi.privacy import mask_owner_name, mask_value
from saakshi.rc_reader import assess_image_quality
from saakshi.synthetic_plates import synthesize_scene
from saakshi.verifier import _score_value, cross_examine

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB safety guard

QUALITY_TIP_MAP: dict[str, str] = {
    "blurry": "Photo looks blurry. Wipe the lens, hold steady, and tap to focus.",
    "dark": "Photo looks too dark. Move into daylight or switch on the flash.",
    "overexposed_glare": "Bright glare spotted. Tilt slightly so sunlight does not bounce off the card or sleeve.",
    "too_small": "Photo resolution is very low. Move closer and retake with the main camera.",
    "blank_or_flat": "This photo looks blank or solid-coloured. Please retake the photo.",
    "unreadable_image": "Could not open this image file. Save or retake it as a JPG or PNG photo.",
}

VERDICT_STYLE: dict[str, tuple[str, str, str]] = {
    "Consistent": ("✅", "#137333", "#e6f4ea"),
    "Contradiction found": ("⚠️", "#b3261e", "#fce8e6"),
    "Not enough evidence": ("❓", "#8a5300", "#fef7e0"),
}


def quality_tips(warnings: list[str]) -> list[str]:
    return [QUALITY_TIP_MAP.get(w, f"Check photo quality ({w}).") for w in warnings]


def safe_decode_upload(
    data: bytes,
    filename: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[np.ndarray | None, list[str], str | None]:
    """Validate extension, size, decoding, and basic quality without raising exceptions."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_IMAGE_EXTS:
        return None, [], f"Unsupported file type '{ext or 'unknown'}'. Upload a JPG, PNG, or WEBP photo."
    if not data:
        return None, [], "This file is empty. Please choose a valid photo."
    if len(data) > max_bytes:
        mb = len(data) / (1024 * 1024)
        return None, [], f"File is too large ({mb:.1f} MB). Please upload a photo under {max_bytes // (1024 * 1024)} MB."
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.array(im)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None, ["unreadable_image"], "Could not read this image. It may be damaged — please retake it as JPG or PNG."

    q = assess_image_quality(bgr)
    if "blank_or_flat" in q.warnings:
        return bgr, q.warnings, "This photo looks blank or flat. Please retake a clear photo."
    return bgr, q.warnings, None


def draw_crop_highlight(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int] | list[int] | None,
    color_bgr: tuple[int, int, int] = (20, 60, 220),
    label: str | None = None,
) -> np.ndarray:
    """Return an RGB copy of bgr with an optional highlight box and solid high-contrast pill label."""
    out = bgr.copy()
    if bbox is not None and len(bbox) == 4:
        h, w = out.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in bbox)
        x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
        thick = max(2, min(w, h) // 160)
        cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, thick)
        if label:
            text = label[:30]
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.46
            (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
            pad_x, pad_y = 6, 4
            pill_h = th + baseline + pad_y * 2
            py2 = y1 - 3 if y1 >= pill_h + 3 else min(h - 1, y2 + pill_h + 3)
            py1 = max(0, py2 - pill_h)
            px1 = max(0, min(x1, max(0, w - tw - pad_x * 2 - 1)))
            px2 = min(w - 1, px1 + tw + pad_x * 2)
            cv2.rectangle(out, (px1, py1), (px2, py2), color_bgr, -1)
            cv2.putText(out, text, (px1 + pad_x, py2 - baseline - pad_y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _render_sample_plate_thumb(plate_text: str) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Render a matching synthetic plate thumbnail with an explicit SYNTHETIC label."""
    import random
    from saakshi.synthetic_plates import render_plate_patch

    W, H = 360, 220
    scene = np.full((H, W, 3), (78, 86, 98), dtype=np.uint8)
    cv2.rectangle(scene, (20, 24), (W - 20, H - 24), (105, 114, 128), -1)
    spaced = f"{plate_text[:2]} {plate_text[2:4]} {plate_text[4:-4]} {plate_text[-4:]}" if len(plate_text) >= 9 else plate_text
    patch = render_plate_patch("HSRP", [spaced], random.Random(123))
    pw, ph = 290, 68
    patch_r = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_AREA)
    x1, y1 = (W - pw) // 2, (H - ph) // 2 + 12
    scene[y1:y1 + ph, x1:x1 + pw] = patch_r
    cv2.putText(scene, "SYNTHETIC PLATE SAMPLE", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
    return cv2.cvtColor(scene, cv2.COLOR_BGR2RGB), (x1, y1, x1 + pw, y1 + ph)


def _render_sample_rc_thumb(rc_num: str | None, chassis: str | None, engine: str | None, fuel: str | None) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Render a synthetic RC thumbnail and return exact pixel bboxes for every row."""
    rc = np.full((220, 360, 3), (240, 245, 250), dtype=np.uint8)
    cv2.rectangle(rc, (14, 14), (346, 206), (170, 185, 205), 2)
    cv2.rectangle(rc, (14, 14), (346, 52), (165, 95, 45), -1)
    cv2.putText(rc, "SAMPLE RC CARD (SYNTHETIC)", (26, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    chassis_txt = f"****{chassis[-4:]}" if not is_missing_value(chassis) and chassis else "(not readable)"
    engine_txt = f"****{engine[-4:]}" if not is_missing_value(engine) and engine else "(not readable)"
    rows = [
        ("rc_number", f"Regn: {rc_num if not is_missing_value(rc_num) else '(not readable)'}"),
        ("chassis_number", f"Chassis: {chassis_txt}"),
        ("engine_number", f"Engine: {engine_txt}"),
        ("fuel", f"Fuel: {fuel if not is_missing_value(fuel) else '(not readable)'}"),
    ]
    boxes: dict[str, tuple[int, int, int, int]] = {}
    for idx, (key, txt) in enumerate(rows):
        y_base = 88 + idx * 32
        cv2.putText(rc, txt, (28, y_base), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (28, 38, 52), 1, cv2.LINE_AA)
        boxes[key] = (24, y_base - 19, 275, y_base + 7)
    return cv2.cvtColor(rc, cv2.COLOR_BGR2RGB), boxes


def resolve_image_key(source_image: str | None) -> str | None:
    """Map internal source_image labels (e.g. 'sample_odo.jpg', 'plate_upload') to UI image dict keys."""
    if not source_image:
        return None
    low = source_image.lower()
    if "plate" in low:
        return "plate"
    if "odo" in low:
        return "odometer"
    if "rc" in low:
        return "rc"
    return None


def make_example_thumbnails() -> dict[str, np.ndarray]:
    """Generate small synthetic RGB good-photo guides (zero real personal data)."""
    thumbs, _ = make_example_thumbnails_with_meta()
    return thumbs


def make_example_thumbnails_with_meta() -> tuple[dict[str, np.ndarray], tuple[int, int, int, int]]:
    """Return (synthetic RGB thumbnails, exact plate bbox on the plate thumbnail)."""
    plate_rgb, pb = _render_sample_plate_thumb("XX00XX0000")
    rc_rgb, _ = _render_sample_rc_thumb("XX00XX0000", "DEMO1234", "DEMO5678", "PETROL")

    odo = np.full((220, 360, 3), (30, 34, 42), dtype=np.uint8)
    cv2.circle(odo, (180, 118), 86, (185, 195, 210), 4)
    cv2.rectangle(odo, (112, 134), (248, 168), (225, 232, 240), -1)
    cv2.putText(odo, "052410 km", (122, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 24, 30), 2, cv2.LINE_AA)
    cv2.putText(odo, "ODO (NOT TRIP)", (118, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 220, 235), 1, cv2.LINE_AA)

    return {"plate": plate_rgb, "rc": rc_rgb, "odometer": cv2.cvtColor(odo, cv2.COLOR_BGR2RGB)}, pb


def step2_display_value(key: str, fr: FieldReading | None, sensitive_keys: set[str]) -> str:
    """Format a field for Step 2: treat 'UNKNOWN' as blank and mask sensitive personal/ID fields."""
    if fr is None or is_missing_value(fr.value):
        return ""
    if key in sensitive_keys:
        masked = mask_owner_name(fr.value) if key == "owner_name" else mask_value(fr.value)
        return masked or ""
    return fr.value


def apply_user_edits(fields: dict[str, FieldReading], edited_values: dict[str, str]) -> dict[str, FieldReading]:
    """Mark changed fields edited_by_user=True, preserve first original_value, and treat UNKNOWN as missing."""
    out: dict[str, FieldReading] = dict(fields)
    for key, new_val in edited_values.items():
        stripped = new_val.strip()
        clean = None if is_missing_value(stripped) else stripped
        old = out.get(key)
        old_val = None if (old is None or is_missing_value(old.value)) else old.value.strip()
        if clean == old_val:
            continue
        if old is not None:
            # Keep the first original reading (use "" to record originally missing so scoring never uses the edit).
            orig = old.original_value if old.edited_by_user else ("" if is_missing_value(old.value) else old.value)
            out[key] = replace(
                old,
                value=clean,
                raw_value=old.raw_value if old.raw_value is not None else old.value,
                original_value=orig,
                edited_by_user=True,
            )
        elif clean is not None:
            out[key] = FieldReading(
                value=clean,
                confidence=0.5,
                source_image="user_input",
                crop_box=None,
                raw_value=None,
                edited_by_user=True,
                original_value="",
            )
    return out


def build_sample_case(case_name: str) -> dict[str, Any]:
    """Return synthetic (zero PII) state dict for 'clean', 'mismatch', or 'unclear' demo buttons."""
    client = RegistryClient(mode="mock")
    thumbs, plate_bbox = make_example_thumbnails_with_meta()
    if case_name == "clean":
        rc_num = "KA05MN1234"
        plate_rgb, plate_bbox = _render_sample_plate_thumb(rc_num)
        rc_rgb, rc_boxes = _render_sample_rc_thumb(rc_num, "MA3DEMO0000012345", "K12DEMO0005678", "PETROL")
        thumbs["plate"], thumbs["rc"] = plate_rgb, rc_rgb
        fields = {
            "plate": FieldReading(rc_num, 0.96, "sample_plate.jpg", plate_bbox, rc_num),
            "rc_number": FieldReading(rc_num, 0.95, "sample_rc.jpg", rc_boxes["rc_number"], rc_num),
            "chassis_number": FieldReading("MA3DEMO0000012345", 0.92, "sample_rc.jpg", rc_boxes["chassis_number"], "MA3DEMO0000012345"),
            "engine_number": FieldReading("K12DEMO0005678", 0.91, "sample_rc.jpg", rc_boxes["engine_number"], "K12DEMO0005678"),
            "owner_name": FieldReading("Ramesh Kumar", 0.93, "sample_rc.jpg", None, "Ramesh Kumar"),
            "fuel": FieldReading("PETROL", 0.95, "sample_rc.jpg", rc_boxes["fuel"], "PETROL"),
            "maker_model": FieldReading("MARUTI SWIFT VXI", 0.92, "sample_rc.jpg", None, "MARUTI SWIFT VXI"),
            "registration_date": FieldReading("2019-04-11", 0.94, "sample_rc.jpg", None, "2019-04-11"),
            "odometer": FieldReading("52410", 0.94, "sample_odo.jpg", (112, 134, 248, 168), "052410 km"),
        }
        return {
            "name": "Clean synthetic case (KA05MN1234)",
            "fields": fields,
            "images": thumbs,
            "rc_is_screenshot": False,
            "slot_misfiled": False,
            "duplicate_of": None,
            "geo_tag_present": True,
            "timestamp_present": True,
            "photo_flags": [],
            "plate_color_scheme": "WHITE",
            "registry_override": client.lookup(rc_num),
            "odometer_age_flag": None,
            "tips": {},
        }

    if case_name == "mismatch":
        rc_num = "MH12DE1433"
        plate_rgb, plate_bbox = _render_sample_plate_thumb(rc_num)
        rc_rgb, rc_boxes = _render_sample_rc_thumb(rc_num, "MALDEMO0000099111", "G4LDEMO0009999", "PETROL")
        thumbs["plate"], thumbs["rc"] = plate_rgb, rc_rgb
        fields = {
            "plate": FieldReading(rc_num, 0.94, "sample_plate.jpg", plate_bbox, rc_num),
            "rc_number": FieldReading(rc_num, 0.93, "sample_rc.jpg", rc_boxes["rc_number"], rc_num),
            "chassis_number": FieldReading("MALDEMO0000099111", 0.90, "sample_rc.jpg", rc_boxes["chassis_number"], "MALDEMO0000099111"),
            "engine_number": FieldReading("G4LDEMO0009999", 0.91, "sample_rc.jpg", rc_boxes["engine_number"], "G4LDEMO0009999"),
            "owner_name": FieldReading("Sita Devi", 0.90, "sample_rc.jpg", None, "Sita Devi"),
            "fuel": FieldReading("PETROL", 0.93, "sample_rc.jpg", rc_boxes["fuel"], "PETROL"),
            "maker_model": FieldReading("HYUNDAI I20 ASTA", 0.91, "sample_rc.jpg", None, "HYUNDAI I20 ASTA"),
            "registration_date": FieldReading("2018-03-15", 0.92, "sample_rc.jpg", None, "2018-03-15"),
            "odometer": FieldReading("41200", 0.90, "sample_odo.jpg", (112, 134, 248, 168), "41200 km"),
        }
        return {
            "name": "Mismatch synthetic case (MH12DE1433)",
            "fields": fields,
            "images": thumbs,
            "rc_is_screenshot": False,
            "slot_misfiled": False,
            "duplicate_of": "prev_insp_007",
            "geo_tag_present": True,
            "timestamp_present": True,
            "photo_flags": [],
            "plate_color_scheme": "WHITE",
            "registry_override": client.lookup(rc_num),
            "odometer_age_flag": None,
            "tips": {},
        }

    # "unclear" — blurry/missing odometer triggers "Not enough evidence" + targeted request
    rc_num = "TN09CD5678"
    plate_rgb, plate_bbox = _render_sample_plate_thumb(rc_num)
    rc_rgb, rc_boxes = _render_sample_rc_thumb(rc_num, "MD6DEMO0000022222", None, "PETROL")
    thumbs["plate"], thumbs["rc"] = plate_rgb, rc_rgb
    blurry_odo = cv2.GaussianBlur(thumbs["odometer"], (15, 15), 5.0)
    thumbs["odometer"] = blurry_odo
    fields = {
        "plate": FieldReading(rc_num, 0.89, "sample_plate.jpg", plate_bbox, rc_num),
        "rc_number": FieldReading(rc_num, 0.87, "sample_rc.jpg", rc_boxes["rc_number"], rc_num),
        "fuel": FieldReading("PETROL", 0.90, "sample_rc.jpg", rc_boxes["fuel"], "PETROL"),
        "odometer": FieldReading(None, 0.25, "sample_odo.jpg", None, None),
    }
    return {
        "name": "Unclear photo synthetic case (TN09CD5678)",
        "fields": fields,
        "images": thumbs,
        "rc_is_screenshot": False,
        "slot_misfiled": False,
        "duplicate_of": None,
        "geo_tag_present": False,
        "timestamp_present": False,
        "photo_flags": ["MISSING_GEOTAG_UNKNOWN", "MISSING_TIMESTAMP_UNKNOWN"],
        "plate_color_scheme": "WHITE",
        "registry_override": client.lookup(rc_num),
        "odometer_age_flag": None,
        "tips": {"odometer": quality_tips(["blurry"])},
    }


def evaluate_session_state(state: dict[str, Any]) -> tuple[EvidencePassport, dict[str, Any]]:
    """Run cross-examination on current UI state (always masks personal data in passport)."""
    fields: dict[str, FieldReading] = state["fields"]
    plate_r = fields.get("plate")
    rc_num_r = fields.get("rc_number")
    odo_r = fields.get("odometer")
    query_num = _score_value(plate_r) or _score_value(rc_num_r)

    reg = state.get("registry_override")
    if reg is None:
        reg = RegistryClient().lookup(query_num)

    rc_only = {k: v for k, v in fields.items() if k not in ("plate", "odometer")}
    return cross_examine(
        plate_reading=plate_r,
        plate_color_scheme=state.get("plate_color_scheme"),
        rc_fields=rc_only,
        rc_is_screenshot=bool(state.get("rc_is_screenshot")),
        registry=reg,
        odometer_reading=odo_r,
        odometer_age_flag=state.get("odometer_age_flag"),
        photo_flags=list(state.get("photo_flags") or []),
        geo_tag_present=bool(state.get("geo_tag_present")),
        timestamp_present=bool(state.get("timestamp_present")),
        duplicate_of=state.get("duplicate_of"),
        slot_misfiled=bool(state.get("slot_misfiled")),
        today=dt.date.today(),
        mask_pii=True,
    )


def build_downloadable_passport_json(passport: EvidencePassport, verification: dict[str, Any]) -> str:
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "app": "Saakshi — Vehicle Evidence Passport (masked)",
        "verdict": passport.verdict.value,
        "trust_score": passport.trust_score,
        "score_note": passport.score_note,
        "passport": passport.to_dict(),
        "verification_summary": verification,
    }
    return json.dumps(payload, indent=2)
