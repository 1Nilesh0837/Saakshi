r"""Saakshi — Vehicle Evidence Checker Dashboard (Streamlit UI).

Run:
    .\.venv\Scripts\streamlit.exe run app.py
"""

from __future__ import annotations

import html
import math
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

from saakshi.anpr import read_plate_bgr
from saakshi.config import load_config
from saakshi.env import configure_runtime_env
from saakshi.integrity import DuplicateIndex
from saakshi.models import FieldReading, is_missing_value
from saakshi.odometer import read_odometer_image
from saakshi.rc_reader import read_rc_image
from saakshi.ui_helpers import (
    apply_user_edits,
    build_downloadable_passport_json,
    build_sample_case,
    draw_crop_highlight,
    evaluate_session_state,
    make_example_thumbnails,
    quality_tips,
    resolve_image_key,
    safe_decode_upload,
    step2_display_value,
)

# Pin caches/temp to E: and weights to D: when E: is mounted.
try:
    configure_runtime_env()
except OSError:
    pass

st.set_page_config(
    page_title="Saakshi — Vehicle Evidence Dashboard",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"

# Inline SVGs (100% offline, zero external images or fonts)
SVG_LOGO = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 3l7 3v5c0 5-3.5 8.5-7 10-3.5-1.5-7-5-7-10V6l7-3z"/>'
    '<circle cx="11.5" cy="11.5" r="3"/>'
    '<path d="M14 14l2.2 2.2"/></svg>'
)
SVG_PLATE = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="2" y="7" width="20" height="10" rx="2"/><path d="M6 7v10"/><path d="M9.5 12h8"/></svg>'
)
SVG_RC = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9h4"/><path d="M7 13h10"/><path d="M7 16h6"/></svg>'
)
SVG_ODO = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 13l4-4"/><circle cx="12" cy="13" r="1.5"/></svg>'
)
SVG_CAR = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 16l1.5-5h11L19 16"/><rect x="3" y="13" width="18" height="5" rx="2"/>'
    '<circle cx="7.5" cy="18" r="1.5"/><circle cx="16.5" cy="18" r="1.5"/></svg>'
)
SVG_LOCK = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>'
)
SVG_CAMERA = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M4 8h3l2-2h6l2 2h3a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2z"/>'
    '<circle cx="12" cy="14" r="3.5"/></svg>'
)
SVG_CHECK = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20 6L9 17l-5-5"/></svg>'
)
SVG_WARN = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>'
)
SVG_X = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9"/><path d="M15 9l-6 6"/><path d="M9 9l6 6"/></svg>'
)
SVG_Q = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.7 2.2c-.8.4-1.2 1-1.2 1.8"/><path d="M12 17h.01"/></svg>'
)

VERDICT_META: dict[str, tuple[str, str, str, str]] = {
    "Consistent": ("sx-verdict-consistent", "#047857", SVG_CHECK, "ok"),
    "Contradiction found": ("sx-verdict-contradiction", "#BE123C", SVG_WARN, "bad"),
    "Not enough evidence": ("sx-verdict-insufficient", "#B45309", SVG_Q, "warn"),
}

STEP_TITLES = {
    1: "Add Inspection Photos",
    2: "Review Extracted Details",
    3: "Vehicle Evidence Dashboard",
}

GAUGE_CIRCUMFERENCE = 2.0 * math.pi * 52.0  # 326.73


def _esc(val: Any) -> str:
    """Escape any extracted/dynamic string before inserting into HTML."""
    return html.escape("" if val is None else str(val), quote=True)


def _inject_css() -> None:
    if CSS_PATH.is_file():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _kpi_card_html(label: str, value: str, sub: str, tone: str = "brand") -> str:
    val_cls = f" {tone}" if tone in ("ok", "warn", "bad") else ""
    return (
        f'<div class="sx-kpi {_esc(tone)}">'
        f'<div class="sx-kpi-label">{_esc(label)}</div>'
        f'<div class="sx-kpi-val{val_cls}">{_esc(value)}</div>'
        f'<div class="sx-kpi-sub">{_esc(sub)}</div>'
        f'</div>'
    )


def _render_sidebar(step: int) -> None:
    case = st.session_state.get("case")
    with st.sidebar:
        st.markdown(
            f'<div class="sx-sb-brand">'
            f'<div class="sx-sb-logo">{SVG_LOGO}</div>'
            f'<div><div class="sx-sb-name">Saakshi</div>'
            f'<div class="sx-sb-role">Vehicle Evidence Checker</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sx-sb-label">Inspection Workflow</div>', unsafe_allow_html=True)
        for num, text in ((1, "Add photos"), (2, "Check details"), (3, "Evidence result")):
            cls = "active" if num == step else ("done" if num < step else "")
            badge = SVG_CHECK if num < step else str(num)
            st.markdown(
                f'<div class="sx-sb-step {cls}"><span class="sx-sb-num">{badge}</span><span>{_esc(text)}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sx-sb-label">Quick Demo Cases</div>', unsafe_allow_html=True)
        for key, lbl in (("clean", "Clean case"), ("mismatch", "Mismatch case"), ("unclear", "Unclear photo")):
            if st.button(lbl, key=f"sb_sample_{key}", width="stretch"):
                st.session_state["case"] = build_sample_case(key)
                st.session_state["step"] = 2
                st.rerun()

        st.markdown('<div class="sx-sb-label">Session Snapshot</div>', unsafe_allow_html=True)
        case_name = case["name"] if case else "No active case"
        n_imgs = len(case.get("images") or {}) if case else 0
        st.markdown(
            f'<div class="sx-sb-meta">'
            f'<div class="sx-sb-meta-row"><span class="sx-sb-meta-key">Case</span><span class="sx-sb-meta-val">{_esc(case_name)}</span></div>'
            f'<div class="sx-sb-meta-row"><span class="sx-sb-meta-key">Photos</span><span class="sx-sb-meta-val">{n_imgs} / 3 loaded</span></div>'
            f'<div class="sx-sb-meta-row"><span class="sx-sb-meta-key">Privacy</span><span class="sx-sb-meta-val">PII masked</span></div>'
            f'<div class="sx-sb-meta-row"><span class="sx-sb-meta-key">Registry</span><span class="sx-sb-meta-val">Mock / API</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if case is not None:
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            if st.button("Start new check", key="sb_reset", width="stretch"):
                st.session_state["case"] = None
                st.session_state["step"] = 1
                st.rerun()


def _render_topbar(step: int) -> None:
    page_title = STEP_TITLES.get(step, "Saakshi")
    st.markdown(
        f'<div class="sx-topbar">'
        f'<div class="sx-topbar-left">'
        f'<div class="sx-logo">{SVG_LOGO}</div>'
        f'<div><h1 class="sx-title">{_esc(page_title)}</h1>'
        f'<p class="sx-tagline">Don&#x27;t trust a photo. Trust evidence that agrees with itself.</p></div>'
        f'</div>'
        f'<div class="sx-topbar-pills">'
        f'<span class="sx-top-pill">Step {step} of 3</span>'
        f'<span class="sx-top-pill">{SVG_LOCK} PII Masked</span>'
        f'<span class="sx-top-pill">{SVG_CHECK} Offline Ready</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def _conf_badge_html(fr: FieldReading | None) -> str:
    if fr is None or is_missing_value(fr.value):
        return f'<span class="sx-pill sx-pill-neutral">{SVG_Q} Missing</span>'
    if fr.confidence is None:
        return '<span class="sx-pill sx-pill-neutral">No conf</span>'
    pct = f"{fr.confidence:.0%}"
    if fr.confidence >= 0.85:
        return f'<span class="sx-pill sx-pill-success">{SVG_CHECK} High · {_esc(pct)}</span>'
    if fr.confidence >= 0.65:
        return f'<span class="sx-pill sx-pill-warning">{SVG_WARN} Medium · {_esc(pct)}</span>'
    return f'<span class="sx-pill sx-pill-danger">{SVG_X} Low · {_esc(pct)}</span>'


def _save_temp_upload(data: bytes, filename: str, prefix: str) -> Path:
    """Persist raw uploaded bytes with original suffix so real phone EXIF GPS/DateTime are preserved."""
    tmp_dir = Path("E:/Saakshi/tmp") if Path("E:/").is_dir() else Path(tempfile.gettempdir())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        ext = ".jpg"
    out = tmp_dir / f"saakshi_ui_{prefix}{ext}"
    out.write_bytes(data)
    return out


def _init_state() -> None:
    st.session_state.setdefault("step", 1)
    st.session_state.setdefault("case", None)
    st.session_state.setdefault("dup_index", DuplicateIndex())
    st.session_state.setdefault("check_counter", 0)


def _read_uploaded_bytes(label: str, key: str, use_camera: bool) -> tuple[bytes | None, str | None]:
    if use_camera:
        pic = st.camera_input(f"Take photo: {label}", key=f"cam_{key}", label_visibility="collapsed")
        if pic is not None:
            return pic.getvalue(), f"{key}_camera.jpg"
        return None, None
    up = st.file_uploader(
        f"Upload photo: {label}",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key=f"up_{key}",
        label_visibility="collapsed",
    )
    if up is not None:
        return up.getvalue(), up.name
    return None, None


def _render_progress_box(container: Any, steps_state: list[tuple[str, str]]) -> None:
    rows = []
    for state, label in steps_state:
        if state == "done":
            icon = SVG_CHECK
        elif state == "running":
            icon = '<span class="sx-spinner" aria-hidden="true"></span>'
        else:
            icon = '<span style="width:14px;display:inline-block;text-align:center;">•</span>'
        rows.append(f'<div class="sx-prog-item {_esc(state)}">{icon}<span>{_esc(label)}</span></div>')
    container.markdown(f'<div class="sx-progress-list">{"".join(rows)}</div>', unsafe_allow_html=True)


def _process_uploads(
    plate_file: tuple[bytes | None, str | None],
    rc_file: tuple[bytes | None, str | None],
    odo_file: tuple[bytes | None, str | None],
    progress_box: Any | None = None,
) -> dict[str, Any] | None:
    fields: dict[str, FieldReading] = {}
    images_rgb: dict[str, np.ndarray] = {}
    tips: dict[str, list[str]] = {}
    photo_flags: list[str] = []
    plate_color: str | None = None
    rc_is_shot = False
    slot_misfiled = False
    dup_of: str | None = None
    geo_ok = False
    ts_ok = False
    age_flag: str | None = None
    dup_idx: DuplicateIndex = st.session_state["dup_index"]
    had_any = False

    tasks: list[tuple[str, str]] = []
    if plate_file[0] is not None and plate_file[1] is not None:
        tasks.append(("plate", "Detecting & reading front number plate"))
    if rc_file[0] is not None and rc_file[1] is not None:
        tasks.append(("rc", "Reading RC document fields"))
    if odo_file[0] is not None and odo_file[1] is not None:
        tasks.append(("odo", "Reading odometer, geo-tag & photo checks"))
    if not tasks:
        return None
    states = {k: "pending" for k, _ in tasks}

    def _update(active_key: str, status: str) -> None:
        states[active_key] = status
        if progress_box is not None:
            _render_progress_box(progress_box, [(states[k], lbl) for k, lbl in tasks])

    # 1. Plate
    if plate_file[0] is not None and plate_file[1] is not None:
        had_any = True
        _update("plate", "running")
        bgr, warns, err = safe_decode_upload(plate_file[0], plate_file[1])
        if err:
            tips["plate"] = [err]
        elif bgr is not None:
            images_rgb["plate"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if warns:
                tips["plate"] = quality_tips(warns)
            models_cfg = Path(load_config()["paths"].get("models_dir", "models"))
            models_dir = models_cfg if models_cfg.is_absolute() else (Path(__file__).resolve().parent / models_cfg)
            res = read_plate_bgr(bgr, yolo_path=models_dir / "yolo_plate.pt")
            plate_color = res.color_scheme
            fields["plate"] = FieldReading(res.number, res.confidence, "plate_upload", res.bbox, res.raw_text)
        _update("plate", "done")

    # 2. RC Document
    if rc_file[0] is not None and rc_file[1] is not None:
        had_any = True
        _update("rc", "running")
        bgr, warns, err = safe_decode_upload(rc_file[0], rc_file[1])
        if err:
            tips["rc"] = [err]
        elif bgr is not None:
            images_rgb["rc"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if warns:
                tips["rc"] = quality_tips(warns)
            tmp_rc = _save_temp_upload(rc_file[0], rc_file[1], "rc")
            try:
                res_rc = read_rc_image(tmp_rc, source_label="rc_upload")
                rc_is_shot = res_rc.is_screenshot
                fields.update(res_rc.fields)
            finally:
                tmp_rc.unlink(missing_ok=True)
        _update("rc", "done")

    # 3. Odometer
    if odo_file[0] is not None and odo_file[1] is not None:
        had_any = True
        _update("odo", "running")
        bgr, warns, err = safe_decode_upload(odo_file[0], odo_file[1])
        if err:
            tips["odometer"] = [err]
        elif bgr is not None:
            images_rgb["odometer"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if warns:
                tips["odometer"] = quality_tips(warns)
            tmp_odo = _save_temp_upload(odo_file[0], odo_file[1], "odo")
            try:
                st.session_state["check_counter"] += 1
                odo_id = f"insp_{st.session_state['check_counter']:03d}_odo"
                reg_dt = fields["registration_date"].value if "registration_date" in fields else None
                res_odo = read_odometer_image(
                    tmp_odo,
                    dup_index=dup_idx,
                    sample_id=odo_id,
                    register_in_index=True,
                    registration_date_iso=reg_dt,
                )
                fields["odometer"] = FieldReading(
                    str(res_odo.reading_km) if res_odo.reading_km is not None else None,
                    res_odo.confidence,
                    "odometer_upload",
                    res_odo.crop_box,
                    res_odo.raw_text,
                )
                age_flag = res_odo.age_review_flag
                if res_odo.integrity is not None:
                    geo_ok = res_odo.integrity.geo_time.geo_tag_present
                    ts_ok = bool(res_odo.integrity.geo_time.timestamp)
                    photo_flags.extend(res_odo.integrity.flags)
                    dup_of = res_odo.integrity.duplicate.duplicate_of
                    slot_misfiled = res_odo.integrity.slot.slot != "odometer"
            finally:
                tmp_odo.unlink(missing_ok=True)
        _update("odo", "done")

    if not had_any:
        return None
    return {
        "name": "Uploaded inspection",
        "fields": fields,
        "images": images_rgb,
        "rc_is_screenshot": rc_is_shot,
        "slot_misfiled": slot_misfiled,
        "duplicate_of": dup_of,
        "geo_tag_present": geo_ok,
        "timestamp_present": ts_ok,
        "photo_flags": photo_flags,
        "plate_color_scheme": plate_color,
        "registry_override": None,
        "odometer_age_flag": age_flag,
        "tips": tips,
    }


def _render_step_1() -> None:
    st.markdown(
        '<div class="sx-kpi-grid">'
        + _kpi_card_html("Plate Formats", "7 Types", "Standard, BH, 2-line, EV", "brand")
        + _kpi_card_html("RC Extraction", "13 Fields", "Smart card, book & VAHAN", "brand")
        + _kpi_card_html("Plate Detector", "YOLOv8n", "ONNX Runtime CPU", "ok")
        + _kpi_card_html("Privacy Mode", "Masked", "Owner, chassis & engine", "ok")
        + '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sx-section-title">Quick Demo Cases (synthetic data — zero real personal info)</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    sample_cards = [
        (s1, "clean", "sx-accent-clean", "sx-pill-success", SVG_CHECK, "Clean case", "All witnesses agree cleanly.", "Try clean"),
        (s2, "mismatch", "sx-accent-mismatch", "sx-pill-danger", SVG_WARN, "Mismatch case", "Engine differs & photo reused.", "Try mismatch"),
        (s3, "unclear", "sx-accent-unclear", "sx-pill-warning", SVG_Q, "Unclear photo", "Blurry odometer asks for retake.", "Try unclear"),
    ]
    for col, key, accent_cls, pill_cls, icon, title, desc, btn_label in sample_cards:
        with col:
            with st.container(border=True):
                st.markdown(
                    f'<div class="sx-marker {accent_cls}"></div>'
                    f'<div class="sx-sample-head">'
                    f'<span class="sx-pill {pill_cls}" style="padding:0.35rem;flex:0 0 auto;">{icon}</span>'
                    f'<div><div class="sx-sample-title">{_esc(title)}</div>'
                    f'<div class="sx-sample-desc">{_esc(desc)}</div></div></div>',
                    unsafe_allow_html=True,
                )
                if st.button(btn_label, key=f"sample_{key}", width="stretch"):
                    st.session_state["case"] = build_sample_case(key)
                    st.session_state["step"] = 2
                    st.rerun()

    st.markdown('<div class="sx-section-title" style="margin-top:0.85rem;">Upload Inspection Evidence</div>', unsafe_allow_html=True)
    examples = make_example_thumbnails()
    u1, u2, u3 = st.columns(3)
    slots = [
        (u1, "plate", "Front Number Plate", "Daylight, straight on, full plate visible.", SVG_PLATE),
        (u2, "rc", "RC Card / Book (Front)", "Flat, sharp, no sleeve glare.", SVG_RC),
        (u3, "odometer", "Dashboard Odometer", "Ignition ON, total km (not trip).", SVG_ODO),
    ]
    use_cam = st.toggle("Use phone camera instead of file upload", value=False)
    plate_f = rc_f = odo_f = (None, None)
    for col, slot_key, title, tip, icon in slots:
        with col:
            with st.container(border=True):
                head_slot = st.empty()
                img_slot = st.empty()
                got = _read_uploaded_bytes(title, slot_key, use_cam)
                preview_rgb = None
                warns: list[str] = []
                err: str | None = None
                if got[0] is not None:
                    bgr, warns, err = safe_decode_upload(got[0], got[1] or f"{slot_key}.jpg")
                    if bgr is not None and err is None:
                        preview_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                added = preview_rgb is not None and err is None
                marker = '<div class="sx-marker sx-accent-added"></div>' if added else ""
                badge = f'<span class="sx-pill sx-pill-success">{SVG_CHECK} Added</span>' if added else ""
                head_slot.markdown(
                    f'{marker}<div class="sx-card-head">'
                    f'<div class="sx-card-head-left">'
                    f'<span class="sx-icon-tile">{icon}</span>'
                    f'<div><div class="sx-card-title">{_esc(title)}</div>'
                    f'<div class="sx-card-sub">{_esc(tip)}</div></div></div>{badge}</div>',
                    unsafe_allow_html=True,
                )
                with img_slot:
                    if preview_rgb is not None:
                        st.image(preview_rgb, caption="Your preview", width="stretch")
                    else:
                        st.image(examples[slot_key], caption="Good example", width="stretch")
                if err:
                    st.markdown(f'<div class="sx-tip sx-tip-danger">{SVG_X}<span>{_esc(err)}</span></div>', unsafe_allow_html=True)
                elif warns:
                    for t in quality_tips(warns):
                        st.markdown(f'<div class="sx-tip sx-tip-warning">{SVG_WARN}<span>{_esc(t)}</span></div>', unsafe_allow_html=True)
                if slot_key == "plate":
                    plate_f = got
                elif slot_key == "rc":
                    rc_f = got
                else:
                    odo_f = got

    progress_slot = st.empty()
    _, c_cta = st.columns([2, 1.4])
    with c_cta:
        if st.button("Read photos & continue →", type="primary", width="stretch"):
            try:
                parsed = _process_uploads(plate_f, rc_f, odo_f, progress_box=progress_slot)
            except Exception:
                progress_slot.empty()
                st.markdown(
                    f'<div class="sx-tip sx-tip-danger">{SVG_X}<span>Something went wrong while reading the photos. Please retake them as clear JPG or PNG images and try again.</span></div>',
                    unsafe_allow_html=True,
                )
                return
            if parsed is None:
                st.markdown(
                    f'<div class="sx-tip sx-tip-warning">{SVG_WARN}<span>Add at least one photo above — or tap one of the quick demo cards.</span></div>',
                    unsafe_allow_html=True,
                )
                return
            st.session_state["case"] = parsed
            st.session_state["step"] = 2
            st.rerun()


def _render_field_input(
    key: str,
    label: str,
    fields: dict[str, FieldReading],
    case_name: str,
    sensitive_keys: set[str],
    edited_inputs: dict[str, str],
) -> None:
    fr = fields.get(key)
    edited_pill = ' <span class="sx-pill sx-pill-warning">Edited by user</span>' if (fr and fr.edited_by_user) else ""
    st.markdown(
        f'<div class="sx-field-row">'
        f'<span class="sx-field-label">{_esc(label)}</span>'
        f'<span>{_conf_badge_html(fr)}{edited_pill}</span></div>',
        unsafe_allow_html=True,
    )
    shown_val = step2_display_value(key, fr, sensitive_keys)
    if key in sensitive_keys:
        st.text_input(label, value=shown_val, disabled=True, key=f"mask_{key}_{case_name}", label_visibility="collapsed")
        return
    edited_inputs[key] = st.text_input(label, value=shown_val, key=f"edit_{key}_{case_name}", label_visibility="collapsed")


def _render_step_2() -> None:
    case = st.session_state.get("case")
    if not case:
        st.session_state["step"] = 1
        st.rerun()
        return

    fields: dict[str, FieldReading] = case["fields"]
    review_keys = ("plate", "rc_number", "maker_model", "fuel", "registration_date", "owner_name", "chassis_number", "engine_number", "odometer")
    present_fields = [fields[k] for k in review_keys if k in fields and not is_missing_value(fields[k].value)]
    confs = [fr.confidence for fr in present_fields if fr.confidence is not None]
    avg_conf = f"{(sum(confs) / len(confs)):.0%}" if confs else "—"
    low_or_miss = len(review_keys) - sum(1 for fr in present_fields if (fr.confidence or 0.0) >= 0.65)
    sensitive_keys = set(load_config()["privacy"]["sensitive_fields"])

    st.markdown(
        '<div class="sx-kpi-grid">'
        + _kpi_card_html("Fields Read", f"{len(present_fields)} / {len(review_keys)}", "Extracted from uploaded photos", "brand")
        + _kpi_card_html("Avg Confidence", avg_conf, "Across readable fields", "ok" if confs and (sum(confs) / len(confs)) >= 0.8 else "warn")
        + _kpi_card_html("Low / Missing", str(low_or_miss), "Below 65% or unreadable", "ok" if low_or_miss == 0 else "warn")
        + _kpi_card_html("Masked IDs", "3 Locked", "Owner, chassis & engine", "ok")
        + '</div>',
        unsafe_allow_html=True,
    )

    for slot, slot_tips in (case.get("tips") or {}).items():
        for t in slot_tips:
            st.markdown(
                f'<div class="sx-tip sx-tip-warning">{SVG_WARN}<span><strong>{_esc(slot.title())}:</strong> {_esc(t)}</span></div>',
                unsafe_allow_html=True,
            )

    edited_inputs: dict[str, str] = {}
    left, right = st.columns([1.15, 1.0])

    with left:
        with st.container(border=True):
            st.markdown(
                f'<div class="sx-group-head">'
                f'<span class="sx-icon-tile">{SVG_CAR}</span>'
                f'<div><div class="sx-card-title">Vehicle</div>'
                f'<div class="sx-card-sub">Edits are flagged; score always uses original readings</div></div></div>',
                unsafe_allow_html=True,
            )
            for key, label in (
                ("plate", "Number plate (vehicle photo)"),
                ("rc_number", "RC number (RC document)"),
                ("maker_model", "Maker / model"),
                ("fuel", "Fuel type"),
                ("registration_date", "Registration date (YYYY-MM-DD)"),
            ):
                _render_field_input(key, label, fields, case["name"], sensitive_keys, edited_inputs)

    with right:
        with st.container(border=True):
            st.markdown(
                f'<div class="sx-group-head">'
                f'<span class="sx-icon-tile">{SVG_LOCK}</span>'
                f'<div><div class="sx-card-title">Owner & IDs (masked)</div>'
                f'<div class="sx-card-sub">Hidden for privacy — locked read-only</div></div></div>',
                unsafe_allow_html=True,
            )
            for key, label in (
                ("owner_name", "Owner name"),
                ("chassis_number", "Chassis number"),
                ("engine_number", "Engine number"),
            ):
                _render_field_input(key, label, fields, case["name"], sensitive_keys, edited_inputs)

        with st.container(border=True):
            st.markdown(
                f'<div class="sx-group-head">'
                f'<span class="sx-icon-tile">{SVG_ODO}</span>'
                f'<div><div class="sx-card-title">Odometer</div>'
                f'<div class="sx-card-sub">Total distance read from dashboard</div></div></div>',
                unsafe_allow_html=True,
            )
            _render_field_input("odometer", "Odometer reading (km)", fields, case["name"], sensitive_keys, edited_inputs)

    images_rgb: dict[str, np.ndarray] = case.get("images") or {}
    if images_rgb:
        with st.container(border=True):
            st.markdown(
                f'<div class="sx-group-head">'
                f'<span class="sx-icon-tile">{SVG_CAMERA}</span>'
                f'<div><div class="sx-card-title">Loaded Photo Previews</div>'
                f'<div class="sx-card-sub">Evidence images queued for cross-examination</div></div></div>',
                unsafe_allow_html=True,
            )
            p_cols = st.columns(3)
            for pcol, (ikey, ititle) in zip(p_cols, (("plate", "Plate"), ("rc", "RC Card"), ("odometer", "Odometer"))):
                with pcol:
                    if ikey in images_rgb:
                        st.image(images_rgb[ikey], caption=ititle, width="stretch")

    col_back, col_next = st.columns([1, 2])
    if col_back.button("← Back", width="stretch"):
        st.session_state["step"] = 1
        st.rerun()
    if col_next.button("Cross-examine & show result →", type="primary", width="stretch"):
        case["fields"] = apply_user_edits(fields, edited_inputs)
        st.session_state["case"] = case
        st.session_state["step"] = 3
        st.rerun()


def _render_verdict_banner(verdict_val: str, score: int | None, score_note: str) -> None:
    cls, color, icon, _ = VERDICT_META[verdict_val]
    is_provisional = verdict_val == "Not enough evidence"
    disp_score = 0 if score is None else max(0, min(100, int(score)))
    offset = GAUGE_CIRCUMFERENCE * (1.0 - disp_score / 100.0)
    score_txt = "—" if score is None else str(disp_score)
    prov_pill = f'<div class="sx-provisional-tag">{SVG_WARN} Provisional — missing inputs</div>' if is_provisional else ""
    gauge_sub = '<span class="sx-gauge-sub">Provisional</span>' if is_provisional else ""
    st.markdown(
        f'<div class="sx-verdict {cls}">'
        f'<div class="sx-verdict-copy">'
        f'<div class="sx-verdict-label">{icon}<span>{_esc(verdict_val)}</span></div>'
        f'{prov_pill}'
        f'<div class="sx-verdict-note">{_esc(score_note)}</div>'
        f'</div>'
        f'<div class="sx-gauge-wrap" style="--sx-offset:{offset:.2f};" aria-label="Trust score {_esc(score_txt)} out of 100">'
        f'<svg class="sx-gauge-svg" viewBox="0 0 124 124" aria-hidden="true">'
        f'<circle class="sx-gauge-track" cx="62" cy="62" r="52"/>'
        f'<circle class="sx-gauge-arc" cx="62" cy="62" r="52" style="stroke:{color};"/>'
        f'</svg>'
        f'<div class="sx-gauge-center">'
        f'<span class="sx-gauge-score">{_esc(score_txt)}</span>'
        f'<span class="sx-gauge-denom">of 100</span>{gauge_sub}'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )


def _render_witness_matrix(case: dict[str, Any], passport: Any, ver: dict[str, Any]) -> None:
    fields: dict[str, FieldReading] = passport.fields
    missing = set(passport.missing_inputs)
    flags = set(ver.get("flags") or [])

    def _status_pill(kind: str, text: str) -> str:
        if kind == "ok":
            return f'<span class="sx-pill sx-pill-success">{SVG_CHECK} {_esc(text)}</span>'
        if kind == "bad":
            return f'<span class="sx-pill sx-pill-danger">{SVG_X} {_esc(text)}</span>'
        if kind == "warn":
            return f'<span class="sx-pill sx-pill-warning">{SVG_WARN} {_esc(text)}</span>'
        return f'<span class="sx-pill sx-pill-neutral">{SVG_Q} {_esc(text)}</span>'

    def _conf(k: str) -> str:
        fr = fields.get(k)
        return f"{fr.confidence:.0%}" if (fr and not is_missing_value(fr.value) and fr.confidence is not None) else "—"

    rows = [
        ("Number plate", _status_pill("bad", "Conflict") if "PLATE_RC_MISMATCH" in flags else (_status_pill("warn", "Missing") if "plate" in missing else _status_pill("ok", "Read")), _conf("plate")),
        ("RC document", _status_pill("bad", "ID differs") if ("CHASSIS_NUMBER_MISMATCH" in flags or "ENGINE_NUMBER_MISMATCH" in flags) else (_status_pill("warn", "Missing") if "rc" in missing else _status_pill("ok", "Read")), _conf("rc_number")),
        ("Registry API", _status_pill("ok", ver["api_status"]) if ver["api_status"] == "OK" else _status_pill("warn", ver["api_status"]), "—"),
        ("Odometer", _status_pill("warn", "Missing / unclear") if "odometer" in missing else (_status_pill("warn", "Review") if ("LOW_ODOMETER_FOR_AGE_REVIEW" in flags or "MISFILED_PHOTO" in flags) else _status_pill("ok", "Plausible")), _conf("odometer")),
        ("Geo-tag / Time", _status_pill("ok", "Present") if (case.get("geo_tag_present") and case.get("timestamp_present")) else _status_pill("neutral", "Unknown"), "—"),
    ]
    body = "".join(f"<tr><td><strong>{_esc(w)}</strong></td><td>{st_html}</td><td>{_esc(c)}</td></tr>" for w, st_html, c in rows)
    st.markdown(
        '<div class="sx-table-wrap">'
        '<div class="sx-card-title" style="margin-bottom:0.45rem;">Witness Matrix</div>'
        '<table class="sx-table">'
        '<thead><tr><th>Witness</th><th>Status</th><th>Conf</th></tr></thead>'
        f'<tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def _render_step_3() -> None:
    case = st.session_state.get("case")
    if not case:
        st.session_state["step"] = 1
        st.rerun()
        return

    try:
        passport, ver = evaluate_session_state(case)
    except Exception:
        st.markdown(
            f'<div class="sx-tip sx-tip-danger">{SVG_X}<span>Could not finish verification right now. Please go back and check your inputs.</span></div>',
            unsafe_allow_html=True,
        )
        return

    v_val = passport.verdict.value
    _, _, _, v_tone = VERDICT_META[v_val]
    is_prov = v_val == "Not enough evidence"
    score_kpi = "—" if passport.trust_score is None else f"{passport.trust_score}/100"
    score_sub = "Provisional — missing inputs" if is_prov else "Rule-based (not probability)"
    n_flags = len(ver.get("flags") or [])
    n_present = 4 - len(passport.missing_inputs)

    st.markdown(
        '<div class="sx-kpi-grid">'
        + _kpi_card_html("Verdict", v_val, "Human review advisory", v_tone)
        + _kpi_card_html("Trust Score", score_kpi, score_sub, v_tone)
        + _kpi_card_html("Review Flags", str(n_flags), "Zero warnings" if n_flags == 0 else "See breakdown below", "ok" if n_flags == 0 else ("bad" if v_tone == "bad" else "warn"))
        + _kpi_card_html("Key Witnesses", f"{n_present} / 4", "Plate, RC, Registry, Odo", "ok" if n_present == 4 else "warn")
        + '</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.2, 1.0])

    with left:
        _render_verdict_banner(v_val, passport.trust_score, passport.score_note)

        if passport.next_photo is not None:
            np_req = passport.next_photo
            st.markdown(
                f'<div class="sx-challenge">'
                f'<div class="sx-challenge-top">'
                f'<span class="sx-challenge-title">{SVG_CAMERA}<span>One more photo needed</span></span>'
                f'<span class="sx-code-badge">CODE: {_esc(np_req.code)}</span>'
                f'</div>'
                f'<div class="sx-challenge-body"><strong>Why:</strong> {_esc(np_req.reason)}<br/>{_esc(np_req.instruction)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        _render_witness_matrix(case, passport, ver)

    with right:
        st.markdown('<div class="sx-section-title" style="margin-top:0;">Top Evidence Highlights</div>', unsafe_allow_html=True)
        if v_val == "Consistent":
            top_findings = sorted(passport.findings, key=lambda f: -f.delta)[:3]
        else:
            top_findings = sorted(passport.findings, key=lambda f: f.delta)[:3]

        if not top_findings:
            st.markdown(
                f'<div class="sx-tip sx-tip-info">{SVG_Q}<span>Not enough readable inputs to run cross-checks yet.</span></div>',
                unsafe_allow_html=True,
            )

        images_rgb: dict[str, np.ndarray] = case.get("images") or {}
        for f in top_findings:
            sign = "+" if f.delta > 0 else ""
            if f.severity == "high":
                p_cls, p_icon, p_txt = "sx-pill-danger", SVG_WARN, "High"
            elif f.severity == "medium":
                p_cls, p_icon, p_txt = "sx-pill-warning", SVG_WARN, "Review"
            else:
                p_cls, p_icon, p_txt = ("sx-pill-success", SVG_CHECK, "Verified") if f.delta > 0 else ("sx-pill-neutral", SVG_Q, "Note")
            with st.container(border=True):
                st.markdown(
                    f'<div class="sx-ev-head">'
                    f'<span class="sx-ev-title">{_esc(f.label)}</span>'
                    f'<span class="sx-pill {p_cls}">{p_icon} {_esc(p_txt)} · {_esc(sign)}{_esc(f.delta)}</span>'
                    f'</div>'
                    f'<div class="sx-ev-msg">{_esc(f.message)}</div>',
                    unsafe_allow_html=True,
                )
                src_key = resolve_image_key(f.source_image)
                if src_key in images_rgb and f.crop_box:
                    bgr = cv2.cvtColor(images_rgb[src_key], cv2.COLOR_RGB2BGR)
                    col_bgr = (60, 18, 190) if f.delta < 0 else (87, 120, 4)
                    st.image(draw_crop_highlight(bgr, f.crop_box, color_bgr=col_bgr, label=f.label), width="stretch")

    with st.expander("Full score breakdown & masked witness details", expanded=False):
        st.write(f"**Registry API status:** `{ver['api_status']}`")
        if passport.missing_inputs:
            st.write(f"**Missing / unclear inputs:** {', '.join(passport.missing_inputs)}")
        if ver["flags"]:
            st.write(f"**Flags (for human review):** {', '.join(ver['flags'])}")
        st.markdown("**Masked extracted fields**")
        for k, fr in passport.fields.items():
            ed = " *(edited by user)*" if fr.edited_by_user else ""
            conf = f"{fr.confidence:.0%}" if fr.confidence is not None else "—"
            val_txt = "(missing)" if is_missing_value(fr.value) else f"`{fr.value}`"
            st.write(f"- `{k}`: {val_txt} · conf {conf} · source `{fr.source_image}`{ed}")
        st.markdown("**All rule adjustments** *(clamped to 0–100)*")
        st.write(f"- `Base score: {load_config()['trust_score']['base_score']}`")
        for f in passport.findings:
            sign = "+" if f.delta > 0 else ""
            st.write(f"- `{sign}{f.delta}` **{f.label}** — {f.message}")

    report_json = build_downloadable_passport_json(passport, ver)
    a1, a2, a3 = st.columns([1.4, 1, 1])
    with a1:
        st.download_button(
            "Download masked JSON passport",
            data=report_json,
            file_name="saakshi_evidence_passport_masked.json",
            mime="application/json",
            width="stretch",
        )
    with a2:
        if st.button("← Edit details", width="stretch"):
            st.session_state["step"] = 2
            st.rerun()
    with a3:
        if st.button("Start new check", width="stretch"):
            st.session_state["case"] = None
            st.session_state["step"] = 1
            st.rerun()


def main() -> None:
    _inject_css()
    _init_state()
    step = int(st.session_state["step"])
    if st.session_state.get("_last_step") != step:
        st.session_state["_last_step"] = step
        nonce = f"{step}_{id(st.session_state.get('case'))}"
        st.components.v1.html(
            f"<!-- {nonce} --><script>window.parent.document.querySelector('section.stMain, main')?.scrollTo(0,0);</script>",
            height=0,
        )
    _render_sidebar(step)
    _render_topbar(step)
    if step == 1:
        _render_step_1()
    elif step == 2:
        _render_step_2()
    else:
        _render_step_3()


if __name__ == "__main__":
    main()
