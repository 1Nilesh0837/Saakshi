"""Local, offline-only hand-labelling helper for Phase 2 validation ground truth.

Run locally (never expose publicly, never upload RC images):
    .\.venv\Scripts\streamlit.exe run tools/label_helper.py

Reads/writes strictly inside E:/Saakshi/data/saakshi_meta/.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import Image, ImageOps

from saakshi.config import load_config

st.set_page_config(page_title="Saakshi Local Labeller", layout="wide")
st.title("Saakshi — Local Validation Labeller (Offline Only)")
st.caption("Never upload these images or CSVs anywhere. All writes stay in E:/Saakshi/data/saakshi_meta/.")

cfg = load_config()
data_root = Path(cfg["paths"]["data_dir"])
ds_root = data_root / "Theme1 -Vehicle" / "dataset"
meta_dir = data_root / "saakshi_meta"

if not ds_root.is_dir() or not meta_dir.is_dir():
    st.error(f"Dataset or meta folder not found under {data_root}. Check that E: is mounted.")
    st.stop()

mode = st.radio("Dataset to label", ["RC (label_template_rc.csv)", "Odometer (label_template_odo.csv)"], horizontal=True)
csv_path = meta_dir / ("label_template_rc.csv" if mode.startswith("RC") else "label_template_odo.csv")
if not csv_path.is_file():
    st.error(f"Missing {csv_path}. Run `python -m saakshi.splits` first.")
    st.stop()


def _load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


fieldnames, rows = _load_csv(csv_path)
if mode.startswith("RC"):
    done_count = sum(1 for r in rows if r.get("rc_number") or r.get("doc_type"))
    edit_cols = [
        "doc_type", "state", "rc_number", "registration_date", "registration_validity",
        "chassis_number", "engine_number", "owner_name", "owner_serial", "fuel",
        "maker_model", "vehicle_class", "emission_norms", "financer", "address",
        "is_screenshot", "rotated_deg", "quality_notes",
    ]
    hints = {
        "doc_type": "SMART_CARD_FRONT / SMART_CARD_BACK / RC_BOOK / VAHAN_PRINTOUT / MOBILE_SCREENSHOT",
        "registration_date": "YYYY-MM-DD",
        "registration_validity": "YYYY-MM-DD",
        "is_screenshot": "true / false",
        "rotated_deg": "0 / 90 / 180 / 270",
    }
else:
    done_count = sum(1 for r in rows if r.get("slot") or r.get("reading_km"))
    edit_cols = ["slot", "reading_km", "meter_type", "geo_tag_present", "lat", "long", "timestamp", "notes"]
    hints = {
        "slot": "odometer / rc / damage / bonnet / dicky / inspector / other",
        "meter_type": "ANALOG / DIGITAL / HOUR_METER / UNKNOWN",
        "geo_tag_present": "true / false",
        "timestamp": "YYYY-MM-DDTHH:MM:SS",
    }

st.progress(done_count / max(1, len(rows)), text=f"Labelled {done_count} / {len(rows)} rows")
jump_unlabelled = st.checkbox("Jump to next unlabelled row", value=False)
if jump_unlabelled:
    unlabelled = [i for i, r in enumerate(rows) if not (r.get("rc_number") or r.get("doc_type") or r.get("slot") or r.get("reading_km"))]
    default_idx = unlabelled[0] if unlabelled else 0
else:
    default_idx = int(st.session_state.get(f"idx_{mode}", 0))

idx = int(st.number_input("Row index (0-based)", min_value=0, max_value=max(0, len(rows) - 1), value=min(default_idx, max(0, len(rows) - 1))))
st.session_state[f"idx_{mode}"] = idx
row = rows[idx]

col_img, col_form = st.columns([1.2, 1])
with col_img:
    img_path = ds_root / row["rel_path"]
    if img_path.is_file():
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            st.image(im, caption=f"{row['sample_id']} (display only — local)", width="stretch")
    else:
        st.error(f"Missing image: {img_path}")

with col_form:
    st.markdown(f"**Sample ID:** `{row['sample_id']}`")
    with st.form(key=f"form_{mode}_{idx}"):
        updated = {}
        for col in edit_cols:
            if col not in fieldnames:
                continue
            updated[col] = st.text_input(col, value=row.get(col, ""), placeholder=hints.get(col, ""))
        c1, c2 = st.columns(2)
        save_stay = c1.form_submit_button("Save row", width="stretch")
        save_next = c2.form_submit_button("Save & Next →", type="primary", width="stretch")
        if save_stay or save_next:
            for k, v in updated.items():
                rows[idx][k] = v.strip()
            _save_csv(csv_path, fieldnames, rows)
            st.success(f"Saved {row['sample_id']} to {csv_path.name}")
            if save_next and idx + 1 < len(rows):
                st.session_state[f"idx_{mode}"] = idx + 1
                st.rerun()
