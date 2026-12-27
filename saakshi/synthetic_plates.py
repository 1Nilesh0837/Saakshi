"""Synthetic Indian number plate scene generator (for Track 1A testing & benchmarking).

Covers STANDARD, BH_SERIES, TWO_LINE, HSRP, COMMERCIAL_YELLOW, EV_GREEN, RENTAL_BLACK
with realistic perspective tilt, blur, shadow/glare, noise, and distractor shapes.
All generated files go to E:/Saakshi/data/anpr_synthetic/ (never inside git).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from saakshi.plates import STATE_CODES

PLATE_TYPES = (
    "STANDARD",
    "BH_SERIES",
    "TWO_LINE",
    "HSRP",
    "COMMERCIAL_YELLOW",
    "EV_GREEN",
    "RENTAL_BLACK",
)

# Valid Indian series letters omit I/O in BH series and commonly in modern series.
_SERIES_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
_BH_SERIES_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
_COMMON_STATES = ["KA", "MH", "DL", "TN", "GJ", "UP", "RJ", "TS", "KL", "WB", "HR", "MP", "AP", "PB", "BR", "OD"]

# BGR (background, text, border)
_COLORS = {
    "STANDARD": ((242, 244, 245), (18, 20, 22), (40, 42, 45)),
    "BH_SERIES": ((242, 244, 245), (18, 20, 22), (40, 42, 45)),
    "TWO_LINE": ((242, 244, 245), (18, 20, 22), (40, 42, 45)),
    "HSRP": ((242, 244, 245), (18, 20, 22), (35, 35, 38)),
    "COMMERCIAL_YELLOW": ((25, 205, 245), (18, 18, 20), (35, 35, 35)),
    "EV_GREEN": ((55, 145, 30), (245, 248, 245), (225, 230, 225)),
    "RENTAL_BLACK": ((24, 26, 28), (30, 210, 250), (190, 190, 190)),
}


def random_plate_text(plate_type: str, rng: random.Random) -> tuple[str, list[str]]:
    """Return (normalized_number, render_lines) for a given Indian plate type."""
    if plate_type == "BH_SERIES":
        yr = f"{rng.randint(21, 26):02d}"
        num = f"{rng.randint(1, 9999):04d}"
        ser = "".join(rng.choice(_BH_SERIES_CHARS) for _ in range(2))
        return f"{yr}BH{num}{ser}", [f"{yr} BH {num} {ser}"]

    st = rng.choice(_COMMON_STATES)
    assert st in STATE_CODES
    rto = f"{rng.randint(1, 99):02d}"
    ser = "".join(rng.choice(_SERIES_CHARS) for _ in range(rng.choice([1, 2])))
    num = f"{rng.randint(100, 9999):04d}"
    full = f"{st}{rto}{ser}{num}"
    if plate_type == "TWO_LINE":
        return full, [f"{st} {rto}", f"{ser} {num}"]
    return full, [f"{st} {rto} {ser} {num}"]


def render_plate_patch(plate_type: str, lines: list[str], rng: random.Random) -> np.ndarray:
    bg, fg, border = _COLORS[plate_type]
    is_two_line = len(lines) == 2
    pw, ph = (240, 148) if is_two_line else (390, 92)
    patch = np.full((ph, pw, 3), bg, dtype=np.uint8)
    cv2.rectangle(patch, (3, 3), (pw - 4, ph - 4), border, 3)

    x_offset = 18
    if plate_type in ("HSRP", "BH_SERIES", "EV_GREEN", "COMMERCIAL_YELLOW", "STANDARD") and not is_two_line:
        # Draw blue IND strip on HSRP and ~50% of modern plates.
        if plate_type == "HSRP" or rng.random() < 0.5:
            band_w = 40
            cv2.rectangle(patch, (5, 5), (5 + band_w, ph - 6), (175, 55, 20), -1)
            cv2.putText(patch, "IND", (9, ph - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.circle(patch, (25, 24), 7, (230, 210, 150), 1, cv2.LINE_AA)
            x_offset = band_w + 16

    font = rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX])
    if is_two_line:
        for i, line in enumerate(lines):
            scale = 1.42
            thick = 4
            (tw, th), _ = cv2.getTextSize(line, font, scale, thick)
            tx = max(12, (pw - tw) // 2)
            ty = 60 if i == 0 else 124
            cv2.putText(patch, line, (tx, ty), font, scale, fg, thick, cv2.LINE_AA)
    else:
        text = lines[0]
        avail_w = pw - x_offset - 16
        scale = 1.25
        thick = 3
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        if tw > avail_w:
            scale *= avail_w / tw
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        tx = x_offset + max(0, (avail_w - tw) // 2)
        ty = (ph + th) // 2
        cv2.putText(patch, text, (tx, ty), font, scale, fg, thick, cv2.LINE_AA)

    # Rivet bolts on HSRP plates.
    if plate_type == "HSRP":
        cv2.circle(patch, (75, 16), 3, (110, 110, 110), -1)
        cv2.circle(patch, (pw - 30, 16), 3, (110, 110, 110), -1)
    return patch


def synthesize_scene(
    plate_type: str,
    seed: int,
    scene_size: tuple[int, int] = (720, 480),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create a synthetic vehicle-rear/bumper scene with ground-truth bbox and number."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    W, H = scene_size

    # Muted asphalt/bumper background gradient with vehicle body slab.
    base_val = rng.randint(55, 115)
    scene = np.full((H, W, 3), base_val, dtype=np.uint8)
    body_color = (rng.randint(35, 175), rng.randint(35, 175), rng.randint(35, 175))
    cv2.rectangle(scene, (60, 40), (W - 60, H - 70), body_color, -1)
    # Tail lights as realistic distractors (red rectangles).
    cv2.rectangle(scene, (75, 90), (150, 155), (25, 25, 195), -1)
    cv2.rectangle(scene, (W - 150, 90), (W - 75, 155), (25, 25, 195), -1)
    # Bumper seam lines.
    cv2.line(scene, (60, H - 150), (W - 60, H - 150), (30, 30, 30), 3)

    gt_num, lines = random_plate_text(plate_type, rng)
    patch = render_plate_patch(plate_type, lines, rng)
    ph, pw = patch.shape[:2]

    # Mild random scale and perspective tilt (up to ~7% corner jitter).
    scale = rng.uniform(0.68, 1.08)
    tw, th = int(pw * scale), int(ph * scale)
    margin_x = max(12, min(70, W // 6))
    cx_lo, cx_hi = min(W // 2, W // 2 - margin_x), max(W // 2, W // 2 + margin_x)
    cx = rng.randint(cx_lo, cx_hi)
    cy_lo = min(H // 2, th // 2 + 12)
    cy_hi = max(cy_lo, H - th // 2 - max(12, min(80, H // 8)))
    cy = rng.randint(cy_lo, cy_hi)
    x1, y1 = max(20, cx - tw // 2), max(20, cy - th // 2)
    x2, y2 = min(W - 20, x1 + tw), min(H - 20, y1 + th)
    tw, th = x2 - x1, y2 - y1

    jitter = int(min(tw, th) * 0.06)
    src_pts = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst_pts = np.float32([
        [x1 + rng.randint(-jitter, jitter), y1 + rng.randint(-jitter, jitter)],
        [x2 + rng.randint(-jitter, jitter), y1 + rng.randint(-jitter, jitter)],
        [x2 + rng.randint(-jitter, jitter), y2 + rng.randint(-jitter, jitter)],
        [x1 + rng.randint(-jitter, jitter), y2 + rng.randint(-jitter, jitter)],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(patch, M, (W, H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, dtype=np.uint8), M, (W, H))
    scene[mask > 127] = warped[mask > 127]

    # Realistic capture degradations: mild shadow/glare, Gaussian noise, occasional slight blur.
    if rng.random() < 0.45:
        gx, gy = rng.randint(x1, x2), rng.randint(y1, y2)
        overlay = scene.copy()
        cv2.circle(overlay, (gx, gy), rng.randint(35, 70), (250, 250, 250), -1)
        scene = cv2.addWeighted(overlay, rng.uniform(0.08, 0.22), scene, 1.0 - 0.15, 0)
    if rng.random() < 0.35:
        k = rng.choice([3])
        scene = cv2.GaussianBlur(scene, (k, k), 0.7)
    noise = np_rng.normal(0, rng.uniform(2.0, 7.0), scene.shape)
    scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    bx1 = int(max(0, dst_pts[:, 0].min()))
    by1 = int(max(0, dst_pts[:, 1].min()))
    bx2 = int(min(W, dst_pts[:, 0].max()))
    by2 = int(min(H, dst_pts[:, 1].max()))

    meta = {
        "plate_type": plate_type,
        "number": gt_num,
        "bbox": [bx1, by1, bx2, by2],
    }
    return scene, meta


def generate_benchmark_set(out_dir: Path, per_type: int = 20, base_seed: int = 1000) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    idx = 0
    for pt in PLATE_TYPES:
        for j in range(per_type):
            idx += 1
            sid = f"syn_{idx:03d}"
            img, meta = synthesize_scene(pt, seed=base_seed + idx * 17)
            img_path = out_dir / f"{sid}.jpg"
            cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            records.append({"inspection_id": sid, "file": img_path.name, "plate": meta})
    (out_dir / "ground_truth.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records
