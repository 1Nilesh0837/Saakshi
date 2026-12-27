"""Track 1A: Indian Automatic Number Plate Recognition (ANPR).

Combines color/contour plate localization + optional YOLO plugin hook, perspective
rectification, HSRP IND-strip masking, EV/rental color handling, two-line OCR stitching,
and shared Indian plate grammar validation (saakshi/plates.py).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from saakshi.config import load_config
from saakshi.env import configure_runtime_env
from saakshi.plates import PlateParseResult, extract_plate_from_text, parse_plate
from saakshi.rc_reader import OcrLine, load_image_bgr, run_ocr


@dataclass(frozen=True)
class AnprResult:
    number: str | None
    raw_text: str | None
    plate_type: str | None  # STANDARD / BH_SERIES / TWO_LINE
    color_scheme: str | None  # WHITE / YELLOW / GREEN_EV / BLACK_RENTAL / UNKNOWN
    is_valid: bool
    state: str | None
    confidence: float
    bbox: tuple[int, int, int, int] | None
    method: str
    corrections_applied: int
    latency_ms: float
    error: str | None = None

    def to_section7_plate(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "confidence": round(float(self.confidence), 4),
            "bbox": list(self.bbox) if self.bbox is not None else None,
        }


def detect_plate_color(crop_bgr: np.ndarray) -> str:
    """Classify plate background color via median interior HSV (ignores borders & blue IND band)."""
    h, w = crop_bgr.shape[:2]
    if h < 10 or w < 20:
        return "UNKNOWN"
    interior = crop_bgr[int(h * 0.18):int(h * 0.82), int(w * 0.22):int(w * 0.90)]
    if interior.size == 0:
        return "UNKNOWN"
    hsv = cv2.cvtColor(interior, cv2.COLOR_BGR2HSV)
    h_med = float(np.median(hsv[:, :, 0]))
    s_med = float(np.median(hsv[:, :, 1]))
    v_med = float(np.median(hsv[:, :, 2]))
    if v_med < 75 and s_med < 120:
        return "BLACK_RENTAL"
    if 15 <= h_med <= 36 and s_med >= 75:
        return "YELLOW"
    if 38 <= h_med <= 90 and s_med >= 55:
        return "GREEN_EV"
    if s_med < 60 and v_med >= 120:
        return "WHITE"
    return "UNKNOWN"


def _mask_blue_ind_strip(crop_bgr: np.ndarray) -> np.ndarray:
    """Whiten out a blue HSRP left IND band so OCR does not fuse 'IND' into the plate number."""
    h, w = crop_bgr.shape[:2]
    if w < 80 or h < 20:
        return crop_bgr
    strip_w = max(1, int(w * 0.16))
    strip = crop_bgr[:, :strip_w]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (95, 70, 50), (135, 255, 255))
    if (blue_mask > 0).mean() > 0.35:
        out = crop_bgr.copy()
        out[:, :strip_w] = (240, 240, 240)
        return out
    return crop_bgr


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def rectify_plate(bgr: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 6) -> np.ndarray:
    """Crop plate bbox and apply 4-point perspective warp when a clean quad is detected."""
    H, W = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)
    crop = bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return crop

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop_area = crop.shape[0] * crop.shape[1]
    best_quad = None
    best_area = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.45 * crop_area or area <= best_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        if len(approx) == 4:
            best_quad = approx.reshape(4, 2).astype(np.float32)
            best_area = area

    if best_quad is None:
        return crop

    rect = _order_quad_points(best_quad)
    tl, tr, br, bl = rect
    tw = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    th = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if tw < 40 or th < 18:
        return crop
    dst = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(crop, M, (tw, th))


def _prepare_plate_for_ocr(crop_bgr: np.ndarray, color_scheme: str) -> np.ndarray:
    """Upscale small crops, mask HSRP IND band, and invert light-on-dark EV/rental plates."""
    out = _mask_blue_ind_strip(crop_bgr)
    if color_scheme in ("GREEN_EV", "BLACK_RENTAL"):
        out = cv2.bitwise_not(out)
    h, w = out.shape[:2]
    if h < 90:
        scale = min(3.0, 96.0 / max(1, h))
        out = cv2.resize(out, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    return out


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def _score_plate_candidate(bgr: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    crop = bgr[y:y + h, x:x + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    edge_density = float(np.mean(np.abs(grad_x) > 45))
    contrast = float(np.std(gray))
    color = detect_plate_color(crop)
    color_bonus = 0.25 if color in ("WHITE", "YELLOW", "GREEN_EV", "BLACK_RENTAL") else 0.0
    # Slight preference for plates nearer the lower-center vehicle bumper area.
    H, W = bgr.shape[:2]
    cx, cy = (x + w * 0.5) / W, (y + h * 0.5) / H
    pos_bonus = 0.15 if (0.2 <= cx <= 0.8 and 0.25 <= cy <= 0.92) else 0.0
    return edge_density * 2.0 + (contrast / 120.0) + color_bonus + pos_bonus


def _run_rec_only(bgr: np.ndarray) -> list[OcrLine]:
    from saakshi.rc_reader import get_ocr_engine

    ocr = get_ocr_engine()
    raw, _ = ocr(bgr, use_det=False, use_cls=False, use_rec=True)
    h, w = bgr.shape[:2]
    out: list[OcrLine] = []
    for item in raw or []:
        txt, sc = item[0], item[1]
        out.append(OcrLine(str(txt), float(sc), (0, 0, w, h)))
    return out


def _read_crop_fast(prep: np.ndarray, is_two_line_shape: bool, ocr_fn: Callable[[np.ndarray], list[OcrLine]] | None) -> list[OcrLine]:
    """Use rec-only (~15x faster than det+rec on CPU) for tight plate crops; fallback to det+rec."""
    if ocr_fn is not None:
        return ocr_fn(prep)
    if is_two_line_shape:
        h, w = prep.shape[:2]
        mid = h // 2
        top = _run_rec_only(prep[: int(h * 0.56), :])
        bot = _run_rec_only(prep[int(h * 0.44):, :])
        shifted_bot = [OcrLine(l.text, l.confidence, (0, mid, w, h)) for l in bot]
        if top and bot:
            return [OcrLine(top[0].text, top[0].confidence, (0, 0, w, mid))] + shifted_bot
        return run_ocr(prep)
    return _run_rec_only(prep)


def detect_plate_candidates(bgr: np.ndarray, max_candidates: int = 3) -> list[tuple[int, int, int, int]]:
    """Propose candidate plate bboxes via color segmentation + edge contours (handles 1- & 2-line)."""
    H, W = bgr.shape[:2]
    img_area = H * W
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    masks: list[np.ndarray] = []
    # 1. Color masks (white/silver, yellow commercial, green EV, black rental).
    masks.append(cv2.inRange(hsv, (0, 0, 150), (180, 65, 255)))
    masks.append(cv2.inRange(hsv, (14, 70, 90), (38, 255, 255)))
    masks.append(cv2.inRange(hsv, (38, 55, 45), (90, 255, 220)))
    masks.append(cv2.inRange(hsv, (0, 0, 0), (180, 110, 60)))
    # 2. Black rental plates contain yellow glyphs in a dark frame — dilate yellow text to form a solid plate box.
    yellow_txt = cv2.inRange(hsv, (14, 90, 90), (40, 255, 255))
    masks.append(cv2.dilate(yellow_txt, cv2.getStructuringElement(cv2.MORPH_RECT, (29, 13))))
    # 3. Edge-closed mask catches faded/shadowed plates regardless of hue.
    edges = cv2.Canny(cv2.bilateralFilter(gray, 7, 50, 50), 60, 180)
    masks.append(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))))

    scored: list[tuple[float, tuple[int, int, int, int]]] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    for m in masks:
        cleaned = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            if w < 65 or h < 22 or area < 0.008 * img_area or area > 0.35 * img_area:
                continue
            ar = w / max(1, h)
            # Single-line plates ~2.2-6.5, two-line plates ~1.15-2.3.
            if not (1.15 <= ar <= 6.5):
                continue
            # Reject extreme solidity outliers (e.g. hollow bumper frames spanning the whole car).
            solidity = cv2.contourArea(c) / max(1.0, area)
            if solidity < 0.45:
                continue
            scored.append((_score_plate_candidate(bgr, x, y, w, h), (x, y, x + w, y + h)))

    scored.sort(key=lambda item: -item[0])
    picked: list[tuple[int, int, int, int]] = []
    for _, box in scored:
        if all(_bbox_iou(box, prev) < 0.45 for prev in picked):
            picked.append(box)
            if len(picked) >= max_candidates:
                break
    return picked


def _stitch_ocr_lines(lines: list[OcrLine]) -> tuple[str | None, PlateParseResult | None, float, bool]:
    """Try single lines and adjacent top+bottom two-line pairs; return best valid Indian plate."""
    if not lines:
        return None, None, 0.0, False

    best_raw = " ".join(l.text for l in lines)
    best_parsed: PlateParseResult | None = None
    best_conf = 0.0
    best_two_line = False

    def _consider(text: str, conf: float, is_two: bool) -> None:
        nonlocal best_raw, best_parsed, best_conf, best_two_line
        parsed = extract_plate_from_text(text)
        if not parsed or not parsed.is_valid:
            # Also try strict direct parse for tight crops
            direct = parse_plate(text)
            parsed = direct if direct.is_valid else None
        if not parsed:
            return
        adj_conf = max(0.0, conf - 0.06 * parsed.corrections_applied)
        if best_parsed is None or (adj_conf, -parsed.corrections_applied) > (best_conf, -best_parsed.corrections_applied):
            best_raw = text
            best_parsed = parsed
            best_conf = adj_conf
            best_two_line = is_two

    # Combined reading order (handles both single-line split tokens and two-line crops).
    ordered = sorted(lines, key=lambda l: (l.bbox[1], l.bbox[0]))
    joined = " ".join(l.text for l in ordered)
    mean_conf = sum(l.confidence for l in ordered) / len(ordered)
    _consider(joined, mean_conf, is_two=len(ordered) >= 2 and (max(l.bbox[3] for l in ordered) - min(l.bbox[1] for l in ordered)) > 1.4 * ordered[0].height)

    for i, l in enumerate(ordered):
        _consider(l.text, l.confidence, is_two=False)
        for j in range(i + 1, min(i + 3, len(ordered))):
            nxt = ordered[j]
            dy = nxt.cy - l.cy
            # Stacked lines: similar horizontal range, modest vertical gap.
            if 0 < dy <= max(l.height, nxt.height) * 2.5 and abs(l.bbox[0] - nxt.bbox[0]) < max(l.width, nxt.width):
                _consider(f"{l.text} {nxt.text}", 0.5 * (l.confidence + nxt.confidence), is_two=True)

    return best_raw, best_parsed, best_conf, best_two_line


_YOLO_PT_CACHE: dict[str, Any] = {}
_YOLO_ONNX_CACHE: dict[str, Any] = {}


def _detect_yolo_onnx(bgr: np.ndarray, onnx_path: Path, conf_thresh: float = 0.25, iou_thresh: float = 0.45) -> list[tuple[int, int, int, int]]:
    """Run exported YOLOv8n plate ONNX model on CPU via onnxruntime (no PyTorch needed)."""
    import onnxruntime as ort

    key = str(onnx_path)
    if key not in _YOLO_ONNX_CACHE:
        _YOLO_ONNX_CACHE[key] = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
    sess = _YOLO_ONNX_CACHE[key]
    H, W = bgr.shape[:2]
    size = 640
    scale = min(size / max(1, W), size / max(1, H))
    nw, nh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]

    inp_name = sess.get_inputs()[0].name
    out = sess.run(None, {inp_name: blob})[0]  # (1, 4+nc, N)
    preds = out[0].T  # (N, 4+nc)
    if preds.shape[1] < 5:
        return []
    scores = preds[:, 4:].max(axis=1)
    keep = scores >= conf_thresh
    if not np.any(keep):
        return []
    preds = preds[keep]
    scores = scores[keep]
    boxes_xywh: list[list[float]] = []
    for cx, cy, bw, bh in preds[:, :4]:
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        boxes_xywh.append([float(x1), float(y1), float(bw / scale), float(bh / scale)])
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_thresh, iou_thresh)
    if len(idxs) == 0:
        return []
    results: list[tuple[int, int, int, int]] = []
    for i in np.array(idxs).flatten().tolist():
        x, y, w, h = boxes_xywh[i]
        results.append((max(0, int(x)), max(0, int(y)), min(W, int(x + w)), min(H, int(y + h))))
    return results


def _try_yolo_hook(bgr: np.ndarray, yolo_path: Path | None) -> list[tuple[int, int, int, int]]:
    """Use exported yolo_plate.onnx (CPU, no Torch) or yolo_plate.pt singleton if present."""
    if yolo_path is None:
        return []
    onnx_path = yolo_path.with_suffix(".onnx")
    if onnx_path.is_file():
        try:
            return _detect_yolo_onnx(bgr, onnx_path)
        except Exception:
            pass
    if not yolo_path.is_file():
        return []
    try:
        from ultralytics import YOLO
    except ImportError:
        return []
    key = str(yolo_path)
    if key not in _YOLO_PT_CACHE:
        _YOLO_PT_CACHE[key] = YOLO(key)
    res = _YOLO_PT_CACHE[key].predict(bgr, verbose=False)
    boxes: list[tuple[int, int, int, int]] = []
    for r in res:
        for b in r.boxes.xyxy.tolist():
            boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
    return boxes


def read_plate_bgr(
    bgr: np.ndarray,
    ocr_fn: Callable[[np.ndarray], list[OcrLine]] | None = None,
    yolo_path: Path | None = None,
) -> AnprResult:
    """Detect, rectify, OCR, and validate an Indian number plate from a BGR image."""
    t0 = time.perf_counter()
    runner = ocr_fn or run_ocr

    if bgr is None or bgr.size == 0 or float(np.std(bgr)) < 5.0:
        return AnprResult(None, None, None, None, False, None, 0.0, None, "skipped_blank", 0, round((time.perf_counter() - t0) * 1000, 1))

    # Mild low-light lift so dark vehicle photos localize cleanly via contour_color instead of slow fallback.
    if float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean()) < 70.0:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
        bgr = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    candidates = _try_yolo_hook(bgr, yolo_path)
    det_method = "yolo" if candidates else "contour_color"
    if not candidates:
        candidates = detect_plate_candidates(bgr)

    best_res: AnprResult | None = None
    best_raw_fallback: tuple[str | None, float, tuple[int, int, int, int] | None, str] = (None, 0.0, None, "UNKNOWN")

    for idx_c, box in enumerate(candidates):
        rectified = rectify_plate(bgr, box)
        if rectified.size == 0:
            continue
        color = detect_plate_color(rectified)
        prep = _prepare_plate_for_ocr(rectified, color)
        rh, rw = prep.shape[:2]
        is_two_shape = (rw / max(1, rh)) < 2.2
        lines = _read_crop_fast(prep, is_two_shape, ocr_fn)
        raw_txt, parsed, conf, is_two = _stitch_ocr_lines(lines)
        # Only pay det+rec fallback cost on the top-ranked candidate (keeps CPU p95 low).
        if (not parsed or not parsed.is_valid) and ocr_fn is None and idx_c == 0:
            alt = _mask_blue_ind_strip(rectified) if color in ("GREEN_EV", "BLACK_RENTAL") else prep
            lines = runner(alt)
            raw_txt, parsed, conf, is_two = _stitch_ocr_lines(lines)
        if not lines and color in ("GREEN_EV", "BLACK_RENTAL") and ocr_fn is not None:
            lines = ocr_fn(_mask_blue_ind_strip(rectified))
            raw_txt, parsed, conf, is_two = _stitch_ocr_lines(lines)
        if lines and conf > best_raw_fallback[1]:
            best_raw_fallback = (raw_txt, conf, box, color)
        if parsed and parsed.is_valid:
            ptype = "TWO_LINE" if is_two and parsed.plate_type == "STANDARD" else parsed.plate_type
            cand = AnprResult(
                number=parsed.normalized,
                raw_text=raw_txt,
                plate_type=ptype,
                color_scheme=color,
                is_valid=True,
                state=parsed.state,
                confidence=round(conf, 4),
                bbox=box,
                method=det_method,
                corrections_applied=parsed.corrections_applied,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            )
            if best_res is None or (cand.confidence, -cand.corrections_applied) > (best_res.confidence, -best_res.corrections_applied):
                best_res = cand
            if best_res.confidence >= 0.70 and best_res.corrections_applied == 0:
                return best_res

    if best_res is not None:
        return best_res

    # Fallback: full-frame OCR (catches tiny/low-contrast/oddly framed plates missed by contours).
    full_lines = runner(bgr)
    raw_txt, parsed, conf, is_two = _stitch_ocr_lines(full_lines)
    if parsed and parsed.is_valid:
        # Tight bbox from lines whose text actually contributed to raw_txt.
        raw_norm = raw_txt or ""
        matched = [l for l in full_lines if l.text.strip() and l.text.strip() in raw_norm] or full_lines
        fbox = (
            min(l.bbox[0] for l in matched),
            min(l.bbox[1] for l in matched),
            max(l.bbox[2] for l in matched),
            max(l.bbox[3] for l in matched),
        ) if matched else None
        ptype = "TWO_LINE" if is_two and parsed.plate_type == "STANDARD" else parsed.plate_type
        return AnprResult(
            number=parsed.normalized,
            raw_text=raw_txt,
            plate_type=ptype,
            color_scheme=detect_plate_color(bgr[fbox[1]:fbox[3], fbox[0]:fbox[2]]) if fbox else "UNKNOWN",
            is_valid=True,
            state=parsed.state,
            confidence=round(conf, 4),
            bbox=fbox,
            method="full_frame_ocr",
            corrections_applied=parsed.corrections_applied,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    fb_raw, fb_conf, fb_box, fb_col = best_raw_fallback
    return AnprResult(
        number=None,
        raw_text=fb_raw or raw_txt,
        plate_type=None,
        color_scheme=fb_col,
        is_valid=False,
        state=None,
        confidence=round(fb_conf, 4),
        bbox=fb_box,
        method="unverified_raw",
        corrections_applied=0,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


def read_plate_image(path: Path | str, ocr_fn: Callable[[np.ndarray], list[OcrLine]] | None = None) -> AnprResult:
    p = Path(path)
    cfg = load_config()
    models_cfg = Path(cfg["paths"].get("models_dir", "models"))
    models_dir = models_cfg if models_cfg.is_absolute() else (Path(__file__).resolve().parent.parent / models_cfg)
    yolo_path = models_dir / "yolo_plate.pt"
    try:
        bgr = load_image_bgr(p)
    except Exception as exc:
        return AnprResult(None, None, None, None, False, None, 0.0, None, "error", 0, 0.0, error=type(exc).__name__)
    return read_plate_bgr(bgr, ocr_fn=ocr_fn, yolo_path=yolo_path)


def run_synthetic_benchmark(per_type: int = 10, in_memory: bool = False) -> dict[str, Any]:
    """Generate and score a synthetic 7-plate-type benchmark using saakshi/evaluate.py."""
    from saakshi.evaluate import evaluate_predictions
    from saakshi.rc_reader import get_ocr_engine
    from saakshi.synthetic_plates import PLATE_TYPES, generate_benchmark_set, synthesize_scene

    if not in_memory:
        configure_runtime_env()
    cfg = load_config()
    get_ocr_engine(init_env=not in_memory)  # pre-warm outside timing

    preds: list[dict[str, Any]] = []
    golds: list[dict[str, Any]] = []
    latencies: list[float] = []
    methods: dict[str, int] = {}

    if in_memory:
        idx = 0
        for pt in PLATE_TYPES:
            for _ in range(per_type):
                idx += 1
                sid = f"syn_{idx:03d}"
                img, meta = synthesize_scene(pt, seed=1000 + idx * 17)
                res = read_plate_bgr(img)
                latencies.append(res.latency_ms)
                methods[res.method] = methods.get(res.method, 0) + 1
                golds.append({"inspection_id": sid, "plate": meta})
                preds.append({"inspection_id": sid, "plate": res.to_section7_plate()})
    else:
        data_root = Path(cfg["paths"]["data_dir"])
        syn_dir = data_root / "anpr_synthetic"
        meta_dir = data_root / "saakshi_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        golds = generate_benchmark_set(syn_dir, per_type=per_type)
        for item in golds:
            res = read_plate_image(syn_dir / item["file"])
            latencies.append(res.latency_ms)
            methods[res.method] = methods.get(res.method, 0) + 1
            preds.append({"inspection_id": item["inspection_id"], "plate": res.to_section7_plate()})

    metrics = evaluate_predictions(preds, golds)["plate"]
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else None
    summary = {
        "benchmark": "synthetic_7_plate_types_note_not_real_roadside",
        "in_memory": in_memory,
        "per_type": per_type,
        "metrics": metrics,
        "methods": methods,
        "latency_ms": {
            "median": round(statistics.median(latencies), 1) if latencies else None,
            "p95": round(p95, 1) if p95 is not None else None,
            "max": round(max(latencies), 1) if latencies else None,
        },
    }
    if not in_memory:
        meta_dir = Path(cfg["paths"]["data_dir"]) / "saakshi_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "phase4_anpr_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 1A Indian ANPR.")
    parser.add_argument("--image", type=Path, default=None, help="Run ANPR on one image.")
    parser.add_argument("--eval-synthetic", action="store_true", help="Generate and evaluate synthetic plates.")
    parser.add_argument("--per-type", type=int, default=10)
    parser.add_argument("--in-memory", action="store_true", help="Evaluate synthetic scenes without writing to disk.")
    args = parser.parse_args(argv)
    if args.eval_synthetic:
        print(json.dumps(run_synthetic_benchmark(per_type=args.per_type, in_memory=args.in_memory), indent=2))
        return 0
    if args.image is not None:
        res = read_plate_image(args.image)
        print(json.dumps(res.__dict__, indent=2))
        return 0
    parser.error("Provide --image or --eval-synthetic.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
