"""One-command batch inference producing inspection JSON output.

Usage:
    python -m saakshi.predict --input-dir "E:/Saakshi/data/Theme1 -Vehicle/dataset/RCTest" --out outputs/predictions.json

Prints aggregate summary only (no personal data or raw filenames).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from saakshi.config import load_config
from saakshi.env import configure_runtime_env
from saakshi.evaluate import validate_predictions_schema
from saakshi.integrity import DuplicateIndex, analyze_photo_integrity
from saakshi.rc_reader import OcrLine, _resize_for_ocr, load_image_bgr, read_rc_image, run_ocr

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _build_record_for_rc_image(
    path: Path,
    dup_index: DuplicateIndex,
    ocr_fn: Callable[[Any], list[OcrLine]] | None = None,
) -> tuple[dict[str, Any], float, list[str]]:
    t0 = time.perf_counter()
    inspection_id = path.stem

    rc_res = read_rc_image(path, ocr_fn=ocr_fn, source_label=inspection_id, allow_rotation_retry=True)

    # Run integrity checks using EXIF + OCR lines (when readable) and duplicate index.
    flags: list[str] = ["MISSING_PLATE_PHOTO", "MISSING_ODOMETER_PHOTO"]
    photo_checks: dict[str, Any] = {
        "geo_tag_present": False,
        "lat": None,
        "long": None,
        "timestamp": None,
        "is_screenshot": rc_res.is_screenshot,
        "duplicate_of": None,
    }
    if rc_res.error is None:
        try:
            bgr = load_image_bgr(path)
            lines: list[OcrLine] = []
            # Feed extracted text markers cheaply without a second OCR pass unless needed for overlay/slot.
            for k, fr in rc_res.fields.items():
                if fr.raw_value and fr.crop_box:
                    lines.append(OcrLine(fr.raw_value, fr.confidence or 0.5, fr.crop_box))
            if rc_res.is_screenshot:
                lines.append(OcrLine("mParivahan", 0.9, (0, 0, 10, 10)))
            integ = analyze_photo_integrity(
                path,
                bgr,
                lines,
                dup_index=dup_index,
                sample_id=inspection_id,
                register_in_index=True,
            )
            photo_checks = integ.to_section7_photo_checks()
            # Keep screenshot marker if RC classifier already spotted it.
            photo_checks["is_screenshot"] = bool(photo_checks["is_screenshot"] or rc_res.is_screenshot)
            if integ.duplicate.duplicate_of is not None:
                flags.append(f"REUSED_PHOTO:{integ.duplicate.match_type}")
            if photo_checks["is_screenshot"]:
                flags.append("SCREENSHOT_DETECTED")
            for f in integ.geo_time.flags:
                if f in ("INVALID_COORDINATES", "FUTURE_TIMESTAMP", "IMPLAUSIBLE_OLD_TIMESTAMP", "BLANK_GEOTAG_OVERLAY"):
                    flags.append(f)
        except Exception:
            flags.append("PHOTO_CHECK_ERROR")
    else:
        flags.append("UNREADABLE_IMAGE")

    for w in rc_res.quality.warnings:
        flags.append(f"QUALITY_{w.upper()}")

    if "rc_number" not in rc_res.fields:
        flags.append("RC_NUMBER_NOT_READ")

    rc_block = rc_res.to_section7_rc()
    notes = [
        "RC image only: exterior number plate and odometer photos were not provided in this input.",
        "Registry verification pending Phase 7 (mock/configured RC Details API).",
        "Warnings are for human review only, never proof of fraud.",
    ]
    if rc_res.quality.warnings:
        notes.append(f"Image quality warnings: {', '.join(rc_res.quality.warnings)}.")

    record: dict[str, Any] = {
        "inspection_id": inspection_id,
        "plate": {"number": None, "confidence": 0.0, "bbox": None},
        "rc": rc_block,
        "odometer": {"reading_km": None, "confidence": 0.0, "type": "UNKNOWN"},
        "photo_checks": photo_checks,
        "verification": {
            "api_status": "NOT_RUN",
            "mismatches": [],
            "flags": sorted(set(flags)),
            "trust_score": None,
            "explanation": " ".join(notes),
        },
    }
    return record, round((time.perf_counter() - t0) * 1000, 1), rc_res.quality.warnings


def predict_folder(
    input_dir: Path,
    out_path: Path,
    limit: int | None = None,
    ocr_fn: Callable[[Any], list[OcrLine]] | None = None,
    init_env: bool = True,
) -> dict[str, Any]:
    """Run one-command inference on all images in input_dir and save validated Section 7 JSON."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if init_env and ocr_fn is None:
        from saakshi.rc_reader import get_ocr_engine

        configure_runtime_env()
        get_ocr_engine()
    elif ocr_fn is None:
        from saakshi.rc_reader import get_ocr_engine

        get_ocr_engine(init_env=False)

    paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if limit is not None:
        paths = paths[:limit]

    dup_idx = DuplicateIndex()
    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    doc_types: Counter[str] = Counter()
    states: Counter[str] = Counter()
    field_hits: Counter[str] = Counter()
    quality_warns: Counter[str] = Counter()
    geo_present = ts_present = screenshots = dups = 0

    for i, p in enumerate(paths, start=1):
        rec, ms, warns = _build_record_for_rc_image(p, dup_idx, ocr_fn=ocr_fn)
        records.append(rec)
        latencies.append(ms)
        doc_types[rec["rc"]["doc_type"]] += 1
        states[rec["rc"]["state"]] += 1
        for k in rec["rc"]["fields"]:
            field_hits[k] += 1
        for w in warns:
            quality_warns[w] += 1
        pc = rec["photo_checks"]
        if pc["geo_tag_present"]:
            geo_present += 1
        if pc["timestamp"]:
            ts_present += 1
        if pc["is_screenshot"]:
            screenshots += 1
        if pc["duplicate_of"] is not None:
            dups += 1
        print(
            f"  [{i}/{len(paths)}] doc={rec['rc']['doc_type']:17s} rc={'Y' if 'rc_number' in rec['rc']['fields'] else 'N'} "
            f"fields={len(rec['rc']['fields']):2d} geo={'Y' if pc['geo_tag_present'] else 'N'} ts={'Y' if pc['timestamp'] else 'N'} {ms:.0f}ms",
            flush=True,
        )

    schema_errors = validate_predictions_schema(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    n = len(records)
    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else None
    summary = {
        "n_records": n,
        "output_path": str(out_path),
        "schema_ok": len(schema_errors) == 0,
        "schema_error_count": len(schema_errors),
        "doc_types": dict(doc_types.most_common()),
        "states_distinct": len(states),
        "states_top10": dict(states.most_common(10)),
        "field_fill_rate": {k: round(v / n, 3) for k, v in sorted(field_hits.items())} if n else {},
        "geo_tag_present_count": geo_present,
        "timestamp_present_count": ts_present,
        "screenshot_count": screenshots,
        "duplicate_count": dups,
        "quality_warnings": dict(quality_warns.most_common()),
        "latency_ms": {
            "median": round(statistics.median(latencies), 1) if latencies else None,
            "p95": round(p95, 1) if p95 is not None else None,
            "max": round(max(latencies), 1) if latencies else None,
        },
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    default_in = Path(cfg["paths"]["data_dir"]) / "Theme1 -Vehicle" / "dataset" / "RCTest"
    default_out = Path(cfg["paths"].get("outputs_dir", "outputs")) / "predictions.json"

    parser = argparse.ArgumentParser(description="Generate inspection predictions JSON.")
    parser.add_argument("--input-dir", type=Path, default=default_in)
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    summary = predict_folder(args.input_dir, args.out, limit=args.limit)
    print(json.dumps(summary, indent=2))
    return 0 if summary["schema_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
