"""Evaluation metrics and inspection JSON schema validation.

Built before models (Phase 2). Reports aggregate metrics without printing raw PII values.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

KEY_RC_FIELDS = [
    "rc_number",
    "registration_date",
    "registration_validity",
    "chassis_number",
    "engine_number",
    "owner_name",
    "owner_serial",
    "fuel",
    "maker_model",
    "vehicle_class",
    "emission_norms",
    "financer",
    "address",
]

STRICT_ALNUM_FIELDS = {"rc_number", "chassis_number", "engine_number"}

REQUIRED_SCHEMA_SECTIONS: dict[str, set[str]] = {
    "plate": {"number", "confidence", "bbox"},
    "rc": {"doc_type", "state", "fields", "field_confidence"},
    "odometer": {"reading_km", "confidence", "type"},
    "photo_checks": {"geo_tag_present", "lat", "long", "timestamp", "is_screenshot", "duplicate_of"},
    "verification": {"api_status", "mismatches", "flags", "trust_score", "explanation"},
}


def normalize_id(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def normalize_field(field_name: str, value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.upper() == "UNKNOWN":
        return ""
    if field_name in STRICT_ALNUM_FIELDS:
        return normalize_id(text)
    return re.sub(r"\s+", " ", text).upper()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def bbox_iou(box_a: list[float] | None, box_b: list[float] | None) -> float | None:
    if not box_a or not box_b or len(box_a) != 4 or len(box_b) != 4:
        return None
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if (tp + fp + fn) else None)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def _binary_f1(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    tp = sum(1 for p, g in pairs if p and g)
    fp = sum(1 for p, g in pairs if p and not g)
    fn = sum(1 for p, g in pairs if not p and g)
    return _prf(tp, fp, fn)


def validate_predictions_schema(records: list[dict[str, Any]]) -> list[str]:
    """Check prediction JSON records match the expected inspection schema."""
    errors: list[str] = []
    if not isinstance(records, list):
        return ["Predictions root must be a JSON list of inspection objects."]
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append(f"record[{idx}]: expected object")
            continue
        if "inspection_id" not in rec or not str(rec["inspection_id"]).strip():
            errors.append(f"record[{idx}]: missing non-empty inspection_id")
        for section, required_keys in REQUIRED_SCHEMA_SECTIONS.items():
            obj = rec.get(section)
            if not isinstance(obj, dict):
                errors.append(f"record[{idx}]: missing object '{section}'")
                continue
            missing = sorted(required_keys - set(obj.keys()))
            if missing:
                errors.append(f"record[{idx}].{section}: missing keys {missing}")
    return errors


def evaluate_predictions(
    preds: list[dict[str, Any]],
    golds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score predictions against gold labels by inspection_id (no PII emitted)."""
    pred_map = {str(r["inspection_id"]): r for r in preds}
    gold_map = {str(r["inspection_id"]): r for r in golds}

    # --- Track 1A: Plates ---
    plate_exact = 0
    plate_n = 0
    plate_edits = 0
    plate_chars = 0
    iou_hits = 0
    iou_n = 0
    by_plate_type: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "exact": 0, "edits": 0, "chars": 0})

    # --- Track 1B: RC fields + doc_type/state ---
    field_counts: dict[str, dict[str, int]] = {f: {"tp": 0, "fp": 0, "fn": 0} for f in KEY_RC_FIELDS}
    doc_type_ok = doc_type_n = 0
    state_ok = state_n = 0

    # --- Track 1D: Odometer ---
    odo_n = odo_exact = odo_tol1 = odo_pred_n = 0
    odo_abs_err = 0.0
    meter_type_ok = meter_type_n = 0

    # --- Track 1E: Photo integrity ---
    slot_ok = slot_n = 0
    misfile_pairs: list[tuple[bool, bool]] = []
    geo_pairs: list[tuple[bool, bool]] = []
    screen_pairs: list[tuple[bool, bool]] = []
    dup_pairs: list[tuple[bool, bool]] = []

    missing_pred_ids = 0
    for iid, g in gold_map.items():
        p = pred_map.get(iid)
        if p is None:
            missing_pred_ids += 1
            p = {}

        # Plate
        g_plate = g.get("plate") or {}
        p_plate = p.get("plate") or {}
        if g_plate.get("number"):
            g_num = normalize_id(g_plate["number"])
            p_num = normalize_id(p_plate.get("number"))
            ed = levenshtein(p_num, g_num)
            is_ex = int(p_num == g_num)
            ptype = str(g_plate.get("plate_type") or "UNKNOWN").upper()
            plate_n += 1
            plate_exact += is_ex
            plate_edits += ed
            plate_chars += len(g_num)
            by_plate_type[ptype]["n"] += 1
            by_plate_type[ptype]["exact"] += is_ex
            by_plate_type[ptype]["edits"] += ed
            by_plate_type[ptype]["chars"] += len(g_num)
        if g_plate.get("bbox"):
            iou_n += 1
            iou = bbox_iou(p_plate.get("bbox"), g_plate.get("bbox"))
            if iou is not None and iou >= 0.5:
                iou_hits += 1

        # RC
        g_rc = g.get("rc") or {}
        p_rc = p.get("rc") or {}
        if g_rc.get("doc_type"):
            doc_type_n += 1
            if str(p_rc.get("doc_type") or "").strip().upper() == str(g_rc["doc_type"]).strip().upper():
                doc_type_ok += 1
        if g_rc.get("state"):
            state_n += 1
            if str(p_rc.get("state") or "").strip().upper() == str(g_rc["state"]).strip().upper():
                state_ok += 1
        g_fields = g_rc.get("fields") or {}
        p_fields = p_rc.get("fields") or {}
        if g_fields or p_fields:
            for fname in KEY_RC_FIELDS:
                if fname not in g_fields and fname not in p_fields:
                    continue
                gv = normalize_field(fname, g_fields.get(fname))
                pv = normalize_field(fname, p_fields.get(fname))
                if not gv and not pv:
                    continue
                if gv and pv:
                    if gv == pv:
                        field_counts[fname]["tp"] += 1
                    else:
                        field_counts[fname]["fp"] += 1
                        field_counts[fname]["fn"] += 1
                elif pv and not gv:
                    field_counts[fname]["fp"] += 1
                else:
                    field_counts[fname]["fn"] += 1

        # Odometer
        g_odo = g.get("odometer") or {}
        p_odo = p.get("odometer") or {}
        if g_odo.get("reading_km") is not None:
            g_km = float(g_odo["reading_km"])
            p_km = p_odo.get("reading_km")
            odo_n += 1
            if p_km is not None:
                p_km_f = float(p_km)
                odo_pred_n += 1
                err = abs(p_km_f - g_km)
                odo_abs_err += err
                if round(p_km_f) == round(g_km):
                    odo_exact += 1
                if err <= 0.01 * max(abs(g_km), 1.0):
                    odo_tol1 += 1
        if g_odo.get("type"):
            meter_type_n += 1
            if str(p_odo.get("type") or "").strip().upper() == str(g_odo["type"]).strip().upper():
                meter_type_ok += 1

        # Photo checks
        g_pc = g.get("photo_checks") or {}
        p_pc = p.get("photo_checks") or {}
        if g_pc.get("slot"):
            g_slot = str(g_pc["slot"]).strip().lower()
            p_slot = str(p_pc.get("slot") or "").strip().lower()
            slot_n += 1
            if p_slot == g_slot:
                slot_ok += 1
            misfile_pairs.append((bool(p_slot and p_slot != "odometer"), g_slot != "odometer"))
        if "geo_tag_present" in g_pc and g_pc["geo_tag_present"] is not None:
            geo_pairs.append((bool(p_pc.get("geo_tag_present")), bool(g_pc["geo_tag_present"])))
        if "is_screenshot" in g_pc and g_pc["is_screenshot"] is not None:
            screen_pairs.append((bool(p_pc.get("is_screenshot")), bool(g_pc["is_screenshot"])))
        if "duplicate_of" in g_pc:
            dup_pairs.append((bool(p_pc.get("duplicate_of")), bool(g_pc["duplicate_of"])))

    rc_per_field = {
        fname: _prf(c["tp"], c["fp"], c["fn"])
        for fname, c in field_counts.items()
        if (c["tp"] + c["fp"] + c["fn"]) > 0
    }
    f1_vals = [m["f1"] for m in rc_per_field.values() if m["f1"] is not None]
    plate_type_metrics = {
        pt: {
            "n": s["n"],
            "exact_match": round(s["exact"] / s["n"], 4),
            "char_accuracy": round(max(0.0, 1.0 - s["edits"] / s["chars"]), 4) if s["chars"] else None,
        }
        for pt, s in sorted(by_plate_type.items())
    }

    return {
        "n_gold": len(gold_map),
        "missing_pred_ids": missing_pred_ids,
        "plate": {
            "n": plate_n,
            "exact_match": round(plate_exact / plate_n, 4) if plate_n else None,
            "char_accuracy": round(max(0.0, 1.0 - plate_edits / plate_chars), 4) if plate_chars else None,
            "bbox_iou50_n": iou_n,
            "bbox_iou50_rate": round(iou_hits / iou_n, 4) if iou_n else None,
            "by_type": plate_type_metrics,
        },
        "rc": {
            "doc_type_n": doc_type_n,
            "doc_type_accuracy": round(doc_type_ok / doc_type_n, 4) if doc_type_n else None,
            "state_n": state_n,
            "state_accuracy": round(state_ok / state_n, 4) if state_n else None,
            "macro_f1": round(sum(f1_vals) / len(f1_vals), 4) if f1_vals else None,
            "per_field": rc_per_field,
        },
        "odometer": {
            "n": odo_n,
            "coverage": round(odo_pred_n / odo_n, 4) if odo_n else None,
            "exact_match": round(odo_exact / odo_n, 4) if odo_n else None,
            "within_1pct": round(odo_tol1 / odo_n, 4) if odo_n else None,
            "mae_km_on_predicted": round(odo_abs_err / odo_pred_n, 2) if odo_pred_n else None,
            "meter_type_accuracy": round(meter_type_ok / meter_type_n, 4) if meter_type_n else None,
        },
        "photo_checks": {
            "slot_n": slot_n,
            "slot_accuracy": round(slot_ok / slot_n, 4) if slot_n else None,
            "misfile": _binary_f1(misfile_pairs) if misfile_pairs else None,
            "geo_tag_present": _binary_f1(geo_pairs) if geo_pairs else None,
            "is_screenshot": _binary_f1(screen_pairs) if screen_pairs else None,
            "duplicate": _binary_f1(dup_pairs) if dup_pairs else None,
        },
    }


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Saakshi predictions against gold JSON labels.")
    parser.add_argument("--pred", type=Path, required=True, help="Predictions JSON file.")
    parser.add_argument("--gold", type=Path, default=None, help="Gold labels JSON file (omit for schema check only).")
    parser.add_argument("--check-schema", action="store_true", help="Validate output JSON schema.")
    args = parser.parse_args(argv)

    preds = _load_json_list(args.pred)
    result: dict[str, Any] = {}
    exit_code = 0
    if args.check_schema:
        errs = validate_predictions_schema(preds)
        result["schema_ok"] = len(errs) == 0
        result["schema_errors"] = errs[:20]
        if errs:
            exit_code = 1
    if args.gold is not None:
        golds = _load_json_list(args.gold)
        result["metrics"] = evaluate_predictions(preds, golds)
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
