r"""Score filled local ground-truth CSVs against Saakshi predictions (zero PII printed).

Usage:
    .\.venv\Scripts\python.exe -m saakshi.score_labels --run-rc --run-odo
    .\.venv\Scripts\python.exe -m saakshi.score_labels   # re-scores existing saved preds
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from saakshi.config import load_config
from saakshi.env import configure_runtime_env
from saakshi.evaluate import KEY_RC_FIELDS, evaluate_predictions


def _parse_bool(val: str | None) -> bool | None:
    if val is None or not val.strip():
        return None
    low = val.strip().lower()
    if low in ("true", "1", "yes", "y"):
        return True
    if low in ("false", "0", "no", "n"):
        return False
    return None


def load_rc_golds(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    golds: list[dict[str, Any]] = []
    for r in csv.DictReader(csv_path.open(encoding="utf-8")):
        fields = {k: r[k].strip() for k in KEY_RC_FIELDS if (r.get(k) or "").strip()}
        doc_type = (r.get("doc_type") or "").strip() or None
        state = (r.get("state") or "").strip() or None
        is_shot = _parse_bool(r.get("is_screenshot"))
        if not fields and not doc_type and not state and is_shot is None:
            continue
        rec: dict[str, Any] = {
            "inspection_id": r["sample_id"],
            "rc": {"doc_type": doc_type, "state": state, "fields": fields},
        }
        if is_shot is not None:
            rec["photo_checks"] = {"is_screenshot": is_shot}
        golds.append(rec)
    return golds


def load_odo_golds(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    golds: list[dict[str, Any]] = []
    for r in csv.DictReader(csv_path.open(encoding="utf-8")):
        slot = (r.get("slot") or "").strip() or None
        raw_km = (r.get("reading_km") or "").strip()
        km = int(float(raw_km.replace(",", ""))) if raw_km else None
        mtype = (r.get("meter_type") or "").strip() or None
        geo = _parse_bool(r.get("geo_tag_present"))
        if slot is None and km is None and mtype is None and geo is None:
            continue
        golds.append(
            {
                "inspection_id": r["sample_id"],
                "odometer": {"reading_km": km, "type": mtype},
                "photo_checks": {"slot": slot, "geo_tag_present": geo},
            }
        )
    return golds


def score_filled_labels(run_rc: bool = False, run_odo: bool = False) -> dict[str, Any]:
    configure_runtime_env()
    cfg = load_config()
    data_root = Path(cfg["paths"]["data_dir"])
    ds_root = data_root / "Theme1 -Vehicle" / "dataset"
    meta_dir = data_root / "saakshi_meta"
    manifest = {r["sample_id"]: r for r in csv.DictReader((meta_dir / "manifest.csv").open(encoding="utf-8"))}

    report: dict[str, Any] = {}

    # 1. RC labels
    rc_golds = load_rc_golds(meta_dir / "label_template_rc.csv")
    if rc_golds:
        rc_pred_path = meta_dir / "phase3_val_preds.json"
        if run_rc or not rc_pred_path.is_file():
            from saakshi.rc_reader import get_ocr_engine, read_rc_image

            get_ocr_engine()
            preds = []
            for g in rc_golds:
                sid = g["inspection_id"]
                res = read_rc_image(ds_root / manifest[sid]["rel_path"], source_label=sid)
                preds.append(
                    {
                        "inspection_id": sid,
                        "rc": res.to_section7_rc(),
                        "photo_checks": {"is_screenshot": res.is_screenshot},
                    }
                )
            (meta_dir / "rc_labelled_preds.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")
        else:
            preds = json.loads(rc_pred_path.read_text(encoding="utf-8"))
        m = evaluate_predictions(preds, rc_golds)
        report["rc_labelled"] = {"n_gold": len(rc_golds), "rc": m["rc"], "is_screenshot": m["photo_checks"]["is_screenshot"]}
    else:
        report["rc_labelled"] = {"n_gold": 0, "status": "No filled rows yet in label_template_rc.csv"}

    # 2. Odometer labels
    odo_golds = load_odo_golds(meta_dir / "label_template_odo.csv")
    if odo_golds:
        odo_pred_path = meta_dir / "odo_labelled_preds.json"
        if run_odo or not odo_pred_path.is_file():
            from saakshi.odometer import read_odometer_image
            from saakshi.rc_reader import get_ocr_engine

            get_ocr_engine()
            preds = []
            for g in odo_golds:
                sid = g["inspection_id"]
                res = read_odometer_image(ds_root / manifest[sid]["rel_path"], sample_id=sid)
                preds.append(
                    {
                        "inspection_id": sid,
                        "odometer": res.to_section7_odometer(),
                        "photo_checks": {
                            "slot": res.integrity.slot.slot if res.integrity else None,
                            "geo_tag_present": res.integrity.geo_time.geo_tag_present if res.integrity else False,
                        },
                    }
                )
            odo_pred_path.write_text(json.dumps(preds, indent=2), encoding="utf-8")
        else:
            preds = json.loads(odo_pred_path.read_text(encoding="utf-8"))
        m = evaluate_predictions(preds, odo_golds)
        report["odo_labelled"] = {"n_gold": len(odo_golds), "odometer": m["odometer"], "photo_checks": m["photo_checks"]}
    else:
        report["odo_labelled"] = {"n_gold": 0, "status": "No filled rows yet in label_template_odo.csv"}

    (meta_dir / "real_metrics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score hand-labelled RC & odometer CSVs (zero PII printed).")
    parser.add_argument("--run-rc", action="store_true", help="Re-run RC OCR on all filled RC label rows.")
    parser.add_argument("--run-odo", action="store_true", help="Re-run odometer OCR on all filled odometer label rows.")
    args = parser.parse_args(argv)
    print(json.dumps(score_filled_labels(run_rc=args.run_rc, run_odo=args.run_odo), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
