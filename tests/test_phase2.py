"""Phase 2 tests for deduplicated splits, evaluation metrics, and Section 7 schema."""

from __future__ import annotations

from pathlib import Path
import pytest

from saakshi.evaluate import (
    bbox_iou,
    evaluate_predictions,
    levenshtein,
    validate_predictions_schema,
)
from saakshi.splits import build_splits


def test_levenshtein_and_bbox_iou() -> None:
    assert levenshtein("KA05MN1234", "KA05MN1234") == 0
    assert levenshtein("KA05MN123O", "KA05MN1230") == 1
    assert bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert bbox_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert bbox_iou(None, [0, 0, 10, 10]) is None


def test_validate_predictions_schema_accepts_official_example_and_rejects_incomplete() -> None:
    valid = [
        {
            "inspection_id": "10827027",
            "plate": {"number": "KA05MN1234", "confidence": 0.97, "bbox": [412, 588, 655, 642]},
            "rc": {
                "doc_type": "SMART_CARD_FRONT",
                "state": "KARNATAKA",
                "fields": {"rc_number": "KA05MN1234", "fuel": "PETROL"},
                "field_confidence": {"rc_number": 0.99},
            },
            "odometer": {"reading_km": 81803, "confidence": 0.93, "type": "ANALOG"},
            "photo_checks": {
                "geo_tag_present": True,
                "lat": 12.5584,
                "long": 75.3919,
                "timestamp": "2026-07-30T16:47:21",
                "is_screenshot": False,
                "duplicate_of": None,
            },
            "verification": {
                "api_status": "OK",
                "mismatches": ["engine_number"],
                "flags": ["INSURANCE_EXPIRED"],
                "trust_score": 62,
                "explanation": "Engine number mismatch.",
            },
        }
    ]
    assert validate_predictions_schema(valid) == []
    bad = [{"inspection_id": "1", "plate": {"number": "KA05MN1234"}}]
    errs = validate_predictions_schema(bad)
    assert any("plate" in e and "bbox" in e for e in errs)
    assert any("verification" in e for e in errs)


def test_evaluate_predictions_covers_all_tracks_without_leaking_pii() -> None:
    golds = [
        {
            "inspection_id": "s1",
            "plate": {"number": "KA 05 MN 1234", "plate_type": "STANDARD", "bbox": [0, 0, 100, 50]},
            "rc": {
                "doc_type": "SMART_CARD_FRONT",
                "state": "KARNATAKA",
                "fields": {"rc_number": "KA05MN1234", "owner_name": "Secret Name", "fuel": "PETROL"},
            },
            "odometer": {"reading_km": 81803, "type": "ANALOG"},
            "photo_checks": {"slot": "odometer", "geo_tag_present": True, "is_screenshot": False, "duplicate_of": None},
        },
        {
            "inspection_id": "s2",
            "plate": {"number": "22 BH 1234 AA", "plate_type": "BH", "bbox": [10, 10, 110, 60]},
            "rc": {
                "doc_type": "RC_BOOK",
                "state": "MAHARASHTRA",
                "fields": {"rc_number": "22BH1234AA", "owner_name": "Other Secret", "fuel": "DIESEL"},
            },
            "odometer": {"reading_km": 50000, "type": "DIGITAL"},
            "photo_checks": {"slot": "bonnet", "geo_tag_present": False, "is_screenshot": True, "duplicate_of": "s1"},
        },
    ]
    preds = [
        {
            "inspection_id": "s1",
            "plate": {"number": "KA05MN1234", "bbox": [0, 0, 95, 50]},
            "rc": {
                "doc_type": "SMART_CARD_FRONT",
                "state": "KARNATAKA",
                "fields": {"rc_number": "KA05MN1234", "owner_name": "Secret Name", "fuel": "PETROL"},
            },
            "odometer": {"reading_km": 82621, "type": "ANALOG"},  # +818 == exactly 1.00% -> pass ±1%
            "photo_checks": {"slot": "odometer", "geo_tag_present": True, "is_screenshot": False, "duplicate_of": None},
        },
        {
            "inspection_id": "s2",
            "plate": {"number": "22BH1234AB", "bbox": [0, 0, 10, 10]},  # 1 char off, IoU=0
            "rc": {
                "doc_type": "RC_BOOK",
                "state": "GUJARAT",
                "fields": {"rc_number": "22BH1234AB", "fuel": "DIESEL"},  # owner_name missing (FN)
            },
            "odometer": {"reading_km": 51000, "type": "ANALOG"},  # 2% off -> fail ±1%
            "photo_checks": {"slot": "bonnet", "geo_tag_present": False, "is_screenshot": True, "duplicate_of": "s1"},
        },
    ]
    metrics = evaluate_predictions(preds, golds)
    assert metrics["plate"]["exact_match"] == 0.5
    assert metrics["plate"]["char_accuracy"] == pytest.approx(19 / 20, abs=1e-4)
    assert metrics["plate"]["bbox_iou50_rate"] == 0.5
    assert metrics["plate"]["by_type"]["BH"]["exact_match"] == 0.0
    assert metrics["rc"]["doc_type_accuracy"] == 1.0
    assert metrics["rc"]["state_accuracy"] == 0.5
    assert metrics["rc"]["per_field"]["fuel"]["f1"] == 1.0
    assert metrics["rc"]["per_field"]["owner_name"]["recall"] == 0.5
    assert metrics["odometer"]["exact_match"] == 0.0
    assert metrics["odometer"]["within_1pct"] == 0.5
    assert metrics["photo_checks"]["misfile"]["f1"] == 1.0
    assert metrics["photo_checks"]["duplicate"]["f1"] == 1.0
    assert "Secret Name" not in str(metrics)


def test_build_splits_groups_duplicates_and_isolates_rctest(tmp_path: Path) -> None:
    ds = tmp_path / "dataset"
    (ds / "RC Copy" / "RC Copy").mkdir(parents=True)
    (ds / "RCBook").mkdir(parents=True)
    (ds / "RCTest").mkdir(parents=True)
    (ds / "odo_rpm").mkdir(parents=True)

    # Exact duplicate pair inside RC Copy must stay in same split
    (ds / "RC Copy" / "RC Copy" / "a1.jpg").write_bytes(b"IMG_DUP_1")
    (ds / "RC Copy" / "RC Copy" / "a2.jpg").write_bytes(b"IMG_DUP_1")
    for i in range(4):
        (ds / "RC Copy" / "RC Copy" / f"u{i}.jpg").write_bytes(f"UNIQUE_RC_{i}".encode())
    (ds / "RCBook" / "b1.jpg").write_bytes(b"BOOK_1")
    (ds / "RCBook" / "b2.jpg").write_bytes(b"BOOK_2")
    (ds / "RCTest" / "t1.jpg").write_bytes(b"TEST_ONLY")
    (ds / "odo_rpm" / "odo_rpm_1.jpg").write_bytes(b"ODO_1")
    (ds / "odo_rpm" / "odo_rpm_2.jpg").write_bytes(b"ODO_2")
    (ds / "odo_rpm" / "damage_1.jpg").write_bytes(b"DMG_1")

    out = tmp_path / "meta"
    summary = build_splits(ds, out, val_ratio=0.34, seed=7, rc_label_target=5)
    assert summary["dup_groups"] == 1
    assert summary["dup_extra_copies"] == 1
    assert summary["splits_total"]["test"] == 1

    import csv
    rows = list(csv.DictReader((out / "manifest.csv").open(encoding="utf-8")))
    dup_splits = {r["split"] for r in rows if r["rel_path"].endswith(("a1.jpg", "a2.jpg"))}
    assert len(dup_splits) == 1
    test_splits = {r["split"] for r in rows if r["folder"] == "RCTest"}
    assert test_splits == {"test"}


def test_build_splits_rejects_rctest_leakage(tmp_path: Path) -> None:
    ds = tmp_path / "dataset"
    (ds / "RCFresh").mkdir(parents=True)
    (ds / "RCTest").mkdir(parents=True)
    (ds / "RCFresh" / "f1.jpg").write_bytes(b"SAME_BYTES")
    (ds / "RCTest" / "t1.jpg").write_bytes(b"SAME_BYTES")
    with pytest.raises(ValueError, match="Leakage detected"):
        build_splits(ds, tmp_path / "meta")
