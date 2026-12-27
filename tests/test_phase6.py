"""Phase 6 offline tests for one-command Section 7 predictions JSON generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from saakshi.evaluate import validate_predictions_schema
from saakshi.predict import predict_folder
from saakshi.rc_reader import OcrLine


def test_predict_folder_produces_valid_section7_json_and_catches_duplicate(tmp_path: Path) -> None:
    inp = tmp_path / "imgs"
    inp.mkdir()
    rng = np.random.default_rng(1)
    arr = rng.integers(30, 220, size=(500, 700, 3), dtype=np.uint8)
    Image.fromarray(arr).save(inp / "1001.jpg", quality=92)
    # Exact duplicate copy
    (inp / "1002.jpg").write_bytes((inp / "1001.jpg").read_bytes())
    # Blank image
    Image.fromarray(np.full((400, 600, 3), 255, dtype=np.uint8)).save(inp / "1003.jpg")

    fake_lines = [
        OcrLine("CERTIFICATE OF REGISTRATION", 0.96, (10, 10, 350, 35)),
        OcrLine("REGN NO: KA05MN1234", 0.97, (10, 50, 280, 80)),
        OcrLine("CHASSIS NO: MA3EYD81S00123456", 0.93, (10, 90, 320, 120)),
        OcrLine("FUEL: PETROL", 0.95, (10, 130, 200, 160)),
    ]
    out_file = tmp_path / "out" / "predictions.json"
    summary = predict_folder(inp, out_file, ocr_fn=lambda img: fake_lines, init_env=False)

    assert summary["n_records"] == 3
    assert summary["schema_ok"] is True
    assert summary["duplicate_count"] == 1

    records = json.loads(out_file.read_text(encoding="utf-8"))
    assert validate_predictions_schema(records) == []

    by_id = {r["inspection_id"]: r for r in records}
    # Never pretend RC number came from an exterior ANPR plate photo!
    assert by_id["1001"]["plate"]["number"] is None
    assert by_id["1001"]["odometer"]["reading_km"] is None
    assert by_id["1001"]["rc"]["fields"]["rc_number"] == "KA05MN1234"
    assert by_id["1002"]["photo_checks"]["duplicate_of"] == "1001"
    assert "QUALITY_BLANK_OR_FLAT" in by_id["1003"]["verification"]["flags"]
    assert by_id["1001"]["verification"]["trust_score"] is None
