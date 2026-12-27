"""Phase 1 smoke tests for config, privacy masking, models, and CLI."""

from __future__ import annotations

import json
import re
import subprocess
import sys

from saakshi.config import load_config
from saakshi.models import EvidencePassport, FieldReading, Verdict
from saakshi.privacy import mask_fields, mask_owner_name, mask_value


def test_config_loads_and_regexes_compile() -> None:
    cfg = load_config()
    assert re.compile(cfg["plates"]["standard_regex"]).match("MH12AB1234")
    assert re.compile(cfg["plates"]["bh_series_regex"]).match("22BH1234AA")
    assert "not a probability" in cfg["trust_score"]["score_note"].lower()
    assert cfg["verdict"]["insufficient"] == Verdict.INSUFFICIENT.value


def test_mask_value_hides_short_and_long_strings() -> None:
    assert mask_value(None) is None
    assert mask_value("") == ""
    assert mask_value("AB12") == "****"
    assert mask_value("MA3EYD81S00123456") == "*************3456"


def test_mask_owner_name_masks_each_word() -> None:
    assert mask_owner_name(None) is None
    assert mask_owner_name("  ") == ""
    assert mask_owner_name("Ramesh Kumar") == "R***** K****"


def test_mask_fields_does_not_mutate_input_and_preserves_plate() -> None:
    original = {
        "plate": FieldReading("MH12AB1234", 0.91, "front.jpg", (10, 20, 100, 50)),
        "owner_name": FieldReading("Anita Verma", 0.88, "rc.jpg", (0, 0, 50, 20), "Anita Verma"),
        "chassis_number": FieldReading("MA3EYD81S00998877", 0.85, "rc.jpg", None, "MA3EYD81S00998877"),
    }
    masked = mask_fields(original, ["owner_name", "chassis_number"])
    assert masked["plate"].value == "MH12AB1234"
    assert masked["owner_name"].value == "A**** V****"
    assert masked["owner_name"].raw_value == "A**** V****"
    assert masked["chassis_number"].value == "*************8877"
    assert original["owner_name"].value == "Anita Verma"


def test_passport_serializes_with_source_traceability() -> None:
    passport = EvidencePassport(
        verdict=Verdict.INSUFFICIENT,
        trust_score=None,
        score_note="Rule-based score (0-100), not a probability.",
        fields={"plate": FieldReading("MH12AB1234", 0.9, "front.jpg", (1, 2, 3, 4))},
        missing_inputs=["rc"],
    )
    data = json.loads(json.dumps(passport.to_dict()))
    assert data["verdict"] == "Not enough evidence"
    assert data["fields"]["plate"]["crop_box"] == [1, 2, 3, 4]


def test_cli_one_command_never_returns_consistent_without_evidence() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "saakshi"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["passport"]["verdict"] == "Not enough evidence"
    assert payload["passport"]["trust_score"] is None
    assert set(payload["passport"]["missing_inputs"]) == {"plate", "rc", "registry", "odometer"}
