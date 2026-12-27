"""Phase 7 tests for mock RC API, caching, cross-examination, trust score, user-edit cap, and next-photo."""

from __future__ import annotations

import datetime as dt

from fastapi.testclient import TestClient

from saakshi.mock_api import RegistryClient, app
from saakshi.models import FieldReading, Verdict
from saakshi.verifier import cross_examine


def test_mock_fastapi_endpoints_and_client_cache() -> None:
    tc = TestClient(app)
    assert tc.get("/health").json()["status"] == "ok"
    r_ok = tc.post("/rc/details", json={"rc_number": "KA 05 MN 1234"})
    assert r_ok.status_code == 200 and r_ok.json()["rc_status"] == "ACTIVE"
    assert tc.post("/rc/details", json={"rc_number": "UP16XX0000"}).status_code == 404
    assert tc.post("/rc/details", json={"rc_number": "RJ14TT5555"}).status_code == 503

    client = RegistryClient(mode="mock")
    first = client.lookup("KA05MN1234")
    second = client.lookup("KA 05 MN 1234")
    assert first.status == "OK" and not first.from_cache
    assert second.status == "OK" and second.from_cache
    assert client.lookup("UP16XX0000").status == "NOT_FOUND"
    # Transient TIMEOUT must not be cached.
    t1 = client.lookup("RJ14TT5555")
    t2 = client.lookup("RJ14TT5555")
    assert t1.status == "TIMEOUT" and not t1.from_cache and not t2.from_cache
    assert RegistryClient(mode="http", base_url="").lookup("KA05MN1234").status == "ERROR"


def test_consistent_case_masks_pii_and_states_rule_based_score() -> None:
    client = RegistryClient(mode="mock")
    reg = client.lookup("KA05MN1234")
    passport, ver = cross_examine(
        plate_reading=FieldReading("KA05MN1234", 0.96, "plate.jpg", (10, 20, 120, 55)),
        rc_fields={
            "rc_number": FieldReading("KA05MN1234", 0.95, "rc.jpg", (5, 5, 100, 30)),
            "chassis_number": FieldReading("MA3DEMO0000012345", 0.92, "rc.jpg"),
            "engine_number": FieldReading("K12DEMO0005678", 0.91, "rc.jpg"),
            "owner_name": FieldReading("Ramesh Kumar", 0.93, "rc.jpg"),
        },
        registry=reg,
        odometer_reading=FieldReading("52000", 0.94, "odo.jpg"),
        geo_tag_present=True,
        timestamp_present=True,
        today=dt.date(2026, 12, 27),
    )
    assert passport.verdict == Verdict.CONSISTENT
    assert passport.trust_score == 100
    assert "not a probability" in passport.score_note.lower()
    assert passport.next_photo is None
    assert passport.fields["owner_name"].value == "R***** K****"
    assert passport.fields["chassis_number"].value == "*************2345"
    assert ver["mismatches"] == [] and "fraud proven" not in ver["explanation"].lower()


def test_contradiction_case_never_leaks_full_ids_and_requests_random_shot() -> None:
    reg = RegistryClient(mode="mock").lookup("MH12DE1433")
    passport, ver = cross_examine(
        plate_reading=FieldReading("MH12DE1433", 0.94, "plate.jpg"),
        rc_fields={
            "rc_number": FieldReading("MH12DE1433", 0.94, "rc.jpg"),
            "engine_number": FieldReading("G4LDEMO0009999", 0.92, "rc.jpg"),  # differs from 4321
        },
        registry=reg,
        odometer_reading=FieldReading("40000", 0.90, "odo.jpg"),
        duplicate_of="insp_prev_7",
        today=dt.date(2026, 12, 27),
        challenge_code="AB12CD",
    )
    assert passport.verdict == Verdict.CONTRADICTION
    assert "engine_number" in ver["mismatches"]
    assert "INSURANCE_EXPIRED" in ver["flags"]
    assert "HYPOTHECATION_PRESENT" in ver["flags"]
    assert "REUSED_PHOTO" in ver["flags"]
    assert "G4LDEMO0009999" not in ver["explanation"]
    assert passport.next_photo is not None and passport.next_photo.code == "AB12CD"
    assert "not impossible" in passport.next_photo.instruction.lower()
    assert "fraud proven" not in ver["explanation"].lower()


def test_missing_key_input_and_user_edit_safeguard() -> None:
    reg = RegistryClient(mode="mock").lookup("KA05MN1234")
    # Missing odometer must NEVER yield Consistent.
    p_miss, _ = cross_examine(
        plate_reading=FieldReading("KA05MN1234", 0.95, "plate.jpg"),
        rc_fields={"rc_number": FieldReading("KA05MN1234", 0.95, "rc.jpg")},
        registry=reg,
        odometer_reading=None,
        today=dt.date(2026, 12, 27),
    )
    assert p_miss.verdict == Verdict.INSUFFICIENT
    assert "odometer" in p_miss.missing_inputs
    assert p_miss.next_photo is not None and "odometer" in p_miss.next_photo.reason.lower()

    # User editing a plate reading to match must NOT raise the trust score.
    p_auto, _ = cross_examine(
        plate_reading=FieldReading("KA05MN1234", 0.95, "plate.jpg", edited_by_user=False),
        rc_fields={"rc_number": FieldReading("KA05MN1234", 0.95, "rc.jpg")},
        registry=reg,
        odometer_reading=FieldReading("50000", 0.92, "odo.jpg"),
        today=dt.date(2026, 12, 27),
    )
    p_edit, ver_edit = cross_examine(
        plate_reading=FieldReading("KA05MN1234", 0.95, "plate.jpg", edited_by_user=True),
        rc_fields={"rc_number": FieldReading("KA05MN1234", 0.95, "rc.jpg")},
        registry=reg,
        odometer_reading=FieldReading("50000", 0.92, "odo.jpg"),
        today=dt.date(2026, 12, 27),
    )
    assert "USER_EDITED_FIELDS" in ver_edit["flags"]
    assert (p_edit.trust_score or 0) < (p_auto.trust_score or 0)


def test_ev_color_mismatch_blacklist_and_low_odo_review() -> None:
    reg_petrol = RegistryClient(mode="mock").lookup("KA05MN1234")
    p_ev, v_ev = cross_examine(
        plate_reading=FieldReading("KA05MN1234", 0.95, "p.jpg"),
        plate_color_scheme="GREEN_EV",
        rc_fields={"rc_number": FieldReading("KA05MN1234", 0.95, "r.jpg")},
        registry=reg_petrol,
        odometer_reading=FieldReading("4000", 0.92, "o.jpg"),
        odometer_age_flag="LOW_ODOMETER_FOR_AGE_REVIEW",
        today=dt.date(2026, 12, 27),
    )
    assert p_ev.verdict == Verdict.CONTRADICTION
    assert "EV_PLATE_FUEL_MISMATCH" in v_ev["flags"]
    assert "LOW_ODOMETER_FOR_AGE_REVIEW" in v_ev["flags"]
    assert "not proof of rollback" in v_ev["explanation"].lower()

    reg_bl = RegistryClient(mode="mock").lookup("DL01AB9999")
    p_bl, v_bl = cross_examine(
        plate_reading=FieldReading("DL01AB9999", 0.95, "p.jpg"),
        rc_fields={"rc_number": FieldReading("DL01AB9999", 0.95, "r.jpg")},
        registry=reg_bl,
        odometer_reading=FieldReading("80000", 0.92, "o.jpg"),
        today=dt.date(2026, 12, 27),
    )
    assert p_bl.verdict == Verdict.CONTRADICTION
    assert "VEHICLE_BLACKLISTED" in v_bl["flags"]
    assert "RC_STATUS_SUSPENDED" in v_bl["flags"]
