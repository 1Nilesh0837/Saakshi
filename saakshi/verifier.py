"""Track 1C + Innovation: Cross-examiner, explainable trust score, and next-photo request.

All weights and thresholds live in config/rules.toml. Trust score is a transparent
rule-based score (0-100), never a probability, and findings are warnings for human
review — never "fraud proven".
"""

from __future__ import annotations

import datetime as dt
import re
import secrets
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any

from saakshi.config import load_config
from saakshi.mock_api import RegistryLookupResult
from saakshi.models import EvidencePassport, FieldReading, NextPhotoRequest, RuleFinding, Verdict, is_missing_value
from saakshi.plates import clean_plate_text
from saakshi.privacy import mask_fields

CHALLENGE_DISCLAIMER = (
    "A fresh random challenge code makes photo reuse and editing harder, but not impossible."
)


def _score_value(reading: FieldReading | None) -> str | None:
    """Value used for scoring/verdict: always the original reading when edited, and never 'UNKNOWN'."""
    if reading is None:
        return None
    if reading.edited_by_user:
        # User edits must never erase penalties or supply missing evidence.
        cand = reading.original_value if reading.original_value is not None else reading.raw_value
    else:
        cand = reading.value
    if is_missing_value(cand):
        return None
    return str(cand).strip()


def _norm_alnum(text: str | None) -> str:
    if is_missing_value(text):
        return ""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def _suffix_match(a: str | None, b: str | None, suffix_len: int = 4) -> bool | None:
    """Compare last `suffix_len` alphanumeric chars when both sides have enough characters."""
    na, nb = _norm_alnum(a), _norm_alnum(b)
    if len(na) < suffix_len or len(nb) < suffix_len:
        return None
    return na[-suffix_len:] == nb[-suffix_len:]


def _fuzzy_sim(a: str | None, b: str | None) -> float:
    if is_missing_value(a) or is_missing_value(b):
        return 0.0
    sa = re.sub(r"[^A-Z0-9 ]", " ", (a or "").upper())
    sb = re.sub(r"[^A-Z0-9 ]", " ", (b or "").upper())
    sa, sb = re.sub(r"\s+", " ", sa).strip(), re.sub(r"\s+", " ", sb).strip()
    if not sa or not sb:
        return 0.0
    return SequenceMatcher(None, sa, sb).ratio()


def _is_expired(date_iso: str | None, today: dt.date) -> bool | None:
    if is_missing_value(date_iso):
        return None
    try:
        return dt.date.fromisoformat(str(date_iso)[:10]) < today
    except ValueError:
        return None


def _make_challenge_code() -> str:
    return secrets.token_hex(3).upper()  # 6-char random hex code


def choose_next_photo(
    *,
    plate_reading: FieldReading | None,
    rc_number: FieldReading | None,
    rc_is_screenshot: bool,
    odometer_reading: FieldReading | None,
    slot_misfiled: bool,
    has_plate_or_id_conflict: bool,
    has_reused_photo: bool = False,
    low_odo_review: bool,
    has_geo_or_ts: bool,
    min_conf: float,
    challenge_code: str | None = None,
) -> NextPhotoRequest | None:
    """Pick the single photo that would resolve the biggest remaining doubt."""
    code = challenge_code or _make_challenge_code()
    if has_plate_or_id_conflict:
        return NextPhotoRequest(
            code=code,
            reason="Identity mismatch between plate, RC, or registry record.",
            instruction=(
                f"Take one wide daylight frame showing the chassis/VIN plate together with the "
                f"front number plate and code {code} written on paper. {CHALLENGE_DISCLAIMER}"
            ),
        )
    if has_reused_photo:
        return NextPhotoRequest(
            code=code,
            reason="An uploaded photo closely matches an earlier inspection photo.",
            instruction=(
                f"Retake a fresh live daylight photo showing the front number plate and dashboard "
                f"or left mirror with code {code} visible in frame. {CHALLENGE_DISCLAIMER}"
            ),
        )
    if plate_reading is None or is_missing_value(plate_reading.value) or (plate_reading.confidence or 0.0) < min_conf:
        return NextPhotoRequest(
            code=code,
            reason="Number plate photo is missing or hard to read.",
            instruction=(
                f"Take a straight-on daylight photo showing the front number plate and left side mirror "
                f"in one frame, with code {code} visible. {CHALLENGE_DISCLAIMER}"
            ),
        )
    if rc_number is None or is_missing_value(rc_number.value) or (rc_number.confidence or 0.0) < min_conf or rc_is_screenshot:
        reason = "RC looks like a mobile screenshot or forward rather than the physical card." if rc_is_screenshot else "RC document is missing or unreadable."
        return NextPhotoRequest(
            code=code,
            reason=reason,
            instruction=(
                f"Photograph the original physical RC card front flat in daylight without sleeve glare, "
                f"with code {code} beside the edge. {CHALLENGE_DISCLAIMER}"
            ),
        )
    if odometer_reading is None or is_missing_value(odometer_reading.value) or (odometer_reading.confidence or 0.0) < min_conf or slot_misfiled:
        reason = "The odometer slot appears to contain a non-odometer photo." if slot_misfiled else "Odometer reading is missing or unclear."
        return NextPhotoRequest(
            code=code,
            reason=reason,
            instruction=(
                f"Turn ignition ON and take a closer straight-on shot of the dashboard showing total km "
                f"(not trip meter), with code {code} beside the wheel. {CHALLENGE_DISCLAIMER}"
            ),
        )
    if low_odo_review:
        return NextPhotoRequest(
            code=code,
            reason="Odometer reading is low for the vehicle's age (not proof of rollback).",
            instruction=(
                f"Upload the latest stamped service-book page or workshop bill showing mileage and date, "
                f"with code {code} written next to it. {CHALLENGE_DISCLAIMER}"
            ),
        )
    if not has_geo_or_ts:
        return NextPhotoRequest(
            code=code,
            reason="Location and capture time are missing (treated as unknown, not fraud).",
            instruction=(
                f"Retake one live front-angle vehicle photo with location enabled and code {code} in frame. "
                f"{CHALLENGE_DISCLAIMER}"
            ),
        )
    return None


def cross_examine(
    *,
    plate_reading: FieldReading | None = None,
    plate_color_scheme: str | None = None,
    rc_fields: dict[str, FieldReading] | None = None,
    rc_is_screenshot: bool = False,
    registry: RegistryLookupResult | None = None,
    odometer_reading: FieldReading | None = None,
    odometer_age_flag: str | None = None,
    photo_flags: list[str] | None = None,
    geo_tag_present: bool = False,
    timestamp_present: bool = False,
    duplicate_of: str | None = None,
    slot_misfiled: bool = False,
    today: dt.date | None = None,
    config: dict[str, Any] | None = None,
    mask_pii: bool = True,
    challenge_code: str | None = None,
) -> tuple[EvidencePassport, dict[str, Any]]:
    """Cross-examine all witnesses, returning (EvidencePassport, verification dict)."""
    cfg = config if config is not None else load_config()
    weights: dict[str, int] = cfg["trust_score"]["weights"]
    base_score: int = int(cfg["trust_score"]["base_score"])
    min_score: int = int(cfg["trust_score"]["min_score"])
    max_score: int = int(cfg["trust_score"]["max_score"])
    min_conf: float = float(cfg["verdict"]["min_field_confidence"])
    sensitive: list[str] = list(cfg["privacy"]["sensitive_fields"])
    ref_today = today or dt.date.today()

    fields_in: dict[str, FieldReading] = dict(rc_fields or {})
    if plate_reading is not None:
        fields_in.setdefault("plate", plate_reading)
    if odometer_reading is not None:
        fields_in.setdefault("odometer", odometer_reading)

    score = base_score
    findings: list[RuleFinding] = []
    mismatches: list[str] = []
    flags: list[str] = []
    hard_contradiction = False
    user_edited_keys = sorted(k for k, v in fields_in.items() if v.edited_by_user)
    if user_edited_keys:
        flags.append("USER_EDITED_FIELDS")
        findings.append(
            RuleFinding(
                rule_id="user_edited_fields",
                label="User edited field(s)",
                delta=0,
                severity="low",
                message=f"Edited: {', '.join(user_edited_keys)}. Score and verdict are computed from the original readings, not the edits.",
            )
        )

    def _apply(
        rule_id: str,
        label: str,
        delta: int,
        severity: str,
        message: str,
        reading: FieldReading | None = None,
        suppress_positive_if_edited: bool = False,
    ) -> None:
        nonlocal score
        # Hard rule: a user edit alone must NEVER improve the trust score.
        eff_delta = 0 if (suppress_positive_if_edited and delta > 0) else delta
        score += eff_delta
        findings.append(
            RuleFinding(
                rule_id=rule_id,
                label=label,
                delta=eff_delta,
                severity=severity,
                message=message if eff_delta == delta else f"{message} (score bonus suppressed because field was edited by user)",
                source_image=reading.source_image if reading else None,
                crop_box=reading.crop_box if reading else None,
            )
        )

    rc_num = fields_in.get("rc_number")
    plate_raw = _score_value(plate_reading)
    rc_raw = _score_value(rc_num)
    odo_raw = _score_value(odometer_reading)
    plate_val = clean_plate_text(plate_raw) if plate_raw else ""
    rc_val = clean_plate_text(rc_raw) if rc_raw else ""
    plate_ok = bool(plate_val) and ((plate_reading.confidence or 0.0) >= min_conf if plate_reading else False)
    rc_ok = bool(rc_val) and ((rc_num.confidence or 0.0) >= min_conf if rc_num else False)
    odo_ok = bool(odo_raw) and (
        (odometer_reading.confidence or 0.0) >= min_conf if odometer_reading else False
    )
    reg_ok = registry is not None and registry.status == "OK" and registry.record is not None

    missing_inputs: list[str] = []
    if not plate_ok:
        missing_inputs.append("plate")
    if not rc_ok:
        missing_inputs.append("rc")
    if not reg_ok:
        missing_inputs.append("registry")
    if not odo_ok:
        missing_inputs.append("odometer")

    # 1. Plate vs RC number
    if plate_val and rc_val:
        any_edited = bool((plate_reading and plate_reading.edited_by_user) or (rc_num and rc_num.edited_by_user))
        if plate_val == rc_val:
            _apply(
                "plate_rc_match",
                "Plate matches RC number",
                weights["plate_rc_match"],
                "info",
                f"Number plate and RC both read {plate_val}.",
                plate_reading,
                suppress_positive_if_edited=any_edited,
            )
        else:
            hard_contradiction = True
            mismatches.append("rc_number")
            flags.append("PLATE_RC_MISMATCH")
            _apply(
                "plate_rc_mismatch",
                "Plate disagrees with RC",
                weights["plate_rc_mismatch"],
                "high",
                f"Plate reads {plate_val} while RC reads {rc_val}. Ask for verification before proceeding.",
                plate_reading,
            )

    # 2. Registry checks (Track 1C)
    if reg_ok and registry and registry.record:
        rec = registry.record
        reg_num_raw = None if is_missing_value(rec.get("rc_number")) else str(rec.get("rc_number"))
        reg_num = clean_plate_text(reg_num_raw) if reg_num_raw else ""
        target_num = plate_val or rc_val
        if reg_num and target_num:
            edited = bool((plate_reading and plate_reading.edited_by_user) if plate_val else (rc_num and rc_num.edited_by_user))
            if reg_num == target_num:
                _apply(
                    "plate_registry_match",
                    "Matches registry record",
                    weights["plate_registry_match"],
                    "info",
                    f"Registration number {target_num} found in registry.",
                    rc_num or plate_reading,
                    suppress_positive_if_edited=edited,
                )
            else:
                hard_contradiction = True
                mismatches.append("registry_rc_number")
                flags.append("PLATE_REGISTRY_MISMATCH")
                _apply(
                    "plate_registry_mismatch",
                    "Registry number mismatch",
                    weights["plate_registry_mismatch"],
                    "high",
                    "Queried registration number does not match returned registry record.",
                )

        # Chassis & engine suffix match (never prints full chassis/engine numbers!)
        id_ok_any = False
        id_bad_any = False
        for fname in ("chassis_number", "engine_number"):
            f_read = fields_in.get(fname)
            f_val = _score_value(f_read)
            rec_val = None if is_missing_value(rec.get(fname)) else str(rec[fname])
            if not f_val or not rec_val:
                continue
            matched = _suffix_match(f_val, rec_val, suffix_len=4)
            if matched is True:
                id_ok_any = True
            elif matched is False:
                id_bad_any = True
                hard_contradiction = True
                mismatches.append(fname)
                flags.append(f"{fname.upper()}_MISMATCH")
                _apply(
                    f"{fname}_mismatch",
                    f"{fname.replace('_', ' ').title()} suffix differs",
                    weights["chassis_or_engine_mismatch"],
                    "high",
                    f"{fname.replace('_', ' ').title()} on RC differs from registry record in the last 4 characters.",
                    f_read,
                )
        if id_ok_any and not id_bad_any:
            any_id_edited = any(fields_in[k].edited_by_user for k in ("chassis_number", "engine_number") if k in fields_in)
            _apply(
                "chassis_or_engine_match",
                "Chassis/engine suffix matches",
                weights["chassis_or_engine_match"],
                "info",
                "Visible chassis/engine last 4 characters agree with the registry record.",
                suppress_positive_if_edited=any_id_edited,
            )

        # EV plate color vs registry fuel consistency
        reg_fuel_raw = rec.get("fuel_type")
        reg_fuel = "" if is_missing_value(reg_fuel_raw) else str(reg_fuel_raw).upper()
        if plate_color_scheme == "GREEN_EV" and reg_fuel and "EV" not in reg_fuel and "ELECTR" not in reg_fuel:
            hard_contradiction = True
            mismatches.append("fuel_type")
            flags.append("EV_PLATE_FUEL_MISMATCH")
            _apply(
                "ev_plate_fuel_mismatch",
                "Green EV plate vs non-EV fuel",
                weights["ev_plate_fuel_mismatch"],
                "medium",
                f"Green EV plate seen, but registry fuel type is {reg_fuel}.",
                plate_reading,
            )

        # Maker/model fuzzy check
        rc_maker = fields_in.get("maker_model")
        rc_maker_val = _score_value(rc_maker)
        reg_maker = " ".join(str(x) for x in (rec.get("maker"), rec.get("maker_model")) if not is_missing_value(x))
        if rc_maker_val and reg_maker:
            sim = max(_fuzzy_sim(rc_maker_val, reg_maker), _fuzzy_sim(rc_maker_val, rec.get("maker_model")))
            if sim < 0.35:
                mismatches.append("maker_model")
                flags.append("MAKER_MODEL_MISMATCH")
                _apply(
                    "maker_model_mismatch",
                    "Maker/model may differ",
                    weights["maker_model_mismatch"],
                    "medium",
                    "Maker/model on RC has low similarity to the registry record — verify visually.",
                    rc_maker,
                )

        # Status & blacklist
        rc_status_raw = rec.get("rc_status")
        rc_status = "" if is_missing_value(rc_status_raw) else str(rc_status_raw).upper()
        if rc_status and rc_status != "ACTIVE":
            hard_contradiction = True
            flags.append(f"RC_STATUS_{rc_status}")
            _apply("rc_not_active", f"RC status is {rc_status}", weights["rc_not_active"], "high", f"Registry reports RC status {rc_status}, not ACTIVE.")
        if rec.get("blacklist_status") is True:
            hard_contradiction = True
            flags.append("VEHICLE_BLACKLISTED")
            _apply("vehicle_blacklisted", "Blacklisted flag in registry", weights["vehicle_blacklisted"], "high", "Registry marks this vehicle as blacklisted — review carefully.")

        # Document expiry checks
        for key, flag_name, label, text_label in (
            ("insurance_upto", "INSURANCE_EXPIRED", "Insurance expired", "insurance expired"),
            ("fitness_upto", "FITNESS_EXPIRED", "Fitness expired", "fitness expired"),
            ("pucc_upto", "PUCC_EXPIRED", "PUC expired", "PUC expired"),
        ):
            if _is_expired(rec.get(key), ref_today) is True:
                flags.append(flag_name)
                _apply(flag_name.lower(), label, weights[flag_name.lower()], "medium", f"Registry shows {text_label} on {rec.get(key)}.")

        # Hypothecation / loan notice (informational warning)
        fin_raw = rec.get("financer")
        fin = "" if is_missing_value(fin_raw) else str(fin_raw).strip().upper()
        if fin and fin not in ("NONE", "NA", "N/A", "NIL"):
            flags.append("HYPOTHECATION_PRESENT")
            _apply("hypothecation_present", "Active loan/hypothecation listed", weights["hypothecation_present"], "low", f"Registry lists hypothecation with {fin}; confirm NOC before buying.")
    elif registry is not None:
        flags.append(f"API_{registry.status}")

    # 3. Odometer plausibility
    if odo_raw:
        if odometer_age_flag == "LOW_ODOMETER_FOR_AGE_REVIEW":
            flags.append("LOW_ODOMETER_FOR_AGE_REVIEW")
            _apply(
                "low_odometer_for_age_review",
                "Low odometer for vehicle age",
                weights["low_odometer_for_age_review"],
                "medium",
                "Low km reading relative to registration age. Ask for service records — this is not proof of rollback.",
                odometer_reading,
            )
        elif odometer_age_flag == "HIGH_ODOMETER_FOR_AGE_REVIEW":
            flags.append("HIGH_ODOMETER_FOR_AGE_REVIEW")
            _apply(
                "high_odometer_for_age_review",
                "Very high odometer for age",
                weights["high_odometer_for_age_review"],
                "low",
                "Unusually high km/year — check for heavy commercial use or digit misread.",
                odometer_reading,
            )
        elif odo_ok and odometer_reading is not None:
            _apply(
                "odometer_plausible",
                "Odometer reading looks plausible",
                weights["odometer_plausible"],
                "info",
                f"Odometer reads {odo_raw} km with acceptable confidence.",
                odometer_reading,
                suppress_positive_if_edited=odometer_reading.edited_by_user,
            )

    # 4. Photo integrity checks
    pflags = set(photo_flags or [])
    if duplicate_of is not None:
        hard_contradiction = True
        flags.append("REUSED_PHOTO")
        _apply(
            "reused_photo_detected",
            "Possible reused photo",
            weights["reused_photo_detected"],
            "high",
            f"Image closely matches an earlier inspection photo ({duplicate_of}).",
        )
    if slot_misfiled:
        flags.append("MISFILED_PHOTO")
        _apply("misfiled_photo_detected", "Photo may be in wrong slot", weights["misfiled_photo_detected"], "medium", "Uploaded photo does not look like the expected odometer/dashboard slot.")
    if rc_is_screenshot:
        flags.append("SCREENSHOT_RC_REVIEW")
        _apply("screenshot_rc_review", "RC appears to be a screenshot", weights["screenshot_rc_review"], "low", "Digital/WhatsApp screenshot detected — request a photo of the physical card.")

    bad_meta = [f for f in pflags if f in ("FUTURE_TIMESTAMP", "INVALID_COORDINATES", "IMPLAUSIBLE_OLD_TIMESTAMP")]
    if bad_meta:
        hard_contradiction = True
        flags.extend(bad_meta)
        _apply(
            "future_or_invalid_metadata",
            "Invalid timestamp or coordinates",
            weights["future_or_invalid_metadata"],
            "high",
            f"Photo metadata check flagged: {', '.join(sorted(bad_meta))}.",
        )
    if geo_tag_present and timestamp_present and not bad_meta:
        _apply("fresh_metadata_present", "Geo-tag and time present", weights["fresh_metadata_present"], "info", "Capture location and timestamp were both read and passed basic sanity checks.")

    clamped_score = max(min_score, min(max_score, score))

    # Hard verdict rule: NEVER return "Consistent" when a key input is missing/unreadable!
    if hard_contradiction:
        verdict = Verdict.CONTRADICTION
    elif missing_inputs or rc_is_screenshot:
        verdict = Verdict.INSUFFICIENT
    else:
        verdict = Verdict.CONSISTENT

    next_photo = None if verdict == Verdict.CONSISTENT else choose_next_photo(
        plate_reading=replace(plate_reading, value=plate_raw) if plate_reading else None,
        rc_number=replace(rc_num, value=rc_raw) if rc_num else None,
        rc_is_screenshot=rc_is_screenshot,
        odometer_reading=replace(odometer_reading, value=odo_raw) if odometer_reading else None,
        slot_misfiled=slot_misfiled,
        has_plate_or_id_conflict=("PLATE_RC_MISMATCH" in flags or "PLATE_REGISTRY_MISMATCH" in flags or "CHASSIS_NUMBER_MISMATCH" in flags or "ENGINE_NUMBER_MISMATCH" in flags),
        has_reused_photo=("REUSED_PHOTO" in flags),
        low_odo_review=("LOW_ODOMETER_FOR_AGE_REVIEW" in flags),
        has_geo_or_ts=(geo_tag_present and timestamp_present),
        min_conf=min_conf,
        challenge_code=challenge_code,
    )

    out_fields = mask_fields(fields_in, sensitive) if mask_pii else fields_in
    passport = EvidencePassport(
        verdict=verdict,
        trust_score=clamped_score,
        score_note=cfg["trust_score"]["score_note"],
        fields=out_fields,
        findings=findings,
        next_photo=next_photo,
        missing_inputs=missing_inputs,
    )

    top_msgs = [f.message for f in sorted(findings, key=lambda x: x.delta)[:3]]
    if not top_msgs:
        top_msgs = [f"Missing/unreadable inputs: {', '.join(missing_inputs)}."] if missing_inputs else ["All checks agreed."]
    section7_verification = {
        "api_status": registry.status if registry is not None else "NOT_RUN",
        "mismatches": sorted(set(mismatches)),
        "flags": sorted(set(flags)),
        "trust_score": clamped_score,
        "explanation": " ".join(top_msgs) + " (Warnings for human review only, not proof of fraud.)",
    }
    return passport, section7_verification
