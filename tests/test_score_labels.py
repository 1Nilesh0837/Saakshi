"""Unit tests for local ground-truth CSV loading (no real PII or dataset required)."""

from __future__ import annotations

from pathlib import Path

from saakshi.score_labels import load_odo_golds, load_rc_golds


def test_load_rc_and_odo_golds(tmp_path: Path) -> None:
    rc_csv = tmp_path / "rc.csv"
    rc_csv.write_text(
        "sample_id,rel_path,doc_type,state,rc_number,owner_name,is_screenshot\n"
        "rc_1,a.jpg,,,,,\n"
        "rc_2,b.jpg,SMART_CARD_FRONT,KARNATAKA,KA05MN1234,Demo Name,false\n",
        encoding="utf-8",
    )
    rc_g = load_rc_golds(rc_csv)
    assert len(rc_g) == 1
    assert rc_g[0]["inspection_id"] == "rc_2"
    assert rc_g[0]["rc"]["fields"]["rc_number"] == "KA05MN1234"
    assert rc_g[0]["photo_checks"]["is_screenshot"] is False

    odo_csv = tmp_path / "odo.csv"
    odo_csv.write_text(
        "sample_id,rel_path,slot,reading_km,meter_type,geo_tag_present\n"
        "o_1,x.jpg,,,,\n"
        "o_2,y.jpg,odometer,52410,ANALOG,true\n"
        "o_3,z.jpg,bonnet,,,false\n",
        encoding="utf-8",
    )
    odo_g = load_odo_golds(odo_csv)
    assert len(odo_g) == 2
    assert odo_g[0]["odometer"]["reading_km"] == 52410
    assert odo_g[1]["photo_checks"]["slot"] == "bonnet"
    assert odo_g[1]["photo_checks"]["geo_tag_present"] is False
