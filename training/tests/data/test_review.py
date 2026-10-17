"""Tests for the human review sheet and turning reviewed pairs into patient groups."""
import json

import pytest

from dentseg.data.grouping import build_candidates, build_groups, finalize_groups, load_decisions
from dentseg.data.review_sheet import write_review_sheet


def test_build_groups_is_transitive():
    g = build_groups(["a", "b", "c", "d"], [("a", "b"), ("c", "b")])
    assert g["a"] == g["b"] == g["c"] != g["d"]


def test_group_ids_numbered_by_smallest_member():
    assert build_groups(["b", "a", "c"], [("b", "c")]) == {"a": "g00000", "b": "g00001", "c": "g00001"}


def test_load_decisions_rejects_unknown_ids(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"decisions": [{"a": "a", "b": "zzz", "same": True}]}))
    with pytest.raises(ValueError, match="zzz"):
        load_decisions(p, {"a", "b"})


def test_load_decisions_last_wins_and_order_normalised(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"decisions": [{"a": "b", "b": "a", "same": True},
                                           {"a": "a", "b": "b", "same": False}]}))
    assert load_decisions(p, {"a", "b"}) == {("a", "b"): False}


def test_finalize_treats_unsure_as_same(extracted, tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"reviewer": "t", "exported_at": "2026-10-17T00:00:00Z",
                             "decisions": [{"a": "000001", "b": "000006", "same": None},
                                           {"a": "000002", "b": "000003", "same": False}]}))
    report = finalize_groups(extracted, p)
    groups = json.loads((extracted / "groups.json").read_text())
    assert groups["000001"] == groups["000006"] and groups["000002"] != groups["000003"]
    assert report["n_unsure"] == 1 and report["n_different"] == 1 and report["n_repeat_images"] == 1
    assert json.loads((extracted / "prep_report.json").read_text())["grouping"]["n_groups"] == 5


def test_review_sheet_lists_selected_pairs(extracted):
    build_candidates(extracted, k=3, device="cpu", pretrained=False)
    html = write_review_sheet(extracted, min_inliers=0).read_text()
    assert "group_decisions.json" in html and "dentseg-review-v1" in html
    assert len(list((extracted / "grouping/review/pairs").glob("*.jpg"))) >= 1
