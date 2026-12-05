"""Tests for consulttrace.real.blind_exposure. All exports here are DUMMY FIXTURES (invented labels for invented ids);
they test the arithmetic only and are not human annotation results."""
from __future__ import annotations

import json
from pathlib import Path

from consulttrace.real import blind_exposure as be

ROOT = Path(__file__).resolve().parents[1]


def _exp(name: str, labels: dict) -> dict:
    return {"annotator": name, "mode": "blind",
            "labels": {sid: {"label": lab, "verified": True} for sid, lab in labels.items()}}


def test_agreement_with_and_without_exposed_statements():
    a = _exp("A", {"n#1": "CRITICAL", "n#2": "OTHER", "n#3": "HISTORY", "n#4": "CRITICAL"})
    b = _exp("B", {"n#1": "CRITICAL", "n#2": "OTHER", "n#3": "OTHER", "n#4": "OTHER"})
    res = be.run(a, b, exposed={"n#4"})
    assert res["n_common"] == 4 and res["n_exposed_in_common"] == 1
    al = res["all"]
    assert al["disagreements_6way"] == 2 and al["disagreements_binary"] == 1
    assert al["critical_a"] == 2 and al["critical_b"] == 1 and al["critical_both"] == 1
    assert abs(al["critical_positive_agreement"] - 2 / 3) < 1e-9
    wo = res["without_exposed"]
    assert wo["n"] == 3 and wo["disagreements_binary"] == 0 and wo["raw_agreement_binary"] == 1.0
    assert wo["class_counts_a"]["CRITICAL"] == 1


def test_unverified_labels_are_ignored():
    a = {"annotator": "A", "mode": "blind", "labels": {"n#1": {"label": "CRITICAL", "verified": False},
                                                       "n#2": {"label": "OTHER", "verified": True}}}
    assert be.verified_labels(a) == {"n#2": "OTHER"}


def test_exposed_list_points_at_blind_check_statements():
    ex = json.loads((ROOT / "annotation_tool" / "blind_check_exposed_statements.json").read_text(encoding="utf-8"))
    notes = set(ex["blind_check_notes"])
    assert len(notes) == 10
    assert ex["statements"] and all(s["statement_id"].split("#")[0] in notes for s in ex["statements"])
