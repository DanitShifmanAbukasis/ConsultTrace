"""Tests for the per-note flags of the synthetic read (tool v2): clinical_error and contradiction.

All inputs here are DUMMY FIXTURES built in memory (two invented readers, three invented notes). They exercise the code
paths only; they are not human annotation results and must never be reported as such.
"""
from __future__ import annotations

from consulttrace.eval import synthetic_human_read as shr

NOTES = {f"syn-test-0000{k}": {"generator": "gen-a", "split": "dev", "n": 1} for k in (1, 2, 3)}  # n = statements per note
STMTS = {f"{nid}#0": {"note_id": nid, "label": "OTHER", "type": "OTHER", "section": "", "text": "dummy", "src": "default",
                      "item_id": None} for nid in NOTES}


def _export(name: str, flags: dict, share: int = 1) -> dict:
    """A minimal synthetic-read export (dummy): every statement agreed, the given per-note flags."""
    return {"annotator": name, "mode": "synthetic_read", "share": share, "exported_at": "2026-12-01T00:00:00",
            "labels": {sid: {"label": "OTHER", "verified": True, "dataset_label": "OTHER"} for sid in STMTS},
            "notes": {nid: {"realism": 3, "comment": "", **flags.get(nid, {})} for nid in NOTES}}


def test_flag_parsing_accepts_bool_and_yes_no():
    assert shr._flag(True) is True and shr._flag(False) is False
    assert shr._flag("yes") is True and shr._flag("No") is False
    assert shr._flag(None) is None and shr._flag("maybe") is None and shr._flag(1) is None


def test_read_exports_keeps_flags_and_old_exports_still_load():
    new = _export("Reader A", {"syn-test-00001": {"clinical_error": True, "contradiction": False}})
    old = _export("Reader B", {})  # a tool-v1 export: no flags at all
    readers, warnings = shr.read_exports([new, old], ["a.json", "b.json"], STMTS)
    a = next(r for r in readers if r["reader"] == "Reader A")
    b = next(r for r in readers if r["reader"] == "Reader B")
    assert a["ratings"]["syn-test-00001"]["clinical_error"] is True
    assert a["ratings"]["syn-test-00001"]["contradiction"] is False
    assert a["ratings"]["syn-test-00002"]["clinical_error"] is None
    assert all(x["clinical_error"] is None and x["contradiction"] is None for x in b["ratings"].values())


def test_flags_block_rates_pairwise_agreement_and_agent():
    a = _export("Reader A", {"syn-test-00001": {"clinical_error": True, "contradiction": False},
                             "syn-test-00002": {"clinical_error": False, "contradiction": False},
                             "syn-test-00003": {"clinical_error": True, "contradiction": True}})
    b = _export("Reader B", {"syn-test-00001": {"clinical_error": True, "contradiction": False},
                             "syn-test-00002": {"clinical_error": True, "contradiction": False},
                             "syn-test-00003": {"clinical_error": True}})  # contradiction left unanswered
    readers, _ = shr.read_exports([a, b], ["a.json", "b.json"], STMTS)
    agent = {"syn-test-00001": {"clinical_error": True, "contradiction": True},
             "syn-test-00002": {"clinical_error": False, "contradiction": False}}
    res = shr.flags_block(readers, NOTES, agent)
    pooled = res["pooled"]["clinical_error"]
    assert (pooled["k"], pooled["n"]) == (5, 6)  # 2 + 3 yes over 6 reader x note answers
    assert res["pooled"]["contradiction"]["n"] == 5  # one answer missing
    pw = res["pairwise"][0]
    ce = pw["clinical_error"]
    assert (ce["n"], ce["both_yes"], ce["a_only"], ce["b_only"], ce["both_no"]) == (3, 2, 0, 1, 0)
    assert abs(ce["raw_agreement"] - 2 / 3) < 1e-9
    ct = pw["contradiction"]
    assert ct["n"] == 2 and ct["both_no"] == 2 and ct["raw_agreement"] == 1.0
    va = res["vs_agent"]["clinical_error"]  # reader x note pairs on the notes the agent rated (2 notes x 2 readers)
    assert va["n"] == 4 and va["both_yes"] == 2 and va["a_only"] == 1 and va["both_no"] == 1


def test_markdown_has_the_note_level_section_only_when_answered():
    a = _export("Reader A", {"syn-test-00001": {"clinical_error": True, "contradiction": False}})
    readers, _ = shr.read_exports([a], ["a.json"], STMTS)
    res = {"note_flags": shr.flags_block(readers, NOTES)}
    blk = res["note_flags"]
    assert blk["pooled"]["clinical_error"]["n"] == 1
    # and an export without flags gives an empty block (no section in the report)
    readers0, _ = shr.read_exports([_export("Reader B", {})], ["b.json"], STMTS)
    blk0 = shr.flags_block(readers0, NOTES)
    assert all(b["n"] == 0 for b in blk0["pooled"].values())


def test_run_and_markdown_end_to_end_with_dummy_exports():
    a = _export("Reader A", {"syn-test-00001": {"clinical_error": True, "contradiction": False}})
    b = _export("Reader B", {"syn-test-00001": {"clinical_error": False, "contradiction": False}})
    res = shr.run([a, b], STMTS, NOTES, ["a.json", "b.json"])
    md = shr.to_markdown(res, {"notes_file": "dummy", "qa_review": None})
    assert "Note-level checks (tool v2)" in md
    assert "both answered" in md  # the reader-vs-reader line
    assert res["overlap"] and res["overlap"][0]["n"] == len(STMTS)  # both readers checked the same statements
