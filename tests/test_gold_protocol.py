"""Gold-labelling protocol: gold set (rules a-f), blind
subset, double-labelled sample, label-free rater files, the test-set firewall, the gold-blind merge with blind-check
labels and adjudication, the freeze manifest, and the agreement report."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path

import pytest

from consulttrace.real import finalize_labels as fl
from consulttrace.real import human_agreement as ha
from consulttrace.real import systems_freeze as sfz

ROOT = Path(__file__).resolve().parents[1]
_BUILD = []


def _build_module():
    if not _BUILD:
        spec = importlib.util.spec_from_file_location("build_annotation_tool", ROOT / "scripts" / "build_annotation_tool.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BUILD.append(mod)
    return _BUILD[0]


# one note: (statement, segmenter section, silver, A, B); a label is (label, subtype, uncertain)
TEXT = ("HISTORY OF PRESENT ILLNESS:\nHe has chest pain. He was started on apixaban. She smokes. He felt dizzy. "
        "He is tired. Check labs.\n\nMEDICATIONS:\nOn admission:\n1. Aspirin 81 mg daily.\n\n"
        "ALLERGIES:\nTo medications are listed as:\n1. Penicillin.\n\nPLAN:\nDiagnosis is pneumonia.\n")
O, H = ("OTHER", None, False), ("HISTORY", None, False)
HPI = "HISTORY OF PRESENT ILLNESS"
SPEC = [("He has chest pain.", HPI, O, O, O),                                       # outside
        ("He was started on apixaban.", HPI, *[("CRITICAL", "MED_START", False)] * 3),  # c
        ("She smokes.", HPI, O, O, H),                                              # d: A != B (both plain)
        ("He felt dizzy.", HPI, ("OTHER", None, True), O, O),                       # d: silver uncertain
        ("He is tired.", HPI, O, ("OTHER", None, True), O),                         # d: A uncertain
        ("Check labs.", HPI, O, ("INPATIENT_PLAN", None, False), O),                # c (A only) + d
        ("Aspirin 81 mg daily.", "ON ADMISSION", H, H, H),                          # b: sub-header of MEDICATIONS
        ("Penicillin.", "TO MEDICATIONS ARE LISTED AS", H, H, H),                   # outside: an allergy list
        ("Diagnosis is pneumonia.", "PLAN", O, O, O)]                               # a
EXPECTED = {"n1#1": "c", "n1#2": "d", "n1#3": "d", "n1#4": "d", "n1#5": "cd", "n1#6": "b", "n1#8": "a"}


def _fixture():
    note = {"id": "n1", "sample_name": "Test note", "specialty": "cardiology", "specialty_group": "core",
            "split": "real_dev", "text": TEXT}
    stmts, silver, A, B, pos = [], {}, {}, {}, 0
    for k, (text, sec, s, a, b) in enumerate(SPEC):
        start = TEXT.index(text, pos)
        pos = start + len(text)
        sid = f"n1#{k}"
        stmts.append({"statement_id": sid, "note_id": "n1", "idx": k, "start": start, "end": pos, "text": text,
                      "section": sec, "split": "real_dev", "segv1_statement_id": sid})
        for d, (lab, sub, unc) in ((silver, s), (A, a), (B, b)):
            d[sid] = {"statement_id": sid, "label": lab, "subtype": sub, "uncertain": unc, "comment": ""}
    return [note], stmts, silver, A, B


def test_gold_set_rules_and_bare_flag_in_the_tool():
    notes, stmts, silver, A, B = _fixture()
    gold = fl.gold_set(notes, stmts, silver, A, B, sample=False)
    assert gold == EXPECTED                                                   # each rule a-d; n1#0 and n1#7 outside
    build = _build_module()
    sv = {sid: dict(build.compact(r, keep_comment=False), src="agreed") for sid, r in silver.items()}
    _, plain = build.build_records(notes, stmts, sv, A, B, set())
    _, flagged = build.build_records(notes, stmts, sv, A, B, set(), set(gold))
    for before, after in zip(plain, flagged):
        added = {k: v for k, v in after.items() if before.get(k) != v}
        # the embedded gold-set information is a bare 1: no label, no rule, the same for every reason
        assert added == ({"gs": 1} if after["id"] in gold else {})


def test_gold_set_rules_e_and_f():
    notes, stmts, silver, A, B = _fixture()
    gold = fl.gold_set(notes, stmts, silver, A, B, flagged={"n1#0", "n1#8"})
    assert gold["n1#0"] == "e" and gold["n1#8"] == "ae"                        # flagged by a system (pooling)
    assert gold["n1#7"] == "f"                    # pool of 1: max(ceil(1/10), 5 c/d-only) capped at 1 -> the decoy
    big = [{"id": "m", "split": "real_dev", "text": " ".join(f"S{k}." for k in range(25))}]
    st = [{"statement_id": f"m#{k}", "note_id": "m", "start": 4 * k if k < 10 else 40 + 5 * (k - 10),
           "end": 0, "section": "HPI", "split": "real_dev"} for k in range(25)]
    for x in st:
        x["end"] = x["start"] + len(f"S{x['statement_id'].split('#')[1]}.")
    sil = {x["statement_id"]: {"label": "OTHER", "uncertain": False} for x in st}
    sil["m#0"] = {"label": "CRITICAL", "subtype": "MED_START", "uncertain": False}   # one c-only statement
    g = fl.gold_set(big, st, sil, {}, {})
    f = sorted(i for i, r in g.items() if r == "f")
    assert len(f) == 3                                      # 24 left: one in ten rounded up = 3 > 1 c/d-only statement
    assert f == sorted(fl.gold_set(big, list(reversed(st)), sil, {}, {}).keys() - {"m#0"})  # seeded, order-free


def test_rule_e_reads_every_listed_system_and_refuses_a_missing_one(tmp_path):
    for name, preds in (("sys_a", {"n#0": 1, "n#1": 0}), ("sys_b", {"n#1": 0, "n#2": 1}), ("sys_c", {})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "real_dev.jsonl").write_text(
            "".join(json.dumps({"statement_id": i, "pred": p}) + "\n" for i, p in preds.items()))
    (tmp_path / "sys_c" / "real_dev.jsonl").unlink()             # a folder without its real_dev predictions
    ok = fl.system_flags([tmp_path / "sys_a", tmp_path / "sys_b"], "real_dev")
    assert ok["flagged"] == {"n#0": ["sys_a"], "n#2": ["sys_b"]} and len(ok["files"]) == 2
    for absent in (tmp_path / "sys_c", tmp_path / "sys_d"):        # empty folder, no folder: never skipped silently
        with pytest.raises(fl.MissingSystems, match=rf"missing for 1 of 3: .*{absent.name}"):
            fl.system_flags([tmp_path / "sys_a", absent, tmp_path / "sys_b"], "real_dev")


def _notes(n_dev=(10, 5, 5), n_test=(31, 14, 15)):   # (core, heldout, other): the composition of the 80 real notes
    groups = ("core", "heldout", "other")
    out = []
    for split, counts in (("real_dev", n_dev), ("real_test", n_test)):
        for g, c in zip(groups, counts):
            out += [{"id": f"{split}-{g}-{i}", "split": split, "specialty_group": g} for i in range(c)]
    return out


def test_blind_subset_is_real_dev_only_stratified_and_deterministic():
    notes = _notes()
    blind = fl.blind_subset(notes)
    assert len(blind) == 10 and all(i.startswith("real_dev-") for i in blind)       # no test note is opened
    assert sorted(i.split("-")[1] for i in blind).count("core") == 5                # 10 / 5 / 5 dev notes -> 5 core
    shuffled = notes[:]
    random.Random(1).shuffle(shuffled)
    assert set(fl.blind_subset(shuffled)) == set(blind)
    assert _build_module().pick_blind_subset(notes, 10) == blind


def test_double_sample_is_the_blind_check_plus_stratified_test_notes():
    notes = _notes()
    double = fl.double_sample(notes)
    strata = sorted((i.split("-")[0], i.split("-")[1]) for i in double if i.startswith("real_test"))
    assert len(double) == 25 and set(fl.blind_subset(notes)) <= set(double)   # the blind check is double-labelled
    assert {s: strata.count(s) for s in set(strata)} == {
        ("real_test", "core"): 8, ("real_test", "other"): 4, ("real_test", "heldout"): 3}
    shuffled = notes[:]
    random.Random(2).shuffle(shuffled)
    assert set(fl.double_sample(shuffled)) == set(double)


# ---------------------------------------------------------------------------------------------------- rater files
@pytest.mark.skipif(not (ROOT / "data" / "real" / "real80.jsonl").exists(),
                    reason="needs the git-ignored MTSamples files (data/real/real80.jsonl, real80_statements.jsonl; README §7): "
                           "the rater pages are built from the real notes")
def test_rater_files_are_label_free_and_hold_no_test_note():
    build = _build_module()
    ctx = build.prepare()
    test_ids = [n["id"] for n in ctx["notes"] if n["split"] == "real_test"]
    maint, _ = build.build_page("maintainer", ctx)
    assert all(m in maint for m in ('"sv":', '"a":{', '"l":"CRITICAL"'))        # the markers do detect label data
    pages = {k: build.build_page(k, ctx)[0] for k in ("blind-check", "gold")}
    shipped = {k: ROOT / "annotation_tool" / f for k, f in build.BUILD_FILES.items() if k != "maintainer"}
    pages |= {f"shipped {k}": p.read_text(encoding="utf-8") for k, p in shipped.items() if p.exists()}
    snippets = build.label_snippets(ctx["A"], ctx["B"])
    assert len(snippets) >= 20                                                  # adjudicator rationales, A/B comments
    for kind, page in pages.items():
        for marker in ('"sv":', '"a":{', '"b":{', '"src":', '"why":', '"l":"CRITICAL"', '"l":"OTHER"',
                       '"st":"MED_START"', '"silver_counts"', '"gold_rules"', *snippets):
            assert marker not in page, f"{kind}: {marker!r}"
        assert not [t for t in test_ids if f'"{t}#' in page or f'"id":"{t}"' in page], f"{kind}: a real_test note"
        meta = json.loads(re.search(r'id="ct-data">(.*?)</script>', page, re.S).group(1))["meta"]
        assert meta["label_free"] is True and "review" not in meta["modes"] and meta["test_notes_locked"] is True
    assert not [t for t in test_ids if f'"{t}#' in maint]                         # locked: not in the maintainer file


def test_unlocking_test_notes_needs_a_systems_freeze_manifest():
    build = _build_module()
    with pytest.raises(SystemExit):
        build.main(["--build", "gold", "--unlock-test-notes"])                    # no manifest: refused before any write
    man = sfz.build_manifest(["results/predictions/llm_gptoss120b_zero"], created_at="2026-12-31T09:00:00+02:00")
    sysrec = man["systems"][0]
    f = ROOT / "results/predictions/llm_gptoss120b_zero/real_test.jsonl"
    assert sysrec["prediction_files"]["results/predictions/llm_gptoss120b_zero/real_test.jsonl"] == \
        hashlib.sha256(f.read_bytes()).hexdigest()
    assert sysrec["checkpoint_dir"] is None and sfz.verify_predictions(man) == []
    sysrec["prediction_files"]["results/predictions/llm_gptoss120b_zero/real_test.jsonl"] = "0" * 64
    assert sfz.verify_predictions(man) == ["results/predictions/llm_gptoss120b_zero/real_test.jsonl"]


# ---------------------------------------------------------------------------------------------------- merge
def _merge_fixture(split="real_dev"):
    rows = [("d#0", "nd", "OTHER"), ("d#1", "nd", "OTHER"), ("d#2", "nd", "INPATIENT_PLAN"), ("d#3", "nd", "OTHER"),
            ("s#0", "ns", "HISTORY"), ("s#1", "ns", "OTHER")]
    stmts = [{"statement_id": i, "note_id": n, "split": split, "section": "PLAN", "text": f"text {i}"} for i, n, _ in rows]
    silver = {i: {"statement_id": i, "label": lab, "subtype": None, "uncertain": False, "source": "agreed"} for i, _, lab in rows}
    gold = {"d#0": "a", "d#1": "a", "d#2": "c", "s#0": "b"}                  # d#3 and s#1 are outside the gold set
    return stmts, silver, gold, {"nd"}                                     # note nd is in the double-labelled sample


def _gexport(name, labels, gold, mode="gold_blind", a1=(), split="real_dev", exported_at="2026-12-28T10:00:00Z", **tool):
    tool = {"segmenter": "seg_v3", "label_free": True, "test_notes_locked": split == "real_dev",
            "built_at": "2026-12-20T10:00:00+02:00", "gold_set_versions": {split: fl.gold_set_version(gold)}} | tool
    obj = {"annotator": name, "mode": mode, "exported_at": exported_at, "revealed": False, "tool": tool,
           "labels": {sid: {"label": lab, "subtype": sub, "uncertain": False, "verified": True, "gold_set": True,
                            "a1_only": sid in a1} for sid, (lab, sub) in labels.items()}}
    raw = json.dumps(obj).encode()
    return {"path": f"{name}.json", "sha256": hashlib.sha256(raw).hexdigest(), "obj": obj}


def test_gold_blind_merge_adjudication_outside_set_and_manifest_hash():
    stmts, silver, gold, double = _merge_fixture()
    danit = _gexport("Danit", {"d#0": ("CRITICAL", "MED_START"), "d#1": ("OTHER", None), "d#2": ("INPATIENT_PLAN", None),
                               "s#0": ("HISTORY", None)}, gold)
    david = _gexport("David", {"d#0": ("CRITICAL", "MED_START"), "d#1": ("HISTORY", None),
                               "d#2": ("INPATIENT_PLAN", None)}, gold)
    with pytest.raises(fl.GoldRefused, match=r"1 human-human disagreement\(s\)[\s\S]*\"statement_id\": \"d#1\""):
        fl.merge_gold_blind([danit, david], stmts, silver, gold, double, ["real_dev"])
    adj = [{"statement_id": "d#1", "label": "OTHER", "subtype": None, "adjudicator": "Dr. Cohen",
            "rationale": "a diagnosis line (guidelines 4.8)"}]
    with pytest.raises(fl.GoldRefused, match="no adjudicator named"):
        fl.merge_gold_blind([danit, david], stmts, silver, gold, double, ["real_dev"], [dict(adj[0], adjudicator="")])
    merged = fl.merge_gold_blind([danit, david], stmts, silver, gold, double, ["real_dev"], adj)
    by = {r["statement_id"]: r for r in merged["rows"]}
    assert (by["d#0"]["label"], by["d#0"]["subtype"], by["d#0"]["source"]) == ("CRITICAL", "MED_START", "human_agreed:Danit+David")
    assert (by["d#1"]["label"], by["d#1"]["source"], by["d#1"]["human_labels"]) == \
        ("OTHER", "human_adjudicated:Dr. Cohen", {"Danit": "OTHER", "David": "HISTORY"})
    assert (by["s#0"]["source"], by["s#0"]["gold_set"], by["s#0"]["gold_rules"]) == ("human:Danit", True, "b")
    assert [(by[i]["label"], by[i]["source"]) for i in ("d#3", "s#1")] == \
        [("OTHER", fl.OUTSIDE_SOURCE), ("OTHER", fl.OUTSIDE_SOURCE)]          # outside the gold set: silver kept
    ds = merged["stats"]["double_sample"]
    assert (ds["both_labelled"], ds["agreed"], ds["label_disagreements"], ds["adjudicated"]) == (3, 2, 1, 1)
    # refused: a Review-mode export (anchored), a gold-set statement nobody labelled, a stale gold set, the maintainer file
    review = _gexport("Danit", {}, gold, mode="review")
    with pytest.raises(fl.GoldRefused, match="anchored"):
        fl.merge_gold_blind([review, danit, david], stmts, silver, gold, double, ["real_dev"], adj)
    lazy = _gexport("Danit", {"d#0": ("CRITICAL", "MED_START"), "d#1": ("OTHER", None), "d#2": ("INPATIENT_PLAN", None)}, gold)
    with pytest.raises(fl.GoldRefused, match=r"1 gold-set statements have no human label.*ns \(1\)"):
        fl.merge_gold_blind([lazy, david], stmts, silver, gold, double, ["real_dev"], adj)
    with pytest.raises(fl.GoldRefused, match="the current one is"):
        fl.merge_gold_blind([danit, david], stmts, silver, dict(gold, **{"d#3": "f"}), double, ["real_dev"], adj)
    maint = _gexport("Danit", {"d#0": ("CRITICAL", "MED_START")}, gold, label_free=False)
    with pytest.raises(fl.GoldRefused, match="embeds the silver"):
        fl.merge_gold_blind([maint, david], stmts, silver, gold, double, ["real_dev"], adj)
    # freeze: the manifest records the SHA-256 of the exact bytes written, and every export with its hash
    data = fl.gold_bytes(merged["rows"])
    man = fl.build_manifest(data, fl.OUT / "real80_gold_real_dev.jsonl", phase=1, splits=["real_dev"], merged=merged,
                            rows=merged["rows"], split_of={s["statement_id"]: "real_dev" for s in stmts}, protocol={},
                            inputs={}, adjudication_file={"path": "adj.jsonl", "sha256": "f" * 64})
    assert man["gold_sha256"] == hashlib.sha256(data).hexdigest() and man["n_statements"] == 6
    assert [(e["path"], e["sha256"]) for e in man["exports"]] == [("Danit.json", danit["sha256"]), ("David.json", david["sha256"])]
    assert man["adjudication"]["adjudicators"] == ["Dr. Cohen"] and fl.OUTSIDE_SOURCE in man["provenance"]
    assert man["stats"]["by_split"]["real_dev"]["sources"] == {"human": 1, "human_adjudicated": 1, "human_agreed": 2,
                                                                 fl.OUTSIDE_SOURCE: 2}


def test_phase1_firewall_refuses_unlocked_builds_and_test_labels():
    stmts, silver, gold, double = _merge_fixture()
    stmts.append({"statement_id": "t#0", "note_id": "nt", "split": "real_test", "section": "PLAN", "text": "t"})
    silver["t#0"] = {"label": "OTHER", "subtype": None, "uncertain": False, "source": "agreed"}
    ok = {"d#0": ("OTHER", None), "d#1": ("OTHER", None), "d#2": ("OTHER", None), "s#0": ("OTHER", None)}
    david = _gexport("David", {k: ok[k] for k in ("d#0", "d#1", "d#2")}, gold)
    unlocked = _gexport("Danit", ok, gold, test_notes_locked=False)
    with pytest.raises(fl.GoldRefused, match="not made with the real_test notes locked"):
        fl.merge_gold_blind([unlocked, david], stmts, silver, gold, double, ["real_dev"])
    with_test = _gexport("Danit", ok | {"t#0": ("OTHER", None)}, gold)
    with pytest.raises(fl.GoldRefused, match="1 verified real_test labels in phase 1"):
        fl.merge_gold_blind([with_test, david], stmts, silver, gold, double, ["real_dev"])
    assert fl.merge_gold_blind([_gexport("Danit", ok, gold), david], stmts, silver, gold, double, ["real_dev"])["rows"]


def test_phase2_needs_a_systems_freeze_that_predates_the_build():
    stmts, silver, gold, _ = _merge_fixture("real_test")
    freeze = {"path": "results/final_freeze_manifest.json", "sha256": "a" * 64, "created_at": "2027-01-10T09:00:00+02:00"}
    labels = {"d#0": ("OTHER", None), "d#1": ("OTHER", None), "d#2": ("OTHER", None), "s#0": ("OTHER", None)}
    good = dict(split="real_test", built_at="2027-01-11T09:00:00+02:00", systems_freeze_sha256="a" * 64)
    run = lambda e, fz=freeze: fl.merge_gold_blind([e], stmts, silver, gold, set(), ["real_test"], phase=2,  # noqa: E731
                                                    systems_freeze=fz)
    with pytest.raises(fl.GoldRefused, match="needs the systems-freeze manifest"):
        run(_gexport("Danit", labels, gold, **good), None)
    with pytest.raises(fl.GoldRefused, match="carries systems-freeze"):
        run(_gexport("Danit", labels, gold, **(good | {"systems_freeze_sha256": "b" * 64})))
    with pytest.raises(fl.GoldRefused, match="not after the systems freeze"):
        run(_gexport("Danit", labels, gold, **(good | {"built_at": "2027-01-09T09:00:00+02:00"})))
    rows = run(_gexport("Danit", labels, gold, **good))["rows"]
    assert {r["source"] for r in rows if r["gold_set"]} == {"human:Danit"}


def test_blind_check_exports_are_the_gold_of_the_blind_notes_only():
    stmts, silver, gold, _ = _merge_fixture()           # nd = a blind-check note (double-labelled), ns = a gold-tool note
    blind_labels = {"d#0": ("CRITICAL", "FOLLOW_UP_TEST"), "d#1": ("OTHER", None), "d#2": ("INPATIENT_PLAN", None),
                    "d#3": ("OTHER", None)}
    bc = lambda name, lab, **kw: _gexport(name, lab, gold, mode="blind", **({"exported_at": "2026-12-22T10:00:00Z"} | kw))  # noqa: E731
    danit, david = bc("Danit", blind_labels), bc("David", blind_labels | {"d#1": ("HISTORY", None)})
    gold_tool = _gexport("Danit", {"s#0": ("HISTORY", None)}, gold)
    adj = [{"statement_id": "d#1", "label": "OTHER", "adjudicator": "Dr. Cohen", "rationale": "an impression line"}]
    kw = dict(blind_notes={"nd"}, reveal_at="2026-12-25T09:00:00+02:00")
    merged = fl.merge_gold_blind([danit, david, gold_tool], stmts, silver, gold, {"nd"}, ["real_dev"], adj, **kw)
    by = {r["statement_id"]: r for r in merged["rows"]}
    assert by["d#0"]["source"] == "human_blind_check:Danit+David" and by["d#0"]["subtype"] == "FOLLOW_UP_TEST"
    assert by["d#1"]["source"] == "human_blind_check_adjudicated:Dr. Cohen" and by["s#0"]["source"] == "human:Danit"
    assert by["d#3"]["source"] == fl.OUTSIDE_SOURCE                      # labelled in the blind check, but outside the set
    with pytest.raises(fl.GoldRefused, match="outside the blind-check subset"):
        fl.merge_gold_blind([bc("Danit", blind_labels | {"s#0": ("OTHER", None)}), david, gold_tool], stmts, silver, gold,
                            {"nd"}, ["real_dev"], adj, **kw)
    with pytest.raises(fl.GoldRefused, match="not before the first silver reveal"):
        fl.merge_gold_blind([bc("Danit", blind_labels, exported_at="2026-12-26T10:00:00Z"), david, gold_tool], stmts,
                            silver, gold, {"nd"}, ["real_dev"], adj, **kw)
    with pytest.raises(fl.GoldRefused, match="their gold comes from the blind check"):
        fl.merge_gold_blind([danit, david, _gexport("Danit", {"s#0": ("HISTORY", None), "d#0": ("OTHER", None)}, gold)],
                            stmts, silver, gold, {"nd"}, ["real_dev"], adj, **kw)


def test_merge_refuses_critical_without_subtype_and_bulk_labels():
    stmts, silver, gold, double = _merge_fixture()
    labels = {"d#0": ("OTHER", None), "d#1": ("OTHER", None), "d#2": ("OTHER", None), "s#0": ("CRITICAL", None)}
    david = _gexport("David", {k: labels[k] for k in ("d#0", "d#1", "d#2")}, gold)
    with pytest.raises(fl.GoldRefused, match="CRITICAL labels without a subtype"):
        fl.merge_gold_blind([_gexport("Danit", labels, gold), david], stmts, silver, gold, double, ["real_dev"])
    bulk = _gexport("Danit", labels | {"s#0": ("OTHER", None)}, gold)
    bulk["obj"]["labels"]["s#0"]["bulk"] = True
    with pytest.raises(fl.GoldRefused, match="bulk-applied labels"):
        fl.merge_gold_blind([bulk, david], stmts, silver, gold, double, ["real_dev"])


def test_gold_blind_merge_carries_a1_only_flags():
    stmts, silver, gold, double = _merge_fixture()
    med = ("CRITICAL", "MED_START")
    danit = _gexport("Danit", {"d#0": med, "d#1": med, "d#2": ("INPATIENT_PLAN", None), "s#0": ("CRITICAL", "MED_CHANGE")},
                     gold, a1={"d#0", "d#1", "d#2", "s#0"})                  # also (wrongly) on a non-CRITICAL label
    david = _gexport("David", {"d#0": med, "d#1": ("OTHER", None), "d#2": ("INPATIENT_PLAN", None)}, gold)
    adj = [{"statement_id": "d#1", "label": "OTHER", "subtype": None, "adjudicator": "Dr. Cohen", "rationale": "home list"}]
    merged = fl.merge_gold_blind([danit, david], stmts, silver, gold, double, ["real_dev"], adj)
    by = {r["statement_id"]: r for r in merged["rows"]}
    assert (by["d#0"]["a1_only"], by["d#0"]["human_a1_only"]) == (True, {"Danit": True, "David": False})  # agreed
    assert (by["d#1"]["a1_only"], by["d#1"]["human_a1_only"]) == (False, {"Danit": True, "David": False})  # adjudicated OTHER
    assert [by[i]["a1_only"] for i in ("d#2", "s#0", "d#3")] == [False, True, False]  # non-CRITICAL; one rater; outside
    assert fl.split_stats(merged["rows"], {s["statement_id"]: "real_dev" for s in stmts})["real_dev"]["gold_critical_a1_only"] == 2
    assert merged["stats"]["double_sample"]["a1_flags_where_all_raters_said_critical"] == \
        {"both_critical": 1, "all_flagged": 0, "some_flagged": 1, "none_flagged": 0}


# ---------------------------------------------------------------------------------------------------- agreement report
def test_human_agreement_gold_blind_double_sample_and_review_changes():
    stmts, silver, gold, double = _merge_fixture()
    st = {s["statement_id"]: s for s in stmts}
    sv = {i: (r["label"], None) for i, r in silver.items()}
    danit = _gexport("Danit", {"d#0": ("CRITICAL", "MED_START"), "d#1": ("OTHER", None), "d#2": ("INPATIENT_PLAN", None),
                               "s#0": ("HISTORY", None)}, gold)["obj"]
    david = _gexport("David", {"d#0": ("CRITICAL", "MED_START"), "d#1": ("HISTORY", None), "d#2": ("INPATIENT_PLAN", None),
                               "s#0": ("OTHER", None)}, gold)["obj"]       # s#0 is shared but not in the double sample
    for e in (danit, david):
        e["labels"].update({i: {"label": None, "verified": False, "gold_set": False} for i in ("d#3", "s#1")})
    review = {"annotator": "Danit", "mode": "review", "exported_at": "2026-12-01T10:00:00Z", "tool": {},
              "labels": {"d#2": {"label": "CRITICAL", "subtype": "FOLLOW_UP_TEST", "verified": True},
                         "d#3": {"label": "OTHER", "verified": True}}}
    res = ha.run([danit, david, review], st, sv, double_notes=double, silver_splits={"real_dev"})
    g = res["gold_blind"]
    assert g["gold_set"]["n"]["all"] == 4 and g["coverage"]["labelled_by_anyone"]["real_dev"] == 4
    pair = g["pairs"][0]
    assert pair["subsets"]["all"]["n"] == 3 and pair["n_shared_outside_double_sample"] == 1
    assert pair["subsets"]["all"]["kappa_binary"] == 1.0 and pair["subsets"]["all"]["n_disagreements"] == 1
    d = g["raters"]["Danit (gold)"]["vs_silver"]["real_dev"]
    assert d["n"] == 4 and d["confusion"]["matrix"][fl.LABELS.index("OTHER")][fl.LABELS.index("CRITICAL")] == 1
    assert res["review_changes"]["Danit (review)"]["all"] == {"n_verified": 2, "n_changed": 1, "n_changed_binary": 1,
                                                             "n_subtype_only": 0}
    md = ha.to_markdown(res)
    assert "## Gold (blind) protocol" in md and "## Review mode: labels changed vs silver" in md


def test_human_agreement_withholds_silver_until_frozen_and_reports_bulk_and_miss_rate():
    stmts, silver, gold, double = _merge_fixture()
    gold = dict(gold, **{"d#3": "f", "s#1": "f"})                        # the random outside sample (rule f)
    st = {s["statement_id"]: s for s in stmts}
    sv = {i: (r["label"], None) for i, r in silver.items()}
    labels = {"d#0": ("OTHER", None), "d#1": ("CRITICAL", "MED_START"), "d#2": ("OTHER", None), "d#3": ("CRITICAL", "FOLLOW_UP_TEST"),
              "s#0": ("HISTORY", None), "s#1": ("OTHER", None)}
    danit = _gexport("Danit", labels, gold)["obj"]
    david = _gexport("David", {k: labels[k] for k in ("d#0", "d#1", "d#2", "d#3")}, gold)["obj"]
    review = {"annotator": "David", "mode": "review", "exported_at": "2026-12-01T10:00:00Z", "tool": {"label_free": False},
              "labels": {"d#0": {"label": "OTHER", "verified": True, "bulk": True}, "d#1": {"label": "OTHER", "verified": True}}}
    protocol = {"gold": gold, "double": double, "blind": set()}
    res = ha.run([danit, david, review], st, sv, protocol=protocol)        # nothing frozen yet
    assert res["vs_silver"]["Danit (gold_blind)"]["all"]["n"] == 0 and res["gold_blind"]["raters"]["Danit (gold)"]["vs_silver"]["all"]["n"] == 0
    assert res["silver_policy"]["withheld"]["Danit (gold_blind)"] == ["real_dev", "real_test"]
    assert res["gold_blind"]["outside_sample"]["real_dev"] == {"withheld": True} and ha.reveals(res) == []
    md = ha.to_markdown(res)
    assert "| Danit (gold_blind) | real_dev | withheld until that phase's gold is frozen |" in md
    assert "### Danit (gold_blind) vs silver" not in md and "### David (review) vs silver — all notes" in md
    by = {r["rater"]: r for r in res["raters"]}
    assert (by["David (review)"]["n_bulk"], by["David (review)"]["bulk_share"]) == (1, 0.5)
    res = ha.run([danit, david, review], st, sv, protocol=protocol, show_silver=True)
    assert res["silver_policy"]["show_silver_override"] is True and "--show-silver was used" in ha.to_markdown(res)
    o = res["gold_blind"]["outside_sample"]["real_dev"]                  # d#3 CRITICAL by both, s#1 OTHER: 1 of 2
    assert (o["n_sample"], o["n_labelled"], o["human_critical"]) == (2, 2, 1) and o["wilson95"] == pytest.approx(
        [0.0945, 0.9055], abs=1e-3)
    assert ha.reveals(res) == ["real_dev"]
    frozen = ha.run([danit, david], st, sv, protocol=protocol, silver_splits={"real_dev"})
    assert frozen["vs_silver"]["Danit (gold_blind)"]["real_dev"]["n"] == 6 and not frozen["silver_policy"]["show_silver_override"]


def test_human_agreement_a1_flag_agreement_and_a1_only_counts():
    ids = [f"d#{k}" for k in range(5)]
    st = {i: {"statement_id": i, "note_id": "nd", "split": "real_dev", "section": "MEDICATIONS", "text": i} for i in ids}
    sv, gold, med = {i: ("OTHER", None) for i in ids}, {i: "b" for i in ids}, ("CRITICAL", "MED_START")
    danit = _gexport("Danit", {i: med for i in ids}, gold, a1={"d#0", "d#1", "d#4"})["obj"]
    david = _gexport("David", {**{i: med for i in ids[:4]}, "d#4": ("HISTORY", None)}, gold, a1={"d#0"})["obj"]
    res = ha.run([danit, david], st, sv, double_notes={"nd"})
    f = res["gold_blind"]["pairs"][0]["a1_flag"]["real_dev"]      # flags where both said CRITICAL: TT, TF, FF, FF
    assert (f["n_both_critical"], f["both_flagged"], f["a_only"], f["b_only"], f["neither"]) == (4, 1, 1, 0, 2)
    assert f["kappa"] == pytest.approx(0.5) and f["positive_agreement"] == pytest.approx(2 / 3)
    assert res["gold_blind"]["a1"]["pooled_from_exports"]["real_dev"] == {"critical": 4, "a1_only": 2, "unresolved_critical": 1}
    frozen = [{"statement_id": i, "label": "CRITICAL", "a1_only": i in ("d#0", "d#1", "d#4")} for i in ids]
    res = ha.run([danit, david], st, sv, double_notes={"nd"}, gold_rows=frozen)
    assert res["gold_blind"]["a1"]["frozen_gold"]["real_dev"] == {"critical": 5, "a1_only": 3}
    assert "### A1-only flags" in ha.to_markdown(res)
