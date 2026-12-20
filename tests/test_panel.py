"""Tests of the AI judge panel tooling (consulttrace.panel): label-free packets, the test-set firewall, validation of
judge files, consensus / deliberation / every fallback path, the round-0 majority labels, kappa on known examples, the
real-phase label files, transcripts and the judge prompts.

All notes, statements and judge answers here are DUMMY FIXTURES built in a temporary folder; they exercise the code
paths only and are not panel results.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from consulttrace.panel import aggregate as agg
from consulttrace.panel import packets as pk
from consulttrace.panel import prompts as pr
from consulttrace.panel import stats as stx
from consulttrace.panel import transcripts as tr
from consulttrace.panel import validate as va
from consulttrace.panel.common import (JUDGES, LABELS, SUBTYPES, Decision, Phase, PanelError, decide, read_json,
                                       read_jsonl)

ROOT = Path(__file__).resolve().parents[1]
SECRETS = ("split-SECRET", "gen-SECRET", "toyology", "silver-SECRET")  # metadata that must never reach a packet
C, H, RO, DI, IP, O = LABELS


def crit(sub: str) -> tuple[str, str]:
    return ("CRITICAL", sub)


def same(label, sub=None) -> list:
    return [(label, sub)] * 5


# One script per statement: the five votes (judge order hospitalist, pcp, consultant, pharmacist, toc_nurse) of each
# round; a statement keeps its last listed round if it is still disputed later.
SCRIPT = {
    "u_other": [same(O)],
    "u_crit_sub_tie": [[crit("MONITORING"), crit("FOLLOW_UP_TEST"), crit("MONITORING"), crit("FOLLOW_UP_TEST"),
                        crit("RESTRICTION")]],
    "r1": [[crit("MED_START")] * 3 + [(IP, None)] * 2,
           [crit("MED_START")] * 4 + [crit("MED_CHANGE")]],
    "r2_minority": [[(IP, None)] * 3 + [crit("FOLLOW_UP_VISIT")] * 2,
                    [(IP, None)] * 3 + [crit("FOLLOW_UP_VISIT")] * 2,
                    same(*crit("FOLLOW_UP_VISIT"))],
    "r3": [[(H, None)] * 2 + [(O, None)] * 3, [(H, None)] * 2 + [(O, None)] * 3, [(H, None)] * 2 + [(O, None)] * 3,
           same(H)],
    "majority": [[crit("MONITORING")] * 3 + [(IP, None)] * 2],
    "tb_precedence": [[(H, None)] * 2 + [(O, None)] * 2 + [crit("RESTRICTION")]],
    "tb_side": [[crit("MED_START")] * 2 + [(IP, None)] * 2 + [(O, None)]],
    "tb_all_different": [[crit("MED_START"), (H, None), (RO, None), (DI, None), (O, None)]],
    "tb_done_vs_ruled_out": [[(RO, None)] * 2 + [(DI, None)] * 2 + [(IP, None)]],
    "u_other_2": [same(O)],
    "u_history": [same(H)],
}
EXPECT = {  # statement: (final label, subtype, source, rounds, r0-majority label, r0-majority source)
    "u_other": (O, None, "panel:unanimous_r0", 0, O, "panel_r0maj:unanimous"),
    "u_crit_sub_tie": (C, "FOLLOW_UP_TEST", "panel:unanimous_r0", 0, C, "panel_r0maj:unanimous"),
    "r1": (C, "MED_START", "panel:consensus_r1", 1, C, "panel_r0maj:majority"),
    "r2_minority": (C, "FOLLOW_UP_VISIT", "panel:consensus_r2", 2, IP, "panel_r0maj:majority"),
    "r3": (H, None, "panel:consensus_r3", 3, O, "panel_r0maj:majority"),
    "majority": (C, "MONITORING", "panel:majority", 3, C, "panel_r0maj:majority"),
    "tb_precedence": (H, None, "panel:majority_tiebreak", 3, H, "panel_r0maj:majority_tiebreak"),
    "tb_side": (IP, None, "panel:majority_tiebreak", 3, IP, "panel_r0maj:majority_tiebreak"),
    "tb_all_different": (H, None, "panel:majority_tiebreak", 3, H, "panel_r0maj:majority_tiebreak"),
    "tb_done_vs_ruled_out": (DI, None, "panel:majority_tiebreak", 3, DI, "panel_r0maj:majority_tiebreak"),
    "u_other_2": (O, None, "panel:unanimous_r0", 0, O, "panel_r0maj:unanimous"),
    "u_history": (H, None, "panel:unanimous_r0", 0, H, "panel_r0maj:unanimous"),
}
NAMES = list(SCRIPT)  # statement k of the toy notes plays NAMES[k]
SECTIONS = ("PMH", "EXAM", "PLAN", "PLAN")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_root(root: Path) -> dict[str, str]:
    """A toy project: 3 synthetic notes (4 statements each, with dataset labels and metadata), 2 real_dev and 1 real_test
    note (no labels) and silver labels. Returns {script name: synthetic statement id}."""
    syn, name_of = [], {}
    for k, name in enumerate(NAMES):
        nid, idx = f"syn-toy-{k // 4:05d}", k % 4
        sid = f"{nid}#{idx}"
        name_of[name] = sid
        syn.append({"statement_id": sid, "note_id": nid, "source": "synthetic", "split": "split-SECRET",
                    "specialty": "toyology", "generator": "gen-SECRET", "section": SECTIONS[idx],
                    "text": f"statement {idx} of toy note {k // 4} about drug {name}", "is_list_item": idx == 1,
                    "binary": int(k % 3 == 0), "type": C if k % 3 == 0 else RO, "subtype": "MONITORING" if k % 3 == 0 else None,
                    "planted": True, "item_id": "item-SECRET", "label_source": "kb"})
    syn.append({**syn[0], "statement_id": "syn-toy-09999#0", "note_id": "syn-toy-09999"})  # not in the sample
    _write_jsonl(root / "data/processed/synthetic_statements.jsonl", syn)
    sample = root / "data/synthetic/panel_validation/sample.json"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text(json.dumps({"note_ids": sorted({r["note_id"] for r in syn[:-1]}),
                                  "notes": [{"note_id": f"syn-toy-{n:05d}", "chosen_by": "share1_core" if n else
                                             "stratified_extra"} for n in range(3)]}))
    real, silver = [], []
    for nid, split, n in (("mts-d1", "real_dev", 3), ("mts-d2", "real_dev", 2), ("mts-t1", "real_test", 3)):
        for i in range(n):
            real.append({"statement_id": f"{nid}#{i}", "note_id": nid, "idx": i, "text": f"real {nid} line {i}",
                         "section": "PLAN", "is_list_item": False, "split": split, "start": 0, "end": 1})
            silver.append({"statement_id": f"{nid}#{i}", "label": C if i == 0 else O,
                           "subtype": "FOLLOW_UP_VISIT" if i == 0 else None, "uncertain": False, "source": "silver-SECRET"})
    _write_jsonl(root / "data/real/real80_statements.jsonl", real)
    _write_jsonl(root / "data/real/labels/real80_silver.jsonl", silver)
    return name_of


def write_freeze(root: Path) -> None:
    p = root / "results" / "final_freeze_manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"what": "toy freeze", "created_at": "2026-12-20T00:00:00+02:00", "systems": []}))


def answer_round(phase: Phase, r: int, votes_of) -> None:
    """Write every judge's answers of round r; votes_of(statement id, round) -> five (label, subtype)."""
    key = read_json(phase.key_file if r == 0 else phase.delib_key_file(r))
    for b in key["batches"]:
        for k, judge in enumerate(JUDGES):
            rows = []
            for sid in b["statement_ids"]:
                lab, sub = votes_of(sid, r)[k]
                if r == 0:
                    rows.append({"statement_id": sid, "label": lab, "subtype": sub, "confidence": "high",
                                 "reason": f"toy reason of {judge}"})
                else:
                    p = key["previous_votes"][sid][judge]
                    rows.append({"statement_id": sid, "label": lab, "subtype": sub,
                                 "changed": (lab, sub) != (p["label"], p["subtype"]),
                                 "argument": f"toy argument of {judge}, weighing the other view under §4 rule 4"})
            _write_jsonl(phase.judge_file(r, judge, b["batch"]), rows)


def run_syn_panel(root: Path) -> tuple[Phase, dict[str, str], list[dict]]:
    """The whole protocol on the toy synthetic notes, every round answered from SCRIPT."""
    name_of = make_root(root)
    by_sid = {sid: SCRIPT[name] for name, sid in name_of.items()}
    phase = Phase("syn", root)
    pk.build(phase, batch_size=2)
    votes_of = lambda sid, r: by_sid[sid][min(r, len(by_sid[sid]) - 1)]  # noqa: E731
    results = []
    for r in range(4):
        answer_round(phase, r, votes_of)
        results.append(agg.aggregate(phase, r))
    return phase, name_of, results


# ----------------------------------------------------------------------------------------------------------------
# packets and the firewall
# ----------------------------------------------------------------------------------------------------------------
def test_packets_contain_no_labels_or_metadata(tmp_path):
    make_root(tmp_path)
    phase = Phase("syn", tmp_path)
    key = pk.build(phase, batch_size=2)
    assert [len(b["note_ids"]) for b in key["batches"]] == [2, 1]
    text = "".join(phase.packet_file(b["batch"]).read_text() for b in key["batches"])
    key_text = phase.key_file.read_text()
    for token in LABELS + SUBTYPES + SECRETS + ("item-SECRET", "kb"):
        assert token not in text, token
    for token in LABELS + SUBTYPES + SECRETS:
        assert token not in key_text, token
    ids = [sid for b in key["batches"] for sid in b["statement_ids"]]
    assert len(ids) == 12 and all(text.count(f"[{sid}]") == 1 for sid in ids)
    assert "syn-toy-09999" not in text  # only the sample's notes
    assert "• " in text and "**PLAN**" in text  # list items and section headings are shown
    assert len(key["tasks"]) == 2 * len(JUDGES) and all("round0/" in t["output"] for t in key["tasks"])
    again = pk.build(phase, batch_size=2)  # deterministic: a rebuild is a no-op
    assert again["_written"] == 0
    with pytest.raises(PanelError):
        pk.build(phase, batch_size=3)  # a different packet set needs --force ...
    answer_round(phase, 0, lambda sid, r: same(O))
    with pytest.raises(PanelError, match="answers exist"):
        pk.build(phase, batch_size=3, force=True)  # ... and is refused once answers exist


def test_test_phase_refused_without_freeze_manifest(tmp_path):
    make_root(tmp_path)
    phase = Phase("test", tmp_path)
    with pytest.raises(PanelError, match="final_freeze_manifest"):
        pk.build(phase)
    with pytest.raises(PanelError, match="final_freeze_manifest"):
        from consulttrace.panel.common import load_notes
        load_notes(phase)
    assert not phase.packets_dir.exists()
    dev = pk.build(Phase("dev", tmp_path))  # real_dev needs no freeze; real_test notes never enter its packets
    dev_text = Phase("dev", tmp_path).packet_file(1).read_text()
    assert "mts-t1" not in dev_text and dev["n_notes"] == 2
    write_freeze(tmp_path)
    key = pk.build(phase)
    assert key["n_notes"] == 1 and key["freeze_manifest"]["sha256"]
    (tmp_path / "results" / "final_freeze_manifest.json").write_text("{}")  # a different manifest afterwards
    answer_round(phase, 0, lambda sid, r: same(O))
    with pytest.raises(PanelError, match="differs"):
        agg.aggregate(phase, 0)


# ----------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------
def test_validate_reports_every_problem_and_merges_a_fix(tmp_path, capsys):
    make_root(tmp_path)
    phase = Phase("syn", tmp_path)
    key = pk.build(phase, batch_size=2)
    ids = key["batches"][0]["statement_ids"]  # 8 statements
    good = lambda sid, **kw: {"statement_id": sid, "label": O, "subtype": None, "confidence": "low",  # noqa: E731
                              "reason": "a reason", **kw}
    path = phase.judge_file(0, "pcp", 1)
    lines = [json.dumps(good(ids[0])),
             json.dumps(good(ids[1], label="CRITICAL")),               # CRITICAL without subtype
             json.dumps(good(ids[2], subtype="MONITORING")),          # subtype on a non-critical label
             json.dumps(good(ids[3], confidence="sure")),             # bad confidence
             json.dumps(good(ids[4], reason=" ")),                    # empty reason
             json.dumps(good(ids[5])), json.dumps(good(ids[5])),      # duplicate
             json.dumps(good("syn-toy-77777#1")),                     # unknown id
             "{not json",                                             # unreadable line
             json.dumps(good(ids[7], reason=" ".join(["word"] * 25), extra=1))]  # ids[6] missing; warnings only
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    rep = va.validate_path(path, tmp_path)
    assert not rep.ok
    assert set(rep.valid) == {ids[0], ids[7]}
    assert set(rep.invalid) == {ids[1], ids[2], ids[3], ids[4]}
    assert rep.duplicates == [ids[5]] and rep.missing == [ids[6]] and rep.unknown == ["syn-toy-77777#1"]
    assert len(rep.parse_errors) == 1 and len(rep.warnings) == 2
    assert rep.rerun == ids[1:7]
    out = "\n".join(rep.lines())
    assert f"RERUN 6 ids: {' '.join(ids[1:7])}" in out
    assert va.main([str(path), "--root", str(tmp_path)]) == 1
    fix = tmp_path / "fix.jsonl"
    fix.write_text("".join(json.dumps(good(s)) + "\n" for s in ids[1:7] + [ids[0]]))  # ids[0] is not to be re-run
    merged, taken, rejected = va.merge(path, fix, tmp_path)
    assert merged.ok and taken == ids[1:7] and len(rejected) == 1
    assert (path.parent / "batch_01.jsonl.premerge1").exists() and (path.parent / "merge_log.jsonl").exists()
    reps = va.validate_round(phase, 0)
    assert sum(not r.exists for r in reps) == 2 * len(JUDGES) - 1
    capsys.readouterr()
    assert va.main(["--phase", "syn", "--round", "0", "--todo", "--quiet", "--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "TODO: 9 tasks to (re)run" in out and "judge id `hospitalist`" in out and "packets/batch_02.md" in out


def test_validate_deliberation_checks_changed_against_previous_answer():
    prev = {"s#1": (O, None), "s#2": (C, "MONITORING")}
    lines = [json.dumps({"statement_id": "s#1", "label": O, "subtype": None, "changed": True, "argument": "x"}),
             json.dumps({"statement_id": "s#2", "label": C, "subtype": "MED_START", "changed": True, "argument": "y"})]
    rep = va.validate_lines(lines, ["s#1", "s#2"], 1, prev)
    assert list(rep.invalid) == ["s#1"] and "changed=true" in rep.invalid["s#1"][0] and "s#2" in rep.valid
    rep = va.validate_lines([json.dumps({"statement_id": "s#1", "label": O, "subtype": None, "changed": "no",
                                         "argument": ""})], ["s#1"], 1, prev)
    assert len(rep.invalid["s#1"]) == 2  # changed not a boolean, empty argument


# ----------------------------------------------------------------------------------------------------------------
# decision rule, aggregation, deliberation packets, final labels
# ----------------------------------------------------------------------------------------------------------------
def test_decide_every_path():
    assert decide(same(O)) == Decision(O, None, "unanimous")
    assert decide([crit("MONITORING")] * 3 + [(IP, None)] * 2) == Decision(C, "MONITORING", "majority")
    assert decide([(O, None)] * 3 + [crit("MED_START")] * 2) == Decision(O, None, "majority")
    assert decide([(H, None)] * 2 + [(O, None)] * 2 + [crit("RESTRICTION")]) == Decision(H, None, "majority_tiebreak", True)
    assert decide([crit("MED_START")] * 2 + [(IP, None)] * 2 + [(O, None)]) == Decision(IP, None, "majority_tiebreak")
    assert decide([crit("MED_START"), (H, None), (RO, None), (DI, None), (O, None)]).label == H
    assert decide([(RO, None)] * 2 + [(DI, None)] * 2 + [(IP, None)]).label == DI
    assert decide([(O, None), (RO, None), (DI, None), (IP, None), (H, None)]).label == IP
    # subtype: plurality among the CRITICAL voters, ties in the fixed order
    assert decide([crit("RESTRICTION"), crit("MONITORING"), crit("MONITORING"), crit("RESTRICTION"),
                   crit("FOLLOW_UP_VISIT")]).subtype == "MONITORING"
    assert decide([crit("MED_CHANGE")] * 2 + [crit("MED_START")] * 2 + [(IP, None)]).subtype == "MED_START"
    with pytest.raises(ValueError):
        decide(same(O)[:4])


def test_full_protocol_every_path_and_r0_majority(tmp_path):
    phase, name_of, results = run_syn_panel(tmp_path)
    assert [r["action"] for r in results] == ["deliberation", "deliberation", "deliberation", "final"]
    assert [r["status"]["still_disputed"] for r in results] == [8, 7, 6, 5]
    rows = {r["statement_id"]: r for r in read_jsonl(phase.final_dir / "labels.jsonl")}
    r0 = {r["statement_id"]: r for r in read_jsonl(phase.final_dir / "labels_r0maj.jsonl")}
    assert len(rows) == len(r0) == 12
    for name, (lab, sub, src, rounds, r0lab, r0src) in EXPECT.items():
        row, r0row = rows[name_of[name]], r0[name_of[name]]
        assert (row["label"], row["subtype"], row["source"], row["rounds"]) == (lab, sub, src, rounds), name
        assert (r0row["label"], r0row["source"]) == (r0lab, r0src), name
        assert row["uncertain"] is False and row["unanimous_r0"] == (src == "panel:unanimous_r0")
        assert row["changed_by_deliberation"] == (lab != r0lab), name
    assert r0[name_of["r1"]]["subtype"] == "MED_START" and r0[name_of["majority"]]["subtype"] == "MONITORING"
    assert rows[name_of["r2_minority"]]["votes_r0"]["toc_nurse"] == "CRITICAL/FOLLOW_UP_VISIT"
    assert rows[name_of["r2_minority"]]["votes_final"] == {j: "CRITICAL/FOLLOW_UP_VISIT" for j in JUDGES}
    votes = read_jsonl(phase.final_dir / "votes.jsonl")
    assert len(votes) == 5 * (12 + 8 + 7 + 6) and not any("reason" in v or "argument" in v for v in votes)
    man = read_json(phase.final_dir / "manifest.json")
    assert man["counts"]["by_source"]["panel:majority_tiebreak"] == 4 and man["counts"]["rounds_run"] == 3
    assert len(man["rounds"]["3"]["answers"]) == len(JUDGES) * len(read_json(phase.delib_key_file(3))["batches"])
    assert not (tmp_path / "data/real/labels/real80_panel_dev.jsonl").exists()  # syn writes no pipeline label file
    again = agg.aggregate(phase, 3)  # deterministic: re-aggregating is a no-op
    assert again["manifest"]["_written"] == 0


def test_deliberation_packets_show_previous_answers_by_role(tmp_path):
    phase, name_of, _ = run_syn_panel(tmp_path)
    dkey = read_json(phase.delib_key_file(1))
    assert set(dkey["previous_votes"]) == {name_of[n] for n in EXPECT if EXPECT[n][3] > 0}
    md = phase.delib_packet_file(1, "pharmacist", 1).read_text()
    disputed = dkey["batches"][0]["statement_ids"]
    assert md.count("(you): ") == len(disputed) and md.count("Clinical pharmacist (you): ") == len(disputed)
    assert "toy reason of consultant" in md and "Consulting specialist: " in md
    for sid in disputed:
        assert md.count(f"**[{sid}]**") == 1 and md.count(f"#### [{sid}]") == 1
    for token in SECRETS + ("gen-", "claude", "gpt", "model"):
        assert token not in md.lower() if token.islower() else token not in md
    md2 = phase.delib_packet_file(2, "pcp", 1).read_text()
    assert "toy argument of hospitalist" in md2 and "toy reason" not in md2
    # an earlier answer edited after the packets were built is detected
    f = phase.judge_file(1, "pcp", 1)
    f.write_text(f.read_text().replace("toy argument of pcp", "edited argument of pcp", 1))
    with pytest.raises(PanelError, match="changed after"):
        agg.aggregate(phase, 2)


def test_incomplete_round_or_edited_packet_is_refused(tmp_path):
    make_root(tmp_path)
    phase = Phase("syn", tmp_path)
    pk.build(phase, batch_size=2)
    answer_round(phase, 0, lambda sid, r: same(O))
    packet = phase.packet_file(1)
    original = packet.read_text()
    packet.write_text(original + "\nan edited line\n")
    with pytest.raises(PanelError, match="packets are missing or differ"):
        agg.aggregate(phase, 0)
    packet.write_text(original)
    phase.judge_file(0, "toc_nurse", 2).unlink()
    with pytest.raises(PanelError, match="not complete"):
        agg.aggregate(phase, 0)


def test_statement_file_changed_after_the_packets_is_refused(tmp_path):
    make_root(tmp_path)
    phase = Phase("syn", tmp_path)
    pk.build(phase, batch_size=2)
    answer_round(phase, 0, lambda sid, r: [(O, None)] * 4 + [(H, None)])  # every statement disputed
    f = tmp_path / "data/processed/synthetic_statements.jsonl"
    f.write_text(f.read_text().replace("statement 0 of toy note 0", "statement 0 of an edited note 0"))
    with pytest.raises(PanelError, match="differ from those in the round-0 packets"):
        agg.aggregate(phase, 0)


def test_real_phases_write_pipeline_label_files(tmp_path):
    make_root(tmp_path)
    write_freeze(tmp_path)
    dev, test = Phase("dev", tmp_path), Phase("test", tmp_path)
    pk.build(dev)
    pk.build(test)
    answer_round(test, 0, lambda sid, r: same(O))
    with pytest.raises(PanelError, match="finalize phase dev first"):
        agg.aggregate(test, 0)
    answer_round(dev, 0, lambda sid, r: same(*crit("FOLLOW_UP_VISIT")) if sid.endswith("#0") else same(O))
    assert agg.aggregate(dev, 0)["action"] == "final"
    lab_dir = tmp_path / "data/real/labels"
    dev_rows = read_jsonl(lab_dir / "real80_panel_dev.jsonl")
    assert [r["statement_id"] for r in dev_rows] == [r["statement_id"] for r in read_jsonl(dev.final_dir / "labels.jsonl")]
    assert (lab_dir / "real80_panel_dev_r0maj.jsonl").exists()
    agg.aggregate(test, 0)
    merged = read_jsonl(lab_dir / "real80_panel.jsonl")
    canon = [r["statement_id"] for r in read_jsonl(tmp_path / "data/real/real80_statements.jsonl")]
    assert [r["statement_id"] for r in merged] == canon
    man = read_json(lab_dir / "real80_panel.manifest.json")
    assert man["n_statements"] == 8 and man["sha256"] == __import__("hashlib").sha256(
        (lab_dir / "real80_panel.jsonl").read_bytes()).hexdigest() and man["created"]
    assert len(read_jsonl(lab_dir / "real80_panel_r0maj.jsonl")) == 8
    assert man["files"]["real80_panel_r0maj.jsonl"] == __import__("hashlib").sha256(
        (lab_dir / "real80_panel_r0maj.jsonl").read_bytes()).hexdigest()
    s = stx.compute(dev)  # vs silver
    assert s["reference"]["name"] == "silver" and s["reference"]["final"]["critical"]["recall"] == 1.0


# ----------------------------------------------------------------------------------------------------------------
# statistics and transcripts
# ----------------------------------------------------------------------------------------------------------------
def test_kappa_on_known_examples():
    # Fleiss (1971) as worked on Wikipedia: 10 subjects, 14 raters, 5 categories -> kappa 0.210
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
             [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    items = [[c for c, k in zip("ABCDE", row) for _ in range(k)] for row in table]
    assert stx.fleiss_kappa(items) == pytest.approx(0.2099, abs=5e-4)
    # Cohen: 50 items, 20 yes-yes, 15 no-no, 5 yes-no, 10 no-yes -> po 0.7, pe 0.5, kappa 0.4
    a = ["y"] * 20 + ["n"] * 15 + ["y"] * 5 + ["n"] * 10
    b = ["y"] * 20 + ["n"] * 15 + ["n"] * 5 + ["y"] * 10
    assert stx.cohen_kappa(a, b) == pytest.approx(0.4)
    assert stx.cohen_kappa(["x"] * 3, ["x"] * 3) is None and stx.fleiss_kappa([["x"] * 5] * 4) is None
    p = stx.prf(["CRITICAL", "CRITICAL", "OTHER", "OTHER"], ["CRITICAL", "OTHER", "CRITICAL", "OTHER"])
    assert (p["recall"], p["precision"], p["f1"]) == (0.5, 0.5, 0.5)


def test_stats_and_transcripts_on_the_toy_panel(tmp_path):
    phase, name_of, _ = run_syn_panel(tmp_path)
    assert stx.main(["--phase", "syn", "--root", str(tmp_path)]) == 0
    s = read_json(phase.final_dir / "stats.json")
    assert s["round0"]["unanimous_6way"]["n"] == 4 and s["resolution"]["disputed_after_round0"] == 8
    assert s["resolution"]["fallback"] == {"majority": 1, "majority_tiebreak": 4, "tiebreak_precedence_used": 3}
    assert s["resolution"]["resolved_by_consensus_per_round"] == {"0": 4, "1": 1, "2": 1, "3": 1}
    assert s["deliberation"]["changed_by_deliberation"] == 2 and s["deliberation"]["minority_view_won"] == 2
    assert s["deliberation"]["per_judge"]["pharmacist"]["transitions"] == {"INPATIENT_PLAN -> CRITICAL": 1,
                                                                           "OTHER -> HISTORY": 1}
    assert s["deliberation"]["per_judge"]["toc_nurse"]["subtype_only_changes"] == 0
    assert s["reference"]["name"] == "dataset" and s["reference"]["final"]["n"] == 12
    assert set(s["reference"]["final_by_selection"]) == {"share1_core", "stratified_extra"}
    md = (phase.final_dir / "stats.md").read_text()
    assert "Fleiss" in md and "statement 0 of toy note" not in md  # text-free
    res = tr.build(phase, top=3)
    assert res["disputed"] == 8 and (phase.transcripts_dir / "index.md").exists()
    assert res["top"][0][2]["statement_id"] == name_of["r2_minority"]  # binary dispute won by the round-0 minority
    show = (phase.transcripts_dir / "showcase_candidates.md").read_text()
    assert "convinced the majority" in show and "statement 3 of toy note 0 about drug r2_minority" in show


# ----------------------------------------------------------------------------------------------------------------
# prompts
# ----------------------------------------------------------------------------------------------------------------
def test_judge_prompts_are_current_and_differ_only_in_the_role_paragraph():
    files = pr.build(ROOT)
    for p, data in files.items():
        assert p.read_bytes() == data, f"{p.name} is not current: python -m consulttrace.panel.prompts"
    guide = (ROOT / "docs/annotation_guidelines.md").read_text(encoding="utf-8").rstrip("\n")
    roles = pr.parse_roles((ROOT / "prompts/panel/roles.md").read_text(encoding="utf-8"))
    texts = {j: (ROOT / f"prompts/panel/judge_{j}.md").read_text(encoding="utf-8") for j in JUDGES}
    assert all(guide in t for t in texts.values())
    assert len({t.replace(roles[j], "") for j, t in texts.items()}) == 1
    assert all(f"Your judge id is `{j}`" in t for j, t in texts.items())
