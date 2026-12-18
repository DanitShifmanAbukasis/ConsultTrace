"""Tests of the open-weight panel check (consulttrace.panel.open_weight_check) without a model: one-note packets read
back from the round-0 packets, reply parsing with the panel validator and the single retry, the round-0 rule on the
open-weight votes (no imputed labels) and the note-level bootstrap. All notes and answers are DUMMY FIXTURES."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from consulttrace.panel import open_weight_check as ow
from consulttrace.panel import packets as pk
from consulttrace.panel.common import JUDGES, Phase, PanelError, decide


def make_dev(root: Path) -> Phase:
    rows = []
    for nid, split, n in (("mts-d1", "real_dev", 3), ("mts-d2", "real_dev", 2), ("mts-t1", "real_test", 2)):
        for i in range(n):
            rows.append({"statement_id": f"{nid}#{i}", "note_id": nid, "text": f"toy {nid} line {i}", "split": split,
                         "section": "PLAN" if i else "", "is_list_item": i == 1})
    p = root / "data/real/real80_statements.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    phase = Phase("dev", root)
    pk.build(phase, batch_size=2)
    return phase


def line(sid: str, label: str = "OTHER", subtype=None) -> str:
    return json.dumps({"statement_id": sid, "label": label, "subtype": subtype, "confidence": "high", "reason": "toy"})


def test_one_note_packets_reproduce_the_round0_packets(tmp_path):
    phase = make_dev(tmp_path)
    key, tasks = ow.load_tasks(phase)
    assert [t.note_id for t in tasks] == key["batches"][0]["note_ids"]  # real_dev only, packet order
    packet = phase.packet_file(1).read_text(encoding="utf-8")
    for t in tasks:
        body = [ln for ln in t.packet.split("\n") if ln.startswith(("- [", "**"))]
        assert body and all(ln in packet.split("\n") for ln in body) and len(body) >= len(t.ids)
        assert "mts-t1" not in t.packet
    phase.packet_file(1).write_text(packet.replace("toy mts-d1 line 2", "edited"), encoding="utf-8")
    with pytest.raises(PanelError, match="differs from the packet"):
        ow.load_tasks(phase)


def test_reply_parsing_retry_and_unanswered():
    ids = ["n#1", "n#2", "n#3", "n#4"]
    reply = "\n".join(["Here are my labels:", "```jsonl", line("n#1"), line("n#2", "CRITICAL"),  # no subtype: invalid
                       line("n#3") + ",", line("n#3"), "```"])  # n#3 twice, n#4 missing
    rep = ow.check_reply(reply, ids)
    assert list(rep.valid) == ["n#1"] and rep.rerun == ["n#2", "n#3", "n#4"] and not rep.parse_errors
    msgs = ow.retry_messages([{"role": "user", "content": "packet"}], reply, rep)
    assert msgs[-2] == {"role": "assistant", "content": reply}
    assert "RERUN 3 ids: n#2 n#3 n#4" in msgs[-1]["content"] and "WARNING" not in msgs[-1]["content"]
    retry = "\n".join([line("n#1", "HISTORY"), line("n#2", "CRITICAL", "MED_START"), line("n#3", "BOGUS")])
    answers, still = ow.merge_retry(rep, retry)
    assert answers["n#1"]["label"] == "OTHER"  # only the RERUN ids are taken from the retry
    assert answers["n#2"]["subtype"] == "MED_START" and still == ["n#3", "n#4"]  # never imputed
    assert ow.merge_retry(rep, None)[1] == ["n#2", "n#3", "n#4"]
    arr = json.dumps([json.loads(line("n#1")), json.loads(line("n#2"))])
    assert list(ow.check_reply(f"```json\n{arr}\n```", ["n#1", "n#2"]).valid) == ["n#1", "n#2"]


def test_round0_rule_on_open_weight_votes_and_bootstrap():
    c = ("CRITICAL", "MONITORING")
    script = {"a": [("OTHER", None)] * 5, "b": [c, c, c, ("INPATIENT_PLAN", None), ("OTHER", None)],
              "c": [("HISTORY", None)] * 2 + [("OTHER", None)] * 2 + [("CRITICAL", "MED_START")], "d": [c] * 5}
    votes = {j: {s: v[k] for s, v in script.items()} for k, j in enumerate(JUDGES)}
    del votes["pharmacist"]["d"]
    decisions, lacking = ow.panel_round0(votes, list(script))
    assert lacking == {"d": ["pharmacist"]} and set(decisions) == {"a", "b", "c"}
    for s in decisions:
        assert decisions[s] == decide(script[s])
    assert (decisions["b"].label, decisions["b"].kind) == ("CRITICAL", "majority")
    assert (decisions["c"].label, decisions["c"].kind) == ("HISTORY", "majority_tiebreak")
    ids = [f"n{k}#{i}" for k in range(4) for i in range(5)]
    ref = {s: ("CRITICAL", "MED_START") if s.endswith("#0") else ("OTHER", None) for s in ids}
    note_of = {s: s.partition("#")[0] for s in ids}
    ci = ow.bootstrap(ids, note_of, ref, dict(ref), n=50, seed=1)
    assert ci["kappa_binary"] == {"lo": 1.0, "hi": 1.0, "defined_in": 50}
    assert ow.bootstrap(ids, note_of, ref, dict(ref), n=50, seed=1) == ci
