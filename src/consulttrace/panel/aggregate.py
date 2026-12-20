"""Consensus of the AI judge panel after a round: deliberation packets for the next round, or the final labels.

Protocol (docs/panel_protocol.md):
  round 0      the five judges label every statement independently. A statement with the same label from all five
               ("unanimous 6-way label"; subtypes may differ) is final: source panel:unanimous_r0.
  rounds 1..3  every other statement is disputed. Each judge gets a deliberation packet: per note with disputes the
               full numbered note once, then each disputed statement with the five previous-round answers (label,
               subtype, reason or argument) attributed by role. A statement unanimous after round r is final:
               source panel:consensus_r{r}.
  fallback     still split after round 3: a label with >= 3 of 5 votes wins (panel:majority); otherwise the binary
               majority (CRITICAL vs not) picks the side and its most frequent label wins, ties broken by the fixed
               precedence CRITICAL > INPATIENT_PLAN > HISTORY > OTHER > DONE_INPATIENT > RULED_OUT
               (panel:majority_tiebreak).
  subtype      of a final CRITICAL label: plurality among the CRITICAL voters of the deciding round; ties in the order
               MED_START, MED_CHANGE, FOLLOW_UP_TEST, FOLLOW_UP_VISIT, MONITORING, RESTRICTION.
  r0 majority  sensitivity label set without deliberation: the same rule applied to the round-0 votes.

`--round R` reads and validates every answer of rounds 0..R (all must be complete and valid), recomputes the state from
them, checks that the deliberation packets of rounds 1..R were built from exactly these answers (file hashes), then
  * writes the deliberation packets of round R+1 (if statements are still disputed and R < 3), or
  * finalizes: final/labels.jsonl, final/labels_r0maj.jsonl, final/votes.jsonl (every vote of every round, text-free),
    final/manifest.json (SHA-256 of every packet, answer file, key, prompt and output); for phase dev also
    data/real/labels/real80_panel_dev.jsonl (+ _r0maj); for phase test the merge of the final dev and test labels,
    data/real/labels/real80_panel.jsonl (+ _r0maj) and real80_panel.manifest.json.
Label rows: statement_id, label, subtype, uncertain (always false), source, votes_r0 and votes_final ({judge:
"LABEL" or "CRITICAL/SUBTYPE"}), rounds (deliberation rounds taken: 0..3), unanimous_r0, changed_by_deliberation (the
final label differs from the round-0 majority label).

Re-running a step with the same answers is a no-op. Outputs that would change are refused unless --force; deliberation
packets are never replaced once answers to them exist.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.aggregate --phase syn|dev|test --round 0|1|2|3 [--force]
"""
from __future__ import annotations

import argparse
import collections
import sys
from dataclasses import dataclass, field

from consulttrace.panel.common import (FILES, JUDGES, LABEL_PRECEDENCE, MAX_ROUNDS, PROTOCOL_VERSION,
                                       R0MAJ_SOURCES, ROLE_TITLES, ROOT, SRC_MAJORITY, SRC_TIEBREAK,
                                       SRC_UNANIMOUS_R0, SUBTYPE_ORDER, VALIDATE_CMD, Decision, Phase, PanelError,
                                       Writes, batch_name, check_freeze_unchanged, chunks, decide, is_unanimous,
                                       iter_jsonl, judge_prompt, json_bytes, jsonl_bytes, key_statement_ids,
                                       launch_message, load_notes_checked, now, prompt_hashes, read_json, read_jsonl,
                                       read_key, render_note, sha256_bytes, sha256_file, show, src_consensus,
                                       DELIBERATION_PROMPT)
from consulttrace.panel.validate import validate_file


@dataclass
class State:
    phase: Phase
    key: dict
    order: list[str]                                   # every statement id, packet order
    note_of: dict[str, str]
    votes: dict[int, dict[str, dict[str, dict]]]       # round -> statement id -> judge -> answer
    resolved: dict[str, tuple[int, Decision]]          # statement id -> (deciding round, decision)
    open: list[str]                                    # still disputed after the last round read
    upto: int
    delib_keys: dict[int, dict] = field(default_factory=dict)


def _answer(rec: dict, r: int) -> dict:
    lab = rec["label"]
    out = {"label": lab, "subtype": rec["subtype"] if lab == "CRITICAL" else None}
    if r == 0:
        out.update(confidence=rec["confidence"], reason=" ".join(str(rec["reason"]).split()))
    else:
        out.update(changed=rec["changed"], argument=" ".join(str(rec["argument"]).split()))
    return out


def _pairs(by_judge: dict[str, dict]) -> list[tuple[str, str | None]]:
    return [(by_judge[j]["label"], by_judge[j]["subtype"]) for j in JUDGES]


def answer_files(phase: Phase, key_r: dict, r: int) -> list:
    return [phase.judge_file(r, j, b["batch"]) for b in key_r["batches"] for j in JUDGES]


def load_round_votes(phase: Phase, key_r: dict, r: int) -> dict[str, dict[str, dict]]:
    """Every answer of round r, validated against the round's key; refuses incomplete or invalid files."""
    votes: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    problems = []
    pv = key_r.get("previous_votes")
    for batch in key_r["batches"]:
        ids = batch["statement_ids"]
        for judge in JUDGES:
            prev = None if r == 0 else {sid: (pv[sid][judge]["label"], pv[sid][judge]["subtype"]) for sid in ids}
            path = phase.judge_file(r, judge, batch["batch"])
            rep = validate_file(path, ids, r, prev, phase.rel(path))
            if not rep.ok:
                problems.append(rep.lines(verbose=False)[0] + (f" (re-run {len(rep.rerun)} ids)" if rep.exists else ""))
                continue
            for sid, rec in rep.valid.items():
                votes[sid][judge] = _answer(rec, r)
    if problems:
        raise PanelError(f"round {r} is not complete and valid ({len(problems)} of {len(key_r['batches']) * len(JUDGES)} "
                         f"files):\n  " + "\n  ".join(problems) + f"\nDetails: python -m consulttrace.panel.validate "
                         f"--phase {phase.name} --round {r}")
    return votes


def check_packets(phase: Phase, packets: dict[str, str], what: str) -> None:
    """The packets the judges answered must still be the ones whose hashes the key recorded."""
    bad = [p for p, digest in packets.items() if not (phase.root / p).exists() or sha256_file(phase.root / p) != digest]
    if bad:
        raise PanelError(f"{len(bad)} {what} packets are missing or differ from their key (e.g. {bad[0]}): packets must "
                         "not change after they are built")


def load_state(phase: Phase, upto: int) -> State:
    if not 0 <= upto <= MAX_ROUNDS:
        raise PanelError(f"round must be 0..{MAX_ROUNDS}")
    key = read_key(phase)
    check_freeze_unchanged(phase, key)
    check_packets(phase, {b["packet"]: b["packet_sha256"] for b in key["batches"]}, "round-0")
    order = key_statement_ids(key)
    note_of = {sid: sid.rpartition("#")[0] for sid in order}
    votes = {0: load_round_votes(phase, key, 0)}
    resolved: dict[str, tuple[int, Decision]] = {}
    open_ = []
    for sid in order:
        pairs = _pairs(votes[0][sid])
        if is_unanimous(pairs):
            resolved[sid] = (0, decide(pairs))
        else:
            open_.append(sid)
    st = State(phase, key, order, note_of, votes, resolved, open_, 0)
    for r in range(1, upto + 1):
        if not st.open:
            raise PanelError(f"no statement was disputed after round {r - 1}: the phase was finalized after round "
                             f"{r - 1} (python -m consulttrace.panel.aggregate --phase {phase.name} --round {r - 1})")
        kf = phase.delib_key_file(r)
        if not kf.exists():
            raise PanelError(f"{phase.rel(kf)} not found: build the round-{r} packets first "
                             f"(python -m consulttrace.panel.aggregate --phase {phase.name} --round {r - 1})")
        dkey = read_json(kf)
        if key_statement_ids(dkey) != st.open:
            raise PanelError(f"{phase.rel(kf)} does not list the statements disputed after round {r - 1} as recomputed "
                             f"from the answers: re-run aggregate --round {r - 1}")
        changed = [f for f, digest in dkey["inputs"].items()
                   if not (phase.root / f).exists() or sha256_file(phase.root / f) != digest]
        if changed:
            raise PanelError(f"answers of earlier rounds changed after the round-{r} packets were built ({changed[:3]}): "
                             f"the packets showed other answers. Move the round-{r}+ answers away and re-run aggregate "
                             f"--round {r - 1} --force")
        for sid in st.open:
            for j in JUDGES:
                a, b = dkey["previous_votes"][sid][j], st.votes[r - 1][sid][j]
                if (a["label"], a["subtype"]) != (b["label"], b["subtype"]):
                    raise PanelError(f"{phase.rel(kf)}: previous vote of {j} on {sid} differs from the round-{r - 1} "
                                     "answers")
        check_packets(phase, {p["path"]: p["sha256"] for b in dkey["batches"] for p in b["packets"].values()},
                      f"round-{r}")
        st.delib_keys[r] = dkey
        st.votes[r] = load_round_votes(phase, dkey, r)
        still = []
        for sid in st.open:
            pairs = _pairs(st.votes[r][sid])
            if is_unanimous(pairs):
                st.resolved[sid] = (r, decide(pairs))
            else:
                still.append(sid)
        st.open, st.upto = still, r
    return st


# ----------------------------------------------------------------------------------------------------------------
# deliberation packets
# ----------------------------------------------------------------------------------------------------------------
def _vote_text(v: dict) -> str:
    return f"{v['label']} / {v['subtype']}" if v["label"] == "CRITICAL" and v["subtype"] else v["label"]


def render_deliberation(r: int, b: int, n_batches: int, judge: str, notes: list[tuple[str, list[dict]]],
                        disputed: set[str], prev: dict[str, dict[str, dict]]) -> str:
    n_disp = sum(s["statement_id"] in disputed for _, st in notes for s in st)
    what = "reason" if r == 1 else "argument"
    lines = [f"# ConsultTrace AI judge panel · deliberation round {r} of {MAX_ROUNDS} · packet {batch_name(b)} "
             f"({b} of {n_batches}) · your role: {ROLE_TITLES[judge]}", "",
             f"{n_disp} disputed statements in {len(notes)} notes. For each note: the full note once (disputed statement "
             f"ids in bold), then each disputed statement with the five answers of round {r - 1} (label, subtype, "
             f"{what}) by role; your own answer is marked \"(you)\". Answer every disputed statement id of this packet "
             "exactly once.", ""]
    for k, (nid, stmts) in enumerate(notes, 1):
        here = [s for s in stmts if s["statement_id"] in disputed]
        lines += [f"## Note {k} of {len(notes)} · {nid} · {len(here)} disputed of {len(stmts)} statements", "",
                  "### Full note", ""]
        lines += render_note(stmts, bold=disputed)
        lines += ["", f"### Disputed statements ({len(here)})", ""]
        for s in here:
            sid = s["statement_id"]
            lines += [f"#### [{sid}]", "", f"Section: {s['section'] or '(no section heading)'}",
                      f"> {'• ' if s['is_list_item'] else ''}{s['text']}", "", f"Answers of round {r - 1}:", ""]
            for j in JUDGES:
                v = prev[sid][j]
                lines.append(f"- {ROLE_TITLES[j]}{' (you)' if j == judge else ''}: {_vote_text(v)} — "
                             f"{v['reason'] if r == 1 else v['argument']}")
            lines.append("")
    lines += [f"— end of packet {batch_name(b)}: {n_disp} disputed statements —", ""]
    return "\n".join(lines)


def status_counts(st: State) -> dict:
    c = collections.Counter(r for r, _ in st.resolved.values())
    return {"statements": len(st.order), **{f"resolved_round{r}": c.get(r, 0) for r in range(st.upto + 1)},
            "still_disputed": len(st.open)}


def write_deliberation(st: State, r: int, force: bool = False) -> dict:
    phase, key = st.phase, st.key
    disputed = set(st.open)
    open_notes = {st.note_of[sid] for sid in st.open}
    want_notes = [nid for b in key["batches"] for nid in b["note_ids"] if nid in open_notes]
    notes = load_notes_checked(phase, key, want_notes)
    groups = chunks(want_notes, key["batch_size"])
    prev = st.votes[r - 1]
    writes = Writes(force)
    batches, tasks = [], []
    for b, nids in enumerate(groups, 1):
        sids = [s["statement_id"] for nid in nids for s in notes[nid] if s["statement_id"] in disputed]
        packets = {}
        for judge in JUDGES:
            md = render_deliberation(r, b, len(groups), judge, [(nid, notes[nid]) for nid in nids], disputed,
                                     prev).encode("utf-8")
            path = phase.delib_packet_file(r, judge, b)
            writes.add(path, md)
            packets[judge] = {"path": phase.rel(path), "sha256": sha256_bytes(md)}
            out = phase.rel(phase.judge_file(r, judge, b))
            tasks.append({"judge": judge, "batch": b, "prompts": [judge_prompt(judge), DELIBERATION_PROMPT],
                          "packet": phase.rel(path), "output": out, "validate": VALIDATE_CMD.format(output=out),
                          "launch": launch_message(judge, r, phase.rel(path), out)})
        batches.append({"batch": b, "name": batch_name(b), "note_ids": nids, "statement_ids": sids,
                        "packets": packets})
    inputs = {phase.rel(f): sha256_file(f) for rr in range(r)
              for f in answer_files(phase, key if rr == 0 else st.delib_keys[rr], rr)}
    dkey = {"what": f"ConsultTrace AI judge panel: deliberation packets of round {r} (statement ids and previous votes; "
                    "the reasons and arguments are in the packets)",
            "protocol": PROTOCOL_VERSION, "phase": phase.name, "round": r, "created_at": now(),
            "batch_size": key["batch_size"], "n_disputed": len(st.open), "n_notes": len(want_notes),
            "status_before": status_counts(st), "inputs": inputs,
            "previous_votes": {sid: {j: {"label": prev[sid][j]["label"], "subtype": prev[sid][j]["subtype"]}
                                     for j in JUDGES} for sid in st.open},
            "batches": batches, "tasks": tasks}
    writes.add(phase.delib_key_file(r), json_bytes(dkey))
    d = phase.delib_dir(r)
    stale = [p for p in d.rglob("batch_*.md") if p not in writes.queue] if d.is_dir() else []
    answers = sorted(phase.round_dir(r).rglob("batch_*.jsonl")) if phase.round_dir(r).is_dir() else []
    if (writes.conflicts() or stale) and answers:
        raise PanelError(f"refused: answers to the round-{r} packets exist in {phase.rel(phase.round_dir(r))}, and the "
                         "packets would change. Move those answers away first.")
    if stale and not force:
        raise PanelError(f"{len(stale)} round-{r} packet files of an earlier build would be left over; use --force")
    dkey["_written"], dkey["_unchanged"] = writes.commit(phase.root)
    for p in stale:
        p.unlink()
    return dkey


# ----------------------------------------------------------------------------------------------------------------
# final labels
# ----------------------------------------------------------------------------------------------------------------
def final_rows(st: State) -> tuple[list[dict], list[dict], list[dict]]:
    """(final label rows, round-0 majority rows, vote rows); requires that nothing is open or the last round is 3."""
    if st.open and st.upto < MAX_ROUNDS:
        raise PanelError(f"{len(st.open)} statements are still disputed after round {st.upto}")
    rows, r0rows, vrows = [], [], []
    for sid in st.order:
        v0 = st.votes[0][sid]
        d0 = decide(_pairs(v0))
        if sid in st.resolved:
            r, d = st.resolved[sid]
            source = SRC_UNANIMOUS_R0 if r == 0 else src_consensus(r)
        else:
            r, d = MAX_ROUNDS, decide(_pairs(st.votes[MAX_ROUNDS][sid]))
            source = SRC_MAJORITY if d.kind == "majority" else SRC_TIEBREAK
        votes_r0 = {j: show(v0[j]["label"], v0[j]["subtype"]) for j in JUDGES}
        vf = st.votes[r][sid]
        rows.append({"statement_id": sid, "label": d.label, "subtype": d.subtype, "uncertain": False, "source": source,
                     "votes_r0": votes_r0, "votes_final": {j: show(vf[j]["label"], vf[j]["subtype"]) for j in JUDGES},
                     "rounds": r, "unanimous_r0": r == 0, "changed_by_deliberation": d.label != d0.label})
        r0rows.append({"statement_id": sid, "label": d0.label, "subtype": d0.subtype, "uncertain": False,
                       "source": R0MAJ_SOURCES[d0.kind], "votes_r0": votes_r0, "unanimous_r0": d0.kind == "unanimous"})
        for rr in sorted(st.votes):
            if sid not in st.votes[rr]:
                continue
            for j in JUDGES:
                v = st.votes[rr][sid][j]
                extra = {"confidence": v["confidence"]} if rr == 0 else {"changed": v["changed"]}
                vrows.append({"statement_id": sid, "round": rr, "judge": j, "label": v["label"],
                              "subtype": v["subtype"], **extra})
    return rows, r0rows, vrows


def _merge_test(st: State, rows: list[dict], r0rows: list[dict], writes: Writes) -> dict:
    """Phase test: final dev + final test labels in the order of data/real/real80_statements.jsonl (all 80 notes)."""
    phase = st.phase
    dev = Phase("dev", phase.root)
    dev_files = [dev.final_dir / "labels.jsonl", dev.final_dir / "labels_r0maj.jsonl", dev.final_dir / "manifest.json"]
    if not all(f.exists() for f in dev_files):
        raise PanelError(f"phase test merges the final dev labels: finalize phase dev first ({dev.rel(dev_files[0])})")
    dev_rows, dev_r0 = read_jsonl(dev_files[0]), read_jsonl(dev_files[1])
    canon = [r["statement_id"] for r in iter_jsonl(phase.path("real_statements"))]
    merged = {r["statement_id"]: r for r in dev_rows + rows}
    merged_r0 = {r["statement_id"]: r for r in dev_r0 + r0rows}
    if len(merged) != len(dev_rows) + len(rows) or set(merged) != set(canon) or set(merged_r0) != set(canon):
        raise PanelError("the final dev and test labels do not cover every real statement exactly once")
    lab_dir = phase.path("labels_dir")
    data = jsonl_bytes(merged[sid] for sid in canon)
    data_r0 = jsonl_bytes(merged_r0[sid] for sid in canon)
    writes.add(lab_dir / "real80_panel.jsonl", data)
    writes.add(lab_dir / "real80_panel_r0maj.jsonl", data_r0)
    # "created", "sha256" (of real80_panel.jsonl), "n_statements" and "files" ({name in data/real/labels/: sha256}) are
    # what the test lock (consulttrace.eval.test_lock) checks before any metric on real_test
    man = {"created": now(), "sha256": sha256_bytes(data), "n_statements": len(canon),
           "files": {"real80_panel.jsonl": sha256_bytes(data), "real80_panel_r0maj.jsonl": sha256_bytes(data_r0)},
           "what": "ConsultTrace AI judge panel labels of the 80 real notes (real_dev + real_test), docs/panel_protocol.md",
           "protocol": PROTOCOL_VERSION, "n_by_split": {"real_dev": len(dev_rows), "real_test": len(rows)},
           "sources": {"dev": {"labels": dev.rel(dev_files[0]), "sha256": sha256_file(dev_files[0]),
                               "final_manifest_sha256": sha256_file(dev_files[2])},
                       "test": {"labels": phase.rel(phase.final_dir / "labels.jsonl"), "sha256": sha256_bytes(jsonl_bytes(rows))}},
           "freeze_manifest": st.key.get("freeze_manifest")}
    writes.add(lab_dir / "real80_panel.manifest.json", json_bytes(man))
    return man


def _hashes(phase: Phase, paths) -> dict[str, str]:
    return {phase.rel(p): sha256_file(p) for p in sorted(paths) if p.exists()}


def finalize(st: State, force: bool = False) -> dict:
    phase = st.phase
    rows, r0rows, vrows = final_rows(st)
    fd = phase.final_dir
    outputs = {fd / "labels.jsonl": jsonl_bytes(rows), fd / "labels_r0maj.jsonl": jsonl_bytes(r0rows),
               fd / "votes.jsonl": jsonl_bytes(vrows)}
    writes = Writes(force)
    for p, data in outputs.items():
        writes.add(p, data)
    if phase.name == "dev":
        lab_dir = phase.path("labels_dir")
        writes.add(lab_dir / "real80_panel_dev.jsonl", outputs[fd / "labels.jsonl"])
        writes.add(lab_dir / "real80_panel_dev_r0maj.jsonl", outputs[fd / "labels_r0maj.jsonl"])
    elif phase.name == "test":
        _merge_test(st, rows, r0rows, writes)
    rounds = {}
    for r in range(st.upto + 1):
        key_r = st.key if r == 0 else st.delib_keys[r]
        entry = {"answers": _hashes(phase, answer_files(phase, key_r, r)),
                 "merge_logs": _hashes(phase, phase.round_dir(r).rglob("merge_log.jsonl"))}
        if r:
            entry["deliberation_key"] = _hashes(phase, [phase.delib_key_file(r)])
            entry["deliberation_packets"] = _hashes(phase, phase.delib_dir(r).rglob("batch_*.md"))
        rounds[str(r)] = entry
    p_now = prompt_hashes(phase.root)
    count = lambda xs, f: dict(sorted(collections.Counter(f(x) for x in xs).items()))  # noqa: E731
    manifest = {
        "what": f"ConsultTrace AI judge panel: final labels of phase {phase.name} and the hashes of every input",
        "protocol": PROTOCOL_VERSION, "phase": phase.name, "created_at": now(),
        "rules": {"judges": list(JUDGES), "role_titles": ROLE_TITLES, "max_rounds": MAX_ROUNDS,
                  "consensus": "all five judges give the same label (6-way; subtypes may differ)",
                  "fallback": "after round 3: a label with >= 3 of 5 votes; else the binary majority (CRITICAL vs not) "
                              "and the most frequent label of the winning side, ties by label_precedence",
                  "label_precedence": list(LABEL_PRECEDENCE), "subtype_order": list(SUBTYPE_ORDER),
                  "subtype_rule": "plurality among the CRITICAL voters of the deciding round, ties by subtype_order",
                  "changed_by_deliberation": "final label != round-0 majority label"},
        "counts": {"notes": st.key["n_notes"], "statements": len(rows), "rounds_run": st.upto,
                   "by_source": count(rows, lambda x: x["source"]), "by_label": count(rows, lambda x: x["label"]),
                   "r0maj_by_source": count(r0rows, lambda x: x["source"]),
                   "r0maj_by_label": count(r0rows, lambda x: x["label"]),
                   "changed_by_deliberation": sum(x["changed_by_deliberation"] for x in rows)},
        "packets": {"key": _hashes(phase, [phase.key_file]),
                    "packets": {b["packet"]: b["packet_sha256"] for b in st.key["batches"]}},
        "inputs": st.key.get("inputs"), "freeze_manifest": st.key.get("freeze_manifest"),
        "prompts_at_packets": st.key.get("prompts"), "prompts_now": p_now,
        "prompts_changed_since_packets": p_now != st.key.get("prompts"),
        "rounds": rounds,
        "outputs": {phase.rel(p): sha256_bytes(d) for p, d in writes.queue.items()},
    }
    writes.add(fd / "manifest.json", json_bytes(manifest))
    manifest["_written"], manifest["_unchanged"] = writes.commit(phase.root)
    return manifest


def aggregate(phase: Phase, r: int, force: bool = False) -> dict:
    st = load_state(phase, r)
    if st.open and r < MAX_ROUNDS:
        dkey = write_deliberation(st, r + 1, force)
        return {"action": "deliberation", "round": r + 1, "status": status_counts(st), "key": dkey}
    man = finalize(st, force)
    return {"action": "final", "status": status_counts(st), "manifest": man}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["syn", "dev", "test"])
    ap.add_argument("--round", type=int, required=True, choices=range(MAX_ROUNDS + 1), help="the last completed round")
    ap.add_argument("--force", action="store_true", help="replace outputs that differ (never packets that have answers)")
    ap.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        phase = Phase(a.phase, a.root)
        res = aggregate(phase, a.round, a.force)
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    s = res["status"]
    print(f"phase {phase.name} after round {a.round}: {s['statements']:,} statements; " +
          ", ".join(f"resolved in round {r}: {s[f'resolved_round{r}']:,}" for r in range(a.round + 1)) +
          f"; still disputed: {s['still_disputed']:,}")
    if res["action"] == "deliberation":
        k = res["key"]
        print(f"wrote the round-{res['round']} deliberation packets: {k['n_disputed']} disputed statements in "
              f"{k['n_notes']} notes, {len(k['batches'])} packets per judge -> {phase.rel(phase.delib_dir(res['round']))}/ "
              f"({k['_written']} files written, {k['_unchanged']} unchanged)")
        print(f"next: run the {len(k['tasks'])} tasks of {phase.rel(phase.delib_key_file(res['round']))} ('tasks'), "
              f"validate them, then: python -m consulttrace.panel.aggregate --phase {phase.name} --round {res['round']}")
    else:
        m = res["manifest"]
        print(f"FINAL labels by source {m['counts']['by_source']}; by label {m['counts']['by_label']}; changed by "
              f"deliberation {m['counts']['changed_by_deliberation']}")
        print(f"wrote {', '.join(m['outputs'])} and {phase.rel(phase.final_dir / 'manifest.json')} "
              f"({m['_written']} files written, {m['_unchanged']} unchanged)")
        if m["prompts_changed_since_packets"]:
            print("WARNING: prompts/panel/ changed after the packets were built (see manifest.json)")
        print(f"next: python -m consulttrace.panel.stats --phase {phase.name} && "
              f"python -m consulttrace.panel.transcripts --phase {phase.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
