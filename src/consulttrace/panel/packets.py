"""Round-0 packets of the AI judge panel: every note of a phase, rendered as numbered statements, without any label.

A packet shows note text only: per note, its statements in order under their section headings, each with its statement
id. It never shows a label (dataset, silver, A/B or gold), a system prediction, the split, the generator or any other
metadata, nor anything a judge has written: the notes pass through consulttrace.panel.common.label_free(), which keeps
only id, section, text and the list-item flag. All five judges get the same packets.

Phases and inputs
  syn   the 30 notes of data/synthetic/panel_validation/sample.json (python -m consulttrace.panel.sample_syn), from
        data/processed/synthetic_statements.jsonl
  dev   the 20 real_dev notes of data/real/real80_statements.jsonl (a statement file with no label field)
  test  the 60 real_test notes, ONLY once results/final_freeze_manifest.json exists (systems freeze, decision D30):
        refused otherwise; its SHA-256 is recorded in the key and checked again by every later step
Outputs (<phase dir>/packets/)
  batch_NN.md   one packet per batch of --batch-size notes (default 10), notes in a fixed pseudo-random order
  key.json      statement ids per batch, the packet hashes, the input and prompt hashes, and the task list: for every
                judge x batch the prompt, packet and output file and the launch message for the orchestrator

Packets are deterministic. Re-running with the same inputs is a no-op; a change is refused unless --force, and --force
is refused once any round-0 answer exists (packets must not change under the judges).

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.packets --phase syn|dev|test [--batch-size 10] [--force]
"""
from __future__ import annotations

import argparse
import sys

from consulttrace.panel.common import (DEFAULT_BATCH_SIZE, JUDGES, ORDER_SALT, PROTOCOL_VERSION, ROOT, VALIDATE_CMD,
                                       Phase, PanelError, Writes, batch_name, chunks, judge_prompt, json_bytes,
                                       launch_message, load_notes, note_digest, now, prompt_hashes, render_note,
                                       require_freeze, sha256_bytes, sha256_file)


def render_packet(b: int, n_batches: int, notes: list[tuple[str, list[dict]]]) -> str:
    n_st = sum(len(st) for _, st in notes)
    lines = [f"# ConsultTrace AI judge panel · round 0 · packet {batch_name(b)} ({b} of {n_batches})", "",
             f"{len(notes)} notes · {n_st} statements. Each line \"- [statement_id] text\" is one statement: label every "
             "statement id of this packet exactly once. Section headings are in bold; \"•\" marks an item of a list. "
             "Each note stands alone.", ""]
    for k, (nid, stmts) in enumerate(notes, 1):
        lines += [f"## Note {k} of {len(notes)} · {nid} · {len(stmts)} statements", ""]
        lines += render_note(stmts)
        lines.append("")
    lines += [f"— end of packet {batch_name(b)}: {n_st} statements —", ""]
    return "\n".join(lines)


def input_hashes(phase: Phase) -> dict[str, str]:
    files = [phase.path("syn_statements"), phase.path("syn_sample")] if phase.name == "syn" \
        else [phase.path("real_statements")]
    return {phase.rel(p): sha256_file(p) for p in files}


def round0_outputs(phase: Phase) -> list:
    d = phase.round_dir(0)
    return sorted(d.rglob("batch_*.jsonl")) if d.is_dir() else []


def build(phase: Phase, batch_size: int = DEFAULT_BATCH_SIZE, force: bool = False) -> dict:
    """Write the round-0 packets and key of a phase; returns the key."""
    freeze = require_freeze(phase) if phase.name == "test" else None
    notes = load_notes(phase)
    groups = chunks(list(notes), batch_size)
    writes = Writes(force)
    batches, tasks = [], []
    for b, nids in enumerate(groups, 1):
        md = render_packet(b, len(groups), [(nid, notes[nid]) for nid in nids]).encode("utf-8")
        path = phase.packet_file(b)
        writes.add(path, md)
        batches.append({"batch": b, "name": batch_name(b), "packet": phase.rel(path), "packet_sha256": sha256_bytes(md),
                        "note_ids": nids, "statement_ids": [s["statement_id"] for nid in nids for s in notes[nid]]})
        for judge in JUDGES:
            out = phase.rel(phase.judge_file(0, judge, b))
            tasks.append({"judge": judge, "batch": b, "prompt": judge_prompt(judge), "packet": phase.rel(path),
                          "output": out, "validate": VALIDATE_CMD.format(output=out),
                          "launch": launch_message(judge, 0, phase.rel(path), out)})
    key = {"what": "ConsultTrace AI judge panel: round-0 packets (label-free) and their key",
           "protocol": PROTOCOL_VERSION, "phase": phase.name, "created_at": now(), "batch_size": batch_size,
           "note_order": f"sha1('{ORDER_SALT}:' + note_id)", "n_notes": len(notes),
           "n_statements": sum(len(v) for v in notes.values()), "inputs": input_hashes(phase),
           "freeze_manifest": freeze, "prompts": prompt_hashes(phase.root), "judges": list(JUDGES),
           "note_sha256": {nid: note_digest(st) for nid, st in notes.items()}, "batches": batches, "tasks": tasks}
    writes.add(phase.key_file, json_bytes(key))
    stale = [p for p in phase.packets_dir.glob("batch_*.md") if p not in writes.queue] if phase.packets_dir.is_dir() else []
    changing = writes.conflicts() + stale
    if changing and round0_outputs(phase):
        raise PanelError(f"refused: round-0 answers exist in {phase.rel(phase.round_dir(0))}, and the packets would "
                         "change. Packets must not change under the judges; move the answers away first.")
    if stale and not force:
        raise PanelError(f"{len(stale)} packet files of an earlier build would be left over (e.g. {phase.rel(stale[0])}); "
                         "re-run with --force to replace the packets")
    written, unchanged = writes.commit(phase.root)
    for p in stale:
        p.unlink()
    key["_written"], key["_unchanged"] = written, unchanged
    return key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["syn", "dev", "test"])
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="notes per packet (default: %(default)s)")
    ap.add_argument("--force", action="store_true", help="replace packets that differ (refused once answers exist)")
    ap.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        phase = Phase(a.phase, a.root)
        key = build(phase, a.batch_size, a.force)
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"phase {phase.name}: {key['n_notes']} notes, {key['n_statements']:,} statements, {len(key['batches'])} "
          f"packets of up to {key['batch_size']} notes -> {phase.rel(phase.packets_dir)}/ "
          f"({key['_written']} files written, {key['_unchanged']} unchanged)")
    for b in key["batches"]:
        print(f"  {b['packet']}: {len(b['note_ids'])} notes, {len(b['statement_ids'])} statements")
    print(f"next: run the {len(key['tasks'])} round-0 tasks of {phase.rel(phase.key_file)} ('tasks': one per judge x "
          f"packet, with its launch message), validate them, then: python -m consulttrace.panel.aggregate "
          f"--phase {phase.name} --round 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
