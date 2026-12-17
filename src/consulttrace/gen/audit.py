"""Second-model audit of generated notes (label-faithfulness and contamination).

A model from a different family than the generators reads every validated note with its statements numbered and
the planted items marked, and answers:
  A. Does each planted statement, read in context, express its intended kind? ("ok" or the kind it expresses)
  B. Which UNPLANTED statements contain a recommendation the primary-care physician must act on after
     discharge (would be CRITICAL)?  -> label noise (missing positives) -> note excluded
  C. Which UNPLANTED statements contain an in-hospital order or plan?  -> type relabelled INPATIENT_PLAN
     (binary label unaffected)

This audit knows the intended labels; it is a quality filter, not a model of the task. The blind re-extraction
statistic (how often an independent prompted model agrees with the labels) is computed separately by the
LLM baseline on the dev/test splits and is never used to filter data.

Data v2 uses the same prompt (audit_v1), the same greedy decoding and the same decision rules; its notes are longer,
so the scripts pass --max-tokens (default: v1's 1200 for gpt-oss, 400 otherwise). With greedy decoding a larger cap
only changes replies that the smaller cap would have cut off (v1: 21 unparseable Gemma replies, some of them truncated).

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.audit --notes N.jsonl --auditor <models.yaml key> --out A.jsonl \
        [--scenarios S.jsonl] [--max-tokens N]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import yaml

from consulttrace.gen import kb_corrections
from consulttrace.gen.llm import LocalLLM

ROOT = Path(__file__).resolve().parents[3]
AUDIT_VERSION = "audit_v1"

SYSTEM = """You are a meticulous senior hospital physician auditing a synthetic clinical dataset. You read one inpatient consultation note whose statements are numbered, together with a list of PLANTED statements and the kind each one is supposed to express. Kinds:
- CRITICAL: a recommendation the primary-care physician must act on AFTER discharge (new long-term medication; medication change, stop or duration; outpatient test; clinic follow-up or referral; post-discharge monitoring; post-discharge restriction or warning instruction).
- HISTORY: pre-existing background (chronic condition, home medication incl. unchanged continuation, prior procedure).
- RULED_OUT: an excluded diagnosis or negative work-up.
- DONE_INPATIENT: something already given or performed during this admission.
- INPATIENT_PLAN: an order or recommendation to be carried out during the current hospital stay only.
- OTHER: anything else (narrative, exam, data, diagnosis, courtesy).

Answer three questions:
A. For every planted statement: does it, read in the context of the note, express its intended kind? Answer "ok", or the kind it actually expresses.
B. List the numbers of UNPLANTED statements that contain a recommendation the primary-care physician must act on after discharge (i.e. would be CRITICAL). Be strict: only real post-discharge actions, not narrative or diagnoses.
C. List the numbers of UNPLANTED statements that contain an in-hospital order or plan.

Reply with ONLY a JSON object, no prose:
{"A": {"<planted statement number>": "ok" | "<KIND>"}, "B": [numbers], "C": [numbers]}"""


def render_user(note: dict) -> str:
    planted = {s["idx"]: s for s in note["statements"] if s.get("item_id")}
    lines = [f"[{s['idx']}] ({s['section'] or '-'}) {s['text']}" for s in note["statements"]]
    plist = [f"[{i}] intended kind: {'CRITICAL' if s['binary'] else s['type']}" for i, s in sorted(planted.items())]
    return "NOTE STATEMENTS\n" + "\n".join(lines) + "\n\nPLANTED STATEMENTS\n" + "\n".join(plist)


def parse_reply(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    raw = m.group(0)
    for cand in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):
        try:
            d = json.loads(cand)
            return {"A": {str(k): str(v) for k, v in (d.get("A") or {}).items()},
                    "B": [int(x) for x in (d.get("B") or []) if str(x).lstrip("-").isdigit()],
                    "C": [int(x) for x in (d.get("C") or []) if str(x).lstrip("-").isdigit()]}
        except Exception:
            continue
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--auditor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--generators", default="", help="only audit notes from these generators (comma-separated)")
    ap.add_argument("--scenarios", default=str(ROOT / "data" / "synthetic" / "v1" / "scenarios.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=0, help="reply cap (default: 1200 for gpt-oss, 400 otherwise)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["generators"][a.auditor]
    notes = [json.loads(l) for l in open(a.notes)]
    gens = set(filter(None, a.generators.split(",")))
    notes = [n for n in notes if n["status"] == "pass" and (not gens or n["generator"] in gens)]
    # the auditor must judge the guideline-corrected labels; notes excluded by a KB correction are not audited
    corr = kb_corrections.load()
    if corr:
        arch = {json.loads(l)["scenario_id"]: json.loads(l)["archetype_id"] for l in open(a.scenarios)}
        notes = [n for n in notes if kb_corrections.apply(n, arch[n["note_id"]], corr)[0] is None]
    assert not any(n["generator"] == a.auditor for n in notes), "a model must never audit its own notes"
    out = Path(a.out)
    done = {json.loads(l)["note_id"] for l in open(out)} if out.exists() else set()
    todo = [n for n in notes if n["note_id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"audit queue: {len(todo)} notes", flush=True)
    if not todo:
        return
    llm = LocalLLM(cfg["repo"], reasoning_effort=cfg.get("reasoning_effort", "low"))
    t0 = time.time()
    for b in range(0, len(todo), a.batch_size):
        batch = todo[b:b + a.batch_size]
        pairs = [(SYSTEM, render_user(n)) for n in batch]
        texts, st = llm.generate(pairs, max_tokens=a.max_tokens or (1200 if "gpt-oss" in cfg["repo"] else 400), temp=0.0,
                                 top_p=1.0, seed=0, batch_size=len(batch))
        with open(out, "a", encoding="utf-8") as fh:
            for n, t in zip(batch, texts):
                fh.write(json.dumps({"note_id": n["note_id"], "auditor": a.auditor, "audit_version": AUDIT_VERSION,
                                     "raw": t, "parsed": parse_reply(t)}, ensure_ascii=False) + "\n")
        done_n = b + len(batch)
        print(f"[{time.strftime('%H:%M:%S')}] audited {done_n}/{len(todo)}  batch {st['seconds']:.0f}s  "
              f"eta {(time.time() - t0) / done_n * (len(todo) - done_n) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
