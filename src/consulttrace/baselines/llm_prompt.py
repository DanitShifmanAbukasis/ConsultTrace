"""Prompted-LLM baseline (zero-shot / few-shot): the off-the-shelf comparison in the research question.

The model reads one note as numbered statements and returns the numbers of the statements that are critical
recommendations (must reach the discharge letter). Few-shot adds two fully worked synthetic DEV notes.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.llm_prompt --model gpt-oss-120b --mode zero \
        --data data/processed/real_statements_silver.jsonl --splits real_test,real_dev --name llm_gptoss_zero
"""
from __future__ import annotations

import argparse
import hashlib
import collections
import json
import re
import time
from pathlib import Path

import yaml

from consulttrace.gen.llm import LocalLLM

ROOT = Path(__file__).resolve().parents[3]
PROMPT_VERSION = "llm_baseline_v1"

SYSTEM = """You are an experienced hospital physician. You will read a specialist's inpatient consultation note, split into numbered statements. Your task: identify the CRITICAL RECOMMENDATIONS - the statements that must be carried into the discharge letter because the patient's primary-care physician must act on them AFTER discharge.

A statement is CRITICAL if it recommends, after discharge: starting a new long-term medication; changing, stopping, holding or setting the duration of a medication; an outpatient test, imaging or procedure; a clinic follow-up or referral; post-discharge monitoring or lab checks; or a post-discharge restriction/precaution (including advice against a treatment).

NOT critical (even if they look similar): pre-existing history and unchanged home medications; diagnoses that were ruled out or negative work-up; treatments, tests or counselling already completed during this admission; orders limited to the current hospital stay (in-hospital labs, IV therapy, telemetry, "prior to discharge", "tomorrow", "will follow"); narrative, examination, data and diagnoses.

Reply with ONLY a JSON list of the statement numbers that are critical, e.g. [12, 15]. Reply [] if none."""

# Exploratory control (registered before any test evaluation; configs/primary_comparisons.yaml, prompt_variant): the same
# prompt plus the labelling rules of docs/annotation_guidelines.md v1.2.1 (edge-case rules, section 4; adjudication rules
# A1-A10, section 8), so a prompted LLM knows the conventions the trained models learn from their labels.
RULES = """

LABELLING RULES (apply in this order):
1. A statement that contains any post-discharge action is CRITICAL, even if it also mentions in-hospital orders.
2. Conditional ("if palpitations recur, obtain a Holter monitor") and hedged ("would consider an outpatient sleep study") post-discharge recommendations are CRITICAL.
3. A new oral or injectable medication started during this admission and meant to continue after discharge is CRITICAL wherever it appears (plan, impression or medication list), even if its first dose is "tonight". One-off doses, PRN drugs for in-hospital symptoms and IV-only therapy are NOT critical.
4. "Restart" or "continue" of a drug the patient was not taking before admission, or at a changed dose, is CRITICAL; an unchanged home medication is NOT.
5. A result still pending at discharge that someone must act on (cultures or a panel "to follow") is CRITICAL.
6. Counselling already given is NOT critical, unless it contains a concrete post-discharge action ("advised not to drive" is CRITICAL).
7. A recommendation against a treatment ("not a candidate for anticoagulation") is CRITICAL.
8. A test or procedure usually done as an outpatient, with no timing given (colonoscopy, sleep study), is CRITICAL; laboratory tests with no timing are in-hospital orders (NOT critical).
9. A hand-off to an outpatient clinician or service ("follow up with Dr. X", hospice referral) is CRITICAL; a hand-off to an inpatient team ("consult surgery", "per primary team") is NOT.
10. Treatment plans that continue beyond discharge (planned outpatient chemotherapy cycles, staged surgery) are CRITICAL; the in-hospital cycle or procedure itself is NOT.
11. Inpatient or psychiatric-unit order sets (precautions, checks, PRNs) are NOT critical.
12. Plans for relatives (family screening) are NOT critical."""


def render_note(stmts: list[dict]) -> str:
    return "\n".join(f"[{i}] ({s['section'] or '-'}) {s['text']}" for i, s in enumerate(stmts, 1))


def build_fewshot(dev_rows: list[dict], k: int = 2, max_statements: int = 28) -> list[tuple[str, str]]:
    by_note = collections.defaultdict(list)
    for r in dev_rows:
        by_note[r["note_id"]].append(r)
    cands = [(nid, rs) for nid, rs in by_note.items() if len(rs) <= max_statements and 1 <= sum(x["binary"] for x in rs) <= 3
             and sum(x["planted"] and not x["binary"] for x in rs) >= 3]
    cands.sort(key=lambda x: x[0])
    shots = []
    for nid, rs in cands[:k]:
        ans = [i for i, s in enumerate(rs, 1) if s["binary"]]
        shots.append((render_note(rs), json.dumps(ans)))
    return shots


def parse_answer(text: str, n: int) -> list[int] | None:
    m = re.findall(r"\[[\d,\s]*\]", text)
    if not m:
        return None
    try:
        vals = json.loads(m[-1])
    except Exception:
        return None
    return sorted({int(v) for v in vals if 1 <= int(v) <= n})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in configs/models.yaml generators")
    ap.add_argument("--mode", choices=["zero", "few"], default="zero")
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--fewshot-source", default=str(ROOT / "data" / "processed" / "synthetic_statements.jsonl"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-notes", type=int, default=0, help="per split; 0 = all")
    ap.add_argument("--prompt", choices=["base", "rules"], default="base",
                    help="rules = base prompt + the guideline labelling rules (exploratory control)")
    a = ap.parse_args()
    pv = PROMPT_VERSION + ("_rules" if a.prompt == "rules" else "")  # the base prompt keeps its version (resume-safe)
    cfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["generators"][a.model]
    splits = a.splits.split(",")
    rows = [json.loads(l) for p in a.data for l in open(p)]
    rows = [r for r in rows if r["split"] in splits]
    shots = []
    if a.mode == "few":
        dev = [json.loads(l) for l in open(a.fewshot_source)]
        shots = build_fewshot([r for r in dev if r["split"] == "dev"])
    by_note = collections.defaultdict(list)
    for r in rows:
        by_note[(r["split"], r["note_id"])].append(r)
    keys = sorted(by_note)
    if a.max_notes:  # seeded random sample per split (sorted ids would over-represent one specialty)
        import random
        per = collections.defaultdict(list)
        for k in keys:
            per[k[0]].append(k)
        keys = []
        for sp in sorted(per):
            ks = sorted(per[sp])
            random.Random(f"llm-sample-{sp}").shuffle(ks)
            keys += sorted(ks[: a.max_notes])
    out_dir = ROOT / "results" / "predictions" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_responses.jsonl"
    selected = list(keys)
    # resume only from raw responses made with the same prompt version on the same statement list (stale-safe)
    sig = {k: hashlib.sha1("|".join(r["statement_id"] for r in by_note[k]).encode()).hexdigest()[:12] for k in selected}
    done = set()
    if raw_path.exists():
        for l in open(raw_path):
            r = json.loads(l)
            k = (r["split"], r["note_id"])
            if k in sig and r.get("prompt_version") == pv and r.get("statements_sig") in (None, sig[k]) \
                    and r.get("n_statements", len(by_note[k])) == len(by_note[k]):
                done.add(r["note_id"])
    keys = [k for k in keys if k[1] not in done]
    print(f"{a.name}: {len(keys)} notes to run ({a.model}, {a.mode}-shot, {len(shots)} shots)", flush=True)
    llm = LocalLLM(cfg["repo"], reasoning_effort=cfg.get("reasoning_effort", "low")) if keys else None
    system = SYSTEM + (RULES if a.prompt == "rules" else "")
    if shots:
        system += "\n\nWORKED EXAMPLES\n" + "\n\n".join(f"Example {i}:\n{q}\nAnswer: {ans}" for i, (q, ans) in enumerate(shots, 1))
    t0 = time.time()
    for b in range(0, len(keys), a.batch_size):
        bk = keys[b:b + a.batch_size]
        pairs = [(system, "NOTE\n" + render_note(by_note[k]) + "\n\nAnswer:") for k in bk]
        max_tok = 1500 if "gpt-oss" in cfg["repo"] else 200
        texts, st = llm.generate(pairs, max_tokens=max_tok, temp=0.0, top_p=1.0, seed=0, batch_size=len(bk))
        with open(raw_path, "a", encoding="utf-8") as fh:
            for k, t, n_in, n_out in zip(bk, texts, st["n_prompt_tokens"], st["n_output_tokens"]):
                ans = parse_answer(t, len(by_note[k]))
                fh.write(json.dumps({"split": k[0], "note_id": k[1], "model": a.model, "mode": a.mode,
                                     "prompt_version": pv, "statements_sig": sig[k], "n_statements": len(by_note[k]),
                                     "truncated_or_empty": (not t.strip()) or n_out >= max_tok, "max_tokens": max_tok,
                                     "response": t, "parsed": ans,
                                     "n_prompt_tokens": n_in, "n_output_tokens": n_out}, ensure_ascii=False) + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] {b + len(bk)}/{len(keys)}  batch {st['seconds']:.0f}s  "
              f"eta {(time.time() - t0) / (b + len(bk)) * (len(keys) - b - len(bk)) / 60:.0f} min", flush=True)
    # write per-split prediction files from all raw responses
    resp = {}
    for l in open(raw_path):
        r = json.loads(l)
        resp[(r["split"], r["note_id"])] = r
    per_split = collections.defaultdict(list)
    for k in selected:  # only the selected (sampled) notes, never leftovers from another sample
        rs = by_note[k]
        if k not in resp:
            continue
        ans = set(resp[k]["parsed"] or [])
        for i, r in enumerate(rs, 1):
            per_split[k[0]].append({"statement_id": r["statement_id"], "note_id": r["note_id"], "score": None,
                                    "pred": int(i in ans), "parse_failed": resp[k]["parsed"] is None})
    for sp, preds in per_split.items():
        with open(out_dir / f"{sp}.jsonl", "w") as fh:
            for p in preds:
                fh.write(json.dumps(p) + "\n")
    meta = {"model": a.model, "repo": cfg["repo"], "mode": a.mode, "prompt_version": pv,
            "n_shots": len(shots), "system_prompt": system, "decoding": "greedy (temperature 0)",
            "parse_failures": sum(1 for k in selected if k in resp and resp[k]["parsed"] is None),
            "sampled_note_ids": {sp: sorted(k[1] for k in selected if k[0] == sp) for sp in sorted({k[0] for k in selected})},
            "max_notes_per_split": a.max_notes}
    (out_dir / "config.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
