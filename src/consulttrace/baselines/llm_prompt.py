"""Prompted-LLM baseline (zero-shot / few-shot): the off-the-shelf comparison in the research question.

The model reads one note as numbered statements and returns the numbers of the statements that are critical
recommendations (must reach the discharge letter). Few-shot adds two fully worked synthetic DEV notes.
Real-dev-shot (`--mode realdev_shot`; final analysis, amendment 1 `real_dev_shot_llama`) adds two fully worked real_dev
notes instead (registered: mts-3133 and mts-3859), with ALL their statements and the reference labels of `--shot-labels`;
the example notes are never run or predicted, so no evaluation can use them.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.llm_prompt --model gpt-oss-120b --mode zero \
        --data data/processed/real_statements_silver.jsonl --splits real_test,real_dev --name llm_gptoss_zero
    PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.llm_prompt --model llama-3.3-70b --mode realdev_shot \
        --shot-labels data/processed/real_statements_panel_dev.jsonl --data data/processed/real_statements_silver.jsonl \
        --splits real_dev,real_test --name llm_llama70b_realdevshot --batch-size 2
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
# p2 (open point #16): parse_answer also reads a list of quoted integers such as ["22", "23"]; v1 = the midterm parser
PARSER_VERSION = "p2"
# registered worked examples of the real-dev-shot system (configs/primary_comparisons.yaml, final_analysis_amendment_1)
REALDEV_SHOT_NOTES = ("mts-3133", "mts-3859")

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


def user_message(stmts: list[dict]) -> str:
    return "NOTE\n" + render_note(stmts) + "\n\nAnswer:"


def with_examples(system: str, shots: list[tuple[str, str]]) -> str:
    """The system prompt followed by the worked examples (rendered note, JSON answer), if any."""
    if not shots:
        return system
    return system + "\n\nWORKED EXAMPLES\n" + "\n\n".join(f"Example {i}:\n{q}\nAnswer: {ans}" for i, (q, ans) in enumerate(shots, 1))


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


def build_realdev_shots(label_rows: list[dict], note_ids: list[str], data_rows: list[dict] | None = None
                        ) -> tuple[list[tuple[str, str]], dict]:
    """Worked examples of the real-dev-shot system: ALL statements of each real_dev note (in file order), rendered like
    the few-shot examples, answer = the reference labels (`binary`) of the label file.

    The label file must segment each note exactly like `data_rows` (the --data statements: same ids in the same order, the
    same section and text where both carry them); a text-free label file takes section and text from `data_rows`.
    Returns the shots and {note_id: {"n_statements", "answer"}} (no text) for config.json."""
    data_by = collections.defaultdict(list)
    for r in data_rows or []:
        data_by[r["note_id"]].append(r)
    shots, info = [], {}
    for nid in note_ids:
        rs = [r for r in label_rows if r["note_id"] == nid]
        ds = data_by.get(nid, [])
        if not rs:
            raise SystemExit(f"realdev_shot: the label file has no statement of {nid}")
        splits = {r.get("split") for r in rs + ds} - {None}
        if splits != {"real_dev"}:
            raise SystemExit(f"realdev_shot: worked examples must be real_dev notes; {nid} has splits {sorted(map(str, splits))}")
        if ds and [r["statement_id"] for r in ds] != [r["statement_id"] for r in rs]:
            raise SystemExit(f"realdev_shot: {nid} is segmented differently in the label file and in --data")
        by_id = {r["statement_id"]: r for r in ds}
        stmts = []
        for r in rs:
            if r.get("binary") not in (0, 1):
                raise SystemExit(f"realdev_shot: {r['statement_id']} has no binary reference label in the label file")
            d = by_id.get(r["statement_id"], {})
            s = {}
            for f in ("section", "text"):
                if f in r and f in d and r[f] != d[f]:
                    raise SystemExit(f"realdev_shot: {r['statement_id']}: {f} differs between the label file and --data")
                if f not in r and f not in d:
                    raise SystemExit(f"realdev_shot: no {f} for {r['statement_id']} (text-free label file without --data rows)")
                s[f] = r[f] if f in r else d[f]
            stmts.append({**s, "binary": int(r["binary"])})
        ans = [i for i, s in enumerate(stmts, 1) if s["binary"]]
        shots.append((render_note(stmts), json.dumps(ans)))
        info[nid] = {"n_statements": len(stmts), "answer": ans}
    return shots, info


_QUOTED_INT_LIST = re.compile(r'\[\s*(?:"\d+"|\d+)(?:\s*,\s*(?:"\d+"|\d+))*\s*\]')


def parse_answer(text: str, n: int) -> list[int] | None:
    """Statement numbers of the last JSON list of integers in the reply (kept if 1..n); None = no parseable list.

    p2: only when the reply holds no list of bare integers at all (v1 returned None), a list of quoted integers
    (digits only, double quotes, e.g. ["22", "23"]) is read instead; every reply v1 could read parses exactly as before."""
    m = re.findall(r"\[[\d,\s]*\]", text)
    if not m:
        m = _QUOTED_INT_LIST.findall(text)
        if not m:
            return None
    try:
        vals = json.loads(m[-1])
    except Exception:
        return None
    return sorted({int(v) for v in vals if 1 <= int(v) <= n})


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shown_path(p) -> str:
    """Project-relative path, or the path with the home folder written as ~ (no machine paths in written files)."""
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p).replace(str(Path.home()), "~", 1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in configs/models.yaml generators")
    ap.add_argument("--mode", choices=["zero", "few", "realdev_shot"], default="zero")
    ap.add_argument("--data", required=True, nargs="+")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--fewshot-source", default=str(ROOT / "data" / "processed" / "synthetic_statements.jsonl"))
    ap.add_argument("--shot-notes", default=",".join(REALDEV_SHOT_NOTES),
                    help="realdev_shot: the real_dev notes used as worked examples, in prompt order (registered: %(default)s)")
    ap.add_argument("--shot-labels", default=None,
                    help="realdev_shot: processed statements file whose `binary` field holds the reference labels of the "
                         "example notes (e.g. data/processed/real_statements_panel_dev.jsonl)")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="notes per generate call (default 16; realdev_shot 2: two full real notes are in every prompt)")
    ap.add_argument("--max-notes", type=int, default=0, help="per split; 0 = all")
    ap.add_argument("--prompt", choices=["base", "rules"], default="base",
                    help="rules = base prompt + the guideline labelling rules (exploratory control)")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "predictions"),
                    help="parent folder of the prediction folder <name> (default: %(default)s; smoke tests: a scratch folder)")
    a = ap.parse_args(argv)
    realdev_shot = a.mode == "realdev_shot"
    batch_size = a.batch_size or (2 if realdev_shot else 16)
    pv = PROMPT_VERSION + ("_rules" if a.prompt == "rules" else "")  # the base prompt keeps its version (resume-safe)
    if realdev_shot:
        pv += "_realdevshot"
    cfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["generators"][a.model]
    splits = a.splits.split(",")
    all_rows = [json.loads(l) for p in a.data for l in open(p)]
    rows = [r for r in all_rows if r["split"] in splits]
    shots, shot_ids, shot_info = [], [], {}
    if a.mode == "few":
        dev = [json.loads(l) for l in open(a.fewshot_source)]
        shots = build_fewshot([r for r in dev if r["split"] == "dev"])
    elif realdev_shot:
        if not a.shot_labels:
            raise SystemExit("--mode realdev_shot needs --shot-labels (the reference labels of the example notes)")
        shot_ids = [s.strip() for s in a.shot_notes.split(",") if s.strip()]
        if len(set(shot_ids)) != len(shot_ids) or not shot_ids:
            raise SystemExit(f"--shot-notes: give distinct note ids, got {a.shot_notes!r}")
        label_bytes = Path(a.shot_labels).read_bytes()
        shot_labels_sha = hashlib.sha256(label_bytes).hexdigest()
        label_rows = [json.loads(l) for l in label_bytes.decode("utf-8").splitlines() if l.strip()]
        shots, shot_info = build_realdev_shots(label_rows, shot_ids, [r for r in all_rows if r["note_id"] in set(shot_ids)])
    del all_rows
    by_note = collections.defaultdict(list)
    for r in rows:
        by_note[(r["split"], r["note_id"])].append(r)
    excluded = collections.defaultdict(list)
    for k in sorted(k for k in by_note if k[1] in set(shot_ids)):  # the worked examples are never run nor predicted
        excluded[k[0]].append(k[1])
        del by_note[k]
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
    out_dir = Path(a.out_root) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_responses.jsonl"
    selected = list(keys)
    system = with_examples(SYSTEM + (RULES if a.prompt == "rules" else ""), shots)
    system_sha = hashlib.sha256(system.encode("utf-8")).hexdigest()
    # resume only from raw responses made with the same prompt version on the same statement list (stale-safe); the
    # real-dev-shot prompt also embeds the example labels, so its replies must come from the very same system prompt
    sig = {k: hashlib.sha1("|".join(r["statement_id"] for r in by_note[k]).encode()).hexdigest()[:12] for k in selected}
    done = set()
    if raw_path.exists():
        for l in open(raw_path):
            r = json.loads(l)
            k = (r["split"], r["note_id"])
            if k in sig and r.get("prompt_version") == pv and r.get("statements_sig") in (None, sig[k]) \
                    and r.get("n_statements", len(by_note[k])) == len(by_note[k]) \
                    and (not realdev_shot or r.get("system_prompt_sha256") == system_sha):
                done.add(r["note_id"])
    keys = [k for k in keys if k[1] not in done]
    print(f"{a.name}: {len(keys)} notes to run ({a.model}, {a.mode}-shot, {len(shots)} shots)", flush=True)
    if realdev_shot:
        sizes = ", ".join(f"{n}: {v['n_statements']} statements" for n, v in shot_info.items())
        print(f"realdev_shot: examples {sizes}; labels {shown_path(a.shot_labels)} (sha256 {shot_labels_sha[:12]}); "
              f"excluded from the run: {dict(excluded)}; batch size {batch_size}", flush=True)
    llm = LocalLLM(cfg["repo"], reasoning_effort=cfg.get("reasoning_effort", "low")) if keys else None
    if realdev_shot and llm is not None and len(keys) > 1 and hasattr(llm, "_get_prefix_cache"):
        # the ~6k-token system prompt is prefilled once for the whole run: the cached prefix is the common prefix of ALL
        # its prompts, so a batch whose notes share their first section never triggers a new, longer prefill
        llm._get_prefix_cache([llm.encode(system, user_message(by_note[k])) for k in keys])
    max_tok = 1500 if "gpt-oss" in cfg["repo"] else 200
    t0 = time.time()
    for b in range(0, len(keys), batch_size):
        bk = keys[b:b + batch_size]
        pairs = [(system, user_message(by_note[k])) for k in bk]
        texts, st = llm.generate(pairs, max_tokens=max_tok, temp=0.0, top_p=1.0, seed=0, batch_size=len(bk))
        with open(raw_path, "a", encoding="utf-8") as fh:
            for k, t, n_in, n_out in zip(bk, texts, st["n_prompt_tokens"], st["n_output_tokens"]):
                ans = parse_answer(t, len(by_note[k]))
                rec = {"split": k[0], "note_id": k[1], "model": a.model, "mode": a.mode,
                       "prompt_version": pv, "statements_sig": sig[k], "n_statements": len(by_note[k]),
                       "truncated_or_empty": (not t.strip()) or n_out >= max_tok, "max_tokens": max_tok,
                       "response": t, "parsed": ans,
                       "n_prompt_tokens": n_in, "n_output_tokens": n_out, "parser_version": PARSER_VERSION}
                if realdev_shot:
                    rec.update({"system_prompt_sha256": system_sha, "n_cached_prefix": st.get("n_cached_prefix")})
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] {b + len(bk)}/{len(keys)}  batch {st['seconds']:.0f}s  "
              f"eta {(time.time() - t0) / (b + len(bk)) * (len(keys) - b - len(bk)) / 60:.0f} min", flush=True)
    # write per-split prediction files from all raw responses
    resp = {}
    for l in open(raw_path):
        r = json.loads(l)
        if realdev_shot and r.get("system_prompt_sha256") != system_sha:
            continue  # never mix in replies made with other worked examples or labels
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
            "max_notes_per_split": a.max_notes,
            # parser of the stored replies ("v1" = the midterm parser; reparse_llm.py re-parses into a new folder)
            "parser_version": ", ".join(sorted({resp[k].get("parser_version", "v1") for k in selected if k in resp}))}
    if realdev_shot:  # MTSamples text stays out of the published config: placeholders + the hash of the exact prompt
        public = [(f"<all {v['n_statements']} statements of real_dev note {n}, rendered like the NOTE of the user message; "
                   f"MTSamples text not stored>", json.dumps(v["answer"])) for n, v in shot_info.items()]
        meta.update({"system_prompt": with_examples(SYSTEM + (RULES if a.prompt == "rules" else ""), public),
                     "system_prompt_sha256": system_sha,
                     "shot_note_ids": shot_ids, "shot_examples": shot_info,
                     "shot_labels": {"path": shown_path(a.shot_labels), "sha256": shot_labels_sha},
                     "excluded_note_ids": dict(excluded), "batch_size": batch_size, "max_tokens": max_tok})
    (out_dir / "config.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
