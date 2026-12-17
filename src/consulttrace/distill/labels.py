"""Teacher pseudo-labels of the distillation pool (experiment D, configs/primary_comparisons.yaml final_analysis_amendment_5).

The teacher is consulttrace.baselines.llm_prompt with the registered zero-shot prompt (Llama-3.3-70B, --mode zero, prompt
unchanged), run once on every pool note with its prediction folder OUTSIDE results/predictions/ (e.g.
data/real/distill/teacher/llama70b_zero_pool), so it is never mistaken for an evaluated system. This module only converts
the stored predictions into training rows; it loads no model.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.distill.labels --teacher-dir data/real/distill/teacher/llama70b_zero_pool \\
        [--name llama70b] [--allow-missing-notes]
Inputs : data/processed/pool_statements.jsonl (consulttrace.distill.pool: unlabelled pool rows), <teacher-dir>/pool.jsonl
         and config.json; raw_responses.jsonl only for its per-note bookkeeping fields (statement-list signature, parse
         and truncation flags), never the reply text; the registered run's config
         (results/predictions/llm_llama70b_zero/config.json, read only) for the system-prompt identity check
Outputs: data/processed/pool_statements_<name>.jsonl  the pool rows with binary = the teacher's prediction, type CRITICAL
                                                      (1) or OTHER (0), label_source "llama-3.3-70b zero-shot (teacher)"
                                                      (MTSamples text: git-ignored); --add-pool-labels <name> of the trainers
         data/real/distill/teacher_summary.json        text-free counts and the SHA-256 of every input and output

Refusals: a teacher that is not the registered zero-shot Llama; a prediction for a statement outside the pool, or a note
predicted on a different statement list (stale run); a pool statement without a prediction, unless --allow-missing-notes,
which drops every note without a complete, parseable teacher reply as a whole and lists it. A note whose reply could not
be parsed (llm_prompt writes pred 0 and parse_failed true for all its statements) counts as a note without prediction.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path

from consulttrace.distill.pool import DISTILL, POOL_PROCESSED, POOL_SPLIT, ROOT, jsonl_bytes, rel, sha256_bytes, sha256_file

PROC = ROOT / "data" / "processed"
SUMMARY = DISTILL / "teacher_summary.json"
REGISTERED_ZERO = ROOT / "results" / "predictions" / "llm_llama70b_zero" / "config.json"
DEFAULT_NAME = "llama70b"
LABEL_SOURCE = "llama-3.3-70b zero-shot (teacher)"
TEACHER = {"model": "llama-3.3-70b", "mode": "zero", "prompt_version": "llm_baseline_v1", "n_shots": 0}


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def output_path(name: str) -> Path:
    return PROC / f"pool_statements_{name}.jsonl"


def statements_sig(rows: list[dict]) -> str:
    """llm_prompt's signature of a note's statement list (ids in order)."""
    return hashlib.sha1("|".join(r["statement_id"] for r in rows).encode()).hexdigest()[:12]


def check_teacher_config(cfg: dict, registered: dict | None = None) -> dict:
    """The teacher must be the registered zero-shot Llama-3.3-70B (model, mode, prompt version, no shots, every note), and
    when the registered run's config is given its system prompt must be identical. Returns the text-free description."""
    bad = {k: [cfg.get(k), v] for k, v in TEACHER.items() if cfg.get(k) != v}
    if bad:
        raise SystemExit(f"teacher config is not the registered zero-shot Llama-3.3-70B: {{field: [found, expected]}} = {bad}")
    if cfg.get("max_notes_per_split"):
        raise SystemExit(f"the teacher run sampled notes (--max-notes {cfg['max_notes_per_split']}); it must label every pool note")
    sp = cfg.get("system_prompt")
    out = {k: cfg.get(k) for k in ("model", "repo", "mode", "prompt_version", "n_shots", "decoding", "parse_failures",
                                   "parser_version")}
    out["system_prompt_sha256"] = sha256_bytes(sp.encode("utf-8")) if isinstance(sp, str) else None
    if registered is not None:
        if sp != registered.get("system_prompt"):
            raise SystemExit("the teacher's system prompt differs from the registered llm_llama70b_zero run's (prompt changed)")
        out["system_prompt_equals_registered_run"] = True
    return out


def check_raw_responses(raw_rows: list[dict], by_note: dict) -> dict:
    """Per-note bookkeeping of llm_prompt's raw replies (the last record per note, as llm_prompt uses): the statement list
    the teacher saw must be the pool's (signature and count). Only these fields are kept; the reply text is never used."""
    last = {}
    for r in raw_rows:
        if r.get("split") == POOL_SPLIT:
            last[r["note_id"]] = {k: r.get(k) for k in ("prompt_version", "statements_sig", "n_statements", "parsed",
                                                        "truncated_or_empty")}
    stale = sorted(n for n, rec in last.items() if n in by_note and (
        rec["statements_sig"] not in (None, statements_sig(by_note[n]))
        or rec["n_statements"] not in (None, len(by_note[n]))))
    if stale:
        raise SystemExit(f"{len(stale)} note(s) were labelled on a different statement list than the current pool, e.g. "
                         f"{stale[:3]} (the pool changed after the teacher run)")
    return {"records": len(raw_rows), "notes_with_reply": len(last),
            "notes_unknown_to_pool": sorted(set(last) - set(by_note)),
            "prompt_versions": sorted({str(v["prompt_version"]) for v in last.values()}),
            "truncated_or_empty": sum(bool(v["truncated_or_empty"]) for v in last.values()),
            "parse_failed": sum(v["parsed"] is None for v in last.values())}


def convert(pool_rows: list[dict], preds: list[dict], *, allow_missing_notes: bool = False,
            label_source: str = LABEL_SOURCE) -> tuple[list[dict], dict]:
    """Pool rows + the teacher's predictions -> labelled rows (pool order) and the record of what was kept or dropped."""
    by_note = collections.OrderedDict()
    for r in pool_rows:
        if r.get("split") != POOL_SPLIT:
            raise SystemExit(f"{r.get('statement_id')}: split {r.get('split')!r}, not {POOL_SPLIT!r} (not a pool row)")
        if r.get("binary") is not None:
            raise SystemExit(f"{r['statement_id']}: the input must be the unlabelled pool file (binary is set)")
        by_note.setdefault(r["note_id"], []).append(r)
    note_of = {r["statement_id"]: r["note_id"] for r in pool_rows}
    if len(note_of) != len(pool_rows):
        raise SystemExit("duplicate statement ids in the pool file")
    pred = {}
    for p in preds:
        sid = p.get("statement_id")
        if sid in pred:
            raise SystemExit(f"{sid}: predicted twice")
        if sid not in note_of or p.get("note_id") != note_of[sid]:
            raise SystemExit(f"{sid} (note {p.get('note_id')}): not a statement of the pool (stale or foreign teacher run)")
        if p.get("pred") not in (0, 1) or isinstance(p.get("pred"), bool):
            raise SystemExit(f"{sid}: prediction {p.get('pred')!r} is not 0/1")
        pred[sid] = p
    out, dropped = [], []
    for nid, rows in by_note.items():
        have = sum(r["statement_id"] in pred for r in rows)
        if 0 < have < len(rows):
            raise SystemExit(f"{nid}: the teacher predicted {have} of its {len(rows)} statements (it ran on a different "
                             "segmentation of the note; re-run it on the current pool)")
        if not have:
            dropped.append({"note_id": nid, "n_statements": len(rows), "reason": "no teacher prediction"})
            continue
        if any(pred[r["statement_id"]].get("parse_failed") for r in rows):
            dropped.append({"note_id": nid, "n_statements": len(rows), "reason": "teacher reply not parseable (parse_failed)"})
            continue
        for r in rows:
            y = int(pred[r["statement_id"]]["pred"])
            out.append({**r, "binary": y, "type": "CRITICAL" if y else "OTHER", "label_source": label_source})
    if dropped and not allow_missing_notes:
        raise SystemExit(f"{len(dropped)} pool note(s) ({sum(d['n_statements'] for d in dropped)} statements) have no usable "
                         f"teacher prediction, e.g. {[d['note_id'] + ': ' + d['reason'] for d in dropped[:5]]}; finish the "
                         "teacher run, or pass --allow-missing-notes to drop these notes (listed in the summary)")
    per_note = collections.Counter()
    for r in out:
        per_note[r["note_id"]] += r["binary"]
    counts = [per_note[n] for n in by_note if n not in {d["note_id"] for d in dropped}]
    n, pos = len(out), sum(r["binary"] for r in out)
    info = {"pool": {"notes": len(by_note), "statements": len(pool_rows)},
            "notes": len(counts), "statements": n, "positives": pos, "positive_rate": round(pos / n, 6) if n else None,
            "positives_per_note": {"histogram": {str(k): v for k, v in sorted(collections.Counter(counts).items())},
                                   "mean": round(statistics.mean(counts), 4) if counts else None,
                                   "median": statistics.median(counts) if counts else None,
                                   "max": max(counts) if counts else None,
                                   "notes_without_positive": sum(c == 0 for c in counts)},
            "notes_dropped": dropped, "statements_dropped": sum(d["n_statements"] for d in dropped)}
    return out, info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-dir", required=True, help="the teacher's llm_prompt folder (<out-root>/<name>)")
    ap.add_argument("--name", default=DEFAULT_NAME, help="output data/processed/pool_statements_<name>.jsonl (default %(default)s)")
    ap.add_argument("--out", help="output file instead of data/processed/pool_statements_<name>.jsonl (tests)")
    ap.add_argument("--pool", default=str(POOL_PROCESSED), help="the unlabelled pool rows (default: %(default)s)")
    ap.add_argument("--summary", default=str(SUMMARY), help="text-free summary (default: %(default)s)")
    ap.add_argument("--registered-config", default=str(REGISTERED_ZERO),
                    help="config.json of the registered zero-shot run whose system prompt the teacher must share ('' = skip)")
    ap.add_argument("--allow-missing-notes", action="store_true",
                    help="drop (and list) every note without a complete, parseable teacher prediction instead of refusing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output whose content would change")
    a = ap.parse_args(argv)
    tdir = Path(a.teacher_dir)
    pred_path, cfg_path, raw_path = tdir / f"{POOL_SPLIT}.jsonl", tdir / "config.json", tdir / "raw_responses.jsonl"
    for p in (pred_path, cfg_path):
        if not p.exists():
            raise SystemExit(f"{p} not found (run the teacher first: consulttrace.baselines.llm_prompt --splits {POOL_SPLIT})")
    registered = None
    if a.registered_config:
        if not Path(a.registered_config).exists():
            raise SystemExit(f"{a.registered_config} not found (pass --registered-config '' to skip the prompt check)")
        registered = json.loads(Path(a.registered_config).read_text(encoding="utf-8"))
    teacher = check_teacher_config(json.loads(cfg_path.read_text(encoding="utf-8")), registered)
    pool_rows = load_jsonl(a.pool)
    by_note = collections.defaultdict(list)
    for r in pool_rows:
        by_note[r["note_id"]].append(r)
    raw = check_raw_responses(load_jsonl(raw_path), by_note) if raw_path.exists() else None
    rows, info = convert(pool_rows, load_jsonl(pred_path), allow_missing_notes=a.allow_missing_notes)
    out = Path(a.out) if a.out else output_path(a.name)
    data = jsonl_bytes(rows)
    if out.exists() and out.read_bytes() != data and not a.force:
        raise SystemExit(f"{rel(out)} exists with other labels; students may have trained on it (pass --force to replace it)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    inputs = [Path(a.pool), pred_path, cfg_path] + ([raw_path] if raw_path.exists() else [])
    summary = {"what": "Teacher pseudo-labels of the distillation pool (experiment D, configs/primary_comparisons.yaml "
                       "final_analysis_amendment_5); text-free",
               "code": "consulttrace.distill.labels",
               "teacher": {"dir": rel(tdir), **teacher},
               "labels": {"label_source": LABEL_SOURCE, "binary": "the teacher's prediction",
                          "type": "CRITICAL if binary else OTHER", "subtype": None},
               "allow_missing_notes": a.allow_missing_notes, **info,
               "raw_responses": raw,
               "inputs": {rel(p): sha256_file(p) for p in inputs},
               "outputs": {rel(out): {"rows": len(rows), "sha256": sha256_bytes(data), "public": False,
                                      "why": "MTSamples text (git-ignored)"}}}
    sp = Path(a.summary)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    shown = {k: summary[k] for k in ("notes", "statements", "positives", "positive_rate", "positives_per_note",
                                     "statements_dropped")}
    shown.update({"notes_dropped": [d["note_id"] for d in info["notes_dropped"]], "output": rel(out), "summary": rel(sp)})
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
