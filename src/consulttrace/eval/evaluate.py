"""Evaluate prediction files against gold statement labels, per split and per subgroup.

Prediction files: results/predictions/<model>/<split>.jsonl with {statement_id, note_id, score|None, pred}.
Gold: data/processed/synthetic_statements.jsonl and data/processed/real_statements_<labels>.jsonl.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.eval.evaluate --models rules_section tfidf_lr ... [--real-labels silver]
Writes results/metrics/<model>.json and results/metrics/summary.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

from consulttrace.eval import metrics
from consulttrace.real.text_free import real_statements_path

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ["dev", "test_id", "test_ood_generator", "test_ood_specialty", "real_dev", "real_test"]


def load_gold(real_labels: str) -> dict:
    gold = {}
    for p in [ROOT / "data" / "processed" / "synthetic_statements.jsonl",
              real_statements_path(real_labels)]:  # the full file, or its text-free copy in a public checkout
        if p.exists():
            for l in open(p):
                r = json.loads(l)
                gold[r["statement_id"]] = r
    return gold


COVERAGE_PROBLEMS: list[str] = []
SUBSET_REF = "llm_llama70b_zero"  # the large LLMs see a seeded 60-note sample of each synthetic split


def subset_notes() -> dict:
    """Note ids of the common evaluation subset per synthetic split: the seeded sample the large LLM baselines saw
    (read from the reference run's config.json; falls back to the notes present in its prediction files)."""
    out = {}
    cfg = ROOT / "results" / "predictions" / SUBSET_REF / "config.json"
    sampled = json.loads(cfg.read_text()).get("sampled_note_ids", {}) if cfg.exists() else {}
    for sp in SPLITS:
        if sp.startswith("real"):
            continue
        if sampled.get(sp):
            out[sp] = set(sampled[sp])
            continue
        f = ROOT / "results" / "predictions" / SUBSET_REF / f"{sp}.jsonl"
        if f.exists():
            out[sp] = {json.loads(l)["note_id"] for l in open(f)}
    return out


def coverage(model: str, sp: str, preds: list[dict], gold: dict) -> tuple[dict, str | None]:
    """Every statement of every predicted note must be predicted, with no unknown ids; a system may skip whole notes only if
    its run sampled notes on purpose (config.json max_notes_per_split > 0)."""
    gold_sp = {sid for sid, g in gold.items() if g.get("split") == sp}
    pred_ids = {p["statement_id"] for p in preds}
    unknown = pred_ids - gold_sp
    notes_pred = {gold[sid]["note_id"] for sid in pred_ids if sid in gold}
    notes_gold = {g["note_id"] for sid, g in gold.items() if g.get("split") == sp}
    missing_in_notes = {sid for sid in gold_sp if gold[sid]["note_id"] in notes_pred} - pred_ids
    cfg_p = ROOT / "results" / "predictions" / model / "config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    may_sample = (cfg.get("max_notes_per_split") or 0) > 0
    missing_notes = len(notes_gold - notes_pred)
    cov = {"n_gold_statements": len(gold_sp), "n_pred": len(pred_ids), "n_unknown": len(unknown),
           "n_missing_in_predicted_notes": len(missing_in_notes), "notes_predicted": len(notes_pred),
           "notes_in_split": len(notes_gold), "sampled": len(notes_pred) < len(notes_gold)}
    probs = []
    if unknown or missing_in_notes:
        probs.append(f"{len(unknown)} unknown ids, {len(missing_in_notes)} statements of predicted notes missing")
    if missing_notes and not may_sample:
        probs.append(f"{missing_notes} whole notes missing although the run did not sample notes")
    return cov, (f"{model}/{sp}: " + "; ".join(probs)) if probs else None


def evaluate_model(model: str, gold: dict, n_boot: int = 1000, subsets: dict | None = None) -> dict:
    pdir = ROOT / "results" / "predictions" / model
    out = {"model": model, "splits": {}}
    for sp in SPLITS:
        f = pdir / f"{sp}.jsonl"
        if not f.exists():
            continue
        preds = [json.loads(l) for l in open(f)]
        cov, problem = coverage(model, sp, preds, gold)
        if problem:
            COVERAGE_PROBLEMS.append(problem)
        rows = []
        for p in preds:
            g = gold.get(p["statement_id"])
            if g is None:
                continue
            rows.append({"note_id": g["note_id"], "gold": g["binary"], "pred": int(p["pred"]), "score": p.get("score"),
                         "type": "CRITICAL" if g["binary"] else g["type"], "planted": g.get("planted"),
                         "specialty": g["specialty"], "generator": g.get("generator"),
                         "specialty_group": g.get("specialty_group")})
        if not rows:
            continue
        m = metrics.compute(rows, n_boot=n_boot)
        by_spec = collections.defaultdict(list)
        for r in rows:
            by_spec[r["specialty_group"] if sp.startswith("real") else r["specialty"]].append(r)
        m["by_group"] = {k: {kk: v for kk, v in metrics.compute(v, n_boot=n_boot if sp.startswith("real") else 0).items() if kk in
                             ("n_notes", "n_critical", "recall", "precision", "f1", "f2", "fp_per_note", "ci95")}
                         for k, v in by_spec.items()}
        m["coverage"] = cov
        cfg = pdir / "config.json"
        if cfg.exists():
            pf = json.loads(cfg.read_text()).get("parse_failures")
            if pf is not None:
                m["llm_parse_failures_all_splits"] = pf
        out["splits"][sp] = m
        sub = (subsets or {}).get(sp)
        if sub:  # same notes for every system -> comparable synthetic columns
            rs = [r for r in rows if r["note_id"] in sub]
            if rs and len({r["note_id"] for r in rs}) == len(sub):
                out["splits"][f"{sp}@llm60"] = metrics.compute(rs, n_boot=n_boot)
            else:
                print(f"warning: {model} has no complete predictions for the common {sp} subset ({len(sub)} notes)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--real-labels", default="silver")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    gold = load_gold(a.real_labels)
    subsets = subset_notes()
    mdir = ROOT / "results" / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in a.models:
        res = evaluate_model(model, gold, a.n_boot, subsets)
        (mdir / f"{model}.json").write_text(json.dumps(res, indent=1))
        for sp, m in res["splits"].items():
            ci = m.get("ci95", {})
            rows.append({"model": model, "split": sp, "n_notes": m["n_notes"], "n_critical": m["n_critical"],
                         "recall": round(m["recall"], 4), "recall_ci": "-".join(f"{x:.3f}" for x in ci.get("recall", [])),
                         "precision": round(m["precision"], 4), "f1": round(m["f1"], 4), "f2": round(m["f2"], 4),
                         "pr_auc": round(m["pr_auc"], 4) if "pr_auc" in m else "",
                         "note_complete_capture": round(m["note_complete_capture"], 4) if m["note_complete_capture"] is not None else "",
                         "fp_per_note": round(m["fp_per_note"], 3),
                         **{f"fp_rate_{t}": (round(v["rate"], 4) if v["rate"] is not None else "") for t, v in m["fp_by_type"].items()}})
    summ = mdir / "summary.csv"
    existing = []
    if summ.exists():
        existing = [r for r in csv.DictReader(open(summ)) if r["model"] not in set(a.models)]
    allrows = existing + rows
    if allrows:
        keys = list(dict.fromkeys(k for r in allrows for k in r))
        with open(summ, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(allrows)
    for r in rows:
        print(f"{r['model']:28s} {r['split']:20s} R={r['recall']:.3f} P={r['precision']:.3f} F1={r['f1']:.3f} "
              f"complete={r['note_complete_capture']} fp/note={r['fp_per_note']}")


if __name__ == "__main__":
    main()
    if COVERAGE_PROBLEMS:
        print("COVERAGE PROBLEMS:\n  " + "\n  ".join(COVERAGE_PROBLEMS))
        raise SystemExit(2)
