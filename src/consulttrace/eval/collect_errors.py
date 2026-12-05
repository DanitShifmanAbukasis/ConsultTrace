"""Collect model errors on a split (with context) for systematic error analysis.

Policy (decision D19): error analysis reads DEV data only (real_dev, synthetic dev). Test splits are refused unless
--final-evaluation is given (after the final results are frozen).

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.eval.collect_errors --models tfidf_lr@realdev bioclinicalbert@realdev llm_llama70b_zero \
        --split real_dev [--real-labels silver]
Writes results/error_analysis/errors_<split>.jsonl (one row per (model, statement) error) and a per-statement
matrix errors_<split>_matrix.csv (which models got each gold-critical / predicted-critical statement wrong).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="real_dev")
    ap.add_argument("--final-evaluation", action="store_true", help="allow test splits (only after results are frozen)")
    ap.add_argument("--real-labels", default="silver")
    a = ap.parse_args()
    if a.split not in ("dev", "real_dev") and not a.final_evaluation:
        raise SystemExit(f"refusing --split {a.split}: error analysis uses dev data only (D19); pass --final-evaluation after the final freeze")
    src = ROOT / "data" / "processed" / (f"real_statements_{a.real_labels}.jsonl" if a.split.startswith("real") else "synthetic_statements.jsonl")
    gold = {json.loads(l)["statement_id"]: json.loads(l) for l in open(src)}
    labels = {}
    lab_path = ROOT / "data" / "real" / "labels" / f"real80_{a.real_labels}.jsonl"
    if a.split.startswith("real") and lab_path.exists():
        labels = {json.loads(l)["statement_id"]: json.loads(l) for l in open(lab_path)}
    out_dir = ROOT / "results" / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, matrix = [], collections.defaultdict(dict)
    for m in a.models:
        f = ROOT / "results" / "predictions" / m / f"{a.split}.jsonl"
        if not f.exists():
            print(f"skip {m}: no predictions for {a.split}")
            continue
        for l in open(f):
            p = json.loads(l)
            g = gold.get(p["statement_id"])
            if g is None:
                continue
            matrix[p["statement_id"]][m] = int(p["pred"])
            if int(p["pred"]) != g["binary"]:
                lab = labels.get(p["statement_id"], {})
                rows.append({"model": m, "error": "FN" if g["binary"] else "FP", "statement_id": p["statement_id"],
                             "note_id": g["note_id"], "specialty": g["specialty"], "section": g["section"],
                             "text": g["text"], "prev_text": g["prev_text"], "next_text": g["next_text"],
                             "gold_type": g["type"], "gold_subtype": g.get("subtype"), "score": p.get("score"),
                             "label_uncertain": lab.get("uncertain"), "label_source": lab.get("source"),
                             "label_rule": lab.get("rule")})
    with open(out_dir / f"errors_{a.split}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sids = [s for s in matrix if gold[s]["binary"] or any(matrix[s].values())]
    with open(out_dir / f"errors_{a.split}_matrix.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["statement_id", "gold", "gold_type", "section", "text"] + a.models)
        for s in sids:
            g = gold[s]
            w.writerow([s, g["binary"], g["type"], g["section"], g["text"][:200]] + [matrix[s].get(m, "") for m in a.models])
    c = collections.Counter((r["model"], r["error"]) for r in rows)
    print(f"{len(rows)} errors written; per model: {dict(c)}")


if __name__ == "__main__":
    main()
