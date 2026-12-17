"""Evaluate prediction files against gold statement labels, per split and per subgroup.

Prediction files: results/predictions/<model>/<split>.jsonl with {statement_id, note_id, score|None, pred}.
Gold: data/processed/synthetic_statements.jsonl (or --synthetic-statements) and data/processed/real_statements_<labels>.jsonl
(or its text-free copy), built by `python -m consulttrace.data.build --real-labels <labels>`. Label sets: silver (default),
panel_dev and panel_dev_r0maj (the 20 real_dev notes only), panel and panel_r0maj (all 80 notes, after the systems freeze).

real_test is guarded by the test lock (consulttrace.eval.test_lock): by default it is evaluated only for the models the lock
allows (silver labels with the unchanged midterm prediction files, or the final panel labels after the systems freeze) and
skipped with a printed note for the others; asking for it explicitly (--splits real_test) when the lock refuses is an error.
Every allowed real_test evaluation appends one line to logs/test_label_reads.jsonl.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.eval.evaluate --models rules_section tfidf_lr ... [--real-labels silver]
        [--splits dev,real_dev] [--synthetic-statements data/processed/synthetic_statements_v2.jsonl]
Writes results/metrics/<model>.json and results/metrics/summary.csv with silver labels and the v1 synthetic statements; with
any other label set or synthetic file, results/metrics/<labels>[+<synthetic file stem>]/ (--out-dir overrides), so the
midterm files that `consulttrace.eval.reproduce` re-derives are never overwritten by another label set.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

from consulttrace.eval import metrics, test_lock
from consulttrace.real.text_free import real_statements_path

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ["dev", "test_id", "test_ood_generator", "test_ood_specialty", "real_dev", "real_test"]
TEST_SPLIT = test_lock.TEST_SPLIT
DEFAULT_LABELS = "silver"


def default_synthetic() -> Path:
    return ROOT / "data" / "processed" / "synthetic_statements.jsonl"


def check_label_set(real_labels: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_]+", real_labels or ""):
        raise SystemExit(f"invalid label set name {real_labels!r} (letters, digits and _ only)")
    return real_labels


def metrics_dir(real_labels: str = DEFAULT_LABELS, synthetic=None) -> Path:
    """results/metrics for silver labels and the v1 synthetic statements; a subfolder named after anything else."""
    syn = Path(synthetic) if synthetic else None
    tag = "" if real_labels == DEFAULT_LABELS else real_labels
    if syn is not None and syn.resolve() != default_synthetic().resolve():
        tag = f"{tag or real_labels}+{syn.stem}"
    return ROOT / "results" / "metrics" / tag if tag else ROOT / "results" / "metrics"


def load_gold(real_labels: str, synthetic=None) -> dict:
    """{statement_id: row} of the synthetic statements and of the real statements with `real_labels`."""
    check_label_set(real_labels)
    real = real_statements_path(real_labels)  # the full file, or its text-free copy in a public checkout
    if not real.exists():
        raise SystemExit(f"no real statements for label set {real_labels!r} ({real.name} or the full file): build them with "
                         f"`python -m consulttrace.data.build --real-only --real-labels {real_labels}`")
    syn = Path(synthetic) if synthetic else default_synthetic()
    if synthetic and not syn.exists():
        raise SystemExit(f"{syn} not found")
    gold = {}
    for p in [syn, real]:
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


def model_config(model: str) -> dict:
    p = ROOT / "results" / "predictions" / model / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def excluded_notes(cfg: dict, split: str) -> set:
    """Notes a run left out on purpose and records in config.json as "excluded_note_ids": {split: [note ids]} (e.g. the two
    worked examples of the real-dev-shot LLM): never required by the coverage check and never evaluated."""
    return set((cfg.get("excluded_note_ids") or {}).get(split) or [])


def coverage(model: str, sp: str, preds: list[dict], gold: dict) -> tuple[dict, str | None]:
    """Every statement of every predicted note must be predicted, with no unknown ids; a system may skip whole notes only if
    its run sampled notes on purpose (config.json max_notes_per_split > 0) or excluded them on purpose (config.json
    excluded_note_ids; reported in `excluded_notes`, and their predictions, if any, are dropped)."""
    cfg = model_config(model)
    excl = excluded_notes(cfg, sp)
    note_of = {p["statement_id"]: (gold.get(p["statement_id"]) or {}).get("note_id", p.get("note_id")) for p in preds}
    dropped = {sid for sid, n in note_of.items() if n in excl}
    gold_all = {sid for sid, g in gold.items() if g.get("split") == sp}
    gold_sp = {sid for sid in gold_all if gold[sid]["note_id"] not in excl}
    pred_ids = set(note_of) - dropped
    unknown = pred_ids - gold_sp
    notes_pred = {gold[sid]["note_id"] for sid in pred_ids if sid in gold}
    notes_all = {gold[sid]["note_id"] for sid in gold_all}
    notes_gold = notes_all - excl
    missing_in_notes = {sid for sid in gold_sp if gold[sid]["note_id"] in notes_pred} - pred_ids
    may_sample = (cfg.get("max_notes_per_split") or 0) > 0
    missing_notes = len(notes_gold - notes_pred)
    cov = {"n_gold_statements": len(gold_sp), "n_pred": len(pred_ids), "n_unknown": len(unknown),
           "n_missing_in_predicted_notes": len(missing_in_notes), "notes_predicted": len(notes_pred),
           "notes_in_split": len(notes_all), "sampled": len(notes_pred) < len(notes_gold)}
    if excl:  # only for runs that record exclusions, so every other metrics file keeps its exact form
        cov["excluded_notes"] = sorted(excl)
        cov["n_excluded_statements"] = len(gold_all) - len(gold_sp)
        if dropped:
            cov["n_excluded_predictions_dropped"] = len(dropped)
    probs = []
    if unknown or missing_in_notes:
        probs.append(f"{len(unknown)} unknown ids, {len(missing_in_notes)} statements of predicted notes missing")
    if missing_notes and not may_sample:
        probs.append(f"{missing_notes} whole notes missing although the run did not sample notes")
    return cov, (f"{model}/{sp}: " + "; ".join(probs)) if probs else None


def evaluate_model(model: str, gold: dict, n_boot: int = 1000, subsets: dict | None = None, splits=None,
                   label_set: str = DEFAULT_LABELS) -> dict:
    """Metrics of one system on `splits` (default: every split except real_test, which must be asked for and is checked by
    the test lock; the caller logs the read)."""
    pdir = ROOT / "results" / "predictions" / model
    out = {"model": model, "splits": {}}
    wanted = [sp for sp in SPLITS if sp != TEST_SPLIT] if splits is None else list(splits)
    for sp in [s for s in SPLITS if s in wanted]:
        f = pdir / f"{sp}.jsonl"
        if not f.exists():
            continue
        if sp == TEST_SPLIT:
            test_lock.require([model], label_set, tool="evaluate", root=ROOT, log=False)
        preds = [json.loads(l) for l in open(f)]
        cov, problem = coverage(model, sp, preds, gold)
        if problem:
            COVERAGE_PROBLEMS.append(problem)
        if cov.get("excluded_notes"):
            print(f"note: {model}/{sp}: notes excluded on purpose (config.json excluded_note_ids), not evaluated: "
                  f"{', '.join(cov['excluded_notes'])}")
        excl = set(cov.get("excluded_notes", []))
        rows = []
        for p in preds:
            g = gold.get(p["statement_id"])
            if g is None or g["note_id"] in excl:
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


def plan_splits(models: list[str], real_labels: str, requested: list[str] | None) -> tuple[dict, list[str]]:
    """Splits to evaluate per model, and the models whose real_test is evaluated. Without --splits: every split with a
    prediction file, real_test only where the test lock allows it (skipped with a note otherwise); with --splits real_test,
    a refusal is an error."""
    plan, with_test = {}, []
    pending = [m for m in models if (requested is None or TEST_SPLIT in requested)
               and (ROOT / "results" / "predictions" / m / f"{TEST_SPLIT}.jsonl").exists()]
    verdict = test_lock.check_each(pending, real_labels, root=ROOT) if pending else {}
    refused = [f"{m}: {why}" for m, (ok, why) in verdict.items() if not ok]
    if requested is not None and refused:
        raise SystemExit(f"TEST LOCK: evaluate may not compute metrics on {TEST_SPLIT} with {real_labels!r} labels: "
                         + "; ".join(refused))
    for m in models:
        pdir = ROOT / "results" / "predictions" / m
        sps = list(requested) if requested is not None else [sp for sp in SPLITS if (pdir / f"{sp}.jsonl").exists()]
        if m in verdict:
            ok, why = verdict[m]
            if ok:
                with_test.append(m)
            else:
                print(f"note: {m}: {TEST_SPLIT} not evaluated (test lock: {why})")
                sps = [sp for sp in sps if sp != TEST_SPLIT]
        plan[m] = sps
    return plan, with_test


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--real-labels", default=DEFAULT_LABELS,
                    help="silver (default) | panel_dev | panel_dev_r0maj | panel | panel_r0maj: data/processed/real_statements_<labels>.jsonl")
    ap.add_argument("--splits", default=None,
                    help=f"comma list of {','.join(SPLITS)} (default: every split with a prediction file; {TEST_SPLIT} only "
                         "where the test lock allows it)")
    ap.add_argument("--synthetic-statements", default=None,
                    help="synthetic statement file (default data/processed/synthetic_statements.jsonl; e.g. the data-v2 file)")
    ap.add_argument("--out-dir", default=None, help="default: results/metrics (silver, v1 synthetic) or results/metrics/<labels>/")
    ap.add_argument("--purpose", default=None, help=f"why {TEST_SPLIT} is read (logged in logs/test_label_reads.jsonl)")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    check_label_set(a.real_labels)
    requested = None
    if a.splits:
        requested = [sp.strip() for sp in a.splits.split(",") if sp.strip()]
        unknown = [sp for sp in requested if sp not in SPLITS]
        if unknown:
            raise SystemExit(f"unknown split(s) {unknown}; known: {SPLITS}")
    syn = Path(a.synthetic_statements) if a.synthetic_statements else None
    gold = load_gold(a.real_labels, syn)
    custom_syn = syn is not None and syn.resolve() != default_synthetic().resolve()
    subsets = None if custom_syn else subset_notes()  # the common 60-note subsets are notes of the v1 synthetic splits
    plan, with_test = plan_splits(a.models, a.real_labels, requested)
    if with_test:
        test_lock.log_read("evaluate", with_test, a.real_labels, a.purpose or test_lock.default_purpose(a.real_labels), root=ROOT)
    mdir = Path(a.out_dir) if a.out_dir else metrics_dir(a.real_labels, syn)
    mdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in a.models:
        res = evaluate_model(model, gold, a.n_boot, subsets, splits=plan[model], label_set=a.real_labels)
        if a.real_labels != DEFAULT_LABELS or custom_syn:
            res["real_labels"] = a.real_labels
            res["synthetic_statements"] = str(syn) if custom_syn else None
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
