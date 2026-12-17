"""Paired comparisons between systems: note-level paired bootstrap of the difference in recall / precision / F1.

Both systems are scored on the same statements (intersection of their prediction files), notes are resampled with
replacement, and the 95% interval of the difference plus the share of resamples in which the first system is NOT
better are reported. Pairs listed in configs/primary_comparisons.yaml (registered before any result of the compared systems)
are marked primary and decided on F2 with a Bonferroni-adjusted interval at level 1 - 0.05 / n_primary (`ci_primary`;
97.5% for the midterm's 2 primaries, also kept as `ci_bonferroni2`); all other pairs are exploratory.

The real_test split is guarded by the test lock (consulttrace.eval.test_lock): silver labels only for the unchanged midterm
prediction files, the final panel labels only after the systems freeze; a refusal is an error and every allowed comparison
is logged in logs/test_label_reads.jsonl. The midterm registration's primary pairs are marked primary only with silver
labels (the final analysis and its primaries: consulttrace.eval.final_analysis).

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.eval.compare --split real_test \
        --pairs qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev bioclinicalbert@realdev:llm_llama70b_zero
        [--real-labels silver|panel_dev|panel|panel_r0maj|panel_dev_r0maj]
Writes results/metrics/comparisons_<split>.json (silver labels) or results/metrics/<labels>/comparisons_<split>.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from consulttrace.eval import test_lock
from consulttrace.eval.evaluate import DEFAULT_LABELS, check_label_set, excluded_notes, load_gold

ROOT = Path(__file__).resolve().parents[3]


def _load(model: str, split: str, label_set: str = DEFAULT_LABELS) -> dict:
    """{statement_id: pred} of one system without the notes its run excluded on purpose (config.json excluded_note_ids);
    a real_test file is read only if the test lock allows it for `label_set`."""
    f = ROOT / "results" / "predictions" / model / f"{split}.jsonl"
    if not f.exists():
        return {}
    if split == test_lock.TEST_SPLIT:
        test_lock.require([model], label_set, tool="compare", root=ROOT, log=False)
    cfg_p = f.parent / "config.json"
    excl = excluded_notes(json.loads(cfg_p.read_text()), split) if cfg_p.exists() else set()
    rows = (json.loads(l) for l in open(f))
    return {r["statement_id"]: int(r["pred"]) for r in rows if r.get("note_id") not in excl}


def _prf(tp, fp, fn):
    r = tp / (tp + fn) if tp + fn else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = 5 * p * r / (4 * p + r) if 4 * p + r else 0.0
    return r, p, f1, f2


METRICS = ("recall", "precision", "f1", "f2")


def primary_pairs() -> dict:
    p = ROOT / "configs" / "primary_comparisons.yaml"
    if not p.exists():
        return {}
    import yaml
    cfg = yaml.safe_load(p.read_text())
    return {x["pair"]: {**x, "split": cfg["split"], "metric": cfg["metric"], "n_primary": len(cfg["primary"])} for x in cfg["primary"]}


def paired(gold: dict, a: dict, b: dict, n_boot: int = 2000, seed: int = 0, n_primary: int | None = None,
           family_alpha: float = 0.05) -> dict | None:
    ids = sorted(set(a) & set(b) & set(gold))
    if not ids:
        return None
    by_note = collections.defaultdict(list)
    for i in ids:
        by_note[gold[i]["note_id"]].append(i)
    notes = sorted(by_note)
    # per-note confusion counts for both systems: [tp_a, fp_a, fn_a, tp_b, fp_b, fn_b]
    C = np.zeros((len(notes), 6))
    for k, n in enumerate(notes):
        for i in by_note[n]:
            g = gold[i]["binary"]
            for off, pr in ((0, a[i]), (3, b[i])):
                C[k, off + 0] += pr and g
                C[k, off + 1] += pr and not g
                C[k, off + 2] += (not pr) and g
    tot = C.sum(0)
    A, B = _prf(*tot[:3]), _prf(*tot[3:])
    rng = np.random.default_rng(seed)
    D = []
    for _ in range(n_boot):
        s = C[rng.integers(0, len(notes), len(notes))].sum(0)
        x, y = _prf(*s[:3]), _prf(*s[3:])
        D.append([x[j] - y[j] for j in range(4)])
    D = np.array(D)
    out = {"n_notes": len(notes), "n_statements": len(ids), "n_critical": int(tot[0] + tot[2]),
           "a": dict(zip(METRICS, A)), "b": dict(zip(METRICS, B))}
    for j, m in enumerate(METRICS):
        out[f"delta_{m}"] = {"value": A[j] - B[j], "ci95": [float(np.percentile(D[:, j], 2.5)), float(np.percentile(D[:, j], 97.5))],
                             "ci_bonferroni2": [float(np.percentile(D[:, j], 1.25)), float(np.percentile(D[:, j], 98.75))],
                             "p_a_not_better": float((D[:, j] <= 0).mean())}
        if n_primary:  # the registered family-wise level: same resamples, so no other number changes
            q = 100 * family_alpha / (2 * n_primary)
            out[f"delta_{m}"]["ci_primary"] = [float(np.percentile(D[:, j], q)), float(np.percentile(D[:, j], 100 - q))]
    if n_primary:
        out["ci_primary_level"] = 1 - family_alpha / n_primary
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="real_test")
    ap.add_argument("--pairs", nargs="+", required=True, help="modelA:modelB (difference = A - B)")
    ap.add_argument("--real-labels", default=DEFAULT_LABELS)
    ap.add_argument("--out-dir", default=None, help="default: results/metrics (silver) or results/metrics/<labels>/")
    ap.add_argument("--purpose", default=None, help="why real_test is read (logged in logs/test_label_reads.jsonl)")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    check_label_set(a.real_labels)
    if a.split == test_lock.TEST_SPLIT:
        models = list(dict.fromkeys(m for pair in a.pairs for m in pair.split(":")))
        print(f"test lock: {test_lock.require(models, a.real_labels, tool='compare', purpose=a.purpose, root=ROOT)}")
    gold = load_gold(a.real_labels)
    res = {}
    for pair in a.pairs:
        ma, mb = pair.split(":")
        prim = primary_pairs().get(pair) if a.real_labels == DEFAULT_LABELS else None  # the midterm (silver) registration
        is_prim = bool(prim and prim["split"] == a.split)
        r = paired(gold, _load(ma, a.split, a.real_labels), _load(mb, a.split, a.real_labels), a.n_boot,
                   n_primary=prim["n_primary"] if is_prim else None)
        if r is None:
            print(f"skip {pair}: no common predictions on {a.split}")
            continue
        r["primary"] = is_prim
        if r["primary"]:
            d = r[f"delta_{prim['metric']}"]
            r["primary_decision"] = {"metric": prim["metric"], "interval": d["ci_primary"], "level": r["ci_primary_level"],
                                     "a_better": d["ci_primary"][0] > 0, "b_better": d["ci_primary"][1] < 0}
        res[pair] = r
        dr, df = r["delta_recall"], r["delta_f2"]
        ci = "ci_primary" if r["primary"] else "ci95"  # primary lines show the decision interval
        print(f"{pair:70s} n_notes={r['n_notes']:3d}  dRecall {dr['value']:+.3f} [{dr[ci][0]:+.3f}, {dr[ci][1]:+.3f}]  "
              f"dF2 {df['value']:+.3f} [{df[ci][0]:+.3f}, {df[ci][1]:+.3f}]"
              + (f"  PRIMARY ({100 * r['ci_primary_level']:.2f}%; A better: {r['primary_decision']['a_better']}, "
                 f"B better: {r['primary_decision']['b_better']})"
                 if r["primary"] else ""))
    out_dir = Path(a.out_dir) if a.out_dir else \
        ROOT / "results" / "metrics" / ("" if a.real_labels == DEFAULT_LABELS else a.real_labels)
    out = out_dir / f"comparisons_{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
