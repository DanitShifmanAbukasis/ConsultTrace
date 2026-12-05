"""Evaluation metrics for statement-level critical-recommendation detection.

Primary metric: F2 of CRITICAL statements (recall-weighted, beta = 2: a missed recommendation is the costly error, but
flagging everything does not win; decision D21). Also: recall, precision, F1, PR-AUC (when scores exist), false positives
by statement type ("noise copied into the letter", with Wilson 95% intervals), note-level complete-capture rate, and
note-level bootstrap 95% CIs of recall, precision, F1 and F2.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

TYPES = ["HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "f2": f2}


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if not n:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, mid - half)), float(min(1.0, mid + half))]


def compute(rows: list[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """rows: dicts with note_id, gold (0/1), pred (0/1), type (gold type), optional score, optional planted (bool)."""
    gold = np.array([r["gold"] for r in rows], dtype=int)
    pred = np.array([r["pred"] for r in rows], dtype=int)
    tp = int(((gold == 1) & (pred == 1)).sum())
    fp = int(((gold == 0) & (pred == 1)).sum())
    fn = int(((gold == 1) & (pred == 0)).sum())
    out = {"n_statements": len(rows), "n_critical": int(gold.sum()), "n_pred_critical": int(pred.sum()),
           "tp": tp, "fp": fp, "fn": fn, **_prf(tp, fp, fn)}
    if all("score" in r and r["score"] is not None for r in rows) and gold.sum() and gold.sum() < len(gold):
        out["pr_auc"] = float(average_precision_score(gold, [r["score"] for r in rows]))
    # false positives by gold type: rate = FP of that type / all statements of that type
    fp_by_type, n_by_type = collections.Counter(), collections.Counter()
    fp_planted, n_planted = collections.Counter(), collections.Counter()
    for r in rows:
        if r["gold"] == 0:
            n_by_type[r["type"]] += 1
            fp_by_type[r["type"]] += r["pred"]
            if r.get("planted"):
                n_planted[r["type"]] += 1
                fp_planted[r["type"]] += r["pred"]
    out["fp_by_type"] = {t: {"fp": fp_by_type[t], "n": n_by_type[t], "rate": fp_by_type[t] / n_by_type[t] if n_by_type[t] else None,
                             "ci95": wilson(fp_by_type[t], n_by_type[t])} for t in TYPES}
    if n_planted:
        out["fp_planted_distractors"] = {t: {"fp": fp_planted[t], "n": n_planted[t], "rate": fp_planted[t] / n_planted[t] if n_planted[t] else None}
                                         for t in TYPES if t != "OTHER"}
    # note level
    by_note = collections.defaultdict(list)
    for r in rows:
        by_note[r["note_id"]].append(r)
    notes_with_crit = [n for n, rs in by_note.items() if any(x["gold"] for x in rs)]
    complete = [all(x["pred"] for x in by_note[n] if x["gold"]) for n in notes_with_crit]
    out["n_notes"] = len(by_note)
    out["note_complete_capture"] = float(np.mean(complete)) if complete else None
    out["fp_per_note"] = fp / len(by_note) if by_note else None
    # bootstrap over notes
    if n_boot and len(by_note) > 1:
        rng = np.random.default_rng(seed)
        keys = list(by_note)
        agg = {k: np.array([[sum(x["gold"] & x["pred"] for x in by_note[k]),
                             sum((1 - x["gold"]) & x["pred"] for x in by_note[k]),
                             sum(x["gold"] & (1 - x["pred"]) for x in by_note[k])]]) for k in keys}
        mat = np.concatenate([agg[k] for k in keys])
        rec, pre, f1, f2 = [], [], [], []
        for _ in range(n_boot):
            idx = rng.integers(0, len(keys), len(keys))
            t, f, n = mat[idx].sum(0)
            m = _prf(int(t), int(f), int(n))
            rec.append(m["recall"]); pre.append(m["precision"]); f1.append(m["f1"]); f2.append(m["f2"])
        out["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in
                       (("recall", rec), ("precision", pre), ("f1", f1), ("f2", f2))}
    return out


def threshold_for_recall(scores: list[float], gold: list[int], target: float = 0.9) -> float:
    """Highest threshold whose recall on (dev) data reaches the target."""
    s = np.asarray(scores); g = np.asarray(gold)
    if g.sum() == 0:
        return 0.5
    order = np.sort(np.unique(s))[::-1]
    for t in order:
        if ((s >= t) & (g == 1)).sum() / g.sum() >= target:
            return float(t)
    return float(order[-1])


def save(metrics: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2))
