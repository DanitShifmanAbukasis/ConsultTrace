"""Run the classical baselines (majority, rules R1/R2, TF-IDF + logistic regression) and write predictions.

Operating points (no test data is ever used for a decision):
  * synthetic splits: threshold that maximises F2 (recall-weighted) on synthetic DEV;
  * real splits: the same synthetic-dev threshold ("as trained"), and a variant "<name>@realdev" whose threshold
    maximises F2 on the 20 REAL DEV notes (the proposal's "small dev part for thresholds").
Hyper-parameters (TF-IDF C) are chosen by PR-AUC on synthetic DEV.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.run_classic [--real-labels silver]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from consulttrace.baselines.rules import RULES
from consulttrace.baselines.tfidf import TfidfLR

ROOT = Path(__file__).resolve().parents[3]
PRED = ROOT / "results" / "predictions"
SYN_SPLITS = ["dev", "test_id", "test_ood_generator", "test_ood_specialty"]
REAL_SPLITS = ["real_dev", "real_test"]


def best_f2_threshold(scores: np.ndarray, gold: np.ndarray) -> float:
    """Threshold maximising F2 on dev; candidates are the unique (unrounded) scores, so the chosen cut never drops the
    statement that defines it. Vectorised over candidates (sort once, cumulative counts)."""
    scores, gold = np.asarray(scores, dtype=float), np.asarray(gold, dtype=int)
    if gold.sum() == 0:
        return 0.5
    order = np.argsort(-scores, kind="stable")
    s, g = scores[order], gold[order]
    tp, fp = np.cumsum(g), np.cumsum(1 - g)
    last = np.r_[s[1:] != s[:-1], True]  # last index of each tied score group -> threshold = that score
    tp, fp, thr = tp[last], fp[last], s[last]
    rec, prec = tp / gold.sum(), np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0)
    f2 = np.where(tp > 0, 5 * prec * rec / np.maximum(4 * prec + rec, 1e-12), -1)
    return float(thr[int(np.argmax(f2))])


def write_preds(name: str, rows_by_split: dict, scores_by_split: dict, thr_syn: float, thr_real: float | None,
                config: dict, pred_root: Path | None = None) -> None:
    """Writes <pred_root>/<name>/<split>.jsonl (+ the "@realdev" variant) and config.json; pred_root defaults to
    results/predictions (smoke runs pass their own root)."""
    for variant, thr_r in ((name, thr_syn), (f"{name}@realdev", thr_real)):
        if thr_r is None:
            continue
        d = (PRED if pred_root is None else Path(pred_root)) / variant
        d.mkdir(parents=True, exist_ok=True)
        for sp, rows in rows_by_split.items():
            if variant.endswith("@realdev") and sp not in REAL_SPLITS:
                continue
            thr = thr_r if sp in REAL_SPLITS else thr_syn
            with open(d / f"{sp}.jsonl", "w") as fh:
                for r, s in zip(rows, scores_by_split[sp]):
                    fh.write(json.dumps({"statement_id": r["statement_id"], "note_id": r["note_id"], "score": float(s),
                                         "pred": int(s >= thr)}) + "\n")
        (d / "config.json").write_text(json.dumps({**config, "threshold_synthetic_dev": thr_syn,
                                                   "threshold_real": thr_r if variant.endswith("@realdev") else thr_syn}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-labels", default="silver")
    a = ap.parse_args()
    syn = [json.loads(l) for l in open(ROOT / "data" / "processed" / "synthetic_statements.jsonl")]
    real_path = ROOT / "data" / "processed" / f"real_statements_{a.real_labels}.jsonl"
    if not real_path.exists():
        raise SystemExit(f"{real_path.relative_to(ROOT)} not found: the real statements hold MTSamples text and are withheld "
                         "from the public repository; rebuild them first (README §4.8). The committed baseline predictions "
                         "in results/predictions/ are the ones this command wrote.")
    real = [json.loads(l) for l in open(real_path)]
    train = [r for r in syn if r["split"] == "train"]
    by_split = {sp: [r for r in syn if r["split"] == sp] for sp in SYN_SPLITS}
    by_split.update({sp: [r for r in real if r["split"] == sp] for sp in REAL_SPLITS})
    by_split = {k: v for k, v in by_split.items() if v}
    gold = {sp: np.array([r["binary"] for r in rows]) for sp, rows in by_split.items()}
    log = {}
    # majority class
    write_preds("majority", by_split, {sp: np.zeros(len(r)) for sp, r in by_split.items()}, 0.5, None,
                {"model": "majority (always NOT critical)"})
    # rules
    for name, fn in RULES.items():
        sc = {sp: np.array([fn(r) for r in rows]) for sp, rows in by_split.items()}
        thr = 0.5 if name == "rules_section" else best_f2_threshold(sc["dev"], gold["dev"])
        thr_r = None if name == "rules_section" else best_f2_threshold(sc["real_dev"], gold["real_dev"])
        write_preds(name, by_split, sc, thr, thr_r, {"model": name, "trained": False})
        log[name] = {"threshold": thr, "threshold_realdev": thr_r}
    # TF-IDF + LR, C chosen on dev PR-AUC
    grid = {}
    for C in (0.3, 1.0, 3.0, 10.0):
        m = TfidfLR(C=C).fit(train)
        grid[C] = float(average_precision_score(gold["dev"], m.predict_proba(by_split["dev"])))
        print(f"tfidf C={C}: dev PR-AUC={grid[C]:.4f}", flush=True)
    C = max(grid, key=grid.get)
    model = TfidfLR(C=C).fit(train)
    sc = {sp: model.predict_proba(rows) for sp, rows in by_split.items()}
    thr = best_f2_threshold(sc["dev"], gold["dev"])
    thr_r = best_f2_threshold(sc["real_dev"], gold["real_dev"])
    write_preds("tfidf_lr", by_split, sc, thr, thr_r, {"model": "tfidf_lr", "C": C, "grid_dev_pr_auc": grid,
                                                       "n_train_statements": len(train)})
    log["tfidf_lr"] = {"C": C, "grid": grid, "threshold": thr, "threshold_realdev": thr_r,
                       "top_features": model.top_features(20)}
    # ablation: same model trained WITHOUT the planted look-alike distractor statements (research question)
    train_nd = [r for r in train if not (r["planted"] and not r["binary"])]
    model_nd = TfidfLR(C=C).fit(train_nd)
    sc = {sp: model_nd.predict_proba(rows) for sp, rows in by_split.items()}
    thr = best_f2_threshold(sc["dev"], gold["dev"])
    thr_r = best_f2_threshold(sc["real_dev"], gold["real_dev"])
    write_preds("tfidf_lr_no_distractors", by_split, sc, thr, thr_r,
                {"model": "tfidf_lr trained without planted distractor statements (ablation)", "C": C,
                 "n_train_statements": len(train_nd)})
    log["tfidf_lr_no_distractors"] = {"C": C, "threshold": thr, "threshold_realdev": thr_r, "n_train": len(train_nd)}
    (ROOT / "results" / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "experiment_logs" / "classic_baselines.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "top_features"} for k, v in log.items()}, indent=1))


if __name__ == "__main__":
    main()
