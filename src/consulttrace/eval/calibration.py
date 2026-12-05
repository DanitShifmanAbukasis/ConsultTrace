"""Score calibration of the trained systems on DEV data only.

Bio_ClinicalBERT is near-certain on synthetic notes and very unsure on real ones, so its max-F2 threshold on the 20 real dev
notes falls to about 1e-4. This module puts numbers on that, for the deck and README: median score of critical and of
non-critical statements on synthetic dev and real dev, the two thresholds, the 90th percentile of non-critical real-dev
scores, and how many real-dev false alarms score below 0.01. Dev splits only (synthetic `dev`, `real_dev`); no test split.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.calibration
Writes: results/metrics/calibration_dev.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from consulttrace.real.text_free import real_statements_path

ROOT = Path(__file__).resolve().parents[3]
SYSTEMS = ("bioclinicalbert", "qwen2.5-1.5b_lora", "qwen2.5-1.5b_yesno_zero", "tfidf_lr")


def _gold(path: Path, split: str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if f'"{split}"' not in line:  # fast pre-filter; the split is checked exactly below
                continue
            r = json.loads(line)
            if r["split"] == split:
                out[r["statement_id"]] = int(r["binary"])
    return out


def _scores(system: str, split: str) -> dict:
    p = ROOT / "results" / "predictions" / system / f"{split}.jsonl"
    if not p.exists():
        return {}
    rows = [json.loads(l) for l in open(p)]
    return {r["statement_id"]: r["score"] for r in rows if r.get("score") is not None}


def summarise(scores: dict, gold: dict, thr: float | None) -> dict | None:
    ids = [i for i in scores if i in gold]
    if not ids:
        return None
    s = np.array([scores[i] for i in ids], dtype=float)
    y = np.array([gold[i] for i in ids], dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    out = {"n": int(len(s)), "n_critical": int(y.sum()),
           "median_critical": float(np.median(pos)) if len(pos) else None,
           "median_not_critical": float(np.median(neg)) if len(neg) else None,
           "p90_not_critical": float(np.percentile(neg, 90)) if len(neg) else None}
    if thr is not None:
        fp = neg[neg >= thr]
        out.update({"threshold": thr, "n_false_alarms": int(len(fp)), "false_alarms_below_0.01": int((fp < 0.01).sum())})
    return out


def run() -> dict:
    syn = _gold(ROOT / "data" / "processed" / "synthetic_statements.jsonl", "dev")
    real = _gold(real_statements_path("silver"), "real_dev")  # the full file, or its text-free copy
    res = {"policy": "dev splits only (synthetic dev, real_dev); no test split is read", "systems": {}}
    for m in SYSTEMS:
        cfg_p = ROOT / "results" / "predictions" / m / "config.json"
        if not cfg_p.exists():
            continue
        cfg = json.loads(cfg_p.read_text())
        rd = ROOT / "results" / "predictions" / f"{m}@realdev" / "config.json"  # the variant thresholded on real dev
        thr_real = json.loads(rd.read_text()).get("threshold_real") if rd.exists() else None
        res["systems"][m] = {"synthetic_dev": summarise(_scores(m, "dev"), syn, cfg.get("threshold_synthetic_dev")),
                             "real_dev": summarise(_scores(m, "real_dev"), real, thr_real)}
    return res


def main() -> None:
    res = run()
    out = ROOT / "results" / "metrics" / "calibration_dev.json"
    out.write_text(json.dumps(res, indent=1))
    for m, v in res["systems"].items():
        a, b = v["synthetic_dev"] or {}, v["real_dev"] or {}
        print(f"{m}: median critical synthetic {a.get('median_critical')} vs real {b.get('median_critical')}; "
              f"thresholds {a.get('threshold')} / {b.get('threshold')}; real FP {b.get('n_false_alarms')} "
              f"({b.get('false_alarms_below_0.01')} below 0.01)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
