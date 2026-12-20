"""Post-hoc checks on the real_dev notes only (exploratory; added after the methodology review of the final analysis).

Two questions the registered analysis leaves open, answered without reading any real_test label or prediction:

1. Matched numbers of flags. At their real-dev operating points two systems flag different numbers of statements, so their
   counts (false alarms by type, action items found by subtype) mix what a model ranks high with where its threshold
   falls. For the P1 pair (LoRA-Qwen vs its untrained twin) and the P3 arms (with vs without look-alikes, LoRA and BERT)
   each system's real_dev statements are ranked by its seed-ensemble score (final_analysis.mean_scores) and the top K are
   taken, for K = the number each system of the pair flags at its own real-dev threshold.
2. The training runs behind the P3 arms: per seed, the synthetic-dev PR-AUC, the validation loss (LoRA) or best epoch
   (BERT) from results/experiment_logs/<run>.json, and the real_dev PR-AUC of the seed's scores.

Reference labels: data/real/labels/real80_panel_dev.jsonl (AI-panel, real_dev). Output: results/final/posthoc_dev_checks.json
and .md. Usage: PYTHONPATH=src .venv/bin/python -m consulttrace.eval.posthoc_dev [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from consulttrace.eval import final_analysis as FA

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = "results/final/final_analysis.json"
LABELS = "data/real/labels/real80_panel_dev.jsonl"
OUT_JSON, OUT_MD = "results/final/posthoc_dev_checks.json", "results/final/posthoc_dev_checks.md"
SPLIT = "real_dev"
PAIRS = [("P1", "lora", "lora_twin"),
         ("P3 (LoRA, registered)", "lora_lookalikes_with", "lora_lookalikes_without"),
         ("P3 arms (BERT, exploratory)", "bert_lookalikes_with", "bert_lookalikes_without")]
ARM_SYSTEMS = ("lora_lookalikes_with", "lora_lookalikes_without", "bert_lookalikes_with", "bert_lookalikes_without")
TYPES = ("INPATIENT_PLAN", "HISTORY", "DONE_INPATIENT", "RULED_OUT", "OTHER")
SUBTYPES = ("MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_labels(root: Path) -> dict:
    out = {}
    for r in _jsonl(root / LABELS):
        out[r["statement_id"]] = {"binary": int(r["label"] == "CRITICAL"), "type": r["label"],
                                  "subtype": r.get("subtype") if r["label"] == "CRITICAL" else None}
    return out


def member_scores(root: Path, folder: str) -> dict[str, float]:
    return {r["statement_id"]: float(r["score"]) for r in _jsonl(root / "results" / "predictions" / folder / f"{SPLIT}.jsonl")}


def ensemble(root: Path, folders: list[str]) -> dict[str, float]:
    rows = [{sid: {"score": v} for sid, v in member_scores(root, f).items()} for f in folders]
    return FA.mean_scores(rows, folders, SPLIT)


def counts(selected: list[str], lab: dict) -> dict:
    tp = [s for s in selected if lab[s]["binary"]]
    fp = [s for s in selected if not lab[s]["binary"]]
    n_crit = Counter(lab[s]["subtype"] for s in lab if lab[s]["binary"])
    found = Counter(lab[s]["subtype"] for s in tp)
    return {"flagged": len(selected), "tp": len(tp), "fp": len(fp),
            "fp_by_type": {t: sum(lab[s]["type"] == t for s in fp) for t in TYPES},
            "found_by_subtype": {st: f"{found.get(st, 0)} of {n_crit.get(st, 0)}" for st in SUBTYPES if n_crit.get(st)}}


def top_k(scores: dict, k: int) -> list[str]:
    return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def parse_lora_log(log: dict) -> dict:
    vals, trains = [], []
    for line in log.get("train_log") or []:
        m = re.match(r"^\s*(\d+)\s+val\s+([\d.]+)", line)
        if m:
            vals.append((int(m.group(1)), float(m.group(2))))
            continue
        m = re.match(r"^\s*(\d+)\s+([\d.]+)\s", line)
        if m:
            trains.append((int(m.group(1)), float(m.group(2))))
    late = [t for t in trains if t[0] >= 100]
    out = {"val_loss_final": vals[-1][1] if vals else None, "val_loss_min": min(v for _, v in vals) if vals else None,
           "val_loss_min_iter": min(vals, key=lambda x: x[1])[0] if vals else None,
           "train_loss_max_after_iter_100": max(t[1] for t in late) if late else None,
           "train_loss_max_iter": max(late, key=lambda x: x[1])[0] if late else None}
    return out


def run(root: Path = ROOT) -> dict:
    fa = json.loads((root / ANALYSIS).read_text(encoding="utf-8"))
    lab = load_labels(root)
    systems = fa["systems"]
    ens, flags_at_op = {}, {}
    for name in {n for _, a, b in PAIRS for n in (a, b)}:
        s = systems[name]
        folders = [p.split("/")[-1] for p in s["prediction_dirs"]]
        ens[name] = {sid: v for sid, v in ensemble(root, folders).items() if sid in lab}
        thr = s["thresholds"]["real_dev"]
        flags_at_op[name] = sum(v >= thr for v in ens[name].values())
        recorded = s["metrics"][SPLIT]["operating_points"]["real_dev_threshold"]["n_pred_critical"]
        if flags_at_op[name] != recorded:
            raise SystemExit(f"{name}: {flags_at_op[name]} flags recomputed vs {recorded} in {ANALYSIS}")
    pairs = []
    for pid, a, b in PAIRS:
        rows = []
        for k in sorted({flags_at_op[a], flags_at_op[b]}):
            rows.append({"k": k, "a": counts(top_k(ens[a], k), lab), "b": counts(top_k(ens[b], k), lab)})
        pairs.append({"id": pid, "a": a, "b": b, "a_label": systems[a]["label"], "b_label": systems[b]["label"],
                      "flags_at_real_dev_threshold": {a: flags_at_op[a], b: flags_at_op[b]},
                      "pr_auc": {a: float(average_precision_score([lab[s]["binary"] for s in ens[a]], list(ens[a].values()))),
                                 b: float(average_precision_score([lab[s]["binary"] for s in ens[b]], list(ens[b].values())))},
                      "matched": rows})
    runs = []
    for name in ARM_SYSTEMS:
        for p in systems[name]["prediction_dirs"]:
            folder = p.split("/")[-1]
            run_name = folder.split("@")[0]
            log = json.loads((root / "results" / "experiment_logs" / f"{run_name}.json").read_text(encoding="utf-8"))
            sc = {sid: v for sid, v in member_scores(root, folder).items() if sid in lab}
            rec = {"system": name, "run": run_name,
                   "synthetic_dev_pr_auc": log.get("dev_pr_auc") if log.get("dev_pr_auc") is not None
                   else (log.get("best") or {}).get("pr_auc"),
                   "real_dev_pr_auc": float(average_precision_score([lab[s]["binary"] for s in sc], list(sc.values())))}
            rec.update(parse_lora_log(log) if run_name.startswith("lora") else {"best_epoch": (log.get("best") or {}).get("epoch")})
            runs.append(rec)
    return {"what": "post-hoc checks on the real_dev notes only (exploratory; added after the methodology review); no "
                    "real_test label or prediction is read",
            "labels": LABELS, "analysis": ANALYSIS, "pairs": pairs, "p3_arm_runs": runs}


def to_md(out: dict) -> str:
    L = ["# Post-hoc checks on the real_dev notes (exploratory)", "",
         f"Generated by `python -m consulttrace.eval.posthoc_dev` from `{out['analysis']}` (systems, thresholds, prediction "
         f"folders) and `{out['labels']}` (AI-panel labels). {out['what'].capitalize()}.", "",
         "## 1. The same number of flags", "",
         "Each system's 1,256 real_dev statements are ranked by its seed-ensemble score and the top K are taken, for K = the "
         "number each system of the pair flags at its own real-dev threshold (first rows: the operating points).", ""]
    for p in out["pairs"]:
        a, b = p["a"], p["b"]
        L += [f"### {p['id']}: {p['a_label']} (A) vs {p['b_label']} (B)", "",
              f"Flags at the real-dev thresholds: A {p['flags_at_real_dev_threshold'][a]}, B "
              f"{p['flags_at_real_dev_threshold'][b]}; real_dev PR-AUC A {p['pr_auc'][a]:.3f}, B {p['pr_auc'][b]:.3f}.", "",
              "| K | system | action items found (of 39) | false alarms | in-hospital plan | history | done in hospital | "
              "ruled out | other | new drug | drug change | follow-up test | follow-up visit | restriction |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in p["matched"]:
            for tag in ("a", "b"):
                c = r[tag]
                f, s = c["fp_by_type"], c["found_by_subtype"]
                L.append(f"| {r['k']} | {tag.upper()} | {c['tp']} | {c['fp']} | {f['INPATIENT_PLAN']} | {f['HISTORY']} | "
                         f"{f['DONE_INPATIENT']} | {f['RULED_OUT']} | {f['OTHER']} | {s.get('MED_START', '—')} | "
                         f"{s.get('MED_CHANGE', '—')} | {s.get('FOLLOW_UP_TEST', '—')} | {s.get('FOLLOW_UP_VISIT', '—')} | "
                         f"{s.get('RESTRICTION', '—')} |")
        L.append("")
    L += ["## 2. The training runs behind the P3 arms", "",
          "| system | run | synthetic-dev PR-AUC | real_dev PR-AUC | final validation loss | lowest validation loss (iteration) "
          "| highest training loss after iteration 100 (iteration) | BERT best epoch |", "|---|---|---|---|---|---|---|---|"]
    for r in out["p3_arm_runs"]:
        def f(x, n=3):
            return "—" if x is None else f"{x:.{n}f}"
        vmin = f(r.get("val_loss_min"))
        if r.get("val_loss_min_iter") is not None:
            vmin += f" ({r['val_loss_min_iter']})"
        tmax = f(r.get("train_loss_max_after_iter_100"))
        if r.get("train_loss_max_iter") is not None:
            tmax += f" ({r['train_loss_max_iter']})"
        L.append(f"| {r['system']} | `{r['run']}` | {f(r['synthetic_dev_pr_auc'])} | {f(r['real_dev_pr_auc'])} | "
                 f"{f(r.get('val_loss_final'))} | {vmin} | {tmax} | {r.get('best_epoch') or '—'} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the committed outputs differ from a fresh run")
    a = ap.parse_args(argv)
    out = run()
    js, md = json.dumps(out, indent=1) + "\n", to_md(out)
    if a.check:
        same = (ROOT / OUT_JSON).read_text(encoding="utf-8") == js and (ROOT / OUT_MD).read_text(encoding="utf-8") == md
        print("up to date" if same else "STALE")
        sys.exit(0 if same else 1)
    (ROOT / OUT_JSON).write_text(js, encoding="utf-8")
    (ROOT / OUT_MD).write_text(md, encoding="utf-8")
    print(OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
