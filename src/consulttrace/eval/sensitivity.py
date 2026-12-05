"""Pre-registered sensitivity analyses of the primary comparisons (decision D25; `configs/primary_comparisons.yaml`).

Registered before any evaluation existed. They test whether the primary results depend on
* the labelling convention of rule A1 (trained models learn it from the synthetic labels, the prompt does not state it):
  ΔF2 without the statements whose final label was decided by rule A1, and recall / Δrecall separately on the positives
  that BOTH blind annotators labelled CRITICAL and on the positives decided by adjudication;
* the note selection (only notes screened "yes") and uncertain silver labels;
* the real-dev threshold that only trained systems receive (the trained systems with their synthetic-dev threshold);
* the operating point at all (threshold-free PR-AUC of the matched Qwen pair).
They are reported next to the primary results and never change the primary decision.

Label provenance per final (seg_v3) real statement is rebuilt from the annotation files:
  annotators A / B (seg_v1 ids)  data/real/annotation/{A,B}/batch_*.jsonl
  seg_v3 -> seg_v1 id map         data/real/annotation/resegment_map.json
  adjudication rule               data/real/annotation/adjudicated/{adjudications,resegment_adjudications}.jsonl
and written to data/real/annotation/label_provenance.jsonl.

Usage: PYTHONPATH=src .venv/bin/python -m consulttrace.eval.sensitivity [--n-boot 2000]
Writes results/metrics/sensitivity_real_test.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score

from consulttrace.eval.compare import _load, paired
from consulttrace.eval.evaluate import load_gold
from consulttrace.real.text_free import real_notes_path, real_statements_path

ROOT = Path(__file__).resolve().parents[3]
ANN = ROOT / "data" / "real" / "annotation"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def build_provenance() -> dict:
    """seg_v3 statement id -> {a, b (binary labels of the blind annotators), rule (adjudication rule or None), source,
    uncertain, binary (final silver), note_id, split, screen}."""
    ab = {}
    for who in ("A", "B"):
        for f in sorted((ANN / who).glob("batch_*.jsonl")):
            for r in _jsonl(f):
                ab.setdefault(r["statement_id"], {})[who] = int(r["label"] == "CRITICAL")
    v1_of = json.loads((ANN / "resegment_map.json").read_text())["new_to_segv1"]
    adj = {r["statement_id"]: r for r in _jsonl(ANN / "adjudicated" / "adjudications.jsonl")}
    readj = {r["statement_id"]: r for r in _jsonl(ANN / "adjudicated" / "resegment_adjudications.jsonl")}
    silver = {r["statement_id"]: r for r in _jsonl(ROOT / "data" / "real" / "labels" / "real80_silver.jsonl")}
    screen = {r["id"]: r.get("screen_include") for r in _jsonl(real_notes_path())}  # full file or text-free copy
    out = {}
    for g in _jsonl(real_statements_path("silver")):  # full file or text-free copy
        sid = g["statement_id"]
        v1 = v1_of.get(sid, sid)
        src = (silver.get(sid) or {}).get("source", "")
        if sid in readj:
            rule = readj[sid].get("rule")
        elif "adjudicated" in src and v1 in adj:
            rule = adj[v1].get("rule")
        else:
            rule = None
        lab = ab.get(v1, {})
        out[sid] = {"statement_id": sid, "note_id": g["note_id"], "split": g["split"], "binary": int(g["binary"]),
                    "a": lab.get("A"), "b": lab.get("B"), "rule": rule, "source": src,
                    "uncertain": bool((silver.get(sid) or {}).get("uncertain")), "screen": screen.get(g["note_id"])}
    return out


def _summ(r: dict | None, metrics=("f2", "recall", "precision")) -> dict | None:
    if not r:
        return None
    return {"n_notes": r["n_notes"], "n_statements": r["n_statements"], "n_critical": r["n_critical"],
            **{f"a_{m}": r["a"][m] for m in metrics}, **{f"b_{m}": r["b"][m] for m in metrics},
            **{f"delta_{m}": {"value": r[f"delta_{m}"]["value"], "ci95": r[f"delta_{m}"]["ci95"]} for m in metrics}}


def _scores(model: str, split: str) -> dict:
    f = ROOT / "results" / "predictions" / model / f"{split}.jsonl"
    return {json.loads(l)["statement_id"]: json.loads(l).get("score") for l in open(f)} if f.exists() else {}


def paired_pr_auc(gold: dict, sa: dict, sb: dict, n_boot: int = 2000, seed: int = 0) -> dict | None:
    ids = sorted(i for i in set(sa) & set(sb) & set(gold) if sa[i] is not None and sb[i] is not None)
    if not ids:
        return None
    by_note = collections.defaultdict(list)
    for i in ids:
        by_note[gold[i]["note_id"]].append(i)
    notes = sorted(by_note)
    y = {n: np.array([gold[i]["binary"] for i in by_note[n]]) for n in notes}
    a = {n: np.array([sa[i] for i in by_note[n]]) for n in notes}
    b = {n: np.array([sb[i] for i in by_note[n]]) for n in notes}

    def ap(sel):
        yy = np.concatenate([y[n] for n in sel])
        if yy.sum() == 0 or yy.sum() == len(yy):
            return None
        return (average_precision_score(yy, np.concatenate([a[n] for n in sel])),
                average_precision_score(yy, np.concatenate([b[n] for n in sel])))
    va, vb = ap(notes)
    rng = np.random.default_rng(seed)
    D = []
    for _ in range(n_boot):
        r = ap([notes[k] for k in rng.integers(0, len(notes), len(notes))])
        if r:
            D.append(r[0] - r[1])
    D = np.array(D)
    return {"n_notes": len(notes), "n_statements": len(ids), "a_pr_auc": float(va), "b_pr_auc": float(vb),
            "delta_pr_auc": {"value": float(va - vb), "ci95": [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))]}}


SHARED_CSV = ROOT / "reports" / "eda" / "tables" / "shared_critical_statements.csv"
SYN_SYSTEMS = ("bioclinicalbert", "qwen2.5-1.5b_lora", "tfidf_lr")


def shared_critical_recall() -> dict:
    """Synthetic-test recall with and without the CRITICAL statements whose text repeats a train sentence verbatim
    (EDA leakage table). Descriptive: a large drop would mean memorised sentences inflate synthetic recall."""
    import csv
    if not SHARED_CSV.exists():
        return {}
    shared = {r["statement_id"] for r in csv.DictReader(open(SHARED_CSV, encoding="utf-8"))}
    gold = load_gold("silver")
    out = {}
    for sp in ("test_id", "test_ood_generator"):
        pos = [sid for sid, g in gold.items() if g.get("split") == sp and g["binary"]]
        for m in SYN_SYSTEMS:
            pr = _load(m, sp)
            if not pr:
                continue
            allp = [s for s in pos if s in pr]
            keep = [s for s in allp if s not in shared]
            rec = lambda ids: sum(pr[s] for s in ids) / len(ids) if ids else None  # noqa: E731
            out.setdefault(sp, {})[m] = {"n_critical": len(allp), "n_shared": len(allp) - len(keep),
                                         "recall_all": rec(allp), "recall_without_shared": rec(keep)}
    return out


def _f2(pred: np.ndarray, y: np.ndarray) -> float:
    tp = int((pred & (y == 1)).sum())
    return 5 * tp / (5 * tp + 4 * int((~pred & (y == 1)).sum()) + int((pred & (y == 0)).sum())) if tp else 0.0


def threshold_bootstrap(n_boot: int = 1000, seed: int = 0) -> dict:
    """EXPLORATORY, added after an internal review (not pre-registered): how much do the primary results depend on the threshold
    chosen on only 20 real dev notes? The max-F2 threshold of every thresholded system is re-chosen on bootstrap resamples
    of the real-dev notes and applied to the fixed real-test scores; Llama-70B's answers have no threshold. Reports the
    distribution of ΔF2 (A − B) on the real test notes."""
    from consulttrace.baselines.run_classic import best_f2_threshold
    gold = load_gold("silver")
    dev_ids = sorted(k for k, v in gold.items() if v.get("split") == "real_dev")
    test_ids = sorted(k for k, v in gold.items() if v.get("split") == "real_test")
    y_test = np.array([gold[i]["binary"] for i in test_ids])
    notes = sorted({gold[i]["note_id"] for i in dev_ids})
    by_note = {n: [i for i in dev_ids if gold[i]["note_id"] == n] for n in notes}

    def arrays(model):
        sd, st = _scores(model, "real_dev"), _scores(model, "real_test")
        if not sd or not st or any(sd.get(i) is None for i in dev_ids) or any(st.get(i) is None for i in test_ids):
            return None
        return sd, np.array([st[i] for i in test_ids], dtype=float)

    def fixed(model):
        pr = _load(model, "real_test")
        return np.array([bool(pr.get(i, 0)) for i in test_ids]) if pr else None
    pairs = {"qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev": ("qwen2.5-1.5b_lora@realdev", "qwen2.5-1.5b_yesno_zero@realdev"),
             "bioclinicalbert@realdev:llm_llama70b_zero": ("bioclinicalbert@realdev", "llm_llama70b_zero")}
    rng = np.random.default_rng(seed)
    draws = [[notes[k] for k in rng.integers(0, len(notes), len(notes))] for _ in range(n_boot)]
    out = {"note": "exploratory (review L2-32), not pre-registered; real-dev thresholds re-chosen on note-level bootstrap "
                   "resamples of the 20 real dev notes, real-test scores fixed", "n_boot": n_boot, "pairs": {}}
    for key, (ma, mb) in pairs.items():
        sides = {}
        for m in (ma, mb):
            a = arrays(m)
            sides[m] = ("scores", a) if a else ("fixed", fixed(m))
        if any(v[1] is None for v in sides.values()):
            out["pairs"][key] = None
            continue

        def f2s(sel):
            res, thr = {}, {}
            for m, (kind, v) in sides.items():
                if kind == "fixed":
                    res[m] = _f2(v, y_test)
                    continue
                sd, st = v
                ids = [i for n in sel for i in by_note[n]]
                t = best_f2_threshold(np.array([sd[i] for i in ids], dtype=float), np.array([gold[i]["binary"] for i in ids]))
                thr[m], res[m] = t, _f2(st >= t, y_test)
            return res, thr
        obs, _ = f2s(notes)
        deltas, f2a, thrs = [], [], collections.defaultdict(list)
        for sel in draws:
            r, t = f2s(sel)
            deltas.append(r[ma] - r[mb])
            f2a.append(r[ma])
            for m, v in t.items():
                thrs[m].append(v)
        D = np.array(deltas)
        out["pairs"][key] = {"observed_delta_f2": obs[ma] - obs[mb], "median_delta_f2": float(np.median(D)),
                             # spread over re-drawn dev thresholds with the test notes fixed: not a sampling CI
                             "threshold_range95": [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))],
                             "share_positive": float((D > 0).mean()), "share_negative": float((D < 0).mean()),
                             "a_f2_range95": [float(np.percentile(f2a, 2.5)), float(np.percentile(f2a, 97.5))],
                             "threshold_range": {m: [float(min(v)), float(max(v))] for m, v in thrs.items()}}
    return out


def ablation_lenses(gold_all: dict, n_boot: int = 2000) -> dict:
    """EXPLORATORY, added after an internal review: the look-alike ablation (same model trained with vs without the planted
    look-alikes) under the three lenses used for primary #1 — real-dev threshold, synthetic-dev threshold (no real data),
    threshold-free PR-AUC — each a note-level paired bootstrap on the real test notes."""
    out = {"note": "exploratory (review L3-02), not pre-registered; one seed per configuration; the no-look-alike training "
                   "sets also have a higher share of positives (class prior shift)", "pairs": {}}
    for base in ("bioclinicalbert", "tfidf_lr"):
        a, b = base, f"{base}_no_distractors"
        r = {"real_dev_threshold": _summ(paired(gold_all, _load(f"{a}@realdev", "real_test"), _load(f"{b}@realdev", "real_test"),
                                                n_boot)),
             "synthetic_dev_threshold": _summ(paired(gold_all, _load(a, "real_test"), _load(b, "real_test"), n_boot)),
             "pr_auc": paired_pr_auc(gold_all, _scores(a, "real_test"), _scores(b, "real_test"), n_boot)}
        out["pairs"][f"{a}:{b}"] = r
    return out


NONREC_SECTIONS = ("medications / allergies", "HPI / reason / course", "ROS / exam")


def is_nonrec_positive(g: dict) -> bool:
    """A CRITICAL statement written outside the consultant's recommendations: a current/inpatient medication-list line or a
    narrative (HPI, ROS) line — rule A1 can make these critical. Discharge-medication lines stay (they are the plan)."""
    from consulttrace.eda.textfeat import section_category
    sec = g.get("section") or ""
    return bool(g.get("binary")) and section_category(sec) in NONREC_SECTIONS and "DISCHARGE" not in sec.upper()


def construct_sensitivity(gold_all: dict, n_boot: int = 2000) -> dict:
    """EXPLORATORY, added after an internal review: ΔF2 of both primary comparisons without the positives that are not the
    consultant's recommendations (medication-list or narrative lines made critical by rule A1)."""
    cfg = yaml.safe_load((ROOT / "configs" / "primary_comparisons.yaml").read_text())
    split = cfg["split"]
    drop = {s for s, g in gold_all.items() if is_nonrec_positive(g)}
    sub = {s: g for s, g in gold_all.items() if s not in drop}
    out = {"note": "exploratory (review L3-07), not pre-registered; removes positives in current/inpatient medication lists, "
                   "HPI and ROS sections (discharge-medication lines kept)",
           "n_removed": len(drop), "n_critical_left": sum(g["binary"] for g in sub.values()), "pairs": {}}
    for p in cfg["primary"]:
        ma, mb = p["pair"].split(":")
        out["pairs"][p["pair"]] = _summ(paired(sub, _load(ma, split), _load(mb, split), n_boot))
    return out


SEED_SETS = {"qwen2.5-1.5b_lora": ("qwen2.5-1.5b_lora@realdev", "qwen2.5-1.5b_lora_s14@realdev", "qwen2.5-1.5b_lora_s15@realdev"),
             "bioclinicalbert": ("bioclinicalbert@realdev", "bioclinicalbert_s14@realdev", "bioclinicalbert_s15@realdev")}


def seed_ensemble(gold_test: dict, n_boot: int = 2000) -> dict:
    """The final analysis's registered systems (amendment 1) on silver labels: the per-statement mean score of seeds 13-15
    with one max-F2 threshold on real_dev, against the registered comparator; 95% interval and the final's 98.33% level
    (exploratory; added after an internal review and the midterm results — logged in docs/run_log.md)."""
    from consulttrace.baselines.run_classic import best_f2_threshold
    gold_dev = {k: v for k, v in load_gold("silver").items() if v.get("split") == "real_dev"}
    out = {"note": "exploratory (review L3F-02): the final's registered seed-ensemble systems on silver labels; threshold = max "
                   "F2 on real_dev silver (the final uses gold); comparator unchanged", "pairs": {}}
    for base, comp in (("qwen2.5-1.5b_lora", "qwen2.5-1.5b_yesno_zero@realdev"), ("bioclinicalbert", "llm_llama70b_zero")):
        seeds = SEED_SETS[base]
        if not all((ROOT / "results" / "predictions" / m / "real_test.jsonl").exists() for m in seeds):
            continue

        def ens(split: str) -> dict:
            per = [_scores(m, split) for m in seeds]
            return {i: float(np.mean([p_[i] for p_ in per])) for i in set.intersection(*(set(p_) for p_ in per))}
        dev, test = ens("real_dev"), ens("real_test")
        ids = sorted(i for i in dev if i in gold_dev)
        thr = best_f2_threshold(np.array([dev[i] for i in ids]), np.array([gold_dev[i]["binary"] for i in ids]))
        r = paired(gold_test, {i: int(v >= thr) for i, v in test.items()}, _load(comp, "real_test"), n_boot, n_primary=3)
        if not r:
            continue
        sm = _summ(r)
        sm["delta_f2"]["ci_final"] = r["delta_f2"]["ci_primary"]
        sm["final_level"] = r["ci_primary_level"]
        sm["threshold_real_dev"] = thr
        sm["pr_auc"] = paired_pr_auc(gold_test, test, _scores(comp, "real_test"), n_boot) if _scores(comp, "real_test") else None
        out["pairs"][f"{base}_seed_ensemble:{comp}"] = sm
    return out


def run(n_boot: int = 2000) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "primary_comparisons.yaml").read_text())
    split = cfg["split"]
    gold_all = {k: v for k, v in load_gold("silver").items() if v.get("split") == split}
    prov = build_provenance()
    ANN.mkdir(parents=True, exist_ok=True)
    with open(ANN / "label_provenance.jsonl", "w", encoding="utf-8") as fh:
        for r in prov.values():
            fh.write(json.dumps(r) + "\n")
    pos = [s for s, g in gold_all.items() if g["binary"]]
    both = {s for s in pos if prov.get(s, {}).get("a") == 1 and prov.get(s, {}).get("b") == 1}
    subsets = {
        "all": gold_all,
        "without_a1_decided": {s: g for s, g in gold_all.items() if prov.get(s, {}).get("rule") != "A1"},
        "both_annotators_critical": {s: gold_all[s] for s in both},
        "adjudication_decided_positives": {s: gold_all[s] for s in pos if s not in both},
        "screened_yes_notes": {s: g for s, g in gold_all.items() if prov.get(s, {}).get("screen") == "yes"},
        "without_uncertain": {s: g for s, g in gold_all.items() if not prov.get(s, {}).get("uncertain")},
    }
    counts = {k: {"n_statements": len(v), "n_critical": sum(g["binary"] for g in v.values()),
                  "n_notes": len({g["note_id"] for g in v.values()})} for k, v in subsets.items()}
    counts["a1_decided"] = {"n_statements": sum(1 for s in gold_all if prov.get(s, {}).get("rule") == "A1"),
                            "n_critical": sum(1 for s in pos if prov.get(s, {}).get("rule") == "A1")}
    res = {"registered": "configs/primary_comparisons.yaml, sensitivity block (decision D25)", "split": split,
           "subset_sizes": counts, "primary": {}, "threshold_variant": {}, "threshold_free": {}}
    for p in cfg["primary"]:
        ma, mb = p["pair"].split(":")
        A, B = _load(ma, split), _load(mb, split)
        if not A or not B:
            res["primary"][p["pair"]] = None
            continue
        out = {}
        for name, g in subsets.items():
            out[name] = _summ(paired(g, A, B, n_boot))
        res["primary"][p["pair"]] = out
    sens = cfg.get("sensitivity", {})
    for t in sens.get("threshold_variant", []):
        ma, mb = t["pair"].split(":")
        res["threshold_variant"][t["pair"]] = _summ(paired(gold_all, _load(ma, split), _load(mb, split), n_boot))
    for t in sens.get("threshold_free", []):
        ma, mb = t["pair"].split(":")
        res["threshold_free"][t["pair"]] = paired_pr_auc(gold_all, _scores(ma, split), _scores(mb, split), n_boot)
    res["prompt_variant"] = {}
    for t in cfg.get("prompt_variant", []) or []:  # D26: exploratory prompt control
        ma, mb = t["pair"].split(":")
        res["prompt_variant"][t["pair"]] = _summ(paired(gold_all, _load(ma, split), _load(mb, split), n_boot))
    res["synthetic_shared_critical"] = shared_critical_recall()
    res["exploratory_threshold_bootstrap"] = threshold_bootstrap()
    res["exploratory_ablation_lenses"] = ablation_lenses(gold_all, n_boot)
    res["exploratory_construct"] = construct_sensitivity(gold_all, n_boot)
    res["exploratory_seed_ensemble"] = seed_ensemble(gold_all, n_boot)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    res = run(a.n_boot)
    out = ROOT / "results" / "metrics" / f"sensitivity_{res['split']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["subset_sizes"], indent=1))
    for pair, d in res["primary"].items():
        if not d:
            print(f"{pair}: predictions missing")
            continue
        for name, r in d.items():
            if r:
                key = "delta_recall" if name.endswith("positives") or name == "both_annotators_critical" else "delta_f2"
                print(f"{pair:62s} {name:32s} {key} {r[key]['value']:+.3f} [{r[key]['ci95'][0]:+.3f}, {r[key]['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
