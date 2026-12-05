"""Objective 8 - Difficulty: does the benchmark separate weak from strong models, and where are the hard cases?

`difficulty.py` reads results/predictions/<model>/dev.jsonl and real_dev.jsonl when present (one row per statement:
statement_id, note_id, score|None, pred) and produces false-positive-rate-by-slice and recall-by-slice tables and
figures. DEVELOPMENT SETS ONLY: prediction files of the test splits are never opened (their names are only counted).
The reference rule is the baselines' R1 plan-section rule (`rules_section`) when its predictions exist; otherwise the
EDA's own parameter-free rule "statement is in a plan/recommendation section -> CRITICAL" is used, so the pipeline is
exercised before any model exists.

Usage (stand-alone):  PYTHONPATH=src .venv/bin/python -m consulttrace.eda.difficulty [--pred-dir results/predictions]
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from consulttrace.eda import style as S
from consulttrace.eda.context import Ctx
from consulttrace.eda.util import Section, html_table, num, pct, wilson

RULE = "rule: plan section → CRITICAL"          # in-process fallback (EDA's own plan-section rule)
REF_RULE = "rules_section"                       # the baselines' R1 rule (preferred reference when present)
DEV_SETS = {"dev": "synthetic dev", "real_dev": "real dev"}
# curated systems for the figures (all systems are in the tables); on real dev the '@realdev' variant (threshold chosen on
# real dev, as in the deck) is preferred when it exists
FIG_MODELS = ["rules_section", "tfidf_lr", "bioclinicalbert", "llm_llama70b_zero"]
MODEL_BASE_COLORS = {"rules_section": S.GREY, RULE: S.GREY, "tfidf_lr": S.NAVY, "bioclinicalbert": S.TEAL,
                     "llm_llama70b_zero": "#7FC6C9", "rules_section_cues": "#A9B4BE", "llm_llama70b_few": "#2F4A6B"}
SLICE_NAMES = {t.replace("_", " "): S.label_name(t) for t in S.LABEL_ORDER}
FAMILY_NAMES = {"INPATIENT_PLAN cue": f"{S.label_name('INPATIENT_PLAN')} cue",
                "HIS/RO/DI placement": "HISTORY / RULED OUT / DONE placement"}


def model_name(m: str) -> str:
    if m == RULE:
        return "plan-section rule (EDA)"
    if m in S.SYSTEM_NAMES:
        return S.SYSTEM_NAMES[m]
    base = m.split("@")[0]
    for k in (f"{base}@realdev", base):
        if k in S.SYSTEM_NAMES:
            return S.SYSTEM_NAMES[k] + (" (syn. threshold)" if "@" not in m and "@" in k else "")
    return m


def model_color(m: str, i: int = 0) -> str:
    return MODEL_BASE_COLORS.get(m.split("@")[0], S.SYSTEM_COLORS[i % len(S.SYSTEM_COLORS)])


def slice_name(v: str) -> str:
    return SLICE_NAMES.get(v, v)


def family_name(f: str) -> str:
    return FAMILY_NAMES.get(f, f)


def prediction_files(pred_dir: Path) -> tuple[list[Path], list[str]]:
    """(development-set prediction files, names of every other *.jsonl that is NOT read)."""
    use, other = [], []
    for p in sorted(Path(pred_dir).glob("*/*.jsonl")):
        (use if p.stem in DEV_SETS else other).append(p)
    return use, [f"{p.parent.name}/{p.name}" for p in other]


def load_predictions(pred_dir: Path) -> pd.DataFrame:
    rows = []
    files, _ = prediction_files(pred_dir)
    for p in files:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows.append({"model": p.parent.name, "split": p.stem, "statement_id": r["statement_id"], "note_id": r.get("note_id"),
                             "score": r.get("score"), "pred": int(r["pred"])})
    return pd.DataFrame(rows, columns=["model", "split", "statement_id", "note_id", "score", "pred"])


def rule_predictions(st: pd.DataFrame, splits=("dev", "real_dev")) -> pd.DataFrame:
    s = st[st["split"].isin(splits)]
    return pd.DataFrame({"model": RULE, "split": s["split"].to_numpy(), "statement_id": s["statement_id"].to_numpy(),
                         "note_id": s["note_id"].to_numpy(), "score": s["plan_sec"].astype(float).to_numpy(), "pred": s["plan_sec"].astype(int).to_numpy()})


def with_reference(preds: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """Add the in-process rule only for development sets without R1 predictions."""
    have = set(preds.loc[preds["model"] == REF_RULE, "split"]) if len(preds) else set()
    missing = [sp for sp in DEV_SETS if sp not in have]
    parts = [rule_predictions(st, missing)] if missing else []
    return pd.concat(parts + ([preds] if len(preds) else []), ignore_index=True) if parts or len(preds) else preds


def reference_model(models) -> str:
    return REF_RULE if REF_RULE in set(models) else RULE


def order_models(models) -> list[str]:
    ms = list(dict.fromkeys(models))
    ref = [m for m in (REF_RULE, RULE) if m in ms]
    return ref + sorted(m for m in ms if m not in ref)


def fig_models(models, split: str) -> list[str]:
    have = set(models)
    out = []
    for b in FIG_MODELS:
        cand = ([f"{b}@realdev", b] if split == "real_dev" else [b])
        m = next((c for c in cand if c in have), None)
        if m:
            out.append(m)
    if not any(m in (REF_RULE, RULE) for m in out) and RULE in have:
        out.insert(0, RULE)
    return out


def _slice_defs(df: pd.DataFrame, train_contents: set) -> list[tuple[str, str, str, pd.Series]]:
    """(metric, family, value, mask) — metric 'fp' uses negatives, 'recall' uses positives."""
    neg, pos = df["binary"] == 0, df["binary"] == 1
    syn = df["source"] == "synthetic"
    planted = df["planted"].fillna(False).astype(bool)
    out = []
    for t in S.DISTRACTOR_TYPES + ["OTHER"]:
        out.append(("fp", "distractor type", t.replace("_", " "), neg & (df["type"] == t)))
    if syn.any():
        pd_ = neg & planted & syn
        me = df["matched_entity"].fillna(False).astype(bool)
        out += [("fp", "look-alike", "entity-matched", pd_ & me), ("fp", "look-alike", "unmatched", pd_ & ~me)]
        hrd = pd_ & df["type"].isin(["HISTORY", "RULED_OUT", "DONE_INPATIENT"])
        pl = df["placed_in_plan"].fillna(False).astype(bool)
        out += [("fp", "HIS/RO/DI placement", "inside the plan", hrd & pl), ("fp", "HIS/RO/DI placement", "natural section", hrd & ~pl)]
        ip = pd_ & (df["type"] == "INPATIENT_PLAN")
        ec = df["explicit_inpatient_cue"].fillna(False).astype(bool)
        out += [("fp", "INPATIENT_PLAN cue", "explicit in-hospital cue", ip & ec), ("fp", "INPATIENT_PLAN cue", "implicit", ip & ~ec)]
        seen = df["content"].fillna("").str.lower().isin(train_contents)
        if train_contents:
            out += [("fp", "KB item in train", "seen", pd_ & seen), ("fp", "KB item in train", "unseen", pd_ & ~seen)]
        pc = pos & planted & syn
        for sub in S.CRITICAL_SUBTYPES:
            out.append(("recall", "subtype", sub.replace("_", " "), pc & (df["subtype"] == sub)))
        sa = df["in_separate_assessment"].fillna(False).astype(bool)
        out += [("recall", "critical placement", "plan list", pc & ~sa), ("recall", "critical placement", "impression (separate)", pc & sa)]
        dc = df["explicit_post_discharge_cue"].fillna(False).astype(bool)
        out += [("recall", "post-discharge cue", "explicit", pc & dc), ("recall", "post-discharge cue", "implicit", pc & ~dc)]
        for ph in ["imperative", "recommend", "telegraphic", "we_will", "patient_should", "hedged"]:
            out.append(("recall", "phrasing", ph.replace("_", " "), pc & (df["phrasing"] == ph)))
        if train_contents:
            out += [("recall", "KB item in train", "seen", pc & seen), ("recall", "KB item in train", "unseen", pc & ~seen)]
    real = df["source"] == "real"
    if real.any():
        unc = df["uncertain"].fillna(False).astype(bool)
        out += [("fp", "real: uncertain label", "uncertain", neg & real & unc), ("fp", "real: uncertain label", "certain", neg & real & ~unc)]
        for sub in S.CRITICAL_SUBTYPES:
            out.append(("recall", "subtype", sub.replace("_", " "), pos & real & (df["subtype"] == sub)))
        inplan = df["plan_sec"].astype(bool)
        out += [("recall", "real: section", "plan section", pos & real & inplan), ("recall", "real: section", "elsewhere", pos & real & ~inplan),
                ("recall", "real: uncertain label", "uncertain", pos & real & unc), ("recall", "real: uncertain label", "certain", pos & real & ~unc)]
    return out


def slice_table(preds: pd.DataFrame, st: pd.DataFrame, train_contents: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = preds[preds["split"].isin(DEV_SETS)]
    n_pred = preds.groupby(["model", "split"]).size()
    j = preds.merge(st, on="statement_id", how="inner", suffixes=("", "_st"))
    rows, overall = [], []
    order = {m: i for i, m in enumerate(order_models(j["model"]))}
    for (model, split), df in sorted(j.groupby(["model", "split"]), key=lambda x: (order[x[0][0]], x[0][1])):
        df = df.reset_index(drop=True)
        y, p = df["binary"].to_numpy(), df["pred"].to_numpy()
        tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        overall.append({"model": model, "system": model_name(model), "split": split, "eval_set": DEV_SETS.get(split, split), "n": len(df),
                        "n_predictions": int(n_pred.get((model, split), len(df))), "positives": int(y.sum()),
                        "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else float("nan"),
                        "fp_rate": fp / max(1, int((y == 0).sum())), "fp_per_note": fp / max(1, df["note_id"].nunique()),
                        "reference_rule": model in (REF_RULE, RULE)})
        for metric, fam, val, mask in _slice_defs(df, train_contents):
            m = mask.to_numpy()
            n = int(m.sum())
            if n == 0:
                continue
            k = int(p[m].sum())
            lo, hi = wilson(k, n)
            rows.append({"model": model, "split": split, "eval_set": DEV_SETS.get(split, split), "metric": "fp_rate" if metric == "fp" else "recall",
                         "family": fam, "slice": val, "family_name": family_name(fam), "slice_name": slice_name(val),
                         "k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(overall)


def _fig(ctx: Ctx, tab: pd.DataFrame, metric: str, name: str, overall: pd.DataFrame) -> dict | None:
    t = tab[(tab["metric"] == metric) & tab["split"].isin(DEV_SETS)]
    if t.empty:
        return None
    sets = [s for s in ("synthetic dev", "real dev") if s in set(t["eval_set"])]
    inv = {v: k for k, v in DEV_SETS.items()}
    per_set = {es: fig_models(set(t.loc[t["eval_set"] == es, "model"]), inv[es]) for es in sets}
    nmod = max(len(v) for v in per_set.values())
    layout = []
    for es in sets:
        sub = t[t["eval_set"] == es]
        layout.append((es, list(dict.fromkeys(zip(sub["family"], sub["slice"])))))
    nrow = max(len(v) for _, v in layout)
    fig, axes = plt.subplots(1, len(sets), figsize=(7.4 * len(sets), 1.6 + 0.36 * nrow * max(1, nmod) ** 0.6 + 0.6), squeeze=False)
    for ax, (es, keys) in zip(axes[0], layout):
        sub = t[t["eval_set"] == es]
        models = per_set[es]
        y = np.arange(len(keys))[::-1]
        h = 0.8 / max(1, len(models))
        for k_, m in enumerate(models):
            sm = sub[sub["model"] == m].set_index(["family", "slice"])
            v = np.array([sm["rate"].get(kk, np.nan) for kk in keys], dtype=float)
            lo = np.array([sm["lo"].get(kk, np.nan) for kk in keys], dtype=float)
            hi = np.array([sm["hi"].get(kk, np.nan) for kk in keys], dtype=float)
            ns = [sm["n"].get(kk, 0) for kk in keys]
            yy = y + (len(models) - 1) / 2 * h - k_ * h
            ax.barh(yy, v, h * 0.9, color=model_color(m, k_), label=model_name(m),
                    xerr=[np.clip(np.nan_to_num(v - lo), 0, None), np.clip(np.nan_to_num(hi - v), 0, None)],
                    error_kw={"ecolor": S.DARK, "lw": 0.8, "capsize": 2})
            if len(models) == 1:
                for yi, x, hx, n_ in zip(yy, v, hi, ns):
                    if np.isfinite(x):
                        ax.text(min(1.02, (hx if np.isfinite(hx) else x) + 0.02), yi, f"{100 * x:.0f}%  (n={n_})", va="center",
                                fontsize=9.5, color=S.DARK)
        labels, prev = [], None
        for fam, val in keys:
            n_ = int(sub[(sub["family"] == fam) & (sub["slice"] == val)]["n"].max())
            labels.append((f"{family_name(fam)}: " if fam != prev else "") + f"{slice_name(val)} (n={n_:,})")
            prev = fam
        ax.set_yticks(y, labels, fontsize=10)
        fam_seq = [f for f, _ in keys]
        for i in range(1, len(keys)):
            if fam_seq[i] != fam_seq[i - 1]:
                ax.axhline(y[i] + 0.5, color=S.BORDER, lw=1)
        ax.set_xlim(0, 1.05 if len(models) > 1 else 1.28)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax.set_xlabel(("false-positive rate (non-critical statements predicted CRITICAL)" if metric == "fp_rate" else
                       "recall (share of CRITICAL statements found)"), fontsize=10.5)
        ax.set_title(es)
        if len(models) > 1:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09 - 0.25 / max(1, nrow) ** 0.5), ncols=2, fontsize=9.5)
    ref = reference_model(t["model"])
    o = overall[(overall["model"] == ref)].set_index("eval_set")
    rn = model_name(ref)
    if metric == "fp_rate":
        ip = t[(t["model"] == ref) & (t["slice"] == "INPATIENT PLAN") & (t["family"] == "distractor type")].set_index("eval_set")["rate"]
        title = (f"The {rn.split(': ')[-1]} flags " + " and ".join(f"{pct(ip.get(es), 0)} ({es})" for es in sets if es in ip.index)
                 + f" of {S.label_name('INPATIENT_PLAN')} statements — look-alikes inside the plan are where a model must beat layout")
    else:
        rr = tab[(tab["model"] == ref) & (tab["metric"] == "recall")]
        imp = rr[(rr["family"] == "critical placement") & (rr["slice"] == "impression (separate)")]
        els = rr[(rr["family"] == "real: section") & (rr["slice"] == "elsewhere")]
        title = (f"The {rn.split(': ')[-1]} finds " + " and ".join(f"{pct(o.loc[es, 'recall'], 0)} ({es})" for es in sets if es in o.index)
                 + " of positives; it misses critical items written into the impression"
                 + (f" (recall {pct(imp['rate'].iloc[0], 0)})" if len(imp) else "")
                 + (f" and real-dev positives outside a plan section (recall {pct(els['rate'].iloc[0], 0)}, n={int(els['n'].iloc[0])})" if len(els) else ""))
    nm = len({m.split("@")[0] for v in per_set.values() for m in v} - {REF_RULE, RULE})
    sub = (f"Reference: {rn}" + (f" + {nm} baseline(s) from results/predictions (all systems in the tables)" if nm else "; no model predictions yet")
           + "; development sets only (test predictions are never read); bars = rate with 95% Wilson interval; n = statements in the slice.")
    S.titled(fig, title, sub)
    cap = ("False-positive rate by slice (distractor type, look-alike, placement, cue, KB item seen in train, uncertain) on synthetic and real dev."
           if metric == "fp_rate" else "Recall by slice (subtype, placement, explicit cue, phrasing, section, uncertain) on synthetic and real dev.")
    return ctx.reg.save(fig, name, title, cap, "difficulty")


def run(ctx: Ctx) -> Section:
    sec = Section("difficulty", 8, "Difficulty", "Will this dataset tell weak and strong models apart?")
    d = ctx.d
    has_dir = d.paths.pred_dir.exists()
    preds = load_predictions(d.paths.pred_dir) if has_dir else pd.DataFrame(columns=["model", "split", "statement_id", "note_id", "score", "pred"])
    ignored = prediction_files(d.paths.pred_dir)[1] if has_dir else []
    allp = with_reference(preds, ctx.st)
    it = d.scen_items
    train_contents = set(it.loc[it["split"] == "train", "content"].str.lower())
    tab, overall = slice_table(allp, ctx.st, train_contents)
    out_dir = d.paths.out_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_dir / "difficulty_slices.csv", index=False)
    overall.to_csv(out_dir / "difficulty_overall.csv", index=False)
    ref = reference_model(allp["model"])
    st = {"models": order_models(allp["model"]), "reference_rule": ref, "reference_rule_name": model_name(ref),
          "prediction_files_read": int(preds[["model", "split"]].drop_duplicates().shape[0]) if len(preds) else 0,
          "prediction_files_not_read": len(ignored), "not_read_examples": ignored[:6],
          "policy": "development sets only: results/predictions/*/dev.jsonl and real_dev.jsonl; test-split prediction files are never opened",
          "overall": overall.to_dict(orient="records"), "slices": tab.to_dict(orient="records"),
          "tables": ["reports/eda/tables/difficulty_slices.csv", "reports/eda/tables/difficulty_overall.csv"]}
    rdev = ctx.real[ctx.real["split"] == "real_dev"]
    st["real_dev_uncertain"] = int(rdev["uncertain"].sum())
    cov = overall.assign(cov=overall["n"] / overall["n_predictions"].clip(lower=1))
    st["prediction_coverage_min"] = float(cov.loc[~cov["reference_rule"] | (cov["model"] == REF_RULE), "cov"].min()) if len(cov) else None
    ctx.stats["difficulty"] = st
    sec.figures = [f for f in (_fig(ctx, tab, "fp_rate", "08_difficulty_fp_by_slice", overall),
                               _fig(ctx, tab, "recall", "08_difficulty_recall_by_slice", overall)) if f]
    o = overall.set_index(["model", "eval_set"])
    rn = model_name(ref)
    sec.checked = [f"Reference rule: {rn}" + (" (the baselines' R1 predictions)" if ref == REF_RULE else " (parameter-free, computed in the EDA)")
                   + "; every system with predictions in results/predictions/<model>/dev.jsonl or real_dev.jsonl is picked up automatically. "
                   f"Development sets only: {len(ignored)} test-split prediction files exist and are deliberately not opened.",
                   f"False-positive rate by distractor type, look-alike (entity-matched) vs not, HISTORY/RULED OUT/DONE placed inside the plan vs "
                   f"natural section, explicit vs implicit in-hospital cue, KB item seen in train vs unseen, real uncertain vs certain.",
                   "Recall by subtype, critical placement (plan list vs impression), explicit vs implicit post-discharge cue, phrasing, real section "
                   "(plan vs elsewhere)."]
    res = []
    for (m, es), r in o.iterrows():
        res.append(f"{model_name(m)} [{m}] on {es}: precision {pct(r['precision'], 1)}, recall {pct(r['recall'], 1)}, "
                   f"F1 {num(r['f1'], 3)}, FP rate {pct(r['fp_rate'], 1)}, FP per note {r['fp_per_note']:.2f} (n={int(r['n']):,}, positives {int(r['positives'])}).")

    def rate(model, es, fam, val, metric="fp_rate"):
        x = tab[(tab["model"] == model) & (tab["eval_set"] == es) & (tab["family"] == fam) & (tab["slice"] == val) & (tab["metric"] == metric)]
        return (float(x["rate"].iloc[0]), int(x["n"].iloc[0])) if len(x) else (float("nan"), 0)
    ip_s, n_ip = rate(ref, "synthetic dev", "distractor type", "INPATIENT PLAN")
    me, n_me = rate(ref, "synthetic dev", "look-alike", "entity-matched")
    um, n_um = rate(ref, "synthetic dev", "look-alike", "unmatched")
    inp, n_inp = rate(ref, "synthetic dev", "HIS/RO/DI placement", "inside the plan")
    nat, n_nat = rate(ref, "synthetic dev", "HIS/RO/DI placement", "natural section")
    ip_r, n_ipr = rate(ref, "real dev", "distractor type", "INPATIENT PLAN")
    rec_else, n_else = rate(ref, "real dev", "real: section", "elsewhere", "recall")
    IHP = S.label_name("INPATIENT_PLAN")
    res.append(f"{rn} FP rate on synthetic dev: {IHP} {pct(ip_s, 0)} (n={n_ip}); entity-matched distractors {pct(me, 0)} (n={n_me}) vs unmatched "
               f"{pct(um, 0)} (n={n_um}); HISTORY/RULED OUT/DONE inside the plan {pct(inp, 0)} (n={n_inp}) vs natural section {pct(nat, 0)} (n={n_nat}). "
               f"Real dev: {IHP} {pct(ip_r, 0)} (n={n_ipr}); positives outside a plan section: {n_else} (recall {pct(rec_else, 0)}).")
    others = [m for m in fig_models(set(allp.loc[allp["split"] == "real_dev", "model"]), "real_dev") if m not in (REF_RULE, RULE)]
    for m in others:
        a_, n_a = rate(m, "real dev", "distractor type", "INPATIENT PLAN")
        r_ = o.loc[(m, "real dev"), "recall"] if (m, "real dev") in o.index else float("nan")
        res.append(f"{model_name(m)} on real dev: recall {pct(r_, 0)}, {IHP} FP rate {pct(a_, 0)} (n={n_a}) vs {pct(ip_r, 0)} for the rule.")
    if not len(preds):
        res.append("No model predictions found in results/predictions/ yet — slices are computed for the reference rule only; they are "
                   "recomputed automatically when baseline predictions are written.")
    sec.results = res
    sec.tables = [{"title": "Overall metrics per system and development set (all systems; '@realdev' = decision threshold chosen on real dev, "
                            "so its real-dev numbers are optimistic)",
                   "html": html_table(overall.drop(columns=["split", "reference_rule"]),
                                      fmt={"precision": pct, "recall": pct, "fp_rate": pct, "f1": lambda v: f"{v:.3f}", "fp_per_note": lambda v: f"{v:.2f}"})}]
    rs = o.loc[(ref, "synthetic dev"), "recall"] if (ref, "synthetic dev") in o.index else float("nan")
    rr = o.loc[(ref, "real dev"), "recall"] if (ref, "real dev") in o.index else float("nan")
    ps_ = o.loc[(ref, "synthetic dev"), "precision"] if (ref, "synthetic dev") in o.index else float("nan")
    pr_ = o.loc[(ref, "real dev"), "precision"] if (ref, "real dev") in o.index else float("nan")
    interp = [f"A rule that only reads the layout finds {pct(rs, 0)} of positives on synthetic dev and {pct(rr, 0)} on real dev, at precision "
              f"{pct(ps_, 0)} / {pct(pr_, 0)}: the plan section is full of look-alikes — {pct(ip_s, 0)} of synthetic {IHP} statements, "
              f"{pct(inp, 0)} of HISTORY/RULED OUT/DONE items placed inside the plan and {pct(ip_r, 0)} of real {IHP} statements become "
              "false positives. A model worth reporting must beat the rule on exactly these slices, which leaves clear room between weak and "
              "strong models."]
    hard = tab[(tab["eval_set"] == "real dev") & (tab["metric"] == "fp_rate") & (tab["n"] >= 20) & tab["model"].isin(others)]
    if len(hard):
        best = min(others, key=lambda m: o.loc[(m, "real dev"), "fp_rate"] if (m, "real dev") in o.index else 9)
        hb = hard[hard["model"] == best].sort_values("rate", ascending=False).head(2)
        if len(hb):
            interp.append(f"The trained baselines already separate from the rule: {model_name(best)} has the lowest real-dev FP rate "
                          f"({pct(o.loc[(best, 'real dev'), 'fp_rate'], 1)} vs {pct(o.loc[(ref, 'real dev'), 'fp_rate'], 1)}); its hardest real-dev slices are "
                          + " and ".join(f"{r.family_name}: {r.slice_name} (FP {pct(r.rate, 0)}, n={r.n})" for r in hb.itertuples())
                          + ". These are the slices to watch when the BERT and LLM predictions arrive.")
    interp += ["The slices separate the dataset's intended difficulty levers: look-alike (entity-matched) vs unmatched distractors, distractors "
               "inside vs outside the plan, explicit vs implicit timing cues, KB items seen vs unseen in train, and (real) positives outside the "
               "plan section. Reporting by slice turns 'F1 went up' into 'the model stopped copying in-hospital orders'.",
               f"Ambiguity is concentrated, not diffuse: real dev contains {st['real_dev_uncertain']} statements still flagged uncertain after "
               "adjudication; they are reported as their own slice so that a model is not rewarded or punished for coin-flips."]
    sec.interpretation = interp
    sec.learned = ["Layout alone (plan section) gives high recall but poor precision; the benchmark's difficulty lives in in-plan look-alikes "
                   "and off-plan positives, which the slices isolate."]
    sec.changed = ["Decision: every baseline (rules, TF-IDF+LR, BERT, prompted LLM) writes predictions in the shared format, and this module "
                   "produces its error analysis by slice automatically from the development sets — no hand-made error tables, no test-set peeking.",
                   f"Decision: the primary metric stays recall of CRITICAL on real data, reported with FP rate by type ({IHP} first) and "
                   "with the uncertain statements as a separate slice."]
    return sec


def main() -> None:
    import argparse

    from consulttrace.eda import context, data
    from consulttrace.eda.style import FigureRegistry
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default=None)
    a = ap.parse_args()
    paths = data.Paths()
    if a.pred_dir:
        paths.pred_dir = Path(a.pred_dir)
    d = data.load(paths)
    ctx = context.build(d, FigureRegistry(paths.fig_dir), use_embeddings=False)
    sec = run(ctx)
    for r in sec.results:
        print(r)


if __name__ == "__main__":
    main()
