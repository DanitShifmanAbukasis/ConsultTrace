"""Objective 1 - Sanity: is the data technically correct?"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from consulttrace.eda import style as S
from consulttrace.eda.context import Ctx
from consulttrace.eda.data import HARD_CHECKS, SPLIT_ORDER, read_jsonl
from consulttrace.eda.util import Section, html_table, pct, ratio

STAGES = ["planned", "generated", "parsed", "passed checks", "audited", "kept"]
REASON_NAMES = {"validation": "validation", "kb_correction:P4": "KB rule P4", "kb_correction:P8": "KB rule P8",
                "unplanted_critical": "audit B (> 2 unplanted CRITICAL)", "repair_failed": "audit B repair failed"}
LABELS6 = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]


def _stage_table(ctx: Ctx) -> pd.DataFrame:
    d = ctx.d
    planned = d.scen.groupby(["split", "generator"]).size().rename("planned")
    n = d.notes
    g = n.groupby(["split", "generator"])
    t = pd.concat([planned, g.size().rename("generated"), g["parsed_any"].sum().rename("parsed"),
                   g.apply(lambda x: (x["status"] == "pass").sum(), include_groups=False).rename("passed checks"),
                   g["audited"].sum().rename("audited"), g["kept"].sum().rename("kept")], axis=1).fillna(0).astype(int)
    t = t.reset_index()
    t["split"] = pd.Categorical(t["split"], SPLIT_ORDER, ordered=True)
    return t.sort_values(["split", "generator"]).reset_index(drop=True)


def _funnel_by_generator(ctx: Ctx) -> dict:
    """kept/planned per generator and overall, with the reason every planned note was lost."""
    d = ctx.d
    n = d.notes
    out = {}
    for g in [*sorted(set(d.scen["generator"])), "all"]:
        sc = d.scen if g == "all" else d.scen[d.scen["generator"] == g]
        sub = n if g == "all" else n[n["generator"] == g]
        planned, kept = int(len(sc)), int(sub["kept"].sum())
        reasons = collections.Counter(r for rs in sub["exclude_reasons"] for r in rs)
        out[g] = {"planned": planned, "generated": int(len(sub)), "passed checks": int((sub["status"] == "pass").sum()),
                  "audited": int(sub["audited"].sum()), "kept": kept, "kept_share_of_planned": ratio(kept, planned),
                  "not_generated": planned - int(len(sub)), "excluded_by_reason": dict(reasons.most_common())}
    return out


def _near_duplicates(texts: list[str], ids: list[str], thr: float = 0.9) -> tuple[int, list]:
    if len(texts) < 2:
        return 0, []
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform(texts)
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, 0)
    i, j = np.where(np.triu(sim) >= thr)
    pairs = sorted(((float(sim[a, b]), ids[a], ids[b]) for a, b in zip(i, j)), reverse=True)
    return len(pairs), pairs[:10]


def _schema_checks(ctx: Ctx) -> pd.DataFrame:
    d = ctx.d
    rows = []

    def add(dataset, check, n_checked, n_bad, example=""):
        rows.append({"dataset": dataset, "check": check, "checked": int(n_checked), "violations": int(n_bad),
                     "example": str(example)[:90]})

    scen = list(d.scen_by_id.values())
    req = ["scenario_id", "split", "generator", "specialty", "archetype_id", "style", "items", "age", "sex"]
    bad = [s["scenario_id"] for s in scen if any(k not in s or s[k] in (None, "", []) for k in req)]
    add("scenarios", "required fields present", len(scen), len(bad), bad[:1])
    bad = [s["scenario_id"] for s in scen for it in s["items"] if any(not it.get(k) for k in ("label", "type", "content", "entity"))]
    add("scenarios", "items have label/type/content/entity", sum(len(s["items"]) for s in scen), len(bad), bad[:1])
    bad = [s["scenario_id"] for s in scen if not 18 <= s["age"] <= 100]
    add("scenarios", "age within 18-100", len(scen), len(bad), bad[:1])
    add("scenarios", "unique scenario_id", len(scen), len(scen) - len({s["scenario_id"] for s in scen}))
    add("scenarios", "unique scenario_hash", len(scen), len(scen) - len({s.get("scenario_hash") for s in scen}))
    bad = [s["scenario_id"] for s in scen if not 2 <= sum(it["label"] == "CRITICAL" for it in s["items"]) <= 4]
    add("scenarios", "2-4 critical items per scenario", len(scen), len(bad), bad[:1])

    raw = d.raw
    if len(raw):
        add("raw generations", "scenario_id in plan", len(raw), (~raw["scenario_id"].isin(d.scen_by_id)).sum())
        add("raw generations", "non-empty output", len(raw), (raw["output_chars"] == 0).sum())
        dup = raw.duplicated(["scenario_id", "generator", "attempt"]).sum()
        add("raw generations", "one record per scenario x attempt", len(raw), dup)
        a = d.attempts
        add("raw generations", "output below max_tokens (not truncated)", len(a), a["hit_max_tokens"].sum(),
            a.loc[a["hit_max_tokens"], "note_id"].head(1).tolist())
        add("raw generations", "closing </note> tag present", len(a), (~a["note_closed"]).sum(),
            a.loc[~a["note_closed"], "note_id"].head(1).tolist())
    span_bad, n_st, lab_bad, empty = [], 0, [], []
    for nid, r in d.records.items():
        note = r.get("note") or ""
        if r.get("status") == "pass" and not note.strip():
            empty.append(nid)
        for s in r.get("statements", []):
            n_st += 1
            if note[s["start"]:s["end"]] != s["text"]:
                span_bad.append(f"{nid}#{s['idx']}")
            if s["binary"] not in (0, 1) or (s["binary"] == 1) != (s["type"] == "CRITICAL") or s["type"] not in LABELS6:
                lab_bad.append(f"{nid}#{s['idx']}")
    add("validated notes", "passing notes have text", int((d.notes["status"] == "pass").sum()), len(empty), empty[:1])
    add("validated notes", "statement text == note[start:end]", n_st, len(span_bad), span_bad[:1])
    add("validated notes", "binary/type consistent, type in label set", n_st, len(lab_bad), lab_bad[:1])
    syn = ctx.syn
    if len(syn):
        add("synthetic statements", "non-empty text", len(syn), (syn["text"].str.strip() == "").sum())
        c = syn[syn["binary"] == 1]
        add("synthetic statements", "CRITICAL has subtype", len(c), c["subtype"].isna().sum())
        add("synthetic statements", "planted distractor has matched_entity", int((syn["planted"] & (syn["binary"] == 0)).sum()),
            int((syn["planted"] & (syn["binary"] == 0) & syn["matched_entity"].isna()).sum()))
    real = ctx.real
    add("real statements", "label in 6-way set", len(real), (~real["type"].isin(LABELS6)).sum())
    c = real[real["binary"] == 1]
    add("real statements", "CRITICAL has subtype (and only CRITICAL)", len(real),
        c["subtype"].isna().sum() + real[(real["binary"] == 0) & real["subtype"].notna()].shape[0])
    stm = read_jsonl(d.paths.real_dir / "real80_statements.jsonl")
    texts = dict(zip(d.real_notes["id"], d.real_notes["text"]))
    bad = [s["statement_id"] for s in stm if texts[s["note_id"]][s["start"]:s["end"]] != s["text"]]
    add("real statements", "statement text == note[start:end]", len(stm), len(bad), bad[:1])
    lab_ids = set(real["statement_id"])
    add("real statements", "every current statement has a label", len(stm), sum(s["statement_id"] not in lab_ids for s in stm))
    v1 = d.real_v1["statement_id"].tolist()
    for who in ("A", "B"):
        add("real annotations", f"annotator {who} labelled every statement it was shown", len(v1), sum(s not in d.ann[who] for s in v1))
    add("real notes", "required fields present (text, specialty, split)", len(d.real_notes),
        d.real_notes[["text", "specialty", "split"]].isna().any(axis=1).sum())
    return pd.DataFrame(rows)


def _missing_table(ctx: Ctx) -> pd.DataFrame:
    rows = []
    for src, df in (("synthetic (kept)", ctx.syn), ("real (80)", ctx.real)):
        if not len(df):
            continue
        rows.append({"dataset": src, "field": "section header (statement outside any recognised section)",
                     "missing": int((df["section"] == "").sum()), "of": len(df)})
        crit = df[df["binary"] == 1]
        rows.append({"dataset": src, "field": "CRITICAL subtype", "missing": int(crit["subtype"].isna().sum()), "of": len(crit)})
        crit_nosec = int((crit["section"] == "").sum())
        rows.append({"dataset": src, "field": "section header of CRITICAL statements", "missing": crit_nosec, "of": len(crit)})
    t = pd.DataFrame(rows)
    t["share"] = t["missing"] / t["of"].where(t["of"] > 0)
    return t


def _fig_funnel(ctx: Ctx, t: pd.DataFrame) -> dict:
    d = ctx.d
    audit_on = d.audit is not None
    cols = [c for c in STAGES if c != "audited" or audit_on]
    labels = [f"{S.split_name(r.split)} · {S.GENERATOR_SHORT.get(r.generator, r.generator)}" for r in t.itertuples()]
    vals = t[cols].to_numpy(dtype=float)
    frac = vals / np.maximum(vals[:, :1], 1)
    annot = [[f"{int(v):,}\n{100 * f:.0f}%" if j else f"{int(v):,}" for j, (v, f) in enumerate(zip(rv, rf))]
             for rv, rf in zip(vals, frac)]
    tot = t[cols].sum()
    fig, ax = plt.subplots(figsize=(11, 1.2 + 0.62 * (len(t) + 1)))
    labels.append("all")
    allrow = tot.to_numpy(dtype=float)
    frac = np.vstack([frac, allrow / max(allrow[0], 1)])
    annot.append([f"{int(v):,}\n{100 * v / max(allrow[0], 1):.0f}%" if j else f"{int(v):,}" for j, v in enumerate(allrow)])
    S.heat_table(ax, frac, labels, [c if c != "passed checks" else "passed\nchecks" for c in cols], annot=annot,
                 vmin=0, vmax=1, fontsize=10.5)
    ax.xaxis.tick_top()
    ax.axhline(len(t) - 0.5, color=S.NAVY, lw=1.2)
    kept, planned = int(tot["kept"]), int(tot["planned"])
    passed = int(tot["passed checks"])
    gen = int(tot["generated"])
    title = (f"{gen:,} of {planned:,} planned notes generated so far; {passed:,} pass all checks "
             f"({pct(ratio(passed, gen))} of generated)") if gen < planned else \
        f"{kept:,} of {planned:,} planned notes kept ({pct(ratio(kept, planned))}); {pct(ratio(passed, gen))} of generated notes pass all checks"
    sub = ("Notes per pipeline stage, by split and generator (cell: count and % of planned). "
           + ("'kept' = passed deterministic checks; the second-model audit has not run yet." if not audit_on else
              "KB-correction exclusions happen between 'passed checks' and 'audited'; 'kept' = final_status keep after the cross-family audit."))
    S.titled(fig, title, sub)
    return ctx.reg.save(fig, "01_synthetic_pipeline_funnel", title,
                        "Notes surviving each stage (planned → generated → parsed → passed checks → audited → kept) per split and generator.",
                        "sanity")


def _fig_attempts(ctx: Ctx) -> dict | None:
    a = ctx.d.attempts
    if not len(a):
        return None
    gens = [g for g in S.GENERATOR_COLORS if g in set(a["generator"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    maxatt = int(a["attempt"].max())
    w = 0.8 / max(1, len(gens))
    for k, g in enumerate(gens):
        sub = a[a["generator"] == g]
        rates = [((sub["attempt"] == i) & (sub["status"] == "pass")).sum() / max(1, (sub["attempt"] == i).sum()) for i in range(1, maxatt + 1)]
        ns = [int((sub["attempt"] == i).sum()) for i in range(1, maxatt + 1)]
        bars = ax1.bar(np.arange(1, maxatt + 1) + (k - (len(gens) - 1) / 2) * w, rates, w * 0.92, color=S.generator_color(g),
                       label=S.GENERATOR_SHORT.get(g, g))
        S.bar_labels(ax1, bars, [f"{100 * r:.0f}%\nn={n}" if n else "" for r, n in zip(rates, ns)], fontsize=10)
    ax1.set_xticks(range(1, maxatt + 1), [f"attempt {i}" for i in range(1, maxatt + 1)])
    ax1.set_ylim(0, 1.18)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax1.set_ylabel("share of attempts passing all checks")
    ax1.legend(loc="upper right", ncols=1)
    ax1.set_title("Pass rate per attempt")
    fails = a[a["status"] == "fail"]
    reasons = [r for r in HARD_CHECKS if r in {x for fr in fails["fail_reasons"] for x in fr}]
    if reasons:
        y = np.arange(len(reasons))
        h = 0.8 / max(1, len(gens))
        for k, g in enumerate(gens):
            sub = fails[fails["generator"] == g]
            share = [sum(r in fr for fr in sub["fail_reasons"]) / max(1, len(sub)) for r in reasons]
            bars = ax2.barh(y + (k - (len(gens) - 1) / 2) * h, share, h * 0.92, color=S.generator_color(g))
            S.bar_labels(ax2, bars, [f"{100 * s:.0f}%" for s in share], horizontal=True, fontsize=10)
        ax2.set_yticks(y, [r.replace("_", " ") for r in reasons])
        ax2.invert_yaxis()
        ax2.set_xlim(0, 1.15)
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax2.set_xlabel("share of failing attempts with this reason (reasons co-occur)")
    else:
        S.no_data(ax2, "no failing attempts")
    ax2.set_title("Why attempts fail")
    p1 = (a["attempt"] == 1) & (a["status"] == "pass")
    rate1 = p1.sum() / max(1, (a["attempt"] == 1).sum())
    top = collections.Counter(x for fr in fails["fail_reasons"] for x in fr).most_common(1)
    title = f"{pct(rate1, 0)} of first attempts pass; the main failure is '{top[0][0].replace('_', ' ')}'" if top else \
        f"{pct(rate1, 0)} of first attempts pass all checks"
    if top and top[0][0] == "found":
        title += " (an item sentence is not in the note)"
    elif top and top[0][0] == "aligned":
        title += " (an item covers only part of a statement)"
    S.titled(fig, title, "Deterministic validation of every generation attempt (failed notes are regenerated with a new seed, ≤3 attempts).")
    return ctx.reg.save(fig, "01_validation_attempts", title,
                        "Pass rate of the deterministic checks per attempt and generator, and the reasons failing attempts were rejected.",
                        "sanity")


def _fig_real_funnel(ctx: Ctx, funnel: list[tuple[str, int, str]]) -> dict:
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    y = np.arange(len(funnel))[::-1]
    vals = [v for _, v, _ in funnel]
    colors = [S.GREY] * (len(funnel) - 1) + [S.NAVY]
    bars = ax.barh(y, vals, color=colors, height=0.66)
    ax.set_xscale("log")
    ax.set_xlim(30, max(vals) * 4)
    ax.set_yticks(y, [f"{lab}" for lab, _, _ in funnel])
    for b, (lab, v, note) in zip(bars, funnel):
        ax.annotate(f"{v:,}  {note}", (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=11, color=S.DARK)
    ax.set_xlabel("number of notes (log scale)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    title = f"From {funnel[0][1]:,} MTSamples rows to {funnel[-1][1]} annotated inpatient consult notes"
    S.titled(fig, title, "Real-data funnel: de-duplication removes cross-category copies; screening keeps inpatient specialist consults with a plan section.")
    return ctx.reg.save(fig, "01_real_data_funnel", title,
                        "MTSamples funnel: rows → with text → unique texts → consult-like → candidates → screened in → 80 selected.",
                        "sanity")


def run(ctx: Ctx) -> Section:
    d = ctx.d
    sec = Section("sanity", 1, "Sanity", "Is the data technically correct?")
    st = {}
    t = _stage_table(ctx)
    st["stage_counts"] = t.to_dict(orient="records")
    tot = t.drop(columns=["split", "generator"]).sum()
    st["totals"] = tot.to_dict()
    fbg = _funnel_by_generator(ctx)
    st["funnel_by_generator"] = fbg
    a = d.attempts
    att = {}
    for g, sub in a.groupby("generator"):
        att[g] = {f"attempt_{i}": {"n": int((sub["attempt"] == i).sum()),
                                   "pass_rate": ratio(((sub["attempt"] == i) & (sub["status"] == "pass")).sum(), (sub["attempt"] == i).sum())}
                  for i in sorted(sub["attempt"].unique())}
        f = sub[sub["status"] == "fail"]
        att[g]["fail_reasons"] = dict(collections.Counter(x for fr in f["fail_reasons"] for x in fr))
        att[g]["n_attempts"] = int(len(sub))
        att[g]["hit_max_tokens"] = int(sub["hit_max_tokens"].sum())
        att[g]["unclosed_note_tag"] = int((~sub["note_closed"]).sum())
        att[g]["soft_facts_kept_rate"] = float(sub["chk_facts_kept"].mean())
        att[g]["soft_length_in_target_rate"] = float(sub.loc[sub["chk_parse_ok"], "chk_length_in_target"].mean()) if sub["chk_parse_ok"].any() else None
    st["attempts"] = att
    st["first_attempt_pass_rate"] = ratio(((a["attempt"] == 1) & (a["status"] == "pass")).sum(), (a["attempt"] == 1).sum()) if len(a) else None
    # driver's own validation file (if present) vs our in-process recomputation
    if d.driver_validated is not None:
        eda_v = pd.DataFrame([{"note_id": k, "status": v["status"], "n_attempts": v["n_attempts"]} for k, v in d.validated.items()])
        dv = d.driver_validated.merge(eda_v, on="note_id", how="left", suffixes=("_driver", "_eda"))
        same = dv[dv["n_attempts_driver"] == dv["n_attempts_eda"]]
        st["driver_validated_file"] = {"notes": int(len(dv)), "eda_notes": int(len(d.notes)),
                                       "status_agreement_all": ratio((dv["status_driver"] == dv["status_eda"]).sum(), len(dv)),
                                       "notes_with_same_attempts": int(len(same)),
                                       "status_agreement_same_attempts": ratio((same["status_driver"] == same["status_eda"]).sum(), len(same)),
                                       "segmenter_now": d.provenance.get("segmenter_version")}
    if d.final is not None:
        st["final_vs_eda_status_agreement"] = ratio((d.notes["status"] == d.notes["status_eda"]).sum(), len(d.notes))
    schema = _schema_checks(ctx)
    st["schema_checks"] = schema.to_dict(orient="records")
    miss = _missing_table(ctx)
    st["missing"] = miss.to_dict(orient="records")
    # exact / near duplicates
    kept = ctx.notes[ctx.notes["source"] == "synthetic"]
    norm = kept["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    st["synthetic_exact_duplicate_notes"] = int(norm.duplicated().sum())
    nd, pairs = _near_duplicates(kept["text"].tolist(), kept["note_id"].tolist(), 0.9)
    st["synthetic_near_duplicate_pairs_tfidf_0.9"] = nd
    st["synthetic_near_duplicate_examples"] = pairs
    r80 = ctx.notes[ctx.notes["source"] == "real"]
    st["real80_exact_duplicate_notes"] = int(r80["text"].str.lower().str.replace(r"\s+", " ", regex=True).duplicated().sum())
    nd_r, _ = _near_duplicates(r80["text"].tolist(), r80["note_id"].tolist(), 0.9)
    st["real80_near_duplicate_pairs_tfidf_0.9"] = nd_r
    # real funnel (all numbers from files)
    ms, cr, scr = d.mts_stats, d.csv_recount, d.screening
    n_yes = int((scr["include"] == "yes").sum())
    n_maybe = int((scr["include"] == "maybe").sum())
    funnel = [("CSV rows", ms["csv_rows"], ""), ("with transcription text", ms["rows_with_text"], f"({ms['missing_transcription']} empty)"),
              ("unique texts", ms["unique_transcriptions"], f"({ms['duplicate_rows']:,} duplicate rows across categories)"),
              ("consult-like", ms["consult_like"], ""), ("+ plan section, 150-2,000 words", ms["candidates"], "(candidates, LLM-screened)"),
              ("screened in (yes / maybe)", n_yes + n_maybe, f"({n_yes} yes + {n_maybe} maybe)"),
              ("selected and annotated", len(d.real_notes), f"({(d.real_notes['split'] == 'real_dev').sum()} dev / {(d.real_notes['split'] == 'real_test').sum()} test)")]
    st["real_funnel"] = [{"stage": a_, "n": int(b_), "note": c_} for a_, b_, c_ in funnel]
    st["real_funnel_csv_recount_matches"] = bool(cr.get("available") and all(cr[k] == ms[k] for k in ("csv_rows", "missing_transcription", "rows_with_text", "unique_transcriptions", "duplicate_rows")))
    st["screening"] = {"include": scr["include"].value_counts().to_dict(), "setting": scr["setting"].value_counts().to_dict(),
                       "note_kind": scr["note_kind"].value_counts().to_dict()}
    rl = ctx.real["type"].value_counts()
    st["real_label_counts"] = {k: int(rl.get(k, 0)) for k in LABELS6}
    sl = ctx.syn["type"].value_counts() if len(ctx.syn) else pd.Series(dtype=int)
    st["synthetic_label_counts"] = {k: int(sl.get(k, 0)) for k in LABELS6}
    ctx.stats["sanity"] = st

    f1 = _fig_funnel(ctx, t)
    f2 = _fig_attempts(ctx)
    f3 = _fig_real_funnel(ctx, funnel)
    sec.figures = [f for f in (f1, f2, f3) if f]

    n_viol = int(schema["violations"].sum())
    sec.checked = [
        "Counts per pipeline stage (planned → generated → parsed → passed deterministic checks → audited → kept), per split and generator.",
        "Validation pass rate per attempt and fail reasons; truncated generations (output hit max_tokens) and unclosed note tags.",
        "Schema, impossible values and character-span integrity for scenarios, raw generations, validated notes and real statements; missing fields.",
        "Exact and near-duplicate notes (TF-IDF cosine ≥ 0.9); the MTSamples funnel recomputed from the raw CSV; label counts.",
        "A seeded random sample of notes is read in full in 'Representative examples' (synthetic and real).",
    ]
    syn_sec_missing = miss[(miss["dataset"] == "synthetic (kept)") & (miss["field"].str.startswith("section header of CRITICAL"))]
    real_sec_missing = miss[(miss["dataset"] == "real (80)") & (miss["field"].str.startswith("section header ("))]
    syn_sec_all = miss[(miss["dataset"] == "synthetic (kept)") & (miss["field"].str.startswith("section header ("))]
    gens = ctx.generators()
    gen_done = int(tot["generated"]) >= int(tot["planned"])
    res = [f"Synthetic: {int(tot['planned']):,} notes planned, {int(tot['generated']):,} generated{'' if gen_done else ' so far'}, "
           f"{int(tot['passed checks']):,} pass all deterministic checks, "
           + (f"{int(tot['audited']):,} audited, " if d.audit is not None else "")
           + f"{int(tot['kept']):,} kept ({pct(ratio(int(tot['kept']), int(tot['planned'])), 1)} of planned; "
           + ("after KB corrections and the cross-family audit)." if d.final is not None else
              ("after audit)." if d.audit is not None else "audit pending)."))]
    if d.final is not None:
        res.append("Kept / planned per generator: " + "; ".join(
            f"{S.GENERATOR_SHORT.get(g, g)} {v['kept']:,}/{v['planned']:,} ({pct(v['kept_share_of_planned'], 1)})" for g, v in fbg.items() if g != "all")
                   + ". Notes lost by reason: " + ", ".join(f"{REASON_NAMES.get(k, k)} {v}" for k, v in fbg["all"]["excluded_by_reason"].items())
                   + (f", not generated {fbg['all']['not_generated']}" if fbg["all"]["not_generated"] else "") + ".")
    if len(a):
        res.append("First-attempt pass rate: " + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} {pct(att[g]['attempt_1']['pass_rate'], 0)} (n={att[g]['attempt_1']['n']})"
                                                         for g in att if "attempt_1" in att[g]) + ".")
        trunc = int(a["hit_max_tokens"].sum())
        res.append(f"{trunc} of {len(a):,} generations hit max_tokens and {int((~a['note_closed']).sum())} lack a closing </note> tag (possible truncation).")
    res.append(f"Schema/span/label-consistency checks: {len(schema)} checks, {n_viol} violation(s)"
               + (": " + "; ".join(f"{r.dataset} – {r.check} ({r.violations})" for r in schema[schema['violations'] > 0].itertuples()) if n_viol else "") + ".")
    if len(syn_sec_all):
        res.append(f"Missing section header: {pct(syn_sec_all['share'].iloc[0])} of synthetic statements and "
                   f"{pct(syn_sec_missing['share'].iloc[0]) if len(syn_sec_missing) else 'n/a'} of synthetic CRITICAL statements sit outside any "
                   f"recognised section, vs {pct(real_sec_missing['share'].iloc[0])} of real statements.")
    res.append(f"Duplicates: {st['synthetic_exact_duplicate_notes']} exact and {nd} near-duplicate synthetic note pairs; "
               f"{st['real80_exact_duplicate_notes']} exact / {nd_r} near-duplicate pairs among the 80 real notes.")
    res.append(f"MTSamples funnel {' → '.join(f'{n_:,}' for _, n_, _ in funnel)}; recount from the raw CSV "
               f"{'matches' if st['real_funnel_csv_recount_matches'] else 'DOES NOT match'} data/real/mtsamples_stats.json.")
    if "driver_validated_file" in st:
        dvf = st["driver_validated_file"]
        from consulttrace import segment as _seg
        dv_path = d.paths.syn_dir / "notes_validated.jsonl"
        older = dv_path.exists() and dv_path.stat().st_mtime < max(Path(_seg.__file__).stat().st_mtime,
                                                                     Path(sys.modules["consulttrace.gen.parse_validate"].__file__).stat().st_mtime)
        res.append(f"Cross-check with the generation driver's own notes_validated.jsonl: same pass/fail status for "
                   f"{pct(dvf['status_agreement_same_attempts'], 1)} of the {dvf['notes_with_same_attempts']} notes validated on the same attempts "
                   f"({pct(dvf['status_agreement_all'], 1)} over all {dvf['notes']}; the driver's file is a snapshot"
                   + (f" written before the current segmenter/validator ({dvf['segmenter_now']})" if older else "") + ").")
    res.append("Real labels (" + d.real_label_set + "): " + ", ".join(f"{S.label_name(k)} {v:,}" for k, v in st["real_label_counts"].items()) + ".")
    sec.results = res
    sec.tables = [{"title": "Schema, span and consistency checks", "html": html_table(schema)},
                  {"title": "Missing-data analysis (empty fields)", "html": html_table(miss, fmt={"share": pct})}]

    unrec = ctx.notes.groupby("group")["unrecognized_headers"].mean()
    interp = []
    if d.final is not None:
        al = fbg["all"]
        lost = al["planned"] - al["kept"]
        rs = al["excluded_by_reason"]
        nice = {"validation": "fail deterministic validation after ≤ 3 attempts", "kb_correction:P4": "are excluded by KB rule P4 (the sampler requested "
                "'continue home <drug> unchanged' for a drug the archetype stops or changes)", "kb_correction:P8": "by KB rule P8 (unsafe advice)",
                "unplanted_critical": "by the audit (> 2 unplanted post-discharge recommendations)", "repair_failed": "because an audit repair failed"}
        per_gen = {g: v for g, v in fbg.items() if g != "all"}
        worst_g = min(per_gen, key=lambda g: per_gen[g]["kept_share_of_planned"] or 0)
        wv = per_gen[worst_g]
        others = [g for g in per_gen if g != worst_g]
        kept_split = t.groupby("split", observed=True)["kept"].sum()
        interp.append(f"The pipeline keeps {al['kept']:,} of {al['planned']:,} planned notes ({pct(al['kept_share_of_planned'], 1)}); of the {lost} lost, "
                      + ", ".join(f"{v} {nice.get(k, k)}" for k, v in rs.items()) + ". "
                      f"{S.GENERATOR_SHORT.get(worst_g, worst_g)} keeps the smallest share ({wv['kept']}/{wv['planned']}, {pct(wv['kept_share_of_planned'], 1)}; lost: "
                      + ", ".join(f"{REASON_NAMES.get(k, k)} {v}" for k, v in wv["excluded_by_reason"].items()) + ") vs "
                      + " and ".join(f"{S.GENERATOR_SHORT.get(g, g)} {pct(per_gen[g]['kept_share_of_planned'], 1)}" for g in others)
                      + ". Kept notes per split: " + ", ".join(f"{S.split_name(k)} {int(v):,}" for k, v in kept_split.items()) + ".")
    why = {"parse_ok": "the output lacked the <items>/<note> blocks or an item line",
           "found": "a planted item sentence does not occur (verbatim or ≥88% similar) in the note — the generator paraphrased it",
           "aligned": "a planted sentence was merged with neighbouring text, so it covers only part of one statement",
           "no_collision": "two planted items landed in the same statement",
           "no_label_leak": "the note contains label names, item ids or tag syntax",
           "length_ok": "the note is shorter than 100 words or longer than 2.5× its target"}
    if len(a):
        top = collections.Counter(x for fr in a.loc[a["status"] == "fail", "fail_reasons"] for x in fr).most_common(2)
        if top:
            interp.append("Rejected attempts mostly fail " + " and ".join(f"'{k}' ({why.get(k, k)})" for k, _ in top) + ". In every case a "
                          "label could not be attached to exactly one statement; rejecting (not repairing) these notes keeps "
                          "label-by-construction exact and costs regeneration time, not label quality.")
    seg_ver = d.provenance.get("segmenter_version", "seg_v1")
    seg_v3 = seg_ver >= "seg_v3"
    worst = unrec.drop([g for g in unrec.index if g not in gens], errors="ignore")
    unrec_txt = ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} {v:.2f}" for g, v in worst.items()) + f"; real {unrec.get('real (80 annotated)', 0):.2f}"
    still_unparsed = bool(len(worst) and worst.max() > 0.2)
    st["section_defect"] = {"segmenter": seg_ver, "unrecognized_headers_per_note": unrec.to_dict(), "cause_unparsed_headers": still_unparsed,
                            "critical_without_section_share": float(syn_sec_missing["share"].iloc[0]) if len(syn_sec_missing) else None}
    if len(syn_sec_missing) and syn_sec_missing["share"].iloc[0] > 0.02:
        if still_unparsed:
            interp.append(f"{pct(syn_sec_missing['share'].iloc[0], 0)} of synthetic CRITICAL statements have no section because the generators "
                          f"sometimes write headers the shared segmenter ({seg_ver}) does not recognise (unrecognised header-like lines per note: "
                          f"{unrec_txt}). Labels are unaffected (they are attached to character spans), but any model or rule that uses the section "
                          "field is not.")
        else:
            interp.append(f"{pct(syn_sec_missing['share'].iloc[0], 0)} of synthetic CRITICAL statements sit outside any section although the segmenter "
                          f"({seg_ver}) now recognises the generators' headers (unrecognised header-like lines per note: {unrec_txt}): they are "
                          "sentences written before the first header, e.g. the opening paragraph of a narrative consult letter.")
    interp.append("Span integrity holds by construction: every statement is an exact character span of its note, in both datasets, so "
                  "labels can be rendered and audited in context.")
    interp.append(f"MTSamples needed de-duplication: {ms['duplicate_rows']:,} of {ms['rows_with_text']:,} rows are copies of the same "
                  "transcription filed under several categories; without it the same note could appear in two splits.")
    sec.interpretation = interp
    sec.learned = ["Validation must stay strict (exact span match) because labels are attached by construction; regeneration (≤3 attempts) "
                   "is cheaper than any repair heuristic.",
                   "Section headers were a weak point of the generated text (colon-less / markdown headers)."]
    sec.changed = ["Decision: re-run validation in-process for the EDA (never touching the generator's files) and report per-attempt pass "
                   "rates so the regeneration budget is visible."
                   + (f" The in-process re-validation agrees with the driver's final status for {pct(st['final_vs_eda_status_agreement'], 1)} of notes."
                      if st.get("final_vs_eda_status_agreement") is not None else ""),
                   (f"Changed: the validator now strips markdown and the shared segmenter ({seg_ver}) recognises colon-less known section headers, "
                    f"so the section feature is reliable again (CRITICAL statements without a section: "
                    f"{pct(st['section_defect']['critical_without_section_share'], 1)}; real notes unaffected)." if seg_v3 else
                    "Follow-up for the data owner: normalise colon-less ALL-CAPS and markdown headers before segmentation (or instruct "
                    "'HEADER:' formatting) so the section feature is reliable; until then models must not rely on an empty section meaning 'not plan'."),
                   f"Real data: MTSamples de-duplicated before selection (R5 in the project brief) — {ms['duplicate_rows']:,} cross-category copies removed."]
    if d.final is not None:
        ks = t.groupby("split", observed=True)["kept"].sum()
        p4 = fbg["all"]["excluded_by_reason"].get("kb_correction:P4", 0)
        sec.changed.append(f"Follow-up: the smallest synthetic test split ({S.split_name(ks.idxmin())}, {int(ks.min())} notes) is reported with bootstrap "
                           "95% CIs, never as a bare point estimate"
                           + (f"; the {p4} P4 exclusions come from a sampler guard that was only partly effective and is fixed for data v2 (D18)." if p4 else "."))
    return sec
