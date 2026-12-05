"""Objective 5 - Label quality: can the labels be trusted?

Synthetic labels are attached by construction (planted items located in the note); quality = how exactly the items
were found, whether facts survived, and how many unplanted recommendation-like statements could be missing labels
(the second-model audit decides these). Real labels: two independent LLM annotators + adjudication (silver).
"""
from __future__ import annotations

import collections

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from consulttrace.eda import style as S
from consulttrace.eda.context import Ctx
from consulttrace.eda.util import Section, html_table, pct

LABELS6 = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]
MATCH_ORDER = ["exact", "normalized", "near_verbatim", "none"]
MATCH_COLORS = {"exact": S.LABEL_COLORS["CRITICAL"], "normalized": "#73AD9B", "near_verbatim": S.LABEL_COLORS["RULED_OUT"], "none": S.LABEL_COLORS["HISTORY"]}


def _items(ctx: Ctx) -> dict:
    it = ctx.d.items
    out = {}
    if it.empty:
        return {"skipped": "no items"}
    for scope, df in (("all_best_attempts", it), ("kept_notes", it[it["kept"]])):
        out[scope] = {g: {"n_items": int(len(s)), "match": s["match"].value_counts(normalize=True).reindex(MATCH_ORDER).fillna(0).to_dict(),
                          "facts_kept_item_share": float((s["missing_numbers"].str.len() == 0).mean()),
                          "near_verbatim_similarity": float(s.loc[s["match"] == "near_verbatim", "similarity"].mean()) if (s["match"] == "near_verbatim").any() else None}
                      for g, s in df.groupby("generator")}
    n = ctx.d.notes
    k = n[n["kept"]]
    out["attempts_kept"] = {g: s["n_attempts"].value_counts().sort_index().to_dict() for g, s in k.groupby("generator")}
    out["needed_retry_share"] = float((k["n_attempts"] > 1).mean()) if len(k) else None
    out["facts_kept_note_share"] = {g: float(s["facts_kept"].mean()) for g, s in k.groupby("generator")}
    out["missing_number_examples"] = it.loc[it["kept"] & (it["missing_numbers"].str.len() > 0), ["note_id", "item_id", "content", "text", "missing_numbers"]].head(6).to_dict(orient="records")
    return out


def _fig_items(ctx: Ctx, iq: dict) -> dict | None:
    if "skipped" in iq:
        return None
    A = iq["all_best_attempts"]
    gens = [g for g in S.GENERATOR_COLORS if g in A]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    y = np.arange(len(gens))[::-1]
    left = np.zeros(len(gens))
    for m in MATCH_ORDER:
        v = np.array([A[g]["match"][m] for g in gens])
        a1.barh(y, v, left=left, color=MATCH_COLORS[m], height=0.6, label=m.replace("_", "-"), edgecolor="white")
        for yi, (x, l0) in enumerate(zip(v, left)):
            if x >= 0.07:
                a1.text(l0 + x / 2, y[yi], f"{100 * x:.0f}%", ha="center", va="center", fontsize=10, color=S.text_color_for(MATCH_COLORS[m]))
        left += v
    a1.set_yticks(y, [f"{S.GENERATOR_SHORT.get(g, g)}\n({A[g]['n_items']} items)" for g in gens])
    a1.set_xlim(0, 1)
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=4, fontsize=10)
    a1.set_title("How planted items were found")
    K = iq["kept_notes"]
    v1 = [K.get(g, {}).get("facts_kept_item_share", np.nan) for g in gens]
    v2 = [iq["facts_kept_note_share"].get(g, np.nan) for g in gens]
    b1 = a2.barh(y + 0.18, v1, 0.34, color=[S.generator_color(g) for g in gens], label="items")
    b2 = a2.barh(y - 0.18, v2, 0.34, color=S.BORDER_TEAL, label="notes (all items)")
    S.bar_labels(a2, b1, [f"{100 * x:.0f}%" for x in v1], horizontal=True, fontsize=10)
    S.bar_labels(a2, b2, [f"{100 * x:.0f}%" for x in v2], horizontal=True, fontsize=10)
    a2.set_yticks(y, [S.GENERATOR_SHORT.get(g, g) for g in gens])
    a2.set_xlim(0, 1.2)
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2, fontsize=10)
    a2.set_title("Numbers kept (kept notes)")
    att = iq["attempts_kept"]
    maxa = max([max(v) for v in att.values()] or [1])
    w = 0.8 / max(1, len(gens))
    for k, g in enumerate(gens):
        cnt = att.get(g, {})
        tot = sum(cnt.values()) or 1
        vals = [cnt.get(i, 0) / tot for i in range(1, maxa + 1)]
        bars = a3.bar(np.arange(1, maxa + 1) + (k - (len(gens) - 1) / 2) * w, vals, w * 0.92, color=S.generator_color(g),
                      label=S.GENERATOR_SHORT.get(g, g))
        S.bar_labels(a3, bars, [f"{100 * x:.0f}%" for x in vals], fontsize=10)
    a3.legend(loc="upper right", fontsize=10)
    a3.set_xticks(range(1, maxa + 1), [f"{i}" for i in range(1, maxa + 1)])
    a3.set_xlabel("attempts needed")
    a3.set_ylim(0, 1.15)
    a3.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a3.set_title("Attempts per kept note")
    ex = np.mean([A[g]["match"]["exact"] + A[g]["match"]["normalized"] for g in gens])
    nv = np.mean([A[g]["match"]["near_verbatim"] for g in gens])
    title = f"{pct(ex, 0)} of planted items are found verbatim and {pct(nv, 1)} near-verbatim; labels attach to the exact sentence the generator wrote"
    S.titled(fig, title, "Item matching for the best attempt of every generated note; numbers kept = every number of the structured item survives in "
                         "the written sentence; attempts = generations needed until all checks passed.")
    return ctx.reg.save(fig, "05_item_matching", title, "How planted items were matched (exact / normalized / near-verbatim), facts kept, and attempts per note.",
                        "label_quality")


def _unplanted(ctx: Ctx) -> dict:
    rows = []
    for nid in ctx.d.kept_ids:
        r = ctx.d.records[nid]
        idx = set(r.get("unplanted_candidates") or [])
        for s in r.get("statements", []):
            if s["idx"] in idx:
                rows.append({"note_id": nid, "generator": r["generator"], "section": s["section"], "text": s["text"]})
    df = pd.DataFrame(rows, columns=["note_id", "generator", "section", "text"])
    n = ctx.d.notes[ctx.d.notes["kept"]]
    from consulttrace.eda.textfeat import section_category
    out = {"per_note": {g: {"mean": float(s["n_unplanted_candidates"].mean()), "share_ge1": float((s["n_unplanted_candidates"] > 0).mean())}
                        for g, s in n.groupby("generator")},
           "by_section": df["section"].map(section_category).value_counts().to_dict() if len(df) else {},
           "n_candidates": int(len(df)), "examples": df.sample(min(8, len(df)), random_state=0).to_dict(orient="records") if len(df) else []}
    return out


def _audit_recount(ctx: Ctx) -> pd.DataFrame:
    """Audit-A verdict of every planted item, re-derived from the audit files exactly as gen/finalize.py does it
    (KB-corrected labels; audit indices of repaired notes re-mapped by statement text). Cross-check + breakdowns only:
    the headline numbers come from finalize_summary.json."""
    a, final = ctx.d.audit, ctx.d.final
    cols = ["note_id", "generator", "split", "auditor", "item_id", "type", "binary", "subtype", "kb_corrected", "type_v1", "explicit_cue",
            "ok", "judged", "binary_disagree", "kept"]
    if a is None or a.empty or not final:
        return pd.DataFrame(columns=cols)
    cue = ctx.d.scen_items.set_index(["scenario_id", "item_id"])["explicit_post_discharge_cue"].to_dict()
    rows = []
    for r in a.drop_duplicates("note_id", keep="last").itertuples():
        f = final.get(r.note_id)
        if not r.parse_ok or f is None or not f.get("statements"):
            continue
        if f.get("status") != "pass" or any(str(x).startswith("kb_correction") for x in f.get("exclude_reasons") or []):
            continue  # finalize never consults the audit for notes that failed validation or were excluded by a KB rule
        A = (r.parsed or {}).get("A") or {}
        st = f["statements"]
        if f.get("repaired_deleted_sentences"):
            old = ctx.d.validated.get(r.note_id)
            if old is None:
                continue
            o2t = {s["idx"]: s["text"] for s in old.get("statements", [])}
            t2n: dict = {}
            for s in st:
                t2n.setdefault(s["text"], s["idx"])
            A = {t2n[o2t[int(k)]]: v for k, v in A.items() if str(k).isdigit() and o2t.get(int(k)) in t2n}
        idx2st = {s["idx"]: s for s in st}
        items = {it["item_id"]: it for it in f.get("items", [])}
        for k, v in A.items():
            try:
                i = int(k)
            except (TypeError, ValueError):
                continue
            s = idx2st.get(i)
            if s is None or not s.get("item_id"):
                continue
            v = str(v).strip()
            ok = v.lower() == "ok"
            judged = v.upper().replace(" ", "_")
            it = items.get(s["item_id"], {})
            rows.append({"note_id": r.note_id, "generator": f["generator"], "split": ctx.d.scen_by_id[r.note_id]["split"],
                         "auditor": r.auditor, "item_id": s["item_id"], "type": s["type"], "binary": int(s["binary"]),
                         "subtype": it.get("type") if s["binary"] else None, "kb_corrected": bool(it.get("kb_correction")),
                         "type_v1": it.get("type_v1"),
                         "explicit_cue": bool(cue.get((r.note_id, s["item_id"]))), "ok": ok, "judged": "ok" if ok else judged,
                         "binary_disagree": (not ok) and judged.startswith("CRITICAL") != bool(s["binary"]),
                         "kept": f.get("final_status") == "keep"})
    return pd.DataFrame(rows, columns=cols)


def _audit_and_kb(ctx: Ctx) -> dict:
    """Label-quality effect of the KB corrections and the cross-family audit (gen/finalize.py decision rules).
    Headline numbers are read from finalize_summary.json and cross-checked against notes_final.jsonl."""
    d = ctx.d
    out: dict = {"available": bool(d.finalize or d.audit is not None)}
    if d.audit is not None and not d.audit.empty:
        a = d.audit.drop_duplicates("note_id", keep="last")
        out["n_audited"] = int(len(a))
        out["parse_ok"] = float(a["parse_ok"].mean())
        out["audited_by"] = {f"{S.GENERATOR_SHORT.get(g, g)} notes": dict(collections.Counter(
            a.loc[a["note_id"].map(lambda n: d.scen_by_id.get(n, {}).get("generator")) == g, "auditor"]))
            for g in S.GENERATOR_COLORS}
    if d.final is not None:
        out["final_status"] = dict(collections.Counter(r.get("final_status") for r in d.final.values()))
    if not d.finalize:
        return out
    o = d.finalize.get("overall", {})
    jc, jn = o.get("audit_planted_items_judged:critical", 0), o.get("audit_planted_items_judged:noncritical", 0)
    dc, dn = o.get("audit_binary_disagreement_items:critical", 0), o.get("audit_binary_disagreement_items:noncritical", 0)
    from consulttrace.eda.data import rel
    sm = {"source": rel(d.paths.syn_dir / "finalize_summary.json"),
          "kb_relabelled_statements": o.get("kb_relabelled_statements", 0), "kb_relabelled_notes": o.get("kb_relabelled_notes", 0),
          "kb_excluded_notes": {k.split(":", 2)[2]: v for k, v in o.items() if k.startswith("excluded:kb_correction:")},
          "judged_items": o.get("audit_planted_items_judged", 0), "judged_critical": jc, "judged_noncritical": jn,
          "binary_disagreements": o.get("audit_binary_disagreement_items", 0),
          "binary_disagreements_critical": dc, "binary_disagreements_noncritical": dn,
          "binary_disagreement_rate_critical": dc / jc if jc else None, "binary_disagreement_rate_noncritical": dn / jn if jn else None,
          "notes_flagged_binary_disagreement": o.get("flag:audit_binary_disagreement", 0),
          "notes_flagged_type_mismatch": o.get("flag:distractor_type_mismatch", 0),
          "repaired_notes": o.get("repaired_notes", 0), "deleted_sentences": o.get("deleted_sentences", 0),
          "excluded_unplanted_critical": o.get("excluded:unplanted_critical", 0), "excluded_repair_failed": o.get("excluded:repair_failed", 0),
          "retyped_inpatient_plan": o.get("relabelled_inpatient_plan", 0),
          "audit_unparseable": o.get("flag:audit_unparseable", 0),
          "audit_unparseable_by_auditor": {k.split(":", 1)[1]: v for k, v in o.items() if k.startswith("audit_unparseable:")},
          "excluded_validation": o.get("excluded:validation", 0), "keep": o.get("keep", 0), "exclude": o.get("exclude", 0),
          "no_audit_record": o.get("no_audit_record", 0), "by_generator": d.finalize.get("by_generator", {})}
    out["summary"] = sm
    if d.final is not None:
        F = list(d.final.values())
        flips = [x for r in F for x in r.get("audit_item_flips", []) or []]
        ex = collections.Counter(e for r in F for e in r.get("exclude_reasons", []) or [])
        fl = collections.Counter(e for r in F for e in r.get("flags", []) or [])
        xc = {"kb_relabelled_statements": sum(s.get("label_source") == "kb_correction_v1" for r in F for s in r.get("statements", [])),
              "kb_relabelled_notes": sum(bool((r.get("kb_corrections") or {}).get("relabelled_statements")) for r in F),
              "kb_excluded_notes": {k.split(":", 1)[1]: v for k, v in ex.items() if k.startswith("kb_correction:")},
              "binary_disagreements_critical": sum(x.get("intended") == "CRITICAL" for x in flips),
              "binary_disagreements_noncritical": sum(x.get("intended") != "CRITICAL" for x in flips),
              "notes_flagged_binary_disagreement": fl.get("audit_binary_disagreement", 0),
              "notes_flagged_type_mismatch": fl.get("distractor_type_mismatch", 0),
              "repaired_notes": sum(bool(r.get("repaired_deleted_sentences")) for r in F),
              "deleted_sentences": sum(len(r.get("repaired_deleted_sentences") or []) for r in F),
              "excluded_unplanted_critical": ex.get("unplanted_critical", 0),
              "retyped_inpatient_plan": sum(s.get("label_source") == "audit" for r in F for s in r.get("statements", [])),
              "audit_unparseable": fl.get("audit_unparseable", 0), "excluded_validation": ex.get("validation", 0)}
        out["notes_final_crosscheck"] = xc
        out["notes_final_matches_summary"] = {k: xc[k] == sm[k] for k in xc}
        crit_flips = [x for x in flips if x.get("intended") == "CRITICAL"]
        out["critical_disagreement_judged_as"] = dict(collections.Counter(x.get("judged") for x in crit_flips).most_common())
        out["critical_disagreements_on_kb_corrected"] = int(sum(bool(x.get("kb_correction")) for x in crit_flips))
        kept = [r for r in F if r.get("final_status") == "keep"]
        kept_flips = sum(x.get("intended") == "CRITICAL" for r in kept for x in r.get("audit_item_flips", []) or [])
        kept_crit = sum(bool(s.get("item_id")) and s["binary"] == 1 for r in kept for s in r["statements"])
        out["kept_planted_critical"] = int(kept_crit)
        out["kept_flagged_critical"] = int(kept_flips)
        out["kept_flagged_critical_share"] = kept_flips / kept_crit if kept_crit else None
        out["kept_label_source"] = dict(collections.Counter(s.get("label_source") for r in kept for s in r["statements"]))
    rc = _audit_recount(ctx)
    if len(rc):
        b = rc["binary"] == 1
        rec = {"judged_items": int(len(rc)), "judged_critical": int(b.sum()), "judged_noncritical": int((~b).sum()),
               "binary_disagreements_critical": int(rc.loc[b, "binary_disagree"].sum()),
               "binary_disagreements_noncritical": int(rc.loc[~b, "binary_disagree"].sum())}
        rec["matches_summary"] = {k: rec[k] == sm[k] for k in rec}

        def rate(df):
            return {"n": int(len(df)), "disagree": int(df["binary_disagree"].sum()),
                    "rate": float(df["binary_disagree"].mean()) if len(df) else None}
        rec["by_type"] = {t: rate(g) for t, g in rc.groupby("type")}
        rec["type_confirmed_rate"] = {t: float(g["ok"].mean()) for t, g in rc.groupby("type")}
        cr = rc[b]
        rec["critical_by_cue"] = {"explicit post-discharge cue": rate(cr[cr["explicit_cue"]]),
                                  "no explicit cue": rate(cr[~cr["explicit_cue"] & ~cr["kb_corrected"]]),
                                  "KB-corrected to CRITICAL": rate(cr[cr["kb_corrected"]])}
        rec["critical_by_subtype"] = {t: rate(g) for t, g in cr.groupby("subtype")}
        rec["critical_original"] = rate(cr[~cr["kb_corrected"]])
        kbd = cr[cr["kb_corrected"] & cr["binary_disagree"]]
        rec["kb_disagreements_judged_as_original_type"] = float((kbd["judged"] == kbd["type_v1"]).mean()) if len(kbd) else None
        rec["kb_corrected_share_of_critical_disagreements"] = (float(cr.loc[cr["kb_corrected"], "binary_disagree"].sum() / cr["binary_disagree"].sum())
                                                               if cr["binary_disagree"].any() else None)
        rec["critical_by_writer"] = {g: rate(x) | {"auditor": ", ".join(sorted(set(x["auditor"].dropna())))} for g, x in cr.groupby("generator")}
        rec["critical_by_writer_original"] = {g: rate(x) | {"auditor": ", ".join(sorted(set(x["auditor"].dropna())))}
                                              for g, x in cr[~cr["kb_corrected"]].groupby("generator")}
        rec["critical_by_split_kept"] = {s: rate(x) for s, x in cr[cr["kept"]].groupby("split")}
        out["recount"] = rec
    return out


def _audit_b_rate(ak: dict) -> tuple[int, int] | None:
    """Notes in which audit B found an unplanted post-discharge recommendation (repaired or excluded), of parseable audits."""
    sm = ak.get("summary")
    if not sm or not ak.get("n_audited"):
        return None
    hit = sm["repaired_notes"] + sm["excluded_unplanted_critical"] + sm["excluded_repair_failed"]
    return hit, ak["n_audited"] - sm["audit_unparseable"]


def _fig_unplanted(ctx: Ctx, up: dict, ak: dict) -> dict | None:
    gens = [g for g in S.GENERATOR_COLORS if g in up["per_note"]]
    if not gens:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.5))
    n = ctx.d.notes[ctx.d.notes["kept"]]
    maxc = int(n["n_unplanted_candidates"].max()) if len(n) else 0
    bins = np.arange(-0.5, max(maxc, 1) + 1.5, 1)
    for g in gens:
        a1.hist(n.loc[n["generator"] == g, "n_unplanted_candidates"], bins=bins, histtype="step", lw=2.2, density=True,
                color=S.generator_color(g), label=f"{S.GENERATOR_SHORT.get(g, g)} (mean {up['per_note'][g]['mean']:.1f})")
    a1.set_xlabel("unplanted recommendation-like statements per note")
    a1.set_ylabel("share of notes")
    a1.legend(fontsize=10)
    a1.set_title("Candidates for missing labels (kept notes)")
    bs = pd.Series(up["by_section"]).sort_values()
    if len(bs):
        bars = a2.barh(range(len(bs)), bs.to_numpy(), color=S.TEAL, height=0.6)
        S.bar_labels(a2, bars, [str(int(v)) for v in bs.to_numpy()], horizontal=True, fontsize=10)
        a2.set_yticks(range(len(bs)), bs.index)
        a2.set_xlabel("candidates")
    else:
        S.no_data(a2)
    a2.set_title("Where they are")
    mean_all = float(n["n_unplanted_candidates"].mean()) if len(n) else 0
    br = _audit_b_rate(ak)
    title = (f"Kept notes contain {mean_all:.1f} unplanted recommendation-like statements on average — the cross-family audit decides "
             "whether any is a missed CRITICAL" if br is None else
             f"Kept notes still contain {mean_all:.1f} unplanted recommendation-like statements per note; the audit found a missed CRITICAL "
             f"in {br[0]} of {br[1]:,} audited notes ({pct(br[0] / br[1], 1)}) and removed it")
    S.titled(fig, title, "Unplanted statements matching a recommendation cue or sitting in a plan section (parse_validate 'unplanted_candidates'); "
                         "most are legitimate in-hospital plans, narrative or courtesy lines, but some could be unlabelled positives.")
    return ctx.reg.save(fig, "05_unplanted_candidates", title,
                        "Unplanted recommendation-like statements per kept note (missing-label risk) and the sections they sit in.", "label_quality")


def _fig_audit_kb(ctx: Ctx, ak: dict) -> dict | None:
    sm = ak.get("summary")
    if not sm:
        return None
    rc = ak.get("recount", {})
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.05, 1.3]})
    # (1) audit A disagreement with the binary label, per intended type (recount) or CRITICAL vs non-critical (summary)
    if rc.get("by_type"):
        types = [t for t in S.LABEL_ORDER if t in rc["by_type"]]
        v = [rc["by_type"][t]["rate"] for t in types]
        lab = [f"{rc['by_type'][t]['disagree']:,} / {rc['by_type'][t]['n']:,}" for t in types]
        names = [S.label_name(t) for t in types]
        cols = [S.LABEL_COLORS[t] for t in types]
    else:
        v = [sm["binary_disagreement_rate_critical"], sm["binary_disagreement_rate_noncritical"]]
        lab = [f"{sm['binary_disagreements_critical']:,} / {sm['judged_critical']:,}", f"{sm['binary_disagreements_noncritical']:,} / {sm['judged_noncritical']:,}"]
        names, cols = ["CRITICAL", "non-critical"], [S.LABEL_COLORS["CRITICAL"], S.GREY]
    y = np.arange(len(v))[::-1]
    bars = a1.barh(y, v, color=cols, height=0.62)
    S.bar_labels(a1, bars, [f"{100 * x:.1f}%  ({l_})" if x >= 0.01 else f"{100 * x:.2f}%  ({l_})" for x, l_ in zip(v, lab)], horizontal=True, fontsize=10)
    a1.set_yticks(y, names)
    a1.set_xlim(0, max(v) * 1.9 if max(v) > 0 else 1)
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    a1.set_xlabel("planted items the auditor puts on the other side")
    a1.set_title(f"Audit A: {sm['judged_items']:,} planted items judged")
    # (2) where the CRITICAL disagreements concentrate
    groups, cc = [], []
    cue_names = {"KB-corrected to CRITICAL": "KB-corrected to CRITICAL", "no explicit cue": "planted, no explicit cue",
                 "explicit post-discharge cue": "planted, explicit cue"}
    for k in ("KB-corrected to CRITICAL", "no explicit cue", "explicit post-discharge cue"):
        r = (rc.get("critical_by_cue") or {}).get(k)
        if r and r["n"]:
            groups.append((cue_names[k], r))
            cc.append(S.LABEL_COLORS["CRITICAL"])
    ncue = len(groups)
    for g, r in (rc.get("critical_by_writer_original") or {}).items():
        if r["n"]:
            aud = ", ".join(S.GENERATOR_SHORT.get(x, x) for x in r["auditor"].split(", ") if x)
            groups.append((f"{S.GENERATOR_SHORT.get(g, g)} notes, planted\n(auditor {aud})", r))
            cc.append(S.generator_color(g))
    if groups:
        y2 = np.arange(len(groups))[::-1]
        bars = a2.barh(y2, [r["rate"] for _, r in groups], color=cc, height=0.62)
        S.bar_labels(a2, bars, [f"{100 * r['rate']:.1f}%  ({r['disagree']}/{r['n']:,})" for _, r in groups], horizontal=True, fontsize=10)
        a2.set_yticks(y2, [k for k, _ in groups])
        a2.set_xlim(0, max(r["rate"] for _, r in groups) * 1.75)
        a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
        if ncue and ncue < len(groups):
            a2.axhline(y2[ncue - 1] - 0.5, color=S.BORDER, lw=1.2)
        a2.set_xlabel("CRITICAL items judged non-critical")
    else:
        S.no_data(a2, "audit files not available")
    a2.set_title("CRITICAL disagreements: cue and writer")
    # (3) what the KB corrections and the audit changed in the final data
    kbx = sm["kb_excluded_notes"]
    rows = [("statements relabelled by KB corrections", sm["kb_relabelled_statements"], f"in {sm['kb_relabelled_notes']} notes", S.TEAL),
            (f"statements retyped {S.label_name('INPATIENT_PLAN')} (audit C)", sm["retyped_inpatient_plan"], "type only", S.TEAL),
            ("sentences deleted (audit B repair)", sm["deleted_sentences"], f"in {sm['repaired_notes']} notes", S.NAVY)]
    rows += [(f"notes excluded: KB rule {k}", n_, "", S.NAVY) for k, n_ in sorted(kbx.items())]
    rows += [("notes excluded: >2 unplanted CRITICAL", sm["excluded_unplanted_critical"], "audit B", S.NAVY),
             ("notes flagged: binary disagreement", sm["notes_flagged_binary_disagreement"], "kept (D23)", S.GREY),
             ("notes flagged: distractor type mismatch", sm["notes_flagged_type_mismatch"], "kept", S.GREY),
             ("notes flagged: audit reply unparseable", sm["audit_unparseable"], "kept", S.GREY)]
    y3 = np.arange(len(rows))[::-1]
    bars = a3.barh(y3, [r[1] for r in rows], color=[r[3] for r in rows], height=0.62)
    S.bar_labels(a3, bars, [f"{r[1]:,}" + (f"  {r[2]}" if r[2] else "") for r in rows], horizontal=True, fontsize=10)
    a3.set_yticks(y3, [r[0] for r in rows])
    a3.set_xlim(0, max(r[1] for r in rows) * 1.55)
    a3.set_xlabel("count")
    a3.set_title("What changed in the final data")
    from matplotlib.patches import Patch
    a3.legend(handles=[Patch(color=S.TEAL, label="label changed"), Patch(color=S.NAVY, label="removed"), Patch(color=S.GREY, label="flagged only")],
              loc="lower right", fontsize=10)
    kbs = rc.get("kb_corrected_share_of_critical_disagreements")
    title = (f"The auditor contradicts {pct(sm['binary_disagreement_rate_critical'], 1)} of CRITICAL items"
             + (f" ({pct(kbs, 0)} of these are KB-corrected relabels)" if kbs is not None else "")
             + f" and {pct(sm['binary_disagreement_rate_noncritical'], 2)} of non-critical ones; flagged, not removed (D23)")
    S.titled(fig, title, "Audit A = planted-item verdicts; B = unplanted post-discharge recommendations (deleted, or note excluded if > 2); "
                         "C = unplanted in-hospital orders (retyped). KB corrections (guideline-consistent relabels/exclusions) are applied before the audit.")
    return ctx.reg.save(fig, "05_audit_and_kb_corrections", title,
                        "Cross-family audit and KB corrections: disagreement with planted labels by type, cue and writer, and every change applied to the final data.",
                        "label_quality")


def _real_agreement(ctx: Ctx) -> dict:
    A, B = ctx.d.ann["A"], ctx.d.ann["B"]
    common = [s for s in ctx.d.real_v1["statement_id"] if s in A and s in B]
    a = [A[s]["label"] for s in common]
    b = [B[s]["label"] for s in common]
    ab = [int(x == "CRITICAL") for x in a]
    bb = [int(x == "CRITICAL") for x in b]
    k6 = float(cohen_kappa_score(a, b, labels=LABELS6))
    kb = float(cohen_kappa_score(ab, bb))
    both = sum(x and y for x, y in zip(ab, bb))
    out = {"n": len(common), "raw_agreement_6way": float(np.mean([x == y for x, y in zip(a, b)])), "kappa_6way": k6, "kappa_binary": kb,
           "critical_A": int(sum(ab)), "critical_B": int(sum(bb)), "critical_both": int(both),
           "critical_positive_agreement": 2 * both / max(1, sum(ab) + sum(bb)),
           "confusion": pd.crosstab(pd.Categorical(a, LABELS6), pd.Categorical(b, LABELS6), dropna=False).to_numpy().tolist(),
           "per_label_positive_agreement": {lab: 2 * sum(x == lab and y == lab for x, y in zip(a, b)) / max(1, a.count(lab) + b.count(lab)) for lab in LABELS6},
           "uncertain_A": int(sum(bool(A[s].get("uncertain")) for s in common)), "uncertain_B": int(sum(bool(B[s].get("uncertain")) for s in common))}
    ag = ctx.d.agreement
    out["matches_agreement_json"] = bool(ag and abs(ag.get("kappa_6way", -1) - k6) < 1e-9 and abs(ag.get("kappa_binary_critical", -1) - kb) < 1e-9)
    rs = ctx.real
    out["final_uncertain"] = int(rs["uncertain"].sum())
    out["final_uncertain_by_label"] = rs.loc[rs["uncertain"], "type"].value_counts().to_dict()
    out["final_uncertain_dev"] = int(rs.loc[rs["split"] == "real_dev", "uncertain"].sum())
    out["label_origin"] = rs["label_origin"].value_counts().to_dict() if "label_origin" in rs else {}
    return out


def _adjudication(ctx: Ctx) -> dict:
    adj, wl = ctx.d.adjudications, ctx.d.worklist
    if adj.empty:
        return {"available": False}
    W = {r["statement_id"]: r for r in wl.to_dict(orient="records")}

    def key(d):
        return (d["label"], d.get("subtype") if d["label"] == "CRITICAL" else None)
    c = collections.Counter()
    flips = collections.Counter()
    for r in adj.to_dict(orient="records"):
        w = W.get(r["statement_id"])
        f = key(r)
        if w is None:
            c["consistency sweep (agreed label changed)"] += 1
            continue
        ka, kb = key(w["A"]), key(w["B"])
        if ka == kb:
            c["agreed label confirmed" if f == ka else "agreed label overridden (v1.2)"] += 1
        else:
            c["sided with A" if f == ka else ("sided with B" if f == kb else "sided with neither")] += 1
        ba, bb_, bf = w["A"]["label"] == "CRITICAL", w["B"]["label"] == "CRITICAL", r["label"] == "CRITICAL"
        if ba == bb_ and bf != ba:
            flips["both non-critical → CRITICAL" if bf else "both CRITICAL → non-critical"] += 1
    sweep = adj[adj.get("source_pass", pd.Series(dtype=str)).eq("sweep")] if "source_pass" in adj else adj.iloc[0:0]
    for r in sweep.to_dict(orient="records"):
        flips["sweep: non-critical → CRITICAL" if r["label"] == "CRITICAL" else "sweep: other change"] += 1
    return {"available": True, "n_adjudicated": int(len(adj)), "n_worklist": int(len(wl)), "outcomes": dict(c), "binary_flips": dict(flips),
            "rules": adj["rule"].value_counts().head(12).to_dict() if "rule" in adj else {},
            "final_critical_among_adjudicated": int((adj["label"] == "CRITICAL").sum()),
            "uncertain_after": int(adj["uncertain"].fillna(False).astype(bool).sum())}


def _fig_real(ctx: Ctx, ra: dict, adj: dict) -> dict:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.0), gridspec_kw={"width_ratios": [1.15, 1]})
    M = np.array(ra["confusion"], dtype=float)
    annot = [[f"{int(v):,}" if v else "·" for v in row] for row in M]
    S.heat_table(a1, np.log1p(M), [S.LABEL_SHORT[l] for l in LABELS6], [S.LABEL_SHORT[l] for l in LABELS6], annot=annot, fontsize=10.5)
    a1.set_xlabel("annotator B")
    a1.set_ylabel("annotator A")
    a1.set_title(f"A vs B confusion (6-way, all {ra['n']:,} annotated statements)")
    for i in range(len(LABELS6)):
        a1.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=S.LABEL_COLORS[LABELS6[i]], lw=2.2))
    if adj.get("available"):
        oc = pd.Series(adj["outcomes"]).sort_values()
        colors = [S.LABEL_COLORS["CRITICAL"] if "confirmed" in k else (S.SLATE if "sided" in k else S.LABEL_COLORS["RULED_OUT"]) for k in oc.index]
        bars = a2.barh(range(len(oc)), oc.to_numpy(), color=colors, height=0.6)
        S.bar_labels(a2, bars, [str(int(v)) for v in oc.to_numpy()], horizontal=True, fontsize=10.5)
        a2.set_yticks(range(len(oc)), oc.index)
        a2.set_xlabel("statements")
        fl = adj["binary_flips"]
        a2.set_title(f"Adjudication outcomes ({adj['n_adjudicated']} statements)")
        txt = "Binary-label changes:\n" + "\n".join(f"  {k}: {v}" for k, v in fl.items()) + f"\nStill uncertain after v1.2: {adj['uncertain_after']}"
        a2.text(0.98, 0.04, txt, transform=a2.transAxes, ha="right", va="bottom", fontsize=10, color=S.DARK,
                bbox={"boxstyle": "round,pad=0.4", "fc": S.PANEL, "ec": S.BORDER})
    title = (f"Two LLM annotators agree on {pct(ra['raw_agreement_6way'], 1)} of real statements (κ {ra['kappa_6way']:.3f} 6-way, "
             f"{ra['kappa_binary']:.3f} binary; CRITICAL positive agreement {ra['critical_positive_agreement']:.3f}) — an upper bound")
    S.titled(fig, title, "Both annotators are instances of the same LLM, so their errors are correlated; agreement overstates human-level reliability. "
                         "Disagreements and 'uncertain' flags were adjudicated with guideline v1.2.")
    return ctx.reg.save(fig, "05_real_label_agreement", title, "Annotator A vs B confusion matrix on real notes and adjudication outcomes.", "label_quality")


def _audit_results(ak: dict) -> list[str]:
    sm = ak.get("summary")
    if not sm:
        if ak.get("n_audited"):
            return [f"Audit: {ak['n_audited']:,} notes audited ({pct(ak['parse_ok'], 1)} parseable); finalize_summary.json not present yet."]
        return ["Audit: not run yet (no audit files) — kept = passed deterministic checks."]
    xc_ok = ak.get("notes_final_matches_summary", {})
    rc = ak.get("recount", {})
    out = [f"KB label corrections (applied before the audit): {sm['kb_relabelled_statements']:,} statements relabelled in {sm['kb_relabelled_notes']:,} notes; "
           + ", ".join(f"rule {k} excluded {v} notes" for k, v in sorted(sm["kb_excluded_notes"].items())) + ".",
           f"Cross-family audit A (planted items): {sm['judged_items']:,} items judged ({sm['judged_critical']:,} CRITICAL / {sm['judged_noncritical']:,} "
           f"non-critical); the auditor puts {sm['binary_disagreements_critical']:,} CRITICAL items ({pct(sm['binary_disagreement_rate_critical'], 1)}) and "
           f"{sm['binary_disagreements_noncritical']:,} non-critical items ({pct(sm['binary_disagreement_rate_noncritical'], 2)}) on the other side of the "
           f"binary boundary; {sm['notes_flagged_binary_disagreement']:,} notes flagged, none removed (decision D23); "
           f"{sm['notes_flagged_type_mismatch']:,} notes flagged for a distractor-type mismatch.",
           f"Audit B (unplanted post-discharge recommendations): {sm['repaired_notes']:,} notes repaired by deleting {sm['deleted_sentences']:,} sentences; "
           f"{sm['excluded_unplanted_critical']:,} notes excluded (> 2 such sentences). Audit C: {sm['retyped_inpatient_plan']:,} unplanted statements "
           f"retyped {S.label_name('INPATIENT_PLAN')} (binary label unchanged). {sm['audit_unparseable']:,} audit replies were unparseable "
           f"({', '.join(f'{S.GENERATOR_SHORT.get(k, k)} {v}' for k, v in sm['audit_unparseable_by_auditor'].items())} as auditor) — kept and flagged.",
           "Cross-check against notes_final.jsonl: " + ("all " + str(len(xc_ok)) + " counts match finalize_summary.json" if xc_ok and all(xc_ok.values()) else
                                                        "mismatches in " + ", ".join(k for k, v in xc_ok.items() if not v)) +
           ("; the audit-A recount from the audit files " + ("matches" if rc and all(rc.get("matches_summary", {}).values()) else "DIFFERS (see eda_stats)")
            if rc else "") + "."]
    if ak.get("kept_flagged_critical_share") is not None:
        out.append(f"Residual label noise visible to the auditor in the KEPT data: {ak['kept_flagged_critical']:,} of {ak['kept_planted_critical']:,} planted "
                   f"CRITICAL statements ({pct(ak['kept_flagged_critical_share'], 1)}) carry an auditor disagreement; auditor's alternative for the "
                   f"{sm['binary_disagreements_critical']} CRITICAL disagreements: " +
                   ", ".join(f"{S.label_name(k)} {v}" for k, v in ak.get("critical_disagreement_judged_as", {}).items()) +
                   f" ({ak.get('critical_disagreements_on_kb_corrected', 0)} of them on KB-corrected items).")
    return out


def _audit_interpretation(ak: dict) -> list[str]:
    sm, rc = ak.get("summary"), ak.get("recount", {})
    if not sm:
        return []
    out = []
    cue = rc.get("critical_by_cue", {})
    e, ne = cue.get("explicit post-discharge cue", {}), cue.get("no explicit cue", {})
    kb, orig = cue.get("KB-corrected to CRITICAL", {}), rc.get("critical_original", {})
    if kb.get("n") and orig.get("n"):
        out.append(f"Most CRITICAL disagreements are a guideline-interpretation gap, not generation errors: {kb['disagree']} of "
                   f"{sm['binary_disagreements_critical']} ({pct(rc['kb_corrected_share_of_critical_disagreements'], 0)}) are on the {kb['n']} items the KB "
                   f"corrections relabelled CRITICAL (mostly rule A1: a drug started in hospital that continues after discharge); the auditor rejects "
                   f"{pct(kb['rate'], 0)} of those"
                   + (f" and in {pct(rc['kb_disagreements_judged_as_original_type'], 0)} of these cases returns exactly the original (pre-correction) KB "
                      "type" if rc.get("kb_disagreements_judged_as_original_type") is not None else "")
                   + f". On the originally planted CRITICAL items it disagrees with only {pct(orig['rate'], 1)} ({orig['disagree']}/{orig['n']:,}).")
    if e.get("n") and ne.get("n"):
        out.append(f"Among originally planted CRITICAL items, those written without an explicit post-discharge cue are contradicted "
                   f"{pct(ne['rate'], 1)} of the time vs {pct(e['rate'], 1)} with a cue: the auditor applies a stricter 'must mention discharge' reading "
                   "than guidelines A1/A3, exactly as decision D23 anticipated. Excluding these notes would delete the hard, implicit positives "
                   "(and the A1 positives the real-note adjudication also uses) and strengthen the cue shortcut, so they stay in, flagged.")
    out.append(f"Non-critical planted items are almost never contradicted ({pct(sm['binary_disagreement_rate_noncritical'], 2)}), so construction is reliable "
               "for the negatives; the real label-quality risk was missed positives in unplanted text, which audit B removed "
               f"({sm['deleted_sentences']} sentences deleted in {sm['repaired_notes']} notes, {sm['excluded_unplanted_critical']} notes excluded) "
               "instead of guessing labels.")
    w = rc.get("critical_by_writer_original", {})
    if len(w) >= 2:
        out.append("By writer/auditor pair (originally planted CRITICAL items): " + "; ".join(
            f"{S.GENERATOR_SHORT.get(g, g)} notes {pct(r['rate'], 1)} (auditor {', '.join(S.GENERATOR_SHORT.get(x, x) for x in r['auditor'].split(', '))})"
            for g, r in w.items()) + " — the rate depends on who audits, i.e. partly auditor strictness rather than note quality, which is why "
            "it is reported as a statistic and not used as a filter.")
    return out


def run(ctx: Ctx) -> Section:
    sec = Section("label_quality", 5, "Label quality", "Can the labels be trusted?")
    st = {}
    iq = _items(ctx)
    st["items"] = iq
    up = _unplanted(ctx)
    st["unplanted_candidates"] = up
    ak = _audit_and_kb(ctx)
    st["audit"] = ak
    ra = _real_agreement(ctx)
    st["real_agreement"] = ra
    adj = _adjudication(ctx)
    st["adjudication"] = adj
    st["pilot"] = ctx.d.pilot
    ctx.stats["label_quality"] = st
    figs = [_fig_items(ctx, iq), _fig_unplanted(ctx, up, ak), _fig_audit_kb(ctx, ak), _fig_real(ctx, ra, adj)]
    sec.figures = [f for f in figs if f]
    sec.checked = ["Synthetic: how each planted item was located (exact / whitespace-normalised / near-verbatim ≥ 88% similarity), whether every "
                   "number of the structured item survived (facts kept), attempts needed per note.",
                   "Synthetic: unplanted statements that look like recommendations (potential missing positives) — the input to the cross-family audit.",
                   "Synthetic: effect of the KB label corrections and of the cross-family audit (gen/finalize.py rules) — read from "
                   "finalize_summary.json, cross-checked against notes_final.jsonl, and the audit-A verdicts re-derived from the audit files "
                   "for breakdowns by type, timing cue and writer/auditor pair.",
                   "Real: agreement of the two independent annotators (6-way and binary Cohen's κ, positive agreement on CRITICAL, confusion matrix), "
                   "recomputed from the annotation files; uncertain flags; adjudication outcomes.",
                   "Generator pilot (5 open-weight models × 8 identical scenarios) recomputed from the pilot files."]
    res = []
    if "skipped" not in iq:
        res.append("Planted-item matching (best attempts): " + "; ".join(
            f"{S.GENERATOR_SHORT.get(g, g)} exact+normalised {pct(v['match']['exact'] + v['match']['normalized'], 1)}, near-verbatim "
            f"{pct(v['match']['near_verbatim'], 1)}, not found {pct(v['match']['none'], 1)} (n={v['n_items']})" for g, v in iq["all_best_attempts"].items()) + ".")
        res.append("Facts kept in kept notes (item level): " + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} {pct(v['facts_kept_item_share'], 1)}" for g, v in iq["kept_notes"].items())
                   + f"; kept notes that needed a retry: {pct(iq['needed_retry_share'], 0)}.")
    res.append("Unplanted recommendation-like statements per kept note: " + ", ".join(
        f"{S.GENERATOR_SHORT.get(g, g)} mean {v['mean']:.1f} ({pct(v['share_ge1'], 0)} of notes ≥1)" for g, v in up["per_note"].items()) + ".")
    res += _audit_results(ak)
    res.append(f"Real agreement (recomputed, {'matches' if ra['matches_agreement_json'] else 'DIFFERS FROM'} agreement.json): raw {pct(ra['raw_agreement_6way'], 1)}, "
               f"κ 6-way {ra['kappa_6way']:.3f}, κ binary {ra['kappa_binary']:.3f}; CRITICAL A {ra['critical_A']}, B {ra['critical_B']}, both "
               f"{ra['critical_both']} (positive agreement {ra['critical_positive_agreement']:.3f}).")
    res.append(f"Uncertain flags: A {ra['uncertain_A']}, B {ra['uncertain_B']} ({pct(ra['uncertain_A'] / ra['n'], 1)} / {pct(ra['uncertain_B'] / ra['n'], 1)}); after "
               f"adjudication {ra['final_uncertain']} remain (" + ", ".join(f"{S.label_name(k)} {v}" for k, v in ra["final_uncertain_by_label"].items()) +
               f"; {ra['final_uncertain_dev']} in real dev).")
    if adj.get("available"):
        res.append(f"Adjudication of {adj['n_adjudicated']} statements ({adj['n_worklist']} worklist + sweep): " +
                   ", ".join(f"{k} {v}" for k, v in sorted(adj["outcomes"].items(), key=lambda x: -x[1])) + "; binary changes: " +
                   ", ".join(f"{k} {v}" for k, v in adj["binary_flips"].items()) + ".")
    rs_ = ctx.d.reseg
    if rs_:
        st["resegmentation"] = rs_
        pend = rs_.get("pending_worklist", 0)
        res.append(f"Real labels carried over to segmenter {rs_.get('segmenter')} ({len(ctx.real):,} statements, was {len(ctx.d.real_v1):,}): " +
                   ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in rs_.get("stats", {}).items()) +
                   (f"; {pend} split parts of non-background statements await re-adjudication (they keep the parent label meanwhile)." if pend else
                    "; no split part awaits re-adjudication."))
    sec.results = res
    pilot = ctx.d.pilot.get("generators", {})
    if pilot:
        pt = pd.DataFrame([{"generator": g, "notes passing all checks": f"{v['pass']}/{v['notes']}",
                            "items verbatim": f"{v['items_exact_or_normalized']}/{v['items']}", "items near-verbatim": f"{v['items_near_verbatim']}/{v['items']}",
                            "median words (parsed notes)": "–" if not np.isfinite(v["median_words"]) else f"{v['median_words']:.0f}",
                            "mean output tokens": f"{v['mean_output_tokens']:.0f}",
                            "fail reasons": ", ".join(f"{k} {n_}" for k, n_ in v["fail_reasons"].items()) or "–"} for g, v in pilot.items()])
        pt["_o"] = pt["generator"].map({"gemma-4-26b-a4b": 0, "gpt-oss-120b": 1, "qwen3.6-35b-a3b": 2}).fillna(9)
        sec.tables.append({"title": "Generator pilot (prompt v3, 8 identical scenarios per model) — recomputed from data/synthetic/pilot_v3",
                           "html": html_table(pt.sort_values("_o").drop(columns="_o"))})
    if up["examples"]:
        sec.tables.append({"title": "Random unplanted recommendation-like statements (audit candidates)",
                           "html": html_table(pd.DataFrame(up["examples"])[["note_id", "generator", "section", "text"]])})
    interp = []
    if "skipped" not in iq:
        interp.append("Because every kept item was found verbatim (or ≥ 88% similar within one statement) and aligned to exactly one statement, the "
                      "synthetic label of a planted statement is correct by construction as far as location goes; what construction cannot "
                      "guarantee is (a) that the sentence still means its intended type in context and (b) that no unplanted sentence is a real "
                      "recommendation. Those two risks are exactly what the cross-family audit checks.")
    interp.append(f"Real-note agreement is very high (κ {ra['kappa_6way']:.2f}), but both annotators are instances of the same model, so shared "
                  "blind spots are invisible to κ; treat it as an upper bound. The informative signal is where they disagree: "
                  f"{ra['uncertain_A'] + ra['uncertain_B']} uncertain flags and the HISTORY/OTHER and IN-HOSPITAL PLAN/CRITICAL confusions, which the "
                  "v1.2 adjudication rules (A1–A10) resolved.")
    if adj.get("available"):
        unc = ", ".join(f"{S.label_name(k)} {v}" for k, v in ra["final_uncertain_by_label"].items())
        v1c = ctx.d.reseg.get("v1_label_counts", {}).get("CRITICAL")
        cur_c = int((ctx.real["binary"] == 1).sum())
        crit_txt = (f"moved the real CRITICAL count to {v1c} on the annotated segmentation (A alone had {ra['critical_A']}, B {ra['critical_B']}); "
                    f"segmenter {ctx.d.reseg.get('segmenter')} splits some statements, giving {cur_c} CRITICAL statements now"
                    if v1c is not None and v1c != cur_c else
                    f"moved the real CRITICAL count to {cur_c} (A alone had {ra['critical_A']}, B {ra['critical_B']})")
        interp.append(f"Adjudication mattered for the positive class: binary changes ({', '.join(f'{k} {v}' for k, v in adj['binary_flips'].items())}) "
                      f"{crit_txt}; {ra['final_uncertain']} statements stay uncertain ({unc}) — the hard CRITICAL vs IN-HOSPITAL PLAN timing boundary of guideline §6.")
    sec.interpretation = interp
    interp += _audit_interpretation(ak)
    sec.learned = ["Synthetic labels are exact by construction where they are planted; the residual risk is unplanted recommendations (missing "
                   "positives) and context-shifted meaning — measured by the audit, not assumed.",
                   "Real silver labels are reliable on easy statements and decided by explicit rules on the hard boundary; gold verification "
                   "by the two team members is still pending."]
    sec.changed = ["Decision (finalize): an unplanted post-discharge recommendation found by the audit is deleted from the note (≤ 2 per note, then "
                   "re-validated) or the note is excluded (> 2) — never relabelled; in-hospital flags only change the non-critical type "
                   "(binary label unchanged); planted-item disagreements are flagged, not removed (D23).",
                   "Follow-up: the flagged CRITICAL disagreements (flag 'audit_binary_disagreement') feed the QA-DATA human check and a "
                   "sensitivity run of the baselines with flagged notes removed from synthetic dev.",
                   "Decision: real-note results are reported with the uncertain statements included and, separately, excluded (sensitivity "
                   "analysis), and the human gold check prioritises uncertain and adjudicated statements.",
                   "Generator choice (pilot): Gemma-4 and gpt-oss-120b for training, Qwen3.6 held out for testing; Nemotron and GLM rejected for "
                   "label contamination / format failures (table below, recomputed from files)."]
    return sec
