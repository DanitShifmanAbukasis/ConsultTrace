"""Objective 2 - Coverage: is every intended scenario represented?"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from consulttrace.eda import style as S
from consulttrace.eda.context import Ctx
from consulttrace.eda.data import SPLIT_ORDER
from consulttrace.eda.util import Section, html_table, pct

SPEC_ORDER = ["cardiology", "pulmonology", "neurology", "gastroenterology", "nephrology", "hematology_oncology",
              "infectious_disease", "psychiatry"]
SPEC_SHORT = {"cardiology": "cardiology", "pulmonology": "pulmonology", "neurology": "neurology", "gastroenterology": "gastroenterology",
              "nephrology": "nephrology", "hematology_oncology": "heme-onc", "infectious_disease": "infectious dis.*",
              "psychiatry": "psychiatry*"}
SPLIT_SHORT = {k: S.split_name(k).replace("Held-out ", "Held-out\n") for k in ("train", "dev", "test_id", "test_ood_generator", "test_ood_specialty")}


def _fig_spec_split(ctx: Ctx) -> tuple[dict, dict]:
    d = ctx.d
    planned = d.scen.groupby(["specialty", "split"]).size().unstack(fill_value=0)
    kept = d.notes[d.notes["kept"]].groupby(["specialty", "split"]).size().unstack(fill_value=0)
    specs = [s for s in SPEC_ORDER if s in planned.index]
    splits = [s for s in SPLIT_ORDER if s in planned.columns]
    P = planned.reindex(index=specs, columns=splits, fill_value=0).to_numpy()
    K = kept.reindex(index=specs, columns=splits, fill_value=0).to_numpy()
    frac = np.where(P > 0, K / np.maximum(P, 1), np.nan)
    annot = [[(f"{k}/{p}" if p else "–") for k, p in zip(rk, rp)] for rk, rp in zip(K, P)]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    S.heat_table(ax, frac, [SPEC_SHORT[s] for s in specs], [SPLIT_SHORT[s] for s in splits], annot=annot, vmin=0, vmax=1)
    ax.xaxis.tick_top()
    full = int(((K >= P) & (P > 0)).sum())
    cells = int((P > 0).sum())
    empty = int(((K == 0) & (P > 0)).sum())
    fr = frac[np.isfinite(frac)]
    done = len(d.notes) >= len(d.scen)
    if full == cells:
        title = f"All {cells} planned specialty × split cells are filled"
    elif done and not empty:
        title = (f"Every one of the {cells} planned specialty × split cells has kept notes; {100 * fr.min():.0f}–{100 * fr.max():.0f}% of the "
                 "planned notes per cell survive validation and audit")
    else:
        title = f"{full} of {cells} planned specialty × split cells are complete so far; {empty} still empty"
    S.titled(fig, title, "Kept / planned notes per specialty and split (colour = share kept). * held-out specialties exist only in the Held-out specialties split.")
    rec = ctx.reg.save(fig, "02_specialty_by_split", title,
                       "Kept vs planned notes for every specialty × split cell (held-out specialties only in test_ood_specialty).", "coverage")
    return rec, {"planned": planned.reindex(index=specs, columns=splits).fillna(0).astype(int).to_dict(),
                 "kept": kept.reindex(index=specs, columns=splits).fillna(0).astype(int).to_dict(),
                 "cells_planned": cells, "cells_complete": full, "cells_empty": empty,
                 "kept_share_per_cell": {"min": float(fr.min()) if len(fr) else None, "max": float(fr.max()) if len(fr) else None}}


def archetype_overlap(scen: pd.DataFrame) -> pd.DataFrame:
    sets = {s: set(scen.loc[scen["split"] == s, "archetype_id"]) for s in SPLIT_ORDER if (scen["split"] == s).any()}
    return pd.DataFrame([[len(sets[a] & sets[b]) for b in sets] for a in sets], index=list(sets), columns=list(sets))


def _fig_archetypes(ctx: Ctx) -> tuple[dict, dict]:
    d = ctx.d
    ov_plan = archetype_overlap(d.scen)
    kept_scen = d.scen[d.scen["scenario_id"].isin(ctx.d.kept_ids)]
    ov_kept = archetype_overlap(kept_scen) if len(kept_scen) else ov_plan * 0
    splits = list(ov_plan.index)
    M = ov_plan.to_numpy(dtype=float)
    annot = [["" if i == j else (f"{int(v)}\n(by design)" if {splits[i], splits[j]} == {"test_id", "test_ood_generator"} and v else f"{int(v)}")
              for j, v in enumerate(row)] for i, row in enumerate(M)]
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    shown = M.copy()
    np.fill_diagonal(shown, np.nan)
    S.heat_table(ax, np.where(np.isnan(shown), 0, shown), [SPLIT_SHORT[s].replace("\n", " ") for s in splits],
                 [SPLIT_SHORT[s] for s in splits], annot=annot, vmin=0, vmax=max(1, np.nanmax(np.where(np.isnan(shown), 0, shown))))
    for i in range(len(splits)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=True, color=S.PANEL_TEAL, zorder=2))
        ax.text(i, i, f"{int(M[i, i])}\narchetypes", ha="center", va="center", fontsize=10.5, color=S.NAVY, zorder=3)
    ax.xaxis.tick_top()
    off = {(a, b): int(ov_plan.loc[a, b]) for a in splits for b in splits if a < b and ov_plan.loc[a, b] > 0}
    by_design = {("test_id", "test_ood_generator")}
    leaks = {k: v for k, v in off.items() if tuple(sorted(k)) not in {tuple(sorted(x)) for x in by_design}}
    title = ("Splits are archetype-disjoint: 0 archetypes shared between train, dev and test" if not leaks else
             f"WARNING: {sum(leaks.values())} archetypes shared across splits")
    sub = "Shared archetypes between splits (diagonal: archetypes per split). Syn. test and Held-out writer share archetypes by design (only the writer model differs)."
    S.titled(fig, title, sub)
    rec = ctx.reg.save(fig, "02_archetype_overlap", title,
                       "Number of clinical archetypes shared between every pair of splits (planned scenarios).", "coverage")
    return rec, {"overlap_planned": ov_plan.to_dict(), "overlap_kept": ov_kept.to_dict(), "unexpected_overlaps": {f"{a}|{b}": v for (a, b), v in leaks.items()}}


def _fig_item_types(ctx: Ctx) -> tuple[dict, dict]:
    d = ctx.d
    items = d.scen_items[d.scen_items["scenario_id"].isin(ctx.d.kept_ids)]
    basis = "kept notes"
    if items.empty:
        items, basis = d.scen_items, "planned scenarios (no kept notes yet)"
    specs = [s for s in SPEC_ORDER if s in set(items["specialty"])]
    crit = items[items["label"] == "CRITICAL"].groupby(["type", "specialty"]).size().unstack(fill_value=0).reindex(index=S.CRITICAL_SUBTYPES, columns=specs, fill_value=0)
    dist = items[items["label"] != "CRITICAL"].groupby(["type", "specialty"]).size().unstack(fill_value=0).reindex(index=S.DISTRACTOR_TYPES, columns=specs, fill_value=0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11.5, 8.2), gridspec_kw={"height_ratios": [6, 4]})
    for ax, M, cmap, lab in ((a1, crit, S.SEQ_CMAP_CRIT, "CRITICAL subtype"), (a2, dist, S.SEQ_CMAP, "distractor type")):
        share = M / M.sum(axis=0).replace(0, np.nan)
        annot = [[f"{int(v)}" for v in row] for row in M.to_numpy()]
        S.heat_table(ax, share.to_numpy(), [S.label_name(r) for r in M.index], [SPEC_SHORT[s].replace("*", "") for s in specs],
                     annot=annot, cmap=cmap, vmin=0, vmax=np.nanmax(share.to_numpy()) if np.isfinite(share.to_numpy()).any() else 1, xrot=0)
        ax.set_ylabel(lab)
        ax.xaxis.tick_top() if ax is a1 else None
        if ax is a2:
            ax.set_xticks([])
    min_c = int(crit.to_numpy().min()) if crit.size else 0
    min_d = int(dist.to_numpy().min()) if dist.size else 0
    empty = int((crit.to_numpy() == 0).sum() + (dist.to_numpy() == 0).sum())
    title = (f"Every specialty has all 6 critical subtypes and all 4 distractor types (smallest cell: {min(min_c, min_d)} items)" if empty == 0
             else f"{empty} specialty × type cells are still empty in {basis}")
    S.titled(fig, title, f"Planted items per specialty in {basis} (cell = count; colour = share within the specialty).")
    rec = ctx.reg.save(fig, "02_item_types_by_specialty", title,
                       "Critical subtypes and distractor types planted per specialty (counts; colour = within-specialty share).", "coverage")
    return rec, {"basis": basis, "critical_subtype_by_specialty": crit.to_dict(), "distractor_type_by_specialty": dist.to_dict(),
                 "empty_cells": empty}


def _style_frames(ctx: Ctx) -> list[tuple[str, pd.Series, pd.Series]]:
    d = ctx.d
    sc = d.scen
    kept = sc[sc["scenario_id"].isin(ctx.d.kept_ids)]
    it = d.scen_items
    itk = it[it["scenario_id"].isin(ctx.d.kept_ids)]
    out = []

    def add(name, plan_s, kept_s, order=None):
        p = plan_s.value_counts(normalize=True)
        k = kept_s.value_counts(normalize=True) if len(kept_s) else p * np.nan
        idx = order or list(p.index)
        out.append((name, p.reindex(idx).fillna(0), k.reindex(idx).fillna(0)))

    add("note format", sc["format"], kept["format"], ["dictated_caps", "problem_based", "narrative_letter", "soap_brief"])
    add("target length", sc["length"], kept["length"], ["short", "medium", "long"])
    add("abbreviation level", sc["abbreviation"], kept["abbreviation"], ["low", "medium", "high"])
    add("author", sc["author"], kept["author"])
    c_p, c_k = it[it["label"] == "CRITICAL"], itk[itk["label"] == "CRITICAL"]
    add("critical phrasing", c_p["phrasing"], c_k["phrasing"], ["imperative", "recommend", "telegraphic", "we_will", "patient_should", "hedged"])

    def place(df):
        return np.where(df["in_separate_assessment"], "in impression\n(separate section)", "in plan list")
    add("critical placement", pd.Series(place(c_p)), pd.Series(place(c_k)), ["in plan list", "in impression\n(separate section)"])
    add("explicit post-discharge cue\n(critical items)", c_p["explicit_post_discharge_cue"].map({True: "yes", False: "no"}),
        c_k["explicit_post_discharge_cue"].map({True: "yes", False: "no"}), ["yes", "no"])
    h_p = it[it["type"].isin(["HISTORY", "RULED_OUT", "DONE_INPATIENT"])]
    h_k = itk[itk["type"].isin(["HISTORY", "RULED_OUT", "DONE_INPATIENT"])]
    add("HISTORY / RULED OUT / DONE\nplaced inside the plan (hard)", h_p["placed_in_plan"].map({True: "in plan", False: "natural section"}),
        h_k["placed_in_plan"].map({True: "in plan", False: "natural section"}), ["in plan", "natural section"])
    ip_p, ip_k = it[it["type"] == "INPATIENT_PLAN"], itk[itk["type"] == "INPATIENT_PLAN"]
    add("explicit in-hospital cue\n(IN-HOSPITAL PLAN items)", ip_p["explicit_inpatient_cue"].map({True: "yes", False: "no"}),
        ip_k["explicit_inpatient_cue"].map({True: "yes", False: "no"}), ["yes", "no"])
    return out


def _fig_style(ctx: Ctx) -> tuple[dict, dict]:
    frames = _style_frames(ctx)
    n = len(frames)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.5, 3.0 * nrow + 0.4))
    axes = np.atleast_2d(axes)
    devs = []
    for ax, (name, p, k) in zip(axes.flat, frames):
        y = np.arange(len(p))
        ax.barh(y - 0.19, p.to_numpy(), 0.36, color=S.BORDER_TEAL, label="planned (all scenarios)")
        bars = ax.barh(y + 0.19, k.to_numpy(), 0.36, color=S.TEAL, label="kept notes")
        S.bar_labels(ax, bars, [f"{100 * v:.0f}%" for v in k.to_numpy()], horizontal=True, fontsize=10)
        ax.set_yticks(y, [str(i).replace("_", " ") for i in p.index], fontsize=11)
        ax.invert_yaxis()
        ax.set_xlim(0, max(1e-9, max(p.max(), np.nan_to_num(k.max()))) * 1.32)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax.set_title(name, fontsize=12)
        ax.tick_params(axis="x", labelsize=10)
        if np.isfinite(k.to_numpy()).all() and k.sum() > 0:
            j = int(np.argmax(np.abs(k.to_numpy() - p.to_numpy())))
            devs.append((abs(k.iloc[j] - p.iloc[j]), name.replace("\n", " "), str(p.index[j]).replace("\n", " "), p.iloc[j], k.iloc[j]))
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(loc="lower right", fontsize=10.5)
    devs.sort(reverse=True)
    if devs:
        dv = devs[0]
        title = (f"Validation keeps the planned style mix (largest shift {100 * dv[0]:.0f} pp: {dv[1]} = {dv[2]})" if dv[0] < 0.08 else
                 f"Validation shifts the style mix: {dv[1]} = {dv[2]} is {100 * dv[3]:.0f}% planned but {100 * dv[4]:.0f}% of kept notes")
    else:
        title = "Planned style attributes (no kept notes yet)"
    S.titled(fig, title, "Share of each controlled style attribute among all planned scenarios vs kept notes (survivorship check of the validation filter).")
    rec = ctx.reg.save(fig, "02_style_attributes", title,
                       "Planned vs kept distribution of format, length, abbreviation, author, phrasing, placement and explicit-cue attributes.",
                       "coverage")
    return rec, {"attributes": {name.replace("\n", " "): {"planned": p.to_dict(), "kept": k.to_dict()} for name, p, k in frames},
                 "largest_shift": devs[0] if devs else None}


def _fig_matched(ctx: Ctx) -> tuple[dict, dict]:
    d = ctx.d
    sc = d.scen[d.scen["scenario_id"].isin(ctx.d.kept_ids)]
    basis = "kept notes"
    if sc.empty:
        sc, basis = d.scen, "planned scenarios"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.1, 1]})
    vc = sc["n_matched"].value_counts().sort_index()
    bars = a1.bar(vc.index, vc.to_numpy() / vc.sum(), color=S.TEAL, width=0.7)
    S.bar_labels(a1, bars, [f"{100 * v / vc.sum():.0f}%" for v in vc.to_numpy()], fontsize=10.5)
    a1.set_xlabel("look-alike (entity-matched) distractors in the note")
    a1.set_ylabel("share of notes")
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a1.set_title("Look-alike distractors per note")
    it = d.scen_items[d.scen_items["scenario_id"].isin(set(sc["scenario_id"])) & (d.scen_items["label"] != "CRITICAL")]
    m = it.groupby("type")["matched_entity"].mean().reindex(S.DISTRACTOR_TYPES)
    bars = a2.barh(range(len(m)), m.to_numpy(), color=[S.LABEL_COLORS[t] for t in m.index], height=0.6)
    S.bar_labels(a2, bars, [f"{100 * v:.0f}%" for v in m.to_numpy()], horizontal=True, fontsize=10.5)
    a2.set_yticks(range(len(m)), [S.label_name(t) for t in m.index])
    a2.invert_yaxis()
    a2.set_xlim(0, 1.1)
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a2.set_xlabel("share of distractors that share an entity with a critical item")
    a2.set_title("Look-alike share by distractor type")
    ge1 = float((sc["n_matched"] >= 1).mean())
    ge2 = float((sc["n_matched"] >= 2).mean())
    title = f"{pct(ge1, 0)} of notes contain a look-alike distractor and {pct(ge2, 0)} contain two or more (mean {sc['n_matched'].mean():.1f} per note)"
    S.titled(fig, title, f"Entity-matched distractors (same drug/test as a critical item, e.g. 'first apixaban dose tonight' vs 'start apixaban') in {basis}.")
    rec = ctx.reg.save(fig, "02_lookalike_distractors", title,
                       "Number of entity-matched (look-alike) distractors per note and the look-alike share per distractor type.", "coverage")
    return rec, {"basis": basis, "share_ge1": ge1, "share_ge2": ge2, "mean_per_note": float(sc["n_matched"].mean()),
                 "distribution": vc.to_dict(), "matched_share_by_type": m.to_dict()}


def run(ctx: Ctx) -> Section:
    sec = Section("coverage", 2, "Coverage", "Is every intended scenario represented?")
    st = {}
    f1, st["specialty_split"] = _fig_spec_split(ctx)
    f2, st["archetypes"] = _fig_archetypes(ctx)
    f3, st["item_types"] = _fig_item_types(ctx)
    f4, st["style"] = _fig_style(ctx)
    f5, st["lookalikes"] = _fig_matched(ctx)
    d = ctx.d
    kept = d.notes[d.notes["kept"]]
    st["archetypes_planned"] = int(d.scen["archetype_id"].nunique())
    st["archetypes_with_kept_notes"] = int(kept["archetype_id"].nunique())
    per_arch = kept.groupby("archetype_id").size()
    st["kept_notes_per_archetype"] = {"min": int(per_arch.min()) if len(per_arch) else 0, "max": int(per_arch.max()) if len(per_arch) else 0,
                                      "median": float(per_arch.median()) if len(per_arch) else 0}
    kb = d.scen_items.groupby("label").size()
    ctx.stats["coverage"] = st
    sec.figures = [f1, f2, f3, f4, f5]
    sec.checked = ["Kept vs planned notes for every specialty × split cell (6 core + 2 held-out specialties).",
                   "Archetype sets per split (scenario-disjoint design) and archetypes with at least one kept note.",
                   "Critical subtypes and distractor types per specialty; look-alike (entity-matched) distractors per note.",
                   "Controlled style attributes (format, length, abbreviation, author, phrasing, placement of critical items and of distractors, explicit cues): planned vs kept."]
    lk = st["lookalikes"]
    ss = st["specialty_split"]
    sec.results = [
        (f"All {ss['cells_planned']} planned specialty × split cells have kept notes ({pct(ss['kept_share_per_cell']['min'], 0)}–"
         f"{pct(ss['kept_share_per_cell']['max'], 0)} of planned notes kept per cell) " if len(ctx.d.notes) >= len(ctx.d.scen) and not ss["cells_empty"] else
         f"{ss['cells_complete']} of {ss['cells_planned']} specialty × split cells complete; {ss['cells_empty']} empty so far ")
        + 
        f"({len(kept):,} kept notes from {st['archetypes_with_kept_notes']} of {st['archetypes_planned']} archetypes; "
        f"{st['kept_notes_per_archetype']['min']}–{st['kept_notes_per_archetype']['max']} kept notes per archetype).",
        f"Unexpected archetype overlaps between splits: {len(st['archetypes']['unexpected_overlaps'])} (Syn. test ↔ Held-out writer share archetypes by design).",
        f"Item mix ({st['item_types']['basis']}): {st['item_types']['empty_cells']} empty specialty × type cells; planned items: "
        f"{int(kb.get('CRITICAL', 0)):,} critical vs {int(kb.drop('CRITICAL', errors='ignore').sum()):,} distractors.",
        f"Look-alikes: {pct(lk['share_ge1'], 0)} of notes have ≥1 entity-matched distractor, {pct(lk['share_ge2'], 0)} have ≥2; "
        f"matched share by type: " + ", ".join(f"{S.label_name(k)} {pct(v, 0)}" for k, v in lk["matched_share_by_type"].items()) + ".",
    ]
    if st["style"]["largest_shift"]:
        dv = st["style"]["largest_shift"]
        sec.results.append(f"Largest planned→kept style shift: {dv[1]} = {dv[2]} ({pct(dv[3], 0)} planned vs {pct(dv[4], 0)} kept).")
    sec.tables = [{"title": "Kept / planned notes per specialty × split",
                   "html": html_table(pd.DataFrame(st["specialty_split"]["planned"]).astype(str).radd(
                       pd.DataFrame(st["specialty_split"]["kept"]).astype(str) + " / ").reset_index().rename(columns={"index": "specialty"}))}]
    sec.interpretation = [
        "Coverage is controlled by construction: the scenario sampler fixes specialty, archetype, item types and style before any text "
        "exists, so gaps can only come from generation failures — the planned→kept comparison is therefore the coverage check that matters.",
        "Look-alike distractors are the point of the dataset (e.g. 'start apixaban' vs 'first apixaban dose tonight'): the sampler adds one "
        f"whenever the knowledge base has a look-alike for a sampled critical item, and {pct(lk['share_ge1'], 0)} of notes contain at least one, "
        "so entity spotting alone cannot solve the task.",
        "Two controlled attributes are weaker than they look: 'critical item in the impression' is only distinguishable in the dictated and "
        "letter formats (problem-based and SOAP notes merge assessment and plan), and HISTORY/RULED_OUT/DONE distractors 'placed inside the "
        "plan' are the deliberately hard cases sliced in Objective 8.",
    ]
    sec.learned = ["The planned design covers every specialty × split cell, all subtypes and all distractor types; whether the kept data does is "
                   "re-checked automatically on every run (cells shown in the heatmap)."]
    sec.changed = ["Decision: keep archetype-level splits (no archetype in more than one of train/dev/test) and report the held-out "
                   "generator and held-out specialty test sets separately."]
    P = pd.DataFrame(ss["planned"]).fillna(0)
    K = pd.DataFrame(ss["kept"]).reindex_like(P).fillna(0)
    share = (K / P.where(P > 0)).stack().dropna()
    if len(ctx.d.notes) >= len(ctx.d.scen) and len(share):
        low = share.sort_values().head(3)
        st["lowest_cells"] = [{"specialty": i, "split": j, "kept": int(K.loc[i, j]), "planned": int(P.loc[i, j])} for (i, j) in low.index]
        sec.changed.append("Observed on the final data: no cell is empty and the style mix barely moves from plan to kept (largest shift "
                           f"{pct(abs(st['style']['largest_shift'][3] - st['style']['largest_shift'][4]), 1) if st['style']['largest_shift'] else 'n/a'}); "
                           "the cells that lose most are " + ", ".join(f"{S.split_name(j)} × {SPEC_SHORT.get(i, i).replace('*', '')} {int(K.loc[i, j])}/{int(P.loc[i, j])}"
                                                                      for (i, j) in low.index)
                           + ". Data v1 is frozen, so no replacement notes are generated; per-cell n is reported with every per-specialty result. "
                           "Follow-up for data v2: over-plan each generator's scenarios by 1 / its keep rate ("
                           + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} ×{n_p / max(1, n_k):.2f}" for g, n_p, n_k in
                                       ((g, int((ctx.d.scen['generator'] == g).sum()), int(((ctx.d.notes['generator'] == g) & ctx.d.notes['kept']).sum()))
                                        for g in S.GENERATOR_COLORS if (ctx.d.scen['generator'] == g).any()))
                           + ") so every cell reaches its planned size.")
    else:
        sec.changed.append("Decision: if a specialty × split cell or a style value loses >10 pp to validation failures, generate replacement "
                           "scenarios for that cell rather than accept a skewed mix (survivorship check above).")
    return sec
