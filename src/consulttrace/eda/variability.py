"""Objective 4 - Variability: is the synthetic data diverse, or repetitive / mode-collapsed?"""
from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from consulttrace.eda import style as S
from consulttrace.eda import textfeat as tf
from consulttrace.eda.context import REAL80, REAL_POOL, Ctx
from consulttrace.eda.realism import glabel
from consulttrace.eda.util import Section, describe, pct

NEAR_DUP = 0.95


def _distinct(ctx: Ctx) -> dict:
    nf = ctx.notes
    groups = [g for g in ctx.groups(pool=True) if (nf["group"] == g).any()]
    tot = {g: sum(len(tf.word_tokens(t)) for t in nf.loc[nf["group"] == g, "text"]) for g in groups}
    budget = int(min(min(tot.values()), 30000)) if tot else 0
    res = {g: tf.distinct_n(nf.loc[nf["group"] == g, "text"].tolist(), budget) for g in groups}
    return {"budget_tokens": budget, "total_tokens": tot,
            "distinct": {g: {f"distinct_{n}": {"mean": v[0], "sd": v[1]} for n, v in r.items()} for g, r in res.items()}}


def _fig_distinct(ctx: Ctx, dn: dict) -> dict:
    groups = list(dn["distinct"])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    w = 0.8 / max(1, len(groups))
    for k, g in enumerate(groups):
        means = [dn["distinct"][g][f"distinct_{n}"]["mean"] for n in (1, 2, 3)]
        sds = [dn["distinct"][g][f"distinct_{n}"]["sd"] for n in (1, 2, 3)]
        x = np.arange(3) + (k - (len(groups) - 1) / 2) * w
        bars = ax.bar(x, means, w * 0.92, yerr=sds, color=S.group_color(g), label=glabel(g), error_kw={"ecolor": S.DARK, "lw": 0.8})
        S.bar_labels(ax, bars, [f"{m:.2f}" for m in means], fontsize=10)
    ax.set_xticks(range(3), ["distinct-1 (unique words)", "distinct-2 (unique bigrams)", "distinct-3 (unique trigrams)"])
    ax.set_ylabel("unique / total n-grams")
    ax.set_ylim(0, 1.05)
    ax.legend(ncols=len(groups), loc="upper left", fontsize=10.5)
    syn_groups = [g for g in groups if g not in (REAL80, REAL_POOL)]
    if syn_groups and REAL80 in groups:
        d2s = np.mean([dn["distinct"][g]["distinct_2"]["mean"] for g in syn_groups])
        d2r = dn["distinct"][REAL80]["distinct_2"]["mean"]
        title = (f"At an equal token budget synthetic notes reuse more n-grams than real notes (distinct-2 {d2s:.2f} vs {d2r:.2f})" if d2s < d2r - 0.02 else
                 f"Synthetic notes are as lexically diverse as real notes at an equal token budget (distinct-2 {d2s:.2f} vs {d2r:.2f})")
    else:
        title = "Lexical diversity (distinct-n)"
    S.titled(fig, title, f"distinct-n on pooled random notes with the same token budget per group ({dn['budget_tokens']:,} tokens; mean ± sd over 20 draws). "
                         "Lower = more repetitive.")
    return ctx.reg.save(fig, "04_distinct_n", title, "distinct-1/2/3 per generator and for real notes at an equal token budget.", "variability")


def _similarity(ctx: Ctx) -> tuple[dict, dict]:
    nf = ctx.notes
    syn = nf[nf["source"] == "synthetic"].reset_index(drop=True)
    real = nf[nf["group"] == REAL80].reset_index(drop=True)
    out, dist = {}, {}
    if not ctx.note_vecs or len(syn) < 3:
        return {"skipped": "embeddings disabled or <3 synthetic notes"}, {}
    V = ctx.vecs(syn["note_id"].tolist())
    Sm = V @ V.T
    iu = np.triu_indices(len(syn), 1)
    sims = Sm[iu]
    a = syn["archetype_id"].to_numpy()
    g = syn["generator"].to_numpy()
    sp = syn["specialty"].to_numpy()
    same_a = a[iu[0]] == a[iu[1]]
    same_g = g[iu[0]] == g[iu[1]]
    same_s = sp[iu[0]] == sp[iu[1]]
    rel = {"same archetype ·\nsame generator": same_a & same_g, "same archetype ·\nother generator": same_a & ~same_g,
           "same specialty ·\nother archetype": ~same_a & same_s, "other specialty": ~same_s}
    for k, m in rel.items():
        dist[k] = sims[m]
        out[k.replace("\n", " ")] = describe(sims[m])
    Vr = ctx.vecs(real["note_id"].tolist())
    Sr = Vr @ Vr.T
    rs = Sr[np.triu_indices(len(real), 1)]
    dist["real · any two\nannotated notes"] = rs
    out["real · any two annotated notes"] = describe(rs)
    np.fill_diagonal(Sm, -1)
    nn_syn = Sm.max(axis=1)
    np.fill_diagonal(Sr, -1)
    nn_real = Sr.max(axis=1)
    out["near_duplicate_threshold"] = NEAR_DUP
    out["synthetic_notes_with_near_duplicate"] = float((nn_syn > NEAR_DUP).mean())
    out["synthetic_near_duplicate_pairs"] = int((sims > NEAR_DUP).sum())
    out["near_duplicate_pairs_same_archetype"] = int(((sims > NEAR_DUP) & same_a).sum())
    out["near_duplicate_pairs_same_generator"] = int(((sims > NEAR_DUP) & same_g).sum())
    nd = np.where(sims > NEAR_DUP)[0]
    if len(nd):
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(syn["text"])
        lex = np.asarray([(X[iu[0][k]] @ X[iu[1][k]].T).toarray()[0, 0] for k in nd])
        out["near_duplicate_pairs_lexical_cosine"] = describe(lex)
    out["real_notes_with_near_duplicate"] = float((nn_real > NEAR_DUP).mean())
    out["synthetic_nearest_neighbour_cosine"] = describe(nn_syn)
    out["real_nearest_neighbour_cosine"] = describe(nn_real)
    out["n_archetypes"] = int(syn["archetype_id"].nunique())
    return out, dist


def _fig_similarity(ctx: Ctx, out: dict, dist: dict) -> dict | None:
    if not dist:
        return None
    keys = list(dist)
    fig, ax = plt.subplots(figsize=(12.5, 4.9))
    data = [dist[k] for k in keys]
    colors = [S.TEAL, "#73B8BB", S.BORDER_TEAL, S.PANEL_TEAL, S.NAVY]
    pos = np.arange(len(keys))
    bp = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=pos, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": S.NAVY, "lw": 2})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor(S.GREY)
    lo = np.nanmin([np.percentile(d, 5) for d in data if len(d)])
    ax.set_ylim(max(0, lo - 0.12), 1.03)
    for k, d in enumerate(data):
        if len(d):
            ax.text(k, max(0, lo - 0.12) + 0.012, f"median {np.median(d):.2f} · {len(d):,} pairs", ha="center", va="bottom",
                    fontsize=10, color=S.DARK)
    ax.axhline(NEAR_DUP, color=S.LABEL_COLORS["HISTORY"], ls="--", lw=1.2)
    ax.text(len(keys) - 0.5, NEAR_DUP + 0.005, f"near-duplicate threshold {NEAR_DUP}", ha="right", va="bottom", fontsize=10,
            color=S.LABEL_COLORS["HISTORY"])
    ax.set_xticks(pos, keys)
    ax.set_ylabel("cosine similarity of note embeddings")
    wa = out.get("same archetype · same generator", {}).get("median", np.nan)
    xa = out.get("same specialty · other archetype", {}).get("median", np.nan)
    lex = out.get("near_duplicate_pairs_lexical_cosine", {})
    title = (f"Notes of one archetype are more alike (median cosine {wa:.2f}) than across archetypes ({xa:.2f}); "
             f"{pct(out['synthetic_notes_with_near_duplicate'], 0)} of synthetic notes have a semantic near-duplicate (cos > {NEAR_DUP})")
    if lex:
        title += f", but no lexical copy (max TF-IDF cosine {lex['max']:.2f})" if lex["max"] < 0.9 else f" (max TF-IDF cosine {lex['max']:.2f})"
    S.titled(fig, title, "Pairwise cosine similarity of note embeddings for kept synthetic notes by relation, with real annotated notes as reference.")
    return ctx.reg.save(fig, "04_note_similarity", title, "Within- vs across-archetype similarity of synthetic notes and near-duplicate rate.", "variability")


def _critical_uniqueness(ctx: Ctx) -> tuple[dict, pd.DataFrame]:
    syn = ctx.syn
    crit = syn[(syn["binary"] == 1) & syn["planted"]].copy()
    if crit.empty:
        return {"skipped": "no planted critical statements"}, crit
    crit["norm"] = crit["text"].map(tf.normalize_statement)
    out = {"n_critical_sentences": int(len(crit)), "unique_share": float(crit["norm"].nunique() / len(crit))}
    counts = crit.groupby("norm")["note_id"].nunique()
    out["sentences_repeated_in_other_notes_share"] = float(crit["norm"].map(counts).gt(1).mean())
    rows = []
    rng = np.random.default_rng(0)
    for content, grp in crit.groupby("content"):
        if len(grp) < 2:
            continue
        texts = grp["norm"].tolist()
        pairs = list(itertools.combinations(range(len(texts)), 2))
        if len(pairs) > 60:
            pairs = [pairs[i] for i in rng.choice(len(pairs), 60, replace=False)]
        same_gen = [grp["generator"].iloc[i] == grp["generator"].iloc[j] for i, j in pairs]
        sims = [fuzz.ratio(texts[i], texts[j]) / 100 for i, j in pairs]
        rows.append({"content": content, "uses": len(grp), "distinct_realisations": len(set(texts)),
                     "mean_similarity": float(np.mean(sims)),
                     "mean_similarity_same_generator": float(np.mean([s for s, sg in zip(sims, same_gen) if sg])) if any(same_gen) else np.nan,
                     "mean_similarity_cross_generator": float(np.mean([s for s, sg in zip(sims, same_gen) if not sg])) if not all(same_gen) else np.nan,
                     "verbatim_copy_of_kb_share": float(np.mean([fuzz.ratio(t, content.lower()) >= 95 for t in texts]))})
    per = pd.DataFrame(rows)
    texts = crit["norm"].tolist()
    base = [fuzz.ratio(texts[i], texts[j]) / 100 for i, j in rng.integers(0, len(texts), (300, 2)) if
            crit["content"].iloc[i] != crit["content"].iloc[j]]
    out["kb_items_used_twice_or_more"] = int(len(per))
    out["same_kb_item_similarity"] = describe(per["mean_similarity"]) if len(per) else {}
    out["same_kb_item_same_generator_similarity"] = describe(per["mean_similarity_same_generator"]) if len(per) else {}
    out["same_kb_item_cross_generator_similarity"] = describe(per["mean_similarity_cross_generator"]) if len(per) else {}
    out["different_kb_item_similarity"] = describe(base)
    out["distinct_realisations_per_use"] = float(per["distinct_realisations"].sum() / per["uses"].sum()) if len(per) else None
    out["by_generator"] = {g: {"n": int(len(s)), "unique_share": float(s["norm"].nunique() / len(s)),
                               "kb_verbatim_share": float(np.mean([fuzz.ratio(t, c.lower()) >= 95 for t, c in zip(s["norm"], s["content"].fillna(""))]))}
                           for g, s in crit.groupby("generator")}
    return out, per


def _fig_critical(ctx: Ctx, out: dict, per: pd.DataFrame) -> dict | None:
    if "skipped" in out:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    bins = np.linspace(0, 1, 21)
    if len(per):
        a1.hist(per["mean_similarity"], bins=bins, color=S.TEAL, alpha=0.9, label=f"same KB item, different notes ({len(per)} items)")
    base_med = out["different_kb_item_similarity"].get("median")
    if base_med is not None:
        a1.axvline(base_med, color=S.NAVY, ls="--", lw=1.5, label=f"pairs of different items (median {base_med:.2f})")
    a1.set_xlabel("mean character similarity between realisations (0-1)")
    a1.set_ylabel("KB critical items")
    a1.legend(loc="upper left", fontsize=10)
    a1.set_ylim(0, a1.get_ylim()[1] * 1.25)
    a1.set_title("How differently is the same item written?")
    gens = [g for g in S.GENERATOR_COLORS if g in out["by_generator"]]
    y = np.arange(len(gens))
    u = [out["by_generator"][g]["unique_share"] for g in gens]
    kv = [out["by_generator"][g]["kb_verbatim_share"] for g in gens]
    b1 = a2.barh(y - 0.18, u, 0.34, color=[S.generator_color(g) for g in gens], label="unique sentences")
    b2 = a2.barh(y + 0.18, kv, 0.34, color=S.BORDER_TEAL, label="near-verbatim copy of the KB content")
    S.bar_labels(a2, b1, [f"{100 * v:.0f}%" for v in u], horizontal=True, fontsize=10)
    S.bar_labels(a2, b2, [f"{100 * v:.0f}%" for v in kv], horizontal=True, fontsize=10)
    a2.set_yticks(y, [S.GENERATOR_SHORT.get(g, g) for g in gens])
    a2.invert_yaxis()
    a2.set_xlim(0, 1.2)
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a2.legend(loc="lower right", fontsize=10)
    a2.set_title("Critical sentences per generator")
    m = out["same_kb_item_similarity"].get("median", float("nan"))
    title = (f"{pct(out['unique_share'], 0)} of planted critical sentences are unique strings, but realisations of one KB item stay close "
             f"(median similarity {m:.2f} vs {base_med:.2f} between different items)")
    S.titled(fig, title, "Planted CRITICAL statements in kept notes, grouped by the knowledge-base item they realise (character similarity, rapidfuzz ratio).")
    return ctx.reg.save(fig, "04_critical_sentence_diversity", title,
                        "Uniqueness of critical sentences and similarity of different realisations of the same KB item.", "variability")


FINGER = [("n_words", "words / note", "{:.0f}"), ("n_statements", "statements / note", "{:.0f}"),
          ("statement_words_mean", "words / statement", "{:.1f}"), ("n_headers", "headers / note", "{:.0f}"),
          ("list_item_share", "list-item share", "{:.0%}"), ("no_section_share", "no-section share", "{:.0%}"),
          ("abbrev_rate", "abbreviation rate", "{:.1%}"), ("digit_rate", "digit rate", "{:.1%}"),
          ("first_person_plan_rate", "'we/I will…' share", "{:.1%}"), ("markdown", "markdown notes", "{:.0%}"),
          ("unrecognized_headers", "unparsed headers / note", "{:.1f}")]


def _fig_fingerprint(ctx: Ctx) -> tuple[dict, dict]:
    nf = ctx.notes
    groups = [g for g in ctx.groups(pool=True) if (nf["group"] == g).any()]
    agg = {}
    for g in groups:
        sub = nf[nf["group"] == g]
        agg[g] = {c: float(sub[c].astype(float).median() if c in ("n_words", "n_statements", "n_headers") else sub[c].astype(float).mean())
                  for c, _, _ in FINGER}
    M = pd.DataFrame(agg).T[[c for c, _, _ in FINGER]]
    z = (M - M.mean()) / M.std(ddof=0).replace(0, 1)
    annot = [[fmt.format(M.loc[g, c]) for c, _, fmt in FINGER] for g in groups]
    fig, ax = plt.subplots(figsize=(14, 1.5 + 0.62 * len(groups)))
    S.heat_table(ax, z.to_numpy(), [glabel(g) for g in groups], [lab for _, lab, _ in FINGER], annot=annot, cmap=S.DIV_CMAP,
                 vmin=-2, vmax=2, fontsize=10.5, xrot=30)
    gens = [g for g in groups if g not in (REAL80, REAL_POOL)]
    if len(gens) >= 2:
        gz = z.loc[gens]
        spread = (gz.max() - gz.min()).sort_values(ascending=False)
        c0 = spread.index[0]
        lab = dict((c, l) for c, l, _ in FINGER)[c0]
        fmt = dict((c, f) for c, _, f in FINGER)[c0]
        title = f"The generators differ most in {lab}: " + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} {fmt.format(M.loc[g, c0])}" for g in gens) + \
                (f" (real {fmt.format(M.loc[REAL80, c0])})" if REAL80 in M.index else "")
    else:
        title = "Style fingerprint per source"
    S.titled(fig, title, "Medians (words, statements, headers) or means per note; colour = z-score across rows (teal = higher, red = lower).")
    rec = ctx.reg.save(fig, "04_generator_style_fingerprint", title, "Style fingerprint of each generator vs real notes (length, structure, abbreviations, digits).",
                       "variability")
    return rec, M.to_dict(orient="index")


def run(ctx: Ctx) -> Section:
    sec = Section("variability", 4, "Variability", "Is the synthetic data diverse enough?")
    st = {}
    dn = _distinct(ctx)
    st["distinct_n"] = dn
    figs = [_fig_distinct(ctx, dn)]
    sim, dist = _similarity(ctx)
    st["similarity"] = sim
    f = _fig_similarity(ctx, sim, dist)
    if f:
        figs.append(f)
    cu, per = _critical_uniqueness(ctx)
    st["critical_sentences"] = cu
    f = _fig_critical(ctx, cu, per)
    if f:
        figs.append(f)
    f, st["fingerprint"] = _fig_fingerprint(ctx)
    figs.append(f)
    ctx.stats["variability"] = st
    sec.figures = figs
    sec.checked = ["distinct-1/2/3 per generator and for real notes on an equal token budget (pooled random notes, 20 draws).",
                   "Pairwise embedding similarity within an archetype (same / other generator) vs across archetypes and specialties; "
                   f"near-duplicate rate (cosine > {NEAR_DUP}).",
                   "Uniqueness of planted critical sentences and how differently the same knowledge-base item is written across notes.",
                   "Generator style fingerprint (length, structure, abbreviations, digits, first-person plans, markdown)."]
    res = []
    D = dn["distinct"]
    res.append("distinct-2 at " + f"{dn['budget_tokens']:,} tokens: " + ", ".join(f"{glabel(g)} {D[g]['distinct_2']['mean']:.3f}" for g in D) + ".")
    if "skipped" not in sim:
        res.append(f"Median note-pair cosine: same archetype/same generator {sim['same archetype · same generator'].get('median', float('nan')):.2f}, "
                   f"same archetype/other generator {sim['same archetype · other generator'].get('median', float('nan')):.2f}, "
                   f"other archetype (same specialty) {sim['same specialty · other archetype'].get('median', float('nan')):.2f}, "
                   f"other specialty {sim['other specialty'].get('median', float('nan')):.2f}; real–real {sim['real · any two annotated notes']['median']:.2f}.")
        res.append(f"Near-duplicates (cos > {NEAR_DUP}): {pct(sim['synthetic_notes_with_near_duplicate'], 1)} of synthetic notes "
                   f"({sim['synthetic_near_duplicate_pairs']} pairs, {sim['near_duplicate_pairs_same_archetype']} within one archetype); "
                   f"{pct(sim['real_notes_with_near_duplicate'], 1)} of real notes.")
    if "skipped" not in cu:
        res.append(f"Critical sentences: {pct(cu['unique_share'], 1)} unique ({cu['n_critical_sentences']} planted); "
                   f"{pct(cu['sentences_repeated_in_other_notes_share'], 1)} repeat a sentence of another note verbatim; same KB item realised with "
                   f"median similarity {cu['same_kb_item_similarity'].get('median', float('nan')):.2f} (different items "
                   f"{cu['different_kb_item_similarity'].get('median', float('nan')):.2f}); "
                   + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} copies the KB wording near-verbatim in {pct(v['kb_verbatim_share'], 0)}" for g, v in cu["by_generator"].items()) + ".")
    sec.results = res
    interp = []
    if "skipped" not in sim:
        nd_share = sim["synthetic_notes_with_near_duplicate"]
        lex = sim.get("near_duplicate_pairs_lexical_cosine", {})
        txt = ("Synthetic notes cluster by archetype — two notes written from the same archetype share the clinical story, findings and many "
               f"items (median cosine {sim['same archetype · same generator'].get('median', float('nan')):.2f} vs "
               f"{sim['same specialty · other archetype'].get('median', float('nan')):.2f} across archetypes). ")
        if nd_share > 0.02:
            txt += (f"{pct(nd_share, 0)} of notes have a semantic near-duplicate (cos > {NEAR_DUP}), "
                    f"{sim['near_duplicate_pairs_same_archetype']} of {sim['synthetic_near_duplicate_pairs']} pairs inside one archetype"
                    + (f", but their lexical (TF-IDF) similarity is only {lex.get('median', float('nan')):.2f} at the median — same story, different "
                       "text, not copies. " if lex else ". "))
        else:
            txt += "Almost none are near-duplicates. "
        txt += ("This is the intended design (variety comes from changing scenario attributes, not from shuffling sentences); its cost is that a "
                "random note-level split would leak archetypes, which is why splits are archetype-disjoint.")
        interp.append(txt)
    if "skipped" not in cu:
        from consulttrace.eda.leakage import kb_content_overlap
        kb = kb_content_overlap(ctx.d.scen_items)
        shared = {k: v["share"] for k, v in kb.items() if k in ("dev", "test_id", "test_ood_generator", "test_ood_specialty")}
        worst = max(shared.values()) if shared else 0.0
        interp.append(f"{pct(cu['unique_share'], 0)} of critical sentences are unique strings, but realisations of one KB item are close "
                      f"paraphrases (median character similarity {cu['same_kb_item_similarity'].get('median', float('nan')):.2f} vs "
                      f"{cu['different_kb_item_similarity'].get('median', float('nan')):.2f} between different items): a model could memorise item "
                      "wording within an archetype, which is why evaluation archetypes are disjoint from training archetypes; "
                      + ("no evaluation archetype reuses a train item string verbatim." if worst == 0 else
                         f"still, up to {pct(worst, 1)} of an evaluation split's planned items reuse a train KB string verbatim (e.g. "
                         f"{next((v['examples'][0] for v in kb.values() if v['examples']), '')!r}; see Objective 6)."))
    if REAL80 in D and any(g not in (REAL80, REAL_POOL) for g in D):
        gs_ = [g for g in D if g not in (REAL80, REAL_POOL)]
        d2s = np.mean([D[g]["distinct_2"]["mean"] for g in gs_])
        n_arch = sim.get("n_archetypes") if "skipped" not in sim else None
        interp.append(f"Lexical diversity at equal budget: synthetic distinct-2 {d2s:.2f} vs real {D[REAL80]['distinct_2']['mean']:.2f}. "
                      + (("The generators reuse phrasing more than human dictation does" +
                          (f" — partly because the current synthetic sample covers only {n_arch} archetypes while the 80 real notes are 80 "
                           "different cases; re-check when the train split (72 more archetypes) is in." if n_arch and n_arch < 60 else
                           " — a mode-collapse signal: prefer more archetypes/scenario variation over more notes per archetype."))
                         if d2s < D[REAL80]["distinct_2"]["mean"] - 0.02 else "No sign of lexical mode collapse at this scale."))
    sec.interpretation = interp
    sec.learned = ["Diversity comes from the controlled attributes (archetype, items, style), and notes within an archetype are similar but not duplicated."]
    sec.changed = ["Decision: two training generators from different families are mixed in every archetype (balanced), so no archetype is tied to one "
                   "generator's style; a third family (Qwen) is held out for the generator-shift test.",
                   "Decision: lexical near-duplicate notes (TF-IDF cosine ≥ 0.9, Objective 1) would be dropped from training; semantic near-duplicates "
                   "inside one archetype are kept (same scenario family, different text) because the archetype-level split already keeps them on "
                   "one side; repeated boilerplate sentences are kept (realistic) and counted per label in Objective 6."]
    return sec
