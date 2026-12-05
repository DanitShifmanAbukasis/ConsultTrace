"""Objective 3 - Realism: does the synthetic data resemble real consultation notes?

Real reference sets: the 80 annotated MTSamples consults (all splits; descriptive only) and the unlabelled pool of
MTSamples consult-like notes that were NOT selected for annotation (never used for evaluation, so it can safely
guide generator changes). No generator or prompt choice is tuned on the real test notes.
"""
from __future__ import annotations

import collections
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from consulttrace.eda import style as S
from consulttrace.eda.context import REAL80, REAL_POOL, Ctx
from consulttrace.eda.textfeat import SECTION_ORDER
from consulttrace.eda.util import Section, describe, pct, ratio

STYLE_FEATS = ["n_words", "n_statements", "statement_words_mean", "n_headers", "list_item_share", "no_section_share",
               "abbrev_rate", "digit_rate", "markdown", "unrecognized_headers", "first_person_plan_rate"]


def glabel(g: str) -> str:
    return {REAL80: "real · 80 annotated", REAL_POOL: "real · unlabelled pool"}.get(g, S.GENERATOR_SHORT.get(g, g))


_UNITS = re.compile(r"\b(?:mg|mcg|g|g/dl|mg/dl|mmol|mmol/l|meq|ml|units?|kg|mm|cm|bpm|mmhg|ng/ml|ng/l|iu|ml/min)\b")
_TIMING = {"discharge", "after", "weeks", "week", "months", "month", "days", "outpatient", "follow", "clinic", "hospital", "day",
           "tomorrow", "inpatient", "repeat"}
_DOSING = {"daily", "twice", "bid", "tid", "po", "p.o", "dose", "orally", "once"}
_FUNCTION = set(ENGLISH_STOP_WORDS) | {"i", "does", "did", "had", "has", "have", "been", "being"}


def term_families(terms: list) -> "collections.OrderedDict[str, list]":
    fam = collections.OrderedDict([("timing / discharge words", []), ("dosing / lab units", []), ("narrative function words", []),
                                   ("clinical content words", [])])
    for t, _ in terms:
        ws = t.split()
        if any(w in _TIMING for w in ws):
            fam["timing / discharge words"].append(t)
        elif _UNITS.search(t) or any(w in _DOSING for w in ws):
            fam["dosing / lab units"].append(t)
        elif all(w in _FUNCTION for w in ws):
            fam["narrative function words"].append(t)
        else:
            fam["clinical content words"].append(t)
    return fam


def describe_terms(terms: list) -> str:
    """Group the top discriminative n-grams into readable families for the interpretation text."""
    parts = [f"{k} ({', '.join(repr(x) for x in v[:4])})" for k, v in term_families(terms).items() if v]
    return " and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else (parts[0] if parts else "no dominant terms")


# ---- C2ST helpers -------------------------------------------------------------------------------------------------
def _tfidf_lr() -> object:
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True,
                                         token_pattern=r"(?u)\b\w[\w'/.\-]*\w\b|\b\w\b"),
                         LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced"))


def c2st(X, y, groups=None, model_fn=_tfidf_lr, n_splits: int = 5, seed: int = 0) -> dict:
    """Classifier two-sample test: cross-validated AUC of telling real (0) from synthetic (1)."""
    y = np.asarray(y)
    n_min = int(min((y == 0).sum(), (y == 1).sum()))
    if n_min < 5:
        return {"auc": None, "auc_sd": None, "n_real": int((y == 0).sum()), "n_syn": int((y == 1).sum()), "skipped": "fewer than 5 per class"}
    k = min(n_splits, n_min)
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed) if groups is not None else StratifiedKFold(k, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    aucs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, te in cv.split(X if not isinstance(X, list) else np.zeros(len(y)), y, groups):
            m = model_fn()
            Xtr = [X[i] for i in tr] if isinstance(X, list) else X[tr]
            Xte = [X[i] for i in te] if isinstance(X, list) else X[te]
            m.fit(Xtr, y[tr])
            p = m.predict_proba(Xte)[:, 1]
            oof[te] = p
            if len(set(y[te])) == 2:
                aucs.append(roc_auc_score(y[te], p))
    return {"auc": float(roc_auc_score(y, oof)), "auc_fold_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "n_real": int((y == 0).sum()), "n_syn": int((y == 1).sum()), "folds": k}


def top_terms(texts, y, k: int = 12) -> tuple[list, list]:
    m = _tfidf_lr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(texts, y)
    vec, lr = m.steps[0][1], m.steps[1][1]
    names = np.array(vec.get_feature_names_out())
    coef = lr.coef_[0]
    o = np.argsort(coef)
    return [(names[i], float(coef[i])) for i in o[:k]], [(names[i], float(coef[i])) for i in o[::-1][:k]]


# ---- figures ------------------------------------------------------------------------------------------------------
def _box(ax, data, labels, colors, *, horizontal=True, fmt="{:.0f}", points=True):
    pos = np.arange(len(data))[::-1] if horizontal else np.arange(len(data))
    bp = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=pos, vert=not horizontal, widths=0.55,
                    patch_artist=True, showfliers=False, medianprops={"color": "white", "lw": 2})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor(c)
    for k in ("whiskers", "caps"):
        for i, line in enumerate(bp[k]):
            line.set_color(colors[i // 2])
    rng = np.random.default_rng(0)
    for p, d, c in zip(pos, data, colors):
        if points and len(d):
            jit = rng.uniform(-0.18, 0.18, len(d))
            if horizontal:
                ax.scatter(d, p + jit + 0.42, s=6, color=c, alpha=0.35, lw=0)
            else:
                ax.scatter(p + jit + 0.4, d, s=6, color=c, alpha=0.35, lw=0)
        if len(d):
            med = float(np.median(d))
            if horizontal:
                ax.annotate(fmt.format(med), (np.percentile(d, 75), p), xytext=(6, -1), textcoords="offset points", va="center",
                            fontsize=10.5, color=S.DARK)
            else:
                ax.annotate(fmt.format(med), (p, np.percentile(d, 75)), xytext=(0, 4), textcoords="offset points", ha="center",
                            fontsize=10.5, color=S.DARK)
    if horizontal:
        ax.set_yticks(pos, labels)
    else:
        ax.set_xticks(pos, labels)


def _fig_length(ctx: Ctx, groups: list[str], st: dict) -> dict:
    nf = ctx.notes
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    data = [nf.loc[nf["group"] == g, "n_words"].to_numpy() for g in groups]
    _box(a1, data, [f"{glabel(g)}\n(n={len(d)})" for g, d in zip(groups, data)], [S.group_color(g) for g in groups])
    a1.set_xlabel("note length (words); label = median")
    a1.set_title("Note length")
    syn = nf[nf["source"] == "synthetic"]
    gens = ctx.generators()
    buckets = ["short", "medium", "long"]
    if len(syn):
        from consulttrace.gen.scenario import LENGTHS
        w = 0.8 / max(1, len(gens))
        for b_i, b in enumerate(buckets):
            lo, hi = LENGTHS[b]
            a2.add_patch(plt.Rectangle((b_i - 0.45, lo), 0.9, hi - lo, color=S.PANEL_TEAL, zorder=0))
            for k, g in enumerate(gens):
                d = syn.loc[(syn["group"] == g) & (syn["length"] == b), "n_words"].to_numpy()
                if not len(d):
                    continue
                x = b_i + (k - (len(gens) - 1) / 2) * w
                bp = a2.boxplot([d], positions=[x], widths=w * 0.8, patch_artist=True, showfliers=False,
                                medianprops={"color": "white", "lw": 2})
                c = S.generator_color(g)
                bp["boxes"][0].set_facecolor(c)
                bp["boxes"][0].set_edgecolor(c)
                for line in bp["whiskers"] + bp["caps"]:
                    line.set_color(c)
        a2.set_xticks(range(3), [f"{b}\n(target {LENGTHS[b][0]}–{LENGTHS[b][1]})" for b in buckets])
        a2.set_xlim(-0.6, 2.6)
        a2.set_ylabel("words")
        a2.set_title("Synthetic length vs target (shaded)")
        for k, g in enumerate(gens):
            a2.plot([], [], "s", color=S.generator_color(g), label=S.GENERATOR_SHORT.get(g, g))
        a2.legend(loc="upper left")
    else:
        S.no_data(a2)
    real_med = st["length"][REAL80]["median"]
    syn_med = float(syn["n_words"].median()) if len(syn) else float("nan")
    diff = real_med - syn_med
    title = (f"Synthetic notes are shorter than real consults: median {syn_med:.0f} vs {real_med:.0f} words ({pct(diff / real_med, 0)} shorter)"
             if diff > 0 else f"Synthetic notes are as long as real consults (median {syn_med:.0f} vs {real_med:.0f} words)")
    S.titled(fig, title, "Words per note for the annotated real notes, the unlabelled real consult pool and kept synthetic notes; right: "
                         "synthetic length per planned target bucket.")
    return ctx.reg.save(fig, "03_note_length", title, "Note length (words) real vs synthetic, and synthetic length vs the planned target.", "realism")


def _fig_statements(ctx: Ctx, groups: list[str], st: dict) -> dict:
    nf = ctx.notes
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.7), gridspec_kw={"width_ratios": [1, 1.1]})
    data = [nf.loc[nf["group"] == g, "n_statements"].to_numpy() for g in groups]
    _box(a1, data, [glabel(g) for g in groups], [S.group_color(g) for g in groups])
    a1.set_xlabel("statements per note (median labelled)")
    a1.set_title("Statements per note")
    bins = np.arange(0, 61, 2)
    sts = ctx.st
    for g in [REAL80] + ctx.generators():
        sub = sts[(sts["source"] == "real")] if g == REAL80 else sts[(sts["source"] == "synthetic") & (sts["generator"] == g)]
        if not len(sub):
            continue
        a2.hist(sub["n_words"].clip(upper=60), bins=bins, density=True, histtype="step", lw=2.2, color=S.group_color(g),
                label=f"{glabel(g)} (median {sub['n_words'].median():.0f})")
    a2.set_xlabel("statement length (words, clipped at 60)")
    a2.set_ylabel("density")
    a2.legend()
    a2.set_title("Statement length")
    rs, ss = st["statements_per_note"][REAL80]["median"], st["statements_per_note"]["synthetic"]["median"]
    rw, sw = st["statement_words"]["real"]["median"], st["statement_words"]["synthetic"]["median"]
    title = (f"Real notes have more statements ({rs:.0f} vs {ss:.0f} per note) of "
             f"{'similar' if abs(rw - sw) <= 2 else ('shorter' if rw < sw else 'longer')} length ({rw:.0f} vs {sw:.0f} words)")
    S.titled(fig, title, "The classification unit is the statement: real notes contain many more non-critical statements per note.")
    return ctx.reg.save(fig, "03_statements_per_note", title, "Statements per note and statement length (words), real vs synthetic.", "realism")


def _header_stats(ctx: Ctx) -> dict:
    nf = ctx.notes
    real = nf[nf["group"] == REAL80]
    syn = nf[nf["source"] == "synthetic"]
    cr = collections.Counter(h for hs in real["headers"] for h in set(hs))
    cs = collections.Counter(h for hs in syn["headers"] for h in set(hs))
    vr, vs = set(cr), set(cs)
    rst = ctx.real
    occ = rst[rst["section"] != ""]
    cov = float(occ["section"].isin(vs).mean()) if len(occ) and vs else float("nan")
    top_r = [(h, c / max(1, len(real))) for h, c in cr.most_common(15)]
    top_s = [(h, c / max(1, len(syn))) for h, c in cs.most_common(15)]
    return {"real_vocab": len(vr), "synthetic_vocab": len(vs), "jaccard": ratio(len(vr & vs), len(vr | vs)),
            "real_statements_under_shared_header": cov, "top_real": top_r, "top_synthetic": top_s,
            "top15_real_in_synthetic": sum(h in vs for h, _ in top_r), "top15_synthetic_in_real": sum(h in vr for h, _ in top_s)}


def _fig_headers(ctx: Ctx, hs: dict) -> dict:
    nf = ctx.notes
    vocab_syn = {h for hs_ in nf.loc[nf["source"] == "synthetic", "headers"] for h in hs_}
    vocab_real = {h for hs_ in nf.loc[nf["group"] == REAL80, "headers"] for h in hs_}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, key, other_vocab, color, lab in ((axes[0], "top_real", vocab_syn, S.NAVY, "real · 80 annotated"),
                                             (axes[1], "top_synthetic", vocab_real, S.TEAL, "synthetic (kept)")):
        top = hs[key]
        if not top:
            S.no_data(ax)
            continue
        y = np.arange(len(top))
        bars = ax.barh(y, [v for _, v in top], color=[color if h in other_vocab else S.BORDER_TEAL for h, _ in top], height=0.7)
        S.bar_labels(ax, bars, [f"{100 * v:.0f}%" for _, v in top], horizontal=True, fontsize=10)
        ax.set_yticks(y, [h[:34] for h, _ in top], fontsize=10.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax.set_xlabel("share of notes containing the header")
        ax.set_title(f"Top headers · {lab}")
    axes[1].plot([], [], "s", color=S.BORDER_TEAL, label="not used by the other side")
    axes[1].legend(loc="lower right")
    title = (f"{hs['top15_real_in_synthetic']} of the 15 most common real headers also appear in synthetic notes; "
             f"{pct(hs['real_statements_under_shared_header'], 0)} of real statements sit under a header the generators use")
    S.titled(fig, title, f"Section-header vocabulary (Jaccard overlap of all distinct headers = {hs['jaccard']:.2f}; light bars = header absent on the other side).")
    return ctx.reg.save(fig, "03_section_headers", title, "Most frequent section headers in real vs synthetic notes and their overlap.", "realism")


def _fig_abbrev(ctx: Ctx, groups: list[str], st: dict) -> dict:
    nf = ctx.notes
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, col, lab in ((a1, "abbrev_rate", "abbreviation tokens (% of tokens)"), (a2, "digit_rate", "tokens containing a digit (% of tokens)")):
        data = [100 * nf.loc[nf["group"] == g, col].dropna().to_numpy() for g in groups]
        _box(ax, data, [glabel(g) for g in groups], [S.group_color(g) for g in groups], fmt="{:.1f}")
        ax.set_xlabel(lab)
    a1.set_title("Abbreviation rate")
    a2.set_title("Digit rate")
    ra, sa = st["abbrev_rate"][REAL80]["median"], st["abbrev_rate"]["synthetic"]["median"]
    rd, sd = st["digit_rate"][REAL80]["median"], st["digit_rate"]["synthetic"]["median"]
    title = (f"Synthetic notes are denser in numbers ({100 * sd:.1f}% vs {100 * rd:.1f}% of tokens) and "
             f"{'more' if sa > ra else 'less'} abbreviated ({100 * sa:.1f}% vs {100 * ra:.1f}%) than real notes" if sd > rd else
             f"Synthetic notes use {'more' if sa > ra else 'fewer'} abbreviations ({100 * sa:.1f}% vs {100 * ra:.1f}%) and "
             f"{'more' if sd > rd else 'fewer'} digits ({100 * sd:.1f}% vs {100 * rd:.1f}%) than real notes")
    S.titled(fig, title, "Per-note token rates (statements only, headers excluded). Abbreviations = ALL-CAPS acronyms, dotted (p.o., b.i.d.), "
                         "slashed (f/u, s/p) and common clinical shorthand.")
    return ctx.reg.save(fig, "03_abbreviation_digit_rates", title, "Abbreviation and digit token rates per note, real vs synthetic.", "realism")


def _crit_location(ctx: Ctx) -> tuple[pd.DataFrame, dict]:
    st = ctx.st
    rows = {}
    crit = st[st["binary"] == 1]
    rows[REAL80] = crit[crit["source"] == "real"]
    rows["real · dev only"] = crit[(crit["source"] == "real") & (crit["split"] == "real_dev")]
    for g in ctx.generators():
        rows[g] = crit[(crit["source"] == "synthetic") & (crit["generator"] == g)]
    cats = [c for c in SECTION_ORDER]
    tab = pd.DataFrame({k: v["section_cat"].value_counts(normalize=True).reindex(cats).fillna(0) for k, v in rows.items()}).T
    n = {k: len(v) for k, v in rows.items()}
    syn_crit = crit[crit["source"] == "synthetic"]
    syn_plan = float((syn_crit["section_cat"] == "plan / recommendations").mean()) if len(syn_crit) else float("nan")
    return tab, {"n": n, "plan_share": tab["plan / recommendations"].to_dict(), "synthetic_plan_share": syn_plan,
                 "synthetic_non_plan_breakdown": syn_crit.loc[syn_crit["section_cat"] != "plan / recommendations", "section_cat"].value_counts().to_dict(),
                 "real_non_plan_breakdown": rows[REAL80].loc[rows[REAL80]["section_cat"] != "plan / recommendations", "section_cat"].value_counts().to_dict(),
                 "position_median": {k: float(v["position"].median()) if len(v) else None for k, v in rows.items()}}


def _fig_crit_location(ctx: Ctx, tab: pd.DataFrame, info: dict) -> dict:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.35, 1]})
    cat_colors = {"plan / recommendations": S.LABEL_COLORS["CRITICAL"], "impression / assessment": "#73AD9B",
                  "medications / allergies": S.LABEL_COLORS["RULED_OUT"], "HPI / reason / course": S.LABEL_COLORS["INPATIENT_PLAN"],
                  "past / social / family history": S.LABEL_COLORS["HISTORY"], "ROS / exam": S.SLATE,
                  "labs / imaging / data": S.GREY, "no section header": "#E9EEF2", "other section": S.BORDER_TEAL}
    rows = list(tab.index)
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for c in tab.columns:
        v = tab[c].to_numpy()
        if v.sum() == 0:
            continue
        col = cat_colors.get(c, S.GREY)
        a1.barh(y, v, left=left, color=col, label=c, height=0.62, edgecolor="white", lw=0.8)
        for yi, (x, l0) in enumerate(zip(v, left)):
            if x >= 0.08:
                a1.text(l0 + x / 2, y[yi], f"{100 * x:.0f}%", ha="center", va="center", fontsize=10, color=S.text_color_for(col))
        left += v
    a1.set_yticks(y, [f"{glabel(r)} (n={info['n'][r]})" for r in rows])
    a1.set_xlim(0, 1)
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, fontsize=10)
    a1.set_title("Section of CRITICAL statements")
    st = ctx.st
    bins = np.linspace(0, 1, 11)
    for g in [REAL80] + ctx.generators():
        sub = st[(st["binary"] == 1) & ((st["source"] == "real") if g == REAL80 else ((st["source"] == "synthetic") & (st["generator"] == g)))]
        if len(sub):
            a2.hist(sub["position"], bins=bins, density=True, histtype="step", lw=2.2, color=S.group_color(g),
                    label=f"{glabel(g)} (median {sub['position'].median():.2f})")
    a2.set_xlabel("relative position in the note (0 = first statement, 1 = last)")
    a2.set_ylabel("density")
    a2.legend(loc="upper left", fontsize=10)
    a2.set_title("Where in the note")
    rp = info["plan_share"].get(REAL80, float("nan"))
    sp_ = info.get("synthetic_plan_share", float("nan"))
    elsewhere = [c for c in tab.loc[REAL80].drop("plan / recommendations").sort_values(ascending=False).index if tab.loc[REAL80, c] >= 0.02][:3]
    title = (f"{pct(rp, 0)} of real CRITICAL statements sit in a plan/recommendation section vs {pct(sp_, 0)} of synthetic ones; "
             f"the other {pct(1 - rp, 0)} of real positives are mainly in " + ", ".join(elsewhere).replace(" / ", "/"))
    S.titled(fig, title, "Section category and relative position of CRITICAL statements (real: all 80 notes, descriptive; 'dev only' row = "
                         "the part used for decisions).")
    return ctx.reg.save(fig, "03_critical_location", title, "Section and relative position of CRITICAL statements, real vs synthetic.", "realism")


def umap_coords(ctx: Ctx) -> tuple[np.ndarray, str]:
    """2-D projection of all note embeddings (rows aligned with ctx.notes); computed once per run and cached in ctx."""
    if "umap" not in ctx.cache:
        V = ctx.vecs(ctx.notes["note_id"].tolist())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                import umap
                red = umap.UMAP(n_neighbors=15, min_dist=0.15, metric="cosine", random_state=42, n_jobs=1)
                method = "UMAP"
            except Exception:  # pragma: no cover - fallback
                from sklearn.manifold import TSNE
                red = TSNE(n_components=2, metric="cosine", random_state=42, init="pca")
                method = "t-SNE"
            ctx.cache["umap"] = (red.fit_transform(V), method)
    return ctx.cache["umap"]


def _embedding_map(ctx: Ctx) -> tuple[dict | None, dict]:
    if not ctx.note_vecs:
        return None, {"skipped": "embeddings disabled"}
    nf = ctx.notes
    V = ctx.vecs(nf["note_id"].tolist())
    XY, method = umap_coords(ctx)
    src = np.where(nf["source"] == "synthetic", "synthetic", "real")
    k = min(10, len(nf) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(V)
    _, idx = nn.kneighbors(V)
    same = (src[idx[:, 1:]] == src[:, None]).mean(axis=1)
    purity = {"real": float(same[src == "real"].mean()), "synthetic": float(same[src == "synthetic"].mean()) if (src == "synthetic").any() else None}
    is_real80 = (nf["group"] == REAL80).to_numpy()
    real80_syn_nb = float((src[idx[is_real80, 1:]] == "synthetic").mean()) if (src == "synthetic").any() else None
    sims = V[src == "synthetic"] @ V[src == "real"].T if (src == "synthetic").any() else np.zeros((0, 0))
    nearest_real = sims.max(axis=1) if sims.size else np.array([])
    within_syn = V[src == "synthetic"] @ V[src == "synthetic"].T if (src == "synthetic").any() else np.zeros((0, 0))
    if within_syn.size:
        np.fill_diagonal(within_syn, -1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 6.0))
    order = [REAL_POOL, REAL80] + ctx.generators()
    for g in order:
        m = (nf["group"] == g).to_numpy()
        if m.any():
            a1.scatter(XY[m, 0], XY[m, 1], s=34 if g == REAL80 else 16, color=S.group_color(g), alpha=0.9 if g == REAL80 else 0.6,
                       lw=0.6 if g == REAL80 else 0, edgecolor="white", label=f"{glabel(g)} ({m.sum()})", zorder=3 if g == REAL80 else 2)
    a1.legend(loc="best", fontsize=10, markerscale=1.4)
    a1.set_title("Coloured by source / generator")
    specs = ["cardiology", "pulmonology", "neurology", "gastroenterology", "nephrology", "hematology_oncology", "infectious_disease", "psychiatry"]
    spec_colors = dict(zip(specs, [S.LABEL_COLORS["HISTORY"], S.LABEL_COLORS["INPATIENT_PLAN"], S.LABEL_COLORS["DONE_INPATIENT"],
                                   S.LABEL_COLORS["RULED_OUT"], S.TEAL, S.LABEL_COLORS["CRITICAL"], S.NAVY, S.SLATE]))
    m_other = ~nf["specialty"].isin(specs).to_numpy()
    a2.scatter(XY[m_other, 0], XY[m_other, 1], s=10, color=S.BORDER, label="other / pool", zorder=1)
    for sp_ in specs:
        for src_, mk in (("synthetic", "o"), ("real", "^")):
            m = ((nf["specialty"] == sp_) & (np.where(nf["source"] == "synthetic", "synthetic", "real") == src_)).to_numpy()
            if m.any():
                a2.scatter(XY[m, 0], XY[m, 1], s=30 if src_ == "real" else 16, marker=mk, color=spec_colors[sp_], alpha=0.85,
                           lw=0.5 if src_ == "real" else 0, edgecolor=S.NAVY if src_ == "real" else "none",
                           label=sp_.replace("_", " ") if src_ == "synthetic" else None, zorder=3)
    a2.scatter([], [], marker="^", color="white", edgecolor=S.NAVY, label="real note (triangle)")
    a2.legend(loc="best", fontsize=9.5, ncols=2)
    a2.set_title("Coloured by specialty (synthetic = dots, real = triangles)")
    for ax in (a1, a2):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{method} 1")
        ax.set_ylabel(f"{method} 2")
    base_real = float(((src == "real").sum() - 1) / max(1, len(src) - 1))
    title = (f"Real and synthetic notes occupy separate regions: {pct(purity['real'], 0)} of a real note's 10 nearest neighbours are real "
             f"(chance: {pct(base_real, 0)})" if purity["synthetic"] is not None and purity["real"] - base_real > 0.15 else
             f"Real and synthetic notes overlap in embedding space ({pct(purity['real'], 0)} of a real note's neighbours are real; chance {pct(base_real, 0)})")
    S.titled(fig, title, f"{method} of note embeddings (all-mpnet-base-v2, mean of ~180-word chunks). Synthetic notes form tight per-archetype "
                         "clusters; specialty structure exists inside each source, but source (real vs synthetic) is the dominant axis.")
    rec = ctx.reg.save(fig, "03_embedding_map", title, f"{method} map of note embeddings coloured by source/generator and by specialty.", "realism")
    base_syn = float(((src == "synthetic").sum() - 1) / max(1, len(src) - 1)) if (src == "synthetic").any() else None
    return rec, {"method": method, "knn_k": k, "neighbour_purity": purity, "chance_purity": {"real": base_real, "synthetic": base_syn},
                 "real80_neighbours_synthetic_share": real80_syn_nb,
                 "synthetic_to_nearest_real_cosine": describe(nearest_real),
                 "synthetic_nearest_synthetic_cosine": describe(within_syn.max(axis=1)) if within_syn.size else {}}


def _c2st_all(ctx: Ctx) -> dict:
    nf = ctx.notes
    real = nf[nf["group"] == REAL80]
    pool = nf[nf["group"] == REAL_POOL]
    syn = nf[nf["source"] == "synthetic"]
    out = {}
    if len(syn) < 5:
        return {"skipped": "fewer than 5 synthetic notes"}
    texts = real["text"].tolist() + syn["text"].tolist()
    y = np.r_[np.zeros(len(real)), np.ones(len(syn))]
    out["note_tfidf_vs_real80"] = c2st(texts, y)
    texts_p = pool["text"].tolist() + syn["text"].tolist()
    y_p = np.r_[np.zeros(len(pool)), np.ones(len(syn))]
    out["note_tfidf_vs_pool"] = c2st(texts_p, y_p)
    for g in ctx.generators():
        sg = syn[syn["group"] == g]
        out[f"note_tfidf_{g}_vs_real80"] = c2st(real["text"].tolist() + sg["text"].tolist(), np.r_[np.zeros(len(real)), np.ones(len(sg))])
    Xs = np.r_[real[STYLE_FEATS].astype(float).to_numpy(), syn[STYLE_FEATS].astype(float).to_numpy()]
    Xs = np.nan_to_num(Xs)
    out["style_features_vs_real80"] = c2st(Xs, y, model_fn=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")))
    if ctx.note_vecs:
        Ve = ctx.vecs(real["note_id"].tolist() + syn["note_id"].tolist())
        out["note_embedding_vs_real80"] = c2st(Ve, y, model_fn=lambda: LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
    st = ctx.st
    ps = st[st["plan_sec"]]
    pr, psy = ps[ps["source"] == "real"], ps[ps["source"] == "synthetic"]
    if len(psy) >= 20:
        out["plan_statements_tfidf_vs_real80"] = c2st(pr["text"].tolist() + psy["text"].tolist(), np.r_[np.zeros(len(pr)), np.ones(len(psy))],
                                                      groups=np.r_[pr["note_id"].to_numpy(), psy["note_id"].to_numpy()])
        crit = st[st["binary"] == 1]
        cr, cs = crit[crit["source"] == "real"], crit[crit["source"] == "synthetic"]
        out["critical_statements_tfidf_vs_real80"] = c2st(cr["text"].tolist() + cs["text"].tolist(), np.r_[np.zeros(len(cr)), np.ones(len(cs))],
                                                          groups=np.r_[cr["note_id"].to_numpy(), cs["note_id"].to_numpy()])
    neg, pos = top_terms(texts, y, 12)
    out["top_real_terms"], out["top_synthetic_terms"] = neg, pos
    if len(psy) >= 20:
        pn, pp = top_terms(pr["text"].tolist() + psy["text"].tolist(), np.r_[np.zeros(len(pr)), np.ones(len(psy))], 10)
        out["top_real_plan_terms"], out["top_synthetic_plan_terms"] = pn, pp
    return out


def _fig_c2st(ctx: Ctx, c: dict) -> dict | None:
    if "skipped" in c:
        return None
    rows = [("notes · TF-IDF · all synthetic vs real-80", "note_tfidf_vs_real80"),
            ("notes · TF-IDF · all synthetic vs unlabelled real pool", "note_tfidf_vs_pool")]
    rows += [(f"notes · TF-IDF · {S.GENERATOR_SHORT.get(g, g)} vs real-80", f"note_tfidf_{g}_vs_real80") for g in ctx.generators()]
    rows += [("notes · embedding (mpnet) vs real-80", "note_embedding_vs_real80"),
             ("notes · 11 style features only vs real-80", "style_features_vs_real80"),
             ("plan-section statements · TF-IDF", "plan_statements_tfidf_vs_real80"),
             ("CRITICAL statements · TF-IDF", "critical_statements_tfidf_vs_real80")]
    rows = [(lab, k) for lab, k in rows if k in c and c[k].get("auc") is not None]
    fig, (a1, ax_r, ax_s) = plt.subplots(1, 3, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1.55, 0.55, 0.55]})
    y = np.arange(len(rows))[::-1]
    aucs = [c[k]["auc"] for _, k in rows]
    sds = [c[k].get("auc_sd") or 0 for _, k in rows]
    cols = [S.TEAL if "TF-IDF" in lab or "embedding" in lab else S.SLATE for lab, _ in rows]
    a1.barh(y, aucs, xerr=sds, color=cols, height=0.62, error_kw={"ecolor": S.DARK, "lw": 1, "capsize": 3})
    for yi, (a_, (lab, k)) in zip(y, zip(aucs, rows)):
        a1.text(1.035, yi, f"{a_:.3f}  (n={c[k]['n_real']}/{c[k]['n_syn']})", va="center", fontsize=10.5, color=S.DARK)
    a1.axvline(0.5, color=S.GREY, ls="--", lw=1)
    a1.text(0.505, y.min() - 0.55, "chance", ha="left", va="center", fontsize=10, color=S.GREY)
    a1.set_yticks(y, [lab for lab, _ in rows], fontsize=10.5)
    a1.set_xlim(0.4, 1.3)
    a1.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a1.set_xlabel("5-fold cross-validated ROC AUC (real vs synthetic)   [n = real/synthetic]")
    a1.set_title("How easily can a classifier tell them apart?")
    for ax, (key, color, ttl) in zip((ax_r, ax_s), (("top_real_terms", S.NAVY, "real-indicative"),
                                                    ("top_synthetic_terms", S.TEAL, "synthetic-indicative"))):
        terms = c.get(key, [])
        yy = np.arange(len(terms))[::-1]
        ax.barh(yy, [abs(v) for _, v in terms], color=color, height=0.65)
        ax.set_yticks(yy, [t[:22] for t, _ in terms], fontsize=10.5)
        ax.set_xticks([])
        ax.set_title(ttl, fontsize=11.5)
        ax.spines["bottom"].set_visible(False)
    main = c["note_tfidf_vs_real80"]["auc"]
    style_auc = c.get("style_features_vs_real80", {}).get("auc")
    plan_auc = c.get("plan_statements_tfidf_vs_real80", {}).get("auc")
    if main >= 0.9:
        title = f"Synthetic notes are easily distinguishable from real ones (C2ST AUC {main:.2f})"
        if plan_auc is not None:
            title += f"; even single plan statements are separable (AUC {plan_auc:.2f})"
    elif main >= 0.7:
        title = f"Synthetic notes are partly distinguishable from real ones (C2ST AUC {main:.2f})"
    else:
        title = f"Synthetic notes are hard to tell from real ones (C2ST AUC {main:.2f})"
    sub = ("Classifier two-sample test: TF-IDF/embedding + logistic regression, stratified (statement level: note-grouped) 5-fold CV. "
           "AUC 0.5 = indistinguishable. Right: strongest n-grams of the note-level model.")
    if style_auc is not None:
        sub += f" Style features alone reach AUC {style_auc:.2f}."
    S.titled(fig, title, sub)
    return ctx.reg.save(fig, "03_c2st_realism", title,
                        "Classifier two-sample test (real vs synthetic) at note and statement level, with the most discriminative n-grams.",
                        "realism")


def run(ctx: Ctx) -> Section:
    sec = Section("realism", 3, "Realism", "Does the synthetic data look like real consultation notes?")
    nf = ctx.notes
    groups = [g for g in ctx.groups(pool=True) if (nf["group"] == g).any()]
    st: dict = {"groups": {g: int((nf["group"] == g).sum()) for g in groups}}
    syn = nf[nf["source"] == "synthetic"]
    for col, key in (("n_words", "length"), ("n_statements", "statements_per_note"), ("abbrev_rate", "abbrev_rate"),
                     ("digit_rate", "digit_rate"), ("no_section_share", "no_section_share"), ("n_headers", "headers_per_note")):
        st[key] = {g: describe(nf.loc[nf["group"] == g, col]) for g in groups}
        st[key]["synthetic"] = describe(syn[col])
        st[key]["real_dev"] = describe(nf.loc[(nf["group"] == REAL80) & (nf["split"] == "real_dev"), col])
    sw = ctx.st
    st["statement_words"] = {"real": describe(sw.loc[sw["source"] == "real", "n_words"]), "synthetic": describe(sw.loc[sw["source"] == "synthetic", "n_words"]),
                             "real_plan": describe(sw.loc[(sw["source"] == "real") & sw["plan_sec"], "n_words"]),
                             "synthetic_plan": describe(sw.loc[(sw["source"] == "synthetic") & sw["plan_sec"], "n_words"])}
    if len(syn):
        ks = ks_2samp(nf.loc[nf["group"] == REAL80, "n_words"], syn["n_words"])
        st["length_ks"] = {"statistic": float(ks.statistic), "pvalue": float(ks.pvalue)}
        st["length_in_target_share"] = {g: float(ctx.d.notes.loc[ctx.d.notes["kept"] & (ctx.d.notes["generator"] == g), "length_in_target"].mean())
                                        for g in ctx.generators()}
    figs = [_fig_length(ctx, groups, st), _fig_statements(ctx, groups, st)]
    hs = _header_stats(ctx)
    st["headers"] = hs
    figs.append(_fig_headers(ctx, hs))
    figs.append(_fig_abbrev(ctx, groups, st))
    tab, info = _crit_location(ctx)
    st["critical_location"] = {"section_share": tab.to_dict(orient="index"), **info}
    figs.append(_fig_crit_location(ctx, tab, info))
    rec, emb = _embedding_map(ctx)
    st["embedding"] = emb
    if rec:
        figs.append(rec)
    c = _c2st_all(ctx)
    st["c2st"] = c
    f = _fig_c2st(ctx, c)
    if f:
        figs.append(f)
    ctx.stats["realism"] = st
    sec.figures = figs

    L, R = st["length"], REAL80
    sec.checked = [
        "Note length, statements per note and statement length (words) for real vs synthetic notes, and synthetic length vs the planned target.",
        "Section-header vocabulary (top headers, Jaccard overlap); abbreviation and digit token rates.",
        "Where CRITICAL statements sit (section category, relative position) in real vs synthetic notes.",
        "Embedding map (UMAP of mpnet note embeddings) and nearest-neighbour source purity.",
        "Classifier two-sample tests (C2ST): TF-IDF + logistic regression, 5-fold CV AUC, at note level, for plan-section statements and for CRITICAL "
        "statements; a style-features-only variant; the same test against the unlabelled real pool.",
        f"Reference sets: the {st['groups'].get(REAL80, 0)} annotated real notes (all splits — descriptive only) and "
        f"{st['groups'].get(REAL_POOL, 0)} unlabelled MTSamples consults outside the "
        "annotated set; no generator/prompt decision is tuned on the real test notes.",
    ]
    res = []
    if len(syn):
        res.append(f"Length: real median {L[R]['median']:.0f} words (IQR {L[R]['q1']:.0f}–{L[R]['q3']:.0f}), unlabelled pool "
                   f"{L.get(REAL_POOL, {}).get('median', float('nan')):.0f}; synthetic {L['synthetic']['median']:.0f} "
                   f"(IQR {L['synthetic']['q1']:.0f}–{L['synthetic']['q3']:.0f}); per generator: "
                   + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} {L[g]['median']:.0f}" for g in ctx.generators()) + ".")
        res.append(f"Statements per note: real {st['statements_per_note'][R]['median']:.0f} vs synthetic {st['statements_per_note']['synthetic']['median']:.0f}; "
                   f"statement length real {st['statement_words']['real']['median']:.0f} vs synthetic {st['statement_words']['synthetic']['median']:.0f} words "
                   f"(plan-section statements: {st['statement_words']['real_plan'].get('median', float('nan')):.0f} vs "
                   f"{st['statement_words']['synthetic_plan'].get('median', float('nan')):.0f}).")
        res.append(f"Headers: {hs['top15_real_in_synthetic']}/15 top real headers occur in synthetic notes; Jaccard {hs['jaccard']:.2f}; "
                   f"{pct(hs['real_statements_under_shared_header'], 0)} of real statements are under a header the generators also use.")
        res.append(f"Abbreviation rate (median): real {pct(st['abbrev_rate'][R]['median'])} vs synthetic {pct(st['abbrev_rate']['synthetic']['median'])}; "
                   f"digit rate real {pct(st['digit_rate'][R]['median'])} vs synthetic {pct(st['digit_rate']['synthetic']['median'])}.")
        ps = info["plan_share"]
        res.append(f"CRITICAL statements in a plan/recommendation section: real {pct(ps.get(R))} (dev only {pct(ps.get('real · dev only'))}); "
                   + ", ".join(f"{S.GENERATOR_SHORT.get(g, g)} {pct(ps.get(g))}" for g in ctx.generators()) + ".")
        if emb.get("neighbour_purity"):
            res.append(f"Embedding neighbours: {pct(emb['neighbour_purity']['real'], 0)} of a real note's 10 nearest neighbours are real; "
                       f"{pct(emb['neighbour_purity']['synthetic'], 0)} of a synthetic note's are synthetic; median cosine of a synthetic note "
                       f"to its nearest real note {emb['synthetic_to_nearest_real_cosine'].get('median', float('nan')):.2f}.")
        if "note_tfidf_vs_real80" in c:
            res.append("C2ST AUC: notes vs real-80 " + f"{c['note_tfidf_vs_real80']['auc']:.3f}, vs unlabelled pool {c['note_tfidf_vs_pool']['auc']:.3f}"
                       + (f", style features only {c['style_features_vs_real80']['auc']:.3f}" if c.get("style_features_vs_real80", {}).get("auc") else "")
                       + (f", plan statements {c['plan_statements_tfidf_vs_real80']['auc']:.3f}" if c.get("plan_statements_tfidf_vs_real80", {}).get("auc") else "")
                       + (f", CRITICAL statements {c['critical_statements_tfidf_vs_real80']['auc']:.3f}" if c.get("critical_statements_tfidf_vs_real80", {}).get("auc") else "") + ".")
            res.append("Most real-indicative n-grams: " + ", ".join(f"'{t}'" for t, _ in c["top_real_terms"][:8]) +
                       "; most synthetic-indicative: " + ", ".join(f"'{t}'" for t, _ in c["top_synthetic_terms"][:8]) + ".")
    sec.results = res
    interp = []
    if len(syn):
        diff = L[R]["median"] - L["synthetic"]["median"]
        dstat = st["statements_per_note"][R]["median"] - st["statements_per_note"]["synthetic"]["median"]
        interp.append(f"Synthetic notes are {abs(diff):.0f} words {'shorter' if diff > 0 else 'longer'} than the real annotated consults at the median "
                      f"and have {abs(dstat):.0f} {'fewer' if dstat > 0 else 'more'} statements; the generators compress the long ROS / exam / "
                      "medication-list sections of real notes. Consequence: a model trained on synthetic notes sees far fewer non-critical "
                      "statements per note than it will at test time, so the real-data false-positive load will be higher than on synthetic dev.")
        rp, sp_ = info["plan_share"].get(R, float("nan")), info.get("synthetic_plan_share", float("nan"))
        rnb = sorted(info["real_non_plan_breakdown"].items(), key=lambda x: -x[1])
        snb = sorted(info["synthetic_non_plan_breakdown"].items(), key=lambda x: -x[1])
        txt = (f"Both datasets put most positives in a plan/recommendation section (real {pct(rp, 0)}, synthetic {pct(sp_, 0)}). "
               if abs(rp - sp_) < 0.08 else
               f"Positives sit in a plan/recommendation section in {pct(rp, 0)} of real vs {pct(sp_, 0)} of synthetic cases. ")
        if rnb:
            txt += ("Real positives outside the plan are mostly in " + ", ".join(f"{k} ({v})" for k, v in rnb[:2]) +
                    " — e.g. a drug newly started this admission listed under current medications (adjudication rule A1). ")
        if snb:
            seg_unparsed = ctx.stats.get("sanity", {}).get("section_defect", {}).get("cause_unparsed_headers", True)
            txt += ("Synthetic positives outside the plan come from " + ", ".join(f"{k} ({v})" for k, v in snb[:2]) +
                    ": the planned 'critical item in the impression' placement"
                    + (" and headers the segmenter misses. " if seg_unparsed else " and sentences written before the first header. "))
        txt += "So 'section = plan' is informative in both datasets but is not sufficient: a section-only classifier would miss every off-plan positive."
        interp.append(txt)
        if "note_tfidf_vs_real80" in c:
            auc = c["note_tfidf_vs_real80"]["auc"]
            word = "trivially separable" if auc >= 0.95 else ("clearly separable" if auc >= 0.8 else "only weakly separable")
            fr, fs = term_families(c["top_real_terms"]), term_families(c["top_synthetic_terms"])
            pattern = (len(fr["narrative function words"]) >= len(c["top_real_terms"]) / 2 and
                       len(fs["timing / discharge words"]) + len(fs["dosing / lab units"]) >= len(c["top_synthetic_terms"]) / 2)
            interp.append(f"The note-level C2ST AUC of {auc:.2f} means real and synthetic notes are {word}. The discriminative n-grams explain why. "
                          f"Real-indicative: {describe_terms(c['top_real_terms'])}. Synthetic-indicative: {describe_terms(c['top_synthetic_terms'])}. "
                          + ("Real dictation is narrative; the generators write dense, dose- and timing-explicit text. " if pattern else "")
                          + "This is expected for LLM-written text and does not by itself invalidate the labels, but it rules out using synthetic "
                          "test scores as a proxy for real performance.")
        if c.get("note_tfidf_vs_pool", {}).get("auc") is not None:
            interp.append(f"Against the unlabelled real pool the AUC is {c['note_tfidf_vs_pool']['auc']:.2f}, so the gap is a property of the generators, "
                          "not of the 80 selected notes — later generator changes can be measured against the pool without touching the real test set.")
        if emb.get("neighbour_purity", {}).get("synthetic") is not None:
            interp.append(f"In embedding space {pct(emb['neighbour_purity']['synthetic'], 0)} of a synthetic note's neighbours are synthetic (chance "
                          f"{pct(emb['chance_purity']['synthetic'], 0)}) and synthetic notes form tight per-archetype clusters — the variability "
                          "objective quantifies this.")
    sec.interpretation = interp
    learned = []
    if len(syn):
        learned.append(f"Synthetic notes are {pct(abs(L[R]['median'] - L['synthetic']['median']) / L[R]['median'], 0)} "
                       f"{'shorter' if L[R]['median'] > L['synthetic']['median'] else 'longer'} with "
                       f"{st['statements_per_note']['synthetic']['median']:.0f} vs {st['statements_per_note'][R]['median']:.0f} statements per note, "
                       f"{'denser' if st['digit_rate']['synthetic']['median'] > st['digit_rate'][R]['median'] else 'sparser'} in numbers, and "
                       + ("easily distinguishable from real notes (C2ST)." if c.get("note_tfidf_vs_real80", {}).get("auc", 0) >= 0.8 else
                          "hard to distinguish from real notes (C2ST)."))
    sec.learned = learned
    sec.changed = ["Decision: every model is evaluated on the real dev/test notes; synthetic test sets are reported only as in-distribution "
                   "and generator-shift checks, never as the headline result.",
                   "Decision: models get the section name and ±2 neighbouring statements as context but must not rely on section alone; "
                   "the shortcut probes in Objective 6 and the real-dev slices in Objective 8 check this.",
                   "Follow-up (generation v2, only if time allows): raise the length targets and require ROS / exam / medication-list sections so the "
                   "per-note negative load approaches real notes; measure the effect with the pool-based C2ST, not the test set."]
    return sec
