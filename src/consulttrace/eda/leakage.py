"""Objective 6 - Leakage and shortcuts: can a model cheat?

Shortcut probes are trained on the synthetic train split and evaluated on synthetic dev and on real dev only.
Until the train split exists, they fall back to archetype-grouped cross-validation inside synthetic dev (flagged
'provisional'). No test split is used to fit or select anything.
"""
from __future__ import annotations

import collections
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder

from consulttrace.eda import style as S
from consulttrace.eda import textfeat as tf
from consulttrace.eda.context import Ctx
from consulttrace.eda.data import SPLIT_ORDER
from consulttrace.eda.util import Section, pct

CUE_COLS = [f"cue:{k}" for k in tf.CUES]
PROBES = {
    "section only": lambda: ColumnTransformer([("s", OneHotEncoder(handle_unknown="ignore"), ["section_cat"])]),
    "position only": lambda: ColumnTransformer([("p", KBinsDiscretizer(n_bins=10, encode="onehot", strategy="uniform"), ["position"])]),
    "length only": lambda: ColumnTransformer([("l", KBinsDiscretizer(n_bins=8, encode="onehot", strategy="quantile", subsample=None), ["n_words"])]),
    "list-item flag only": lambda: ColumnTransformer([("i", "passthrough", ["is_list_item_f"])]),
    "explicit cue words only": lambda: ColumnTransformer([("c", "passthrough", [c + "_f" for c in CUE_COLS])]),
    "all non-lexical cues": lambda: ColumnTransformer([
        ("s", OneHotEncoder(handle_unknown="ignore"), ["section_cat"]),
        ("p", KBinsDiscretizer(n_bins=10, encode="onehot", strategy="uniform"), ["position"]),
        ("l", KBinsDiscretizer(n_bins=8, encode="onehot", strategy="quantile", subsample=None), ["n_words"]),
        ("i", "passthrough", ["is_list_item_f"]), ("c", "passthrough", [c + "_f" for c in CUE_COLS])]),
    "statement words (TF-IDF)": lambda: ColumnTransformer([("t", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text")]),
}


# ---- split overlap --------------------------------------------------------------------------------------------------
def kb_content_overlap(scen_items: pd.DataFrame) -> dict:
    """Share of planned items in each evaluation split whose exact KB content string also occurs in train."""
    train = set(scen_items.loc[scen_items["split"] == "train", "content"].str.lower())
    out = {}
    for sp in [s for s in SPLIT_ORDER if s != "train"]:
        it = scen_items[scen_items["split"] == sp]
        if it.empty:
            continue
        shared = it["content"].str.lower().isin(train)
        out[sp] = {"items": int(len(it)), "shared_with_train": int(shared.sum()), "share": float(shared.mean()),
                   "critical_shared": int(shared[it["label"] == "CRITICAL"].sum()),
                   "examples": it.loc[shared, "content"].drop_duplicates().head(5).tolist()}
    return out


def _split_overlaps(ctx: Ctx) -> dict:
    d = ctx.d
    sc = d.scen
    out = {"scenario_ids_unique": bool(sc["scenario_id"].is_unique), "scenario_hashes_unique": bool(sc["scenario_hash"].is_unique)}
    arch = {s: set(sc.loc[sc["split"] == s, "archetype_id"]) for s in SPLIT_ORDER}
    out["archetype_overlaps"] = {f"{a}|{b}": len(arch[a] & arch[b]) for i, a in enumerate(SPLIT_ORDER) for b in SPLIT_ORDER[i + 1:]}
    out["kb_content_overlap_with_train"] = kb_content_overlap(d.scen_items)
    rn = d.real_notes
    out["real_dev_test_note_overlap"] = len(set(rn.loc[rn["split"] == "real_dev", "id"]) & set(rn.loc[rn["split"] == "real_test", "id"]))
    out["real_dev_test_text_overlap"] = len(set(rn.loc[rn["split"] == "real_dev", "text"]) & set(rn.loc[rn["split"] == "real_test", "text"]))
    return out


# ---- shared statements -----------------------------------------------------------------------------------------------
def _near_dup_share(ref_texts: list[str], ev_texts: list[str], thr: float = 0.9) -> np.ndarray:
    if not ref_texts or not ev_texts:
        return np.zeros(len(ev_texts), dtype=bool)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.3, sublinear_tf=True, stop_words="english").fit(ref_texts + ev_texts)
    R, E = vec.transform(ref_texts), vec.transform(ev_texts)
    best = np.zeros(len(ev_texts))
    for s in range(0, len(ev_texts), 500):
        best[s:s + 500] = (E[s:s + 500] @ R.T).max(axis=1).toarray().ravel()
    return best >= thr


def _pair_overlap(ref: pd.DataFrame, ev: pd.DataFrame) -> dict:
    refset = set(ref["norm_text"])
    exact = ev["norm_text"].isin(refset).to_numpy()
    long_ = (ev["n_words"] >= 6).to_numpy()
    cand = long_ & ~exact
    near = np.zeros(len(ev), dtype=bool)
    if cand.any():
        rl = ref.loc[ref["n_words"] >= 6, "norm_text"].drop_duplicates().tolist()
        near[cand] = _near_dup_share(rl, ev.loc[cand, "norm_text"].tolist())
    crit = (ev["binary"] == 1).to_numpy()
    top = collections.Counter(ev.loc[exact, "norm_text"]).most_common(12)
    return {"n_eval": int(len(ev)), "exact_share": float(exact.mean()) if len(ev) else None,
            "exact_share_critical": float(exact[crit].mean()) if crit.any() else None,
            "exact_share_noncritical": float(exact[~crit].mean()) if (~crit).any() else None,
            "exact_critical_n": int(exact[crit].sum()), "near_dup_share_long": float(near[long_].mean()) if long_.any() else None,
            "near_dup_share_critical": float(near[crit].mean()) if crit.any() else None,
            "exact_or_near_share_long": float((exact | near)[long_].mean()) if long_.any() else None,
            "top_shared": [(t, int(c)) for t, c in top],
            "critical_examples": ev.loc[exact & crit, "text"].head(5).tolist()}


def _shared_statements(ctx: Ctx) -> dict:
    syn = ctx.syn
    have = [s for s in SPLIT_ORDER if (syn["split"] == s).any()]
    pairs = []
    if "train" in have:
        pairs += [("train", s) for s in have if s != "train"]
    if "dev" in have:
        pairs += [("dev", s) for s in have if s.startswith("test")]
    out = {f"{a}->{b}": _pair_overlap(syn[syn["split"] == a], syn[syn["split"] == b]) for a, b in pairs}
    if len(syn):
        out["synthetic->real"] = _pair_overlap(syn, ctx.real)
    return out


def _shared_critical_rows(ctx: Ctx) -> pd.DataFrame:
    """Every CRITICAL statement of an evaluation split whose normalised text also occurs in train (exact match)."""
    syn = ctx.syn
    tr = set(syn.loc[syn["split"] == "train", "norm_text"])
    ev = syn[(syn["split"] != "train") & (syn["binary"] == 1) & syn["norm_text"].isin(tr)]
    out = ev.assign(pair="train->" + ev["split"])[["pair", "split", "statement_id", "note_id", "text", "norm_text"]]
    return out.sort_values(["split", "statement_id"]).reset_index(drop=True)


def _shared_decision(st: dict) -> str:
    sc = st.get("shared_critical_statements", {})
    if not sc.get("n"):
        return ("Decision: shared boilerplate is not removed (it is realistic), and leakage counts are reported per label: no CRITICAL text "
                "crosses from train to an evaluation split.")
    bp = ", ".join(f"{S.split_name(k.split('->')[1])} {v}" for k, v in sc["by_pair"].items())
    return (f"Decision: shared boilerplate is not removed (it is realistic). {sc['n']} CRITICAL statements of evaluation splits ({bp}; "
            f"{sc['n_distinct_texts']} distinct texts) also occur verbatim in train — generic follow-up wording that different archetypes share; "
            f"they are listed in {sc['table']} so synthetic-test recall can be reported with and without them.")


def _split_disp(s: str) -> str:
    return {"synthetic": "synthetic", "real": "real"}.get(s, S.split_name(s))


def _pair_name(k: str) -> str:
    a, b = k.split("->")
    return f"{_split_disp(a)} → {_split_disp(b)}"


def _fig_shared(ctx: Ctx, sh: dict) -> dict | None:
    keys = [k for k in sh if sh[k]["n_eval"]]
    if not keys:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(keys))[::-1]
    h = 0.26
    vals = [("non-critical, exact", "exact_share_noncritical", S.LABEL_COLORS["OTHER"]),
            ("CRITICAL, exact", "exact_share_critical", S.LABEL_COLORS["CRITICAL"]),
            ("≥6 words, exact or near (cos ≥ 0.9)", "exact_or_near_share_long", S.TEAL)]
    for j, (lab, key, col) in enumerate(vals):
        v = [sh[k][key] if sh[k][key] is not None else 0 for k in keys]
        bars = a1.barh(y + (1 - j) * h, v, h * 0.92, color=col, label=lab)
        S.bar_labels(a1, bars, [f"{100 * x:.1f}%" for x in v], horizontal=True, fontsize=10)
    a1.set_yticks(y, [_pair_name(k) + f"\n(n={sh[k]['n_eval']:,})" for k in keys])
    a1.set_xlim(0, max(0.05, max(max((sh[k][key] or 0) for k in keys) for _, key, _ in vals)) * 1.35)
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    a1.set_xlabel("share of evaluation-split statements also found in the reference split")
    a1.legend(loc="lower right", fontsize=10)
    a1.set_title("Statement overlap (reference → evaluation)")
    main = next((k for k in keys if k.startswith("train->")), next((k for k in keys if k != "synthetic->real"), keys[0]))
    top = sh[main]["top_shared"][:12]
    if top:
        yy = np.arange(len(top))[::-1]
        a2.barh(yy, [c for _, c in top], color=S.BORDER_TEAL, height=0.7)
        for yi, (t, c) in zip(yy, top):
            a2.text(0.3, yi, (t[:70] + "…") if len(t) > 70 else t, va="center", fontsize=10, color=S.NAVY)
        a2.set_yticks([])
        a2.set_xlabel(f"occurrences in {_split_disp(main.split('->')[1])}")
        a2.set_title(f"Most frequent shared statements ({_pair_name(main)})")
    else:
        S.no_data(a2, "no shared statements")
    m = sh[main]
    crit_part = "none of them is CRITICAL" if m["exact_critical_n"] == 0 else f"{m['exact_critical_n']} of them are CRITICAL"
    if (m["exact_share_critical"] or 0) > 0.05:
        title = (f"Possible leakage: {pct(m['exact_share'], 1)} of {_split_disp(main.split('->')[1])} statements, including {pct(m['exact_share_critical'], 0)} of "
                 f"CRITICAL ones, also occur verbatim in {_split_disp(main.split('->')[0])}")
    else:
        title = (f"{pct(m['exact_share'], 1)} of {_split_disp(main.split('->')[1])} statements also occur verbatim in {_split_disp(main.split('->')[0])}, "
                 f"almost all boilerplate; {crit_part}")
    S.titled(fig, title, "Exact matches after normalisation (case, list markers, trailing punctuation); near-duplicates by TF-IDF cosine for statements ≥ 6 words.")
    return ctx.reg.save(fig, "06_shared_statements", title, "Statements shared verbatim or near-verbatim between splits (and synthetic → real), with the top boilerplate.",
                        "leakage")


# ---- shortcut probes ---------------------------------------------------------------------------------------------------
def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_list_item_f"] = df["is_list_item"].astype(float)
    for c in CUE_COLS:
        df[c + "_f"] = df[c].astype(float)
    df["position"] = df["position"].astype(float)
    df["n_words"] = df["n_words"].astype(float)
    return df


def _best_threshold(y, p) -> float:
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f[:-1])]) if len(th) else 0.5


def _fit_eval(name: str, tr: pd.DataFrame, evs: dict, groups=None) -> dict:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if groups is None:
            m = make_pipeline(PROBES[name](), LogisticRegression(max_iter=3000, class_weight="balanced"))
            m.fit(tr, tr["binary"])
            thr = _best_threshold(tr["binary"], m.predict_proba(tr)[:, 1])
            for k, ev in evs.items():
                if ev["binary"].nunique() < 2:
                    continue
                p = m.predict_proba(ev)[:, 1]
                out[k] = {"auc": float(roc_auc_score(ev["binary"], p)), "f1": float(f1_score(ev["binary"], p >= thr)), "n": int(len(ev)),
                          "n_pos": int(ev["binary"].sum())}
        else:
            n_splits = int(min(5, len(set(groups))))
            oof = np.zeros(len(tr))
            for a, b in GroupKFold(n_splits).split(tr, tr["binary"], groups):
                m = make_pipeline(PROBES[name](), LogisticRegression(max_iter=3000, class_weight="balanced"))
                m.fit(tr.iloc[a], tr["binary"].iloc[a])
                oof[b] = m.predict_proba(tr.iloc[b])[:, 1]
            thr = _best_threshold(tr["binary"], oof)
            out["synthetic dev"] = {"auc": float(roc_auc_score(tr["binary"], oof)), "f1": float(f1_score(tr["binary"], oof >= thr)),
                                    "n": int(len(tr)), "n_pos": int(tr["binary"].sum()), "note": "archetype-grouped CV within dev (threshold tuned on OOF)"}
            m = make_pipeline(PROBES[name](), LogisticRegression(max_iter=3000, class_weight="balanced"))
            m.fit(tr, tr["binary"])
            for k, ev in evs.items():
                if k == "synthetic dev" or ev["binary"].nunique() < 2:
                    continue
                p = m.predict_proba(ev)[:, 1]
                out[k] = {"auc": float(roc_auc_score(ev["binary"], p)), "f1": float(f1_score(ev["binary"], p >= thr)), "n": int(len(ev)),
                          "n_pos": int(ev["binary"].sum())}
    return out


def _probes(ctx: Ctx) -> dict:
    syn, real = _prep(ctx.syn), _prep(ctx.real)
    dev = syn[syn["split"] == "dev"]
    rdev = real[real["split"] == "real_dev"]
    if dev.empty or dev["binary"].nunique() < 2:
        return {"skipped": "no synthetic dev statements yet"}
    if ctx.flags["train_available"]:
        tr = syn[syn["split"] == "train"]
        mode, groups = "trained on synthetic train, evaluated on synthetic dev and real dev", None
        evs = {"synthetic dev": dev, "real dev": rdev}
    else:
        tr = dev
        mode, groups = ("PROVISIONAL: train split not generated yet — archetype-grouped CV inside synthetic dev; real dev scored by a "
                        "model fitted on all synthetic dev"), dev["archetype_id"].to_numpy()
        evs = {"synthetic dev": dev, "real dev": rdev}
    res = {name: _fit_eval(name, tr, evs, groups) for name in PROBES}
    return {"mode": mode, "provisional": not ctx.flags["train_available"], "n_train": int(len(tr)), "results": res,
            "base_rate": {"synthetic dev": float(dev["binary"].mean()), "real dev": float(rdev["binary"].mean())}}


def _fig_probes(ctx: Ctx, pr: dict) -> dict | None:
    if "skipped" in pr:
        return None
    names = list(PROBES)
    sets = ["synthetic dev", "real dev"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, metric, ttl in ((a1, "auc", "ROC AUC"), (a2, "f1", "F1 (threshold fixed on training data)")):
        for j, (sname, col) in enumerate(zip(sets, (S.TEAL, S.NAVY))):
            v = [pr["results"][n].get(sname, {}).get(metric, np.nan) for n in names]
            bars = ax.barh(y + (0.5 - j) * 0.38, v, 0.36, color=col, label=sname)
            S.bar_labels(ax, bars, [f"{x:.2f}" if np.isfinite(x) else "" for x in v], horizontal=True, fontsize=10)
        if metric == "auc":
            ax.axvline(0.5, color=S.GREY, ls="--", lw=1)
        ax.set_xlim(0, 1.12)
        ax.set_title(ttl)
    a1.set_yticks(y, names)
    a2.legend(loc="center right", fontsize=10.5)
    r = pr["results"]
    sec_s = r["section only"].get("synthetic dev", {}).get("auc", np.nan)
    sec_r = r["section only"].get("real dev", {}).get("auc", np.nan)
    li_s = r["list-item flag only"].get("synthetic dev", {}).get("auc", np.nan)
    li_r = r["list-item flag only"].get("real dev", {}).get("auc", np.nan)
    title = (f"Section alone separates CRITICAL statements (AUC {sec_s:.2f} synthetic dev, {sec_r:.2f} real dev); "
             f"the list-item flag reaches {li_s:.2f} / {li_r:.2f}")
    sub = ("Single-cue logistic-regression probes vs the statement text. " + ("Trained on synthetic train." if not pr["provisional"] else
           "PROVISIONAL: train split not generated yet — archetype-grouped CV within synthetic dev; real dev scored by the dev-fitted probe."))
    S.titled(fig, title, sub)
    return ctx.reg.save(fig, "06_shortcut_probes", title, "AUC/F1 of single-cue shortcut probes (section, position, length, list item, cue words) vs the statement text.",
                        "leakage")


# ---- cue words ----------------------------------------------------------------------------------------------------
def _cues(ctx: Ctx) -> dict:
    out = {}
    from consulttrace import kb as kbmod
    post_rx = [tf.CUES["after discharge"], tf.CUES["outpatient"]]
    inp_rx = [tf.CUES["while inpatient"], tf.CUES["prior to discharge"], tf.CUES["tomorrow / tonight"]]
    kb_items = [(it, "CRITICAL") for k in kbmod.load_all().values() for a in k["archetypes"] for it in a["critical"]] + \
               [(it, it["type"]) for k in kbmod.load_all().values() for a in k["archetypes"] for it in a["distractors"]]
    kb_share = {}
    for lab, rxs in (("CRITICAL", post_rx), ("INPATIENT_PLAN", inp_rx)):
        cont = [it["content"] for it, t in kb_items if t == lab]
        hits = [c for c in cont if any(rx.search(c) for rx in rxs)]
        kb_share[lab] = len(hits) / len(cont) if cont else None
        kb_share[f"example_{lab}"] = min(hits, key=len) if hits else None
    out["kb_content_cue_share"] = kb_share
    for src, df in (("synthetic", ctx.syn), ("real", ctx.real), ("real_dev", ctx.real[ctx.real["split"] == "real_dev"])):
        if df.empty:
            continue
        grp = {"CRITICAL": df[df["binary"] == 1], "INPATIENT_PLAN": df[df["type"] == "INPATIENT_PLAN"],
               "other non-critical": df[(df["binary"] == 0) & (df["type"] != "INPATIENT_PLAN")]}
        out[src] = {g: {k: float(sub[f"cue:{k}"].mean()) if len(sub) else None for k in tf.CUES} | {"n": int(len(sub))}
                    for g, sub in grp.items()}
        post = df["cue:after discharge"] | df["cue:outpatient"]
        inp = df["cue:while inpatient"] | df["cue:prior to discharge"] | df["cue:tomorrow / tonight"]
        out[src]["post_discharge_cue_share_of_critical"] = float(post[df["binary"] == 1].mean()) if (df["binary"] == 1).any() else None
        out[src]["inpatient_cue_share_of_inpatient_plan"] = float(inp[df["type"] == "INPATIENT_PLAN"].mean()) if (df["type"] == "INPATIENT_PLAN").any() else None
        out[src]["p_critical_given_post_cue"] = float(df.loc[post, "binary"].mean()) if post.any() else None
        out[src]["p_critical_given_inpatient_cue"] = float(df.loc[inp, "binary"].mean()) if inp.any() else None
        if src == "synthetic" and "explicit_post_discharge_cue" in df:
            c = df[(df["binary"] == 1) & df["planted"]]
            flag = c["explicit_post_discharge_cue"].fillna(False).astype(bool)
            out[src]["planned_post_cue_share"] = float(flag.mean()) if len(c) else None
            out[src]["post_cue_detected_when_planned"] = float(post[c.index][flag].mean()) if flag.any() else None
            out[src]["post_cue_detected_when_not_planned"] = float(post[c.index][~flag].mean()) if (~flag).any() else None
            ip = df[(df["type"] == "INPATIENT_PLAN") & df["planted"]]
            fl = ip["explicit_inpatient_cue"].fillna(False).astype(bool)
            out[src]["planned_inpatient_cue_share"] = float(fl.mean()) if len(ip) else None
            out[src]["inpatient_cue_detected_when_planned"] = float(inp[ip.index][fl].mean()) if fl.any() else None
            out[src]["inpatient_cue_detected_when_not_planned"] = float(inp[ip.index][~fl].mean()) if (~fl).any() else None
    return out


def _fig_cues(ctx: Ctx, cu: dict) -> dict | None:
    if "synthetic" not in cu:
        return None
    cues = list(tf.CUES)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), sharey=True)
    y = np.arange(len(cues))[::-1]
    for ax, grp, ttl in ((axes[0], "CRITICAL", "Among CRITICAL statements"), (axes[1], "INPATIENT_PLAN", "Among IN-HOSPITAL PLAN statements")):
        ns = []
        for j, (src, col, lab) in enumerate((("synthetic", S.TEAL, "synthetic"), ("real", S.NAVY, "real (80 notes, descriptive)"),
                                             ("real_dev", S.SLATE, "real dev"))):
            if src not in cu:
                continue
            v = [cu[src][grp][k] or 0 for k in cues]
            bars = ax.barh(y + (1 - j) * 0.27, v, 0.25, color=col, label=lab)
            S.bar_labels(ax, bars, [f"{100 * x:.0f}%" for x in v], horizontal=True, fontsize=9.5)
            ns.append(f"{lab.split(' (')[0]} {cu[src][grp]['n']}")
        ax.set_title(f"{ttl}\n(n: {', '.join(ns)})", fontsize=12)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        ax.set_xlim(0, max(0.1, max(max(cu[s][grp][k] or 0 for k in cues) for s in ("synthetic", "real") if s in cu)) * 1.3)
        ax.set_xlabel("share of statements containing the cue")
    axes[0].legend(loc="center right", fontsize=10)
    axes[0].set_yticks(y, [f"'{c}'" for c in cues])
    ps, pr_ = cu["synthetic"]["post_discharge_cue_share_of_critical"], cu["real"]["post_discharge_cue_share_of_critical"]
    is_, ir = cu["synthetic"]["inpatient_cue_share_of_inpatient_plan"], cu["real"]["inpatient_cue_share_of_inpatient_plan"]
    title = (f"Synthetic data over-signals timing: {pct(ps, 0)} of synthetic CRITICAL statements say 'after discharge'/'outpatient' vs {pct(pr_, 0)} in real notes; "
             f"in-hospital cues mark {pct(is_, 0)} vs {pct(ir, 0)} of IN-HOSPITAL PLAN" if (ps or 0) > 1.5 * (pr_ or 0) else
             f"Explicit timing cues are about as frequent in synthetic as in real notes ({pct(ps, 0)} vs {pct(pr_, 0)} of CRITICAL statements)")
    S.titled(fig, title, "Regex families: 'after discharge' (after/upon/at/post discharge), 'outpatient', 'while inpatient' (incl. in-house, during this "
                         "admission), 'prior to discharge', 'tomorrow/tonight' (incl. this evening, in the morning).")
    return ctx.reg.save(fig, "06_cue_words", title, "Explicit timing-cue rates among CRITICAL and IN-HOSPITAL PLAN statements, synthetic vs real.", "leakage")


def run(ctx: Ctx) -> Section:
    sec = Section("leakage", 6, "Leakage and shortcuts", "Can a model cheat?")
    st = {"split_overlaps": _split_overlaps(ctx)}
    sh = _shared_statements(ctx)
    st["shared_statements"] = sh
    pr = _probes(ctx)
    st["shortcut_probes"] = pr
    cu = _cues(ctx)
    st["cue_words"] = cu
    sc_rows = _shared_critical_rows(ctx)
    tdir = ctx.d.paths.out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    sc_rows.to_csv(tdir / "shared_critical_statements.csv", index=False)
    st["shared_critical_statements"] = {"n": int(len(sc_rows)), "by_pair": sc_rows["pair"].value_counts().to_dict() if len(sc_rows) else {},
                                        "n_distinct_texts": int(sc_rows["norm_text"].nunique()) if len(sc_rows) else 0,
                                        "table": "reports/eda/tables/shared_critical_statements.csv"}
    ctx.stats["leakage"] = st
    sec.figures = [f for f in (_fig_shared(ctx, sh), _fig_probes(ctx, pr), _fig_cues(ctx, cu)) if f]
    so = st["split_overlaps"]
    unexpected = {k: v for k, v in so["archetype_overlaps"].items() if v and k not in ("test_id|test_ood_generator",)}
    kb = so["kb_content_overlap_with_train"]
    sec.checked = ["Archetype, scenario-id and scenario-hash overlap across splits; knowledge-base item strings shared between train and "
                   "evaluation archetypes; real dev/test note overlap.",
                   "Exact (normalised) and near-duplicate (TF-IDF cosine ≥ 0.9) statements shared between train/dev and the test splits, and "
                   "between synthetic and real notes (memorisation check).",
                   "Shortcut probes: logistic regression on one cue at a time (section, position, length, list-item flag, explicit cue words), all "
                   "non-lexical cues together, and the statement words — trained on train, scored on synthetic dev and real dev (never test).",
                   "Explicit timing-cue words among CRITICAL and IN-HOSPITAL PLAN statements, synthetic vs real."]
    res = [f"Unexpected archetype overlaps: {len(unexpected)}; scenario ids unique: {so['scenario_ids_unique']}; scenario hashes unique: "
           f"{so['scenario_hashes_unique']}; real dev/test note overlap: {so['real_dev_test_note_overlap']} (text overlap {so['real_dev_test_text_overlap']})."]
    if kb:
        res.append("Planned items whose exact KB content string also appears in a train archetype: " +
                   ", ".join(f"{S.split_name(k)} {pct(v['share'], 1)} ({v['critical_shared']} critical)" for k, v in kb.items()) + ".")
    for k, v in sh.items():
        res.append(f"{_pair_name(k)}: {pct(v['exact_share'], 1)} of {v['n_eval']:,} statements exact-match "
                   f"(CRITICAL {pct(v['exact_share_critical'], 1)}, n={v['exact_critical_n']}); ≥6-word statements exact or near-duplicate "
                   f"{pct(v['exact_or_near_share_long'], 1)}.")
    if "skipped" not in pr:
        r = pr["results"]
        res.append(("[PROVISIONAL] " if pr["provisional"] else "") + "Probe AUC synthetic dev / real dev: " +
                   "; ".join(f"{n} {r[n].get('synthetic dev', {}).get('auc', float('nan')):.2f} / {r[n].get('real dev', {}).get('auc', float('nan')):.2f}" for n in PROBES) + ".")
    if "synthetic" in cu:
        res.append(f"Post-discharge cue ('after discharge'/'outpatient') in CRITICAL statements: synthetic {pct(cu['synthetic']['post_discharge_cue_share_of_critical'], 1)}, "
                   f"real {pct(cu['real']['post_discharge_cue_share_of_critical'], 1)} (real dev {pct(cu.get('real_dev', {}).get('post_discharge_cue_share_of_critical'), 1)}); "
                   f"in-hospital cue in IN-HOSPITAL PLAN: synthetic {pct(cu['synthetic']['inpatient_cue_share_of_inpatient_plan'], 1)}, real "
                   f"{pct(cu['real']['inpatient_cue_share_of_inpatient_plan'], 1)}. P(CRITICAL | post-discharge cue): synthetic "
                   f"{pct(cu['synthetic']['p_critical_given_post_cue'], 0)}, real {pct(cu['real']['p_critical_given_post_cue'], 0)}.")
    sec.results = res
    interp = []
    if sh:
        k = next((x for x in sh if x.startswith("train->")), next(iter(sh)))
        v = sh[k]
        if (v["exact_share_critical"] or 0) > 0.05:
            interp.append(f"WARNING: {pct(v['exact_share_critical'], 0)} of CRITICAL statements in {k.split('->')[1]} also occur verbatim in "
                          f"{k.split('->')[0]} — check the split assignment before training (archetype overlaps are listed above).")
        else:
            crit_txt = ("none of them is CRITICAL" if v["exact_critical_n"] == 0 else
                        f"{v['exact_critical_n']} are CRITICAL (e.g. '{(v['critical_examples'] or [''])[0][:80]}') — generic follow-up wording that "
                        "different archetypes share")
            interp.append(f"Statements shared between splits ({_pair_name(k)}: {pct(v['exact_share'], 1)} exact) are mostly short boilerplate "
                          f"(top: {', '.join(repr(t[:40]) for t, _ in v['top_shared'][:3])}); {crit_txt}. Because splits are archetype-disjoint, "
                          "scenario content (findings, items) does not cross splits; shared generic wording is realistic and does not reveal a label "
                          "that the text itself does not.")
    if "skipped" not in pr:
        r = pr["results"]
        sec_s = r["section only"].get("synthetic dev", {}).get("auc", np.nan)
        sec_r = r["section only"].get("real dev", {}).get("auc", np.nan)
        allnl_s = r["all non-lexical cues"].get("synthetic dev", {}).get("auc", np.nan)
        allnl_r = r["all non-lexical cues"].get("real dev", {}).get("auc", np.nan)
        txt_s = r["statement words (TF-IDF)"].get("synthetic dev", {}).get("auc", np.nan)
        txt_r = r["statement words (TF-IDF)"].get("real dev", {}).get("auc", np.nan)
        li_s = r["list-item flag only"].get("synthetic dev", {}).get("auc", np.nan)
        li_r = r["list-item flag only"].get("real dev", {}).get("auc", np.nan)
        f1_sec = r["section only"].get("real dev", {}).get("f1", np.nan)
        f1_txt = r["statement words (TF-IDF)"].get("real dev", {}).get("f1", np.nan)
        pos_s = r["position only"].get("synthetic dev", {}).get("auc", np.nan)
        pos_r = r["position only"].get("real dev", {}).get("auc", np.nan)
        interp.append(f"Section is a legitimately informative cue in both datasets (AUC {sec_s:.2f} synthetic, {sec_r:.2f} real): recommendations live "
                      f"in plan sections, which also sit at the end of the note (position-only AUC {pos_s:.2f} / {pos_r:.2f}). All non-lexical cues "
                      f"together reach {allnl_s:.2f} / {allnl_r:.2f}; reading the words gives {txt_s:.2f} / {txt_r:.2f}. On real dev every probe's F1 is "
                      f"low (section-only {f1_sec:.2f}, words {f1_txt:.2f}): thresholds fixed on synthetic data meet a ~3× lower positive rate (prior "
                      "shift, Objective 7), and plan sections also hold the IN-HOSPITAL PLAN look-alikes — ranking is easy, deciding is not.")
        if li_s - li_r > 0.1:
            interp.append(f"The list-item flag is a synthetic artefact: AUC {li_s:.2f} on synthetic dev but {li_r:.2f} on real dev — generators write "
                          "the plan as a list far more consistently than real dictation does.")
    pc = ctx.d.gen_cfg.get("p_explicit_discharge_cue")
    pi = ctx.d.gen_cfg.get("p_explicit_inpatient_cue")
    if "synthetic" in cu and (cu["synthetic"]["post_discharge_cue_share_of_critical"] or 0) > 1.5 * (cu["real"]["post_discharge_cue_share_of_critical"] or 0):
        s_ = cu["synthetic"]
        kbc = cu.get("kb_content_cue_share", {})
        interp.append(f"Synthetic data over-signals timing. The scenario plan asks for an explicit post-discharge cue on {pct(pc, 0)} of critical "
                      f"items and an in-hospital cue on {pct(pi, 0)} of IN-HOSPITAL PLAN items; the regex finds the cue in "
                      f"{pct(s_.get('post_cue_detected_when_planned'), 0)} / {pct(s_.get('inpatient_cue_detected_when_planned'), 0)} of the items where it "
                      f"was planned and in {pct(s_.get('post_cue_detected_when_not_planned'), 0)} / {pct(s_.get('inpatient_cue_detected_when_not_planned'), 0)} "
                      f"where it was not — the knowledge base itself writes timing into the item content ({pct(kbc.get('INPATIENT_PLAN'), 0)} of KB "
                      f"IN-HOSPITAL PLAN items, {pct(kbc.get('CRITICAL'), 0)} of KB critical items, e.g. {kbc.get('example_INPATIENT_PLAN')!r}). Real notes rarely spell "
                      f"timing out ({pct(cu['real']['post_discharge_cue_share_of_critical'], 0)} of real CRITICAL statements, "
                      f"{pct(cu.get('real_dev', {}).get('post_discharge_cue_share_of_critical'), 0)} in real dev, vs "
                      f"{pct(s_['post_discharge_cue_share_of_critical'], 0)} synthetic) and when they do the cue is less decisive (P(CRITICAL | "
                      f"post-discharge cue) {pct(cu['real']['p_critical_given_post_cue'], 0)} real vs {pct(s_['p_critical_given_post_cue'], 0)} synthetic). "
                      "A model can learn 'after discharge → CRITICAL' on synthetic data and then miss real positives that carry no cue.")
    sec.interpretation = interp
    sec.learned = ["No scenario leakage by construction (archetype-disjoint, unique scenarios; only generic wording is shared); the real risk is shortcut learning from cues that "
                   "are stronger in synthetic than in real notes (explicit timing words, list formatting)."]
    sec.changed = [f"Decision: keep the planned explicit-cue rates ({pct(pc, 0)} of critical items, {pct(pi, 0)} of IN-HOSPITAL PLAN items; the rest "
                   "are implicit) and report results separately for items with and without explicit cues (Objective 8), so cue reliance is visible.",
                   "Decision: train a cue-masked variant (timing phrases replaced by a neutral token) as an ablation if real-dev recall on "
                   "cue-less positives lags; decide on real dev only.",
                   _shared_decision(st)]
    return sec
