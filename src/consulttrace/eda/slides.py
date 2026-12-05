"""Slide-optimised variants of the key EDA figures.

No figure title or subtitle (the finding goes in the slide title), every text ≥ 15 pt at the final printed size,
minimal ticks, the shared palette and Aptos font, exact physical sizes, 200 dpi. Written to
reports/eda/figures/slides/ by run_all, or stand-alone (computes only what the slides need, does not touch the
report):

    PYTHONPATH=src .venv/bin/python -m consulttrace.eda.slides [--no-embeddings] [--pred-dir results/predictions]
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":  # limit BLAS / numba threads before numpy is imported (stand-alone use)
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(_v, "4")

import re  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from consulttrace.eda import style as S  # noqa: E402
from consulttrace.eda.context import REAL80, REAL_POOL, Ctx  # noqa: E402

DPI = 200
FS = 15                                       # default font size (pt) at the native (= printed) size
MIN_FS = 14                                   # hard floor for every text in a slide figure
SLIDE_MODELS = ["rules_section", "tfidf_lr@realdev", "bioclinicalbert@realdev", "llm_llama70b_zero"]
SLIDE_MODEL_SPLIT = "real_dev"                # development set only (test predictions are never read)
SLIDE_MODEL_COLORS = {"rules_section": S.GREY, "tfidf_lr@realdev": S.NAVY, "bioclinicalbert@realdev": S.TEAL,
                      "llm_llama70b_zero": "#7FC6C9"}
SYN_SPLITS = ["train", "dev", "test_id", "test_ood_generator", "test_ood_specialty"]
GROUP_LABEL = {REAL80: "Real (80)", REAL_POOL: "Real pool (unlabelled)", "gemma-4-26b-a4b": "Gemma-4", "gpt-oss-120b": "gpt-oss-120b",
               "qwen3.6-35b-a3b": "Qwen3.6"}
DIST_TYPES = ["INPATIENT_PLAN", "DONE_INPATIENT", "RULED_OUT", "HISTORY", "OTHER"]
AGREE_LABELS = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]


def wrapped_label(t: str) -> str:
    """Deck label name on two lines where it is long ('IN-HOSPITAL\nPLAN')."""
    n = S.label_name(t)
    if " " in n and len(n) > 9:
        a, b = n.rsplit(" ", 1)
        return f"{a}\n{b}"
    return n


@contextmanager
def slide_rc(fs: float = FS):
    with plt.rc_context({"font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs, "legend.fontsize": fs,
                         "legend.title_fontsize": fs, "axes.titlesize": fs, "savefig.dpi": DPI, "axes.linewidth": 1.0,
                         "xtick.major.size": 4, "ytick.major.size": 0, "legend.handlelength": 1.2, "legend.handletextpad": 0.5,
                         "legend.columnspacing": 1.2}):
        yield


def _fig(w: float, h: float, **kw):
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, wspace=0.0, hspace=0.0)
    return fig, ax


_BARE_TEST = re.compile(r"(^|[·(/,]\s*)test\b", re.I)
_ID_ABBR = re.compile(r"\bID\b")


def forbidden_terms(texts: list[str]) -> list[str]:
    """Old label / split names that must not appear in a slide figure."""
    bad = []
    for t in texts:
        for line in t.splitlines():
            bad += [f"{term!r} in {line!r}" for term in S.FORBIDDEN_SLIDE_TERMS if term in line]
            if _BARE_TEST.search(line) and not re.search(r"(Syn\.|Real) test", line):
                bad.append(f"bare 'test' split label in {line!r}")
            if _ID_ABBR.search(line):
                bad.append(f"'ID' in {line!r}")
    return bad


def _save(fig, out_dir: Path, name: str, caption: str) -> dict:
    fig.canvas.draw()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    min_pt = min((t.get_fontsize() for t in texts), default=FS)
    if min_pt < MIN_FS - 1e-9:
        print(f"WARNING slides/{name}: text below {MIN_FS} pt ({min_pt:.1f} pt)", file=sys.stderr)
    bad = forbidden_terms([t.get_text() for t in texts])
    for b in bad:
        print(f"WARNING slides/{name}: forbidden name {b}", file=sys.stderr)
    w, h = fig.get_size_inches()
    fig.savefig(out_dir / f"{name}.png", dpi=DPI, facecolor="white")
    plt.close(fig)
    return {"name": name, "file": f"figures/slides/{name}.png", "size_in": [round(float(w), 2), round(float(h), 2)],
            "px": [int(round(w * DPI)), int(round(h * DPI))], "min_font_pt": float(min_pt), "font_ok": bool(min_pt >= MIN_FS - 1e-9),
            "forbidden_terms": bad, "caption": caption}


def _pct(v) -> str:
    return f"{100 * v:.0f}%"


def _trim_xspine(ax, lo: float, hi: float) -> None:
    ax.spines["bottom"].set_bounds(lo, hi)


def _segment_labels(fig, ax, labels: list[tuple]) -> None:
    """labels: (text_obj, bar_patch). Labels wider than their segment move just above the bar; overlapping ones are dropped."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    placed: dict[float, list] = {}
    for txt, bar in labels:
        tb, bb = txt.get_window_extent(r), bar.get_window_extent(r)
        if tb.width <= bb.width - 4:
            continue
        y_top = bar.get_y() + bar.get_height()
        txt.set_y(y_top + 0.03)
        txt.set_va("bottom")
        txt.set_color(S.DARK)
        nb = txt.get_window_extent(r)
        row = placed.setdefault(round(bar.get_y(), 3), [])
        if any(nb.x0 < o.x1 + 3 and o.x0 < nb.x1 + 3 for o in row):
            txt.set_visible(False)
        else:
            row.append(nb)


def _boxes(ax, data: list, pos, groups: list[str], fs: float) -> None:
    bp = ax.boxplot(data, positions=pos, vert=False, widths=0.62, patch_artist=True, showfliers=False,
                    medianprops={"lw": 2.5}, whiskerprops={"lw": 1.4}, capprops={"lw": 1.4})
    for i, g in enumerate(groups):
        c = S.group_color(g)
        bp["boxes"][i].set_facecolor(c)
        bp["boxes"][i].set_edgecolor(c)
        bp["medians"][i].set_color(S.text_color_for(c))
        for line in bp["whiskers"][2 * i:2 * i + 2] + bp["caps"][2 * i:2 * i + 2]:
            line.set_color(c if c not in (S.REAL_POOL_COLOR, "#7FC6C9") else S.GREY)


def _whisker_hi(d) -> float:
    """Upper whisker end as drawn by matplotlib (largest value within Q3 + 1.5 IQR)."""
    q1, q3 = np.percentile(d, [25, 75])
    return float(d[d <= q3 + 1.5 * (q3 - q1)].max())


def _length_groups(ctx: Ctx) -> tuple[list[str], list]:
    nf = ctx.notes
    groups = [g for g in [REAL80] + ctx.generators() if (nf["group"] == g).any()]
    return groups, [nf.loc[nf["group"] == g, "n_words"].to_numpy() for g in groups]


# ---- 1) funnel ---------------------------------------------------------------------------------------------------
def s_funnel(ctx: Ctx, out: Path) -> dict:
    from consulttrace.eda.sanity import _stage_table
    t = _stage_table(ctx)
    audit_on = ctx.d.audit is not None
    stages = ["planned", "generated", "passed checks"] + (["audited"] if audit_on else []) + ["kept"]
    by = t.groupby("split", observed=True)[stages].sum()
    rows = [(S.split_name(sp), by.loc[sp]) for sp in SYN_SPLITS if sp in by.index]
    rows.append(("All synthetic", t[stages].sum()))
    shade = {"planned": S.PANEL, "generated": S.BORDER_TEAL, "passed checks": "#7FBFC2", "audited": S.TEAL, "kept": S.NAVY}
    heights = dict(zip(stages, np.linspace(0.80, 0.40, len(stages))))
    fig, ax = _fig(5.6, 4.6)
    y = np.arange(len(rows))[::-1].astype(float)
    y[-1] -= 0.35
    for st in stages:
        frac = np.array([r[st] / max(1, r["planned"]) for _, r in rows])
        ax.barh(y, frac, height=heights[st], color=shade[st], edgecolor="#C7D0D6" if st == "planned" else "none", lw=1.2 if st == "planned" else 0,
                label=st)
    for yi, (_, r) in zip(y, rows):
        ax.text(1.03, yi, f"{int(r['kept']):,}/{int(r['planned']):,}", va="center", ha="left", fontsize=FS, color=S.DARK)
    ax.axhline((y[-2] + y[-1]) / 2, color=S.BORDER, lw=1.0, xmin=0, xmax=1 / 1.62)
    ax.set_yticks(y, [lab for lab, _ in rows])
    ax.set_xlim(0, 1.62)
    ax.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"])
    _trim_xspine(ax, 0, 1)
    ax.set_xlabel("share of planned notes", x=0.5 / 1.62)
    ax.spines["left"].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, columnspacing=0.9)
    return _save(fig, out, "s_funnel", "Synthetic notes per split from plan to kept (bars = share of planned; right: kept / planned). "
                 + ("'kept' = after validation, KB-correction exclusions and the cross-family audit." if audit_on else "Audit not run yet."))


# ---- 2) balance gap ----------------------------------------------------------------------------------------------
def s_balance(ctx: Ctx, out: Path) -> dict | None:
    bb = ctx.stats.get("bias_balance", {})
    ipr, cb = bb.get("inpatient_plan_per_critical"), bb.get("class_balance")
    if not ipr or not cb or "synthetic" not in cb:
        from consulttrace.eda.bias import _balance, _mix
        ipr, cb = _mix(ctx)[2]["inpatient_plan_per_critical"], _balance(ctx)
    if "synthetic" not in cb or ipr.get("synthetic") is None:
        return None
    panels = [(f"{S.label_name('INPATIENT_PLAN')}\nper CRITICAL statement", [ipr["synthetic"], ipr["real_dev"]], lambda v: f"{v:.2f}"),
              ("CRITICAL share\nof statements", [cb["synthetic"]["overall"]["share"], cb["real"]["real_dev"]["share"]], lambda v: f"{100 * v:.1f}%")]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.08)
    for ax, (ttl, vals, fmt) in zip(axes, panels):
        bars = ax.bar([0, 1], vals, 0.64, color=[S.TEAL, S.NAVY])
        top = max(vals)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + top * 0.04, fmt(v), ha="center", va="bottom", fontsize=FS, color=S.DARK)
        ax.set_xticks([0, 1], ["Synthetic", S.split_name("real_dev")])
        ax.set_ylim(0, top * 1.32)
        ax.set_yticks([])
        ax.set_xlim(-0.6, 1.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.set_title(ttl, fontsize=FS, color=S.NAVY, pad=4)
    return _save(fig, out, "s_balance", f"Balance gap: {S.label_name('INPATIENT_PLAN')} statements per CRITICAL statement and CRITICAL share of all "
                 "statements, kept synthetic notes vs the 20 real dev notes.")


# ---- 3) note length ----------------------------------------------------------------------------------------------
def s_note_length(ctx: Ctx, out: Path) -> dict:
    groups, data = _length_groups(ctx)
    fig, ax = _fig(8.2, 3.2)
    pos = np.arange(len(groups))[::-1]
    _boxes(ax, data, pos, groups, FS)
    hi = max(float(np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25))) for d in data if len(d))
    for p, d in zip(pos, data):
        ax.text(_whisker_hi(d) + hi * 0.02, p, f"median {np.median(d):.0f}", va="center", fontsize=FS, color=S.DARK)
    ax.set_yticks(pos, [GROUP_LABEL.get(g, g) for g in groups])
    ax.set_xlim(0, hi * 1.32)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ticks = [v for v in ax.get_xticks() if 0 <= v <= hi * 1.32]
    _trim_xspine(ax, ticks[0], ticks[-1])
    ax.set_xlabel("words per note")
    ax.spines["left"].set_visible(False)
    return _save(fig, out, "s_note_length", "Words per note: real annotated notes vs kept synthetic notes per generator (box = IQR, line = median).")


def s_note_length_half(ctx: Ctx, out: Path) -> dict:
    groups, data = _length_groups(ctx)
    fs = 14
    with plt.rc_context({"font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs}):
        fig, ax = _fig(6.0, 2.5)
        pos = np.arange(len(groups))[::-1]
        _boxes(ax, data, pos, groups, fs)
        hi = max(float(np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25))) for d in data if len(d))
        for p, d in zip(pos, data):
            ax.text(_whisker_hi(d) + hi * 0.025, p, f"{np.median(d):.0f}", va="center", fontsize=fs, color=S.DARK)
        ax.set_yticks(pos, [GROUP_LABEL.get(g, g) for g in groups])
        ax.set_ylim(pos.min() - 0.5, pos.max() + 0.5)
        ax.set_xlim(0, hi * 1.16)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ticks = [v for v in ax.get_xticks() if 0 <= v <= hi * 1.16]
        _trim_xspine(ax, ticks[0], ticks[-1])
        ax.set_xlabel("words per note (number = median)")
        ax.spines["left"].set_visible(False)
        return _save(fig, out, "s_note_length_half", "Words per note: the 80 real notes vs kept synthetic notes per generator (box = IQR; number = median).")


# ---- 4) label mix -------------------------------------------------------------------------------------------------
def s_label_mix(ctx: Ctx, out: Path) -> dict:
    from consulttrace.eda.bias import _mix
    mix, _, _ = _mix(ctx)
    rows = [("synthetic · kept (all statements)", "Synthetic (kept notes)"), ("synthetic · planted items only", "Synthetic (planted items)"),
            ("real · 80 notes (descriptive)", "Real (80 notes)")]
    rows = [(k, lab) for k, lab in rows if k in mix.index]
    fig, ax = _fig(12.0, 3.6)
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    seg = []
    for c in S.LABEL_ORDER:
        v = np.array([mix.loc[k, c] for k, _ in rows])
        bars = ax.barh(y, v, left=left, height=0.62, color=S.LABEL_COLORS[c], edgecolor="white", lw=1, label=S.label_name(c))
        for b, yi, x, l0 in zip(bars, y, v, left):
            if x >= 0.0095:
                seg.append((ax.text(l0 + x / 2, yi, _pct(x), ha="center", va="center", fontsize=FS,
                                    color=S.text_color_for(S.LABEL_COLORS[c])), b))
        left += v
    ax.set_yticks(y, [lab for _, lab in rows])
    ax.set_xlim(0, 1)
    ax.set_ylim(y.min() - 0.45, y.max() + 0.62)
    ax.set_xticks([])
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=6, frameon=False)
    _segment_labels(fig, ax, seg)
    return _save(fig, out, "s_label_mix", "Statement label mix: kept synthetic notes (all statements), planted items only, and the 80 real notes.")


# ---- 5) cue words ------------------------------------------------------------------------------------------------
def s_cue_words(ctx: Ctx, out: Path) -> dict:
    cu = ctx.stats.get("leakage", {}).get("cue_words")
    if not cu:
        from consulttrace.eda.leakage import _cues
        cu = _cues(ctx)
    cats = [("CRITICAL statements with a\npost-discharge cue", "post_discharge_cue_share_of_critical"),
            ("IN-HOSPITAL PLAN statements\nwith an in-hospital cue", "inpatient_cue_share_of_inpatient_plan")]
    n_dev = int(ctx.d.real_notes["split"].eq("real_dev").sum())
    fig, ax = _fig(8.2, 3.2)
    x = np.arange(len(cats))
    w = 0.34
    top = 0.0
    for j, (src, col, lab) in enumerate((("synthetic", S.TEAL, "synthetic"), ("real_dev", S.NAVY, f"real dev ({n_dev} notes)"))):
        if src not in cu:
            continue
        v = [cu[src].get(k) or 0 for _, k in cats]
        top = max(top, max(v))
        bars = ax.bar(x + (j - 0.5) * w, v, w * 0.92, color=col, label=lab)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, _pct(val), ha="center", va="bottom", fontsize=FS, color=S.DARK)
    ax.set_xticks(x, [c for c, _ in cats])
    ax.set_ylim(0, max(0.1, top) * 1.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper left", frameon=False)
    return _save(fig, out, "s_cue_words", "Explicit timing cues: share of CRITICAL statements with 'after discharge'/'outpatient' and of IN-HOSPITAL PLAN "
                 f"statements with 'while inpatient'/'prior to discharge'/'tomorrow, tonight', kept synthetic notes vs the {n_dev} real dev notes.")


# ---- 6) shortcut probes ------------------------------------------------------------------------------------------
PROBE_SHORT = {"section only": "section", "position only": "position", "length only": "length", "list-item flag only": "list item",
               "explicit cue words only": "cue words", "all non-lexical cues": "all non-lexical", "statement words (TF-IDF)": "words (TF-IDF)"}


def s_shortcut_probes(ctx: Ctx, out: Path) -> dict | None:
    pr = ctx.stats.get("leakage", {}).get("shortcut_probes")
    if not pr:
        from consulttrace.eda.leakage import _probes
        pr = _probes(ctx)
    if "skipped" in pr:
        return None
    names = list(PROBE_SHORT)
    fig, ax = _fig(6.0, 3.6)
    y = np.arange(len(names))[::-1]
    for j, (sname, col, lab) in enumerate((("synthetic dev", S.TEAL, S.split_name("dev")), ("real dev", S.NAVY, S.split_name("real_dev")))):
        v = np.array([pr["results"][n].get(sname, {}).get("auc", np.nan) for n in names])
        ax.barh(y + (0.5 - j) * 0.38, v - 0.5, 0.36, left=0.5, color=col, label=lab)
        for yi, val in zip(y, v):
            if np.isfinite(val):
                ax.text(1.04 + 0.13 * j, yi, f"{val:.2f}", va="center", ha="left", fontsize=FS, color=col)
    ax.axvline(0.5, color=S.GREY, lw=1)
    ax.set_yticks(y, [PROBE_SHORT[n] for n in names])
    ax.set_xlim(0.5, 1.32)
    ax.set_xticks([0.5, 0.75, 1.0])
    _trim_xspine(ax, 0.5, 1.0)
    ax.set_xlabel("ROC AUC (0.5 = chance)", x=0.25 / 0.82)
    ax.spines["left"].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    cap = "Shortcut probes: AUC of single-cue logistic regressions on synthetic dev and real dev"
    cap += " (provisional: archetype-grouped CV inside synthetic dev until the train split exists)." if pr.get("provisional") else " (trained on synthetic train)."
    return _save(fig, out, "s_shortcut_probes", cap)


# ---- 7) agreement ------------------------------------------------------------------------------------------------
def s_agreement(ctx: Ctx, out: Path) -> dict:
    ra = ctx.stats.get("label_quality", {}).get("real_agreement")
    if not ra:
        from consulttrace.eda.label_quality import _real_agreement
        ra = _real_agreement(ctx)
    M = np.array(ra["confusion"], dtype=float)
    fig, ax = _fig(5.0, 4.4)
    S.heat_table(ax, np.log1p(M), [wrapped_label(lab) for lab in AGREE_LABELS], [S.LABEL_ABBR[lab] for lab in AGREE_LABELS],
                 annot=[[f"{int(v)}" if v else "·" for v in row] for row in M], fontsize=FS)
    for i, lab in enumerate(AGREE_LABELS):
        ax.add_patch(plt.Rectangle((i - 0.44, i - 0.44), 0.88, 0.88, fill=False, ec=S.LABEL_COLORS[lab], lw=2.6, zorder=4))
    ax.tick_params(axis="y", pad=2)
    for t in ax.get_yticklabels():
        t.set_linespacing(0.95)
    ax.set_xlabel("annotator B")
    ax.set_ylabel("annotator A", labelpad=2)
    return _save(fig, out, "s_agreement", f"Annotator A vs B on the real notes (6 labels, {ra['n']:,} statements; κ {ra['kappa_6way']:.3f} 6-way, "
                 f"{ra['kappa_binary']:.3f} binary). Column abbreviations: " + ", ".join(f"{S.LABEL_ABBR[l_]} = {S.label_name(l_)}" for l_ in AGREE_LABELS) + ".")


# ---- 8) embedding --------------------------------------------------------------------------------------------------
def s_embedding(ctx: Ctx, out: Path) -> dict | None:
    if not ctx.note_vecs:
        return None
    from consulttrace.eda.realism import umap_coords
    XY, method = umap_coords(ctx)
    nf = ctx.notes
    fig, ax = _fig(5.5, 4.4)
    for g in [REAL_POOL, REAL80] + ctx.generators():
        m = (nf["group"] == g).to_numpy()
        if m.any():
            ax.scatter(XY[m, 0], XY[m, 1], s=26 if g == REAL80 else 12, color=S.group_color(g), alpha=0.9 if g == REAL80 else 0.6,
                       lw=0.5 if g == REAL80 else 0, edgecolor="white", label=GROUP_LABEL.get(g, g), zorder=3 if g == REAL80 else 2)
    ax.set_xticks([])
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(True)
        s_.set_color(S.BORDER)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, markerscale=1.8)
    return _save(fig, out, "s_embedding", f"{method} of note embeddings (all-mpnet-base-v2), coloured by source / generator.")


# ---- 9) difficulty -------------------------------------------------------------------------------------------------
def s_difficulty_fp(ctx: Ctx, out: Path) -> dict:
    from consulttrace.eda.difficulty import RULE, load_predictions, model_name, rule_predictions
    preds = load_predictions(ctx.d.paths.pred_dir) if ctx.d.paths.pred_dir.exists() else pd.DataFrame(columns=["model", "split"])
    preds = preds[preds["model"].isin(SLIDE_MODELS) & (preds["split"] == SLIDE_MODEL_SPLIT)]
    have = [m for m in SLIDE_MODELS if m in set(preds["model"])]
    if "rules_section" not in have:
        preds = pd.concat([rule_predictions(ctx.st, splits=(SLIDE_MODEL_SPLIT,)), preds], ignore_index=True)
        have = [RULE] + have
    have = have[:4]
    j = preds.merge(ctx.real[["statement_id", "binary", "type"]], on="statement_id", how="inner")
    neg = j[j["binary"] == 0]
    fp = {m: [float(neg.loc[(neg["model"] == m) & (neg["type"] == t), "pred"].mean()) for t in DIST_TYPES] for m in have}
    fig, ax = _fig(8.2, 3.6)
    x = np.arange(len(DIST_TYPES))
    w = 0.8 / len(have)
    for k, m in enumerate(have):
        bars = ax.bar(x + (k - (len(have) - 1) / 2) * w, fp[m], w * 0.92, color=SLIDE_MODEL_COLORS.get(m, S.GREY), label=model_name(m))
        if len(have) <= 2:
            for b, v in zip(bars, fp[m]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, _pct(v), ha="center", va="bottom", fontsize=FS, color=S.DARK)
    ax.set_xticks(x, [wrapped_label(t) for t in DIST_TYPES])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1.0], ["0", "50%", "100%"])
    ax.set_ylabel("false-positive rate")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=len(have) if len(have) <= 2 else 2, frameon=False)
    n_dev = int(ctx.d.real_notes["split"].eq("real_dev").sum())
    return _save(fig, out, "s_difficulty_fp", f"False-positive rate by distractor type on real dev ({n_dev} notes; development set, "
                 "'@realdev' systems use a threshold chosen on real dev): " + ", ".join(model_name(m) for m in have) + ".")


SLIDES = [s_funnel, s_balance, s_note_length, s_note_length_half, s_label_mix, s_cue_words, s_shortcut_probes, s_agreement, s_embedding,
          s_difficulty_fp]


def run(ctx: Ctx, out_dir: Path) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.png"):
        p.unlink()
    recs = []
    with slide_rc():
        for fn in SLIDES:
            r = fn(ctx, out_dir)
            if r:
                recs.append(r)
    return recs


class _NoFigures:
    """Stand-in figure registry for stand-alone slide runs: nothing but the slides is written."""
    items: list = []

    def save(self, fig, *args, **kwargs) -> dict:
        plt.close(fig)
        return {}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import warnings

    from consulttrace.eda import context, data
    ap = argparse.ArgumentParser(description="Write only the slide-optimised figures (reports/eda/figures/slides/).")
    ap.add_argument("--syn-dir", default=None)
    ap.add_argument("--pred-dir", default=None)
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    paths = data.Paths()
    for attr, val in (("syn_dir", a.syn_dir), ("pred_dir", a.pred_dir), ("processed_dir", a.processed_dir), ("out_dir", a.out_dir)):
        if val:
            setattr(paths, attr, Path(val).resolve())
    d = data.load(paths)
    ctx = context.build(d, _NoFigures(), use_embeddings=not a.no_embeddings, threads=a.threads)
    for r in run(ctx, paths.fig_dir / "slides"):
        print(f"{r['file']}  {r['size_in'][0]}×{r['size_in'][1]} in  {r['px'][0]}×{r['px'][1]} px  min font {r['min_font_pt']:.0f} pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
