"""Paper-sized figures of the written report (paper/figures/*.pdf), read from the result files; no number is typed by hand.

The figures of consulttrace.report.final_figures are drawn at slide size (12 in wide, 11-13 pt text): shrunk to the paper's
text width their text falls to 5-6.5 pt. This module draws the paper's figures at the paper's text width (WIDTH, 6.3 in)
with no text smaller than 8 pt (SMALL), as vector PDFs, and with no title or caption inside the image (the LaTeX caption
carries them). It reuses final_figures' input loading (Inputs), its helpers, colours and system families and the paper's
system names (paper_numbers.PAPER_NAME); it does not depend on the deck's modules.

Figures (paper/figures/):
  overview.pdf         Figure 1: the task (a consultation note statement by statement -> classifier -> action-item list) and
                       the study design; with the registered final analysis (mode "final") also its headline result
  main_results.pdf     F2, recall and precision of the main systems (key_rows: the prompted LLMs and the registered trained
                       systems, as in the paper's main table) with 95% note-level bootstrap intervals
  primary_forest.pdf   the registered primary comparisons P1-P3: A - B with their (Bonferroni) intervals; colour = decision
  fp_by_type.pdf       false alarms of the main systems by the reference type of the flagged statement
  panel.pdf            the AI judge panel: round-0 agreement, how the final labels were decided, the synthetic check
  latency_vs_f2.pdf    F2 against seconds per note (log scale); marker area ~ peak memory

A figure whose inputs do not exist is not drawn and a stale file of the same name is deleted: the paper then shows a grey
placeholder box. The PDFs carry no creation date, so an unchanged input gives an unchanged file.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_figures                     # -> paper/figures/
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_figures --analysis PATH     # another final-analysis JSON
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.paper_figures --root build/mock_final   # -> <root>/paper/figures
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from consulttrace.report import final_figures as F  # noqa: E402
from consulttrace.report import paper_numbers as PN  # noqa: E402

ROOT = F.ROOT
OUT = ROOT / "paper" / "figures"
WIDTH = 6.3     # inches: the paper's text width (letter paper, 1 in margins) less a little
SIZE = 8.5      # body text (pt)
SMALL = 8.0     # the smallest text of any figure (pt)
PANEL, PANEL_TEAL, BORDER, BORDER_TEAL = "#F3F6F8", "#E7F3F2", "#CBD5DC", "#9FD0CC"
PHASE = {"syn": "synthetic check", "dev": "real_dev", "test": "real_test"}
FAM_NAME = {"trained": "trained on our synthetic notes", "variant": "trained variant or arm", "control": "untrained control",
            "prompted": "prompted LLM"}
P_LABEL = {"P1": "P1  LoRA-Qwen − untrained Qwen", "P2": "P2  BERT − Llama-70B", "P3": "P3  with − without look-alikes"}
DECISION_NAME = {"a_better": "A better", "b_better": "B better",
                 "no_significant_difference": "no significant difference (not equivalence)"}
# the constructed example statements of the README's visual abstract (final_visuals.EXAMPLES; no real-note text): an action,
# the four look-alike types, and an action that shares a test with an in-hospital order
EXAMPLES = [("CRITICAL", "Start apixaban 5 mg twice daily."), ("HISTORY", "Known hypertension on amlodipine."),
            ("RULED_OUT", "Pulmonary embolism ruled out by CT."), ("DONE_INPATIENT", "Received IV furosemide on admission."),
            ("INPATIENT_PLAN", "Repeat troponin in 6 hours."), ("CRITICAL", "Repeat echocardiogram in 3 months.")]
NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
# the systems of the paper's main text: the prompted LLMs and the registered trained systems with their untrained control
# (= paper_numbers' \MainRowsPrompted and \MainRowsTrained); the exploratory arms are in the appendix tables
KEY_TRAINED = ("lora", "bert", "lora_twin")


def key_rows(inp: F.Inputs) -> list:
    return [r for r in inp.main_rows() if r.family == "prompted" or r.name in KEY_TRAINED]


# ----------------------------------------------------------------------------------------------------------- helpers
def _style() -> None:
    F._style()   # the slide figures' font (Aptos when installed, else DejaVu Sans) and colours
    plt.rcParams.update({"font.size": SIZE, "axes.titlesize": SIZE, "axes.labelsize": SIZE, "xtick.labelsize": SMALL,
                         "ytick.labelsize": SIZE, "legend.fontsize": SMALL, "legend.handlelength": 1.3,
                         "legend.handletextpad": 0.4, "legend.columnspacing": 1.1, "legend.borderaxespad": 0.1,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5, "xtick.major.pad": 2,
                         "ytick.major.size": 0, "ytick.major.pad": 3, "axes.labelpad": 3, "lines.linewidth": 1.2,
                         "pdf.fonttype": 42, "figure.dpi": 100, "savefig.dpi": 300})


def name(inp: F.Inputs, n: str) -> str:
    """The system's name in the paper's tables (paper_numbers.PAPER_NAME), with the chosen candidate of a final variant."""
    ch = inp.chosen_variant(n)
    base = PN.PAPER_NAME.get(n) or (F.DISPLAY.get(n) or (None,))[0] or inp.label(n)
    return f"{base} (= {F.VARIANT_TAG.get(ch, ch)})" if ch else base


def _tick_labels(axis) -> list[Text]:
    """The tick labels that are drawn: those whose tick lies inside the view interval (matplotlib keeps labels of the
    locator's ticks beyond the limits, which are never drawn)."""
    lo, hi = sorted(axis.get_view_interval())
    tol = 1e-9 * max(1.0, abs(hi - lo))
    out = []
    for locs, ticks in ((axis.get_majorticklocs(), axis.get_major_ticks), (axis.get_minorticklocs(), axis.get_minor_ticks)):
        out += [t.label1 for loc, t in zip(locs, ticks(len(locs))) if lo - tol <= loc <= hi + tol]
    return out


def texts(fig) -> list[Text]:
    """Every text the figure draws: figure texts and legends and, per axes, its texts and annotations and, unless the axes
    is switched off, its tick and axis labels."""
    fig.canvas.draw()
    out = list(fig.texts)
    for leg in fig.legends:
        out += leg.get_texts()
    for ax in fig.axes:
        out += list(ax.texts)
        if ax.get_legend():
            out += ax.get_legend().get_texts()
        if ax.axison:
            out += _tick_labels(ax.xaxis) + _tick_labels(ax.yaxis) + [ax.xaxis.label, ax.yaxis.label]
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def titles(fig) -> list[str]:
    """Titles inside the figure (there should be none: the LaTeX caption carries the title)."""
    sup = getattr(fig, "_suptitle", None)
    return ([sup.get_text()] if sup is not None and sup.get_text() else []) + [
        t for ax in fig.axes for t in (ax.get_title("left"), ax.get_title("center"), ax.get_title("right")) if t]


def outside(fig, tol_in: float = 0.01) -> list[str]:
    """The texts that do not fit inside the figure (clipped in the PDF)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = fig.bbox.expanded(1 + 2 * tol_in / fig.get_figwidth(), 1 + 2 * tol_in / fig.get_figheight())
    return [t.get_text() for t in texts(fig)
            if not (box.contains(*t.get_window_extent(r).p0) and box.contains(*t.get_window_extent(r).p1))]


def _save(fig, path: Path, inp: F.Inputs) -> Path:
    if inp.mock:
        fig.text(0.995, 0.995, "MOCK DATA", ha="right", va="top", fontsize=SIZE, fontweight="bold", color=F.RED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return path


def _legend_top(fig, ax, handles, pad_in: float = 0.03) -> float:
    """A legend above the plots, in as few rows as the figure's width allows: aligned with the left edge of `ax`, or with
    the figure's left edge when that saves a row; returns the height it takes at the top of the figure (inches)."""
    x0 = ax.get_position().x0
    for ncol in range(len(handles), 0, -1):
        for x in (x0 - 0.012, 0.004):
            leg = fig.legend(handles=handles, loc="upper left", ncol=ncol, frameon=False,
                             bbox_to_anchor=(x, 1 - pad_in / fig.get_figheight()))
            fig.canvas.draw()
            if leg.get_window_extent().x1 / fig.dpi <= fig.get_figwidth() - 0.02 or (ncol == 1 and x < 0.01):
                return pad_in + leg.get_window_extent().height / fig.dpi
            leg.remove()
    return pad_in


def _fit_height(fig, block_in: float, bottom_in: float, handles, ax_for_legend) -> None:
    """Set the figure's height to legend + plots (`block_in`) + x labels (`bottom_in`) and place the plots below the legend."""
    top_in = _legend_top(fig, ax_for_legend, handles) + 0.06
    h = top_in + block_in + bottom_in
    x = fig.legends[-1].get_bbox_to_anchor().transformed(fig.transFigure.inverted()).x0 if fig.legends else 0
    fig.set_size_inches(fig.get_figwidth(), h)
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h)
    for leg in fig.legends:
        leg.set_bbox_to_anchor((x, 1 - 0.03 / h), transform=fig.transFigure)


# ---------------------------------------------------------------------------------------------------------- results
def draw_main_results(inp: F.Inputs):
    """F2, recall and precision of the main systems (sorted by F2) with 95% note-level bootstrap intervals; dashed: the
    registered comparator's value."""
    rows = sorted(key_rows(inp), key=lambda r: -r.m["f2"])
    if not rows:
        return None
    _style()
    base = inp.baseline()
    base_m = inp.op(base) or {}
    block = 0.2 * len(rows)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, block + 0.8), sharey=True)
    fig.subplots_adjust(left=0.3, right=0.985, wspace=0.08)
    for ax, (k, xlabel) in zip(axes, (("f2", "F2"), ("recall", "Recall"), ("precision", "Precision"))):
        for i, r in enumerate(rows):
            v = r.m.get(k)
            if v is None:
                continue
            col = F.FAM_COL[r.family]
            ci = F._ci(r.m, k)
            if ci:
                ax.plot(ci, [i, i], color=col, lw=1.5, alpha=0.85, solid_capstyle="round", zorder=2)
            ax.plot([v], [i], marker=F.FAM_MARK[r.family], ms=4.6, color=col, mec="white", mew=0.5, zorder=3)
            ax.text((ci[1] if ci else v) + 0.025, i, f"{v:.2f}", va="center", fontsize=SMALL, color=F.DARK)
        if base_m.get(k) is not None:
            ax.axvline(base_m[k], color=F.SLATE, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(0, 1.17)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#E5EAEE", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([name(inp, r.name) + ("†" if r.name == base else "") for r in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    F._fit_left(fig, axes[0], pad_in=0.04)
    fams = [f for f in ("trained", "variant", "control", "prompted") if any(r.family == f for r in rows)]
    handles = [Line2D([], [], marker=F.FAM_MARK[f], color=F.FAM_COL[f], ls="", ms=4.6, label=FAM_NAME[f]) for f in fams]
    handles.append(Line2D([], [], color=F.SLATE, ls=(0, (3, 2)), lw=0.8, label="value of the comparator (†)"))
    _fit_height(fig, block, 0.4, handles, axes[0])
    return fig


def draw_primary_forest(inp: F.Inputs):
    """The registered primaries P1-P3: A - B with the primary (Bonferroni) interval; ΔF2 decides, Δrecall and Δprecision
    are exploratory. Colour: teal A better, red B better, grey no significant difference (on F2: the registered decision)."""
    prims = [p for p in inp.primaries() if p.get("id") in P_LABEL]
    if not prims:
        return None
    _style()
    lim = 0.05
    for p in prims:
        for m in ("f2", "recall", "precision"):
            d = (((p.get("result") or {}).get("delta") or {}).get(m) or {})
            for v in [d.get("value")] + list(d.get("ci_primary") or []):
                if v is not None:
                    lim = max(lim, abs(v))
    lim = math.ceil((lim + 0.07) * 10) / 10
    step = math.ceil(lim / 2 * 10) / 10
    block = 0.26 * len(prims)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, block + 0.8), sharey=True)
    fig.subplots_adjust(left=0.3, right=0.985, wspace=0.08)
    for ax, (m, xlabel) in zip(axes, (("f2", "ΔF2 (decides)"), ("recall", "Δrecall (exploratory)"),
                                      ("precision", "Δprecision (exploratory)"))):
        for i, p in enumerate(prims):
            d = ((p.get("result") or {}).get("delta") or {}).get(m)
            if not d:
                ax.text(0, i, "not available", ha="center", va="center", fontsize=SMALL, color=F.SLATE, style="italic")
                continue
            lo, hi = d.get("ci_primary") or d.get("ci95")
            col = (F.DIR_COL.get(p.get("decision"), F.GREY) if m == "f2"
                   else F.TEAL if lo > 0 else F.RED if hi < 0 else F.GREY)
            ax.plot([lo, hi], [i, i], color=col, lw=2.2, solid_capstyle="round")
            ax.plot([d["value"]], [i], "o", color=col, ms=5, mec="white", mew=0.6)
            ax.text(hi + lim * 0.05, i, f"{d['value']:+.2f}".replace("-", "−"), ha="left", va="center", fontsize=SMALL,
                    color=F.DARK)
        ax.axvline(0, color=F.GREY, lw=0.7, ls="--")
        ax.set_xlim(-lim, lim)
        ax.set_xticks([-step, 0, step])               # no tick at the panel edges: their labels would collide
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.1f}".replace("-", "−")))
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#E5EAEE", lw=0.5)
        ax.set_axisbelow(True)
    labels = []
    for p in prims:
        lab = P_LABEL[p["id"]]
        if p["id"] == "P3" and p.get("a"):
            lab += f" ({'LoRA-Qwen' if str(p['a']).startswith('lora') else 'BERT'})"
        labels.append(lab)
    axes[0].set_yticks(range(len(prims)))
    axes[0].set_yticklabels(labels)
    axes[0].set_ylim(len(prims) - 0.5, -0.5)
    F._fit_left(fig, axes[0], pad_in=0.04)
    handles = [Line2D([], [], color=F.DIR_COL[k], lw=2.2, marker="o", ms=4, mec="white", label=DECISION_NAME[k])
               for k in DECISION_NAME]
    _fit_height(fig, block, 0.42, handles, axes[0])
    return fig


def draw_fp_by_type(inp: F.Inputs):
    """False alarms of the main systems (most on top), stacked by the reference (look-alike) type."""
    rows = [r for r in key_rows(inp) if r.m.get("fp_by_type")]
    if not rows:
        return None
    _style()
    rows.sort(key=lambda r: r.m.get("fp", 0))
    block = 0.2 * len(rows)
    fig, ax = plt.subplots(figsize=(WIDTH, block + 0.8))
    fig.subplots_adjust(left=0.3, right=0.985)
    top = max(r.m.get("fp", 0) for r in rows) or 1
    for i, r in enumerate(rows):
        left = 0
        for t in F.LOOKALIKES:
            n = (r.m["fp_by_type"].get(t) or {}).get("fp", 0)
            if n:
                ax.barh(i, n, left=left, color=F.TYPE_COL[t], height=0.68, edgecolor="white", lw=0.4)
                left += n
        fpn = r.m.get("fp_per_note")
        ax.text(left + top * 0.012, i, f"{left:,}" + (f" ({fpn:.2f} per note)" if fpn is not None else ""), va="center",
                fontsize=SMALL, color=F.DARK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name(inp, r.name) for r in rows])
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(0, top * 1.3)
    ax.set_xlabel("false alarms: statements wrongly flagged CRITICAL, by their reference label")
    ax.grid(axis="x", color="#E5EAEE", lw=0.5)
    ax.set_axisbelow(True)
    F._fit_left(fig, ax, pad_in=0.04)
    _fit_height(fig, block, 0.42, [Patch(color=F.TYPE_COL[t], label=F.TYPE_NAMES[t]) for t in F.LOOKALIKES], ax)
    return fig


def draw_panel(inp: F.Inputs):
    """AI judge panel: (a) round-0 unanimity, (b) how the final label was decided, per phase; (c) CRITICAL recall and
    precision of the panel, its round-0 majority and each judge against the construction labels of the synthetic notes."""
    phases = [(p, inp.panel(p)) for p in ("syn", "dev", "test") if inp.panel(p)]
    if not phases:
        return None
    _style()
    W, H = WIDTH, 3.2
    fig = plt.figure(figsize=(W, H))

    def axes_at(x, y_top, w, h):          # inches, y measured from the top
        return fig.add_axes((x / W, 1 - (y_top + h) / H, w / W, h / H))

    def legend_at(x, y_top, handles, ncol):
        fig.legend(handles=handles, loc="upper left", ncol=ncol, frameon=False, bbox_to_anchor=(x / W, 1 - y_top / H))

    def tag(x, y_top, s):
        fig.text(x / W, 1 - y_top / H, s, fontsize=SIZE, fontweight="bold", color=F.NAVY, va="top")

    ylab = [PHASE[p] for p, _ in phases]
    ax = axes_at(0.98, 0.27, 2.1, 0.95)                 # (a) round-0 unanimity
    for i, (_, s) in enumerate(phases):
        u6, u2 = s["round0"]["unanimous_6way"]["rate"] or 0, s["round0"]["unanimous_binary"]["rate"] or 0
        ax.barh(i - 0.2, u6, 0.38, color=F.TEAL)
        ax.barh(i + 0.2, u2, 0.38, color=F.NAVY)
        ax.text(u6 + 0.02, i - 0.2, F.pct_label(u6), va="center", fontsize=SMALL)
        ax.text(u2 + 0.02, i + 0.2, F.pct_label(u2), va="center", fontsize=SMALL)
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels(ylab)
    ax.set_ylim(len(phases) - 0.45, -0.55)
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_xlabel("statements on which all five judges agree in round 0")
    legend_at(0.3, 0.02, [Patch(color=F.TEAL, label="same label (6 types)"),
                          Patch(color=F.NAVY, label="same CRITICAL vs not")], 2)
    tag(0.02, 0.04, "(a)")
    present = [(lab, col) for key, lab, col in F.PANEL_SEGS
               if any(((s.get("resolution") or {}).get("by_source") or {}).get(key) for _, s in phases)]
    ax = axes_at(0.98, 2.05, 2.1, 0.62)                 # (b) how the final label was decided
    for i, (_, s) in enumerate(phases):
        src = (s.get("resolution") or {}).get("by_source") or {}
        tot = sum(src.values()) or 1
        left = 0
        for key, _, col in F.PANEL_SEGS:
            v = src.get(key, 0) / tot
            if v:
                ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", lw=0.4)
                left += v
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels(ylab)
    ax.set_ylim(len(phases) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_xlabel("statements, by how the final label was decided")
    legend_at(0.3, 1.6, [Patch(color=c, label=lab) for lab, c in present], 2 if len(present) > 2 else len(present))
    tag(0.02, 1.62, "(b)")
    ax = axes_at(4.5, 0.27, 1.72, 2.4)                  # (c) the synthetic check against construction labels
    syn = inp.panel("syn")
    if syn and (syn.get("reference") or {}).get("final"):
        ref = syn["reference"]
        items = [("panel (final labels)", ref["final"]), ("round-0 majority", ref["r0_majority"])]
        items += [(F.ROLE_SHORT[j], ref["judges_round0"][j]) for j in F.JUDGES if j in ref.get("judges_round0", {})]
        ax.axhspan(-0.45, 0.45, color="#FBEFD9", zorder=0, lw=0)
        for i, (_, c) in enumerate(items):
            k = c["critical"]
            for key, col, mk in (("recall", F.TEAL, "o"), ("precision", F.NAVY, "D")):
                if k.get(key) is not None:
                    ax.plot([k[key]], [i], mk, color=col, ms=5 if mk == "o" else 4.4, mec="white", mew=0.5, zorder=3)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([lab for lab, _ in items])
        ax.set_ylim(len(items) - 0.5, -0.5)
        vals = [x for _, c in items for x in (c["critical"].get("recall"), c["critical"].get("precision")) if x is not None]
        ax.set_xlim(max(0.0, math.floor(min(vals + [0.8]) * 10) / 10 - 0.05), 1.02)
        ax.grid(axis="x", color="#E5EAEE", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("CRITICAL vs construction labels")
        legend_at(4.5, 0.02, [Line2D([], [], marker="o", color=F.TEAL, ls="", ms=5, label="recall"),
                              Line2D([], [], marker="D", color=F.NAVY, ls="", ms=4.4, label="precision")], 2)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "synthetic check\nnot available", ha="center", va="center", color=F.SLATE, fontsize=SIZE)
    tag(3.3, 0.04, "(c)")
    return fig


def draw_latency_vs_f2(inp: F.Inputs):
    """Seconds per note (log scale) against F2 of the final systems timed by the latency benchmark; marker area ~ peak
    memory; up and to the left is better."""
    rows = [r for r in F.latency_rows(inp) if r["f2"] is not None and r["s_per_note"]]
    if not rows:
        return None
    _style()
    for r in rows:
        r["label"] = PN.LATENCY_NAME.get(r["latency_name"], r["label"])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    fig.subplots_adjust(left=0.09, right=0.985)
    area = {r["label"]: 14 + 2.2 * (r["peak_gib"] or 1) for r in rows}
    for r in rows:
        ax.scatter([r["s_per_note"]], [r["f2"]], s=area[r["label"]], color=F.FAM_COL[r["family"]], alpha=0.85,
                   edgecolor="white", lw=0.6, marker=F.FAM_MARK[r["family"]], zorder=3)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    xs, ys = [r["s_per_note"] for r in rows], [r["f2"] for r in rows]
    ax.set_xlim(min(xs) / 2.5, max(xs) * 4)
    ax.set_ylim(max(0, min(ys) - 0.1), min(1.0, max(ys) + 0.1))
    ax.set_xlabel("seconds per note (log scale)")
    ax.set_ylabel("F2 (real_test)" if inp.split == "real_test" else "F2 (real_dev, dry run)")
    ax.grid(color="#E5EAEE", lw=0.5)
    ax.set_axisbelow(True)
    fams = [f for f in ("trained", "control", "prompted") if any(r["family"] == f for r in rows)]
    _fit_height(fig, 1.85, 0.42, [Line2D([], [], marker=F.FAM_MARK[f], color=F.FAM_COL[f], ls="", ms=5,
                                         label=FAM_NAME[f]) for f in fams], ax)
    F._place_labels(ax, sorted(((r["s_per_note"], r["f2"], r["label"], math.sqrt(area[r["label"]]) / 2) for r in rows),
                               key=lambda p: (-p[1], p[0])), fontsize=SMALL)
    return fig


# ---------------------------------------------------------------------------------------------------------- overview
class _Sheet:
    """A drawing surface in inches (x to the right, y downwards from the top) with measured text wrapping."""

    def __init__(self, width: float, height: float):
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.r = self.fig.canvas.get_renderer()

    def width_of(self, s: str, size: float, bold: bool = False) -> float:
        prop = FontProperties(family=plt.rcParams["font.family"], size=size, weight="bold" if bold else "normal")
        return self.r.get_text_width_height_descent(s, prop, ismath=False)[0] / self.fig.dpi

    def wrap(self, s: str, width: float, size: float, bold: bool = False) -> list[str]:
        lines, cur = [], ""
        for w in s.split():
            t = f"{cur} {w}".strip()
            if cur and self.width_of(t, size, bold) > width:
                lines.append(cur)
                cur = w
            else:
                cur = t
        return lines + ([cur] if cur else [])

    def para(self, x: float, y: float, width: float, s: str, size: float = SIZE, bold: bool = False, color=F.DARK,
             style: str = "normal", lead: float = 1.22, draw: bool = True) -> float:
        """Draw a wrapped paragraph whose first line's top is at y; return the y below its last line."""
        step = size * lead / 72
        for i, line in enumerate(self.wrap(s, width, size, bold)):
            if draw:
                self.ax.text(x, y + i * step, line, fontsize=size, fontweight="bold" if bold else "normal", color=color,
                             style=style, va="top", ha="left")
            y_end = y + (i + 1) * step
        return y_end if s else y

    def box(self, x: float, y: float, w: float, h: float, fill=PANEL, edge=BORDER) -> None:
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec=edge, lw=0.7,
                                         zorder=0))

    def arrow(self, x0: float, x1: float, y: float) -> None:
        self.ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>,head_length=0.35,head_width=0.2",
                                          mutation_scale=10, color=F.TEAL, lw=1.4, zorder=1))

    def arrow_down(self, x: float, y0: float, y1: float) -> None:
        self.ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>,head_length=0.35,head_width=0.2",
                                          mutation_scale=10, color=F.TEAL, lw=1.4, zorder=1))


def counts(inp: F.Inputs) -> dict:
    """Note counts of the data summary (data/processed/dataset_summary.json): synthetic in total and for training, real in
    total, real_dev and real_test; None where missing."""
    ds = inp["dataset"] or {}
    syn, real = ds.get("synthetic") or {}, ds.get("real_silver") or ds.get("real") or {}
    return {"syn": sum(v.get("notes", 0) for v in syn.values()) if syn else None,
            "train": (syn.get("train") or {}).get("notes"),
            "real": sum(v.get("notes", 0) for v in real.values()) if real else None,
            "dev": (real.get("real_dev") or {}).get("notes"), "test": (real.get("real_test") or {}).get("notes")}


def trained_beat_prompted(inp: F.Inputs) -> bool | None:
    """Did a system trained on our synthetic notes beat a prompted LLM significantly in any computed comparison (the
    primaries and the secondaries; a difference counts only when its interval excludes 0)? None without such a
    comparison."""
    trained = {"trained", "variant"}
    found = []
    rows = [(p["a"], p["b"], p.get("decision")) for p in inp.primaries() if p.get("available")]
    rows += [(r["a"], r["b"], r.get("direction")) for r in (inp.fa or {}).get("secondary") or [] if r.get("available")]
    for a, b, dec in rows:
        fa_, fb = inp.family(a), inp.family(b)
        if fa_ in trained and fb == "prompted":
            found.append(dec == "a_better")
        elif fb in trained and fa_ == "prompted":
            found.append(dec == "b_better")
    return any(found) if found else None


def _headline(inp: F.Inputs) -> tuple[str, str] | None:
    """(header, sentence) of the overview's result strip: only for the registered final analysis, never for a dry run. A
    non-significant point difference is never stated as a direction."""
    if not inp.fa or inp.dry_run:
        return None
    rows = inp.main_rows()
    best = F.best_system(inp)
    tr = [r for r in rows if r.family in ("trained", "variant")]
    bt, base = (max(tr, key=lambda r: r.m["f2"]).name if tr else None), inp.baseline()
    f2 = {n: (inp.op(n) or {}).get("f2") for n in (best, bt, base) if n}
    if not best or f2.get(best) is None:
        return None
    short = {n: PN.PAPER_SHORT.get(n) or inp.short(n) for n in f2}
    lab = (((inp.fa or {}).get("inputs") or {}).get("labels") or {}).get("test" if inp.split == "real_test" else "dev") or {}
    n_eval = (((lab.get("splits") or {}).get(inp.split) or {}).get("n_notes")
              or counts(inp)["test" if inp.split == "real_test" else "dev"])
    head = f"Result on the {n_eval} {inp.split} notes (AI-panel labels)"
    parts = [f"highest F2: {short[best]} {f2[best]:.3f}"]
    if bt and f2.get(bt) is not None and bt != best and f2.get(base) is not None:
        r = inp.secondary(bt, base)
        ns = " (no significant difference)" if r and r.get("direction") == "no_significant_difference" else ""
        parts.append(f"best trained: {short[bt]} {f2[bt]:.3f} vs the registered comparator {short[base]} "
                     f"{f2[base]:.3f}{ns}")
    if trained_beat_prompted(inp) is False and inp.family(best) == "prompted":
        return head, ("No model trained on our synthetic notes was significantly better than a prompted LLM on F2; "
                      + "; ".join(parts) + ".")
    return head, "; ".join(parts)[:1].upper() + "; ".join(parts)[1:] + "."


def draw_overview(inp: F.Inputs):
    """Figure 1: the task (input -> classifier -> output) and the study design; with the final analysis, its headline."""
    _style()
    s = _Sheet(WIDTH, 6.0)
    pad, gap = 0.08, 0.24
    # row 1: the task -- the note (left) -> the classifier, above the action-item list (right)
    w1 = 3.2
    x2, w2 = w1 + gap, WIDTH - w1 - gap
    y0 = 0.02
    chip_w = max(s.width_of(lab, SMALL, True) for lab, _ in EXAMPLES) + 0.1
    crit = [txt.rstrip(".") for lab, txt in EXAMPLES if lab == "CRITICAL"]
    for draw in (False, True):                          # measure, then draw with the same layout
        y = s.para(pad, y0 + pad, w1 - 2 * pad, "Input: a consultation note, statement by statement", SIZE, True, F.TEAL,
                   draw=draw) + 0.03
        for lab, txt in EXAMPLES:
            if draw:
                s.ax.text(pad, y, lab, fontsize=SMALL, fontweight="bold", color=F.TYPE_COL.get(lab, F.DARK), va="top")
            y = s.para(pad + chip_w, y, w1 - 2 * pad - chip_w, txt, SIZE, draw=draw) + 0.015
        y_note = s.para(pad, y + 0.01, w1 - 2 * pad, "Constructed examples; the four middle labels are look-alikes.",
                        SMALL, color=F.SLATE, style="italic", draw=draw) + pad
        y = s.para(x2 + pad, y0 + pad, w2 - 2 * pad, "Classifier: one decision per statement", SIZE, True, F.TEAL,
                   draw=draw) + 0.02
        y = s.para(x2 + pad, y, w2 - 2 * pad, "Must the family doctor act on this after discharge?", SIZE, True, F.NAVY,
                   draw=draw) + 0.03
        y_cls = s.para(x2 + pad, y, w2 - 2 * pad, "Trained on synthetic notes: BERT, LoRA-Qwen. Prompted: Llama-3.3-70B, "
                                                  "gpt-oss-120b.", SMALL, draw=draw) + pad
        y_out0 = y_cls + 0.2
        y = s.para(x2 + pad, y_out0 + pad, w2 - 2 * pad, "Output: the action-item list", SIZE,
                   True, F.TEAL, draw=draw) + 0.02
        for txt in crit:
            y = s.para(x2 + pad, y, w2 - 2 * pad, "✓ " + txt, SIZE, draw=draw) + 0.01
        y_out = s.para(x2 + pad, y + 0.01, w2 - 2 * pad, "✗ the look-alikes (left out of this list only)",
                       SIZE, color=F.SLATE, draw=draw) + pad
        bottom1 = max(y_note, y_out)
        if not draw:
            s.box(0, y0, w1, bottom1 - y0, fill=PANEL, edge=BORDER)
            s.box(x2, y0, w2, y_cls - y0, fill="white", edge=F.NAVY)
            s.box(x2, y_out0, w2, bottom1 - y_out0, fill=PANEL_TEAL, edge=BORDER_TEAL)
            s.arrow(w1 + 0.04, x2 - 0.04, (y0 + y_cls) / 2)
            s.arrow_down(x2 + w2 / 2, y_cls + 0.03, y_out0 - 0.03)
    h1 = bottom1 - y0
    # row 2: the study design
    n = counts(inp)
    n_syn, n_train, n_real, n_dev, n_test = n["syn"], n["train"], n["real"], n["dev"], n["test"]
    lvl = ((inp.fa or {}).get("settings") or {}).get("primary_level")
    judges = NUM_WORDS.get(len(F.JUDGES), str(len(F.JUDGES)))
    fmt = (lambda v: f"{v:,}" if isinstance(v, int) else "?")
    steps = [("Training data", f"{fmt(n_syn)} synthetic notes ({fmt(n_train)} for training); labels fixed before an LLM "
                               "writes the note; look-alikes planted next to action items."),
             ("Reference labels", f"{fmt(n_real)} real MTSamples notes, labelled by {judges} LLM judges in clinical "
                                  "roles, with deliberation."),
             ("Calibration and freeze", f"one max-F2 threshold per trained system on the {fmt(n_dev)} real_dev notes; "
                                        "all systems frozen."),
             ("Registered test", f"{fmt(n_test)} real_test notes, scored once; P1–P3 decided on F2"
                                 + (f" ({100 * lvl:.2f}% intervals)." if lvl else "."))]
    y2 = y0 + h1 + 0.13
    gap2 = 0.17
    weight = [len(head) + len(body) for head, body in steps]        # wider boxes for longer texts: similar heights
    ws = [(WIDTH - gap2 * (len(steps) - 1)) * k / sum(weight) for k in weight]
    xs = [sum(ws[:i]) + gap2 * i for i in range(len(steps))]
    hs = []
    for draw in (False, True):
        for x, w, (head, body) in zip(xs, ws, steps):
            yy = s.para(x + pad, y2 + pad, w - 2 * pad, head, SIZE, True, F.NAVY, draw=draw) + 0.02
            yy = s.para(x + pad, yy, w - 2 * pad, body, SMALL, draw=draw)
            if not draw:
                hs.append(yy + pad - y2)
        if not draw:
            h2 = max(hs)
            for i, (x, w) in enumerate(zip(xs, ws)):
                s.box(x, y2, w, h2, fill="white", edge=BORDER)
                if i:
                    s.arrow(x - gap2 + 0.02, x - 0.02, y2 + h2 / 2)
    bottom = y2 + h2
    # row 3: the registered result (final analysis only)
    hl = _headline(inp)
    if hl:
        y3 = bottom + 0.13
        for draw in (False, True):
            yy = s.para(pad, y3 + pad, WIDTH - 2 * pad, hl[0], SIZE, True, F.TEAL, draw=draw) + 0.02
            yy = s.para(pad, yy, WIDTH - 2 * pad, hl[1], SIZE, draw=draw)
            if not draw:
                s.box(0, y3, WIDTH, yy + pad - y3, fill=PANEL_TEAL, edge=BORDER_TEAL)
        bottom = yy + pad
    height = bottom + 0.02
    s.fig.set_size_inches(WIDTH, height)
    s.ax.set_ylim(height, 0)
    return s.fig


DRAW = {"overview": draw_overview, "main_results": draw_main_results, "primary_forest": draw_primary_forest,
        "fp_by_type": draw_fp_by_type, "panel": draw_panel, "latency_vs_f2": draw_latency_vs_f2}


def make_all(inp: F.Inputs, out: Path = OUT) -> dict[str, Path | None]:
    out = Path(out)
    res = {}
    for k, draw in DRAW.items():
        path = out / f"{k}.pdf"
        fig = draw(inp)
        res[k] = _save(fig, path, inp) if fig is not None else F._skip(path)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="folder the inputs are read from (default: the repository)")
    ap.add_argument("--analysis", default=None, help="final-analysis JSON to read instead of results/final/final_analysis.json")
    ap.add_argument("--out", default=None, help="output folder (default: <root>/paper/figures)")
    a = ap.parse_args(argv)
    inp = F.Inputs(a.root, analysis=a.analysis)
    out = Path(a.out) if a.out else inp.root / "paper" / "figures"
    for k, p in make_all(inp, out).items():
        shown = (p.relative_to(inp.root) if p.is_relative_to(inp.root) else p) if p else "not drawn (inputs missing)"
        print(f"{k:16s} {shown}")


if __name__ == "__main__":
    main()
