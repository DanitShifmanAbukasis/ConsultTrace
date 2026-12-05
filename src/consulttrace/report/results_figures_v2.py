"""Revision v2 of the two paired-comparison forest plots used by the v2 decks (decision D31).

Changes from results_figures.fig_comparisons (v1, left unchanged, so the v1 figures and decks stay reproducible):
  * no "not distinguishable" / "inconclusive" wording: a non-significant difference is "no significant difference detected",
    which is not evidence of equivalence;
  * the look-alike ablation keeps the colour of its real-dev verdict (it is significant at the real-dev threshold) and is
    labelled "threshold-dependent" (its sign reverses with synthetic-dev thresholds), instead of being greyed out.
Outputs (new files): reports/results/figures/fig_comparisons_rq_v2.png and fig_comparisons_real_test_v2.png.

Usage:  PYTHONPATH=src python -m consulttrace.report.results_figures_v2
"""
from __future__ import annotations

import json
from pathlib import Path

from consulttrace.report import results_figures as RF  # sets the shared matplotlib style
from matplotlib import font_manager

plt = RF.plt

# Aptos (the slides' font) outside macOS: Microsoft Office keeps it in the per-user cloud-font cache on Windows.
for _d in (Path.home() / "AppData" / "Local" / "Microsoft" / "FontCache" / "4" / "CloudFonts" / "Aptos",):
    if _d.is_dir():
        for _f in _d.glob("*.ttf"):
            try:
                font_manager.fontManager.addfont(str(_f))
            except Exception:  # a font file matplotlib cannot read is skipped
                pass


def fig_comparisons_v2(split: str = "real_test", keys: list[str] | None = None, name: str | None = None,
                       compact: bool = False) -> Path | None:
    p = RF.ROOT / "results" / "metrics" / f"comparisons_{split}.json"
    if not p.exists():
        return None
    cmp_ = json.loads(p.read_text())
    rows = [(k, RF.LABEL[k], cmp_[k]) for k, *_ in RF.COMPARISONS if k in cmp_ and (keys is None or k in keys)]
    if not rows:
        return None
    rows.sort(key=lambda x: not x[2].get("primary"))
    thr_dep = RF.inconclusive_pairs()  # sign differs across real-dev threshold / synthetic-dev thresholds / PR-AUC
    fig, axes = plt.subplots(1, 3, figsize=(12.0, (0.42 * len(rows) + 0.95) if compact else (0.62 * len(rows) + 1.4)), sharey=True)
    for ax, (m, title) in zip(axes, (("f2", "Δ F2 (primary metric)"), ("recall", "Δ recall"), ("precision", "Δ precision"))):
        for i, (k, lab, r) in enumerate(rows):
            d = r.get(f"delta_{m}")
            if not d:
                continue
            lo, hi = d["ci_bonferroni2"] if (r.get("primary") and m == "f2") else d["ci95"]
            col = RF.VERDICT_COL[RF.verdict(lo, hi)]
            ax.plot([lo, hi], [i, i], color=col, lw=3.2 if r.get("primary") else 2.2, solid_capstyle="round")
            ax.plot([d["value"]], [i], "o", color=col, ms=8 if r.get("primary") else 6)
        ax.axvline(0, color="#7D8A94", lw=1, ls="--")
        ax.set_title(title, fontsize=14)
        ax.tick_params(axis="x", labelsize=12)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([("★ " if r.get("primary") else "") + lab + (" (threshold-dependent)" if k in thr_dep else "")
                             for k, lab, r in rows], fontsize=12)
    for t, (_, _, r) in zip(axes[0].get_yticklabels(), rows):
        if r.get("primary"):
            t.set_fontweight("bold")
    axes[0].invert_yaxis()
    note = ("★ registered primary (F2: Bonferroni 97.5%); others exploratory (95%) · teal: A better · red: B better · "
            "grey: no significant difference (not equivalence)")
    two = bool(thr_dep & {k for k, *_ in rows})
    if two:
        note += ("\n" "threshold-dependent: significant at the real-dev threshold; the sign reverses with "
                 "synthetic-dev thresholds")
    fig.text(0.99, 0.01, note, ha="right", va="bottom", fontsize=10.5, color=RF.SLATE, linespacing=1.4)
    fig.tight_layout(rect=(0, (0.1 if two else 0.07) if len(rows) > 3 else (0.2 if two else 0.12), 1, 1))
    out = RF.FIGS / (name or f"fig_comparisons_{split}_v2.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    print(fig_comparisons_v2("real_test", name="fig_comparisons_real_test_v2.png"))
    print(fig_comparisons_v2("real_test", keys=RF.RQ_KEYS, name="fig_comparisons_rq_v2.png", compact=True))


if __name__ == "__main__":
    main()
