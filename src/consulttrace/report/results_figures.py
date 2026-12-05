"""Result figures for the midterm (read from results/metrics/*.json; never typed by hand).

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.report.results_figures
Writes reports/results/figures/*.png and reports/results/results_tables.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "results"
FIGS = OUT / "figures"
for f in ("Aptos.ttf", "Aptos-Bold.ttf", "Aptos-Italic.ttf"):
    p = Path.home() / "Library" / "Fonts" / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({"font.family": ["Aptos", "DejaVu Sans"], "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
                     "axes.edgecolor": "#7D8A94", "axes.labelcolor": "#243648", "xtick.color": "#243648", "ytick.color": "#243648",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 200})
NAVY, TEAL, SLATE = "#122538", "#138A90", "#64748B"
TYPE_COL = {"HISTORY": "#B45B52", "RULED_OUT": "#DEA548", "DONE_INPATIENT": "#8C5A9E", "INPATIENT_PLAN": "#3B6FB6", "OTHER": "#B8C2CC"}

# display names and families for the systems compared
SYSTEMS = {
    "rules_section": ("Rule R1: plan section", "rule"),
    "rules_section_cues@realdev": ("Rule R2: section + cues", "rule"),
    "tfidf_lr@realdev": ("TF-IDF + LR (synthetic train)", "trained"),
    "tfidf_lr_no_distractors@realdev": ("TF-IDF + LR, no look-alikes", "ablation"),
    "bioclinicalbert@realdev": ("Bio_ClinicalBERT (synthetic train)", "trained"),
    "bioclinicalbert_no_distractors@realdev": ("Bio_ClinicalBERT, no look-alikes", "ablation"),
    "llm_llama70b_zero": ("Llama-3.3-70B zero-shot", "llm"),
    "llm_llama70b_few": ("Llama-3.3-70B few-shot", "llm"),
    "llm_gptoss120b_zero": ("gpt-oss-120B zero-shot", "llm"),
    "llm_llama70b_rules_zero": ("Llama-3.3-70B zero-shot + labelling rules", "llm"),
    "llm_qwen2.5-1.5b_zero": ("Qwen2.5-1.5B zero-shot (JSON prompt)", "llm"),
    "llm_qwen2.5-1.5b_few": ("Qwen2.5-1.5B few-shot (JSON prompt)", "llm"),
    "qwen2.5-1.5b_yesno_zero@realdev": ("Qwen2.5-1.5B zero-shot (yes/no)", "llm"),
    "qwen2.5-1.5b_lora@realdev": ("Qwen2.5-1.5B + LoRA (synthetic train)", "trained"),
}
FAM_COL = {"rule": "#7D8A94", "trained": TEAL, "ablation": "#7FC6C9", "llm": "#2F4A6B"}  # no label hues
SYS_PALETTE = [NAVY, TEAL, "#7FC6C9", "#7D8A94", "#2F4A6B", "#A9B4BE"]  # systems; distinct from the 5 label colours
FAM_MARK = {"rule": "s", "trained": "o", "ablation": "o", "llm": "D"}


def load() -> dict:
    out = {}
    for p in (ROOT / "results" / "metrics").glob("*.json"):
        try:
            out[p.stem] = json.loads(p.read_text())
        except Exception:
            pass
    return out


def get(m: dict, model: str, split: str) -> dict | None:
    try:
        return m[model]["splits"][split]
    except KeyError:
        return None


def fig_real_pr(m: dict) -> None:
    """Precision vs recall of every system on the real test notes; points are numbered and named in a key (no overlapping labels)."""
    pts = [(key, name, fam, r) for key, (name, fam) in SYSTEMS.items() if (r := get(m, key, "real_test"))]
    if not pts:
        return
    pts.sort(key=lambda x: -((x[3].get("f2") or 0)))
    fig = plt.figure(figsize=(11.6, 5.1))
    ax = fig.add_axes((0.07, 0.12, 0.52, 0.8))
    for i, (key, name, fam, r) in enumerate(pts, 1):
        ci = r.get("ci95", {}).get("recall")
        err = None if not ci else [[r["recall"] - ci[0]], [ci[1] - r["recall"]]]
        ax.errorbar(r["precision"], r["recall"], yerr=err, fmt=FAM_MARK[fam], ms=15, color=FAM_COL[fam], ecolor=FAM_COL[fam],
                    elinewidth=1, capsize=3, alpha=0.9)
        ax.text(r["precision"], r["recall"], str(i), ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    ax.set_xlabel("Precision (share of flags that are truly critical)", fontsize=12)
    ax.set_ylabel("Recall of critical recommendations", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.set_title("Real test notes (60), each system at its dev-chosen threshold", loc="left", fontsize=13)
    key_ax = fig.add_axes((0.62, 0.12, 0.37, 0.8))
    key_ax.axis("off")
    n = len(pts)
    for i, (key, name, fam, r) in enumerate(pts, 1):
        y = 1 - (i - 0.5) / max(n, 12)
        key_ax.plot([0.02], [y], FAM_MARK[fam], ms=13, color=FAM_COL[fam], transform=key_ax.transAxes, clip_on=False)
        key_ax.text(0.02, y, str(i), ha="center", va="center", fontsize=9, color="white", fontweight="bold", transform=key_ax.transAxes)
        key_ax.text(0.08, y, f"{name}  ·  F2 {r.get('f2', 0):.2f}", va="center", fontsize=11, color=NAVY, transform=key_ax.transAxes)
    fig.savefig(FIGS / "fig_real_precision_recall.png")
    plt.close(fig)


SHORT = {"rules_section": "Rule R1\n(plan section)", "llm_llama70b_zero": "Llama-70B\nzero-shot", "llm_llama70b_few": "Llama-70B\nfew-shot",
         "llm_gptoss120b_zero": "gpt-oss-120B\nzero-shot", "qwen2.5-1.5b_lora@realdev": "Qwen-1.5B\n+ LoRA",
         "qwen2.5-1.5b_yesno_zero@realdev": "Qwen-1.5B\nzero-shot", "bioclinicalbert@realdev": "Bio_Clinical-\nBERT",
         "tfidf_lr@realdev": "TF-IDF\n+ LR", "tfidf_lr": "TF-IDF\n+ LR", "bioclinicalbert": "Bio_Clinical-\nBERT",
         "tfidf_lr_no_distractors": "TF-IDF\nno look-alikes", "bioclinicalbert_no_distractors": "BERT\nno look-alikes",
         "tfidf_lr_no_distractors@realdev": "TF-IDF\nno look-alikes", "bioclinicalbert_no_distractors@realdev": "BERT\nno look-alikes"}
TYPE_NAME = {"INPATIENT_PLAN": "IN-HOSPITAL PLAN", "DONE_INPATIENT": "DONE IN HOSPITAL", "RULED_OUT": "RULED OUT",
             "HISTORY": "HISTORY", "OTHER": "OTHER"}


def fig_fp_by_type(m: dict, models: list[str], split: str = "real_test", name: str = "fig_fp_by_type_real.png",
                   size: tuple = (6.5, 3.5)) -> None:
    """Slide-sized (6.5 x 3.5 in, text >= 12 pt): share of each look-alike type flagged as critical, per system."""
    types = ["INPATIENT_PLAN", "DONE_INPATIENT", "RULED_OUT", "HISTORY", "OTHER"]
    models = [k for k in models if get(m, k, split)]
    if not models:
        return
    fig, ax = plt.subplots(figsize=size)
    w = 0.8 / len(types)
    n_of = get(m, models[0], split)["fp_by_type"]
    for j, t in enumerate(types):
        vals = [(get(m, k, split)["fp_by_type"][t]["rate"] or 0) for k in models]
        cis = [get(m, k, split)["fp_by_type"][t].get("ci95") or [None, None] for k in models]
        xs = [i + (j - len(types) / 2) * w + w / 2 for i in range(len(models))]
        ax.bar(xs, vals, width=w, color=TYPE_COL[t], label=f"{TYPE_NAME[t]} ({n_of[t]['n']:,})")
        lo = [max(0.0, v - c[0]) if c[0] is not None else 0 for v, c in zip(vals, cis)]
        hi = [max(0.0, c[1] - v) if c[1] is not None else 0 for v, c in zip(vals, cis)]
        if any(c[0] is not None for c in cis):
            ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="#4A5560", elinewidth=0.9, capsize=1.5)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([SHORT.get(k, k) for k in models], fontsize=12)
    ax.set_ylabel("share wrongly\nflagged critical", fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    top = max(0.1, max(((get(m, k, split)["fp_by_type"][t].get("ci95") or [0, 0])[1] or (get(m, k, split)["fp_by_type"][t]["rate"] or 0))
                       for k in models for t in types))
    ax.set_ylim(0, min(1.0, round(top * 1.15 + 0.05, 1)))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=12, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.0,
              columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / name)
    plt.close(fig)


def fig_robustness(m: dict, models: list[str]) -> None:
    splits = [("test_id", "Synthetic test\n(unseen scenarios)"), ("test_ood_generator", "Held-out\ngenerator"),
              ("test_ood_specialty", "Held-out\nspecialties"), ("real_test", "Real notes\n(MTSamples)")]
    models = [k for k in models if any(get(m, k, s) for s, _ in splits)]
    if not models:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, metric, title in ((axes[0], "recall", "Recall"), (axes[1], "f2", "F2 (primary metric)")):
        for k in models:
            name, fam = SYSTEMS.get(k, (k, "trained"))
            ys = [((get(m, k, f"{s}@llm60") or get(m, k, s)) or {}).get(metric) for s, _ in splits]
            xs = [i for i, y in enumerate(ys) if y is not None]
            ax.plot(xs, [ys[i] for i in xs], marker=FAM_MARK[fam], color=FAM_COL[fam], lw=2 if fam != "rule" else 1.2,
                    label=name, alpha=0.9)
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels([l for _, l in splits], fontsize=9.5)
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1.02)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Recall and F2 from synthetic test sets to real notes (thresholds from synthetic dev; synthetic columns on the "
                 "common 60-note samples)", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_robustness_splits.png")
    plt.close(fig)


GROUP_NAMES = {"core": "training specialties", "heldout": "held-out (infectious disease, psychiatry)", "other": "other specialties"}
GROUP_TICK = {"core": "training\nspecialties", "heldout": "held-out: infectious\ndisease, psychiatry", "other": "other\nspecialties"}


def fig_by_group(m: dict, models: list[str], split: str = "real_test", size: tuple = (5.35, 3.5)) -> None:
    """Recall of CRITICAL by specialty group on the real test notes (per-group performance); slide-sized."""
    models = [k for k in models if get(m, k, split) and get(m, k, split).get("by_group")]
    if not models:
        return
    groups = [g for g in ("core", "heldout", "other") if any(g in get(m, k, split)["by_group"] for k in models)]
    fig, ax = plt.subplots(figsize=size)
    w = 0.8 / len(models)
    pal = iter(SYS_PALETTE[1:] + SYS_PALETTE[:1])
    for j, k in enumerate(models):
        bg = get(m, k, split)["by_group"]
        vals = [(bg.get(g) or {}).get("recall") or 0 for g in groups]
        cis = [((bg.get(g) or {}).get("ci95") or {}).get("recall") or [None, None] for g in groups]
        xs = [i + (j - len(models) / 2) * w + w / 2 for i in range(len(groups))]
        lab = SHORT.get(k, k).replace("-\n", "").replace("\n", " ")
        if k.startswith("rules_section"):  # the reference rule: hatched outline (navy and dark slate looked alike)
            ax.bar(xs, vals, width=w, color="white", edgecolor=NAVY, hatch="///", linewidth=0.8, label=lab)
        else:
            ax.bar(xs, vals, width=w, color=next(pal), label=lab)
        lo = [max(0.0, v - c[0]) if c[0] is not None else 0 for v, c in zip(vals, cis)]
        hi = [max(0.0, c[1] - v) if c[1] is not None else 0 for v, c in zip(vals, cis)]
        if any(c[0] is not None for c in cis):
            ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="#4A5560", elinewidth=0.9, capsize=1.5)
    any_bg = get(m, models[0], split)["by_group"]
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{GROUP_TICK[g]}\n{(any_bg.get(g) or {}).get('n_notes', '?')} notes · "
                        f"{(any_bg.get(g) or {}).get('n_critical', '?')} crit." for g in groups], fontsize=12)
    ax.set_ylabel("recall of CRITICAL", fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=12, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.0,
              columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "fig_by_group_real.png")
    plt.close(fig)


# One label per pair, used by the figure AND the deck; (key, label, short A, short B)
COMPARISONS = [
    ("qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev", "Same Qwen-1.5B: LoRA-trained vs zero-shot", "LoRA", "zero-shot"),
    ("bioclinicalbert@realdev:llm_llama70b_zero", "BERT (110M, trained) vs Llama-70B zero-shot", "BERT", "Llama-70B"),
    ("bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev", "BERT with vs without look-alikes in training", "with",
     "without"),
    ("qwen2.5-1.5b_lora@realdev:llm_llama70b_zero", "Qwen-1.5B + LoRA vs Llama-70B zero-shot", "LoRA", "Llama-70B"),
    ("bioclinicalbert@realdev:llm_llama70b_few", "BERT vs Llama-70B few-shot", "BERT", "Llama-70B few-shot"),
    ("bioclinicalbert@realdev:llm_gptoss120b_zero", "BERT vs gpt-oss-120B zero-shot", "BERT", "gpt-oss"),
    ("tfidf_lr@realdev:tfidf_lr_no_distractors@realdev", "TF-IDF with vs without look-alikes in training", "with", "without"),
    ("bioclinicalbert@realdev:llm_llama70b_rules_zero", "BERT vs Llama-70B told our labelling rules", "BERT", "Llama-70B + rules"),
    ("llm_llama70b_rules_zero:llm_llama70b_zero", "Llama-70B with vs without our labelling rules", "with rules", "without"),
    ("qwen2.5-1.5b_lora@realdev:llm_gptoss120b_zero", "Qwen-1.5B + LoRA vs gpt-oss-120B zero-shot", "LoRA", "gpt-oss"),
]
RQ_KEYS = [k for k, *_ in COMPARISONS[:3]]
RQ_BOX_EXTRA = [COMPARISONS[3][0]]  # shown in the RQ slide's box (exploratory), not in its figure
LABEL = {k: lab for k, lab, *_ in COMPARISONS}
SHORT_AB = {k: (a, b) for k, _, a, b in COMPARISONS}
VERDICT_COL = {"a": TEAL, "b": "#A23B3B", "none": SLATE}


def verdict(lo: float, hi: float) -> str:
    return "a" if lo > 0 else ("b" if hi < 0 else "none")


def inconclusive_pairs() -> set:
    """Look-alike ablations whose sign flips across the three lenses (real-dev threshold, synthetic-dev thresholds, PR-AUC):
    drawn grey and labelled 'inconclusive', whatever the real-dev interval says."""
    p = ROOT / "results" / "metrics" / "sensitivity_real_test.json"
    lenses = ((json.loads(p.read_text()) if p.exists() else {}).get("exploratory_ablation_lenses") or {}).get("pairs") or {}
    out = set()
    for pair, al in lenses.items():
        signs = set()
        for lens, key in (("real_dev_threshold", "delta_f2"), ("synthetic_dev_threshold", "delta_f2"), ("pr_auc", "delta_pr_auc")):
            d = (al.get(lens) or {}).get(key) or {}
            if d.get("ci95"):
                signs.add(verdict(*d["ci95"]))
        if {"a", "b"} <= signs:
            a, b = pair.split(":")
            out.add(f"{a}@realdev:{b}@realdev")
    return out


def fig_comparisons(split: str = "real_test", keys: list[str] | None = None, name: str | None = None, compact: bool = False) -> None:
    """Forest plot of paired differences A - B (recall, precision, F2). keys=None draws every available pair."""
    p = ROOT / "results" / "metrics" / f"comparisons_{split}.json"
    if not p.exists():
        return
    cmp_ = json.loads(p.read_text())
    rows = [(k, LABEL[k], cmp_[k]) for k, *_ in COMPARISONS if k in cmp_ and (keys is None or k in keys)]
    if not rows:
        return
    rows.sort(key=lambda x: not x[2].get("primary"))
    incon = inconclusive_pairs()
    fig, axes = plt.subplots(1, 3, figsize=(12.0, (0.42 * len(rows) + 0.95) if compact else (0.62 * len(rows) + 1.4)), sharey=True)
    for ax, (m, title) in zip(axes, (("f2", "Δ F2 (primary metric)"), ("recall", "Δ recall"), ("precision", "Δ precision"))):
        for i, (k, lab, r) in enumerate(rows):
            d = r.get(f"delta_{m}")
            if not d:
                continue
            lo, hi = d["ci_bonferroni2"] if (r.get("primary") and m == "f2") else d["ci95"]
            col = SLATE if k in incon else VERDICT_COL[verdict(lo, hi)]
            ax.plot([lo, hi], [i, i], color=col, lw=3.2 if r.get("primary") else 2.2, solid_capstyle="round")
            ax.plot([d["value"]], [i], "o", color=col, ms=8 if r.get("primary") else 6)
        ax.axvline(0, color="#7D8A94", lw=1, ls="--")
        ax.set_title(title, fontsize=14)
        ax.tick_params(axis="x", labelsize=12)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([("★ " if r.get("primary") else "") + lab + (" (inconclusive)" if k in incon else "")
                             for k, lab, r in rows], fontsize=12)
    for t, (_, _, r) in zip(axes[0].get_yticklabels(), rows):
        if r.get("primary"):
            t.set_fontweight("bold")
    axes[0].invert_yaxis()
    fig.text(0.99, 0.01, "★ registered primary (F2 interval Bonferroni 97.5%); others exploratory (95%). Teal: A better · red: B "
                         "better · grey: not distinguishable" + (" or inconclusive across thresholds" if incon & {k for k, *_ in rows} else ""),
             ha="right", fontsize=11, color=SLATE)
    fig.tight_layout(rect=(0, 0.07 if len(rows) > 3 else 0.1, 1, 1))
    fig.savefig(FIGS / (name or f"fig_comparisons_{split}.png"))
    plt.close(fig)


def tables(m: dict) -> None:
    lines = ["| System | Split | Recall | 95% CI | Precision | F1 | Notes fully captured | FP / note |", "|---|---|---|---|---|---|---|---|"]
    for key, (name, _) in SYSTEMS.items():
        for sp in ("test_id", "test_ood_generator", "test_ood_specialty", "real_test"):
            r = get(m, key, sp)
            if not r:
                continue
            ci = r.get("ci95", {}).get("recall")
            lines.append(f"| {name} | {sp} | {r['recall']:.3f} | {'' if not ci else f'{ci[0]:.2f}–{ci[1]:.2f}'} | {r['precision']:.3f} | "
                         f"{r['f1']:.3f} | {'' if r['note_complete_capture'] is None else f'{r['note_complete_capture']:.2f}'} | {r['fp_per_note']:.2f} |")
    (OUT / "results_tables.md").write_text("# Results tables (generated)\n\n" + "\n".join(lines) + "\n")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    m = load()
    fig_real_pr(m)
    key = ["rules_section", "llm_llama70b_zero", "qwen2.5-1.5b_yesno_zero@realdev", "qwen2.5-1.5b_lora@realdev", "bioclinicalbert@realdev"]
    fig_fp_by_type(m, key, size=(6.5, 3.2))  # slide 15: shorter, so the findings box fits below
    fig_fp_by_type(m, ["tfidf_lr", "tfidf_lr_no_distractors", "bioclinicalbert", "bioclinicalbert_no_distractors"],
                   split="test_id", name="fig_ablation_fp_synthetic.png")
    fig_fp_by_type(m, ["tfidf_lr@realdev", "tfidf_lr_no_distractors@realdev", "bioclinicalbert@realdev", "bioclinicalbert_no_distractors@realdev"],
                   split="real_test", name="fig_ablation_fp_real.png")
    fig_robustness(m, ["rules_section", "tfidf_lr", "bioclinicalbert", "qwen2.5-1.5b_lora", "llm_llama70b_zero", "llm_llama70b_few",
                       "qwen2.5-1.5b_yesno_zero"])
    fig_comparisons("real_test")
    fig_comparisons("real_test", keys=RQ_KEYS, name="fig_comparisons_rq.png", compact=True)
    fig_by_group(m, ["rules_section", "llm_llama70b_zero", "qwen2.5-1.5b_yesno_zero@realdev", "qwen2.5-1.5b_lora@realdev",
                     "bioclinicalbert@realdev"], size=(5.35, 3.2))
    tables(m)
    print(sorted(p.name for p in FIGS.glob("*.png")))


if __name__ == "__main__":
    main()
