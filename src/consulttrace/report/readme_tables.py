"""Insert the generated blocks into README.md: the main results at a glance (GLANCE markers), the dataset splits
(DATASET_TABLE markers), the results table (RESULTS_TABLE markers) and the findings in words (FINDINGS markers);
numbers come from data/processed, results/metrics, results/error_analysis and the deck helpers.

Revision v2 (2026-12-01): the wording follows the v2 decks (deck_results_v2 / build_midterm_deck_v2): no equivalence claims,
the fine-tuning result with its threshold and seed conditions, the look-alike result at the reported operating point, the
parse-failure note (a lower bound for recall only); README.md is read and written as UTF-8 with LF line endings."""
from __future__ import annotations

import json
import re
from pathlib import Path

from consulttrace.report.deck_results_v2 import DISPLAY, REAL_ONLY, SYS_SHORT, display_name
from consulttrace.report.results_figures import LABEL

ROOT = Path(__file__).resolve().parents[3]
MODELS = ["majority", "rules_section", "rules_section_cues@realdev", "llm_qwen2.5-1.5b_zero", "llm_qwen2.5-1.5b_few",
          "qwen2.5-1.5b_yesno_zero@realdev", "llm_llama70b_zero", "llm_llama70b_few", "llm_llama70b_rules_zero", "llm_gptoss120b_zero",
          "tfidf_lr@realdev",
          "tfidf_lr_no_distractors@realdev", "qwen2.5-1.5b_lora@realdev", "bioclinicalbert@realdev", "bioclinicalbert_no_distractors@realdev"]


def _parse_note() -> str:
    """Disclose unparseable LLM replies: those notes are scored 'not critical' (nothing flagged), which can only
    lower recall; precision and F2 can move either way, so only the recall of those rows is a lower bound."""
    from consulttrace.report.deck_results_v2 import _llm_failures
    from consulttrace.report.build_midterm_deck_v2 import Ctx
    f = _llm_failures(Ctx(), ["llm_qwen2.5-1.5b_zero", "llm_qwen2.5-1.5b_few", "llm_llama70b_zero", "llm_llama70b_few",
                              "llm_gptoss120b_zero", "llm_llama70b_rules_zero"])
    return (f" Real-test notes whose LLM reply could not be parsed (mostly cut off at the 200-token cap) are scored as not critical "
            f"(nothing flagged in that note): this can only lower recall, so the recall of those rows is a lower bound; precision and F2 "
            f"can move either way. Affected: {f}." if f else "")


def main() -> None:
    def get(model, split, key):
        # synthetic splits: the base model (an "@realdev" variant only re-thresholds the real splits), as in the deck
        name = model if split.startswith("real") else model.split("@")[0]
        p = ROOT / "results" / "metrics" / f"{name}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text()).get("splits", {}).get(split, {}).get(key)
    lines = ["| System | Synthetic test R / P | Held-out writer R / P | Held-out specialties R / P | **Real test F2** | Real recall [95% CI] "
             "| Real P | FP / note |", "|---|---|---|---|---|---|---|---|"]
    fmt = lambda x, nd=2: "—" if x is None else f"{x:.{nd}f}"  # noqa: E731
    for m in MODELS:
        if get(m, "real_test", "recall") is None and get(m, "test_id", "recall") is None:
            continue
        cells = []
        for sp in ("test_id", "test_ood_generator", "test_ood_specialty"):
            spx = f"{sp}@llm60" if get(m, f"{sp}@llm60", "recall") is not None else sp
            r, p = get(m, spx, "recall"), get(m, spx, "precision")
            p_ = "—" if get(m, spx, "n_pred_critical") == 0 else fmt(p)  # precision undefined when nothing is flagged
            cells.append("n/a" if m in REAL_ONLY else ("—" if r is None else f"{r:.2f} / {p_}"))
        r = get(m, "real_test", "recall")
        ci = (get(m, "real_test", "ci95") or {}).get("recall")
        rr = "—" if r is None else (f"{r:.2f} [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else f"{r:.2f}")
        lines.append(f"| {SYS_SHORT.get(m, DISPLAY.get(m, m))} | {' | '.join(cells)} | **{fmt(get(m, 'real_test', 'f2'))}** | {rr} | "
                     f"{'—' if get(m, 'real_test', 'n_pred_critical') == 0 else fmt(get(m, 'real_test', 'precision'))} | "
                     f"{fmt(get(m, 'real_test', 'fp_per_note'), 1)} |")
    note = ("\n\nPrimary metric: F2 of CRITICAL on the real test notes (a recall-weighted F-score, β = 2). R / P = recall / precision "
            "of CRITICAL statements. FP / note = false alarms per note (any non-critical statement flagged, OTHER included). Real labels "
            "are silver (see §4.2). Trained systems use synthetic train only; the real columns use thresholds from the 20 silver-labelled "
            "real dev notes (limited target-domain calibration, not zero-shot transfer). n/a: gpt-oss wrote synthetic training notes, so it "
            "is scored on real notes only. Synthetic columns: every system on the same "
            "seeded 60-note sample per split (the large LLMs' budget; full-split metrics for the other systems are in the metrics files). "
            "Full metrics: `results/metrics/*.json`, `results/metrics/summary.csv`." + _parse_note() + "\n")
    cp = ROOT / "results" / "metrics" / "comparisons_real_test.json"
    if cp.exists():
        cmp_ = json.loads(cp.read_text())
        note += ("\n**Paired comparisons on the 60 real test notes** (difference A − B, note-level paired bootstrap). ★ = primary, "
                 "registered in `configs/primary_comparisons.yaml` before any result of the compared systems (decided on F2; all three intervals of a ★ row are "
                 "Bonferroni-adjusted 97.5%); all other rows are exploratory (95%). A difference is called only when the interval "
                 "excludes 0; an interval that includes 0 means no significant difference was detected, not that the systems are "
                 "equivalent (no equivalence test was run).\n\n"
                 "| A − B | Δ recall | Δ precision | Δ F2 |\n|---|---|---|---|\n")
        cell = lambda d, k="ci95": f"{d['value']:+.2f} [{d[k][0]:+.2f}, {d[k][1]:+.2f}]"  # noqa: E731
        for k, r in sorted(cmp_.items(), key=lambda kv: not kv[1].get("primary")):
            a_, b_ = k.split(":")
            f2 = cell(r["delta_f2"], "ci_bonferroni2" if r.get("primary") else "ci95") if "delta_f2" in r else "—"
            lab = LABEL.get(k) or f"{display_name(a_)} vs {display_name(b_)}"
            ck = "ci_bonferroni2" if r.get("primary") else "ci95"
            note += (f"| {'★ ' if r.get('primary') else ''}{lab} | {cell(r['delta_recall'], ck)} | "
                     f"{cell(r['delta_precision'], ck)} | {f2} |\n")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    new = re.sub(r"(<!-- RESULTS_TABLE_START -->).*?(<!-- RESULTS_TABLE_END -->)",
                 lambda m_: m_.group(1) + "\n" + "\n".join(lines) + note + m_.group(2), readme, flags=re.S)
    if "<!-- FINDINGS_START -->" not in new:
        new = new.replace("<!-- RESULTS_TABLE_END -->", "<!-- RESULTS_TABLE_END -->\n\n<!-- FINDINGS_START -->\n<!-- FINDINGS_END -->", 1)
    fnd = findings()
    new = re.sub(r"(<!-- FINDINGS_START -->).*?(<!-- FINDINGS_END -->)", lambda m_: m_.group(1) + "\n" + fnd + m_.group(2), new,
                 flags=re.S)
    for marker, block in (("GLANCE", glance()), ("DATASET_TABLE", dataset_table())):
        new = re.sub(rf"(<!-- {marker}_START -->).*?(<!-- {marker}_END -->)", lambda m_: m_.group(1) + "\n" + block + m_.group(2),
                     new, flags=re.S)
    (ROOT / "README.md").write_text(new, encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(fnd)


def findings() -> str:
    """The first answers in words, from the same helpers as the deck (research question, sensitivity, seeds, errors)."""
    from consulttrace.report import deck_results_v2 as R
    from consulttrace.report.build_midterm_deck_v2 import Ctx
    c = Ctx()
    rq = R._rq_items(c)
    if not rq:
        return ""
    out = ["**What the first results say** (exploratory: silver labels, 60 real test notes already scored during development; this "
           "block is generated from the result "
           "files by `consulttrace.report.readme_tables`):", "",
           "- **Research question** — paired differences A − B on the real test notes:"]
    out += [f"  - {a.strip().rstrip(':')}: {b}" for a, b in rq]
    sens = R._sens_items(c)
    if sens:
        out.append("- **Pre-registered sensitivity analyses** (decisions D25/D26; secondary: they do not override the registered "
                   "decision — note the synthetic-dev threshold check):")
        out += [f"  - {a.strip().rstrip(':')}: {b}" for a, b in sens]
    for name, sd, of, vs, which in (("BERT", R._seed_deltas(c), R.SEED_OF, "Llama-70B", "bert"),
                                    ("LoRA", R._seed_deltas(c, R.LORA_SEED_KEYS, "qwen2.5-1.5b_yesno_zero@realdev"), R.LORA_SEED_OF,
                                     "the same Qwen zero-shot", "lora")):
        h = R._seed_hold(c, which)
        if h:
            out.append(f"- **Robustness across {name} seeds** " + "/".join(str(of[k]) for k, _, _ in sd) + f": ΔF2 vs {vs} "
                       + " / ".join(f"{v:+.2f}" for _, v, _ in sd) + f" (95% CI excludes 0 in {h['k']} of {h['n']}; exploratory — "
                       "the registered decision uses seed 13).")
    for lab, txt in R._ensemble_items(c):
        out.append(f"- **{lab.strip().rstrip(':')}:** {txt}.")
    gap = [(R.SYS_SHORT.get(k + "@realdev", k), c.m(k, "test_id", "f2"), c.m(k + "@realdev", "real_test", "f2"))
           for k in ("bioclinicalbert", "qwen2.5-1.5b_lora")]
    gap = [g for g in gap if None not in g]
    if gap:
        out.append("- **Synthetic → real gap:** F2 on the synthetic test split vs the real test notes — "
                   + "; ".join(f"{n} {a:.2f} → {b:.2f}" for n, a, b in gap)
                   + ". Synthetic scores do not carry over fully to real notes; the two settings also differ in label provenance "
                     "(planted vs LLM silver), prevalence, note style and threshold source.")
    summ = (c.err or {}).get("summary") or []
    if summ:
        out.append("- **Error analysis** (20 real dev notes only; test errors are never read): " + " ".join(summ[:2])
                   + " Details: `results/error_analysis/error_analysis_public.md`.")
    return "\n".join(out) + "\n"


def _verdict(pair: str) -> str | None:
    """'a' / 'b' when the ΔF2 interval excludes 0 (registered pairs: Bonferroni interval), 'none' otherwise."""
    from consulttrace.report import deck_results_v2 as R
    r = R._cmp(pair)
    if not r.get("delta_f2"):
        return None
    lo, hi = r["delta_f2"]["ci_bonferroni2" if r.get("primary") else "ci95"]
    return "a" if lo > 0 else "b" if hi < 0 else "none"


PAIR_TRAIN = "qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev"  # registered primary 1 (same model, trained vs not)
PAIR_PROMPT = "bioclinicalbert@realdev:llm_llama70b_zero"  # registered primary 2 (trained BERT vs prompted Llama-70B)


def glance() -> str:
    """The main results in five lines, for the top of the README (same helpers and files as the slides)."""
    from consulttrace.report import deck_results_v2 as R
    from consulttrace.report.build_midterm_deck_v2 import Ctx
    c = Ctx()
    syn, real = c.ds.get("synthetic", {}) or {}, c.ds.get("real_silver", {}) or {}
    rd, rt = real.get("real_dev") or {}, real.get("real_test") or {}
    out = []
    if syn and rd and rt:
        out.append(f"- **Data:** {sum(v['notes'] for v in syn.values()):,} synthetic consultation notes "
                   f"({sum(v['statements'] for v in syn.values()):,} statements; labels planted before the text was written) for "
                   f"training and controlled tests; {rd['notes'] + rt['notes']} real MTSamples notes "
                   f"({rd['statements'] + rt['statements']:,} statements): {rd['notes']} dev, {rt['notes']} test.")
    keys = ("llm_gptoss120b_zero", "qwen2.5-1.5b_lora@realdev", "llm_llama70b_zero", "rules_section",
            "qwen2.5-1.5b_yesno_zero@realdev", "tfidf_lr@realdev", "bioclinicalbert@realdev")
    vals = sorted(((R.SYS_SHORT.get(k, k), v) for k in keys if (v := c.m(k, "real_test", "f2")) is not None), key=lambda x: -x[1])
    if vals:
        out.append("- **Real test F2** (primary metric, 60 notes): " + " · ".join(f"{n} {v:.2f}" for n, v in vals) + ".")
    ph = R._rq_phrases(c)
    seeds_l = R._seed_deltas(c, R.LORA_SEED_KEYS, "qwen2.5-1.5b_yesno_zero@realdev")[1:]
    seeds_b = R._seed_deltas(c)[1:]
    tv = (R._sens().get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero") or {}
    for pair, lead, a_b, verdict, extra in (
            (PAIR_TRAIN, "Same Qwen2.5-1.5B, trained on our synthetic notes vs untrained", "untrained → trained",
             {"a": "higher F2 for the trained model at the real-dev threshold", "b": "lower F2 for the trained model",
              "none": "no significant difference detected"},
             ("; seed- and threshold-dependent: other seeds " + " / ".join(f"{v:+.2f}" for _, v, _ in seeds_l) if seeds_l else "")
             + (f", synthetic-dev thresholds {tv['delta_f2']['value']:+.2f}" if tv.get("delta_f2") else "")),
            (PAIR_PROMPT, "Trained Bio_ClinicalBERT vs prompted Llama-3.3-70B", "BERT vs Llama",
             {"a": "trained BERT better", "b": "prompted Llama-70B better", "none": "no significant difference detected"},
             ("; other seeds " + " / ".join(f"{v:+.2f}" for _, v, _ in seeds_b) if seeds_b else ""))):
        r = R._cmp(pair)
        if not r.get("delta_f2"):
            continue
        lo, hi = r["delta_f2"]["ci_bonferroni2"]
        v = "a" if lo > 0 else "b" if hi < 0 else "none"
        f2 = (f"{r['b']['f2']:.2f} → {r['a']['f2']:.2f}" if pair == PAIR_TRAIN else f"{r['a']['f2']:.2f} vs {r['b']['f2']:.2f}")
        out.append(f"- **Registered comparison — {lead}:** F2 {f2} ({a_b}), ΔF2 {r['delta_f2']['value']:+.2f} "
                   f"[{lo:+.2f}, {hi:+.2f}] (97.5% CI) → {verdict[v]}{extra}.")
    if ph:
        ab = R._ablation_text(short=True)
        zero_pr = c.m("qwen2.5-1.5b_yesno_zero@realdev", "real_test", "pr_auc")
        prs = [c.m(k, "real_test", "pr_auc") for k in R.LORA_SEED_KEYS]
        rank_all = zero_pr is not None and None not in prs and all(x > zero_pr for x in prs)
        p1 = {"a": ("fine-tuning improves the small Qwen's ranking" + (" (PR-AUC, all 3 seeds)" if rank_all else "")
                    + " and its F2 at real-dev-calibrated thresholds; the size of the F2 gain depends on the seed and the threshold source"),
              "b": "fine-tuning lowers the small Qwen's F2 at real-dev thresholds",
              "none": "no significant F2 difference between the trained and untrained small Qwen"}[ph["p1_v"]]
        trained = ("qwen2.5-1.5b_lora@realdev", "bioclinicalbert@realdev")
        prompted = (("llm_gptoss120b_zero", "gpt-oss-120B"), ("llm_llama70b_zero", "Llama-70B"))
        beats = any(_verdict(f"{t}:{k}") == "a" for t in trained for k, _ in prompted)
        lora = [_verdict(f"qwen2.5-1.5b_lora@realdev:{k}") for k, _ in prompted]
        p2 = ("; a trained model beats a large prompted LLM in at least one comparison" if beats else
              "; no trained model beats the large prompted LLMs" + (" — no significant difference was detected between the "
                                                                      "fine-tuned Qwen and " + " or ".join(n for _, n in prompted)
                                                                      + " (exploratory; not evidence of equivalence)"
                                                                      if all(v == "none" for v in lora) else ""))
        rd_ = R._cmp(R.ABLATION_KEY)
        la = ("; look-alikes in training: the hypothesis is not supported at the real-dev operating point (BERT ΔF2 "
              f"{R._dv(rd_)}), but the result is threshold-dependent and the ablation is not size- or class-matched (exploratory)"
              if rd_.get("delta_f2") and R._excl0(rd_) == -1 else "")
        out.append("- **Answer so far:** " + p1 + p2 + la + ".")
    gap = [(R.SYS_SHORT.get(k + "@realdev", k), c.m(k, "test_id@llm60", "f2") or c.m(k, "test_id", "f2"),
            c.m(k + "@realdev", "real_test", "f2")) for k in ("bioclinicalbert", "qwen2.5-1.5b_lora")]
    if all(None not in g for g in gap):
        out.append("- **Synthetic → real gap:** F2 on synthetic test notes vs real test notes — "
                   + "; ".join(f"{n} {a:.2f} → {b:.2f}" for n, a, b in gap) + ".")
    cats = R._sorted_categories(c)
    tot = R._err_totals()
    four = {k for k, _ in R.ERR_MODELS}
    fp_all = sum(v for (m, k), v in tot.items() if k == "FP" and m in four)
    if cats and fp_all:
        top = cats[0]
        name = ("in-hospital plans flagged as critical" if str(top.get("name", "")).startswith("In-hospital plan")
                else str(top.get("name", "")).lower())
        out.append(f"- **Main error** (20 real dev notes, the four registered systems): {name} — "
                   f"{R._cat_total(top):.0f} of {fp_all} false alarms. Part of the reason: synthetic look-alikes carry timing "
                   "words that real notes lack (EDA); data v2 writes real-style in-hospital look-alikes without them.")
    return ("*Exploratory: real labels are silver (LLM annotators, independent human annotation pending), the real test set has 60 "
            "notes and was already scored during development. Generated from the result files by "
            "`consulttrace.report.readme_tables`.*\n\n" + "\n".join(out) + "\n")


SPLIT_USE = {"train": "training (6 specialties, 72 archetypes)", "dev": "model selection and thresholds",
             "test_id": "test: archetypes never trained on", "test_ood_generator": "test: notes by a writer model not used for the training notes",
             "test_ood_specialty": "test: infectious disease + psychiatry, never trained on",
             "real_dev": "thresholds, decisions, error analysis", "real_test": "the research question (scored only)"}


def dataset_table() -> str:
    """Notes, statements and CRITICAL share per split (data/processed/dataset_summary.json)."""
    from consulttrace.report.deck_lib import SPLIT_NAMES
    ds = json.loads((ROOT / "data" / "processed" / "dataset_summary.json").read_text())
    rows = ["| Split | Notes | Statements | CRITICAL | Used for |", "|---|---|---|---|---|"]
    for group in ("synthetic", "real_silver"):
        for sp in ("train", "dev", "test_id", "test_ood_generator", "test_ood_specialty", "real_dev", "real_test"):
            v = (ds.get(group) or {}).get(sp)
            if v:
                rows.append(f"| {SPLIT_NAMES[sp]}{' (MTSamples, silver labels)' if group == 'real_silver' else ''} | {v['notes']:,} | "
                            f"{v['statements']:,} | {v['critical']:,} ({100 * v['critical'] / max(1, v['statements']):.1f}%) | "
                            f"{SPLIT_USE[sp]} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    main()
