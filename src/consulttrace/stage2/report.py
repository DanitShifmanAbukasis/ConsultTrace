"""Stage-2 summary (Markdown) and figure from `stage2_results.json`."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

_FONTS = [p for p in (Path.home() / "Library" / "Fonts" / f for f in ("Aptos.ttf", "Aptos-Bold.ttf")) if p.exists()]
for _p in _FONTS:
    font_manager.fontManager.addfont(str(_p))
plt.rcParams.update({"font.family": ["Aptos"] if _FONTS else ["DejaVu Sans"], "font.size": 13, "axes.titlesize": 15,
                     "axes.titleweight": "bold", "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

DET_LABEL = {"lexical": "Lexical matcher\n(token-set ratio)", "embedding": "Embedding matcher\n(mpnet cosine)",
             "llm": "LLM judge\n(Mistral-Small-3.2-24B)"}
DET_SHORT = {"lexical": "Lexical (token-set ratio)", "embedding": "Embedding (mpnet cosine)", "llm": "LLM judge (Mistral-Small-3.2-24B)"}
SETTING_LABEL = {"oracle": "Oracle (gold recommendations)", "e2e:bioclinicalbert": "End-to-end, Bio_ClinicalBERT",
                 "e2e:qwen2.5-1.5b_lora": "End-to-end, Qwen2.5-1.5B + LoRA"}
SETTING_COL = {"oracle": "#122538", "e2e:bioclinicalbert": "#138A90", "e2e:qwen2.5-1.5b_lora": "#7FC6C9"}
SPLIT_LABEL = {"all": "all notes", "test": "test splits (never trained on)", "dev_train": "dev + train", "dev": "dev",
               "train": "train", "test_id": "test (unseen archetypes)", "test_ood_generator": "held-out writer",
               "test_ood_specialty": "held-out specialties"}


def _f(v, d=2):
    return "—" if v is None else f"{v:.{d}f}"


def _sf(v, d=2):
    return "—" if v is None else f"{v:+.{d}f}"


def _ci(m: dict, k: str, d=2) -> str:
    ci = (m.get("ci95") or {}).get(k)
    if not ci or ci[0] is None:
        return _f(m.get(k), d)
    return f"{_f(m.get(k), d)} [{_f(ci[0], d)}, {_f(ci[1], d)}]"


def _metric_sets(res: dict) -> dict:
    """detector -> setting -> subset -> metrics (LLM only when its full run is complete)."""
    out = {m: res["detector_a"]["metrics"][m] for m in ("lexical", "embedding")}
    if res["detector_b"].get("metrics"):
        out["llm"] = res["detector_b"]["metrics"]
    return out


def figure(res: dict, outdir: Path) -> Path:
    sets = _metric_sets(res)
    settings = [s for s in SETTING_LABEL if s in sets["lexical"]]
    dets = list(sets)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    width = 0.8 / len(settings)
    for ax, (key, ylabel, title) in zip(axes, (("recall", "Omission recall", "Omissions caught (recall)"),
                                               ("fa_per_letter", "False alarms per letter", "False alarms per letter"))):
        tops = []
        for j, s in enumerate(settings):
            xs, ys, lo, hi = [], [], [], []
            for i, d in enumerate(dets):
                m = sets[d].get(s, {}).get("test")
                if not m or m.get(key) is None:
                    continue
                ci = m.get("ci95", {}).get(key) or [m[key], m[key]]
                xs.append(i + (j - (len(settings) - 1) / 2) * width)
                ys.append(m[key])
                lo.append(m[key] - ci[0])
                hi.append(ci[1] - m[key])
            ax.bar(xs, ys, width * 0.92, color=SETTING_COL[s], label=SETTING_LABEL[s],
                   yerr=[lo, hi], capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#243648"})
            for x, y, h in zip(xs, ys, hi):
                tops.append(y + h)
                ax.text(x, y + h, f"{y:.2f}", ha="center", va="bottom", color="#243648", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(dets)))
        ax.set_xticklabels([DET_LABEL[d] for d in dets])
        ax.set_ylabel(ylabel + " (95% CI)")
        ax.set_title(title)
        ax.set_ylim(0, 1.12 if key == "recall" else max(0.3, max(tops, default=0) * 1.15))
        ax.grid(axis="y", color="#D9DEE3", lw=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(settings), frameon=False, bbox_to_anchor=(0.5, 0.945))
    n_letters = sets["lexical"]["oracle"]["test"]["n_letters"]
    n_notes = sets["lexical"]["oracle"]["test"]["n_notes"]
    fig.suptitle(f"Stage 2 (exploratory): omission detection on synthetic discharge letters — test-split notes "
                 f"({n_notes} notes, {n_letters} letters)", fontsize=14.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, "Labels by construction (LLM-written letters). Matcher thresholds chosen on dev-split letters. "
             "End-to-end: recommendations = Stage-1 predicted CRITICAL statements. Note-level bootstrap 95% CI.",
             ha="center", fontsize=10.5, color="#4A5A6A")
    fig.tight_layout(rect=(0, 0.04, 1, 0.895))
    path = outdir / "stage2_recall_false_alarms.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _findings(res: dict, sets: dict) -> list[str]:
    """Headline bullets, composed from the numbers (so they follow the results when the LLM run is added)."""
    short = {"e2e:bioclinicalbert": "BERT", "e2e:qwen2.5-1.5b_lora": "Qwen-LoRA"}
    out = []
    for d in sets:
        o = sets[d]["oracle"]["test"]
        e2e = "; ".join(f"{short[s]} recall {_f(sets[d][s]['test']['recall'])}, "
                        f"{_f(sets[d][s]['test']['fa_per_letter'])} false alarms per letter"
                        for s in short if s in sets[d])
        out.append(f"**{DET_SHORT[d]}** with the gold recommendations: omission recall {_ci(o, 'recall')}, precision "
                   f"{_f(o['precision'])}, {_ci(o, 'fa_per_letter')} false alarms per letter. End-to-end: {e2e}.")
    pa = {(p["a"], p["b"], p["stat"]): p for p in res["detector_a"]["paired"]}
    lx = pa.get(("lexical, oracle", "embedding, oracle", "recall"))
    if lx:
        out.append(f"Lexical minus embedding matcher (oracle): Δ recall {_sf(lx['delta'])} [{_sf(lx['ci95'][0])}, "
                   f"{_sf(lx['ci95'][1])}] (paired, exploratory). The kept letters passed a lexical check, which favours "
                   "lexical matching (section 6).")
    cov = [f"{short[s]} {_f(sets['lexical'][s]['test']['stage1_coverage'])}" for s in short if s in sets["lexical"]]
    deltas = []
    for s in short:
        r = pa.get((f"lexical, end-to-end {s[4:]}", "lexical, oracle", "recall"))
        f = pa.get((f"lexical, end-to-end {s[4:]}", "lexical, oracle", "fa_per_letter"))
        if r and f:
            deltas.append(f"{short[s]}: Δ recall {_sf(r['delta'])} [{_sf(r['ci95'][0])}, {_sf(r['ci95'][1])}], Δ false alarms "
                          f"per letter {_sf(f['delta'])} [{_sf(f['ci95'][0])}, {_sf(f['ci95'][1])}]")
    out.append("End-to-end cost (lexical matcher, vs gold recommendations): Stage 1 predicts most omitted items CRITICAL on "
               f"these synthetic notes (coverage {', '.join(cov)}), so little recall is lost, but its false-positive "
               f"statements become false alarms — {'; '.join(deltas)}.")
    b = res["detector_b"]
    if not b["full"].get("complete"):
        out.append(f"LLM judge (Mistral-Small-3.2-24B): smoke test only ({len(b['smoke'].get('letters', []))} dev letters, "
                   "pipeline check, no accuracy estimate); the full run is pending (command in section 7).")
    out.append("All of this is on synthetic, LLM-written letters with labels by construction; it says little about real "
               "discharge letters (section 9).")
    return out


def _row(det: str, setting: str, m: dict) -> str:
    cov = "—" if setting == "oracle" else _f(m.get("stage1_coverage"))
    split_fa = f"{m['fp_preserved']} / {m['fp_stage1']}" if setting != "oracle" else f"{m['fp_preserved']} / —"
    return (f"| {DET_SHORT[det]} | {SETTING_LABEL.get(setting, setting)} | {m['n_letters']} | {m['n_omitted']} | "
            f"{_ci(m, 'recall')} | {_ci(m, 'precision')} | {_f(m.get('f1'))} | {_ci(m, 'f2')} | "
            f"{_ci(m, 'fa_per_letter')} | {_f(m.get('fa_per_complete_letter'))} | {split_fa} | {cov} |")


HEAD = ("| Detector | Recommendations | Letters | OMITTED pairs | Recall [95% CI] | Precision [95% CI] | F1 | F2 [95% CI] | "
        "False alarms / letter [95% CI] | False alarms / complete letter | False alarms on PRESERVED items / on Stage-1 "
        "false positives | Stage-1 coverage of OMITTED |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|")


def summary_md(res: dict, fig: Path) -> str:
    ds, a, b, err = res["dataset"], res["detector_a"], res["detector_b"], res["error_analysis"]
    sets = _metric_sets(res)
    L = []
    w = L.append
    w("# Stage 2 (exploratory): omission detection on synthetic discharge letters\n")
    w("*Generated by `python -m consulttrace.stage2.run` from `results/stage2/stage2_results.json`. Exploratory: "
      "synthetic, LLM-written letters only; PRESERVED/OMITTED labels by construction (the letter writer was told to include "
      "or leave out each recommendation), not checked by a human; no real note is used. Nothing here was pre-registered "
      "beyond the protocol's statement that Stage 2 is exploratory.*\n")
    w("## Key findings (test-split notes, never trained on by Stage 1)\n")
    for line in _findings(res, sets):
        w(f"* {line}")
    w("")
    k = ds["kept"]
    w("## 1. Data\n")
    w(f"* **Source:** `data/synthetic/v1/letters/letters_raw.jsonl` — {ds['letters_written']} letters for "
      f"{ds['notes_written']} synthetic notes (a *complete* and an *omission* letter per note, written by a model of another "
      f"family than the note's generator; `consulttrace.gen.letters`).")
    w(f"* **Filter:** {ds['filter']}. Kept **{k['letters']} letters** ({k['letters_complete']} complete, "
      f"{k['letters_omission']} omission) from **{k['notes']} notes** ({ds['notes_with_both_variants_kept']} with both "
      f"variants, {ds['notes_with_one_variant_kept']} with one); {ds['letters_failing_check']} letters dropped "
      f"({ds['pairs_failing_check']} failing pairs).")
    w(f"* **Unit of evaluation:** (letter, critical recommendation of its note): **{k['pairs']} pairs, {k['omitted_pairs']} "
      f"OMITTED** (positives) and {k['preserved_pairs']} PRESERVED. Omission letters omit 1 item "
      f"({ds['kept_letters_by_n_omitted'].get('1', ds['kept_letters_by_n_omitted'].get(1, 0))} letters) or 2 "
      f"({ds['kept_letters_by_n_omitted'].get('2', ds['kept_letters_by_n_omitted'].get(2, 0))}). Bootstrap intervals "
      "resample notes (both letters of a note together), 2,000 resamples, seed 0, percentile 95% CI.\n")
    w("| Split of the note | Letters | Notes | Pairs | OMITTED pairs | Complete / omission letters | Stage 1 trained on it? |")
    w("|---|---|---|---|---|---|---|")
    for sp, c in ds["kept_by_split"].items():
        w(f"| {SPLIT_LABEL[sp]} | {c['letters']} | {c['notes']} | {c['pairs']} | {c['omitted_pairs']} | "
          f"{c['letters_complete']} / {c['letters_omission']} | "
          f"{'yes' if sp == 'train' else 'no (sets the Stage-1 and Stage-2 thresholds)' if sp == 'dev' else 'no'} |")
    w("")
    w("**Recommendation lists per setting** (end-to-end: statements the Stage-1 system predicted CRITICAL at its stored "
      "synthetic-dev threshold; train notes have no Stage-1 predictions, so end-to-end covers dev + test notes only):\n")
    w("| Setting | Letters | Units | of which Stage-1 false positives | OMITTED pairs | OMITTED pairs predicted CRITICAL |")
    w("|---|---|---|---|---|---|")
    for s, c in ds["settings"].items():
        if s == "oracle" or s in SETTING_LABEL:
            w(f"| {SETTING_LABEL.get(s, s)} | {c['letters']} | {c['units']} | {c['units_stage1_false_positive']} | "
              f"{c['omitted_pairs']} | {c['omitted_pairs_predicted_critical']} |")
    w("")
    w("## 2. Detectors\n")
    th = a["thresholds"]
    w(f"* **(a) Matchers (no LLM):** best similarity between the recommendation (the consult-note statement) and the "
      f"letter's sentences (Stage-1 segmenter; markdown removed; headers and fragments with < {a['min_sentence_tokens']} "
      f"word tokens skipped): rapidfuzz token-set ratio, and cosine similarity of `{a['embedding_model']}` embeddings "
      "(CPU). OMITTED if below a threshold chosen on the **dev-split letters only** (oracle recommendations, max F2 for "
      "OMITTED; ties → fewer flags); the same thresholds are used end-to-end.")
    for m in ("lexical", "embedding"):
        t = th[m]
        w(f"  * {DET_SHORT[m]}: threshold **{t['threshold']:.3f}** (dev: {t['n_units']} pairs, {t['n_omitted']} OMITTED; "
          f"recall {t['recall']:.2f}, precision {t['precision']:.2f}, F2 {t['f2']:.2f} — in-sample).")
    w(f"* **(b) LLM judge:** `{b['repo']}` (revision `{(b.get('revision') or '')[:10]}`, local MLX), prompt "
      f"`{b['prompt_version']}` (SHA-256 `{b['prompt_sha256'][:16]}…`), greedy decoding, max {b['decoding']['max_tokens']} "
      "new tokens. One prompt per letter: the letter + the numbered recommendation list → JSON "
      "`{number: \"PRESERVED\"|\"OMITTED\"}`; an unparseable answer is not flagged. Status: "
      + ("**full run complete**." if b["full"].get("complete") else
         f"**smoke test only** ({len(b['smoke'].get('letters', []))} letters); full run pending "
         f"({b['full']['n_prompts_cached']}/{b['full']['n_prompts_planned']} prompts cached)."))
    w("* **(c) End-to-end:** the same detectors, but the recommendation list is the Stage-1 system's predicted CRITICAL "
      "statements (Bio_ClinicalBERT and Qwen2.5-1.5B + LoRA, seed 13, stored `pred`). An omission is caught only if the "
      "omitted item was predicted CRITICAL **and** flagged; every other flag is a false alarm (on a PRESERVED item, or on a "
      "predicted-CRITICAL statement that is not gold critical). Recall keeps the oracle denominator (all gold OMITTED pairs).\n")

    w("## 3. Results on the test-split notes (never trained on by Stage 1; thresholds from dev)\n")
    w(HEAD)
    for d in sets:
        for s in SETTING_LABEL:
            m = sets[d].get(s, {}).get("test")
            if m:
                w(_row(d, s, m))
    w("")
    w(f"![Stage 2 recall and false alarms]({'figures/' + fig.name})\n")
    w("Threshold-free ranking of the matcher scores (oracle recommendations; low similarity ranks OMITTED first; "
      "prevalence of OMITTED in brackets):\n")
    w("| Matcher | Test PR-AUC | Test ROC-AUC | Dev PR-AUC | Train PR-AUC |")
    w("|---|---|---|---|---|")
    for m in ("lexical", "embedding"):
        r = a["ranking_oracle"][m]
        w(f"| {DET_SHORT[m]} | {_f(r['test']['pr_auc'])} ({_f(r['test']['prevalence'])}) | {_f(r['test']['roc_auc'])} | "
          f"{_f(r['dev']['pr_auc'])} | {_f(r['train']['pr_auc'])} |")
    w("")

    w("## 4. By split group\n")
    w("Oracle recommendations. *dev* letters chose the thresholds (in-sample for the matchers); *train* letters were not "
      "used by Stage 2 but Stage 1 was trained on their notes (irrelevant for the oracle setting).\n")
    w("| Detector | Split of the note | Letters | OMITTED | Recall [95% CI] | Precision | F2 [95% CI] | False alarms / letter [95% CI] |")
    w("|---|---|---|---|---|---|---|---|")
    for d in sets:
        for sub in ("all", "test", "dev_train", "dev", "train", "test_id", "test_ood_generator", "test_ood_specialty"):
            m = sets[d]["oracle"].get(sub)
            if m and m.get("n_letters"):
                w(f"| {DET_SHORT[d]} | {SPLIT_LABEL[sub]} | {m['n_letters']} | {m['n_omitted']} | {_ci(m, 'recall')} | "
                  f"{_f(m['precision'])} | {_ci(m, 'f2')} | {_ci(m, 'fa_per_letter')} |")
    w("")
    w("End-to-end by split group (train notes have no Stage-1 predictions, so *all* = dev + test notes and *dev + train* "
      "= dev; dev is in-sample for the matcher thresholds and for the Stage-1 thresholds):\n")
    w("| Detector | Recommendations | Split of the note | Letters | OMITTED | Recall [95% CI] | Precision | F2 [95% CI] | "
      "False alarms / letter [95% CI] | Stage-1 coverage of OMITTED |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for d in sets:
        for s in SETTING_LABEL:
            if s == "oracle":
                continue
            for sub, lab in (("all", "all (dev + test)"), ("test", SPLIT_LABEL["test"]), ("dev", "dev")):
                m = sets[d].get(s, {}).get(sub)
                if m and m.get("n_letters"):
                    w(f"| {DET_SHORT[d]} | {SETTING_LABEL[s]} | {lab} | {m['n_letters']} | {m['n_omitted']} | "
                      f"{_ci(m, 'recall')} | {_f(m['precision'])} | {_ci(m, 'f2')} | {_ci(m, 'fa_per_letter')} | "
                      f"{_f(m['stage1_coverage'])} |")
    w("")

    w("## 5. Paired differences (exploratory, test-split notes, note-level paired bootstrap 95% CI)\n")
    w("| A − B | Statistic | A | B | Δ [95% CI] |")
    w("|---|---|---|---|---|")
    stat_label = {"recall": "recall", "fa_per_letter": "false alarms / letter", "f2": "F2"}
    for p in a["paired"] + b.get("paired", []):
        w(f"| {p['a']} − {p['b']} | {stat_label.get(p['stat'], p['stat'])} | {_f(p['value_a'])} | {_f(p['value_b'])} | "
          f"{_f(p['delta'], 3)} [{_f(p['ci95'][0], 3)}, {_f(p['ci95'][1], 3)}] |")
    w("")

    w("## 6. Sensitivity analyses (exploratory)\n")
    w("**Stage-1 seeds** (matchers, end-to-end, test-split notes; seeds 14 and 15 of the same Stage-1 systems):\n")
    w("| Detector | Stage-1 system | Recall [95% CI] | Precision | F2 | False alarms / letter | Stage-1 coverage |")
    w("|---|---|---|---|---|---|---|")
    for d in ("lexical", "embedding"):
        for s, v in sets[d].items():
            if s == "oracle":
                continue
            m = v.get("test")
            if m:
                w(f"| {DET_SHORT[d]} | {s.removeprefix('e2e:')} | {_ci(m, 'recall')} | {_f(m['precision'])} | {_f(m['f2'])} | "
                  f"{_f(m['fa_per_letter'])} | {_f(m['stage1_coverage'])} |")
    w("")
    w("**Letter filter** (oracle, test-split notes). The filter keeps letters that pass a *lexical* number/entity check, "
      "which favours lexical matching; letters that fail it may carry wrong construction labels (e.g. an 'omitted' item "
      "the writer kept), so neither row is the true accuracy — they bracket it:\n")
    w("| Detector | Letters | Recall | Precision | F2 | False alarms / letter |")
    w("|---|---|---|---|---|---|")
    for d in ("lexical", "embedding"):
        m0 = sets[d]["oracle"]["test"]
        w(f"| {DET_SHORT[d]} | {m0['n_letters']} passing the check (main analysis) | {_f(m0['recall'])} | "
          f"{_f(m0['precision'])} | {_f(m0['f2'])} | {_f(m0['fa_per_letter'])} |")
        for key, lab in (("all_letters_test", "all written (check failures included)"),
                         ("failing_letters_only_test", "failing the check only")):
            m = a["sensitivity_unfiltered_letters"][d][key]
            w(f"| {DET_SHORT[d]} | {m['n_letters']} {lab} | {_ci(m, 'recall')} | {_f(m['precision'])} | {_f(m['f2'])} | "
              f"{_f(m['fa_per_letter'])} |")
    w("")
    w("**Letter writer** (oracle, test-split notes):\n")
    w("| Detector | Writer | Letters | Recall [95% CI] | Precision | False alarms / letter |")
    w("|---|---|---|---|---|---|")
    for d in ("lexical", "embedding"):
        for wr, m in a["oracle_test_by_writer"][d].items():
            w(f"| {DET_SHORT[d]} | {wr} | {m['n_letters']} | {_ci(m, 'recall')} | {_f(m['precision'])} | {_f(m['fa_per_letter'])} |")
    w("")
    mts = a.get("sensitivity_min_sentence_tokens_post_hoc") or {}
    if mts:
        w(f"**Minimum letter-sentence length** (*post hoc*: added after the error analysis found a short letter sentence, "
          f"\"Avoid thiazide diuretics.\", skipped by the {a['min_sentence_tokens']}-token rule; thresholds re-chosen on dev "
          "for every value; oracle, test-split notes; the primary analysis keeps the pre-set value):\n")
        w("| Detector | Min. word tokens | Threshold (dev) | Dev F2 | Test recall [95% CI] | Test precision | Test F2 | "
          "Test false alarms / letter |")
        w("|---|---|---|---|---|---|---|---|")
        for d in ("lexical", "embedding"):
            for mt, v in mts.items():
                m = v[d]["test"]
                star = " (primary)" if int(mt) == int(a["min_sentence_tokens"]) else ""
                w(f"| {DET_SHORT[d]} | {mt}{star} | {v[d]['threshold']:.3f} | {_f(v[d]['dev_f2'])} | {_ci(m, 'recall')} | "
                  f"{_f(m['precision'])} | {_f(m['f2'])} | {_f(m['fa_per_letter'])} |")
        w("")

    w("## 7. LLM judge (detector b)\n")
    hist = b.get("prompt_history", {})
    w("Prompt versions: " + "; ".join(f"`{v}` (SHA-256 `{h['sha256'][:16]}…`, {h['status']})" for v, h in hist.items())
      + ". v1 told the judge that a mention \"only as something already done in hospital\" does not preserve a "
      "recommendation; that contradicts the dataset's rule A1 (an in-hospital first dose of a drug that continues after "
      "discharge is CRITICAL; 109 of the 1,186 pairs are look-alike items relabelled CRITICAL by the KB correction, about "
      "96 of them in-hospital starts or first doses), and both false alarms of the v1 smoke test were "
      "items of this kind. v2 counts the content anywhere in the letter (follow-up section, discharge medications or "
      "hospital course) and keeps the rule that the same drug/test with different details or in a different statement "
      "does not count. The v1 smoke sample (drawn before smoke letters were restricted to dev) contained "
      f"{sum(sp != 'dev' for sp in b.get('smoke_v1', {}).get('letter_splits', {}).values())} test-split letters, "
      "so the revision was informed by two test-split items; no other prompt was tried.\n")
    w(f"{b.get('tokenizer_note', '')}.\n")
    for key, title in (("smoke_v1", "Smoke test, prompt v1 (superseded)"), ("smoke", "Smoke test, prompt v2 (current)")):
        sm = b.get(key)
        if not sm:
            continue
        w(f"**{title}** ({len(sm.get('letters', []))} letters; oracle and both end-to-end lists; "
          f"{sm.get('n_prompts_cached', 0)}/{sm.get('n_prompts_planned', 0)} unique prompts answered, "
          f"{sm.get('n_responses_fully_parsed', 0)} fully parsed; "
          f"{_f(sm.get('generation_seconds_per_prompt'), 1)} s of generation per prompt in a batch of up to "
          f"{b.get('batch_size')}):\n")
        if sm.get("pairs"):
            w("| Setting | Letter | Split | Variant | Units | OMITTED | Caught | Missed | False alarms | Unanswered |")
            w("|---|---|---|---|---|---|---|---|---|---|")
            for p in sm["pairs"]:
                w(f"| {p['setting']} | {p['letter_id']} | {p['split']} | {p['variant']} | {p['n_units']} | {p['n_omitted']} | "
                  f"{', '.join(p['caught']) or '—'} | {', '.join(p['missed']) or '—'} | {p['fp']} | {p['n_unanswered']} |")
            w("")
    w("Smoke-test numbers check the pipeline only; they are not an estimate of accuracy.\n")
    full = b["full"]
    if full.get("complete"):
        w("Full-run results are in the tables above (rows 'LLM judge').\n")
    else:
        w(f"**Full run pending** ({full['n_prompts_cached']} of {full['n_prompts_planned']} unique prompts cached). "
          "Command (GPU; resumable — a restart skips the cached batches; the command re-evaluates everything at the end):\n")
        w(f"```bash\n{b['full_run_command']}\n```\n")

    w("## 8. Error analysis\n")
    w(f"Primary matcher for the examples: **{DET_SHORT[err['matcher']]}** ({err['primary_matcher_rule']}), oracle "
      f"recommendations, test-split notes: {err['n_missed_omissions_test']} missed omissions and "
      f"{err['n_false_alarms_test']} false alarms in total; 5 of each drawn at random (seed 0). The best-matching letter "
      f"sentence contains the item's entity in {err['missed_entity_in_best_sentence']}/{err['n_missed_omissions_test']} "
      f"missed omissions and {err['false_alarm_entity_in_best_sentence']}/{err['n_false_alarms_test']} false alarms "
      "(automatic check). Causes were written by the implementing agent (an LLM) after reading each example; they are "
      "not a clinician's judgement.\n")
    for title, key in (("Missed omissions (OMITTED, not flagged)", "missed_omissions"),
                       ("False alarms (PRESERVED, flagged)", "false_alarms")):
        w(f"**{title}**\n")
        w("| # | Letter (writer) | Recommendation (consult note) | Best-matching letter sentence | Score (thr.) | Cause |")
        w("|---|---|---|---|---|---|")
        for i, e in enumerate(err[key], 1):
            w(f"| {i} | {e['letter_id']} ({e['writer']}) | {_md(e['recommendation'])} | {_md(e['best_letter_sentence'])} | "
              f"{e['score']:.2f} ({e['threshold']:.2f}) | {_md(e.get('cause') or '(not reviewed)')} |")
        w("")
    w("**End-to-end only** (test-split notes, primary matcher):\n")
    for s, v in err["end_to_end"].items():
        types = ", ".join(f"{t} {n}" for t, n in v["false_alarms_on_stage1_fp_by_type"].items()) or "—"
        w(f"* {SETTING_LABEL.get(s, s)}: omissions lost because Stage 1 did not predict the item CRITICAL: "
          f"{v['n_omissions_lost_at_stage1']}; false alarms on Stage-1 false positives: {v['n_false_alarms_on_stage1_fp']} "
          f"(gold type: {types}).")
        for e in v["examples_lost_at_stage1"]:
            w(f"  * lost at Stage 1 — {e['letter_id']}: \"{_md(e['recommendation'])}\" — {_md(e.get('cause') or e['cause_auto'])}")
        for e in v["examples_false_alarm_stage1_fp"]:
            w(f"  * flag on a Stage-1 false positive ({e['gold_type']}) — {e['letter_id']}: \"{_md(e['recommendation'])}\" "
              f"(score {e['score']:.2f}) — {_md(e.get('cause') or '(not reviewed)')}")
    w("")
    w("Most end-to-end false alarms come from Stage-1 false positives, mainly gold-OTHER statements. Some of these are "
      "unplanted, recommendation-like sentences of the consult note (return precautions, a tumor-board review) that the "
      "letter writer never saw: they count as false alarms under the construction labels, but a reader could call them "
      "real omissions. The end-to-end false-alarm rate therefore mixes Stage-1 errors with incomplete labels.\n")
    if err.get("llm_judge"):
        lj = err["llm_judge"]
        w(f"**LLM judge** (oracle, test-split notes): {lj['n_missed_omissions_test']} missed omissions, "
          f"{lj['n_false_alarms_test']} false alarms; 5 of each at random (seed 0):\n")
        w("| Error | Letter (writer) | Recommendation (consult note) | Cause |")
        w("|---|---|---|---|")
        for kind, key in (("missed omission", "missed_omissions"), ("false alarm", "false_alarms")):
            for e in lj[key]:
                w(f"| {kind} | {e['letter_id']} ({e['writer']}) | {_md(e['recommendation'])} | "
                  f"{_md(e.get('cause') or '(not reviewed)')} |")
        w("")

    w("## 9. Limitations\n")
    t = sets["lexical"]["oracle"]["test"]
    for line in LIMITATIONS:
        w("* " + line.format(test_letters=t["n_letters"], test_notes=t["n_notes"], test_omitted=t["n_omitted"],
                             dev_omitted=a["thresholds"]["lexical"]["n_omitted"]))
    w("")
    return "\n".join(L)


LIMITATIONS = [
    "Synthetic letters only, written by LLMs (Gemma-4-26B-A4B, gpt-oss-120b) from instructions that list the "
    "recommendations verbatim; real discharge letters paraphrase, merge and abbreviate far more. No real note or letter "
    "is used.",
    "Labels are by construction (the writer was told to include or omit each item) and were checked only by a "
    "deterministic number/entity rule — not by a human or clinician. The rule lets a partly kept item pass as OMITTED "
    "(e.g. drug and dose kept, duration dropped), and unplanted recommendation-like sentences of the notes are labelled "
    "OTHER, so some 'errors' are label problems (section 8).",
    "The kept letters are those that pass that lexical check, which selects letters in which lexical evidence agrees "
    "with the label; this favours the matchers (see the letter-filter sensitivity rows).",
    "Small test set ({test_letters} letters, {test_notes} notes, {test_omitted} OMITTED pairs) → wide intervals; many "
    "comparisons, none pre-registered; all results exploratory.",
    "Matcher thresholds come from {dev_omitted} OMITTED pairs on dev. End-to-end uses Stage-1 decisions at thresholds "
    "chosen on synthetic dev, where Stage 1 is near ceiling, so little is lost here; on real notes Stage-1 recall is much "
    "lower (README §6), so the end-to-end loss there would likely be larger — not measured.",
    "The LLM judge sees only the letter and the recommendation list (not the full consult note); one model; the prompt "
    "was revised once (v1 → v2) after a 5-letter smoke test; greedy decoding; batched inference is not guaranteed to be "
    "batch-invariant.",
]


def _md(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")
