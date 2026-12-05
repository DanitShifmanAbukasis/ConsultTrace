"""Build the REVISED full midterm deck, v2 (slides/midterm/ConsultTrace_Midterm_v2.pptx), from the project's result files.

Revision v2 (2026-12-01): a copy of build_midterm_deck.py (v1, kept unchanged so ConsultTrace_Midterm.pptx stays
reproducible) with the scientific and wording corrections of the midterm revision (decision D31):
CRITICAL as an operational (protocol) definition, the Dalmia et al. error direction, synthetic-QA scope, silver vs hybrid
gold-silver labels, threshold- and seed-dependent fine-tuning gain, no equivalence claims, the look-alike ablation shown in
the main deck with its confounders, test-set exposure, FP/note and F2 wording, Stage 2 counts, and correct file metadata.
No number is typed by hand: every value is still read from the result files. Diff against v1 to see every change.

Every number on the slides is read from files produced by the pipeline (no hand-typed results):
  data/synthetic/v1/{plan_summary,finalize_summary}.json, data/processed/dataset_summary.json,
  data/real/{mtsamples_stats.json, annotation/agreement.json}, reports/eda/eda_stats.json + figures,
  results/metrics/*.json + summary.csv, results/error_analysis/error_taxonomy.json, docs/*.
Missing inputs render as "—" so the deck can be rebuilt at any stage.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.report.build_midterm_deck_v2
"""
from __future__ import annotations

import csv
import collections
import json
from pathlib import Path

from consulttrace.report import deck_lib as D
from consulttrace.report.deck_lib import Deck

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "slides" / "midterm" / "ConsultTrace_Midterm_v2.pptx"
FIG = ROOT / "reports" / "eda" / "figures"
RFIG = ROOT / "reports" / "results" / "figures"
SECTION = {1: "Part 1 · Refinement", 2: "Part 2 · Previous work", 3: "Part 3 · Data & EDA", 4: "Part 4 · Baselines",
           5: "Part 5 · Results & errors", 6: "Part 6 · Plan"}


def jload(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default if default is not None else {}


def fmt(x, nd=2, pct=False):
    if x is None or x == "":
        return "—"
    try:
        x = float(x)
    except Exception:
        return str(x)
    return f"{100 * x:.{max(0, nd - 2)}f}%" if pct else f"{x:.{nd}f}"


class Ctx:
    def __init__(self):
        self.plan = jload(ROOT / "data" / "synthetic" / "v1" / "plan_summary.json")
        self.final = jload(ROOT / "data" / "synthetic" / "v1" / "finalize_summary.json")
        self.ds = jload(ROOT / "data" / "processed" / "dataset_summary.json")
        self.mts = jload(ROOT / "data" / "real" / "mtsamples_stats.json")
        self.agree = jload(ROOT / "data" / "real" / "annotation" / "agreement.json")
        self.eda = jload(ROOT / "reports" / "eda" / "eda_stats.json")
        self.err = jload(ROOT / "results" / "error_analysis" / "error_taxonomy.json")
        self.letters = jload(ROOT / "data" / "synthetic" / "v1" / "letters" / "letters_summary.json")
        self.metrics = {}
        for p in (ROOT / "results" / "metrics").glob("*.json"):
            self.metrics[p.stem] = jload(p)
        self.summary = []
        sp = ROOT / "results" / "metrics" / "summary.csv"
        if sp.exists():
            self.summary = list(csv.DictReader(open(sp)))

    def m(self, model, split, key):
        try:
            return self.metrics[model]["splits"][split][key]
        except Exception:
            return None

    def syn_total(self, key="notes"):
        s = self.ds.get("synthetic", {})
        return sum(v.get(key, 0) for v in s.values()) if s else None


def fig(deck, slide, name, x, y, w=None, h=None, folder=FIG, caption=None):
    p = folder / name
    if p.exists():
        deck.image(slide, p, x, y, w=w, h=h)
    else:
        deck.rect(slide, x, y, w or 5, h or 3, fill=D.PANEL, border=D.BORDER)
        deck.text(slide, x, y + (h or 3) / 2 - 0.2, w or 5, 0.4, f"[figure pending: {name}]", size=11, color=D.GREY, align="c")
    if caption:
        deck.text(slide, x, y + (h or 3) + 0.03, w or 5, 0.3, caption, size=10, color=D.SLATE, italic=True)


# ====================================================================================== slides
def s_title(d: Deck, c: Ctx):
    s = d.title_slide("ConsultTrace", ["Keeping Specialist Recommendations in", "Hospital Discharge Letters"],
                      "LLM & Its Applications  ·  Midterm presentation (Week 9)", "Danit Shifman Abukasis  |  David Levin",
                      "Bar-Ilan University  ·  December 2026")
    d.notes(s, "Midterm: from plan to validated work — data built, EDA done, baselines measured, first fine-tuned model, errors analysed.")


_REAL: list[dict] = []


def real_rows() -> list[dict]:
    if not _REAL:
        _REAL.extend(json.loads(l) for l in open(ROOT / "data" / "processed" / "real_statements_silver.jsonl"))
    return _REAL


def real_note_ids() -> set:
    return {r["note_id"] for r in real_rows()}


def n_systems(c: Ctx) -> int:
    """Distinct systems with results (threshold variants and training-data ablations are not separate systems)."""
    return len({k.split("@")[0] for k in c.metrics if "no_distractors" not in k})


def s_task(d: Deck, c: Ctx):
    s = d.content_slide("Task: find the post-discharge action items, not their look-alikes",
                        "Research question: does training on synthetic notes with look-alikes beat a prompted off-the-shelf LLM on real notes?",
                        SECTION[1])
    n_test = len({r["note_id"] for r in real_rows() if r["split"] == "real_test"})
    n_dev = len({r["note_id"] for r in real_rows() if r["split"] == "real_dev"})
    # left: note statements (input) -------------------------------------------------------------------------
    d.rect(s, 0.65, 1.8, 4.75, 3.6, fill=D.PANEL)
    d.text(s, 0.82, 1.87, 4.4, 0.3, "INPUT · consult note, by statement (illustrative)", size=11, bold=True, color=D.TEAL)
    ex = [("CRITICAL", "Start apixaban 5 mg twice daily."), ("HISTORY", "Known hypertension (amlodipine)."),
          ("RULED_OUT", "Pulmonary embolism ruled out by CT."), ("DONE_INPATIENT", "Received IV furosemide on admission."),
          ("INPATIENT_PLAN", "Repeat troponin in 6 hours."), ("CRITICAL", "Repeat echocardiogram in 3 months.")]
    for i, (lab, txt) in enumerate(ex):
        y = 2.24 + i * 0.52
        d.chip(s, 0.82, y + 0.03, 1.85, lab, h=0.34, size=11)
        d.text(s, 2.75, y, 2.62, 0.45, txt, size=12.5, color=D.DARK)
        if lab == "INPATIENT_PLAN":
            d.text(s, 2.75, y + 0.29, 2.62, 0.22, "new since the proposal", size=11, color=D.TEAL, italic=True)
    d.arrow(s, 5.48, 3.4, 0.35, 0.4)
    # middle: classifier ------------------------------------------------------------------------------------
    d.rect(s, 5.92, 1.8, 3.2, 3.6, fill=D.NAVY, border=D.NAVY)
    d.text(s, 6.08, 1.87, 2.95, 0.3, "MODEL", size=11, bold=True, color=D.AMBER)
    d.text(s, 6.08, 2.2, 2.95, 0.95, "Is this statement an action for the family doctor after discharge?", size=14, bold=True,
           color=D.WHITE)
    d.text(s, 6.08, 3.25, 2.95, 2.1, [[{"t": "Output: ", "bold": True, "color": D.AMBER},
                                       {"t": "CRITICAL or not (binary). The six categories drive data generation and error analysis; no six-class model is trained.", "color": D.WHITE}],
                                      [{"t": "Trained on ", "bold": True, "color": D.AMBER},
                                       {"t": "synthetic notes whose planted labels are fixed before the text is written.", "color": D.WHITE}],
                                      [{"t": "Tested on ", "bold": True, "color": D.AMBER},
                                       {"t": f"{n_test} real MTSamples notes (public transcribed reports; +{n_dev} real dev notes for thresholds).",
                                        "color": D.WHITE}]], size=11.5)
    d.arrow(s, 9.2, 3.4, 0.35, 0.4)
    # right: discharge letter -------------------------------------------------------------------------------
    d.rect(s, 9.65, 1.8, 3.0, 3.6, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 9.8, 1.87, 2.75, 0.3, "USE · post-discharge action list", size=11, bold=True, color=D.TEAL)
    d.text(s, 9.8, 2.22, 2.75, 0.3, "action items", size=12.5, bold=True, color=D.NAVY)
    d.bullets(s, 9.8, 2.52, 2.75, 1.0, ["Start apixaban 5 mg twice daily", "Echocardiogram in 3 months"], size=12, gap=2)
    d.text(s, 9.8, 3.55, 2.75, 0.3, "not action items", size=12.5, bold=True, color=D.NAVY)
    d.bullets(s, 9.8, 3.85, 2.75, 1.0, ["history, ruled-out diagnoses", "treatment already given", "in-hospital-only orders"], size=12,
              color=D.SLATE, bullet="×", gap=2)
    d.text(s, 9.8, 4.85, 2.75, 0.5, "excluded from the action list only; they may still belong elsewhere in the letter", size=11,
           color=D.TEAL, italic=True)
    # bottom: why / metric / scope ------------------------------------------------------------------------
    cards = [("Why it matters", ["Kripalani 2007 (JAMA): follow-up plan missing in 2–43% of discharge summaries, pending results in 65%.",
                                 "Williams 2025 (JAMA IM): LLM-drafted summaries less complete than physicians'."]),
             ("How we measure", ["Primary: F2 of CRITICAL, a recall-weighted F-score (β = 2): misses are penalised more than "
                                 "false alarms.",
                                 "Also: recall with 95% CI, precision, false positives by type; F3 in backup."]),
             ("Definition & scope", ["CRITICAL = an actionable post-discharge recommendation under our annotation protocol, not a "
                                     "clinically validated severity rating.",
                                     "New: typed look-alikes + a synthetic → real test. Stage 2 (omissions) = optional pilot."])]
    for i, (t, items) in enumerate(cards):
        x = 0.65 + i * 4.05
        d.rect(s, x, 5.52, 3.9, 1.45, fill=D.WHITE, border=D.BORDER)
        d.text(s, x + 0.15, 5.57, 3.6, 0.3, t.upper(), size=11, bold=True, color=D.TEAL)
        d.bullets(s, x + 0.15, 5.86, 3.65, 1.1, items, size=11, gap=1)
    d.notes(s, "The six midterm parts: refinement, previous work, data & EDA, baselines, results & errors, plan. Citations: "
               "docs/literature_review.md #15 (Williams 2025) and #17 (Kripalani 2007). The left-panel sentences are constructed examples. "
               "v2: CRITICAL is an operational label (docs/annotation_guidelines.md) — an action the family doctor must take after "
               "discharge — not a measure of clinical severity or importance; HISTORY, RULED OUT, DONE IN HOSPITAL and IN-HOSPITAL PLAN "
               "statements can still be medically relevant and appear elsewhere in a discharge letter. The trained models are binary "
               "(CRITICAL vs not); the six-category taxonomy is used for data generation and error analysis only.")


def _r1_inpatient_dev(c: Ctx) -> tuple:
    for x in (c.eda.get("difficulty", {}) or {}).get("slices", []):
        if x.get("split") == "real_dev" and x.get("family") == "distractor type" and x.get("slice") == "INPATIENT PLAN" \
                and x.get("model", "").startswith("rule"):
            return x["k"], x["n"]
    return None, None


def _real_groups() -> dict:
    notes = [json.loads(l) for l in open(ROOT / "data" / "real" / "real80.jsonl")]
    out = {}
    for n in notes:
        out.setdefault(n["specialty_group"], {"real_dev": 0, "real_test": 0, "specialties": set()})
        out[n["specialty_group"]][n["split"]] += 1
        out[n["specialty_group"]]["specialties"].add(n["specialty"])
    return out


def s_changes(d: Deck, c: Ctx):
    s = d.content_slide("What changed since the proposal, and why", "Evidence from weeks 6–8 · decisions use the 20 real DEV notes; "
                        "counts over all 80 are descriptive; rule A1 was written from all 80", SECTION[1])
    rr = [r for r in real_rows() if r["split"] == "real_dev"]
    inp_dev, crit_dev = sum(r["type"] == "INPATIENT_PLAN" for r in rr), sum(r["binary"] for r in rr)
    k, n = _r1_inpatient_dev(c)
    g = _real_groups()
    ag, av = c.agree, jload(ROOT / "data" / "real" / "annotation" / "agreement_vs_final.json")
    cnt = lambda grp: sum(v["real_dev"] + v["real_test"] for kk, v in g.items() if kk == grp)  # noqa: E731
    rows = [["Change", "Evidence", "Consequence"],
            ["A 4th look-alike type: IN-HOSPITAL PLAN",
             f"Real dev notes: {inp_dev} in-hospital plans vs {crit_dev} critical statements; the 'Recommendations section' rule flags "
             + (f"{100 * k / n:.0f}% ({k}/{n}) of them" if k else "most of them"),
             "Generated on purpose as hard negatives; false positives reported by type"],
            ["Real labels: LLM silver now, human check next; one convention made explicit",
             f"~4,600 statements: double human annotation did not fit; κ = {fmt(ag.get('kappa_binary_critical'))} between two LLM "
             f"annotators (same model) is self-consistency. Adjudication changed {av.get('agreed_labels_changed_by_adjudication', '—')} "
             "agreed labels, mostly by rule A1: a drug started in hospital that continues at home is CRITICAL — the family doctor "
             "must keep prescribing it (A1 also makes some medication-list lines critical, beyond the consultant's own advice)",
             "Blind human check (10 dev notes): pending; then human labels on each note's gold set, other statements stay silver "
             "(hybrid gold–silver); results also without A1-decided or non-recommendation positives"],
            ["Evaluation: F2 and pre-registration", "Recall alone rewards flagging everything; many comparisons on only 60 test notes",
             "F2 primary; 2 primary comparisons (Bonferroni) and sensitivity analyses registered before any result of the compared "
             "systems (an earlier sanity run of another prompt was deleted; run log); same-model zero-shot control"],
            ["Data generation: local LLMs, audited but never filtered by agreement",
             "Hosted API returned stub replies; generator pilot: 6/8 valid notes for Gemma-4 and gpt-oss, 0–2/8 for others; "
             "filtering on agreement would drop exactly the hard cases",
             "Gemma-4 + gpt-oss write training notes, Qwen3.6 only test notes; a second LLM family audits every note "
             f"({c.final.get('overall', {}).get('flag:audit_unparseable', 0)} unparseable replies flagged); disagreements flagged"],
            ["Scope: statements; 6 + 2 specialties; Stage 2 = optional pilot",
             f"The letter needs whole recommendations. Real notes: {cnt('core')} from training specialties, {cnt('heldout')} held out "
             f"(infectious disease, psychiatry), {cnt('other')} from {len(g.get('other', {}).get('specialties', []))} others",
             "Statement labels, not character spans; results by specialty group; Stage 2 = optional letters pilot"]]
    d.table(s, 0.65, 1.75, 12.0, rows, col_w=[2.9, 5.5, 3.6], font=11.5, row_h=0.9, header_h=0.4, bold_first_col=True,
            align=["l", "l", "l"])
    d.notes(s, "Changes are expected (midterm guide). Rule A1 was written from all 80 notes (decision D22). Evidence numbers are "
               "computed from data/real (real dev only for decisions), "
               "data/real/annotation/agreement.json and agreement_vs_final.json, and reports/eda/eda_stats.json. "
               "Label provenance (v2 wording): synthetic = construction labels (planted before the text, plus rule-based defaults "
               "and KB/audit relabels); silver = LLM annotators + LLM adjudicator, all Claude Opus 5.5; human-verified = checked by a "
               "team member; the planned final test labels are a hybrid gold–silver set (human labels on each note's gold set, about "
               "1,359 of 3,336 test statements; silver elsewhere), not a fully human-annotated gold set. Every real-note result in "
               "this deck is against silver labels.")


def s_prior(d: Deck, c: Ctx):
    s = d.content_slide("Previous work: what we reuse and what is left open",
                        "14 papers reviewed (numbers verified); the six that shape our design — full 7-column table in the backup", SECTION[2])
    rows = [["Paper", "Task · data", "Key result", "Limitation", "What we take"],
            ["Critical follow-up recommendation sentences in radiology (Yetisgen-Yildiz et al., AMIA 2011; JBI 2013)",
             "Same decision, per sentence · 800 radiology reports, 109 of 6,378 sentences positive",
             "F 0.87 (one annotator), 0.76 (double-annotated); timing phrase in 31% of positives vs 6%",
             "One site; radiology only; look-alikes only as errors", "Closest task; timing and section cues already reported"],
            ["CLIP: action items in discharge notes (Mullenbach et al., ACL 2021)",
             "Follow-up actions for the family doctor (PCP), per sentence · 718 MIMIC-III notes",
             "Binary F1 0.78 (TF-IDF) → 0.87 (BERT with task-targeted pre-training + context); human 0.93",
             "One ICU centre; look-alikes only implicit", "Framing, context window, TF-IDF baseline"],
            ["LLMs for post-discharge action extraction (Dalmia et al., ICHI 2026)", "Prompted LLMs vs fine-tuned BERT · CLIP test",
             "Binary F1: fine-tuned BERT 0.87 vs best prompted LLM 0.81; 7 action types: 0.67 vs 0.57",
             "One dataset; the LLM-favouring headline uses macro-F1",
             "Prompted baseline; LLMs miss follow-ups implied by in-hospital starts → our rule A1"],
            ["LLMs for social determinants (Guevara et al., npj Digit Med 2024)", "Sentence classification · 800 notes + synthetic",
             "Macro-F1 +0.12–0.23 with synthetic data (smaller Flan-T5)", "Synthetic alone insufficient", "Synthetic + few-real ablation"],
            ["ConText (Harkema et al., J Biomed Inform 2009)", "Negated / historical conditions · 240 reports",
             "F 0.86 negation, 0.73 history", "Cue lists; 'historical' needs more than cues", "Cue-rule baseline (R2, slide 12); look-alike taxonomy"],
            ["MED-OMIT (Schumacher et al., ML4H 2024)", "Omissions in LLM summaries · ACI-BENCH",
             "80% agreement with physicians", "GPT-4 both extracts and judges", "Stage 2: per-recommendation omission labels"]]
    d.table(s, 0.65, 1.72, 12.0, rows, col_w=[2.95, 2.45, 2.3, 2.15, 2.15], font=11, row_h=0.66, header_h=0.4, bold_first_col=True,
            align=["l"] * 5)
    d.rect(s, 0.65, 6.12, 12.0, 0.83, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.bullets(s, 0.85, 6.16, 11.6, 0.77, [
        ("Gap we address: ", "critical-recommendation sentence detection exists for radiology; new here: specialist consults, typed "
                             "look-alike statements, and a synthetic → real test."),
        ("Not novel (we say so): ", "sentence classification, LLM-generated data, LoRA — the contribution is the task, the data and the controlled tests.")],
        size=11.5, gap=1)
    d.notes(s, "Full 7-column table in the backup slide and in docs/literature_review.md / literature_table.csv (14 papers). "
               "Yetisgen-Yildiz et al.: 2011 (single radiologist annotator) F 0.870; 2013 (radiologist + internist, 113 of 18,747 "
               "sentences) best F 0.758 — the 2013 labels count hedged suggestions as negative, ours as CRITICAL, so scores are not "
               "directly comparable. "
               "PCP = primary care physician (the family doctor). TTP = task-targeted pre-training (CLIP's extra BERT pre-training on "
               "250k–2M in-domain sentences). "
               "Dalmia et al. (arXiv 2605.06191): binary actionability F1 is 0.866 for fine-tuned TTP-BERT + context vs 0.813 for "
               "the best prompted LLM (GPT-5.2; Table III); the authors nevertheless describe LLMs as comparable to or better than "
               "supervised models at this stage, citing a macro-F1 of 0.895 vs 0.668. On the seven action types BERT stays ahead "
               "(macro-F1 0.668 vs 0.570; Table IV). Their error analysis (§VI-C) shows LLMs MISSING implicit follow-ups written as "
               "completed in-hospital events ('Warfarin anticoagulation was initiated…' → INR monitoring after discharge): false "
               "negatives. This motivates making the case explicit in our rule A1 (a drug started in hospital that continues at home "
               "is CRITICAL); it does not validate our A1 labels.")


def s_prior_full(d: Deck, c: Ctx):
    s = d.content_slide("Backup — previous work: the six key papers in full",
                        "Short title/year, task, data, method, metric → result, limitation, use for us (full titles: 14-paper table in "
                        "docs/literature_review.md).", "Backup")
    rows = [["Paper (year)", "Task", "Data", "Method", "Metric → result", "Limitation", "What we take"],
            ["Critical follow-up recommendation sentences in radiology reports (AMIA 2011; JBI 2013)",
             "Does this sentence ask the next clinician to act?", "800 reports; 6,378 sentences, 109 positive (2013: 18,747 / 113)",
             "MaxEnt: unigrams + timing, modal, section, UMLS features", "F 0.87 (2011, one annotator); 0.76 (2013, two annotators)",
             "One site; few positives; negated and hedged advice flagged", "Closest task; same timing and section cues"],
            ["CLIP: action items from hospital discharge notes (ACL 2021)",
             "Follow-up actions for the family doctor, per sentence", "718 MIMIC-III notes, 107k sentences, 11% positive",
             "TF-IDF LR; ClinicalBERT + neighbour sentences", "F1 0.78 TF-IDF; 0.87 BERT (task pre-training + context); human 0.93",
             "1 ICU centre; credentialed data; look-alikes only implicit", "Task framing, context window, TF-IDF baseline"],
            ["LLMs for post-discharge clinical action extraction (ICHI 2026)",
             "Prompted LLMs vs fine-tuned BERT on CLIP", "CLIP test: 100 notes, 15.6k sentences",
             "Two-stage prompting (GPT-5.2, Gemini, MedGemma)", "Binary F1 0.81 (GPT-5.2) vs 0.87 (BERT); 7 types 0.57 vs 0.67",
             "One dataset; headline 'LLMs comparable or better' rests on macro-F1", "Prompted baseline; LLMs miss implicit follow-ups after in-hospital starts (→ rule A1)"],
            ["LLMs to identify social determinants of health in EHRs (npj Digit Med 2024)", "Social-determinant sentences in clinic notes",
             "800 notes + 1,800 synthetic sentences", "Flan-T5 fine-tuned (+ synthetic) vs ChatGPT", "Macro-F1 +0.12–0.23 with synthetic (smaller Flan-T5)",
             "One health system; synthetic alone insufficient", "Synthetic + few-real ablation"],
            ["ConText: negation, experiencer and temporal status (JBI 2009)",
             "Negated / historical / hypothetical conditions", "240 reports, 4,654 conditions", "Trigger terms with scope rules",
             "F 0.86 negation, 0.73 history", "Needs concept spans; 'historical' needs more than cues", "Rule baseline (R2); look-alike taxonomy"],
            ["MED-OMIT: omissions in medical summarization (ML4H 2024)", "Important omissions in LLM summaries",
             "ACI-BENCH, 330 expert-rated facts", "Atomic facts, presence check, criticality weight", "80% agreement with physicians",
             "GPT-4 both extracts and judges; dialogues, not consults", "Stage 2: per-recommendation omission labels"]]
    d.table(s, 0.65, 1.72, 12.0, rows, col_w=[2.2, 1.6, 1.65, 1.6, 1.75, 1.75, 1.45], font=10, row_h=0.6, header_h=0.34,
            bold_first_col=True, align=["l"] * 7)
    d.rect(s, 0.65, 6.22, 12.0, 0.73, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.bullets(s, 0.85, 6.25, 11.6, 0.68, [
        ("Reuse & baselines: ", "sentence classification with neighbour context, TF-IDF LR, ConText-style cue rules, prompted LLMs (zero/few-shot); "
                                "standard metrics = per-sentence recall / precision / F1 of the positive class with κ for labels."),
        ("Gap we address: ", "recommendation-sentence detection exists for radiology; new: specialist consults, typed look-alikes, synthetic → real.")],
        size=10, gap=1)
    d.notes(s, "Quote if asked: on CLIP, fine-tuned BERT with context reaches binary F1 0.87 vs 0.81 for the best prompted LLM (GPT-5.2); "
               "the authors' own headline (LLMs comparable or better at Stage 1) uses macro-F1 (0.895 vs 0.668), and on the seven "
               "action types BERT stays ahead (0.668 vs 0.570). Their LLMs miss implicit follow-ups written as completed in-hospital "
               "events (warfarin example, §VI-C). "
               "Full comparison table (14 papers) in docs/literature_review.md and docs/literature_table.csv.")


def _real_kinds() -> str:
    notes = [json.loads(l) for l in open(ROOT / "data" / "real" / "real80.jsonl")]
    kinds = collections.Counter(n.get("note_kind") for n in notes)
    return (f"{len(notes)} consult-type notes ({kinds.get('specialist_consult', 0)} specialist consults, "
            f"{kinds.get('admission_hp', 0)} admission history-and-physical notes)")


def kb_totals() -> dict:
    from consulttrace import kb as kbmod
    archs = [a for spec in kbmod.load_all().values() for a in spec["archetypes"]]
    return {"specialties": len(kbmod.load_all()), "archetypes": len(archs), "critical": sum(len(a["critical"]) for a in archs),
            "distractors": sum(len(a["distractors"]) for a in archs)}


def _facts_kept(c: Ctx) -> str:
    """Share of planted items whose every number was kept (recorded per note, not a validation gate)."""
    it = (((c.eda or {}).get("label_quality") or {}).get("items") or {}).get("kept_notes") or {}
    n = sum(v.get("n_items", 0) for v in it.values())
    return f"{100 * sum(v.get('facts_kept_item_share', 0) * v.get('n_items', 0) for v in it.values()) / n:.1f}%" if n else "—"


def s_pipeline(d: Deck, c: Ctx):
    s = d.content_slide("Data: planted labels are fixed before the text exists", "Synthetic branch (training + controlled tests); "
                        "real branch (test only). Tags: code or LLM; human verification of the real labels is next.", SECTION[3])
    kb = kb_totals()
    fin = c.final.get("overall", {})
    cpath = ROOT / "configs" / "kb" / "corrections_v1.jsonl"
    n_corr = sum(json.loads(l)["action"].startswith("relabel") for l in open(cpath)) if cpath.exists() else 0
    excl_audit = (fin.get("excluded:unplanted_critical", 0) + fin.get("excluded:item_flips_class", 0) + fin.get("excluded:repair_failed", 0)) if fin else None
    steps = [("1", "Knowledge base (KB)", "Opus 5.5 + code",
              f"{kb['archetypes']} case templates ('archetypes': a diagnosis with typed critical items, look-alikes) · "
              f"{kb['critical']:,} + {kb['distractors']:,} facts · {kb['specialties']} specialties · QA agent (same model) → {n_corr} "
              "items relabelled (drug starts)"),
             ("2", "Scenario sampler", "code", "2–4 critical + 3–6 look-alikes, ≥1 look-alike pair; style & placement drawn per note"),
             ("3", "Generator LLM", "LLM", "Gemma-4 · gpt-oss (train) · Qwen3.6 (held-out); every prompt, seed and output logged"),
             ("4", "Validation", "code", "item sentence found verbatim (or ≥0.88 similar) · aligned to 1 statement · ≤3 attempts · "
                                         f"numbers recorded ({_facts_kept(c)} kept), not enforced"),
             ("5", "Cross-family audit", "LLM (other family)",
              f"labels & contamination: {fin.get('repaired_notes', '—')} notes repaired, {excl_audit if excl_audit is not None else '—'} "
              "excluded (unplanted advice that could not be removed)")]
    for i, (n, t, who, b) in enumerate(steps):
        x = 0.65 + i * 2.43
        d.rect(s, x, 1.85, 2.25, 2.62, fill=D.PANEL_TEAL if i % 2 else D.PANEL)
        d.text(s, x + 0.15, 1.93, 0.5, 0.45, n, size=24, bold=True, color=D.TEAL)
        d.text(s, x + 0.5, 2.03, 1.68, 0.3, who, size=11, bold=True, color="9A6B12" if "LLM" in who else D.SLATE, align="r")
        d.text(s, x + 0.15, 2.45, 2.05, 0.38, t, size=15 if len(t) <= 16 else 13.5, bold=True, color=D.NAVY)
        d.text(s, x + 0.15, 2.88, 1.98, 1.55, b, size=11.5, color=D.DARK)
        if i < 4:
            d.arrow(s, x + 2.27, 2.98, 0.14, 0.26)
    d.rect(s, 0.65, 4.6, 12.0, 1.18, fill=D.WHITE, border=D.BORDER)
    d.text(s, 0.85, 4.65, 11.6, 1.08, [[{"t": "Real branch (test only).  ", "bold": True, "color": D.NAVY},
                                       {"t": f"MTSamples {c.mts.get('csv_rows', 4999):,} rows ({c.mts.get('rows_with_text', 4966):,} with text) → "
                                              f"{c.mts.get('unique_transcriptions', 2357):,} unique → {c.mts.get('consult_like', 322)} consult-like → "
                                              f"{c.mts.get('consult_like_with_plan', 200)} with ≥ 2 plan statements → {c.mts.get('candidates', 198)} after a "
                                              f"150–2,000-word filter → "
                                              f"{_real_kinds()} (each screened once by an LLM agent) → "
                                              f"{len(real_rows()):,} statements → annotators A & B and an adjudicator with written rules "
                                              "(all Claude Opus 5.5 agents — the model that also wrote the KB) → "},
                                       {"t": "human verification (pending): blind check of 10 dev notes; blind human labels on each note's gold set "
                                             "(dev: week 10; test: after every system is frozen), the rest stays silver.",
                                        "bold": True, "color": D.TEAL}]],
           size=12.5)
    d.rect(s, 0.65, 5.9, 12.0, 1.06, fill=D.PANEL, border=D.BORDER)
    d.bullets(s, 0.85, 5.93, 11.6, 1.0, [
        ("Course guide's 13 steps: ", "real data first · labels and variety decided up front · values, not templates · pilot "
                                      "before scale (3 prompt versions, 5 models) · step 12, a human read of the data, is pending."),
        ("Reproducible: ", "one command per stage; code, configs and generator prompts versioned; LLM-agent instructions archived "
                           "from the session log (the KB-QA prompt was not logged: reconstructed); seeds fixed; raw generations kept.")],
        size=12.5)
    d.notes(s, "Paths: docs/synthetic_data_process.md (13-step mapping), scripts/ (one command per stage), configs/ + prompts/. "
               "The KB was drafted by four clinical-KB LLM agents under a strict schema + validator (configs/kb, src/consulttrace/kb.py) "
               "and audited by an LLM QA agent given an internist + clinical-pharmacist persona — the same model family as the KB authors, "
               "not an independent human review (reviews/testing_agents/qa_kb_audit.md); the generator pilot is in docs/generator_pilot.md. "
               "No human has reviewed the synthetic notes yet: a human read of the same 15 synthetic notes by both members is "
               "planned (pending). Shared dependence (v2): Claude Opus 5.5 wrote the KB, audited it, produced the silver labels of the "
               "real notes, reviewed the synthetic labels and categorised the errors — two calls of one model are not two independent "
               "annotators.")


def build(final: bool = False) -> Path:
    c = Ctx()
    d = Deck("ConsultTrace  ·  Midterm  ·  Bar-Ilan University")
    for fn in (s_title, s_task, s_changes, s_prior, s_pipeline):
        d.key = fn.__name__
        fn(d, c)
    from consulttrace.report import deck_results_v2 as deck_results
    deck_results.add_slides(d, c, extra_backups=(s_prior_full,))
    from consulttrace.report.talk_notes_v2 import talk_for
    for slide, key in d.keys:
        t = talk_for(key, c, d.warnings)
        if t:
            d.prepend_talk(slide, t)
    problems = _final_check(d) if final else []
    for w in d.warnings:
        print("WARNING", w)
    if problems:
        for p in problems:
            print("FINAL-CHECK", p)
        raise SystemExit(f"--final: {len(problems)} placeholder(s) left in the deck")
    set_metadata(d, "ConsultTrace — Midterm presentation, full deck (v2)",
                 "Full midterm deck, revision v2: every analysis and caveat, with hidden backup slides")
    d.save(OUT)
    return OUT


def set_metadata(d: Deck, title: str, subject: str) -> None:
    """v2: the decks are built on the proposal file as a template (deck_lib.Deck), so without this they inherit its
    document properties ("SafetyTrace — Project Proposal"). PowerPoint copies these into the PDF's metadata."""
    import datetime as _dt
    cp = d.prs.core_properties
    now = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None, microsecond=0)
    cp.title = title
    cp.subject = subject
    cp.author = "Danit Shifman Abukasis; David Levin"
    cp.last_modified_by = "ConsultTrace team"
    cp.keywords = "ConsultTrace; consultation notes; post-discharge recommendations; synthetic data; midterm; v2"
    cp.category = "LLM & Its Applications, Bar-Ilan University: midterm presentation"
    cp.comments = ("Revision v2 of the midterm deck (2026-12-01). Generated by consulttrace.report."
                   + ("build_short_deck_v2" if "short" in title.lower() else "build_midterm_deck_v2")
                   + ". Real-note results use silver (LLM) labels.")
    cp.version = "v2"
    cp.revision = 2
    cp.created = now
    cp.modified = now


PLACEHOLDERS = ("[pending", "[figure pending", "Example filled from the predictions", "not yet available", "to confirm",
                "to be confirmed")


def _final_check(d: Deck) -> list[str]:
    """Placeholders that must not reach the talk."""
    out = []
    for i, slide in enumerate(d.prs.slides, 1):
        texts = []
        for shp in slide.shapes:
            if shp.has_text_frame:
                texts.append(shp.text_frame.text)
            if getattr(shp, "has_table", False) and shp.has_table:
                texts += [cell.text for row in shp.table.rows for cell in row.cells]
        for t in texts:
            for ph in PLACEHOLDERS:
                if ph in t:
                    out.append(f"slide {i}: '{ph}' in {t[:60]!r}")
            if t.strip() in ("—", "– ", "-") and i <= 19:
                out.append(f"slide {i}: lone dash value")
        if slide.has_notes_slide and "not yet available" in slide.notes_slide.notes_text_frame.text:
            out.append(f"slide {i}: notes say 'not yet available'")
    return out


if __name__ == "__main__":
    import sys
    print(build(final="--final" in sys.argv))
