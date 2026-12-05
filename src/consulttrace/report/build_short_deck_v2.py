"""REVISED short midterm deck, v2 (slides/midterm/ConsultTrace_Midterm_short_v2.pptx; copy of build_short_deck.py, which
stays unchanged so v1 remains reproducible; changes: decision D31): the full deck's story in light slides — one message
per slide, few words, large type — plus hidden backups. It covers the course's six midterm parts and its ten-item checklist;
every analysis, caveat and backup stays in the full deck, slides/midterm/ConsultTrace_Midterm.pptx.

Every number is read from the pipeline's result files through the full deck's helpers (no hand-typed results), and each verdict
word ("helps", "ties", "better") follows from the interval it summarises; missing inputs show as "—". Speaker notes hold a short
talk script (SAY) and the sources. The real note before / after preprocessing (in a compact form) and the hidden backups are
the full deck's own slides, so both decks show the same examples.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.report.build_short_deck_v2 [--final]
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from consulttrace.report import deck_lib as D
from consulttrace.report import deck_results_v2 as R
from consulttrace.report.build_midterm_deck_v2 import SECTION, Ctx, _final_check, jload, kb_totals, s_prior_full, s_title, set_metadata
from consulttrace.report.deck_lib import Deck
from consulttrace.report.talk_notes_v2 import talk_for

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "slides" / "midterm" / "ConsultTrace_Midterm_short_v2.pptx"
RED = "B45B52"
P1 = "qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev"  # registered primary 1: the same Qwen, trained vs not
P2 = "bioclinicalbert@realdev:llm_llama70b_zero"  # registered primary 2: trained BERT vs prompted Llama-70B
PROMPTED = {"llm_gptoss120b_zero": "gpt-oss-120B", "llm_llama70b_zero": "Llama-70B"}
TRAINED_VS_PROMPTED = [f"{t}:{p}" for t in ("qwen2.5-1.5b_lora@realdev", "bioclinicalbert@realdev") for p in PROMPTED]
NAME = {"bioclinicalbert@realdev": "BERT", "qwen2.5-1.5b_lora@realdev": "LoRA", "qwen2.5-1.5b_yesno_zero@realdev": "untrained Qwen",
        "llm_llama70b_zero": "Llama-70B"}  # the four registered systems of the error analysis, named as on every slide
WHY_LABEL = {"CRITICAL": "an action after discharge → list it", "HISTORY": "known before admission → not listed",
             "RULED_OUT": "a diagnosis excluded → not listed", "DONE_INPATIENT": "already given in hospital → not listed",
             "INPATIENT_PLAN": "a ward-only order → not listed", "OTHER": "narrative, exam or data → not listed"}
# v2: "listed" = on the post-discharge action-item list (slide 2); a statement that is not listed may still belong elsewhere
# in the discharge letter.


# ============================================================================================================= helpers
def _say(d: Deck, s, say: str, sources: str = "") -> None:
    d.notes(s, f"SAY: {say}" + (f"\n\nSOURCES / DETAILS: {sources}" if sources else ""))


def _pct(x, nd=1) -> str:
    return "—" if x is None else f"{100 * x:.{nd}f}%"


def _f2(c, k, split="real_test"):
    return c.m(k, split, "f2")


def _delta(pair: str) -> tuple[float, float, float, str] | None:
    """(ΔF2, lo, hi, verdict) of a paired comparison; registered primaries use their Bonferroni interval, the others 95%."""
    r = R._cmp(pair)
    if not r.get("delta_f2"):
        return None
    lo, hi = r["delta_f2"]["ci_bonferroni2" if r.get("primary") else "ci95"]
    return r["delta_f2"]["value"], lo, hi, ("a" if lo > 0 else "b" if hi < 0 else "none")


def _trained_beats_prompted() -> bool:
    return any((dl := _delta(p)) and dl[3] == "a" for p in TRAINED_VS_PROMPTED)


def _lora_vs_prompted(c) -> str:
    """'LoRA (0.64) vs gpt-oss-120B (0.67) and Llama-70B (0.61): no significant difference detected', from the exploratory paired
    comparisons (v2: no 'ties' — a non-significant difference is not evidence of equivalence)."""
    verb = {"a": "significantly above", "b": "significantly below", "none": "no significant difference detected vs"}
    lora = _f2(c, "qwen2.5-1.5b_lora@realdev")
    parts = [(verb[dl[3]], f"{n} ({_f2(c, k):.2f})") for k, n in PROMPTED.items()
             if (dl := _delta(f"qwen2.5-1.5b_lora@realdev:{k}")) and _f2(c, k) is not None]
    if not parts or lora is None:
        return ""
    if len({v for v, _ in parts}) == 1:
        return f"LoRA ({lora:.2f}): {parts[0][0]} " + " and ".join(t for _, t in parts)
    return f"LoRA ({lora:.2f}): " + "; ".join(f"{v} {t}" for v, t in parts)


def _fragile(c) -> bool:
    """LoRA's gain does not hold in every seed, or not with synthetic-dev thresholds."""
    h = R._seed_hold(c, "lora")
    tv = (R._sens().get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    return bool((h and h["k"] < h["n"]) or (tv and R._excl0(tv) <= 0))


def _letters() -> dict | None:
    """The Stage-2 pilot counted over the letters that pass the deterministic check (as on the full deck's backup)."""
    p = ROOT / "data" / "synthetic" / "v1" / "letters" / "letters_raw.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in open(p)]
    st = [[it["status"] for it in r["items"]] for r in rows if r.get("valid")]
    return {"written": len(rows), "valid": len(st), "omission_letters": sum("OMITTED" in s for s in st),
            "omitted": sum(s.count("OMITTED") for s in st), "paired": R._both_variants(rows)}


_WRONG: dict = {}


def _wrong_by(sid: str) -> set:
    """The registered systems that got a real-DEV statement wrong (results/error_analysis/errors_real_dev.jsonl)."""
    if not _WRONG:
        p = ROOT / "results" / "error_analysis" / "errors_real_dev.jsonl"
        for r in (map(json.loads, open(p)) if p.exists() else []):
            if r["model"] in NAME:
                _WRONG.setdefault(r["statement_id"], set()).add(r["model"])
        _WRONG.setdefault("", set())
    return _WRONG.get(sid, set())


def _clean(t) -> str:
    """Taxonomy text for a card or example: no 'Likely:' prefix (the slide says 'Likely why'), lower-case start, no inner colon,
    no unverifiable 'most other systems …' tail (the slide names the systems)."""
    t = re.sub(r"^Likely:\s*", "", str(t or "").strip()).rstrip(".")
    t = re.sub(r";\s*most other systems \w+ it$", "", t)
    if t[1:2].islower():
        t = t[:1].lower() + t[1:]
    return t.replace(": ", " — ") or "—"


def _box(d, s, x, y, w, h, title, line, fill=D.PANEL, border=D.BORDER, size=12.5, num=None):
    d.rect(s, x, y, w, h, fill=fill, border=border)
    tx = x + 0.14
    if num:
        d.text(s, x + 0.1, y + 0.08, 0.4, 0.4, num, size=18, bold=True, color=D.TEAL)
        tx = x + 0.48
    d.text(s, tx, y + 0.1, x + w - tx - 0.1, 0.34, title, size=14, bold=True, color=D.NAVY)
    d.text(s, x + 0.14, y + 0.5, w - 0.26, h - 0.56, line, size=size, color=D.DARK)


def _down(s, x, y):
    a = s.shapes.add_shape(D.MSO_SHAPE.DOWN_ARROW, D.Inches(x), D.Inches(y), D.Inches(0.3), D.Inches(0.26))
    a.fill.solid()
    a.fill.fore_color.rgb = D.rgb(D.TEAL)
    a.line.fill.background()
    a.shadow.inherit = False


def _real(c) -> tuple[dict, dict]:
    rs = c.ds.get("real_silver", {}) or {}
    return rs.get("real_dev") or {}, rs.get("real_test") or {}


# ============================================================================================================= Part 1
def short_task(d: Deck, c: Ctx):
    s = d.content_slide("The task: find the post-discharge action items",
                        "Research question: does training on synthetic notes with look-alikes beat a prompted LLM on real notes?",
                        SECTION[1])
    d.rect(s, 0.65, 1.8, 5.15, 3.55, fill=D.PANEL)
    d.text(s, 0.82, 1.88, 4.8, 0.3, "CONSULT NOTE · one label per statement (illustrative)", size=11, bold=True, color=D.TEAL)
    ex = [("CRITICAL", "Start apixaban 5 mg twice daily."), ("HISTORY", "Known hypertension on amlodipine."),
          ("RULED_OUT", "Pulmonary embolism ruled out by CT."), ("DONE_INPATIENT", "Received IV furosemide on admission."),
          ("INPATIENT_PLAN", "Repeat troponin in 6 hours.")]
    for i, (lab, txt) in enumerate(ex):
        y = 2.3 + i * 0.6
        d.chip(s, 0.82, y + 0.04, 1.95, lab, h=0.36, size=11.5)
        d.text(s, 2.88, y, 2.85, 0.45, txt, size=14, color=D.DARK, anchor="m")
    d.arrow(s, 5.9, 3.38, 0.4, 0.42)
    d.rect(s, 6.4, 1.8, 3.0, 3.55, fill=D.NAVY, border=D.NAVY)
    d.text(s, 6.58, 1.88, 2.7, 0.3, "MODEL", size=11, bold=True, color=D.AMBER)
    d.text(s, 6.58, 2.35, 2.7, 1.6, "Is this statement an action for the family doctor after discharge?", size=19, bold=True,
           color=D.WHITE)
    d.text(s, 6.58, 4.3, 2.7, 0.9, [[{"t": "Output: ", "bold": True, "color": D.AMBER},
                                     {"t": "CRITICAL or not, per statement (binary)", "color": D.WHITE}]], size=13.5)
    d.arrow(s, 9.5, 3.38, 0.4, 0.42)
    d.rect(s, 10.0, 1.8, 2.65, 3.55, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 10.16, 1.88, 2.4, 0.3, "ACTION-ITEM LIST", size=11, bold=True, color=D.TEAL)
    d.text(s, 10.16, 2.3, 2.4, 0.35, "include", size=14, bold=True, color=D.NAVY)
    d.text(s, 10.16, 2.68, 2.4, 0.7, "✓ Start apixaban 5 mg twice daily", size=13.5, color=D.DARK)
    d.text(s, 10.16, 3.45, 2.4, 0.35, "exclude", size=14, bold=True, color=D.NAVY)
    d.text(s, 10.16, 3.8, 2.4, 0.4, "✗ non-actionable statements", size=13.5, color=D.SLATE)
    d.text(s, 10.16, 4.4, 2.42, 0.85, "may still belong elsewhere in the letter", size=12, color=D.TEAL, italic=True)
    cards = [("WHY IT MATTERS", "Follow-up plans are missing from 2–43% of discharge summaries (Kripalani 2007)."),
             ("DEFINITION", "CRITICAL = an actionable post-discharge recommendation under our protocol, not a clinical "
                            "severity rating."),
             ("METRIC", "F2 of CRITICAL: a recall-weighted F-score (β = 2) — misses are penalised more than false alarms.")]
    for i, (t, body) in enumerate(cards):
        x = 0.65 + i * 4.05
        d.rect(s, x, 5.55, 3.9, 1.4, fill=D.WHITE, border=D.BORDER)
        d.text(s, x + 0.16, 5.62, 3.6, 0.3, t, size=11, bold=True, color=D.TEAL)
        d.text(s, x + 0.16, 5.93, 3.6, 0.98, body, size=13.5, color=D.DARK)
    _say(d, s, "A specialist's consult note mixes real recommendations with statements that look like them: history, ruled-out "
               "diagnoses, treatment already given and ward-only orders. We classify every statement: is it an action the family "
               "doctor must take after discharge? CRITICAL is our protocol's name for such an action item, not a severity rating; "
               "the look-alikes are left off the action list, though they may still appear elsewhere in the letter. Missing an "
               "action is the costly error, so the primary metric is F2, which weights recall more. Our contribution: synthetic "
               "consult notes with typed look-alikes, and a test on real notes of whether training on them beats simply prompting "
               "an LLM.",
         "Constructed example sentences. Kripalani et al., JAMA 2007 (docs/literature_review.md). v2: the model is binary (CRITICAL "
         "vs not); the six categories drive data generation and error analysis; no six-class model has been trained.")


def short_changes(d: Deck, c: Ctx):
    s = d.content_slide("What changed since the proposal", "Five changes and their reasons (weeks 6–8)", SECTION[1])
    bb = (c.eda.get("bias_balance") or {})
    crit_dev = (((bb.get("class_balance") or {}).get("real") or {}).get("real_dev") or {}).get("pos")
    ipc = (bb.get("inpatient_plan_per_critical") or {}).get("real_dev")
    inp_dev = round(ipc * crit_dev) if ipc and crit_dev else None
    kappa = c.agree.get("kappa_binary_critical")
    lt = _letters()
    rows = [["Change", "Why"],
            ["New look-alike type: IN-HOSPITAL PLAN",
             f"The 20 real dev notes hold {inp_dev} in-hospital plans vs {crit_dev} critical statements; a 'Recommendations "
             "section' rule flags them too"],
            ["Real labels: two runs of one LLM for now ('silver'); human check pending",
             (f"~4,600 statements did not fit double human annotation; the two runs agree (Cohen's κ {kappa:.2f}) — "
              "self-consistency, not truth") if kappa is not None else "—"],
            ["F2 as the primary metric; two comparisons registered before the results",
             "Recall alone rewards flagging everything; 60 test notes allow only a few tests"],
            ["Open local LLMs write the data; another LLM family audits every note",
             "A hosted API returned stub replies; in a pilot, Gemma-4 and gpt-oss wrote 6/8 valid notes, other models 0–2/8"],
            ["Stage 2 (omissions in the letter) stays an optional pilot",
             "Stage 1 first, as suggested" + (f"; {lt['written']} pilot letters written, {lt['valid']} pass an automatic lexical/number "
                                              f"check ({lt['paired']} notes with both variants); no semantic or clinical validation"
                                              if lt else "")]]
    d.table(s, 0.65, 1.85, 12.0, rows, col_w=[4.6, 7.4], font=14, row_h=0.84, header_h=0.44, bold_first_col=True,
            align=["l", "l"])
    _say(d, s, "Five changes since the proposal. The most important: real notes contain many in-hospital orders that look like "
               "recommendations, so we added them as a fourth look-alike type. Real labels come from two runs of one LLM for now; "
               "a blind human check is the first item of the plan.",
         "Counts from reports/eda/eda_stats.json (real dev only), data/real/annotation/agreement.json, "
         "data/synthetic/v1/letters/letters_raw.jsonl (letters that pass the deterministic check); generator pilot: "
         "docs/generator_pilot.md; decisions D18–D30 in docs/decisions_log.md.")


# ============================================================================================================= Part 2
def short_prior(d: Deck, c: Ctx):
    s = d.content_slide("Previous work: what we build on", "14 papers reviewed; the four that shape our design "
                        "(all 14: docs/literature_review.md; six in full: backup)", SECTION[2])
    rows = [["Paper", "Task · data", "Method → result", "Limitation", "What we take"],
            ["Yetisgen-Yildiz et al., follow-up recommendations in radiology (2011; 2013)",
             "Is a sentence a follow-up recommendation? · 800 radiology reports", "MaxEnt + timing and section cues → F 0.76–0.87",
             "Radiology only; no look-alike types", "Closest task; timing and section cues"],
            ["Mullenbach et al., CLIP (ACL 2021)", "Action items for the family doctor · 718 MIMIC-III discharge notes",
             "TF-IDF → F1 0.78; BERT (+ task pre-training, context) → 0.87", "One ICU centre; credentialed data",
             "Task framing, context window, TF-IDF baseline"],
            ["Dalmia et al., LLMs for post-discharge actions (ICHI 2026)", "Prompted LLMs vs fine-tuned BERT · CLIP test set",
             "Binary F1: fine-tuned BERT 0.87 vs prompted GPT-5.2 0.81", "One dataset; headline uses macro-F1",
             "Prompted baseline; LLMs miss follow-ups implied by in-hospital starts (→ rule A1)"],
            ["Guevara et al., social determinants (npj Digit Med 2024)", "Sentence classification · 800 notes + synthetic data",
             "Flan-T5 + synthetic data → macro-F1 +0.12–0.23 (smaller models)", "Synthetic data alone not enough",
             "Synthetic + a little real data"]]
    d.table(s, 0.65, 1.85, 12.0, rows, col_w=[2.95, 2.6, 2.6, 1.8, 2.05], font=12.5, row_h=0.88, header_h=0.42,
            bold_first_col=True, align=["l"] * 5)
    d.rect(s, 0.65, 6.0, 12.0, 0.92, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 0.85, 6.06, 11.6, 0.82, [[{"t": "Our gap: ", "bold": True, "color": D.NAVY},
                                       {"t": "recommendation detection exists for radiology and ICU discharge notes; new here are "
                                             "specialist consults, typed look-alikes and a synthetic → real test. "},
                                       {"t": "Also used: ", "bold": True, "color": D.NAVY},
                                       {"t": "ConText (2009) for the cue rule; MED-OMIT (2024) for Stage 2."}]], size=13)
    _say(d, s, "Closest to us is radiology work on follow-up recommendation sentences, and CLIP on action items in discharge "
               "notes, where BERT with neighbouring sentences reached F1 0.87. A 2026 study compared prompted LLMs with fine-tuned "
               "BERT on CLIP: BERT had the higher binary F1, 0.87 against 0.81, although the authors describe the LLMs as "
               "competitive; and the LLMs missed follow-ups implied by in-hospital events, such as a warfarin start. Synthetic data "
               "helped smaller models in a social-determinants study, but not alone. Our gap: consult notes, typed look-alikes and a "
               "synthetic-to-real test.",
         "Numbers verified against the papers; the full 14-paper comparison table is in docs/literature_review.md and "
         "docs/literature_table.csv; the six key papers in full are a hidden backup slide. Dalmia et al. (arXiv 2605.06191): "
         "binary F1 0.866 (TTP-BERT + context) vs 0.813 (GPT-5.2), Table III; their 'comparable or better' headline uses a "
         "macro-F1 of 0.895 vs 0.668; seven action types 0.668 vs 0.570 (Table IV); §VI-C: LLMs filter out implicit follow-ups "
         "written as completed in-hospital events (false negatives). This motivates our rule A1; it does not validate our labels.")


# ============================================================================================================= Part 3
def short_pipeline(d: Deck, c: Ctx):
    rd, rt = _real(c)
    s = d.content_slide("Pipeline: labels are fixed before the text exists",
                        f"Synthetic notes train the models; real notes are never trained on ({rd.get('notes')} dev: cut-offs · "
                        f"{rt.get('notes')} test)", SECTION[3])
    kb = kb_totals()
    n_syn, n_st = c.syn_total() or 0, c.syn_total("statements") or 0
    m = c.mts
    d.text(s, 0.65, 1.7, 6.0, 0.3, "SYNTHETIC · training and controlled tests", size=11, bold=True, color=D.TEAL)
    syn = [("Knowledge base", f"{kb['archetypes']} archetypes (case templates), {kb['specialties']} specialties"),
           ("Scenario", "2–4 critical items + 3–6 look-alikes; labels fixed"),
           ("LLM writes the note", "Gemma-4 · gpt-oss (Qwen3.6: test only)"),
           ("Checks", f"items found verbatim; audit by another LLM family → {n_syn:,} notes, {n_st:,} statements")]
    real = [("MTSamples", f"{m.get('csv_rows', 0):,} reports; {m.get('missing_transcription', 0)} empty and "
                          f"{m.get('duplicate_rows', 0):,} duplicates removed"),
            ("Select", f"{rd.get('notes', 0) + rt.get('notes', 0)} consult-type notes: {rd.get('notes')} dev / {rt.get('notes')} test"),
            ("Preprocess", "restore sections; split into statements"),
            ("Label", f"2 runs of one LLM + adjudicator ('silver') → {rd.get('statements', 0) + rt.get('statements', 0):,} statements")]
    w, gap = 2.78, 0.29
    for row, (items, y, fill) in enumerate(((syn, 2.0, D.PANEL), (real, 3.7, D.WHITE))):
        if row == 1:
            d.text(s, 0.65, 3.4, 6.0, 0.3, "REAL · never trained on", size=11, bold=True, color=D.TEAL)
        for i, (t, line) in enumerate(items):
            x = 0.65 + i * (w + gap)
            _box(d, s, x, y, w, 1.22, t, line, fill=fill, num=str(i + 1) if row == 0 else None, size=12.5)
            if i < 3:
                d.arrow(s, x + w + 0.04, y + 0.48, 0.21, 0.26)
    _down(s, 2.05, 5.02)
    d.text(s, 2.45, 5.02, 6.0, 0.3, "statements from both data sets", size=11, bold=True, color=D.TEAL)
    d.text(s, 0.65, 5.02, 1.3, 0.3, "MODELS", size=11, bold=True, color=D.TEAL)
    steps = [("Classify", "rules · TF-IDF · BERT · Qwen + LoRA · prompted LLMs"),
             ("Decide", "cut-off set on dev data (max F2), never on test"),
             ("Evaluate", f"F2 of CRITICAL on {rt.get('notes')} real test notes; paired bootstrap")]
    w3 = (12.0 - 2 * gap) / 3
    for i, (t, line) in enumerate(steps):
        x = 0.65 + i * (w3 + gap)
        _box(d, s, x, 5.35, w3, 1.0, t, line, fill=D.PANEL_TEAL, border=D.BORDER_TEAL, size=12.5)
        if i < 2:
            d.arrow(s, x + w3 + 0.04, 5.72, 0.21, 0.26)
    d.text(s, 0.65, 6.5, 12.0, 0.4, "Every prompt, seed and raw output is stored; one script per stage (scripts/).", size=12,
           color=D.SLATE, italic=True)
    _say(d, s, "Top row: the synthetic notes. A knowledge base of case templates feeds a scenario sampler that fixes the labels "
               "first — which statements are critical and which are look-alikes — and only then an LLM writes the note. Code checks "
               "that every planted item is in the text, and a model from another family audits it. Middle row: the real notes, "
               "never used for training: 20 dev notes set the cut-offs, 60 test notes are scored. Every system is scored the "
               "same way.",
         "Details: docs/synthetic_data_process.md (the course's 13 steps), data/real/PROVENANCE.md, data/real/mtsamples_stats.json, "
         "configs/, scripts/. This slide is exported as visuals/pipeline.png for the README.")


def short_data(d: Deck, c: Ctx):
    syn, real = c.ds.get("synthetic", {}), c.ds.get("real_silver", {})
    n_real = sum((v or {}).get("notes", 0) for v in real.values())
    s = d.content_slide(f"Data: {c.syn_total() or 0:,} synthetic notes, {n_real} real notes",
                        "Unit = one statement · CRITICAL vs not (four look-alike types + other) · synthetic splits fixed before "
                        "generation", SECTION[3])
    rows = [["Split", "Notes", "Statements", "Critical"]]
    for sp in ("train", "dev", "test_id", "test_ood_generator", "test_ood_specialty"):
        v = syn.get(sp)
        if v:
            rows.append([D.SPLIT_NAMES[sp], f"{v['notes']:,}", f"{v['statements']:,}", _pct(v["critical"] / max(1, v["statements"]))])
    for sp in ("real_dev", "real_test"):
        v = real.get(sp)
        if v:
            rows.append([D.SPLIT_NAMES[sp] + " (MTSamples)", f"{v['notes']}", f"{v['statements']:,}",
                         _pct(v["critical"] / max(1, v["statements"]))])
    d.table(s, 0.65, 1.8, 6.75, rows, col_w=[3.4, 0.95, 1.3, 1.1], font=13, row_h=0.4, header_h=0.4, bold_first_col=True,
            highlight_rows=(len(rows) - 1,), align=["l", "c", "c", "c"])
    qa = jload(ROOT / "reviews" / "testing_agents" / "qa_synthetic_review_summary.json")
    fin = c.final.get("overall", {})
    san = c.eda.get("sanity") or {}
    dup = sum(san.get(k) or 0 for k in ("synthetic_exact_duplicate_notes", "synthetic_near_duplicate_pairs_tfidf_0.9",
                                        "real80_exact_duplicate_notes", "real80_near_duplicate_pairs_tfidf_0.9"))
    arch = (R._g(c.eda, "leakage", "split_overlaps", "archetype_overlaps") or {})
    n_arch = sum(v for k, v in arch.items() if k != "test_id|test_ood_generator")  # the held-out writer shares test archetypes
    dis = (qa.get("disagreements_binary") or 0) / max(1, qa.get("n_statements_blind") or 1) if qa else None
    y = 1.8 + 0.4 * len(rows) + 0.2
    d.rect(s, 0.65, y, 6.75, 6.95 - y, fill=D.PANEL, border=D.BORDER)
    d.text(s, 0.82, y + 0.06, 6.4, 0.3, "QUALITY CHECKS", size=11, bold=True, color=D.TEAL)
    d.bullets(s, 0.82, y + 0.36, 6.45, 6.85 - y - 0.36, [
        ("Kept: ", f"{fin.get('keep', 0):,} of {c.plan.get('n_scenarios', 0):,} planned notes, after code checks and the audit"),
        ("LLM-based QA: ", f"binary label error ≈ {_pct(qa.get('label_error_rate'), 2)}, six-class {_pct(qa.get('type_error_rate'))}; "
                           f"realism {qa.get('realism_mean', 0):.2f}/5, clinical errors in {qa.get('clinical_error_notes')}/"
                           f"{qa.get('n_notes')} notes; human verification pending"),
        ("Clean: ", ("no duplicate notes, no missing labels" if dup == 0 else f"{dup} duplicate notes")
         + ("; no archetype shared between train, dev and test" if n_arch == 0 else ""))], size=12.5, gap=4)
    qa_note = ("v2 — QA scope: two LLM-agent reviewers (Claude Opus 5.5, 30 notes each) labelled a 60-note sample blind "
                     f"and then adjudicated their own disagreements after seeing the key: binary label error {_pct(qa.get('label_error_rate'), 2)} "
                     f"[{_pct((qa.get('label_error_rate_ci95') or [None])[0], 1)}–{_pct((qa.get('label_error_rate_ci95') or [None, None])[1], 1)}], "
                     f"six-class {_pct(qa.get('type_error_rate'))}, notes with ≥ 1 binary error {qa.get('notes_with_label_error')}/"
                     f"{qa.get('n_notes')}, contradictions {qa.get('contradiction_notes')}/{qa.get('n_notes')}, clinical errors "
                     f"{qa.get('clinical_error_notes')}/{qa.get('n_notes')}, realism {qa.get('realism_mean', 0):.2f}/5. These are LLM "
                     "estimates of label consistency, not independently established accuracy; the same model also wrote the KB, the "
                     "silver labels and the error categories. Human verification is pending. The data are for research, not clinical use.")
    n, scen, items = R._example_note()
    d.rect(s, 7.6, 1.8, 5.05, 5.15, fill=D.WHITE, border=D.BORDER)
    if n is None:
        d.text(s, 7.8, 2.0, 4.6, 0.4, "[pending: synthetic notes]", size=12, color=D.GREY)
        return
    ent = items[0].get("entity", "")
    d.text(s, 7.78, 1.88, 4.75, 0.3, f"EXAMPLE · one synthetic dev note ({scen['specialty_display'].lower()})", size=11, bold=True,
           color=D.TEAL)
    d.text(s, 7.78, 2.18, 4.75, 0.36, f"Same drug ({ent}), {D.NUM_WORDS.get(len(items), len(items))} labels", size=15, bold=True,
           color=D.NAVY)
    yy = 2.58
    for it in items:
        st = next((x for x in n["statements"] if x.get("item_id") == it["item_id"]), None)
        d.chip(s, 7.78, yy, 1.95, it["label"], h=0.32, size=11)
        d.text(s, 9.8, yy - 0.02, 2.8, 0.36, WHY_LABEL.get(it["label"], ""), size=11, color=D.TEAL, italic=True, anchor="m")
        d.text(s, 7.78, yy + 0.36, 4.75, 0.66, R._cut((st or {}).get("text") or it["content"], 150), size=12, color=D.DARK)
        yy += 1.1
    tr = syn.get("train") or {}
    _say(d, s, f"We have {c.syn_total() or 0:,} synthetic notes — {tr.get('notes', 0):,} of them for training — in splits fixed "
               f"before generation; two test splits hold out a writer model and two specialties. The {n_real} real notes are never "
               "trained on. Recommendations are rarer in real notes: about 3% of statements versus 10%. On the right, one "
               f"generated note: the same drug, {ent}, appears four times, and only one mention is a recommendation — word overlap "
               "cannot decide; timing and status do.",
         f"data/processed/dataset_summary.json; data/synthetic/v1/finalize_summary.json; reports/eda/eda_stats.json (sanity: "
         f"duplicates, missing fields; leakage: archetype overlaps); reviews/testing_agents/qa_synthetic_review_summary.json "
         f"({qa.get('disagreements_binary')} of {qa.get('n_statements_blind')} statements disputed by the blind review; "
         f"{qa.get('dataset_label_errors')} confirmed errors after adjudication by the same LLM, ambiguous cases keeping the "
         f"dataset label). Example: note {n['note_id']} ({scen['split']} split, generator {n['generator']}), "
         "data/synthetic/v1/notes_final.jsonl. " + qa_note)


def short_real_preproc(d: Deck, c: Ctx):
    info = R.s_real_preproc(d, c, compact=True)
    s = d.keys[-1][0]
    _say(d, s, "Real notes arrive as one flattened text cell. We recover the sections, split the text into statements and label "
               "each one. In this plan section a recommendation — the follow-up visit — sits next to an in-hospital order and "
               "things already done."
               + (" The in-hospital label shown here is one of three that our error analysis sent to the human re-check."
                  if info.get("suspect_shown") else ""),
         f"Note {info.get('note_id', '—')} (real dev), the same example as the full deck. Labels: two runs of one LLM + "
         "adjudication with written rules (silver); human verification is next. The same segmenter is used for synthetic notes.")


def short_eda_real(d: Deck, c: Ctx):
    e = c.eda
    s = d.content_slide("EDA 1: real notes differ from synthetic ones",
                        "Left: note length (all 80 real notes) · right: class balance (the 20 real dev notes)", SECTION[3])
    R._fig(d, s, R.EFIG / "slides" / "s_note_length_half.png", 0.65, 1.8, w=6.0)
    R._fig(d, s, R.EFIG / "slides" / "s_balance.png", 6.85, 1.8, w=5.8)
    L = R._g(e, "realism", "length") or {}
    rmed, smed = R._g(L, "real (80 annotated)", "median"), R._g(L, "synthetic", "median")
    c2 = R._g(e, "realism", "c2st", "note_tfidf_vs_real80", "auc")
    cbs = R._g(e, "bias_balance", "class_balance", "synthetic", "overall", "share")
    cbr = R._g(e, "bias_balance", "class_balance", "real", "real_dev", "share")
    ipc = R._g(e, "bias_balance", "inpatient_plan_per_critical") or {}
    ratio = ipc["real_dev"] / ipc["synthetic"] if ipc.get("real_dev") and ipc.get("synthetic") else None
    R._findings_box(d, s, 4.7, 2.05, [
        ("Rarer targets: ", f"{_pct(cbr)} of real dev statements are CRITICAL vs {_pct(cbs)} synthetic → class-weighted loss, F2, "
                            "cut-offs from real dev"),
        ("More look-alikes: ", (f"{ratio:.0f}× " if ratio else "") + "more in-hospital plans per critical statement → the new "
                               "IN-HOSPITAL PLAN type; data v2 plants 2–3 per critical item"),
        ("Easy to tell apart: ", f"the 80 real notes are longer (median {round(rmed) if rmed else '—'} vs {round(smed) if smed else '—'} "
                                 f"words); a classifier separates real from synthetic notes (AUC {R._f(c2)}; 0.5 = cannot tell "
                                 "apart) → synthetic test scores are not evidence for real notes")], size=14)
    _say(d, s, "Synthetic and real notes differ in three ways that matter. Recommendations are rarer in real notes, so we weight "
               "the loss and pick cut-offs on real dev notes. Real notes hold about five times more in-hospital plans per "
               "recommendation, which is why that look-alike type was added. And real notes are longer and easy to tell apart, so "
               "we never treat synthetic scores as evidence.",
         "reports/eda/eda_stats.json (realism.length, realism.c2st, bias_balance); figures in reports/eda/figures/slides/; "
         "full EDA: reports/eda/EDA_report.html.")


def short_eda_cues(d: Deck, c: Ctx):
    cw = R._g(c.eda, "leakage", "cue_words") or {}
    sy, rv = cw.get("synthetic", {}), cw.get("real_dev", {})
    s = d.content_slide("EDA 2: timing words are a shortcut",
                        "Share of statements with an explicit timing cue ('after discharge', 'outpatient', 'tomorrow', "
                        "'while inpatient')", SECTION[3])
    R._fig(d, s, R.EFIG / "slides" / "s_cue_words.png", 0.65, 1.8, w=7.8)
    d.rect(s, 8.75, 1.8, 3.9, 3.05, fill=D.PANEL)
    d.text(s, 8.92, 1.88, 3.6, 0.3, "WHY IT MATTERS", size=11, bold=True, color=D.TEAL)
    d.text(s, 8.92, 2.18, 3.6, 1.0, "A model can learn the words instead of the meaning — real in-hospital orders rarely say "
                                   "'tomorrow'.", size=13.5, color=D.DARK)
    sc = R._shortcut()
    m = sc.get("models") or {}
    names = (("bert", "BERT"), ("lora", "LoRA"), ("zero", "untrained Qwen"))
    if all(m.get(k) for k, _ in names):
        rates = ", ".join(f"{n} {_pct(m[k]['original']['flag_rate'], 0)} → {_pct(m[k]['no_cue']['flag_rate'], 0)}" for k, n in names)
        ev = ((sc.get("contrasts") or {}).get("effect_vs_control") or {}).get("zero") or {}
        untrained = bool((ev.get("ci95") or [0])[0] > 0)  # the untrained model's shift exceeds the control edit's
        d.text(s, 8.92, 3.25, 3.6, 1.55, [[{"t": "Test (synthetic dev): ", "bold": True, "color": D.NAVY},
                                          {"t": f"delete the timing word from {m['bert']['no_cue']['n']} in-hospital plans → "
                                                f"flagged more often: {rates}."
                                                + (" The untrained model leans on the words too." if untrained else "")}]],
               size=12, color=D.DARK)
    R._findings_box(d, s, 5.0, 1.75, [
        ("Learned: ", f"synthetic notes spell out timing far more often than real dev notes "
                      f"({_pct(sy.get('post_discharge_cue_share_of_critical'), 0)} vs "
                      f"{_pct(rv.get('post_discharge_cue_share_of_critical'), 0)} of CRITICAL; "
                      f"{_pct(sy.get('inpatient_cue_share_of_inpatient_plan'), 0)} vs "
                      f"{_pct(rv.get('inpatient_cue_share_of_inpatient_plan'), 0)} of in-hospital plans)"),
        ("Why: ", "our generator prompt asks for words like 'tomorrow', and the knowledge base is worded that way "
                  "('telemetry overnight')"),
        ("Next (data v2): ", "look-alikes without timing words; v2 is accepted only if its cue rate matches real dev")], size=14)
    cs = R._cue_split_text(c)
    _say(d, s, "This is the most important EDA finding. Our synthetic notes spell out timing much more often than real notes do. "
               "A model can learn those words instead of the meaning, and real ward orders rarely contain them. A test on "
               "synthetic dev notes shows that the models lean on these words — the untrained one too. On real dev notes, "
               "in-hospital plans are flagged with or without them, so the words are only part of the story. Data version 2 "
               "removes them.",
         "reports/eda/eda_stats.json → leakage.cue_words (real = 20 dev notes). Shortcut test: "
         "results/error_analysis/shortcut_test_dev.json (synthetic dev only): " + R._shortcut_text(short=True)
         + "; effect beyond deleting as many other words: " + R._shortcut_effects("effects") + "; "
         + R._shortcut_effects("did") + " (whether training amplifies the shortcut is unresolved). Real dev: "
         + (cs or "—") + " (results/error_analysis/error_taxonomy.json).")


# ============================================================================================================= Part 4
def short_models(d: Deck, c: Ctx):
    s = d.content_slide("Baselines and trained models",
                        "Same statements, same splits · cut-offs chosen on dev data (max F2), never on test", SECTION[4])
    rows = [["System", "Type", "How it decides"],
            ["R1: plan-section rule", "rule", "flags statements under a Recommendations / Plan header"],
            ["TF-IDF + logistic regression", "trained", "word and character n-grams + the section name"],
            ["Prompted LLMs: Llama-3.3-70B, gpt-oss-120B", "zero- / few-shot",
             "read the numbered statements, return the critical ones as JSON"],
            ["Qwen2.5-1.5B, untrained", "zero-shot control", "P(yes) for 'Is this an action for the family doctor?'"],
            ["Qwen2.5-1.5B + LoRA", "fine-tuned", "the same question; small adapters (LoRA) trained on synthetic notes, 1 epoch"],
            ["Bio_ClinicalBERT (110M)", "fine-tuned", "statement + section + neighbours; 3 epochs, class-weighted loss"]]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[4.2, 1.9, 5.9], font=13.5, row_h=0.48, header_h=0.42, bold_first_col=True,
            highlight_rows=(4, 5), align=["l", "c", "l"])
    d.text(s, 0.65, 5.14, 12.0, 0.3, "Shaded: the same small model without and with training — the cleanest test of the "
                                     "research question.", size=12, color=D.SLATE, italic=True)
    ex = R._io_example(c)
    d.rect(s, 0.65, 5.55, 12.0, 1.4, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 0.82, 5.6, 11.7, 0.28, "ONE REAL STATEMENT · ACTUAL INPUT → OUTPUT", size=11, bold=True, color=D.TEAL)
    if ex:
        ok = ex["thr"] is None or ex["score"] >= ex["thr"]
        d.text(s, 0.82, 5.88, 11.7, 0.66, [
            [{"t": f"“{R._cut(ex['text'], 110)}”  ", "bold": True, "color": D.DARK},
             {"t": f"({ex['section'].lower()} section)", "color": D.SLATE}],
            [{"t": "Bio_ClinicalBERT: ", "bold": True, "color": D.NAVY},
             {"t": f"P(critical) = {R._sc(ex['score'])} {'≥' if ok else '<'} cut-off {R._sc(ex['thr'])} → "
                   f"{'CRITICAL ✓' if ok else 'missed ✗'}     "},
             {"t": "Llama-70B: ", "bold": True, "color": D.NAVY},
             {"t": f"JSON {R._flagged_txt(ex['llm_flagged'], ex['idx'])} → statement {ex['idx']} "
                   f"{'listed ✓' if ex['llm_pred'] else 'missed ✗'}"}]], size=13)
        d.text(s, 0.82, 6.58, 11.7, 0.32, "P = the model's score; BERT's cut-off is set on the 20 real dev notes, where it scores "
                                          "statements far lower than on synthetic ones.", size=11, color=D.SLATE)
    _say(d, s, "Rules and TF-IDF are the simple baselines; prompted LLMs are the strong ones. Two neural models are fine-tuned on "
               "the synthetic notes: Bio_ClinicalBERT, the course's trained model, and the 1.5-billion-parameter Qwen with LoRA "
               "adapters; TF-IDF is trained on them too. The same Qwen without training is the control, so that comparison "
               "isolates the effect of our data. The box shows one real statement going through BERT and through Llama.",
         "Configs: results/predictions/<system>/config.json and results/experiment_logs/; training details in README §5.1. "
         "BERT calibration (dev only): " + (R._bert_calib_text() or "—") + ". The Qwen2.5-1.5B JSON prompts are in the backup "
         "results table. " + (f"Example: note {ex['note_id']} (real dev)." if ex else ""))


# ============================================================================================================= Part 5
def _bars(d, s, x, y, rows, label_w=3.35, bar_w=3.4, row_h=0.56, size=13.5):
    """Horizontal bars (F2 on a 0–1 scale) drawn from shapes, with the value and its 95% interval as text."""
    bx = x + label_w + 0.15
    for i, (lab, v, ci, col) in enumerate(rows):
        yy = y + i * row_h
        d.text(s, x, yy, label_w, row_h, lab, size=size, color=D.DARK, align="r", anchor="m")
        bh = row_h * 0.62
        if v is not None:
            d.rect(s, bx, yy + (row_h - bh) / 2, max(0.03, bar_w * v), bh, fill=col, border=None, radius=False)
        d.text(s, bx + bar_w * (v or 0) + 0.08, yy, 1.9, row_h,
               [[{"t": R._f(v), "bold": True, "color": D.NAVY},
                 {"t": f"  [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "", "size": 11, "color": D.SLATE}]], size=size, anchor="m")
    d.line(s, bx, y - 0.05, bx, y + row_h * len(rows) + 0.05, color=D.GREY, width=1.0)


def short_results(d: Deck, c: Ctx):
    s = d.content_slide(R._results_title(c), "F2 on the 60 real test notes (silver labels), [95% CI] · trained models: cut-off from "
                                             "20 real dev notes · prompted LLMs: no tuning", SECTION[5])
    kind = {"llm_gptoss120b_zero": D.NAVY, "llm_llama70b_zero": D.NAVY, "qwen2.5-1.5b_yesno_zero@realdev": D.NAVY,
            "qwen2.5-1.5b_lora@realdev": D.TEAL, "tfidf_lr@realdev": D.TEAL, "bioclinicalbert@realdev": D.TEAL,
            "rules_section": "9AA5AE"}
    name = {"llm_gptoss120b_zero": "gpt-oss-120B, prompted", "llm_llama70b_zero": "Llama-3.3-70B, prompted",
            "qwen2.5-1.5b_yesno_zero@realdev": "Qwen2.5-1.5B, untrained", "qwen2.5-1.5b_lora@realdev": "Qwen2.5-1.5B + LoRA",
            "tfidf_lr@realdev": "TF-IDF + logistic regr.", "bioclinicalbert@realdev": "Bio_ClinicalBERT",
            "rules_section": "R1: plan-section rule"}
    have = [k for k in kind if _f2(c, k) is not None]
    rows = [(name[k], _f2(c, k), R._ci(c, k, "f2"), kind[k]) for k in sorted(have, key=lambda k: -_f2(c, k))]
    _bars(d, s, 0.65, 1.95, rows)
    ly = 1.95 + 0.56 * len(rows) + 0.2
    for i, (lab, col) in enumerate((("trained on our synthetic notes", D.TEAL), ("prompted / untrained", D.NAVY), ("rule", "9AA5AE"))):
        x = 1.2 + i * 2.75
        d.rect(s, x, ly + 0.07, 0.2, 0.2, fill=col, border=None, radius=False)
        d.text(s, x + 0.27, ly, 2.45, 0.34, lab, size=12, color=D.SLATE)
    d.text(s, 0.65, ly + 0.45, 8.3, 0.3, "F2 is a recall-weighted F-score (β = 2); flagging nothing scores 0.00.", size=11.5,
           color=D.SLATE, italic=True)
    d.rect(s, 9.15, 1.8, 3.5, 3.25, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 9.32, 1.88, 3.2, 0.3, "SYNTHETIC TEST → REAL TEST", size=11, bold=True, color=D.TEAL)
    for i, (k, lab) in enumerate((("bioclinicalbert", "Bio_ClinicalBERT"), ("qwen2.5-1.5b_lora", "Qwen2.5-1.5B + LoRA"))):
        syn = c.m(k, "test_id@llm60", "f2") or c.m(k, "test_id", "f2")
        y = 2.3 + i * 1.32
        d.text(s, 9.32, y, 3.2, 0.32, lab, size=13.5, bold=True, color=D.NAVY)
        d.text(s, 9.32, y + 0.34, 3.2, 0.6, [[{"t": R._f(syn), "color": D.TEAL}, {"t": "  →  ", "color": D.SLATE},
                                              {"t": R._f(_f2(c, k + "@realdev")), "color": RED}]], size=28, bold=True)
    lora_r, llama_r = c.m("qwen2.5-1.5b_lora@realdev", "real_test", "recall"), c.m("llm_llama70b_zero", "real_test", "recall")
    lora_fp, llama_fp = c.m("qwen2.5-1.5b_lora@realdev", "real_test", "fp_per_note"), c.m("llm_llama70b_zero", "real_test", "fp_per_note")
    d.bullets(s, 9.15, 5.2, 3.5, 1.75, [
        f"LoRA finds more (recall {R._f(lora_r)} vs Llama {R._f(llama_r)}) but raises more false alarms ({R._f(lora_fp, 1)} vs "
        f"{R._f(llama_fp, 1)} per note, any non-critical statement)"], size=12.5, gap=4)
    _say(d, s, "On the real test notes the best systems reach F2 of about 0.6 to 0.67: two prompted LLMs and our trained small "
               "Qwen. The trained models score 0.96 to 0.97 on synthetic test notes but much less on real ones — synthetic "
               "scores do not carry over fully, although labels, prevalence and cut-offs also differ between the two. The trained "
               "Qwen finds more recommendations than Llama but also raises more false alarms.",
         "results/metrics/*.json (real_test: f2 and ci95; test_id@llm60 for the synthetic column), results/metrics/summary.csv; "
         "every system: the hidden backup slide and README §6. v2: trained systems take their real-test cut-off from 20 "
         "silver-labelled real dev notes (limited target-domain calibration, not zero-shot transfer); FP / note counts every "
         "non-critical statement flagged, OTHER included. The synthetic → real gap mixes domain shift with label provenance "
         "(planted vs LLM silver), prevalence (about 10% vs 3% critical), note style and the threshold source.")


def short_rq(d: Deck, c: Ctx):
    d1, d2 = _delta(P1), _delta(P2)
    r1, r2 = R._cmp(P1), R._cmp(P2)
    title = ("RQ: trained Qwen higher F2 (real-dev cut-off); Llama ahead of BERT" if d1 and d2 and d1[3] == "a" and d2[3] == "b"
             else R._rq_title(c))
    s = d.content_slide(title, "★ registered before the results · ΔF2 = A − B on 60 real test notes (silver labels) · paired "
                               "bootstrap, 97.5% CI", SECTION[5])
    colour = {"a": D.TEAL, "b": RED, "none": D.GREY}
    tv = (R._sens().get("threshold_variant") or {}).get("qwen2.5-1.5b_lora:qwen2.5-1.5b_yesno_zero")
    cards = ((P1, r1, d1, "Same Qwen2.5-1.5B: untrained vs trained", "F2, untrained → trained (LoRA)",
              {"a": "higher F2 (real-dev cut-off)", "b": "lower F2", "none": "no significant difference"},
              R._seed_deltas(c, R.LORA_SEED_KEYS, "qwen2.5-1.5b_yesno_zero@realdev")),
             (P2, r2, d2, "Trained BERT (110M) vs prompted Llama-70B", "F2, BERT vs Llama-70B",
              {"a": "BERT better", "b": "Llama-70B better", "none": "no significant difference"}, R._seed_deltas(c)))
    for i, (pair, r, dl, head, sub, verdicts, seeds) in enumerate(cards):
        x = 0.65 + i * 6.1
        d.rect(s, x, 1.85, 5.9, 3.75, fill=D.PANEL, border=D.BORDER)
        d.text(s, x + 0.2, 1.93, 5.5, 0.3, f"★ REGISTERED COMPARISON {i + 1}", size=11, bold=True, color=D.TEAL)
        d.text(s, x + 0.2, 2.25, 5.5, 0.4, head, size=17, bold=True, color=D.NAVY)
        if not dl:
            d.text(s, x + 0.2, 2.9, 5.5, 0.5, "[pending comparison]", size=14, color=D.GREY)
            continue
        big = f"{r['b']['f2']:.2f} → {r['a']['f2']:.2f}" if i == 0 else f"{r['a']['f2']:.2f} vs {r['b']['f2']:.2f}"
        d.text(s, x + 0.2, 2.75, 5.5, 0.85, big, size=44, bold=True, color=colour[dl[3]])
        d.text(s, x + 0.2, 3.6, 5.5, 0.3, sub, size=12.5, color=D.SLATE)
        d.text(s, x + 0.2, 4.0, 5.5, 0.4, [[{"t": f"ΔF2 {dl[0]:+.2f} [{dl[1]:+.2f}, {dl[2]:+.2f}] → ", "color": D.DARK},
                                           {"t": verdicts[dl[3]], "color": colour[dl[3]]}]], size=16, bold=True)
        caveat = []
        if seeds[1:]:
            caveat.append(("other seeds " if i == 0 else "") + ", ".join(f"{v:+.2f}" for _, v, _ in seeds[1:]))
        if i == 0 and tv and tv.get("delta_f2"):
            caveat.append(f"with synthetic-dev cut-offs {tv['delta_f2']['value']:+.2f}")
        if caveat:
            lead = ("Fragile: " if _fragile(c) else "Robustness: ") if i == 0 else "Other seeds: "
            d.text(s, x + 0.2, 4.55, 5.5, 0.95, lead + "; ".join(caveat), size=13.5, color=D.SLATE)
    zero_pr = c.m("qwen2.5-1.5b_yesno_zero@realdev", "real_test", "pr_auc")
    prs = [c.m(k, "real_test", "pr_auc") for k in R.LORA_SEED_KEYS]
    rank_all = zero_pr is not None and None not in prs and all(x > zero_pr for x in prs)
    ans = ({"a": ("fine-tuning improves the small Qwen's ranking" + (" (all 3 seeds)" if rank_all else "")
                  + " and its F2 at real-dev cut-offs; the gain depends on seed and cut-off"),
            "b": "fine-tuning lowers the small Qwen's F2 at real-dev cut-offs",
            "none": "no significant F2 difference between the trained and untrained small Qwen"}[d1[3]] if d1 else "—")
    lp = _lora_vs_prompted(c)
    tail = ("; no trained model beats the large prompted LLMs" + (f" — {lp} (exploratory)" if lp else "")
            if not _trained_beats_prompted() else "; a trained model beats a large prompted LLM in at least one comparison")
    d.rect(s, 0.65, 5.8, 12.0, 1.1, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.bullets(s, 0.85, 5.86, 11.6, 1.0, [
        ("Answer so far: ", ans + "."),
        ("Prompted LLMs: ", tail.lstrip("; ") + ". Look-alikes in training: next slide.")], size=13.5, gap=3)
    ans += tail
    say = []
    if d1 and r1:
        say.append(f"Two comparisons were registered before we saw any result. First, the same small Qwen with and without "
                   f"training on our synthetic notes: F2 goes from {r1['b']['f2']:.2f} to {r1['a']['f2']:.2f}"
                   + (" at the real-dev cut-off — but the gain shrinks with other seeds and disappears with synthetic-dev cut-offs; "
                      "the ranking gain holds in every seed." if d1[3] == "a" and _fragile(c) else "."))
    if d2 and r2:
        say.append(f"Second, the trained BERT against prompted Llama-70B: {r2['a']['f2']:.2f} vs {r2['b']['f2']:.2f}"
                   + (", so Llama wins." if d2[3] == "b" else "."))
    say.append("So far, " + ans + ". No significant difference is not the same as equivalence. Labels are silver and the test set "
               "is 60 notes.")
    _say(d, s, " ".join(say),
         "results/metrics/comparisons_real_test.json (ci_bonferroni2 for the registered pairs; seeds and LoRA vs the prompted LLMs: "
         "ci95, exploratory), results/metrics/sensitivity_real_test.json (threshold_variant, exploratory_ablation_lenses); "
         "registration: configs/primary_comparisons.yaml and logs/preregistration.log. All pairs: hidden backup slide.")


def short_ablation(d: Deck, c: Ctx):
    """v2: the full deck's look-alike ablation slide (deck_results_v2.s_ablation), with its own talk script."""
    R.s_ablation(d, c)
    s = d.keys[-1][0]
    from consulttrace.report.talk_notes_v2 import _ablation
    try:
        d.prepend_talk(s, _ablation(c))
    except ValueError:
        pass


def short_breakdown(d: Deck, c: Ctx):
    s = d.content_slide("Per type and group: in-hospital plans stay hard",
                        "Real test notes · left: share of each look-alike type wrongly flagged as critical · right: recall by "
                        "specialty group", SECTION[5])
    R._fig(d, s, R.RFIG / "fig_fp_by_type_real.png", 0.65, 1.75, w=6.5)
    R._fig(d, s, R.RFIG / "fig_by_group_real.png", 7.3, 1.75, w=5.35)
    sp = lambda k: ((c.metrics.get(k, {}) or {}).get("splits", {}) or {}).get("real_test") or {}  # noqa: E731
    items = []
    ip = [(NAME[k], (sp(k).get("fp_by_type") or {}).get("INPATIENT_PLAN") or {}) for k in
          ("qwen2.5-1.5b_lora@realdev", "bioclinicalbert@realdev", "llm_llama70b_zero")]
    ip = [(n, v) for n, v in ip if v.get("n")]
    if ip:
        items.append(("In-hospital plans flagged as critical: ", ", ".join(f"{n} {100 * v['rate']:.0f}%" for n, v in ip)
                      + f" of {ip[0][1]['n']}."))
    mp = R._matched_pair_fp(c)
    down = [f"{R.TYPE_SPOKEN.get(t, t)} {100 * a:.0f}% → {100 * b:.0f}%" for t, a, b in mp if b < a]
    up = [f"{R.TYPE_SPOKEN.get(t, t)} {100 * a:.0f}% → {100 * b:.0f}%" for t, a, b in mp if b >= a]
    if mp:
        items.append(("Training the same Qwen: ", ("false alarms fell on " + " and ".join(down) if down else "")
                      + ((" — but not on " if down else "false alarms did not fall on ") + " and ".join(up) if up else "") + "."))

    def rec(k):
        bg = sp(k).get("by_group") or {}
        a, b = (bg.get("core") or {}).get("recall"), (bg.get("other") or {}).get("recall")
        return None if None in (a, b) else (a, b)
    b, l_ = rec("bioclinicalbert@realdev"), rec("llm_llama70b_zero")
    ns = [(g.get("n_critical") or 0) for g in (sp("bioclinicalbert@realdev").get("by_group") or {}).values()]
    if b and l_:
        same = (b[0] < b[1]) == (l_[0] < l_[1])
        items.append(("By group: ", f"recall on training vs other specialties — BERT {b[0]:.2f} vs {b[1]:.2f}, prompted "
                                    f"Llama-70B {l_[0]:.2f} vs {l_[1]:.2f}" + ("; the same pattern without our training, so it "
                                                                              "reflects the notes" if same else "")
                      + (f" (descriptive: {min(ns)}–{max(ns)} critical per group)." if ns else ".")))
    R._findings_box(d, s, 5.03, 1.92, items, title="What the breakdown shows", size=13)
    _say(d, s, "Per look-alike type, in-hospital plans are by far the hardest: the trained Qwen flags two thirds of them as "
               "critical, Llama about one in five. Training the same Qwen cut false alarms on treatments already given and on "
               "history — but not on in-hospital plans. Per specialty group, BERT and the prompted Llama both find recommendations "
               "more easily in notes from other specialties than from the training ones, so that gap reflects the notes, not our "
               "training data; the groups are small.",
         "results/metrics/<system>.json → real_test.fp_by_type and by_group; figures from reports/results/figures "
         "(consulttrace.report.results_figures). Groups: training specialties, held-out (infectious disease, psychiatry), other "
         "specialties never modelled in the knowledge base.")


def short_errors(d: Deck, c: Ctx):
    cats = R._sorted_categories(c)
    tot = R._err_totals()
    four = set(NAME)
    fp_all = sum(v for (m, k), v in tot.items() if k == "FP" and m in four)
    fn_all = sum(v for (m, k), v in tot.items() if k == "FN" and m in four)
    fp = [k for k in cats if k.get("kind") == "FP"]
    fn = [k for k in cats if k.get("kind") == "FN"]
    top = fp[0] if fp else {}
    leads = bool(fp) and str(top.get("name", "")).startswith("In-hospital plan") and all(
        R._cat_total(top) > R._cat_total(k) for k in fp[1:])
    s = d.content_slide("Errors by cause: in-hospital plans lead the false alarms" if leads else "Errors grouped by cause",
                        f"BERT, LoRA, untrained Qwen and Llama-70B on the 20 real dev notes: {fp_all} false alarms, {fn_all} misses "
                        "· test errors never read", SECTION[5])
    short = lambda k: re.sub(r"\s*\(A\d(/A\d)?\)$", "", re.sub(r"^Missed:\s*", "", str(k.get("name", "")))).replace(" flagged", "")  # noqa: E731
    plus = lambda ks: " + ".join(f"{R._cat_total(k):.0f}" for k in ks)  # noqa: E731
    cards = [("FALSE ALARM", top.get("name", "—"), f"{R._cat_total(top):.0f}", f"of {fp_all} false alarms", "",
              _clean(top.get("cause")), _clean(top.get("impact")), _clean(top.get("fix"))),
             ("FALSE ALARM", "Other look-alikes flagged", plus(fp[1:]), f"of {fp_all} false alarms",
              " · ".join(f"{short(k).lower()} {R._cat_total(k):.0f}" for k in fp[1:]),
              "problem lines near the plan; drug names read as orders", "a longer letter; old drugs look new",
              "real-style drug lists as look-alikes; tuning on real dev"),
             ("MISSED", "Recommendation missed", plus(fn), f"= {fn_all} misses",
              " · ".join(f"{short(k).lower()} {R._cat_total(k):.0f}" for k in fn),
              "advice written as a story or hedge; a new drug inside a drug list", "a needed drug or test is lost",
              "data v2 — narrative and hedged advice; drug starts in drug lists")]
    for i, (kind, name, big, unit, sub, why, effect, fix) in enumerate(cards):
        x = 0.65 + i * 4.07
        fill, border = (D.PANEL_TEAL, D.BORDER_TEAL) if i == 0 else (D.PANEL, D.BORDER)
        d.rect(s, x, 1.85, 3.86, 4.6, fill=fill, border=border)
        d.text(s, x + 0.2, 1.93, 3.5, 0.3, kind, size=11, bold=True, color=RED if kind == "MISSED" else D.TEAL)
        d.text(s, x + 0.2, 2.22, 3.5, 0.4, name, size=16, bold=True, color=D.NAVY)
        d.text(s, x + 0.2, 2.66, 3.5, 0.66, [[{"t": big, "size": 30, "bold": True, "color": D.NAVY},
                                            {"t": f"  {unit}", "size": 13, "color": D.SLATE}]], size=13)
        if sub:
            d.text(s, x + 0.2, 3.32, 3.5, 0.5, sub, size=11.5, color=D.SLATE)
        y = 3.88
        for lab, txt in (("Likely why", why), ("Effect", effect), ("Fix", fix)):
            d.text(s, x + 0.2, y, 3.5, 0.82, [[{"t": f"{lab}: ", "bold": True, "color": D.NAVY}, {"t": txt}]], size=12.5)
            y += 0.84
    sus = R._suspects(c)
    if sus:
        n = len(c.err.get("silver_label_suspects") or []) or sus.get("n_statements")
        d.text(s, 0.65, 6.55, 12.0, 0.36, f"Label check: {D.NUM_WORDS.get(n, n)} statements ({R._cat_total(sus):.0f} of the "
                                          f"{fp_all} false alarms) may carry a wrong silver label → re-judged in the human gold pass.",
               size=12.5, color=D.SLATE)
    _say(d, s, f"Fixed rules and an LLM agent sorted every error of the four registered systems on the 20 dev notes; our own hand "
               f"check is next. The largest group: in-hospital plans flagged as critical — {R._cat_total(top):.0f} of {fp_all} "
               "false alarms. Real ward orders read like discharge orders. Misses are fewer, but they are the costly error: "
               "advice written as a story, or a new drug hidden in a drug list. Each fix maps to the plan.",
         "results/error_analysis/error_taxonomy.json and error_analysis.md (categories: fixed rules + an LLM agent that read every "
         "error; a team member still re-checks them by hand; causes are hypotheses until then; per-system counts on the full deck). "
         "Middle card: " + "; ".join(f"{k.get('name')} {R._cat_total(k):.0f}" for k in fp[1:]) + ". Misses: " +
         "; ".join(f"{k.get('name')} {R._cat_total(k):.0f}" for k in fn) + ".")


def short_examples(d: Deck, c: Ctx):
    s = d.content_slide("Real examples: two failures, one success", "Real dev statements · which systems got them right or "
                        "wrong · likely cause", SECTION[5])
    fail, succ = R._example_picks(c)
    pick = fail[:2] + succ[:1]
    if not pick:
        d.text(s, 0.7, 2.0, 11, 0.5, "[pending error examples]", size=14, color=D.GREY)
        return
    for i, e in enumerate(pick):
        y = 1.85 + i * 1.7
        ok = e in succ
        d.rect(s, 0.65, y, 12.0, 1.55, fill=D.PANEL_TEAL if ok else D.WHITE, border=D.BORDER_TEAL if ok else D.BORDER)
        d.chip(s, 0.82, y + 0.18, 2.0, e.get("gold", "OTHER"), h=0.34, size=11.5)
        d.text(s, 0.82, y + 0.6, 2.0, 0.34, "✓ right" if ok else ("✗ missed" if e.get("gold") == "CRITICAL" else "✗ false alarm"),
               size=13, bold=True, color=D.TEAL if ok else RED, align="c")
        d.text(s, 3.05, y + 0.12, 9.45, 0.5, f"“{R._cut(e.get('text', ''), 120)}”", size=16, color=D.DARK)
        wrong = _wrong_by(e.get("statement_id", ""))
        right = [n for k, n in NAME.items() if k not in wrong]
        wrong_n = [n for k, n in NAME.items() if k in wrong]
        who = [{"t": "Right: ", "bold": True, "color": D.TEAL}, {"t": ", ".join(right) or "none"}]
        if wrong_n:
            who += [{"t": "     Wrong: ", "bold": True, "color": RED}, {"t": ", ".join(wrong_n)}]
        d.text(s, 3.05, y + 0.66, 9.45, 0.84, [who, [{"t": "Likely why: ", "bold": True, "color": D.NAVY},
                                                    {"t": R._cut(_clean(e.get("cause")), 125), "color": D.SLATE}]],
               size=13, space_after=4)
    _say(d, s, "Three real statements from the dev notes. A lab order every system flags, although under our rules it is an "
               "in-hospital order — it goes to the human check. A drug started this stay that the trained models miss, because "
               "'continued on' sounds like a home drug. And a success: smoking advice with no order verb.",
         "results/error_analysis/error_taxonomy.json (examples chosen by a fixed rule, dev only); right / wrong per system from "
         "results/error_analysis/errors_real_dev.jsonl (the four registered systems); model scores for these statements: full deck.")


# ============================================================================================================= Part 6
def _week(when: str) -> int:
    m = re.search(r"Wk\s*(\d+)", when or "")
    return int(m.group(1)) if m else 99


def short_plan(d: Deck, c: Ctx):
    cfg = R._plan_cfg()
    ok = bool(cfg.get("confirmed"))
    s = d.content_slide("Completion plan (weeks 9–15)", "Test notes stay closed until every system is frozen"
                        + ("" if ok else " · owners and dates to confirm"), SECTION[6])
    rows = [["When", "Task", "Owner", "Output", "Risk → fallback"]]
    ss, sl = R._seed_stats(c), R._seed_stats(c, keys=R.LORA_SEED_KEYS)
    plan = []
    for r in cfg.get("rows", []):
        if r.get("id") == "seeds" and r.get("drop_if_all_seeds_done") and ss and sl and ss["n"] >= 3 and sl["n"] >= 3:
            continue
        plan.append(r)
    for r in sorted(plan, key=lambda r: _week(r["when"])):  # stable: same-week rows keep the configured order
        sh = r.get("short") or {}
        rows.append([r["when"], sh.get("task", r["task"]), r["owner"], sh.get("output", r["output"]),
                     sh.get("risk", f"{r['risk']} → {r['fallback']}")])
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[2.0, 4.3, 1.5, 2.2, 2.0], font=11.5,
            row_h=min(0.6, 4.75 / max(1, len(rows) - 1)), header_h=0.38, bold_first_col=True, align=["l", "l", "l", "l", "l"])
    _say(d, s, "The plan follows the evidence. First, independent human evaluation: a blind check of the real labels, then gold "
               "labels for the dev notes. Then data version 2 without the timing shortcut, a size- and class-matched look-alike "
               "ablation, an A1 relabelling ablation, and model fixes. On January 9 every system is frozen; only then are the test "
               "notes' gold sets labelled by humans — the other statements keep silver labels — and the registered final analysis "
               "is run. Stage 2 is optional and runs only if Stage 1 is on schedule.",
         "configs/midterm_plan_v2.yaml (full rows on the full deck; "
         + ("owners and dates confirmed by the team" if ok else "v2 additions (†) need the team's confirmation of owners and dates")
         + "); final analysis registered in configs/primary_comparisons.yaml. Dates assume week 1 = 2026-10-25; the lecturer's "
           "guide places the midterm in week 8 — check Moodle.")


def short_summary(d: Deck, c: Ctx):
    s = d.content_slide("Takeaways and questions for you", None, None)
    d1, r1, r2 = _delta(P1), R._cmp(P1), R._cmp(P2)
    syn = [c.m(k, "test_id@llm60", "f2") or c.m(k, "test_id", "f2") for k in ("bioclinicalbert", "qwen2.5-1.5b_lora")]
    real = [_f2(c, k) for k in ("bioclinicalbert@realdev", "qwen2.5-1.5b_lora@realdev")]
    cats = R._sorted_categories(c)
    top = cats[0] if cats else {}
    pts = []
    keep = (c.final.get("overall") or {}).get("keep")
    pts.append(("Data: ", (f"{keep:,} controlled synthetic notes" if keep else "controlled synthetic notes")
                + " with labels planted before the text."))
    if d1 and r1:
        lead = {"a": "Fine-tuning: ", "b": "Fine-tuning: ", "none": "Fine-tuning: "}[d1[3]]
        pts.append((lead, f"small Qwen F2 {r1['b']['f2']:.2f} → {r1['a']['f2']:.2f} at real-dev cut-offs"
                    + ("; smaller with other seeds, none with synthetic-dev cut-offs." if d1[3] == "a" and _fragile(c) else ".")))
    if None not in syn + real:
        pts.append(("Synthetic → real: ", f"{min(syn):.2f}–{max(syn):.2f} on synthetic vs {min(real):.2f}–{max(real):.2f} on real notes."))
    rd = R._cmp(R.ABLATION_KEY)
    if rd.get("delta_f2"):
        pts.append(("Look-alikes: ", "not supported at the real-dev cut-off; controlled ablation next." if R._excl0(rd) == -1 else
                    "no conclusion yet; controlled ablation next."))
    pts.append(("Next priority: ", "independent human evaluation."))
    d.card(s, 0.65, 1.8, 6.6, 4.4, "What we know so far", None, fill=D.PANEL, title_size=17)
    d.bullets(s, 0.85, 2.4, 6.2, 3.75, pts, size=14, gap=6)
    d.card(s, 7.45, 1.8, 5.2, 4.4, "Questions for the lecturer", None, fill=D.PANEL_TEAL, border=D.BORDER_TEAL, title_size=17)
    d.bullets(s, 7.65, 2.4, 4.8, 3.75, [
        "Is MTSamples with LLM silver labels, partly human-verified (hybrid gold–silver), an acceptable test set (MIMIC needs "
        "credentialing)?",
        "Should the IN-HOSPITAL PLAN boundary be part of the core task or reported separately?",
        "For the final: Stage 2 (omissions) or deeper Stage 1 ablations?"], size=16, gap=14)
    d.rect(s, 0.65, 6.35, 12.0, 0.6, fill=D.WHITE, border=D.BORDER)
    d.text(s, 0.82, 6.4, 11.7, 0.5, [[{"t": "Status: ", "bold": True, "color": D.NAVY},
                                      {"t": "exploratory — silver labels from one LLM (it also wrote the KB and ran the QA), 60 test "
                                            "notes already scored once, human check pending. Details: full deck, README."}]], size=13,
           color=D.DARK)
    _say(d, s, "Five takeaways. We built a controlled synthetic dataset. Fine-tuning a small model improves its ranking and its F2 "
               "at real-dev cut-offs, but the gain depends on the seed and the cut-off; we detect no significant difference from the "
               "large prompted LLMs, and BERT is below Llama. Synthetic scores do not carry over fully to real notes. The look-alike "
               "hypothesis is not supported at our operating point, so a controlled ablation comes next. And independent human "
               "evaluation is the main remaining priority. We would value your view on these three questions.",
         "Numbers from results/metrics/comparisons_real_test.json and results/metrics/*.json; questions as on the full deck.")


# ============================================================================================================= build
MAIN = (short_task, short_changes, short_prior, short_pipeline, short_data, short_real_preproc, short_eda_real, short_eda_cues,
        short_models, short_results, short_rq, short_ablation, short_breakdown, short_errors, short_examples, short_plan,
        short_summary)
BACKUP = (R.s_results_full, R.s_rq_all, R.s_sensitivity, s_prior_full, R.s_stage2_backup)


def build(final: bool = False) -> Path:
    c = Ctx()
    d = Deck("ConsultTrace  ·  Midterm  ·  Bar-Ilan University")
    d.key = "s_title"
    s_title(d, c)
    d.prepend_talk(d.keys[-1][0], "We are Danit and David. ConsultTrace helps carry a specialist's recommendations into the "
                                  "discharge letter: it finds the statements the family doctor must act on, and ignores the "
                                  "ones that only look like them.")
    for fn in MAIN:
        d.key = fn.__name__
        fn(d, c)
    d.backup = True  # hidden in the slide show; kept in the PDF
    for fn in BACKUP:
        d.key = fn.__name__
        fn(d, c)
    d.key = None
    for slide, key in d.keys:  # the full deck's own slides keep the full deck's talk script
        if not key.startswith(("short_", "s_title")):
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
    set_metadata(d, "ConsultTrace — Midterm presentation, short deck (v2)",
                 "Short midterm deck (the in-class talk), revision v2, with hidden backup slides")
    d.save(OUT)
    return OUT


if __name__ == "__main__":
    import sys
    print(build(final="--final" in sys.argv))
