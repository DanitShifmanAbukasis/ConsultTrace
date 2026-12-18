"""Final presentation (slides/final/ConsultTrace_Final.pptx): the whole project end to end, built from the result files.

Follows the course's final-presentation guide (7 parts): project definition, achievements and contributions, methodology,
improvement cycles (effort), experimental results with concrete examples (one synthetic note through the final systems,
failure cases on real dev notes), interpretation and error analysis, conclusion and future work, plus hidden backup slides
(full tables, the examples in full, sensitivity analyses, panel statistics, ablations, real data in training and prompting
(S, D, worked examples), data v2, Stage 2, synthetic splits, debugging, limitations). Every number is read from a result
file through consulttrace.report.final_figures.Inputs (no number is typed by hand); the registered dev-only choices (final
variants, primary-3 model) come from their records until the final analysis carries them, and the examples from
results/final/examples/ (consulttrace.report.final_examples). A missing input renders an amber
"PENDING: <what>" box, so the deck builds at every stage; --final fails while any placeholder remains, and also for mock
inputs or a dev dry run of the final analysis. Design system: deck_lib (the proposal's navy/teal/amber, Aptos, label
colours). Slide-by-slide design and data sources: docs/final_deck_outline.md.

Speaker notes (2-5 sentences per slide) only with --with-notes (presenter copy, by default in build/slides/).

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_deck [--with-notes] [--final] [--out PATH] [--render]
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_deck --analysis results/final/dev_dry_run/final_analysis.json
        # the dev dry run (DEV DRY RUN banners) -> build/slides/ConsultTrace_Final_DRY_RUN.pptx, never slides/
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_figures --write-mock build/mock_final      # fake inputs
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_deck --root build/mock_final --render       # MOCK deck
--render exports the PDF (hidden backup slides included, as scripts/render_slides.sh does) and one PNG per slide with
LibreOffice + PyMuPDF; unlike render_slides.sh, its LibreOffice profile and font cache live under build/, not /tmp. For the
deck of the repository's own inputs it also refreshes the README figures visuals/visual_abstract.png and visuals/pipeline.png
(consulttrace.report.final_visuals: drawn with this deck's design; the pipeline is the diagram of slide 3).

Showcase input (written by the orchestrator): results/final/showcase/panel_deliberation_showcase.json; schema:
SHOWCASE_SCHEMA below (also docs/final_deck_outline.md).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from consulttrace.report import deck_lib as D
from consulttrace.report import final_figures as F

ROOT = D.ROOT
OUT = ROOT / "slides" / "final" / "ConsultTrace_Final.pptx"
OUT_NOTES = ROOT / "build" / "slides" / "ConsultTrace_Final_with_notes.pptx"  # presenter copy (git-ignored)
OUT_DRY = ROOT / "build" / "slides" / "ConsultTrace_Final_DRY_RUN.pptx"        # a deck of the dev dry run (git-ignored)
RENDER_DIR = ROOT / "build" / "final_render"
FOOTER = "ConsultTrace  ·  Final  ·  Bar-Ilan University"
SEC = {"def": "Project definition", "contrib": "Contributions", "method": "Methodology", "cycles": "Improvement cycles",
       "results": "Results", "interp": "Interpretation", "concl": "Conclusion", "backup": "Backup"}
PEND_FILL, PEND_TEXT, AMBER_DARK = "FFF4DE", "8A5A00", "9A6B12"
GOOD, BAD = "1F7A5C", "B4473E"
BAD_FILL, BAD_BORDER = "F8E9E7", "E7C4BF"    # a tested and rejected component (data v2)
MAX_WORDS = 150
SOURCE_URL = "https://www.mtsamples.com"
SOURCE_LINE = f"Real-note text: MTSamples, {SOURCE_URL} (shared for educational purposes)"
SOURCE_PARAPHRASE = f"Real notes: MTSamples.com, {SOURCE_URL} (paraphrased; shared for educational purposes)"
TEST_USE = "scored once after the freeze (second, disclosed use)"   # the one phrase for the 60 test notes
SHOWCASE_SCHEMA = """{
  "schema_version": 1,
  "phase": "syn | dev | test",                       # the panel phase the statement comes from
  "note_id": "mts-1234", "statement_id": "mts-1234#57", "section": "RECOMMENDATIONS",
  "excerpt": "<= 25 words of the statement",
  "rounds": [{"round": 0, "votes": {"<judge>": "LABEL" or "CRITICAL/SUBTYPE"}, "arguments": {"<judge>": "<= 25 words"}},
             {"round": 1, ...}],                      # judges: hospitalist, pcp, consultant, pharmacist, toc_nurse
  "outcome": {"label": "CRITICAL", "subtype": "MED_START", "source": "panel:consensus_r1", "rounds": 1}
             (or simply the final label as a string),
  "why_interesting": "<= 30 words",
  "key_arguments": [{"round": 1, "judge": "consultant"}]     # optional: the arguments to quote (default: changed minds)
}"""
TYPE_PLURAL = {"INPATIENT_PLAN": "In-hospital plans", "DONE_INPATIENT": "Treatments already given",
               "HISTORY": "History statements", "RULED_OUT": "Ruled-out diagnoses", "OTHER": "Other statements"}
DECISION_WORD = {"a_better": "A better", "b_better": "B better", "no_significant_difference": "no significant difference"}
NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


# ------------------------------------------------------------------------------------------------------------- format
def f2(x, nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def sg(x, nd: int = 2) -> str:
    return "—" if x is None else f"{x:+.{nd}f}"


def pc(x, nd: int = 0) -> str:
    return "—" if x is None else F.pct_label(x, nd)   # one decimal near 100%: 1,253 of 1,256 is 99.8%, not 100%


def ci(c, signed: bool = False) -> str:
    if not c or None in c:
        return ""
    f = sg if signed else f2
    return f"[{f(c[0])}, {f(c[1])}]"


def plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.\-]*", text))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


# ------------------------------------------------------------------------------------------------------------- deck
class FinalDeck(D.Deck):
    """deck_lib.Deck plus PENDING placeholders, optional speaker notes and layout checks."""

    def __init__(self, with_notes: bool = False):
        super().__init__(FOOTER)
        self.with_notes = with_notes
        self.pending: list[str] = []

    def pend(self, what: str) -> str:
        """Inline placeholder text (the final check refuses any 'PENDING')."""
        self.pending.append(f"slide {self.n}: {what}")
        return f"PENDING: {what}"

    def pend_run(self, what: str, size: float | None = None) -> dict:
        r = {"t": self.pend(what), "color": PEND_TEXT, "bold": True}
        if size:
            r["size"] = size
        return r

    def pending_box(self, s, x, y, w, h, what: str, size: float = 13) -> None:
        self.pending.append(f"slide {self.n}: {what}")
        self.rect(s, x, y, w, h, fill=PEND_FILL, border=D.AMBER, line_w=1.5)
        self.text(s, x + 0.2, y + 0.1, w - 0.4, h - 0.2, [[{"t": "PENDING: ", "bold": True, "color": PEND_TEXT},
                                                          {"t": what, "color": PEND_TEXT}]],
                  size=size, anchor="m", align="c")

    def figure(self, s, path, x, y, w, h, what: str) -> None:
        if path and Path(path).exists():
            self.image(s, path, x, y, w=w, h=h)
        else:
            self.pending_box(s, x, y, w, h, what)

    def say(self, s, talk: str, sources: str = "") -> None:
        if self.with_notes:
            self.notes(s, f"SAY: {talk}" + (f"\n\nSOURCES: {sources}" if sources else ""))

    def kicker(self, s, x, y, w, text: str, color: str = D.TEAL) -> None:
        self.text(s, x, y, w, 0.27, text, size=11, bold=True, color=color)

    def caption(self, s, x, y, w, text: str, h: float = 0.3, size: float = 11) -> None:
        self.text(s, x, y, w, h, text, size=size, italic=True, color=D.SLATE)

    def source_line(self, s, text: str = SOURCE_LINE) -> None:
        self._quiet = True
        tb = self.text(s, 4.75, 7.08, 7.4, 0.26, text, size=10.5, color=D.GREY, align="r")
        self._quiet = False
        tb.text_frame.paragraphs[0].runs[0].hyperlink.address = SOURCE_URL


def kb_totals() -> dict | None:
    try:
        from consulttrace import kb as kbmod
        specs = kbmod.load_all()
    except Exception:  # the knowledge base is a project file; without it the counts are pending
        return None
    archs = [a for spec in specs.values() for a in spec["archetypes"]]
    return {"specialties": len(specs), "archetypes": len(archs)}


class Ctx:
    """The inputs, the figures and the small derived quantities the slides share."""

    def __init__(self, inp: F.Inputs, figs: dict, d: FinalDeck):
        self.inp, self.figs, self.d = inp, figs, d
        self.kb = kb_totals()
        ds = inp["dataset"] or {}
        self.syn = ds.get("synthetic") or {}
        self.real = ds.get("real_silver") or ds.get("real") or {}

    # numbers with a placeholder when missing ------------------------------------------------------------------
    def v(self, x, what: str, fmt: str = "{:,}") -> str:
        return self.d.pend(what) if x is None else fmt.format(x)

    def syn_total(self, key: str) -> int | None:
        return sum(v.get(key, 0) for v in self.syn.values()) if self.syn else None

    def real_total(self, key: str) -> int | None:
        return sum(v.get(key, 0) for v in self.real.values()) if self.real else None

    def real_split(self, split: str, key: str = "notes"):
        return (self.real.get(split) or {}).get(key)

    # final analysis -----------------------------------------------------------------------------------------
    @property
    def fa(self) -> dict | None:
        return self.inp.fa

    def m(self, name: str) -> dict | None:
        return self.inp.op(name)

    def f2_of(self, name: str):
        return (self.m(name) or {}).get("f2")

    def n_eval_notes(self):
        lab = (((self.fa or {}).get("inputs") or {}).get("labels") or {}).get("test" if self.inp.split == "real_test" else "dev")
        return (((lab or {}).get("splits") or {}).get(self.inp.split) or {}).get("n_notes") or self.real_split(self.inp.split)

    def eval_words(self) -> str:
        return "test" if self.inp.split == "real_test" else "dev (dry run)"

    def level(self) -> float:
        return ((self.fa or {}).get("settings") or {}).get("primary_level") or 1 - 0.05 / 3

    def lvl(self) -> str:
        return f"{100 * self.level():.2f}%"

    def n_test(self) -> str:
        return self.v(self.real_split("real_test"), "number of test notes")

    def n_dev(self) -> str:
        return self.v(self.real_split("real_dev"), "number of dev notes")

    def best(self) -> str | None:
        return F.best_system(self.inp)

    def best_trained(self) -> str | None:
        rows = [r for r in self.inp.main_rows() if r.family in ("trained", "variant")]
        return max(rows, key=lambda r: r.m["f2"]).name if rows else None

    def prim(self, pid: str) -> dict | None:
        p = self.inp.primary(pid)
        return p if p and p.get("available") else None

    def delta(self, p: dict | None, m: str = "f2", primary: bool = True) -> dict | None:
        d = (((p or {}).get("result") or {}).get("delta") or {}).get(m)
        if d and primary and d.get("ci_primary"):
            return {"value": d["value"], "ci": d["ci_primary"]}
        return {"value": d["value"], "ci": d.get("ci95")} if d else None

    def panel(self, phase: str) -> dict | None:
        return self.inp.panel(phase)

    def sec(self, a: str, b: str) -> dict | None:
        """The exploratory comparison A − B (95%) when the final analysis could compute it."""
        r = self.inp.secondary(a, b)
        return r if r and r.get("available") else None

    def sys_state(self, name: str) -> str:
        """'ok' (metrics on the evaluation split), 'pending' (no final analysis yet) or 'not run' (registered, unavailable)."""
        if self.m(name):
            return "ok"
        return "pending" if self.fa is None else "not run"

    def near_dup(self) -> tuple[float | None, float | None]:
        """(highest word 5-gram Jaccard of any D-pool or v2-exemplar source note to an annotated / test note, the
        near-duplicate threshold) from the pool manifest and the exemplar check."""
        pool, qa = self.inp["pool"] or {}, self.inp["qa_exemplars"] or {}
        vals = [((pool.get("annotated_id_check") or {}).get("max_jaccard_kept_to_annotated")),
                ((qa.get("added_check") or {}).get("max_jaccard_source_note_vs_real_test_note"))]
        vals = [v for v in vals if v is not None]
        th = (((pool.get("spec") or {}).get("near_duplicate") or {}).get("drop_if_at_least")
              or (qa.get("added_check") or {}).get("threshold_for_near_duplicate"))
        return (max(vals) if vals else None), th

    def dry_op(self, name: str) -> dict | None:
        """real_dev metrics of a system in the dev dry run (dev evidence only, e.g. what motivated D)."""
        s = (((self.inp["dry"] or {}).get("systems") or {}).get(name)) or {}
        ops = (((s.get("metrics") or {}).get("real_dev") or {}).get("operating_points") or {}) if s.get("available") else {}
        return ops.get("real_dev_threshold") or ops.get("answers")

    def watermark(self) -> bool:
        return self.inp.mock


# ----------------------------------------------------------------------------------------------------------- phrases
P_PHRASE = {"P1": {"a_better": "training helps the small Qwen", "b_better": "training hurts the small Qwen",
                   "no_significant_difference": "no detected gain from training Qwen"},
            "P2": {"a_better": "trained BERT beats Llama-70B", "b_better": "Llama-70B still beats trained BERT",
                   "no_significant_difference": "no BERT–Llama difference detected"},
            "P3": {"a_better": "look-alikes in training help", "b_better": "look-alikes in training hurt",
                   "no_significant_difference": "no detected effect of look-alikes"}}
P_SIDES = {"P1": ("trained", "untrained"), "P2": ("BERT", "Llama-70B"), "P3": ("with look-alikes", "without")}
P_KICKER = {"P1": "★1  SAME QWEN: TRAINED VS UNTRAINED", "P2": "★2  TRAINED BERT VS PROMPTED LLAMA-70B",
            "P3": "★3  LOOK-ALIKES IN TRAINING: WITH VS WITHOUT"}
HYPOTHESIS = {"P1": "Training on synthetic notes helps a small model",
              "P2": "Small trained model beats big prompted LLM",
              "P3": "Planted look-alikes in training help"}


def verdict(p: dict | None) -> str | None:
    """Did the registered primary support the project's hypothesis (A better)?"""
    if not p:
        return None
    return {"a_better": "supported", "b_better": "contradicted", "no_significant_difference": "not supported"}[p["decision"]]


def decision_short(pid: str, p: dict) -> str:
    a, b = P_SIDES[pid]
    return {"a_better": f"{a} better", "b_better": f"{b} better",
            "no_significant_difference": "no significant difference"}[p["decision"]]


def rq_answer(c: Ctx) -> tuple[str, str] | None:
    """(title, one sentence) answering the research question from the registered primaries and the headline ranking."""
    p1, p2 = c.prim("P1"), c.prim("P2")
    best = c.best()
    if not (p1 and p2 and best):
        return None
    prompted_best = c.inp.family(best) == "prompted"
    helps = p1["decision"] == "a_better"
    if p2["decision"] == "a_better" and not prompted_best:
        return ("Answer: training on synthetic notes beats prompting",
                "A trained model beats the prompted baseline on real notes, and training on our synthetic notes helps.")
    if p2["decision"] == "b_better" or prompted_best:
        if helps:
            return ("Answer: training helps, but prompted LLMs stay ahead",
                    "Training on synthetic notes improves a small model, but a large prompted LLM stays best on real notes.")
        return ("Answer: prompted LLMs remain the better choice",
                "Training on our synthetic notes did not produce a model that beats a large prompted LLM on real notes.")
    return ("Answer: trained and prompted models are not separable",
            "No significant difference was detected between the trained BERT and the prompted Llama-70B (not equivalence).")


# ------------------------------------------------------------------------------------------------- 1 · definition
def s_title(d: FinalDeck, c: Ctx):
    month = _dt.date.today().strftime("%B %Y")
    s = d.title_slide("ConsultTrace", ["Finding the post-discharge recommendations", "in specialist consultation notes"],
                      "LLM & Its Applications  ·  Final presentation", "Danit Shifman Abukasis  |  David Levin",
                      f"Bar-Ilan University  ·  Lecturer: A. Apartsin  ·  {month}")
    d.say(s, "We are Danit and David. ConsultTrace finds, in a specialist's consultation note, the recommendations the family "
             "doctor must act on after discharge, and ignores the statements that only look like them. Today we show the "
             "final, registered answer to our research question and how we got there.")


def kripalani() -> str | None:
    """'2–43%': the share of discharge summaries lacking follow-up plans (Kripalani et al. 2007), from the literature review."""
    p = ROOT / "docs" / "literature_review.md"
    m = re.search(r"Kripalani.*?follow-up plans \(([^)]+)\)", p.read_text(encoding="utf-8")) if p.exists() else None
    return m.group(1) if m else None


def s_task(d: FinalDeck, c: Ctx):
    s = d.content_slide("The task: find the post-discharge actions, not look-alikes",
                        "Research question: does training on synthetic notes with look-alikes beat a prompted off-the-shelf "
                        "LLM on real notes?", SEC["def"])
    d.rect(s, 0.65, 1.8, 4.75, 3.3, fill=D.PANEL)
    d.kicker(s, 0.82, 1.88, 4.4, "INPUT · a consult note, by statement")
    ex = [("CRITICAL", "Start apixaban 5 mg twice daily."), ("HISTORY", "Known hypertension on amlodipine."),
          ("RULED_OUT", "Pulmonary embolism ruled out by CT."), ("DONE_INPATIENT", "Received IV furosemide on admission."),
          ("INPATIENT_PLAN", "Repeat troponin in 6 hours.")]
    for i, (lab, txt) in enumerate(ex):
        y = 2.27 + i * 0.52
        d.chip(s, 0.82, y + 0.03, 1.85, lab, h=0.34, size=11)
        d.text(s, 2.78, y, 2.55, 0.5, txt, size=12.5)
    d.caption(s, 0.82, 4.8, 4.4, "constructed examples")  # not real-note text
    d.arrow(s, 5.5, 3.25, 0.35, 0.4)
    d.rect(s, 5.95, 1.8, 3.25, 3.3, fill=D.NAVY, border=D.NAVY)
    d.kicker(s, 6.12, 1.88, 2.95, "MODEL", color=D.AMBER)
    d.text(s, 6.12, 2.28, 2.95, 1.6, "Must the family doctor act on this after discharge?", size=17, bold=True,
           color=D.WHITE)
    d.text(s, 6.12, 4.0, 2.95, 0.95, [[{"t": "Output: ", "bold": True, "color": D.AMBER},
                                      {"t": "CRITICAL or not", "color": D.WHITE}]], size=12.5)
    d.arrow(s, 9.3, 3.25, 0.35, 0.4)
    d.rect(s, 9.75, 1.8, 2.9, 3.3, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, 9.92, 1.88, 2.6, "OUTPUT · action-item list")
    d.text(s, 9.92, 2.28, 2.6, 2.75, [[{"t": "include ", "bold": True, "color": D.NAVY},
                                       {"t": "post-discharge action items (recommendations)", "color": D.NAVY}],
                                      [{"t": "✓ Start apixaban 5 mg twice daily"}],
                                      [{"t": "exclude ", "bold": True, "color": D.NAVY},
                                       {"t": "the four look-alike types", "color": D.SLATE}]], size=12.5, space_after=6)
    kp = kripalani()
    cards = [("USERS", "Letter writers (physician or LLM) and family doctors."),
             ("WHY IT MATTERS", [{"t": "Follow-up plans are missing from "},
                                 {"t": kp} if kp else d.pend_run("literature review"),
                                 {"t": " of discharge summaries (Kripalani 2007)."}]),
             ("OBJECTIVE · METRIC", "Catch every action, few false alarms: F2 of CRITICAL (β = 2)."),
             ("FINAL SCOPE", "Stage 1 statement classifier; Stage 2 omission check (exploratory).")]
    for i, (k, b) in enumerate(cards):
        x = 0.65 + i * 3.05
        d.rect(s, x, 5.3, 2.9, 1.6, fill=D.WHITE, border=D.BORDER)
        d.kicker(s, x + 0.15, 5.38, 2.6, k)
        d.text(s, x + 0.15, 5.66, 2.62, 1.2, [b] if isinstance(b, list) else b, size=12.5)
    d.say(s, "The input is one consultation note split into statements; the output is a yes/no decision per statement: is "
             "this an action the family doctor must take after discharge? The hard part is the look-alikes: history, "
             "ruled-out diagnoses, treatments already given and in-hospital orders read like recommendations, though they "
             "may belong elsewhere in the letter. We optimise F2, which weighs a missed action more than a false alarm.",
          "CRITICAL = actionable post-discharge recommendation under docs/annotation_guidelines.md (not a severity rating). "
          "Kripalani et al., JAMA 2007 (docs/literature_review.md).")


D_FILL, D_BORDER = "EEF2F7", "D5DEE8"   # the unlabelled-real-notes (distillation) row


def pipeline_rows(c: Ctx, detail: bool = False) -> list[tuple[str, str, str, list[tuple[str, str, str | None]]]]:
    """The final pipeline as rows (kicker, fill, border, [(box title, box text, style)]): synthetic notes (v1; data v2
    tested and rejected), real notes with AI-panel labels, unlabelled real notes for distillation (D), and the models with
    the registered evaluation (dev thresholds, freeze, test notes scored once after the freeze) and Stage 2. Slide 3 draws
    the compact version, the README
    figure visuals/pipeline.png (consulttrace.report.final_visuals) the detailed one."""
    kb, mts, pool = c.kb or {}, c.inp["mtsamples"] or {}, c.inp["pool"] or {}
    n_dev, n_test = c.real_split("real_dev"), c.real_split("real_test")
    vd = c.inp.v2_verdict()
    if vd and vd["result"] == "rejected":
        v2 = ("Data v2 · EDA fix", (f"{plural(vd['pilots'], 'pilot')}: {vd['met']} of {vd['of']} criteria → rejected" if detail
                                    else f"{plural(vd['pilots'], 'pilot')} → rejected"), "bad")
    elif vd:
        v2 = ("Data v2 · EDA fix", f"{vd['met']} of {vd['of']} criteria → accepted", None)
    else:
        v2 = ("Data v2 · EDA fix", c.d.pend("data-v2 decision"), None)
    pc_ = pool.get("counts") or {}
    syn_n = f"{c.v(c.syn_total('notes'), 'synthetic notes')} notes"
    judges = f"Label · {len(F.JUDGES)} AI judges", " · ".join(F.ROLE_SHORT[j] for j in F.JUDGES), None
    select = ("Select", f"{c.v(c.real_total('notes'), 'real notes')} consult notes: {c.v(n_dev, 'dev')} dev / "
                        f"{c.v(n_test, 'test')} test", None)
    if detail:
        syn = [("1  Knowledge base", f"{c.v(kb.get('archetypes'), 'KB')} case archetypes, {c.v(kb.get('specialties'), 'KB')} "
                                     "specialties", None),
               ("2  Scenario", "actions + typed look-alikes; labels fixed first", None),
               ("3  LLM writes the note", "Gemma-4 · gpt-oss (Qwen3.6: test only)", None),
               ("4  Checks + audit", f"v1: {syn_n}, {c.v(c.syn_total('statements'), 'statements')} statements", None), v2]
        real = [("MTSamples", f"{c.v(mts.get('csv_rows'), 'MTSamples counts')} reports → "
                              f"{c.v(mts.get('unique_transcriptions'), 'MTSamples counts')} unique texts", None), select,
                ("Preprocess", f"sections restored; {c.v(c.real_total('statements'), 'real statements')} statements", None),
                judges]
        dist = [("Pool", f"{c.v(pc_.get('kept_notes'), 'D pool manifest')} in-scope consults outside the "
                         f"{c.v(c.real_total('notes'), 'real notes')}; no near-duplicate", None),
                ("Teacher · Llama-3.3-70B", f"zero-shot labels for {c.v(pc_.get('statements'), 'D pool manifest')} "
                                            "statements", None),
                ("Student · BERT-D", "synthetic v1 + pseudo-labelled real statements, 3 seeds", None)]
        ev = [("Classify", "BERT, BERT-D · Qwen + LoRA · prompted LLMs", None),
              ("Thresholds", f"max F2 on the {c.v(n_dev, 'dev notes')} dev notes", None),
              ("Freeze", "systems and thresholds hashed", None),
              ("Test", f"{c.v(n_test, 'test notes')} notes, {TEST_USE}", None),
              ("Stage 2", "omissions in letters (synthetic, exploratory)", None)]
        kick = ("SYNTHETIC NOTES · training data and controlled tests", "REAL NOTES · MTSamples, evaluation only",
                "UNLABELLED REAL NOTES · LLM distillation (D), exploratory",
                "MODELS AND REGISTERED EVALUATION · the same statements for every system")
    else:
        syn = [("1  Knowledge base", f"{c.v(kb.get('archetypes'), 'KB')} archetypes", None),
               ("2  Scenario", "labels fixed first", None), ("3  LLM writes", "Gemma-4 · gpt-oss", None),
               ("4  Checks + audit", f"v1: {syn_n}", None), v2]
        real = [select, ("Preprocess", f"{c.v(c.real_total('statements'), 'real statements')} statements", None), judges]
        dist = [("Pool", f"{c.v(pc_.get('kept_notes'), 'D pool manifest')} unlabelled consults", None),
                ("Teacher · Llama-70B", f"labels {c.v(pc_.get('statements'), 'D pool manifest')} statements", None),
                ("Student · BERT-D", "synthetic + pseudo-labels", None)]
        ev = [("Classify", "BERT · Qwen + LoRA · BERT-D · LLMs", None),
              ("Thresholds", f"max F2, {c.v(n_dev, 'dev notes')} dev notes", None), ("Freeze", "systems hashed", None),
              ("Test", f"{c.v(n_test, 'test notes')} notes, scored once (second, disclosed use)", None),
              ("Stage 2", "omissions in letters", None)]
        kick = ("SYNTHETIC NOTES · training", "REAL NOTES (MTSamples) · evaluation only",
                "UNLABELLED REAL NOTES · distillation (D)", "MODELS · REGISTERED EVALUATION")
    return [(kick[0], D.PANEL, D.BORDER, syn), (kick[1], D.WHITE, D.BORDER, real), (kick[2], D_FILL, D_BORDER, dist),
            (kick[3], D.PANEL_TEAL, D.BORDER_TEAL, ev)]


def draw_pipeline(d: FinalDeck, s, c: Ctx, top: float = 1.72, x0: float = 0.65, width: float = 12.0,
                  detail: bool = False) -> float:
    """Draw the pipeline rows from `top`; returns the y below the last row (or below the caption, in detail)."""
    y = top
    bh, gap = (1.0, 0.37) if detail else (0.84, 0.39)
    for kicker, fill, border, boxes in pipeline_rows(c, detail):
        d.kicker(s, x0, y, width, kicker)
        n = len(boxes)
        w = (width - 0.3 * (n - 1)) / n
        for i, (t, b, style) in enumerate(boxes):
            x = x0 + i * (w + 0.3)
            bad = style == "bad"
            d.rect(s, x, y + 0.29, w, bh, fill=BAD_FILL if bad else fill, border=BAD_BORDER if bad else border,
                   line_w=1.2 if bad else 0.9)
            d.text(s, x + 0.12, y + 0.33, w - 0.24, 0.3, t, size=13.5, bold=True, color=BAD if bad else D.NAVY)
            d.text(s, x + 0.12, y + 0.64, w - 0.24, bh - 0.38, b, size=12 if not detail else 11.5)
            if i < n - 1:
                d.arrow(s, x + w + 0.05, y + 0.29 + bh / 2 - 0.13, 0.2, 0.26)
        y += bh + gap
    if detail:
        d.caption(s, x0, y - 0.04, width, "The 80 annotated real notes are never trained on (exception: the registered "
                                          "cross-fit S on dev notes) · test labels exist only after the freeze · every "
                                          "prompt, seed and raw output is stored")
        y += 0.3
    return y


def s_pipeline(d: FinalDeck, c: Ctx):
    n_dev, n_test = c.real_split("real_dev"), c.real_split("real_test")
    s = d.content_slide("Pipeline: train on synthetic notes, evaluate on real ones",
                        f"Labels fixed before the text exists · real notes: {c.v(n_dev, 'dev notes')} dev (thresholds), "
                        f"{c.v(n_test, 'test notes')} test, {TEST_USE}", SEC["def"])
    draw_pipeline(d, s, c, top=1.78)
    d.say(s, "Synthetic notes are generated from a knowledge base: a sampler fixes the actions and the look-alikes first, "
             "an LLM writes the note around them, and code plus a second LLM family check it; a revised data v2 was tested "
             f"and rejected by its pre-set criteria. Real MTSamples notes are only evaluated: {c.n_dev()} dev notes set the "
             f"thresholds, and the {c.n_test()} test notes are scored once after the freeze against labels from five AI "
             "judges; it is their second, disclosed use, after the midterm. Unlabelled real consults, labelled by "
             "Llama-70B, train a distilled BERT student (D).",
          "data/processed/dataset_summary.json, data/real/mtsamples_stats.json, configs/kb/ (KB loader), "
          "data/synthetic/v2/acceptance.json, data/real/distill/pool_manifest.json; visuals/pipeline.png is the detailed "
          "version of this diagram (consulttrace.report.final_visuals).")


# ---------------------------------------------------------------------------------------------- 2 · contributions
def v2_phrase(c: Ctx, pilots: bool = True) -> str:
    """'Data v2: 5 of 6 criteria on both pilots → rejected' from the registered decision (a placeholder while undecided)."""
    vd, pil = c.inp.v2_verdict(), c.inp.v2_pilots()
    if not vd:
        return "Data v2: " + c.d.pend("data-v2 decision")
    same = pilots and len(pil) > 1 and len({(x["met"], x["of"]) for x in pil}) == 1
    where = (" on both pilots" if len(pil) == 2 else f" on all {len(pil)} pilots") if same else ""
    return f"Data v2: {vd['met']} of {vd['of']} criteria{where} → {vd['result']}"


def variant_tags(c: Ctx) -> str | None:
    """'BERT T1, LoRA v1': the registered final variant of each trained model (final analysis or the dev-only record)."""
    vc = c.inp.variant_choice()
    return ", ".join(f"{'LoRA' if k.startswith('lora') else 'BERT'} {F.VARIANT_TAG.get(v.get('chosen'), v.get('chosen'))}"
                     for k, v in vc.items() if v.get("chosen")) or None


def variant_names(c: Ctx) -> str | None:
    """'BERT-T1 (label smoothing), LoRA v1': the final variants by name."""
    vc = c.inp.variant_choice()
    out = []
    for k in ("bert_best", "lora_best"):
        ch = (vc.get(k) or {}).get("chosen")
        if ch:
            out.append(f"{'LoRA' if k.startswith('lora') else 'BERT'} v1" if ch in ("bert", "lora")
                       else F.DISPLAY.get(ch, (ch,))[0])
    return ", ".join(out) or None


def stage2_best(c: Ctx) -> dict | None:
    """The best Stage-2 detector with the gold recommendation lists (highest omission recall, then fewest false alarms)."""
    rows = [r for r in F.stage2_rows(c.inp) if r["setting"] == "oracle" and r["m"].get("recall") is not None]
    return max(rows, key=lambda r: (r["m"]["recall"], -(r["m"].get("fa_per_letter") or 0))) if rows else None


def stage2_name(c: Ctx, r: dict) -> str:
    """'LLM judge (Mistral-Small-3.2-24B)' / 'Lexical match (token-set ratio)'."""
    if r["detector"] == "llm":
        key = str(((c.inp["stage2"] or {}).get("detector_b") or {}).get("repo") or "").split("/")[-1]
        m = re.match(r"([A-Za-z]+-[A-Za-z]+-[\d.]+-\d+B)", key)
        return "LLM judge" + (f" ({m.group(1)})" if m else "")
    return {"lexical": "Lexical match (token-set ratio)", "embedding": "Embedding match (mpnet)"}.get(r["detector"],
                                                                                                    r["detector_name"])


def d_phrase(c: Ctx) -> str:
    """The distillation result in a few words: 'D: BERT-D +0.04 F2 vs BERT v1' (placeholder before the final analysis)."""
    r = c.sec("bert_D", "bert")
    if r:
        return f"D: BERT-D {sg(r['result']['delta']['f2']['value'])} F2 vs BERT v1"
    return "D: " + (c.d.pend("final analysis (D)") if c.fa is None else "not run")


def s_contrib(d: FinalDeck, c: Ctx):
    s = d.content_slide("Six contributions, each backed by a result file",
                        f"Achievements · future work: slide {NUM.get('s_conclusion', '?')}", SEC["contrib"])
    syn = c.panel("syn")
    lvl = c.lvl()
    p = {k: c.prim(k) for k in ("P1", "P2", "P3")}
    s2 = stage2_best(c)
    reads = c.inp.test_reads()
    items = [
        ("Controlled synthetic corpus", [f"{c.v(c.syn_total('notes'), 'synthetic notes')} notes, "
                                         f"{c.v(c.syn_total('statements'), 'statements')} statements, labels planted first."],
         "data/processed/dataset_summary.json"),
        ("Real benchmark with AI-panel labels",
         [f"{c.v(c.real_total('notes'), 'real notes')} MTSamples notes, {c.v(c.real_total('statements'), 'statements')} "
          "statements; "
          + (f"panel recall {f2(syn['reference']['final']['critical']['recall'])}, precision "
             f"{f2(syn['reference']['final']['critical']['precision'])} on known labels."
             if syn else d.pend("panel validation stats") + ".")], "panel_validation/final/stats.json"),
        ("A registered, test-locked answer",
         [f"Decided at {lvl}: " + ("; ".join(P_PHRASE[k][p[k]["decision"]] for k in p if p[k]) + "."
                                                   if any(p.values()) else d.pend("final analysis") + ".")],
         "results/final/final_analysis.json"),
        ("Improvement cycles with pre-set criteria",
         [f"{v2_phrase(c, pilots=False)}; variants {variant_tags(c) or d.pend('variant choice')}; {d_phrase(c)}."],
         "acceptance.json; variant_choice.json; final_analysis.json"),
        ("Stage 2 omission check",
         [f"{stage2_name(c, s2)}, gold lists: omission recall {f2(s2['m']['recall'])} "
          f"{ci((s2['m'].get('ci95') or {}).get('recall'))}, {f2(s2['m']['fa_per_letter'])} false alarms per synthetic "
          "letter." if s2 else d.pend("Stage 2 results")], "results/stage2/stage2_results.json"),
        ("Reproducible, firewalled",
         ["Every number re-derives from stored predictions and hashes"
          + (f"; {plural(reads, 'logged test-label read')}." if reads is not None else ".")],
         "logs/, configs/, prompts/")]
    for i, (title, body, src) in enumerate(items):
        col, row = i % 2, i // 2
        x, y = 0.65 + col * 6.08, 1.8 + row * 1.72
        d.rect(s, x, y, 5.92, 1.58, fill=D.PANEL if (row + col) % 2 == 0 else D.PANEL_TEAL,
               border=D.BORDER if (row + col) % 2 == 0 else D.BORDER_TEAL)
        d.text(s, x + 0.15, y + 0.08, 0.5, 0.5, str(i + 1), size=22, bold=True, color=D.TEAL)
        d.text(s, x + 0.6, y + 0.12, 5.15, 0.32, title, size=14.5, bold=True, color=D.NAVY)
        d.text(s, x + 0.6, y + 0.48, 5.18, 0.8, body, size=12)
        d.text(s, x + 0.6, y + 1.24, 5.18, 0.26, src, size=11, color=D.SLATE, italic=True)
    d.say(s, "Six achievements, each with the file that backs it. The corpus and the real benchmark are reusable; the "
             "registered analysis answers the research question; the improvement cycles were judged by criteria fixed in "
             "advance, and data v2 was rejected by its own rule; Stage 2 is an exploratory extension; and every number can "
             "be re-derived.",
          "dataset_summary.json; panel stats (syn); final_analysis.json (primary, secondary bert_D − bert); "
          "results/final/variant_choice.json (until the final analysis carries the choice); acceptance.json (decision, "
          "pilot_history); stage2_results.json (the detector with the highest omission recall on the gold lists); "
          "logs/test_label_reads.jsonl.")


# ------------------------------------------------------------------------------------------------ 3 · methodology
def s_panel(d: FinalDeck, c: Ctx):
    s = d.content_slide(f"Reference labels: {NUM_WORDS[len(F.JUDGES)]} AI judges, validated on known labels",
                        "Every statement of the 80 real notes · blind round 0 → up to 3 deliberation rounds → majority "
                        "fallback · 'AI-panel labels', not human gold", SEC["method"])
    d.rect(s, 0.65, 1.8, 4.35, 1.95, fill=D.PANEL)
    d.kicker(s, 0.82, 1.87, 4.0, "FIVE JUDGES · one LLM, five clinical roles")
    d.bullets(s, 0.82, 2.17, 4.05, 1.72, [F.ROLE_TITLES[j] for j in F.JUDGES], size=12.5, gap=1)
    from consulttrace.panel.common import MAX_ROUNDS
    steps = [("ROUND 0", "blind and independent: every judge labels every statement"),
             ("DELIBERATION", f"disputed statements only: arguments shown by role, ≤ {MAX_ROUNDS} rounds"),
             ("FALLBACK", "≥ 3 of 5 votes, else the CRITICAL-vs-not majority; fixed tie-break")]
    for i, (k, t) in enumerate(steps):
        y = 3.88 + i * 0.78
        d.rect(s, 0.65, y, 4.35, 0.68, fill=D.WHITE if i % 2 else D.PANEL_TEAL, border=D.BORDER_TEAL)
        d.text(s, 0.8, y + 0.05, 4.1, 0.6, [[{"t": f"{k}  ", "bold": True, "color": D.TEAL}, {"t": t}]], size=12,
               anchor="m")
    d.figure(s, c.figs.get("panel"), 5.25, 1.72, 7.4, 4.48, "AI-panel statistics (panel.stats: synthetic validation, "
                                                          "then real dev and real test)")
    syn, dev, test = c.panel("syn"), c.panel("dev"), c.panel("test")
    runs = [{"t": "Validation first: ", "bold": True, "color": D.NAVY}]
    if syn:
        k = syn["reference"]["final"]
        runs.append({"t": f"on {syn['n_statements']:,} synthetic statements with known labels, CRITICAL recall "
                          f"{f2(k['critical']['recall'])}, precision {f2(k['critical']['precision'])} (κ {f2(k['kappa_6way'])}). "})
    else:
        runs.append(d.pend_run("synthetic validation statistics"))
        runs.append({"t": " "})
    if dev or test:
        runs.append({"t": "Round-0 unanimity, " + "; ".join(
            f"real {n}: {pc(x['round0']['unanimous_6way']['rate'])} six-way, "
            f"{pc(x['round0']['unanimous_binary']['rate'])} CRITICAL vs not" for n, x in (("dev", dev), ("test", test)) if x)
                          + ("" if test else "; test ")})
        if not test:
            runs.append(d.pend_run("test-phase panel statistics"))
        runs.append({"t": ". "})
    runs.append({"t": "Caveat: one base model → correlated errors; instructor-approved (D41).", "color": D.SLATE})
    d.text(s, 0.65, 6.3, 12.0, 0.65, [runs], size=12)
    d.say(s, f"Human labels for all {c.v(c.real_total('statements'), 'real statements')} real statements were not "
             "feasible, so a panel of five LLM judges with distinct "
             "clinical roles labels every statement, blind at first; disagreements are deliberated with arguments for up to "
             "three rounds, then a fixed majority rule decides. Before any real note, we ran the same procedure on synthetic "
             "notes whose labels we know. These are AI-panel labels, not human gold, all judges share one base model, and "
             "the course instructor approved the panel in place of human labels.",
          "docs/panel_protocol.md; data/synthetic/panel_validation/final/stats.json; data/real/panel/{dev,test}/final/stats.json;"
          " decisions D37 (panel) and D41 (instructor approval).")


def _vote(v: str | None) -> tuple[str, str | None]:
    lab, _, sub = str(v or "").partition("/")
    return lab, (sub or None)


def _short_words(t: str, n: int = 25) -> str:
    w = str(t).split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def showcase_problems(sc: dict) -> list[str]:
    """Schema problems of the showcase file (an empty list = usable)."""
    out = []
    for k in ("note_id", "statement_id", "excerpt", "rounds", "outcome"):
        if not sc.get(k):
            out.append(f"missing {k}")
    rounds = sc.get("rounds") or []
    if not isinstance(rounds, list) or not all(isinstance(r, dict) and isinstance(r.get("votes"), dict) for r in rounds):
        out.append("rounds must be a list of {round, votes, arguments}")
    elif rounds and set(rounds[0]["votes"]) - set(F.JUDGES) - set(F.ROLE_TITLES.values()):
        out.append("unknown judge in votes")
    if words(str(sc.get("excerpt", ""))) > 25:
        out.append("excerpt longer than 25 words")
    ph = sc.get("phase")
    if ph == "test":
        out.append("a real_test statement may not be shown (D35)")
    elif ph not in ("syn", "dev") and str(sc.get("note_id", "")).startswith("mts-"):
        out.append("phase must be syn or dev for a real note (D35: no real_test text or ids)")
    return out


def source_text(src: str | None) -> str:
    """'panel:consensus_r2' -> 'consensus in round 2' (docs/panel_protocol.md §3-§5)."""
    src = str(src or "").replace("panel:", "")
    m = re.match(r"consensus_r(\d)", src)
    if m:
        return f"consensus in round {m.group(1)}"
    return {"unanimous_r0": "unanimous in round 0", "majority": "majority vote after the last round",
            "majority_tiebreak": "majority with the fixed tie-break"}.get(src, src.replace("_", " ") or "—")


def _judge_id(k: str) -> str:
    inv = {v: j for j, v in F.ROLE_TITLES.items()}
    return inv.get(k, k)


def key_arguments(sc: dict, n: int = 3) -> list[tuple[int, str, str]]:
    """(round, judge, argument): the schema's key_arguments, else the arguments of judges who changed their label, then
    the round-0 reasons of the judges whose first label was not the final one."""
    rounds = sorted(sc["rounds"], key=lambda r: r.get("round", 0))
    args = {(r.get("round", 0), _judge_id(j)): a for r in rounds for j, a in (r.get("arguments") or {}).items()}
    if sc.get("key_arguments"):
        sel = [(k.get("round", 0), _judge_id(k.get("judge", ""))) for k in sc["key_arguments"]]
        return [(r, j, args[(r, j)]) for r, j in sel if (r, j) in args][:n]
    out = []
    for prev, cur in zip(rounds, rounds[1:]):
        for j, v in cur["votes"].items():
            j0 = _judge_id(j)
            pv = {_judge_id(k): x for k, x in prev["votes"].items()}.get(j0)
            if _vote(pv)[0] != _vote(v)[0] and (cur.get("round"), j0) in args:
                out.append((cur.get("round"), j0, args[(cur.get("round"), j0)]))
    final = sc["outcome"]["label"] if isinstance(sc["outcome"], dict) else str(sc["outcome"])
    for j, v in rounds[0]["votes"].items():
        if _vote(v)[0] != final and (rounds[0].get("round", 0), _judge_id(j)) in args:
            out.append((rounds[0].get("round", 0), _judge_id(j), args[(rounds[0].get("round", 0), _judge_id(j))]))
    seen, uniq = set(), []
    for r, j, a in out:
        if (r, j) not in seen:
            seen.add((r, j))
            uniq.append((r, j, a))
    return uniq[:n]


def s_showcase(d: FinalDeck, c: Ctx):
    sc = c.inp["showcase"]
    probs = showcase_problems(sc) if sc else ["file missing"]
    if probs:
        s = d.content_slide("One deliberation: a disputed statement, round by round",
                            "A real panel transcript: votes by role per round, the arguments that moved the panel, and the "
                            "outcome", SEC["method"])
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, f"panel deliberation showcase — {F.REL['showcase']} ({'; '.join(probs)}); "
                                               "schema: docs/final_deck_outline.md", size=14)
        d.say(s, "This slide shows one real deliberation of the panel: the statement, every judge's vote per round, the "
                 "argument that changed minds, and the outcome. It is filled in from the showcase file chosen among the "
                 "panel's transcripts.", F.REL["showcase"])
        return
    import collections
    out = sc["outcome"] if isinstance(sc["outcome"], dict) else {"label": str(sc["outcome"])}
    lab, sub = out.get("label"), out.get("subtype")
    rounds = sorted(sc["rounds"], key=lambda r: r.get("round", 0))
    nr = len(rounds) - 1
    r0c = collections.Counter(_vote(v)[0] for v in rounds[0]["votes"].values())
    k, n = r0c.get(lab, 0), sum(r0c.values())
    r0_major = r0c.most_common(1)[0][0] if r0c else None
    if 0 < k and 2 * k < n:   # the final label was a minority view in the blind round
        title = f"A {k}-of-{n} minority convinced the AI panel in {plural(nr, 'round')}"
    else:
        title = "One deliberation: a disputed statement, round by round"
    where = f"{'Synthetic' if sc.get('phase') == 'syn' else 'Real dev'} note {sc['note_id']}" + (
        f" ({sc['section']})" if sc.get("section") else "")
    ctx = str(sc.get("context") or "").split(";")[0].strip()
    s = d.content_slide(title, where + (f" · {_short_words(ctx, 16)}" if ctx else f" · {plural(nr, 'deliberation round')}"),
                        SEC["method"])
    d.rect(s, 0.65, 1.8, 12.0, 0.7, fill=D.PANEL, border=D.BORDER)
    d.text(s, 0.85, 1.83, 11.6, 0.64, f"“{_short_words(sc['excerpt'])}”", size=18, italic=True, color=D.NAVY, anchor="m")
    head = ["Judge"] + [("Round 0 (blind)" if r.get("round", 0) == 0 else f"Round {r['round']}") for r in rounds]
    rows = [head]
    for j in F.JUDGES:
        row = [F.ROLE_SHORT[j]]
        for r in rounds:
            L, _ = _vote({_judge_id(kk): x for kk, x in r["votes"].items()}.get(j))
            row.append({"t": D.LABEL_NAMES.get(L, L or "—"), "color": D.CHIP_TEXT.get(L, D.LABEL_COLORS.get(L, D.DARK)),
                        "bold": True, "size": 12})
        rows.append(row)
    w_r = min(1.75, 6.4 / max(1, len(rounds)))
    tw = 1.3 + w_r * len(rounds)
    d.table(s, 0.65, 2.66, tw, rows, col_w=[1.3] + [w_r] * len(rounds), font=12, row_h=0.4, bold_first_col=True)
    ax = 0.65 + tw + 0.2
    d.rect(s, ax, 2.66, 12.65 - ax, 2.4, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, ax + 0.17, 2.73, 12.65 - ax - 0.3, "ARGUMENTS THAT CHANGED MINDS"
             + (" (CONDENSED)" if sc.get("arguments_note") else ""))
    args = key_arguments(sc, n=2)
    paras = [[{"t": f"{F.ROLE_SHORT.get(j, j)} (round {r}): ", "bold": True, "color": D.NAVY},
              {"t": _short_words(a, 22)}] for r, j, a in args] or [[{"t": "—"}]]
    d.text(s, ax + 0.17, 3.03, 12.65 - ax - 0.3, 1.98, paras, size=12, space_after=5)
    over, silver = [], sc.get("silver_label")
    if r0_major and r0_major != lab:
        over.append(f"the round-0 majority ({r0c[r0_major]} of {n}"
                    + (")" if silver == r0_major else f", {D.LABEL_NAMES.get(r0_major, r0_major)})"))
    if silver and silver != lab:
        over.append("the midterm silver label" + (f", both {D.LABEL_NAMES.get(silver, silver)}" if silver == r0_major
                                                  else f" ({D.LABEL_NAMES.get(silver, silver)})"))
    d.rect(s, 0.65, 5.25, 12.0, 0.95, fill=D.WHITE, border=D.BORDER)
    d.kicker(s, 0.82, 5.31, 11.6, "OUTCOME")
    d.text(s, 0.82, 5.6, 11.6, 0.55, [[{"t": D.LABEL_NAMES.get(lab, lab or "—"), "bold": True, "size": 16,
                                        "color": D.CHIP_TEXT.get(lab, D.LABEL_COLORS.get(lab, D.NAVY))},
                                       {"t": f" · {F.SUBTYPE_NAMES.get(sub, sub.lower().replace('_', ' '))}" if sub else "",
                                        "color": D.SLATE},
                                       {"t": f" · {source_text(out.get('source'))}"
                                             + (f"; overturns {' and '.join(over)}" if over else ""), "color": D.DARK}]],
           size=12.5, anchor="m")
    if sc.get("phase") in ("dev", "test") or str(sc["note_id"]).startswith("mts-"):
        d.source_line(s)
    d.say(s, "One statement the judges disagreed on. Each row is a judge, each column a round: in round 0 they vote blind, "
             "then they read each other's arguments, attributed by role, and may change their label. "
             + (f"{_cap(_short_words(sc['why_interesting'], 40))} " if sc.get("why_interesting") else "")
             + "The arguments shown are condensed from the judges' answers.", F.REL["showcase"])


def s_systems(d: FinalDeck, c: Ctx):
    bert, lora = c.inp.explogs.get("bioclinicalbert") or {}, c.inp.explogs.get("qwen2.5-1.5b_lora") or {}
    bc, lc = bert.get("config") or {}, lora.get("config") or {}
    n_dev = c.real_split("real_dev")
    pool = (c.inp["pool"] or {}).get("counts") or {}
    s = d.content_slide("Systems: two trained models, a distilled student, prompted LLMs",
                        f"Same {c.v(c.real_total('statements'), 'real statements')} statements for all · trained: 3-seed "
                        f"ensembles, max-F2 threshold on {c.v(n_dev, 'dev notes')} dev notes", SEC["method"])
    bset = (f"lr {bc['lr']:g}, {bc['epochs']} epochs, batch {bc['batch_size']}" if bc else d.pend("BERT experiment log"))
    lset = (f"rank {lc['rank']}, lr {lc['lr']:g}, {lc['epochs']:g} epoch, float32" if lc else d.pend("LoRA experiment log"))
    rows = [["System", "Type", "Trained on / prompted with", "Key settings", "Role"],
            ["Bio_ClinicalBERT (110M)", "fine-tuned", f"{c.v(bert.get('n_train'), 'BERT log')} synthetic statements",
             bset, "★2 vs Llama-70B"],
            ["Qwen2.5-1.5B + LoRA", "fine-tuned", f"{c.v(lora.get('n_train_examples'), 'LoRA log')} synthetic examples",
             lset, "★1 vs its twin"],
            ["Qwen2.5-1.5B, untrained", "control", "same prompt and scoring", "—", "isolates training"],
            ["BERT-D (student)", "fine-tuned", f"+ {c.v(pool.get('statements'), 'D pool manifest')} Llama-labelled real "
                                               "statements", "as BERT", "student vs teacher"],
            ["Llama-3.3-70B", "prompted", "numbered statements → JSON", "zero-shot", "baseline (★2)"],
            ["gpt-oss-120B", "prompted", "the same prompt", "zero-shot", "alternative"],
            ["Llama-70B + 2 real notes", "prompted", "2 dev notes as worked examples", "AI-panel labels",
             "same real-data budget"]]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[2.45, 1.3, 3.25, 3.3, 1.7], font=12, row_h=0.47, header_h=0.36,
            bold_first_col=True, highlight_rows=(1, 2))
    vn = variant_names(c)
    d.rect(s, 0.65, 5.6, 12.0, 1.0, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 0.82, 5.64, 11.7, 0.92, [[{"t": "Why these: ", "bold": True, "color": D.NAVY},
                                       {"t": "BERT = closest prior work's encoder (CLIP); LoRA-Qwen has an untrained "
                                             "twin; LLMs = off-the-shelf; BERT-D = LLM labels on real notes. "},
                                       {"t": "Final variants (dev): ", "bold": True, "color": D.NAVY},
                                       {"t": f"{vn}." if vn else ""}] + ([] if vn else [d.pend_run("variant choice"),
                                                                                      {"t": "."}])],
           size=12.5, anchor="m")
    d.say(s, "We train two models: Bio_ClinicalBERT, the encoder used in the closest prior work, and Qwen 1.5B with LoRA, "
             "whose untrained copy gives the cleanest test of training. We compare them with prompted Llama-70B and "
             "gpt-oss-120B, and with Llama given two real dev notes as examples, the same real-data budget the trained "
             "models use for their threshold. BERT-D, an exploratory student, adds unlabelled real consults labelled by its "
             "teacher, the zero-shot Llama-70B; the final variant of each trained model was chosen on the dev notes by a "
             "registered rule.",
          "results/experiment_logs/{bioclinicalbert,qwen2.5-1.5b_lora}.json; data/real/distill/pool_manifest.json; "
          "configs/final_analysis.yaml (bert_D, llama_realdev_shot); amendment 5 (D); results/final/variant_choice.json "
          "(final variants, chosen on the dev notes by the registered rule).")


def s_protocol(d: FinalDeck, c: Ctx):
    regs, n_ots = c.inp.registrations()
    clean = next((x for x in regs if all(k in x["state"] for k in ("no AI-panel label", "no data-v2 note", "no tuned"))),
                 None)
    fz = (((c.fa or {}).get("inputs") or {}).get("freeze_manifest") or {})
    reads = c.inp.test_reads()
    from consulttrace.eval import final_analysis as FA
    n_boot = ((c.fa or {}).get("settings") or {}).get("n_boot", FA.N_BOOT)
    later = [x for x in regs if clean and x["amendment"] > clean["amendment"]]
    sub = (f"Registered {clean['time']} (amendment {clean['amendment']}), before any new label, data or model "
           f"· {plural(len(later), 'later amendment')} · {plural(n_ots, 'timestamp proof')}"
           if clean else d.pend("registration log (logs/preregistration.log)"))
    s = d.content_slide("Evaluation: registered first, test scored once after the freeze", sub, SEC["method"])
    d.rect(s, 0.65, 1.8, 6.7, 5.1, fill=D.PANEL, border=D.BORDER)
    d.kicker(s, 0.82, 1.88, 6.4, f"THREE REGISTERED PRIMARIES · ΔF2, Bonferroni {c.lvl()}")
    prim = [("★1", "Same Qwen-1.5B: LoRA − untrained twin", "does training on synthetic notes help?"),
            ("★2", "BERT ensemble − Llama-70B zero-shot", "can a small trained model beat a big prompted one?"),
            ("★3", "With − without look-alikes (matched, 3 seeds)", "do planted look-alikes help?")]
    for i, (k, a, q) in enumerate(prim):
        y = 2.3 + i * 1.08
        d.text(s, 0.82, y, 0.6, 0.45, k, size=19, bold=True, color=D.TEAL)
        d.text(s, 1.45, y, 5.8, 0.4, a, size=14, bold=True, color=D.NAVY)
        d.text(s, 1.45, y + 0.4, 5.8, 0.4, q, size=13.5, italic=True, color=D.SLATE)
    d.rect(s, 0.82, 5.62, 6.35, 1.08, fill=D.WHITE, border=D.BORDER)
    d.text(s, 0.97, 5.66, 6.1, 1.0, f"Note-level paired bootstrap ({n_boot:,} resamples): 'better' only if the interval "
                                    "excludes 0. All else exploratory (95%).", size=13, anchor="m")
    d.rect(s, 7.55, 1.8, 5.1, 5.1, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, 7.72, 1.88, 4.8, "LEAKAGE AND OVERFITTING CONTROLS")
    jac, th = c.near_dup()
    d.bullets(s, 7.72, 2.25, 4.78, 4.6, [
        ("Splits: ", "archetype-disjoint synthetic splits; annotated notes in training only in S, cross-fitted."),
        ("Dev only: ", f"thresholds, variants, ★3 model: the {c.n_dev()} dev notes."),
        ("Test lock: ", "no test metric before the freeze"
                        + (f" ({str(fz.get('created_at'))[:10]})" if fz.get("created_at") else "")
                        + (f"; {plural(reads, 'logged read')}." if reads is not None else ".")),
        ("Near-duplicates: ", "D pool, v2 examples vs annotated notes: "
                              + (f"max 5-gram Jaccard {f2(jac)} (cut-off {f2(th, 1)})." if jac is not None and th
                                 else d.pend("near-duplicate checks") + ".")),
        ("Test notes: ", f"{c.n_test()}, {TEST_USE[:-1]}; first: midterm).")], size=13, gap=8)
    d.say(s, "The analysis was fixed before the data it concerns: three primary comparisons, each a difference in F2 with a "
             "Bonferroni-corrected note-level bootstrap interval. Thresholds and model choices use only the 20 dev notes; a "
             f"test lock in the code refuses any test metric until the systems are frozen. The unlabelled notes of D and "
             f"the v2 style examples were checked for near-duplicates of the annotated notes, and the {c.n_test()} test "
             "notes are scored once after the freeze; it is their second use, which we disclose: the midterm scored them "
             "with silver labels.",
          "configs/primary_comparisons.yaml, docs/research_protocol_v2_1.md, logs/preregistration.log, logs/registration/, "
          "src/consulttrace/eval/test_lock.py, data/real/distill/pool_manifest.json, "
          "results/qa/v2_exemplar_pool_vs_real_test.json.")


# ------------------------------------------------------------------------------------------- 7 · improvement cycles
V2_SHORT = {"C1": ("Post-discharge cue on CRITICAL", "≤", "pct"), "C2": ("In-hospital cue on in-hospital plans", "≤", "pct"),
            "C3": ("In-hospital plans per CRITICAL", "≥", "num"), "C4": ("Median note length (words)", "≥", "int"),
            "C5": ("Realism: plan-text AUC drop vs v1", "≥", "auc"),
            "C6": ("Audit disagreement on CRITICAL", "≤", "pct")}
V2_WORD = {"C1": "the post-discharge cue", "C2": "the in-hospital cue", "C3": "in-hospital plans", "C4": "note length",
           "C5": "realism", "C6": "the audit"}


def _v2_fmt(kind: str, x) -> str:
    if x is None:
        return "—"
    return {"pct": pc(x, 1), "num": f2(x), "int": f"{x:.0f}", "auc": f"{x:.3f}"}[kind]


def _v2_thr(cid: str, th) -> str:
    kind = V2_SHORT.get(cid, ("", "", "num"))[2]
    return "—" if th is None else (f2(th) if kind == "auc" else _v2_fmt(kind, th))


def _v2_drop(rec: dict | None):
    """C5: the AUC drop v1 − v2 (positive = v2 harder to tell from real plans)."""
    rec = rec or {}
    return None if rec.get("v1") is None or rec.get("v2") is None else rec["v1"] - rec["v2"]


def _v2_cell(cid: str, rec: dict | None, size: float | None = None) -> dict:
    """One pilot's value of a criterion with its pass mark; a failed criterion is red on a red tint."""
    if not rec:
        return {"t": "—", "color": D.SLATE}
    x = _v2_drop(rec) if cid == "C5" else rec.get("v2")
    txt = "—" if x is None else (f"{x:+.3f}" if cid == "C5" else _v2_fmt(V2_SHORT.get(cid, ("", "", "num"))[2], x))
    ok = rec.get("pass")
    out = {"t": f"{txt} {'✓' if ok else '✗' if ok is False else ''}".rstrip(), "bold": ok is False,
           "color": BAD if ok is False else D.DARK}
    if ok is False:
        out["fill"] = BAD_FILL
    if size:
        out["size"] = size
    return out


def _v2_columns(c: Ctx) -> list[tuple[str, dict]]:
    """[(column title, {criterion: {v1, v2, pass}})]: one column per pilot, or the acceptance check itself without pilots."""
    pil = c.inp.v2_pilots()
    if pil:
        return [(f"Pilot {x['pilot']}" + (" (revised)" if k else ""), x["criteria"]) for k, x in enumerate(pil)]
    crit = {x["id"]: x for x in (c.inp["v2"] or {}).get("criteria") or []}
    return [("Data v2", crit)] if crit else []


def _variant_auc(c: Ctx, best: str, cand: str):
    return ((((c.fa or {}).get("variant_choice") or {}).get(best) or {}).get("candidates") or {}).get(cand, {}).get(
        "pr_auc_real_dev")


INV_NAMES = {"bf16": "bfloat16 (midterm scoring)", "fp32_tf32": "float32, TF32 matmuls", "fp32": "float32, TF32 off (final)"}


def _invariance(c: Ctx) -> dict:
    """{"bf16" | "fp32_tf32" | "fp32": {max, batch, sec, n}} from the batch-invariance logs (models.lora_qwen
    --invariance-check) in results/experiment_logs/."""
    out = {}
    for log in c.inp.invariance_logs():
        k = next((k for k in log if k.startswith("batch_") and k.endswith("_vs_1")), None)
        if not k:
            continue
        dt = str(log.get("score_dtype"))
        tf32 = str((log.get("precision") or {}).get("MLX_ENABLE_TF32", "0"))
        key = "bf16" if dt.startswith("bf") else ("fp32" if tf32 == "0" else "fp32_tf32")
        out[key] = {"max": log[k]["max_abs_dp"], "batch": k, "sec": log.get("seconds_per_100_statements") or {},
                    "n": (log.get("statements") or {}).get("n")}
    return out


def _error_counts(c: Ctx) -> tuple[int | None, int | None, str | None]:
    """(in-hospital-plan false alarms, all false alarms) of the midterm real-dev error analysis (four registered systems)."""
    cats = (c.inp["errors"] or {}).get("categories") or []
    fp = [x for x in cats if x.get("kind") == "FP"]
    if not fp:
        return None, None, None
    tot = sum(sum((x.get("count") or {}).values()) for x in fp)
    ip = next((x for x in fp if "in-hospital" in x.get("name", "").lower()), None)
    return (sum((ip.get("count") or {}).values()) if ip else None), tot, (ip or {}).get("name")


RUN_LOG = "docs/run_log.md"


def memory_incidents(root: Path = ROOT) -> list[dict]:
    """The out-of-memory incidents of the final milestone, from the table of docs/run_log.md ('Final milestone ...
    failures, restarts and recoveries'): [{time, run, what, recovery}] for rows whose description mentions memory."""
    p = Path(root) / RUN_LOG
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    m = re.search(r"^## Final milestone[^\n]*\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    out = []
    for ln in (m.group(1).splitlines() if m else []):
        cells = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(cells) >= 5 and re.match(r"\d{4}-\d{2}-\d{2}", cells[0]) and re.search(r"memory", cells[2], re.I):
            out.append({"time": cells[0], "run": cells[1], "what": cells[2], "recovery": cells[4]})
    return out


def incidents_text(c: Ctx) -> list[dict] | None:
    """Runs of the one-line debugging note: how many out-of-memory crashes, in which runs, the shared cause and fix."""
    inc = memory_incidents(c.inp.root if (c.inp.root / RUN_LOG).exists() else ROOT)
    if not inc:
        return None
    names = [re.split(r" \(|`| of ", x["run"])[0].strip() for x in inc]
    runs = "; ".join(x[:1].lower() + x[1:] for x in names)
    cache = all("cache" in (x["what"] + x["recovery"]).lower() for x in inc)
    n = NUM_WORDS.get(len(inc), str(len(inc)))
    return [{"t": "DEBUGGING  ", "bold": True, "color": AMBER_DARK},
            {"t": f"{_cap(n)} out-of-memory crash{'es' if len(inc) > 1 else ''} ({runs})"
                  + (" → MLX buffer cache capped" if cache else "")}]


CYCLES = ("Reference labels", "Training data", "Model tuning", "Scoring bug", "Ablation design", "Real-data gap (D)")


def s_cycles(d: FinalDeck, c: Ctx):
    s = d.content_slide(f"{_cap(NUM_WORDS[len(CYCLES)])} improvement cycles: evidence → fix → re-measure",
                        "Dev or synthetic evidence; no test metric before the freeze", SEC["cycles"])
    sa, syn = c.inp["silver_agreement"] or {}, c.panel("syn")
    vals = F.v2_values(c.inp) or {}
    vd, pil = c.inp.v2_verdict(), c.inp.v2_pilots()
    ip, fp, _ = _error_counts(c)
    vt = variant_tags(c)
    inv = _invariance(c)
    p3 = c.prim("P3")
    ch3 = c.inp.p3_choice().get("chosen")
    pool = (c.inp["pool"] or {}).get("counts") or {}
    r_lab = (f"known labels: recall {f2(syn['reference']['final']['critical']['recall'])}, precision "
             f"{f2(syn['reference']['final']['critical']['precision'])}" if syn else d.pend("panel validation stats"))
    c1, c3 = vals.get("C1") or {}, vals.get("C3") or {}
    ev_data = (f"Timing cue {pc(c1.get('v1'))} vs {pc(c1.get('real'))} (real) of CRITICAL; {f2(c3.get('v1'))} vs "
               f"{f2(c3.get('real'))} in-hospital plans/CRITICAL" if c1.get("v1") is not None
               else d.pend("acceptance.json (v1 values)"))
    fix_data = "Data v2" + (" + one revision" if len(pil) > 1 else "")
    if vd:
        miss = ", ".join(V2_WORD.get(x, x) for x in vd["failed"])
        r_data = ((f"{plural(len(pil), 'pilot')}: " if pil else "") + f"{vd['met']}/{vd['of']}"
                  + (f", {miss} missed" if miss else "") + f" → {vd['result']}")
    else:
        r_data = d.pend("data-v2 decision")
    ev_model = (f"In-hospital plans: {ip} of {fp} dev false alarms" if ip is not None else d.pend("error taxonomy"))
    r_model = f"dev PR-AUC → {vt}" if vt else d.pend("variant choice")
    bf, fp32 = inv.get("bf16"), inv.get("fp32")
    ev_bug = (f"bf16: max |Δp| {bf['max']:.3f} across batches" if bf
              else "bf16 scores depended on the batch; " + d.pend("invariance log (bf16)"))
    r_bug = f"max |Δp| {fp32['max']:.1e}" if fp32 else d.pend("invariance log (float32)")
    m3 = {"lora": "LoRA", "bert": "BERT"}.get(ch3, ch3)
    r_abl = (f"★3 ({'LoRA' if str(p3['a']).startswith('lora') else 'BERT'}): {decision_short('P3', p3)}" if p3
             else (f"★3 on {m3} (dev rule): " if m3 else "") + d.pend("final analysis") if c.fa is None
             else "★3 not available (see backup)")
    bd, ll = c.dry_op("bert"), c.dry_op("llama")
    ev_d = (f"Dev F2: BERT {f2(bd['f2'])}, Llama-70B {f2(ll['f2'])}" if bd and ll
            else "Trained models vs prompted Llama-70B on dev")
    fix_d = f"Llama labels {c.v(pool.get('statements'), 'D pool manifest')} real statements → BERT-D"
    rd = c.sec("bert_D", "bert")
    r_d = (f"ΔF2 vs BERT v1 {sg(rd['result']['delta']['f2']['value'])} {ci(rd['result']['delta']['f2'].get('ci95'), True)}"
           if rd else d.pend("final analysis (D)") if c.fa is None else "BERT-D not run")
    body = [[f"Silver: one LLM twice (κ {f2(sa.get('kappa_6way'))})" if sa else d.pend("silver agreement"),
             "5-judge AI panel", r_lab],
            [ev_data, fix_data, r_data],
            [ev_model, "Smoothing, weights, epochs, oversampling", r_model],
            [ev_bug, "float32 re-scoring", r_bug],
            ["Midterm: unmatched, one seed", "Matched arms, 3 seeds → ★3", r_abl],
            [ev_d, fix_d, r_d]]
    rows = [["Cycle", "Evidence", "Fix", "Re-measured"]] + [[name] + cells for name, cells in zip(CYCLES, body)]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[1.6, 3.9, 3.15, 3.35], font=12, row_h=0.66, header_h=0.34,
            bold_first_col=True)
    inc = incidents_text(c)
    if inc:
        d.rect(s, 0.65, 6.3, 12.0, 0.55, fill=D.WHITE, border=D.AMBER, line_w=1.2)
        d.text(s, 0.82, 6.33, 11.7, 0.49, [inc], size=12, anchor="m")
    d.say(s, "Six cycles, each from evidence to a fix to a new measurement. Silver labels from one LLM became a validated "
             "five-judge panel; the EDA's timing-word shortcut led to data v2, which fixed the cues but failed its pre-set "
             "realism test on both pilots and was rejected; the dominant false alarm led to a tuning grid "
             "chosen on dev; a batch-size scoring bug was fixed; the look-alike ablation became a matched, registered "
             "comparison; and the gap to the prompted LLM led to distilling its labels on unlabelled real notes.",
          "data/real/annotation/agreement.json; panel stats; data/synthetic/v2/acceptance.json (decision, pilot_history); "
          "error_taxonomy.json; variant_choice.json and ablation_model_choice.json (dev-only choices); final_analysis.json "
          "primary P3 / secondary bert_D − bert (D vs BERT v1); "
          "experiment_logs (batch-invariance check); results/final/dev_dry_run (dev evidence for D); docs/run_log.md.")


def s_v2(d: FinalDeck, c: Ctx):
    vd, pil, acc = c.inp.v2_verdict(), c.inp.v2_pilots(), c.inp["v2"] or {}
    n_crit = len(acc.get("criteria") or []) or len(V2_SHORT)
    k_crit = NUM_WORDS.get(n_crit, str(n_crit))
    same = len(pil) > 1 and len({(x["met"], x["of"]) for x in pil}) == 1
    miss = ", ".join(V2_WORD.get(x, x) for x in (vd or {}).get("failed") or [])
    if vd and vd["result"] == "rejected":
        title = (f"Data v2: {vd['met']} of {vd['of']} criteria {'twice' if len(pil) == 2 else 'on every pilot'}, "
                 f"{miss} missed → rejected" if same and miss else f"Data v2 met {vd['met']} of {vd['of']} pre-set criteria: "
                                                                    "rejected")
    elif vd:
        title = (f"Data v2 met all {k_crit} pre-set acceptance criteria" if vd["met"] == vd["of"] else
                 f"Data v2 met {vd['met']} of {vd['of']} pre-set criteria")
    else:
        title = f"Data v2: an EDA-driven fix, judged by {k_crit} pre-set criteria"
    s = d.content_slide(title, f"{_cap(k_crit)} criteria registered before any v2 note; one revision allowed", SEC["cycles"])
    cols = _v2_columns(c)
    th = acc.get("thresholds") or {x["id"]: x.get("threshold") for x in acc.get("criteria") or []}
    if cols:
        last = cols[-1][1]
        rows = [["", "Criterion (threshold)", "v1"] + [t.replace(" (revised)", "") for t, _ in cols]]
        for cid, (name, op, kind) in V2_SHORT.items():
            rows.append([cid, f"{name} {op} {_v2_thr(cid, th.get(cid))}",
                         "—" if cid == "C5" else _v2_fmt(kind, (last.get(cid) or {}).get("v1"))]
                        + [_v2_cell(cid, crit.get(cid)) for _, crit in cols])
        w0 = [0.45, 3.55, 0.8] + [1.0] * len(cols)
        d.table(s, 0.65, 1.8, 6.6, rows, col_w=w0, font=12, row_h=0.43, header_h=0.36)
        d.caption(s, 0.65, 1.8 + 0.36 + 6 * 0.43 + 0.1, 6.6,
                  "C5: AUC of a real-vs-synthetic plan-sentence classifier; lower = more real-like", h=0.5, size=12)
    else:
        d.pending_box(s, 0.65, 1.8, 6.5, 3.0, "data-v2 acceptance check (data/synthetic/v2/acceptance.json)", size=12)
    # the story, one box per step: pilot 1 → diagnostic and revision → pilot 2 → the registered decision
    x, w, y = 7.4, 5.25, 1.8
    steps = []
    for k, p in enumerate(pil):
        c5 = p["criteria"].get("C5") or {}
        dr = _v2_drop(c5)
        n_notes = p.get("generated") or p.get("kept")
        if dr is None:
            real = ""
        elif dr <= 0:
            real = f"; realism unchanged (AUC drop {dr:+.3f})"
        elif not c5.get("pass"):
            real = f"; realism improved (AUC {c5['v1']:.3f} → {c5['v2']:.3f}), short of {_v2_thr('C5', th.get('C5'))}"
        else:
            real = f"; realism improved (AUC drop {dr:+.3f})"
        steps.append((f"PILOT {p['pilot']}" + (f" · {n_notes} notes" if n_notes else ""),
                      f"{p['met']} of {p['of']} met{real}.", "pilot"))
        if k == 0 and len(pil) > 1:
            steps.append(("DIAGNOSTIC → REVISION",
                          "Real plans: dictated prose ('I', 'we'); ours: terse orders ('daily', 'mg') → prompt rewritten "
                          "in the dictated voice.", "fix"))
    if vd:
        steps.append(("REGISTERED DECISION", ("Rejected: v1 enters the freeze."
                                              if vd["result"] == "rejected" else
                                              "Accepted: v2 models trained with the v1 settings."), vd["result"]))
    else:
        steps.append(("REGISTERED DECISION", [d.pend_run("data-v2 decision")], None))
    hs = {"pilot": 1.08, "fix": 1.38, "rejected": 0.86, "accepted": 0.86, None: 0.86}
    for kick, body, kind in steps:
        h = hs.get(kind, 1.0)
        fill, border = ((BAD_FILL, BAD_BORDER) if kind == "rejected" else (D.PANEL_TEAL, D.BORDER_TEAL) if kind == "fix"
                        else (D.PANEL, D.BORDER))
        d.rect(s, x, y, w, h, fill=fill, border=border)
        d.kicker(s, x + 0.17, y + 0.07, w - 0.3, kick, color=BAD if kind == "rejected" else D.TEAL)
        d.text(s, x + 0.17, y + 0.36, w - 0.32, h - 0.42, [body] if isinstance(body, list) else body, size=12)
        y += h + 0.12
    d.say(s, "The midterm EDA showed that our synthetic notes spell out timing far more often than real notes and contain few "
             "in-hospital plans. Data v2 was designed to fix this, and its acceptance criteria were registered before a "
             "single v2 note existed. The first pilot fixed the cues, counts and length but not realism: a classifier still "
             "told its plan sentences from real ones. We found why, real plans are dictated prose while ours were terse "
             "orders, made the one allowed revision, and the second pilot improved realism but not enough, so v2 was "
             "rejected by our own rule and v1 stays the training data.",
          "data/synthetic/v2/acceptance.json (decision, pilot_history), data/synthetic/v2_pilot1/ and data/synthetic/v2/ "
          "(acceptance_pilot.json, plan_summary.json); configs/primary_comparisons.yaml amendments 2, 3 and 6 (the "
          "diagnostic); decisions D42, D43.")


# ----------------------------------------------------------------------------------------------------- 4 · results
DEC_COL = {"a_better": D.TEAL, "b_better": BAD, "no_significant_difference": D.SLATE}
DEC_SYM = {"a_better": "▲", "b_better": "▼", "no_significant_difference": "○"}


def _dry_banner(d: FinalDeck, c: Ctx, s) -> None:
    if c.inp.dry_run:
        d.rect(s, 8.2, 0.18, 4.45, 0.34, fill=PEND_FILL, border=D.AMBER)
        d.text(s, 8.2, 0.18, 4.45, 0.34, "DEV DRY RUN · real dev, in-sample · not the final analysis", size=11, bold=True,
               color=PEND_TEXT, align="c", anchor="m")


def s_results_main(d: FinalDeck, c: Ctx):
    best, base, n = c.best(), c.inp.baseline(), c.n_eval_notes()
    title = (f"{c.inp.short(best)} has the highest F2 ({f2(c.f2_of(best))}) on the {n} {c.eval_words()} notes" if best
             else "Main results: every system on the real test notes")
    s = d.content_slide(title, f"F2, recall and precision with 95% intervals · AI-panel labels · ★ best · baseline: "
                               f"{c.inp.short(base)} · trained models: seed ensembles (13–15)", SEC["results"])
    _dry_banner(d, c, s)
    d.figure(s, c.figs.get("main_results"), 0.65, 1.72, 12.0, 4.45, "final analysis (results/final/final_analysis.json, "
                                                                   "after the systems freeze and the test panel labels)")
    bt = c.best_trained()
    if best and bt:
        tw = c.f2_of("lora_twin")
        runs = [{"t": "Reading: ", "bold": True, "color": D.NAVY},
                {"t": f"best trained system {c.inp.short(bt)} F2 {f2(c.f2_of(bt))} vs the baseline {c.inp.short(base)} "
                      f"{f2(c.f2_of(base))}" + (f" and the untrained twin {f2(tw)}" if tw is not None else "")
                      + f". Point estimates; which differences are real → slide {NUM.get('s_results_primary', '?')}."}]
        d.text(s, 0.65, 6.27, 12.0, 0.6, [runs], size=12.5)
    d.say(s, "All headline systems on the test notes, ranked by F2, with recall and precision and their bootstrap intervals. "
             "The highlighted row is the best F2; the dashed line marks the prompted Llama-70B baseline. Trained systems "
             "use a threshold chosen on the dev notes; prompted LLMs give their answers directly.",
          "results/final/final_analysis.json → systems.<name>.metrics.real_test.operating_points; figure "
          "visuals/result_figures/fig_main_results.png (final_figures.fig_main_results).")


# ------------------------------------------------------------------------------------------------ concrete examples
TYPE_SING = {"INPATIENT_PLAN": "in-hospital plan", "DONE_INPATIENT": "treatment already given", "HISTORY": "history item",
             "RULED_OUT": "ruled-out diagnosis", "OTHER": "other statement", "CRITICAL": "action item"}
EX_ROLES = ("bert_best", "lora_best")   # the final BERT and LoRA systems of results/final/examples/*.json
ERROR_WORD = {"false_alarm": "FALSE ALARM", "miss": "MISSED ACTION"}
SECTION_SHORT = {"ASSESSMENT AND PLAN": "A&P", "HISTORY OF PRESENT ILLNESS": "HPI", "PAST MEDICAL HISTORY": "PMH",
                 "IMPRESSION AND PLAN": "impression and plan", "MEDICATIONS": "medications"}


def examples_problems(syn: dict | None, dev: dict | None) -> list[str]:
    """Problems of the example files (results/final/examples/, consulttrace.report.final_examples); empty = usable. Only a
    synthetic dev / test_id note and real_dev cases without note text may be shown (D35/D36)."""
    out = []
    if not syn:
        out.append("synthetic example missing")
    else:
        if (syn.get("note") or {}).get("split") not in ("dev", "test_id"):
            out.append("the synthetic note must come from synthetic dev or test_id")
        if not any(x.get("main") for x in syn.get("statements") or []):
            out.append("no synthetic statement marked main")
        if set(EX_ROLES) - set(syn.get("systems") or {}):
            out.append("final BERT or LoRA system missing")
    if not dev:
        out.append("real-dev failure cases missing")
    else:
        cases = dev.get("cases") or []
        if any(x.get("phase") != "real_dev" for x in cases):
            out.append("only real_dev cases may be shown (D35: no real_test statement or id)")
        if any("text" in x for x in cases):
            out.append("a real case carries note text (paraphrase only)")
        if not any(x.get("main") for x in cases):
            out.append("no real-dev case marked main")
    return out


def ex_name(ex: dict, role: str) -> str:
    """'BERT-T1' / 'LoRA-Qwen': the short name of a final system of an example file."""
    name = ((ex.get("systems") or {}).get(role) or {}).get("system")
    return F.DISPLAY.get(name, (None, name))[1] or role


def _label_text(label: str | None, subtype: str | None = None) -> str:
    return D.LABEL_NAMES.get(label, label or "—") + (f" · {F.SUBTYPE_NAMES.get(subtype, subtype)}" if subtype else "")


def _section_text(sec: str | None) -> str:
    sec = str(sec or "")
    return SECTION_SHORT.get(sec, sec.lower()) or "—"


def _badge(d: FinalDeck, s, x, y, w, h, dec: dict, size: float = 12) -> None:
    """A score with ✓ (decision right) or ✗ (wrong) on a green or red tint."""
    ok = dec.get("correct")
    fill, col = ("E3F1EF", GOOD) if ok else (BAD_FILL, BAD)
    d.rect(s, x, y, w, h, fill=fill, border=fill)
    d.text(s, x, y, w, h, [[{"t": f"{dec['score']:.2f}  ", "bold": True, "color": col},
                            {"t": "✓" if ok else "✗", "bold": True, "color": col}]], size=size, align="c", anchor="m")


def examples_title(syn: dict) -> str:
    main = [x for x in syn["statements"] if x.get("main")]
    fooled = [x for x in main if x["label"] != "CRITICAL" and all(x["decisions"][r]["flagged"] for r in EX_ROLES)]
    if fooled:
        return f"Input → output: both final models flag the {TYPE_SING.get(fooled[0]['label'], 'look-alike')}"
    if all(x["decisions"][r]["correct"] for x in main for r in EX_ROLES):
        return "Input → output: every planted statement decided right"
    return "Concrete examples: model input → output and failure cases"


def s_examples(d: FinalDeck, c: Ctx):
    syn, dev = c.inp["ex_syn"], c.inp["ex_dev"]
    probs = examples_problems(syn, dev)
    if probs:
        s = d.content_slide("Concrete examples: model input → output and failure cases",
                            "One synthetic note through the final systems; failures on real dev notes, paraphrased",
                            SEC["results"])
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, f"concrete examples — results/final/examples/ ({'; '.join(probs)}); "
                                               "python -m consulttrace.report.final_examples", size=14)
        d.say(s, "This slide shows one synthetic note through the final systems and two failures on real dev notes. It is "
                 "filled in from the example files.", "results/final/examples/")
        return
    names = {r: ex_name(syn, r) for r in EX_ROLES}
    s = d.content_slide(examples_title(syn), "P(CRITICAL), mean of 3 seeds · ✓ right ✗ wrong at the real-dev threshold",
                        SEC["results"])
    xb, xl, wb = 9.3, 10.98, 1.52
    note = syn["note"]
    d.kicker(s, 0.65, 1.74, 8.5, f"INPUT → OUTPUT · synthetic dev note {note['note_id']} (planted labels)")
    for x, r in ((xb, "bert_best"), (xl, "lora_best")):
        d.text(s, x, 1.66, wb, 0.5, [[{"t": names[r], "bold": True, "color": D.NAVY}],
                                     [{"t": f"flag ≥ {syn['systems'][r]['threshold_real_dev']:.2f}", "color": D.SLATE}]],
               size=11, align="c")
    main = [x for x in syn["statements"] if x.get("main")]
    y = 2.24
    for x in main:
        d.chip(s, 0.65, y + 0.09, 1.9, x["label"], h=0.36, size=11)
        d.text(s, 2.7, y, 6.45, 0.54, x["text"], size=12, anchor="m")
        for xx, r in ((xb, "bert_best"), (xl, "lora_best")):
            _badge(d, s, xx, y + 0.07, wb, 0.4, x["decisions"][r])
        y += 0.6
    d.line(s, 0.65, y + 0.02, 12.65, y + 0.02, color=D.BORDER)
    cases = [x for x in dev["cases"] if x.get("main")]
    d.kicker(s, 0.65, y + 0.12, 12.0, "REAL DEV FAILURES · paraphrased · likely cause")
    y += 0.42
    h = min(1.12, (6.95 - y - 0.1 * (len(cases) - 1)) / max(1, len(cases)))
    for x in cases:
        d.rect(s, 0.65, y, 12.0, h, fill=D.PANEL, border=D.BORDER)
        d.text(s, 0.78, y + 0.06, 1.85, 0.3, ERROR_WORD.get(x["error"], x["error"]), size=12, bold=True, color=BAD)
        d.chip(s, 0.78, y + 0.38, 1.8, x["panel_label"], h=0.32, size=11)
        d.text(s, 0.78, y + h - 0.34, 1.85, 0.28, f"{x['note_id']} · {_section_text(x.get('section'))}", size=11,
               color=D.SLATE)
        d.text(s, 2.7, y + 0.06, 6.45, 0.5, f"“{x['paraphrase']}”", size=12, italic=True, color=D.NAVY)
        d.text(s, 2.7, y + 0.56, 6.45, h - 0.6, [[{"t": "Likely cause: ", "bold": True, "color": D.TEAL},
                                                  {"t": x["cause"]}]], size=12)
        for xx, r in ((xb, "bert_best"), (xl, "lora_best")):
            _badge(d, s, xx, y + (h - 0.4) / 2, wb, 0.4, x["decisions"][r])
        y += h + 0.1
    d.source_line(s, SOURCE_PARAPHRASE)
    fooled = [x for x in main if not all(x["decisions"][r]["correct"] for r in EX_ROLES)]
    smooth = ""
    if syn["systems"]["bert_best"].get("system") == "bert_T1":   # label smoothing compresses the scores
        lo = min(x["decisions"]["bert_best"]["score"] for x in syn["statements"])
        smooth = (f"; {names['bert_best']} is trained with label smoothing, so its scores on this note run from {lo:.2f} "
                  "to 1, and only the side of the threshold matters")
    d.say(s, "One synthetic dev note as the models see it: each statement goes in on its own, with its section, and each "
             "final system returns a probability of CRITICAL, the mean of its three seeds, compared with the threshold "
             "chosen on the real dev notes. "
             + (f"Both models get {len(main) - len(fooled)} of the {len(main)} statements right and flag the "
                f"{TYPE_SING.get(fooled[0]['label'], 'look-alike')}, the look-alike type behind most real false alarms"
                f"{smooth}. " if fooled else f"Both models get all {len(main)} statements right{smooth}. ")
             + "Below, failures of the same systems on real dev notes, in our own words: the statement, the panel's label, "
               "both scores and our reading of the likely cause, a hypothesis rather than a tested cause.",
          "results/final/examples/syn_example.json and dev_cases.json (python -m consulttrace.report.final_examples: the "
          "final variants' seed ensembles scored as in the final analysis; synthetic dev and real_dev predictions only); "
          "every case in full: backup.")


def s_results_primary(d: FinalDeck, c: Ctx):
    ps = {k: c.prim(k) for k in ("P1", "P2", "P3")}
    if ps["P1"] and ps["P2"]:
        title = f"{_cap(P_PHRASE['P1'][ps['P1']['decision']])}; {P_PHRASE['P2'][ps['P2']['decision']]}"
    else:
        title = "Registered answers: the three primary comparisons"
    ch = c.inp.p3_choice().get("chosen")
    s = d.content_slide(title, f"ΔF2 = A − B on the {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes · "
                               f"{c.lvl()} Bonferroni intervals · ★3 model: "
                               f"{c.v({'lora': 'LoRA', 'bert': 'BERT'}.get(ch), 'choice', '{}')} (higher real-dev PR-AUC)",
                        SEC["results"])
    _dry_banner(d, c, s)
    kick = {"P1": "★1 SAME QWEN: TRAINED vs UNTRAINED", "P2": "★2 TRAINED BERT vs PROMPTED LLAMA",
            "P3": "★3 WITH vs WITHOUT LOOK-ALIKES"}
    for i, pid in enumerate(("P1", "P2", "P3")):
        x = 0.65 + i * 4.05
        p = ps[pid]
        d.rect(s, x, 1.8, 3.9, 2.2, fill=D.PANEL, border=D.BORDER)
        d.kicker(s, x + 0.17, 1.88, 3.6, kick[pid])
        if not p:
            if c.fa is None:
                d.pending_box(s, x + 0.17, 2.25, 3.56, 1.55, "final analysis", size=11.5)
            else:  # registered outcome: a primary the final analysis could not compute is reported, not hidden
                why = (c.inp.primary(pid) or {}).get("reason") or "not computed"
                d.text(s, x + 0.17, 2.25, 3.56, 1.55, [[{"t": "Not available: ", "bold": True, "color": D.SLATE},
                                                        {"t": _short_words(why, 25), "color": D.SLATE}]], size=12)
            continue
        r, dl = p["result"], c.delta(p)
        col = DEC_COL[p["decision"]]
        big = (f"{f2(r['b']['f2'])} → {f2(r['a']['f2'])}" if pid == "P1" else f"{f2(r['a']['f2'])} vs {f2(r['b']['f2'])}")
        what = {"P1": "F2, untrained → trained", "P2": "F2, BERT vs Llama-70B",
                "P3": f"F2, with vs without ({'LoRA' if str(p['a']).startswith('lora') else 'BERT'})"}[pid]
        d.text(s, x + 0.17, 2.14, 3.6, 0.6, big, size=27, bold=True, color=col)
        d.text(s, x + 0.17, 2.72, 3.6, 0.28, what, size=11, color=D.SLATE)
        d.text(s, x + 0.17, 3.0, 3.6, 0.56, [[{"t": f"ΔF2 {sg(dl['value'])} {ci(dl['ci'], True)}", "bold": True,
                                               "color": D.NAVY}],
                                             [{"t": f"→ {decision_short(pid, p)}", "bold": True, "color": col}]], size=12)
        nx = p.get("reported_next_to_it") or {}
        extra = []
        if (nx.get("synthetic_dev_threshold") or {}).get("delta"):
            extra.append(f"synthetic-dev thresholds {sg(nx['synthetic_dev_threshold']['delta']['f2']['value'])}")
        if (nx.get("pr_auc") or {}).get("delta_pr_auc"):
            extra.append(f"ΔPR-AUC {sg(nx['pr_auc']['delta_pr_auc']['value'])}")
        if extra:
            d.text(s, x + 0.17, 3.6, 3.6, 0.3, "also: " + " · ".join(extra), size=11, color=D.SLATE)
    d.figure(s, c.figs.get("primary_forest"), 0.65, 4.12, 12.0, 2.75, "primary comparisons (final_analysis.json → primary)")
    d.say(s, "The three registered comparisons. Each card shows the two F2 values, the difference with its Bonferroni "
             "interval and the decision; the forest plot adds recall and precision. A difference counts only when its "
             "interval excludes zero, and a non-significant result is not evidence of equivalence.",
          "final_analysis.json → primary[].result.delta.{f2,recall,precision}.ci_primary, decision, reported_next_to_it; "
          "primary_3_model_choice (before the final run: results/final/ablation_model_choice.json).")


def _top_fp_type(c: Ctx) -> tuple[str | None, int, int]:
    rows = [r for r in c.inp.main_rows() if r.m.get("fp_by_type")]
    if not rows:
        return None, 0, 0  # no final analysis yet
    tot = {t: sum((r.m["fp_by_type"].get(t) or {}).get("fp", 0) for r in rows) for t in F.LOOKALIKES}
    top = max(tot, key=tot.get)
    k = sum(max(F.LOOKALIKES, key=lambda t: (r.m["fp_by_type"].get(t) or {}).get("fp", 0)) == top for r in rows)
    return top, k, len(rows)


def _hardest_subtype(m: dict) -> tuple[str | None, float | None, int]:
    subs = [(s, v) for s, v in (m.get("recall_by_subtype") or {}).items() if v.get("n") and v.get("recall") is not None]
    if not subs:
        return None, None, 0
    s, v = min(subs, key=lambda x: (x[1]["recall"], -x[1]["n"]))
    return s, v["recall"], v["n"]


def s_results_types(d: FinalDeck, c: Ctx):
    top, k, n = _top_fp_type(c)
    title = (f"{TYPE_PLURAL[top]} draw the most false alarms" + (" in every system" if k == n else f" in {k} of {n} systems")
             if top else "False alarms by look-alike type")
    s = d.content_slide(title, f"Left: false alarms by AI-panel label, {c.v(c.n_eval_notes(), 'test notes')} "
                               f"{c.eval_words()} notes · right: the best system's labels × decisions", SEC["results"])
    _dry_banner(d, c, s)
    d.figure(s, c.figs.get("fp_by_type"), 0.65, 1.72, 6.5, 4.3, "false alarms by type (final_analysis.json)")
    d.figure(s, c.figs.get("confusion_best"), 7.3, 1.72, 5.35, 4.3, "confusion matrix of the best system")
    best = c.best()
    m = c.m(best) if best else None
    if m and top:
        st, rec, ns = _hardest_subtype(m)
        n_top = (m["fp_by_type"].get(top) or {}).get("fp", 0)
        d.text(s, 0.65, 6.2, 12.0, 0.66, [[{"t": f"{c.inp.short(best)}: ", "bold": True, "color": D.NAVY},
                                          {"t": f"{n_top} of its {m['fp']} false alarms are {TYPE_PLURAL[top].lower()}"
                                                + (f"; its lowest recall is on {F.SUBTYPE_NAMES.get(st, st)} items "
                                                   f"({f2(rec)}, n = {ns})" if st else "") + "."}]], size=12.5)
    d.say(s, "Where the false alarms come from: each bar splits a system's false alarms by the panel's label of the "
             "statement. On the right, every statement type of the best system, flagged or not. The largest block shows "
             "which look-alike is hardest for everyone.",
          "final_analysis.json → systems.*.metrics.real_test.operating_points.*.fp_by_type / confusion / recall_by_subtype.")


def s_results_cost(d: FinalDeck, c: Ctx):
    rows = [r for r in F.latency_rows(c.inp) if r["system"]]
    lat = c.inp["latency"] or {}
    if rows:
        fast, slow = min(rows, key=lambda r: r["s_per_note"]), max(rows, key=lambda r: r["s_per_note"])
        nm = lambda r: c.inp.short(r["system"])  # noqa: E731
        title = f"Cost: {nm(fast)} needs {fast['s_per_note']:.1f} s per note, {nm(slow)} {slow['s_per_note']:.0f} s"
    else:
        title = "Quality vs cost: latency and memory of the final systems"
    notes = lat.get("notes") or {}
    hw = ((lat.get("hardware") or {}).get("string") or "").split(",")[0]
    s = d.content_slide(title, (f"{notes.get('n_notes', '?')} real dev notes, one at a time after a warm-up · {hw} · $0 API: "
                                "every model runs locally" if lat else "Seconds per note, peak memory and weights on disk, "
                                "against F2 · local hardware, $0 API"), SEC["results"])
    d.figure(s, c.figs.get("latency_vs_f2"), 0.65, 1.72, 6.6, 4.3, "latency × F2 (needs results/final/latency.json and "
                                                                  "the final analysis)")
    if rows:
        t = [["System", "s / note", "peak GiB", "disk GiB"]]
        for r in sorted(rows, key=lambda r: r["s_per_note"]):
            t.append([c.inp.short(r["system"]), f"{r['s_per_note']:.2f}" if r["s_per_note"] < 10 else f"{r['s_per_note']:.0f}",
                      f2(r["peak_gib"], 1), f2(r["disk_gib"], 1)])
        d.table(s, 7.5, 1.8, 5.15, t, col_w=[2.2, 1.0, 1.0, 0.95], font=11.5, row_h=0.4, bold_first_col=True)
        d.text(s, 7.5, 2.25 + 0.4 * len(rows) + 0.15, 5.15, 1.6,
               "Model loading excluded (reported in the backup). The GPU was shared with other jobs, so times are upper "
               "bounds. Energy was not measured.", size=11.5, color=D.SLATE)
    else:
        d.pending_box(s, 7.5, 1.8, 5.15, 4.2, f"latency benchmark ({F.REL['latency']}, eval.latency on the real dev notes)")
    d.say(s, "Quality is not the only criterion: the trained models score a note in a fraction of the time and memory of "
             "the 70- and 120-billion-parameter LLMs, all on one local machine with no API cost. The scatter puts speed and "
             "F2 side by side.", "results/final/latency.json (consulttrace.eval.latency); F2 from final_analysis.json.")


def _label_checks(c: Ctx) -> tuple[list, int, int]:
    """Rows [pid, main, silver, r0maj, unanimous] of (value, decision) and how many checks agree with the main decision."""
    sens = (c.fa or {}).get("sensitivity") or {}
    sets = sens.get("label_sets") or {}
    cols = [("silver", (sets.get("silver") or {}).get("thresholds_rechosen")),
            ("panel_r0maj", (sets.get("panel_r0maj") or {}).get("thresholds_rechosen")),
            ("unanimous", (sens.get("unanimous_r0") or {}).get("primaries"))]
    out, agree, total = [], 0, 0
    for pid in ("P1", "P2", "P3"):
        p = c.prim(pid)
        row = [pid, (c.delta(p)["value"], p["decision"]) if p else None]
        for _, recs in cols:
            q = next((x for x in recs or [] if x.get("id") == pid and x.get("available")), None)
            row.append((c.delta(q)["value"], q["decision"]) if q else None)
            if p and q:
                total += 1
                agree += q["decision"] == p["decision"]
        out.append(row)
    return out, agree, total


def s_robust(d: FinalDeck, c: Ctx):
    rows, agree, total = _label_checks(c)
    title = (f"Robustness: the decisions hold in {agree} of {total} label-source checks" if total
             else "Robustness: seeds and label sources")
    s = d.content_slide(title, "Variation across training seeds (left) and the registered label-source sensitivity "
                               "analyses (right) · they never change a primary decision", SEC["results"])
    _dry_banner(d, c, s)
    if c.figs.get("seed_variation"):
        d.figure(s, c.figs["seed_variation"], 0.65, 1.8, 5.6, 3.3, "")
        d.caption(s, 0.65, 5.15, 5.6, f"F2 of each seed and of the registered ensemble, {c.eval_words()} notes", h=0.3)
    else:
        d.pending_box(s, 0.65, 1.8, 5.6, 3.6, "per-seed systems in final_analysis.json (list <model>_s13/_s14/_s15 as "
                                             "`scored` systems in configs/final_analysis.yaml)", size=12)
    head = ["", "AI panel (main)", "silver labels", "round-0 majority", "unanimous only"]
    t = [head]
    for row in rows:
        cells = [{"t": f"★{row[0][1]}", "bold": True}]
        for x in row[1:]:
            cells.append({"t": f"{DEC_SYM[x[1]]} {sg(x[0])}", "color": DEC_COL[x[1]], "bold": True} if x else
                         {"t": "n/a", "color": D.SLATE, "size": 11})
        t.append(cells)
    if c.fa is None:
        d.pending_box(s, 6.5, 1.8, 6.15, 3.6, "label-source sensitivity analyses (final_analysis.json → sensitivity)",
                      size=12)
    else:
        d.table(s, 6.5, 1.8, 6.15, t, col_w=[0.6, 1.45, 1.35, 1.45, 1.3], font=12, row_h=0.55, header_h=0.5)
        d.text(s, 6.5, 4.2, 6.15, 1.0, f"ΔF2 per primary · ▲ A better · ▼ B better · ○ no significant difference "
                                       f"({c.lvl()}) · silver, round-0 majority: thresholds re-chosen on their dev labels",
               size=11, color=D.SLATE)
    la = ((c.fa or {}).get("label_agreement") or {}).get(c.inp.split) or {}
    d.rect(s, 0.65, 5.6, 12.0, 1.28, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    txt = ([{"t": "How much the label source matters: ", "bold": True, "color": D.NAVY},
            {"t": f"panel vs midterm silver labels on the {c.eval_words()} notes: κ {f2(la.get('kappa_six_way'))} (six "
                  f"types), {f2(la.get('kappa_binary'))} (CRITICAL vs not); {la.get('n_critical_reference')} vs "
                  f"{la.get('n_critical_silver')} CRITICAL statements."}] if la.get("n") else
           [{"t": "How much the label source matters: ", "bold": True, "color": D.NAVY}, d.pend_run("label agreement")])
    d.text(s, 0.82, 5.68, 11.7, 1.15, [txt], size=12.5, anchor="m")
    d.say(s, "Two robustness checks. Left, the variation across the three training seeds behind each ensemble. Right, the "
             "registered sensitivity analyses: the same three comparisons with the midterm silver labels, with the panel's "
             "first-round majority, and on the statements all judges agreed on at once.",
          "final_analysis.json → sensitivity.label_sets.*.thresholds_rechosen, sensitivity.unanimous_r0, label_agreement; "
          "per-seed systems if configured.")


# ---------------------------------------------------------------------------------------------- 5 · interpretation
def _range(vals: list, fmt=f2) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    lo, hi = min(vals), max(vals)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}–{fmt(hi)}"


def why_best(c: Ctx) -> tuple[str, str] | None:
    """(short reason for the title, data sentence) comparing the best system with the other family."""
    best = c.best()
    rows = c.inp.main_rows()
    if not best or not rows:
        return None
    b = next(r for r in rows if r.name == best)
    other = [r for r in rows if (r.family == "prompted") != (b.family == "prompted")]
    if not other:
        return None
    grp = "trained models" if b.family == "prompted" else "prompted LLMs"
    if b.m["precision"] >= max(r.m["precision"] for r in other) and b.m["recall"] < max(r.m["recall"] for r in other):
        reason = "far fewer false alarms"
    elif b.m["recall"] >= max(r.m["recall"] for r in other):
        reason = "it misses the fewest actions"
    else:
        reason = "the best balance of recall and precision"
    sent = (f"Precision {f2(b.m['precision'])} vs {_range([r.m['precision'] for r in other])} ({grp}), recall "
            f"{f2(b.m['recall'])} vs {_range([r.m['recall'] for r in other])}: {b.m['fp_per_note']:.1f} vs "
            f"{_range([r.m.get('fp_per_note') for r in other], lambda x: f'{x:.1f}')} false alarms per note.")
    return reason, sent


def shot_finding(c: Ctx) -> list[dict] | None:
    """The real-dev-shot finding from the final analysis: what the worked examples from real dev notes did to Llama-70B
    (F2, the paired 95% interval, false alarms per note and the look-alike type behind the extra false alarms)."""
    a, b = c.m("llama_realdev_shot"), c.m("llama")
    if not (a and b):
        return None
    r = c.sec("llama_realdev_shot", "llama")
    n_ex = len((((c.fa or {}).get("systems") or {}).get("llama_realdev_shot") or {}).get("excluded_dev_notes") or [])
    who = f"{_cap(NUM_WORDS.get(n_ex, str(n_ex)))} real dev notes as examples" if n_ex else "Real worked examples"
    verb = ("did not change" if f2(a["f2"]) == f2(b["f2"]) else "lowered" if a["f2"] < b["f2"] else "raised")
    dl = (r or {}).get("result", {}).get("delta", {}).get("f2") or {}
    extra = {t: ((a.get("fp_by_type") or {}).get(t) or {}).get("fp", 0) - ((b.get("fp_by_type") or {}).get(t) or {}).get("fp", 0)
             for t in F.LOOKALIKES}
    top = max(extra, key=extra.get)
    more = a.get("fp", 0) - b.get("fp", 0)
    why = (f", mostly {TYPE_PLURAL[top].lower()}" if more > 0 and extra[top] > more / 2 else "")
    return [{"t": f"{who} {verb} Llama-70B's F2 ({f2(b['f2'])} → {f2(a['f2'])}"
                  + (f", ΔF2 {sg(dl['value'])} {ci(dl.get('ci95'), True)}" if dl else "") + "); false alarms per note "
                  f"{b['fp_per_note']:.1f} → {a['fp_per_note']:.1f}{why}."}]


def real_training_finding(c: Ctx) -> list[dict] | None:
    """Real notes in training, from the final analysis (exploratory, 95%): the cross-fit S (each model vs its v1) and the
    distillation D (BERT-D vs BERT v1), with the common verdict ('no detected gain', 'helped', 'hurt' or 'mixed')."""
    s_ = [(n, c.sec(a, b)) for n, a, b in (("BERT", "bert_S", "bert"), ("LoRA", "lora_S", "lora"))]
    s_ = [(n, r) for n, r in s_ if r]
    d_ = c.sec("bert_D", "bert")
    if not (s_ or d_):
        return None
    dv = lambda r: sg(r["result"]["delta"]["f2"]["value"])  # noqa: E731
    parts = ([f"S {', '.join(f'{n} {dv(r)}' for n, r in s_)}"] if s_ else []) + ([f"D {dv(d_)} vs BERT v1"] if d_ else [])
    dirs = {r["direction"] for _, r in s_} | ({d_["direction"]} if d_ else set())
    verdict = SEC_VERDICT.get(next(iter(dirs)), "—") if len(dirs) == 1 else "mixed"
    return [{"t": f"In training (ΔF2): {'; '.join(parts)}: {verdict}."}]


def section_cue(c: Ctx) -> list[list[dict]] | None:
    """The section-cue evidence of the example file: where synthetic training puts actions and look-alikes, and how many
    real_dev actions outside plan-type sections the final systems miss (a likely cause, not a tested one)."""
    ex = c.inp["ex_dev"] or {}
    ev = ex.get("section_evidence") or {}
    tr, dev = ev.get("train") or {}, ev.get("real_dev") or {}
    if not (tr.get("critical", {}).get("n") and tr.get("lookalikes", {}).get("n") and all(r in dev for r in EX_ROLES)):
        return None
    share = lambda k: pc(tr[k]["in_plan"] / tr[k]["n"], 1)  # noqa: E731
    b, lo = dev["bert_best"], dev["lora_best"]
    nb, nl = ex_name(ex, "bert_best"), ex_name(ex, "lora_best")
    inside = lambda x: f"{x['fn'] - x['fn_outside_plan']} of {x['critical'] - x['critical_outside_plan']}"  # noqa: E731
    return [[{"t": "Training: ", "bold": True, "color": D.NAVY},
             {"t": f"{share('critical')} of actions, {share('lookalikes')} of look-alikes in plan sections."}],
            [{"t": "Real dev: ", "bold": True, "color": D.NAVY},
             {"t": f"{nb} misses {b['critical_outside_plan_missed']} of {b['critical_outside_plan']} actions outside plan "
                   f"sections, {inside(b)} inside ({nl}: {lo['critical_outside_plan_missed']} of "
                   f"{lo['critical_outside_plan']}, {inside(lo)})."}]]


def s_interpret(d: FinalDeck, c: Ctx):
    best, wb = c.best(), why_best(c)
    title = f"Why {c.inp.short(best)} wins: {wb[0]}" if wb else "Interpretation: why the best system wins, where all fail"
    s = d.content_slide(title, f"Causes from dev errors (cases: slide {NUM.get('s_examples', '?')}); test errors only counted",
                        SEC["interp"])
    _dry_banner(d, c, s)
    m = c.m(best) if best else None
    top, _, _ = _top_fp_type(c)
    rows = c.inp.main_rows()
    pend = [[d.pend_run("final analysis")]] if c.fa is None else None
    cards = [("WHY THE BEST WINS", [[{"t": wb[1]}]] if wb else pend or [[{"t": "not available"}]])]
    if top and rows:
        rates = [(r.m["fp_by_type"].get(top) or {}).get("rate") for r in rows]
        subs = {}
        for r in rows:
            for k, v in (r.m.get("recall_by_subtype") or {}).items():
                if v.get("n") and v.get("recall") is not None:
                    subs.setdefault(k, []).append(v["recall"])
        hard = min(subs, key=lambda k: sum(subs[k]) / len(subs[k])) if subs else None
        cards.append(("WHERE ALL SYSTEMS FAIL", [[{"t": f"{TYPE_PLURAL[top]}: {_range(rates, lambda x: pc(x))} flagged"
                                                        + (f"; hardest action: {F.SUBTYPE_NAMES.get(hard, hard)} (mean "
                                                           f"recall {f2(sum(subs[hard]) / len(subs[hard]))})." if hard else
                                                           ".")}]]))
    else:
        cards.append(("WHERE ALL SYSTEMS FAIL", pend or [[{"t": "not available"}]]))
    sf, tf = shot_finding(c), real_training_finding(c)
    real = (sf or []) + ([{"t": " "}] if sf and tf else []) + (tf or [])
    cards.append(("REAL NOTES: EXAMPLES, S, D", [real] if real else pend or [[{"t": "not available"}]]))
    if m:
        cc = m.get("note_complete_capture")
        cards.append(("PRACTICAL MEANING", [[{"t": f"{m['fp_per_note']:.1f} false alarms per note to check; every action "
                                                   f"found in {pc(cc)} of notes: a draft to review."}]]))
    else:
        cards.append(("PRACTICAL MEANING", pend or [[{"t": "not available"}]]))
    for i, (k, body) in enumerate(cards):
        y = 1.8 + i * 1.28
        d.rect(s, 0.65, y, 6.55, 1.18, fill=D.PANEL if i % 2 == 0 else D.PANEL_TEAL,
               border=D.BORDER if i % 2 == 0 else D.BORDER_TEAL)
        d.kicker(s, 0.82, y + 0.07, 6.2, k)
        d.text(s, 0.82, y + 0.35, 6.25, 0.8, body, size=12)
    d.figure(s, c.figs.get("recall_by_subtype_key"), 7.45, 1.72, 5.2, 3.05, "recall by CRITICAL subtype (final analysis)")
    d.rect(s, 7.45, 5.1, 5.2, 1.8, fill=D.WHITE, border=D.BORDER)
    sc_ = section_cue(c)
    if sc_:
        d.kicker(s, 7.6, 5.16, 4.9, "LIKELY CAUSE · SECTION CUE")
        paras = sc_
    else:  # before the example file exists: the midterm error analysis (four registered systems, silver labels)
        cats = (c.inp["errors"] or {}).get("categories") or []
        top_cats = sorted([x for x in cats if x.get("kind") == "FP"], key=lambda x: -sum((x.get("count") or {}).values()))[:1]
        top_cats += sorted([x for x in cats if x.get("kind") == "FN"], key=lambda x: -sum((x.get("count") or {}).values()))[:1]
        d.kicker(s, 7.6, 5.16, 4.9, "LIKELY CAUSES · real-dev errors (midterm)")
        paras = ([[{"t": f"{x['name']} ({sum((x.get('count') or {}).values())}): ", "bold": True, "color": D.NAVY},
                   {"t": _short_words(str(x.get("cause", "")).replace("Likely: ", ""), 13)}] for x in top_cats]
                 or [[d.pend_run("error taxonomy")]])
    d.text(s, 7.6, 5.46, 4.95, 1.4, paras, size=12, space_after=4)
    d.say(s, "Why the best system wins and where everyone fails. The decisive difference is in the false alarms; the hardest "
             "look-alikes and action types are the same for all systems, so they reflect the notes more than any one model. "
             "The third card shows the three ways we gave the systems real notes: worked examples in Llama-70B's prompt, "
             "a few panel-labelled dev notes in training (S) and Llama-labelled unlabelled consults (D). The causes come "
             "from reading the dev errors; test errors are only counted.",
          "final_analysis.json (fp_by_type, recall_by_subtype, note_complete_capture; systems llama, llama_realdev_shot; "
          "secondary llama_realdev_shot − llama, bert_S − bert, lora_S − lora, bert_D − bert); "
          "results/final/examples/dev_cases.json → section_evidence (synthetic training sections; real_dev errors of the "
          "final variants by section); without it, results/error_analysis/error_taxonomy.json (midterm, silver labels).")


def _gap(c: Ctx) -> tuple[str, str | None]:
    """Synthetic-test F2 of the midterm models (seed 13; the seeded 60-note sample, as in the midterm results table) vs
    the real-test F2 of the final ensembles; the assumption fails when every real 95% interval lies below the synthetic
    value of the same model."""
    syn, real, below = [], [], []
    for mid, fin in (("bioclinicalbert", "bert"), ("qwen2.5-1.5b_lora", "lora")):
        sp = (c.inp.metrics.get(mid) or {}).get("splits") or {}
        sf = (sp.get("test_id@llm60") or sp.get("test_id") or {}).get("f2")
        m = c.m(fin) or {}
        hi = ((m.get("ci95") or {}).get("f2") or [None, None])[1]
        syn.append(sf)
        real.append(m.get("f2"))
        below.append(None if sf is None or hi is None else hi < sf)
    if None in syn + real:
        return d_missing("synthetic or real F2"), None
    ev = f"F2 {_range(syn)} synthetic vs {_range(real)} real (BERT, LoRA)"
    return ev, ("wrong" if all(below) else "holds" if not any(below) else "partly")


def d_missing(what: str) -> str:
    return f"PENDING: {what}"


SEC_VERDICT = {"a_better": "helped", "b_better": "hurt", "no_significant_difference": "no detected gain"}


def _sec_evidence(c: Ctx, pairs: list[tuple[str, str, str]], lead: str = "") -> tuple[str, str] | None:
    """('vs v1: BERT +0.05 [−0.02, +0.11]; LoRA …', verdict) of exploratory comparisons A − B (95%); the verdict is the
    pairs' common direction (all agree → that word, else 'mixed')."""
    recs = [(n, c.sec(a, b)) for n, a, b in pairs]
    recs = [(n, r) for n, r in recs if r]
    if not recs:
        return None
    txt = lead + "; ".join(f"{n + ' ' if n else ''}{sg(r['result']['delta']['f2']['value'])} "
                           f"{ci(r['result']['delta']['f2'].get('ci95'), True)}" for n, r in recs)
    dirs = {r["direction"] for _, r in recs}
    return txt, (SEC_VERDICT.get(dirs.pop(), "—") if len(dirs) == 1 else "mixed")


def s_hypotheses(d: FinalDeck, c: Ctx):
    ps = {k: c.prim(k) for k in ("P1", "P2", "P3")}
    k_sup = sum(1 for p in ps.values() if p and p["decision"] == "a_better")
    rows = [["Hypothesis or assumption", f"Evidence (ΔF2; ★ {c.lvl()} intervals)", "Verdict"]]
    for pid, p in ps.items():
        if p:
            dl = c.delta(p)
            rows.append([f"{pid.replace('P', '★')}  {HYPOTHESIS[pid]}", f"{sg(dl['value'])} {ci(dl['ci'], True)}",
                         verdict(p)])
        elif c.fa is None:
            rows.append([f"{pid.replace('P', '★')}  {HYPOTHESIS[pid]}", d.pend("final analysis"), "…"])
        else:
            rows.append([f"{pid.replace('P', '★')}  {HYPOTHESIS[pid]}", "not available in the final analysis", "—"])
    ev, vd = _gap(c)
    rows.append(["Synthetic test scores predict real performance", ev, vd or "…"])  # vd: holds / partly / wrong
    v2 = c.inp.v2_verdict()
    pil = c.inp.v2_pilots()
    if v2:
        miss = ", ".join(V2_WORD.get(x, x) for x in v2["failed"])
        rows.append(["Notes can be made real-like (v2)",
                     (f"{plural(len(pil), 'pilot')}: " if pil else "") + f"{v2['met']} of {v2['of']}"
                     + (f"; {miss} missed" + (" twice" if len(pil) == 2 else "") if miss else ""),
                     "held" if v2["result"] == "accepted" else "not met"])
    else:
        rows.append(["Notes can be made real-like (v2)", d.pend("data-v2 decision"), "…"])
    vc = c.inp.variant_choice()
    if vc:
        tuned = [v.get("chosen") for v in vc.values() if str(v.get("chosen")).endswith("_T2")]
        rows.append(["Targeting in-hospital look-alikes helps (T2)", f"dev PR-AUC chose {variant_tags(c)}",
                     "helped (dev)" if tuned else "no gain on dev"])
    else:
        rows.append(["Targeting in-hospital look-alikes helps (T2)", d.pend("variant choice"), "…"])
    for label, pairs, extra, lead in (
            ("A few panel-labelled real notes help (S)", [("BERT", "bert_S", "bert"), ("LoRA", "lora_S", "lora")], None,
             "vs v1: "),
            ("LLM labels on unlabelled real notes help (D)", [("vs BERT v1", "bert_D", "bert"),
                                                              ("LoRA-D vs LoRA v1", "lora_D", "lora")],
             ("vs teacher", "bert_D", "llama"), ""),
            ("Real worked examples help prompted Llama", [("", "llama_realdev_shot", "llama")], None, "")):
        e = _sec_evidence(c, pairs, lead)
        if e:
            txt, v = e
            t = c.sec(extra[1], extra[2]) if extra else None
            if t:
                txt += f"; {extra[0]} {sg(t['result']['delta']['f2']['value'])}"
            rows.append([label, txt, v])
        else:
            rows.append([label, d.pend("final analysis") if c.fa is None else "not run", "…" if c.fa is None else "—"])
    good, bad = {"supported", "held", "helped", "helped (dev)", "holds"}, {"contradicted", "wrong", "hurt", "not met"}
    for r in rows[1:]:
        v = r[2]
        r[2] = {"t": v, "bold": True, "color": GOOD if v in good else (BAD if v in bad else D.SLATE)}
    n_wrong = sum(1 for r in rows[1:] if isinstance(r[2], dict) and r[2]["t"] in bad and not r[0].startswith("★"))
    title = (f"{k_sup} of 3 registered hypotheses supported" + (f"; {plural(n_wrong, 'assumption')} failed" if n_wrong
                                                                     else "")
             if any(ps.values()) else "Hypotheses and assumptions: what held, what did not")
    s = d.content_slide(title, "★ registered hypotheses; the rest are design assumptions (95% intervals)", SEC["interp"])
    _dry_banner(d, c, s)
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[4.55, 5.6, 1.85], font=12, row_h=0.47, header_h=0.36, bold_first_col=True,
            highlight_rows=(1, 2, 3))
    d.say(s, "Each hypothesis and design assumption with its evidence and verdict, negative results included. The three "
             "starred rows are the registered primaries; the others are exploratory checks of the assumptions behind the "
             "data and the training: whether synthetic scores carry over, whether the notes could be made more real-like, "
             "and whether real data helps, as training data or as worked examples.",
          "final_analysis.json (primary; secondary bert_S/lora_S vs v1, bert_D vs BERT v1 and vs Llama, llama_realdev_shot "
          "pairs); results/final/variant_choice.json; "
          "results/metrics/{bioclinicalbert,qwen2.5-1.5b_lora}.json (synthetic test F2, midterm models); "
          "data/synthetic/v2/acceptance.json (decision, pilot_history).")


# ------------------------------------------------------------------------------------------------ 6 · conclusion
def s_conclusion(d: FinalDeck, c: Ctx):
    ans = rq_answer(c)
    s = d.content_slide(ans[0] if ans else "Conclusion and specific future work", "The answer, its limits, next steps",
                        SEC["concl"])
    p3 = c.prim("P3")
    best = c.best()
    bt = c.best_trained()
    found = [ans[1] if ans else d.pend("final analysis")]
    if p3:
        eff = {"a_better": "they help", "b_better": "they hurt", "no_significant_difference": "no detected effect"}
        found.append(f"Look-alikes in training: {eff[p3['decision']]} (ΔF2 {sg(c.delta(p3)['value'])}).")
    if best and c.m(best):
        found.append(f"Best: {c.inp.short(best)}, F2 {f2(c.f2_of(best))}, {c.m(best)['fp_per_note']:.1f} false alarms "
                     "per note.")
    ev, vd = _gap(c)
    if vd == "wrong":
        found.append(f"Synthetic scores overstate real ones ({ev.split(' (')[0]}).")
    fpn = (c.m(bt) or {}).get("fp_per_note") if bt else None
    v2 = c.inp.v2_verdict()
    th5 = _v2_thr("C5", ((c.inp["v2"] or {}).get("thresholds") or {}).get("C5"))
    limits = ["Reference labels: five roles of one LLM, not humans.",
              f"{c.n_test()} test notes, used twice (disclosed): wide intervals.",
              "MTSamples: curated samples, not a hospital sample."]
    if v2 and v2["result"] == "rejected":
        limits.append("Training data stays v1, with its timing-cue shortcut.")
        limits.append(("Do differently: ", "pilot-test realism before generating the corpus."))
    cols = [("WHAT WE FOUND", found, D.PANEL, D.BORDER),
            ("LIMITATIONS · LESSON", limits, D.WHITE, D.BORDER),
            ("FUTURE WORK (SPECIFIC)", ["Human labels on disputed test statements → the panel's error rate.",
                                        "Trained high-recall filter + LLM verifier on its "
                                        + (f"{fpn:.1f} flags per note." if fpn is not None else "flags."),
                                        f"Restyle synthetic plans from real consults; keep if realism (C5) gains ≥ {th5}.",
                                        "MIMIC-IV notes with real letters for Stage 2."], D.PANEL_TEAL, D.BORDER_TEAL)]
    for i, (k, items, fill, border) in enumerate(cols):
        x = 0.65 + i * 4.06
        d.rect(s, x, 1.8, 3.9, 5.05, fill=fill, border=border)
        d.kicker(s, x + 0.17, 1.88, 3.6, k)
        d.bullets(s, x + 0.17, 2.2, 3.6, 4.6, items, size=12.5, gap=6)
    d.say(s, "Our answer to the research question, the main limitations, and four concrete next steps. The most important "
             "limitation is that the reference labels come from AI judges; the first next step is to measure their error "
             "with human labels on the statements they disputed. With hindsight, we would test the realism of the "
             "synthetic text on a pilot before generating the whole corpus.",
          "final_analysis.json; data/synthetic/v2/acceptance.json; README; docs/research_protocol_v2_1.md §4.6.")


# ---------------------------------------------------------------------------------------------------------- backups
KIND_SHORT = {"ensemble": "3-seed ensemble", "scored": "single model", "pred_only": "prompted", "crossfit": "2-fold cross-fit"}


def short_reason(reason) -> str:
    """Why a system or comparison is unavailable, in a few words (the full reason is in final_analysis.json)."""
    r = str(reason or "").lower()
    if "not found" in r:
        return "not run (no predictions)"
    if "not configured" in r:
        return "not configured"
    if "same system" in r:
        return "same system (v1 chosen)"
    return "not available: " + _short_words(str(reason or "—"), 7)


def _pages(rows: list, n: int) -> list[list]:
    return [rows[i:i + n] for i in range(0, len(rows), n)] or [[]]


def _bk_title(base: str, k: int, n: int) -> str:
    return base + (f" ({k}/{n})" if n > 1 else "")


def s_bk_systems(d: FinalDeck, c: Ctx):
    head = ["System", "Kind", "F2 [95% CI]", "Recall", "Precision", "FP / note", "PR-AUC", "All found", "Threshold"]
    body = []
    for n in c.inp.systems():
        s_ = ((c.fa or {}).get("systems") or {}).get(n) or {}
        m = c.m(n)
        if not m:
            body.append([c.inp.label(n), KIND_SHORT.get(s_.get("kind"), s_.get("kind") or "—"),
                         {"t": short_reason(s_.get("reason")), "color": D.SLATE}, "", "", "", "", "", ""])
            continue
        th = (s_.get("thresholds") or {})
        thr = th.get("real_test_applied") if th.get("real_test_applied") is not None else th.get("real_dev")
        body.append([c.inp.label(n), KIND_SHORT.get(s_.get("kind"), s_.get("kind")),
                     f"{f2(m['f2'])} {ci((m.get('ci95') or {}).get('f2'))}", f2(m["recall"]), f2(m["precision"]),
                     f"{m['fp_per_note']:.1f}" if m.get("fp_per_note") is not None else "—", f2(c.inp.pr_auc(n)),
                     pc(m.get("note_complete_capture")), f2(thr, 3) if thr is not None else "answers"])
    pages = _pages(body, 13)
    for k, page in enumerate(pages, 1):
        s = d.content_slide(_bk_title("Backup — every system on the real test notes", k, len(pages)),
                            "AI-panel labels · trained: real-dev max-F2 threshold; prompted: answers · all found = notes "
                            "with every CRITICAL flagged", SEC["backup"])
        if c.fa is None:
            d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "final analysis (results/final/final_analysis.json)")
        else:
            d.table(s, 0.65, 1.8, 12.0, [head] + page, col_w=[3.3, 1.45, 1.75, 0.8, 0.95, 0.9, 0.85, 0.95, 1.05], font=10.5,
                    row_h=0.36, header_h=0.36, bold_first_col=True)
        d.say(s, "Every system of the final analysis on the test notes. Each row has its F2 interval, false alarms per note, "
                 "threshold-free PR-AUC and the share of notes in which every action was found; the threshold column shows "
                 "the dev-chosen cut-off or 'answers' for prompted LLMs.",
              "final_analysis.json → systems; tables/systems.csv.")


def _cmp_cells(r: dict, key: str) -> list:
    dl = r["result"]["delta"]
    return [f"{sg(dl[m]['value'])} {ci(dl[m].get(key) or dl[m]['ci95'], True)}" for m in ("f2", "recall", "precision")]


def s_bk_comparisons(d: FinalDeck, c: Ctx):
    head = ["A − B", "Level", "ΔF2", "Δ recall", "Δ precision", "Result"]
    body = []
    for p in c.inp.primaries():
        lab = f"★{p.get('id', '')[1:]} {c.inp.short(p['a']) if p.get('a') else '—'} − {c.inp.short(p['b']) if p.get('b') else '—'}"
        if p.get("available"):
            body.append([{"t": lab, "bold": True}, f"{100 * p['level']:.2f}%"] + _cmp_cells(p, "ci_primary")
                        + [{"t": DECISION_WORD[p["decision"]], "color": DEC_COL[p["decision"]], "bold": True}])
        else:
            body.append([{"t": lab, "bold": True}, "—", {"t": short_reason(p.get("reason")), "color": D.SLATE}, "", "", ""])
    for r in (c.fa or {}).get("secondary") or []:
        lab = f"{c.inp.short(r['a'])} − {c.inp.short(r['b'])}"
        if r.get("available"):
            body.append([lab, "95%"] + _cmp_cells(r, "ci95")
                        + [{"t": DECISION_WORD[r["direction"]], "color": DEC_COL[r["direction"]]}])
        else:
            body.append([lab, "—", {"t": short_reason(r.get("reason")), "color": D.SLATE}, "", "", ""])
    pages = _pages(body, 13)
    for k, page in enumerate(pages, 1):
        s = d.content_slide(_bk_title("Backup — every paired comparison", k, len(pages)),
                            f"Note-level paired bootstrap · ★ registered primaries ({c.lvl()}) · others exploratory (95%) "
                            "· interval with 0 = no difference detected", SEC["backup"])
        if c.fa is None:
            d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "final analysis (primary and secondary comparisons)")
        else:
            d.table(s, 0.65, 1.8, 12.0, [head] + page, col_w=[3.5, 0.85, 1.95, 1.95, 1.95, 1.8], font=10.5, row_h=0.34,
                    header_h=0.34)
        d.say(s, "All paired comparisons, the three registered primaries first. Only the primaries are confirmatory; the "
                 "other rows are exploratory and use 95% intervals.",
              "final_analysis.json → primary, secondary; tables/primary.csv, tables/secondary.csv.")


def s_bk_sensitivity(d: FinalDeck, c: Ctx):
    sens = (c.fa or {}).get("sensitivity") or {}
    head = ["Analysis", "Statements · critical", "★1 ΔF2", "★2 ΔF2", "★3 ΔF2"]
    rows = [head]

    def cell(recs, pid):
        q = next((x for x in recs or [] if x.get("id") == pid and x.get("available")), None)
        if not q:
            return {"t": "n/a", "color": D.SLATE}
        dl = c.delta(q, q.get("metric", "f2"))
        return {"t": f"{DEC_SYM[q['decision']]} {sg(dl['value'])} {ci(dl['ci'], True)}", "color": DEC_COL[q["decision"]]}

    main = [p for p in c.inp.primaries()]
    n_main = (main[0].get("result") or {}) if main and main[0].get("result") else {}
    rows.append([{"t": "Main: AI-panel labels", "bold": True}, f"{n_main.get('n_statements', '—'):,} · {n_main.get('n_critical', '—')}"
                 if n_main else "—"] + [cell(main, pid) for pid in ("P1", "P2", "P3")])
    names = {"silver": "Midterm silver labels", "panel_r0maj": "Panel round-0 majority (no deliberation)"}
    for k, rec in (sens.get("label_sets") or {}).items():
        for var, lab in (("thresholds_rechosen", "thresholds re-chosen"), ("thresholds_fixed", "main thresholds")):
            rows.append([f"{names.get(k, k)}, {lab}", "all"] + [cell(rec.get(var), pid) for pid in ("P1", "P2", "P3")])
    u = sens.get("unanimous_r0") or {}
    if u:
        rows.append(["Only statements unanimous in round 0", f"{u.get('n_statements', '—'):,} · {u.get('n_critical', '—')}"
                     if u.get("available") else "—"] + [cell(u.get("primaries"), pid) for pid in ("P1", "P2", "P3")])
    d25 = (sens.get("d25_subsets") or {}).get("subsets") or {}
    for k, rec in d25.items():
        rows.append([f"D25: {k.replace('_', ' ')}" + (" (recall)" if rec.get("metric") == "recall" else ""),
                     f"{rec.get('n_statements', 0):,} · {rec.get('n_critical', 0)}"]
                    + [cell(rec.get("primaries"), pid) for pid in ("P1", "P2", "P3")])
    s = d.content_slide("Backup — sensitivity analyses of the three primaries",
                        f"Registered (protocol v2.1 §14, D25) · {c.lvl()} intervals · ▲ A better · ▼ B better · ○ no "
                        "difference · never change a decision", SEC["backup"])
    if c.fa is None:
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "final analysis (sensitivity block)")
    else:
        d.table(s, 0.65, 1.8, 12.0, rows, col_w=[3.9, 1.6, 2.15, 2.15, 2.2], font=10.5, row_h=0.36, header_h=0.36)
    d.say(s, "The three primaries re-run with other label sources and on registered subsets. They are reported next to "
             "the primaries and never override them.", "final_analysis.json → sensitivity; tables/sensitivity.csv.")


def s_bk_subtypes(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — recall per action type and false-alarm rate per look-alike",
                        "Real test notes, AI-panel labels · left: recall by CRITICAL subtype · right: share of each "
                        "non-critical type flagged CRITICAL", SEC["backup"])
    d.figure(s, c.figs.get("recall_by_subtype"), 0.65, 1.8, 6.1, 3.58, "recall by subtype (final analysis)")
    rows = [["System"] + [F.TYPE_NAMES[t] for t in F.LOOKALIKES]]
    for r in c.inp.main_rows():
        rows.append([r.short] + [pc((r.m.get("fp_by_type", {}).get(t) or {}).get("rate"), 1) for t in F.LOOKALIKES])
    if len(rows) > 1:
        d.table(s, 6.95, 1.8, 5.7, rows, col_w=[1.7, 0.9, 0.85, 0.8, 0.8, 0.65], font=10.5, row_h=0.34, header_h=0.5,
                bold_first_col=True)
    else:
        d.pending_box(s, 6.95, 1.8, 5.7, 3.6, "false-alarm rates by type (final analysis)")
    d.say(s, "Per-class detail: which kinds of recommendations each system misses, and how often each look-alike type is "
             "wrongly flagged. Small subtypes have wide intervals, so read the pattern rather than single cells.",
          "final_analysis.json → recall_by_subtype, fp_by_type (rate, Wilson 95% CI in the file).")


def s_bk_examples(d: FinalDeck, c: Ctx):
    syn, dev = c.inp["ex_syn"], c.inp["ex_dev"]
    if examples_problems(syn, dev):
        s = d.content_slide("Backup — concrete examples in full", "The example note and the real-dev failure cases",
                            SEC["backup"])
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "concrete examples (python -m consulttrace.report.final_examples)")
        d.say(s, "The full example note and every real-dev failure case. They are filled in from the example files.",
              "results/final/examples/")
        return
    names = {r: ex_name(syn, r) for r in EX_ROLES}
    thr = {r: syn["systems"][r]["threshold_real_dev"] for r in EX_ROLES}
    note = syn["note"]
    s = d.content_slide("Backup — the example note through the final systems",
                        f"{note['note_id']}: {note.get('archetype_title') or note.get('specialty')} · every planted item: "
                        "scenario → sentence → score", SEC["backup"])
    rows = [["Item", "Planted label", "Scenario item (fixed first)", "Sentence in the note = model input",
             f"{names['bert_best']} ≥ {thr['bert_best']:.2f}", f"{names['lora_best']} ≥ {thr['lora_best']:.2f}"]]
    seen = set()
    for x in syn["statements"]:
        if x.get("item_id") in seen and not x.get("main"):
            continue
        seen.add(x.get("item_id"))
        rows.append([f"{x.get('item_id') or '—'} · {_section_text(x.get('section'))}", {"t": _label_text(x["label"], x.get("subtype")),
                     "color": D.CHIP_TEXT.get(x["label"], D.LABEL_COLORS.get(x["label"], D.DARK)), "bold": True},
                     x.get("scenario_content") or "—", x["text"]]
                    + [{"t": f"{x['decisions'][r]['score']:.2f} {'✓' if x['decisions'][r]['correct'] else '✗'}",
                        "color": GOOD if x["decisions"][r]["correct"] else BAD, "bold": True} for r in EX_ROLES])
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[1.15, 1.75, 3.05, 4.05, 1.0, 1.0], font=10.5, row_h=0.42, header_h=0.36,
            align=["l", "l", "l", "l", "c", "c"])
    sm = syn.get("note_summary") or {}
    parts = []
    for r in EX_ROLES:
        x = sm.get(r)
        if x:
            fa = ", ".join(f"{_label_text(f['label']).lower()} ({f.get('item_id') or '#' + f['statement_id'].split('#')[-1]})"
                           for f in x["false_alarms"]) or "none"
            parts.append(f"{names[r]} flags {x['tp'] + x['fp']} ({x['tp']} of {x['n_critical']} actions; false alarms: {fa})")
    d.text(s, 0.65, 6.5, 12.0, 0.45, [[{"t": f"Whole note ({note.get('n_statements', '?')} statements): ", "bold": True,
                                         "color": D.NAVY}, {"t": "; ".join(parts) + "."}]], size=10.5)
    d.say(s, "The whole example note: every item the sampler planted, the sentence the LLM wrote from it, and both final "
             "systems' scores. The summary line counts every statement of the note, planted or not.",
          "results/final/examples/syn_example.json (data/synthetic/v1/scenarios.jsonl, "
          "data/processed/synthetic_statements.jsonl, synthetic dev predictions of the final variants).")
    # the real-dev failure cases, in full
    s = d.content_slide("Backup — failure cases on real dev notes, in full",
                        "Final systems at their real-dev thresholds · rank among the real dev statements by score · "
                        "MTSamples text paraphrased", SEC["backup"])
    rows = [["Statement", "Error · AI-panel label", "Paraphrase (not the note's words)", f"{names['bert_best']} (rank)",
             f"{names['lora_best']} (rank)", "Likely cause (a hypothesis)"]]
    for x in dev["cases"]:
        rows.append([f"{x['statement_id']}\n{_section_text(x.get('section'))}",
                     {"t": f"{ERROR_WORD.get(x['error'], x['error']).lower()}\n{_label_text(x['panel_label'], x.get('panel_subtype'))}",
                      "color": BAD, "bold": True},
                     {"t": x["paraphrase"], "color": D.NAVY}]
                    + [f"{x['decisions'][r]['score']:.2f} ({x['decisions'][r].get('rank', '—')})" for r in EX_ROLES]
                    + [x.get("cause_full") or x["cause"]])
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[1.45, 1.85, 2.9, 1.05, 1.05, 3.7], font=10.5, row_h=1.05, header_h=0.36,
            align=["l", "l", "l", "c", "c", "l"])
    tot = dev.get("dev_totals") or {}
    lines = []
    for x in dev["cases"]:
        k = x.get("contrast")
        if k:
            lines.append([{"t": "Contrast: ", "bold": True, "color": D.NAVY},
                          {"t": f"{k['statement_id']} ({_section_text(k.get('section'))}, "
                                f"{_label_text(k['panel_label'], k.get('panel_subtype'))}): " + ", ".join(
                                    f"{names[r]} {k['decisions'][r]['score']:.3f} "
                                    f"({'flagged' if k['decisions'][r]['flagged'] else 'not flagged'} at "
                                    f"{dev['systems'][r]['threshold_real_dev']:.3f})" for r in EX_ROLES) + "."}])
        e = x.get("training_evidence")
        if e and e.get("n"):
            lines.append([{"t": "Training data: ", "bold": True, "color": D.NAVY},
                          {"t": f"{e['in_plan_sections']} of the {e['n']:,} synthetic training "
                                f"{F.SUBTYPE_NAMES.get(x.get('panel_subtype'), 'CRITICAL')} items ({pc(e['share_in_plan_sections'])}) "
                                f"sit in a plan-type section; {e['with_word']} {'contains' if e['with_word'] == 1 else 'contain'} "
                                f"'{e['word']}'."}])
    if tot:
        lines.append([{"t": "All real dev errors: ", "bold": True, "color": D.NAVY},
                      {"t": "; ".join(f"{names[r]} {t['fp']} false alarms ({t['fp_by_type'].get('INPATIENT_PLAN', 0)} "
                                      f"in-hospital plans), {t['fn']} of {t['n_critical']} CRITICAL missed"
                                      for r, t in ((r, tot.get(r)) for r in EX_ROLES) if t) + "."}])
    d.text(s, 0.65, 2.2 + 1.05 * len(dev["cases"]), 12.0, 6.95 - 2.2 - 1.05 * len(dev["cases"]), lines, size=10.5,
           space_after=3)
    d.source_line(s, SOURCE_PARAPHRASE)
    d.say(s, "Every real-dev failure case we describe, with both scores, the rank of each score among all real dev "
             "statements and the likely cause in full. The lines below give the evidence behind the causes and the size "
             "of each error type, so the cases can be read against the totals.",
          "results/final/examples/dev_cases.json (" + str(dev.get("verbatim_check") or "") + ").")


def s_bk_panel(d: FinalDeck, c: Ctx):
    ph = [(p, c.panel(p)) for p in ("syn", "dev", "test")]
    s = d.content_slide("Backup — AI panel statistics per phase",
                        "Reference: labels known by construction (synthetic) or the midterm silver labels (real) · "
                        "text-free statistics (panel.stats)", SEC["backup"])
    if not any(x for _, x in ph):
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "panel statistics (python -m consulttrace.panel.stats --phase syn|dev|test)")
        d.say(s, "Panel statistics per phase: agreement in round 0, how disputes were resolved, and agreement with the "
                 "reference labels. They are filled in once each panel phase is finalized.", "panel stats.json files")
        return

    def g(x, *path, fmt=f2):
        for k in path:
            x = (x or {}).get(k) if isinstance(x, dict) else None
        return fmt(x) if x is not None else "—"

    def src(x, key):
        return f"{((x or {}).get('resolution') or {}).get('by_source', {}).get(key, 0):,}" if x else "—"

    def k3(v):
        return f2(v, 3)

    rows = [["", "Synthetic (validation)", "Real dev", "Real test"],
            ["Statements · notes"] + [f"{x['n_statements']:,} · {x['n_notes']}" if x else "—" for _, x in ph],
            ["Fleiss κ, round 0 (6 types / binary)"] + [f"{g(x, 'round0', 'fleiss_kappa_6way', fmt=k3)} / "
                                                        f"{g(x, 'round0', 'fleiss_kappa_binary', fmt=k3)}" if x else "—"
                                                        for _, x in ph],
            ["Unanimous in round 0 (6 types / binary)"] + [f"{g(x, 'round0', 'unanimous_6way', 'rate', fmt=pc)} / "
                                                           f"{g(x, 'round0', 'unanimous_binary', 'rate', fmt=pc)}" if x else "—"
                                                           for _, x in ph],
            ["Mean pairwise Cohen κ (6 types)"] + [g(x, "pairwise_round0", "mean_kappa_6way", fmt=k3) for _, x in ph],
            ["Decided: consensus rounds 1 / 2 / 3"] + [f"{src(x, 'panel:consensus_r1')} / {src(x, 'panel:consensus_r2')} / "
                                                       f"{src(x, 'panel:consensus_r3')}" for _, x in ph],
            ["Decided: majority / tie-break"] + [f"{src(x, 'panel:majority')} / {src(x, 'panel:majority_tiebreak')}"
                                                 for _, x in ph],
            ["Final label ≠ round-0 majority (of which CRITICAL ↔ not)"] + [
                f"{g(x, 'deliberation', 'changed_by_deliberation', fmt=str)} ({g(x, 'deliberation', 'binary_changed', fmt=str)})"
                if x else "—" for _, x in ph],
            ["… won by a round-0 minority / by a label absent in round 0"] + [
                f"{g(x, 'deliberation', 'minority_view_won', fmt=str)} / "
                f"{g(x, 'deliberation', 'label_absent_in_round0', fmt=str)}" if x else "—" for _, x in ph],
            ["Final vs reference: CRITICAL recall / precision"] + [
                f"{g(x, 'reference', 'final', 'critical', 'recall')} / {g(x, 'reference', 'final', 'critical', 'precision')}"
                if x else "—" for _, x in ph],
            ["Final vs reference: κ (6 types / binary)"] + [
                f"{g(x, 'reference', 'final', 'kappa_6way')} / {g(x, 'reference', 'final', 'kappa_binary')}" if x else "—"
                for _, x in ph],
            ["Round-0 majority vs reference: recall / precision"] + [
                f"{g(x, 'reference', 'r0_majority', 'critical', 'recall')} / "
                f"{g(x, 'reference', 'r0_majority', 'critical', 'precision')}" if x else "—" for _, x in ph]]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[4.9, 2.4, 2.35, 2.35], font=11, row_h=0.38, header_h=0.36, bold_first_col=True)
    d.text(s, 0.65, 6.45, 12.0, 0.5, "Brackets and slashes as in the row names (fields of panel.stats: changed_by_deliberation, "
                                     "binary_changed, minority_view_won, label_absent_in_round0). Reference for real notes = "
                                     "midterm silver labels (two runs of one LLM + adjudicator): agreement is not accuracy.",
           size=10.5, color=D.SLATE)
    d.say(s, "Agreement and resolution statistics of the panel in each phase, and its agreement with the reference labels. "
             "For real notes the reference is the midterm silver labels, so agreement is consistency, not accuracy.",
          "data/synthetic/panel_validation/final/stats.json, data/real/panel/{dev,test}/final/stats.json (panel.stats).")


def s_bk_judges(d: FinalDeck, c: Ctx):
    syn, dev, test = c.panel("syn"), c.panel("dev"), c.panel("test")
    s = d.content_slide("Backup — the five judges: agreement and changes of mind",
                        "Round-0 labels of each judge · κ with the panel's final label · label changes during deliberation "
                        "(and how many moved to the final label)", SEC["backup"])
    if not (syn or dev or test):
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "panel statistics (per-judge rows)")
        d.say(s, "How each of the five roles voted and how often it changed its mind. The numbers appear once the panel "
                 "phases are finalized.", "panel stats.json")
        return
    head = ["Judge", "Syn.: recall / precision vs known", "Syn. κ vs final", "Dev κ vs final", "Test κ vs final",
            "Changes → to final (all phases)"]
    rows = [head]
    for j in F.JUDGES:
        def k_(x):
            return f2(((x or {}).get("judges_vs_final") or {}).get(j, {}).get("kappa_6way")) if x else "—"
        jr = (((syn or {}).get("reference") or {}).get("judges_round0") or {}).get(j)
        ch = sum(((x or {}).get("deliberation") or {}).get("per_judge", {}).get(j, {}).get("label_changes", 0)
                 for x in (syn, dev, test))
        tf = sum(((x or {}).get("deliberation") or {}).get("per_judge", {}).get(j, {}).get("changes_to_final_label", 0)
                 for x in (syn, dev, test))
        rows.append([F.ROLE_TITLES[j], f"{f2(jr['critical']['recall'])} / {f2(jr['critical']['precision'])}" if jr else "—",
                     k_(syn), k_(dev), k_(test), f"{ch} → {tf}"])
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[2.7, 2.7, 1.5, 1.5, 1.5, 2.1], font=11, row_h=0.5, header_h=0.5,
            bold_first_col=True)
    d.text(s, 0.65, 5.4, 12.0, 1.4, "All five judges are the same base model with different role prompts: their errors are "
                                    "correlated, so agreement overstates reliability; the persona may change the reasoning "
                                    "less than intended (docs/panel_protocol.md §12).", size=11.5, color=D.SLATE)
    d.say(s, "How each role voted and how often it changed its mind during deliberation. All five share one base model, "
             "so high agreement does not prove independent judgement.",
          "panel stats.json → judges_vs_final, reference.judges_round0, deliberation.per_judge.")


def _pair_rows(c: Ctx, pairs: list[tuple[str, str, str]]) -> list[list]:
    """Table rows [A − B, F2 of A, F2 of B, ΔF2 [CI], level, result] of registered comparisons (primary 3 at its
    Bonferroni level, the rest 95%); a pair the final analysis could not compute says why."""
    ch = c.inp.p3_choice()
    rows = [["A − B", "F2 of A", "F2 of B", "ΔF2 [CI]", "Level", "Result"]]
    for tag, a, b in pairs:
        rec = c.inp.secondary(a, b)
        p3 = next((p for p in c.inp.primaries() if p.get("a") == a and p.get("b") == b), None)
        r = p3 or rec
        name = (tag + " " if tag else "") + ("★3 " if p3 else "") + f"{c.inp.short(a)} − {c.inp.short(b)}"
        if r and r.get("available"):
            dl = r["result"]["delta"]["f2"]
            dec = r.get("decision") or r.get("direction")
            rows.append([name, f2(c.f2_of(a)), f2(c.f2_of(b)), f"{sg(dl['value'])} {ci(dl.get('ci_primary') or dl['ci95'], True)}",
                         c.lvl() if p3 else "95%", {"t": DECISION_WORD[dec], "color": DEC_COL[dec]}])
        else:
            if c.m(a) and c.m(b):
                why = "not compared" + (f" (★3 model: {ch.get('chosen')})" if "lookalikes" in a and ch.get("chosen") else "")
            else:
                why = "not run" if c.fa is not None else "pending"
            rows.append([name, f2(c.f2_of(a)), f2(c.f2_of(b)), {"t": why, "color": D.SLATE}, "—", "—"])
    return rows


def s_bk_ablations(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — ablations: look-alikes (L) and relabelling (R)",
                        "Seed ensembles · test F2 at the real-dev threshold · ★3 on the model whose with-arm has the "
                        "higher dev PR-AUC · others 95%", SEC["backup"])
    if c.fa is None:
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "final analysis (L and R systems)")
        d.say(s, "The look-alike and relabelling ablations. They are filled in by the final analysis.", "final_analysis.json")
        return
    ch = (c.fa.get("primary_3_model_choice") or {})
    pairs = [("", "lora_lookalikes_with", "lora_lookalikes_without"), ("", "bert_lookalikes_with", "bert_lookalikes_without"),
             ("", "bert_R1", "bert_R2"), ("", "bert_R1", "bert_R0"), ("", "lora_R1", "lora_R2"), ("", "lora_R1", "lora_R0")]
    d.table(s, 0.65, 1.8, 12.0, _pair_rows(c, pairs), col_w=[4.4, 1.0, 1.0, 2.6, 1.0, 2.0], font=11, row_h=0.4,
            header_h=0.36)
    cand = ch.get("candidates") or {}
    d.text(s, 0.65, 4.95, 12.0, 0.9, "★3 model choice (real-dev PR-AUC of the with-look-alikes arm): " + ", ".join(
        f"{'LoRA' if k == 'lora' else 'BERT'} {f2(v.get('pr_auc_real_dev'))}" for k, v in cand.items())
        + f" → {ch.get('chosen', '—')}. L arms: same size, positives and iterations; R: without the A1-relabelled positives "
          "(R1) or as many random positives (R2); R0 = the v1 models.", size=11, color=D.SLATE)
    d.say(s, "The matched look-alike arms and the relabelling ablation. Only the starred row is registered as a primary; the "
             "rest are exploratory.",
          "final_analysis.json → primary P3, secondary pairs, primary_3_model_choice.")


def s_bk_realdata(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — real data: worked examples, cross-fit (S), distillation (D)",
                        "Three ways to use real notes · exploratory, 95% intervals · test F2 · the 80 annotated notes enter "
                        "training only in S (cross-fitted dev notes)", SEC["backup"])
    pairs = [("Examples:", "llama_realdev_shot", "llama"), ("Examples:", "bert", "llama_realdev_shot"),
             ("Examples:", "lora", "llama_realdev_shot"), ("S:", "bert_S", "bert"), ("S:", "lora_S", "lora"),
             ("S:", "bert_S", "llama"), ("S:", "lora_S", "llama"), ("D:", "bert_D", "bert"), ("D:", "bert_D", "llama"),
             ("D:", "bert_D", "bert_S"), ("D:", "lora_D", "lora"), ("D:", "lora_D", "llama")]
    if c.fa is None:
        d.pending_box(s, 0.65, 1.85, 12.0, 3.6, "final analysis (worked-example, S and D comparisons)")
    else:
        d.table(s, 0.65, 1.8, 12.0, _pair_rows(c, pairs), col_w=[4.6, 0.95, 0.95, 2.55, 0.85, 2.1], font=10.5, row_h=0.31,
                header_h=0.32)
    pool, teach = c.inp["pool"] or {}, c.inp["teacher"]
    pc_ = pool.get("counts") or {}
    jac, th = c.near_dup()
    tline = ([{"t": f"labelled {pc(teach.get('positive_rate'), 1)} of {teach.get('statements', 0):,} statements CRITICAL"
                    + (f" ({plural(len(teach.get('notes_dropped') or []), 'note')} without a usable reply dropped)"
                       if teach.get("notes_dropped") else "") + "."}] if teach else
             [d.pend_run("teacher summary (data/real/distill/teacher_summary.json)"), {"t": "."}])
    d.text(s, 0.65, 5.92, 12.0, 1.0, [
        [{"t": "D pool: ", "bold": True, "color": D.NAVY},
         {"t": f"{c.v(pc_.get('kept_notes'), 'D pool manifest')} unlabelled in-scope MTSamples consults outside the 80 "
               f"annotated notes, {c.v(pc_.get('statements'), 'D pool manifest')} statements"
               + (f"; max 5-gram Jaccard to an annotated note {f2(jac)} (cut-off {f2(th, 1)})" if jac is not None and th
                  else "") + ". "},
         {"t": "Teacher ", "bold": True, "color": D.NAVY}, {"t": "(Llama-3.3-70B zero-shot, registered prompt): "}] + tline,
        [{"t": "S: ", "bold": True, "color": D.NAVY},
         {"t": "trained on synthetic + one fold of the dev notes (panel labels), scored on the other fold (2 folds, 3 seeds)."}]],
        size=11, space_after=3)
    d.say(s, "Three ways of using real notes, all exploratory: two real dev notes as worked examples for the prompted Llama, "
             "a few panel-labelled dev notes in training (S, cross-fitted), and many unlabelled consults labelled by Llama "
             "for a BERT student (D). The pool notes are not among the annotated notes and none is a near-duplicate of one.",
          "final_analysis.json → secondary; data/real/distill/pool_manifest.json, teacher_summary.json; configs/"
          "final_analysis.yaml; configs/primary_comparisons.yaml amendment 5.")


def s_bk_variants(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — tuning grid and the final variant of each trained model",
                        "Final variant = the candidate with the highest real-dev PR-AUC (ties: v1, then simpler) · test "
                        "F2 for information only", SEC["backup"])
    vc = c.inp.variant_choice()
    if not vc:
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "variant choice (final_analysis --choose-variants / final run)")
        d.say(s, "The tuning candidates of each trained model and the variant chosen on dev data. They are filled in by "
                 "the final analysis.", "final_analysis.json → variant_choice")
        return
    rows = [["Candidate", "Real-dev PR-AUC", "Test F2", "Test PR-AUC", "Chosen"]]
    for best, rec in vc.items():
        for cand, v in (rec.get("candidates") or {}).items():
            rows.append([c.inp.label(cand), f2(v.get("pr_auc_real_dev"), 3), f2(c.f2_of(cand)) if c.fa else "…",
                         f2(c.inp.pr_auc(cand)) if c.fa else "…",
                         {"t": "✓" if cand == rec.get("chosen") else "", "bold": True, "color": GOOD}])
    d.table(s, 0.65, 1.8, 7.4, rows, col_w=[3.6, 1.2, 0.9, 1.0, 0.7], font=11, row_h=0.36, header_h=0.36,
            bold_first_col=True)
    if c.fa is None:
        d.text(s, 0.65, 2.3 + 0.36 * (len(rows) - 1), 7.4, 0.5,
               [[{"t": "Chosen on the dev notes (results/final/variant_choice.json); test columns: "},
                 d.pend_run("final analysis")]], size=11, color=D.SLATE)
    lines = []
    for best in vc:
        for b in (best.split("_")[0], c.inp.baseline()):
            r = c.inp.secondary(best, b)
            if r and r.get("available"):
                dl = r["result"]["delta"]["f2"]
                lines.append(f"{c.inp.short(best)} − {c.inp.short(b)}: ΔF2 {sg(dl['value'])} {ci(dl['ci95'], True)} → "
                             f"{DECISION_WORD[r['direction']]}")
            elif r:
                lines.append(f"{c.inp.short(best)} − {c.inp.short(b)}: {short_reason(r.get('reason'))}")
    if c.fa is None:
        lines = [[d.pend_run("final analysis")]]
    d.rect(s, 8.25, 1.8, 4.4, 4.9, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, 8.42, 1.88, 4.1, "FINAL VARIANT VS V1 AND VS LLAMA (95%)")
    if c.fa is None:
        d.text(s, 8.42, 2.2, 4.1, 1.0, lines, size=11)
    else:
        d.bullets(s, 8.42, 2.2, 4.1, 4.4, lines or ["—"], size=11, gap=4)
    d.say(s, "The tuning candidates of each model and the registered choice of the final variant on dev data. Test F2 is "
             "shown only for information; it played no part in the choice.",
          "final_analysis.json → variant_choice (before the final run: results/final/variant_choice.json), secondary "
          "(variant vs v1 and vs Llama).")


def s_bk_v2(d: FinalDeck, c: Ctx):
    acc = c.inp["v2"]
    s = d.content_slide("Backup — data v2 acceptance check, in full",
                        "All must pass (amendment 2) · pilot rule: one revision, then stop (amendments 3, 6) · real "
                        "reference: dev notes + unlabelled consults", SEC["backup"])
    if not acc:
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "data/synthetic/v2/acceptance.json (gen.v2_acceptance)")
        d.say(s, "The full acceptance table of data v2. It is filled in by the acceptance check.", "acceptance.json")
        return
    vals = F.v2_values(c.inp) or {}
    cols = _v2_columns(c)
    last = cols[-1][1] if cols else {}
    pil = c.inp.v2_pilots()
    head = ["", "Registered criterion", "Threshold", "v1"] + [t + (f"\n{p['prompt']}" if p.get("prompt") else "")
                                                             for (t, _), p in zip(cols, pil or [{}] * len(cols))] + ["Real"]
    rows = [head]
    for x in acc.get("criteria") or []:
        cid = x["id"]
        kind = V2_SHORT.get(cid, ("", "", "num"))[2]
        real = (vals.get(cid) or {}).get("real")
        v1 = (last.get(cid) or {}).get("v1", x.get("v1"))
        rows.append([cid, str(x.get("criterion", "")).replace("<=", "≤").replace(">=", "≥"), _v2_thr(cid, x.get("threshold")),
                     ("AUC " + "/".join(f"{(cr.get(cid) or {}).get('v1'):.3f}" for _, cr in cols
                                        if (cr.get(cid) or {}).get("v1") is not None) if cid == "C5" else _v2_fmt(kind, v1)),
                     *[_v2_cell(cid, cr.get(cid), size=10.5) for _, cr in cols],
                     _v2_fmt(kind, real) if real is not None else "—"])
    n = len(cols)
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[0.45, 5.0, 1.0, 1.25] + [1.15] * n + [0.95], font=10.5, row_h=0.4,
            header_h=0.5)
    dec = acc.get("decision") or {}
    y = 1.8 + 0.5 + 0.4 * len(rows[1:]) + 0.15
    lines = [[{"t": "C5 cells: ", "bold": True, "color": D.NAVY},
              {"t": "AUC drop v1 − v2 (v1 recomputed at each pilot's size; the v1 column lists its AUC per pilot)."}]]
    if dec:
        lines += [[{"t": "Decision: ", "bold": True, "color": D.NAVY},
                   {"t": f"{str(dec.get('result', '—')).lower()} — {dec.get('consequence', '')}"}],
                  [{"t": "Rule: ", "bold": True, "color": D.NAVY}, {"t": str(dec.get("rule", ""))}],
                  [{"t": "Notes: ", "bold": True, "color": D.NAVY}, {"t": str(dec.get("notes", ""))}]]
    else:
        lines.append([{"t": "Overall: ", "bold": True, "color": D.NAVY}, {"t": str(acc.get("overall"))}])
    d.text(s, 0.65, y, 12.0, 6.95 - y, lines, size=10.5, space_after=3)
    d.say(s, "The full acceptance table of data v2: every registered criterion with its threshold, the v1 value, each "
             "pilot's value and the real reference. All six criteria had to pass; under the registered pilot rule one "
             "revision was allowed, and the second pilot's failure on C5 ended v2.",
          "data/synthetic/v2/acceptance.json (criteria, decision, pilot_history) and acceptance.md; "
          "data/synthetic/v2_pilot1/ and data/synthetic/v2/ (acceptance_pilot.json, plan_summary.json).")


def s_bk_stage2(d: FinalDeck, c: Ctx):
    res = c.inp["stage2"]
    s = d.content_slide("Backup — Stage 2 (exploratory): omission detection in letters",
                        "Synthetic letters with planted omissions (labels by construction) · thresholds on dev letters · "
                        "test letters shown", SEC["backup"])
    d.figure(s, c.figs.get("stage2"), 0.65, 1.8, 7.6, 3.9, "Stage 2 results (python -m consulttrace.stage2.run)")
    if res:
        ds = (res.get("dataset") or {}).get("kept") or {}
        b = res.get("detector_b") or {}
        llm = ("LLM judge: " + ("full run included" if b.get("metrics") else "smoke test only (full run not done)"))
        d.bullets(s, 8.45, 1.85, 4.2, 4.9, [
            ("Data: ", f"{c.v(ds.get('letters'), 'Stage 2 counts')} letters kept after a lexical/number check; "
                       f"{c.v(ds.get('omitted_pairs'), 'Stage 2 counts')} omitted of {c.v(ds.get('pairs'), 'Stage 2 counts')} "
                       "(letter, recommendation) pairs."),
            ("Detectors: ", "lexical (token-set ratio) and embedding (mpnet) matchers; " + llm + "."),
            ("End to end: ", "the recommendation list is what Stage 1 flagged, so its false alarms become letter false "
                             "alarms."),
            ("Limits: ", "LLM-written letters, writer told the items verbatim; says little about real letters.")],
            size=11.5, gap=5)
    d.say(s, "Stage 2, our optional extension: given a note and a discharge letter, flag recommendations the letter "
             "dropped. Only synthetic letters exist, so this is a feasibility check, not evidence about real letters.",
          "results/stage2/stage2_results.json, stage2_summary.md.")


def s_bk_synthetic(d: FinalDeck, c: Ctx):
    systems = [("bioclinicalbert", "Bio_ClinicalBERT"), ("qwen2.5-1.5b_lora", "Qwen2.5-1.5B + LoRA"),
               ("qwen2.5-1.5b_yesno_zero", "Qwen2.5-1.5B untrained"), ("llm_llama70b_zero", "Llama-3.3-70B zero-shot")]
    splits = [("test_id@llm60", "Unseen archetypes"), ("test_ood_generator@llm60", "Held-out writer (Qwen3.6)"),
              ("test_ood_specialty@llm60", "Held-out specialties")]
    ref = (c.inp.metrics.get("bioclinicalbert") or {}).get("splits") or {}
    s = d.content_slide("Backup — synthetic test splits (labels known by construction)",
                        "Midterm models (seed 13; LoRA bf16 scores) on the common "
                        f"{c.v((ref.get('test_id@llm60') or {}).get('n_notes'), 'sample size')}-note subset of each split "
                        "(the LLMs' sample) · recall / precision · F2", SEC["backup"])
    rows = [["System"] + [f"{n}\n{(ref.get(k) or {}).get('n_notes', '—')} notes, {(ref.get(k) or {}).get('n_critical', '—')} "
                          "CRITICAL" for k, n in splits]]
    for k, name in systems:
        sp = (c.inp.metrics.get(k) or {}).get("splits") or {}
        rows.append([name] + [f"{f2(sp[x]['recall'])} / {f2(sp[x]['precision'])} · F2 {f2(sp[x]['f2'])}" if x in sp else "—"
                              for x, _ in splits])
    if any(c.inp.metrics.get(k) for k, _ in systems):
        d.table(s, 0.65, 1.8, 12.0, rows, col_w=[3.3, 2.9, 2.9, 2.9], font=12, row_h=0.5, header_h=0.6, bold_first_col=True)
    else:
        d.pending_box(s, 0.65, 1.85, 12.0, 3.0, "midterm metrics (results/metrics/*.json)")
    d.text(s, 0.65, 4.75, 12.0, 1.6, [
        [{"t": "Source: ", "bold": True, "color": D.NAVY},
         {"t": "results/metrics/<system>.json → splits.<split>@llm60 (consulttrace.eval.evaluate: the metrics on the common "
               "subset of each split, the seeded sample on which the prompted LLMs were run; with the full splits for the "
               "other systems in splits.<split>)."}],
        [{"t": "gpt-oss-120B wrote synthetic training notes, so it is scored on real notes only. Synthetic scores near the "
               "ceiling do not carry over to real notes (main deck, hypotheses slide).", "color": D.SLATE}]],
           size=12, space_after=6)
    d.say(s, "On synthetic notes every trained model is near the ceiling, even on archetypes, writers and specialties it "
             "never saw. The drop on real notes is the main lesson of the project.",
          "results/metrics/{bioclinicalbert,qwen2.5-1.5b_lora,qwen2.5-1.5b_yesno_zero,llm_llama70b_zero}.json → "
          "splits.{test_id,test_ood_generator,test_ood_specialty}@llm60 (eval.evaluate, common 60-note subsets).")


def _clause(cell: str, stop: str = ";") -> str:
    """The first clause of a run-log cell, without code marks and parentheses."""
    t = re.sub(r"\s*\([^()]+\)", "", cell.replace("`", ""))
    return " ".join(t.split(stop)[0].split()).rstrip(".")


def s_bk_bugfix(d: FinalDeck, c: Ctx):
    inv = _invariance(c)
    s = d.content_slide("Backup — debugging: the scoring bug fix and the memory crashes",
                        "Same statements at batch 16 and batch 1 · bf16 = midterm scoring · float32, TF32 off = final "
                        "scoring (protocol v2.1 §12)", SEC["backup"])
    if inv:
        rows = [["Scoring", "Statements", "max |Δp|, batch 16 vs 1", "s / 100 statements (batch 16 / 1)"]]
        for key in ("bf16", "fp32_tf32", "fp32"):
            v = inv.get(key)
            if not v:
                continue
            sec = v["sec"]
            rows.append([INV_NAMES[key], str(v.get("n", "—")), f"{v['max']:.2e}",
                         " / ".join(f"{x:.2f}" for x in sec.values()) if sec else "—"])
        d.table(s, 0.65, 1.8, 12.0, rows, col_w=[2.5, 2.0, 3.5, 4.0], font=12, row_h=0.42, header_h=0.38)
    else:
        d.pending_box(s, 0.65, 1.85, 12.0, 1.3, "batch-invariance logs (models.lora_qwen --invariance-check 200, bf16 and "
                                               "float32) in results/experiment_logs/", size=13)
    d.text(s, 0.65, 3.25, 12.0, 0.7, "Why it matters: with bf16, a statement's score depended on which other statements "
                                     "shared its batch, so thresholds and comparisons could shift for no reason. Every LoRA "
                                     "and twin score of the final analysis is a float32 re-score (*_fp32 folders); the "
                                     "midterm folders stay unchanged.", size=11.5)
    inc = memory_incidents(c.inp.root if (c.inp.root / RUN_LOG).exists() else ROOT)
    d.kicker(s, 0.65, 4.1, 12.0, "OUT-OF-MEMORY CRASHES OF THE FINAL MILESTONE (docs/run_log.md)")
    if inc:
        rows = [["When", "Run", "What happened", "Fix"]] + [
            [x["time"], _clause(x["run"]), _clause(x["what"], ":"), _clause(x["recovery"])] for x in inc]
        d.table(s, 0.65, 4.42, 12.0, rows, col_w=[1.9, 2.9, 3.9, 3.3], font=10.5, row_h=0.6, header_h=0.32)
    else:
        d.text(s, 0.65, 4.42, 12.0, 0.4, "none logged", size=11.5, color=D.SLATE)
    d.say(s, "A bug found after the midterm: half-precision batched scoring made LoRA scores depend on batch composition. "
             "The fix scores in float32 with TF32 disabled; this slide shows the before/after invariance check, and the "
             "out-of-memory crashes we hit on the way, both caused by MLX's unbounded buffer cache.",
          "results/experiment_logs/* (what = batch-invariance check); docs/run_log.md (final milestone failures); "
          "reviews/agent_reports/code-train.md §3.")


def s_bk_latency(d: FinalDeck, c: Ctx):
    rows = F.latency_rows(c.inp)
    lat = c.inp["latency"] or {}
    s = d.content_slide("Backup — latency, memory and weights of every measured system",
                        (lat.get("hardware") or {}).get("string") or "local hardware", SEC["backup"])
    if not rows:
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "results/final/latency.json (consulttrace.eval.latency)")
        d.say(s, "Latency, memory and weights of every measured system. They are filled in by the latency benchmark.",
              "latency.json")
        return
    t = [["System", "Device, precision", "Load s", "Setup s", "s / note", "Statements / s", "Peak GiB", "Disk GiB"]]
    for r in sorted(rows, key=lambda r: r["s_per_note"] or 0):
        t.append([r["label"], f"{r.get('device') or '—'}, {str(r.get('precision') or '—')[:34]}", f2(r["load_s"], 1),
                  f2(r["setup_s"], 1), f2(r["s_per_note"], 2), f2(r["stmt_per_s"], 1), f2(r["peak_gib"], 1),
                  f2(r["disk_gib"], 1)])
    d.table(s, 0.65, 1.8, 12.0, t, col_w=[2.3, 3.5, 0.9, 0.9, 0.95, 1.25, 1.0, 1.0], font=10.5, row_h=0.38, header_h=0.36)
    d.say(s, "All measured systems, including single seeds. Load and one-off setup times are reported separately from the "
             "per-note times.",
          "results/final/latency.json, latency.md.")


def s_bk_limitations(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — limitations, in full",
                        "What the results do not show; each point is also stated in the README and the protocol",
                        SEC["backup"])
    acc = c.inp["v2"] or {}
    c6 = next((x for x in acc.get("criteria") or [] if x.get("id") == "C6"), {})
    left = [("Labels: ", "AI-panel labels from five roles of one base model; correlated errors; unanimity is not "
                         "correctness; no human ground truth for the real notes (the instructor approved the panel)."),
            ("Validation: ", "the synthetic validation compares the panel with labels our own pipeline produced."),
            ("Test reuse: ", f"the {c.n_test()} test notes were scored at the midterm (silver) and again now; confirmatory only for "
                             "the three primaries.")]
    vd = c.inp.v2_verdict()
    if vd and vd["result"] == "rejected":
        left.append(("Training data: ", "data v2 was rejected, so every model trains on v1, whose timing cues and few "
                                        "in-hospital plans the EDA flagged; v2 was never trained, so its effect is unknown."))
    right = [("Data: ", "80 curated MTSamples notes, not a hospital sample; wide intervals; pulmonology nearly absent."),
             ("Synthetic labels: ", "audit disagreement on planted CRITICAL "
                                    + (pc(c6.get("v1"), 1) if c6.get("v1") is not None else "—")
                                    + " in v1; rule A1 is a convention, not clinical truth."),
             ("Distillation (D): ", "the student learns from the teacher's LLM labels, errors included; one teacher, one "
                                    "prompt, no check of the pseudo-labels."),
             ("Stage 2: ", "synthetic letters only, written by LLMs given the items verbatim"
                           + ("." if ((c.inp["stage2"] or {}).get("detector_b") or {}).get("metrics")
                              else "; LLM judge not fully evaluated."))]
    d.bullets(s, 0.65, 1.85, 5.9, 4.9, left, size=12, gap=8)
    d.bullets(s, 6.75, 1.85, 5.9, 4.9, right, size=12, gap=8)
    d.say(s, "The limitations in full. The most important is that no human has labelled the real notes, so every real-note "
             "number is measured against AI-panel labels.",
          "README §4–§5; docs/research_protocol_v2_1.md §4.6; docs/panel_protocol.md §12.")


def _literature_rows() -> list[list[str]] | None:
    p = ROOT / "docs" / "literature_review.md"
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8")
    m = re.search(r"## 6\. Slide version\s*\n(.*?)(?:\n\s*\n)", text, re.S)
    if not m:
        return None
    rows = [[x.strip() for x in ln.strip().strip("|").split("|")] for ln in m.group(1).splitlines() if ln.strip().startswith("|")]
    return [r for r in rows if not set("".join(r)) <= set("-: ")]


def s_bk_prior(d: FinalDeck, c: Ctx):
    rows = _literature_rows()
    s = d.content_slide("Backup — previous work: what we build on",
                        "Reviewed in docs/literature_review.md" + (f"; the {NUM_WORDS.get(len(rows) - 1, len(rows) - 1)} "
                                                                   "papers that shaped the design" if rows else ""),
                        SEC["backup"])
    if rows:
        d.table(s, 0.65, 1.8, 12.0, rows, col_w=[2.0, 2.4, 2.6, 2.6, 2.4], font=10.5, row_h=0.66, header_h=0.34,
                bold_first_col=True)
    else:
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "docs/literature_review.md §6 (slide version)")
    d.say(s, "The prior work we build on: radiology follow-up detection, CLIP action items, prompted LLMs vs fine-tuned "
             "BERT, synthetic data for clinical sentence classification, ConText and MED-OMIT. Our contribution is the "
             "specialist consult setting, typed look-alikes and the synthetic-to-real test.",
          "docs/literature_review.md §6.")


# -------------------------------------------------------------------------------------------------------- assembly
MAIN = (s_title, s_task, s_pipeline, s_contrib, s_panel, s_showcase, s_systems, s_protocol, s_cycles, s_v2, s_results_main,
        s_examples, s_results_primary, s_results_types, s_results_cost, s_robust, s_interpret, s_hypotheses, s_conclusion)
BACKUP = (s_bk_systems, s_bk_comparisons, s_bk_sensitivity, s_bk_subtypes, s_bk_examples, s_bk_panel, s_bk_judges,
          s_bk_ablations, s_bk_realdata, s_bk_variants, s_bk_v2, s_bk_stage2, s_bk_synthetic, s_bk_bugfix, s_bk_latency,
          s_bk_limitations, s_bk_prior)
NUM = {fn.__name__: i + 1 for i, fn in enumerate(MAIN)}  # every main builder adds exactly one slide


def _texts(slide) -> list[str]:
    out = []
    for shp in slide.shapes:
        if shp.has_text_frame:
            out.append(shp.text_frame.text)
        if getattr(shp, "has_table", False) and shp.has_table:
            out += [cell.text for row in shp.table.rows for cell in row.cells]
    return out


def placeholders(prs) -> list[str]:
    """Every PENDING placeholder left in the deck (slide number and text)."""
    return [f"slide {i}: {' '.join(t.split())[:110]}" for i, s in enumerate(prs.slides, 1) for t in _texts(s) if "PENDING" in t]


def highlight_pending(prs) -> int:
    """Make every inline placeholder visible: the 'PENDING: ...' part of a run turns bold dark amber, and a table cell
    holding one gets the amber placeholder fill (the boxes of FinalDeck.pending_box are already amber)."""
    from copy import deepcopy
    n = 0

    def runs_of(tf):
        for para in tf.paragraphs:
            yield from list(para.runs)

    def mark(run):
        nonlocal n
        t = run.text
        i = t.find("PENDING")
        if i < 0:
            return
        if i > 0:
            el = run._r
            prefix = deepcopy(el)
            el.addprevious(prefix)
            prefix.find(qn("a:t")).text = t[:i]
            el.find(qn("a:t")).text = t[i:]
        run.font.bold = True
        run.font.color.rgb = D.rgb(PEND_TEXT)
        n += 1

    for slide in prs.slides:
        for shp in slide.shapes:
            if shp.has_text_frame:
                for run in runs_of(shp.text_frame):
                    mark(run)
            if getattr(shp, "has_table", False) and shp.has_table:
                for row in shp.table.rows:
                    for cell in row.cells:
                        if "PENDING" in cell.text:
                            cell.fill.solid()
                            cell.fill.fore_color.rgb = D.rgb(PEND_FILL)
                            for run in runs_of(cell.text_frame):
                                mark(run)
    return n


def final_problems(prs, inp: F.Inputs) -> list[str]:
    out = placeholders(prs)
    if inp.mock:
        out.append(f"the inputs are MOCK data ({inp.root / F.MOCK_MARKER})")
    if inp.dry_run:
        out.append(f"{inp.analysis} is a dev dry run, not the final analysis")
    return out


# ---- layout checks: wrap every text with the real Aptos metrics and compare with its box (PowerPoint does not shrink) --
_FONT_CACHE: dict = {}


def _font(bold: bool):
    if bold not in _FONT_CACHE:
        try:
            from PIL import ImageFont
            p = Path.home() / "Library" / "Fonts" / ("Aptos-Bold.ttf" if bold else "Aptos.ttf")
            _FONT_CACHE[bold] = ImageFont.truetype(str(p), size=100)
        except Exception:  # without the font file, a conservative 0.52 em per character is used
            _FONT_CACHE[bold] = None
    return _FONT_CACHE[bold]


def _width_in(text: str, size: float, bold: bool) -> float:
    f = _font(bold)
    return (f.getlength(text) / 100 if f else 0.52 * len(text)) * size / 72


def _para_lines(p, width_in: float) -> tuple[int, float]:
    runs = [(r.text, r.font.size.pt if r.font.size else 14, bool(r.font.bold)) for r in p.runs]
    if not runs:
        return 1, 14
    size = max(r[1] for r in runs)
    bold = sum(len(t) for t, _, b in runs if b) > sum(len(t) for t, _, b in runs if not b)
    lines = 0
    for seg in re.split(r"[\n\x0b]", "".join(t for t, _, _ in runs)):
        n, cur = 1, ""
        for w in seg.split(" "):
            trial = (cur + " " + w) if cur else w
            if cur and _width_in(trial, size, bold) > width_in:
                n, cur = n + 1, w
            else:
                cur = trial
        lines += n
    return lines, size


def _needed_height(tf, width_in: float) -> float:
    h = 0.0
    for p in tf.paragraphs:
        n, size = _para_lines(p, width_in)
        h += n * size * 1.2 / 72 + (p.space_after.pt / 72 if p.space_after is not None else 0)
    return h


def layout_warnings(prs) -> list[str]:
    out = []
    emu = 914400
    for i, slide in enumerate(prs.slides, 1):
        hidden = slide._element.get("show") == "0"
        main_words = 0
        for shp in slide.shapes:
            top = shp.top / emu if shp.top is not None else 0
            if shp.has_text_frame and shp.rotation == 0:
                tf = shp.text_frame
                w, h = shp.width / emu - 0.08, shp.height / emu - 0.04
                need = _needed_height(tf, w)
                if need > h + 0.12 and tf.text.strip():
                    out.append(f"slide {i}: text needs ~{need:.2f} in, box {h:.2f} in: {' '.join(tf.text.split())[:60]!r}")
                if top < 7.0:
                    main_words += words(tf.text)
            if getattr(shp, "has_table", False) and shp.has_table:
                tbl = shp.table
                total = 0.0
                for r, row in enumerate(tbl.rows):
                    need = max((_needed_height(cell.text_frame, tbl.columns[k].width / emu - 0.12) + 0.06
                                for k, cell in enumerate(row.cells)), default=0)
                    total += max(row.height / emu, need)
                    main_words += sum(words(cell.text) for cell in row.cells)
                if top + total > 7.0:
                    out.append(f"slide {i}: table reaches ~{top + total:.2f} in (footer at 7.1 in)")
        if not hidden and i > 1 and main_words > MAX_WORDS:
            out.append(f"slide {i}: {main_words} words (> {MAX_WORDS})")
    return out


def watermark(prs) -> None:
    """A large diagonal 'MOCK DATA' mark on every slide (mock inputs only)."""
    for slide in prs.slides:
        tb = slide.shapes.add_textbox(Inches(1.4), Inches(2.9), Inches(10.5), Inches(1.6))
        tb.rotation = -18
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = "MOCK DATA — FAKE NUMBERS"
        r.font.size, r.font.bold, r.font.name = Pt(60), True, D.FONT
        r.font.color.rgb = D.rgb("C0392B")
        clr = r.font.color._color._xClr if hasattr(r.font.color, "_color") else None
        if clr is not None:
            a = clr.makeelement(qn("a:alpha"), {"val": "30000"})
            clr.append(a)


def set_metadata(d: FinalDeck, with_notes: bool, mock: bool, dry_run: bool = False) -> None:
    cp = d.prs.core_properties
    now = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None, microsecond=0)
    cp.title = "ConsultTrace — Final presentation" + (" (MOCK DATA)" if mock else "") + (" (DEV DRY RUN)" if dry_run else "")
    cp.subject = ("Final talk with hidden backup slides; " + ("presenter copy with speaker notes" if with_notes
                                                              else "no speaker notes"))
    cp.author = "Danit Shifman Abukasis; David Levin"
    cp.last_modified_by = "ConsultTrace team"
    cp.keywords = "ConsultTrace; consultation notes; post-discharge recommendations; synthetic data; AI judge panel; final"
    cp.category = "LLM & Its Applications, Bar-Ilan University: final presentation"
    cp.comments = ("Generated by consulttrace.report.final_deck from the result files; real-note results use AI-panel labels "
                   "(five LLM judges), not human gold.")
    cp.version, cp.revision, cp.created, cp.modified = "final", 1, now, now


def _soffice() -> str | None:
    return shutil.which("soffice") or next((p for p in ("/opt/homebrew/bin/soffice",
                                                        "/Applications/LibreOffice.app/Contents/MacOS/soffice")
                                            if Path(p).exists()), None)


def render(pptx: Path, out_dir: Path = RENDER_DIR, dpi: int = 110) -> Path:
    """PDF (hidden slides included) + slide_NN.png, like scripts/render_slides.sh but with the LibreOffice profile, the
    font cache and the temporary files under build/."""
    import pymupdf
    soffice = _soffice()
    if not soffice:
        raise SystemExit("LibreOffice (soffice) not found: install it or render the PPTX with PowerPoint")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = ROOT / "build" / "lo_final"
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    conf = work / "fonts.conf"
    conf.write_text("<?xml version=\"1.0\"?>\n<!DOCTYPE fontconfig SYSTEM \"fonts.dtd\">\n<fontconfig>\n"
                    "  <dir>~/Library/Fonts</dir>\n  <dir>/Library/Fonts</dir>\n  <dir>/System/Library/Fonts</dir>\n"
                    "  <dir>/System/Library/Fonts/Supplemental</dir>\n"
                    f"  <cachedir>{work / 'fontcache'}</cachedir>\n</fontconfig>\n", encoding="utf-8")
    for f in out_dir.glob("slide_*.png"):
        f.unlink()
    pdf = out_dir / f"{Path(pptx).stem}.pdf"
    pdf.unlink(missing_ok=True)
    env = {**os.environ, "FONTCONFIG_FILE": str(conf), "TMPDIR": str(work / "tmp")}
    subprocess.run([soffice, "--headless", "--norestore", f"-env:UserInstallation={(work / 'profile').as_uri()}",
                    "--convert-to", 'pdf:impress_pdf_Export:{"ExportHiddenSlides":{"type":"boolean","value":"true"}}',
                    "--outdir", str(out_dir), str(pptx)], env=env, check=True, capture_output=True, timeout=900)
    if not pdf.exists():
        raise SystemExit(f"LibreOffice wrote no PDF for {pptx}")
    doc = pymupdf.open(str(pdf))
    for i, page in enumerate(doc, 1):
        page.get_pixmap(dpi=dpi).save(str(out_dir / f"slide_{i:02d}.png"))
    return pdf


def official(inp: F.Inputs) -> bool:
    """The repository's own, real inputs (not mock data, not a dev dry run): the deck that goes to slides/final/."""
    return inp.root == ROOT.resolve() and not inp.mock and not inp.dry_run


def build(root=None, out=None, final: bool = False, with_notes: bool = False, fig_dir=None, mock: bool | None = None,
          render_dir=None, analysis=None) -> dict:
    """Build the deck; returns {pptx, pdf, slides, pending, warnings}. --final raises SystemExit on any placeholder.
    `analysis` replaces results/final/final_analysis.json (e.g. the dev dry run: its deck goes to build/, never slides/)."""
    inp = F.Inputs(root, analysis=analysis)
    is_root = inp.root == ROOT.resolve()
    if mock is not None:
        inp.mock = inp.mock or mock
    if fig_dir:
        fig_dir = Path(fig_dir)
    elif official(inp):
        fig_dir = F.OUT
    else:
        fig_dir = (ROOT / "build" / "final_dry_run" / "figures") if is_root and not inp.mock else inp.root / "figures"
    if out is None:
        tag = f"{'_MOCK' if inp.mock else ''}{'_DRY_RUN' if inp.dry_run else ''}{'_with_notes' if with_notes else ''}"
        if official(inp):
            out = OUT_NOTES if with_notes else OUT
        elif is_root and not inp.mock:
            out = OUT_DRY.with_name(f"ConsultTrace_Final{tag}.pptx")
        else:
            out = inp.root / f"ConsultTrace_Final{tag}.pptx"
    out = Path(out)
    if (inp.mock or inp.dry_run) and (ROOT / "slides").resolve() in out.resolve().parents:
        raise SystemExit(f"refusing to write a {'MOCK' if inp.mock else 'DEV DRY RUN'} deck into slides/")
    figs = F.make_all(inp, fig_dir)
    d = FinalDeck(with_notes=with_notes)
    c = Ctx(inp, figs, d)
    for fn in MAIN:
        d.key = fn.__name__
        fn(d, c)
    d.backup = True
    for fn in BACKUP:
        d.key = fn.__name__
        fn(d, c)
    d.key = None
    highlight_pending(d.prs)
    if inp.mock:
        watermark(d.prs)
    problems = final_problems(d.prs, inp)
    warnings = d.warnings + layout_warnings(d.prs)
    if final and problems:
        for p in problems:
            print("FINAL-CHECK", p)
        raise SystemExit(f"--final: {len(problems)} problem(s): placeholders or non-final inputs left in the deck")
    set_metadata(d, with_notes, inp.mock, inp.dry_run)
    d.save(out)
    pdf = None
    if render_dir == "auto":
        render_dir = (RENDER_DIR if official(inp) else ROOT / "build" / "final_dry_run" / "render" if is_root and not inp.mock
                      else inp.root / "render")
    if render_dir is not None:
        pdf = render(out, Path(render_dir))
        shutil.copyfile(pdf, out.with_suffix(".pdf"))
        pdf = out.with_suffix(".pdf")
    return {"pptx": out, "pdf": pdf, "slides": len(d.prs.slides), "main": len(MAIN), "backup": len(d.prs.slides) - len(MAIN),
            "pending": placeholders(d.prs), "warnings": warnings, "mock": inp.mock, "dry_run": inp.dry_run,
            "official": official(inp)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="folder the result files are read from (default: the repository)")
    ap.add_argument("--out", default=None, help=f"output PPTX (default: {OUT.relative_to(ROOT)}; with --with-notes "
                                                f"{OUT_NOTES.relative_to(ROOT)})")
    ap.add_argument("--figures", default=None, help="figure folder (default: visuals/result_figures)")
    ap.add_argument("--with-notes", action="store_true", help="add speaker notes (presenter copy)")
    ap.add_argument("--final", action="store_true", help="fail if any PENDING placeholder, mock input or dry run remains")
    ap.add_argument("--mock", action="store_true", help="watermark the deck as MOCK even without the marker file")
    ap.add_argument("--render", action="store_true", help="also export the PDF and slide PNGs (LibreOffice)")
    ap.add_argument("--render-dir", default=None, help=f"PNG/PDF folder for --render (default: "
                                                       f"{RENDER_DIR.relative_to(ROOT)}, or <root>/render for other roots)")
    ap.add_argument("--analysis", default=None, help=f"final-analysis JSON instead of {F.REL['final']} (relative to --root), "
                                                     f"e.g. the dev dry run {F.REL['dry']}")
    ap.add_argument("--no-visuals", action="store_true", help="with --render: do not refresh visuals/visual_abstract.png and "
                                                              "visuals/pipeline.png")
    a = ap.parse_args(argv)
    rd = (Path(a.render_dir) if a.render_dir else "auto") if a.render else None
    r = build(a.root, a.out, final=a.final, with_notes=a.with_notes, fig_dir=a.figures, mock=a.mock or None, render_dir=rd,
              analysis=a.analysis)
    for w in r["warnings"]:
        print("WARNING", w)
    for p in r["pending"]:
        print("PENDING", p)
    print(f"{r['pptx']}: {r['main']} main + {r['backup']} backup slides; {len(r['pending'])} placeholder(s)"
          + (" [MOCK]" if r["mock"] else "") + (" [DEV DRY RUN]" if r["dry_run"] else "")
          + (f"; PDF {r['pdf']}" if r["pdf"] else ""))
    if a.render and r["official"] and not a.no_visuals:
        from consulttrace.report import final_visuals
        for k, v in final_visuals.build(final=a.final).items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
