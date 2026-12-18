"""Final presentation (slides/final/ConsultTrace_Final.pptx): the whole project end to end, built from the result files.

Follows the course's final-presentation guide, in the order the talk answers it: problem; data (synthetic generator with
entity-matched look-alikes, real MTSamples notes, the AI judge panel and its showcase deliberation); models and methodology
(registration, freeze, dev-only thresholds, F2); results (main results, the three registered comparisons, seeds and
sensitivity, cost); interpretation and error analysis (false alarms by type, ★3 in context, calibration transfer, concrete
examples: one synthetic note through the final systems and paraphrased real-dev failure cases); improvement cycles (and what
each did on test); achievements vs future work; conclusion; plus hidden backup slides (full tables, ★3 in full context, the
examples in full, sensitivity analyses, panel statistics, ablations, real data in training and prompting (S, D, worked
examples), data v2, Stage 2, synthetic splits, debugging, limitations). The wording follows the agreed interpretation of
the registered analysis: decisions on F2 only, everything else labelled exploratory, mechanisms labelled as hypotheses.
Three deck-only figures are drawn here (fig_lookalike_effect, fig_calibration, fig_cycles). Every number is read from a result
file through consulttrace.report.final_figures.Inputs (no number is typed by hand); the registered dev-only choices (final
variants, primary-3 model) come from their records until the final analysis carries them, and the examples from
results/final/examples/ (consulttrace.report.final_examples). A missing input renders an amber
"PENDING: <what>" box, so the deck builds at every stage; --final fails while any placeholder remains, and also for mock
inputs or a dev dry run of the final analysis. Design system: deck_lib (the proposal's navy/teal/amber, Aptos, label
colours). Slide-by-slide design and data sources: docs/final_deck_outline.md.

Speaker notes (2-5 sentences per slide) only with --with-notes (presenter copy, by default in build/slides/; the submitted
deck is built with --with-notes --out slides/final/ConsultTrace_Final.pptx, see docs/final_deck_outline.md).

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

from pptx.enum.shapes import MSO_SHAPE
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
SEC = {"def": "Problem", "data": "Data", "method": "Models and methodology", "cycles": "Improvement cycles",
       "results": "Results", "interp": "Interpretation and error analysis", "achieve": "Achievements and future work",
       "concl": "Conclusion", "backup": "Backup"}
PEND_FILL, PEND_TEXT, AMBER_DARK = "FFF4DE", "8A5A00", "9A6B12"
GOOD, BAD = "1F7A5C", "B4473E"
BAD_FILL, BAD_BORDER = "F8E9E7", "E7C4BF"    # a tested and rejected component (data v2)
MAX_WORDS = 150
SOURCE_URL = "https://www.mtsamples.com"
SOURCE_LINE = f"Real-note text: MTSamples, {SOURCE_URL} (shared for educational purposes)"
SOURCE_PARAPHRASE = f"Real notes: MTSamples.com, {SOURCE_URL} (paraphrased; shared for educational purposes)"
TEST_USE = "scored once by the frozen final systems, the second use of the test notes"   # the one phrase for them
TEST_USE_SHORT = "scored once by the frozen systems"   # in small boxes, next to a title or subtitle that has TEST_USE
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


def f3(x) -> str:
    """Three decimals: the precision of the README and the paper for F2 values and their differences."""
    return f2(x, 3)


def sg(x, nd: int = 2) -> str:
    """A signed difference with a true minus sign (−0.105, +0.069), as in the README and the paper."""
    return "—" if x is None else f"{x:+.{nd}f}".replace("-", "−")


def pc(x, nd: int = 0) -> str:
    return "—" if x is None else F.pct_label(x, nd)   # one decimal near 100%: 1,253 of 1,256 is 99.8%, not 100%


def ci(c, signed: bool = False, nd: int = 2) -> str:
    if not c or None in c:
        return ""
    return f"[{sg(c[0], nd)}, {sg(c[1], nd)}]" if signed else f"[{f2(c[0], nd)}, {f2(c[1], nd)}]"


def secs(x) -> str:
    """Seconds per note as in the README's latency table: three decimals under one second (0.495), else two."""
    return "—" if x is None else (f"{x:.3f}" if x < 1 else f"{x:.2f}")


def when(ts) -> str | None:
    """'2026-12-18T09:14:38+02:00' or '2026-12-17 10:59' -> '18 Dec 09:14' (local time as recorded)."""
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})", str(ts or ""))
    if not m:
        return None
    return f"{int(m[3])} {_dt.date(int(m[1]), int(m[2]), 1).strftime('%b')} {m[4]}:{m[5]}"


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

    def op_at(self, name: str, point: str) -> dict | None:
        """Metrics of a system on the evaluation split at a named operating point (real_dev_threshold, synthetic_dev_threshold)."""
        s = self.inp.system(name)
        return ((((s or {}).get("metrics") or {}).get(self.inp.split) or {}).get("operating_points") or {}).get(point)

    def freeze(self) -> dict:
        """{created_at, n}: the systems freeze (final analysis input record; n = prediction folders in the manifest)."""
        fz = ((self.fa or {}).get("inputs") or {}).get("freeze_manifest") or {}
        man = F._load_json(self.inp.root / (fz.get("path") or "results/final_freeze_manifest.json")) or {}
        return {"created_at": fz.get("created_at") or man.get("created_at"), "n": len(man.get("systems") or []) or None}

    def comparisons(self) -> list[dict]:
        """Every computed comparison (primaries, then secondaries): {a, b, decision, delta (F2 record), level}."""
        out = []
        for p in self.inp.primaries():
            if p.get("available"):
                out.append({"a": p["a"], "b": p["b"], "decision": p["decision"], "level": p.get("level"),
                            "delta": p["result"]["delta"]["f2"]})
        for r in (self.fa or {}).get("secondary") or []:
            if r.get("available"):
                out.append({"a": r["a"], "b": r["b"], "decision": r["direction"], "level": r.get("level"),
                            "delta": r["result"]["delta"]["f2"]})
        return out

    def trained_vs_prompted(self) -> list[dict]:
        """The comparisons between a system trained on our synthetic notes and a prompted LLM: {trained, prompted,
        winner: 'trained' | 'prompted' | None (no significant difference)}."""
        out = []
        for x in self.comparisons():
            fa_, fb = self.inp.family(x["a"]), self.inp.family(x["b"])
            trained = {"trained", "variant"}
            if fa_ in trained and fb == "prompted":
                t, p, sign = x["a"], x["b"], 1
            elif fb in trained and fa_ == "prompted":
                t, p, sign = x["b"], x["a"], -1
            else:
                continue
            won = {"a_better": sign, "b_better": -sign}.get(x["decision"], 0)
            out.append({"trained": t, "prompted": p, "winner": "trained" if won > 0 else "prompted" if won < 0 else None})
        return out

    def trained_beat_prompted(self) -> bool | None:
        """Did any trained system beat any prompted LLM significantly? None without comparisons."""
        tp = self.trained_vs_prompted()
        return any(x["winner"] == "trained" for x in tp) if tp else None

    def watermark(self) -> bool:
        return self.inp.mock


# ----------------------------------------------------------------------------------------------------------- phrases
P_SIDES = {"P1": ("trained", "untrained"), "P2": ("BERT", "Llama-70B"),
           "P3": ("arm with look-alikes", "arm without look-alikes")}
P_KICKER = {"P1": "★1  SAME QWEN: TRAINED VS UNTRAINED", "P2": "★2  TRAINED BERT VS PROMPTED LLAMA-70B",
            "P3": "★3  LOOK-ALIKES IN TRAINING: WITH VS WITHOUT"}
HYPOTHESIS = {"P1": "Training on synthetic notes helps a small model",
              "P2": "Small trained model beats big prompted LLM",
              "P3": "Look-alikes help (look-alike-rich arm)"}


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
    """(title, one sentence) answering the research question from the registered primaries, the headline ranking and the
    trained-vs-prompted comparisons (a difference counts only when its interval excludes 0; a non-significant point
    difference is never stated as a direction)."""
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
        if c.trained_beat_prompted() is False:
            bt, base = c.best_trained(), c.inp.baseline()
            sent = "No model trained on our synthetic notes was significantly better than a prompted LLM on F2"
            r = c.sec(bt, base) if bt else None
            if bt and c.f2_of(bt) is not None and c.f2_of(base) is not None:
                sent += (f": the best trained system, {c.inp.short(bt)}, reached {f3(c.f2_of(bt))} against "
                         f"{f3(c.f2_of(base))} for {c.inp.short(base)}"
                         + (" (no significant difference detected)" if r and r["direction"] == "no_significant_difference"
                            else ""))
            if base != best:
                sent += f", and {c.inp.short(best)} had the highest F2 ({f3(c.f2_of(best))})"
            return "Answer: no trained model was significantly better on F2", sent + "."
        return ("Answer: prompted LLMs remain the better choice",
                "Training on our synthetic notes did not produce a model that beats a large prompted LLM on real notes.")
    return ("Answer: trained and prompted models are not separable",
            "No significant difference was detected between the trained BERT and the prompted Llama-70B (not equivalence).")


def training_effects(c: Ctx) -> list[str]:
    """What training on our synthetic notes did besides the registered F2 decisions: ★1's precision and threshold-free
    ranking (PR-AUC, 95%) and ★3's recall at the dev-chosen threshold. EXPLORATORY support (the decisions are on F2 only):
    callers label it so; only clauses whose intervals exclude 0 are returned."""
    out = []
    p1, p3 = c.prim("P1"), c.prim("P3")
    if p1:
        d = c.delta(p1, "precision")
        pr = (p1.get("reported_next_to_it") or {}).get("pr_auc") or {}
        dpr = pr.get("delta_pr_auc") or {}
        better = []
        if d and d["ci"] and d["ci"][0] > 0:
            better.append("more precise")
        if (dpr.get("ci95") or [0])[0] > 0 and pr.get("a_pr_auc") is not None:
            better.append(f"a better ranker (PR-AUC {f3(pr['b_pr_auc'])} → {f3(pr['a_pr_auc'])})")
        if better:
            out.append("training made the small Qwen " + " and ".join(better))
    if p3 and p3["decision"] == "b_better":
        d = c.delta(p3, "recall")
        if d and d["ci"] and d["ci"][1] < 0:
            out.append("the look-alike-rich arm had lower recall at its dev-chosen threshold (★3)")
    return out


def recall_change(c: Ctx, pid: str = "P1") -> str | None:
    """'no detectable change in recall (Δ −0.015, CI −0.126 to +0.104)' when the primary's recall interval includes 0."""
    d = c.delta(c.prim(pid), "recall") if c.prim(pid) else None
    if not d or not d.get("ci") or _significant(d):
        return None
    return f"no detectable change in recall (Δ {sg(d['value'], 3)}, CI {sg(d['ci'][0], 3)} to {sg(d['ci'][1], 3)})"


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
    the registered evaluation (dev thresholds, freeze, test notes scored once by the frozen systems) and Stage 2. Slide 3 draws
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
               ("2  Scenario", "actions + entity-matched look-alikes; labels fixed first", None),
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
              ("Test", f"{c.v(n_test, 'test notes')} notes, {TEST_USE_SHORT}", None),
              ("Stage 2", "omissions in letters (synthetic, exploratory)", None)]
        kick = ("SYNTHETIC NOTES · training data and controlled tests", "REAL NOTES · MTSamples, evaluation only",
                "UNLABELLED REAL NOTES · LLM distillation (D), exploratory",
                "MODELS AND REGISTERED EVALUATION · the same statements for every system")
    else:
        syn = [("1  Knowledge base", f"{c.v(kb.get('archetypes'), 'KB')} archetypes", None),
               ("2  Scenario", "actions + look-alikes, labels fixed first", None),
               ("3  LLM writes", "Gemma-4 · gpt-oss", None),
               ("4  Checks + audit", f"v1: {syn_n}", None), v2]
        real = [select, ("Preprocess", f"{c.v(c.real_total('statements'), 'real statements')} statements", None), judges]
        dist = [("Pool", f"{c.v(pc_.get('kept_notes'), 'D pool manifest')} unlabelled consults", None),
                ("Teacher · Llama-70B", f"labels {c.v(pc_.get('statements'), 'D pool manifest')} statements", None),
                ("Student · BERT-D", "synthetic + pseudo-labels", None)]
        ev = [("Classify", "BERT · Qwen + LoRA · BERT-D · LLMs", None),
              ("Thresholds", f"max F2, {c.v(n_dev, 'dev notes')} dev notes", None), ("Freeze", "systems hashed", None),
              ("Test", f"{c.v(n_test, 'test notes')} notes, scored once", None),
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
    s = d.content_slide("Data: train on synthetic notes, evaluate on real ones",
                        f"Real notes: {c.v(n_dev, 'dev notes')} dev (thresholds) and {c.v(n_test, 'test notes')} test, "
                        f"{TEST_USE}", SEC["data"])
    y = draw_pipeline(d, s, c, top=1.72)
    d.caption(s, 0.65, y - 0.06, 12.0, "Entity-matched look-alikes: one drug as action, history and in-hospital order.",
              h=0.32, size=12)
    d.say(s, "Synthetic notes are generated from a knowledge base: a sampler fixes the actions and the look-alikes first, "
             "an LLM writes the note around them, and code plus a second LLM family check it; a revised data v2 was tested "
             "and rejected by its pre-set criteria. The look-alikes are entity-matched, so the same drug can appear as an "
             f"action and as history in one note. Real MTSamples notes are only evaluated: {c.n_dev()} dev notes set the "
             f"thresholds, and the {c.n_test()} test notes were scored once by the frozen final systems against labels "
             "from five AI judges, the second use of these notes after the midterm. Unlabelled real consults, labelled by "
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


# ------------------------------------------------------------------------------------------------ 3 · methodology
def s_panel(d: FinalDeck, c: Ctx):
    s = d.content_slide(f"Reference labels: {NUM_WORDS[len(F.JUDGES)]} AI judges, checked on known labels",
                        "Every statement of the 80 real notes · blind round 0 → up to 3 deliberation rounds → majority "
                        "fallback · 'AI-panel labels', not human gold", SEC["data"])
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
    d.kicker(s, 5.25, 1.72, 7.4, "PANEL STATISTICS · x: share of statements (left), score 0–1 (right)")
    d.figure(s, c.figs.get("panel"), 5.4, 1.98, 7.1, 4.29, "AI-panel statistics (panel.stats: synthetic check, "
                                                         "then real dev and real test)")
    syn, dev, test = c.panel("syn"), c.panel("dev"), c.panel("test")
    runs = [{"t": "Checked first ", "bold": True, "color": D.NAVY}]
    if syn:
        k = syn["reference"]["final"]
        runs.append({"t": f"on {syn['n_notes']} synthetic notes with known labels (no acceptance threshold registered): "
                          f"CRITICAL recall {f3(k['critical']['recall'])}, precision {f3(k['critical']['precision'])}. "})
    else:
        runs.append(d.pend_run("synthetic check statistics"))
        runs.append({"t": " "})
    if dev or test:
        runs.append({"t": "Real notes: round-0 Fleiss κ " + " / ".join(
            f"{f3(x['round0']['fleiss_kappa_6way'])} ({n})" for n, x in (("dev", dev), ("test", test)) if x)})
        if test:
            res = test.get("resolution") or {}
            fb = res.get("fallback") or {}
            n_disp = res.get("disputed_after_round0")
            if n_disp is not None:
                majority = (fb.get("majority") or 0) + (fb.get("majority_tiebreak") or 0)
                runs.append({"t": f"; {'all ' if not majority else ''}{n_disp:,} test disputes resolved"
                                  + (" by consensus, none by majority vote" if not majority else
                                     f", {majority:,} by the majority fallback")})
        else:
            runs.append({"t": "; test "})
            runs.append(d.pend_run("test-phase panel statistics"))
        runs.append({"t": ". "})
    runs.append({"t": "AI-made labels: one base model → correlated errors; instructor-approved (D41).", "color": D.SLATE})
    d.text(s, 0.65, 6.3, 12.0, 0.65, [runs], size=12)
    t_line = ""
    if test and not sum(((test.get("resolution") or {}).get("fallback") or {}).get(k) or 0
                        for k in ("majority", "majority_tiebreak")):
        t_line = (f"On the test notes the five judges agreed at once on {pc(test['round0']['unanimous_6way']['rate'])} of the "
                  "statements, and every dispute was settled by consensus. ")
    d.say(s, f"Human labels for all {c.v(c.real_total('statements'), 'real statements')} real statements were not "
             "feasible, so a panel of five LLM judges with distinct "
             "clinical roles labels every statement, blind at first; disagreements are deliberated with arguments for up to "
             "three rounds, then a fixed majority rule decides. Before any real note, we checked the same procedure on "
             f"synthetic notes whose labels we know, without a registered acceptance threshold. {t_line}These are AI-made "
             "labels, not human gold: all judges share one base model, and the course instructor approved the panel in "
             "place of human labels.",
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
                            "outcome", SEC["data"])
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
                        SEC["data"])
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
    fz = c.freeze()
    reads = c.inp.test_reads()
    from consulttrace.eval import final_analysis as FA
    n_boot = ((c.fa or {}).get("settings") or {}).get("n_boot", FA.N_BOOT)
    beta = ((c.fa or {}).get("settings") or {}).get("beta", 2)
    later = [x for x in regs if clean and x["amendment"] > clean["amendment"]]
    sub = (f"Registered before any new label, data or model · {plural(len(later), 'later amendment')} · "
           f"{plural(n_ots, 'timestamp proof')}" if clean
           else d.pend("registration log (logs/preregistration.log)"))
    s = d.content_slide("Method: F2, dev-only thresholds, registration, then a freeze", sub, SEC["method"])
    # left: what is measured and how it is decided
    d.rect(s, 0.65, 1.8, 6.6, 1.12, fill=D.PANEL, border=D.BORDER)
    d.kicker(s, 0.82, 1.86, 6.3, f"METRIC · F2 OF CRITICAL (β = {beta})")
    d.text(s, 0.82, 2.15, 6.3, 0.75, "β = 2 weighs recall above precision (weight 4 in the harmonic mean): a missed "
                                     "action can harm a patient; a false alarm costs time.", size=12.5)
    d.rect(s, 0.65, 3.04, 6.6, 1.0, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, 0.82, 3.1, 6.3, "THRESHOLDS · DEV NOTES ONLY")
    d.text(s, 0.82, 3.39, 6.3, 0.62, f"Max F2 on the {c.n_dev()} real dev notes (also variants, ★3 model).", size=12.5)
    d.rect(s, 0.65, 4.16, 6.6, 2.74, fill=D.PANEL, border=D.BORDER)
    d.kicker(s, 0.82, 4.22, 6.3, f"THREE REGISTERED PRIMARIES (ΔF2, {c.lvl()})")
    prim = [("★1", "LoRA-Qwen − its untrained twin", "does training help?"),
            ("★2", "BERT − Llama-70B", "small trained vs big prompted"),
            ("★3", "with − without look-alikes", "do look-alikes help?")]
    for i, (k, a, q) in enumerate(prim):
        y = 4.55 + i * 0.5
        d.text(s, 0.82, y, 0.55, 0.45, k, size=16, bold=True, color=D.TEAL)
        d.text(s, 1.35, y + 0.04, 5.8, 0.42, [[{"t": a, "bold": True, "color": D.NAVY}, {"t": f": {q}", "color": D.SLATE}]],
               size=13)
    d.text(s, 0.82, 6.08, 6.3, 0.75, f"Paired note-level bootstrap ({n_boot:,}×): significant only if the interval "
                                     "excludes 0. All else exploratory.", size=12)
    # right: the timeline that keeps the test notes clean
    d.kicker(s, 7.45, 1.82, 5.2, "TIMELINE")
    test = c.panel("test")
    steps = [(when(clean["time"]) if clean else None, "protocol v2.1 registered (primaries since 28–29 Nov)",
              "registration log"),
             (when(fz.get("created_at")), f"{fz['n']} prediction folders frozen" if fz.get("n") else "systems frozen",
              "freeze manifest"),
             (when((test or {}).get("created_at")), "test labels frozen", "test-phase panel statistics"),
             (when((c.fa or {}).get("created")) if c.fa and not c.inp.dry_run else None,
              "scored once by the frozen systems", "final analysis")]
    y = 2.16
    for i, (t, what, need) in enumerate(steps):
        d.rect(s, 7.45, y, 5.2, 0.72, fill=D.PANEL_TEAL if i % 2 == 0 else D.WHITE, border=D.BORDER_TEAL)
        if t:
            body = [[{"t": t, "bold": True, "color": D.TEAL}], [{"t": what, "color": D.NAVY}]]
        elif c.fa and not c.inp.dry_run:
            body = [[{"t": what, "color": D.NAVY}]]
        elif c.inp.dry_run:   # a dev dry run happens before the test labels and the final run exist
            body = [[{"t": what, "color": D.NAVY}], [{"t": "not yet (dev dry run)", "color": D.SLATE, "size": 12}]]
        else:
            body = [[{"t": what, "color": D.NAVY}], [d.pend_run(need, 12)]]
        d.text(s, 7.6, y + 0.04, 4.95, 0.64, body, size=13, anchor="m")
        if i < len(steps) - 1:
            d.rect(s, 9.9, y + 0.75, 0.3, 0.16, fill=D.TEAL, border=None, shape=MSO_SHAPE.DOWN_ARROW)
        y += 0.94
    d.text(s, 7.45, y + 0.02, 5.2, 0.6, f"Second use of the {c.n_test()} test notes (first: midterm, silver).",
           size=12, color=D.SLATE)
    jac, th = c.near_dup()
    lock = ((f"The test lock logged {plural(reads, 'read')} of the test labels"
             + (f", and the unlabelled notes of D were checked for near-duplicates of the annotated notes (maximum 5-gram "
                f"Jaccard {f2(jac)}, cut-off {f2(th, 1)})" if jac is not None and th else "") + ". ")
            if reads is not None else "")
    d.say(s, f"F2 weighs recall above precision, because for this use a missed action item matters more than a "
             f"false alarm. Thresholds and every model choice use only the {c.n_dev()} dev notes; the prompted LLMs give "
             "their answers directly. The plan with its three primaries was registered before any new label, data or "
             "model (the primaries themselves since 28–29 November), the systems were frozen and hashed before the test labels "
             "existed, and the frozen final systems were "
             f"then scored once. {lock}The {c.n_test()} test notes were already scored at the midterm with silver labels, "
             "so this is their second use, which we disclose.",
          "configs/primary_comparisons.yaml, docs/research_protocol_v2_1.md, logs/preregistration.log, logs/registration/, "
          "results/final_freeze_manifest.json, data/real/panel/test/final/stats.json (created_at), "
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


CYCLES = ("Reference labels", "Training data", "Model tuning", "Scoring bug", "Ablation design", "Real-data gap")


def s_cycles(d: FinalDeck, c: Ctx):
    s = d.content_slide(f"{_cap(NUM_WORDS[len(CYCLES)])} improvement cycles: evidence → fix → decision",
                        f"Decided before any test label · effects on test: slide {NUM.get('s_cycles_test', '?')}",
                        SEC["cycles"])
    sa, syn = c.inp["silver_agreement"] or {}, c.panel("syn")
    vals = F.v2_values(c.inp) or {}
    vd, pil = c.inp.v2_verdict(), c.inp.v2_pilots()
    ip, fp, _ = _error_counts(c)
    vt = variant_names_short(c)
    inv = _invariance(c)
    ch3 = c.inp.p3_choice().get("chosen")
    pool = (c.inp["pool"] or {}).get("counts") or {}
    r_lab = (f"recall {f3(syn['reference']['final']['critical']['recall'])} on known labels" if syn
             else d.pend("panel validation stats"))
    c1 = vals.get("C1") or {}
    ev_data = (f"Timing cue on {pc(c1.get('v1'))} of actions (real: {pc(c1.get('real'))}); few in-hospital plans"
               if c1.get("v1") is not None else d.pend("acceptance.json (v1 values)"))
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
    r_abl = f"★3 registered, on {m3} (dev PR-AUC)" if m3 else "★3 registered; " + d.pend("ablation model choice")
    bd, ll = c.dry_op("bert"), c.dry_op("llama")
    ev_d = (f"Dev F2: BERT {f2(bd['f2'])}, Llama-70B {f2(ll['f2'])}" if bd and ll
            else "Trained models vs prompted Llama-70B on dev")
    fix_d = f"S: dev notes in training; D: Llama labels {c.v(pool.get('statements'), 'D pool manifest')} real statements"
    body = [[f"Silver: one LLM twice (κ {f2(sa.get('kappa_6way'))})" if sa else d.pend("silver agreement"),
             "5-judge AI panel", r_lab],
            [ev_data, fix_data, r_data],
            [ev_model, "T1: smoothing, epochs; T2: in-hospital weights, oversampling", r_model],
            [ev_bug, "float32 re-scoring", r_bug],
            ["Unmatched arms, one seed", "Matched arms, 3 seeds", r_abl],
            [ev_d, fix_d, "registered, exploratory (95%)"]]
    rows = [["Cycle", "Evidence", "Fix", "Decided before the test"]] + [[name] + cells for name, cells in zip(CYCLES, body)]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[1.6, 3.9, 3.3, 3.2], font=12, row_h=0.66, header_h=0.34,
            bold_first_col=True)
    inc = incidents_text(c)
    if inc:
        d.rect(s, 0.65, 6.3, 12.0, 0.55, fill=D.WHITE, border=D.AMBER, line_w=1.2)
        d.text(s, 0.82, 6.33, 11.7, 0.49, [inc], size=12, anchor="m")
    d.say(s, "Six cycles, each from evidence to a fix to a decision taken before any test label existed. Silver labels "
             "from one LLM became a five-judge panel checked on known labels; the EDA's timing-word shortcut led to data v2, "
             "which fixed the cues but failed its pre-set realism test on both pilots and was rejected. The largest source "
             "of dev false alarms, in-hospital plans, led to a tuning grid whose winner was chosen on dev; a batch-size "
             "scoring bug was fixed; "
             "the look-alike ablation became a matched, registered comparison; and the gap to the prompted LLM led to two "
             "ways of adding real notes, S and D. The next slides show data v2 and what each cycle did on the test notes.",
          "data/real/annotation/agreement.json; panel stats; data/synthetic/v2/acceptance.json (decision, pilot_history); "
          "error_taxonomy.json; variant_choice.json and ablation_model_choice.json (dev-only choices); "
          "experiment_logs (batch-invariance check); results/final/dev_dry_run (dev evidence for D); "
          "data/real/distill/pool_manifest.json; docs/run_log.md.")


def variant_names_short(c: Ctx) -> str | None:
    """'BERT-T1, LoRA v1': the final variant of each trained model (dev rule)."""
    vc = c.inp.variant_choice()
    out = []
    for k in ("bert_best", "lora_best"):
        ch = (vc.get(k) or {}).get("chosen")
        if ch:
            out.append(("LoRA" if k.startswith("lora") else "BERT") + " v1" if ch in ("bert", "lora")
                       else F.DISPLAY.get(ch, (None, ch))[1])
    return ", ".join(out) or None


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


def results_title(c: Ctx) -> str:
    """'No trained model was significantly better than a prompted LLM on F2' when the highest F2 is a prompted LLM's and no
    comparison shows a trained system significantly ahead of a prompted one; otherwise the plain ranking."""
    best, n = c.best(), c.n_eval_notes()
    if not best:
        return "Main results: every system on the real test notes"
    if c.inp.family(best) == "prompted" and c.trained_beat_prompted() is False and not c.inp.dry_run:
        return "No trained model was significantly better than a prompted LLM on F2"
    return f"{c.inp.short(best)} has the highest F2 ({f3(c.f2_of(best))}) on the {n} {c.eval_words()} notes"


def _sec_delta(c: Ctx, a: str, b: str, m: str = "f2") -> tuple[dict | None, dict]:
    """(the exploratory comparison A − B, its delta record for metric m) or (None, {})."""
    r = c.sec(a, b)
    return r, (((r or {}).get("result") or {}).get("delta") or {}).get(m) or {}


def s_results_main(d: FinalDeck, c: Ctx):
    best, base = c.best(), c.inp.baseline()
    s = d.content_slide(results_title(c), f"F2, recall and precision (0–1) with 95% intervals · AI-panel labels · ★ highest "
                                          f"F2 · baseline: {c.inp.short(base)} · trained models: seed ensembles (13–15)",
                        SEC["results"])
    _dry_banner(d, c, s)
    d.figure(s, c.figs.get("main_results"), 0.65, 1.72, 12.0, 4.45, "final analysis (results/final/final_analysis.json, "
                                                                   "after the systems freeze and the test panel labels)")
    bt = c.best_trained()
    mb, mt = c.m(base), c.m(bt) if bt else None
    talk = []
    if best and bt and mb and mt:
        r, dl = _sec_delta(c, bt, base)
        ns = bool(r and r["direction"] == "no_significant_difference")
        runs = [{"t": "F2: ", "bold": True, "color": D.NAVY},
                {"t": f"our best trained, {c.inp.short(bt)}, {f3(mt['f2'])} vs {c.inp.short(base)} {f3(mb['f2'])}"
                      + (f" ({sg(dl['value'], 3)} {ci(dl.get('ci95'), True, 3)}: no significant difference detected)" if ns
                         else f" ({sg(dl['value'], 3)} {ci(dl.get('ci95'), True, 3)})" if dl else "")
                      + (f"; {c.inp.short(best)} highest ({f3(c.f2_of(best))})." if best != bt else ".")}]
        rr, dr = _sec_delta(c, bt, base, "recall")
        if rr and dr.get("ci95") and _significant({"ci": dr["ci95"]}):
            runs += [{"t": "  Exploratory: ", "bold": True, "color": D.NAVY},
                     {"t": f"{c.inp.short(bt)}'s recall is {'higher' if dr['value'] > 0 else 'lower'} ({f3(mt['recall'])} vs "
                           f"{f3(mb['recall'])}, {sg(dr['value'], 3)} {ci(dr['ci95'], True, 3)}) at {mt['fp_per_note']:.2f} vs "
                           f"{mb['fp_per_note']:.2f} false alarms per note."}]
        d.text(s, 0.65, 6.24, 12.0, 0.66, [runs], size=12.5)
        if c.trained_beat_prompted() is False and c.inp.family(best) == "prompted":
            talk.append("No model trained on our synthetic notes was significantly better than a prompted LLM on F2.")
        talk.append(f"{c.inp.short(best)} has the highest F2, {f3(c.f2_of(best))}; our best trained system, "
                    f"{c.inp.short(bt)}, reaches {f3(mt['f2'])} against {f3(mb['f2'])} for the prompted {c.inp.short(base)} "
                    "baseline" + (", and no significant difference was detected between them." if ns else "."))
        vs_best = [(n, c.sec(n, best)) for n in ("bert", bt) if n != best]
        vs_best = [(n, r_) for n, r_ in vs_best if r_]
        if vs_best:
            sig = [c.inp.short(n) for n, r_ in vs_best if r_["direction"] == "b_better"]
            ns_ = [c.inp.short(n) for n, r_ in vs_best if r_["direction"] == "no_significant_difference"]
            talk.append(f"Exploratory: {c.inp.short(best)} is significantly above {' and '.join(sig) or 'none of them'}"
                        + (f" but not significantly above {' and '.join(ns_)}" if ns_ else "") + ".")
        if rr and dr.get("ci95") and _significant({"ci": dr["ci95"]}):
            talk.append(f"Also exploratory: {c.inp.short(bt)}'s recall is significantly higher than {c.inp.short(base)}'s, "
                        f"at {mt['fp_per_note']:.1f} instead of {mb['fp_per_note']:.1f} false alarms per note; with only "
                        f"{pc(mt['n_critical'] / mt['n_statements'], 1)} of the statements critical, F2 separates the systems "
                        "poorly, so false alarms per note carry much of the practical difference.")
    talk.append("Each row shows F2, recall and precision with 95% bootstrap intervals; trained systems use a threshold "
                "chosen on the dev notes, the prompted LLMs give their answers directly.")
    d.say(s, " ".join(talk[:5]),
          "results/final/final_analysis.json → systems.<name>.metrics.real_test.operating_points, secondary (best trained "
          "− baseline: F2 and recall); figure visuals/result_figures/fig_main_results.png (final_figures.fig_main_results).")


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
                            SEC["interp"])
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, f"concrete examples — results/final/examples/ ({'; '.join(probs)}); "
                                               "python -m consulttrace.report.final_examples", size=14)
        d.say(s, "This slide shows one synthetic note through the final systems and two failures on real dev notes. It is "
                 "filled in from the example files.", "results/final/examples/")
        return
    names = {r: ex_name(syn, r) for r in EX_ROLES}
    s = d.content_slide(examples_title(syn), "P(CRITICAL), mean of 3 seeds · ✓ right ✗ wrong at the real-dev threshold",
                        SEC["interp"])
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
    d.kicker(s, 0.65, y + 0.12, 12.0, "REAL DEV FAILURES · paraphrased")
    y += 0.42
    h = min(1.12, (6.95 - y - 0.1 * (len(cases) - 1)) / max(1, len(cases)))
    for x in cases:
        d.rect(s, 0.65, y, 12.0, h, fill=D.PANEL, border=D.BORDER)
        d.text(s, 0.78, y + 0.06, 1.85, 0.3, ERROR_WORD.get(x["error"], x["error"]), size=12, bold=True, color=BAD)
        d.chip(s, 0.78, y + 0.38, 1.8, x["panel_label"], h=0.32, size=11)
        d.text(s, 0.78, y + h - 0.34, 1.85, 0.28, f"{x['note_id']} · {_section_text(x.get('section'))}", size=11,
               color=D.SLATE)
        d.text(s, 2.7, y + 0.06, 6.45, 0.5, f"“{x['paraphrase']}”", size=12, italic=True, color=D.NAVY)
        d.text(s, 2.7, y + 0.56, 6.45, h - 0.6, [[{"t": "Hypothesis (not tested): ", "bold": True, "color": AMBER_DARK},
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
                f"{TYPE_SING.get(fooled[0]['label'], 'look-alike')}, the look-alike type that is the largest source of false "
                "alarms on real notes"
                f"{smooth}. " if fooled else f"Both models get all {len(main)} statements right{smooth}. ")
             + "Below, failures of the same systems on real dev notes, in our own words: the statement, the panel's label, "
               "both scores and our reading of the likely cause, a hypothesis rather than a tested cause.",
          "results/final/examples/syn_example.json and dev_cases.json (python -m consulttrace.report.final_examples: the "
          "final variants' seed ensembles scored as in the final analysis; synthetic dev and real_dev predictions only); "
          "every case in full: backup.")


P_TITLE = {"P1": {"a_better": "training helps", "b_better": "training hurts"},
           "P2": {"a_better": "BERT better than Llama-70B", "b_better": "Llama-70B better than BERT"},
           "P3": {"a_better": "look-alike-rich arm higher F2", "b_better": "look-alike-rich arm lower F2"}}


def primary_title(ps: dict) -> str:
    """'★1, ★2: no significant difference; ★3: look-alike-rich arm lower F2' from the registered decisions."""
    if not all(ps.values()):
        return "Registered answers: the three primary comparisons"
    ns = [k for k, p in ps.items() if p["decision"] == "no_significant_difference"]
    parts, done = [], False
    for k, p in ps.items():
        if p["decision"] != "no_significant_difference":
            parts.append(f"★{k[1]}: {P_TITLE[k][p['decision']]}")
        elif not done:
            parts.append(", ".join(f"★{x[1]}" for x in ns) + ": no significant difference")
            done = True
    return "; ".join(parts)


def _significant(dl: dict | None) -> bool:
    ci_ = (dl or {}).get("ci")
    return bool(ci_) and (ci_[0] > 0 or ci_[1] < 0)


def p3_composition(c: Ctx) -> dict | None:
    return composition(c.inp)


def composition(inp: F.Inputs) -> dict | None:
    """The ★3 training sets from the experiment logs (seed 13): {"with": (planted look-alikes, negatives) of the
    with-look-alikes arm, "v1": (the same look-alikes, negatives) of the registered v1 model, "n": arm size}."""
    p3 = inp.primary("P3") or {}
    model = "lora" if str(p3.get("a") or "lora").startswith("lora") else "bert"
    wl = inp.explogs.get(f"{model}_Lwith_v1_s13") or {}
    v1 = inp.explogs.get("qwen2.5-1.5b_lora" if model == "lora" else "bioclinicalbert") or {}
    e = (wl.get("train_set") or {}).get("examples") or {}
    if not (e.get("n") and e.get("n_pos") is not None and e.get("n_planted_lookalike") is not None):
        return None
    out = {"with": (e["n_planted_lookalike"], e["n"] - e["n_pos"]), "n": e["n"], "v1": None}
    look_v1 = (wl.get("train_set") or {}).get("lookalikes")
    n_v1, pos_v1 = v1.get("n_train_examples") or v1.get("n_train"), v1.get("n_pos")
    if look_v1 is not None and n_v1 and pos_v1 is not None:
        out["v1"] = (look_v1, n_v1 - pos_v1)
    return out


def share(x: tuple | None) -> str:
    return pc(x[0] / x[1]) if x and x[1] else "—"


def primary_extra(c: Ctx, pid: str, p: dict) -> list[list[dict]]:
    """What the forest plot does not show, labelled exploratory: false alarms per note and the threshold-free PR-AUC (95%)
    of A and B; for ★3 the composition of the look-alike-rich arm first."""
    a, b = c.m(p["a"]) or {}, c.m(p["b"]) or {}
    arrow = pid == "P1"   # ★1 reads untrained → trained, like its F2 pair
    pair = (lambda x, y, f: f"{f(y)} → {f(x)}") if arrow else (lambda x, y, f: f"{f(x)} vs {f(y)}")
    out = []
    comp = p3_composition(c) if pid == "P3" else None
    if comp:
        out.append([{"t": f"{share(comp['with'])} of its negatives are look-alikes"
                          + (f" (v1: {share(comp['v1'])})" if comp["v1"] else ""), "color": D.NAVY}])
    elif a.get("fp_per_note") is not None and b.get("fp_per_note") is not None:
        out.append([{"t": "Exploratory: ", "bold": True, "color": D.SLATE},
                    {"t": "false alarms/note ", "color": D.SLATE},
                    {"t": pair(a["fp_per_note"], b["fp_per_note"], lambda v: f"{v:.2f}"), "bold": True, "color": D.NAVY}])
    pr = (p.get("reported_next_to_it") or {}).get("pr_auc") or {}
    dpr = pr.get("delta_pr_auc") or {}
    lead = [{"t": "Exploratory: ", "bold": True, "color": D.SLATE}] if comp else []
    if pr.get("a_pr_auc") is not None and pr.get("b_pr_auc") is not None and dpr.get("ci95"):
        sig = _significant({"ci": dpr["ci95"]})
        out.append(lead + [{"t": "PR-AUC ", "color": D.SLATE},
                           {"t": pair(pr["a_pr_auc"], pr["b_pr_auc"], f3), "bold": True, "color": D.NAVY},
                           {"t": f" ({sg(dpr['value'], 3)} {ci(dpr['ci95'], True, 3)})" if sig else " (n.s.)",
                            "color": D.SLATE}])
    elif pid == "P2" and p["result"]["a"].get("recall") is not None:
        dr = c.delta(p, "recall")
        out.append([{"t": "Recall ", "color": D.SLATE},
                    {"t": f"{f3(p['result']['a']['recall'])} vs {f3(p['result']['b']['recall'])}", "bold": True,
                     "color": D.NAVY},
                    {"t": "" if _significant(dr) else " (n.s.)", "color": D.SLATE}])
    return out


def primary_sentences(c: Ctx, ps: dict) -> str:
    """The talk's sentences on the three primaries, from their decisions and numbers (no abbreviations that end a
    sentence early; exploratory support labelled as such)."""
    out = []
    p1, p2, p3 = ps.get("P1"), ps.get("P2"), ps.get("P3")
    if p1:
        r = p1["result"]
        s1 = f"★1: training the small Qwen on our synthetic notes moved F2 from {f3(r['b']['f2'])} to {f3(r['a']['f2'])}"
        s1 += {"no_significant_difference": ", but the interval includes zero, so no significant difference was detected",
               "a_better": ", a significant gain", "b_better": ", a significant loss"}[p1["decision"]]
        eff = [x for x in training_effects(c) if x.startswith("training made")]
        rc = recall_change(c, "P1")
        if eff:
            s1 += ("; exploratory, not the registered decision: precision and PR-AUC rose"
                   + (", with no detectable change in recall" if rc else ""))
        out.append(s1 + ".")
    if p2:
        r, a, b = p2["result"], c.m(p2["a"]) or {}, c.m(p2["b"]) or {}
        s2 = (f"★2: trained BERT {f3(r['a']['f2'])} against prompted Llama-70B {f3(r['b']['f2'])}, "
              + {"no_significant_difference": "no significant difference detected", "a_better": "BERT significantly better",
                 "b_better": "Llama-70B significantly better"}[p2["decision"]])
        dr = c.delta(p2, "recall")
        if a.get("fp_per_note") and b.get("fp_per_note") and a["fp_per_note"] > b["fp_per_note"]:
            k = round(a["fp_per_note"] / b["fp_per_note"])
            s2 += ("; BERT's recall point estimate is higher, not significantly," if r["a"]["recall"] > r["b"]["recall"]
                   and not _significant(dr) else ";") + f" and it raises about {NUM_WORDS.get(k, str(k))} times the false alarms"
        out.append(s2 + ".")
    if p3:
        s3 = {"b_better": "★3, a negative result reported as registered: at the thresholds set on the dev notes, the arm "
                          "trained on a look-alike-rich set had the lower F2",
              "a_better": "★3: at the thresholds set on the dev notes, the look-alike-rich arm had the higher F2",
              "no_significant_difference": "★3: no significant difference detected between training with and "
                                           "without look-alikes"}[p3["decision"]]
        out.append(s3 + (f"; slide {NUM.get('s_lookalikes', '?')} gives the context it needs." if p3["decision"] != "no_significant_difference"
                         else "."))
    return " ".join(out)


def s_results_primary(d: FinalDeck, c: Ctx):
    ps = {k: c.prim(k) for k in ("P1", "P2", "P3")}
    ch = c.inp.p3_choice().get("chosen")
    s = d.content_slide(primary_title(ps), f"ΔF2 = A − B on the {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} "
                                           f"notes · {c.lvl()} Bonferroni · only ΔF2 decides; Δ recall, Δ precision: "
                                           f"exploratory · ★3 on {c.v({'lora': 'LoRA', 'bert': 'BERT'}.get(ch), 'choice', '{}')}",
                        SEC["results"])
    _dry_banner(d, c, s)
    kick = {"P1": "★1 SAME QWEN: TRAINED vs UNTRAINED", "P2": "★2 TRAINED BERT vs PROMPTED LLAMA",
            "P3": "★3 WITH vs WITHOUT LOOK-ALIKES"}
    for i, pid in enumerate(("P1", "P2", "P3")):
        x = 0.65 + i * 4.05
        p = ps[pid]
        d.rect(s, x, 1.78, 3.9, 2.24, fill=D.PANEL, border=D.BORDER)
        d.kicker(s, x + 0.17, 1.85, 3.6, kick[pid])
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
        big = (f"{f3(r['b']['f2'])} → {f3(r['a']['f2'])}" if pid == "P1" else f"{f3(r['a']['f2'])} vs {f3(r['b']['f2'])}")
        what = {"P1": "F2, untrained → trained", "P2": "F2, BERT vs Llama-70B",
                "P3": f"F2, with vs without ({'LoRA' if str(p['a']).startswith('lora') else 'BERT'})"}[pid]
        d.text(s, x + 0.17, 2.1, 3.6, 0.55, big, size=26, bold=True, color=col)
        d.text(s, x + 0.17, 2.63, 3.6, 0.27, what, size=11, color=D.SLATE)
        dec = decision_short(pid, p) + (" detected" if p["decision"] == "no_significant_difference" else "")
        d.text(s, x + 0.17, 2.9, 3.6, 0.5, [[{"t": f"ΔF2 {sg(dl['value'], 3)} {ci(dl['ci'], True, 3)}", "bold": True,
                                              "color": D.NAVY}],
                                            [{"t": f"→ {dec}", "bold": True, "color": col}]], size=12)
        extra = primary_extra(c, pid, p)
        if extra:
            d.text(s, x + 0.17, 3.42, 3.6, 0.56, extra, size=11)
    d.figure(s, c.figs.get("primary_forest"), 0.65, 4.13, 12.0, 2.75, "primary comparisons (final_analysis.json → primary)")
    d.say(s, f"The three registered comparisons, each decided on F2 alone with a {c.lvl()} interval. "
             + primary_sentences(c, ps)
             + " A non-significant result is not evidence of equivalence.",
          "final_analysis.json → primary[].result.delta.{f2,recall,precision}.ci_primary, decision, reported_next_to_it "
          "(pr_auc); systems.*.fp_per_note; results/experiment_logs/lora_Lwith_v1_s13.json and qwen2.5-1.5b_lora.json "
          "(training-set composition); primary_3_model_choice.")


def _top_fp_type(c: Ctx) -> tuple[str | None, int, int]:
    rows = [r for r in c.inp.main_rows() if r.m.get("fp_by_type")]
    if not rows:
        return None, 0, 0  # no final analysis yet
    tot = {t: sum((r.m["fp_by_type"].get(t) or {}).get("fp", 0) for r in rows) for t in F.LOOKALIKES}
    top = max(tot, key=tot.get)
    k = sum(max(F.LOOKALIKES, key=lambda t: (r.m["fp_by_type"].get(t) or {}).get("fp", 0)) == top for r in rows)
    return top, k, len(rows)


TYPE_SHORT = {"INPATIENT_PLAN": "in-hospital plans", "DONE_INPATIENT": "treatments given", "HISTORY": "history",
              "RULED_OUT": "ruled-out diagnoses", "OTHER": "other statements"}


def training_by_type(c: Ctx) -> dict | None:
    """★1's pair (trained LoRA vs its untrained twin): false alarms per look-alike type, the types where training cut them
    by half or more, and the type it barely moved. {top, pairs [(type, twin, trained)], halved, top_pair, top_ratio}."""
    p1 = c.inp.primary("P1") or {}
    a, b = c.m(p1.get("a") or "lora"), c.m(p1.get("b") or "lora_twin")
    top, _, _ = _top_fp_type(c)
    if not (a and b and top and a.get("fp_by_type") and b.get("fp_by_type")):
        return None
    fp = lambda m, t: (m["fp_by_type"].get(t) or {}).get("fp", 0)  # noqa: E731
    pairs = [(t, fp(b, t), fp(a, t)) for t in ("HISTORY", "DONE_INPATIENT", "OTHER", "RULED_OUT", "INPATIENT_PLAN")
             if t != top and fp(b, t) >= 10]
    tp = (top, fp(b, top), fp(a, top))
    return {"top": top, "pairs": pairs, "halved": bool(pairs) and all(y <= 0.55 * x for _, x, y in pairs), "top_pair": tp,
            "top_ratio": tp[2] / tp[1] if tp[1] else None}


def hardest_action(c: Ctx) -> tuple[str, int, list[tuple[str, float]]] | None:
    """(subtype, n, [(system, recall)]) of the action type with the lowest mean recall over the key systems (best, best
    trained, baseline, BERT) among types with at least 5 statements."""
    names = [n for n in dict.fromkeys(F.key_systems(c.inp) + ["bert"]) if c.m(n)]
    subs = {}
    for n in names:
        for k, v in (c.m(n).get("recall_by_subtype") or {}).items():
            if (v.get("n") or 0) >= 5 and v.get("recall") is not None:
                subs.setdefault(k, []).append((n, v["recall"], v["n"]))
    if not subs:
        return None
    k = min(subs, key=lambda s: sum(x[1] for x in subs[s]) / len(subs[s]))
    return k, subs[k][0][2], [(n, r) for n, r, _ in subs[k]]


def label_disagreement(c: Ctx, typ: str) -> tuple[int, int, bool] | None:
    """(panel–silver disagreements between CRITICAL and `typ` in either direction, all CRITICAL-vs-not disagreements, is
    that pair the largest?) on the evaluation split (final_analysis.json → label_agreement.<split>.confusion)."""
    conf = ((((c.fa or {}).get("label_agreement") or {}).get(c.inp.split) or {}).get("confusion")) or {}
    if not conf:
        return None
    pairs = {}
    for ref, row in conf.items():
        for sil, v in row.items():
            if (ref == "CRITICAL") != (sil == "CRITICAL") and v:
                other = sil if ref == "CRITICAL" else ref
                pairs[other] = pairs.get(other, 0) + v
    n = sum(pairs.values())
    k = pairs.get(typ, 0)
    return k, n, bool(pairs) and k == max(pairs.values())


def s_results_types(d: FinalDeck, c: Ctx):
    top, k, n = _top_fp_type(c)
    title = (f"{TYPE_PLURAL[top]} are the largest source of false alarms of "
             + ("every system" if k == n else f"{k} of {n} systems")
             if top else "Errors: false alarms by look-alike type, misses by action type")
    s = d.content_slide(title, f"Exploratory error analysis, {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes · "
                               "left: false alarms by the AI-panel label · right: recall per action type", SEC["interp"])
    _dry_banner(d, c, s)
    d.kicker(s, 0.65, 1.72, 6.5, "FALSE ALARMS PER SYSTEM, BY THE PANEL'S LABEL")
    d.figure(s, c.figs.get("fp_by_type"), 0.65, 2.0, 6.1, 3.97, "false alarms by type (final_analysis.json)")
    d.kicker(s, 7.1, 1.72, 5.55, "RECALL PER ACTION TYPE (SHARE FOUND)")
    d.figure(s, c.figs.get("recall_by_subtype_key"), 7.1, 2.0, 4.6, 2.7, "recall by CRITICAL subtype (final analysis)")
    ha = hardest_action(c)
    best = c.best()
    m = c.m(best) if best else None
    right = []
    if ha:
        sub, n_sub, recs = ha
        d.caption(s, 7.1, 4.72, 5.55, "cell = recall: share of the type's CRITICAL statements flagged", h=0.3, size=11)
        right.append([{"t": f"Hardest: {F.SUBTYPE_NAMES.get(sub, sub)} (n = {n_sub}): ", "bold": True, "color": D.NAVY},
                      {"t": ", ".join(f"{c.inp.short(x)} {f2(r)}" for x, r in recs) + "."}])
    if m and m.get("fn") is not None and m["fn"] > m.get("fp", 0):
        right.append([{"t": f"{c.inp.short(best)} ", "bold": True, "color": D.NAVY},
                      {"t": f"misses {m['fn']} of {m['n_critical']} action items ({pc(m['fn'] / m['n_critical'])}), more "
                            f"than its {m['fp']} false alarms."}])
    if right:
        d.text(s, 7.1, 5.05, 5.55, 0.92, right, size=12, space_after=3)
    tb = training_by_type(c)
    dis = label_disagreement(c, top) if top else None
    talk = []
    if tb:
        t0, x0, y0 = tb["top_pair"]
        lst = [f"{TYPE_SHORT[t_]} ({x} → {y})" for t_, x, y in tb["pairs"]]
        lst = ", ".join(lst[:-1]) + " and " + lst[-1] if len(lst) > 1 else (lst[0] if lst else "")
        runs = [{"t": "Training on synthetic notes ", "bold": True, "color": D.NAVY},
                {"t": f"{'roughly halved' if tb['halved'] else 'reduced'} the untrained Qwen's false alarms on {lst}"
                      + (f", but not on {TYPE_SHORT[t0]} ({x0} → {y0}). " if tb["top_ratio"] and tb["top_ratio"] >= 0.8
                         else f"; on {TYPE_SHORT[t0]}: {x0} → {y0}. ")}]
        if k == n and dis and dis[2]:
            runs += [{"t": "Consistent with, but not proof of, a synthetic shortcut: ", "bold": True, "color": D.NAVY},
                     {"t": f"the untrained model and the prompted LLMs show the same pattern, and {TYPE_SHORT[t0]} vs "
                           f"CRITICAL is also the largest panel–silver disagreement ({dis[0]} of {dis[1]})."}]
        d.text(s, 0.65, 6.02, 12.0, 0.88, [runs], size=12)
        talk.append(f"Exploratory: training on our synthetic notes cut the false alarms on the other look-alike types but "
                    f"not on {TYPE_SHORT[tb['top']]}.")
        if k == n and dis and dis[2]:
            talk.append("That fits a shortcut in our synthetic plan sections but does not single it out: the untrained "
                        "model and the prompted LLMs show the same pattern, and ward orders are also where the panel and "
                        "the silver labels disagree most, so their ambiguity and the reference uncertainty explain it "
                        "equally well.")
    if top and m:
        lo = c.m("lora")
        n_all = ((lo or m)["fp_by_type"].get(top) or {}).get("n", 0)
        n_top = (m["fp_by_type"].get(top) or {}).get("fp", 0)
        talk.insert(0, f"{TYPE_PLURAL[top]} are the largest source of false alarms of "
                       + ("every system" if k == n else f"{k} of {n} systems")
                       + (f": the LoRA model flags {(lo['fp_by_type'].get(top) or {}).get('fp', 0)} of the {n_all} in the "
                          f"test notes, and {n_top} of {c.inp.short(best)}'s {m['fp']} false alarms are "
                          f"{TYPE_PLURAL[top].lower()}." if lo else "."))
    if ha:
        talk.append(f"On the right, recall per action type: {F.SUBTYPE_NAMES.get(ha[0], ha[0])}s are the hardest, with only "
                    f"{ha[1]} in the test notes, and {c.inp.short(best)} misses more action items than it raises false "
                    "alarms." if m and m.get("fn", 0) > m.get("fp", 0) else
                    f"On the right, recall per action type: {F.SUBTYPE_NAMES.get(ha[0], ha[0])}s are the hardest.")
    d.say(s, " ".join(talk[:5]) if talk else "Where the false alarms come from, and which action types are missed.",
          "final_analysis.json → systems.*.metrics.real_test.operating_points.*.fp_by_type / recall_by_subtype / fn, "
          "label_agreement.real_test.confusion; figures fig_fp_by_type.png and fig_recall_by_subtype_key.png.")


def speedup(a: dict, b: dict) -> str:
    """'18.7×': how many times faster row a is than row b (seconds per note), one decimal."""
    return f"{b['s_per_note'] / a['s_per_note']:.1f}×"


def s_results_cost(d: FinalDeck, c: Ctx):
    rows = [r for r in F.latency_rows(c.inp) if r["system"]]
    lat = c.inp["latency"] or {}
    by = {r["system"]: r for r in rows}
    base = by.get(c.inp.baseline())
    nm = lambda r: c.inp.short(r["system"])  # noqa: E731
    if rows:
        fast, slow = min(rows, key=lambda r: r["s_per_note"]), max(rows, key=lambda r: r["s_per_note"])
        if base and base is not fast:
            title = f"Cost: {nm(fast)} needs {fast['s_per_note']:.1f} s per note, {speedup(fast, base)} faster than {nm(base)}"
        else:
            title = f"Cost: {nm(fast)} needs {fast['s_per_note']:.1f} s per note, {nm(slow)} {slow['s_per_note']:.0f} s"
    else:
        fast = None
        title = "Quality vs cost: latency and memory of the final systems"
    notes = lat.get("notes") or {}
    hw = ((lat.get("hardware") or {}).get("string") or "").split(",")[0]
    s = d.content_slide(title, (f"{notes.get('n_notes', '?')} real dev notes, one at a time after a warm-up · {hw} · $0 API: "
                                "every evaluated model runs locally" if lat else "Seconds per note, peak memory and weights "
                                "on disk, against F2 · local hardware, $0 API"), SEC["results"])
    d.kicker(s, 0.65, 1.72, 6.6, "QUALITY (F2, TEST) VS SPEED (SECONDS PER NOTE)")
    d.figure(s, c.figs.get("latency_vs_f2"), 0.65, 2.0, 6.6, 4.3, "latency × F2 (needs results/final/latency.json and "
                                                                 "the final analysis)")
    talk = ["Quality is not the only criterion: every evaluated model runs on one local machine, with no API cost."]
    if rows:
        t = [["System", "s / note", "peak GiB", "disk GiB"]]
        for r in sorted(rows, key=lambda r: r["s_per_note"]):
            t.append([c.inp.short(r["system"]), secs(r["s_per_note"]), f2(r["peak_gib"], 1), f2(r["disk_gib"], 1)])
        d.table(s, 7.5, 1.8, 5.15, t, col_w=[2.2, 1.0, 1.0, 0.95], font=11.5, row_h=0.4, bold_first_col=True)
        paras = []
        best = c.best()
        rb = by.get(best)
        if fast and base and fast is not base and c.f2_of(fast["system"]) is not None:
            r = c.sec(fast["system"], base["system"]) or next(
                (p for p in c.inp.primaries() if p.get("a") == fast["system"] and p.get("b") == base["system"]), None)
            dec = (r or {}).get("direction") or (r or {}).get("decision")
            ns = dec == "no_significant_difference"
            mem = (base["peak_gib"] / fast["peak_gib"]) if fast.get("peak_gib") and base.get("peak_gib") else None
            paras.append([{"t": f"{nm(fast)}: ", "bold": True, "color": D.NAVY},
                          {"t": f"{speedup(fast, base)} faster than {nm(base)}"
                                + (f" with 1/{mem:.0f} of its memory" if mem else "")
                                + (f", at an F2 not significantly different ({f3(c.f2_of(fast['system']))} vs "
                                   f"{f3(c.f2_of(base['system']))})." if ns else ".")}])
            talk.append(f"The {nm(fast)} ensemble scores a note in {secs(fast['s_per_note'])} seconds, {speedup(fast, base)} "
                        f"faster than {nm(base)}" + (f" with a seventeenth of its memory" if mem and round(mem) == 17 else "")
                        + (", at an F2 not significantly different from it." if ns else "."))
        if rb and rb is not fast and c.f2_of(best) is not None and rb.get("peak_gib"):
            paras.append([{"t": f"{nm(rb)}: ", "bold": True, "color": D.NAVY},
                          {"t": f"highest F2 ({f3(c.f2_of(best))}) at {secs(rb['s_per_note'])} s, but "
                                f"{rb['peak_gib']:.0f} GiB of memory."}])
            talk.append(f"{nm(rb)} has the highest F2 and needs {secs(rb['s_per_note'])} seconds per note, but about "
                        f"{rb['peak_gib']:.0f} GiB of memory.")
        paras.append([{"t": "Loading excluded (backup); shared GPU, so times are upper bounds; energy not measured.",
                       "color": D.SLATE}])
        d.text(s, 7.5, 2.25 + 0.4 * len(rows) + 0.15, 5.15, 2.0, paras, size=11.5, space_after=4)
    else:
        d.pending_box(s, 7.5, 1.8, 5.15, 4.2, f"latency benchmark ({F.REL['latency']}, eval.latency on the real dev notes)")
        talk.append("The scatter puts speed and F2 side by side.")
    d.say(s, " ".join(talk[:5]), "results/final/latency.json (consulttrace.eval.latency); F2, ★2 and the secondaries from "
                                 "final_analysis.json.")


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


SENS_NAME = {"silver": "silver labels", "panel_r0maj": "round-0 majority", "unanimous": "unanimous statements",
             "without_a1_decided": "without A1-decided", "screened_yes_notes": "screened-yes notes",
             "without_uncertain": "without uncertain"}


def sens_summary(c: Ctx) -> dict:
    """{pid: {n, lo, hi, sign (+1 all > 0, -1 all < 0, 0 mixed), sig [names]}} over every registered sensitivity analysis
    of the primaries that uses F2 (label sets with re-chosen and with fixed thresholds, unanimous statements, D25 subsets);
    the recall-only D25 subsets are left to the backup table."""
    sens = (c.fa or {}).get("sensitivity") or {}
    recs = []
    for k, rec in (sens.get("label_sets") or {}).items():
        for var in ("thresholds_rechosen", "thresholds_fixed"):
            recs += [(k, q) for q in rec.get(var) or []]
    recs += [("unanimous", q) for q in (sens.get("unanimous_r0") or {}).get("primaries") or []]
    for k, rec in ((sens.get("d25_subsets") or {}).get("subsets") or {}).items():
        if rec.get("metric", "f2") == "f2":
            recs += [(k, q) for q in rec.get("primaries") or []]
    out = {}
    for pid in ("P1", "P2", "P3"):
        xs = [(k, q) for k, q in recs if q.get("id") == pid and q.get("available") and q.get("metric", "f2") == "f2"]
        if not xs:
            continue
        vals = [c.delta(q)["value"] for _, q in xs]
        sig = [SENS_NAME.get(k, k.replace("_", " ")) for k, q in xs if q.get("decision") != "no_significant_difference"]
        out[pid] = {"n": len(xs), "lo": min(vals), "hi": max(vals), "sig": sig, "sig_names": list(dict.fromkeys(sig)),
                    "sign": 1 if min(vals) > 0 else -1 if max(vals) < 0 else 0}
    return out


def seed_spread(c: Ctx) -> tuple[float, float] | None:
    """(largest F2 range across the seeds of one registered ensemble, share of the gaps between the headline systems'
    F2 that are smaller than it)."""
    pts = F.seed_points(c.inp)
    if not pts:
        return None
    spread = max(max(v for _, v in x) - min(v for _, v in x) for x in pts.values())
    f = sorted(r.m["f2"] for r in c.inp.main_rows())
    gaps = [abs(a - b) for i, a in enumerate(f) for b in f[i + 1:]]
    return spread, (sum(g < spread for g in gaps) / len(gaps) if gaps else 0.0)


def per_seed_p1(c: Ctx) -> list[tuple[str, float]]:
    """[(seed, ΔF2)] of each seed of ★1's trained model against its untrained twin, as the difference of the displayed
    (three-decimal) F2 values, like the README."""
    p1 = c.prim("P1")
    if not p1:
        return []
    b = c.f2_of(p1["b"])
    pts = F.seed_points(c.inp).get(p1["a"]) or []
    return [(s, round(v, 3) - round(b, 3)) for s, v in pts] if b is not None else []


def silver_flips(c: Ctx) -> bool | None:
    """Does every registered decision change under the midterm silver labels (thresholds re-chosen)? None if unknown."""
    rec = ((((c.fa or {}).get("sensitivity") or {}).get("label_sets") or {}).get("silver") or {}).get("thresholds_rechosen")
    if not rec:
        return None
    out = []
    for pid in ("P1", "P2", "P3"):
        p, q = c.prim(pid), next((x for x in rec if x.get("id") == pid and x.get("available")), None)
        if not (p and q):
            return None
        out.append(q["decision"] != p["decision"])
    return all(out)


def s_robust(d: FinalDeck, c: Ctx):
    rows, agree, total = _label_checks(c)
    sp = seed_spread(c)
    if sp:
        title = (f"Seed choice moves F2 by up to {sp[0]:.2f}" + (", as much as most system gaps" if sp[1] > 0.5 else ""))
    else:
        title = (f"Robustness: the decisions hold in {agree} of {total} label-source checks" if total
                 else "Robustness: seeds and label sources")
    s = d.content_slide(title, "Left: F2 per training seed · right: the registered sensitivity analyses of the primaries "
                               "(exploratory)", SEC["results"])
    _dry_banner(d, c, s)
    d.kicker(s, 0.65, 1.72, 5.6, f"F2 PER TRAINING SEED ({c.eval_words().upper()} NOTES)")
    ps1 = per_seed_p1(c)
    if c.figs.get("seed_variation"):
        d.figure(s, c.figs["seed_variation"], 0.65, 2.1, 5.6, 3.3, "")
        d.caption(s, 0.65, 5.45, 5.6, "Dots: single seeds; bar: the registered ensemble. The intervals hold seeds and dev "
                                      "thresholds fixed" + (f"; per-seed ★1 ΔF2 {', '.join(sg(v, 3) for _, v in ps1)}."
                                                            if ps1 else "."), h=0.55)
    else:
        d.pending_box(s, 0.65, 2.1, 5.6, 3.3, "per-seed systems in final_analysis.json (list <model>_s13/_s14/_s15 as "
                                             "`scored` systems in configs/final_analysis.yaml)", size=12)
    d.kicker(s, 6.5, 1.72, 6.15, f"★1–★3 WITH OTHER LABEL SOURCES (ΔF2, {c.lvl()})")
    head = ["", "AI panel (main)", "silver labels", "round-0 majority", "unanimous only"]
    t = [head]
    for row in rows:
        cells = [{"t": f"★{row[0][1]}", "bold": True}]
        for x in row[1:]:
            cells.append({"t": f"{DEC_SYM[x[1]]} {sg(x[0], 3)}", "color": DEC_COL[x[1]], "bold": True} if x else
                         {"t": "n/a", "color": D.SLATE, "size": 11})
        t.append(cells)
    ss = sens_summary(c)
    flips = silver_flips(c)
    if c.fa is None:
        d.pending_box(s, 6.5, 2.0, 6.15, 3.4, "label-source sensitivity analyses (final_analysis.json → sensitivity)",
                      size=12)
    else:
        d.table(s, 6.5, 2.0, 6.15, t, col_w=[0.6, 1.45, 1.35, 1.45, 1.3], font=12, row_h=0.45, header_h=0.45)
        d.text(s, 6.5, 3.85, 6.15, 0.3, "▲ A better · ▼ B better · ○ no significant difference", size=11, color=D.SLATE)
        lines = []
        for pid, x in ss.items():
            main = (c.prim(pid) or {}).get("decision")
            body = (f"{'> 0' if x['sign'] > 0 else '< 0'} in all {x['n']}" if x["sign"] else
                    f"{sg(x['lo'], 3)} to {sg(x['hi'], 3)} in {x['n']}")
            k = len(x["sig"])
            if main and main != "no_significant_difference":
                body += f"; the decision holds in {k} of {x['n']}" + (f" ({', '.join(x['sig_names'])})" if k else "")
            elif k:
                body += f"; significant in {k}: " + ", ".join(x["sig_names"])
            else:
                body += "; none significant"
            lines.append([{"t": f"★{pid[1]}  ", "bold": True, "color": D.TEAL}, {"t": body + "."}])
        if flips:
            lines.append([{"t": "Under silver labels every registered decision changes.", "bold": True,
                           "color": D.NAVY}])
        if lines:
            d.rect(s, 6.5, 4.25, 6.15, 2.62, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
            d.kicker(s, 6.67, 4.31, 5.85, f"ΔF2 IN THE {max((x['n'] for x in ss.values()), default=0)} F2 ANALYSES "
                                          "(NOT INDEPENDENT)")
            d.text(s, 6.67, 4.62, 5.85, 2.2, lines, size=12, space_after=5)
    talk = ["Two checks of how fragile the answers are."]
    if sp:
        talk.append(f"Left: the same model trained with three seeds moves F2 by up to {sp[0]:.2f}"
                    + (", as much as most differences between systems" if sp[1] > 0.5 else "")
                    + "; the registered systems are three-seed ensembles, and the intervals hold seeds and dev thresholds "
                      "fixed, so they understate this source of uncertainty.")
    if ss:
        talk.append("Right, exploratory: the registered sensitivity analyses re-run the three comparisons with other labels "
                    "and subsets, which share notes and most labels and are therefore not independent"
                    + ("; each primary keeps its sign in all of them, but significance depends on the label source."
                       if all(x["sign"] for x in ss.values()) else "; significance depends on the label source."))
    if flips:
        talk.append("With the midterm silver labels, every registered decision would have been different.")
    talk.append("They are reported next to the primaries and never replace them.")
    d.say(s, " ".join(talk[:5]),
          "final_analysis.json → systems *_s13/_s14/_s15 (per-seed F2), primary P1 (twin F2), "
          "sensitivity.label_sets.*.{thresholds_rechosen,thresholds_fixed}, sensitivity.unanimous_r0, "
          "sensitivity.d25_subsets (F2 subsets; the recall-only subsets are in the backup table).")


# ------------------------------------------------------------------- interpretation helpers and the backup versions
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
    direction = (r or {}).get("direction")
    sig = {"no_significant_difference": ", n.s.", "a_better": ", higher", "b_better": ", lower"}.get(direction, "")
    dl = (r or {}).get("result", {}).get("delta", {}).get("f2") or {}
    extra = {t: ((a.get("fp_by_type") or {}).get(t) or {}).get("fp", 0) - ((b.get("fp_by_type") or {}).get(t) or {}).get("fp", 0)
             for t in F.LOOKALIKES}
    top = max(extra, key=extra.get)
    more = a.get("fp", 0) - b.get("fp", 0)
    why = (f", mostly {TYPE_PLURAL[top].lower()}" if more > 0 and extra[top] > more / 2 else "")
    return [{"t": f"{who}: Llama-70B's F2 {f2(b['f2'])} → {f2(a['f2'])}"
                  + (f" (ΔF2 {sg(dl['value'])} {ci(dl.get('ci95'), True)}{sig})" if dl else "") + "; false alarms per note "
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
    title = (f"Backup — why {c.inp.short(best)} has the highest F2: {wb[0]}" if wb
             else "Backup — the highest F2, and where all systems fail")
    s = d.content_slide(title, f"Exploratory · causes from dev errors (cases: slide {NUM.get('s_examples', '?')}); test errors "
                               "only counted · mechanisms are hypotheses", SEC["backup"])
    _dry_banner(d, c, s)
    m = c.m(best) if best else None
    top, _, _ = _top_fp_type(c)
    rows = c.inp.main_rows()
    pend = [[d.pend_run("final analysis")]] if c.fa is None else None
    hyp = ([{"t": " Hypothesis (not tested): ", "bold": True, "color": AMBER_DARK},
            {"t": "it reads the whole numbered note, our small models one statement with its neighbours."}]
           if wb and c.inp.family(best) == "prompted" else [])
    cards = [("WHY THE HIGHEST F2", [[{"t": wb[1]}] + hyp] if wb else pend or [[{"t": "not available"}]])]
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
        d.kicker(s, 7.6, 5.16, 4.9, "HYPOTHESIS (NOT TESTED) · SECTION CUE", color=AMBER_DARK)
        paras = sc_
    else:  # before the example file exists: the midterm error analysis (four registered systems, silver labels)
        cats = (c.inp["errors"] or {}).get("categories") or []
        top_cats = sorted([x for x in cats if x.get("kind") == "FP"], key=lambda x: -sum((x.get("count") or {}).values()))[:1]
        top_cats += sorted([x for x in cats if x.get("kind") == "FN"], key=lambda x: -sum((x.get("count") or {}).values()))[:1]
        d.kicker(s, 7.6, 5.16, 4.9, "HYPOTHESES · real-dev errors (midterm)", color=AMBER_DARK)
        paras = ([[{"t": f"{x['name']} ({sum((x.get('count') or {}).values())}): ", "bold": True, "color": D.NAVY},
                   {"t": _short_words(str(x.get("cause", "")).replace("Likely: ", ""), 13)}] for x in top_cats]
                 or [[d.pend_run("error taxonomy")]])
    d.text(s, 7.6, 5.46, 4.95, 1.4, paras, size=12, space_after=4)
    d.say(s, "Why the system with the highest F2 gets there and where everyone fails, all exploratory. Its difference lies "
             "in the false alarms; the hardest look-alikes and action types are the same for all systems, so they reflect the "
             "notes more than any one model. "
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
            rows.append([f"{pid.replace('P', '★')}  {HYPOTHESIS[pid]}", f"{sg(dl['value'], 3)} {ci(dl['ci'], True, 3)}"
                         + ("; look-alike-rich arm, dev-chosen threshold" if pid == "P3" else ""), verdict(p)])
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
    s = d.content_slide("Backup — " + title[:1].lower() + title[1:] if title[:1].isalpha() else "Backup — " + title,
                        "★ registered hypotheses; the rest are design assumptions (95% intervals)", SEC["backup"])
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


# ------------------------------- 5 · interpretation (★3, calibration) · 6 · cycles on test · 7 · achievements, conclusion
MIDTERM_COMPARISONS = "results/metrics/comparisons_real_test.json"
MIDTERM_P3 = "bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev"   # the midterm's unmatched look-alike ablation


def midterm_p3(c: Ctx) -> dict | None:
    """The midterm's look-alike ablation on the same test notes (unmatched BERT arms, silver labels): its ΔF2 record."""
    rec = (F._load_json(c.inp.root / MIDTERM_COMPARISONS) or {}).get(MIDTERM_P3) or {}
    return rec.get("delta_f2")


def p3_context(c: Ctx) -> dict | None:
    """Everything the ★3 interpretation needs (v2 of the agreed interpretation), each from a result file."""
    p3 = c.prim("P3")
    if not p3:
        return None
    a, b = c.m(p3["a"]), c.m(p3["b"])
    da, db = c.inp.op(p3["a"], "real_dev"), c.inp.op(p3["b"], "real_dev")
    nx = p3.get("reported_next_to_it") or {}
    pr = nx.get("pr_auc") or {}
    sd = ((nx.get("synthetic_dev_threshold") or {}).get("delta") or {}).get("f2") or {}
    silver = next((q for q in ((((c.fa or {}).get("sensitivity") or {}).get("label_sets") or {}).get("silver") or {})
                   .get("thresholds_rechosen") or [] if q.get("id") == "P3" and q.get("available")), None)
    return {"p3": p3, "a": a, "b": b, "dev_a": da, "dev_b": db, "pr": pr, "syn": sd, "comp": p3_composition(c),
            "sens": sens_summary(c).get("P3"), "silver": silver, "midterm": midterm_p3(c),
            "v1": c.m("lora" if str(p3["a"]).startswith("lora") else "bert")}


def s_lookalikes(d: FinalDeck, c: Ctx):
    x = p3_context(c)
    p3 = (x or {}).get("p3")
    a, b = (x or {}).get("a"), (x or {}).get("b")
    lost = lookalike_losses(c)
    model = ("LoRA" if str((p3 or {}).get("a")).startswith("lora") else "BERT") if p3 else "the ★3 model"
    dpr = ((x or {}).get("pr") or {}).get("delta_pr_auc") or {}
    if p3 and p3["decision"] == "b_better" and dpr.get("ci95") and not _significant({"ci": dpr["ci95"]}):
        title = "★3 in context: lower F2 at the chosen threshold; ranking no worse"
    else:
        title = "★3 in context: what the look-alike-rich training set changed"
    s = d.content_slide(title, f"{model} matched arms (seed ensembles), {c.v(c.n_eval_notes(), 'test notes')} "
                               f"{c.eval_words()} notes · context: exploratory · mechanism: hypothesis", SEC["interp"])
    _dry_banner(d, c, s)
    d.kicker(s, 0.65, 1.72, 7.0, "AT THE DEV-CHOSEN THRESHOLDS: WITH vs WITHOUT LOOK-ALIKES")
    d.figure(s, c.figs.get("deck_lookalikes"), 0.65, 2.0, 7.0, 4.3, "★3 arms by action type and look-alike type "
                                                                   "(final_analysis.json)")
    x0, w = 7.9, 4.75
    items = []
    if x and a and b:
        comp = x["comp"]
        if comp:
            items.append(("Composition: ", f"{share(comp['with'])} of the with-arm's negatives are look-alikes"
                                           + (f"; v1 LoRA has {share(comp['v1'])} and scored like the without-arm (F2 "
                                              f"{f3(x['v1']['f2'])} vs {f3(b['f2'])})" if comp["v1"] and x["v1"] else "")
                                           + "."))
        op = []
        if x["dev_a"] and x["dev_b"]:
            op.append(f"tied on dev, in-sample ({f3(x['dev_a']['f2'])} vs {f3(x['dev_b']['f2'])})")
        if x["pr"].get("a_pr_auc") is not None and dpr.get("ci95"):
            op.append(f"PR-AUC {f3(x['pr']['a_pr_auc'])} vs {f3(x['pr']['b_pr_auc'])}"
                      + (" (n.s.)" if not _significant({"ci": dpr["ci95"]}) else ""))
        if x["syn"].get("value") is not None and (x["syn"]["value"] > 0) != (c.delta(p3)["value"] > 0):
            op.append(f"sign reverses at synthetic-dev thresholds ({sg(x['syn']['value'], 3)}"
                      + (", n.s.)" if not _significant({"ci": x["syn"].get("ci95")}) else ")"))
        if op:
            items.append(("Operating point: ", "; ".join(op) + "."))
        rb = []
        if x["sens"]:
            rb.append(f"holds in {len(x['sens']['sig'])} of {x['sens']['n']} F2 sensitivity analyses")
        if x["silver"]:
            rb.append("n.s. with silver labels" if x["silver"]["decision"] == "no_significant_difference"
                      else f"silver labels: {DECISION_WORD[x['silver']['decision']]}")
        if rb:
            items.append(("Robustness: ", "; ".join(rb) + "."))
        if x["midterm"]:
            items.append(("Reused notes: ", f"the midterm saw the same direction on them (unmatched BERT, silver labels, "
                                             f"ΔF2 {sg(x['midterm']['value'], 3)}): a replication, not independent."
                          if (x["midterm"]["value"] < 0) == (c.delta(p3)["value"] < 0) else
                          f"the midterm ablation on them pointed the other way (ΔF2 {sg(x['midterm']['value'], 3)})."))
    box_h = 3.12
    d.rect(s, x0, 1.8, w, box_h, fill=D.PANEL, border=D.BORDER)
    d.kicker(s, x0 + 0.17, 1.86, w - 0.3, "CONTEXT (FROM THE RESULT FILES)")
    d.bullets(s, x0 + 0.17, 2.14, w - 0.3, box_h - 0.38, items or [d.pend("final analysis (★3 context)")], size=11.5, gap=4)
    d.rect(s, x0, 1.8 + box_h + 0.12, w, 6.9 - 1.8 - box_h - 0.12, fill=D.WHITE, border=D.AMBER, line_w=1.2)
    d.kicker(s, x0 + 0.17, 1.86 + box_h + 0.12, w - 0.3, "HYPOTHESIS (NOT TESTED)", color=AMBER_DARK)
    hyp = "it may distrust drugs named without a start cue."
    if lost and a and b:
        rec = lambda m, k: m["recall_by_subtype"].get(k) or {}  # noqa: E731
        k0 = lost["top"]
        ha = hardest_action(c)
        sub2 = ha[0] if ha and ha[0] != k0 else None
        hyp = (f"At its threshold the arm missed mostly {F.SUBTYPE_NAMES.get(k0, k0)}s ({rec(a, k0).get('tp')} vs "
               f"{rec(b, k0).get('tp')} of {rec(a, k0).get('n')})"
               + (f" and {F.SUBTYPE_NAMES.get(sub2, sub2)}s ({rec(a, sub2).get('tp')} vs {rec(b, sub2).get('tp')} of "
                  f"{rec(a, sub2).get('n')})" if sub2 else "")
               + (f"; with {share(x['comp']['with'])} entity-matched look-alike negatives " if x and x["comp"] else "; ")
               + hyp)
    d.text(s, x0 + 0.17, 2.18 + box_h + 0.12, w - 0.32, 6.9 - 2.24 - box_h - 0.12, _cap(hyp), size=11.5)
    talk = ["★3 needs its context."]
    if x and a and b and x["comp"] and x["comp"]["v1"] and x["v1"]:
        talk.append(f"The arm with look-alikes was trained on a look-alike-rich set, {share(x['comp']['with'])} of its "
                    f"negatives, while the registered v1 model has {share(x['comp']['v1'])} and scored like the arm "
                    "without them.")
    if x and x["dev_a"] and x["dev_b"] and dpr.get("ci95") and not _significant({"ci": dpr["ci95"]}):
        talk.append("The two arms were tied on the dev notes, their test ranking is not significantly different and the "
                    "sign reverses at synthetic-dev thresholds, so the F2 loss reflects the operating point more than the "
                    f"ranking; the decision holds in {len(x['sens']['sig']) if x['sens'] else '—'} of the "
                    f"{x['sens']['n'] if x['sens'] else '—'} F2 sensitivity analyses, and the midterm had already seen "
                    "the same direction on these notes, so this is a replication on reused data.")
    talk.append("Hypothesis, not tested: at its threshold the look-alike-rich arm missed mostly new drugs and restrictions, "
                "perhaps because it learned to distrust drug mentions without an explicit start cue.")
    d.say(s, " ".join(talk[:5]), "final_analysis.json → primary P3 (decision, reported_next_to_it), systems "
                                 "lora_lookalikes_with / lora_lookalikes_without / lora (real_test and real_dev metrics), "
                                 "sensitivity; results/experiment_logs/lora_Lwith_v1_s13.json, qwen2.5-1.5b_lora.json "
                                 "(composition); results/metrics/comparisons_real_test.json (midterm ablation, silver "
                                 "labels); figure built by final_deck.fig_lookalike_effect.")


def lookalike_losses(c: Ctx) -> dict | None:
    """The ★3 arms compared: {top: subtype with most extra misses, top_lost, lost (all extra misses), fp [(type, without,
    with)]} from the registered final analysis."""
    p3 = c.prim("P3")
    a, b = (c.m(p3["a"]), c.m(p3["b"])) if p3 else (None, None)
    if not (a and b and a.get("recall_by_subtype") and b.get("recall_by_subtype")):
        return None
    tp = lambda m, k: (m["recall_by_subtype"].get(k) or {}).get("tp") or 0  # noqa: E731
    diff = {k: tp(b, k) - tp(a, k) for k in F.SUBTYPES if (b["recall_by_subtype"].get(k) or {}).get("n")}
    lost = sum(max(0, v) for v in diff.values())
    if not lost:
        return None
    top = max(diff, key=diff.get)
    fp = [(t_, (b.get("fp_by_type", {}).get(t_) or {}).get("fp", 0), (a.get("fp_by_type", {}).get(t_) or {}).get("fp", 0))
          for t_ in ("INPATIENT_PLAN", "HISTORY", "OTHER", "DONE_INPATIENT", "RULED_OUT")]
    return {"top": top, "top_lost": diff[top], "lost": lost, "fp": fp}


def s_calibration(d: FinalDeck, c: Ctx):
    rows = calibration_rows(c)
    ok = rows and all(r["real"]["f2"] > r["syn"]["f2"] for r in rows)
    s = d.content_slide("Thresholds set on synthetic notes do not transfer to real ones" if ok
                        else "Calibration: synthetic-dev vs real-dev thresholds",
                        f"Exploratory · {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes, two registered "
                        f"thresholds: max F2 on the {c.n_dev()} real dev notes (used) or on synthetic dev notes",
                        SEC["interp"])
    _dry_banner(d, c, s)
    d.kicker(s, 0.65, 1.72, 7.1, "RECALL, PRECISION AND F2 AT THE TWO THRESHOLDS")
    if c.figs.get("deck_calibration") or not c.inp.dry_run:
        d.figure(s, c.figs.get("deck_calibration"), 0.65, 2.0, 7.1, 4.1, "operating points at both thresholds "
                                                                        "(final_analysis.json)")
    else:   # the dev dry run reports the real_dev operating point only
        d.text(s, 0.65, 2.0, 7.1, 0.6, "The synthetic-dev operating points are reported on the test notes only (not in "
                                       "the dev dry run).", size=12.5, color=D.SLATE)
    x0, w = 8.0, 4.65
    paras, talk = [], ["Synthetic notes misled us in two ways."]
    lo = next((r for r in rows if r["name"] == "lora"), rows[0] if rows else None)
    if lo:
        paras.append([{"t": f"{c.inp.short(lo['name'])}: ", "bold": True, "color": D.NAVY},
                      {"t": f"recall {f3(lo['real']['recall'])} with the real-dev threshold vs {f3(lo['syn']['recall'])} "
                            f"with its synthetic-dev one; F2 {f3(lo['real']['f2'])} vs {f3(lo['syn']['f2'])}."}])
        talk.append(f"A threshold chosen on synthetic dev notes is far too strict on real notes: {c.inp.short(lo['name'])}'s "
                    f"test recall falls from {f3(lo['real']['recall'])} to {f3(lo['syn']['recall'])} with it.")
    ev, vd = _gap(c)
    if vd == "wrong":
        paras.append([{"t": "Synthetic test scores overstate real ones: ", "bold": True, "color": D.NAVY},
                      {"t": ev + "."}])
        talk.append("Scores on synthetic test notes are near the ceiling and say little about real notes.")
    nxt = []
    for pid in ("P1", "P3"):
        p = c.prim(pid)
        sd = ((p or {}).get("reported_next_to_it") or {}).get("synthetic_dev_threshold") or {}
        dl = (sd.get("delta") or {}).get("f2")
        if p and dl:
            sig = _significant({"ci": dl.get("ci95")})
            flip = (dl["value"] > 0) != (c.delta(p)["value"] > 0)
            nxt.append(f"★{pid[1]} ΔF2 {sg(dl['value'], 3)}" + ("" if sig else " (n.s.)") + (", sign reversed" if flip
                                                                                             else ""))
    if nxt:
        paras.append([{"t": "With synthetic-dev thresholds ", "bold": True, "color": D.NAVY},
                      {"t": "the registered comparisons change: " + "; ".join(nxt) + "."}])
        talk.append("Even the registered comparisons change with the threshold source, which is why we registered the "
                    "real-dev threshold and report the synthetic one next to it.")
    gap = dev_test_gap(c)
    if gap:
        n_sys, exc, med = gap
        paras.append([{"t": "Dev F2 is optimistic: ", "bold": True, "color": D.NAVY},
                      {"t": f"in-sample dev F2 exceeds test F2 for every system"
                            + (f" except the {' and the '.join(exc)}" if exc else "")
                            + f" (median {sg(med)}, {n_sys} systems)."}])
        talk.append(f"In-sample dev F2 is above test F2 for every system"
                    + (f" except the {' and the '.join(exc)}" if exc else "")
                    + f" (median {sg(med)}), a gap the test intervals do not include.")
    if not paras:
        paras = [[d.pend_run("final analysis (both operating points)")]]
    d.text(s, x0, 1.8, w, 5.05, paras, size=12.5, space_after=10)
    if len(talk) < 2:
        talk.append("Both operating points are registered; the real-dev threshold is the one used.")
    d.say(s, " ".join(talk[:5]),
          "final_analysis.json → systems.*.metrics.real_test.operating_points.{real_dev_threshold,synthetic_dev_threshold}, "
          "primary[].reported_next_to_it.synthetic_dev_threshold; results/metrics/*.json (synthetic test F2, midterm models); "
          "figure built by final_deck.fig_calibration.")


def dev_test_gap(c: Ctx) -> tuple[int, list[str], float] | None:
    """(systems with both splits, the short names of those whose in-sample real_dev F2 is not above their real_test F2, the
    median gap dev − test) over every available system of the final analysis."""
    gaps, exc = [], []
    for n in c.inp.systems():
        a, b = c.inp.op(n, "real_dev"), c.inp.op(n)
        if a and b and a.get("f2") is not None and b.get("f2") is not None:
            gaps.append(a["f2"] - b["f2"])
            if a["f2"] <= b["f2"]:
                exc.append(c.inp.short(n))
    if not gaps or c.inp.dry_run:
        return None
    import statistics
    return len(gaps), exc, statistics.median(gaps)


CALIB_SYSTEMS = ("lora", "bert", "lora_twin")


def calibration_rows(c: Ctx) -> list[dict]:
    """[{name, real, syn}]: the trained systems (and the untrained twin) at both registered thresholds."""
    out = []
    for n in CALIB_SYSTEMS:
        r, sy = c.op_at(n, "real_dev_threshold"), c.op_at(n, "synthetic_dev_threshold")
        if r and sy and r.get("f2") is not None and sy.get("f2") is not None:
            out.append({"name": n, "real": r, "syn": sy})
    return out


CYCLE_PAIRS = (("S", "bert_S", "bert"), ("S", "lora_S", "lora"), ("D", "bert_D", "bert"), ("D", "lora_D", "lora"),
               ("Prompt", "llama_realdev_shot", "llama"))


def cycle_rows(inp: F.Inputs) -> list[dict]:
    """The exploratory test comparisons of the improvement cycles (95%): the final tuned variant vs its v1 (when the dev
    rule chose a tuned one), S, D and real worked examples, each vs its starting point. [{tag, a, b, rec}]."""
    pairs = []
    for best, v1 in (("bert_best", "bert"), ("lora_best", "lora")):
        ch = inp.chosen_variant(best)
        if ch and ch != v1:
            pairs.append((F.VARIANT_TAG.get(ch, ch), best, v1))
    pairs += list(CYCLE_PAIRS)
    out = []
    for tag, a, b in pairs:
        r = inp.secondary(a, b)
        if r and r.get("available"):
            out.append({"tag": tag, "a": a, "b": b, "rec": r})
    return out


def _cycle_label(inp: F.Inputs, row: dict) -> str:
    a = row["a"]
    if a.endswith("_best"):
        ch = inp.chosen_variant(a)
        a_name = F.DISPLAY.get(ch, (None, ch))[1]
    else:
        a_name = inp.short(a)
    return f"{row['tag']} · {a_name} − {inp.short(row['b'])}"


def s_cycles_test(d: FinalDeck, c: Ctx):
    rows = cycle_rows(c.inp)
    up = [r for r in rows if r["rec"]["direction"] == "a_better"]
    down = [r for r in rows if r["rec"]["direction"] == "b_better"]
    if rows and not up:
        title = "No improvement cycle raised test F2 significantly (exploratory)"
    elif rows:
        title = f"On test, {len(up)} of {len(rows)} improvements raised F2 (exploratory)"
    else:
        title = "What each improvement cycle did on the test notes"
    s = d.content_slide(title, f"After − before on the {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes · 95% "
                               "intervals, exploratory (not registered primaries)", SEC["cycles"])
    _dry_banner(d, c, s)
    d.kicker(s, 0.65, 1.72, 12.0, "EACH CYCLE'S SYSTEM MINUS ITS STARTING POINT")
    d.figure(s, c.figs.get("deck_cycles"), 0.65, 2.0, 12.0, 3.35, "improvement cycles on test (final_analysis.json → "
                                                                  "secondary)")
    vn = variant_names_short(c)
    tune = []
    if vn:
        tune.append([{"t": "Chosen on dev (PR-AUC): ", "bold": True, "color": D.NAVY}, {"t": f"{vn}."}])
    t2, lo = c.m("lora_T2"), c.m("lora")
    if t2 and lo and c.inp.chosen_variant("lora_best") != "lora_T2":
        tune.append([{"t": "LoRA-T2 (not chosen), for information only: ", "bold": True, "color": D.NAVY},
                     {"t": f"recall {f3(t2['recall'])} vs {f3(lo['recall'])} for LoRA v1, F2 {f3(t2['f2'])} vs "
                           f"{f3(lo['f2'])}, {t2['fp_per_note']:.1f} vs {lo['fp_per_note']:.1f} false alarms per note."}])
    boxes = [("TUNING (T1, T2) · CHOSEN ON DEV", tune or [[d.pend_run("variant choice")]]),
             ("DATA V2 · REJECTED BEFORE TRAINING", [[{"t": v2_phrase(c) + ": never trained, so its effect on test is "
                                                           "unknown." if c.inp.v2_verdict() and
                                                           c.inp.v2_verdict()["result"] == "rejected" else v2_phrase(c)}]])]
    for i, (k, body) in enumerate(boxes):
        x = 0.65 + i * 6.08
        d.rect(s, x, 5.48, 5.92, 1.4, fill=D.PANEL if i == 0 else BAD_FILL, border=D.BORDER if i == 0 else BAD_BORDER)
        d.kicker(s, x + 0.17, 5.54, 5.6, k, color=D.TEAL if i == 0 else BAD)
        d.text(s, x + 0.17, 5.83, 5.6, 1.02, body, size=12, space_after=3)
    talk = ["What each improvement cycle did on the test notes, all exploratory at 95%."]
    if rows:
        ns = [r["rec"]["result"]["delta"]["f2"]["value"] for r in rows if r["rec"]["direction"] == "no_significant_difference"]
        talk.append(("None raised F2 significantly" if not up else f"{len(up)} raised F2 significantly")
                    + (f"; the others moved it by {sg(min(ns), 3)} to {sg(max(ns), 3)}, inside their intervals" if ns
                       else "") + ".")
        for r in down:
            dd = r["rec"]["result"]["delta"]
            border = (dd["f2"].get("ci95") or [0, -1])[1] > -0.005
            talk.append(f"{c.inp.short(r['a'])}'s F2 was lower ({sg(dd['f2']['value'], 3)}"
                        + (", borderline: its interval ends at zero" if border else "") + ")"
                        + (f"; it flagged less, with recall {sg(dd['recall']['value'], 2)} and precision "
                           f"{sg(dd['precision']['value'], 2)}." if dd["recall"]["value"] < 0 < dd["precision"]["value"]
                           else "."))
    if c.inp.v2_verdict():
        talk.append("Data v2 never reached training because it failed its own acceptance criteria.")
    d.say(s, " ".join(talk[:5]), "final_analysis.json → secondary (bert_best − bert, bert_S − bert, lora_S − lora, "
                                 "bert_D − bert, lora_D − lora, llama_realdev_shot − llama), variant_choice, systems "
                                 "lora_T1/lora_T2; data/synthetic/v2/acceptance.json; figure built by "
                                 "final_deck.fig_cycles.")


def s_achievements(d: FinalDeck, c: Ctx):
    s = d.content_slide("Achievements and specific future work",
                        "The design first, then exploratory results", SEC["achieve"])
    syn, dev, test = c.panel("syn"), c.panel("dev"), c.panel("test")
    fz = c.freeze()
    p1, p2 = c.prim("P1"), c.prim("P2")
    reads = c.inp.test_reads()
    tb = training_by_type(c)
    lat = {r["system"]: r for r in F.latency_rows(c.inp) if r["system"]}
    base = c.inp.baseline()
    design = [("Controlled synthetic data", f"{c.v(c.syn_total('notes'), 'synthetic notes')} notes, labels fixed before "
                                            "generation, entity-matched look-alikes")]
    if syn and (dev or test):
        design.append(("AI panel, public votes and deliberation",
                       f"checked on {syn['n_notes']} synthetic notes (recall "
                       f"{f3(syn['reference']['final']['critical']['recall'])}; no registered threshold)"))
    else:
        design.append(("AI panel, public votes and deliberation", d.pend("panel statistics")))
    t_lab = when((test or {}).get("created_at"))
    fz_t = when(fz.get("created_at"))
    design.append(("Registered, frozen, single-read test analysis",
                   (f"frozen {fz_t}, labels "
                    f"{t_lab.split(' ')[-1] if t_lab and fz_t and t_lab[:6] == fz_t[:6] else t_lab}; " if fz_t and t_lab
                    else "") + (f"{plural(reads, 'logged read')}; " if reads is not None else "") + "exceptions disclosed"))
    expl = []
    if p1:
        dp = c.delta(p1, "precision")
        pr = (p1.get("reported_next_to_it") or {}).get("pr_auc") or {}
        if _significant(dp) and pr.get("a_pr_auc") is not None:
            expl.append(("A more precise, better-ranking small model",
                         f"precision {sg(dp['value'], 3)}, PR-AUC {f3(pr['b_pr_auc'])} → {f3(pr['a_pr_auc'])}"
                         + (", no detectable change in recall" if recall_change(c, "P1") else "")))
    rt, rb = lat.get((p2 or {}).get("a")), lat.get(base)
    if p2 and rt and rb and p2["decision"] == "no_significant_difference":
        mem = rb["peak_gib"] / rt["peak_gib"] if rt.get("peak_gib") and rb.get("peak_gib") else None
        expl.append((f"{c.inp.short(p2['a'])} {speedup(rt, rb)} faster than {c.inp.short(base)}",
                     (f"1/{mem:.0f} of its memory; " if mem else "") + f"F2 not significantly different "
                     f"({f3(p2['result']['a']['f2'])} vs {f3(p2['result']['b']['f2'])})"))
    top, k, n = _top_fp_type(c)
    if tb and top and k == n:
        lo = c.m("lora")
        expl.append(("The in-hospital-plan bottleneck, quantified",
                     "largest source of false alarms of every system"
                     + (f" (LoRA-Qwen {(lo['fp_by_type'].get(top) or {}).get('fp', 0)} of {lo['fp']})" if lo else "")))
    y = 1.74
    for kick, items, fill, border, bar in (("THE DESIGN", design, D.PANEL, D.BORDER, D.TEAL),
                                           ("EXPLORATORY RESULTS", expl, D.PANEL_TEAL,
                                            D.BORDER_TEAL, D.AMBER)):
        if not items:
            continue
        d.kicker(s, 0.65, y, 7.55, kick, color=D.TEAL if bar == D.TEAL else AMBER_DARK)
        y += 0.3
        for title, ev in items:
            d.rect(s, 0.65, y, 7.55, 0.68, fill=fill, border=border)
            d.rect(s, 0.65, y, 0.1, 0.68, fill=bar, border=None, radius=False)
            d.text(s, 0.92, y + 0.02, 7.15, 0.3, title, size=13, bold=True, color=D.NAVY)
            d.text(s, 0.92, y + 0.33, 7.15, 0.33, ev, size=12)
            y += 0.74
        y += 0.06
    d.rect(s, 8.4, 1.78, 4.25, 5.14, fill=D.PANEL, border=D.BORDER)
    d.kicker(s, 8.57, 1.86, 3.95, "FUTURE WORK (SPECIFIC)")
    d.bullets(s, 8.57, 2.2, 3.95, 4.65, [
        ("Real-like synthetic plans ", "and medication lists."),
        ("Look-alike share as a knob, ", "set on dev notes."),
        ("Human labels ", "on a test sample to calibrate the panel."),
        ("A fresh test set ", "(e.g. MIMIC-IV-Note)."),
        ("Per-specialty results; ", "an in-hospital-plan filter.")], size=12.5, gap=9)
    d.say(s, "What we achieved, in order of strength: the design itself — controlled synthetic data with labels fixed before "
             "generation, an AI panel whose votes and deliberations are public, and a pre-registered, frozen, single-read "
             "test analysis with every exception disclosed. The rest is exploratory: training made the small model more "
             "precise and a better ranker, BERT runs far faster than Llama-70B at an F2 not significantly different, and the "
             "in-hospital-plan bottleneck is quantified for every system. On the right, specific next steps, kept apart "
             "from what we achieved: realistic plan sections and medication lists, a tunable share of look-alikes, human "
             "labels to calibrate the panel, a fresh test set for a confirmatory re-test, per-specialty results and an "
             "in-hospital-plan filter behind a high-recall small model.",
          "dataset_summary.json; panel stats (syn, dev, test); results/final_freeze_manifest.json; "
          "logs/test_label_reads.jsonl; final_analysis.json (primary P1, P2; fp_by_type); results/final/latency.json.")


def s_conclusion(d: FinalDeck, c: Ctx):
    ans = rq_answer(c)
    s = d.content_slide(ans[0] if ans else "Conclusion and specific future work", "Answer, practical meaning, limits",
                        SEC["concl"])
    best, bt, base = c.best(), c.best_trained(), c.inp.baseline()
    ps = {k: c.prim(k) for k in ("P1", "P2", "P3")}
    found = []
    if ans:
        if c.trained_beat_prompted() is False and best and bt:
            r = c.sec(bt, base)
            found.append(f"F2: {c.inp.short(bt)} {f3(c.f2_of(bt))} vs {c.inp.short(base)} {f3(c.f2_of(base))}"
                         + (" (n.s.)" if r and r.get("direction") == "no_significant_difference" else "")
                         + f"; {c.inp.short(best)} highest ({f3(c.f2_of(best))}).")
        else:
            found.append(ans[1])
    else:
        found.append(d.pend("final analysis"))
    if all(ps.values()):
        found.append(primary_title(ps) + (" (at the dev-chosen threshold)." if ps["P3"]["decision"] != "no_significant_difference"
                                          else "."))
    eff = training_effects(c)
    if eff and eff[0].startswith("training made"):
        found.append(("Exploratory: ", _cap(eff[0].split(" (")[0]) + "."))
    m_bt, m_best = c.m(bt) if bt else None, c.m(best) if best else None
    practice = []
    t2 = c.m("lora_T2")
    if m_bt:
        ip = (m_bt.get("fp_by_type", {}).get("INPATIENT_PLAN") or {}).get("fp", 0)
        practice.append(f"Small models: recall {f2(m_bt['recall'])}"
                        + (f" (LoRA-T2 {f2(t2['recall'])})" if t2 and bt == "lora" else "")
                        + f" on a laptop GPU, but {m_bt['fp_per_note']:.1f} false alarms/note, {pc(ip / m_bt['fp'])} "
                          "in-hospital plans.")
    lat = {r["system"]: r for r in F.latency_rows(c.inp) if r["system"]}
    if m_best and best != bt:
        practice.append(f"{c.inp.short(best)}: {m_best['fp_per_note']:.2f} false alarms per note"
                        + (f", {lat[best]['s_per_note']:.1f} s" if best in lat else "")
                        + (f"; misses {pc(m_best['fn'] / m_best['n_critical'])} of action items." if m_best.get("fn") else "."))
    practice.append("Option: a high-recall small model with an in-hospital-plan filter.")
    flips = silver_flips(c)
    limits = ["AI-made labels (one base model)" + ("; with silver labels every decision changes." if flips else "."),
              f"{c.n_test()} test notes, used twice.",
              ("Next: ", "human labels on a test sample; a fresh test set.")]
    cols = [("THE REGISTERED ANSWER", found, D.PANEL, D.BORDER),
            ("WHAT IT MEANS IN PRACTICE (EXPLORATORY)", practice, D.PANEL_TEAL, D.BORDER_TEAL),
            ("LIMITS · NEXT STEP", limits, D.WHITE, D.BORDER)]
    for i, (k, items, fill, border) in enumerate(cols):
        x = 0.65 + i * 4.06
        d.rect(s, x, 1.8, 3.9, 3.95, fill=fill, border=border)
        d.kicker(s, x + 0.17, 1.88, 3.6, k)
        d.bullets(s, x + 0.17, 2.22, 3.6, 3.48, items, size=13, gap=8)
    d.rect(s, 0.65, 5.92, 12.0, 0.95, fill=D.NAVY, border=D.NAVY)
    top, k_top, n_top = _top_fp_type(c)
    if c.trained_beat_prompted() is False and any(x.startswith("training made") for x in eff):
        take = ("no significantly better model on F2 from our synthetic notes; exploratory gains in precision and speed"
                + (f"; {TYPE_PLURAL[top].lower()} to fix next." if top and k_top == n_top else "."))
    else:
        take = ans[1] if ans else ""
    d.text(s, 0.85, 5.95, 11.6, 0.89, [[{"t": "Take-home: ", "bold": True, "color": D.AMBER},
                                        {"t": _cap(take), "color": D.WHITE}]], size=14, anchor="m")
    talk = []
    if ans and c.trained_beat_prompted() is False:
        talk.append("Our answer to the research question: on the registered F2 metric, no model trained on our synthetic "
                    "notes was significantly better than a prompted LLM.")
    elif ans:
        talk.append(f"Our answer to the research question: {ans[1][0].lower() + ans[1][1:]}")
    if eff and eff[0].startswith("training made"):
        talk.append("Exploratory, not the registered decision: " + eff[0].split(" (")[0] + ".")
    talk.append("In practice, a small trained model gives high recall on a laptop but needs a filter for in-hospital "
                f"orders, while {c.inp.short(best) if best else 'the best prompted LLM'} raises far fewer false alarms.")
    talk.append("The main limits are AI-made labels, under which the silver-label sensitivity analysis changes every "
                "decision, and a small, reused test set; the first next step is human labels on a sample of the test "
                "statements and a fresh test set." if flips else
                "The main limits are AI-made labels and a small, reused test set; the first next step is human labels on a "
                "sample of the test statements and a fresh test set.")
    d.say(s, " ".join(talk[:5]), "final_analysis.json (primary, secondary best trained − baseline, systems, sensitivity); "
                                 "results/final/latency.json; README; docs/research_protocol_v2_1.md §4.6.")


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
                        "difference · next to the primaries, never instead", SEC["backup"])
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


def s_bk_errors(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — false alarms by type, and the best system's confusion matrix",
                        f"Counts on the {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes · column header: "
                        "statements of the type (AI-panel labels)", SEC["backup"])
    rows_ = sorted(c.inp.main_rows(), key=lambda r: r.m.get("fp", 0))
    if rows_:
        n_t = {t_: max((r.m["fp_by_type"].get(t_) or {}).get("n", 0) for r in rows_) for t_ in F.LOOKALIKES}
        head = ["System"] + [f"{F.TYPE_NAMES[t_]}\n(n = {n_t[t_]:,})" for t_ in F.LOOKALIKES] + ["All"]
        body = [[r.short] + [f"{(r.m['fp_by_type'].get(t_) or {}).get('fp', 0):,}" for t_ in F.LOOKALIKES]
                + [{"t": f"{r.m.get('fp', 0):,}", "bold": True}] for r in rows_]
        d.table(s, 0.65, 1.8, 6.9, [head] + body, col_w=[1.75, 1.0, 1.0, 0.85, 0.85, 0.8, 0.65], font=10.5, row_h=0.34,
                header_h=0.55, bold_first_col=True)
    else:
        d.pending_box(s, 0.65, 1.85, 6.9, 4.5, "false alarms by type (final analysis)")
    d.figure(s, c.figs.get("confusion_best"), 7.7, 1.8, 4.95, 3.94, "confusion matrix of the best system")
    top, k, n = _top_fp_type(c)
    d.say(s, "The false alarms of every headline system by the panel's label of the statement, and the best system's "
             "labels against its decisions."
             + (f" {TYPE_PLURAL[top]} are the largest column for every system." if top and k == n else
                " The column sums show which look-alike is the largest source of false alarms."),
          "final_analysis.json → systems.*.metrics.real_test.operating_points.*.fp_by_type / confusion.")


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
             f"{names['lora_best']} (rank)", "Hypothesis (not tested)"]]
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

    rows = [["", "Synthetic (check)", "Real dev", "Real test"],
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
            *([("Best, gold lists: ", f"{stage2_name(c, s2)}: omission recall {f2(s2['m']['recall'])} "
                                      f"{ci((s2['m'].get('ci95') or {}).get('recall'))}, {f2(s2['m']['fa_per_letter'])} "
                                      "false alarms per letter.")] if (s2 := stage2_best(c)) else []),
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
    syn = c.panel("syn")
    flips = silver_flips(c)
    left = [("Labels: ", "AI-made labels from five roles of one base model; correlated errors; unanimity is not "
                         "correctness; no human ground truth for the real notes (the instructor approved the panel)"
                         + ("; with the silver labels every registered decision changes." if flips else ".")),
            ("Panel check: ", (f"on {syn['n_notes']} synthetic notes " if syn else "on synthetic notes ")
                              + "with labels our own pipeline produced; no acceptance threshold was registered."),
            ("Test reuse: ", f"the {c.n_test()} test notes were scored at the midterm (silver labels), then {TEST_USE}; "
                             "confirmatory only for the three primaries."),
            ("Uncertainty: ", "the bootstrap resamples test notes only; seeds and the dev thresholds are held fixed.")]
    vd = c.inp.v2_verdict()
    if vd and vd["result"] == "rejected":
        left.append(("Training data: ", "data v2 was rejected, so every model trains on v1, whose timing cues and few "
                                        "in-hospital plans the EDA flagged; v2 was never trained, so its effect is unknown."))
    right = [("Data: ", "80 curated MTSamples notes, not a hospital sample; wide intervals; pulmonology nearly absent."),
             ("Exposure: ", "the evaluated models run locally, but the AI judges ran on a cloud LLM (Claude via GitHub "
                            "Copilot) over the MTSamples text; MTSamples is public web text that the prompted LLMs and the "
                            "judges may have seen in pretraining."),
             ("Synthetic labels: ", "audit disagreement on planted CRITICAL "
                                    + (pc(c6.get("v1"), 1) if c6.get("v1") is not None else "—")
                                    + " in v1; rule A1 is a convention, not clinical truth."),
             ("Distillation (D): ", "the student learns from the teacher's LLM labels, errors included; one teacher, one "
                                    "prompt, no check of the pseudo-labels."),
             ("Stage 2: ", "synthetic letters only, written by LLMs given the items verbatim"
                           + ("." if ((c.inp["stage2"] or {}).get("detector_b") or {}).get("metrics")
                              else "; LLM judge not fully evaluated."))]
    d.bullets(s, 0.65, 1.85, 5.9, 4.95, left, size=12, gap=7)
    d.bullets(s, 6.75, 1.85, 5.9, 4.95, right, size=12, gap=7)
    d.say(s, "The limitations in full. The most important is that no human has labelled the real notes, so every real-note "
             "number is measured against AI-made labels, and with the midterm silver labels every registered decision "
             "would change.",
          "README §4–§5; docs/research_protocol_v2_1.md §4.6; docs/panel_protocol.md §12; final_analysis.json → sensitivity.")


def s_bk_p3(d: FinalDeck, c: Ctx):
    """★3 with every piece of context the agreed interpretation requires (v2), as a table."""
    x = p3_context(c)
    s = d.content_slide("Backup — ★3 in full context", "Registered decision on F2 at the dev-chosen thresholds; everything "
                                                       "else exploratory (95%) · seed ensembles", SEC["backup"])
    if not (x and x["a"] and x["b"]):
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "final analysis (★3 and its arms)")
        d.say(s, "The full context of the third registered comparison. It is filled in from the final analysis.",
              "final_analysis.json")
        return
    p3, a, b = x["p3"], x["a"], x["b"]
    bw, bo = c.m("bert_lookalikes_with"), c.m("bert_lookalikes_without")
    sw, so = c.op_at("bert_lookalikes_with", "synthetic_dev_threshold"), c.op_at("bert_lookalikes_without",
                                                                                  "synthetic_dev_threshold")
    ch = c.inp.p3_choice()
    cand = ch.get("candidates") or {}
    ta, tb_ = (c.inp.system(p3["a"]) or {}).get("thresholds") or {}, (c.inp.system(p3["b"]) or {}).get("thresholds") or {}
    comp = x["comp"] or {}
    rows = [["", "With look-alikes", "Without", "Note"],
            ["Negatives that are planted look-alikes",
             f"{share(comp.get('with'))} ({comp['with'][0]:,} of {comp['with'][1]:,})" if comp.get("with") else "—", "0%",
             (f"registered v1 LoRA: {share(comp['v1'])}; F2 {f3(x['v1']['f2'])}" if comp.get("v1") and x["v1"] else "")],
            ["F2, test (registered decision)", f3(a["f2"]), f3(b["f2"]),
             f"ΔF2 {sg(c.delta(p3)['value'], 3)} {ci(c.delta(p3)['ci'], True, 3)} ({c.lvl()})"],
            ["Recall / precision, test", f"{f3(a['recall'])} / {f3(a['precision'])}", f"{f3(b['recall'])} / "
                                                                                       f"{f3(b['precision'])}",
             "flagged less, more precise"],
            ["F2, dev (in-sample)", f3((x["dev_a"] or {}).get("f2")), f3((x["dev_b"] or {}).get("f2")), "tied on dev"],
            ["Recall, dev → test", f"{f3((x['dev_a'] or {}).get('recall'))} → {f3(a['recall'])}",
             f"{f3((x['dev_b'] or {}).get('recall'))} → {f3(b['recall'])}", ""],
            ["Threshold: real dev / synthetic dev", f"{f3(ta.get('real_dev'))} / {f3(ta.get('synthetic_dev'))}",
             f"{f3(tb_.get('real_dev'))} / {f3(tb_.get('synthetic_dev'))}", ""],
            ["PR-AUC, test (threshold-free)", f3(x["pr"].get("a_pr_auc")), f3(x["pr"].get("b_pr_auc")),
             f"{sg(((x['pr'].get('delta_pr_auc') or {}).get('value')), 3)} "
             f"{ci((x['pr'].get('delta_pr_auc') or {}).get('ci95'), True, 3)}"],
            ["ΔF2 at synthetic-dev thresholds", "", "", f"{sg(x['syn'].get('value'), 3)} {ci(x['syn'].get('ci95'), True, 3)}"],
            ["BERT arms: F2 / PR-AUC / F2 at syn-dev thr.",
             f"{f3((bw or {}).get('f2'))} / {f3(c.inp.pr_auc('bert_lookalikes_with'))} / {f3((sw or {}).get('f2'))}",
             f"{f3((bo or {}).get('f2'))} / {f3(c.inp.pr_auc('bert_lookalikes_without'))} / {f3((so or {}).get('f2'))}",
             "agree on F2 only"],
            ["★3 model choice (dev PR-AUC of the with-arm)",
             " vs ".join(f"{'LoRA' if k == 'lora' else 'BERT'} {f3(v.get('pr_auc_real_dev'))}" for k, v in cand.items()), "",
             f"→ {({'lora': 'LoRA', 'bert': 'BERT'}).get(ch.get('chosen'), ch.get('chosen') or '—')}"]]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[3.6, 2.6, 2.3, 3.5], font=10.5, row_h=0.34, header_h=0.34,
            bold_first_col=True)
    lines = []
    if x["sens"]:
        lines.append([{"t": "Sensitivity: ", "bold": True, "color": D.NAVY},
                      {"t": f"the decision holds in {len(x['sens']['sig'])} of {x['sens']['n']} F2 analyses "
                            f"({', '.join(x['sens']['sig_names'])}); the sign is "
                            + ("negative in all" if x["sens"]["sign"] < 0 else "mixed") + " (not independent analyses)"
                            + ("; n.s. with silver labels." if x["silver"] and x["silver"]["decision"] ==
                               "no_significant_difference" else ".")}])
    if x["midterm"]:
        lines.append([{"t": "Prior evidence on the same notes: ", "bold": True, "color": D.NAVY},
                      {"t": f"the midterm's unmatched BERT ablation (silver labels) gave ΔF2 {sg(x['midterm']['value'], 3)} "
                            f"{ci(x['midterm'].get('ci95'), True, 3)}; ★3 was registered after it, so it is a replication on "
                            "reused data, not an independent confirmation."}])
    d.text(s, 0.65, 1.8 + 0.34 * len(rows) + 0.12, 12.0, 6.95 - (1.8 + 0.34 * len(rows) + 0.12), lines, size=10.5,
           space_after=3)
    d.say(s, "The third registered comparison with its full context: the composition of the training sets, the operating "
             "points on dev and test, the threshold-free ranking, the synthetic-dev thresholds, the BERT arms, the model "
             "choice, the sensitivity analyses and the midterm evidence on the same notes. The registered decision is the "
             "F2 difference at the dev-chosen thresholds; everything else is exploratory.",
          "final_analysis.json → primary P3, systems lora_/bert_lookalikes_with/without, primary_3_model_choice, sensitivity; "
          "results/experiment_logs/lora_Lwith_v1_s13.json, qwen2.5-1.5b_lora.json; results/metrics/comparisons_real_test.json.")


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


# ------------------------------------------------------------------------------------------------- deck-only figures
# Three figures that only the deck shows (drawn with final_figures' style, from the same final analysis): the ★3 arms by
# action type and look-alike type, the two registered thresholds, and the improvement cycles on test. They are written to
# build/final_deck_figures/ (git-ignored; the PPTX embeds them), never to visuals/result_figures/.
DECK_FIGS = ROOT / "build" / "final_deck_figures"
C_WITH, C_WITHOUT = "#C98A1E", "#5B6B7B"     # the ★3 arms: with look-alikes (amber), without (slate)
C_SYN, C_REAL = "#A9B4BE", F.TEAL           # synthetic-dev threshold (grey), real-dev threshold (teal)


def _op_at(inp: F.Inputs, name: str, point: str) -> dict | None:
    s = inp.system(name)
    return ((((s or {}).get("metrics") or {}).get(inp.split) or {}).get("operating_points") or {}).get(point)


def fig_lookalike_effect(inp: F.Inputs, out: Path, size=(7.0, 4.3)) -> Path | None:
    """★3 arms: recall per action type (found / n) and false alarms per look-alike type, with vs without look-alikes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    path = Path(out) / "fig_deck_lookalikes.png"
    p = inp.primary("P3") or {}
    a, b = (inp.op(p["a"]), inp.op(p["b"])) if p.get("available") else (None, None)
    if not (a and b and a.get("recall_by_subtype") and b.get("recall_by_subtype") and a.get("fp_by_type")
            and b.get("fp_by_type")):
        return F._skip(path)
    F._style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=size, gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.2, right=0.975, top=0.8, bottom=0.25, wspace=0.62)
    subs = [s for s in F.SUBTYPES if ((b["recall_by_subtype"].get(s) or {}).get("n") or 0) >= 5]
    arms = ((a, C_WITH, -0.2), (b, C_WITHOUT, 0.2))
    for i, s in enumerate(subs):
        for m, col, off in arms:
            v = m["recall_by_subtype"].get(s) or {}
            r = v.get("recall") or 0
            ax1.barh(i + off, r, 0.38, color=col)
            ax1.text(r + 0.02, i + off, f"{v.get('tp', round(r * (v.get('n') or 0)))}/{v.get('n')}", va="center",
                     fontsize=10.5, color=F.DARK)
    ax1.set_yticks(range(len(subs)))
    ax1.set_yticklabels([F.SUBTYPE_NAMES[s] for s in subs])
    ax1.set_ylim(len(subs) - 0.45, -0.55)
    ax1.set_xlim(0, 1.3)
    ax1.set_xticks([0, 0.5, 1])
    ax1.set_xlabel("recall (found / panel CRITICAL)")
    ax1.set_title("Action items found", loc="left")
    ax1.grid(axis="x", color="#E5EAEE", lw=0.8)
    ax1.set_axisbelow(True)
    types = ("INPATIENT_PLAN", "HISTORY", "OTHER", "DONE_INPATIENT", "RULED_OUT")
    top = max(max((m["fp_by_type"].get(t_) or {}).get("fp", 0) for m, _, _ in arms) for t_ in types) or 1
    for i, t_ in enumerate(types):
        for m, col, off in arms:
            n = (m["fp_by_type"].get(t_) or {}).get("fp", 0)
            ax2.barh(i + off, n, 0.38, color=col)
            ax2.text(n + top * 0.02, i + off, f"{n}", va="center", fontsize=10.5, color=F.DARK)
    ax2.set_yticks(range(len(types)))
    ax2.set_yticklabels([F.TYPE_NAMES[t_] for t_ in types])
    ax2.set_ylim(len(types) - 0.45, -0.55)
    ax2.set_xlim(0, top * 1.3)
    ax2.set_xlabel("false alarms (statements)")
    ax2.set_title("False alarms by look-alike type", loc="left")
    ax2.grid(axis="x", color="#E5EAEE", lw=0.8)
    ax2.set_axisbelow(True)
    comp = composition(inp)
    fig.legend(handles=[Patch(color=C_WITH, label="with look-alikes" + (f" ({share(comp['with'])} of negatives)" if comp
                                                                         else " (matched arm)")),
                        Patch(color=C_WITHOUT, label="without look-alikes (matched arm)")], loc="upper left",
               bbox_to_anchor=(0.01, 0.995), ncol=2, fontsize=11, handlelength=1.2, columnspacing=1.2)
    F._caption(fig, f"{F._n_label(inp)} · seed ensembles at their real-dev thresholds · bar labels: found / all "
                    "(left), counts (right); action types with at least 5 statements")
    return F._save(fig, path, inp)


def fig_calibration(inp: F.Inputs, out: Path, size=(7.1, 4.1)) -> Path | None:
    """Recall, precision and F2 of the trained systems at the synthetic-dev and at the real-dev threshold."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    path = Path(out) / "fig_deck_calibration.png"
    rows = []
    for n in CALIB_SYSTEMS:
        r, sy = _op_at(inp, n, "real_dev_threshold"), _op_at(inp, n, "synthetic_dev_threshold")
        if r and sy and r.get("f2") is not None and sy.get("f2") is not None:
            rows.append((n, r, sy))
    if not rows:
        return F._skip(path)
    F._style()
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True)
    fig.subplots_adjust(left=0.2, right=0.965, top=0.78, bottom=0.27, wspace=0.2)
    for ax, (k, title) in zip(axes, (("recall", "Recall"), ("precision", "Precision"), ("f2", "F2"))):
        for i, (_, r, sy) in enumerate(rows):
            ax.plot([sy[k], r[k]], [i, i], color="#C9D2D9", lw=2.2, zorder=1)
            ax.plot([sy[k]], [i], "o", ms=9, mfc="white", mec=F.SLATE, mew=1.8, zorder=2)
            ax.plot([r[k]], [i], "o", ms=9, color=C_REAL, mec="white", mew=1, zorder=3)
            ax.text(r[k], i - 0.3, f"{r[k]:.2f}", ha="center", va="bottom", fontsize=10.5, color=F.DARK)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("score (0–1)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([inp.short(n) for n, _, _ in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.7)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=F.SLATE, mew=1.8,
                               label="threshold from synthetic dev notes"),
                        Line2D([], [], marker="o", ls="", ms=9, color=C_REAL, label="threshold from real dev notes (used)")],
               loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=2, fontsize=11, handletextpad=0.3, columnspacing=1.0)
    F._caption(fig, f"{F._n_label(inp)} · threshold = max F2 on each dev set · labels: value at the real-dev threshold")
    return F._save(fig, path, inp)


def fig_cycles(inp: F.Inputs, out: Path, size=(12.0, 3.35)) -> Path | None:
    """The improvement cycles on test: each cycle's system minus its starting point, ΔF2 / Δrecall / Δprecision (95%)."""
    import matplotlib.pyplot as plt
    path = Path(out) / "fig_deck_cycles.png"
    rows = cycle_rows(inp)
    if not rows:
        return F._skip(path)
    F._style()
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True)
    fig.subplots_adjust(left=0.27, right=0.985, top=0.9, bottom=0.33, wspace=0.1)
    lim = 0.05
    for r in rows:
        for m in ("f2", "recall", "precision"):
            dd = r["rec"]["result"]["delta"].get(m) or {}
            for v in [dd.get("value")] + list(dd.get("ci95") or []):
                if v is not None:
                    lim = max(lim, abs(v))
    lim = math.ceil((lim + 0.05) * 10) / 10
    for ax, (m, title) in zip(axes, (("f2", "Δ F2"), ("recall", "Δ recall"), ("precision", "Δ precision"))):
        for i, r in enumerate(rows):
            dd = r["rec"]["result"]["delta"].get(m)
            if not dd or not dd.get("ci95"):
                continue
            lo, hi = dd["ci95"]
            col = (F.DIR_COL.get(r["rec"]["direction"], F.GREY) if m == "f2"
                   else (F.TEAL if lo > 0 else (F.RED if hi < 0 else F.GREY)))
            ax.plot([lo, hi], [i, i], color=col, lw=3.2, solid_capstyle="round")
            ax.plot([dd["value"]], [i], "o", color=col, ms=8, mec="white", mew=1)
            ax.text(hi + lim * 0.04, i, f"{dd['value']:+.3f}".replace("-", "−"), ha="left", va="center", fontsize=10.5,
                    color=F.DARK, fontweight="bold" if m == "f2" else "normal")
        ax.axvline(0, color=F.GREY, lw=1, ls="--")
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("after − before (0–1 scale)", fontsize=11)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([_cycle_label(inp, r) for r in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    F._caption(fig, f"{F._n_label(inp)} · 95% note-level paired bootstrap intervals (exploratory) · teal: after better · "
                    "red: before better · grey: no significant difference (not equivalence)", size=10.5)
    return F._save(fig, path, inp)


DECK_FIGURES = {"deck_lookalikes": fig_lookalike_effect, "deck_calibration": fig_calibration, "deck_cycles": fig_cycles}


def make_deck_figures(inp: F.Inputs, out: Path) -> dict[str, Path | None]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return {k: f(inp, out) for k, f in DECK_FIGURES.items()}


# -------------------------------------------------------------------------------------------------------- assembly
MAIN = (s_title, s_task, s_pipeline, s_panel, s_showcase, s_systems, s_protocol,                       # problem, data, method
        s_results_main, s_results_primary, s_robust, s_results_cost,                                  # results
        s_results_types, s_lookalikes, s_calibration, s_examples,                                     # interpretation
        s_cycles, s_v2, s_cycles_test,                                                                 # improvement cycles
        s_achievements, s_conclusion)                                                                  # achievements, end
BACKUP = (s_bk_systems, s_bk_comparisons, s_bk_sensitivity, s_bk_p3, s_bk_subtypes, s_bk_errors, s_interpret, s_hypotheses,
          s_bk_examples, s_bk_panel, s_bk_judges, s_bk_ablations, s_bk_realdata, s_bk_variants, s_bk_v2, s_bk_stage2,
          s_bk_synthetic, s_bk_bugfix, s_bk_latency, s_bk_limitations, s_bk_prior)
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
    figs.update(make_deck_figures(inp, DECK_FIGS if official(inp) else fig_dir / "deck"))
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
