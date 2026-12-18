"""Final presentation (slides/final/ConsultTrace_Final.pptx): the whole project end to end, built from the result files.

Seventeen main slides of about one minute each, in the order the talk answers the course's guide: the project in one
picture (the README's visual abstract); problem (task, why it matters, prior work); data (generation in four steps, "one drug,
four labels"); the AI-panel reference labels (and the open-weight cross-check); systems; method (F2, PR-AUC, P1-P3, the
registration timeline); results (the five headline systems with the floor on the same labels, the three registered
comparisons, what moves F2 besides the model, cost); interpretation and error analysis (false alarms by type, hypotheses,
input -> output examples); improvement cycles with their test effect; achievements, what we would do differently and
specific future work; the answer. Every detail, secondary interval and "Exploratory: ..." sentence lives in the speaker notes
of the presenter copy or on the hidden backup slides (full tables, P3 in full context and its fragility, floors, calibration,
seeds and sensitivity, the deliberation showcase, the open-weight panel check, the examples in full, panel statistics,
ablations, real data in training and prompting, data v2, Stage 2, synthetic splits, debugging, limitations, prior work). The
wording follows the agreed interpretation of the registered analysis: decisions on F2 only, everything else labelled
exploratory, mechanisms labelled as hypotheses (and checked at matched numbers of flags where the registered counts compare
different numbers). Five deck-only figures are drawn here (fig_results_headline, fig_lookalike_effect, fig_calibration,
fig_cycles, fig_moves). Every number is read
from a result file through consulttrace.report.final_figures.Inputs (no number is typed by hand); the registered dev-only
choices (final variants, primary-3 model) come from their records until the final analysis carries them, and the examples
from results/final/examples/ (consulttrace.report.final_examples). A missing input renders an amber "PENDING: <what>" box, so
the deck builds at every stage; --final fails while any placeholder remains, for mock inputs or a dev dry run of the final
analysis, and when a slide shows a real_test note id. Design system: deck_lib (the proposal's navy/teal/amber, Aptos, label
colours) with the talk's accessible sizes on the main slides (body >= 18 pt, table cells >= 14 pt, captions >= 12 pt in
#4A5568, teal small headers 14 pt bold, <= 70 words per slide; checked by layout_warnings). Slide-by-slide design and data
sources: docs/final_deck_outline.md.

The repository deck has no speaker notes (the midterm convention, D33). --with-notes writes the presenter copy with the talk
script (2-5 sentences per slide, then sources and the exploratory details) to build/slides/ConsultTrace_Final_with_notes.pptx.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_deck --render --final          # repository deck, no notes
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_deck --with-notes --render --final --no-visuals
        # presenter copy with speaker notes -> build/slides/ConsultTrace_Final_with_notes.pptx (+ .pdf)
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_deck --analysis results/final/dev_dry_run/final_analysis.json
        # the dev dry run (DEV DRY RUN banners) -> build/slides/ConsultTrace_Final_DRY_RUN.pptx, never slides/
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_figures --write-mock build/mock_final      # fake inputs
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_deck --root build/mock_final --render       # MOCK deck
--render exports the PDF (hidden backup slides included, as scripts/render_slides.sh does) and one PNG per slide with
LibreOffice + PyMuPDF; unlike render_slides.sh, its LibreOffice profile and font cache live under build/, not /tmp. For the
deck of the repository's own inputs it also refreshes the README figures visuals/visual_abstract.png and visuals/pipeline.png
(consulttrace.report.final_visuals: drawn with this deck's design; the pipeline is the detailed version of the backup slide
"the pipeline in one diagram", draw_pipeline).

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
FOOTER_TALK = "ConsultTrace  ·  Final"          # the talk's footer: 12 pt, room for a source credit on the right
SEC = {"def": "Problem", "data": "Data", "method": "Models and methodology", "cycles": "Improvement cycles",
       "results": "Results", "interp": "Interpretation and error analysis", "achieve": "Achievements and future work",
       "concl": "Conclusion", "backup": "Backup"}
PEND_FILL, PEND_TEXT, AMBER_DARK = "FFF4DE", "8A5A00", "9A6B12"
GOOD, BAD = "1F7A5C", "B4473E"
BAD_FILL, BAD_BORDER = "F8E9E7", "E7C4BF"    # a tested and rejected component (data v2)
# the talk's type rules on the main slides (two lecturer reviews): checked by style_warnings and layout_warnings
CAPTION = "4A5568"   # captions, subtitles, footers: 7.5:1 on white (D.SLATE 4.8:1 and D.GREY 3.5:1 are not used there)
KICKER_PT = 14       # teal small headers: 14 pt bold is WCAG "large text", where teal (4.2:1 on white) passes
MIN_PT_ROLE = {"body": 18, "table": 14, "label": 14, "kicker": 14, "caption": 14, "subtitle": 14, "footer": 12, "title": 20}
MAX_WORDS = 70       # slide text of a main slide: everything but the running footer and page number (not text in images)
REPO = "github.com/DanitShifmanAbukasis/ConsultTrace"
REPO_URL = f"https://{REPO}"
JUDGE_MODEL = "Claude Opus 5.5"   # every AI judge (README §4.4; docs/panel_protocol.md §12): also the silver/synthetic labels'
TEST_META = "data/processed/real80_notes_meta.jsonl"   # tracked, label- and text-free: real note id -> split (test-id guard)
VISUAL_ABSTRACT = "visuals/visual_abstract.png"         # the README's visual abstract (final_visuals): main slide 2
PLAN_SUMMARY = "data/synthetic/v1/plan_summary.json"     # n_scenarios: synthetic notes planned (labels fixed first)
FINALIZE_SUMMARY = "data/synthetic/v1/finalize_summary.json"   # overall.keep: synthetic notes kept after checks and audit
POSTHOC = "results/final/posthoc_dev_checks.json"        # real_dev-only matched-flag checks and the P3 arm training runs
OPEN_WEIGHT = "results/final/panel_open_weight_check.json"   # the optional open-weight panel check (real_dev, round 0)
MIDTERM_SUMMARY = "results/metrics/summary.csv"          # the midterm metrics (silver labels): the plan-section rule's floor
SOURCE_URL = "https://www.mtsamples.com"
SOURCE_LINE = "Real-note text: MTSamples.com (shared for educational purposes)"
SOURCE_PARAPHRASE = "Real notes paraphrased from MTSamples.com (shared for educational purposes)"
TEST_USE = "scored once by the frozen final systems, the second use of the test notes"   # the one phrase for them
TEST_USE_SHORT = "scored once by the frozen systems"   # in small boxes, next to a title or subtitle that has TEST_USE
# "one drug, four labels": entity-matched look-alikes as the generator planted them, abridged from one synthetic dev note
# (public synthetic text). Every " … "-separated fragment is checked against the note's statement of that label in
# data/processed/synthetic_statements.jsonl at build time (one_drug_problems); a mismatch becomes a PENDING placeholder.
ONE_DRUG = {"note_id": "syn-cardiology-00029", "drug": "furosemide",
            "rows": (("CRITICAL", "furosemide increased … to 40 mg twice daily"),
                     ("HISTORY", "Furosemide 40 mg … at home"),
                     ("DONE_INPATIENT", "IV furosemide … for 4 days"),
                     ("INPATIENT_PLAN", "IV furosemide … while inpatient"))}
SHOWCASE_SCHEMA = """{
  "schema_version": 1,
  "phase": "syn | dev | test",                       # the panel phase the statement comes from
  "note_id": "mts-1234", "statement_id": "mts-1234#57", "section": "RECOMMENDATIONS",
  "excerpt": "<= 25 words of the statement",       # a real (mts-) note: a paraphrase, or under six words
  "excerpt_kind": "paraphrase (...)",              # required for a real-note excerpt of six words or more
  "credit": "MTSamples.com (...)",                 # optional: the source credit shown after a paraphrase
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
NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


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


def thr(x) -> str:
    """A decision threshold: three decimals, or scientific notation below 0.001 (1.3e-4, never '0.000')."""
    if x is None:
        return "—"
    if x == 0 or abs(x) >= 0.001:
        return f"{x:.3f}"
    m, e = f"{x:.1e}".split("e")
    return f"{m}e{int(e)}"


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
    """deck_lib.Deck plus PENDING placeholders, optional speaker notes and layout checks. With `talk` (the final deck) the
    main slides follow the talk's type rules (MIN_PT_ROLE, CAPTION, KICKER_PT); every text box is named after its role
    ("ct-body", "ct-caption", ...) so that style_warnings can check them. Without it (the README figures of final_visuals)
    the helpers keep the proposal's original sizes."""

    def __init__(self, with_notes: bool = False, talk: bool = False):
        super().__init__(FOOTER_TALK if talk else FOOTER)
        self.with_notes = with_notes
        self.talk = talk
        self.pending: list[str] = []

    @property
    def main(self) -> bool:
        """A main slide of the talk (the type rules apply), not a backup slide or a README figure."""
        return self.talk and not self.backup

    def text(self, slide, x, y, w, h, text, size=14, *args, role: str = "body", **kw):
        tb = super().text(slide, x, y, w, h, text, size, *args, **kw)
        tb.name = f"ct-{role}"
        return tb

    def content_slide(self, title, subtitle=None, section=None):
        if not self.talk:
            return super().content_slide(title, subtitle, section)
        s = self.prs.slides.add_slide(self.layout)
        self.n += 1
        self.titles.append((s, title))
        self._register(s)
        tsize = 29 if len(title) <= 56 else (26 if len(title) <= 64 else 23)  # keep titles on one line
        self.text(s, 0.6, 0.46, 12.1, 0.58, title, size=tsize, bold=True, color=D.NAVY, role="title")
        if subtitle:
            ssize = 16 if len(subtitle) <= 104 else 14 if len(subtitle) <= 120 else 12.5
            if len(subtitle) > 138:
                self.warnings.append(f"slide {self.n}: subtitle too long ({len(subtitle)} chars) — it will wrap onto the divider")
            self.text(s, 0.62, 1.07, 11.95, 0.45, subtitle, size=ssize, color=CAPTION, role="subtitle")
        self.line(s, 0.63, 1.57, 12.63, 1.57, color=D.BORDER, width=1.0)
        foot = self.footer + (f"  ·  {section}" if section else "")
        self.text(s, 0.62, 7.05, 5.2, 0.3, foot, size=12, color=CAPTION, role="footer")
        self.text(s, 12.0, 7.05, 0.7, 0.3, str(self.n), size=12, color=CAPTION, align="r", role="footer")
        return s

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
                  size=size, anchor="m", align="c", role="pending")

    def missing(self, s, c, x, y, w, h, what: str, size: float = 13) -> None:
        """A missing input: a PENDING box for the repository's own inputs, a neutral note for any other input root."""
        if c.official_root():
            self.pending_box(s, x, y, w, h, what, size=size)
        else:
            self.text(s, x, y, w, 0.6, f"Not in this input root: {what}", size=12, italic=True, color=CAPTION,
                      role="caption")

    def figure(self, s, path, x, y, w, h, what: str) -> None:
        if path and Path(path).exists():
            self.image(s, path, x, y, w=w, h=h)
        else:
            self.pending_box(s, x, y, w, h, what)

    def say(self, s, talk: str, sources: str = "", details: str = "") -> None:
        """Speaker notes (presenter copy only): the talk script (2-5 sentences), then the sources and, for the main slides,
        the details that left the slide (exploratory numbers, secondary intervals, caveats)."""
        if self.with_notes:
            self.notes(s, f"SAY: {talk}" + (f"\n\nSOURCES: {sources}" if sources else "")
                       + (f"\n\nDETAILS: {details}" if details else ""))

    def kicker(self, s, x, y, w, text: str, color: str = D.TEAL, size: float | None = None) -> None:
        size = size or (KICKER_PT if self.main else 11)
        self.text(s, x, y, w, 0.32 if size > 12 else 0.27, text, size=size, bold=True, color=color, role="kicker")

    def caption(self, s, x, y, w, text: str, h: float = 0.3, size: float = 11) -> None:
        if self.talk:
            self.text(s, x, y, w, h, text, size=max(size, 14 if self.main else 12), italic=True, color=CAPTION,
                      role="caption")
        else:
            self.text(s, x, y, w, h, text, size=size, italic=True, color=D.SLATE, role="caption")

    def chip(self, slide, x, y, w, label, h=0.3, size=11):
        col = D.CHIP_TEXT.get(label, D.LABEL_COLORS.get(label, D.TEAL))
        self.rect(slide, x, y, w, h, fill="F3F6F8", border="F3F6F8")
        self.text(slide, x, y, w, h, D.LABEL_NAMES.get(label, label), size=max(size, 14) if self.main else size, bold=True,
                  color=col, align="c", anchor="m", role="label")

    def body(self, s, x, y, w, h, paras, size: float = 18, **kw):
        """Body text of a main slide (>= 18 pt)."""
        return self.text(s, x, y, w, h, paras, size=size, role="body", **kw)

    @staticmethod
    def link(shape, url: str) -> None:
        """Make a whole shape a hyperlink (the text keeps its colour, unlike a run hyperlink)."""
        shape.click_action.hyperlink.address = url

    def source_line(self, s, text: str = SOURCE_LINE) -> None:
        if self.talk:
            tb = self.text(s, 5.0, 7.05, 6.95, 0.3, text, size=12, color=CAPTION, align="r", role="caption")
            self.link(tb, SOURCE_URL)
            return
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

    def file(self, rel: str):
        """A JSON result file of the input root (None when missing)."""
        return F._load_json(self.inp.root / rel)

    def official_root(self) -> bool:
        return self.inp.root == ROOT.resolve() and not self.inp.mock


# ----------------------------------------------------------------------------------------------------------- phrases
P_SIDES = {"P1": ("trained", "untrained"), "P2": ("BERT", "Llama-70B"),
           "P3": ("arm with look-alikes", "arm without look-alikes")}
P_KICKER = {"P1": "P1  SAME QWEN: TRAINED VS UNTRAINED", "P2": "P2  TRAINED BERT VS PROMPTED LLAMA-70B",
            "P3": "P3  LOOK-ALIKES IN TRAINING: WITH VS WITHOUT"}
HYPOTHESIS = {"P1": "Training on synthetic notes helps a small model",
              "P2": "Small trained model beats big prompted LLM",
              "P3": "Look-alikes help (look-alike-rich arm)"}


def verdict(p: dict | None, pid: str | None = None) -> str | None:
    """The registered hypothesis' verdict in the README's words (§6.9): A better = supported; otherwise "not supported"
    ("on F2" for P1, whose exploratory precision and PR-AUC rose), or, when B was better at the registered operating
    point (the dev-chosen thresholds), "not supported at the registered operating point" — never "contradicted"."""
    if not p:
        return None
    return {"a_better": "supported", "b_better": "not supported at the registered operating point",
            "no_significant_difference": "not supported on F2" if pid == "P1" else "not supported"}[p["decision"]]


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
    """What training on our synthetic notes did besides the registered F2 decisions: P1's precision and threshold-free
    ranking (PR-AUC, 95%) and P3's recall at the dev-chosen threshold. EXPLORATORY support (the decisions are on F2 only):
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
            out.append("the look-alike-rich arm had lower recall at its dev-chosen threshold (P3)")
    return out


def recall_change(c: Ctx, pid: str = "P1") -> str | None:
    """'no detectable change in recall (Δ −0.015, CI −0.126 to +0.104)' when the primary's recall interval includes 0."""
    d = c.delta(c.prim(pid), "recall") if c.prim(pid) else None
    if not d or not d.get("ci") or _significant(d):
        return None
    return f"no detectable change in recall (Δ {sg(d['value'], 3)}, CI {sg(d['ci'][0], 3)} to {sg(d['ci'][1], 3)})"


# ------------------------------------------------------------------------------------------------- 1 · definition
def qr_png(url: str, out: Path) -> Path | None:
    """A QR code of `url` as a PNG, or None when the optional `qrcode` package is not installed (not a dependency)."""
    try:
        import qrcode
    except ImportError:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    qrcode.make(url, border=1).save(str(out))
    return out


def s_title(d: FinalDeck, c: Ctx):
    month = _dt.date.today().strftime("%B %Y")
    s = d.prs.slides.add_slide(d.layout)
    d.titles.append((s, "TITLE"))
    d._register(s)
    d.n += 1
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = D.rgb(D.NAVY)
    d.rect(s, 0, 0, 0.16, 7.5, fill=D.TEAL, border=None, radius=False)
    d.text(s, 0.9, 1.3, 10.8, 0.95, "ConsultTrace", size=48, bold=True, color=D.WHITE, role="title")
    d.text(s, 0.9, 2.42, 10.9, 1.27, ["Finding the post-discharge action items", "in specialist consultation notes"],
           size=26, color="DDECEC", role="title")
    d.line(s, 0.93, 4.0, 6.63, 4.0, color=D.AMBER, width=3.0)
    d.body(s, 0.9, 4.25, 9.2, 0.42, "LLM & Its Applications  ·  Final presentation", color="C7D4DB")
    d.body(s, 0.9, 4.72, 9.2, 0.42, "Danit Shifman Abukasis  |  David Levin", color="C7D4DB")
    repo = d.body(s, 0.9, 5.4, 9.2, 0.45, [[{"t": "Repository:  ", "color": "C7D4DB"},
                                            {"t": REPO, "bold": True, "color": D.WHITE}]])
    d.link(repo, REPO_URL)
    qr = c.figs.get("qr")
    if qr and Path(qr).exists():   # only when the optional qrcode package is installed
        d.rect(s, 10.4, 4.15, 2.05, 2.05, fill=D.WHITE, border=D.WHITE)
        d.link(d.image(s, qr, 10.5, 4.25, w=1.85, h=1.85), REPO_URL)
        d.text(s, 10.15, 6.28, 2.55, 0.32, "the repository", size=14, color="C7D4DB", align="c", role="caption")
    d.text(s, 0.9, 6.72, 9.3, 0.32, f"Bar-Ilan University  ·  Lecturer: A. Apartsin  ·  {month}", size=14, color="AEBBC6",
           role="caption")
    d.say(s, "We are Danit and David. ConsultTrace finds, in a specialist's consultation note, the action items the family "
             "doctor must act on after discharge, and ignores the statements that only look like them. Today we show the "
             "final, registered answer to our research question and how we got there; code, data and results are in the "
             "repository on the slide.", REPO_URL)


def crop_abstract(src: Path, out: Path) -> Path | None:
    """The visual abstract without its own title and subtitle (the slide has its title): everything below the figure's
    divider line (final_visuals draws it at 1.27 in of 7.25 in), trimmed to the drawn content with a small margin."""
    if not Path(src).exists():
        return None
    from PIL import Image, ImageChops
    im = Image.open(src).convert("RGB")
    ppi = im.width / 13.333
    body = im.crop((0, int(1.36 * ppi), im.width, im.height))
    bbox = ImageChops.difference(body, Image.new("RGB", body.size, (255, 255, 255))).point(lambda v: 255 if v > 24 else 0).getbbox()
    if bbox:
        pad = int(0.06 * ppi)
        body = body.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(body.width, bbox[2] + pad),
                          min(body.height, bbox[3] + pad)))
    out.parent.mkdir(parents=True, exist_ok=True)
    body.save(out)
    return out


def s_abstract(d: FinalDeck, c: Ctx):
    s = d.content_slide("ConsultTrace in one picture", None, SEC["def"])
    p = c.figs.get("abstract")
    if p and Path(p).exists():
        from PIL import Image
        w_px, h_px = Image.open(p).size
        h = 6.98 - 1.66
        w = min(12.4, h * w_px / h_px)
        h = w * h_px / w_px
        d.image(s, p, (13.333 - w) / 2, 1.66, w=w, h=h)
    elif c.official_root():
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, f"the visual abstract ({VISUAL_ABSTRACT}: python -m "
                                                "consulttrace.report.final_visuals)", size=14)
    else:   # another input root: its abstract is drawn by final_visuals --root <root>, not by the deck
        d.caption(s, 0.65, 1.85, 12.0, f"The visual abstract of this input root: python -m consulttrace.report.final_visuals "
                                       f"--root <root> ({VISUAL_ABSTRACT})", h=0.7, size=14)
    d.say(s, "The whole project in one picture. A consultation note is split into statements, and for each one the model "
             "answers a single question: must the family doctor act on it after discharge? Action items are kept; history, "
             "ruled-out diagnoses, treatments already given and in-hospital orders, the look-alikes, are left out. We train "
             "small models on synthetic notes with planted look-alikes, compare them with prompted LLMs on real notes "
             "labelled by an AI panel, and the bottom line gives the registered answer that the next slides build up.",
          f"{VISUAL_ABSTRACT} (consulttrace.report.final_visuals: drawn with this deck's design from the same result files; "
          "the slide shows it below its own title).")


def kripalani() -> dict | None:
    """{'followup': '2–43%', 'pending': '65%'}: discharge summaries lacking follow-up plans and pending test results
    (Kripalani et al., JAMA 2007), from the literature review (README §1, the paper's introduction)."""
    p = ROOT / "docs" / "literature_review.md"
    t = p.read_text(encoding="utf-8") if p.exists() else ""
    m = re.search(r"Kripalani.*?pending test results \(([^)]+)\), follow-up plans \(([^)]+)\)", t)
    return {"pending": m.group(1), "followup": m.group(2)} if m else None


# prior work in one line (docs/literature_review.md: [1] CLIP, Mullenbach et al., ACL-IJCNLP 2021; [2] Dalmia, Mantravadi &
# Desikan, IEEE ICHI 2026 — both on ICU discharge notes of MIMIC-III; look-alikes only through CLIP's annotation rules)
PRIOR = "ICU discharge notes, look-alikes via annotation rules."
PRIOR_LEAD = "Prior work (CLIP; Dalmia 2026): "
NEW_HERE = "consultation notes, typed look-alikes planted before generation, a registered real-note test."


def s_task(d: FinalDeck, c: Ctx):
    s = d.content_slide("Task: post-discharge action items, not look-alikes", None, SEC["def"])
    d.rect(s, 0.65, 1.8, 12.0, 1.0, fill=D.NAVY, border=D.NAVY)
    d.body(s, 0.95, 1.84, 11.4, 0.92, [[{"t": "Must the family doctor act on this statement after discharge?", "bold": True,
                                         "color": D.WHITE}]], size=26, anchor="m")
    kp = kripalani()
    d.body(s, 0.65, 2.9, 12.0, 0.5, [[{"t": f"Discharge summaries lack follow-up plans ({kp['followup']}), pending test "
                                            f"results ({kp['pending']}): ", "color": D.NAVY},
                                       {"t": "Kripalani, JAMA 2007", "italic": True, "color": CAPTION}]] if kp else
           [[d.pend_run("Kripalani 2007 numbers (docs/literature_review.md)")]], size=18)
    d.rect(s, 0.65, 3.55, 12.0, 1.3, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, 0.9, 3.63, 11.5, "RESEARCH QUESTION")
    d.body(s, 0.9, 3.97, 11.5, 0.82, ["Does training on synthetic notes with look-alikes beat a prompted LLM",
                                      "on real notes?"], size=22, bold=True, color=D.NAVY)
    d.rect(s, 0.65, 5.05, 12.0, 1.85, fill=D.PANEL, border=D.BORDER)
    d.body(s, 0.9, 5.12, 11.5, 1.72, [[{"t": PRIOR_LEAD, "bold": True, "color": D.NAVY}, {"t": PRIOR}],
                                      [{"t": "New: ", "bold": True, "color": D.TEAL}, {"t": NEW_HERE}]],
           anchor="m", space_after=6)
    d.say(s, (f"Discharge communication is known to be incomplete: in a systematic review, discharge summaries lacked the "
              f"follow-up plan in {kp['followup']} and the pending test results in {kp['pending']} of cases (Kripalani and "
              "colleagues, JAMA 2007). " if kp else "")
             + "Our task: for each statement of a specialist's consultation note, must the family doctor act on it after "
               "discharge, while the look-alikes, history, ruled-out diagnoses, treatments already given and in-hospital "
               "orders, are left out. The research question is whether training on synthetic notes with planted look-alikes "
               "beats simply prompting an off-the-shelf LLM on real notes. The closest prior work, CLIP and the LLM study of "
               "Dalmia and colleagues, uses ICU discharge notes and handles look-alikes only through annotation rules; we add "
               "consultation notes, typed look-alikes planted before generation and a registered test on real notes.",
          "docs/literature_review.md (ref. 17: Kripalani et al., JAMA 2007, a systematic review of 55 observational and 18 "
          "intervention studies; [1] CLIP: Mullenbach et al., ACL-IJCNLP 2021; [2] Dalmia, Mantravadi & Desikan, IEEE ICHI "
          "2026); README §1; docs/annotation_guidelines.md (CRITICAL = an actionable post-discharge item, not a severity "
          "rating).",
          "Users: the writers of discharge letters (a physician or an LLM) and the family doctors who read them. The metric, "
          "F2 of CRITICAL, is defined on the method slide; Stage 2 (omissions in discharge letters, exploratory) is listed "
          "with the achievements.")


D_FILL, D_BORDER = "EEF2F7", "D5DEE8"   # the unlabelled-real-notes (distillation) row


def pipeline_rows(c: Ctx, detail: bool = False) -> list[tuple[str, str, str, list[tuple[str, str, str | None]]]]:
    """The final pipeline as rows (kicker, fill, border, [(box title, box text, style)]): synthetic notes (v1; data v2
    tested and rejected), real notes with AI-panel labels, unlabelled real notes for distillation (D), and the models with
    the registered evaluation (dev thresholds, freeze, test notes scored once by the frozen systems) and Stage 2. The backup
    slide "the pipeline in one diagram" draws the compact version, the README figure visuals/pipeline.png
    (consulttrace.report.final_visuals) the detailed one."""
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
                ("Student · BERT", "+ Llama-labelled consults: synthetic v1 + pseudo-labelled real statements, 3 seeds", None)]
        ev = [("Classify", "BERT (+ Llama-labelled consults) · Qwen + LoRA · prompted LLMs", None),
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
                ("Student · BERT", "+ Llama-labelled consults", None)]
        ev = [("Classify", "BERT · Qwen + LoRA · LLMs", None),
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


def one_drug_problems(root: Path = ROOT) -> list[str] | None:
    """Check the abridged ONE_DRUG rows against the planted statements of their synthetic note: every ' … '-separated
    fragment must be part of the note's statement with that label. None when the statements file is missing."""
    p = Path(root) / "data" / "processed" / "synthetic_statements.jsonl"
    if not p.exists():
        return None
    key = f'"note_id": "{ONE_DRUG["note_id"]}"'
    texts: dict[str, list[str]] = {}
    with p.open(encoding="utf-8") as fh:
        for ln in fh:
            if key in ln:
                r = json.loads(ln)
                if r.get("planted"):
                    texts.setdefault(r.get("type"), []).append(r.get("text") or "")
    out = []
    for lab, abridged in ONE_DRUG["rows"]:
        frags = [x.strip() for x in abridged.split("…") if x.strip()]
        if not any(all(fr in t for fr in frags) for t in texts.get(lab, [])):
            out.append(f"{lab}: '{abridged}' is not an excerpt of {ONE_DRUG['note_id']}")
    return out


def generation_counts(c: Ctx) -> tuple[int | None, int | None]:
    """(synthetic notes planned, kept): data/synthetic/v1/plan_summary.json n_scenarios (every label fixed before any
    text) and finalize_summary.json overall.keep (after validation, knowledge-base rules and the cross-family audit)."""
    plan, fin = c.file(PLAN_SUMMARY) or {}, c.file(FINALIZE_SUMMARY) or {}
    return plan.get("n_scenarios"), ((fin.get("overall") or {}).get("keep") or c.syn_total("notes"))


GEN_STEPS = ("Knowledge base", "Labels fixed first", "LLM writes the note", ("Checks +", "cross-family audit"))


def s_data(d: FinalDeck, c: Ctx):
    n_dev, n_test = c.real_split("real_dev"), c.real_split("real_test")
    s = d.content_slide("Data: synthetic to train, real to evaluate", None, SEC["data"])
    n = len(GEN_STEPS)
    sw = (12.0 - 0.4 * (n - 1)) / n
    for i, t in enumerate(GEN_STEPS):
        x = 0.65 + i * (sw + 0.4)
        d.rect(s, x, 1.78, sw, 0.72, fill=D.PANEL if i != 1 else D.PANEL_TEAL, border=D.BORDER_TEAL if i == 1 else D.BORDER)
        d.body(s, x + 0.08, 1.8, sw - 0.16, 0.68, [[{"t": ln, "bold": True, "color": D.NAVY}]
                                                    for ln in (t if isinstance(t, tuple) else (t,))], align="c", anchor="m")
        if i < n - 1:
            d.arrow(s, x + sw + 0.08, 2.0, 0.24, 0.3)
    planned, kept = generation_counts(c)
    if planned is None and not c.official_root():
        top_ = (c.v(kept, "synthetic notes kept"), "synthetic notes kept")
    else:
        top_ = (f"{c.v(planned, 'synthetic notes planned')} → {c.v(kept, 'synthetic notes kept')}",
                "synthetic notes: planned → kept")
    boxes = ((top_[0], top_[1], D.TEAL, D.PANEL),
             (c.v(c.real_total("notes"), "real notes"),
              f"real MTSamples notes: {c.v(n_dev, 'dev notes')} dev, {c.v(n_test, 'test notes')} test", D.NAVY, D.WHITE))
    for i, (num, what, col, fill) in enumerate(boxes):
        y = 2.75 + i * 2.1
        d.rect(s, 0.65, y, 4.7, 1.95, fill=fill, border=D.BORDER)
        d.body(s, 0.9, y + 0.1, 4.3, 0.75, num, size=34, bold=True, color=col)
        d.body(s, 0.9, y + 0.88, 4.3, 0.95, what)
    x0 = 5.7
    d.kicker(s, x0, 2.75, 6.9, "ONE DRUG, FOUR LABELS")
    probs = one_drug_problems()
    drug = re.compile(rf"({ONE_DRUG['drug']})", re.I)
    for i, (lab, abridged) in enumerate(ONE_DRUG["rows"]):
        y = 3.15 + i * 0.8
        d.chip(s, x0, y + 0.1, 2.55, lab, h=0.5, size=14)
        runs = [{"t": part, "bold": True, "color": D.TEAL} if drug.fullmatch(part) else {"t": part}
                for part in drug.split(abridged) if part]
        d.body(s, x0 + 2.75, y, 4.2, 0.7, [runs], anchor="m")
    d.caption(s, x0, 6.42, 6.9, "abridged synthetic note", size=14)
    if probs:
        d.text(s, x0, 6.05, 6.9, 0.35, [[d.pend_run("one-drug example: " + "; ".join(probs), 12)]], size=12, role="pending")
    pool = (c.inp["pool"] or {}).get("counts") or {}
    kb = c.kb or {}
    vd = c.inp.v2_verdict()
    d.say(s, "We train on synthetic consultation notes and evaluate only on real ones. Generation runs in four steps: a "
             "knowledge base of case archetypes, a scenario that fixes every action item and its typed, entity-matched "
             "look-alikes first, an LLM that writes the note around them, and code checks plus an audit by a second LLM "
             + (f"family; {planned:,} notes were planned and {kept:,} kept. " if planned and kept else "family. ")
             + "Here one drug, furosemide, appears in one synthetic note as an action item, as history, as a treatment "
             "already given and as an in-hospital order. The "
             f"{c.v(c.real_total('notes'), 'real notes')} real notes come from MTSamples: {c.n_dev()} dev notes set every "
             f"threshold and choice, and the {c.n_test()} test notes were {TEST_USE}.",
          f"{PLAN_SUMMARY} (n_scenarios), {FINALIZE_SUMMARY} (overall.keep, exclusions); data/processed/dataset_summary.json; "
          "configs/kb/ (KB loader); data/real/mtsamples_stats.json; "
          f"data/processed/synthetic_statements.jsonl ({ONE_DRUG['note_id']}, planted statements; checked at build time); "
          "data/real/distill/pool_manifest.json; data/synthetic/v2/acceptance.json.",
          f"Synthetic v1: {c.v(kept, 'synthetic notes kept')} of {c.v(planned, 'synthetic notes planned')} planned notes "
          f"kept, {c.v(c.syn_total('statements'), 'synthetic statements')} statements, from {c.v(kb.get('archetypes'), 'KB')} "
          f"case archetypes in {c.v(kb.get('specialties'), 'KB')} specialties, written by Gemma-4 and gpt-oss-120b (Qwen3.6 "
          "only for a held-out test split); excluded: failed validation, knowledge-base contradictions, too many unplanted "
          f"recommendations. The example is synthetic dev note {ONE_DRUG['note_id']}, abridged. Real: "
          f"{c.v(c.real_total('statements'), 'real statements')} statements. "
          + (f"Data v2 (realistic plan sections) was tested in {plural(vd['pilots'], 'pilot')} and {vd['result']} by its "
             "pre-registered criteria (backup). " if vd else "")
          + f"Exploratory: BERT + Llama-labelled consults adds {c.v(pool.get('kept_notes'), 'D pool manifest')} unlabelled "
            f"in-scope MTSamples consults ({c.v(pool.get('statements'), 'D pool manifest')} statements) labelled zero-shot by "
            "Llama-3.3-70B.")


def s_bk_pipeline(d: FinalDeck, c: Ctx):
    n_dev, n_test = c.real_split("real_dev"), c.real_split("real_test")
    s = d.content_slide("Backup — the pipeline in one diagram",
                        f"Real notes: {c.v(n_dev, 'dev notes')} dev (thresholds) and {c.v(n_test, 'test notes')} test, "
                        f"{TEST_USE}", SEC["backup"])
    y = draw_pipeline(d, s, c, top=1.72)
    d.caption(s, 0.65, y - 0.06, 12.0, "Entity-matched look-alikes: one drug as action, history and in-hospital order.",
              h=0.32, size=12)
    d.say(s, "Synthetic notes are generated from a knowledge base: a sampler fixes the actions and the look-alikes first, "
             "an LLM writes the note around them, and code plus a second LLM family check it; a revised data v2 was tested "
             "and rejected by its pre-set criteria. Real MTSamples notes are only evaluated, against labels from five AI "
             "judges; unlabelled real consults, labelled by Llama-70B, train a distilled BERT student (D).",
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
    """'BERT: label smoothing; LoRA: v1': the registered final variant of each trained model (final analysis or the
    dev-only record), in plain words."""
    vc = c.inp.variant_choice()
    return "; ".join(f"{'LoRA' if k.startswith('lora') else 'BERT'}: {F.VARIANT_TAG.get(v.get('chosen'), v.get('chosen'))}"
                     for k, v in vc.items() if v.get("chosen")) or None


def variant_names(c: Ctx) -> str | None:
    """'BERT, label smoothing; LoRA v1': the final variants by name."""
    vc = c.inp.variant_choice()
    out = []
    for k in ("bert_best", "lora_best"):
        ch = (vc.get(k) or {}).get("chosen")
        if ch:
            out.append(f"{'LoRA' if k.startswith('lora') else 'BERT'} v1" if ch in ("bert", "lora")
                       else F.DISPLAY.get(ch, (ch,))[0])
    return "; ".join(out) or None


def stage2_best(c: Ctx) -> dict | None:
    """The best Stage-2 detector with the gold action-item lists (highest omission recall, then fewest false alarms)."""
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
def deliberation_effect(c: Ctx) -> dict | None:
    """The panel's final labels vs the round-0 majority on the synthetic statements that went to deliberation (labels known
    by construction), in counts: {n, final, r0 (six-way accuracy), final_k, r0_k (right of n), bin_final, bin_r0}."""
    ref = ((c.panel("syn") or {}).get("reference") or {})
    a, b = ref.get("final_on_deliberated") or {}, ref.get("r0_majority_on_deliberated") or {}
    if a.get("accuracy_6way") is None or b.get("accuracy_6way") is None or not a.get("n"):
        return None
    n = a["n"]
    k = lambda x: round((x or 0) * n)  # noqa: E731
    return {"n": n, "final": a["accuracy_6way"], "r0": b["accuracy_6way"], "final_k": k(a["accuracy_6way"]),
            "r0_k": k(b["accuracy_6way"]), "bin_final": k(a.get("accuracy_binary")), "bin_r0": k(b.get("accuracy_binary"))}


def minority_moves(c: Ctx) -> list[tuple[str, int, int]]:
    """[(phase, changes that went to the round-0 minority view, labels deliberation changed)] for syn, dev and test
    (panel stats: deliberation.minority_view_won, changed_by_deliberation)."""
    out = []
    for ph in ("syn", "dev", "test"):
        dl = (c.panel(ph) or {}).get("deliberation") or {}
        if dl.get("changed_by_deliberation") is not None and dl.get("minority_view_won") is not None:
            out.append((ph, dl["minority_view_won"], dl["changed_by_deliberation"]))
    return out


def deliberation_line(c: Ctx) -> list[dict]:
    de = deliberation_effect(c)
    if not de:
        return [c.d.pend_run("deliberation accuracy on the synthetic check (panel.stats reference.*_on_deliberated)")]
    mv = minority_moves(c)
    every = bool(mv) and all(a == b for _, a, b in mv)
    return [{"t": "Deliberation: ", "bold": True, "color": D.NAVY},
            {"t": f"{de['final_k']} of {de['n']} right, round-0 majority {de['r0_k']}"
                  + ("; every change moved to the minority view" if every else "")}]


def open_weight(c: Ctx) -> dict | None:
    """The optional open-weight panel check (Mistral-Small-3.2-24B, round 0, real_dev only, after the freeze) against the
    Claude panel: {kb, kb_ci, k6, crit, ow_crit, both, n_dis, boundary, r0_ow, r0_claude, silver_claude, silver_ow, model}."""
    x = c.file(OPEN_WEIGHT)
    v = (x or {}).get("vs_claude_final") or {}
    if v.get("kappa_binary") is None:
        return None
    cr = v.get("critical") or {}
    conf = v.get("confusion") or {}
    labs, mat = conf.get("labels") or [], conf.get("matrix") or []
    boundary = None
    if "CRITICAL" in labs and "INPATIENT_PLAN" in labs and mat:
        i, j = labs.index("CRITICAL"), labs.index("INPATIENT_PLAN")
        boundary = mat[i][j] + mat[j][i]
    r0 = x.get("round0_agreement") or {}
    sil = x.get("silver") or {}
    ci_ = ((v.get("bootstrap_95") or {}).get("kappa_binary") or {})
    model = str(((x.get("model") or {}).get("repo") or "")).split("/")[-1]
    m = re.match(r"([A-Za-z]+-[A-Za-z]+-[\d.]+-\d+B)", model)
    return {"kb": v["kappa_binary"], "kb_ci": (ci_.get("lo"), ci_.get("hi")), "k6": v.get("kappa_6way"),
            "acc6": v.get("accuracy_6way"), "crit": cr.get("reference_critical"), "ow_crit": cr.get("panel_critical"),
            "both": cr.get("tp"), "n_dis": (cr.get("fp") or 0) + (cr.get("fn") or 0), "boundary": boundary,
            "precision": cr.get("precision"), "recall": cr.get("recall"), "n": v.get("n"),
            "r0_ow": (r0.get("open_weight") or {}).get("fleiss_kappa_binary"),
            "r0_claude": (r0.get("claude_same_statements") or {}).get("fleiss_kappa_binary"),
            "r0_ow6": (r0.get("open_weight") or {}).get("fleiss_kappa_6way"),
            "r0_claude6": (r0.get("claude_same_statements") or {}).get("fleiss_kappa_6way"),
            "silver_claude": (sil.get("claude_final") or {}).get("kappa_binary"),
            "silver_ow": (sil.get("open_weight_panel") or {}).get("kappa_binary"),
            "model": m.group(1) if m else (model or "an open-weight model"), "created": x.get("created_at")}


OW_READING = ("The labels carry more uncertainty than the panel's internal agreement suggests; this does not show which "
              "panel is right.")


def s_panel(d: FinalDeck, c: Ctx):
    s = d.content_slide(f"Reference labels: {NUM_WORDS[len(F.JUDGES)]} AI judges, checked on known labels", None,
                        SEC["data"])
    syn, dev, test = c.panel("syn"), c.panel("dev"), c.panel("test")
    ow = open_weight(c)
    d.rect(s, 0.65, 1.8, 4.4, 5.1, fill=D.NAVY, border=D.NAVY)
    d.body(s, 0.95, 2.05, 3.9, 0.7, JUDGE_MODEL, size=32, bold=True, color=D.WHITE)
    for i in range(len(F.JUDGES)):   # one disc per judge (five clinical roles: in the notes)
        d.rect(s, 1.0 + i * 0.72, 3.15, 0.5, 0.5, fill=D.TEAL if i % 2 == 0 else D.AMBER, border=None, shape=MSO_SHAPE.OVAL)
    d.body(s, 0.95, 4.2, 3.9, 1.5, "same family as silver labels", size=22, color="DDECEC")
    x0, w = 5.3, 7.35
    k = ((syn or {}).get("reference") or {}).get("final") or {}
    d.rect(s, x0, 1.8, w, 1.95, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, x0 + 0.22, 1.88, w - 0.4, "KNOWN LABELS")
    d.body(s, x0 + 0.22, 2.2, w - 0.4, 0.55,
           [[{"t": f"CRITICAL recall {f3(k['critical']['recall'])} · precision {f3(k['critical']['precision'])}"}]
            if k else [d.pend_run("synthetic check statistics")]], size=24, bold=True, color=D.NAVY)
    d.body(s, x0 + 0.22, 2.82, w - 0.4, 0.85, [deliberation_line(c)])
    d.rect(s, x0, 3.9, w, 1.35, fill=D.WHITE, border=D.BORDER)
    d.kicker(s, x0 + 0.22, 3.98, w - 0.4, "BINARY κ · REAL DEV")
    if ow:
        kap = [{"t": f"{f2(ow['r0_claude'])} within our panel · {f2(ow['kb'])} vs an open-weight panel"}]
    elif dev:
        kap = [{"t": f"{f3(dev['round0']['fleiss_kappa_6way'])} within our panel (six-way)"}]
    else:
        kap = [d.pend_run("panel statistics")]
    if not ow and c.official_root():
        kap.append(d.pend_run(f"open-weight panel check ({OPEN_WEIGHT})"))
    d.body(s, x0 + 0.22, 4.32, w - 0.4, 0.85, [kap], size=22, bold=True, color=D.NAVY)
    if ow:
        d.rect(s, x0, 5.4, w, 1.5, fill=D.WHITE, border=D.AMBER, line_w=1.2)
        d.body(s, x0 + 0.22, 5.45, w - 0.44, 1.4, OW_READING, anchor="m")
    res = (test or {}).get("resolution") or {}
    src = res.get("by_source") or {}
    fb = res.get("fallback") or {}
    rounds = "/".join(str(src.get(f"panel:consensus_r{r}", 0)) for r in (1, 2, 3))
    de = deliberation_effect(c)
    dl = (test or {}).get("deliberation") or {}
    mv = minority_moves(c)
    d.say(s, f"Human labels for all {c.v(c.real_total('statements'), 'real statements')} real statements were not feasible, "
             f"so five LLM judges, one model in five clinical roles, label every statement: blind first, then up to three "
             "rounds of deliberation on disputes, then a fixed majority rule. On synthetic notes with known labels the "
             f"panel found {pc((k.get('critical') or {}).get('recall'))} of the action items, but deliberation did not make "
             "the labels more accurate, and on real notes the judges' near-perfect agreement measures one model's "
             "self-consistency, not accuracy. "
             + ("An independent open-weight panel with the same prompts agrees with ours only moderately, so the labels carry "
                "more uncertainty than the panel's internal agreement suggests; this does not show which panel is right. "
                if ow else "")
             + "These are AI-made labels, not human gold.",
          "docs/panel_protocol.md; data/synthetic/panel_validation/final/stats.json (reference.final, final_on_deliberated, "
          "r0_majority_on_deliberated, deliberation); data/real/panel/{dev,test}/final/stats.json; "
          f"{OPEN_WEIGHT} (and .md); README §4.4.",
          f"Judges: {', '.join(F.ROLE_TITLES[j].lower() for j in F.JUDGES)}; all {JUDGE_MODEL}, the model family of the "
          "midterm silver labels and of the synthetic labels, so their errors are correlated. "
          + (f"Synthetic check ({syn['n_notes']} notes): six-way κ {f3(k.get('kappa_6way'))} against the known labels; no "
             "acceptance threshold was registered. " if k and syn else "")
          + (f"Deliberated synthetic statements (n = {de['n']}): the final label was right for {de['final_k']} and the "
             f"round-0 majority for {de['r0_k']} (six-way; binary {de['bin_final']} and {de['bin_r0']} of {de['n']}). "
             if de else "")
          + ("Every label the deliberation changed moved to the round-0 minority view ("
             + "; ".join(f"{PHASE_WORD.get(ph, ph)} {a} of {b}" for ph, a, b in mv) + "). " if mv else "")
          + (f"Round-0 Fleiss κ (six-way): {f3(dev['round0']['fleiss_kappa_6way'])} dev, "
             f"{f3(test['round0']['fleiss_kappa_6way'])} test. " if dev and test else "")
          + (f"Test notes: {pc(test['round0']['unanimous_6way']['rate'])} unanimous in round 0; "
             f"{res.get('disputed_after_round0', 0):,} disputes, consensus in rounds 1/2/3: {rounds}, "
             f"{(fb.get('majority') or 0) + (fb.get('majority_tiebreak') or 0)} by the majority fallback; "
             f"{dl.get('changed_by_deliberation', '—')} final labels differ from the round-0 majority. " if test else "")
          + (f"Open-weight check (registered as optional; real_dev only, run after the freeze; changes no decision): the "
             f"same five judge prompts on {ow['model']} (4-bit, local, no deliberation) vs our final labels: binary κ "
             f"{f3(ow['kb'])} {ci(ow['kb_ci'])}, six-way κ {f3(ow['k6'])}; CRITICAL {ow['crit']} (ours) vs {ow['ow_crit']} "
             f"(open-weight), {ow['both']} in both; {ow['boundary']} of the {ow['n_dis']} binary disagreements are on the "
             f"action-item vs in-hospital-plan boundary; round-0 binary κ within each panel {f2(ow['r0_ow'])} (open-weight) "
             f"vs {f2(ow['r0_claude'])} (ours); the silver labels, also {JUDGE_MODEL}, side with our panel (binary κ "
             f"{f2(ow['silver_claude'])} vs {f2(ow['silver_ow'])}). Backup: the open-weight panel check. " if ow else "")
          + "The course instructor approved AI-panel labels in place of human labels (decision D41).")


PHASE_WORD = {"syn": "synthetic", "dev": "real dev", "test": "real test"}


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
    if (str(sc.get("note_id", "")).startswith("mts-") and words(str(sc.get("excerpt", ""))) >= 6
            and not is_paraphrase(sc)):
        out.append("a real-note excerpt of six or more words must be a paraphrase (excerpt_kind: paraphrase; D35/D36)")
    ph = sc.get("phase")
    if ph == "test":
        out.append("a real_test statement may not be shown (D35)")
    elif ph not in ("syn", "dev") and str(sc.get("note_id", "")).startswith("mts-"):
        out.append("phase must be syn or dev for a real note (D35: no real_test text or ids)")
    return out


def is_paraphrase(sc: dict) -> bool:
    return str(sc.get("excerpt_kind") or "").strip().lower().startswith("paraphrase")


def excerpt_runs(sc: dict) -> list[dict]:
    """The showcase statement as shown: a paraphrase in italics followed by '(paraphrase; <credit>)', never in quotation
    marks as if verbatim; a verbatim excerpt (synthetic text, or under six words of a real note) in quotation marks."""
    if is_paraphrase(sc):
        credit = str(sc.get("credit") or "MTSamples.com").split(" (")[0].strip()
        return [{"t": _short_words(sc["excerpt"]), "italic": True, "color": D.NAVY},
                {"t": f"  (paraphrase; {credit})", "italic": False, "color": CAPTION, "size": 14}]
    return [{"t": f"“{_short_words(sc['excerpt'])}”", "italic": True, "color": D.NAVY}]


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
        s = d.content_slide("Backup — one deliberation: a disputed statement, round by round",
                            "A real panel transcript: votes by role per round, the arguments that moved the panel, and the "
                            "outcome", SEC["backup"])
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
        title = f"Backup — a {k}-of-{n} minority convinced the AI panel in {plural(nr, 'round')}"
    else:
        title = "Backup — one deliberation: a disputed statement, round by round"
    where = f"{'Synthetic' if sc.get('phase') == 'syn' else 'Real dev'} note {sc['note_id']}" + (
        f" ({sc['section']})" if sc.get("section") else "")
    ctx = str(sc.get("context") or "").split(";")[0].strip()
    s = d.content_slide(title, where + (f" · {_short_words(ctx, 16)}" if ctx else f" · {plural(nr, 'deliberation round')}"),
                        SEC["backup"])
    d.rect(s, 0.65, 1.8, 12.0, 0.7, fill=D.PANEL, border=D.BORDER)
    d.text(s, 0.85, 1.83, 11.6, 0.64, [excerpt_runs(sc)], size=18, color=D.NAVY, anchor="m")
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
        d.source_line(s, SOURCE_PARAPHRASE if is_paraphrase(sc) else SOURCE_LINE)
    d.say(s, "One statement the judges disagreed on. Each row is a judge, each column a round: in round 0 they vote blind, "
             "then they read each other's arguments, attributed by role, and may change their label. "
             + (f"{_cap(_short_words(sc['why_interesting'], 40))} " if sc.get("why_interesting") else "")
             + "The arguments shown are condensed from the judges' answers.", F.REL["showcase"])


def n_seeds(c: Ctx, name: str = "lora") -> int | None:
    return len((c.inp.system(name) or {}).get("prediction_dirs") or []) or None


def s_systems(d: FinalDeck, c: Ctx):
    s = d.content_slide("Systems: trained small models vs prompted LLMs", None, SEC["method"])
    rows = [["System", "Kind", "Compared with"],
            ["Qwen2.5-1.5B + LoRA", "trained on synthetic notes", "untrained Qwen"],
            ["Bio_ClinicalBERT", "trained on synthetic notes", "Llama-70B"],
            ["Llama-3.3-70B", "prompted, zero-shot", "baseline"],
            ["gpt-oss-120b", "prompted, zero-shot", "—"],
            ["Qwen2.5-1.5B, untrained", "control", "—"]]
    d.table(s, 0.65, 1.85, 12.0, rows, col_w=[4.3, 4.3, 3.4], font=18, header_font=16, row_h=0.6, header_h=0.52,
            bold_first_col=True, highlight_rows=(1, 2))
    k = n_seeds(c)
    d.body(s, 0.65, 5.5, 12.0, 0.5, f"Trained models: {c.v(k, 'seed ensembles')}-seed ensembles, flagged above the max-F2 "
                                    f"threshold of the {c.n_dev()} real dev notes.")
    d.caption(s, 0.65, 6.25, 12.0, "Exploratory variants, in the backups: + real dev notes; + Llama-labelled consults; "
                                   "Llama-70B, 2 real examples.", h=0.4, size=14)
    vn = variant_names(c)
    d.say(s, "We train two small models on our synthetic notes: Qwen 1.5B with LoRA, whose untrained copy, the untrained "
             "Qwen, gives the cleanest "
             "test of what training adds, and Bio_ClinicalBERT, the encoder of the closest prior work. We compare them with "
             "two large prompted LLMs, Llama-3.3-70B, the registered baseline, and gpt-oss-120b, which answer directly "
             "without a threshold. The trained models are three-seed ensembles whose threshold is chosen on the real dev "
             "notes; the exploratory variants that add real notes appear in the results but are not part of the registered "
             "comparisons.",
          "results/experiment_logs/{bioclinicalbert,qwen2.5-1.5b_lora}.json; configs/final_analysis.yaml; "
          "results/final/variant_choice.json; key settings: backup slide 'systems and key settings'.",
          (f"Final variants, chosen on the dev notes by the registered rule (highest real-dev PR-AUC): {vn}. " if vn else "")
          + "Exploratory systems: BERT + Llama-labelled consults (a student trained on synthetic notes plus unlabelled real "
            "consults labelled by Llama-70B), BERT and LoRA + real dev notes (synthetic notes plus one fold of the dev notes, "
            "cross-fitted) and Llama-70B, 2 real examples (two real dev notes as worked examples: the same real-data budget "
            "the trained models use for their threshold).")


def s_bk_settings(d: FinalDeck, c: Ctx):
    bert, lora = c.inp.explogs.get("bioclinicalbert") or {}, c.inp.explogs.get("qwen2.5-1.5b_lora") or {}
    bc, lc = bert.get("config") or {}, lora.get("config") or {}
    n_dev = c.real_split("real_dev")
    pool = (c.inp["pool"] or {}).get("counts") or {}
    s = d.content_slide("Backup — systems and key settings",
                        f"Same {c.v(c.real_total('statements'), 'real statements')} statements for all · trained: 3-seed "
                        f"ensembles, max-F2 threshold on {c.v(n_dev, 'dev notes')} dev notes", SEC["backup"])
    bset = (f"lr {bc['lr']:g}, {bc['epochs']} epochs, batch {bc['batch_size']}" if bc else d.pend("BERT experiment log"))
    lset = (f"rank {lc['rank']}, lr {lc['lr']:g}, {lc['epochs']:g} epoch, float32" if lc else d.pend("LoRA experiment log"))
    rows = [["System", "Type", "Trained on / prompted with", "Key settings", "Role"],
            ["Bio_ClinicalBERT (110M)", "fine-tuned", f"{c.v(bert.get('n_train'), 'BERT log')} synthetic statements",
             bset, "P2 vs Llama-70B"],
            ["Qwen2.5-1.5B + LoRA", "fine-tuned", f"{c.v(lora.get('n_train_examples'), 'LoRA log')} synthetic examples",
             lset, "P1 vs untrained Qwen"],
            ["Qwen2.5-1.5B, untrained", "control", "same prompt and scoring", "—", "isolates training"],
            ["BERT + Llama-labelled consults", "fine-tuned", f"+ {c.v(pool.get('statements'), 'D pool manifest')} Llama-labelled real "
                                               "statements", "as BERT", "student vs teacher"],
            ["Llama-3.3-70B", "prompted", "numbered statements → JSON", "zero-shot", "baseline (P2)"],
            ["gpt-oss-120b", "prompted", "the same prompt", "zero-shot", "alternative"],
            ["Llama-70B, 2 real examples", "prompted", "2 dev notes as worked examples", "AI-panel labels",
             "same real-data budget"]]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[2.45, 1.3, 3.25, 3.3, 1.7], font=12, row_h=0.47, header_h=0.36,
            bold_first_col=True, highlight_rows=(1, 2))
    vn = variant_names(c)
    d.rect(s, 0.65, 5.6, 12.0, 1.0, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 0.82, 5.64, 11.7, 0.92, [[{"t": "Why these: ", "bold": True, "color": D.NAVY},
                                       {"t": "BERT = closest prior work's encoder (CLIP); LoRA-Qwen has an untrained "
                                             "copy; LLMs = off-the-shelf; + Llama-labelled consults = LLM labels on real "
                                             "notes. "},
                                       {"t": "Final variants (dev): ", "bold": True, "color": D.NAVY},
                                       {"t": f"{vn}." if vn else ""}] + ([] if vn else [d.pend_run("variant choice"),
                                                                                      {"t": "."}])],
           size=12.5, anchor="m")
    d.say(s, "The systems with their training data and key settings. BERT-D, an exploratory student, adds unlabelled real "
             "consults labelled by its teacher, the zero-shot Llama-70B; the final variant of each trained model was chosen "
             "on the dev notes by a registered rule.",
          "results/experiment_logs/{bioclinicalbert,qwen2.5-1.5b_lora}.json; data/real/distill/pool_manifest.json; "
          "configs/final_analysis.yaml (bert_D, llama_realdev_shot); amendment 5 (D); results/final/variant_choice.json "
          "(final variants, chosen on the dev notes by the registered rule).")


PREREG_LOG = "logs/preregistration.log"


def registration_days(c: Ctx) -> str | None:
    """'28–29 Nov': the days P1–P3 were registered (the pre-registration log's entries before protocol v2.1: the primaries,
    the D25 sensitivity block, D30 with P3 and amendment 1), from logs/preregistration.log."""
    p = c.inp.root / PREREG_LOG
    days = []
    for ln in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        m = re.match(r"(\d{4})-(\d{2})-(\d{2}) \d{2}:\d{2}(?::\d{2})? IST (.*)", ln)
        if not m:
            continue
        if re.match(r"(D25 sensitivity|D30 final_analysis|final_analysis_amendment_1 added)", m.group(4)):
            days.append(_dt.date(int(m[1]), int(m[2]), int(m[3])))
    if not days:
        return None
    a, b = min(days), max(days)
    mon = lambda x: x.strftime("%b")  # noqa: E731
    if a == b:
        return f"{a.day} {mon(a)}"
    return f"{a.day}–{b.day} {mon(b)}" if mon(a) == mon(b) else f"{a.day} {mon(a)}–{b.day} {mon(b)}"


def timeline(c: Ctx) -> list[tuple[str | None, str, str]]:
    """[(time, what, the input it needs)]: P1–P3 registered (after the midterm's silver-label results), protocol v2.1
    (amendment 2), the systems freeze, the test-phase AI-panel labels and the single scoring."""
    regs, _ = c.inp.registrations()
    v21 = next((x for x in regs if x["amendment"] == 2), None)
    fz, test = c.freeze(), c.panel("test")
    return [(registration_days(c), "P1–P3 registered", "registration log"),
            (when(v21["time"]).rsplit(" ", 1)[0] if v21 and when(v21["time"]) else None, "protocol v2.1", "amendment 2"),
            (when(fz.get("created_at")), "frozen", "freeze manifest"),
            (when((test or {}).get("created_at")), "test labels", "test-phase panel statistics"),
            (when((c.fa or {}).get("created")) if c.fa and not c.inp.dry_run else None, "scored once", "final analysis")]


def s_method(d: FinalDeck, c: Ctx):
    beta = ((c.fa or {}).get("settings") or {}).get("beta", 2)
    s = d.content_slide("Method: F2, dev-only thresholds, P1–P3", None, SEC["method"])
    defs = (("F2: ", "recall weighs more than precision."),
            ("PR-AUC: ", "area under the precision–recall curve; threshold-free ranking quality."))
    for i, (k, t) in enumerate(defs):
        y = 1.85 + i * 1.45
        d.rect(s, 0.65, y, 6.15, 1.3, fill=D.PANEL if i == 0 else D.PANEL_TEAL, border=D.BORDER)
        d.body(s, 0.88, y + 0.08, 5.75, 1.15, [[{"t": k, "bold": True, "color": D.NAVY}, {"t": t}]], anchor="m")
    x0, w = 7.05, 5.6
    d.rect(s, x0, 1.85, w, 2.9, fill=D.WHITE, border=D.BORDER)
    d.kicker(s, x0 + 0.22, 1.93, w - 0.4, "REGISTERED")
    pairs = (("P1", "LoRA-Qwen vs untrained Qwen"), ("P2", "BERT vs Llama-70B"), ("P3", "with vs without look-alikes"))
    for i, (pid, t) in enumerate(pairs):
        y = 2.3 + i * 0.72
        d.rect(s, x0 + 0.22, y, 0.75, 0.56, fill=D.TEAL, border=None)
        d.text(s, x0 + 0.22, y, 0.75, 0.56, pid, size=18, bold=True, color=D.WHITE, align="c", anchor="m", role="label")
        d.body(s, x0 + 1.15, y, w - 1.35, 0.56, t, anchor="m")
    d.caption(s, x0 + 0.22, 4.33, w - 0.4, "everything else: exploratory", size=14)
    steps = timeline(c)
    n = len(steps)
    sw = (12.0 - 0.3 * (n - 1)) / n
    for i, (t, what, need) in enumerate(steps):
        x = 0.65 + i * (sw + 0.3)
        d.rect(s, x, 4.95, sw, 1.1, fill=D.PANEL_TEAL if i % 2 == 0 else D.PANEL, border=D.BORDER_TEAL)
        if t:
            stamp = t if i < 3 else t.rsplit(" ", 1)[-1]   # the days, then the hours of the freeze day
            lines = [[{"t": stamp, "bold": True, "color": D.TEAL}], [{"t": what, "color": D.NAVY}]]
        elif c.fa and not c.inp.dry_run:
            lines = [[{"t": what, "color": D.NAVY}]]
        elif c.inp.dry_run:   # a dev dry run happens before the test labels and the final run exist
            lines = [[{"t": what, "color": D.NAVY}], [{"t": "(not yet)", "color": CAPTION}]]
        else:
            lines = [[{"t": what + " ", "color": D.NAVY}, d.pend_run(need)]]
        d.body(s, x + 0.06, 4.97, sw - 0.12, 1.06, lines, align="c", anchor="m")
        if i < n - 1:
            d.arrow(s, x + sw + 0.04, 5.36, 0.22, 0.28)
    d.caption(s, 0.65, 6.15, 12.0, "after the midterm's silver-label results", size=14)
    from consulttrace.eval import final_analysis as FA
    n_boot = ((c.fa or {}).get("settings") or {}).get("n_boot", FA.N_BOOT)
    regs, n_ots = c.inp.registrations()
    reads = c.inp.test_reads()
    jac, th = c.near_dup()
    mid = midterm_p3(c)
    d.say(s, "F2 weighs recall above precision, because a missed action item matters more than a false alarm; PR-AUC, the "
             "area under the precision–recall curve, measures how well a system ranks the statements without any threshold. "
             f"Every threshold and model choice uses only the {c.n_dev()} dev notes, and the three registered comparisons, P1 "
             f"to P3, are the only decisions, each on the F2 difference with a {c.lvl()} interval. "
             + (f"P1 to P3 were registered on {steps[0][0]}, after the midterm's silver-label results on the same test "
                f"notes, and protocol 2.1 followed on {steps[1][0]}. " if steps[0][0] and steps[1][0] else
                "P1 to P3 were registered after the midterm's silver-label results on the same test notes. ")
             + "The systems were frozen before any real-test AI-panel label existed, and the frozen systems were then scored "
               "once.",
          "configs/primary_comparisons.yaml, docs/research_protocol_v2_1.md, logs/preregistration.log (D25, D30, amendment 1; "
          "amendment 2 = protocol v2.1), logs/registration/, results/final_freeze_manifest.json, "
          "data/real/panel/test/final/stats.json (created_at), final_analysis.json (created), "
          "src/consulttrace/eval/test_lock.py, data/real/distill/pool_manifest.json.",
          f"F2 = (1 + β²)·P·R / (β²·P + R) with β = {beta}: recall has weight {beta ** 2} in the harmonic mean. Paired "
          f"note-level bootstrap ({n_boot:,} resamples); a difference is significant only if its interval excludes 0 "
          f"(Bonferroni {c.lvl()} for the three primaries, 95% for everything exploratory). P1: LoRA-Qwen minus the "
          "untrained Qwen (does training help?); P2: BERT minus Llama-70B (small trained vs big prompted); P3: the matched "
          "arms with minus without planted look-alikes, on the model chosen on dev (LoRA). "
          + (f"P3's direction was already visible at the midterm (unmatched BERT ablation, silver labels: ΔF2 "
             f"{sg(mid['value'], 3)}). " if mid else "")
          + f"The OpenTimestamps proofs ({plural(n_ots, 'proof')}) resolve time bins of the registrations; the order within a "
            "bin rests on the log and the git history. "
          + (f"The test lock logged {plural(reads, 'read')} of the test labels. " if reads is not None else "")
          + (f"The unlabelled notes of the distillation were checked for near-duplicates of the annotated notes (maximum "
             f"5-gram Jaccard {f2(jac)}, cut-off {f2(th, 1)}). " if jac is not None and th else "")
          + f"The {c.n_test()} test notes were scored at the midterm with silver labels: this is their second use.")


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


ERRORS_PUBLIC = "results/error_analysis/error_taxonomy_public.json"   # tracked; the full error_taxonomy.json is git-ignored


def error_taxonomy(c: Ctx) -> dict:
    """The midterm real-dev error analysis: its public, tracked version (the full file is git-ignored, so a fresh clone
    builds the same deck); other roots (mock trees) use their own copy."""
    return F._load_json(c.inp.root / ERRORS_PUBLIC) or c.inp["errors"] or {}


def _error_counts(c: Ctx) -> tuple[int | None, int | None, str | None]:
    """(in-hospital-plan false alarms, all false alarms) of the midterm real-dev error analysis (four registered systems)."""
    cats = error_taxonomy(c).get("categories") or []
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


def s_bk_cycles(d: FinalDeck, c: Ctx):
    s = d.content_slide(f"Backup — {NUM_WORDS[len(CYCLES)]} improvement cycles: evidence → fix → decision",
                        "Decided before any real_test AI-panel label · their effect on test: main slide and the next backup slide",
                        SEC["backup"])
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
    r_abl = f"P3 registered, on {m3} (dev PR-AUC)" if m3 else "P3 registered; " + d.pend("ablation model choice")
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
    d.say(s, "Six cycles, each from evidence to a fix to a decision taken before any real-test AI-panel label existed. Silver labels "
             "from one LLM became a five-judge panel checked on known labels; the EDA's timing-word shortcut led to data v2, "
             "which fixed the cues but failed its pre-set realism test on both pilots and was rejected. The largest source "
             "of dev false alarms, in-hospital plans, led to a tuning grid whose winner was chosen on dev; a batch-size "
             "scoring bug was fixed; "
             "the look-alike ablation became a matched, registered comparison; and the gap to the prompted LLM led to two "
             "ways of adding real notes, S and D.",
          "data/real/annotation/agreement.json; panel stats; data/synthetic/v2/acceptance.json (decision, pilot_history); "
          "results/error_analysis/error_taxonomy_public.json; variant_choice.json and ablation_model_choice.json (dev-only "
          "choices); "
          "experiment_logs (batch-invariance check); results/final/dev_dry_run (dev evidence for D); "
          "data/real/distill/pool_manifest.json; docs/run_log.md.")


VARIANT_WORDS = {"bert_T1": "label smoothing", "bert_T2": "loss weights", "lora_T1": "two epochs",
                 "lora_T2": "oversampling"}


def num_word(n: int) -> str:
    return {1: "one", **NUM_WORDS}.get(n, str(n))


def s_cycles(d: FinalDeck, c: Ctx):
    rows_ = cycle_rows(c.inp)
    up = [r for r in rows_ if r["rec"]["direction"] == "a_better"]
    k = _cap(NUM_WORDS[len(CYCLES)])
    title = (f"{k} improvement cycles; none raised test F2 significantly" if rows_ and not up
             else f"{k} improvement cycles and their effect on test F2")
    s = d.content_slide(title, None, SEC["cycles"])
    vd = c.inp.v2_verdict()

    def delta_cell(recs: list[dict]) -> dict:
        if not recs:
            return {"t": d.pend("final analysis (secondary comparisons)") if c.fa is None else "—"}
        vals = [r["rec"]["result"]["delta"]["f2"]["value"] for r in recs]
        nu = sum(r["rec"]["direction"] == "a_better" for r in recs)
        nd = sum(r["rec"]["direction"] == "b_better" for r in recs)
        if len(recs) == 1:
            return {"t": f"{sg(vals[0], 3)} ({'n.s.' if not nu + nd else 'higher' if nu else 'lower'})"}
        edge = any(r["rec"]["direction"] == "b_better" and (r["rec"]["result"]["delta"]["f2"].get("ci95") or [0, -1])[1]
                   > -0.005 for r in recs)
        verdict_ = ("none better" if not nu else f"{num_word(nu)} better") + (
            f", {num_word(nd)}{' borderline' if edge else ''} worse" if nd else "")
        return {"t": f"{sg(min(vals), 3)} to {sg(max(vals), 3)}: {verdict_}"}

    tuned = [r for r in rows_ if r["a"].endswith("_best")]
    vc = c.inp.variant_choice()
    chosen = [(("BERT" if k_.startswith("bert") else "LoRA"), (v or {}).get("chosen")) for k_, v in vc.items()]
    change = "; ".join(f"{VARIANT_WORDS.get(ch, ch)} ({m})" for m, ch in chosen if ch and ch not in ("bert", "lora"))
    real = [r for r in rows_ if not r["a"].endswith("_best")]
    head = ["Cycle · evidence", "Change (before the test)", "Test ΔF2 (exploratory)"]
    body = [["Labels · one-LLM silver", f"{NUM_WORDS[len(F.JUDGES)]}-judge AI panel", "—"],
            ["Data · timing-cue shortcut",
             f"data v2 → {vd['result']}" if vd else d.pend("data-v2 decision"),
             "never trained" if vd and vd["result"] == "rejected" else "—"],
            ["Tuning · in-hospital false alarms", change or ("no variant chosen" if vc else d.pend("variant choice")),
             delta_cell(tuned)],
            ["Scoring · batch-dependent scores", "float32 re-scoring", "—"],
            ["Ablation · unmatched arms", "matched arms → P3", "P3"],
            ["Real-data gap", "added real notes", delta_cell(real)]]
    d.table(s, 0.65, 1.85, 12.0, [head] + body, col_w=[4.0, 4.55, 3.45], font=16, header_font=15, row_h=0.66,
            header_h=0.52, bold_first_col=True)
    inc = incidents_text(c)
    t2, lo = c.m("lora_T2"), c.m("lora")
    det = [f"{_cycle_label(c.inp, r)}: ΔF2 {sg(r['rec']['result']['delta']['f2']['value'], 3)} "
           f"{ci(r['rec']['result']['delta']['f2'].get('ci95'), True, 3)} ({DECISION_WORD[r['rec']['direction']]})"
           for r in rows_]
    d.say(s, "Six cycles took us from evidence to a change decided before any real-test AI-panel label existed. Silver labels from one "
             "LLM became the five-judge panel; the timing-cue shortcut found by the data analysis led to data v2, which "
             "failed its pre-set realism criterion and never reached training; in-hospital false alarms led to a tuning "
             "grid whose winner was chosen on dev; a batch-size scoring bug was fixed; and the look-alike ablation became "
             "the matched, registered P3. On the test notes, an exploratory check, none of these changes raised F2 "
             "significantly.",
          "final_analysis.json → secondary (bert_best − bert, bert_S − bert, lora_S − lora, bert_D − bert, lora_D − lora, "
          "llama_realdev_shot − llama), variant_choice; data/synthetic/v2/acceptance.json; experiment_logs (batch-invariance "
          "checks); docs/run_log.md. Evidence in full: backup 'six improvement cycles'.",
          "Test ΔF2 with 95% intervals (exploratory): " + "; ".join(det) + ". "
          + (f"LoRA-T2 (not chosen on dev), for information only: recall {f3(t2['recall'])} vs {f3(lo['recall'])}, F2 "
             f"{f3(t2['f2'])} vs {f3(lo['f2'])}, {t2['fp_per_note']:.1f} vs {lo['fp_per_note']:.1f} false alarms per note. "
             if t2 and lo and c.inp.chosen_variant("lora_best") != "lora_T2" else "")
          + (f"Debugging: {inc[1]['t'][:1].lower()}{inc[1]['t'][1:]}." if inc and len(inc) > 1 else ""))


def variant_names_short(c: Ctx) -> str | None:
    """'BERT, label smoothing; LoRA v1': the final variant of each trained model (dev rule)."""
    vc = c.inp.variant_choice()
    out = []
    for k in ("bert_best", "lora_best"):
        ch = (vc.get(k) or {}).get("chosen")
        if ch:
            out.append(("LoRA" if k.startswith("lora") else "BERT") + " v1" if ch in ("bert", "lora")
                       else F.DISPLAY.get(ch, (None, ch))[1])
    return "; ".join(out) or None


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
    s = d.content_slide("Backup — " + title, f"{_cap(k_crit)} criteria registered before any v2 note; one revision allowed",
                        SEC["backup"])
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


HEADLINE = ("gptoss", "llama", "lora", "bert", "lora_twin")   # the five systems of the systems slide (the rest: backups)


def detectable(c: Ctx) -> float | None:
    """'about 0.1': the F2 difference the registered test can detect, as the median half-width of the three primaries'
    F2 intervals (98.33%), rounded to one decimal."""
    import statistics
    hw = [(d_["ci"][1] - d_["ci"][0]) / 2 for d_ in (c.delta(c.prim(k)) for k in ("P1", "P2", "P3"))
          if d_ and d_.get("ci")]
    return round(statistics.median(hw), 1) if hw else None


def _margin(a: float, b: float) -> str:
    """a − b as the README does it: the displayed three-decimal values, rounded half up to two decimals."""
    from decimal import ROUND_HALF_UP, Decimal
    return str((Decimal(f3(a)) - Decimal(f3(b))).quantize(Decimal("0.01"), ROUND_HALF_UP))


def floors(c: Ctx, dev: bool = False) -> dict | None:
    """The floors on the same labels (context, not part of the registered analysis). Test notes, midterm silver labels:
    the plan-section rule, TF-IDF + logistic regression and the majority class (results/metrics/summary.csv), the final
    systems on the same silver labels (final_analysis.json → sensitivity.label_sets.silver.thresholds_fixed) and the
    midterm BERT − rule ΔF2 (results/metrics/comparisons_real_test.json). With `dev`, also real_dev with the AI-panel labels
    (in-sample): the rule and TF-IDF + LR re-scored from their stored real_dev predictions (nb_helpers.evaluate_real_dev,
    as notebook 02) and the final systems' real_dev F2 at their real-dev thresholds."""
    import csv
    p = c.inp.root / MIDTERM_SUMMARY
    rows = list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []
    get = lambda model, k="f2": next((float(r[k]) for r in rows if r.get("model") == model  # noqa: E731
                                      and r.get("split") == "real_test" and r.get(k) not in (None, "")), None)
    rule = get("rules_section")
    fixed = (((((c.fa or {}).get("sensitivity") or {}).get("label_sets") or {}).get("silver") or {})
             .get("thresholds_fixed") or [])
    silver = {}
    for q in fixed:
        if q.get("available") and q.get("result"):
            for side in ("a", "b"):
                if (q["result"].get(side) or {}).get("f2") is not None:
                    silver.setdefault(q[side], q["result"][side]["f2"])
    if rule is None or not silver or c.inp.dry_run:
        return None
    mid = ((F._load_json(c.inp.root / MIDTERM_COMPARISONS) or {}).get("bioclinicalbert@realdev:rules_section") or {})
    out = {"rule": rule, "rule_recall": get("rules_section", "recall"), "rule_fpn": get("rules_section", "fp_per_note"),
           "tfidf": get("tfidf_lr@realdev"), "majority": get("majority"), "silver": silver,
           "bert_rule": mid.get("delta_f2"), "dev": None}
    if dev and c.inp.root == ROOT.resolve():
        try:
            from consulttrace.report import nb_helpers as NB
            sy = [NB.System("rules_section", "rule", "rule", "answers", ("rules_section",)),
                  NB.System("tfidf_lr@realdev", "tfidf", "classic", "answers", ("tfidf_lr@realdev",))]
            _, res = NB.evaluate_real_dev(sy, label_set="panel_dev", n_boot=0)
            sysd = {n: (c.inp.op(n, "real_dev") or {}).get("f2") for n in ("lora", "bert", "lora_twin", "llama", "gptoss")}
            out["dev"] = {"rule": res["rules_section"].ops[NB.OWN]["f2"], "tfidf": res["tfidf_lr@realdev"].ops[NB.OWN]["f2"],
                          **{k: v for k, v in sysd.items() if v is not None}}
        except Exception as e:  # the stored predictions or the dev labels are missing: the dev rows stay pending
            out["dev_error"] = f"{type(e).__name__}: {e}"
    return out


def floor_line(c: Ctx) -> list[dict] | None:
    """The results slide's floor line (never 'clear the rule'): the systems above the rule's point estimate, by how much,
    against the difference this test can detect, and the P2 system at the rule's level."""
    fl, mde = floors(c), detectable(c)
    if not fl:
        return None
    above = [(n, v) for n, v in fl["silver"].items() if n in ("lora", "llama") and v > fl["rule"]]
    if not above:
        return None
    ms = sorted(_margin(v, fl["rule"]) for _, v in above)
    rng = ms[0] if ms[0] == ms[-1] else f"{ms[0]}–{ms[-1]}"
    txt = (f"plan-section rule {f3(fl['rule'])}; " + " and ".join(f"{c.inp.short(n)} {f3(v)}" for n, v in
                                                                    sorted(above, key=lambda x: x[1]))
           + f" exceed it by {rng}" + (f", below the ≈\u00a0{mde:.1f} this test can detect" if mde else ""))
    b = fl["silver"].get("bert")
    if b is not None and abs(b - fl["rule"]) < (mde or 0.1):
        txt += f"; BERT {f3(b)}, at the rule's level"
    return [{"t": "Floor, same silver labels: ", "bold": True, "color": D.NAVY}, {"t": txt + "."}]


def s_results_main(d: FinalDeck, c: Ctx):
    best, base = c.best(), c.inp.baseline()
    n = c.v(c.n_eval_notes(), "test notes")
    sub = (f"{n} {c.eval_words()} notes, in-sample · AI-panel labels · 95% intervals" if c.inp.dry_run else
           f"{n} test notes (first used at the midterm, silver labels) · AI-panel labels · 95% intervals")
    s = d.content_slide(results_title(c), sub, SEC["results"])
    _dry_banner(d, c, s)
    d.figure(s, c.figs.get("results_headline"), 0.65, 1.66, 12.0, 3.75, "final analysis (results/final/final_analysis.json, "
                                                                        "after the systems freeze and the test panel labels)")
    bt = c.best_trained()
    bt = bt if bt in HEADLINE else next((x for x in ("lora", "bert") if c.m(x)), bt)
    mb, mt = c.m(base), c.m(bt) if bt else None
    talk, det = [], []
    if best and bt and mb and mt:
        r, dl = _sec_delta(c, bt, base)
        ns = bool(r and r["direction"] == "no_significant_difference")
        d.body(s, 0.65, 5.48, 12.0, 0.5, [[{"t": "Best trained (picked on test): ", "bold": True, "color": D.NAVY},
                                           {"t": f"{c.inp.short(bt)} {f3(mt['f2'])} vs {c.inp.short(base)} {f3(mb['f2'])}"
                                                 + (", no significant difference." if ns else ".")}]])
        if c.trained_beat_prompted() is False and c.inp.family(best) == "prompted":
            talk.append("No model trained on our synthetic notes was significantly better than a prompted LLM on F2.")
        talk.append(f"{c.inp.short(best)} has the highest F2, {f3(c.f2_of(best))}; the best trained system on the test notes, "
                    f"{c.inp.short(bt)}, reaches {f3(mt['f2'])} against {f3(mb['f2'])} for the prompted {c.inp.short(base)} "
                    "baseline" + (", and no significant difference was detected between them." if ns else "."))
        if dl:
            det.append(f"Best trained minus baseline (picked on test, exploratory, 95%): ΔF2 {sg(dl['value'], 3)} "
                       f"{ci(dl.get('ci95'), True, 3)}.")
        vs_best = [(nm_, c.sec(nm_, best)) for nm_ in ("bert", bt) if nm_ != best]
        vs_best = [(nm_, r_) for nm_, r_ in vs_best if r_]
        for nm_, r_ in vs_best:
            dd = r_["result"]["delta"]["f2"]
            det.append(f"Exploratory: {c.inp.short(nm_)} minus {c.inp.short(best)}: ΔF2 {sg(dd['value'], 3)} "
                       f"{ci(dd.get('ci95'), True, 3)} ({DECISION_WORD[r_['direction']]}).")
        rr, dr = _sec_delta(c, bt, base, "recall")
        if rr and dr.get("ci95"):
            det.append(f"Exploratory: {c.inp.short(bt)}'s recall {f3(mt['recall'])} vs {f3(mb['recall'])} "
                       f"({sg(dr['value'], 3)} {ci(dr['ci95'], True, 3)}) at {mt['fp_per_note']:.2f} vs "
                       f"{mb['fp_per_note']:.2f} false alarms per note; with only "
                       f"{pc(mt['n_critical'] / mt['n_statements'], 1)} of the statements critical, F2 separates the "
                       "systems poorly, so false alarms per note carry much of the practical difference.")
    fl = floor_line(c)
    if fl:
        d.body(s, 0.65, 6.02, 12.0, 0.92, [fl])
        f_ = floors(c)
        talk.append("For context, on the midterm's silver labels of the same notes a rule that flags every plan-section "
                    f"statement scores {f3(f_['rule'])}; our best systems exceed it by less than this test can detect, and "
                    "BERT is at its level.")
        mid = f_.get("bert_rule") or {}
        det.append(f"Floors (silver labels, not part of the registered analysis): the plan-section rule {f3(f_['rule'])} "
                   f"(recall {f3(f_.get('rule_recall'))}, {f2(f_.get('rule_fpn'))} false alarms per note), TF-IDF + "
                   f"logistic regression {f3(f_.get('tfidf'))}, majority class {f3(f_.get('majority'))}; the final systems "
                   "on the same silver labels (thresholds fixed): " + ", ".join(
                       f"{c.inp.short(k)} {f3(v)}" for k, v in sorted(f_["silver"].items(), key=lambda x: -x[1])
                       if k in ("lora", "lora_twin", "bert", "llama"))
                   + (f"; at the midterm, single seed: BERT − rule ΔF2 {sg(mid.get('value'), 3)} "
                      f"{ci(mid.get('ci95'), True, 3)} (95%)" if mid.get("value") is not None else "") + ". Full table: backup.")
    elif c.official_root() and not c.inp.dry_run:
        d.body(s, 0.65, 6.02, 12.0, 0.6, [[d.pend_run("floors on the same labels (results/metrics/summary.csv, "
                                                     "sensitivity.label_sets.silver)")]])
    talk.append("Each row shows F2, recall and precision with 95% intervals; the other systems are in the backups.")
    d.say(s, " ".join(talk[:5]),
          "results/final/final_analysis.json → systems.<name>.metrics.real_test.operating_points, secondary (best trained "
          "− baseline: F2 and recall), sensitivity.label_sets.silver.thresholds_fixed; results/metrics/summary.csv "
          "(rules_section, tfidf_lr@realdev, majority: real_test, silver labels), results/metrics/comparisons_real_test.json; "
          "figure built by final_deck.fig_results_headline (every system: visuals/result_figures/fig_main_results.png).",
          " ".join(det))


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


def implicit_scope(text: str | None) -> bool:
    """True when a statement carries none of the explicit timing cues of the EDA (after discharge, outpatient, while
    inpatient, prior to discharge, tomorrow / tonight: consulttrace.eda.textfeat.cue_flags)."""
    try:
        from consulttrace.eda import textfeat as T
    except Exception:  # the EDA helpers are part of the package; without them no claim is made
        return False
    return bool(text) and not any(T.cue_flags(text).values())


IMPLICIT_TITLE = "Both final models flag in-hospital orders whose scope is only implicit"


def examples_title(syn: dict, dev: dict | None = None) -> str:
    main = [x for x in syn["statements"] if x.get("main")]
    fooled = [x for x in main if x["label"] != "CRITICAL" and all(x["decisions"][r]["flagged"] for r in EX_ROLES)]
    if fooled:
        f0 = fooled[0]
        case = next((x for x in (dev or {}).get("cases") or [] if x.get("main") and x.get("error") == "false_alarm"), None)
        if (f0["label"] == "INPATIENT_PLAN" and implicit_scope(f0["text"])
                and (case is None or (case.get("panel_label") == "INPATIENT_PLAN" and implicit_scope(case.get("paraphrase"))))):
            return IMPLICIT_TITLE
        return f"Input → output: both final models flag the {TYPE_SING.get(f0['label'], 'look-alike')}"
    if all(x["decisions"][r]["correct"] for x in main for r in EX_ROLES):
        return "Input → output: every planted statement decided right"
    return "Concrete examples: model input → output and failure cases"


def s_examples(d: FinalDeck, c: Ctx):
    syn, dev = c.inp["ex_syn"], c.inp["ex_dev"]
    probs = examples_problems(syn, dev)
    if probs:
        s = d.content_slide("Concrete examples: model input → output and failure cases", None, SEC["interp"])
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, f"concrete examples — results/final/examples/ ({'; '.join(probs)}); "
                                               "python -m consulttrace.report.final_examples", size=14)
        d.say(s, "This slide shows one synthetic note through the final systems and two failures on real dev notes. It is "
                 "filled in from the example files.", "results/final/examples/")
        return
    names = {r: ex_name(syn, r) for r in EX_ROLES}
    heads = {r: ex_head(c, syn, r) for r in EX_ROLES}
    title = examples_title(syn, dev)
    s = d.content_slide(title, None, SEC["interp"])
    xs, wb = {"bert_best": 9.3, "lora_best": 11.05}, 1.6
    d.kicker(s, 0.65, 1.8, 8.0, "SYNTHETIC DEV NOTE")
    for r, x in xs.items():
        d.text(s, x - 0.1, 1.74, wb + 0.2, 0.42, heads[r], size=16, bold=True, color=D.NAVY, align="c", role="label")
    main = [x for x in syn["statements"] if x.get("main")]
    cases = [x for x in dev["cases"] if x.get("main")]
    case = next((x for x in cases if x.get("error") == "false_alarm"), cases[0] if cases else None)
    y = 2.25
    rows = [(x["label"], _short_words(x["text"], 8) if words(x["text"]) > 10 else x["text"], x["decisions"], False)
            for x in main]
    if case:
        rows.append((case["panel_label"], _short_words(case["paraphrase"], 8) if words(case["paraphrase"]) > 10
                     else case["paraphrase"], case["decisions"], True))
    for lab, text, dec, real in rows:
        if real:
            d.line(s, 0.65, y + 0.02, 12.65, y + 0.02, color=D.BORDER)
            kick = d.text(s, 0.65, y + 0.12, 8.0, 0.32, "REAL DEV NOTE · PARAPHRASED · MTSAMPLES.COM", size=KICKER_PT,
                          bold=True, color=D.TEAL, role="kicker")
            d.link(kick, SOURCE_URL)
            y += 0.55
        d.chip(s, 0.65, y + 0.14, 2.45, lab, h=0.5, size=14)
        d.body(s, 3.28, y, 5.85, 0.78, text, italic=real, anchor="m")   # a paraphrase: no quotation marks
        for r, x in xs.items():
            _badge(d, s, x, y + 0.12, wb, 0.54, dec[r], size=18)
        y += 0.9
    fooled = [x for x in main if not all(x["decisions"][r]["correct"] for r in EX_ROLES)]
    smooth = ""
    if syn["systems"]["bert_best"].get("system") == "bert_T1":   # label smoothing compresses the scores
        lo = min(x["decisions"]["bert_best"]["score"] for x in syn["statements"])
        smooth = (f" The {heads['bert_best']} is trained with label smoothing, so its scores on this note run from {lo:.2f} "
                  "to 1, and only the side of the threshold matters.")
    talk = ("One synthetic dev note as the models see it: each statement goes in on its own, with its section, and each "
            "final system returns a probability of CRITICAL, the mean of its three seeds, compared with the threshold "
            "chosen on the real dev notes. "
            + (f"Both models get {len(main) - len(fooled)} of the {len(main)} statements right and flag the "
               f"{TYPE_SING.get(fooled[0]['label'], 'look-alike')}, the look-alike type that is the largest source of false "
               "alarms on real notes. " if fooled else f"Both models get all {len(main)} statements right. ")
            + ("Neither flagged order has a timing word such as while inpatient; only its context marks it as in-hospital, "
               "which is our reading of why both models take it for an action item. " if title == IMPLICIT_TITLE else "")
            + (f"The bottom row is a real dev statement in our own words, a {ERROR_WORD.get(case['error'], '').lower()} of "
               "both models; our reading of its cause is a hypothesis, not a tested cause." if case else ""))
    det = [f"Thresholds (real dev, max F2): {names['bert_best']} {thr(syn['systems']['bert_best']['threshold_real_dev'])}, "
           f"{names['lora_best']} {thr(syn['systems']['lora_best']['threshold_real_dev'])}; scores are P(CRITICAL), the mean "
           f"of the three seeds; ✓ right, ✗ wrong.{smooth} Note {syn['note']['note_id']}; statements over ten words are "
           "shortened on the slide (in full: backup)."]
    for x in cases:
        det.append(f"{_cap(ERROR_WORD.get(x['error'], x['error']).lower())} ({x['note_id']}, "
                   f"{_section_text(x.get('section'))}, AI-panel label {_label_text(x['panel_label'])}), paraphrased: {x['paraphrase']} "
                   f"Hypothesis (not tested): {x['cause']}")
    d.say(s, talk,
          "results/final/examples/syn_example.json and dev_cases.json (python -m consulttrace.report.final_examples: the "
          "final variants' seed ensembles scored as in the final analysis; synthetic dev and real_dev predictions only); "
          "every case in full: backup.", " ".join(det))


def ex_head(c: Ctx, ex: dict, role: str) -> str:
    """Column head of a final system on the examples slide, without variant codes: 'final BERT' when the dev rule chose a
    tuned variant, else the v1 system's short name ('LoRA-Qwen')."""
    name = ((ex.get("systems") or {}).get(role) or {}).get("system")
    if name in ("bert", "lora"):
        return c.inp.short(name)
    return f"final {'BERT' if role.startswith('bert') else 'LoRA'}"


P_TITLE = {"P1": {"a_better": "training helps", "b_better": "training hurts"},
           "P2": {"a_better": "BERT better than Llama-70B", "b_better": "Llama-70B better than BERT"},
           "P3": {"a_better": "look-alike-rich arm higher F2", "b_better": "look-alike-rich arm lower F2"}}


def primary_title(ps: dict) -> str:
    """'P1, P2: no significant difference; P3: look-alike-rich arm lower F2' from the registered decisions."""
    if not all(ps.values()):
        return "Registered answers: the three primary comparisons"
    ns = [k for k, p in ps.items() if p["decision"] == "no_significant_difference"]
    parts, done = [], False
    for k, p in ps.items():
        if p["decision"] != "no_significant_difference":
            parts.append(f"{k}: {P_TITLE[k][p['decision']]}")
        elif not done:
            parts.append(", ".join(ns) + ": no significant difference")
            done = True
    return "; ".join(parts)


def _significant(dl: dict | None) -> bool:
    ci_ = (dl or {}).get("ci")
    return bool(ci_) and (ci_[0] > 0 or ci_[1] < 0)


def p3_composition(c: Ctx) -> dict | None:
    return composition(c.inp)


def composition(inp: F.Inputs) -> dict | None:
    """The P3 training sets from the experiment logs (seed 13): {"with": (planted look-alikes, negatives) of the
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


def primary_details(c: Ctx, ps: dict) -> str:
    """The exploratory numbers next to each registered decision, for the speaker notes (the slide shows only the
    decisions): false alarms per note, PR-AUC (95%), recall and precision; for P3 its context (p3_context_text)."""
    out = []
    for pid, p in ps.items():
        if not p:
            continue
        a, b = c.m(p["a"]) or {}, c.m(p["b"]) or {}
        dl = c.delta(p)
        bits = [f"{pid} ({c.inp.short(p['a'])} − {c.inp.short(p['b'])}): F2 {f3(p['result']['a']['f2'])} vs "
                f"{f3(p['result']['b']['f2'])}, ΔF2 {sg(dl['value'], 3)} {ci(dl['ci'], True, 3)} ({c.lvl()}, "
                f"{DECISION_WORD[p['decision']]})"]
        for m in ("recall", "precision"):
            dm = c.delta(p, m)
            if dm and dm.get("ci"):
                bits.append(f"exploratory Δ{m} {sg(dm['value'], 3)} {ci(dm['ci'], True, 3)}")
        pr = (p.get("reported_next_to_it") or {}).get("pr_auc") or {}
        dpr = pr.get("delta_pr_auc") or {}
        if pr.get("a_pr_auc") is not None and dpr.get("ci95"):
            bits.append(f"PR-AUC {f3(pr['a_pr_auc'])} vs {f3(pr['b_pr_auc'])} ({sg(dpr['value'], 3)} "
                        f"{ci(dpr['ci95'], True, 3)}, 95%)")
        if a.get("fp_per_note") is not None and b.get("fp_per_note") is not None:
            bits.append(f"false alarms per note {a['fp_per_note']:.2f} vs {b['fp_per_note']:.2f}")
        out.append("; ".join(bits) + ".")
    ctx = p3_context_text(c)
    return " ".join(out) + (f" P3 in context: {ctx}" if ctx else "")


def primary_sentences(c: Ctx, ps: dict) -> str:
    """The talk's sentences on the three primaries, from their decisions and numbers (no abbreviations that end a
    sentence early; exploratory support labelled as such)."""
    out = []
    p1, p2, p3 = ps.get("P1"), ps.get("P2"), ps.get("P3")
    if p1:
        r = p1["result"]
        s1 = f"P1: training the small Qwen on our synthetic notes moved F2 from {f3(r['b']['f2'])} to {f3(r['a']['f2'])}"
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
        s2 = (f"P2: trained BERT {f3(r['a']['f2'])} against prompted Llama-70B {f3(r['b']['f2'])}, "
              + {"no_significant_difference": "no significant difference detected", "a_better": "BERT significantly better",
                 "b_better": "Llama-70B significantly better"}[p2["decision"]])
        dr = c.delta(p2, "recall")
        if a.get("fp_per_note") and b.get("fp_per_note") and a["fp_per_note"] > b["fp_per_note"]:
            k = round(a["fp_per_note"] / b["fp_per_note"])
            s2 += ("; BERT's recall point estimate is higher, not significantly," if r["a"]["recall"] > r["b"]["recall"]
                   and not _significant(dr) else ";") + f" and it raises about {NUM_WORDS.get(k, str(k))} times the false alarms"
        out.append(s2 + ".")
    if p3:
        s3 = {"b_better": "P3, a negative result reported as registered: at the thresholds set on the dev notes, the arm "
                          "trained on a look-alike-rich set had the lower F2",
              "a_better": "P3: at the thresholds set on the dev notes, the look-alike-rich arm had the higher F2",
              "no_significant_difference": "P3: no significant difference detected between training with and "
                                           "without look-alikes"}[p3["decision"]]
        if p3["decision"] != "no_significant_difference":
            dpr = ((p3.get("reported_next_to_it") or {}).get("pr_auc") or {}).get("delta_pr_auc") or {}
            s3 += ("; no significant difference was detected in its threshold-free ranking" if dpr.get("ci95") and not
                   _significant({"ci": dpr["ci95"]}) else "") + ", and the backup slides give its context and its fragility"
        out.append(s3 + ".")
    return " ".join(out)


def p3_holds(c: Ctx) -> tuple[int, int] | None:
    """(F2 sensitivity analyses in which P3's registered decision holds, all of them)."""
    x = sens_summary(c).get("P3")
    return (len(x["sig"]), x["n"]) if x else None


def decision_line(c: Ctx, pid: str, p: dict) -> list[dict]:
    """One line per registered comparison: what is compared, then the decision; P3 with its minimal context (the ranking,
    how often the decision holds in the sensitivity analyses, the midterm direction on the same notes)."""
    dec = p["decision"]
    if pid == "P1":
        what = f"{c.inp.short(p['a'])} vs {c.inp.short(p['b'])}: "
    elif pid == "P2":
        what = f"{c.inp.short(p['a'])} vs prompted {c.inp.short(p['b'])}: "
    else:
        what = "Look-alike-rich arm: "
    if dec == "no_significant_difference":
        res = "no significant difference"
    elif pid == "P3":
        pr = ((p.get("reported_next_to_it") or {}).get("pr_auc") or {}).get("delta_pr_auc") or {}
        res = f"{'lower' if dec == 'b_better' else 'higher'} F2 at its dev threshold"
        if pr.get("ci95") and not _significant({"ci": pr["ci95"]}):
            res += "; no significant difference in ranking"
        h = p3_holds(c)
        if h:
            res += f"; holds in {h[0]} of {h[1]} sensitivity analyses"
        mid = midterm_p3(c)
        if mid and (mid["value"] < 0) == (c.delta(p)["value"] < 0):
            res += "; repeats the midterm direction on the same notes"
    else:
        res = {"a_better": f"{P_SIDES[pid][0]} significantly better", "b_better": f"{P_SIDES[pid][1]} significantly better"}[dec]
    return [{"t": what, "bold": True, "color": D.NAVY}, {"t": res}]


def s_results_primary(d: FinalDeck, c: Ctx):
    ps = {k: c.prim(k) for k in ("P1", "P2", "P3")}
    s = d.content_slide(primary_title(ps), f"{c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes · {c.lvl()} "
                                           "intervals · ΔF2 decides", SEC["results"])
    _dry_banner(d, c, s)
    d.figure(s, c.figs.get("primary_forest"), 0.65, 1.62, 12.0, 2.75, "primary comparisons (final_analysis.json → primary)")
    ys = (4.45, 5.0, 5.55)
    for i, pid in enumerate(("P1", "P2", "P3")):
        y = ys[i]
        p = ps[pid]
        col = DEC_COL[p["decision"]] if p else CAPTION
        d.rect(s, 0.65, y + 0.04, 0.8, 0.46, fill=col if col != D.SLATE else CAPTION, border=None)
        d.text(s, 0.65, y + 0.04, 0.8, 0.46, pid, size=18, bold=True, color=D.WHITE, align="c", anchor="m", role="label")
        if p:
            body = [decision_line(c, pid, p)]
        elif c.fa is None:
            body = [[d.pend_run("final analysis")]]
        else:  # registered outcome: a primary the final analysis could not compute is reported, not hidden
            body = [[{"t": "not available: " + _short_words((c.inp.primary(pid) or {}).get("reason") or "not computed", 12)}]]
        d.body(s, 1.65, y, 11.0, 0.54 if pid != "P3" else 0.9, body, anchor="m" if pid != "P3" else "t")
    mde = detectable(c)
    if mde:
        d.caption(s, 0.65, 6.5, 12.0, f"{c.n_test()} notes cannot detect F2 differences below ≈\u00a0{mde:.1f}.", h=0.4,
                  size=16)
    d.say(s, f"The three registered comparisons, each decided on F2 alone with a {c.lvl()} interval. "
             + primary_sentences(c, ps)
             + (f" With {c.n_test()} notes, F2 differences below about {mde:.1f} are not detectable, and a non-significant "
                "result is not evidence of equivalence." if mde else " A non-significant result is not evidence of equivalence."),
          "final_analysis.json → primary[].result.delta.{f2,recall,precision}.ci_primary, decision, reported_next_to_it "
          "(pr_auc, synthetic_dev_threshold); systems.*.fp_per_note; sensitivity (P3 in 3 of 8); "
          "results/metrics/comparisons_real_test.json (midterm ablation); results/experiment_logs/lora_Lwith_v1_s13.json "
          "and qwen2.5-1.5b_lora.json (training-set composition); primary_3_model_choice; results/final/posthoc_dev_checks.json.",
          primary_details(c, ps))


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


def matched_flags(c: Ctx, pid: str = "P1") -> dict | None:
    """The real_dev-only check at matched numbers of flags (results/final/posthoc_dev_checks.json): {flags {a, b} at the
    real-dev thresholds, rows [{k, a, b}] with tp and false alarms by type, pr_auc {a, b}, a, b (system names)}."""
    x = next((q for q in (c.file(POSTHOC) or {}).get("pairs") or [] if str(q.get("id", "")).startswith(pid)), None)
    if not x or not x.get("matched"):
        return None
    return {"a": x["a"], "b": x["b"], "flags": x.get("flags_at_real_dev_threshold") or {}, "rows": x["matched"],
            "pr_auc": x.get("pr_auc") or {}}


def test_flags(c: Ctx, name: str) -> int | None:
    m = c.m(name) or {}
    return (m["tp"] + m["fp"]) if m.get("tp") is not None and m.get("fp") is not None else None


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
             if top else "Errors: false alarms by look-alike type")
    s = d.content_slide(title, f"Exploratory · {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes · false alarms "
                               "by AI-panel label", SEC["interp"])
    _dry_banner(d, c, s)
    d.figure(s, c.figs.get("fp_headline"), 0.65, 1.68, 6.6, 4.4, "false alarms by type (final_analysis.json)")
    best, bt = c.best(), c.best_trained()
    mb, mt = (c.m(best) if best else None), (c.m(bt) if bt else None)
    x0, w = 7.6, 5.05
    d.rect(s, x0, 1.85, w, 1.95, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, x0 + 0.22, 1.93, w - 0.4, f"WHY {c.inp.short(best).upper()} LEADS" if best else "WHY THE BEST SYSTEM LEADS")
    if mb and mt and best != bt:
        d.body(s, x0 + 0.22, 2.3, w - 0.4, 1.45, [[{"t": f"{c.inp.short(best)}: ", "bold": True, "color": D.NAVY},
                                                   {"t": f"recall {f2(mb['recall'])} vs {c.inp.short(bt)}'s "
                                                         f"{f2(mt['recall'])}, but {mb['fp_per_note']:.2f} vs "
                                                         f"{mt['fp_per_note']:.2f} false alarms per note."}]])
    else:
        d.body(s, x0 + 0.22, 2.3, w - 0.4, 1.45, [[d.pend_run("final analysis")]] if c.fa is None else "—")
    prompted = bool(best) and c.inp.family(best) == "prompted"
    if prompted:
        d.rect(s, x0, 3.98, w, 1.0, fill=D.WHITE, border=D.AMBER, line_w=1.2)
        d.body(s, x0 + 0.22, 4.02, w - 0.4, 0.92, [[{"t": "Hypothesis (not tested): ", "bold": True, "color": AMBER_DARK},
                                                   {"t": "it reads the whole numbered note."}]], anchor="m")
    mf = matched_flags(c, "P1")
    row = None
    if mf:
        ka = mf["flags"].get(mf["a"])
        row = next((r for r in mf["rows"] if r.get("k") == ka), mf["rows"][0])
        fa_, fb_ = (row["a"].get("fp_by_type") or {}), (row["b"].get("fp_by_type") or {})
        d.body(s, x0, 5.12, w, 1.8, [[{"t": "At equal flags ", "bold": True, "color": D.NAVY},
                                      {"t": f"(real dev, K\u00a0=\u00a0{row['k']}), training ranks in-hospital orders higher: "
                                            f"{fa_.get('INPATIENT_PLAN')} vs {fb_.get('INPATIENT_PLAN')} false alarms; the "
                                            "registered counts compare unequal flags."}]])
    elif c.official_root() and not c.inp.dry_run:
        d.body(s, x0, 5.12, w, 0.8, [[d.pend_run(f"matched-flag check ({POSTHOC})")]])
    talk, det = [], []
    if top and mb:
        talk.append(f"{TYPE_PLURAL[top]} are the largest source of false alarms of "
                    + ("every system, prompted or trained." if k == n else f"{k} of {n} systems."))
    if mb and mt and best != bt:
        r_ = c.sec(bt, best)
        ns_ = bool(r_ and r_["direction"] == "no_significant_difference")
        talk.append(f"{c.inp.short(best)} has the highest F2 through precision rather than recall: {mb['fp_per_note']:.2f} "
                    f"false alarms per note against {mt['fp_per_note']:.2f} for {c.inp.short(bt)}, while its recall point "
                    "estimate is lower" + (f", and its F2 is not significantly above {c.inp.short(bt)}'s (exploratory)."
                                           if ns_ else "."))
    if prompted:
        talk.append("Our hypothesis, not tested, is that it reads the whole numbered note, while our small models score one "
                    "statement with its neighbours.")
    if row:
        talk.append("What training did to the look-alikes needs the same number of flags: on the real dev notes, at the "
                    "same number of flags, training ranks treatments already given and other statements lower but "
                    "in-hospital orders higher than the untrained model does, while the registered counts by type compare "
                    "different numbers of flags.")
    if top:
        rows = [r for r in c.inp.main_rows() if r.m.get("fp_by_type")]
        det.append(f"{TYPE_PLURAL[top]} among the false alarms (exploratory): " + ", ".join(
            f"{r.short} {(r.m['fp_by_type'].get(top) or {}).get('fp', 0)} of {r.m.get('fp', 0)}" for r in rows) + ".")
    if mf and row:
        a_, b_ = mf["a"], mf["b"]
        n_dev_crit = (c.inp.op(a_, "real_dev") or {}).get("n_critical")
        det.append(f"Matched-flag check (real_dev only, post hoc, exploratory; {POSTHOC}): at their real-dev thresholds "
                   f"{c.inp.short(b_)} flags {mf['flags'].get(b_)} statements and {c.inp.short(a_)} {mf['flags'].get(a_)} "
                   f"on real_dev ({test_flags(c, b_)} vs {test_flags(c, a_)} on the test notes), so the registered counts by "
                   f"type compare different numbers of flags. Ranked to the same number: "
                   + "; ".join(f"K = {r['k']}: action items found {r['a']['tp']} vs {r['b']['tp']}"
                               + (f" of {n_dev_crit}" if n_dev_crit else "") + ", in-hospital-plan "
                               f"false alarms {(r['a'].get('fp_by_type') or {}).get('INPATIENT_PLAN')} vs "
                               f"{(r['b'].get('fp_by_type') or {}).get('INPATIENT_PLAN')}, done in hospital "
                               f"{(r['a'].get('fp_by_type') or {}).get('DONE_INPATIENT')} vs "
                               f"{(r['b'].get('fp_by_type') or {}).get('DONE_INPATIENT')}, other "
                               f"{(r['a'].get('fp_by_type') or {}).get('OTHER')} vs {(r['b'].get('fp_by_type') or {}).get('OTHER')}"
                               for r in mf["rows"])
                   + f" ({c.inp.short(a_)} vs {c.inp.short(b_)}).")
        dis = label_disagreement(c, top) if top else None
        if dis and dis[2]:
            det.append(f"{TYPE_PLURAL[top]} vs CRITICAL is also the largest panel–silver disagreement ({dis[0]} of "
                       f"{dis[1]}), so ward-order ambiguity and reference uncertainty are plausible readings; the untrained "
                       "model and the prompted LLMs show the same pattern.")
    ha = hardest_action(c)
    if ha:
        det.append(f"Hardest action type: {F.SUBTYPE_NAMES.get(ha[0], ha[0])} (n = {ha[1]}): "
                   + ", ".join(f"{c.inp.short(x)} recall {f2(r)}" for x, r in ha[2]) + ".")
    if mb and mb.get("fn") is not None and mb.get("n_critical"):
        det.append(f"{c.inp.short(best)} misses {mb['fn']} of {mb['n_critical']} action items "
                   f"({pc(mb['fn'] / mb['n_critical'])}), {'more' if mb['fn'] > mb.get('fp', 0) else 'fewer'} than its "
                   f"{mb.get('fp', 0)} false alarms.")
    d.say(s, " ".join(talk[:5]) if talk else "Where the false alarms come from, by the panel's label of the statement.",
          "final_analysis.json → systems.*.metrics.real_test.operating_points.*.fp_by_type / recall_by_subtype / fn, "
          f"label_agreement.real_test.confusion; {POSTHOC} (pairs P1: matched numbers of flags, real_dev only); figure "
          "built by final_deck.fig_fp_headline (every headline system: fig_fp_by_type.png); recall per action type: "
          "backup.", " ".join(det))


def speedup(a: dict, b: dict) -> str:
    """'18.7×': how many times faster row a is than row b (seconds per note), one decimal."""
    return f"{b['s_per_note'] / a['s_per_note']:.1f}×"


COST_SYSTEMS = ("bert", "lora", "gptoss", "llama")   # the registered systems of the cost table (all of them: backup)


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
    s = d.content_slide(title, (f"{notes.get('n_notes', '?')} real dev notes, one at a time · {hw} · every evaluated model "
                                "runs locally" if lat else "Seconds per note and peak memory against F2 · local hardware"),
                        SEC["results"])
    d.figure(s, c.figs.get("latency_vs_f2"), 0.65, 1.72, 6.6, 4.3, "latency × F2 (needs results/final/latency.json and "
                                                                  "the final analysis)")
    talk = ["Every evaluated model runs on one local machine, so the cost is time and memory rather than API fees."]
    det = []
    if rows:
        shown = sorted((r for r in rows if r["system"] in COST_SYSTEMS), key=lambda r: r["s_per_note"])
        t = [["System", "s / note", "peak GiB"]] + [[nm(r), secs(r["s_per_note"]), f2(r["peak_gib"], 1)] for r in shown]
        d.table(s, 7.6, 1.85, 5.05, t, col_w=[2.45, 1.3, 1.3], font=16, header_font=15, row_h=0.55, header_h=0.5,
                bold_first_col=True)
        best = c.best()
        rb = by.get(best)
        if fast and base and fast is not base and c.f2_of(fast["system"]) is not None:
            r = c.sec(fast["system"], base["system"]) or next(
                (p for p in c.inp.primaries() if p.get("a") == fast["system"] and p.get("b") == base["system"]), None)
            dec = (r or {}).get("direction") or (r or {}).get("decision")
            ns = dec == "no_significant_difference"
            mem = (base["peak_gib"] / fast["peak_gib"]) if fast.get("peak_gib") and base.get("peak_gib") else None
            y = 1.85 + 0.5 + 0.55 * len(shown) + 0.3
            fa_x = ""
            fb_, ff_ = c.m(base["system"]) or {}, c.m(fast["system"]) or {}
            if fb_.get("fp_per_note") and ff_.get("fp_per_note") and ff_["fp_per_note"] > 1.5 * fb_["fp_per_note"]:
                fa_x = f", but about {num_word(round(ff_['fp_per_note'] / fb_['fp_per_note']))} times the false alarms"
            d.body(s, 7.6, y, 5.05, 6.9 - y, [[{"t": f"{nm(fast)}: ", "bold": True, "color": D.NAVY},
                                               {"t": (f"F2 not significantly different from {nm(base)}'s "
                                                      f"({f3(c.f2_of(fast['system']))} vs {f3(c.f2_of(base['system']))})"
                                                      if ns else f"F2 {f3(c.f2_of(fast['system']))} vs "
                                                                 f"{f3(c.f2_of(base['system']))}")
                                                     + (f", at 1/{mem:.0f} of its memory" if mem else "") + fa_x + "."}]])
            p2 = c.prim("P2")
            many = ""
            if p2 and p2.get("a") == fast["system"]:
                a_, b_ = c.m(p2["a"]) or {}, c.m(p2["b"]) or {}
                if a_.get("fp_per_note") and b_.get("fp_per_note") and a_["fp_per_note"] > b_["fp_per_note"]:
                    k = round(a_["fp_per_note"] / b_["fp_per_note"])
                    many = f", although it raises about {NUM_WORDS.get(k, str(k))} times the false alarms"
            talk.append(f"The {nm(fast)} ensemble scores a note in {secs(fast['s_per_note'])} seconds, "
                        f"{speedup(fast, base)} faster than {nm(base)}"
                        + (" with a seventeenth of its memory" if mem and round(mem) == 17 else
                           f" with 1/{mem:.0f} of its memory" if mem else "")
                        + (", at an F2 not significantly different from it" if ns else "") + many + ".")
        if rb and rb is not fast and c.f2_of(best) is not None and rb.get("peak_gib"):
            talk.append(f"{nm(rb)} has the highest F2 at {secs(rb['s_per_note'])} seconds per note but needs about "
                        f"{rb['peak_gib']:.0f} GiB of memory.")
        det.append("All measured systems: " + "; ".join(f"{nm(r)} {secs(r['s_per_note'])} s, peak {f2(r['peak_gib'], 1)} "
                                                        f"GiB, disk {f2(r['disk_gib'], 1)} GiB" for r in
                                                        sorted(rows, key=lambda r: r["s_per_note"])) + ".")
        det.append("Model loading is excluded (backup); the GPU was shared, so the times are upper bounds; energy was not "
                   "measured.")
    else:
        d.pending_box(s, 7.6, 1.85, 5.05, 4.2, f"latency benchmark ({F.REL['latency']}, eval.latency on the real dev notes)")
        talk.append("The scatter puts speed and F2 side by side.")
    d.say(s, " ".join(talk[:5]), "results/final/latency.json (consulttrace.eval.latency); F2, P2 and the secondaries from "
                                 "final_analysis.json; every system: backup.", " ".join(det))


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
    """[(seed, ΔF2)] of each seed of P1's trained model against its untrained twin, as the difference of the displayed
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


def s_bk_robust(d: FinalDeck, c: Ctx):
    rows, agree, total = _label_checks(c)
    sp = seed_spread(c)
    if sp:
        title = (f"Seed choice moves F2 by up to {sp[0]:.2f}" + (", as much as most system gaps" if sp[1] > 0.5 else ""))
    else:
        title = (f"Robustness: the decisions hold in {agree} of {total} label-source checks" if total
                 else "Robustness: seeds and label sources")
    s = d.content_slide("Backup — " + title[:1].lower() + title[1:], "Left: F2 per training seed · right: the "
                        "registered sensitivity analyses of the primaries (exploratory)", SEC["backup"])
    _dry_banner(d, c, s)
    d.kicker(s, 0.65, 1.72, 5.6, f"F2 PER TRAINING SEED ({c.eval_words().upper()} NOTES)")
    ps1 = per_seed_p1(c)
    if c.figs.get("seed_variation"):
        d.figure(s, c.figs["seed_variation"], 0.65, 2.1, 5.6, 3.3, "")
        d.caption(s, 0.65, 5.45, 5.6, "Dots: single seeds; bar: the registered ensemble. The intervals hold seeds and dev "
                                      "thresholds fixed" + (f"; per-seed P1 ΔF2 {', '.join(sg(v, 3) for _, v in ps1)}."
                                                            if ps1 else "."), h=0.55)
    else:
        d.pending_box(s, 0.65, 2.1, 5.6, 3.3, "per-seed systems in final_analysis.json (list <model>_s13/_s14/_s15 as "
                                             "`scored` systems in configs/final_analysis.yaml)", size=12)
    d.kicker(s, 6.5, 1.72, 6.15, f"P1–P3 WITH OTHER LABEL SOURCES (ΔF2, {c.lvl()})")
    head = ["", "AI panel (main)", "silver labels", "round-0 majority", "unanimous only"]
    t = [head]
    for row in rows:
        cells = [{"t": row[0], "bold": True}]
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
            lines.append([{"t": f"{pid}  ", "bold": True, "color": D.TEAL}, {"t": body + "."}])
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
          "final_analysis.json → systems *_s13/_s14/_s15 (per-seed F2), primary P1 (untrained Qwen F2), "
          "sensitivity.label_sets.*.{thresholds_rechosen,thresholds_fixed}, sensitivity.unanimous_r0, "
          "sensitivity.d25_subsets (F2 subsets; the recall-only subsets are in the backup table).")


def threshold_shift(c: Ctx) -> dict | None:
    """The trained systems at the synthetic-dev vs the real-dev threshold: {name: {real, syn}} for LoRA and BERT, plus
    the wording of the slide's message ('over a third of its recall', 'loses little F2'), from the final analysis."""
    out = {}
    for n in ("lora", "bert"):
        r, sy = c.op_at(n, "real_dev_threshold"), c.op_at(n, "synthetic_dev_threshold")
        if r and sy and r.get("f2") is not None and sy.get("f2") is not None:
            out[n] = {"real": r, "syn": sy}
    return out or None


def recall_lost(real: float, syn: float) -> str:
    frac = 1 - syn / real if real else 0
    return ("most of its recall" if frac > 0.5 else "over a third of its recall" if frac > 1 / 3
            else "a quarter of its recall" if frac >= 0.25 else "some recall" if frac > 0 else "no recall")


def threshold_message(c: Ctx) -> str | None:
    """'Synthetic-dev thresholds cost LoRA over a third of its recall (0.71→0.45); BERT loses little F2'."""
    ts = threshold_shift(c)
    if not ts or "lora" not in ts:
        return None
    lo = ts["lora"]
    msg = (f"Synthetic-dev thresholds cost LoRA {recall_lost(lo['real']['recall'], lo['syn']['recall'])} "
           f"({f2(lo['real']['recall'])}→{f2(lo['syn']['recall'])})")
    b = ts.get("bert")
    if b:
        drop = b["real"]["f2"] - b["syn"]["f2"]
        msg += ("; BERT loses little F2" if abs(drop) < 0.05 else
                f"; BERT's F2 {f2(b['real']['f2'])}→{f2(b['syn']['f2'])}")
    return msg


def arm_runs(c: Ctx, model: str = "lora") -> dict | None:
    """The training runs behind the P3 arms (results/final/posthoc_dev_checks.json p3_arm_runs, from the experiment logs):
    {runs, lo, hi (real_dev PR-AUC range), diverged [runs whose final validation loss is >= 5x their lowest]}."""
    runs = [r for r in (c.file(POSTHOC) or {}).get("p3_arm_runs") or [] if str(r.get("system", "")).startswith(model + "_")]
    pr = [r["real_dev_pr_auc"] for r in runs if r.get("real_dev_pr_auc") is not None]
    if not pr:
        return None
    div = [r for r in runs if r.get("val_loss_final") and r.get("val_loss_min") and r["val_loss_final"] >= 5 * r["val_loss_min"]]
    return {"runs": runs, "lo": min(pr), "hi": max(pr), "diverged": div}


def silver_changes(c: Ctx) -> dict | None:
    """How many registered decisions change with the silver labels: {rechosen, fixed, of, p1_fixed (record)}."""
    sets = ((((c.fa or {}).get("sensitivity") or {}).get("label_sets") or {}).get("silver") or {})
    out = {}
    for var in ("thresholds_rechosen", "thresholds_fixed"):
        recs = {q["id"]: q for q in sets.get(var) or [] if q.get("available")}
        n = [recs[k]["decision"] != c.prim(k)["decision"] for k in ("P1", "P2", "P3") if k in recs and c.prim(k)]
        if len(n) != 3:
            return None
        out[var] = sum(n)
        out[var + "_recs"] = recs
    return {"rechosen": out["thresholds_rechosen"], "fixed": out["thresholds_fixed"], "of": 3,
            "fixed_recs": out["thresholds_fixed_recs"]}


def silver_banner(c: Ctx) -> str | None:
    sc = silver_changes(c)
    if not sc:
        return None
    word = lambda k: "every decision changes" if k == sc["of"] else (  # noqa: E731
        "no decision changes" if k == 0 else f"{NUM_WORDS.get(k, k)} of {NUM_WORDS.get(sc['of'], sc['of'])} change")
    return (f"Silver labels: {word(sc['rechosen'])} with thresholds re-chosen, "
            f"{word(sc['fixed']).replace(' changes', '').replace(' change', '')} with real-dev thresholds kept.")


def s_moves(d: FinalDeck, c: Ctx):
    s = d.content_slide("What moves F2 besides the model: seed, threshold source, label source", None, SEC["results"])
    _dry_banner(d, c, s)
    sp, tm, banner = seed_spread(c), threshold_message(c), silver_banner(c)
    ar = arm_runs(c)
    dry = "on the test notes only (not in the dev dry run)" if c.inp.dry_run else None
    seed = None
    if sp:
        seed = f"v1 systems: single-seed F2 spans about {sp[0]:.1f}"
        if ar:
            seed += "; P3 arm runs vary more" + (f", {NUM_WORDS.get(len(ar['diverged']), len(ar['diverged']))} diverged"
                                                if ar["diverged"] else "")
    cols = (("TRAINING SEED", seed),
            ("THRESHOLD SOURCE", tm or (f"Synthetic-dev thresholds: {dry}" if dry else None)),
            ("LABEL SOURCE", "P1–P3 with AI-panel vs silver labels" if c.fa else None))
    w = (12.0 - 2 * 0.3) / 3
    for i, (k, msg) in enumerate(cols):
        x = 0.65 + i * (w + 0.3)
        d.kicker(s, x, 1.75, w, k)
        d.body(s, x, 2.08, w, 1.25, [[{"t": msg, "bold": True, "color": D.NAVY}]] if msg else
               [[d.pend_run("final analysis")]])
    if c.figs.get("deck_moves") or not c.inp.dry_run:
        d.figure(s, c.figs.get("deck_moves"), 0.65, 3.3, 12.0, 2.75, "per-seed systems, both thresholds and the "
                                                                     "silver-label sensitivity analysis (final_analysis.json)")
    else:   # the dev dry run reports the real_dev operating point only
        d.caption(s, 0.65, 3.4, 12.0, f"The figure needs the synthetic-dev operating points, reported {dry}.", size=14)
    if banner:
        d.rect(s, 0.65, 6.1, 12.0, 0.82, fill=D.NAVY, border=D.NAVY)
        d.body(s, 0.85, 6.12, 11.6, 0.78, banner, bold=True, color=D.WHITE, anchor="m", size=18)
    ts = threshold_shift(c) or {}
    ps1 = per_seed_p1(c)
    pts = F.seed_points(c.inp)
    sc = silver_changes(c)
    talk = ["Three things besides the model move F2 as much as the differences between systems."]
    if sp:
        talk.append(f"The training seed: for the v1 systems one seed's F2 spans about {sp[0]:.1f}, and the runs behind the P3 "
                    "arms vary more, one of them diverged in training; our intervals hold the seeds fixed.")
    if ts.get("lora"):
        lo, b = ts["lora"], ts.get("bert")
        talk.append(f"The threshold source: with thresholds chosen on synthetic dev notes, LoRA-Qwen's recall falls from "
                    f"{f2(lo['real']['recall'])} to {f2(lo['syn']['recall'])} and its F2 from {f3(lo['real']['f2'])} to "
                    f"{f3(lo['syn']['f2'])}" + (f", while BERT's F2 moves only from {f3(b['real']['f2'])} to "
                                                f"{f3(b['syn']['f2'])}." if b else "."))
    if sc:
        talk.append("The label source: with the midterm silver labels and thresholds re-chosen on them, every registered "
                    "decision changes; with the real-dev thresholds kept, two of the three change.")
    det = []
    if pts:
        det.append("Single-seed F2 of the v1 systems (exploratory): " + "; ".join(
            f"{c.inp.short(n)} " + ", ".join(f"s{sd} {f3(v)}" for sd, v in vals) for n, vals in pts.items()) + ".")
    if ar:
        det.append(f"The {len(ar['runs'])} LoRA runs behind the P3 arms vary more (real_dev PR-AUC {f3(ar['lo'])} to "
                   f"{f3(ar['hi'])}); " + "; ".join(
                       f"{r['run']} diverged late in training (highest training loss {r['train_loss_max_after_iter_100']} at "
                       f"iteration {r['train_loss_max_iter']}; final validation loss {r['val_loss_final']} vs its lowest "
                       f"{r['val_loss_min']} at iteration {r['val_loss_min_iter']}; synthetic-dev PR-AUC "
                       f"{f3(r['synthetic_dev_pr_auc'])})" for r in ar["diverged"])
                   + "; no run-health rule was registered, so the registered ensembles include every run (backup: P3 "
                     "fragility).")
    if ps1:
        det.append("Per-seed P1 ΔF2: " + ", ".join(f"{sg(v, 3)} (s{sd})" for sd, v in ps1) + ".")
    if sc:
        fx = sc["fixed_recs"]
        det.append("Silver labels, real-dev thresholds kept: " + "; ".join(
            f"{k} {DECISION_WORD[q['decision']]} ({sg(c.delta(q)['value'], 3)} {ci(c.delta(q)['ci'], True, 3)})"
            for k, q in fx.items()) + ".")
    sil = ((((c.fa or {}).get("sensitivity") or {}).get("label_sets") or {}).get("silver") or {}).get("thresholds_rechosen")
    if sil:
        det.append("Silver labels, thresholds re-chosen: " + "; ".join(
            f"{q['id']} {DECISION_WORD[q['decision']]} ({sg(c.delta(q)['value'], 3)} {ci(c.delta(q)['ci'], True, 3)})"
            for q in sil if q.get("available")) + ".")
    det.append("The registered intervals resample the test notes with the real-dev thresholds held fixed: the uncertainty "
               f"of thresholds chosen on {c.n_dev()} notes is not in them, and P3, decided at those thresholds, is the "
               "decision most exposed to it.")
    for pid in ("P1", "P3"):
        p = c.prim(pid)
        sd = (((p or {}).get("reported_next_to_it") or {}).get("synthetic_dev_threshold") or {}).get("delta", {}).get("f2")
        if p and sd:
            det.append(f"{pid} at synthetic-dev thresholds: ΔF2 {sg(sd['value'], 3)} {ci(sd.get('ci95'), True, 3)}.")
    gap = dev_test_gap(c)
    if gap:
        det.append(f"In-sample dev F2 exceeds test F2 for {gap[0] - len(gap[1])} of the {gap[0]} distinct systems (all but "
                   f"the {' and the '.join(gap[1]) or '—'}; median {sg(gap[2])}), the prompted LLMs included, so the gap is "
                   "not only threshold optimism.")
    d.say(s, " ".join(talk[:5]),
          "final_analysis.json → systems *_s13/_s14/_s15, operating_points.{real_dev_threshold,synthetic_dev_threshold}, "
          "primary[].reported_next_to_it, sensitivity.label_sets.silver.{thresholds_rechosen,thresholds_fixed}; "
          f"{POSTHOC} (p3_arm_runs); figure built by final_deck.fig_moves; full tables: backups (seeds and sensitivity, "
          "calibration, P3 fragility).", " ".join(det))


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
        cats = error_taxonomy(c).get("categories") or []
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
    rows = [["Hypothesis or assumption", f"Evidence (ΔF2; P1–P3: {c.lvl()} intervals)", "Verdict"]]
    for pid, p in ps.items():
        if p:
            dl = c.delta(p)
            rows.append([f"{pid}  {HYPOTHESIS[pid]}", f"{sg(dl['value'], 3)} {ci(dl['ci'], True, 3)}"
                         + ("; look-alike-rich arm, dev-chosen threshold" if pid == "P3" else ""), verdict(p, pid)])
        elif c.fa is None:
            rows.append([f"{pid}  {HYPOTHESIS[pid]}", d.pend("final analysis"), "…"])
        else:
            rows.append([f"{pid}  {HYPOTHESIS[pid]}", "not available in the final analysis", "—"])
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
    good, bad = {"supported", "held", "helped", "helped (dev)", "holds"}, {"wrong", "hurt", "not met"}
    for r in rows[1:]:
        v = r[2]
        r[2] = {"t": v, "bold": True, "color": GOOD if v in good else (BAD if v in bad else D.SLATE)}
    n_wrong = sum(1 for r in rows[1:] if isinstance(r[2], dict) and r[2]["t"] in bad and not r[0].startswith("P"))
    title = (f"{k_sup} of 3 registered hypotheses supported" + (f"; {plural(n_wrong, 'assumption')} failed" if n_wrong
                                                                     else "")
             if any(ps.values()) else "Hypotheses and assumptions: what held, what did not")
    s = d.content_slide("Backup — " + title[:1].lower() + title[1:] if title[:1].isalpha() else "Backup — " + title,
                        "P1–P3: the registered hypotheses; the rest are design assumptions (95% intervals)", SEC["backup"])
    _dry_banner(d, c, s)
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[4.55, 5.6, 1.85], font=12, row_h=0.47, header_h=0.36, bold_first_col=True,
            highlight_rows=(1, 2, 3))
    d.say(s, "Each hypothesis and design assumption with its evidence and verdict, negative results included. The rows "
             "P1 to P3 are the registered primaries; the others are exploratory checks of the assumptions behind the "
             "data and the training: whether synthetic scores carry over, whether the notes could be made more real-like, "
             "and whether real data helps, as training data or as worked examples.",
          "final_analysis.json (primary; secondary bert_S/lora_S vs v1, bert_D vs BERT v1 and vs Llama, llama_realdev_shot "
          "pairs); results/final/variant_choice.json; "
          "results/metrics/{bioclinicalbert,qwen2.5-1.5b_lora}.json (synthetic test F2, midterm models); "
          "data/synthetic/v2/acceptance.json (decision, pilot_history).")


def threshold_transfer(c: Ctx) -> dict | None:
    """Does a threshold set on synthetic dev notes transfer to real notes? Over every scored system with both registered
    operating points, each set of prediction folders counted once (an alias such as the final variant is not counted
    twice, as in the README): the F2 change real-dev minus synthetic-dev threshold (median, range), and the README's
    verdict ('partly' when some systems lose much F2 and others little)."""
    diffs, seen = [], set()
    for n in c.inp.systems():
        key = tuple(sorted((c.inp.system(n) or {}).get("prediction_dirs") or [])) or n
        r, sy = c.op_at(n, "real_dev_threshold"), c.op_at(n, "synthetic_dev_threshold")
        if r and sy and r.get("f2") is not None and sy.get("f2") is not None and key not in seen:
            seen.add(key)
            diffs.append(r["f2"] - sy["f2"])
    if not diffs:
        return None
    import statistics
    big = sum(x >= 0.05 for x in diffs)
    return {"n": len(diffs), "median": statistics.median(diffs), "lo": min(diffs), "hi": max(diffs),
            "verdict": "yes" if not big else "no" if big == len(diffs) else "partly"}


VERDICT_COL = {"supported": GOOD, "held": GOOD, "yes": GOOD, "partly": AMBER_DARK,
               "plausible, not independently validated": AMBER_DARK}


def s_hyp_main(d: FinalDeck, c: Ctx):
    ps = {k: c.prim(k) for k in ("P1", "P2", "P3")}
    short_h = {"P1": "P1: training helps", "P2": "P2: small trained beats big prompted", "P3": "P3: look-alikes help"}
    rows = [["Hypothesis", "Verdict", "Evidence"]]
    for pid, p in ps.items():
        if not p:
            rows.append([short_h[pid], d.pend("final analysis") if c.fa is None else "not available", "—"])
            continue
        dl = c.delta(p)
        ev = f"ΔF2 {sg(dl['value'], 3)}" + (", n.s." if p["decision"] == "no_significant_difference" else "")
        if pid == "P3":
            comp = p3_composition(c)
            ev += f"; {share(comp['with'])} look-alike negatives" if comp else "; look-alike-rich arm"
        rows.append([short_h[pid], verdict(p, pid), ev])
    tt, ts = threshold_transfer(c), threshold_shift(c) or {}
    lo = ts.get("lora")
    rows.append(["Synthetic-dev thresholds transfer",
                 tt["verdict"] if tt else "not in the dev dry run" if c.inp.dry_run else d.pend("final analysis"),
                 f"LoRA recall {f2(lo['real']['recall'])} → {f2(lo['syn']['recall'])}" if lo else "—"])
    syn = c.panel("syn")
    k = ((syn or {}).get("reference") or {}).get("final") or {}
    rows.append(["AI-panel labels are usable", "plausible, not independently validated",
                 f"recall {f3(k['critical']['recall'])} on known labels" if k else d.pend("panel validation stats")])
    for r in rows[1:]:
        v = r[1]
        r[1] = {"t": v, "bold": True, "color": VERDICT_COL.get(v, BAD if str(v).startswith("not supported") else D.NAVY)}
    n_sup = sum(1 for p in ps.values() if p and p["decision"] == "a_better")
    title = ("No registered hypothesis was supported on F2" if all(ps.values()) and not n_sup else
             f"{n_sup} of 3 registered hypotheses supported on F2" if all(ps.values()) else "Hypotheses: what held")
    s = d.content_slide(title, None, SEC["interp"])
    _dry_banner(d, c, s)
    d.table(s, 0.65, 1.85, 12.0, rows, col_w=[3.9, 4.15, 3.95], font=16, header_font=15, row_h=0.78, header_h=0.5,
            bold_first_col=True, highlight_rows=(1, 2, 3))
    talk = []
    if all(ps.values()):
        talk.append("None of the three registered hypotheses was supported on F2: training did not significantly raise the "
                    "small model's F2, no significant difference was detected between the small trained BERT and the "
                    "prompted Llama, and the look-alike-rich arm had the lower F2 at the registered operating point."
                    if not n_sup else f"{n_sup} of the three registered hypotheses were supported on F2.")
    talk.append("Two assumptions behind the design held only in part: thresholds set on synthetic notes transfer poorly for "
                "some models, and the AI-panel labels are plausible but not independently validated.")
    det = []
    for pid, p in ps.items():
        if p:
            dl = c.delta(p)
            det.append(f"{pid}: {verdict(p, pid)}; ΔF2 {sg(dl['value'], 3)} {ci(dl['ci'], True, 3)} ({c.lvl()}).")
    det.append("README §6.9 verdicts in full: P1 not supported on F2 (no significant difference detected), exploratory: "
               "higher precision and PR-AUC; P2 not supported (no significant difference detected; not equivalence); P3 "
               "not supported at the registered operating point, the look-alike-rich arm had lower F2, its ranking and the "
               "synthetic-dev thresholds point the other way (n.s.), and it replicates a midterm direction on the same notes.")
    ctx = p3_context_text(c)
    if ctx:
        det.append("P3 in context: " + ctx)
    if tt:
        det.append(f"Threshold transfer across the {tt['n']} systems with a threshold: the real-dev threshold changes "
                   f"real-test F2 by a median {sg(tt['median'])} ({sg(tt['lo'], 3)} to {sg(tt['hi'])}).")
    flips = silver_flips(c)
    if k:
        det.append(f"AI panel: CRITICAL recall {f3(k['critical']['recall'])}, precision {f3(k['critical']['precision'])}, "
                   f"six-way κ {f3(k.get('kappa_6way'))} on synthetic notes with known labels (no acceptance threshold was "
                   "registered); agreement on real notes measures self-consistency, not accuracy"
                   + ("; every registered decision changes under the silver labels." if flips else "."))
    det.append("Further assumptions (data v2, tuning, real dev notes in training, distillation, worked examples): the "
               "improvement-cycles slide and the backup 'hypotheses and assumptions'.")
    d.say(s, " ".join(talk), "final_analysis.json (primary, operating points at both thresholds); panel stats (syn); "
                             "README §6.9 (verdict wording).", " ".join(det))


# ------------------------------- 5 · interpretation backups (P3, calibration) · 6 · cycles on test · 7 · achievements, conclusion
MIDTERM_COMPARISONS = "results/metrics/comparisons_real_test.json"
MIDTERM_P3 = "bioclinicalbert@realdev:bioclinicalbert_no_distractors@realdev"   # the midterm's unmatched look-alike ablation


def midterm_p3(c: Ctx) -> dict | None:
    """The midterm's look-alike ablation on the same test notes (unmatched BERT arms, silver labels): its ΔF2 record."""
    rec = (F._load_json(c.inp.root / MIDTERM_COMPARISONS) or {}).get(MIDTERM_P3) or {}
    return rec.get("delta_f2")


def p3_context(c: Ctx) -> dict | None:
    """Everything the P3 interpretation needs (v2 of the agreed interpretation), each from a result file."""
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
    model = ("LoRA" if str((p3 or {}).get("a")).startswith("lora") else "BERT") if p3 else "the P3 model"
    dpr = ((x or {}).get("pr") or {}).get("delta_pr_auc") or {}
    if p3 and p3["decision"] == "b_better" and dpr.get("ci95") and not _significant({"ci": dpr["ci95"]}):
        title = "Backup — P3 in context: lower F2 at the dev threshold, ranking n.s."
    else:
        title = "Backup — P3 in context: what the look-alike-rich training set changed"
    s = d.content_slide(title, f"{model} matched arms (seed ensembles), {c.v(c.n_eval_notes(), 'test notes')} "
                               f"{c.eval_words()} notes · context: exploratory · mechanism: hypothesis", SEC["backup"])
    _dry_banner(d, c, s)
    d.kicker(s, 0.65, 1.72, 7.0, "AT THE DEV-CHOSEN THRESHOLDS: WITH vs WITHOUT LOOK-ALIKES")
    d.figure(s, c.figs.get("deck_lookalikes"), 0.65, 2.0, 7.0, 4.3, "P3 arms by action type and look-alike type "
                                                                   "(final_analysis.json)")
    x0, w = 7.9, 4.75
    items = []
    if x and a and b:
        comp = x["comp"]
        if comp:
            items.append(("Composition: ", f"{share(comp['with'])} of the with-arm's negatives are look-alikes"
                                           + (f"; v1 LoRA has {share(comp['v1'])}, its F2 close to the without-arm's "
                                              f"({f3(x['v1']['f2'])} vs {f3(b['f2'])})" if comp["v1"] and x["v1"] else "")
                                           + "."))
        op = []
        if x["dev_a"] and x["dev_b"]:
            op.append(f"close on dev, in-sample ({f3(x['dev_a']['f2'])} vs {f3(x['dev_b']['f2'])})")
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
    d.bullets(s, x0 + 0.17, 2.14, w - 0.3, box_h - 0.38, items or [d.pend("final analysis (P3 context)")], size=11.5, gap=4)
    d.rect(s, x0, 1.8 + box_h + 0.12, w, 6.9 - 1.8 - box_h - 0.12, fill=D.WHITE, border=D.AMBER, line_w=1.2)
    d.kicker(s, x0 + 0.17, 1.86 + box_h + 0.12, w - 0.3, "SAME NUMBER OF FLAGS (REAL DEV, POST HOC)", color=AMBER_DARK)
    d.text(s, x0 + 0.17, 2.18 + box_h + 0.12, w - 0.32, 6.9 - 2.24 - box_h - 0.12,
           _cap(p3_calibration_short(c) or ("the matched-flag check of the arms: " + (d.pend(f"{POSTHOC} (pairs P3)")
                                                                                   if c.official_root() else
                                                                                   f"not in this input root ({POSTHOC})"))),
           size=11.5)
    talk = ["P3 needs its context."]
    if x and a and b and x["comp"] and x["comp"]["v1"] and x["v1"]:
        talk.append(f"The arm with look-alikes was trained on a look-alike-rich set, {share(x['comp']['with'])} of its "
                    f"negatives, while the registered v1 model has {share(x['comp']['v1'])} and an F2 close to the arm "
                    "without them.")
    if x and x["dev_a"] and x["dev_b"] and dpr.get("ci95") and not _significant({"ci": dpr["ci95"]}):
        talk.append("The two arms were close on the dev notes, no significant difference was detected in their test "
                    "ranking, and the "
                    "sign reverses at synthetic-dev thresholds, so the F2 loss reflects the operating point more than the "
                    f"ranking; the decision holds in {len(x['sens']['sig']) if x['sens'] else '—'} of the "
                    f"{x['sens']['n'] if x['sens'] else '—'} F2 sensitivity analyses, and the midterm had already seen "
                    "the same direction on these notes, so this is a replication on reused data.")
    if p3_calibration_text(c):
        talk.append("Ranked to the same number of flags on the real dev notes, the two arms find similar numbers of action "
                    "items, so most of the gap at the operating points is where the arm's threshold falls, a calibration "
                    "finding, not what it ranks.")
    d.say(s, " ".join(talk[:5]), "final_analysis.json → primary P3 (decision, reported_next_to_it), systems "
                                 "lora_lookalikes_with / lora_lookalikes_without / lora (real_test and real_dev metrics), "
                                 "sensitivity; results/experiment_logs/lora_Lwith_v1_s13.json, qwen2.5-1.5b_lora.json "
                                 "(composition); results/metrics/comparisons_real_test.json (midterm ablation, silver "
                                 "labels); figure built by final_deck.fig_lookalike_effect.")


def p3_context_text(c: Ctx) -> str | None:
    """The P3 context of the agreed interpretation as sentences for the speaker notes (the main slides keep only the
    composition and the operating point): composition, operating point, robustness, reuse of the test notes, and the
    mechanism as a labelled hypothesis. Every number from a result file."""
    x = p3_context(c)
    if not (x and x["a"] and x["b"]):
        return None
    p3, a, b = x["p3"], x["a"], x["b"]
    out = []
    comp = x["comp"]
    if comp:
        out.append(f"{share(comp['with'])} of the with-arm's negatives are planted look-alikes ({comp['with'][0]:,} of "
                   f"{comp['with'][1]:,}; the without-arm has none)"
                   + (f"; the registered v1 LoRA has {share(comp['v1'])} and an F2 close to the without-arm's "
                      f"({f3(x['v1']['f2'])} vs {f3(b['f2'])}), so the result is about a look-alike-rich training set, not "
                      "about look-alikes as such" if comp["v1"] and x["v1"] else "") + ".")
    if x["dev_a"] and x["dev_b"]:
        out.append(f"Operating point: the arms were close on dev, in-sample ({f3(x['dev_a']['f2'])} vs "
                   f"{f3(x['dev_b']['f2'])}); the with-arm's recall fell from {f3(x['dev_a'].get('recall'))} on dev to "
                   f"{f3(a['recall'])} on test.")
    dpr = (x["pr"] or {}).get("delta_pr_auc") or {}
    if x["pr"].get("a_pr_auc") is not None and dpr.get("ci95"):
        out.append(f"Threshold-free ranking: PR-AUC {f3(x['pr']['a_pr_auc'])} vs {f3(x['pr']['b_pr_auc'])}"
                   + (" (n.s.)" if not _significant({"ci": dpr["ci95"]}) else "") + ".")
    if x["syn"].get("value") is not None:
        out.append(f"At synthetic-dev thresholds ΔF2 {sg(x['syn']['value'], 3)} {ci(x['syn'].get('ci95'), True, 3)}.")
    if x["sens"]:
        out.append(f"Robustness: the decision holds in {len(x['sens']['sig'])} of {x['sens']['n']} F2 sensitivity analyses "
                   f"({', '.join(x['sens']['sig_names'])}); the sign is "
                   + ("negative in all" if x["sens"]["sign"] < 0 else "positive in all" if x["sens"]["sign"] > 0
                      else "mixed") + " (they share notes and most labels, so they are not independent)"
                   + ("; n.s. with silver labels." if x["silver"] and x["silver"]["decision"] == "no_significant_difference"
                      else "."))
    if x["midterm"]:
        out.append(f"Reused notes: P3 was registered after the midterm, whose unmatched BERT ablation on these test notes "
                   f"(silver labels) gave ΔF2 {sg(x['midterm']['value'], 3)} {ci(x['midterm'].get('ci95'), True, 3)}; "
                   "a replication on reused data, not an independent confirmation.")
    cal = p3_calibration_text(c)
    if cal:
        out.append("Matched-flag check (real_dev only, post hoc): " + cal)
    return " ".join(out)


def p3_calibration_text(c: Ctx) -> str | None:
    """The P3 arms ranked to the same number of flags on real_dev (results/final/posthoc_dev_checks.json): action items
    and new drugs found at each K, the arms' real_dev PR-AUC, and the reading (calibration, not ranking)."""
    mf = matched_flags(c, "P3")
    p3 = c.prim("P3")
    if not (mf and p3):
        return None
    a_, b_ = mf["a"], mf["b"]
    n_crit = (c.inp.op(a_, "real_dev") or {}).get("n_critical")
    rows = "; ".join(f"K = {r['k']}: {r['a']['tp']} vs {r['b']['tp']}" + (f" of {n_crit}" if n_crit else "")
                     + f" action items, new drugs {(r['a'].get('found_by_subtype') or {}).get('MED_START', '—')} vs "
                       f"{(r['b'].get('found_by_subtype') or {}).get('MED_START', '—')}" for r in mf["rows"])
    pr = mf["pr_auc"]
    return (f"at their real-dev thresholds the with-arm flags {mf['flags'].get(a_)} statements and the without-arm "
            f"{mf['flags'].get(b_)}; ranked to the same number ({rows}) the arms find similar numbers of action items "
            + (f"(real_dev PR-AUC {f3(pr.get(a_))} vs {f3(pr.get(b_))}). " if pr.get(a_) is not None else ". ")
            + "Most of the gap at the operating points is where the arm's threshold falls (calibration), not what it "
              "ranks; the hypothesis that the arm learned to distrust drug mentions is withdrawn.")


def p3_calibration_short(c: Ctx) -> str | None:
    mf = matched_flags(c, "P3")
    if not mf:
        return None
    rows = "; ".join(f"{r['a']['tp']} vs {r['b']['tp']} at K\u00a0=\u00a0{r['k']}" for r in mf["rows"])
    return (f"ranked to the same number of flags, the arms find similar numbers of action items ({rows}): the gap is "
            "mostly where the threshold falls (calibration), not what the arm ranks.")


def lookalike_losses(c: Ctx) -> dict | None:
    """The P3 arms compared: {top: subtype with most extra misses, top_lost, lost (all extra misses), fp [(type, without,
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
    tm = threshold_message(c)
    s = d.content_slide("Backup — threshold source: synthetic-dev vs real-dev thresholds",
                        (tm + " (exploratory)") if tm else
                        f"Exploratory · {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes, two registered "
                        f"thresholds: max F2 on the {c.n_dev()} real dev notes (used) or on synthetic dev notes",
                        SEC["backup"])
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
            nxt.append(f"{pid} ΔF2 {sg(dl['value'], 3)}" + ("" if sig else " (n.s.)") + (", sign reversed" if flip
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
    gaps, exc, seen = [], [], set()
    for n in c.inp.systems():
        a, b = c.inp.op(n, "real_dev"), c.inp.op(n)
        key = tuple(sorted((c.inp.system(n) or {}).get("prediction_dirs") or [])) or n
        if a and b and a.get("f2") is not None and b.get("f2") is not None and key not in seen:
            seen.add(key)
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
        title = "Backup — no improvement cycle raised test F2 significantly (exploratory)"
    elif rows:
        title = f"Backup — on test, {len(up)} of {len(rows)} improvements raised F2 (exploratory)"
    else:
        title = "Backup — what each improvement cycle did on the test notes"
    s = d.content_slide(title, f"After − before on the {c.v(c.n_eval_notes(), 'test notes')} {c.eval_words()} notes · 95% "
                               "intervals, exploratory (not registered primaries)", SEC["backup"])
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


FUTURE = (  # each with its size, method and metric (the README's next steps, made specific); the notes give them in full
    ("300 human-labelled statements: panel recall, precision",
     "Human-label 300 test statements (every CRITICAL and in-hospital-plan candidate plus a random sample) and report the "
     "AI panel's recall, precision and κ against clinicians."),
    ("Look-alike share 0–50%, chosen on dev PR-AUC",
     "Train LoRA with look-alikes at 0%, 25% and 50% of the negatives, choose the share on real-dev PR-AUC, and report F2 "
     "and false alarms per note."),
    ("In-hospital filter: ≤ 1 false alarm/note, recall ≥ 0.70",
     "Add an in-hospital-plan filter behind LoRA, with the target of at most one false alarm per note at a recall of at "
     "least 0.70."),
    ("Re-test on ≥ 100 MIMIC-IV-Note notes",
     "Re-test the frozen systems on at least 100 MIMIC-IV-Note notes, a fresh test set without reuse, with the registered "
     "F2 comparisons."))
FUTURE_NOTES_ONLY = ("Rewrite the synthetic plan sections in a dictated first-person style until the realism check passes "
                     "(data-v2 criterion C5: a classifier that separates real from synthetic plan sections must lose at "
                     "least 0.02 AUC).")
DIFFERENTLY = "Test plan-section realism (real-vs-synthetic classifier) before generating; keep a never-used test set."


def stage2_short(c: Ctx) -> str | None:
    """'Stage 2: LLM judge finds 92% of omissions (synthetic)': the best Stage-2 detector given the gold lists."""
    r = stage2_best(c)
    if not r:
        return None
    name = stage2_name(c, r).split(" (")[0]
    name = name if name.startswith("LLM") else name[:1].lower() + name[1:]
    return f"Stage 2: {pc(r['m']['recall'])} of omissions found (synthetic)"


def s_achievements(d: FinalDeck, c: Ctx):
    s = d.content_slide("Achievements and specific future work", None, SEC["achieve"])
    n_real = c.v(c.real_total("notes"), "real notes")
    top, k, n = _top_fp_type(c)
    ps = {pid: c.prim(pid) for pid in ("P1", "P2", "P3")}
    negative = all(ps.values()) and not any(p["decision"] == "a_better" for p in ps.values())
    achieved = [("Look-alike taxonomy", NUM["s_data"]), (f"Public {n_real}-note benchmark", NUM["s_panel"]),
                ("Pre-registered negative result" if negative else "Pre-registered real-note test",
                 NUM["s_results_primary"]),
                ("In-hospital-plan diagnosis" if top == "INPATIENT_PLAN" and k == n else "False-alarm diagnosis",
                 NUM["s_results_types"])]
    st2 = stage2_short(c)
    lw = 4.75
    d.rect(s, 0.65, 1.8, lw, 5.1, fill=D.PANEL, border=D.BORDER)
    d.kicker(s, 0.85, 1.88, lw - 0.4, "ACHIEVED")
    items = [[{"t": t, "bold": True, "color": D.NAVY}, {"t": f"  → {num}", "bold": True, "color": D.TEAL}]
             for t, num in achieved]
    items.append([{"t": st2, "bold": True, "color": D.NAVY}] if st2 else [d.pend_run("Stage 2 results")])
    for i, runs in enumerate(items):
        y = 2.28 + i * 0.9
        d.rect(s, 0.85, y + 0.06, 0.1, 0.7, fill=D.TEAL, border=None, radius=False)
        d.body(s, 1.07, y, lw - 0.55, 0.82, [runs], anchor="m")
    rx = 0.65 + lw + 0.25
    rw = 12.65 - rx
    d.rect(s, rx, 1.8, rw, 3.35, fill=D.WHITE, border=D.BORDER)
    d.kicker(s, rx + 0.2, 1.88, rw - 0.4, "NEXT")
    for i, (t, _) in enumerate(FUTURE):
        y = 2.24 + i * 0.7
        d.rect(s, rx + 0.22, y + 0.24, 0.14, 0.14, fill=D.TEAL, border=None, shape=MSO_SHAPE.OVAL)
        d.body(s, rx + 0.5, y, rw - 0.65, 0.62, t, anchor="m")
    d.rect(s, rx, 5.3, rw, 1.6, fill=D.WHITE, border=D.AMBER, line_w=1.2)
    d.kicker(s, rx + 0.2, 5.37, rw - 0.4, "WOULD DO DIFFERENTLY", color=AMBER_DARK)
    d.body(s, rx + 0.2, 5.7, rw - 0.4, 1.15, DIFFERENTLY, anchor="m")
    p1 = ps.get("P1")
    lo = c.m("lora")
    r2 = stage2_best(c)
    ev = [f"Evidence: the {n_real} real notes, their AI-panel labels and every judge's vote are public (text-free); the "
          "registration, the freeze manifest and the single scoring of the test notes are logged."]
    if negative:
        ev.append("No model trained on our synthetic notes was significantly better than a prompted LLM on F2.")
    if top and k == n and lo:
        ev.append(f"{TYPE_PLURAL[top]} are the largest source of false alarms of every system (LoRA-Qwen "
                  f"{(lo['fp_by_type'].get(top) or {}).get('fp', 0)} of {lo['fp']}).")
    if r2:
        ev.append(f"Stage 2 (exploratory, synthetic letters only): {stage2_name(c, r2)} with the gold action-item lists, "
                  f"omission recall {f2(r2['m']['recall'])} {ci((r2['m'].get('ci95') or {}).get('recall'))}, "
                  f"{f2(r2['m'].get('fa_per_letter'))} false alarms per letter; end to end, Stage 1's false positives become "
                  "letter false alarms (backup).")
    eff = [x for x in training_effects(c) if x.startswith("training made")]
    if p1 and eff:
        ev.append(f"Exploratory: {eff[0]}.")
    d.say(s, "What we achieved, each with the slide that shows it: a typed look-alike taxonomy, a benchmark of real notes "
             "whose AI-panel labels and every judge's vote are public, a pre-registered negative result, the in-hospital-plan "
             "diagnosis, and Stage 2, where an LLM judge given the gold list finds most omitted action items in synthetic "
             "letters. Next, each step with its size, method and metric: human labels for 300 test statements to calibrate "
             "the panel against clinicians, the look-alike share as a knob chosen on real dev notes, an in-hospital filter "
             "behind LoRA, and a re-test on fresh MIMIC-IV-Note notes. With hindsight, we would test whether a classifier "
             "can tell our synthetic plan sections from real ones before generating thousands of notes, and keep a test set "
             "that was never used before the final analysis.",
          "README §6.9 (what we contribute; next steps); data/real/panel/*/final/ (labels and votes); final_analysis.json; "
          "results/stage2/stage2_results.json; data/synthetic/v2/acceptance.json (C5: the realism check).",
          " ".join(ev) + " Future work in full: " + " ".join(f"({i}) {full}" for i, (_, full) in enumerate(FUTURE, 1))
          + f" ({len(FUTURE) + 1}) {FUTURE_NOTES_ONLY} The realism check of data v2 (C5) is a classifier trained to tell real "
            "from synthetic plan sections; a high AUC means they are easy to tell apart.")


def decision_text(c: Ctx, q: dict) -> str:
    """'Llama-70B better' / 'no significant difference' for a comparison record A − B."""
    return {"a_better": f"{c.inp.short(q['a'])} better", "b_better": f"{c.inp.short(q['b'])} better"}.get(
        q.get("decision"), "no significant difference")


def conclusion_caveat(c: Ctx) -> str:
    """The answer's caveat: AI-made labels, the open-weight cross-check and the silver-label decisions."""
    ow, sc = open_weight(c), silver_changes(c)
    parts = []
    if ow:
        parts.append(f"an open-weight panel agrees only moderately (binary κ {f2(ow['kb'])})")
    if sc:
        w = lambda k: "every decision changes" if k == sc["of"] else f"{NUM_WORDS.get(k, k)} of three change"  # noqa: E731
        parts.append(f"with silver labels {w(sc['rechosen'])} with thresholds re-chosen, "
                     f"{w(sc['fixed']).replace(' changes', '').replace(' change', '')} with them kept")
    return "Caveat, AI-made labels: " + ("; ".join(parts) if parts else "one model family, checked on synthetic notes "
                                                                         "with known labels") + "."


def s_conclusion(d: FinalDeck, c: Ctx):
    ans = rq_answer(c)
    s = d.content_slide(ans[0] if ans else "Answer to the research question", None, SEC["concl"])
    best = c.best()
    if ans and c.trained_beat_prompted() is False and best:
        main = (f"No model trained on our synthetic notes was significantly better than a prompted LLM on F2; "
                f"{c.inp.short(best)} scored highest ({f3(c.f2_of(best))}).")
    else:
        main = ans[1] if ans else None
    d.rect(s, 0.65, 1.85, 12.0, 1.75, fill=D.NAVY, border=D.NAVY)
    d.body(s, 0.95, 1.92, 11.4, 1.6, [[{"t": main, "bold": True, "color": D.WHITE}]] if main else
           [[d.pend_run("final analysis")]], size=24, anchor="m")
    d.rect(s, 0.65, 3.85, 12.0, 1.5, fill=D.WHITE, border=D.AMBER, line_w=1.2)
    d.body(s, 0.9, 3.9, 11.5, 1.4, conclusion_caveat(c), anchor="m", size=20)
    repo = d.body(s, 0.65, 5.75, 12.0, 0.7, [[{"t": "Repository: ", "color": D.NAVY},
                                              {"t": REPO, "bold": True, "color": D.TEAL}]], size=22, anchor="m")
    d.link(repo, REPO_URL)
    eff = training_effects(c)
    ow, sc = open_weight(c), silver_changes(c)
    talk = []
    if ans and c.trained_beat_prompted() is False:
        talk.append("Our answer to the research question: on the registered F2 metric, no model trained on our synthetic "
                    "notes was significantly better than a prompted LLM"
                    + (f", and the prompted {c.inp.short(best)} had the highest F2." if best else "."))
    elif ans:
        talk.append(f"Our answer to the research question: {ans[1][0].lower() + ans[1][1:]}")
    talk.append("The answer rests on AI-made labels"
                + (": an independent open-weight panel agrees with ours only moderately, so the labels carry more "
                   "uncertainty than the panel's internal agreement suggests" if ow else "")
                + (", and with the midterm silver labels every registered decision changes when the thresholds are "
                   "re-chosen, two of the three when they are kept" if sc else "")
                + f"; the {c.n_test()} test notes were also used twice.")
    talk.append("Code, data, labels and votes are in the repository.")
    det = []
    if eff and eff[0].startswith("training made"):
        det.append("Exploratory, not the registered decision: " + eff[0] + ".")
    if sc:
        p1 = sc["fixed_recs"].get("P1")
        if p1:
            det.append("Silver labels with the real-dev thresholds kept: " + "; ".join(
                f"{k} {decision_text(c, q)} ({sg(c.delta(q)['value'], 3)} {ci(c.delta(q)['ci'], True, 3)})"
                for k, q in sc["fixed_recs"].items()) + ".")
    mde = detectable(c)
    if mde:
        det.append(f"With {c.n_test()} test notes, F2 differences below about {mde:.1f} are not detectable.")
    d.say(s, " ".join(talk[:5]), "final_analysis.json (primary, secondary best trained − baseline, systems, sensitivity); "
                                 f"{OPEN_WEIGHT}; README; docs/research_protocol_v2_1.md §4.6.", " ".join(det))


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
        t_ = th.get("real_test_applied") if th.get("real_test_applied") is not None else th.get("real_dev")
        body.append([c.inp.label(n), KIND_SHORT.get(s_.get("kind"), s_.get("kind")),
                     f"{f2(m['f2'])} {ci((m.get('ci95') or {}).get('f2'))}", f2(m["recall"]), f2(m["precision"]),
                     f"{m['fp_per_note']:.1f}" if m.get("fp_per_note") is not None else "—", f2(c.inp.pr_auc(n)),
                     pc(m.get("note_complete_capture")), thr(t_) if t_ is not None else "answers"])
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
        lab = f"{p.get('id', '')} {c.inp.short(p['a']) if p.get('a') else '—'} − {c.inp.short(p['b']) if p.get('b') else '—'}"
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
                            f"Note-level paired bootstrap · P1–P3: registered primaries ({c.lvl()}) · others exploratory (95%) "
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
    head = ["Analysis", "Statements · critical", "P1 ΔF2", "P2 ΔF2", "P3 ΔF2"]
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
    d.say(s, "Per-class detail: which kinds of action items each system misses, and how often each look-alike type is "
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
    th_ = {r: syn["systems"][r]["threshold_real_dev"] for r in EX_ROLES}
    note = syn["note"]
    s = d.content_slide("Backup — the example note through the final systems",
                        f"{note['note_id']}: {note.get('archetype_title') or note.get('specialty')} · every planted item: "
                        "scenario → sentence → score", SEC["backup"])
    rows = [["Item", "Planted label", "Scenario item (fixed first)", "Sentence in the note = model input",
             f"{names['bert_best']} ≥ {thr(th_['bert_best'])}", f"{names['lora_best']} ≥ {thr(th_['lora_best'])}"]]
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
                                    f"{thr(dev['systems'][r]['threshold_real_dev'])})" for r in EX_ROLES) + "."}])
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


DEMO_README = "examples/README.md"   # the inference example: python -m consulttrace.predict examples/demo_consult_note.txt


def demo_example(root: Path = ROOT) -> dict | None:
    """The inference example of examples/README.md (its recorded output is the source of truth): {systems [names],
    rows [{i, section, scores {system: (score, flagged)}, text, label, subtype}]}; None when the file is missing or its
    tables cannot be read."""
    p = Path(root) / DEMO_README
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8")
    head = re.search(r"^\s+#\s+section\s+(.+?)\s+statement", text, re.M)
    if not head:
        return None
    systems = head.group(1).split()
    num = r"([0-9.]+e[+-]\d+)\s+([Y-])"
    pat = re.compile(r"^\s+(\d+)\s+([A-Z][A-Z ]*?)\s{2,}" + r"\s+".join([num] * len(systems)) + r"\s+(.+)$", re.M)
    labels = {int(m[1]): (m[2], m[3]) for m in re.finditer(r"^\| (\d+) \| .*? \| `([A-Z_]+)`(?: \(`([A-Z_]+)`\))? \|",
                                                          text, re.M)}
    rows = []
    for m in pat.finditer(text):
        g = m.groups()
        i = int(g[0])
        scores = {s_: (float(g[2 + 2 * k]), g[3 + 2 * k] == "Y") for k, s_ in enumerate(systems)}
        lab, sub = labels.get(i, (None, None))
        rows.append({"i": i, "section": g[1].strip(), "scores": scores, "text": g[-1].strip(), "label": lab,
                     "subtype": sub})
    return {"systems": systems, "rows": rows} if rows and all(r["label"] for r in rows) else None


def _score(x: float) -> str:
    return f"{x:.3f}" if x >= 0.001 else thr(x)


def s_bk_demo(d: FinalDeck, c: Ctx):
    ex = demo_example(c.inp.root)
    if not ex:
        return   # optional: the slide exists only with the recorded example output
    crit = [r for r in ex["rows"] if r["label"] == "CRITICAL"]
    looks = [r for r in ex["rows"] if r["label"] not in ("CRITICAL", "OTHER")]
    exact = {s_: {r["i"] for r in ex["rows"] if r["scores"][s_][1]} == {r["i"] for r in crit} for s_ in ex["systems"]}
    title = (f"Backup — a hand-written note: exactly its {NUM_WORDS.get(len(crit), len(crit))} action items flagged"
             if all(exact.values()) else "Backup — the frozen systems on a hand-written note")
    s = d.content_slide(title, "examples/demo_consult_note.txt · plainly worded, easier than the real notes: not an "
                               "evaluation", SEC["backup"])
    th = {s_: ((c.inp.system(s_) or {}).get("thresholds") or {}).get("real_test_applied") for s_ in ex["systems"]}
    head = ["#", "Statement (hand-written)", "Intended label"] + [
        f"{F.DISPLAY.get(s_, (None, s_))[1] if s_ != 'bert' else 'BERT'}\nflag ≥ {thr(th[s_])}" for s_ in ex["systems"]]
    rows = [head]
    for r in crit + looks:
        rows.append([str(r["i"]), _short_words(r["text"], 10),
                     {"t": _label_text(r["label"]), "bold": True,
                      "color": D.CHIP_TEXT.get(r["label"], D.LABEL_COLORS.get(r["label"], D.DARK))}]
                    + [{"t": f"{_score(r['scores'][s_][0])} {'✓' if r['scores'][s_][1] == (r['label'] == 'CRITICAL') else '✗'}",
                        "bold": True, "color": GOOD if r["scores"][s_][1] == (r["label"] == "CRITICAL") else BAD}
                       for s_ in ex["systems"]])
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[0.45, 5.1, 2.15] + [1.43] * len(ex["systems"]), font=11, row_h=0.33,
            header_h=0.5, align=["c", "l", "l"] + ["c"] * len(ex["systems"]))
    others = [r for r in ex["rows"] if r["label"] == "OTHER"]
    n_oth = sum(any(r["scores"][s_][1] for s_ in ex["systems"]) for r in others)
    plans = [r for r in ex["rows"] if r["label"] == "INPATIENT_PLAN"]
    margin = []   # (threshold / score, system, statement): how close each system came to flagging an in-hospital plan
    for s_ in ex["systems"]:
        for r in plans:
            if th[s_] and r["scores"][s_][0] > 0 and not r["scores"][s_][1]:
                margin.append((th[s_] / r["scores"][s_][0], s_, r))
    y = 1.8 + 0.5 + 0.33 * (len(rows) - 1) + 0.15
    lines = [[{"t": "Other statements: ", "bold": True, "color": D.NAVY},
              {"t": f"{n_oth} of the {len(others)} flagged by any system."}]]
    if margin:
        _, s_, top = min(margin, key=lambda x: x[0])
        neg = [r["scores"][s_][0] for r in ex["rows"] if r["label"] != "CRITICAL"]
        lines.append([{"t": "Closest call: ", "bold": True, "color": D.NAVY},
                      {"t": f"{F.DISPLAY.get(s_, (None, s_))[1]} scores the in-hospital plan ({top['i']}) only "
                            f"{th[s_] - top['scores'][s_][0]:.3f} below its threshold ({_score(top['scores'][s_][0])} vs "
                            f"{thr(th[s_])}); its scores of all non-critical statements lie between {min(neg):.2f} and "
                            f"{max(neg):.2f}."}])
    lines.append([{"t": "Not an evaluation: ", "bold": True, "color": BAD},
                  {"t": "a plainly worded note written by hand for this demo; no reported number uses it, and on the real "
                        "notes in-hospital plans remain the largest source of false alarms."}])
    d.text(s, 0.65, y, 12.0, 6.95 - y, lines, size=12, space_after=4)
    pc_n = (F._load_json(c.inp.root / "examples" / "predict_check_real_dev.json") or {}).get("n_statements")
    d.say(s, "A demonstration of inference, not an evaluation: the frozen final systems run on a short hand-written "
             "cardiology note built around the proposal's own example statements. Every system flags exactly the intended "
             "action items and none of the look-alikes, but the note is plainly worded and much easier than the real "
             "notes.",
          f"{DEMO_README} (recorded output and the intended labels), examples/demo_consult_note.txt, "
          "src/consulttrace/predict.py; thresholds from final_analysis.json (systems.*.thresholds.real_test_applied)"
          + (f"; examples/predict_check_real_dev.json (the same command re-scored all {pc_n:,} real_dev statements and "
             "compared every score with the stored predictions of the frozen systems)." if pc_n else "."))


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
        name = (tag + " " if tag else "") + ("P3 " if p3 else "") + f"{c.inp.short(a)} − {c.inp.short(b)}"
        if r and r.get("available"):
            dl = r["result"]["delta"]["f2"]
            dec = r.get("decision") or r.get("direction")
            rows.append([name, f2(c.f2_of(a)), f2(c.f2_of(b)), f"{sg(dl['value'])} {ci(dl.get('ci_primary') or dl['ci95'], True)}",
                         c.lvl() if p3 else "95%", {"t": DECISION_WORD[dec], "color": DEC_COL[dec]}])
        else:
            if c.m(a) and c.m(b):
                why = "not compared" + (f" (P3 model: {ch.get('chosen')})" if "lookalikes" in a and ch.get("chosen") else "")
            else:
                why = "not run" if c.fa is not None else "pending"
            rows.append([name, f2(c.f2_of(a)), f2(c.f2_of(b)), {"t": why, "color": D.SLATE}, "—", "—"])
    return rows


def s_bk_ablations(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — ablations: look-alikes (L) and relabelling (R)",
                        "Seed ensembles · test F2 at the real-dev threshold · P3 on the model whose with-arm has the "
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
    d.text(s, 0.65, 4.95, 12.0, 0.9, "P3 model choice (real-dev PR-AUC of the with-look-alikes arm): " + ", ".join(
        f"{'LoRA' if k == 'lora' else 'BERT'} {f2(v.get('pr_auc_real_dev'))}" for k, v in cand.items())
        + f" → {ch.get('chosen', '—')}. L arms: same size, positives and iterations; R: without the A1-relabelled positives "
          "(R1) or as many random positives (R2); R0 = the v1 models.", size=11, color=D.SLATE)
    d.say(s, "The matched look-alike arms and the relabelling ablation. Only the starred row is registered as a primary; the "
             "rest are exploratory.",
          "final_analysis.json → primary P3, secondary pairs, primary_3_model_choice.")


def s_bk_realdata(d: FinalDeck, c: Ctx):
    s = d.content_slide("Backup — real data: worked examples, cross-fit (S), distillation (D)",
                        "Three ways to use real notes · exploratory, 95% · test F2 · the annotated notes enter training only "
                        "in S (cross-fitted dev notes)", SEC["backup"])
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
                       "(letter, action item) pairs."),
            ("Detectors: ", "lexical (token-set ratio) and embedding (mpnet) matchers; " + llm + "."),
            *([("Best, gold lists: ", f"{stage2_name(c, s2)}: omission recall {f2(s2['m']['recall'])} "
                                      f"{ci((s2['m'].get('ci95') or {}).get('recall'))}, {f2(s2['m']['fa_per_letter'])} "
                                      "false alarms per letter.")] if (s2 := stage2_best(c)) else []),
            ("End to end: ", "the action-item list is what Stage 1 flagged, so its false alarms become letter false "
                             "alarms."),
            ("Limits: ", "LLM-written letters, writer told the items verbatim; says little about real letters.")],
            size=11.5, gap=5)
    d.say(s, "Stage 2, our optional extension: given a note and a discharge letter, flag action items the letter "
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
                                     "and untrained-Qwen score of the final analysis is a float32 re-score (*_fp32 folders); the "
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
    """P3 with every piece of context the agreed interpretation requires (v2), as a table."""
    x = p3_context(c)
    s = d.content_slide("Backup — P3 in full context", "Registered decision on F2 at the dev-chosen thresholds; everything "
                                                       "else exploratory (95%) · seed ensembles", SEC["backup"])
    if not (x and x["a"] and x["b"]):
        d.pending_box(s, 0.65, 1.85, 12.0, 4.9, "final analysis (P3 and its arms)")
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
            ["F2, dev (in-sample)", f3((x["dev_a"] or {}).get("f2")), f3((x["dev_b"] or {}).get("f2")), "close on dev"],
            ["Recall, dev → test", f"{f3((x['dev_a'] or {}).get('recall'))} → {f3(a['recall'])}",
             f"{f3((x['dev_b'] or {}).get('recall'))} → {f3(b['recall'])}", ""],
            ["Threshold: real dev / synthetic dev", f"{thr(ta.get('real_dev'))} / {thr(ta.get('synthetic_dev'))}",
             f"{thr(tb_.get('real_dev'))} / {thr(tb_.get('synthetic_dev'))}", ""],
            ["PR-AUC, test (threshold-free)", f3(x["pr"].get("a_pr_auc")), f3(x["pr"].get("b_pr_auc")),
             f"{sg(((x['pr'].get('delta_pr_auc') or {}).get('value')), 3)} "
             f"{ci((x['pr'].get('delta_pr_auc') or {}).get('ci95'), True, 3)}"],
            ["ΔF2 at synthetic-dev thresholds", "", "", f"{sg(x['syn'].get('value'), 3)} {ci(x['syn'].get('ci95'), True, 3)}"],
            ["BERT arms: F2 / PR-AUC / F2 at syn-dev thr.",
             f"{f3((bw or {}).get('f2'))} / {f3(c.inp.pr_auc('bert_lookalikes_with'))} / {f3((sw or {}).get('f2'))}",
             f"{f3((bo or {}).get('f2'))} / {f3(c.inp.pr_auc('bert_lookalikes_without'))} / {f3((so or {}).get('f2'))}",
             "agree on F2 only"],
            ["P3 model choice (dev PR-AUC of the with-arm)",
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
                            f"{ci(x['midterm'].get('ci95'), True, 3)}; P3 was registered after it, so it is a replication on "
                            "reused data, not an independent confirmation."}])
    d.text(s, 0.65, 1.8 + 0.34 * len(rows) + 0.12, 12.0, 6.95 - (1.8 + 0.34 * len(rows) + 0.12), lines, size=10.5,
           space_after=3)
    d.say(s, "The third registered comparison with its full context: the composition of the training sets, the operating "
             "points on dev and test, the threshold-free ranking, the synthetic-dev thresholds, the BERT arms, the model "
             "choice, the sensitivity analyses and the midterm evidence on the same notes. The registered decision is the "
             "F2 difference at the dev-chosen thresholds; everything else is exploratory.",
          "final_analysis.json → primary P3, systems lora_/bert_lookalikes_with/without, primary_3_model_choice, sensitivity; "
          "results/experiment_logs/lora_Lwith_v1_s13.json, qwen2.5-1.5b_lora.json; results/metrics/comparisons_real_test.json.")


def s_bk_open_weight(d: FinalDeck, c: Ctx):
    ow = open_weight(c)
    s = d.content_slide("Backup — open-weight panel check" + (f": moderate agreement (binary κ {f2(ow['kb'])})" if ow else
                                                              ""),
                        (f"{ow['model']}, same five judge prompts, round 0 only · {ow['n']:,} real dev statements · "
                         "optional, after the freeze" if ow else
                         "registered as optional: the same prompts with an open-weight model, real dev notes only"),
                        SEC["backup"])
    if not ow:
        d.missing(s, c, 0.65, 1.85, 12.0, 4.8, f"open-weight panel check ({OPEN_WEIGHT}: python -m "
                                               "consulttrace.panel.open_weight_check)")
        d.say(s, "The registered optional check of the AI-panel labels with an open-weight model. It is filled in from its "
                 "result file.", OPEN_WEIGHT)
        return
    x = c.file(OPEN_WEIGHT)
    v = x["vs_claude_final"]
    bt = v.get("bootstrap_95") or {}
    iv = lambda k, pct=False: (f"[{pc(bt[k]['lo'], 1)}, {pc(bt[k]['hi'], 1)}]" if pct else  # noqa: E731
                               f"[{f3(bt[k]['lo'])}, {f3(bt[k]['hi'])}]") if bt.get(k) else "—"
    rows = [["Open-weight panel vs our panel's final labels", "value", "95% interval (notes)"],
            ["Agreement, six-way", pc(v.get("accuracy_6way"), 1), iv("accuracy_6way", True)],
            ["Cohen's κ, six-way", f3(v.get("kappa_6way")), iv("kappa_6way")],
            ["Agreement, binary (CRITICAL vs not)", pc(v.get("accuracy_binary"), 1), iv("accuracy_binary", True)],
            ["Cohen's κ, binary", f3(v.get("kappa_binary")), iv("kappa_binary")],
            ["CRITICAL precision / recall (ours as reference)", f"{f3(ow['precision'])} / {f3(ow['recall'])}",
             f"{iv('critical_precision')} / {iv('critical_recall')}"],
            ["CRITICAL: ours / open-weight / both", f"{ow['crit']} / {ow['ow_crit']} / {ow['both']}", ""],
            ["Binary disagreements on the action-item ↔ in-hospital-plan boundary",
             f"{ow['boundary']} of {ow['n_dis']}", ""],
            ["Round-0 Fleiss κ within each panel, binary (open-weight / ours)",
             f"{f3(ow['r0_ow'])} / {f3(ow['r0_claude'])}", ""],
            ["Silver labels vs each panel, binary κ (ours / open-weight)",
             f"{f3(ow['silver_claude'])} / {f3(ow['silver_ow'])}", ""]]
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[6.6, 2.4, 3.0], font=12, row_h=0.4, header_h=0.36, bold_first_col=True)
    d.rect(s, 0.65, 5.95, 12.0, 0.92, fill=D.WHITE, border=D.AMBER, line_w=1.2)
    d.text(s, 0.85, 5.99, 11.6, 0.84, [[{"t": "Reading: ", "bold": True, "color": AMBER_DARK},
                                        {"t": "an independent open-weight panel agrees only moderately. " + OW_READING
                                              + f" The silver labels are also {JUDGE_MODEL}, so their agreement with our "
                                                "panel is not independent evidence."}]], size=12.5, anchor="m")
    d.say(s, "The registered optional check: the same five judge prompts, run on an open-weight model of another family "
             "without deliberation, re-label the real dev statements. It agrees with our panel only moderately, with most "
             "binary disagreements on the boundary between action items and in-hospital plans, and its judges agree less "
             "with each other than ours do. The labels therefore carry more uncertainty than our panel's internal agreement "
             "suggests, and the check does not show which panel is right.",
          f"{OPEN_WEIGHT} and .md (consulttrace.panel.open_weight_check: vs_claude_final, round0_agreement, silver, "
          "bootstrap over the 20 notes); configs/primary_comparisons.yaml (final_analysis_amendment_2: optional "
          "open-weight panel check); README §4.4.",
          f"Model {x['model'].get('repo')} (4-bit MLX), greedy decoding, one note per call, one retry; "
          f"{x['completeness'].get('judge_answers_unanswered', '—')} of {x['completeness'].get('judge_answers_expected', '—'):,} "
          f"judge answers missing; runtime {x['runtime'].get('total_minutes', '—')} min. The comparison is not symmetric: "
          "a 24B model in 4-bit, no tools and no deliberation, with prompts validated on Claude judges only.")


def s_bk_floors(d: FinalDeck, c: Ctx):
    fl = floors(c, dev=True)
    s = d.content_slide("Backup — floors on the same labels (context, not part of the registered analysis)",
                        "Test notes: the midterm silver labels · real dev notes: the AI-panel labels, thresholds in-sample",
                        SEC["backup"])
    if not fl:
        d.missing(s, c, 0.65, 1.85, 12.0, 4.8, f"floors ({MIDTERM_SUMMARY}, final_analysis.json → "
                                               "sensitivity.label_sets.silver.thresholds_fixed)")
        d.say(s, "The floors on the same labels: a plan-section rule and a classical baseline next to the final systems. "
                 "They are filled in from the result files.", MIDTERM_SUMMARY)
        return
    dv = fl.get("dev") or {}
    sil = fl["silver"]
    ptxt = lambda k: f3(dv[k]) if dv.get(k) is not None else (  # noqa: E731
        "—" if dv or not c.official_root() else d.pend("real_dev floors"))
    rows = [["System", "Test notes, silver labels", "Real dev, AI-panel labels (in-sample)"],
            ["Rule: flag every plan-section statement", f3(fl["rule"]), ptxt("rule")],
            ["TF-IDF + logistic regression (threshold on real dev)", f3(fl.get("tfidf")), ptxt("tfidf")],
            ["Majority class (never CRITICAL)", "0" if fl.get("majority") == 0 else f3(fl.get("majority")), "—"]]
    for n in ("llama", "lora", "lora_twin", "bert", "gptoss"):
        rows.append([c.inp.short(n), f3(sil.get(n)) if sil.get(n) is not None else "—", ptxt(n)])
    d.table(s, 0.65, 1.8, 12.0, rows, col_w=[5.6, 3.0, 3.4], font=12.5, row_h=0.42, header_h=0.38, bold_first_col=True)
    mde = detectable(c)
    above = sorted(_margin(v, fl["rule"]) for k, v in sil.items() if k in ("lora", "llama") and v > fl["rule"])
    mid = fl.get("bert_rule") or {}
    lines = []
    if above:
        lines.append([{"t": "Above the rule's point estimate: ", "bold": True, "color": D.NAVY},
                      {"t": f"LoRA-Qwen and Llama-70B by {above[0]}–{above[-1]}" + (f", below the ≈ {mde:.1f} difference "
                                                                                    "this test can detect" if mde else "")
                            + "."}])
    if mid.get("value") is not None:
        lines.append([{"t": "At the rule's level: ", "bold": True, "color": D.NAVY},
                      {"t": f"BERT, the P2 system ({f3(sil.get('bert'))}; at the midterm, single seed: BERT − rule ΔF2 "
                            f"{sg(mid['value'], 3)} {ci(mid.get('ci95'), True, 3)}, 95%), and the untrained Qwen."}])
    lines.append([{"t": "At about 4% prevalence ", "bold": True, "color": D.NAVY},
                  {"t": "F2 separates systems poorly; false alarms per note carry much of the practical difference "
                        f"(the rule: {f2(fl.get('rule_fpn'))} per note)."}])
    d.text(s, 0.65, 5.75, 12.0, 1.15, lines, size=12.5, space_after=4)
    d.say(s, "The registered analysis has no trivial baseline, so these floors reuse numbers that already exist. On the "
             "same silver labels of the test notes, LoRA-Qwen and Llama-70B exceed a rule that flags every plan-section "
             "statement by less than this test can detect, and BERT is at the rule's level. They are context, not part of "
             "the registered decisions.",
          f"{MIDTERM_SUMMARY} (rules_section, tfidf_lr@realdev, majority; split real_test, silver labels); final_analysis.json "
          "→ sensitivity.label_sets.silver.thresholds_fixed and systems.*.metrics.real_dev; "
          f"{MIDTERM_COMPARISONS} (bioclinicalbert@realdev:rules_section); the real_dev floors re-scored from the stored "
          "predictions with the AI-panel dev labels (consulttrace.report.nb_helpers.evaluate_real_dev, as notebook 02).")


def s_bk_p3_fragility(d: FinalDeck, c: Ctx):
    mf, ar, p3 = matched_flags(c, "P3"), arm_runs(c), c.prim("P3")
    s = d.content_slide("Backup — P3 is fragile: calibration, an unstable arm run, threshold uncertainty",
                        "Real dev notes only, post hoc and exploratory (no test read) · the registered P3 decision is "
                        "unchanged", SEC["backup"])
    if not (mf and ar and p3):
        d.missing(s, c, 0.65, 1.85, 12.0, 4.8, f"P3 fragility ({POSTHOC}: python -m consulttrace.eval.posthoc_dev)")
        d.say(s, "Why the P3 decision is fragile: calibration, training instability and threshold uncertainty. It is filled "
                 "in from the post-hoc real-dev checks.", POSTHOC)
        return
    a_, b_ = mf["a"], mf["b"]
    d.kicker(s, 0.65, 1.72, 5.9, "1 · SAME NUMBER OF FLAGS (REAL DEV)")
    t1 = [["K (flags)", "with", "without"]]
    for r in mf["rows"]:
        t1.append([f"K = {r['k']}: action items", str(r["a"]["tp"]), str(r["b"]["tp"])])
        t1.append(["   new drugs", (r["a"].get("found_by_subtype") or {}).get("MED_START", "—"),
                   (r["b"].get("found_by_subtype") or {}).get("MED_START", "—")])
    t1.append(["real_dev PR-AUC", f3(mf["pr_auc"].get(a_)), f3(mf["pr_auc"].get(b_))])
    d.table(s, 0.65, 2.02, 5.9, t1, col_w=[3.3, 1.3, 1.3], font=12, row_h=0.38, header_h=0.34, bold_first_col=True)
    d.kicker(s, 6.8, 1.72, 5.85, "2 · THE SIX LORA ARM RUNS (TRAINING LOGS)")
    t2 = [["Run", "syn-dev PR-AUC", "real_dev PR-AUC", "val. loss final / lowest"]]
    div = {r["run"] for r in ar["diverged"]}
    for r in ar["runs"]:
        name = r["run"].replace("lora_L", "").replace("_v1_s", " s")
        cells = [name + (" (diverged)" if r["run"] in div else ""), f3(r.get("synthetic_dev_pr_auc")),
                 f3(r.get("real_dev_pr_auc")), f"{r.get('val_loss_final')} / {r.get('val_loss_min')}"]
        t2.append([{"t": x, "color": BAD, "bold": True} for x in cells] if r["run"] in div else cells)
    d.table(s, 6.8, 2.02, 5.85, t2, col_w=[2.1, 1.15, 1.2, 1.4], font=11.5, row_h=0.36, header_h=0.5, bold_first_col=True)
    d.rect(s, 0.65, 5.05, 12.0, 1.85, fill=D.PANEL, border=D.BORDER)
    d.text(s, 0.85, 5.1, 11.6, 1.75, [
        [{"t": "1 · Calibration: ", "bold": True, "color": D.NAVY},
         {"t": f"the with-arm flags {mf['flags'].get(a_)} real dev statements at its threshold, the without-arm "
               f"{mf['flags'].get(b_)}; at the same number they find similar numbers of action items, so most of the gap is "
               "where the threshold falls, not what the arm ranks."}],
        [{"t": "2 · Instability: ", "bold": True, "color": D.NAVY},
         {"t": f"{NUM_WORDS.get(len(div), len(div))} with-arm run diverged late in training; no run-health rule was "
               "registered, so the registered seed ensembles include every run."}],
        [{"t": "3 · Threshold uncertainty: ", "bold": True, "color": D.NAVY},
         {"t": f"the intervals hold the real-dev thresholds fixed; thresholds chosen on {c.n_dev()} notes add uncertainty "
               "that P3, decided at them, is most exposed to."}]], size=12, space_after=4)
    d.say(s, "Three reasons to hold P3 loosely. At the same number of flags on the real dev notes the two arms find similar "
             "numbers of action items, so the gap at the operating points is mostly where the arm's threshold falls. One "
             "of the with-look-alikes training runs diverged late in training and is still in the registered ensemble, and "
             "the registered intervals do not include the uncertainty of thresholds chosen on twenty notes.",
          f"{POSTHOC} and .md (consulttrace.eval.posthoc_dev: pairs P3, p3_arm_runs from results/experiment_logs/); "
          "final_analysis.json → primary P3.",
          "; ".join(f"{r['run']}: synthetic-dev PR-AUC {f3(r['synthetic_dev_pr_auc'])}, real_dev {f3(r['real_dev_pr_auc'])}, "
                    f"final validation loss {r['val_loss_final']} (lowest {r['val_loss_min']} at iteration "
                    f"{r['val_loss_min_iter']}), highest training loss after iteration 100 {r['train_loss_max_after_iter_100']} "
                    f"(iteration {r['train_loss_max_iter']})" for r in ar["runs"]) + ".")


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
# Four figures that only the deck shows (drawn with final_figures' style, from the same final analysis): the P3 arms by
# action type and look-alike type, the two registered thresholds, the improvement cycles on test, and what moves F2
# besides the model (seed, threshold source, label source). They are written to
# build/final_deck_figures/ (git-ignored; the PPTX embeds them), never to visuals/result_figures/.
DECK_FIGS = ROOT / "build" / "final_deck_figures"
C_WITH, C_WITHOUT = "#C98A1E", "#5B6B7B"     # the P3 arms: with look-alikes (amber), without (slate)
C_SYN, C_REAL = "#A9B4BE", F.TEAL           # synthetic-dev threshold (grey), real-dev threshold (teal)


def _op_at(inp: F.Inputs, name: str, point: str) -> dict | None:
    s = inp.system(name)
    return ((((s or {}).get("metrics") or {}).get(inp.split) or {}).get("operating_points") or {}).get(point)


def fig_lookalike_effect(inp: F.Inputs, out: Path, size=(7.0, 4.3)) -> Path | None:
    """P3 arms: recall per action type (found / n) and false alarms per look-alike type, with vs without look-alikes."""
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


def _silver_primaries(inp: F.Inputs) -> dict:
    """{pid: record} of the registered primaries re-run with the midterm silver labels (thresholds re-chosen)."""
    rec = ((((inp.fa or {}).get("sensitivity") or {}).get("label_sets") or {}).get("silver") or {}).get("thresholds_rechosen")
    return {q["id"]: q for q in rec or [] if q.get("available")}


def fig_moves(inp: F.Inputs, out: Path, size=(12.0, 2.75)) -> Path | None:
    """What moves F2 besides the model, one panel per main-slide column: (a) F2 per training seed and the registered
    ensemble, (b) F2 at the real-dev (used) and at the synthetic-dev threshold, (c) the registered ΔF2 of P1–P3 with the
    AI-panel labels and with the midterm silver labels (98.33% intervals)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    path = Path(out) / "fig_deck_moves.png"
    pts = {n: v for n, v in F.seed_points(inp).items() if inp.op(n)}
    thr_rows = [(n, _op_at(inp, n, "real_dev_threshold"), _op_at(inp, n, "synthetic_dev_threshold")) for n in ("lora", "bert")]
    thr_rows = [x for x in thr_rows if x[1] and x[2] and x[1].get("f2") is not None and x[2].get("f2") is not None]
    sil = _silver_primaries(inp)
    prim = [p for p in (inp.primary(k) for k in ("P1", "P2", "P3")) if p and p.get("available")]
    if not (pts and thr_rows and sil and prim):
        return F._skip(path)
    F._style()
    fig = plt.figure(figsize=size)
    W, col, gap = size[0], 3.8, 0.3
    axes = [fig.add_axes([(i * (col + gap) + left) / W, 0.31, (col - left - 0.15) / W, 0.55])
            for i, left in enumerate((1.15, 1.15, 0.5))]
    a0, a1, a2 = axes
    names = [n for n in ("lora", "bert") if n in pts]
    vals = [v for n in names for _, v in pts[n]] + [inp.op(n)["f2"] for n in names]
    vals += [x[k]["f2"] for x in thr_rows for k in (1, 2)]
    lo_, hi_ = math.floor((min(vals) - 0.04) * 20) / 20, math.ceil((max(vals) + 0.04) * 20) / 20
    for ax in (a0, a1):
        ax.set_xlim(lo_, hi_)
        ax.set_xlabel("F2 on the test notes", fontsize=12)
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
    for i, n in enumerate(names):
        y = len(names) - 1 - i
        for _, v in pts[n]:
            a0.plot([v], [y], "o", color=F.TEAL, ms=9, mec="white", mew=1, zorder=3)
        e = inp.op(n)["f2"]
        a0.plot([e, e], [y - 0.28, y + 0.28], color=F.NAVY, lw=3, zorder=2)
        a0.text(e, y - 0.33, f"{e:.3f}", ha="center", va="top", fontsize=11.5, color=F.NAVY, fontweight="bold")
    a0.set_yticks(range(len(names)))
    a0.set_yticklabels([inp.short(n) for n in reversed(names)], fontsize=12.5)
    a0.set_ylim(-0.75, len(names) - 0.3)
    a0.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=F.TEAL, label="one seed"),
                       Line2D([], [], color=F.NAVY, lw=3, label="ensemble")], loc="lower left",
              bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=11, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.1)
    for i, (n, r, sy) in enumerate(thr_rows):
        y = len(thr_rows) - 1 - i
        a1.plot([sy["f2"], r["f2"]], [y, y], color="#C9D2D9", lw=2.5, zorder=1)
        a1.plot([r["f2"]], [y], "o", ms=10, color=F.TEAL, mec="white", mew=1, zorder=3)
        a1.plot([sy["f2"]], [y], "o", ms=10, mfc="white", mec=F.SLATE, mew=2, zorder=3)
        right = r["f2"] >= sy["f2"]   # the real-dev value on its outer side, the synthetic-dev one on the other
        for v, bold, outer in ((r["f2"], True, right), (sy["f2"], False, not right)):
            a1.text(v + (0.012 if outer else -0.012), y, f"{v:.3f}", ha="left" if outer else "right", va="center",
                    fontsize=11.5, color=F.DARK, fontweight="bold" if bold else "normal")
    a1.set_yticks(range(len(thr_rows)))
    a1.set_yticklabels([inp.short(n) for n, _, _ in reversed(thr_rows)], fontsize=12.5)
    a1.set_ylim(-0.6, len(thr_rows) - 0.3)
    a1.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=F.TEAL, label="real-dev (used)"),
                       Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=F.SLATE, mew=2,
                              label="synthetic-dev")], loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
              fontsize=11, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.1)
    lim = 0.05
    for p in prim:
        for rec in (p, sil.get(p["id"])):
            dd = (((rec or {}).get("result") or {}).get("delta") or {}).get("f2") or {}
            for v in [dd.get("value")] + list(dd.get("ci_primary") or dd.get("ci95") or []):
                if v is not None:
                    lim = max(lim, abs(v))
    lim = math.ceil((lim + 0.02) * 20) / 20
    for i, p in enumerate(prim):
        y = len(prim) - 1 - i
        for rec, off, filled in ((p, 0.17, True), (sil.get(p["id"]), -0.17, False)):
            if not rec:
                continue
            dd = rec["result"]["delta"]["f2"]
            c_ = F.DIR_COL.get(rec["decision"], F.GREY)
            lo, hi = dd.get("ci_primary") or dd.get("ci95")
            a2.plot([lo, hi], [y + off, y + off], color=c_, lw=3, solid_capstyle="round")
            a2.plot([dd["value"]], [y + off], "o", ms=9, color=c_, mec=c_ if not filled else "white",
                    mfc=c_ if filled else "white", mew=2 if not filled else 1)
    a2.axvline(0, color=F.GREY, lw=1, ls="--")
    a2.set_xlim(-lim, lim)
    a2.set_yticks(range(len(prim)))
    a2.set_yticklabels([p["id"] for p in reversed(prim)], fontsize=12.5, fontweight="bold")
    a2.set_ylim(-0.6, len(prim) - 0.4)
    a2.set_xlabel(f"ΔF2 = A − B ({100 * ((inp.fa or {}).get('settings') or {}).get('primary_level', 1 - 0.05 / 3):.2f}%)",
                  fontsize=12)
    a2.grid(axis="x", color="#E5EAEE", lw=0.8)
    a2.set_axisbelow(True)
    a2.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=F.NAVY, label="AI-panel labels"),
                       Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=F.NAVY, mew=2, label="silver labels")],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=11, handletextpad=0.3, columnspacing=0.9,
              borderaxespad=0.1)
    fig.text(0.995, 0.01, f"{F._n_label(inp)} · colour: teal A better, red B better, grey no significant difference",
             ha="right", va="bottom", fontsize=11, color="#" + CAPTION)
    return F._save(fig, path, inp)


def fig_results_headline(inp: F.Inputs, out: Path, size=(12.0, 3.75)) -> Path | None:
    """The main results slide's figure: F2, recall and precision (95% intervals) of the five headline systems of the
    systems slide, drawn at the slide's size so that every text is >= 14 pt; no caption (the subtitle carries it)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    path = Path(out) / "fig_deck_results.png"
    rows = sorted((r for r in (inp.row(n) for n in HEADLINE) if r), key=lambda r: -r.m["f2"])
    if not rows:
        return F._skip(path)
    F._style()
    best, base = rows[0].name, inp.baseline()
    trained = [r for r in rows if r.family in ("trained", "variant")]
    bt = trained[0].name if trained else None
    base_m = inp.op(base)
    fig, axes = plt.subplots(1, 3, figsize=size, sharey=True)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.8, bottom=0.12, wspace=0.08)
    for ax, (k, title) in zip(axes, (("f2", "F2 (decides)"), ("recall", "Recall"), ("precision", "Precision"))):
        for i, r in enumerate(rows):
            col = F.FAM_COL[r.family]
            v = r.m.get(k)
            if v is None:
                continue
            if r.name == best:
                ax.axhspan(i - 0.42, i + 0.42, color="#FBEFD9", zorder=0, lw=0)
            ci_ = F._ci(r.m, k)
            if ci_:
                ax.plot(ci_, [i, i], color=col, lw=3, alpha=0.85, solid_capstyle="round", zorder=2)
            ax.plot([v], [i], marker=F.FAM_MARK[r.family], ms=10, color=col, mec="white", mew=1.0, zorder=3)
            ax.text((ci_[1] if ci_ else v) + 0.025, i, f"{v:.2f}", va="center", fontsize=14, color=F.DARK,
                    fontweight="bold" if k == "f2" else "normal")
        if base_m and base_m.get(k) is not None:
            ax.axvline(base_m[k], color=F.SLATE, lw=1.2, ls=(0, (4, 3)), alpha=0.8, zorder=1)
        ax.set_xlim(0, 1.14)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"], fontsize=14)
        ax.set_title(title, loc="left", fontsize=15)
        ax.grid(axis="x", color="#E5EAEE", lw=0.8)
        ax.set_axisbelow(True)
    tag = {best: "★ highest F2", base: "baseline"}
    if bt and bt != best:
        tag[bt] = "best trained (picked on test)"
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r.short + (f"\n{tag[r.name]}" if r.name in tag else "") for r in rows], fontsize=14)
    for t, r in zip(axes[0].get_yticklabels(), rows):
        if r.name in tag:
            t.set_fontweight("bold")
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    fams = [f for f in ("trained", "control", "prompted") if any(r.family == f for r in rows)]
    handles = [Line2D([], [], marker=F.FAM_MARK[f], color=F.FAM_COL[f], ls="", ms=9, label=F.FAM_NAME[f]) for f in fams]
    handles.append(Line2D([], [], color=F.SLATE, ls=(0, (4, 3)), lw=1.2, label="baseline's value"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.2, 1.0), ncol=len(handles), handletextpad=0.3,
               columnspacing=1.4, fontsize=14)
    F._fit_left(fig, axes[0])
    return F._save(fig, path, inp)


def fig_fp_headline(inp: F.Inputs, out: Path, size=(6.6, 4.4)) -> Path | None:
    """False alarms of the five headline systems stacked by the AI-panel label of the statement, drawn at the slide's
    size so that every text is >= 14 pt (the README figure fig_fp_by_type shows every headline system)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    path = Path(out) / "fig_deck_fp.png"
    rows = sorted((r for r in (inp.row(n) for n in HEADLINE) if r and r.m.get("fp_by_type")), key=lambda r: r.m.get("fp", 0))
    if not rows:
        return F._skip(path)
    F._style()
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.74, bottom=0.16)
    for i, r in enumerate(rows):
        left = 0
        for t in F.LOOKALIKES:
            n = (r.m["fp_by_type"].get(t) or {}).get("fp", 0)
            if n:
                ax.barh(i, n, left=left, color=F.TYPE_COL[t], height=0.66, edgecolor="white", lw=0.6)
                left += n
        ax.text(left + 4, i, f"{left:,}", va="center", fontsize=14, color=F.DARK, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.short for r in rows], fontsize=14)
    ax.set_xlabel("false alarms (60 test notes)" if inp.split == "real_test" else "false alarms", fontsize=14)
    ax.tick_params(axis="x", labelsize=14)
    ax.set_xlim(0, max(r.m.get("fp", 0) for r in rows) * 1.22 + 1)
    ax.grid(axis="x", color="#E5EAEE", lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(handles=[Patch(color=F.TYPE_COL[t], label=F.TYPE_NAMES[t]) for t in F.LOOKALIKES], loc="upper left",
               bbox_to_anchor=(0.01, 0.995), ncol=3, columnspacing=0.9, handlelength=1.1, fontsize=14)
    F._fit_left(fig, ax, minimum=0.22)
    return F._save(fig, path, inp)


DECK_FIGURES = {"results_headline": fig_results_headline, "fp_headline": fig_fp_headline,
                "deck_lookalikes": fig_lookalike_effect,
                "deck_calibration": fig_calibration, "deck_cycles": fig_cycles, "deck_moves": fig_moves}


def make_deck_figures(inp: F.Inputs, out: Path) -> dict[str, Path | None]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return {k: f(inp, out) for k, f in DECK_FIGURES.items()}


# -------------------------------------------------------------------------------------------------------- assembly
MAIN = (s_title, s_abstract, s_task, s_data, s_panel, s_systems, s_method,          # problem, data, models and method
        s_results_main, s_results_primary, s_moves, s_results_cost,                   # results
        s_results_types, s_hyp_main, s_examples,                                      # interpretation and error analysis
        s_cycles, s_achievements, s_conclusion)                                       # cycles, achievements, the answer
BACKUP = (s_bk_pipeline, s_showcase, s_bk_panel, s_bk_judges, s_bk_open_weight, s_bk_settings,   # data, labels, systems
          s_bk_systems, s_bk_comparisons, s_bk_floors, s_bk_robust, s_bk_sensitivity, s_calibration, s_bk_latency,
          s_lookalikes, s_bk_p3, s_bk_p3_fragility, s_bk_subtypes, s_bk_errors, s_interpret, s_hypotheses,  # interpretation in full
          s_bk_examples, s_bk_demo,                                                   # examples in full, inference demo
          s_bk_cycles, s_cycles_test, s_v2, s_bk_v2, s_bk_ablations, s_bk_realdata, s_bk_variants,   # cycles in full
          s_bk_stage2, s_bk_synthetic, s_bk_bugfix, s_bk_limitations, s_bk_prior)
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
    """What --final refuses: placeholders, a real_test note or statement id on any slide or speaker note, mock inputs and a
    dev dry run of the final analysis."""
    out = placeholders(prs) + shown_test_ids(prs, real_test_ids(inp.root) | real_test_ids(ROOT))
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


def _role(shp) -> str | None:
    """The role a FinalDeck text box was drawn with ('body', 'caption', 'kicker', ...; None for other shapes)."""
    n = getattr(shp, "name", "") or ""
    return n[3:] if n.startswith("ct-") else None


def slide_words(slide) -> int:
    """Words of slide text as the talk rules count them: every text box and table cell except the running footer and the
    page number (and the MOCK watermark); text inside images (the figures) does not count."""
    n = 0
    for shp in slide.shapes:
        if _role(shp) == "footer" or (shp.has_text_frame and shp.rotation):
            continue
        if shp.has_text_frame:
            n += words(shp.text_frame.text)
        if getattr(shp, "has_table", False) and shp.has_table:
            n += sum(words(cell.text) for row in shp.table.rows for cell in row.cells)
    return n


def _lum(hex_: str) -> float:
    """WCAG relative luminance of an RRGGBB colour."""
    def ch(v):
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_[k:k + 2], 16) / 255 for k in (0, 2, 4))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _run_rgb(run) -> str | None:
    try:
        return str(run.font.color.rgb) if run.font.color and run.font.color.type is not None else None
    except AttributeError:
        return None


def style_warnings(prs) -> list[str]:
    """The talk's type rules on the main (shown) slides: body text >= 18 pt, table cells >= 14 pt, labels >= 14 pt,
    captions, subtitles, footers and teal small headers >= 12 pt; captions, subtitles and footers in #4A5568 or darker;
    no low-contrast grey (#64748B, #7D8A94) anywhere (the colour rules skip the title slide: light text on navy)."""
    out = []
    for i, slide in enumerate(prs.slides, 1):
        if slide._element.get("show") == "0":
            continue
        light_on_dark = slide.name.startswith("s_title#")
        for shp in slide.shapes:
            if getattr(shp, "has_table", False) and shp.has_table:
                for row in shp.table.rows:
                    for cell in row.cells:
                        for r in (r for p in cell.text_frame.paragraphs for r in p.runs if r.text.strip()):
                            pt = r.font.size.pt if r.font.size else 18
                            if pt < MIN_PT_ROLE["table"]:
                                out.append(f"slide {i}: {pt:g} pt table text (talk minimum {MIN_PT_ROLE['table']} pt): "
                                           f"{r.text[:40]!r}")
                            if not light_on_dark and (_run_rgb(r) or "").upper() in (D.SLATE, D.GREY):
                                out.append(f"slide {i}: low-contrast grey table text: {r.text[:40]!r}")
                continue
            role = _role(shp)
            if role is None or not shp.has_text_frame or shp.rotation:
                continue
            need = MIN_PT_ROLE.get(role, 0)
            for r in (r for p in shp.text_frame.paragraphs for r in p.runs if r.text.strip()):
                pt = r.font.size.pt if r.font.size else 18
                col = (_run_rgb(r) or "").upper()
                if pt < need:
                    out.append(f"slide {i}: {pt:g} pt {role} text (talk minimum {need} pt): {r.text[:40]!r}")
                if not light_on_dark and col in (D.SLATE, D.GREY):
                    out.append(f"slide {i}: low-contrast grey {role} text: {r.text[:40]!r}")
                if (not light_on_dark and role in ("caption", "subtitle", "footer") and col
                        and _lum(col) > _lum(CAPTION) + 1e-9):
                    out.append(f"slide {i}: {role} colour #{col} lighter than #{CAPTION}: {r.text[:40]!r}")
    return out


def layout_warnings(prs) -> list[str]:
    """Text that does not fit its box (wrapped with the real Aptos metrics), tables that reach the footer, main slides
    with more than MAX_WORDS words of slide text, and the talk's type rules (style_warnings)."""
    out = []
    emu = 914400
    for i, slide in enumerate(prs.slides, 1):
        hidden = slide._element.get("show") == "0"
        for shp in slide.shapes:
            top = shp.top / emu if shp.top is not None else 0
            if shp.has_text_frame and shp.rotation == 0:
                tf = shp.text_frame
                w, h = shp.width / emu - 0.08, shp.height / emu - 0.04
                need = _needed_height(tf, w)
                if need > h + 0.12 and tf.text.strip():
                    out.append(f"slide {i}: text needs ~{need:.2f} in, box {h:.2f} in: {' '.join(tf.text.split())[:60]!r}")
            if getattr(shp, "has_table", False) and shp.has_table:
                tbl = shp.table
                total = 0.0
                for r, row in enumerate(tbl.rows):
                    need = max((_needed_height(cell.text_frame, tbl.columns[k].width / emu - 0.12) + 0.06
                                for k, cell in enumerate(row.cells)), default=0)
                    total += max(row.height / emu, need)
                if top + total > 7.0:
                    out.append(f"slide {i}: table reaches ~{top + total:.2f} in (footer at 7.05 in)")
        n_words = slide_words(slide)
        if not hidden and n_words > MAX_WORDS:
            out.append(f"slide {i}: {n_words} words (> {MAX_WORDS})")
    return out + style_warnings(prs)


GPT_OSS = ("gpt-oss-120B", "gpt-oss-120b")   # one spelling in all slide text, the model's own; figure labels stay as drawn


def normalize_names(prs) -> int:
    """Spell gpt-oss-120b one way in every text run, table cell and speaker note (the figures keep their labels)."""
    n = 0

    def fix(tf):
        nonlocal n
        for para in tf.paragraphs:
            for run in para.runs:
                if GPT_OSS[0] in run.text:
                    run.text = run.text.replace(*GPT_OSS)
                    n += 1

    for slide in prs.slides:
        for shp in slide.shapes:
            if shp.has_text_frame:
                fix(shp.text_frame)
            if getattr(shp, "has_table", False) and shp.has_table:
                for row in shp.table.rows:
                    for cell in row.cells:
                        fix(cell.text_frame)
        if slide.has_notes_slide:
            fix(slide.notes_slide.notes_text_frame)
    return n


def real_test_ids(root: Path) -> set[str]:
    """The real_test note ids (data/processed/real80_notes_meta.jsonl: tracked, no label and no text)."""
    p = Path(root) / TEST_META
    out = set()
    for ln in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if r.get("split") == "real_test" and r.get("id"):
            out.add(str(r["id"]))
    return out


def shown_test_ids(prs, ids: set[str]) -> list[str]:
    """Every real_test note or statement id that a slide or a speaker note shows (D35: never)."""
    out = []
    for i, slide in enumerate(prs.slides, 1):
        texts = _texts(slide) + ([slide.notes_slide.notes_text_frame.text] if slide.has_notes_slide else [])
        for t in texts:
            for m in re.finditer(r"\bmts-\d+(?:#\d+)?", t):
                if m.group(0).split("#")[0] in ids:
                    out.append(f"slide {i}: a real_test id is shown ({m.group(0)})")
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
    cp.keywords = "ConsultTrace; consultation notes; post-discharge action items; synthetic data; AI judge panel; final"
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
    deck_figs = DECK_FIGS if official(inp) else fig_dir / "deck"
    figs.update(make_deck_figures(inp, deck_figs))
    figs["qr"] = qr_png(REPO_URL, deck_figs / "qr_repository.png")   # None without the optional qrcode package
    figs["abstract"] = crop_abstract(inp.root / VISUAL_ABSTRACT, deck_figs / "visual_abstract_body.png")
    d = FinalDeck(with_notes=with_notes, talk=True)
    c = Ctx(inp, figs, d)
    for fn in MAIN:
        d.key = fn.__name__
        fn(d, c)
    d.backup = True
    for fn in BACKUP:
        d.key = fn.__name__
        fn(d, c)
    d.key = None
    normalize_names(d.prs)
    highlight_pending(d.prs)
    if inp.mock:
        watermark(d.prs)
    problems = final_problems(d.prs, inp)
    warnings = d.warnings + layout_warnings(d.prs)
    if final and problems:
        for p in problems:
            print("FINAL-CHECK", p)
        raise SystemExit(f"--final: {len(problems)} problem(s): placeholders, real_test ids or non-final inputs left in "
                         "the deck")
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
    own = Path(a.root).resolve() == ROOT.resolve() and not a.analysis and not a.mock
    if a.render and own and not a.no_visuals:   # first, so that slide 2 shows the current visual abstract
        from consulttrace.report import final_visuals
        for k, v in final_visuals.build(final=a.final).items():
            print(f"{k}: {v}")
    r = build(a.root, a.out, final=a.final, with_notes=a.with_notes, fig_dir=a.figures, mock=a.mock or None, render_dir=rd,
              analysis=a.analysis)
    for w in r["warnings"]:
        print("WARNING", w)
    for p in r["pending"]:
        print("PENDING", p)
    print(f"{r['pptx']}: {r['main']} main + {r['backup']} backup slides; {len(r['pending'])} placeholder(s)"
          + (" [MOCK]" if r["mock"] else "") + (" [DEV DRY RUN]" if r["dry_run"] else "")
          + (f"; PDF {r['pdf']}" if r["pdf"] else ""))


if __name__ == "__main__":
    main()
