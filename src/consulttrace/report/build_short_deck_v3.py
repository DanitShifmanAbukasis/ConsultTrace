"""Midterm talk deck, v3 (slides/midterm/ConsultTrace_Midterm_short_v3.pptx), 2026-12-03 (decision D33).

The slides are the v2 talk deck's (build_short_deck_v2 stays unchanged, so v2 remains reproducible), with three changes:
  * the deck has NO speaker notes: the talk scripts and source notes are still written while building (as in v2) and are
    removed before the file is saved; ``--with-notes`` writes a presenter copy WITH the notes to build/ (git-ignored);
  * the closing slide's status line points to the README only;
  * the document properties describe v3.
Every number is still read from the result files through the same helpers; no number is typed by hand. Compare the slide
text of the v2 and v3 decks to see every change.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.report.build_short_deck_v3 [--final] [--with-notes]
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

from pptx.opc.constants import RELATIONSHIP_TYPE as RT

from consulttrace.report import build_short_deck_v2 as V2
from consulttrace.report import deck_lib as D
from consulttrace.report import deck_results_v2 as R
from consulttrace.report.build_midterm_deck_v2 import Ctx, _final_check, s_title
from consulttrace.report.build_short_deck_v2 import P1, P2, _delta, _f2, _fragile, _say
from consulttrace.report.deck_lib import Deck
from consulttrace.report.talk_notes_v2 import talk_for

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "slides" / "midterm" / "ConsultTrace_Midterm_short_v3.pptx"
OUT_WITH_NOTES = ROOT / "build" / "slides" / "ConsultTrace_Midterm_short_v3_with_notes.pptx"  # presenter copy, git-ignored


def short_summary(d: Deck, c: Ctx):
    """v2's closing slide; v3 changes only the status line, which now points to the README alone."""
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
                                            "notes already scored once, human check pending. Details: README."}]], size=13,
           color=D.DARK)
    _say(d, s, "Five takeaways. We built a controlled synthetic dataset. Fine-tuning a small model improves its ranking and its F2 "
               "at real-dev cut-offs, but the gain depends on the seed and the cut-off; we detect no significant difference from the "
               "large prompted LLMs, and BERT is below Llama. Synthetic scores do not carry over fully to real notes. The look-alike "
               "hypothesis is not supported at our operating point, so a controlled ablation comes next. And independent human "
               "evaluation is the main remaining priority. We would value your view on these three questions.",
         "Numbers from results/metrics/comparisons_real_test.json and results/metrics/*.json.")


MAIN = tuple(short_summary if fn is V2.short_summary else fn for fn in V2.MAIN)  # v2's slides, v3's closing slide
BACKUP = V2.BACKUP


def strip_notes(prs) -> int:
    """Remove every slide's speaker notes (the notes-slide part and its relationship); returns how many slides had notes."""
    n = 0
    for slide in prs.slides:
        for rId, rel in list(slide.part.rels.items()):
            if rel.reltype == RT.NOTES_SLIDE:
                slide.part.drop_rel(rId)
                n += 1
    return n


def set_metadata(d: Deck, with_notes: bool) -> None:
    """Document properties of v3 (the decks are built on the proposal file, whose properties would otherwise be kept;
    PowerPoint copies them into the PDF's metadata)."""
    cp = d.prs.core_properties
    now = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None, microsecond=0)
    cp.title = "ConsultTrace — Midterm presentation (v3)"
    cp.subject = ("Midterm talk, v3, with hidden backup slides; "
                  + ("presenter copy with speaker notes" if with_notes else "no speaker notes"))
    cp.author = "Danit Shifman Abukasis; David Levin"
    cp.last_modified_by = "ConsultTrace team"
    cp.keywords = "ConsultTrace; consultation notes; post-discharge recommendations; synthetic data; midterm; v3"
    cp.category = "LLM & Its Applications, Bar-Ilan University: midterm presentation"
    cp.comments = ("Version 3 of the midterm talk deck (2026-12-03). Generated by consulttrace.report.build_short_deck_v3. "
                   "Real-note results use silver (LLM) labels.")
    cp.version = "v3"
    cp.revision = 3
    cp.created = now
    cp.modified = now


def build(final: bool = False, with_notes: bool = False) -> Path:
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
    for slide, key in d.keys:  # the backup slides keep their own talk script (presenter copy only)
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
    set_metadata(d, with_notes)
    if not with_notes:
        strip_notes(d.prs)
    out = OUT_WITH_NOTES if with_notes else OUT
    d.save(out)
    return out


if __name__ == "__main__":
    import sys
    print(build(final="--final" in sys.argv, with_notes="--with-notes" in sys.argv))
