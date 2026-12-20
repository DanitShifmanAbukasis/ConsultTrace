"""README figures of the final submission, drawn with the final deck's design (deck_lib colours and type, final_deck's
boxes and numbers) and rendered with LibreOffice exactly like the deck:

  visuals/visual_abstract.png   input → processing → model → output → use, the evaluation design and, once the registered
                                final analysis (results/final/final_analysis.json, mode "final") exists, the headline result
  visuals/pipeline.png          the final pipeline: the diagram of the deck's slide 3 (final_deck.draw_pipeline): synthetic
                                notes (data v2 tested and rejected), real notes with the AI-panel labels, the unlabelled real
                                notes of the distillation experiment D, the registered evaluation (the test notes scored once
                                by the frozen final systems: their second use) and Stage 2

Every number comes from the result files through final_figures.Inputs, as on the slides; without the final analysis the
visual abstract shows no result number (a dev dry run is never shown). A mock input tree (final_figures --write-mock)
writes to <root>/visuals/ with a MOCK mark, never to the repository's visuals/. The intermediate PPTX, PDF and renders go
to build/final_visuals/ (git-ignored).

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_visuals                 # -> visuals/{visual_abstract,pipeline}.png
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_visuals --root build/mock_final   # MOCK -> build/mock_final/visuals/
final_deck --render refreshes both figures whenever it builds the deck of the repository's own inputs.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from pptx.util import Inches

from consulttrace.report import deck_lib as D
from consulttrace.report import final_deck as FD
from consulttrace.report import final_figures as F

ROOT = D.ROOT
VIS = ROOT / "visuals"
WORK = ROOT / "build" / "final_visuals"
NAMES = {"abstract": "visual_abstract.png", "pipeline": "pipeline.png"}
HEIGHT = 7.25   # inches; the deck's width (13.333 in), a little shorter than a slide: no footer
# constructed examples (no real-note text): an action, the four look-alike types, and an action that shares a test with an
# in-hospital order
EXAMPLES = [("CRITICAL", "Start apixaban 5 mg twice daily."), ("HISTORY", "Known hypertension on amlodipine."),
            ("RULED_OUT", "Pulmonary embolism ruled out by CT."), ("DONE_INPATIENT", "Received IV furosemide on admission."),
            ("INPATIENT_PLAN", "Repeat troponin in 6 hours."), ("CRITICAL", "Repeat echocardiogram in 3 months.")]


def _figure_slide(d: FD.FinalDeck, key: str, title: str, subtitle: str):
    """A deck-styled figure: title and subtitle as on a slide, no footer or page number."""
    s = d.prs.slides.add_slide(d.layout)
    d.key = key
    d._register(s)
    d.n += 1
    d.text(s, 0.5, 0.28, 12.35, 0.58, title, size=26, bold=True, color=D.NAVY)
    d.text(s, 0.52, 0.86, 12.3, 0.36, subtitle, size=13.5, color=D.SLATE)
    d.line(s, 0.53, 1.27, 12.83, 1.27, color=D.BORDER, width=1.0)
    return s


def headline(c: FD.Ctx) -> list[dict] | None:
    """The result line of the abstract: only for the registered final analysis (mode "final"), never for a dry run. Every
    number comes from the analysis: the answer on the registered metric F2 (highest system; best trained system vs the
    baseline, with the comparison's verdict), then, labelled exploratory, what training did besides F2 (★1's precision
    and PR-AUC). A non-significant point difference is never stated as a direction."""
    if not c.fa or c.inp.dry_run:
        return None
    ans, best, bt, base = FD.rq_answer(c), c.best(), c.best_trained(), c.inp.baseline()
    if not (ans and best):
        return None
    sh, f = c.inp.short, c.f2_of
    lead = [{"t": f"Result on the {c.n_eval_notes()} real test notes (AI-panel labels): ", "bold": True, "color": D.TEAL}]
    if c.trained_beat_prompted() is False and c.inp.family(best) == "prompted" and bt and f(bt) is not None:
        r = c.sec(bt, base)
        ns = bool(r and r.get("direction") == "no_significant_difference")
        first = (f"no model trained on our synthetic notes was significantly better than a prompted LLM on F2 (highest: "
                 f"{sh(best)} {FD.f3(f(best))}; {sh(bt)} {FD.f3(f(bt))} vs {sh(base)} {FD.f3(f(base))}"
                 + (", n.s." if ns else "") + "). ")
        eff = [x for x in FD.training_effects(c) if x.startswith("training made")]
        out = lead + [{"t": first}]
        if eff:
            out += [{"t": "Exploratory: ", "bold": True, "color": D.NAVY}, {"t": eff[0] + ".", "color": D.NAVY}]
        return out
    nums = f"Best F2: {sh(best)} {FD.f2(f(best))}" + (f"; best trained: {sh(bt)} {FD.f2(f(bt))}" if bt and bt != best else "")
    if base and f(base) is not None and base != best:
        nums += f"; baseline {sh(base)} {FD.f2(f(base))}"
    return lead + [{"t": f"{ans[1]} {nums}."}]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def draw_abstract(d: FD.FinalDeck, c: FD.Ctx) -> None:
    s = _figure_slide(d, "visual_abstract", "ConsultTrace: find the post-discharge action items, not their look-alikes",
                      "A statement classifier for hospital consultation notes, trained on controlled synthetic notes and "
                      "evaluated on real ones")
    top, h = 1.45, 3.72
    cols = [("input", 3.6), ("processing", 1.5), ("model", 2.55), ("output", 2.25), ("use", 1.6)]
    gap = (12.33 - sum(w for _, w in cols)) / (len(cols) - 1)
    xs, x = {}, 0.5
    for k, w in cols:
        xs[k] = (x, w)
        x += w + gap
    for k, _ in cols[:-1]:
        x0, w = xs[k]
        d.arrow(s, x0 + w + (gap - 0.17) / 2, top + h / 2 - 0.15, 0.17, 0.3)
    # 1 · input: a consultation note, statement by statement (constructed examples)
    x0, w = xs["input"]
    d.rect(s, x0, top, w, h, fill=D.PANEL)
    d.kicker(s, x0 + 0.15, top + 0.08, w - 0.3, "1 · INPUT: A CONSULT NOTE")
    for i, (lab, txt) in enumerate(EXAMPLES):
        y = top + 0.4 + i * 0.5
        d.chip(s, x0 + 0.15, y + 0.04, 1.42, lab, h=0.32, size=10.5)
        d.text(s, x0 + 1.65, y, w - 1.77, 0.48, txt, size=11)
    d.caption(s, x0 + 0.15, top + h - 0.32, w - 0.3, "constructed examples", h=0.26)
    # 2 · processing
    x0, w = xs["processing"]
    d.rect(s, x0, top, w, h, fill=D.WHITE, border=D.BORDER)
    d.kicker(s, x0 + 0.13, top + 0.08, w - 0.26, "2 · PROCESSING")
    d.text(s, x0 + 0.13, top + 0.42, w - 0.24, h - 0.55, [
        [{"t": "Restore the section headers", "bold": True, "color": D.NAVY}],
        [{"t": "of the transcribed note", "color": D.SLATE}],
        [{"t": "Split into statements", "bold": True, "color": D.NAVY}],
        [{"t": f"({c.v(c.real_total('statements'), 'real statements')} in the {c.v(c.real_total('notes'), 'real notes')} "
               "real notes)", "color": D.SLATE}],
        [{"t": "One decision per statement", "bold": True, "color": D.NAVY}]], size=11.5, space_after=6)
    # 3 · model
    x0, w = xs["model"]
    d.rect(s, x0, top, w, h, fill=D.NAVY, border=D.NAVY)
    d.kicker(s, x0 + 0.15, top + 0.08, w - 0.3, "3 · MODEL", color=D.AMBER)
    d.text(s, x0 + 0.15, top + 0.4, w - 0.3, 0.8, "Must the family doctor act on this after discharge?", size=14,
           bold=True, color=D.WHITE)
    paras = [("Trained: ", "Bio_ClinicalBERT, Qwen2.5-1.5B + LoRA on synthetic notes with planted look-alikes"),
             ("Compared: ", "prompted Llama-3.3-70B, gpt-oss-120b; BERT + Llama-labelled consults (distilled)"),
             ("Threshold: ", f"max F2 on the {c.v(c.real_split('real_dev'), 'dev notes')} real dev notes")]
    d.text(s, x0 + 0.15, top + 1.3, w - 0.3, h - 1.4, [[{"t": a, "bold": True, "color": D.AMBER},
                                                        {"t": b, "color": D.WHITE}] for a, b in paras],
           size=11, space_after=5)
    # 4 · output
    x0, w = xs["output"]
    d.rect(s, x0, top, w, h, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.kicker(s, x0 + 0.15, top + 0.08, w - 0.3, "4 · OUTPUT: ACTION ITEMS")
    inc = [t.rstrip(".").replace("Repeat e", "E") for lab, t in EXAMPLES if lab == "CRITICAL"]
    d.text(s, x0 + 0.15, top + 0.42, w - 0.3, h - 0.5, [
        [{"t": "include (CRITICAL)", "bold": True, "color": D.NAVY}]]
        + [[{"t": "✓ ", "bold": True, "color": D.TEAL}, {"t": t}] for t in inc]
        + [[{"t": "exclude", "bold": True, "color": D.NAVY}]]
        + [[{"t": "✗ ", "bold": True, "color": D.SLATE}, {"t": t, "color": D.SLATE}]
           for t in ("history, ruled-out diagnoses", "treatment already given", "in-hospital-only orders")]
        + [[{"t": "(they may belong elsewhere in the letter)", "italic": True, "color": D.TEAL, "size": 10.5}]],
        size=11, space_after=4)
    # 5 · use
    x0, w = xs["use"]
    d.rect(s, x0, top, w, h, fill=D.WHITE, border=D.BORDER)
    d.kicker(s, x0 + 0.13, top + 0.08, w - 0.26, "5 · USE")
    d.text(s, x0 + 0.13, top + 0.42, w - 0.24, h - 0.5, [
        [{"t": "Discharge letter: ", "bold": True, "color": D.NAVY},
         {"t": "its writer (physician or LLM) passes every action to the family doctor."}],
        [{"t": "Stage 2 ", "bold": True, "color": D.NAVY}, {"t": "(exploratory): flag actions a draft letter omitted."}]],
        size=11, space_after=8)
    # evaluation band and, with the final analysis, the result
    n_j = FD.NUM_WORDS.get(len(F.JUDGES), str(len(F.JUDGES)))
    y = top + h + 0.16
    d.rect(s, 0.5, y, 12.33, 0.74, fill=D.PANEL, border=D.BORDER)
    d.text(s, 0.68, y + 0.03, 12.0, 0.68, [[
        {"t": "Evaluation: ", "bold": True, "color": D.NAVY},
        {"t": f"reference labels from an AI panel of {n_j} LLM judges in clinical roles, checked on "
              f"{c.v((c.panel('syn') or {}).get('n_notes'), 'synthetic check')} synthetic notes with known labels · metric "
              f"F2 of CRITICAL (β = 2) · thresholds on {c.v(c.real_split('real_dev'), 'dev notes')} "
              f"dev notes → registered analysis → {c.v(c.real_split('real_test'), 'test notes')} test notes "
              f"{FD.TEST_USE}."}]], size=11.5, anchor="m")
    y += 0.86
    res = headline(c)
    d.rect(s, 0.5, y, 12.33, 0.86, fill=D.PANEL_TEAL if res else D.WHITE, border=D.BORDER_TEAL if res else D.BORDER)
    body = res or [{"t": "Research question: ", "bold": True, "color": D.NAVY},
                   {"t": "does training on synthetic notes with look-alikes beat a prompted off-the-shelf LLM on real "
                         f"notes? The registered answer comes from the test notes, {FD.TEST_USE}."}]
    d.text(s, 0.68, y + 0.03, 12.0, 0.8, [body], size=11.5, anchor="m")


def draw_pipeline_figure(d: FD.FinalDeck, c: FD.Ctx) -> None:
    n_dev, n_test = c.real_split("real_dev"), c.real_split("real_test")
    s = _figure_slide(d, "pipeline", "ConsultTrace pipeline: train on synthetic notes, evaluate on real ones",
                      f"Real notes: {c.v(n_dev, 'dev notes')} dev (thresholds), {c.v(n_test, 'test notes')} test, "
                      f"{FD.TEST_USE} · AI-panel labels")
    FD.draw_pipeline(d, s, c, top=1.42, x0=0.5, width=12.33, detail=True)


def draw(root=None) -> tuple[FD.FinalDeck, FD.Ctx]:
    """Both figures as a two-slide presentation (abstract, pipeline), not yet saved or rendered."""
    inp = F.Inputs(root)
    d = FD.FinalDeck()
    d.prs.slide_height = Inches(HEIGHT)
    c = FD.Ctx(inp, {}, d)
    draw_abstract(d, c)
    draw_pipeline_figure(d, c)
    FD.highlight_pending(d.prs)
    if inp.mock:
        FD.watermark(d.prs)
    return d, c


def build(root=None, out_dir=None, final: bool = False, dpi: int = 150) -> dict[str, Path]:
    """Draw both figures, render them and copy the PNGs to `out_dir` (default: visuals/ for the repository's own inputs,
    <root>/visuals for any other root). With `final`, refuse while a number is missing (PENDING) or the inputs are mock."""
    d, c = draw(root)
    inp = c.inp
    official = FD.official(inp)
    out_dir = Path(out_dir) if out_dir else (VIS if official else inp.root / "visuals")
    if inp.mock and out_dir.resolve() == VIS.resolve():
        raise SystemExit("refusing to write MOCK figures into visuals/")
    work = WORK if official else inp.root / "build_visuals"
    if final and (d.pending or inp.mock):
        raise SystemExit(f"--final: {len(d.pending)} missing number(s) {d.pending[:3]}" + (" and MOCK inputs" if inp.mock
                                                                                         else ""))
    work.mkdir(parents=True, exist_ok=True)
    pptx = work / "ConsultTrace_final_visuals.pptx"
    d.save(pptx)
    FD.render(pptx, work / "render", dpi=dpi)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, k in enumerate(("abstract", "pipeline"), 1):
        out[k] = out_dir / NAMES[k]
        shutil.copyfile(work / "render" / f"slide_{i:02d}.png", out[k])
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="folder the result files are read from (default: the repository)")
    ap.add_argument("--out-dir", default=None, help="PNG folder (default: visuals/, or <root>/visuals for other roots)")
    ap.add_argument("--final", action="store_true", help="fail while a number is missing or the inputs are mock data")
    ap.add_argument("--dpi", type=int, default=150, help="render resolution (default 150: 2000 px wide)")
    a = ap.parse_args(argv)
    for k, p in build(a.root, a.out_dir, final=a.final, dpi=a.dpi).items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()
