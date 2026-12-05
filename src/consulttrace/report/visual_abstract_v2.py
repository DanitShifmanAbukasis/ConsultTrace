"""Visual abstract for the README, REVISION v2 (copy of visual_abstract.py, which stays unchanged): CRITICAL framed as the
post-discharge action-item list (other statements may still belong elsewhere in the letter), the fine-tuning result with
its conditions, and the look-alike result at the reported operating point. Builds build/visual_abstract_v2.pptx; the PNG
(visuals/visual_abstract_v2.png) is exported from it (PowerPoint or scripts/render_slides.sh).

Usage:
    PYTHONPATH=src python -m consulttrace.report.visual_abstract_v2
"""
from __future__ import annotations

import json
from pathlib import Path

from consulttrace.report import deck_lib as D
from consulttrace.report.deck_lib import Deck

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "build" / "visual_abstract_v2.pptx"  # intermediate (git-ignored); the README shows the PNG


def _counts() -> dict:
    out = {"syn_notes": None, "real_notes": None, "real_statements": None, "real_critical": None, "real_test": None, "real_dev": None}
    p = ROOT / "data" / "processed" / "dataset_summary.json"
    if p.exists():
        s = json.loads(p.read_text())
        syn = s.get("synthetic", {})
        if syn:
            out["syn_notes"] = sum(v["notes"] for v in syn.values())
        real = s.get("real_silver", {})
        if real:
            out["real_notes"] = sum(v["notes"] for v in real.values())
            out["real_statements"] = sum(v["statements"] for v in real.values())
            out["real_critical"] = sum(v["critical"] for v in real.values())
            out["real_test"] = (real.get("real_test") or {}).get("notes")
            out["real_dev"] = (real.get("real_dev") or {}).get("notes")
    st = ROOT / "data" / "processed" / "synthetic_statements.jsonl"
    if st.exists():  # what the trained models actually saw: train-split archetypes and specialties
        arch, spec = set(), set()
        for line in open(st):
            if '"split": "train"' in line:
                r = json.loads(line)
                arch.add(r.get("archetype_id"))
                spec.add(r.get("specialty"))
        out["train_archetypes"], out["train_specialties"] = len(arch - {None}), len(spec - {None})
    return out


def _result_line() -> str:
    """The two pre-registered answers and the look-alike verdict, from the same helpers as the deck."""
    try:
        from consulttrace.report import deck_results_v2 as R
        from consulttrace.report.build_midterm_deck_v2 import Ctx
        c = Ctx()
        r1 = R._cmp("qwen2.5-1.5b_lora@realdev:qwen2.5-1.5b_yesno_zero@realdev")
        r2 = R._cmp("bioclinicalbert@realdev:llm_llama70b_zero")
        ph = R._rq_phrases(c)
        if not (r1.get("delta_f2") and r2.get("delta_f2") and ph):
            return ""
        ab = R._ablation_text(short=True)
        lsp = R._lora_seeds_phrase(c)
        rd = R._cmp(R.ABLATION_KEY)
        return ((f"fine-tuning the same small Qwen: higher F2 at real-dev cut-offs, {lsp.split(';')[0]}"
                 if lsp else f"fine-tuning the same small Qwen: ΔF2 {R._ci_txt(r1['delta_f2'], 'ci_bonferroni2')} at the real-dev cut-off")
                + (", none with synthetic-dev cut-offs" if ph.get("p1_needs_realdev") else "")
                + f" · prompted Llama-70B ahead of the trained BERT, ΔF2 {R._ci_txt(r2['delta_f2'], 'ci_bonferroni2')}"
                + ("" if R._seed_stats(c, keys=R.LORA_SEED_KEYS) else " · LoRA: one seed")
                + (f" · look-alikes in training: not supported at the real-dev cut-off (ΔF2 {R._dv(rd)}; threshold-dependent)"
                   if rd.get("delta_f2") and R._excl0(rd) == -1 else "")
                + " · human evaluation pending.")
    except Exception:
        return ""


def build() -> Path:
    from consulttrace.report.build_midterm_deck_v2 import kb_totals, set_metadata
    kb, n = kb_totals(), _counts()
    d = Deck("ConsultTrace · visual abstract")
    s = d.prs.slides.add_slide(d.layout)
    d.text(s, 0.6, 0.35, 12.2, 0.6, "ConsultTrace — find the post-discharge action items, not their look-alikes",
           size=24, bold=True, color=D.NAVY)
    d.text(s, 0.62, 0.95, 12.0, 0.4, "Statement-level classification of hospital consultation notes, trained on controlled synthetic notes "
           "and tested on real ones.", size=13.5, color=D.SLATE)
    # --- left: consultation note
    d.rect(s, 0.6, 1.55, 4.55, 3.95, fill=D.PANEL)
    d.text(s, 0.78, 1.63, 4.2, 0.3, "1 · SPECIALIST CONSULTATION NOTE", size=10.5, bold=True, color=D.TEAL)
    ex = [("CRITICAL", "Start apixaban 5 mg twice daily."), ("HISTORY", "Known hypertension (amlodipine)."),
          ("RULED_OUT", "Pulmonary embolism ruled out by CT."), ("DONE_INPATIENT", "Received IV furosemide on admission."),
          ("INPATIENT_PLAN", "Repeat troponin in 6 hours."), ("CRITICAL", "Repeat echocardiogram in 3 months.")]
    for i, (lab, txt) in enumerate(ex):
        y = 1.98 + i * 0.56
        d.chip(s, 0.78, y + 0.04, 1.75, lab, h=0.32, size=10)
        d.text(s, 2.6, y, 2.5, 0.55, txt, size=11, color=D.DARK)
    d.arrow(s, 5.25, 3.3, 0.4, 0.42)
    # --- middle: model + data
    d.rect(s, 5.75, 1.55, 3.45, 3.95, fill=D.NAVY, border=D.NAVY)
    d.text(s, 5.92, 1.63, 3.15, 0.3, "2 · CLASSIFIER", size=10.5, bold=True, color=D.AMBER)
    d.text(s, 5.92, 1.98, 3.15, 0.9, "Is this statement a post-discharge action for the family doctor?", size=13.5, bold=True,
           color=D.WHITE)
    real_txt = (f"{n['real_test']} real MTSamples consult notes (+{n['real_dev']} real dev notes for thresholds)." if n["real_test"]
                else "real MTSamples consult notes.")
    tr = (f"{n['train_archetypes']} of {kb['archetypes']} archetypes, {n['train_specialties']} of {kb['specialties']} specialties — the "
          "rest held out for testing" if n.get("train_archetypes") else f"{kb['archetypes']} archetypes, {kb['specialties']} specialties")
    paras = [("Trained on ", f"synthetic notes with planted look-alikes ({tr}; planted labels fixed before the text exists)."),
             ("Compared with ", "rules and prompted LLMs (zero/few-shot)."),
             ("Tested on ", real_txt)]
    d.text(s, 5.92, 2.95, 3.15, 2.5, [[{"t": a, "bold": True, "color": D.AMBER}, {"t": b, "color": D.WHITE}] for a, b in paras],
           size=11)
    d.arrow(s, 9.3, 3.3, 0.4, 0.42)
    # --- right: discharge letter
    d.rect(s, 9.8, 1.55, 2.95, 3.95, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
    d.text(s, 9.97, 1.63, 2.65, 0.3, "3 · ACTION-ITEM LIST", size=10.5, bold=True, color=D.TEAL)
    d.text(s, 9.97, 2.0, 2.65, 0.3, "include (CRITICAL)", size=11, bold=True, color=D.NAVY)
    d.bullets(s, 9.97, 2.3, 2.65, 1.3, ["Start apixaban 5 mg twice daily", "Echocardiogram in 3 months"], size=11, gap=3)
    d.text(s, 9.97, 3.3, 2.65, 0.3, "exclude (not actionable)", size=11, bold=True, color=D.NAVY)
    d.bullets(s, 9.97, 3.6, 2.65, 1.0, ["history, ruled-out diagnoses", "treatment already given", "in-hospital-only orders"], size=11,
              color=D.SLATE, bullet="×", gap=3)
    d.text(s, 9.97, 4.75, 2.65, 0.6, "they may still belong elsewhere in the discharge letter", size=10.5, color=D.TEAL, italic=True)
    # --- bottom: research question + data
    d.rect(s, 0.6, 5.62, 12.15, 0.78, fill=D.WHITE, border=D.BORDER)
    d.text(s, 0.8, 5.66, 11.8, 0.72, [[{"t": "Research question: ", "bold": True, "color": D.NAVY},
                                      {"t": "does training on synthetic notes that contain confusing look-alike statements find the critical "
                                            "recommendations in REAL notes better than an off-the-shelf prompted LLM?  "},
                                      {"t": "Metric: ", "bold": True, "color": D.NAVY},
                                      {"t": "F2 of CRITICAL, a recall-weighted F-score (β = 2). CRITICAL = an actionable post-discharge "
                                            "recommendation under our annotation protocol, not a clinical severity rating."}]],
           size=11.5)
    res = _result_line()
    if res:  # result strip (problem -> method -> result)
        d.rect(s, 0.6, 6.5, 12.15, 0.78, fill=D.PANEL_TEAL, border=D.BORDER_TEAL)
        d.text(s, 0.8, 6.54, 11.8, 0.72, [[{"t": "First results (60 real test notes; silver labels from one LLM; exploratory): ",
                                            "bold": True, "color": D.TEAL}, {"t": res}]], size=11.5)
    set_metadata(d, "ConsultTrace — visual abstract (v2)", "README visual abstract, revision v2")
    d.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
