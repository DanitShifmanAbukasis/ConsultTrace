"""Export the README figures into visuals/ (repo-relative): the visual abstract, the pipeline and the 'show it' slides.

Renders the decks and the visual abstract with scripts/render_slides.sh (LibreOffice, CPU only; renders go to the git-ignored
build/render/), finds slides by the builder that made them (each slide's name inside the PPTX, set by deck_lib; robust to
reordering and retitling) and copies the PNGs:
  visuals/visual_abstract_v1.png             - the one-slide v1 visual abstract (report/visual_abstract.py)
  visuals/pipeline_midterm.png               - short deck, short_pipeline (midterm; the final pipeline.png comes from report.final_visuals)
  visuals/example_synthetic_note.png         - full deck, s_show_it (one synthetic dev note: scenario -> labelled statements)
  visuals/example_real_note_before_after.png - full deck, s_real_preproc (a real dev note before / after preprocessing)
  visuals/example_input_output.png           - full deck, s_baselines (systems + one real-dev statement, input -> output)

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.report.export_visuals
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DECKS = ROOT / "slides" / "midterm"
RENDER = ROOT / "build" / "render"
VIS = ROOT / "visuals"
WANT = {  # deck file -> {slide name: README figure}
    "ConsultTrace_Midterm.pptx": {"s_show_it#1": "example_synthetic_note.png",
                                  "s_real_preproc#1": "example_real_note_before_after.png",
                                  "s_baselines#1": "example_input_output.png"},
    "ConsultTrace_Midterm_short.pptx": {"short_pipeline#1": "pipeline_midterm.png"},  # visuals/pipeline.png = final (report.final_visuals)
}


def render(pptx: Path) -> Path:
    """build/render/<deck>/slide_NN.png, re-rendered only when the deck is newer than its last render."""
    out = RENDER / pptx.stem
    pdf = out / f"{pptx.stem}.pdf"
    if not pdf.exists() or pdf.stat().st_mtime < pptx.stat().st_mtime:
        subprocess.run(["bash", str(ROOT / "scripts" / "render_slides.sh"), str(pptx), str(out)], check=True)
    return out


def slide_names(pptx: Path) -> list[str]:
    from pptx import Presentation
    return [s.name for s in Presentation(str(pptx)).slides]


def main() -> None:
    from consulttrace.report import visual_abstract
    VIS.mkdir(parents=True, exist_ok=True)
    shutil.copy(render(visual_abstract.build()) / "slide_01.png", VIS / "visual_abstract_v1.png")
    print("visuals/visual_abstract_v1.png")
    missing = []
    for deck, want in WANT.items():
        pptx = DECKS / deck
        rdir = render(pptx)
        names = slide_names(pptx)
        for key, fig in want.items():
            if key not in names:
                missing.append(f"{deck}: {key}")
                continue
            n = names.index(key) + 1
            shutil.copy(rdir / f"slide_{n:02d}.png", VIS / fig)
            print(f"{deck} slide {n:2d} -> visuals/{fig}")
    if missing:
        raise SystemExit(f"slides not found by name: {missing}")


if __name__ == "__main__":
    main()
