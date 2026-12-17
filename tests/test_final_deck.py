"""The final deck builder (consulttrace.report.final_deck) and its figures (consulttrace.report.final_figures), on toy inputs
in temporary folders only: the fake input tree that follows the documented result schemas (final_figures.write_mock), a
root without any result file (every input missing), PENDING placeholders and --final, MOCK watermarking, hidden backup
slides, speaker notes, the showcase schema and the layout checker. No real result file is read and nothing is written to
slides/ or visuals/."""
from __future__ import annotations

import json
import re

import pytest
from pptx import Presentation

from consulttrace.report import final_deck as FD
from consulttrace.report import final_figures as F


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory):
    return F.write_mock(tmp_path_factory.mktemp("mock_final"))


@pytest.fixture(scope="module")
def mock_build(mock_root):
    return FD.build(root=mock_root, with_notes=True)


def _texts(prs) -> list[list[str]]:
    return [FD._texts(s) for s in prs.slides]


def test_complete_mock_inputs_build_without_placeholders(mock_root, mock_build):
    r = mock_build
    prs = Presentation(str(r["pptx"]))
    assert r["pptx"].parent == mock_root and r["mock"]
    assert r["main"] == len(FD.MAIN) and 16 <= r["main"] <= 18
    assert r["pending"] == [] and FD.placeholders(prs) == []
    shown = [s._element.get("show") for s in prs.slides]
    assert shown[:r["main"]] == [None] * r["main"] and set(shown[r["main"]:]) == {"0"}   # backups hidden, main shown
    assert all(any("MOCK DATA" in t for t in texts) for texts in _texts(prs))         # every slide watermarked
    figs = {p.name for p in (mock_root / "figures").glob("*.png")}
    assert {f"fig_{k}.png" for k in F.FIGURES} <= figs                                # every figure drawn from the schema


def test_speaker_notes_only_with_notes_and_two_to_five_sentences(mock_root, mock_build, tmp_path):
    prs = Presentation(str(mock_build["pptx"]))
    for i, slide in enumerate(prs.slides, 1):
        say = slide.notes_slide.notes_text_frame.text.split("\n\nSOURCES:")[0].removeprefix("SAY: ")
        n = len([x for x in re.split(r"(?<=[.!?])\s+", say.strip()) if x])
        assert 2 <= n <= 5, f"slide {i}: {n} sentences"
    plain = FD.build(root=mock_root, out=tmp_path / "plain.pptx")
    assert not any(s.has_notes_slide for s in Presentation(str(plain["pptx"])).slides)


def test_missing_inputs_render_amber_placeholders_and_final_fails(tmp_path):
    r = FD.build(root=tmp_path, out=tmp_path / "deck.pptx")
    assert not r["mock"] and len(r["pending"]) >= 10
    prs = Presentation(str(r["pptx"]))
    assert len(prs.slides) == r["slides"] and r["main"] == len(FD.MAIN)
    pend_runs = [run for s in prs.slides for shp in s.shapes if shp.has_text_frame for p in shp.text_frame.paragraphs
                 for run in p.runs if "PENDING" in run.text]
    assert pend_runs and all(str(run.font.color.rgb) == FD.PEND_TEXT for run in pend_runs)   # visible, amber
    assert not list((tmp_path / "figures").glob("*.png"))            # every figure skipped, none half-drawn
    with pytest.raises(SystemExit, match="--final"):
        FD.build(root=tmp_path, out=tmp_path / "final.pptx", final=True)
    with pytest.raises(SystemExit):
        FD.main(["--root", str(tmp_path), "--out", str(tmp_path / "cli.pptx"), "--final"])
    assert not (tmp_path / "final.pptx").exists() and not (tmp_path / "cli.pptx").exists()


def test_final_passes_on_complete_inputs_but_refuses_mock_and_dry_run(tmp_path):
    root = F.write_mock(tmp_path / "complete", marker=False)          # same fake numbers, but not marked as mock
    r = FD.build(root=root, out=root / "deck.pptx", final=True)
    assert r["pending"] == [] and not r["mock"]
    marked = F.write_mock(tmp_path / "marked")
    with pytest.raises(SystemExit, match="--final"):
        FD.build(root=marked, out=marked / "deck.pptx", final=True)
    fa = json.loads((root / F.REL["final"]).read_text())
    fa["mode"] = "dev_dry_run"
    (root / F.REL["final"]).write_text(json.dumps(fa))
    with pytest.raises(SystemExit, match="--final"):
        FD.build(root=root, out=root / "deck2.pptx", final=True)


def test_mock_deck_is_never_written_into_slides(mock_root):
    with pytest.raises(SystemExit, match="MOCK"):
        FD.build(root=mock_root, out=FD.ROOT / "slides" / "final" / "should_not_exist.pptx")
    assert not (FD.ROOT / "slides" / "final" / "should_not_exist.pptx").exists()


def test_figures_skip_gracefully_and_remove_stale_files(tmp_path, mock_root):
    out = tmp_path / "figs"
    out.mkdir()
    (out / "fig_main_results.png").write_bytes(b"stale")
    res = F.make_all(F.Inputs(tmp_path / "empty"), out)
    assert set(res) == set(F.FIGURES) and all(v is None for v in res.values())
    assert not (out / "fig_main_results.png").exists()
    inp = F.Inputs(mock_root)                      # partial inputs: only the panel statistics
    partial = tmp_path / "partial"
    (partial / F.REL["panel_syn"]).parent.mkdir(parents=True)
    (partial / F.REL["panel_syn"]).write_text(json.dumps(inp.panel("syn")))
    res = F.make_all(F.Inputs(partial), tmp_path / "figs2")
    assert res["panel"] is not None and res["main_results"] is None and res["latency_vs_f2"] is None


def test_derived_quantities_follow_the_schema(mock_root):
    inp = F.Inputs(mock_root)
    assert F.best_system(inp) == "gptoss"                             # highest F2 among the headline systems
    assert inp.label("lora_best").endswith("(= v2)")                  # final variant named after the registered choice
    assert {e: [s for s, _ in v] for e, v in F.seed_points(inp).items()} == {"lora": ["13", "14", "15"],
                                                                            "bert": ["13", "14", "15"]}
    assert [r["system"] for r in F.latency_rows(inp)][:2] == ["bert", "lora"]
    c = FD.Ctx(inp, {}, FD.FinalDeck())
    assert FD.rq_answer(c)[0] == "Answer: training helps, but prompted LLMs stay ahead"
    assert FD.verdict(c.prim("P2")) == "contradicted" and FD.verdict(c.prim("P3")) == "not supported"
    rows, agree, total = FD._label_checks(c)
    assert (agree, total) == (9, 9) and rows[1][1] == (-0.1, "b_better")


def test_showcase_schema_checks():
    good = F._mock_showcase()
    assert FD.showcase_problems(good) == []
    assert "missing excerpt" in FD.showcase_problems({**good, "excerpt": ""})
    assert "excerpt longer than 25 words" in FD.showcase_problems({**good, "excerpt": "word " * 26})
    bad_judge = {**good, "rounds": [{"round": 0, "votes": {"surgeon": "CRITICAL"}}]}
    assert "unknown judge in votes" in FD.showcase_problems(bad_judge)
    by_title = {**good, "rounds": [{"round": r["round"], "arguments": r["arguments"],
                                    "votes": {F.ROLE_TITLES[j]: v for j, v in r["votes"].items()}} for r in good["rounds"]]}
    assert FD.showcase_problems(by_title) == []                       # votes keyed by role title are accepted too
    moved = FD.key_arguments(good)
    assert moved[0][:2] == (1, "consultant")                          # the judges who changed their label come first
    assert FD.source_text("panel:consensus_r2") == "consensus in round 2"


def test_layout_checker_and_inline_placeholder_highlight(tmp_path):
    d = FD.FinalDeck()
    s = d.content_slide("Title")
    d.text(s, 1, 2, 2.0, 0.3, "far too much text for such a small box " * 6, size=14)
    d.text(s, 1, 3, 6.0, 0.5, ["Decided at 98.33%: " + d.pend("final analysis")], size=12)
    warns = FD.layout_warnings(d.prs)
    assert any("text needs" in w for w in warns)
    assert FD.highlight_pending(d.prs) == 1
    runs = [r for shp in s.shapes if shp.has_text_frame for p in shp.text_frame.paragraphs for r in p.runs]
    assert [r.text for r in runs if "Decided" in r.text or "PENDING" in r.text] == ["Decided at 98.33%: ",
                                                                                    "PENDING: final analysis"]
    assert FD.placeholders(d.prs) == ["slide 1: Decided at 98.33%: PENDING: final analysis"]
