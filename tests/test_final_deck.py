"""The final deck builder (consulttrace.report.final_deck), its figures (consulttrace.report.final_figures) and the README
figures drawn with its design (consulttrace.report.final_visuals), on toy inputs in temporary folders only: the fake input
tree that follows the documented result schemas (final_figures.write_mock), a root without any result file (every input
missing), PENDING placeholders and --final, MOCK watermarking, a dev dry run, hidden backup slides, speaker notes, the
showcase schema, the data-v2 decision with its pilot history, the distillation (D) and real-dev-shot rows, the concrete
examples (consulttrace.report.final_examples: schema checks and the six-word rule), the registered dev-only choice records,
the test-use wording, percentages near 100%, the layout checker and the talk's type rules (sizes, caption contrast, word
limit), the real_test-id guard, the paraphrased showcase statement, P1-P3 labels and scientific-notation thresholds. No real
result file is read and nothing is written to slides/ or visuals/."""
from __future__ import annotations

import json
import re

import pytest
from pptx import Presentation

from consulttrace.report import deck_lib as D
from consulttrace.report import final_deck as FD
from consulttrace.report import final_examples as E
from consulttrace.report import final_figures as F
from consulttrace.report import final_visuals as V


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
    assert r["main"] == len(FD.MAIN) and 16 <= r["main"] <= 20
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
    assert inp.label("lora_best").endswith("(two epochs)")            # final variant named in plain words, no code
    assert {e: [s for s, _ in v] for e, v in F.seed_points(inp).items()} == {"lora": ["13", "14", "15"],
                                                                            "bert": ["13", "14", "15"]}
    assert [r["system"] for r in F.latency_rows(inp)][:2] == ["bert", "lora"]
    c = FD.Ctx(inp, {}, FD.FinalDeck())
    assert FD.rq_answer(c)[0] == "Answer: training helps, but prompted LLMs stay ahead"
    assert FD.verdict(c.prim("P2")) == "not supported at the registered operating point"   # never "contradicted"
    assert FD.verdict(c.prim("P3")) == "not supported" and FD.verdict(c.prim("P1"), "P1") == "supported"
    rows, agree, total = FD._label_checks(c)
    assert (agree, total) == (9, 9) and rows[1][1] == (-0.1, "b_better")


def test_showcase_schema_checks():
    good = F._mock_showcase()
    assert FD.showcase_problems(good) == []
    assert "missing excerpt" in FD.showcase_problems({**good, "excerpt": ""})
    assert "excerpt longer than 25 words" in FD.showcase_problems({**good, "excerpt": "word " * 26})
    assert "a real_test statement may not be shown (D35)" in FD.showcase_problems({**good, "phase": "test"})
    assert FD.showcase_problems({**good, "phase": None, "note_id": "mts-1"})          # a real note must say dev (or syn)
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


def _slide_texts(prs, key: str) -> list[str]:
    """Every text of the slides a builder made (slide names are '<builder>#k')."""
    return [x for s in prs.slides if s.name.split("#")[0] == key for x in FD._texts(s)]


def test_data_v2_decision_and_pilot_history(mock_root, mock_build, tmp_path):
    inp = F.Inputs(mock_root)
    assert inp.v2_verdict() == {"result": "rejected", "met": 5, "of": 6, "failed": ["C5"], "pilots": 2}
    assert [(p["pilot"], p["met"], p["failed"], p["prompt"]) for p in inp.v2_pilots()] == [(1, 5, ["C5"], "mock_v1"),
                                                                                            (2, 5, ["C5"], "mock_v2")]
    prs = Presentation(str(mock_build["pptx"]))
    v2 = _slide_texts(prs, "s_v2")
    assert v2[0] == "Backup — Data v2: 5 of 6 criteria twice, realism missed → rejected"
    assert {"Pilot 1", "Pilot 2", "-0.010 ✗", "+0.010 ✗"} <= set(v2)          # C5 per pilot: the AUC drop, failed
    assert any(t.startswith("Rejected: v1 enters the freeze") for t in v2)
    cycles = _slide_texts(prs, "s_bk_cycles")
    assert "2 pilots: 5/6, realism missed → rejected" in cycles
    assert any(t.startswith("DEBUGGING") and "out-of-memory" in t for t in cycles)   # docs/run_log.md incidents
    main = _slide_texts(prs, "s_cycles")                                            # the merged main slide
    assert "data v2 → rejected" in main and "never trained" in main and "Test ΔF2 (exploratory)" in main
    pilot_only = {**json.loads((mock_root / F.REL["v2"]).read_text()), "decision": None}
    (tmp_path / F.REL["v2"]).parent.mkdir(parents=True)
    (tmp_path / F.REL["v2"]).write_text(json.dumps(pilot_only))
    assert F.Inputs(tmp_path).v2_verdict() is None                    # a provisional pilot check is not a decision


def test_distillation_and_real_example_rows(mock_root, mock_build):
    inp = F.Inputs(mock_root)
    names = [r.name for r in inp.main_rows()]
    assert "bert_D" in names and "lora_D" not in names                # D is a headline system; LoRA-D was not run
    c = FD.Ctx(inp, {}, FD.FinalDeck())
    assert FD.shot_finding(c)[0]["t"].startswith("Two real dev notes as examples: Llama-70B's F2 0.60 → 0.60 (ΔF2")
    prs = Presentation(str(mock_build["pptx"]))
    hyp = _slide_texts(prs, "s_hypotheses")
    for label, verdict in (("LLM labels on unlabelled real notes help (D)", "helped"),
                           ("Real worked examples help prompted Llama", "no detected gain")):
        i = hyp.index(label)
        assert hyp[i + 2] == verdict
    real = _slide_texts(prs, "s_bk_realdata")
    assert {"D: BERT + Llama-labelled consults − BERT", "D: LoRA + Llama-labelled consults − LoRA-Qwen",
            "Examples: Llama-70B, 2 real examples − Llama-70B"} <= set(real)
    assert "not run" in real and any("labelled 10.0% of 5,000 statements CRITICAL" in t for t in real)
    comparisons = _slide_texts(prs, "s_bk_comparisons")
    assert "BERT + Llama-labelled consults − Llama-70B" in comparisons and "not run (no predictions)" in comparisons


def test_dev_dry_run_deck_goes_to_build_never_slides(tmp_path):
    root = F.write_mock(tmp_path / "complete", marker=False)
    r = FD.build(root=root, analysis=F.REL["dry"], out=root / "dry.pptx")
    assert r["dry_run"] and not r["official"] and r["pending"] == []
    prs = Presentation(str(r["pptx"]))
    banner = "DEV DRY RUN · real dev, in-sample · not the final analysis"
    assert banner in _slide_texts(prs, "s_results_main")
    assert "on the 20 dev (dry run) notes" in _slide_texts(prs, "s_results_main")[0]
    with pytest.raises(SystemExit, match="DEV DRY RUN"):
        FD.build(root=root, analysis=F.REL["dry"], out=FD.ROOT / "slides" / "final" / "should_not_exist.pptx")
    with pytest.raises(SystemExit, match="--final"):
        FD.build(root=root, analysis=F.REL["dry"], out=root / "dry2.pptx", final=True)


def test_readme_figures_follow_the_deck_design(tmp_path, mock_root):
    d, _ = V.draw(mock_root)
    abstract, pipeline = ([" ".join(t.split()) for t in FD._texts(s)] for s in d.prs.slides)
    assert any(t.startswith("Result on the 60 real test notes (AI-panel labels):") for t in abstract)
    for want in ("1 · INPUT: A CONSULT NOTE", "2 · PROCESSING", "3 · MODEL", "4 · OUTPUT: ACTION ITEMS", "5 · USE"):
        assert want in abstract
    for want in ("Data v2 · EDA fix", "2 pilots: 5 of 6 criteria → rejected", "Label · 5 AI judges", "Teacher · Llama-3.3-70B",
                 "Freeze", "Test", "Stage 2", f"60 notes, {FD.TEST_USE_SHORT}"):
        assert want in pipeline
    every = " ".join(abstract + pipeline)
    assert FD.TEST_USE in every and "test once" not in every.lower() and "evaluated once" not in every.lower()
    with pytest.raises(SystemExit, match="MOCK"):
        V.build(mock_root, out_dir=V.VIS)
    root = F.write_mock(tmp_path / "dry_only", marker=False)
    fa = json.loads((root / F.REL["final"]).read_text())
    (root / F.REL["final"]).unlink()                                  # only a dev dry run exists: no result number
    (root / F.REL["dry"]).write_text(json.dumps({**fa, "mode": "dev_dry_run"}))
    d, c = V.draw(root)
    assert c.fa is None and V.headline(c) is None
    assert any(" ".join(t.split()).startswith("Research question:") for t in FD._texts(d.prs.slides[0]))


def test_memory_incidents_from_the_run_log(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / FD.RUN_LOG).write_text(
        "# Run log\n\n## Final milestone (2026-12-17 onward): failures\n\n| Time | Run | What happened | Effect | Recovery |\n"
        "|---|---|---|---|---|\n| 2026-12-17, 11:36 | Scoring (`x`) | grew to 9 GB: memory cache | stopped | cache capped (4 GB); re-run |\n"
        "| 2026-12-17, 12:00 | Training | a typo | none | fixed |\n\n## Later\n| 2026-12-18 | Other | memory | - | - |\n",
        encoding="utf-8")
    inc = FD.memory_incidents(tmp_path)
    assert [(x["run"], FD._clause(x["what"], ":"), FD._clause(x["recovery"])) for x in inc] == \
        [("Scoring (`x`)", "grew to 9 GB", "cache capped")]


def test_examples_slide_from_the_example_files(mock_root, mock_build, tmp_path):
    inp = F.Inputs(mock_root)
    assert FD.examples_problems(inp["ex_syn"], inp["ex_dev"]) == []
    prs = Presentation(str(mock_build["pptx"]))
    ex = _slide_texts(prs, "s_examples")
    assert ex[0] == "Input → output: both final models flag the in-hospital plan"     # the look-alike both models flag
    assert {"final BERT", "final LoRA", "REAL DEV NOTE · PARAPHRASED · MTSAMPLES.COM"} <= set(ex)   # no variant codes
    assert not any("“" in t for t in ex[1:])                        # paraphrases are not quoted as if verbatim
    assert FD.NUM["s_results_main"] < FD.NUM["s_examples"] < FD.NUM["s_cycles"]      # results, then examples, then cycles
    assert (f"Exploratory · causes from dev errors (cases: slide {FD.NUM['s_examples']}); test errors only counted · "
            "mechanisms are hypotheses") in _slide_texts(prs, "s_interpret")
    full = _slide_texts(prs, "s_bk_examples")
    assert "mock-0002#9\x0bHPI" in full and any(t.startswith("Contrast: mock-0002#20") for t in full)   # \x0b: line break
    dev = inp["ex_dev"]
    bad = {**dev, "cases": [{**dev["cases"][0], "phase": "real_test"}]}
    assert "only real_dev cases may be shown (D35: no real_test statement or id)" in FD.examples_problems(inp["ex_syn"], bad)
    leak = {**dev, "cases": [{**dev["cases"][0], "text": "the note's own words"}]}
    assert "a real case carries note text (paraphrase only)" in FD.examples_problems(inp["ex_syn"], leak)
    r = FD.build(root=tmp_path, out=tmp_path / "deck.pptx")                       # no example file: a visible placeholder
    assert any("concrete examples" in x for x in r["pending"])


def test_paraphrase_check_counts_shared_consecutive_words():
    note = ["We plan to raise the bed head and begin a chlorhexidine rinse to prevent pneumonia."]   # a made-up sentence
    assert E.longest_shared_span("Bed head up; begin a chlorhexidine rinse.", note[0]) == 4
    assert E.longest_shared_span("raise the bed head and begin, please", note[0]) == 6
    assert E.paraphrase_problems({"statement_id": "x#1", "paraphrase": "Raise the bed head and begin now."}, note) == [
        "x#1: its paraphrase repeats 6 consecutive words of the note"]
    assert E.paraphrase_problems({"statement_id": "x#1", "paraphrase": "Bed head up; chlorhexidine started."}, note) == []
    for case in E.DEV_CASES:                                                       # the authors' cases: dev ids, a cause each
        assert case["statement_id"].startswith("mts-") and case["error"] in ("false_alarm", "miss") and case["cause"]


def test_registered_choice_records_fill_the_choices_before_the_final_analysis(tmp_path):
    (tmp_path / "results" / "final").mkdir(parents=True)
    (tmp_path / F.REL["variant_record"]).write_text(json.dumps({"choices": {"bert_best": "bert_T1", "lora_best": "lora"},
        "details": {"bert_best": {"chosen": "bert_T1", "candidates": {"bert": {}, "bert_T1": {}}},
                    "lora_best": {"chosen": "lora", "candidates": {"lora": {}}}}}))
    (tmp_path / F.REL["p3_record"]).write_text(json.dumps({"chosen": "lora", "candidates": {"lora": {}, "bert": {}}}))
    inp = F.Inputs(tmp_path)
    assert inp.fa is None and inp.chosen_variant("bert_best") == "bert_T1" and inp.p3_choice()["chosen"] == "lora"
    c = FD.Ctx(inp, {}, FD.FinalDeck())
    assert FD.variant_tags(c) == "BERT: label smoothing; LoRA: v1"
    assert FD.variant_names(c) == "BERT, label smoothing; LoRA v1"
    r = FD.build(root=tmp_path, out=tmp_path / "deck.pptx")
    assert not any("variant choice" in x for x in r["pending"])                    # the record fills it; the rest stays pending
    cycles = _slide_texts(Presentation(str(r["pptx"])), "s_bk_cycles")
    assert "dev PR-AUC → BERT, label smoothing; LoRA v1" in cycles and "P3 registered, on LoRA (dev PR-AUC)" in cycles


def test_percentages_near_100_keep_a_decimal_and_panel_notation(mock_root, mock_build):
    assert [F.pct_label(x) for x in (1253 / 1256, 0.9785, 0.5, 1.0, 0.0)] == ["99.8%", "97.9%", "50%", "100%", "0%"]
    assert F.pct_label(0.99996) == "99.996%" and FD.pc(0.999) == "99.9%"
    rows = _slide_texts(Presentation(str(mock_build["pptx"])), "s_bk_panel")
    i = rows.index("Final label ≠ round-0 majority (of which CRITICAL ↔ not)")
    assert rows[i + 1:i + 4] == ["50 (20)", "60 (24)", "150 (60)"]                  # changed_by_deliberation (binary_changed)
    j = rows.index("… won by a round-0 minority / by a label absent in round 0")
    assert rows[j + 1] == "40 / 0"


def test_stage2_contribution_names_the_best_detector(mock_root):
    c = FD.Ctx(F.Inputs(mock_root), {}, FD.FinalDeck())
    best = FD.stage2_best(c)
    assert (best["detector"], best["setting"]) == ("lexical", "oracle")           # ties on recall: fewer false alarms first
    assert FD.stage2_name(c, best) == "Lexical match (token-set ratio)"
    assert FD.stage2_name(c, {**best, "detector": "llm"}) == "LLM judge"            # the mock repo names no model size


def test_interpretation_shows_s_and_d_from_the_analysis(mock_root):
    c = FD.Ctx(F.Inputs(mock_root), {}, FD.FinalDeck())
    assert FD.real_training_finding(c) == [{"t": "In training (ΔF2): S BERT +0.10, LoRA +0.10; D +0.10 vs BERT v1: helped."}]


def test_answer_without_a_significant_trained_win_is_worded_as_registered(tmp_path):
    """No trained-vs-prompted comparison significant and P1 n.s.: never 'beat'; exploratory support labelled as such."""
    root = F.write_mock(tmp_path / "ns", marker=False)
    fa = json.loads((root / F.REL["final"]).read_text())
    prompted = {n for n, s in fa["systems"].items() if s.get("kind") == "pred_only"}
    for r in fa["secondary"]:
        if r.get("available") and (r["a"] in prompted) != (r["b"] in prompted):
            r["direction"] = "no_significant_difference"
    fa["primary"][0]["decision"] = "no_significant_difference"
    (root / F.REL["final"]).write_text(json.dumps(fa))
    c = FD.Ctx(F.Inputs(root), {}, FD.FinalDeck())
    assert FD.rq_answer(c)[0] == "Answer: no trained model was significantly better on F2"
    line = "".join(r["t"] for r in V.headline(c))
    assert "no model trained on our synthetic notes was significantly better than a prompted LLM on F2" in line
    assert "Exploratory: training made the small Qwen more precise." in line and "beat" not in line


def test_lookalike_slide_carries_the_training_set_composition_and_a_labelled_hypothesis(tmp_path):
    root = F.write_mock(tmp_path / "p3", marker=False)
    log = json.loads((root / F.EXPLOG_DIR / "qwen2.5-1.5b_lora.json").read_text())
    (root / F.EXPLOG_DIR / "qwen2.5-1.5b_lora.json").write_text(json.dumps({**log, "n_pos": 3000}))
    (root / F.EXPLOG_DIR / "lora_Lwith_v1_s13.json").write_text(json.dumps({"train_set": {
        "lookalikes": 3600, "examples": {"n": 8000, "n_pos": 3000, "n_planted_lookalike": 3600}}}))
    c = FD.Ctx(F.Inputs(root), {}, FD.FinalDeck())
    assert FD.p3_composition(c) == {"with": (3600, 5000), "n": 8000, "v1": (3600, 12000)}
    texts = _slide_texts(Presentation(str(FD.build(root=root, out=root / "deck.pptx")["pptx"])), "s_lookalikes")
    assert any("72% of the with-arm's negatives are look-alikes; v1 LoRA has 30%" in t for t in texts)
    assert "SAME NUMBER OF FLAGS (REAL DEV, POST HOC)" in texts                   # the matched-flag check, not a mechanism
    assert not any("distrust" in t or "scored like" in t or "tied" in t for t in texts)


def test_talk_rules_on_the_main_slides(mock_build):
    """The main slides follow the lecturers' rules (body >= 18 pt, table cells >= 14 pt, captions >= 12 pt in #4A5568 or
    darker, <= 70 words, P1-P3 instead of stars) and the backups stay hidden; the checker fires on a breach."""
    prs = Presentation(str(mock_build["pptx"]))
    main = [s for s in prs.slides if s._element.get("show") != "0"]
    assert len(main) == len(FD.MAIN) and FD.style_warnings(prs) == []
    assert all(FD.slide_words(s) <= FD.MAX_WORDS for s in main)
    assert not any("★" in t for s in prs.slides for t in FD._texts(s))
    d = FD.FinalDeck(talk=True)
    s = d.content_slide("Title")
    d.body(s, 1, 2, 6, 1, "word " * 80, size=12)
    d.text(s, 1, 4, 6, 0.4, "a grey caption", size=10, color=D.GREY, role="caption")
    warns = FD.layout_warnings(d.prs)
    assert any(w.endswith(f"words (> {FD.MAX_WORDS})") for w in warns) and any("12 pt body" in w for w in warns)
    assert any("10 pt caption" in w for w in warns) and any("low-contrast grey caption" in w for w in warns)


def test_real_test_ids_are_refused_and_thresholds_use_scientific_notation(tmp_path):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / FD.TEST_META).write_text('{"id": "mts-11", "split": "real_test"}\n{"id": "mts-12", "split": "real_dev"}\n')
    d = FD.FinalDeck(talk=True)
    s = d.content_slide("Title")
    d.body(s, 1, 2, 6, 1, "dev case mts-12#4 and test statement mts-11#7")
    assert FD.shown_test_ids(d.prs, FD.real_test_ids(tmp_path)) == ["slide 1: a real_test id is shown (mts-11#7)"]
    assert [FD.thr(x) for x in (0.0001292, 0.000352, 0.338143, 0.05891, None)] == ["1.3e-4", "3.5e-4", "0.338", "0.059", "—"]


def test_showcase_paraphrase_is_never_quoted_as_verbatim():
    good = {**F._mock_showcase(), "note_id": "mts-1", "phase": "dev", "excerpt": "Keep up the physical and occupational therapy."}
    assert any("paraphrase" in p for p in FD.showcase_problems(good))          # six words of a real note: not verbatim
    para = {**good, "excerpt_kind": "paraphrase (publication rule)", "credit": "MTSamples.com (real note)"}
    assert FD.showcase_problems(para) == []
    runs = FD.excerpt_runs(para)
    assert "“" not in "".join(r["t"] for r in runs) and runs[-1]["t"].strip() == "(paraphrase; MTSamples.com)"


def test_open_weight_check_and_registration_days_are_read_from_their_files(tmp_path):
    root = F.write_mock(tmp_path / "r2", marker=False)
    ow = {"vs_claude_final": {"kappa_binary": 0.674, "kappa_6way": 0.536,
                              "critical": {"reference_critical": 39, "panel_critical": 37, "tp": 26, "fp": 11, "fn": 13},
                              "confusion": {"labels": list(F.TYPES),
                                            "matrix": [[26, 4, 0, 2, 7, 0], [0, 232, 0, 0, 1, 3], [0, 3, 2, 1, 1, 5],
                                                       [0, 21, 0, 13, 6, 13], [11, 0, 0, 0, 64, 4], [0, 250, 2, 10, 8, 567]]},
                              "bootstrap_95": {"kappa_binary": {"lo": 0.401, "hi": 0.820}}},
          "round0_agreement": {"open_weight": {"fleiss_kappa_binary": 0.864},
                               "claude_same_statements": {"fleiss_kappa_binary": 0.981}},
          "silver": {"claude_final": {"kappa_binary": 0.959}, "open_weight_panel": {"kappa_binary": 0.676}},
          "model": {"repo": "mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit"}}
    (root / FD.OPEN_WEIGHT).write_text(json.dumps(ow))
    (root / "logs").mkdir(exist_ok=True)
    (root / FD.PREREG_LOG).write_text("2026-11-28 21:50:46 IST D25 sensitivity block added\n"
                                      "2026-11-29 05:52:58 IST final_analysis_amendment_1 added (x)\n"
                                      "2026-12-04 10:03:13 IST files for the first push (primary_comparisons.yaml)\n"
                                      "2026-12-17 10:59:00 IST amendment 2 registered (D37)\n")
    c = FD.Ctx(F.Inputs(root), {}, FD.FinalDeck())
    x = FD.open_weight(c)
    assert (x["boundary"], x["n_dis"], x["both"], x["model"]) == (18, 24, 26, "Mistral-Small-3.2-24B")  # the boundary count
    assert "an open-weight panel agrees only moderately (binary κ 0.67)" in FD.conclusion_caveat(c)
    assert FD.registration_days(c) == "28–29 Nov"                   # P1-P3 registered after the midterm, not on 17 Dec
    assert [w for _, w, _ in FD.timeline(c)][:2] == ["P1–P3 registered", "protocol v2.1"]
