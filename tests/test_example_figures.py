"""The README's concrete-example figures (consulttrace.report.example_figures): number formats, the publication rule for
real-note excerpts (no run of six words of the note, across neighbouring excerpts too), the real_test check, the BERT input
format, and the figures drawn in memory from the committed files (nothing is written; the real-note figure is skipped
without the git-ignored MTSamples text)."""
from __future__ import annotations

import json

import pytest

from consulttrace.report import example_figures as X
from consulttrace.report import final_examples as E


def test_scores_and_thresholds_below_001_use_scientific_notation():
    assert X.fmt_thr(0.338143) == "0.338" and X.fmt_thr(0.05891) == "0.0589"
    assert X.fmt_thr(0.0001291952818670931) == "1.3 × 10⁻⁴"
    assert X.fmt_p(0.99522) == "0.995" and X.fmt_p(0.999958) == "0.99996"   # never rounded up to 1.000
    assert X.fmt_p(0.000269) == "2.7 × 10⁻⁴"


def test_excerpts_never_show_six_consecutive_words_of_the_note():
    U = X.Unit
    units = [U(0, "HISTORY OF PRESENT ILLNESS:", True), U(1, "The patient is a 79-year-old man with anemia.", False),
             U(2, "His creatinine was 1.", False), U(3, "My impression at this moment is anemia of renal disease.", False),
             U(4, "PLAN:", True), U(5, "Follow up in clinic.", False), U(6, "Repeat CBC in one week at the office.", False)]
    shown = X.excerpts(units)
    assert E.longest_shared_span(" ".join(shown), " ".join(u.text for u in units)) <= X.MAX_RUN
    assert all(len(E.tokens(s)) <= X.MAX_RUN for s in shown)
    assert shown[0] == units[0].text and shown[4] == units[4].text            # headers in full
    assert shown[2] == "His creatinine was…"   # short, but whole it would run on into the next statement
    assert X.excerpts([U(0, "PLAN:", True), U(1, "Stop aspirin.", False)]) == ["PLAN:", "Stop aspirin."]


def test_excerpts_of_a_whole_segmented_note_keep_the_rule():
    from consulttrace.segment import segment_note
    note = next(n for n in X._lines_with(X.ROOT / X.NOTES, f'"{X.SYN_NOTE}"') if n["note_id"] == X.SYN_NOTE)["note"]
    units = [X.Unit(s.idx, s.text, s.is_header, s.section) for s in segment_note(note)]
    shown = X.excerpts(units)
    assert len(shown) == len(units)
    assert E.longest_shared_span(" ".join(shown), note) <= X.MAX_RUN


def test_real_test_notes_are_detected_and_refused():
    splits = {"mts-0001": "real_test", "mts-0002": "real_dev"}
    assert X.named_test_notes(["a case of mts-0001#5"], splits) == ["mts-0001"]
    assert X.named_test_notes(["mts-00011 and mts-0002#7"], splits) == []
    X.check_real_dev("mts-0002", splits)
    with pytest.raises(SystemExit):
        X.check_real_dev("mts-0001", splits)


def test_bert_input_is_the_classifier_input():
    torch_free = {"section": "ASSESSMENT AND PLAN", "text": "Stop aspirin.", "prev_text": "Before.", "next_text": "After."}
    assert X.bert_input(torch_free) == ("assessment and plan | Stop aspirin.", "Before. [...] After.")
    pytest.importorskip("torch")
    from consulttrace.models.bert_classifier import StmtDS
    item = StmtDS([{**torch_free, "binary": 1}])[0]
    assert (item["a"], item["b"]) == X.bert_input(torch_free)


def test_export_visuals_no_longer_writes_the_example_figures():
    from consulttrace.report import export_visuals
    assert not {f for want in export_visuals.WANT.values() for f in want.values()} & set(X.FILES.values())


def _check_page(cv) -> str:
    sizes = [t.get_fontsize() for t in cv.ax.texts]
    assert sizes and min(sizes) >= X.MIN_PT
    text = "\n".join(cv.strings)
    assert "midterm" not in text.lower() and "re-check" not in text
    assert X.named_test_notes(cv.strings, X.real_splits(X.ROOT)) == []
    return text


def test_synthetic_figure_from_the_committed_files():
    cv = X.fig_synthetic(X.ROOT)
    try:
        text = _check_page(cv)
        assert "One drug, four labels" in text and X.SYN_NOTE in text
        for r in X.statements(X.ROOT, X.SYN_NOTE):
            if r.get("item_id"):
                assert " ".join(r["text"].split()) in " ".join(text.split())   # every planted sentence in full
    finally:
        cv.close()


def test_input_output_figure_shows_the_final_systems_and_the_paraphrase_only():
    syn = json.loads((X.ROOT / X.EX_SYN).read_text(encoding="utf-8"))
    dev = json.loads((X.ROOT / X.EX_DEV).read_text(encoding="utf-8"))
    cv = X.fig_input_output(X.ROOT)
    try:
        text = " ".join(_check_page(cv).split())
        for role, s in syn["systems"].items():
            assert f"flag if ≥ {X.fmt_thr(s['threshold_real_dev'])}" in text
        case = next(c for c in dev["cases"] if c.get("main"))
        assert case["paraphrase"] in text and "MTSamples.com" in text
        assert X.fmt_p(case["decisions"]["bert_best"]["score"]) in text
    finally:
        cv.close()


def test_real_note_figure_keeps_the_publication_rule():
    cv = X.fig_real(X.ROOT)   # raises SystemExit if an excerpt repeats six words of the note
    if cv is None:
        pytest.skip("the real_dev MTSamples text (data/real/real80.jsonl, git-ignored) is not available")
    try:
        text = _check_page(cv)
        assert "MTSamples.com" in text and X.REAL_NOTE in text
    finally:
        cv.close()
