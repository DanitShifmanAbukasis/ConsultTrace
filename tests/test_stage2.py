"""Stage 2 (exploratory omission detection): dataset filtering, recommendation units, dev-only thresholds, end-to-end
propagation, metrics and the LLM-judge plumbing — on toy data (no model, no GPU, no file writes).

Run:  cd ConsultTrace_final && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_stage2.py
"""
from __future__ import annotations

import numpy as np
import pytest

from consulttrace.stage2 import data as D
from consulttrace.stage2 import llm_judge as J
from consulttrace.stage2 import matcher as Mt
from consulttrace.stage2 import metrics as M
from consulttrace.stage2 import run as R


def _row(letter_id, note_id, variant, split, items, text="Dear Dr. X, letter text."):
    """items: (item_id, status, check_pass)."""
    its = [{"item_id": i, "status": s, "check_pass": c, "entity": "drug", "type": "MED_START", "item_sentence": i}
           for i, s, c in items]
    return {"letter_id": letter_id, "note_id": note_id, "variant": variant, "split": split, "writer": "w", "letter": text,
            "items": its, "valid": all(c for _, _, c in items)}


def _st(note_id, idx, text, binary=0, item_id=None, type_="OTHER", split="dev"):
    return {"statement_id": f"{note_id}#{idx}", "note_id": note_id, "split": split, "section": "", "text": text,
            "binary": binary, "type": "CRITICAL" if binary else type_, "item_id": item_id, "planted": item_id is not None}


NOTE = "syn-toy-00001"
STATEMENTS = [
    _st(NOTE, 0, "Toy Consultation"),
    _st(NOTE, 1, "History of hypertension on amlodipine.", item_id="d1", type_="HISTORY"),
    _st(NOTE, 2, "Start apixaban 5 mg twice daily.", 1, "c1"),
    _st(NOTE, 3, "Repeat echocardiogram in 3 months.", 1, "c2"),
    _st(NOTE, 4, "Repeat  echocardiogram in 3 months.", 1, "c2"),       # second copy of the same item
    _st(NOTE, 5, "Continue telemetry while inpatient.", type_="INPATIENT_PLAN"),
]


def _letter(variant="omission", omitted=("c2",), split="dev", note=NOTE, lid=None):
    return D.Letter(letter_id=lid or f"{note}-{variant}", note_id=note, variant=variant, split=split, writer="w",
                    text="Dear Dr. X,", status={i: "OMITTED" if i in omitted else "PRESERVED" for i in ("c1", "c2")})


# ---------------------------------------------------------------- dataset
def test_filter_keeps_only_letters_whose_every_pair_passes_the_check():
    rows = [_row("a-complete", "a", "complete", "dev", [("c1", "PRESERVED", True), ("c2", "PRESERVED", True)]),
            _row("a-omission", "a", "omission", "dev", [("c1", "PRESERVED", True), ("c2", "OMITTED", False)]),
            _row("b-omission", "b", "omission", "test_id", [("c1", "OMITTED", True), ("c2", "PRESERVED", True)])]
    kept, counts = D.filter_letters(rows)
    assert [lt.letter_id for lt in kept] == ["a-complete", "b-omission"]
    assert counts["letters_failing_check"] == 1 and counts["pairs_failing_check"] == 1
    assert counts["kept"] == {"letters": 2, "notes": 2, "pairs": 4, "omitted_pairs": 1, "preserved_pairs": 3,
                              "letters_complete": 1, "letters_omission": 1}
    assert counts["notes_with_both_variants_kept"] == 0 and counts["notes_with_one_variant_kept"] == 2
    assert counts["kept_by_split"]["test_id"]["omitted_pairs"] == 1
    rows[1]["valid"] = True  # stored flag contradicting the per-item checks
    with pytest.raises(ValueError):
        D.filter_letters(rows)


def test_subsets_separate_test_splits_from_dev_and_train():
    assert all(D.in_subset(s, "test") for s in ("test_id", "test_ood_generator", "test_ood_specialty"))
    assert not D.in_subset("dev", "test") and not D.in_subset("train", "test")
    assert D.in_subset("train", "dev_train") and D.in_subset("dev", "dev_train") and D.in_subset("train", "all")


# ---------------------------------------------------------------- pairs / units
def test_gold_units_one_per_item_in_note_order():
    units = D.gold_units(_letter(), STATEMENTS)
    assert [u.unit_id for u in units] == ["c1", "c2"]
    assert units[1].statement_ids == [f"{NOTE}#3", f"{NOTE}#4"] and units[1].items == ["c2"]
    assert units[0].text == "Start apixaban 5 mg twice daily."
    bad = _letter()
    bad.status.pop("c2")  # a gold-critical statement whose item has no letter label
    with pytest.raises(ValueError):
        D.gold_units(bad, STATEMENTS)


def test_predicted_units_merge_duplicates_and_keep_stage1_false_positives():
    preds = {f"{NOTE}#{i}": p for i, p in enumerate([0, 0, 1, 1, 1, 1])}
    units = D.predicted_units(STATEMENTS, preds)
    assert [(u.unit_id, u.items) for u in units] == [("s2", ["c1"]), ("s3", ["c2"]), ("s5", [])]
    assert units[1].statement_ids == [f"{NOTE}#3", f"{NOTE}#4"]  # whitespace-normalised duplicate merged
    assert D.predicted_units(STATEMENTS, {"other-note#0": 1}) is None  # note without Stage-1 predictions (train)


def test_load_predictions_refuses_non_synthetic_splits():
    with pytest.raises(ValueError):
        D.load_predictions("bioclinicalbert", ("real_dev",))


# ---------------------------------------------------------------- thresholds
def test_select_threshold_max_f2_and_ties_go_to_fewer_flags():
    t = Mt.select_threshold([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
    assert t["threshold"] == pytest.approx(0.5) and t["recall"] == 1 and t["precision"] == 1
    # flag only the lowest (tp 1, fn 1) and flag everything (tp 2, fp 8) both give F2 = 5/9: the lower threshold wins
    scores = [0.0] + [0.1 * k for k in range(1, 9)] + [0.95]
    t = Mt.select_threshold(scores, [1] + [0] * 8 + [1])
    assert t["f2"] == pytest.approx(5 / 9) and t["threshold"] == pytest.approx(0.05)


def test_thresholds_are_chosen_on_dev_letters_only():
    letters = {"d1": _letter(lid="d1", split="dev"), "d2": _letter("complete", (), "dev", lid="d2"),
               "t1": _letter(lid="t1", split="test_id")}
    oracle = {lid: D.gold_units(lt, STATEMENTS) for lid, lt in letters.items()}

    def scores(test_scores):
        s = {"d1": [0.9, 0.2], "d2": [0.9, 0.8], "t1": test_scores}  # per unit (c1, c2)
        return {lid: [{"lexical": v, "embedding": v} for v in vs] for lid, vs in s.items()}

    a = R.choose_thresholds(letters, oracle, scores([0.9, 0.95]), {"dev"})
    b = R.choose_thresholds(letters, oracle, scores([0.1, 0.05]), {"dev"})
    assert a["lexical"]["threshold"] == b["lexical"]["threshold"] == pytest.approx(0.5)
    assert a["lexical"]["n_units"] == 4 and a["lexical"]["chosen_on_splits"] == ["dev"]


# ---------------------------------------------------------------- end-to-end propagation and metrics
def test_end_to_end_omission_counts_only_if_predicted_and_flagged():
    lt = D.Letter("x-omission", "x", "omission", "test_id", "w", "", {"c1": "PRESERVED", "c2": "OMITTED", "c3": "OMITTED"})
    units = [D.Unit("s2", "a", ["x#2"], ["c1"]), D.Unit("s5", "b", ["x#5"], []), D.Unit("s7", "c", ["x#7"], ["c2"])]
    r = M.score_letter(lt, units, [True, True, True])  # c3 was not predicted CRITICAL by Stage 1
    assert (r["tp"], r["fn"], r["fp"], r["fp_preserved"], r["fp_stage1"]) == (1, 1, 2, 1, 1)
    assert r["n_omitted"] == 2 and r["n_omitted_covered"] == 1 and r["missed"] == ["c3"]
    r = M.score_letter(lt, units, [False, False, False])
    assert (r["tp"], r["fn"], r["fp"]) == (0, 2, 0)
    s = M.summarize([M.score_letter(lt, units, [True, True, True])], n_boot=0)
    assert s["recall"] == 0.5 and s["stage1_coverage"] == 0.5 and s["recall_given_stage1"] == 1.0  # oracle denominator


def test_summary_metrics_and_false_alarms_per_letter():
    comp = D.Letter("n1-complete", "n1", "complete", "dev", "w", "", {"c1": "PRESERVED", "c2": "PRESERVED"})
    om = D.Letter("n1-omission", "n1", "omission", "dev", "w", "", {"c1": "PRESERVED", "c2": "OMITTED"})
    om2 = D.Letter("n2-omission", "n2", "omission", "dev", "w", "", {"c1": "OMITTED", "c2": "PRESERVED"})
    u = [D.Unit("c1", "a", [], ["c1"]), D.Unit("c2", "b", [], ["c2"])]
    rows = [M.score_letter(comp, u, [True, False]), M.score_letter(om, u, [False, True]),
            M.score_letter(om2, u, [False, False])]
    s = M.summarize(rows, n_boot=0)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["recall"] == 0.5 and s["precision"] == 0.5 and s["f1"] == pytest.approx(0.5) and s["f2"] == pytest.approx(0.5)
    assert s["fa_per_letter"] == pytest.approx(1 / 3) and s["fa_per_complete_letter"] == 1.0
    assert s["fa_rate_preserved_units"] == pytest.approx(1 / 4)
    assert s["complete_letters_no_flag_rate"] == 0.0 and s["omission_letters_all_caught_rate"] == 0.5
    assert s["n_notes"] == 2 and "ci95" not in s


def test_bootstrap_resamples_notes_and_is_seeded():
    lt = lambda n, v: D.Letter(f"{n}-{v}", n, v, "dev", "w", "", {"c1": "OMITTED"})  # noqa: E731
    u = [D.Unit("c1", "a", [], ["c1"])]
    rows = [M.score_letter(lt("A", v), u, [True]) for v in ("x", "y")] + \
           [M.score_letter(lt("B", v), u, [False]) for v in ("x", "y")]
    notes = ["A", "B"]
    idx = np.random.default_rng(0).integers(0, 2, size=(500, 2))
    rec = M._boot_stats(M._note_matrix(rows, notes), idx)["recall"]
    assert set(np.unique(rec)) <= {0.0, 0.5, 1.0}  # whole notes move: never 0.25 / 0.75
    a, b = M.summarize(rows, 200, seed=3), M.summarize(rows, 200, seed=3)
    assert a["ci95"] == b["ci95"] and a["recall"] == 0.5
    d = M.paired_delta(rows, rows, "recall", 200, 0)
    assert d["delta"] == 0 and d["ci95"] == [0.0, 0.0]


# ---------------------------------------------------------------- matcher text handling
def test_letter_sentences_drop_headers_markdown_and_short_fragments():
    letter = "Dear Dr. X,\n\n**Diagnoses:**\n- Cirrhosis\n\n**Follow-up:**\n1. **Imaging:** Repeat liver ultrasound in 6 months.\n"
    sents = Mt.letter_sentences(letter, min_tokens=4)
    assert sents == ["Imaging: Repeat liver ultrasound in 6 months."]
    assert Mt.lexical_similarities("Repeat liver ultrasound in 6 months.", sents)[0] > 0.9


# ---------------------------------------------------------------- LLM judge plumbing
def test_parse_answer_formats_and_missing_entries():
    assert J.parse_answer('```json\n{"1": "PRESERVED", "2": "omitted"}\n```', 2) == {1: "PRESERVED", 2: "OMITTED"}
    assert J.parse_answer('{"R1": "Preserved", "3": "OMITTED"}', 3) == {1: "PRESERVED", 2: None, 3: "OMITTED"}
    assert J.parse_answer("1: OMITTED\n2 - PRESERVED", 2) == {1: "OMITTED", 2: "PRESERVED"}
    assert J.parse_answer("I cannot tell.", 2) == {1: None, 2: None}


def test_plan_jobs_dedupes_identical_prompts_and_resume_recomputes_whole_batches():
    a, b = _letter(lid="A"), _letter("complete", (), lid="B")
    a.text, b.text = "Letter A: start apixaban 5 mg twice daily.", "Letter B: start apixaban; echo in 3 months."
    letters = {"A": a, "B": b}
    gold = {lid: D.gold_units(lt, STATEMENTS) for lid, lt in letters.items()}
    e2e = {"A": gold["A"], "B": gold["B"] + [D.Unit("s5", "Continue telemetry while inpatient.", [f"{NOTE}#5"], [])]}
    cfg = {"repo": "toy/model", "revision": "abc", "batch_size": 2}
    jobs, keymap = J.plan_jobs(letters, {"oracle": gold, "e2e:x": e2e}, ["oracle", "e2e:x"], cfg)
    assert len(jobs) == 3 and keymap[("oracle", "A")] == keymap[("e2e:x", "A")] != keymap[("oracle", "B")]
    again, _ = J.plan_jobs(letters, {"oracle": gold, "e2e:x": e2e}, ["oracle", "e2e:x"], cfg)
    assert [j["key"] for j in again] == [j["key"] for j in jobs]  # deterministic order
    batches = J.make_batches(jobs, 2)
    assert J.pending_batches(batches, set()) == [0, 1]
    assert J.pending_batches(batches, {j["key"] for j in jobs}) == []
    assert J.pending_batches(batches, {jobs[0]["key"], jobs[2]["key"]}) == [0]  # batch 0 is recomputed whole
    cache = {keymap[("oracle", "A")]: {"response": '{"1": "PRESERVED", "2": "OMITTED"}'},
             keymap[("e2e:x", "B")]: {"response": '{"1": "PRESERVED", "2": "PRESERVED"}'}}
    flags, unanswered, missing = J.decisions(cache, keymap, "e2e:x", e2e)
    assert flags["A"] == [False, True] and flags["B"] == [False, False, False] and unanswered["B"] == 1
    assert J.decisions(cache, keymap, "oracle", gold)[2] == ["B"]
    assert J.prompt_sha256("omission_judge_v1") != J.prompt_sha256() and J.CURRENT == "omission_judge_v2"
