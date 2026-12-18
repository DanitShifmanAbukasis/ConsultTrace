"""The generated README blocks (consulttrace.report.final_readme): marker parsing and replacement, the "pending" fallback
when a result file is missing, the DEV DRY RUN labelling of a dry-run analysis, numbers copied from the analysis file
unchanged, and the --check exit codes. Every input is a small in-memory fixture: no repository file is read and no file is
written (the CLI's read/write helpers are replaced by a dictionary)."""
from __future__ import annotations

import copy

import pytest

from consulttrace.report import final_readme as FR


# ------------------------------------------------------------------------------------------------------------ fixtures
def _m(f2, recall, precision, fpn, fp=20, fn=2, crit=10):
    return {"f2": f2, "recall": recall, "precision": precision, "fp_per_note": fpn, "fp": fp, "fn": fn, "n_critical": crit,
            "ci95": {"f2": [f2 - 0.1, f2 + 0.1], "recall": [recall - 0.1, recall + 0.05]},
            "fp_by_type": {"INPATIENT_PLAN": {"fp": 12, "n": 30}, "OTHER": {"fp": 5, "n": 50}, "HISTORY": {"fp": 2, "n": 15},
                           "DONE_INPATIENT": {"fp": 1, "n": 4}, "RULED_OUT": {"fp": 0, "n": 1}},
            "recall_by_subtype": {"MED_START": {"tp": 4, "n": 5}}, "n_notes_complete": 3, "n_notes_with_critical": 5}


def _sys(kind, label, dirs, m, pr_auc=None, syn_f2=None, available=True, reason=None):
    if not available:
        return {"label": label, "kind": kind, "prediction_dirs": dirs, "available": False, "reason": reason,
                "excluded_dev_notes": [], "metrics": {}}
    ops = {"answers": m} if kind == "pred_only" else {"real_dev_threshold": m, "synthetic_dev_threshold": _m(syn_f2, 0.5, 0.5, 1.0)}
    return {"label": label, "kind": kind, "prediction_dirs": dirs, "available": True, "reason": None,
            "excluded_dev_notes": [],
            "metrics": {"real_dev": {"n_notes": 20, "n_statements": 100, "n_critical": 10, "pr_auc": pr_auc, "operating_points": ops}}}


def _cmp(fa, fb, d, lo, hi):
    return {"n_notes": 20, "n_statements": 100, "n_critical": 10, "a": {"f2": fa}, "b": {"f2": fb},
            "delta": {k: {"value": d, "ci95": [lo, hi], "ci_primary": [lo - 0.01, hi + 0.01]} for k in ("f2", "recall", "precision")}}


def analysis(mode="dev_dry_run") -> dict:
    split = "real_dev" if mode == "dev_dry_run" else "real_test"
    fa = {
        "mode": mode, "evaluation_split": "real_dev", "created": "2026-01-01T00:00:00+02:00",
        "settings": {"primary_level": 1 - 0.05 / 3},
        "inputs": {"labels": {"dev": {"set": "panel_dev", "splits": {"real_dev": {"n_notes": 20, "n_statements": 100,
                                                                                    "n_critical": 10}}}}},
        "systems": {
            "lora": _sys("ensemble", "LoRA ensemble", ["l13", "l14", "l15"], _m(0.6134, 0.8, 0.3, 3.0), 0.55, 0.52),
            "lora_twin": _sys("scored", "untrained twin", ["twin"], _m(0.4, 0.6, 0.2, 5.0), 0.3, 0.35),
            "bert": _sys("ensemble", "BERT ensemble", ["b13", "b14", "b15"], _m(0.65, 0.8, 0.35, 2.5), 0.43, 0.54),
            "llama": _sys("pred_only", "Llama zero-shot", ["llama"], _m(0.72, 0.77, 0.58, 1.1)),
            "bert_R0": _sys("ensemble", "BERT R0", ["b15", "b13", "b14"], _m(0.65, 0.8, 0.35, 2.5), 0.43, 0.54),
            "bert_T1": _sys("ensemble", "BERT-T1", ["t13"], None, available=False,
                            reason="prediction folder(s) not found: ['t13']"),
        },
        "primary": [
            {"id": "P1", "a": "lora", "b": "lora_twin", "available": True, "level": 1 - 0.05 / 3, "decision": "a_better",
             "result": _cmp(0.6134, 0.4, 0.2134, 0.02, 0.4),
             "reported_next_to_it": {"synthetic_dev_threshold": _cmp(0.52, 0.35, 0.17, -0.04, 0.35),
                                     "pr_auc": {"a_pr_auc": 0.55, "b_pr_auc": 0.3,
                                                "delta_pr_auc": {"value": 0.25, "ci95": [0.06, 0.41]}}}},
            {"id": "P2", "a": "bert", "b": "llama", "available": True, "level": 1 - 0.05 / 3,
             "decision": "no_significant_difference", "result": _cmp(0.65, 0.72, -0.07, -0.23, 0.07),
             "reported_next_to_it": {"synthetic_dev_threshold": None, "pr_auc": None}},
            {"id": "P3", "a": None, "b": None, "available": False, "reason": "no with-look-alikes arm is available"},
        ],
        "secondary": [
            {"a": "lora", "b": "llama", "available": True, "direction": "no_significant_difference",
             "result": _cmp(0.6134, 0.72, -0.1066, -0.22, 0.03), "pr_auc": None},
            {"a": "bert_T1", "b": "bert", "available": False, "reason": "bert_T1: prediction folder(s) not found: ['t13']"},
        ],
        "variant_choice": {"bert_best": {"candidates": {"bert": {"pr_auc_real_dev": 0.43}, "bert_T1": {"pr_auc_real_dev": None}},
                                         "chosen": "bert"}},
        "primary_3_model_choice": {"rule": "higher with-arm PR-AUC", "labels": "panel_dev", "chosen": None,
                                   "candidates": {"lora": {"pr_auc_real_dev": None, "reason": "not configured"}}},
        "sensitivity": {"label_sets": {"silver": {"available": True, "thresholds_rechosen": [
            {"id": "P1", "available": True, "metric": "f2", "decision": "a_better", "result": _cmp(0.6, 0.4, 0.2, 0.05, 0.35)},
            {"id": "P2", "available": True, "metric": "f2", "decision": "b_better", "result": _cmp(0.6, 0.7, -0.1, -0.2, -0.01)}],
            "thresholds_fixed": []}}, "unanimous_r0": {"available": False, "reason": "no votes"},
            "d25_subsets": {"available": False, "reason": "no provenance"}},
        "label_agreement": {"real_dev": {"n": 100, "binary_agreement": 0.99, "kappa_binary": 0.95, "six_way_agreement": 0.97,
                                         "kappa_six_way": 0.94, "n_critical_reference": 10, "n_critical_silver": 9}},
    }
    if mode == "final":
        fa["evaluation_split"] = split
        fa["inputs"]["labels"]["test"] = {"set": "panel", "splits": {"real_test": {"n_notes": 60, "n_statements": 300,
                                                                                    "n_critical": 30}}}
        for s in fa["systems"].values():
            if s["metrics"]:
                s["metrics"] = {split: s["metrics"]["real_dev"]}
    return fa


ANALYSIS_BLOCKS = ("at_a_glance", "main_table", "primaries", "secondary", "error_profile")


def readme_with_all_blocks() -> str:
    body = "".join(f"## {b}\n<!-- results:{b}:start -->\nold\n<!-- results:{b}:end -->\n" for b in FR.BLOCKS)
    return "# Title\n\nIntro text.\n\n" + body + "\nTail text.\n"


# ------------------------------------------------------------------------------------------------------ marker parsing
def test_parse_and_update_replace_only_the_marked_content():
    text = ("a\n<!-- results:v2:start -->\nOLD V2\n<!-- results:v2:end -->\nb\n"
            "<!-- results:panel:start --><!-- results:panel:end -->\nc\n")
    spans = FR.parse_blocks(text)
    assert set(spans) == {"v2", "panel"} and text[slice(*spans["v2"])] == "\nOLD V2\n"
    new, changed, missing = FR.update(text, {"v2": "NEW", "panel": "P", "latency": "L"})
    assert new == ("a\n<!-- results:v2:start -->\nNEW\n<!-- results:v2:end -->\nb\n"
                   "<!-- results:panel:start -->\nP\n<!-- results:panel:end -->\nc\n")
    assert changed == ["v2", "panel"] and missing == ["latency"]
    again, changed2, _ = FR.update(new, {"v2": "NEW", "panel": "P", "latency": "L"})
    assert again == new and changed2 == []                                            # idempotent


@pytest.mark.parametrize("text, message", [
    ("<!-- results:v2:start -->x<!-- results:v2:end --><!-- results:v2:start -->y<!-- results:v2:end -->", "twice"),
    ("x<!-- results:v2:end -->", "without its start"),
    ("<!-- results:v2:start -->x", "no end marker"),
    ("<!-- results:v2:start --><!-- results:panel:start --><!-- results:panel:end --><!-- results:v2:end -->", "inside"),
])
def test_malformed_markers_are_refused(text, message):
    with pytest.raises(FR.MarkerError, match=message):
        FR.parse_blocks(text)


def test_unknown_block_names_are_refused_and_nothing_is_replaced():
    with pytest.raises(FR.MarkerError, match="unknown block"):
        FR.update("<!-- results:main_tabel:start -->x<!-- results:main_tabel:end -->", {"main_table": "T"})


def test_documentation_of_the_marker_syntax_is_not_a_marker():
    assert FR.parse_blocks("write between `<!-- results:<block>:start -->` and `<!-- results:… -->`") == {}


# ---------------------------------------------------------------------------------------------------- pending fallback
def test_every_block_shows_pending_with_its_command_when_sources_are_missing():
    gen = FR.generate(FR.Sources())
    assert set(gen) == set(FR.BLOCKS)
    for b in ANALYSIS_BLOCKS:
        assert gen[b].startswith("*Pending") and "consulttrace.eval.final_analysis" in gen[b]
        assert "0." not in gen[b]                                                     # no number shown
    assert "Pending" in gen["latency"] and "consulttrace.eval.latency" in gen["latency"]
    assert "Pending" in gen["v2"] and "generate_v2.sh" in gen["v2"]
    assert "Pending" in gen["stage2"] and "consulttrace.stage2.run" in gen["stage2"]
    assert "consulttrace.panel.stats --phase test" in gen["panel"]                    # every phase pending, test included


def test_missing_default_analysis_points_to_the_dry_run_when_it_exists():
    text = FR.generate(FR.Sources(dry_run_exists=True))["main_table"]
    assert "Pending" in text and f"--analysis {FR.ANALYSIS_DRY}" in text


# ------------------------------------------------------------------------------------------------- dry-run labelling
def test_dry_run_labels_every_analysis_block_and_bullet():
    gen = FR.generate(FR.Sources(fa=analysis("dev_dry_run"), analysis_rel=FR.ANALYSIS_DRY))
    for b in ANALYSIS_BLOCKS:
        assert "DEV DRY RUN" in gen[b], b
        assert FR.ANALYSIS_DRY in gen[b], b                                           # the source is named
    bullets = [ln for ln in gen["at_a_glance"].splitlines() if ln.startswith("- ")]
    assert 3 <= len(bullets) <= 5 and all("DEV DRY RUN" in ln for ln in bullets)
    for b in ("main_table", "primaries", "secondary", "error_profile"):
        assert gen[b].startswith("> **DEV DRY RUN — not the final result.**")


def test_final_mode_is_not_labelled_as_a_dry_run():
    gen = FR.generate(FR.Sources(fa=analysis("final"), analysis_rel=FR.ANALYSIS_FINAL))
    for b in ANALYSIS_BLOCKS:
        assert "DEV DRY RUN" not in gen[b], b
    assert "Registered final analysis" in gen["main_table"] and "60 real_test notes" in gen["main_table"]


def test_numbers_are_copied_from_the_analysis_and_marks_follow_the_deck_rule():
    gen = FR.generate(FR.Sources(fa=analysis(), analysis_rel=FR.ANALYSIS_DRY))
    table = gen["main_table"]
    best = next(ln for ln in table.splitlines() if ln.startswith("| Llama zero-shot"))
    assert "★ best F2" in best and "baseline" in best and "**0.720** [0.620, 0.820]" in best
    assert "| LoRA ensemble |" in table and "0.613 [0.513, 0.713]" in table           # 3 decimals, as the source tables
    assert "BERT R0 = BERT ensemble" in table                                         # same predictions: not repeated
    assert "BERT-T1" in table and "registered but not run" in table                   # unavailable systems listed
    prim = gen["primaries"]
    assert "+0.213 [+0.010, +0.410]" in prim and "**LoRA-Qwen better**" in prim       # ΔF2 with the 98.33% interval
    assert "P3" in prim and "not available" in prim
    assert "P1 1 of 1; P2 0 of 1" in prim                                             # sensitivity vs primary decision


# ------------------------------------------------------------------------------------------------------- --check / CLI
@pytest.fixture
def fake_io(monkeypatch):
    store, writes = {}, []

    def read(path):
        return store[str(path)]

    def write(path, text):
        writes.append(str(path))
        store[str(path)] = text

    monkeypatch.setattr(FR, "read_text", read)
    monkeypatch.setattr(FR, "write_text", write)
    S = FR.Sources(fa=analysis(), analysis_rel=FR.ANALYSIS_DRY)
    monkeypatch.setattr(FR.Sources, "load", staticmethod(lambda root=None, analysis=None: S))
    return store, writes


def test_check_exit_codes_and_check_never_writes(fake_io, capsys):
    store, writes = fake_io
    store["R.md"] = readme_with_all_blocks()
    assert FR.main(["--readme", "R.md", "--check"]) == 1 and writes == []             # stale
    assert FR.main(["--readme", "R.md"]) == 0 and writes == ["R.md"]                  # regenerate in place
    assert "DEV DRY RUN" in store["R.md"] and store["R.md"].endswith("\nTail text.\n")
    assert FR.main(["--readme", "R.md", "--check"]) == 0                              # up to date
    assert FR.main(["--readme", "R.md"]) == 0 and writes == ["R.md"]                  # nothing to write the 2nd time
    store["R.md"] = store["R.md"].replace("0.613", "0.614")                            # a hand-edited number
    assert FR.main(["--readme", "R.md", "--check"]) == 1
    assert "STALE block 'main_table'" in capsys.readouterr().out


def test_check_fails_on_missing_blocks_and_on_bad_markers(fake_io):
    store, writes = fake_io
    store["R.md"] = "".join(f"<!-- results:{b}:start --><!-- results:{b}:end -->" for b in FR.BLOCKS[:-1])
    assert FR.main(["--readme", "R.md"]) == 0                                          # write mode: fills what is there
    assert FR.main(["--readme", "R.md", "--check"]) == 1                              # ... but a block is missing
    store["B.md"] = "<!-- results:panel:start -->"
    assert FR.main(["--readme", "B.md", "--check"]) == 2 and FR.main(["--readme", "B.md"]) == 2
    assert "B.md" not in writes


# ------------------------------------------------------------------------------------------- copied (not recomputed)
def test_stage2_block_copies_the_key_findings_and_only_the_first_results_table():
    md = ("# S2\n\n## Key findings (test)\n\n* recall 0.88 (section 6).\n* judge pending (command in section 7).\n\n"
          "## 3. Results\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nRanking:\n\n| m | n |\n|---|---|\n| 3 | 4 |\n\n## 4. Next\n")
    text = FR.block_stage2(FR.Sources(stage2_md=md))
    assert "* recall 0.88 (Stage 2 summary section 6)." in text
    assert "(command in Stage 2 summary section 7)" in text
    assert "| 1 | 2 |" in text and "| 3 | 4 |" not in text


def test_v2_block_shows_pilot_results_and_pending_stages():
    crit = [{"id": "C1", "criterion": "cue <= 15%", "v1": 0.248, "v2": 0.079, "pass": True},
            {"id": "C5", "criterion": "C2ST lower by >= 0.02", "v1": 0.946, "v2": 0.949, "v1_minus_v2": -0.003, "pass": False}]
    pilot = {"criteria": crit, "overall": "FAIL (pilot)", "generated_at": "t", "v2_status": {"generated": 96, "planned": 1512},
             "values": {"v2": {"n_notes": 86, "notes_by_split": {"dev": 17}}, "real": {}}}
    full = {"criteria": [{**c, "v2": None, "pass": None, "v1": 0.96 if c["id"] == "C5" else c["v1"]}
                         for c in copy.deepcopy(crit)], "v2_status": {"generated": 0}}
    text = FR.block_v2(FR.Sources(v2={"pilot1": pilot, "full": full}))
    assert "7.9% **PASS**" in text and "0.949 vs v1 0.946 (v1 − v2 = -0.003) **FAIL**" in text
    assert text.count("generate_v2.sh") == 2 and "| 0.960 |" in text                  # pilot 2 and full v2 pending
