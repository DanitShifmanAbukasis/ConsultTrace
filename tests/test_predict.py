"""consulttrace.predict without model weights: the demo note's segmentation, the systems and frozen thresholds read from the
final analysis, the seed ensemble (stub scorers) against the final analysis's own function, and the missing-checkpoint
message."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from consulttrace import predict as P
from consulttrace.eval.final_analysis import mean_scores

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_consult_note.txt"
PROPOSAL = {"Start Eliquis 5 mg twice daily.": "RECOMMENDATIONS", "Repeat echocardiogram in 3 months.": "RECOMMENDATIONS",
            "Known hypertension, treated with amlodipine.": "PAST MEDICAL HISTORY",
            "Pulmonary embolism ruled out via CT.": "DIAGNOSTIC DATA",
            "Received intravenous furosemide upon admission.": "HISTORY OF PRESENT ILLNESS",
            "Continue telemetry while inpatient.": "RECOMMENDATIONS"}


def test_demo_note_segments_into_its_sections_and_statements():
    rows = P.note_rows(DEMO.read_text(encoding="utf-8"), "demo")
    assert len(rows) == 20
    assert list(dict.fromkeys(r["section"] for r in rows)) == [
        "REASON FOR CONSULTATION", "HISTORY OF PRESENT ILLNESS", "PAST MEDICAL HISTORY", "DIAGNOSTIC DATA", "IMPRESSION",
        "RECOMMENDATIONS"]
    by_text = {r["text"]: r for r in rows}
    assert {t: by_text[t]["section"] for t in PROPOSAL if t in by_text} == PROPOSAL   # each one statement, verbatim
    eliquis = by_text["Start Eliquis 5 mg twice daily."]
    assert eliquis["prev_text"] == "Mild heart failure with mildly reduced ejection fraction, improving after diuresis."
    assert eliquis["next_text"] == "Continue telemetry while inpatient." and rows[0]["prev_text"] == ""


def test_members_and_frozen_thresholds_come_from_the_final_analysis():
    fa = json.loads((ROOT / P.ANALYSIS).read_text(encoding="utf-8"))["systems"]
    systems, _ = P.load_systems(P.parse_systems("all"))
    assert [s.name for s in systems] == ["bert", "bert_T1", "lora"]
    for s in systems:
        assert s.threshold == fa[s.name]["thresholds"]["real_test_applied"]
        assert [m.prediction_dir for m in s.members] == fa[s.name]["prediction_dirs"]
    assert [m.name for m in systems[0].members] == ["bioclinicalbert", "bioclinicalbert_s14", "bioclinicalbert_s15"]
    assert [m.path.relative_to(ROOT).as_posix() for m in systems[2].members] == [  # the float32 folders score the v1 adapters
        f"results/checkpoints/qwen2.5-1.5b_lora{s}/adapter" for s in ("", "_s14", "_s15")]
    assert P.load_systems(["lora"], "0.5")[0][0].threshold == 0.5
    with pytest.raises(SystemExit, match="final"):
        P.load_systems(["lora"], "high")


def test_seed_ensemble_is_the_final_analysis_mean_with_flags_at_score_ge_threshold(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    member_scores = {}

    def stub(system, rows, args):
        out = [rng.random(len(rows)) * 0.5 for _ in system.members]
        for sc in out:
            sc[14] = 0.25   # statement 15 lands exactly on the threshold: flagged (score >= threshold, as in the analysis)
        member_scores[system.name] = out
        system.info.update(device="stub", precision="float32")
        return out

    monkeypatch.setitem(P.SCORERS, "bert", stub)
    monkeypatch.setattr(P, "check_members", lambda systems: None)  # no weights needed (checkpoints are git-ignored)
    out = tmp_path / "out.json"
    P.main([str(DEMO), "--system", "bert,bert_T1", "--threshold", "0.25", "--json", str(out)])
    res = json.loads(out.read_text(encoding="utf-8"))
    stmts, printed = res["statements"], capsys.readouterr().out
    for name in ("bert", "bert_T1"):
        names = [m["name"] for m in res["systems"][name]["members"]]
        stored_like = [{st["statement_id"]: {"score": float(v)} for st, v in zip(stmts, sc)} for sc in member_scores[name]]
        ref = mean_scores(stored_like, names, "real_dev")
        assert [st["scores"][name]["ensemble"] for st in stmts] == [ref[st["statement_id"]] for st in stmts]
        assert [st["scores"][name]["flagged"] for st in stmts] == [ref[st["statement_id"]] >= 0.25 for st in stmts]
        assert stmts[14]["scores"][name]["flagged"] and res["systems"][name]["threshold"] == 0.25
        assert f"  {name}: {sum(st['scores'][name]['flagged'] for st in stmts)} of 20" in printed
    assert "Start Eliquis 5 mg twice daily." in printed


def test_missing_checkpoint_names_its_training_command(monkeypatch):
    monkeypatch.setattr(P, "CHECKPOINTS", "build/no_such_checkpoints")
    systems, _ = P.load_systems(["bert_T1"])
    with pytest.raises(SystemExit) as e:
        P.check_members(systems)
    msg = str(e.value)
    assert msg.startswith("missing checkpoints") and msg.count("  bert_T1, seed ") == 3
    assert "consulttrace.models.bert_classifier --name bert_T1ls_v1_s13 --seed 13 --label-smoothing 0.1" in msg
    assert "recorded: " in msg and " min" in msg


def test_statement_rows_refuse_real_test_and_get_neighbours_in_idx_order():
    with pytest.raises(SystemExit, match="real_test"):
        P.statement_rows([{"note_id": "n", "text": "Start aspirin.", "split": "real_test"}], "x")
    rows = P.statement_rows([{"note_id": "n", "idx": 7, "text": "B."}, {"note_id": "n", "idx": 2, "text": "A."}], "x")
    assert [(r["statement_id"], r["prev_text"], r["next_text"]) for r in rows] == [("n#2", "", "B."), ("n#7", "A.", "")]
