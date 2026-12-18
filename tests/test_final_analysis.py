"""Final milestone evaluation layer, on toy data in temporary folders only (no real_test file is ever read here):
the test lock, label-set plumbing in data.build / evaluate / compare, and the final-analysis runner (seed ensembles,
thresholds, cross-fitting, excluded example notes, bootstrap determinism, the primary decision rule, the primary-3 model
choice, the dry-run firewall and the final mode behind the lock)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from consulttrace.baselines.run_classic import best_f2_threshold
from consulttrace.data import build
from consulttrace.eval import final_analysis as fa
from consulttrace.eval import test_lock as tl

NOTES = {"d1": "real_dev", "d2": "real_dev", "d3": "real_dev", "d4": "real_dev",
         "t1": "real_test", "t2": "real_test", "t3": "real_test", "t4": "real_test"}
BASE = {0: 0.80, 1: 0.55, 2: 0.60, 3: 0.20, 4: 0.05}  # #1 CRITICAL scores below the #2 look-alike: a real trade-off


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_jsonl(p: Path, rows) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _ids(split=None):
    return [f"{n}#{i}" for n, sp in NOTES.items() if split in (None, sp) for i in range(5)]


def _label(sid: str, flip: tuple = ()) -> tuple:
    n, i = sid.split("#")
    i = int(i)
    lab = ["CRITICAL", "CRITICAL", "INPATIENT_PLAN", "HISTORY", "OTHER"][i]
    if n in ("d4", "t4") and i == 1:
        lab = "DONE_INPATIENT"
    if sid in flip:
        lab = "OTHER" if lab == "CRITICAL" else "CRITICAL"
    sub = {0: "MED_START", 1: "FOLLOW_UP_VISIT"}.get(i, "MONITORING") if lab == "CRITICAL" else None
    return lab, sub


def _score(sid: str, offset: float = 0.0) -> float:
    n, i = sid.split("#")
    return round(BASE[int(i)] + 0.01 * list(NOTES).index(n) + offset, 6)


def _preds(root: Path, folder: str, offset: float = 0.0, splits=("real_dev", "real_test"), pred_only=None, syn=True):
    d = root / "results" / "predictions" / folder
    for sp in splits:
        rows = []
        for sid in _ids(sp):
            if pred_only is not None:
                rows.append({"statement_id": sid, "note_id": sid.split("#")[0], "score": None, "pred": int(pred_only(sid))})
            else:
                s = _score(sid, offset)
                rows.append({"statement_id": sid, "note_id": sid.split("#")[0], "score": s, "pred": int(s >= 0.5)})
        _write_jsonl(d / f"{sp}.jsonl", rows)
    if pred_only is None and syn:  # synthetic dev scores in the base folder ("<name>@realdev" -> "<name>")
        base = root / "results" / "predictions" / folder.split("@")[0]
        _write_jsonl(base / "dev.jsonl", [{"statement_id": f"s{k}#{i}", "note_id": f"s{k}", "score": round(0.9 - 0.2 * i + offset, 6),
                                          "pred": 0} for k in range(2) for i in range(4)])


def _labels(root: Path, name: str, notes_split=None, flip=(), unanimous=True):
    rows = []
    for sid in _ids(notes_split):
        lab, sub = _label(sid, flip)
        rows.append({"statement_id": sid, "label": lab, "subtype": sub, "uncertain": False, "source": "panel",
                     "votes_r0": {lab: 5}, "votes_final": {lab: 5}, "rounds": 1,
                     "unanimous_r0": unanimous and not sid.endswith("#2")})
    _write_jsonl(root / "data" / "real" / "labels" / f"real80_{name}.jsonl", rows)


CONFIG = {
    "labels": {"dev": "panel_dev", "test": "panel"},
    "synthetic_statements": "data/processed/synthetic_statements.jsonl",
    "fold_file": "configs/real_dev_folds.json",
    "systems": {
        "lora": {"label": "LoRA ensemble", "members": ["lora@realdev", "lora_s14@realdev", "lora_s15@realdev"]},
        "lora_twin": {"scored": "twin@realdev"},
        "bert": {"members": ["bert@realdev"]},
        "llama": {"pred_only": "llm"},
        "llama_shot": {"pred_only": "llm_shot"},      # its excluded example note comes from its config.json
        "la_lora_with": {"members": ["la_lora_with"]},
        "la_lora_without": {"members": ["la_lora_without"]},
        "la_bert_with": {"members": ["la_bert_with"]},
        "la_bert_without": {"members": []},
        "cf": {"crossfit": {"folds": {1: ["cf_f1_s13", "cf_f1_s14"], 2: ["cf_f2_s13"]}}},
    },
    "primary": [{"id": "P1", "a": "lora", "b": "lora_twin", "question": "q1"},
                {"id": "P2", "a": "bert", "b": "llama", "question": "q2"},
                {"id": "P3", "look_alikes": {"lora": {"with": "la_lora_with", "without": "la_lora_without"},
                                             "bert": {"with": "la_bert_with", "without": "la_bert_without"}}, "tie": "lora"}],
    "secondary": {"comparator": "llama", "variants": {}, "pairs": [["llama_shot", "llama"], ["cf", "lora"]]},
    "sensitivity": {"label_sets": {"silver": {"dev": "silver", "test": "silver"},
                                   "panel_r0maj": {"dev": "panel_dev_r0maj", "test": "panel_r0maj"}},
                    "unanimous_r0": True, "d25_subsets": ["without_a1_decided", "both_annotators_critical"]},
}


def _project(root: Path, config: dict | None = None) -> Path:
    """A toy project: 4 real_dev + 4 real_test notes of 5 statements, label sets, prediction folders, folds, config."""
    _write_jsonl(root / "data" / "processed" / "real_statements_silver.jsonl",
                 [{"statement_id": s, "note_id": s.split("#")[0], "split": NOTES[s.split("#")[0]], "specialty_group": "core"}
                  for s in _ids()])
    _write_jsonl(root / "data" / "processed" / "synthetic_statements.jsonl",
                 [{"statement_id": f"s{k}#{i}", "note_id": f"s{k}", "split": "dev", "binary": int(i == 0)}
                  for k in range(2) for i in range(4)])
    _labels(root, "panel_dev", "real_dev")
    _labels(root, "panel")
    _labels(root, "panel_dev_r0maj", "real_dev", flip=("d2#2",), unanimous=False)
    _labels(root, "panel_r0maj", flip=("d2#2", "t2#2"), unanimous=False)
    _labels(root, "silver", flip=("d3#2", "t3#2"))
    for f, off in (("lora@realdev", 0.0), ("lora_s14@realdev", 0.03), ("lora_s15@realdev", -0.02), ("twin@realdev", 0.1),
                   ("bert@realdev", 0.05), ("la_lora_with", 0.0), ("la_lora_without", 0.02), ("cf_f1_s13", 0.0),
                   ("cf_f1_s14", 0.04), ("cf_f2_s13", -0.03)):
        _preds(root, f, off)
    # la_bert_with ranks the look-alikes first: a lower real_dev PR-AUC than la_lora_with
    _preds(root, "la_bert_with", 0.0)
    for sp in ("real_dev", "real_test"):
        p = root / "results" / "predictions" / "la_bert_with" / f"{sp}.jsonl"
        _write_jsonl(p, [{**r, "score": 0.95 if r["statement_id"].endswith("#2") else r["score"]}
                         for r in map(json.loads, p.read_text().splitlines())])
    _preds(root, "llm", pred_only=lambda s: s.endswith(("#0", "#2")))
    _preds(root, "llm_shot", pred_only=lambda s: s.endswith(("#0", "#1")))
    shot = root / "results" / "predictions" / "llm_shot"     # like llm_llama70b_realdevshot: its worked example d1 is
    _write_jsonl(shot / "real_dev.jsonl", [r for r in map(json.loads, (shot / "real_dev.jsonl").read_text().splitlines())
                                           if r["note_id"] != "d1"])                  # neither predicted nor evaluated
    (shot / "config.json").write_text(json.dumps({"mode": "realdev_shot", "excluded_note_ids": {"real_dev": ["d1"]}}))
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "real_dev_folds.json").write_text(json.dumps({"folds": {"1": ["d1", "d2"], "2": ["d3", "d4"]}}))
    (root / "configs" / "final_analysis.yaml").write_text(yaml.safe_dump(config or CONFIG, sort_keys=False))
    return root


def _freeze(root: Path, folders=None, created="2027-01-09T12:00:00+02:00", panel_created="2027-01-10T12:00:00+02:00"):
    pred = root / "results" / "predictions"
    folders = folders if folders is not None else sorted(p.name for p in pred.iterdir() if (p / "real_dev.jsonl").exists())
    systems = [{"name": f, "prediction_dir": f"results/predictions/{f}",
                "prediction_files": {f"results/predictions/{f}/{x.name}": _sha(x) for x in sorted((pred / f).glob("*.jsonl"))}}
               for f in folders]
    (root / "results" / "final_freeze_manifest.json").write_text(json.dumps({"created_at": created, "systems": systems}))
    lab = root / "data" / "real" / "labels" / "real80_panel.jsonl"
    (root / "data" / "real" / "labels" / "real80_panel.manifest.json").write_text(
        json.dumps({"created": panel_created, "sha256": _sha(lab),
                    "n_statements": sum(1 for x in lab.read_text().splitlines() if x.strip())}))


# -------------------------------------------------------------------------------------------------------------- test lock
def test_lock_silver_only_for_unchanged_midterm_files(tmp_path):
    _project(tmp_path)
    tl.write_midterm_manifest(tmp_path)
    with pytest.raises(SystemExit, match="never rewritten"):
        tl.write_midterm_manifest(tmp_path)
    assert tl.check(["lora@realdev", "llm", "no_such_system"], "silver", tmp_path)[0]
    _preds(tmp_path, "new_system")                      # appears after the midterm manifest
    ok, why = tl.check(["lora@realdev", "new_system"], "silver", tmp_path)
    assert not ok and "not a midterm system" in why
    f = tmp_path / "results" / "predictions" / "llm" / "real_test.jsonl"
    f.write_text(f.read_text() + "\n")                  # one changed byte is enough
    assert "changed" in tl.check(["llm"], "silver", tmp_path)[1]
    with pytest.raises(SystemExit, match="TEST LOCK"):
        tl.require(["llm"], "silver", tool="t", root=tmp_path)
    assert not (tmp_path / "logs" / "test_label_reads.jsonl").exists()
    assert not tl.check(["lora@realdev"], "panel_dev", tmp_path)[0]     # a dev-only set is never allowed on real_test


def test_lock_panel_needs_freeze_and_frozen_test_labels(tmp_path):
    _project(tmp_path)
    ok, why = tl.check(["lora@realdev"], "panel", tmp_path)
    assert not ok and "final_freeze_manifest" in why
    _freeze(tmp_path)
    (tmp_path / "data" / "real" / "labels" / "real80_panel.manifest.json").unlink()
    ok, why = tl.check(["lora@realdev"], "panel", tmp_path)
    assert not ok and "real80_panel.manifest.json" in why
    _freeze(tmp_path)
    assert tl.check(["lora@realdev"], "panel", tmp_path)[0] and tl.check(["x"], "panel_r0maj", tmp_path)[0]
    rec = tl.require(["lora@realdev"], "panel", tool="unit", purpose="toy", root=tmp_path)
    line = json.loads((tmp_path / "logs" / "test_label_reads.jsonl").read_text().splitlines()[-1])
    assert set(line) == {"time_ist", "tool", "models", "label_set", "purpose"} and line["models"] == ["lora@realdev"]
    assert line["time_ist"].endswith(("+02:00", "+03:00")) and rec
    lab = tmp_path / "data" / "real" / "labels" / "real80_panel.jsonl"
    lab.write_text(lab.read_text() + "\n")             # labels changed after their manifest
    assert "does not match" in tl.check(["lora@realdev"], "panel", tmp_path)[1]
    _freeze(tmp_path, panel_created="2027-01-08T12:00:00+02:00")    # test labels frozen BEFORE the systems
    assert "predates the systems freeze" in tl.check(["lora@realdev"], "panel", tmp_path)[1]
    _freeze(tmp_path)
    f = tmp_path / "results" / "predictions" / "llm" / "real_test.jsonl"
    f.write_text(f.read_text().replace('"pred": 0', '"pred": 1', 1))  # a frozen prediction file edited afterwards
    assert "changed after the systems freeze" in tl.check(["lora@realdev"], "panel", tmp_path)[1]


def test_lock_in_a_scratch_copy_uses_the_projects_manifest_and_log(tmp_path):
    proj = _project(tmp_path / "proj")
    tl.write_midterm_manifest(proj)
    scratch = tmp_path / "scratch"
    (scratch / "results").mkdir(parents=True)
    (scratch / "results" / "predictions").symlink_to(proj / "results" / "predictions")
    assert tl.anchor_root(scratch) == proj.resolve()
    tl.require(["lora@realdev"], "silver", tool="evaluate", root=scratch)
    line = json.loads((proj / "logs" / "test_label_reads.jsonl").read_text())
    assert "scratch copy" in line["purpose"] and not (scratch / "logs").exists()


def test_evaluate_skips_real_test_by_default_and_refuses_it_explicitly(tmp_path, monkeypatch, capsys):
    from consulttrace.eval import compare
    from consulttrace.eval import evaluate as ev
    _project(tmp_path)
    tl.write_midterm_manifest(tmp_path)
    _preds(tmp_path, "new_system")
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    plan, with_test = ev.plan_splits(["lora@realdev", "new_system"], "silver", None)
    assert plan["lora@realdev"] == ["real_dev", "real_test"] and plan["new_system"] == ["dev", "real_dev"]
    assert with_test == ["lora@realdev"] and "new_system: real_test not evaluated" in capsys.readouterr().out
    plan, with_test = ev.plan_splits(["lora@realdev"], "panel_dev", None)
    assert plan["lora@realdev"] == ["real_dev"] and with_test == []
    with pytest.raises(SystemExit, match="TEST LOCK"):
        ev.plan_splits(["lora@realdev", "new_system"], "silver", ["real_test"])
    with pytest.raises(SystemExit, match="TEST LOCK"):          # the defensive check inside evaluate_model
        ev.evaluate_model("new_system", {}, n_boot=0, splits=["real_test"], label_set="silver")
    assert ev.metrics_dir("silver") == tmp_path / "results" / "metrics"
    assert ev.metrics_dir("panel_dev") == tmp_path / "results" / "metrics" / "panel_dev"
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="TEST LOCK"):
        compare.main(["--split", "real_test", "--pairs", "new_system:lora@realdev"])
    with pytest.raises(SystemExit, match="TEST LOCK"):
        compare._load("new_system", "real_test")
    assert compare._load("lora@realdev", "real_test")             # unchanged midterm file: allowed (silver)


# ------------------------------------------------------------------------------------------------------------- label sets
def _statements():
    return {s: {"note_id": s.split("#")[0], "split": NOTES[s.split("#")[0]]} for s in _ids()}


def _rows(ids, flip=()):
    return [{"statement_id": s, "label": _label(s, flip)[0], "subtype": _label(s, flip)[1], "uncertain": False,
             "source": "panel", "votes_r0": {"OTHER": 5}, "rounds": 2, "unanimous_r0": True} for s in ids]


def test_label_sets_full_and_dev_only_coverage_rules():
    labels, warnings = build.check_labels("panel_dev", _rows(_ids("real_dev")), _statements())
    assert set(labels) == set(_ids("real_dev")) and not warnings
    with pytest.raises(SystemExit, match="only partly labelled"):
        build.check_labels("panel_dev", _rows(_ids("real_dev")[:-1]), _statements())
    with pytest.raises(SystemExit, match="outside real_dev"):
        build.check_labels("panel_dev", _rows(_ids("real_dev") + [f"t1#{i}" for i in range(5)]), _statements())
    with pytest.raises(SystemExit, match="have no label"):
        build.check_labels("panel", _rows(_ids("real_dev")), _statements())
    with pytest.raises(SystemExit, match="not in the real statements"):
        build.check_labels("panel", _rows(_ids() + ["zz#0"]), _statements())
    with pytest.raises(SystemExit, match="labelled twice"):
        build.check_labels("panel", _rows(_ids() + ["d1#0"]), _statements())
    bad = _rows(_ids())
    bad[0]["subtype"] = None
    assert build.check_labels("panel", bad, _statements())[1] == ["d1#0: CRITICAL with subtype None"]


def test_build_real_dev_only_set_and_synthetic_out(tmp_path, monkeypatch):
    real = tmp_path / "data" / "real"
    _write_jsonl(real / "real80.jsonl", [{"id": n, "split": sp, "specialty": "cardiology", "specialty_group": "core"}
                                         for n, sp in NOTES.items()])
    _write_jsonl(real / "real80_statements.jsonl", [{"statement_id": s, "note_id": s.split("#")[0], "idx": int(s[-1]),
                                                     "text": f"text {s}", "section": "PLAN", "is_list_item": False}
                                                    for s in _ids()])
    _write_jsonl(real / "labels" / "real80_panel_dev.jsonl", _rows(_ids("real_dev")))
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "PROC", tmp_path / "data" / "processed")
    monkeypatch.setattr(build, "LABEL_DIR", real / "labels")
    build.main(["--real-only", "--real-labels", "panel_dev"])
    rows = [json.loads(x) for x in (tmp_path / "data" / "processed" / "real_statements_panel_dev.jsonl").read_text().splitlines()]
    assert {r["note_id"] for r in rows} == {"d1", "d2", "d3", "d4"} and len(rows) == 20
    assert rows[0]["label_source"] == "panel_dev:panel" and not {"votes_r0", "rounds", "unanimous_r0"} & set(rows[0])
    assert json.loads((tmp_path / "data" / "processed" / "dataset_summary.json").read_text())["real_panel_dev"]["real_dev"] == \
        {"notes": 4, "statements": 20, "critical": 7}
    with pytest.raises(SystemExit, match="not found"):
        build.main(["--real-only", "--real-labels", "panel"])
    syn = tmp_path / "syn_v2"
    _write_jsonl(syn / "scenarios.jsonl", [{"scenario_id": "v2-1", "split": "train", "specialty": "cardiology",
                                            "archetype_id": "c.x", "style": {"format": "prose"}}])
    _write_jsonl(syn / "notes_final.jsonl", [{"note_id": "v2-1", "final_status": "keep", "generator": "g", "items": [],
                                              "flags": [], "statements": [{"idx": 0, "text": "Start x.", "binary": 1,
                                                                           "type": "CRITICAL"}]}])
    out = tmp_path / "data" / "processed" / "synthetic_statements_v2.jsonl"
    build.main(["--synthetic", str(syn), "--synthetic-out", str(out), "--real-labels", "panel_dev"])
    assert json.loads(out.read_text())["note_id"] == "v2-1"
    assert not (tmp_path / "data" / "processed" / "synthetic_statements.jsonl").exists()   # the default file is untouched
    summ = json.loads((tmp_path / "data" / "processed" / "dataset_summary.json").read_text())
    assert "synthetic:synthetic_statements_v2.jsonl" in summ and "synthetic" not in summ


# ------------------------------------------------------------------------------------------------------------ the runner
def _setup(root: Path, splits=("real_dev",), dev="panel_dev", test="panel"):
    cfg, specs = fa.load_config(root / "configs" / "final_analysis.yaml")
    refs, _ = fa.load_reference(dev, ["real_dev"], root)
    if "real_test" in splits:
        refs["real_test"] = fa.load_reference(test, ["real_test"], root)[0]["real_test"]
    return cfg, specs, refs, fa.PredStore(root, set(splits) | {"dev"})


def _prov():
    return {s: {"a": 1, "b": 0 if s.endswith("#1") else 1, "rule": "A1" if s in ("d1#1", "t1#1") else None,
                "screen": "yes" if s[:2] in ("d1", "d2", "t1", "t2") else "maybe", "uncertain": s == "d2#3"} for s in _ids()}


def test_threshold_is_max_f2_on_real_dev():
    ref = {k: {"binary": y, "note_id": "n"} for k, y in zip("abcd", (1, 0, 1, 0))}
    # F2 at 0.9: 0.556, at 0.8: 0.5, at 0.3: 0.909 (P 2/3, R 1), at 0.2: 0.833 -> 0.3
    assert fa.choose_threshold({"a": 0.9, "b": 0.8, "c": 0.3, "d": 0.2}, ref) == 0.3
    with pytest.raises(fa.Unavailable, match="no reference CRITICAL"):
        fa.choose_threshold({"b": 0.8, "d": 0.2}, ref)


def test_seed_ensemble_is_the_mean_of_member_scores_with_one_threshold(tmp_path):
    root = _project(tmp_path)
    cfg, specs, refs, store = _setup(root)
    b = fa.build_system(specs["lora"], store, refs, ["real_dev"], fa.SynLabels(root), root)
    assert b.available and b.spec.kind == "ensemble"
    for sid in _ids("real_dev"):
        assert b.scores["real_dev"][sid] == pytest.approx(np.mean([_score(sid, o) for o in (0.0, 0.03, -0.02)]))
    ids = sorted(refs["real_dev"])
    t = best_f2_threshold(np.array([b.scores["real_dev"][s] for s in ids]), np.array([refs["real_dev"][s]["binary"] for s in ids]))
    assert b.thresholds["real_dev"] == t
    assert b.preds["real_dev_threshold"]["real_dev"] == {s: int(v >= t) for s, v in b.scores["real_dev"].items()}
    syn = np.mean([[0.9 - 0.2 * i + o for i in range(4)] for o in (0.0, 0.03, -0.02)], axis=0)  # synthetic dev, same mean
    assert b.thresholds["synthetic_dev"] == pytest.approx(best_f2_threshold(np.tile(syn, 2), np.array([1, 0, 0, 0] * 2)))
    twin = fa.build_system(specs["lora_twin"], store, refs, ["real_dev"], fa.SynLabels(root), root)
    assert twin.thresholds["synthetic_dev_config"] is None and twin.spec.kind == "scored"   # no config.json in the toy
    bad = dict(CONFIG["systems"]["lora"], members=["lora@realdev", "llm"])                # a member without scores
    assert "has no score" in fa.build_system(fa.parse_spec("x", bad, cfg), store, refs, ["real_dev"], None, root).reason


def test_crossfit_out_of_fold_scores_fold_thresholds_and_test_rule(tmp_path):
    root = _project(tmp_path)
    cfg, specs, refs, store = _setup(root, ("real_dev", "real_test"))
    b = fa.build_system(specs["cf"], store, refs, ["real_dev", "real_test"], None, root)
    assert b.available, b.reason
    # repository convention (fold file, --add-real-fold k): fold k's members trained ON fold k's notes, so fold 1
    # (cf_f1_*, trained on d1, d2) scores and thresholds d3, d4 out-of-fold, and fold 2 does d1, d2
    held_by = {"d3": "1", "d4": "1", "d1": "2", "d2": "2"}
    member_offsets = {"1": (0.0, 0.04), "2": (-0.03,)}
    for sid in _ids("real_dev"):
        assert b.scores["real_dev"][sid] == pytest.approx(np.mean([_score(sid, o) for o in member_offsets[held_by[sid[:2]]]]))
    t = {}
    for k in ("1", "2"):
        ids = sorted(s for s in refs["real_dev"] if held_by[s[:2]] == k)
        t[k] = best_f2_threshold(np.array([b.scores["real_dev"][s] for s in ids]), np.array([refs["real_dev"][s]["binary"] for s in ids]))
    assert b.thresholds["real_dev_by_fold"] == t and b.thresholds["real_test_applied"] == pytest.approx((t["1"] + t["2"]) / 2)
    assert all(b.preds["real_dev_threshold"]["real_dev"][s] == int(v >= t[held_by[s[:2]]]) for s, v in b.scores["real_dev"].items())
    for sid in _ids("real_test"):                    # real_test: the mean over ALL fold members, the mean threshold
        assert b.scores["real_test"][sid] == pytest.approx(np.mean([_score(sid, o) for o in (0.0, 0.04, -0.03)]))
        assert b.preds["real_dev_threshold"]["real_test"][sid] == int(b.scores["real_test"][sid] >= b.thresholds["real_test_applied"])
    flipped = fa.parse_spec("cf2", {"crossfit": {"folds": {1: ["cf_f1_s13"], 2: ["cf_f2_s13"]}, "fold_notes_are": "held_out"}}, cfg)
    b2 = fa.build_system(flipped, store, refs, ["real_dev"], None, root)   # the opposite convention: fold 1 holds out d1, d2
    assert b2.scores["real_dev"]["d1#0"] == pytest.approx(_score("d1#0", 0.0))
    assert b2.scores["real_dev"]["d3#0"] == pytest.approx(_score("d3#0", -0.03))
    cfg_f = root / "results" / "predictions" / "cf_f1_s13" / "config.json"
    for record, expect in (({"real_dev_in_training_notes": ["d1", "d3"]}, "trained on 1 note(s) of its held-out fold 1"),
                           ({"real_dev_in_training_notes": ["d1", "d2"], "threshold_realdev_notes": ["d1", "d2"]},
                            "are not fold 1's held-out notes"),
                           ({"real_dev_in_training_notes": ["d1", "d2"], "threshold_realdev_notes": ["d3", "d4"]}, None)):
        cfg_f.write_text(json.dumps(record))         # what data.ablation.fold_record writes into an S model's config.json
        b3 = fa.build_system(specs["cf"], fa.PredStore(root, {"real_dev", "dev"}), refs, ["real_dev"], None, root)
        if expect:
            assert not b3.available and expect in b3.reason
        else:
            assert b3.available and "cf_f1_s13: trained on none of fold 1's held-out notes (config.json)" in b3.checks


def test_excluded_example_notes_default_from_config_json(tmp_path, monkeypatch, capsys):
    from consulttrace.eval import evaluate as ev
    root = _project(tmp_path)
    cfg, specs, refs, store = _setup(root)
    shot = fa.build_system(specs["llama_shot"], store, refs, ["real_dev"], None, root)
    assert shot.available and shot.spec.exclude_dev == {"d1"} and shot.spec.exclude_source == "config.json excluded_note_ids"
    rep = fa.system_report(shot, refs, ["real_dev"], 50, 0)
    assert rep["excluded_dev_notes"] == ["d1"] and rep["metrics"]["real_dev"]["n_notes"] == 3
    llama = fa.build_system(specs["llama"], store, refs, ["real_dev"], None, root)
    assert fa.compare_pair(shot, llama, refs["real_dev"], "real_dev", n_boot=50)["n_notes"] == 3
    none = fa.build_system(fa.parse_spec("s", {"pred_only": "llm_shot", "exclude_notes_dev": []}, cfg), store, refs,
                           ["real_dev"], None, root)        # an explicit value wins: d1 is then required -> unavailable
    assert not none.available and "have no prediction" in none.reason
    more = fa.build_system(fa.parse_spec("s", {"pred_only": "llm_shot", "exclude_notes_dev": ["d1", "d2"]}, cfg), store, refs,
                           ["real_dev"], None, root)
    assert more.available and "differs from the excluded_note_ids" in more.checks[0]
    # evaluate: the recorded notes are reported, not a coverage problem (exit code 2); without the record they are
    monkeypatch.setattr(ev, "ROOT", root)
    monkeypatch.setattr(ev, "COVERAGE_PROBLEMS", [])
    gold = {s: {"note_id": s[:2], "split": "real_dev", "binary": int(_label(s)[0] == "CRITICAL"), "type": _label(s)[0],
                "specialty": "c", "specialty_group": "core"} for s in _ids("real_dev")}
    res = ev.evaluate_model("llm_shot", gold, n_boot=0, splits=["real_dev"])["splits"]["real_dev"]
    assert res["coverage"]["excluded_notes"] == ["d1"] and res["coverage"]["n_excluded_statements"] == 5
    assert res["n_notes"] == 3 and res["coverage"]["sampled"] is False and not ev.COVERAGE_PROBLEMS
    assert "excluded on purpose" in capsys.readouterr().out
    (root / "results" / "predictions" / "llm_shot" / "config.json").write_text("{}")
    ev.evaluate_model("llm_shot", gold, n_boot=0, splits=["real_dev"])
    assert "1 whole notes missing" in ev.COVERAGE_PROBLEMS[0]
    plain = ev.evaluate_model("llm", gold, n_boot=0, splits=["real_dev"])["splits"]["real_dev"]["coverage"]
    assert "excluded_notes" not in plain             # unchanged form for every run that records no exclusion


def test_bootstrap_is_deterministic_and_independent_of_input_order(tmp_path):
    root = _project(tmp_path)
    cfg, specs, refs, store = _setup(root)
    lora = fa.build_system(specs["lora"], store, refs, ["real_dev"], None, root)
    twin = fa.build_system(specs["lora_twin"], store, refs, ["real_dev"], None, root)
    ref = refs["real_dev"]
    rev = dict(reversed(list(ref.items())))
    preds = lora.preds["real_dev_threshold"]["real_dev"]
    m1 = fa.split_metrics(ref, preds, lora.scores["real_dev"], 300, 0)
    m2 = fa.split_metrics(rev, dict(reversed(list(preds.items()))), lora.scores["real_dev"], 300, 0)
    assert m1 == m2 and m1["bootstrap"] == {"unit": "note", "n": 300, "seed": 0} and len(m1["ci95"]["f2"]) == 2
    assert m1["confusion"]["CRITICAL"]["pred_critical"] == m1["tp"]
    assert m1["f3"] == pytest.approx(10 * m1["tp"] / (10 * m1["tp"] + 9 * m1["fn"] + m1["fp"]))
    assert sum(v["n"] for v in m1["recall_by_subtype"].values()) == m1["n_critical"]
    c1 = fa.compare_pair(lora, twin, ref, "real_dev", n_boot=300, seed=0, primary=True)
    c2 = fa.compare_pair(lora, twin, rev, "real_dev", n_boot=300, seed=0, primary=True)
    assert c1 == c2
    lo95, hi95 = c1["delta"]["f2"]["ci95"]
    lo, hi = c1["delta"]["f2"]["ci_primary"]
    assert lo <= lo95 and hi >= hi95                 # the 98.33% interval contains the 95% one


def test_primary_decision_rule_uses_the_bonferroni_interval(tmp_path, monkeypatch):
    assert fa.PRIMARY_LEVEL == pytest.approx(1 - 0.05 / 3)
    assert fa.decide([0.01, 0.2]) == "a_better" and fa.decide([-0.3, -0.001]) == "b_better"
    assert fa.decide([0.0, 0.2]) == "no_significant_difference" and fa.decide([-0.1, 0.1]) == "no_significant_difference"
    root = _project(tmp_path)
    cfg, specs, refs, store = _setup(root)
    systems = {n: fa.build_system(s, store, refs, ["real_dev"], None, root) for n, s in specs.items()}

    def fake_paired(gold, a, b, n_boot=2000, seed=0, n_primary=None, family_alpha=0.05):
        assert n_primary == 3 and family_alpha == 0.05
        d = {"value": 0.05, "ci95": [0.01, 0.1], "ci_primary": [-0.01, 0.12], "p_a_not_better": 0.03}
        return {"n_notes": 4, "n_statements": 20, "n_critical": 7, "a": {m: 0.5 for m in ("recall", "precision", "f1", "f2")},
                "b": {m: 0.4 for m in ("recall", "precision", "f1", "f2")}, **{f"delta_{m}": d for m in ("recall", "precision", "f1", "f2")}}
    monkeypatch.setattr(fa, "paired", fake_paired)
    p1 = fa.run_primaries(cfg["primary"][:1], systems, refs["real_dev"], "real_dev", None, 10, 0, True, next_to=False)[0]
    assert p1["decision"] == "no_significant_difference" and "includes 0" in p1["decision_text"]   # 95% alone would say A


def test_primary3_model_choice_and_its_record(tmp_path):
    root = _project(tmp_path)
    cfg, specs, refs, store = _setup(root)
    p3 = cfg["primary"][2]
    systems = {n: fa.build_system(s, store, refs, ["real_dev"], None, root) for n, s in specs.items()}
    ch = fa.choose_ablation_model(p3, systems, refs["real_dev"], "panel_dev")
    assert ch["chosen"] == "lora" and not ch["tied"]
    assert ch["candidates"]["lora"]["pr_auc_real_dev"] > ch["candidates"]["bert"]["pr_auc_real_dev"]
    assert ch["candidates"]["bert"]["without_available"] is False
    flip = {**p3, "look_alikes": {"bert": p3["look_alikes"]["bert"], "lora": p3["look_alikes"]["lora"]}}
    systems["la_bert_with"] = systems["la_lora_with"]                       # identical PR-AUC: the tie goes to LoRA
    ch = fa.choose_ablation_model(flip, systems, refs["real_dev"], "panel_dev")
    assert ch["tied"] and ch["chosen"] == "lora"
    assert fa.choose_only(root)["chosen"] == "lora"
    rec = json.loads((root / "results" / "final" / "ablation_model_choice.json").read_text())
    assert rec["chosen"] == "lora" and rec["labels"] == "panel_dev" and rec["label_file"]["set"] == "panel_dev"
    rec["chosen"] = "bert"
    (root / "results" / "final" / "ablation_model_choice.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="the choice is made once"):
        fa.choose_only(root)


def test_dev_dry_run_never_reads_real_test(tmp_path):
    root = _project(tmp_path)
    for f in (root / "results" / "predictions").glob("*/real_test.jsonl"):
        f.unlink()                                   # nothing of real_test is needed
    with pytest.raises(RuntimeError, match="test firewall"):
        fa.PredStore(root, {"real_dev"}).rows("llm", "real_test")
    out = fa.run("dev_dry_run", root, n_boot=50, provenance=_prov())
    assert out["mode"] == "dev_dry_run" and out["in_sample"] and out["evaluation_split"] == "real_dev"
    assert not [k for k in out["inputs"]["prediction_files"] if "real_test" in k]
    assert [p["id"] for p in out["primary"] if p["available"]] == ["P1", "P2", "P3"]
    assert out["primary_3_model_choice"]["chosen"] == "lora" and out["primary"][2]["a"] == "la_lora_with"
    assert out["systems"]["llama_shot"]["metrics"]["real_dev"]["n_notes"] == 3
    sens = out["sensitivity"]
    assert sens["label_sets"]["silver"]["available"] and sens["label_sets"]["panel_r0maj"]["available"]
    assert sens["unanimous_r0"]["n_statements"] == 16 and sens["d25_subsets"]["subsets"]["both_annotators_critical"]["metric"] == "recall"
    assert out["label_agreement"]["real_dev"]["n"] == 20 and out["label_agreement"]["real_dev"]["binary_agreement"] == 0.95
    fa.write_outputs(out, tmp_path / "out")
    assert "DEV DRY RUN" in (tmp_path / "out" / "summary.md").read_text()
    assert {p.name for p in (tmp_path / "out" / "tables").glob("*.csv")} >= {"systems.csv", "primary.csv", "sensitivity.csv",
                                                                            "fp_by_type.csv", "recall_by_subtype.csv", "confusion.csv"}
    assert json.loads((tmp_path / "out" / "final_analysis.json").read_text())["schema_version"] == 1


def test_final_mode_needs_the_lock_and_frozen_systems(tmp_path, monkeypatch):
    root = _project(tmp_path)
    monkeypatch.setattr(fa, "N_BOOT", 60)            # a short final run (the registered value is 2,000)
    with pytest.raises(SystemExit, match="TEST LOCK"):
        fa.run("final", root, n_boot=60, provenance=_prov())
    with pytest.raises(SystemExit, match="registered settings"):
        fa.run("final", root, n_boot=61)
    _freeze(root)
    out = fa.run("final", root, n_boot=60, provenance=_prov())
    assert out["mode"] == "final" and out["evaluation_split"] == "real_test" and not out["in_sample"]
    assert [p["decision"] is not None for p in out["primary"]] == [True, True, True]
    assert out["primary"][0]["result"]["n_notes"] == 4 and out["primary"][0]["level"] == pytest.approx(1 - 0.05 / 3)
    lora = out["systems"]["lora"]
    assert lora["thresholds"]["real_test_applied"] == lora["thresholds"]["real_dev"]
    assert lora["metrics"]["real_dev"]["in_sample_threshold"] and not lora["metrics"]["real_test"]["in_sample_threshold"]
    cf = out["systems"]["cf"]["thresholds"]
    assert cf["real_test_applied"] == pytest.approx(np.mean(list(cf["real_dev_by_fold"].values())))
    assert out["dev_label_consistency"]["n_differ"] == 0 and out["label_agreement"]["real_test"]["n"] == 20
    assert out["inputs"]["freeze_manifest"]["n_folders_checked"] >= 10
    log = [json.loads(x) for x in (root / "logs" / "test_label_reads.jsonl").read_text().splitlines()]
    assert len(log) == 1 and log[0]["tool"] == "final_analysis" and log[0]["label_set"] == "panel"
    fa.write_outputs(out, tmp_path / "final_out")
    md = (tmp_path / "final_out" / "summary.md").read_text()
    assert "## Systems on real_test" in md and "## Systems on real_dev (thresholds chosen" in md and "DRY RUN" not in md
    _freeze(root, folders=[f for f in sorted(p.name for p in (root / "results" / "predictions").iterdir()
                                             if (p / "real_dev.jsonl").exists()) if f != "llm"])
    with pytest.raises(SystemExit, match="llm: not in the systems-freeze manifest"):
        fa.run("final", root, n_boot=60, provenance=_prov())


def test_best_of_final_variant_rule_record_and_same_system_secondary(tmp_path):
    cfg = json.loads(json.dumps(CONFIG))
    cfg["systems"]["lora_T1"] = {"members": ["la_lora_with"]}          # same ranking as the v1 ensemble: a PR-AUC tie
    cfg["systems"]["lora_T2"] = {"members": ["la_bert_with"]}          # look-alikes ranked first: lower PR-AUC
    cfg["systems"]["lora_best"] = {"label": "LoRA final", "best_of": ["lora", "lora_T1", "lora_T2"]}
    cfg["systems"]["bert_best"] = {"best_of": ["lora_T2", "lora"]}      # the better candidate wins wherever it is listed
    cfg["secondary"]["variants"] = {"lora_best": "lora"}
    root = _project(tmp_path, cfg)
    out = fa.run("dev_dry_run", root, n_boot=30, provenance=_prov())
    vc = out["variant_choice"]
    assert vc["lora_best"]["chosen"] == "lora"                          # tie with lora_T1 -> the earlier (v1)
    assert vc["lora_best"]["candidates"]["lora"]["pr_auc_real_dev"] == vc["lora_best"]["candidates"]["lora_T1"]["pr_auc_real_dev"]
    assert vc["bert_best"]["chosen"] == "lora" and out["systems"]["lora_best"]["label"] == "LoRA final (= lora)"
    same = [r for r in out["secondary"] if (r["a"], r["b"]) == ("lora_best", "lora")][0]
    assert not same["available"] and "same system" in same["reason"]
    assert fa.choose_variants_only(root)["lora_best"]["chosen"] == "lora"
    rec_p = root / "results" / "final" / "variant_choice.json"
    rec = json.loads(rec_p.read_text())
    assert rec["choices"] == {"lora_best": "lora", "bert_best": "lora"}
    rec["choices"]["lora_best"] = "lora_T1"
    rec_p.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="the choice is made once"):
        fa.choose_variants_only(root)
    out = fa.run("dev_dry_run", root, n_boot=30, provenance=_prov())
    assert out["variant_choice"]["lora_best"]["record"]["matches"] is False
    assert any("variant_choice.json records 'lora_T1'" in w for w in out["warnings"])
    bad = json.loads(json.dumps(cfg))
    bad["primary"][0]["a"] = "lora_best"
    (root / "configs" / "final_analysis.yaml").write_text(yaml.safe_dump(bad, sort_keys=False))
    with pytest.raises(SystemExit, match="a best_of system"):
        fa.load_config(root / "configs" / "final_analysis.yaml")
