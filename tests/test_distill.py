"""Experiment D (LLM distillation, amendment 5): pool construction, teacher-label conversion, the --add-pool-labels firewall
and the trainers' new options (--add-pool-labels, LoRA --score-splits).

CPU only, invented toy notes (no MTSamples text), no model loaded. Run:
    PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_distill.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from consulttrace.data import ablation as ab
from consulttrace.distill import labels as dl
from consulttrace.distill import pool as dp
from consulttrace.gen import prompts
from consulttrace.segment import SEGMENTER_VERSION

# ---- invented toy notes ---------------------------------------------------------------------------------------------
A1 = ("REASON FOR CONSULTATION: Evaluation of toy anemia.\n\nHISTORY OF PRESENT ILLNESS: This toy case has a long toy "
      "history of fatigue and pallor noted by the toy family.\n\nIMPRESSION AND PLAN:\n1. Iron deficiency "
      "suspected in this toy case.\n2. Recommend toy iron tablets twice daily with toy food.\n")
A2 = ("REASON FOR CONSULTATION: Evaluation of toy palpitations.\n\nHISTORY OF PRESENT ILLNESS: The toy patient reports "
      "intermittent palpitations over the last toy month without syncope or chest pain.\n\nIMPRESSION AND PLAN:\n1. Likely "
      "benign toy ectopy.\n2. Arrange a toy ambulatory monitor and see the patient in the toy clinic.\n")
P1 = ("CONSULTATION: Toy inpatient seen for toy edema.\n\nIMPRESSION:\nToy heart failure with reduced toy ejection "
      "fraction and toy volume overload.\n\nRECOMMENDATIONS:\n1. Start toy diuretic 20 mg daily for the toy edema.\n"
      "2. Daily toy weights and a strict toy fluid balance chart.\n")
P7 = ("REASON FOR CONSULTATION: Evaluation of toy kidney injury.\n\nIMPRESSION AND PLAN:\n1. Toy acute kidney injury, "
      "likely prerenal.\n2. Hold toy lisinopril and recheck toy creatinine.\n")
OTHER = "CONSULTATION: Another toy note about a toy rash.\n\nPLAN:\n1. Toy cream to the toy rash.\n"
TOY_TEXTS = (A1, A2, P1, P7, OTHER)

V2_SCOPE = {"exclude_outpatient": True, "exclude_screened_settings": ["outpatient"], "exclude_categories": ["Letters"]}
PROCESSED_SCHEMA = ["statement_id", "note_id", "source", "split", "specialty", "generator", "archetype_id", "note_format",
                    "specialty_group", "section", "text", "prev_text", "next_text", "position", "is_list_item", "binary",
                    "type", "subtype", "planted", "item_id", "matched_entity", "placed_in_plan", "label_source",
                    "original_type", "note_flags"]


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _note(i: str, text: str, **kw) -> dict:
    return {"id": i, "categories": kw.get("categories", ["Consult - History and Phy."]), "sample_name": f"toy {i}",
            "description": "toy", "text": text, "n_words": len(text.split()), "consult_like": kw.get("consult_like", True),
            "outpatient_cue": kw.get("outpatient_cue", False)}


@pytest.fixture()
def toy(tmp_path):
    """Toy corpus: two annotated notes (toy-1 real_dev, toy-2 real_test) and pool candidates covering every filter."""
    corpus = [_note("toy-1", A1), _note("toy-2", A2), _note("toy-11", P1),
              _note("toy-12", OTHER, outpatient_cue=True),                  # office note (corpus flag)
              _note("toy-13", OTHER.replace("rash", "itch")),                # screened as outpatient
              _note("toy-14", OTHER.replace("rash", "scar"), categories=["Letters"]),
              _note("toy-15", A2 + "An additional toy sentence about the toy diet.\n"),   # near-duplicate of a real_test note
              _note("toy-16", OTHER.replace("rash", "wart"), consult_like=False),
              _note("toy-17", P7)]
    meta = [{"id": "toy-1", "split": "real_dev", "specialty_group": "core"},
            {"id": "toy-2", "split": "real_test", "specialty_group": "other"}]
    real80 = [{"id": "toy-1", "split": "real_dev", "text": A1}, {"id": "toy-2", "split": "real_test", "text": A2}]
    screen = [{"id": "toy-1", "setting": "inpatient", "consulting_specialty": "hematology_oncology"},
              {"id": "toy-11", "setting": "inpatient", "consulting_specialty": "cardiology"},
              {"id": "toy-13", "setting": "outpatient", "consulting_specialty": "other:dermatology"}]
    paths = {"pool_path": _jsonl(tmp_path / "corpus.jsonl", corpus), "meta_path": _jsonl(tmp_path / "meta.jsonl", meta),
             "notes_path": _jsonl(tmp_path / "real80.jsonl", real80),
             "screening_path": _jsonl(tmp_path / "screen.jsonl", screen)}
    cfg = tmp_path / "gen_v2.yaml"
    cfg.write_text(yaml.safe_dump({"style_exemplars": {**V2_SCOPE, "min_words": 5, "exclude_timing_cues": False}}))
    return paths, cfg


# ---- pool ------------------------------------------------------------------------------------------------------------
def test_pool_scope_filters_and_near_duplicate_drop(toy):
    paths, _ = toy
    res = dp.build(V2_SCOPE, **paths)
    c = res["manifest"]["counts"]
    assert {k: c[k] for k in ("start", "after_exclude_outpatient", "after_exclude_screened_settings",
                              "after_exclude_categories", "near_duplicates_dropped", "kept_notes")} == \
        {"start": 6, "after_exclude_outpatient": 5, "after_exclude_screened_settings": 4, "after_exclude_categories": 3,
         "near_duplicates_dropped": 1, "kept_notes": 2}
    assert c["corpus_notes"] == 9 and c["annotated_notes_in_corpus"] == 2
    assert res["scoped_ids"] == ["toy-11", "toy-15", "toy-17"] and [n["id"] for n in res["notes"]] == ["toy-11", "toy-17"]
    (drop,) = res["manifest"]["dropped_near_duplicates"]
    assert drop["id"] == "toy-15" and drop["max_jaccard_to_annotated"] >= 0.5 and drop["nearest_annotated_split"] == "real_test"
    kept = {k["id"]: k for k in res["manifest"]["kept_notes"]}
    assert 0 < kept["toy-17"]["max_jaccard_to_annotated"] < 0.5          # shares only a stock opening phrase
    # the rule is ">= threshold": a note exactly at the threshold is dropped
    _, sh = dp.annotated_notes(paths["meta_path"], paths["notes_path"])
    j17, near = dp.max_jaccard(P7, sh)
    assert near in {"toy-1", "toy-2"} and round(j17, 4) == kept["toy-17"]["max_jaccard_to_annotated"]
    assert [n["id"] for n in dp.build(V2_SCOPE, threshold=j17, **paths)["notes"]] == ["toy-11"]
    assert dp.max_jaccard("a b c d e f g h", {"x": prompts._shingles("a b c d e f")}) == (0.5, "x")


def test_pool_statements_and_processed_rows(toy):
    paths, _ = toy
    res = dp.build(V2_SCOPE, **paths)
    st = [s for s in res["statements"] if s["note_id"] == "toy-11"]
    assert all(s["split"] == "pool" and s["segmenter"] == SEGMENTER_VERSION for s in res["statements"])
    assert not any(s["text"].rstrip().endswith(":") for s in st)                       # headers dropped
    assert [s["statement_id"] for s in st] == [f"toy-11#{s['idx']}" for s in st] and len(st) == 4
    proc = res["processed"]
    assert [r["statement_id"] for r in proc] == [s["statement_id"] for s in res["statements"]]
    assert all(list(r) == PROCESSED_SCHEMA for r in proc)
    assert all(r["binary"] is None and r["type"] is None and r["label_source"] is None and r["source"] == "real"
               for r in proc)
    p11 = [r for r in proc if r["note_id"] == "toy-11"]
    assert p11[0]["prev_text"] == "" and p11[1]["prev_text"] == p11[0]["text"] and p11[-1]["next_text"] == ""
    assert (p11[0]["specialty"], p11[0]["specialty_group"]) == ("cardiology", "core")
    assert proc[-1]["note_id"] == "toy-17" and proc[-1]["specialty"] is None                # not screened
    files = dp.outputs(res, {k: Path(f"/nowhere/{k}") for k in ("notes", "statements", "processed", "manifest")})
    manifest = files[Path("/nowhere/manifest")].decode("utf-8")
    assert not any(t.split("\n")[0] in manifest or "toy diuretic" in manifest for t in TOY_TEXTS)   # text-free
    assert json.loads(manifest)["annotated_id_check"]["pool_notes_among_annotated"] == 0


def test_pool_scope_set_is_the_exemplar_pool_scope_set(toy):
    paths, cfg = toy
    res = dp.build(V2_SCOPE, **paths)
    chk = dp.exemplar_check(res["scoped_ids"], [n["id"] for n in res["notes"]], cfg_path=cfg, **paths)
    assert chk["exemplar_pool_after_setting_and_category_filters"] == chk["distill_pool_after_scope_filters"] == 3
    assert chk["exemplar_source_notes"] == chk["exemplar_sources_in_scope_set"] >= 1
    with pytest.raises(SystemExit, match="exemplar pool"):
        dp.exemplar_check(res["scoped_ids"][:-1], [], cfg_path=cfg, **paths)


def test_committed_pool_manifest_is_consistent_and_text_free():
    if not dp.POOL_MANIFEST.exists():
        pytest.skip("no pool manifest (python -m consulttrace.distill.pool)")
    m = json.loads(dp.POOL_MANIFEST.read_text(encoding="utf-8"))
    c = m["counts"]
    assert c["after_scope_filters"] == dp.EXPECTED_AFTER_SCOPE == m["exemplar_pool_check"]["distill_pool_after_scope_filters"]
    assert c["kept_notes"] + c["near_duplicates_dropped"] == c["after_scope_filters"] == len(m["kept_notes"]) + len(
        m["dropped_near_duplicates"])
    assert c["statements"] == sum(k["n_statements"] for k in m["kept_notes"])
    assert not {k["id"] for k in m["kept_notes"]} & ab.annotated_note_ids()
    assert all(k["max_jaccard_to_annotated"] < dp.NEAR_DUPLICATE for k in m["kept_notes"])
    assert "text" not in json.dumps(m["kept_notes"]) and m["segmenter"] == SEGMENTER_VERSION


# ---- teacher labels --------------------------------------------------------------------------------------------------
def _pool_rows() -> list[dict]:
    rows = []
    for nid, n in (("toy-11", 3), ("toy-17", 2), ("toy-21", 2)):
        for i in range(n):
            rows.append({"statement_id": f"{nid}#{i + 1}", "note_id": nid, "source": "real", "split": "pool",
                         "text": f"toy statement {i}", "binary": None, "type": None, "subtype": None, "label_source": None})
    return rows


def _preds(answers: dict, parse_failed=()) -> list[dict]:
    return [{"statement_id": f"{nid}#{i + 1}", "note_id": nid, "score": None, "pred": y, "parse_failed": nid in parse_failed}
            for nid, ys in answers.items() for i, y in enumerate(ys)]


def test_label_conversion_counts_and_missing_notes():
    rows = _pool_rows()
    preds = _preds({"toy-11": [0, 1, 0], "toy-17": [1, 1]})
    with pytest.raises(SystemExit, match="1 pool note"):
        dl.convert(rows, preds)                                                 # toy-21 has no prediction
    out, info = dl.convert(rows, preds, allow_missing_notes=True)
    assert [r["statement_id"] for r in out] == [r["statement_id"] for r in rows if r["note_id"] != "toy-21"]
    assert [r["binary"] for r in out] == [0, 1, 0, 1, 1] and [r["type"] for r in out][:2] == ["OTHER", "CRITICAL"]
    assert {r["label_source"] for r in out} == {dl.LABEL_SOURCE} and all(r["split"] == "pool" for r in out)
    assert (info["notes"], info["statements"], info["positives"], info["statements_dropped"]) == (2, 5, 3, 2)
    assert info["positives_per_note"]["histogram"] == {"1": 1, "2": 1}
    assert info["notes_dropped"] == [{"note_id": "toy-21", "n_statements": 2, "reason": "no teacher prediction"}]
    # an unparseable reply (llm_prompt: pred 0 for every statement) counts as a missing prediction
    preds_pf = _preds({"toy-11": [0, 0, 0], "toy-17": [1, 1], "toy-21": [0, 1]}, parse_failed={"toy-11"})
    with pytest.raises(SystemExit, match="no usable"):
        dl.convert(rows, preds_pf)
    out, info = dl.convert(rows, preds_pf, allow_missing_notes=True)
    assert info["notes_dropped"][0]["note_id"] == "toy-11" and info["positives"] == 3 and info["notes"] == 2
    full, info = dl.convert(rows, _preds({"toy-11": [0, 1, 0], "toy-17": [1, 1], "toy-21": [0, 0]}))
    assert len(full) == 7 and info["positives_per_note"]["notes_without_positive"] == 1 and not info["notes_dropped"]


def test_label_conversion_refuses_stale_or_foreign_predictions():
    rows = _pool_rows()
    with pytest.raises(SystemExit, match="not a statement of the pool"):
        dl.convert(rows, _preds({"toy-11": [0, 1, 0, 1]}), allow_missing_notes=True)       # toy-11#4 does not exist
    with pytest.raises(SystemExit, match="predicted 2 of its 3"):
        dl.convert(rows, _preds({"toy-11": [0, 1]}), allow_missing_notes=True)
    with pytest.raises(SystemExit, match="unlabelled pool file"):
        dl.convert([{**rows[0], "binary": 1}], _preds({"toy-11": [1]}))
    with pytest.raises(SystemExit, match="not the registered zero-shot"):
        dl.check_teacher_config({**dl.TEACHER, "mode": "few"})
    with pytest.raises(SystemExit, match="system prompt differs"):
        dl.check_teacher_config({**dl.TEACHER, "system_prompt": "X"}, {"system_prompt": "Y"})


def test_labels_main_writes_rows_and_text_free_summary(tmp_path):
    rows = _pool_rows()
    pool = _jsonl(tmp_path / "pool_statements.jsonl", rows)
    tdir = tmp_path / "teacher" / "llama70b_zero_pool"
    tdir.mkdir(parents=True)
    _jsonl(tdir / "pool.jsonl", _preds({"toy-11": [0, 1, 0], "toy-17": [1, 1], "toy-21": [0, 0]}))
    sig = {n: dl.statements_sig([r for r in rows if r["note_id"] == n]) for n in ("toy-11", "toy-17", "toy-21")}
    _jsonl(tdir / "raw_responses.jsonl", [{"split": "pool", "note_id": n, "prompt_version": "llm_baseline_v1",
                                           "statements_sig": s, "n_statements": 3 if n == "toy-11" else 2,
                                           "response": "[2] toy reply", "parsed": [2], "truncated_or_empty": False}
                                          for n, s in sig.items()])
    cfg = {**dl.TEACHER, "repo": "toy/llama", "system_prompt": "toy system prompt", "parse_failures": 0,
           "max_notes_per_split": 0}
    (tdir / "config.json").write_text(json.dumps(cfg))
    reg = tmp_path / "registered.json"
    reg.write_text(json.dumps({"system_prompt": "toy system prompt"}))
    out, summ = tmp_path / "pool_statements_toy.jsonl", tmp_path / "summary.json"
    argv = ["--teacher-dir", str(tdir), "--pool", str(pool), "--out", str(out), "--summary", str(summ),
            "--registered-config", str(reg)]
    dl.main(argv)
    got = [json.loads(line) for line in open(out)]
    assert [r["binary"] for r in got] == [0, 1, 0, 1, 1, 0, 0] and len(got) == 7
    s = json.loads(summ.read_text())
    assert (s["notes"], s["statements"], s["positives"]) == (3, 7, 3) and s["teacher"]["system_prompt_equals_registered_run"]
    assert s["raw_responses"]["notes_with_reply"] == 3 and set(s["inputs"]) and set(s["outputs"])
    assert "toy statement" not in summ.read_text() and "toy reply" not in summ.read_text()
    rows_loaded, info = ab.load_pool_rows(str(out), annotated_ids={"toy-1", "toy-2"})   # the trainers accept the output
    assert info["n_rows"] == 7 and info["n_pos"] == 3 and info["n_notes"] == 3
    _jsonl(tdir / "pool.jsonl", _preds({"toy-11": [1, 1, 1], "toy-17": [1, 1], "toy-21": [0, 0]}))
    with pytest.raises(SystemExit, match="exists with other labels"):
        dl.main(argv)                                                           # labels never change silently
    dl.main(argv + ["--force"])
    _jsonl(tdir / "raw_responses.jsonl", [{"split": "pool", "note_id": "toy-11", "statements_sig": "stale", "n_statements": 3,
                                           "parsed": [1], "truncated_or_empty": False}])
    with pytest.raises(SystemExit, match="different statement list"):
        dl.main(argv + ["--force"])


# ---- trainer loader: --add-pool-labels firewall ------------------------------------------------------------------------
def _labelled(**kw) -> list[dict]:
    return [{**r, "binary": int(r["statement_id"].endswith("#2")), "type": "OTHER", **kw} for r in _pool_rows()]


def test_add_pool_labels_firewall(tmp_path):
    ann = {"toy-1", "toy-2"}
    good = _jsonl(tmp_path / "good.jsonl", _labelled())
    rows, info = ab.load_pool_rows(str(good), annotated_ids=ann)
    assert len(rows) == info["n_rows"] == 7 and info["n_pos"] == 3 and info["n_notes"] == 3
    assert info["label_file"] == str(good) and len(info["label_sha256"]) == 64
    cases = {"outside split": _labelled(split="real_dev"),
             "annotated real note": [{**r, "note_id": "toy-2"} if i == 0 else r for i, r in enumerate(_labelled())],
             "without a 0/1 label": [{**r, "binary": None} if i == 3 else r for i, r in enumerate(_labelled())],
             "duplicate statement ids": _labelled() + _labelled()[:1]}
    for msg, bad in cases.items():
        with pytest.raises(SystemExit, match=msg):
            ab.load_pool_rows(str(_jsonl(tmp_path / "bad.jsonl", bad)), annotated_ids=ann)
    assert ab.pool_label_path("llama70b") == ab.ROOT / "data" / "processed" / "pool_statements_llama70b.jsonl"
    with pytest.raises(SystemExit, match="label-set name"):
        ab.pool_label_path("../real_statements_silver")
    with pytest.raises(SystemExit, match="does not exist"):
        ab.load_pool_rows("no_such_teacher", annotated_ids=ann)
    assert len(ab.annotated_note_ids()) == 80                                  # the real list (ids only)
    _jsonl(tmp_path / "r80.jsonl", [{"id": "toy-1", "text": "x"}])
    _jsonl(tmp_path / "m.jsonl", [{"id": "toy-2", "split": "real_test"}])
    assert ab.annotated_note_ids(tmp_path / "r80.jsonl", tmp_path / "m.jsonl") == {"toy-1", "toy-2"}
    (tmp_path / "noid.jsonl").write_text('{"text": "x", "id": "toy-9"}\n')
    with pytest.raises(SystemExit, match="does not start with its id"):
        ab.annotated_note_ids(tmp_path / "noid.jsonl", tmp_path / "missing.jsonl")


def test_pool_rows_enter_training_like_the_S_rows():
    train = [{"statement_id": f"s{i}", "note_id": f"n{i // 10}", "split": "train", "source": "synthetic",
              "binary": int(i % 10 == 0), "type": "CRITICAL" if i % 10 == 0 else "OTHER", "planted": i % 10 == 0}
             for i in range(200)]
    dev = [{**r, "statement_id": f"d{i}", "split": "dev"} for i, r in enumerate(train[:60])]
    pool = [{**r, "source": "real", "split": "pool", "planted": False} for r in _labelled()]
    rows, info = ab.bert_train_rows(train, real_rows=pool)
    assert rows[:200] == train and rows[200:] == pool and info["final"]["n_real"] == 7 and info["final"]["n_real_pos"] == 3
    v1, va, _ = ab.lora_realized(train, dev, seed=13, other_frac=0.25, n_valid=20)
    d, vd, _ = ab.lora_realized(train, dev, seed=13, other_frac=0.25, n_valid=20, real_rows=pool)
    pool_ids = {r["statement_id"] for r in pool}
    assert [r["statement_id"] for r in vd] == [r["statement_id"] for r in va]          # v1 validation sample
    assert {r["statement_id"] for r in d} - pool_ids == {r["statement_id"] for r in v1}  # synthetic part = v1's
    assert {r["statement_id"] for r in pool if r["binary"]} <= {r["statement_id"] for r in d}   # every pool positive


# ---- trainers: options, refusals, defaults ----------------------------------------------------------------------------
BERT_V1_DEFAULTS = {"add_real_fold": None, "base": "emilyalsentzer/Bio_ClinicalBERT", "batch_size": 32, "device": "auto",
                    "epochs": 3, "hard_neg_types": "INPATIENT_PLAN,DONE_INPATIENT", "hard_neg_weight": 1.0,
                    "label_smoothing": 0.0, "lr": 2e-05, "match_seed": 2026, "max_len": 160, "name": "bioclinicalbert",
                    "out_root": None, "predict_only": False, "real_labels": "silver", "real_train_labels": "panel_dev",
                    "seed": 13, "smoke": False, "synthetic_data": "data/processed/synthetic_statements.jsonl",
                    "train_filter": ""}
LORA_V1_DEFAULTS = {"adapter_from": None, "add_real_fold": None, "batch_size": 16, "dropout": 0.0, "epochs": 1.0,
                    "invariance_check": 0, "lr": 0.0001, "match_seed": 2026, "model": "qwen2.5-1.5b", "n_valid": 800,
                    "name": "qwen2.5-1.5b_lora", "no_adapter": False, "num_layers": 16, "other_frac": 0.25, "out_root": None,
                    "oversample_factor": 1, "oversample_types": "INPATIENT_PLAN,DONE_INPATIENT", "rank": 8,
                    "real_labels": "silver", "real_train_labels": "panel_dev", "scale": 20.0, "score_batch_size": 16,
                    "score_dtype": "float32", "seed": 13, "skip_train": False, "smoke": False,
                    "synthetic_data": "data/processed/synthetic_statements.jsonl", "train_filter": ""}
ALL_SPLITS = ["dev", "test_id", "test_ood_generator", "test_ood_specialty", "real_dev", "real_test"]


def test_trainer_defaults_unchanged():
    pytest.importorskip("torch")
    from consulttrace.models import bert_classifier as bc
    from consulttrace.models import lora_qwen as lq
    b = vars(bc.build_parser().parse_args([]))
    assert b == {**BERT_V1_DEFAULTS, "add_pool_labels": None}
    q = vars(lq.build_parser().parse_args([]))
    assert q == {**LORA_V1_DEFAULTS, "add_pool_labels": None, "score_splits": ",".join(ALL_SPLITS)}
    assert lq.parse_score_splits(q["score_splits"]) == ALL_SPLITS


def test_score_splits_validation():
    from consulttrace.models import lora_qwen as lq
    assert lq.parse_score_splits("real_test, real_dev,dev") == ["dev", "real_dev", "real_test"]
    for spec, msg in (("dev,real_test", "must include"), ("real_dev,real_test", "must include"), ("", "must include"),
                      ("dev,real_dev,test", "unknown split")):
        with pytest.raises(SystemExit, match=msg):
            lq.parse_score_splits(spec)
        with pytest.raises(SystemExit, match=msg):
            lq.main(["--score-splits", spec])


def test_lora_scores_only_the_requested_splits(monkeypatch):
    from consulttrace.models import lora_qwen as lq

    class Loaded(Exception):
        pass

    def fake_load_data(synthetic_data, real_labels, syn_splits, real_splits):
        raise Loaded(list(syn_splits), list(real_splits))

    monkeypatch.setattr(lq, "load_data", fake_load_data)
    with pytest.raises(Loaded) as e:
        lq.main(["--score-splits", "dev,real_dev,real_test"])
    assert e.value.args == (["dev"], ["real_dev", "real_test"])
    with pytest.raises(Loaded) as e:
        lq.main([])
    assert e.value.args == (ALL_SPLITS[:4], ALL_SPLITS[4:])                       # default: every split, as before


def test_pool_labels_and_real_fold_exclude_each_other():
    pytest.importorskip("torch")
    from consulttrace.models import bert_classifier as bc
    from consulttrace.models import lora_qwen as lq
    for main in (bc.main, lq.main):
        with pytest.raises(SystemExit, match="exclude each other"):
            main(["--add-pool-labels", "llama70b", "--add-real-fold", "1"])
    with pytest.raises(SystemExit, match="train nothing"):
        lq.main(["--no-adapter", "--add-pool-labels", "llama70b"])


def test_partial_lora_folder_is_readable_downstream(tmp_path):
    """A LoRA run with --score-splits dev,real_dev,real_test writes only those files; the freeze manifest and the final
    analysis (the only readers of such folders) need nothing else."""
    import numpy as np

    from consulttrace.baselines.run_classic import write_preds
    from consulttrace.eval.final_analysis import PredStore
    from consulttrace.real.systems_freeze import describe_system
    rows = {sp: [{"statement_id": f"{sp}-{i}", "note_id": f"{sp}-n"} for i in range(4)] for sp in ("dev", "real_dev", "real_test")}
    pred = tmp_path / "results" / "predictions"
    write_preds("lora_toy", rows, {sp: np.linspace(0, 1, 4) for sp in rows}, 0.5, 0.4,
                {"model": "lora_toy", "scored_splits": list(rows)}, pred_root=pred)
    assert sorted(p.name for p in (pred / "lora_toy").iterdir()) == ["config.json", "dev.jsonl", "real_dev.jsonl", "real_test.jsonl"]
    assert sorted(p.name for p in (pred / "lora_toy@realdev").iterdir()) == ["config.json", "real_dev.jsonl", "real_test.jsonl"]
    assert describe_system(pred / "lora_toy@realdev")["splits"] == ["real_dev", "real_test"]
    store = PredStore(tmp_path, {"dev", "real_dev"})
    assert store.synthetic_source("lora_toy@realdev") == "lora_toy" and len(store.rows("lora_toy@realdev", "real_dev")) == 4
