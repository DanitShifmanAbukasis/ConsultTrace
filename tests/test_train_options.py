"""Unit tests for the final-milestone training options (consulttrace.data.ablation and the trainers' loss/dtype helpers).

CPU only, toy data, no files written. Run:  PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_train_options.py
"""
from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from consulttrace.data import ablation as ab

HARD = ("INPATIENT_PLAN", "DONE_INPATIENT")


def _row(i: int, *, binary=0, type_="OTHER", planted=False, source="default", subtype=None, note=None, split="train",
         origin="synthetic") -> dict:
    return {"statement_id": f"s{i}", "note_id": note or f"n{i // 10}", "split": split, "source": origin, "binary": binary,
            "type": type_, "subtype": subtype, "planted": planted, "label_source": source, "section": "PLAN",
            "text": f"statement {i}", "prev_text": "", "next_text": ""}


def toy_train(seed: int = 0) -> list[dict]:
    """40 positives (8 relabelled by the KB correction), 32 planted look-alikes, 240 non-planted negatives, shuffled."""
    rows, i = [], 0
    subs = ["MED_START"] * 14 + ["FOLLOW_UP_TEST"] * 10 + ["RESTRICTION"] * 8
    for s in subs:
        rows.append(_row(i, binary=1, type_="CRITICAL", planted=True, source="planted", subtype=s)); i += 1
    for s in ["MED_START"] * 6 + ["FOLLOW_UP_TEST"] * 2:
        rows.append(_row(i, binary=1, type_="CRITICAL", planted=True, source="kb_correction_v1", subtype=s)); i += 1
    for t in ["HISTORY"] * 8 + ["RULED_OUT"] * 8 + ["DONE_INPATIENT"] * 8 + ["INPATIENT_PLAN"] * 8:
        rows.append(_row(i, type_=t, planted=True, source="planted")); i += 1
    for t, src in [("OTHER", "default")] * 200 + [("HISTORY", "section_rule")] * 30 + [("INPATIENT_PLAN", "audit")] * 10:
        rows.append(_row(i, type_=t, source=src)); i += 1
    random.Random(seed).shuffle(rows)
    return rows


def toy_dev() -> list[dict]:
    return [_row(1000 + i, binary=int(i % 7 == 0), split="dev") for i in range(60)]


def ids(rows) -> list[str]:
    return [r["statement_id"] for r in rows]


def test_bert_L_arms_same_size_and_positives():
    train = toy_train()
    wo, info_wo = ab.filter_train(train, "L_without")
    wi, info_wi = ab.filter_train(train, "L_with", match_seed=2026)
    assert len(wo) == len(wi) == len(train) - 32
    assert sum(r["binary"] for r in wo) == sum(r["binary"] for r in wi) == 40
    assert not any(ab.is_lookalike(r) for r in wo) and sum(ab.is_lookalike(r) for r in wi) == 32
    assert info_wi["n_dropped"] == 32 and set(info_wi["dropped_by_type"]) <= {"OTHER", "HISTORY", "INPATIENT_PLAN"}
    assert ids(ab.filter_train(train, "L_with", 2026)[0]) == ids(wi)            # seeded
    assert ids(ab.filter_train(train, "L_with", 7)[0]) != ids(wi)               # the seed matters
    assert ids(ab.filter_train(train, "no_distractors")[0]) == ids(wo)          # midterm filter = L_without


def test_lora_L_arms_matched_on_realized_examples():
    train, dev = toy_train(), toy_dev()
    kw = dict(seed=13, other_frac=0.25, n_valid=20, match_seed=2026)
    wo, va_wo, _ = ab.lora_realized(train, dev, train_filter="L_without", **kw)
    wi, va_wi, info = ab.lora_realized(train, dev, train_filter="L_with", **kw)
    assert len(wo) == len(wi) and sum(r["binary"] for r in wo) == sum(r["binary"] for r in wi) == 40
    for epochs in (1.0, 2.0):
        assert ab.lora_iters(len(wo), epochs, 16) == ab.lora_iters(len(wi), epochs, 16)
    assert ids(va_wo) == ids(va_wi) == ids(ab.v1_selection(train, dev, 13, 0.25, 20)[1])   # identical validation sample
    assert sum(ab.is_lookalike(r) for r in wi) == 32 and not any(ab.is_lookalike(r) for r in wo)
    neg_wo = {r["statement_id"] for r in wo if not r["binary"]}
    neg_wi = {r["statement_id"] for r in wi if ab.is_nonplanted_negative(r)}
    assert neg_wi < neg_wo and len(neg_wo) - len(neg_wi) == 32 == info["lookalikes"]           # nested swap
    with pytest.raises(ValueError, match="L matching impossible"):
        ab.lora_realized(train, dev, train_filter="L_with", seed=13, other_frac=0.05, n_valid=20)


def test_R1_R2_sizes_and_subtype_stratification():
    train = toy_train()
    r1, i1 = ab.filter_train(train, "R1")
    r2, i2 = ab.filter_train(train, "R2", match_seed=2026)
    assert i1["n_dropped"] == i2["n_dropped"] == 8 and len(r1) == len(r2)
    assert sum(r["binary"] for r in r1) == sum(r["binary"] for r in r2) == 32
    assert not any(r["label_source"] == "kb_correction_v1" for r in r1)
    assert sum(r["label_source"] == "kb_correction_v1" for r in r2) == 8              # R2 keeps the relabelled ones
    assert i2["dropped_positive_by_subtype"] == i1["dropped_positive_by_subtype"] == {"FOLLOW_UP_TEST": 2, "MED_START": 6}
    # a subtype with too few other positives: taken whole, the shortfall comes from the remaining other positives
    short = [r for r in train if not (r["subtype"] == "FOLLOW_UP_TEST" and r["label_source"] == "planted")]
    short.append(_row(5000, binary=1, type_="CRITICAL", planted=True, source="planted", subtype="FOLLOW_UP_TEST"))
    drop = ab.r2_drop(short, 2026)
    sub = Counter(r["subtype"] for r in drop)
    assert len(drop) == 8 and sub["FOLLOW_UP_TEST"] == 1 and sub["MED_START"] >= 6
    assert not any(r["label_source"] == "kb_correction_v1" for r in drop)


def test_lora_R_arms_differ_only_by_the_dropped_positives():
    train, dev = toy_train(), toy_dev()
    v1, va, _ = ab.lora_realized(train, dev, seed=14, other_frac=0.25, n_valid=20)
    r1, va1, _ = ab.lora_realized(train, dev, seed=14, other_frac=0.25, n_valid=20, train_filter="R1")
    r2, va2, _ = ab.lora_realized(train, dev, seed=14, other_frac=0.25, n_valid=20, train_filter="R2")
    assert len(r1) == len(r2) == len(v1) - 8 and ids(va1) == ids(va2) == ids(va)
    assert {r["statement_id"] for r in r1 if not r["binary"]} == {r["statement_id"] for r in v1 if not r["binary"]}


def test_real_fold_rows_builder_and_heldout():
    doc = ab.folds_document({"a": "core", "b": "core", "c": "other", "d": "other"}, seed=2026)
    real = [_row(i, binary=int(i % 9 == 0), type_=["OTHER", "HISTORY", "INPATIENT_PLAN", "OTHER"][(i // 4) % 4], note=n,
                 split="real_dev", origin="real") for i, n in enumerate("abcd" * 30)]
    real += [_row(900 + i, note="t", split="real_test", origin="real") for i in range(5)]
    rows, info = ab.real_fold_rows(real, 1, doc)
    assert {r["note_id"] for r in rows} == set(doc["folds"]["1"]) and all(r["split"] == "real_dev" for r in rows)
    assert info["heldout_notes"] == doc["folds"]["2"] and info["n_rows"] == len(rows) == 60
    idx = ab.heldout_index(real[:120], info)
    assert {real[i]["note_id"] for i in idx} == set(doc["folds"]["2"])
    bad = {**doc, "folds": {"1": doc["folds"]["1"] + ["t"], "2": doc["folds"]["2"]}}
    with pytest.raises(SystemExit, match="test firewall"):
        ab.real_fold_rows(real, 1, bad)
    kept = ab.lora_real_selection(rows, seed=13, other_frac=0.25)
    must = [r for r in rows if r["binary"] or r["type"] in ab.LOOKALIKE_TYPES]
    other = [r for r in rows if not r["binary"] and r["type"] == "OTHER"]
    assert set(ids(must)) <= set(ids(kept)) and 0 < len(kept) - len(must) < len(other)
    assert ids(ab.lora_real_selection(rows, seed=13, other_frac=0.25)) == ids(kept)


def test_oversampling_counts():
    train, dev = toy_train(), toy_dev()
    v1, va, _ = ab.lora_realized(train, dev, seed=13, other_frac=0.25, n_valid=20)
    os3, va3, info = ab.lora_realized(train, dev, seed=13, other_frac=0.25, n_valid=20, oversample_types=HARD,
                                      oversample_factor=3)
    c = Counter(ids(os3))
    hard = [r["statement_id"] for r in train if ab.is_lookalike(r) and r["type"] in HARD]
    assert all(c[s] == 3 for s in hard) and len(hard) == 16
    assert all(n == 1 for s, n in c.items() if s not in hard)
    assert len(os3) == len(v1) + 2 * 16 == len(v1) + info["oversample_extra_examples"]
    assert sum(r["binary"] for r in os3) == sum(r["binary"] for r in v1) and ids(va3) == ids(va)
    with pytest.raises(ValueError):
        ab.lora_realized(train, dev, seed=13, other_frac=0.25, n_valid=20, train_filter="L_with", oversample_factor=3)


def test_hard_negative_weights_and_weighted_loss():
    torch = pytest.importorskip("torch")
    from consulttrace.models.bert_classifier import weighted_ce
    train = toy_train()
    w = ab.example_weights(train, HARD, 3.0)
    for r, x in zip(train, w):
        expect = 3.0 if (r["planted"] and not r["binary"] and r["type"] in HARD) else 1.0   # not audit INPATIENT_PLAN
        assert x == expect
    assert sum(x == 3.0 for x in w) == 16
    g = torch.Generator().manual_seed(0)
    logits, y = torch.randn(12, 2, generator=g), torch.tensor([0, 1] * 6)
    cw = torch.tensor([1.0, 7.5])
    for ls in (0.0, 0.1):
        ref = torch.nn.CrossEntropyLoss(weight=cw, label_smoothing=ls)(logits, y)
        assert torch.allclose(weighted_ce(logits, y, cw, None, ls), ref, atol=1e-6)
        assert torch.allclose(weighted_ce(logits, y, cw, torch.ones(12), ls), ref, atol=1e-6)
    h = torch.tensor([3.0, 1.0] * 6)
    per = torch.nn.functional.cross_entropy(logits, y, weight=cw, reduction="none")
    assert torch.allclose(weighted_ce(logits, y, cw, h), (h * per).sum() / (h * cw[y]).sum(), atol=1e-6)


def test_fold_file_is_the_deterministic_output_of_its_rule():
    doc = json.loads(ab.FOLDS_FILE.read_text(encoding="utf-8"))
    groups = {n: v["specialty_group"] for n, v in doc["notes"].items()}
    assert len(groups) == 20 and doc["seed"] == 2026 and doc["k"] == 2
    assert json.dumps(ab.folds_document(groups), indent=1, ensure_ascii=False) + "\n" == ab.FOLDS_FILE.read_text(encoding="utf-8")
    shuffled = dict(random.Random(1).sample(sorted(groups.items()), len(groups)))
    assert ab.make_real_dev_folds(shuffled) == ab.make_real_dev_folds(groups)       # input order irrelevant
    f1, f2 = set(doc["folds"]["1"]), set(doc["folds"]["2"])
    assert len(f1) == len(f2) == 10 and not f1 & f2
    for g in set(groups.values()):
        n1 = sum(groups[n] == g for n in f1)
        assert abs(n1 - sum(groups[n] == g for n in f2)) <= 1                        # stratified
    assert ab.load_folds()["folds"] == doc["folds"]


def test_default_lora_path_is_the_v1_builder():
    from consulttrace.models.lora_qwen import build_training_set, to_example
    train, dev = toy_train(3), toy_dev()
    rng = random.Random(13)                                    # the v1 algorithm as it was written at the midterm
    keep = [r for r in train if r["binary"] or r["planted"] or rng.random() < 0.25]
    rng.shuffle(keep)
    valid = rng.sample(dev, min(20, len(dev)))
    rows, va, _ = ab.lora_realized(train, dev, seed=13, other_frac=0.25, n_valid=20)
    assert ids(rows) == ids(keep) and ids(va) == ids(valid)
    tr2, va2 = build_training_set(train, dev, 13, 0.25, 20)
    assert tr2 == [to_example(r) for r in keep] and va2 == [to_example(r) for r in valid]


def test_smoke_outputs_never_go_into_results():
    with pytest.raises(SystemExit):
        ab.out_root(None, smoke=True)
    with pytest.raises(SystemExit):
        ab.out_root("results/smoke", smoke=True)
    assert ab.out_root(None, smoke=False) == ab.RESULTS


def test_load_data_without_the_withheld_real_statements(tmp_path, capsys):
    """A public clone has no real statement files (MTSamples text): training still runs on the synthetic splits."""
    rows = [{"statement_id": f"s{i}", "note_id": "n", "split": sp, "binary": i % 2}
            for i, sp in enumerate(["train", "dev", "test"])]
    syn = tmp_path / "syn.jsonl"
    syn.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _, by_split, info = ab.load_data(str(syn), "label_set_that_does_not_exist", ["dev", "test"], ["real_dev", "real_test"])
    assert set(by_split) == {"dev", "test"}
    assert info["real_rows"] is None and info["real_sha256"] is None
    assert "not found" in capsys.readouterr().err
