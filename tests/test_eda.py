"""CPU-light checks of the EDA outputs the midterm deck reads (no embeddings, no LLM, nothing written).

Run:  cd ConsultTrace && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_eda.py
(after `python -m consulttrace.eda.run_all` has written reports/eda/).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from consulttrace.eda.difficulty import DEV_SETS, prediction_files
from consulttrace.eda.slides import forbidden_terms
from consulttrace.eda.util import missing_deck_keys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "eda"
SLIDE_SIZES = {"s_funnel": (5.6, 4.6), "s_balance": (5.8, 2.6), "s_note_length": (8.2, 3.2), "s_note_length_half": (6.0, 2.5),
               "s_label_mix": (12.0, 3.6), "s_cue_words": (8.2, 3.2), "s_shortcut_probes": (6.0, 3.6), "s_agreement": (5.0, 4.4),
               "s_embedding": (5.5, 4.4), "s_difficulty_fp": (8.2, 3.6)}


@pytest.fixture(scope="module")
def stats() -> dict:
    p = OUT / "eda_stats.json"
    if not p.exists():
        pytest.skip("reports/eda/eda_stats.json not written yet (run consulttrace.eda.run_all)")
    return json.loads(p.read_text())


def test_deck_keys_present(stats):
    assert missing_deck_keys(stats, embeddings=stats["snapshot"]["embeddings"]) == []


def test_slide_figures_size_font_and_names(stats):
    from PIL import Image
    recs = {r["name"]: r for r in stats["slides"]}
    for name, (w, h) in SLIDE_SIZES.items():
        if name == "s_embedding" and not stats["snapshot"]["embeddings"]:
            continue
        r = recs[name]
        assert Image.open(OUT / r["file"]).size == (round(w * 200), round(h * 200)), name
        assert r["min_font_pt"] >= 14, name
        assert not r["forbidden_terms"], (name, r["forbidden_terms"])


def test_forbidden_slide_names():
    assert forbidden_terms(["IN-HOSPITAL PLAN", "DONE IN HOSPITAL", "Syn. test", "Real test", "Held-out writer", "TF-IDF + LR"]) == []
    for bad in ("INPATIENT_PLAN", "INPATIENT PLAN", "DONE INPATIENT", "OOD-gen", "test · Gemma", "ID"):
        assert forbidden_terms([bad]), bad


def test_difficulty_reads_development_predictions_only():
    use, other = prediction_files(ROOT / "results" / "predictions")
    assert all(p.stem in DEV_SETS for p in use)
    assert not any(Path(o).stem in DEV_SETS for o in other)


def test_difficulty_stats_dev_only(stats):
    d = stats["difficulty"]
    assert {o["split"] for o in d["overall"]} <= set(DEV_SETS)
    assert {x["split"] for x in d["slices"]} <= set(DEV_SETS)


def test_readme_has_no_absolute_path():
    p = OUT / "README.md"
    if not p.exists():
        pytest.skip("README not written yet")
    assert "/Users/" not in p.read_text()
