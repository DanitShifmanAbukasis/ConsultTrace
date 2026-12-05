"""Draw a fixed, stratified sample of FINAL synthetic notes for manual (agent-assisted) review.

Strata (60 notes): train × {gemma, gpt-oss} 12 + 12; dev/test_id × {gemma, gpt-oss} 6 + 6; test_ood_specialty × {gemma, gpt-oss} 6 + 6;
test_ood_generator (qwen) 12.

Two-stage blind review protocol:
  --blind  writes reviews/testing_agents/qa_synthetic_sample_blind.md (numbered statements + sections, NO labels) and
           the sampled ids (qa_synthetic_sample.json); the reviewer labels this first.
  --key    writes reviews/testing_agents/qa_synthetic_sample_key.md (planted items, final labels, KB corrections,
           audit repairs) - generated only after the blind pass is saved.

Usage: PYTHONPATH=src .venv/bin/python scripts/sample_for_review.py --blind | --key
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "data" / "synthetic" / "v1"
OUT = ROOT / "reviews" / "testing_agents"
STRATA = [("train", "gemma-4-26b-a4b", 12), ("train", "gpt-oss-120b", 12),
          ("dev|test_id", "gemma-4-26b-a4b", 6), ("dev|test_id", "gpt-oss-120b", 6),
          ("test_ood_specialty", "gemma-4-26b-a4b", 6), ("test_ood_specialty", "gpt-oss-120b", 6),
          ("test_ood_generator", "qwen3.6-35b-a3b", 12)]


def sample(scen: dict) -> list[dict]:
    notes = [json.loads(l) for l in open(V / "notes_final.jsonl")]
    notes = [n for n in notes if n.get("final_status") == "keep"]
    rng = random.Random(20261128)
    chosen = []
    for splits, gen, k in STRATA:
        pool = sorted([n for n in notes if scen[n["note_id"]]["split"] in splits.split("|") and n["generator"] == gen],
                      key=lambda n: n["note_id"])
        rng.shuffle(pool)
        chosen += pool[:k]
    return chosen


def write_blind(chosen: list[dict], scen: dict) -> None:
    with open(OUT / "qa_synthetic_sample_blind.md", "w", encoding="utf-8") as fh:
        fh.write(f"# Synthetic notes for blind review - {len(chosen)} notes (fixed seed; labels withheld)\n\n")
        for n in chosen:
            s = scen[n["note_id"]]
            fh.write(f"## {n['note_id']} · specialty {s['specialty']} · admission: {s['admission_context']}\n\n")
            fh.write("Statements (id | section | text):\n")
            for st in n["statements"]:
                fh.write(f"- {n['note_id']}#{st['idx']} | {st['section'] or '-'} | {st['text']}\n")
            fh.write("\n")
    (OUT / "qa_synthetic_sample.json").write_text(json.dumps([n["note_id"] for n in chosen], indent=1))
    print(f"blind sample of {len(chosen)} notes -> {OUT / 'qa_synthetic_sample_blind.md'}")


def write_key(chosen: list[dict], scen: dict) -> None:
    ids = json.loads((OUT / "qa_synthetic_sample.json").read_text())
    assert ids == [n["note_id"] for n in chosen], "sample changed since the blind pass"
    with open(OUT / "qa_synthetic_sample_key.md", "w", encoding="utf-8") as fh:
        fh.write(f"# Answer key for the blind review - {len(chosen)} notes\n\n")
        for n in chosen:
            s = scen[n["note_id"]]
            fh.write(f"## {n['note_id']} · {s['split']} · {n['generator']} · {s['archetype_id']}\n\n")
            fh.write("Planted items (final label | content):\n")
            for it in n["items"]:
                corr = f" [KB-corrected from {it['label_v1']}, rule {it['kb_correction']}]" if it.get("kb_correction") else ""
                fh.write(f"- {it['item_id']} | {it['label']}{'/' + it['type'] if it['label'] == 'CRITICAL' else ''}{corr} | {it['content']}\n")
            if n.get("repaired_deleted_sentences"):
                fh.write(f"\nSentences deleted by the audit repair: {n['repaired_deleted_sentences']}\n")
            fh.write("\nStatements (id | final label | provenance | section | text):\n")
            flips = {f["idx"]: f for f in n.get("audit_item_flips") or []}
            for st in n["statements"]:
                lab = "CRITICAL" if st["binary"] else st["type"]
                mark = f"planted {st['item_id']}" if st.get("item_id") else st.get("label_source", "default")
                if st.get("label_source") == "kb_correction_v1":
                    mark += f" (was {'CRITICAL' if st.get('binary_v1') else st.get('type_v1')})"
                if st["idx"] in flips:  # cross-family audit judged the opposite binary class (kept, flagged; D23)
                    mark += f"; audit judged {flips[st['idx']]['judged']}"
                fh.write(f"- {n['note_id']}#{st['idx']} | {lab} | {mark} | {st['section'] or '-'} | {st['text']}\n")
            fh.write("\n")
    print(f"key -> {OUT / 'qa_synthetic_sample_key.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--blind", action="store_true")
    g.add_argument("--key", action="store_true")
    a = ap.parse_args()
    scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(V / "scenarios.jsonl")}
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = sample(scen)
    write_blind(chosen, scen) if a.blind else write_key(chosen, scen)


if __name__ == "__main__":
    main()
