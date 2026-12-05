"""Select the 80 real MTSamples notes for annotation, assign dev/test splits, and write statement files.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.select
Outputs (data/real/):
    real80.jsonl              selected notes (text, screening judgments, specialty group, split)
    real80_statements.jsonl   one row per statement (non-header) with id "<note_id>#<idx>"
    annotation/batch_<k>.md   annotator-facing views (20 notes per batch, statements numbered)
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

from consulttrace.kb import CORE_SPECIALTIES, HELDOUT_SPECIALTIES
from consulttrace.segment import segment_note

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
EXCLUDE = {"mts-3047": "garbled transcription in the plan section"}
SEED = 20261128


def group_of(spec: str) -> str:
    if spec in CORE_SPECIALTIES:
        return "core"
    if spec in HELDOUT_SPECIALTIES:
        return "heldout"
    return "other"


def main() -> None:
    import sys
    if (REAL / "real80.jsonl").exists() and "--force" not in sys.argv:
        raise SystemExit("data/real is frozen (annotated): select would overwrite real80*.jsonl and the annotators' batch views "
                         "(and drop the re-segmentation fields). Pass --force only to rebuild from scratch in a copy.")
    screen = {json.loads(l)["id"]: json.loads(l) for l in open(REAL / "screening" / "screen_all.jsonl")}
    cands = {json.loads(l)["id"]: json.loads(l) for l in open(REAL / "candidates.jsonl")}
    chosen = [i for i, s in screen.items() if s["include"] == "yes"]
    chosen += [i for i, s in screen.items() if s["include"] == "maybe" and i not in EXCLUDE]
    rng = np.random.default_rng(SEED)
    notes = []
    for i in chosen:
        c, s = cands[i], screen[i]
        notes.append({
            "id": i, "sample_name": c["sample_name"], "description": c["description"], "categories": c["categories"],
            "specialty": s["consulting_specialty"], "specialty_group": group_of(s["consulting_specialty"]),
            "setting": s["setting"], "note_kind": s["note_kind"], "screen_include": s["include"],
            "est_post_discharge_recs": s["est_post_discharge_recs"], "est_inpatient_plan_recs": s["est_inpatient_plan_recs"],
            "text": c["text"], "raw_text": c["raw_text"], "n_words": c["n_words"],
        })
    # stratified dev/test split (20 dev): strata = specialty group x has post-discharge recs
    strata = collections.defaultdict(list)
    for n in notes:
        strata[(n["specialty_group"], n["est_post_discharge_recs"] > 0)].append(n)
    n_dev_total = 20
    dev_ids = set()
    keys = sorted(strata)
    quotas = {k: int(round(n_dev_total * len(strata[k]) / len(notes))) for k in keys}
    while sum(quotas.values()) > n_dev_total:
        quotas[max(quotas, key=quotas.get)] -= 1
    while sum(quotas.values()) < n_dev_total:
        quotas[max(keys, key=lambda k: len(strata[k]) - quotas[k])] += 1
    for k in keys:
        ids = sorted(n["id"] for n in strata[k])
        rng.shuffle(ids)
        dev_ids.update(ids[: quotas[k]])
    for n in notes:
        n["split"] = "real_dev" if n["id"] in dev_ids else "real_test"
    notes.sort(key=lambda n: int(n["id"].split("-")[1]))
    with open(REAL / "real80.jsonl", "w", encoding="utf-8") as fh:
        for n in notes:
            fh.write(json.dumps(n, ensure_ascii=False) + "\n")
    rows = []
    for n in notes:
        for st in segment_note(n["text"]):
            if st.is_header:
                continue
            rows.append({"statement_id": f"{n['id']}#{st.idx}", "note_id": n["id"], "idx": st.idx, "start": st.start,
                         "end": st.end, "text": st.text, "section": st.section, "is_list_item": st.is_list_item,
                         "split": n["split"], "specialty": n["specialty"], "specialty_group": n["specialty_group"]})
    with open(REAL / "real80_statements.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    # annotator-facing batches (order shuffled with a fixed seed so batches mix specialties)
    ann = REAL / "annotation"
    ann.mkdir(exist_ok=True)
    order = [n["id"] for n in notes]
    rng.shuffle(order)
    by_note = collections.defaultdict(list)
    for r in rows:
        by_note[r["note_id"]].append(r)
    nmap = {n["id"]: n for n in notes}
    batches = [order[i:i + 20] for i in range(0, len(order), 20)]
    for k, ids in enumerate(batches, 1):
        with open(ann / f"batch_{k}.md", "w", encoding="utf-8") as fh:
            fh.write(f"# Annotation batch {k} — {len(ids)} notes, {sum(len(by_note[i]) for i in ids)} statements\n\n")
            for i in ids:
                n = nmap[i]
                fh.write(f"## NOTE {i}  ({n['sample_name']}; consultant: {n['specialty']})\n\n")
                fh.write("Full text:\n```\n" + n["text"] + "\n```\n\nStatements to label:\n")
                for r in by_note[i]:
                    fh.write(f"- [{r['statement_id']}] ({r['section'] or '-'}) {r['text']}\n")
                fh.write("\n")
        (ann / f"batch_{k}_ids.json").write_text(json.dumps({"notes": ids, "statements": [r["statement_id"] for i in ids for r in by_note[i]]}, indent=1))
    c = collections.Counter((n["specialty_group"], n["split"]) for n in notes)
    print(f"selected {len(notes)} notes, {len(rows)} statements; batches={len(batches)}")
    print(dict(c))
    print(collections.Counter(n["specialty"] for n in notes).most_common())


if __name__ == "__main__":
    main()
