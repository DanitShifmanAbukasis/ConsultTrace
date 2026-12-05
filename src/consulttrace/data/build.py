"""Build statement-level datasets (synthetic + real) used by every model and analysis.

Synthetic: validated notes (deterministic checks passed) minus notes excluded by the second-model audit.
Real: the 80 MTSamples notes with adjudicated silver labels (and gold labels when the team's verification exists).

Each row = one statement with its note context. Fields:
  statement_id, note_id, source (synthetic|real), split, specialty, generator, archetype_id, section, text,
  prev_text, next_text, position (0..1 within the note), is_list_item, binary (1 = CRITICAL), type (CRITICAL or
  non-critical type), subtype, planted (synthetic item), item_id, matched_entity, placed_in_plan, label_source

KB label corrections (configs/kb/corrections_v1.jsonl, see gen/kb_corrections.py) are already applied in
notes_final.jsonl (label_source "kb_correction_v1"; the original type is kept in `original_type`).

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.data.build --synthetic data/synthetic/v1 [--real-labels silver|gold]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"


def _rows_for_note(note_id: str, stmts: list[dict], meta: dict) -> list[dict]:
    out = []
    n = len(stmts)
    for i, s in enumerate(stmts):
        out.append({
            "statement_id": f"{note_id}#{s['idx']}", "note_id": note_id, **meta,
            "section": s.get("section") or "", "text": s["text"],
            "prev_text": stmts[i - 1]["text"] if i > 0 else "", "next_text": stmts[i + 1]["text"] if i + 1 < n else "",
            "position": i / max(1, n - 1), "is_list_item": bool(s.get("is_list_item")),
            "binary": int(s["binary"]), "type": s["type"], "subtype": s.get("subtype"),
            "planted": bool(s.get("item_id")), "item_id": s.get("item_id"),
            "matched_entity": s.get("matched_entity"), "placed_in_plan": s.get("placed_in_plan"),
            "label_source": s.get("label_source"), "original_type": s.get("original_type"),
            "note_flags": meta.get("note_flags", []),
        })
    return out


def build_synthetic(syn_dir: Path) -> list[dict]:
    scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(syn_dir / "scenarios.jsonl")}
    notes = [json.loads(l) for l in open(syn_dir / "notes_final.jsonl")]
    rows = []
    for n in notes:
        if n.get("final_status") != "keep":
            continue
        s = scen[n["note_id"]]
        items = {it["item_id"]: it for it in n["items"]}
        stmts = []
        for st in n["statements"]:
            st = dict(st)
            it = items.get(st.get("item_id")) if st.get("item_id") else None
            if it:
                st["subtype"] = it["type"] if it["label"] == "CRITICAL" else None
                st["matched_entity"] = it.get("matched_entity")
                st["placed_in_plan"] = it.get("placed_in_plan")
            if st.get("label_source") == "kb_correction_v1":
                st["original_type"] = st.get("type_v1")
            stmts.append(st)
        meta = {"source": "synthetic", "split": s["split"], "specialty": s["specialty"], "generator": n["generator"],
                "archetype_id": s["archetype_id"], "note_format": s["style"]["format"], "note_flags": n.get("flags", [])}
        rows += _rows_for_note(n["note_id"], stmts, meta)
    return rows


def build_real(label_set: str = "silver") -> list[dict]:
    real = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "real" / "real80.jsonl")}
    stm = [json.loads(l) for l in open(ROOT / "data" / "real" / "real80_statements.jsonl")]
    lab_path = ROOT / "data" / "real" / "labels" / f"real80_{label_set}.jsonl"
    labels = {json.loads(l)["statement_id"]: json.loads(l) for l in open(lab_path)}
    by_note = collections.defaultdict(list)
    for s in stm:
        lab = labels[s["statement_id"]]
        by_note[s["note_id"]].append({"idx": s["idx"], "text": s["text"], "section": s["section"],
                                      "is_list_item": s["is_list_item"], "binary": int(lab["label"] == "CRITICAL"),
                                      "type": lab["label"], "subtype": lab.get("subtype"),
                                      "label_source": f"{label_set}:{lab.get('source', '')}"})
    rows = []
    for nid, stmts in by_note.items():
        r = real[nid]
        meta = {"source": "real", "split": r["split"], "specialty": r["specialty"], "generator": "human (MTSamples)",
                "archetype_id": None, "note_format": "mtsamples", "specialty_group": r["specialty_group"]}
        rows += _rows_for_note(nid, sorted(stmts, key=lambda x: x["idx"]), meta)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=str(ROOT / "data" / "synthetic" / "v1"))
    ap.add_argument("--real-labels", default="silver")
    ap.add_argument("--real-only", action="store_true", help="rebuild only the real statements")
    a = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)
    sp_ = PROC / "dataset_summary.json"
    summary = json.loads(sp_.read_text()) if sp_.exists() else {}  # merge: never silently drop a section
    syn_dir = Path(a.synthetic)
    if not a.real_only and not (syn_dir / "notes_final.jsonl").exists():
        raise SystemExit(f"{syn_dir / 'notes_final.jsonl'} not found: run gen.finalize first (or pass --real-only)")
    if not a.real_only:
        syn = build_synthetic(syn_dir)
        with open(PROC / "synthetic_statements.jsonl", "w", encoding="utf-8") as fh:
            for r in syn:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["synthetic"] = {sp: {"notes": len({r['note_id'] for r in syn if r['split'] == sp}),
                                     "statements": sum(r['split'] == sp for r in syn),
                                     "critical": sum(r['binary'] for r in syn if r['split'] == sp)}
                                for sp in sorted({r['split'] for r in syn})}
    lab = ROOT / "data" / "real" / "labels" / f"real80_{a.real_labels}.jsonl"
    if lab.exists():
        real = build_real(a.real_labels)
        with open(PROC / f"real_statements_{a.real_labels}.jsonl", "w", encoding="utf-8") as fh:
            for r in real:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[f"real_{a.real_labels}"] = {sp: {"notes": len({r['note_id'] for r in real if r['split'] == sp}),
                                                 "statements": sum(r['split'] == sp for r in real),
                                                 "critical": sum(r['binary'] for r in real if r['split'] == sp)}
                                            for sp in sorted({r['split'] for r in real})}
    (PROC / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
