"""Build statement-level datasets (synthetic + real) used by every model and analysis.

Synthetic: validated notes (deterministic checks passed) minus notes excluded by the second-model audit.
Real: the 80 MTSamples notes with adjudicated silver labels (and gold labels when the team's verification exists).

Each row = one statement with its note context. Fields:
  statement_id, note_id, source (synthetic|real), split, specialty, generator, archetype_id, section, text,
  prev_text, next_text, position (0..1 within the note), is_list_item, binary (1 = CRITICAL), type (CRITICAL or
  non-critical type), subtype, planted (synthetic item), item_id, matched_entity, placed_in_plan, label_source

KB label corrections (configs/kb/corrections_v1.jsonl, see gen/kb_corrections.py) are already applied in
notes_final.jsonl (label_source "kb_correction_v1"; the original type is kept in `original_type`).

Real label sets (data/real/labels/real80_<labels>.jsonl, one JSON per line: statement_id, label, subtype — null unless
CRITICAL —, uncertain, source; extra fields such as the panel's votes_r0 / votes_final / rounds / unanimous_r0 are allowed
and are not copied: a processed row keeps only `label_source` = "<labels>:<source>"):
  * full sets (silver, panel, panel_r0maj, ...) must label every real statement (error otherwise);
  * dev-only sets (names starting with "panel_dev": panel_dev, panel_dev_r0maj) give real_statements_<labels>.jsonl with only
    the notes they label completely; a partly labelled note, or a labelled note outside real_dev, is an error.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.data.build --synthetic data/synthetic/v1 [--real-labels silver|gold]
    PYTHONPATH=src .venv/bin/python -m consulttrace.data.build --real-only --real-labels panel_dev
    PYTHONPATH=src .venv/bin/python -m consulttrace.data.build --synthetic data/synthetic/v2 \
        --synthetic-out data/processed/synthetic_statements_v2.jsonl     # data v2; the default (v1) file is not touched
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
LABEL_DIR = ROOT / "data" / "real" / "labels"
LABELS = ("CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER")
SUBTYPES = ("MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION")
DEV_ONLY_PREFIX = "panel_dev"


def is_dev_only(label_set: str) -> bool:
    """Label sets that cover only the real_dev notes (panel_dev, panel_dev_r0maj); every other set covers all 80 notes."""
    return label_set.startswith(DEV_ONLY_PREFIX)


def label_path(label_set: str) -> Path:
    return LABEL_DIR / f"real80_{label_set}.jsonl"


def check_labels(label_set: str, rows: list[dict], statements: dict) -> tuple[dict, list[str]]:
    """Validate the rows of a real label file against the statements ({statement_id: {"note_id", "split"}}).
    Returns ({statement_id: label row} for the statements to build, warnings); raises SystemExit on an error."""
    name = f"real80_{label_set}.jsonl"
    labels, warnings = {}, []
    for k, r in enumerate(rows):
        sid = r.get("statement_id")
        if sid in labels:
            raise SystemExit(f"{name}: statement {sid} labelled twice")
        if r.get("label") not in LABELS:
            raise SystemExit(f"{name}: row {k + 1} ({sid}) has label {r.get('label')!r}, not one of {LABELS}")
        sub = r.get("subtype")
        if r["label"] == "CRITICAL" and sub not in SUBTYPES:
            warnings.append(f"{sid}: CRITICAL with subtype {sub!r}")
        elif r["label"] != "CRITICAL" and sub is not None:
            warnings.append(f"{sid}: {r['label']} with subtype {sub!r}")
        labels[sid] = r
    unknown = sorted(set(labels) - set(statements))
    if unknown:
        raise SystemExit(f"{name}: {len(unknown)} statement ids not in the real statements, e.g. {unknown[:3]}")
    by_note = collections.defaultdict(lambda: [0, 0])  # labelled, total
    for sid, st in statements.items():
        by_note[st["note_id"]][1] += 1
        by_note[st["note_id"]][0] += sid in labels
    if is_dev_only(label_set):
        partly = sorted(n for n, (k, tot) in by_note.items() if 0 < k < tot)
        if partly:
            raise SystemExit(f"{name}: {len(partly)} note(s) only partly labelled, e.g. "
                             + ", ".join(f"{n} ({by_note[n][0]}/{by_note[n][1]})" for n in partly[:3]))
        split_of = {st["note_id"]: st["split"] for st in statements.values()}
        outside = sorted(n for n, (k, _) in by_note.items() if k and split_of[n] != "real_dev")
        if outside:
            raise SystemExit(f"{name}: a dev-only label set labels {len(outside)} note(s) outside real_dev, e.g. {outside[:3]} "
                             "(test-set firewall: real_test labels exist only in the full label sets, after the freeze)")
    else:
        missing = sorted(set(statements) - set(labels))
        if missing:
            raise SystemExit(f"{name}: {len(missing)} of {len(statements)} statements have no label, e.g. {missing[:3]} "
                             f"(a full label set must label every statement; dev-only sets are named {DEV_ONLY_PREFIX}*)")
    return labels, warnings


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
    rows = [json.loads(l) for l in open(label_path(label_set), encoding="utf-8") if l.strip()]
    statements = {s["statement_id"]: {"note_id": s["note_id"], "split": real[s["note_id"]]["split"]} for s in stm}
    labels, warnings = check_labels(label_set, rows, statements)
    for w in warnings[:10]:
        print(f"warning: real80_{label_set}.jsonl: {w}")
    if len(warnings) > 10:
        print(f"warning: real80_{label_set}.jsonl: {len(warnings) - 10} more subtype warnings")
    by_note = collections.defaultdict(list)
    for s in stm:
        lab = labels.get(s["statement_id"])
        if lab is None:  # a dev-only label set: the note is not covered (whole notes only, checked above)
            continue
        by_note[s["note_id"]].append({"idx": s["idx"], "text": s["text"], "section": s["section"],
                                      "is_list_item": s["is_list_item"], "binary": int(lab["label"] == "CRITICAL"),
                                      "type": lab["label"], "subtype": lab.get("subtype") if lab["label"] == "CRITICAL" else None,
                                      "label_source": f"{label_set}:{lab.get('source', '')}"})
    rows = []
    for nid, stmts in by_note.items():
        r = real[nid]
        meta = {"source": "real", "split": r["split"], "specialty": r["specialty"], "generator": "human (MTSamples)",
                "archetype_id": None, "note_format": "mtsamples", "specialty_group": r["specialty_group"]}
        rows += _rows_for_note(nid, sorted(stmts, key=lambda x: x["idx"]), meta)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default=str(ROOT / "data" / "synthetic" / "v1"))
    ap.add_argument("--synthetic-out", default=None,
                    help="write the synthetic statements to this file instead of data/processed/synthetic_statements.jsonl "
                         "(e.g. data/processed/synthetic_statements_v2.jsonl for data v2; the default file is then not touched)")
    ap.add_argument("--real-labels", default="silver",
                    help="silver (default) | panel | panel_r0maj (every statement) | panel_dev | panel_dev_r0maj (real_dev notes)")
    ap.add_argument("--real-only", action="store_true", help="rebuild only the real statements")
    a = ap.parse_args(argv)
    PROC.mkdir(parents=True, exist_ok=True)
    sp_ = PROC / "dataset_summary.json"
    summary = json.loads(sp_.read_text()) if sp_.exists() else {}  # merge: never silently drop a section
    syn_dir = Path(a.synthetic)
    syn_out = Path(a.synthetic_out) if a.synthetic_out else PROC / "synthetic_statements.jsonl"
    syn_key = "synthetic" if syn_out.resolve() == (PROC / "synthetic_statements.jsonl").resolve() else f"synthetic:{syn_out.name}"
    if not a.real_only and not (syn_dir / "notes_final.jsonl").exists():
        raise SystemExit(f"{syn_dir / 'notes_final.jsonl'} not found: run gen.finalize first (or pass --real-only)")
    if not a.real_only:
        syn = build_synthetic(syn_dir)
        syn_out.parent.mkdir(parents=True, exist_ok=True)
        with open(syn_out, "w", encoding="utf-8") as fh:
            for r in syn:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[syn_key] = {sp: {"notes": len({r['note_id'] for r in syn if r['split'] == sp}),
                                 "statements": sum(r['split'] == sp for r in syn),
                                 "critical": sum(r['binary'] for r in syn if r['split'] == sp)}
                            for sp in sorted({r['split'] for r in syn})}
    lab = label_path(a.real_labels)
    if lab.exists():
        real = build_real(a.real_labels)
        with open(PROC / f"real_statements_{a.real_labels}.jsonl", "w", encoding="utf-8") as fh:
            for r in real:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[f"real_{a.real_labels}"] = {sp: {"notes": len({r['note_id'] for r in real if r['split'] == sp}),
                                                 "statements": sum(r['split'] == sp for r in real),
                                                 "critical": sum(r['binary'] for r in real if r['split'] == sp)}
                                            for sp in sorted({r['split'] for r in real})}
    elif a.real_labels != "silver":
        raise SystemExit(f"{lab} not found")
    (PROC / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
