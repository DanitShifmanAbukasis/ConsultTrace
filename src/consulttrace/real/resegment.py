"""Re-segment the 80 real notes with the current segmenter and carry silver labels over by character containment.

Segmenter v2 only ADDS sentence boundaries (units such as "mg/dL." now end a sentence), so every new statement lies
inside exactly one old statement. Labels transfer automatically when the old statement is unchanged or was
background (OTHER/HISTORY); when an old CRITICAL / INPATIENT_PLAN / DONE_INPATIENT / RULED_OUT statement is split, its
parts go to a small re-adjudication worklist.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.real.resegment
Inputs : data/real/real80.jsonl, data/real/real80_statements_segv1.jsonl, data/real/labels/real80_silver_segv1.jsonl
Outputs: data/real/real80_statements.jsonl (current segmentation), data/real/labels/real80_silver.jsonl,
         data/real/annotation/resegment_worklist.jsonl, data/real/annotation/resegment_map.json
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from consulttrace.segment import SEGMENTER_VERSION, segment_note

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"


def main() -> None:
    notes = {json.loads(l)["id"]: json.loads(l) for l in open(REAL / "real80.jsonl")}
    old = [json.loads(l) for l in open(REAL / "real80_statements_segv1.jsonl")]
    old_lab = {json.loads(l)["statement_id"]: json.loads(l) for l in open(REAL / "labels" / "real80_silver_segv1.jsonl")}
    adj_v2 = {}
    p = REAL / "annotation" / "adjudicated" / "resegment_adjudications.jsonl"
    if p.exists():
        adj_v2 = {json.loads(l)["statement_id"]: json.loads(l) for l in open(p) if l.strip()}
    old_by_note = collections.defaultdict(list)
    for o in old:
        old_by_note[o["note_id"]].append(o)
    rows, labels, work, mapping = [], [], [], {}
    stats = collections.Counter()
    for nid, n in notes.items():
        new = [s for s in segment_note(n["text"]) if not s.is_header]
        parts = collections.defaultdict(list)
        for s in new:
            hits = [o for o in old_by_note[nid] if o["start"] < s.end and s.start < o["end"]]
            hits.sort(key=lambda o: -(min(o["end"], s.end) - max(o["start"], s.start)))
            parts[hits[0]["statement_id"] if hits else None].append(s)
            mapping[f"{nid}#{s.idx}"] = hits[0]["statement_id"] if hits else None
            if len(hits) > 1:
                stats["new_spans_crossing_old_boundaries"] += 1
        for oid, ss in parts.items():
            ol = old_lab.get(oid) if oid else None
            for s in ss:
                sid = f"{nid}#{s.idx}"
                r = {"statement_id": sid, "note_id": nid, "idx": s.idx, "start": s.start, "end": s.end, "text": s.text,
                     "section": s.section, "is_list_item": s.is_list_item, "split": n["split"], "specialty": n["specialty"],
                     "specialty_group": n["specialty_group"], "segv1_statement_id": oid, "segmenter": SEGMENTER_VERSION}
                rows.append(r)
                if ol is None:
                    lab = {"statement_id": sid, "label": "OTHER", "subtype": None, "uncertain": True, "source": "resegment-unmapped"}
                    stats["unmapped"] += 1
                elif len(ss) == 1:
                    lab = {**ol, "statement_id": sid}
                    stats["unchanged"] += 1
                elif ol["label"] in ("OTHER", "HISTORY"):
                    lab = {**ol, "statement_id": sid, "source": f"{ol['source']}+resegment-copied"}
                    stats["split_background_copied"] += 1
                elif sid in adj_v2:
                    a = adj_v2[sid]
                    lab = {"statement_id": sid, "label": a["label"], "subtype": a.get("subtype"), "uncertain": bool(a.get("uncertain")),
                           "source": "resegment-adjudicated", "rule": a.get("rule")}
                    stats["split_readjudicated"] += 1
                else:
                    lab = {**ol, "statement_id": sid, "source": f"{ol['source']}+resegment-pending"}
                    work.append({"statement_id": sid, "note_id": nid, "section": s.section, "text": s.text,
                                 "old_statement_id": oid, "old_text": next(o["text"] for o in old_by_note[nid] if o["statement_id"] == oid),
                                 "old_label": ol["label"], "old_subtype": ol.get("subtype"),
                                 "sibling_parts": [x.text for x in ss]})
                    stats["split_pending"] += 1
                labels.append(lab)
    with open(REAL / "real80_statements.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (REAL / "labels").mkdir(exist_ok=True)
    with open(REAL / "labels" / "real80_silver.jsonl", "w") as fh:
        for r in labels:
            fh.write(json.dumps(r) + "\n")
    with open(REAL / "annotation" / "resegment_worklist.jsonl", "w", encoding="utf-8") as fh:
        for w in work:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")
    (REAL / "annotation" / "resegment_map.json").write_text(json.dumps({"segmenter": SEGMENTER_VERSION, "stats": stats,
                                                                       "new_to_segv1": mapping}, indent=0))
    print(f"statements v2: {len(rows)} (v1: {len(old)}); {dict(stats)}; worklist {len(work)}")
    print(collections.Counter(l["label"] for l in labels))


if __name__ == "__main__":
    main()
