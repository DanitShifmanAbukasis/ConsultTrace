"""Distillation pool of experiment D (configs/primary_comparisons.yaml final_analysis_amendment_5, D_llm_distillation).

Pool = the unlabelled MTSamples consult-like notes that are not among the 80 annotated notes, with the scope filters of
the data-v2 style-exemplar pool (configs/generation_v2.yaml style_exemplars: exclude_outpatient,
exclude_screened_settings, exclude_categories; the steps of consulttrace.gen.prompts.build_exemplar_pool, whose helpers
are reused and which is not modified), minus every note whose word 5-gram Jaccard (prompts._shingles) to ANY of the 80
annotated notes (real_dev and real_test; note text of data/real/real80.jsonl only, no label file is read) is >= 0.5.
The kept notes are segmented with consulttrace.segment.segment_note, headers dropped, exactly as real/resegment.py does
for the 80 notes. No label of a pool note exists or is made here: the teacher (Llama-3.3-70B zero-shot,
consulttrace.baselines.llm_prompt) labels them later (consulttrace.distill.labels).

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.distill.pool           # build (never silently changes existing outputs)
    PYTHONPATH=src .venv/bin/python -m consulttrace.distill.pool --check   # rebuild in memory; exit 1 unless the files match
    PYTHONPATH=src .venv/bin/python -m consulttrace.distill.pool --force   # overwrite outputs that differ (before the teacher run only)
Outputs:
    data/real/distill/pool_notes.jsonl       the kept notes (MTSamples text: git-ignored)
    data/real/distill/pool_statements.jsonl  their statements, fields as data/real/real80_statements.jsonl (git-ignored)
    data/processed/pool_statements.jsonl     processed rows in the schema of data/processed/real_statements_<labels>.jsonl
                                             (consulttrace.data.build), split "pool", binary/type/subtype/label_source null
                                             (MTSamples text: git-ignored); the input of the teacher run
    data/real/distill/pool_manifest.json     text-free: spec, filter counts, per-note id / statements / max Jaccard, hashes,
                                             the 80-note exclusion check and the check against the data-v2 exemplar pool
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import yaml

from consulttrace.data.build import _rows_for_note
from consulttrace.gen import prompts
from consulttrace.real.select import group_of
from consulttrace.segment import SEGMENTER_VERSION, segment_note

ROOT = Path(__file__).resolve().parents[3]
DISTILL = ROOT / "data" / "real" / "distill"
GEN_V2 = ROOT / "configs" / "generation_v2.yaml"
POOL_NOTES = DISTILL / "pool_notes.jsonl"
POOL_STATEMENTS = DISTILL / "pool_statements.jsonl"
POOL_MANIFEST = DISTILL / "pool_manifest.json"
POOL_PROCESSED = ROOT / "data" / "processed" / "pool_statements.jsonl"
POOL_SPLIT = "pool"
NEAR_DUPLICATE = 0.5          # registered: dropped when the word 5-gram Jaccard to any annotated note is >= 0.5
SHINGLE_N = 5
SCOPE_KEYS = ("exclude_outpatient", "exclude_screened_settings", "exclude_categories")
# build_exemplar_pool(<v2 style_exemplars>)[1]["after_setting_and_category_filters"] when amendment 5 was registered
EXPECTED_AFTER_SCOPE = 113
REAL_META = {"source": "real", "generator": "human (MTSamples)", "archetype_id": None, "note_format": "mtsamples"}


def rel(path) -> str:
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def note_order(note_id: str) -> tuple:
    """mts-9 before mts-10 (numeric suffix), as in data/real/real80.jsonl."""
    m = re.match(r"^(.*?)(\d+)$", note_id)
    return (m.group(1), int(m.group(2))) if m else (note_id, -1)


def scope_spec(cfg_path=GEN_V2) -> dict:
    """The scope filters of the data-v2 style-exemplar pool (configs/generation_v2.yaml style_exemplars)."""
    ex = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["style_exemplars"]
    return {k: ex.get(k) for k in SCOPE_KEYS}


def scope_filter(notes: list[dict], spec: dict, excluded: set, screening_path=prompts.SCREENING
                 ) -> tuple[list[dict], dict, dict]:
    """The scope filters of prompts.build_exemplar_pool, same order and defaults: office notes by the corpus flag, screened
    candidates whose setting is listed, note categories. Returns the kept notes, the count after each step and the
    screening record of every screened non-annotated note (lines of annotated notes are skipped by their id prefix)."""
    counts = {"start": len(notes)}
    if spec.get("exclude_outpatient", True):
        notes = [r for r in notes if not r.get("outpatient_cue")]
    counts["after_exclude_outpatient"] = len(notes)
    screen = {}
    if Path(screening_path).exists():
        for line in open(screening_path, encoding="utf-8"):
            m = prompts._ID_PREFIX.match(line)
            if m and m.group(1) not in excluded:
                r = json.loads(line)
                screen[r["id"]] = r
    bad_settings = set(spec.get("exclude_screened_settings") or [])
    if bad_settings:
        if not Path(screening_path).exists():
            raise SystemExit(f"{screening_path}: screening file not found (exclude_screened_settings)")
        notes = [r for r in notes if (screen.get(r["id"]) or {}).get("setting") not in bad_settings]
    counts["after_exclude_screened_settings"] = len(notes)
    bad_cats = set(spec.get("exclude_categories") or [])
    notes = [r for r in notes if not (set(r.get("categories") or []) & bad_cats)]
    counts["after_exclude_categories"] = len(notes)
    return notes, counts, screen


def annotated_notes(meta_path=prompts.REAL80_META, notes_path=prompts.REAL80_NOTES) -> tuple[dict, dict]:
    """The 80 annotated notes: {id: split} from the text-free metadata and {id: word 5-gram shingles} of their text in
    data/real/real80.jsonl (real_dev AND real_test, as registered in amendment 5; only id, split and text are used, no
    label file is read). Refuses unless both files list the same notes with the same splits."""
    splits = prompts.real80_splits(meta_path, None)
    shingles, seen = {}, {}
    for line in open(notes_path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        seen[r["id"]] = r.get("split")
        shingles[r["id"]] = prompts._shingles(r["text"], SHINGLE_N)
    if seen != splits:
        raise SystemExit(f"{rel(notes_path)} and {rel(meta_path)} disagree on the annotated notes or their splits")
    return splits, shingles


def max_jaccard(text: str, annotated: dict) -> tuple[float, str | None]:
    """Highest word 5-gram Jaccard of `text` to any annotated note (the formula of build_exemplar_pool) and that note."""
    sh = prompts._shingles(text, SHINGLE_N)
    best, arg = 0.0, None
    for nid in sorted(annotated, key=note_order):
        d = annotated[nid]
        j = len(sh & d) / max(1, len(sh | d))
        if j > best:
            best, arg = j, nid
    return best, arg


def note_statements(note: dict) -> list[dict]:
    """Statements of one pool note: segment_note, headers dropped, the fields of real/resegment.py."""
    nid = note["id"]
    return [{"statement_id": f"{nid}#{s.idx}", "note_id": nid, "idx": s.idx, "start": s.start, "end": s.end,
             "text": s.text, "section": s.section, "is_list_item": s.is_list_item, "split": POOL_SPLIT,
             "specialty": note["specialty"], "specialty_group": note["specialty_group"], "segmenter": SEGMENTER_VERSION}
            for s in segment_note(note["text"]) if not s.is_header]


def processed_rows(note: dict, stmts: list[dict]) -> list[dict]:
    """Processed rows of one pool note through consulttrace.data.build._rows_for_note with the metadata layout of
    build_real (same fields, same order, same context fields). No reference label: binary, type, subtype and label_source
    are null (_rows_for_note needs an integer binary, hence the placeholder that is reset to null)."""
    meta = {"source": REAL_META["source"], "split": POOL_SPLIT, "specialty": note["specialty"],
            "generator": REAL_META["generator"], "archetype_id": REAL_META["archetype_id"],
            "note_format": REAL_META["note_format"], "specialty_group": note["specialty_group"]}
    tmp = [{"idx": s["idx"], "text": s["text"], "section": s["section"], "is_list_item": s["is_list_item"],
            "binary": 0, "type": None, "subtype": None, "label_source": None} for s in sorted(stmts, key=lambda x: x["idx"])]
    rows = _rows_for_note(note["id"], tmp, meta)
    for r in rows:
        r["binary"] = None
    return rows


def _dist(values: list[float]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)} if values else {}


def corpus_counts(pool_path, excluded: set) -> dict:
    """Lines of the corpus and those of annotated notes (counted by id prefix; those lines are not parsed)."""
    n = n_ann = 0
    for line in open(pool_path, encoding="utf-8"):
        if line.strip():
            n += 1
            m = prompts._ID_PREFIX.match(line)
            n_ann += bool(m and m.group(1) in excluded)
    return {"corpus_notes": n, "annotated_notes_in_corpus": n_ann}


def build(spec: dict | None = None, *, pool_path=prompts.MTS_POOL, meta_path=prompts.REAL80_META,
          notes_path=prompts.REAL80_NOTES, screening_path=prompts.SCREENING, threshold: float = NEAR_DUPLICATE) -> dict:
    """The pool in memory: {"notes", "statements", "processed", "scoped_ids", "manifest"} (the manifest without the output
    hashes, which outputs() adds). Writes nothing."""
    spec = scope_spec() if spec is None else {k: spec.get(k) for k in SCOPE_KEYS}
    excluded = set(prompts.real80_splits(meta_path, notes_path))   # = build_exemplar_pool's exclusion set
    corpus = prompts.unlabelled_pool(pool_path, excluded)
    scoped, counts, screen = scope_filter(corpus, spec, excluded, screening_path)
    ann_split, ann_sh = annotated_notes(meta_path, notes_path)
    notes, stmts, proc, kept_info, dropped = [], [], [], [], []
    for r in sorted(scoped, key=lambda x: note_order(x["id"])):
        j, nearest = max_jaccard(r["text"], ann_sh)
        if j >= threshold:
            dropped.append({"id": r["id"], "max_jaccard_to_annotated": round(j, 4),
                            "nearest_annotated_split": ann_split.get(nearest)})
            continue
        sc = screen.get(r["id"]) or {}
        spec_name = sc.get("consulting_specialty")
        note = {"id": r["id"], "split": POOL_SPLIT, "categories": r.get("categories"), "sample_name": r.get("sample_name"),
                "description": r.get("description"), "specialty": spec_name,
                "specialty_group": group_of(spec_name) if spec_name else None, "screening_setting": sc.get("setting"),
                "n_words": r.get("n_words"), "max_jaccard_to_annotated": round(j, 4), "text": r["text"]}
        ss = note_statements(note)
        note["n_statements"] = len(ss)
        notes.append(note)
        stmts += ss
        proc += processed_rows(note, ss)
        kept_info.append({"id": r["id"], "n_statements": len(ss), "n_words": r.get("n_words"),
                          "max_jaccard_to_annotated": round(j, 4)})
    pool_ids = {n["id"] for n in notes}
    leak = sorted(pool_ids & (excluded | set(ann_split)))
    if leak:
        raise AssertionError(f"distillation pool contains annotated notes: {leak[:5]}")
    if len({s["statement_id"] for s in stmts}) != len(stmts):
        raise AssertionError("duplicate statement ids in the pool")
    meta_ids = set(ann_split)
    file_ids = excluded - meta_ids
    counts.update({"after_scope_filters": len(scoped), "near_duplicates_dropped": len(dropped), "kept_notes": len(notes),
                   "statements": len(stmts)})
    manifest = {
        "what": "ConsultTrace distillation pool (experiment D, configs/primary_comparisons.yaml final_analysis_amendment_5): "
                "text-free manifest. The note and statement files hold MTSamples text and stay outside the public repository.",
        "code": "consulttrace.distill.pool",
        "spec": {
            "pool": "unlabelled MTSamples consult-like notes not among the 80 annotated notes (consulttrace.gen.prompts."
                    "unlabelled_pool, ids excluded by consulttrace.gen.prompts.real80_splits)",
            "scope_filters": spec,
            "scope_filters_source": "configs/generation_v2.yaml style_exemplars (the data-v2 style-exemplar pool; same steps "
                                    "and order as consulttrace.gen.prompts.build_exemplar_pool)",
            "near_duplicate": {"measure": f"word {SHINGLE_N}-gram Jaccard (consulttrace.gen.prompts._shingles)",
                               "drop_if_at_least": threshold,
                               "against": "each of the 80 annotated notes (real_dev and real_test), note text of "
                                          "data/real/real80.jsonl only; no label file read"},
            "segmentation": f"consulttrace.segment.segment_note ({SEGMENTER_VERSION}), headers dropped, statement_id "
                            "<note_id>#<idx> (as consulttrace.real.resegment for the 80 notes)",
            "specialty": "the screening agent's consulting_specialty (data/real/screening/screen_all.jsonl) for the screened "
                         "pool notes, null otherwise; specialty_group by consulttrace.real.select.group_of",
            "labels": "none: binary/type/subtype/label_source null; pseudo-labels come from the teacher run "
                      "(consulttrace.distill.labels)"},
        "inputs": {rel(p): sha256_file(p) for p in (pool_path, screening_path, meta_path, notes_path) if Path(p).exists()},
        "counts": {**corpus_counts(pool_path, excluded), **counts},
        "annotated_id_check": {"annotated_ids_metadata": len(meta_ids), "annotated_ids_only_in_real80_jsonl": len(file_ids),
                               "annotated_ids_excluded": len(excluded), "pool_notes_among_annotated": len(leak),
                               "pool_statements_of_annotated_notes": sum(s["note_id"] in excluded for s in stmts),
                               "max_jaccard_kept_to_annotated": max((k["max_jaccard_to_annotated"] for k in kept_info),
                                                                    default=None)},
        "segmenter": SEGMENTER_VERSION,
        "statements_per_note": _dist([k["n_statements"] for k in kept_info]),
        "words_per_note": _dist([k["n_words"] for k in kept_info if k["n_words"] is not None]),
        "screened_notes": sum(n["specialty"] is not None for n in notes),
        "kept_notes": kept_info,
        "dropped_near_duplicates": dropped,
    }
    return {"notes": notes, "statements": stmts, "processed": proc, "scoped_ids": [r["id"] for r in scoped],
            "manifest": manifest}


def exemplar_check(scoped_ids, kept_ids, cfg_path=GEN_V2, **paths) -> dict:
    """The notes after the scope filters must be exactly the notes of the data-v2 exemplar pool after its setting and
    category filters: same count (build_exemplar_pool info) and every exemplar source note among them."""
    pool, info = prompts.build_exemplar_pool(yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["style_exemplars"],
                                             **paths)
    src, scoped, kept = {e["source_id"] for e in pool}, set(scoped_ids), set(kept_ids)
    out = {"exemplar_pool_after_setting_and_category_filters": info["after_setting_and_category_filters"],
           "distill_pool_after_scope_filters": len(scoped), "exemplar_source_notes": len(src),
           "exemplar_sources_in_scope_set": len(src & scoped), "exemplar_sources_in_kept_pool": len(src & kept),
           "exemplar_pool_sha1": info.get("pool_sha1")}
    if info["after_setting_and_category_filters"] != len(scoped) or not src <= scoped:
        raise SystemExit(f"scope filters differ from the data-v2 exemplar pool: {out}")
    return out


def outputs(res: dict, paths: dict) -> dict[Path, bytes]:
    """The four output files (bytes): the three text files, then the manifest with their SHA-256."""
    files = {paths["notes"]: jsonl_bytes(res["notes"]), paths["statements"]: jsonl_bytes(res["statements"]),
             paths["processed"]: jsonl_bytes(res["processed"])}
    manifest = dict(res["manifest"])
    manifest["outputs"] = {rel(p): {"rows": b.count(b"\n"), "sha256": sha256_bytes(b),
                                    "public": False, "why": "MTSamples text (git-ignored)"} for p, b in files.items()}
    files[paths["manifest"]] = (json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    return files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="rebuild in memory; exit 1 unless every output file matches")
    g.add_argument("--force", action="store_true", help="overwrite outputs that differ (never after the teacher run)")
    a = ap.parse_args(argv)
    res = build()
    res["manifest"]["inputs"][rel(GEN_V2)] = sha256_file(GEN_V2)
    res["manifest"]["exemplar_pool_check"] = exemplar_check(res["scoped_ids"], [n["id"] for n in res["notes"]])
    if len(res["scoped_ids"]) != EXPECTED_AFTER_SCOPE:
        raise SystemExit(f"{len(res['scoped_ids'])} notes after the scope filters, expected {EXPECTED_AFTER_SCOPE} (the "
                         "data-v2 exemplar pool when amendment 5 was registered)")
    files = outputs(res, {"notes": POOL_NOTES, "statements": POOL_STATEMENTS, "processed": POOL_PROCESSED,
                          "manifest": POOL_MANIFEST})
    differ = [p for p, b in files.items() if not p.exists() or p.read_bytes() != b]
    counts = res["manifest"]["counts"]
    if a.check:
        print(json.dumps({"counts": counts, "differ": [rel(p) for p in differ]}, indent=1))
        raise SystemExit(1 if differ else 0)
    existing = [p for p in differ if p.exists()]
    if existing and not a.force:
        raise SystemExit(f"{len(existing)} existing output(s) would change: {[rel(p) for p in existing]}. The teacher labels "
                         "refer to these statements; pass --force only before the teacher run.")
    for p, b in files.items():
        if p in differ:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
    m = res["manifest"]
    print(json.dumps({"counts": counts, "annotated_id_check": m["annotated_id_check"],
                      "exemplar_pool_check": m["exemplar_pool_check"], "statements_per_note": m["statements_per_note"],
                      "written": [rel(p) for p in differ], "unchanged": [rel(p) for p in files if p not in differ]},
                     indent=1))


if __name__ == "__main__":
    main()
