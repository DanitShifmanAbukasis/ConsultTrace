"""Re-parse the stored raw replies of a prompted-LLM system with the current parser into a NEW prediction folder.

Parser p2 (open point #16; `llm_prompt.parse_answer`) also reads a list of quoted integers such as ["22", "23"] when a
reply holds no list of bare integers; every reply the midterm parser (v1) could read parses exactly as before. Nothing is
generated: the replies in results/predictions/<system>/raw_responses.jsonl are re-parsed and, for every split of the
system (or --splits), written to results/predictions/<system>_p2/ in the format of llm_prompt.py (the last stored reply
per note, the same notes, statement order and fields). The source folder is never modified.

TEST FIREWALL: for the synthetic splits and real_dev it prints aggregate counts (notes, parse failures stored -> p2,
notes whose answer changed, statements whose decision changed); for real_test (any split outside that list) it prints
only "written" and keeps no per-split count. Its replies enter only the files and the all-splits `parse_failures` total
of config.json, which llm_prompt.py writes the same way and evaluate.py reads; nothing of them is printed.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.reparse_llm --system llm_qwen2.5-1.5b_zero
    PYTHONPATH=src .venv/bin/python -m consulttrace.baselines.reparse_llm --system llm_qwen2.5-1.5b_few \
        --splits test_id,real_dev --out-root <scratch folder>      # a check that never opens real_test replies
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from consulttrace.baselines.llm_prompt import PARSER_VERSION, ROOT, parse_answer, sha256_file, shown_path
from consulttrace.real.text_free import real_statements_path

PRED_ROOT = ROOT / "results" / "predictions"
# only ids, splits and statement order are needed: a public checkout's text-free copy of the real statements works too
DATA = [real_statements_path("silver"), ROOT / "data" / "processed" / "synthetic_statements.jsonl"]
VISIBLE = {"dev", "test_id", "test_ood_generator", "test_ood_specialty", "real_dev"}  # splits whose counts may be printed


def _sig(rows: list[dict]) -> str:
    return hashlib.sha1("|".join(r["statement_id"] for r in rows).encode()).hexdigest()[:12]


def reparse(src: Path, out: Path, data_paths: list[Path], splits: list[str] | None = None, force: bool = False,
            log=print) -> dict:
    """Write out/<split>.jsonl and out/config.json from src/raw_responses.jsonl; returns the counts of the VISIBLE splits."""
    src, out = Path(src), Path(out)
    if src.resolve() == out.resolve():
        raise SystemExit("the output folder must differ from the source folder")
    cfg_bytes = (src / "config.json").read_bytes()
    cfg = json.loads(cfg_bytes)
    sampled = cfg.get("sampled_note_ids") or {}
    splits = splits or sorted(sampled)
    if not splits or set(splits) - set(sampled):
        raise SystemExit(f"{src.name}: splits {sorted(set(splits) - set(sampled))} are not in its config.json "
                         f"(it has {sorted(sampled)})")
    targets = [out / f"{sp}.jsonl" for sp in splits] + [out / "config.json"]
    if not force and any(t.exists() for t in targets):
        raise SystemExit(f"{shown_path(out)} already holds prediction files (pass --force to replace them)")
    wanted = {(sp, nid) for sp in splits for nid in sampled[sp]}
    by_note = collections.defaultdict(list)  # statements in file order = the numbering the model saw
    for p in data_paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if (r["split"], r["note_id"]) in wanted:
                    by_note[(r["split"], r["note_id"])].append(r)
    if set(wanted) - set(by_note):
        raise SystemExit(f"{src.name}: notes of its run are missing from the statement files "
                         f"(splits {sorted({k[0] for k in set(wanted) - set(by_note)})})")
    resp, mismatched = {}, collections.Counter()
    raw = src / "raw_responses.jsonl"
    with open(raw, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            k = (r.get("split"), r.get("note_id"))
            if k not in wanted:  # other splits are skipped before any other field is read
                continue
            if cfg.get("system_prompt_sha256") and r.get("system_prompt_sha256") != cfg["system_prompt_sha256"]:
                continue  # as llm_prompt.py: a real-dev-shot run never mixes replies made with other worked examples
            resp[k] = r  # the last stored reply wins, as in llm_prompt.py
    for k, r in resp.items():
        n = len(by_note[k])
        if r.get("prompt_version") != cfg.get("prompt_version") or r.get("statements_sig") not in (None, _sig(by_note[k])) \
                or r.get("n_statements", n) != n:
            mismatched[k[0]] += 1
    if mismatched:
        shown = {sp: (c if sp in VISIBLE else "some") for sp, c in mismatched.items()}
        raise SystemExit(f"{src.name}: stored replies do not match the prompt version or the statement lists of the "
                         f"statement files ({shown}); nothing written")
    out.mkdir(parents=True, exist_ok=True)
    counts, n_fail = {}, 0
    for sp in splits:
        c = collections.Counter()
        with open(out / f"{sp}.jsonl", "w") as fh:
            for nid in sorted(sampled[sp]):  # the order llm_prompt.py writes (sorted by split, then note id)
                k = (sp, nid)
                if k not in resp:  # llm_prompt.py writes no rows for a note without a stored reply
                    if sp in VISIBLE:
                        c["notes_without_reply"] += 1
                    continue
                rs = by_note[k]
                new = parse_answer(resp[k]["response"], len(rs))
                n_fail += new is None
                ans = set(new or [])
                for i, r in enumerate(rs, 1):
                    fh.write(json.dumps({"statement_id": r["statement_id"], "note_id": r["note_id"], "score": None,
                                         "pred": int(i in ans), "parse_failed": new is None}) + "\n")
                if sp in VISIBLE:
                    old = resp[k]["parsed"]
                    old_set = set(old or [])
                    c["notes"] += 1
                    c["parse_failures_stored"] += old is None
                    c["parse_failures_p2"] += new is None
                    c["notes_answer_changed"] += old != new
                    c["statements_decision_changed"] += sum((i in old_set) != (i in ans) for i in range(1, len(rs) + 1))
        if sp in VISIBLE:
            counts[sp] = dict(c)
            log(f"{sp}: {c['notes']} notes ({c['notes_without_reply']} without a stored reply); parse failures stored "
                f"{c['parse_failures_stored']} -> p2 {c['parse_failures_p2']}; answer changed in {c['notes_answer_changed']} "
                f"notes ({c['statements_decision_changed']} statements); written")
        else:
            log(f"{sp}: written")
    new_cfg = dict(cfg)
    new_cfg.update({
        "parser_version": PARSER_VERSION,
        "parse_failures": n_fail,  # over the written splits, as llm_prompt.py counts it over its splits
        "sampled_note_ids": {sp: sampled[sp] for sp in splits},
        "reparsed_from": {"system": src.name, "raw_responses_sha256": sha256_file(raw),
                          "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
                          "source_parser_version": cfg.get("parser_version", "v1"),
                          "note": "no new generation: the source's stored replies re-parsed with parse_answer " + PARSER_VERSION},
        "reparse_counts": counts,  # visible splits only (synthetic, real_dev)
    })
    (out / "config.json").write_text(json.dumps(new_cfg, indent=1))
    log(f"wrote {shown_path(out)} ({len(splits)} prediction files + config.json)")
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, help="source prediction folder name, e.g. llm_qwen2.5-1.5b_zero")
    ap.add_argument("--splits", default="", help="comma-separated; default: every split of the system's config.json")
    ap.add_argument("--suffix", default="_p2", help="output folder = <system><suffix> (default %(default)s)")
    ap.add_argument("--data", nargs="+", type=Path, default=DATA, help="statement files of the run (default: real silver + synthetic)")
    ap.add_argument("--pred-root", type=Path, default=PRED_ROOT, help="folder of the source system (default results/predictions)")
    ap.add_argument("--out-root", type=Path, default=None, help="folder of the output system (default: --pred-root)")
    ap.add_argument("--force", action="store_true", help="replace prediction files already in the output folder")
    a = ap.parse_args(argv)
    src = a.pred_root / a.system
    out = (a.out_root or a.pred_root) / f"{a.system}{a.suffix}"
    reparse(src, out, a.data, [s for s in a.splits.split(",") if s] or None, a.force)


if __name__ == "__main__":
    main()
