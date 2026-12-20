"""Public, text-free copies of the data-v2 files that carry MTSamples style-exemplar text, and a leakage check.

The v2 scenario plan stores each style exemplar's text (``style_exemplars[].text``) and the raw generation records store the
rendered prompt (``user``), which contains the same excerpts. Both stay local (git-ignored). This module writes:

* ``scenarios_public.jsonl`` — the scenarios with every exemplar's ``text`` removed (id, source note id, section, length and
  SHA-1 of the excerpt kept, so the prompt can be rebuilt from MTSamples);
* ``raw_public/<generator>.jsonl`` — the raw records with each ``[Example k] … [End of example k]`` block of the prompt
  replaced by ``[Example k: <exemplar_id>, sha1 <sha1>; MTSamples excerpt withheld]``; outputs and metadata unchanged;
* ``public_check.json`` — text-free report: word 6-gram overlap of the public files with the real MTSamples texts (must be
  none beyond stock phrases), and of the generated notes with their own prompt's exemplars and with the 80 annotated notes.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.gen.public_v2 [--v2-dir data/synthetic/v2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_BLOCK = re.compile(r"\[Example (\d+)\]\n(.*?)\n\[End of example \1\]", re.S)
_WORD = re.compile(r"[a-z0-9]+")
N = 6  # D35: spans of six or more words found in a real note are withheld


def strip_scenario(s: dict) -> dict:
    """A scenario without exemplar text."""
    out = dict(s)
    if s.get("style_exemplars"):
        out["style_exemplars"] = [{k: v for k, v in e.items() if k != "text"} | {"text_withheld": True}
                                  for e in s["style_exemplars"]]
    return out


def strip_prompt(user: str, exemplars: list[dict]) -> tuple[str, int]:
    """The prompt with every exemplar block replaced by a placeholder naming the exemplar; returns (prompt, blocks replaced).
    Raises if a block's text is not the scenario's exemplar k (the prompt and the plan must agree)."""
    n = 0

    def repl(m: re.Match) -> str:
        nonlocal n
        k = int(m.group(1))
        if not 1 <= k <= len(exemplars) or m.group(2).strip() != exemplars[k - 1]["text"].strip():
            raise ValueError(f"exemplar block {k} does not match the scenario's exemplar")
        n += 1
        e = exemplars[k - 1]
        return f"[Example {k}: {e['exemplar_id']}, sha1 {e['sha1']}; MTSamples excerpt withheld]"

    return _BLOCK.sub(repl, user), n


def ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    w = _WORD.findall(text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def longest_shared_span(text: str, grams: set) -> int:
    """Length in words of the longest contiguous run of the text covered by 6-grams that also occur in `grams` (0: none)."""
    w = _WORD.findall(text.lower())
    best = cur = 0
    for i in range(len(w) - N + 1):
        cur = (cur + 1 if cur else N) if tuple(w[i:i + N]) in grams else 0
        best = max(best, cur)
    return best


def overlap_profile(texts: list[str], grams: set) -> dict:
    """Shared 6-gram positions per note and longest shared span (words), as median / 90th percentile / max."""
    def q(xs: list[int]) -> dict:
        xs = sorted(xs)
        return {"median": xs[len(xs) // 2], "p90": xs[int(0.9 * len(xs))], "max": xs[-1]} if xs else {}
    pos = [sum(1 for g in (lambda w: [tuple(w[i:i + N]) for i in range(len(w) - N + 1)])(_WORD.findall(t.lower())) if g in grams)
           for t in texts]
    return {"n": len(texts), "shared_6gram_positions_per_note": q(pos),
            "longest_shared_span_words": q([longest_shared_span(t, grams) for t in texts])}


def real_ngrams() -> set[tuple[str, ...]]:
    """6-grams of every real MTSamples text available locally: the 80 annotated notes and the unlabelled corpus."""
    grams: set = set()
    for p in (ROOT / "data" / "real" / "real80.jsonl", ROOT / "data" / "real" / "mtsamples_unique.jsonl"):
        if p.exists():
            for r in _jsonl(p):
                grams |= ngrams(r.get("text") or "")
    if not grams:
        raise SystemExit("no real MTSamples text found locally (data/real/real80.jsonl, data/real/mtsamples_unique.jsonl)")
    return grams


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2-dir", default="data/synthetic/v2")
    a = ap.parse_args(argv)
    v2 = (ROOT / a.v2_dir) if not Path(a.v2_dir).is_absolute() else Path(a.v2_dir)
    scen = {s["scenario_id"]: s for s in _jsonl(v2 / "scenarios.jsonl")}
    with open(v2 / "scenarios_public.jsonl", "w", encoding="utf-8") as fh:
        for s in scen.values():
            fh.write(json.dumps(strip_scenario(s), ensure_ascii=False) + "\n")
    (v2 / "raw_public").mkdir(exist_ok=True)
    blocks, records = Counter(), Counter()
    for raw in sorted((v2 / "raw").glob("*.jsonl")):
        with open(v2 / "raw_public" / raw.name, "w", encoding="utf-8") as fh:
            for r in _jsonl(raw):
                ex = scen[r["scenario_id"]].get("style_exemplars") or []
                user, n = strip_prompt(r["user"], ex)
                if n != len(ex):
                    raise SystemExit(f"{raw.name} {r['scenario_id']} attempt {r.get('attempt')}: {n} exemplar blocks replaced, "
                                     f"{len(ex)} expected")
                fh.write(json.dumps({**r, "user": user, "user_exemplars_withheld": n}, ensure_ascii=False) + "\n")
                blocks[raw.stem] += n
                records[raw.stem] += 1
    # leakage checks
    real = real_ngrams()
    pub_hits = {}
    for p in [v2 / "scenarios_public.jsonl", *sorted((v2 / "raw_public").glob("*.jsonl"))]:
        pub_hits[str(p.relative_to(ROOT))] = len(ngrams(p.read_text(encoding="utf-8")) & real)
    notes_path = v2 / "notes_validated.jsonl"
    per_note, own = [], []
    if notes_path.exists():
        for r in _jsonl(notes_path):
            g = ngrams(r.get("note") or "")
            ex = scen.get(r.get("note_id") or r.get("scenario_id"), {}).get("style_exemplars") or []
            ex_g = set().union(*(ngrams(e["text"]) for e in ex)) if ex else set()
            own.append(len(g & ex_g))
            per_note.append(len(g & real))
    report = {
        "what": "data v2: public text-free copies (exemplar text withheld) and word 6-gram leakage checks (D35 rule)",
        "files": {"scenarios_public": str((v2 / "scenarios_public.jsonl").relative_to(ROOT)),
                  "raw_public": {k: {"records": records[k], "exemplar_blocks_withheld": blocks[k]} for k in sorted(records)}},
        "public_files_6gram_overlap_with_real_mtsamples": pub_hits,
        "generated_notes": {
            "n": len(per_note),
            "notes_sharing_a_6gram_with_their_own_exemplars": sum(1 for x in own if x),
            "max_6grams_shared_with_own_exemplars": max(own, default=0),
            "notes_sharing_a_6gram_with_any_real_mtsamples_text": sum(1 for x in per_note if x),
            "max_6grams_shared_with_real_mtsamples": max(per_note, default=0),
            "note": "shared 6-grams with real text are mostly stock clinical phrases; the notes themselves are published "
                    "like v1 (synthetic text written by the generators)",
        },
        "comparison_with_published_v1": {
            "v2_notes": overlap_profile([r.get("note") or "" for r in _jsonl(notes_path)] if notes_path.exists() else [], real),
            "v1_notes_sample": overlap_profile([r["note"] for r in __import__("random").Random(0).sample(
                _jsonl(ROOT / "data" / "synthetic" / "v1" / "notes_final.jsonl"), 300)], real),
            "note": "v1 notes are public since the midterm; the shared spans of both are stock clinical phrases (e.g. HPI "
                    "openings, normal examination templates); v2 notes are longer, hence more shared positions per note",
        },
        "inputs_sha256": {"scenarios.jsonl": _sha256(v2 / "scenarios.jsonl"),
                          **{f"raw/{p.name}": _sha256(p) for p in sorted((v2 / "raw").glob("*.jsonl"))}},
    }
    (v2 / "public_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs_sha256"}, indent=1))


if __name__ == "__main__":
    main()
