"""The synthetic validation sample of the AI judge panel: 30 final synthetic notes on which the panel's labels are
compared with the dataset labels (labels by construction).

* 15 notes = the "Share 1 core" notes of the team's synthetic-read tool (annotation_tool/ConsultTrace_synthetic_read_v2.html,
  scripts/build_synthetic_read_tool.py). They are computed with that script's own functions (load_sample, load_notes,
  build_records -> stratified_core, --per-member 15), not re-implemented, and checked against the share-1 core notes
  embedded in the built tool when the tool file exists. So the panel and the human read cover the same notes.
* 15 more notes, from every other final synthetic note, stratified by specialty (all eight, including the two
  held-out specialties infectious disease and psychiatry), split and generator, with random.Random(SEED) used in this
  order: one shuffle of the specialties, one shuffle of the strata, one draw per slot.
    1. specialty quotas: the 15 slots go one at a time to the specialty with the fewest notes in the sample so far
       (share-1 core + extra), ties by the shuffled specialty order, so the 30 notes cover the specialties as evenly
       as possible;
    2. stratum (split x generator) of each slot, slots visited round-robin over the specialties in the shuffled order:
       the stratum available for that specialty with the fewest notes in the sample so far, ties by the shuffled
       strata order;
    3. note: a random draw among the not yet chosen notes of that specialty and stratum.
Writes data/synthetic/panel_validation/sample.json: the note ids and, per note, how it was chosen (specialty, split,
generator, selection group). Packets never show any of this (consulttrace.panel.packets), and the judges never open it.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.sample_syn [--force]
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

from consulttrace.panel.common import (FILES, ROOT, Phase, PanelError, Writes, iter_jsonl, json_bytes, now,
                                       sha256_file)

SEED = 20261217
K_CORE = 15  # = --per-member of the synthetic-read tool
K_EXTRA = 15
READ_TOOL_BUILDER = "scripts/build_synthetic_read_tool.py"
READ_TOOL_HTML = "annotation_tool/ConsultTrace_synthetic_read_v2.html"


def _read_tool_module(root: Path):
    path = Path(root) / READ_TOOL_BUILDER
    spec = importlib.util.spec_from_file_location("build_synthetic_read_tool", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def share1_core(root: Path = ROOT) -> tuple[list[dict], dict]:
    """The share-1 core notes exactly as the synthetic-read tool computes them, and the check against the built tool."""
    bsr = _read_tool_module(root)
    ids = bsr.load_sample(bsr.SAMPLE_FILE)
    recs, warnings = bsr.load_notes(bsr.NOTES_FILE, ids)
    scen = {r["scenario_id"]: r for r in bsr.bat.read_jsonl(bsr.SCEN_FILE) if r["scenario_id"] in recs}
    notes, _ = bsr.build_records(ids, recs, scen, K_CORE)
    core = [{"note_id": n["id"], "read_tool_number": n["num"], "stratum": n["stratum"]}
            for n in notes if n["share"] == 1 and n["core"]]
    check = {"tool_file": READ_TOOL_HTML, "warnings": warnings}
    html = Path(root) / READ_TOOL_HTML
    if html.exists():
        m = re.search(r'<script type="application/json" id="ct-data">(.*?)</script>', html.read_text(encoding="utf-8"), re.S)
        data = json.loads(m.group(1)) if m else {"notes": [], "meta": {}}
        tool_core = [n["id"] for n in data["notes"] if n.get("share") == 1 and n.get("core")]
        check.update(sha256=sha256_file(html), built_at=data["meta"].get("built_at"),
                     matches=tool_core == [c["note_id"] for c in core])
        if not check["matches"]:
            raise PanelError(f"the share-1 core notes recomputed by {READ_TOOL_BUILDER} differ from those in {READ_TOOL_HTML}")
    else:
        check.update(sha256=None, matches=None, note="tool file not found: not checked")
    rel = lambda p: Path(p).resolve().relative_to(Path(root).resolve()).as_posix()  # noqa: E731
    check["inputs"] = {rel(p): sha256_file(p) for p in (bsr.SAMPLE_FILE, bsr.NOTES_FILE, bsr.SCEN_FILE)}
    check["builder_sha256"] = sha256_file(Path(root) / READ_TOOL_BUILDER)
    if len(core) != K_CORE:
        raise PanelError(f"expected {K_CORE} share-1 core notes, got {len(core)}")
    return core, check


def note_meta(root: Path) -> dict[str, dict]:
    """note_id -> specialty, split, generator, statements of every final synthetic note (metadata only)."""
    meta: dict[str, dict] = {}
    for r in iter_jsonl(Path(root) / FILES["syn_statements"]):
        m = meta.setdefault(r["note_id"], {"specialty": r["specialty"], "split": r["split"], "generator": r["generator"],
                                           "n_statements": 0})
        m["n_statements"] += 1
    return meta


def stratified_extra(meta: dict[str, dict], core_ids: list[str], k: int = K_EXTRA, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    pool = {nid: m for nid, m in meta.items() if nid not in set(core_ids)}
    specs = sorted({m["specialty"] for m in meta.values()})
    rng.shuffle(specs)
    strata = sorted({(m["split"], m["generator"]) for m in meta.values()})
    rng.shuffle(strata)
    rank_spec, rank_strat = {s: i for i, s in enumerate(specs)}, {t: i for i, t in enumerate(strata)}
    n_spec = collections.Counter(meta[n]["specialty"] for n in core_ids)
    n_strat = collections.Counter((meta[n]["split"], meta[n]["generator"]) for n in core_ids)
    avail_spec = collections.Counter(m["specialty"] for m in pool.values())
    quota = collections.Counter()
    for _ in range(k):
        s = min((s for s in specs if avail_spec[s] > quota[s]), key=lambda s: (n_spec[s] + quota[s], rank_spec[s]))
        quota[s] += 1
    slots, left = [], dict(quota)
    while any(left.values()):
        for s in specs:
            if left.get(s):
                slots.append(s)
                left[s] -= 1
    chosen: list[dict] = []
    taken: set[str] = set()
    for s in slots:
        avail = {(m["split"], m["generator"]) for nid, m in pool.items() if m["specialty"] == s and nid not in taken}
        stratum = min(avail, key=lambda t: (n_strat[t], rank_strat[t]))
        cands = sorted(nid for nid, m in pool.items()
                       if nid not in taken and (m["specialty"], m["split"], m["generator"]) == (s, *stratum))
        nid = rng.choice(cands)
        taken.add(nid)
        n_strat[stratum] += 1
        n_spec[s] += 1
        chosen.append({"note_id": nid, "draw": len(chosen) + 1, "stratum": f"{stratum[0]} · {stratum[1]}",
                       "pool_size": len(cands)})
    return chosen


def build(root: Path = ROOT, force: bool = False) -> dict:
    phase = Phase("syn", root)
    core, check = share1_core(phase.root)
    meta = note_meta(phase.root)
    missing = [c["note_id"] for c in core if c["note_id"] not in meta]
    if missing:
        raise PanelError(f"share-1 core notes missing from {FILES['syn_statements']}: {missing}")
    extra = stratified_extra(meta, [c["note_id"] for c in core])
    notes = []
    for c in core:
        notes.append({"note_id": c["note_id"], "chosen_by": "share1_core", "read_tool_number": c["read_tool_number"],
                      **meta[c["note_id"]]})
    for e in extra:
        notes.append({"note_id": e["note_id"], "chosen_by": "stratified_extra", "draw": e["draw"],
                      "candidates_in_cell": e["pool_size"], **meta[e["note_id"]]})
    count = lambda f: dict(sorted(collections.Counter(f(n) for n in notes).items()))  # noqa: E731
    sample = {
        "what": "ConsultTrace AI judge panel: synthetic validation sample (phase syn). Not shown to the judges.",
        "created_at": now(), "seed": SEED, "n_notes": len(notes), "n_statements": sum(n["n_statements"] for n in notes),
        "method": {
            "share1_core": f"the {K_CORE} 'Share 1 core' notes of the synthetic-read tool, computed by "
                           f"{READ_TOOL_BUILDER} (load_sample, load_notes, build_records -> stratified_core, per_member "
                           f"{K_CORE}; share 1 = odd list numbers of reviews/testing_agents/qa_synthetic_sample.json)",
            "stratified_extra": f"{K_EXTRA} more from every other final synthetic note "
                                f"({FILES['syn_statements']}): specialty quotas by water-filling over the 30-note sample, "
                                "stratum (split x generator) per slot by water-filling within the specialty, note by a "
                                f"seeded draw; random.Random({SEED}) used in this order: shuffle(specialties), "
                                "shuffle(strata), one choice per slot (consulttrace.panel.sample_syn)",
            "packet_order": "set by consulttrace.panel.packets (sha1 order of the note ids), not by this list"},
        "share1_core_check": check,
        "sources": {FILES["syn_statements"]: sha256_file(phase.path("syn_statements"))},
        "note_ids": [n["note_id"] for n in notes],
        "counts": {"by_chosen_by": count(lambda n: n["chosen_by"]), "by_specialty": count(lambda n: n["specialty"]),
                   "by_split": count(lambda n: n["split"]), "by_generator": count(lambda n: n["generator"]),
                   "by_split_generator": count(lambda n: f"{n['split']} · {n['generator']}")},
        "notes": notes,
    }
    out = phase.path("syn_sample")
    if out.exists() and not Writes.same(out, json_bytes(sample)) and phase.key_file.exists():
        raise PanelError(f"refused: the syn packets ({phase.rel(phase.key_file)}) were built from the current "
                         f"{phase.rel(out)}; remove the packets (and any answers) before changing the sample")
    w = Writes(force)
    w.add(out, json_bytes(sample))
    sample["_written"], sample["_unchanged"] = w.commit(phase.root)
    return sample


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace a different sample.json (refused once packets exist)")
    ap.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        s = build(Path(a.root), a.force)
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    c = s["counts"]
    print(f"sample: {s['n_notes']} notes, {s['n_statements']:,} statements ({'written' if s['_written'] else 'unchanged'}); "
          f"share-1 core matches the tool: {s['share1_core_check']['matches']}")
    for k in ("by_chosen_by", "by_specialty", "by_split_generator"):
        print(f"  {k}: {c[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
