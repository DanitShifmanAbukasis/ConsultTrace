"""Finalize real-note labels, and the human gold-labelling protocol they rest on.

silver (current segmentation, seg_v3) = data/real/labels/real80_silver.jsonl, produced from the segv1 silver labels by
         consulttrace.real.resegment (label carry-over + re-adjudicated split parts). It is NOT recomputed here.
silver (legacy, seg_v1)  = annotator A and B agree -> agreed label, otherwise the adjudicated label (rules v1.2);
         only rebuilt with --rebuild-segv1-silver (writes real80_silver_segv1.jsonl).
gold   = the team's human labels. Two merge paths:
  --gold-blind (the protocol). Humans label the
         *gold set* of every note without seeing any silver, A or B label: the rater files are label-free
         (scripts/build_annotation_tool.py: ConsultTrace_blind_check.html, ConsultTrace_gold_tool.html). The gold set
         (gold_set, GOLD_SET_RULES) is
           (a) statements in plan / impression / recommendation / assessment sections,
           (b) statements in medication sections (current / home / inpatient / discharge medications),
           (c) every statement whose silver, A or B label is not OTHER/HISTORY,
           (d) every statement where A != B, or that silver, A or B flagged uncertain,
           (e) every statement any frozen final system flags CRITICAL (real_dev: every v1 seed of the registered
               systems, DEV_SYSTEMS; real_test: the systems of the systems-freeze manifest; a missing prediction folder
               stops the run), so that no system's false alarm escapes a human (pooling bias),
           (f) a seeded random sample of the remaining statements of each note: one in ten (rounded up), and at least as
               many as the note's c/d-only statements. It masks what c/d membership would reveal (decoys, C-04) and
               measures silver's miss rate outside the gold set.
         The tool embeds membership as a bare flag; the rule letters are only in the gold manifest.
         Who labels what: the 10 blind-check notes (blind_subset, real_dev) are labelled by both members in the label-free
         blind-check file before any silver is shown; those exports are their gold labels (source human_blind_check). The
         other notes are labelled in Gold (blind) mode by one member (odd / even note number), except the double-labelled
         test notes, which both label. Double-labelled sample (double_sample) = the 10 blind-check notes + 15 real_test
         notes (specialty-stratified). There, agreeing labels are final and every disagreement needs an entry from a
         named adjudicator (--adjudication). Statements outside the gold set keep their silver label (source
         "silver_outside_gold_set"). A rater may flag a CRITICAL label "A1: med-list / narrative only"; a gold row is
         a1_only when its final label is CRITICAL and at least one rater flagged it (human_a1_only keeps every flag).
         Firewall: phase 1 (week 10) freezes the 20 real_dev notes (real80_gold_real_dev.jsonl) and refuses any export
         not made with the real_test notes locked, or carrying a real_test label. Phase 2 (after every system is frozen)
         needs the systems-freeze manifest (consulttrace.real.systems_freeze): it must predate the tool build of every
         export and match the hash the exports carry; it adds the 60 real_test notes to the frozen dev labels
         (real80_gold.jsonl). Each freeze writes a manifest: SHA-256 of the gold file, every export and the
         adjudication file (with their hashes), the protocol (rule letters per statement, systems, seeds), the time.
  --gold-export (legacy, ANCHORED): Review-mode exports. Review mode pre-fills the silver label, so these labels are
         anchored on the labeller they should check; kept for compatibility, not for the gold standard.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.finalize_labels --phase 1 --gold-blind EXPORT [EXPORT ...]
        [--adjudication FILE.jsonl] [--dev-systems DIR ...] [--out-dir data/real/labels] [--refreeze]
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.finalize_labels --phase 2 --gold-blind EXPORT [EXPORT ...]
        --systems-freeze results/final_freeze_manifest.json [--adjudication FILE.jsonl]
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.finalize_labels --gold-export export1.json [export2.json ...]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

from consulttrace.real import systems_freeze as sfz

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
ANN = REAL / "annotation"
OUT = REAL / "labels"
NOTES_FILE = REAL / "real80.jsonl"
STMT_FILE = REAL / "real80_statements.jsonl"
SILVER_FILE = OUT / "real80_silver.jsonl"
REVEAL_LOG = ANN / "human_check" / "silver_reveals.jsonl"

LABELS = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]
SUBTYPES = ["MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION"]
PLAIN = {"OTHER", "HISTORY"}
SPLITS = ("real_dev", "real_test")
PHASES = {1: ("real_dev",), 2: ("real_test",)}

# ----------------------------------------------------------------------------------------------------------------
# protocol: gold set, blind subset, double-labelled sample (shared with scripts/build_annotation_tool.py and
# consulttrace.real.human_agreement, so the tool, the merge and the agreement report use one definition)
# ----------------------------------------------------------------------------------------------------------------
# (a) plan-type sections (also the tool's "decision-relevant" section rule)
PLAN_SECTION = re.compile(r"PLAN|RECOMMEND|IMPRESSION|ASSESSMENT|DISCUSSION|FORMULATION|OUTPATIENT|DISPOSITION|FOLLOW",
                          re.I)
# (b) medication sections; a header path that also names allergies ("ALLERGIES: To medications ...") is not one
MED_SECTION = re.compile(r"\bMED(?:ICATION|ICINE)S?\b|\bMEDS\b", re.I)
NOT_MED_SECTION = re.compile(r"ALLERG|SENSITIVIT|INTOLERAN", re.I)
GOLD_SET_RULES = {
    "a": "statement in a plan / impression / recommendation / assessment section",
    "b": "statement in a medication section (current / home / inpatient / discharge medications)",
    "c": "silver, annotator A or annotator B label is not OTHER/HISTORY",
    "d": "annotators A and B disagree, or silver, A or B flagged the statement uncertain",
    "e": "flagged CRITICAL by a frozen final system (real_dev: every v1 seed of the registered systems; real_test: the "
         "systems of the systems-freeze manifest); read from prediction files only",
    "f": "seeded random sample of the statements no other rule selects (outside plan and medication sections): one in "
         "ten per note, rounded up, and at least as many as the note's c/d-only statements; masks c/d membership "
         "(decoys) and measures silver's miss rate outside the gold set",
}
# rule (e), phase 1: the real_dev predictions of every v1 seed (13-15) of the registered systems. The default of the tool
# build, finalize_labels and human_agreement, so they cannot diverge; a missing folder stops them (MissingSystems)
DEV_SYSTEMS = tuple(f"results/predictions/{n}" for n in (
    "bioclinicalbert@realdev", "bioclinicalbert_s14@realdev", "bioclinicalbert_s15@realdev",
    "qwen2.5-1.5b_lora@realdev", "qwen2.5-1.5b_lora_s14@realdev", "qwen2.5-1.5b_lora_s15@realdev",
    "qwen2.5-1.5b_yesno_zero@realdev", "llm_llama70b_zero", "llm_gptoss120b_zero"))
OUTSIDE_SAMPLE_SEED = "consulttrace-outside-v1"
OUTSIDE_SAMPLE_ONE_IN = 10
OUTSIDE_SOURCE = "silver_outside_gold_set"
PROVENANCE = ("Gold-set statements carry human labels made without any silver, A or B label in the rater's file: the "
              "10 blind-check notes from both members' blind-check exports (source human_blind_check), the other notes "
              "from Gold (blind) mode (human, human_agreed); disagreements on the double-labelled sample carry the named "
              "adjudicator's label. Statements outside the gold set keep their silver label (source "
              f"'{OUTSIDE_SOURCE}'): silver, annotator A and annotator B all labelled them OTHER or HISTORY with no A/B "
              "disagreement or uncertainty flag, no frozen system flags them, they are not in a plan / impression / "
              "recommendation / assessment or medication section, and the random outside sample (rule f) did not "
              "draw them; that sample's human labels estimate how often silver misses a CRITICAL among them.")
BLIND_SUBSET_SIZE = 10    # notes of the blind human check (real_dev only); also the real_dev double-labelled sample
DOUBLE_TEST_SIZE = 15     # real_test notes both members label in Gold (blind) mode
LIST_MARKER = re.compile(r"(?:\(?\d{1,2}[.)]|#\d{1,2}[.):]?|[-\u2022*\u25cf\u25aa]|[a-z][.)])")
GAP_HEADER = re.compile(r"(?P<h>[^:]{1,90}?)\s*:\s*(?P<rest>.*)")


def parse_gap(gap: str) -> tuple[list[list[str]], str]:
    """Text between two statements -> header rows (["h", text]) and the list marker ("1.") of the next statement."""
    rows: list[list[str]] = []
    marker = ""
    for line in gap.split("\n"):
        x = line.strip()
        while x:
            if LIST_MARKER.fullmatch(x):
                marker = x
                break
            m = GAP_HEADER.fullmatch(x)
            if m and m.group("h").strip():
                rows.append(["h", m.group("h").strip()])
                marker = ""
                x = m.group("rest").strip()
                continue
            rows.append(["t", x])  # unexpected fragment: keep it visible
            marker = ""
            break
    return rows, marker


def section_paths(notes: list[dict], stmts: list[dict]) -> dict[str, tuple[str, ...]]:
    """{statement_id: header path}: the headers of the last header block above the statement (a sub-header such as
    "On admission:" keeps its parent "MEDICATIONS:") plus the segmenter's own section name."""
    by_note = collections.defaultdict(list)
    for s in stmts:
        by_note[s["note_id"]].append(s)
    out: dict[str, tuple[str, ...]] = {}
    for note in notes:
        text, prev, path = note["text"], 0, ()
        for s in sorted(by_note.get(note["id"], []), key=lambda r: r["start"]):
            heads = tuple(r[1] for r in parse_gap(text[prev:s["start"]])[0] if r[0] == "h")
            if heads:
                path = heads
            out[s["statement_id"]] = path + ((s.get("section") or ""),)
            prev = s["end"]
    return out


def _ab_disagree(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    return a.get("label") != b.get("label") or (a.get("label") == "CRITICAL" and a.get("subtype") != b.get("subtype"))


def gold_set_rules(path: tuple[str, ...], silver: dict | None, a: dict | None, b: dict | None) -> str:
    """Rules a-d (subset of "abcd", see GOLD_SET_RULES) that select a statement; "" = none of them.
    silver / a / b: {"label", "subtype", "uncertain"} records (None when missing)."""
    rules = ""
    if any(PLAN_SECTION.search(h) for h in path):
        rules += "a"
    if any(MED_SECTION.search(h) for h in path) and not any(NOT_MED_SECTION.search(h) for h in path):
        rules += "b"
    labelled = [r for r in (silver, a, b) if r]
    if any(r.get("label") not in PLAIN for r in labelled):
        rules += "c"
    if _ab_disagree(a, b) or any(r.get("uncertain") is True for r in labelled):
        rules += "d"
    return rules


def ab_id(s: dict) -> str:
    """Id of the statement annotators A/B saw: they labelled segmentation v1."""
    return s.get("segv1_statement_id") or s["statement_id"]


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class MissingSystems(SystemExit):
    """A listed rule-(e) system has no predictions for the split: skipping it would silently change the gold set."""


def system_flags(pred_dirs, split: str) -> dict:
    """Rule (e) input: the statements of one split that any of the given systems flags CRITICAL (pred = 1). Reads
    prediction files only, never labels. Every listed system must have <dir>/<split>.jsonl, else MissingSystems.
    Returns {"split", "flagged": {statement_id: [system, ...]}, "found", "missing" (always empty), "files":
    {path: sha256}}."""
    flagged: dict[str, list[str]] = collections.defaultdict(list)
    found, missing, files = [], [], {}
    for d in pred_dirs:
        d = _abs(d)
        f = d / f"{split}.jsonl"
        if not f.is_file():
            missing.append(_rel(d))
            continue
        found.append(_rel(d))
        files[_rel(f)] = _sha256(f)
        for r in _read_jsonl(f):
            if r.get("pred") == 1:
                flagged[r["statement_id"]].append(d.name)
    if missing:
        raise MissingSystems(f"rule (e) needs the {split} predictions ({split}.jsonl) of every listed system; missing for "
                             f"{len(missing)} of {len(missing) + len(found)}: {', '.join(missing)}. Skipping one would "
                             "silently change the gold set: create the predictions first (the @realdev folders come from "
                             "scripts/post_experiments.sh)")
    return {"split": split, "flagged": dict(flagged), "found": found, "missing": missing, "files": files}


def outside_sample(notes: list[dict], stmts: list[dict], selected: dict[str, str]) -> list[str]:
    """Rule (f): per note, the first k statements no other rule selects, in the order of sha1(seed:id), with
    k = max(ceil(pool / 10), c/d-only statements of the note), at most the pool."""
    by_note = collections.defaultdict(list)
    for s in stmts:
        by_note[s["note_id"]].append(s["statement_id"])
    out: list[str] = []
    for note in notes:
        ids = by_note.get(note["id"], [])
        pool = [i for i in ids if i not in selected]
        cd_only = sum(1 for i in ids if i in selected and set(selected[i]) & {"c", "d"} and not set(selected[i]) & {"a", "b"})
        k = min(len(pool), max(-(-len(pool) // OUTSIDE_SAMPLE_ONE_IN), cd_only))
        out += _hash_order(pool, OUTSIDE_SAMPLE_SEED)[:k]
    return out


def gold_set(notes: list[dict], stmts: list[dict], silver: dict[str, dict], A: dict[str, dict], B: dict[str, dict],
             flagged=frozenset(), sample: bool = True) -> dict[str, str]:
    """{statement_id: rule letters} for every gold-set statement of the given notes: rules a-d from sections and the
    silver/A/B labels (silver keyed by current ids; A and B by segmentation-v1 ids, joined through
    segv1_statement_id), e from `flagged` (statement ids flagged by frozen systems), f the random outside sample."""
    paths = section_paths(notes, stmts)
    flagged = set(flagged)
    out = {}
    for s in stmts:
        sid = s["statement_id"]
        rules = gold_set_rules(paths.get(sid, (s.get("section") or "",)), silver.get(sid), A.get(ab_id(s)),
                               B.get(ab_id(s))) + ("e" if sid in flagged else "")
        if rules:
            out[sid] = rules
    if sample:
        out.update({sid: "f" for sid in outside_sample(notes, stmts, out)})
    return out


def gold_set_version(ids) -> str:
    """Short fingerprint of a gold set (the tool embeds it and writes it into every export)."""
    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()[:10]


def gold_set_versions(gold, split_of: dict[str, str]) -> dict[str, str]:
    """Per-split fingerprints: an export is checked against the split its phase finalizes."""
    by = collections.defaultdict(list)
    for sid in gold:
        by[split_of[sid]].append(sid)
    return {sp: gold_set_version(ids) for sp, ids in sorted(by.items())}


def rule_contributions(gold: dict[str, str], split_of: dict[str, str]) -> dict:
    """Per split: the gold-set size, every rule's hits, and what each rule adds in the order a-f."""
    out = {}
    for sp in sorted({split_of[s] for s in gold}):
        rules = [r for s, r in gold.items() if split_of[s] == sp]
        first = collections.Counter(next(k for k in "abcdef" if k in r) for r in rules)
        out[sp] = {"n": len(rules), "hits": {k: sum(k in r for r in rules) for k in "abcdef"},
                   "adds": {k: first[k] for k in "abcdef"}}
    return out


def _hash_order(ids: list[str], salt: str) -> list[str]:
    return sorted(ids, key=lambda i: hashlib.sha1(f"{salt}:{i}".encode()).hexdigest())


def _quotas(sizes: dict[str, int], k: int) -> dict[str, int]:
    """Largest-remainder apportionment of k over strata (ties: larger stratum first, then name)."""
    total = sum(sizes.values())
    k = max(0, min(k, total))
    if not k:
        return {s: 0 for s in sizes}
    exact = {s: k * n / total for s, n in sizes.items()}
    q = {s: int(x) for s, x in exact.items()}
    for s in sorted(sizes, key=lambda s: (-(exact[s] - q[s]), -sizes[s], s))[:k - sum(q.values())]:
        q[s] += 1
    return q


def stratified_pick(notes: list[dict], k: int, key, salt: str, exclude=frozenset()) -> list[str]:
    """k note ids, proportional to the strata key(note) of `notes` (largest remainder); inside a stratum notes are
    taken in the order of sha1(salt:id), skipping `exclude` (a short stratum passes its quota to the largest ones).
    Deterministic; returned in input order."""
    sizes = collections.Counter(key(n) for n in notes)
    quota = _quotas(dict(sizes), k)
    pools = {s: _hash_order([n["id"] for n in notes if key(n) == s and n["id"] not in exclude], salt) for s in sizes}
    chosen, short = [], 0
    for s in sorted(sizes):
        take = min(quota[s], len(pools[s]))
        chosen += pools[s][:take]
        pools[s] = pools[s][take:]
        short += quota[s] - take
    while short and any(pools.values()):
        s = max((s for s in pools if pools[s]), key=lambda s: (len(pools[s]), s))
        chosen.append(pools[s].pop(0))
        short -= 1
    order = {n["id"]: i for i, n in enumerate(notes)}
    return sorted(chosen, key=order.get)


def _specialty(n: dict) -> str:
    return n.get("specialty_group") or ""


def blind_subset(notes: list[dict], k: int = BLIND_SUBSET_SIZE) -> list[str]:
    """Notes of the blind check: real_dev only (no test note is opened), stratified by specialty group. Both members
    label every statement of them in the label-free blind-check file; those exports are also their gold labels."""
    dev = [n for n in notes if n.get("split") == "real_dev"]
    return stratified_pick(dev, k, _specialty, "consulttrace-blind")


def double_sample(notes: list[dict], k_test: int = DOUBLE_TEST_SIZE) -> list[str]:
    """Notes both members label: the 10 blind-check notes (real_dev, labelled in the blind check) and k_test real_test
    notes, stratified by specialty group (labelled in Gold (blind) mode in phase 2)."""
    test = [n for n in notes if n.get("split") == "real_test"]
    chosen = set(blind_subset(notes)) | set(stratified_pick(test, k_test, _specialty, "consulttrace-double"))
    return [n["id"] for n in notes if n["id"] in chosen]


# ----------------------------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load(who: str) -> dict:
    out = {}
    for p in sorted((ANN / who).glob("batch_*.jsonl")):
        for r in _read_jsonl(p):
            out[r["statement_id"]] = r
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-") or "anonymous"


def _show(label: str | None, subtype: str | None) -> str:
    return f"{label}/{subtype}" if label == "CRITICAL" and subtype else str(label)


def _time(s) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.astimezone()


def _before(a, b) -> bool:
    ta, tb = _time(a), _time(b)
    return bool(ta and tb and ta < tb)


def silver() -> dict:
    A, B = _load("A"), _load("B")
    adj = {}
    p = ANN / "adjudicated" / "adjudications.jsonl"
    if p.exists():
        adj = {r["statement_id"]: r for r in _read_jsonl(p)}
    stm = [r["statement_id"] for r in _read_jsonl(REAL / "real80_statements_segv1.jsonl")]
    lab = {}
    for s in stm:
        if s in adj:
            r = adj[s]
            lab[s] = {"statement_id": s, "label": r["label"], "subtype": r.get("subtype"), "uncertain": bool(r.get("uncertain")),
                      "source": "adjudicated", "rule": r.get("rule")}
        else:
            a, b = A[s], B[s]
            assert a["label"] == b["label"], f"unadjudicated disagreement {s}"
            lab[s] = {"statement_id": s, "label": a["label"], "subtype": a.get("subtype") or b.get("subtype"),
                      "uncertain": False, "source": "agreed"}
    return lab


def load_protocol(dev_systems=DEV_SYSTEMS, freeze: dict | None = None) -> dict:
    """Everything the gold protocol needs, from the data files. Without a systems freeze only real_dev is defined (rule
    e for real_test needs the frozen systems); with one (systems_freeze.load) both splits are."""
    notes, stmts = _read_jsonl(NOTES_FILE), _read_jsonl(STMT_FILE)
    split_note = {n["id"]: n.get("split") for n in notes}
    for s in stmts:
        s["split"] = s.get("split") or split_note.get(s["note_id"])
    silver_rows = {r["statement_id"]: r for r in _read_jsonl(SILVER_FILE)}
    defined = ("real_dev", "real_test") if freeze else ("real_dev",)
    dev = system_flags(dev_systems, "real_dev")
    test = system_flags(sfz.prediction_dirs(freeze["manifest"]), "real_test") if freeze else None
    flagged = set(dev["flagged"]) | (set(test["flagged"]) if test else set())
    in_scope = [n for n in notes if n.get("split") in defined]
    gold = gold_set(in_scope, [s for s in stmts if s["split"] in defined], silver_rows, _load("A"), _load("B"), flagged)
    split_of = {s["statement_id"]: s["split"] for s in stmts}
    return {"notes": notes, "stmts": stmts, "silver": silver_rows, "gold": gold, "split_of": split_of,
            "defined_splits": list(defined), "versions": gold_set_versions(gold, split_of),
            "dev_systems": dev, "test_systems": test, "freeze": freeze,
            "blind": blind_subset(notes), "double": double_sample(notes)}


def first_reveal(path=REVEAL_LOG, split: str = "real_dev") -> str | None:
    """Time of the first silver reveal (consulttrace.real.human_agreement) covering a split, or None."""
    p = _abs(path)
    if not p.exists():
        return None
    times = [r.get("revealed_at") for r in _read_jsonl(p) if split in (r.get("splits") or [])]
    times = [t for t in times if _time(t)]
    return min(times, key=_time) if times else None


# ----------------------------------------------------------------------------------------------------------------
# gold-blind merge
# ----------------------------------------------------------------------------------------------------------------
Human = collections.namedtuple("Human", "label subtype uncertain a1 origin")


class GoldRefused(SystemExit):
    """Finalizing is refused (missing labels, missing adjudications, inconsistent exports, ...)."""


def read_export_file(path: Path) -> dict:
    """{"path", "sha256", "obj"} of one tool export (the hash is of the exact bytes used)."""
    raw = Path(path).read_bytes()
    return {"path": _rel(path), "sha256": hashlib.sha256(raw).hexdigest(), "obj": json.loads(raw.decode("utf-8"))}


def read_adjudications(path: Path) -> list[dict]:
    """Adjudication file: JSONL, one {statement_id, label, subtype, adjudicator, rationale[, uncertain]} per line."""
    return _read_jsonl(path)


def _check_adjudication(e: dict) -> str | None:
    sid = e.get("statement_id")
    if not sid:
        return "entry without statement_id"
    if e.get("label") not in LABELS:
        return f"{sid}: label {e.get('label')!r} is not one of {LABELS}"
    if e["label"] == "CRITICAL" and e.get("subtype") not in SUBTYPES:
        return f"{sid}: CRITICAL needs a subtype from {SUBTYPES}"
    if not str(e.get("adjudicator") or "").strip():
        return f"{sid}: no adjudicator named (field 'adjudicator')"
    if not str(e.get("rationale") or "").strip():
        return f"{sid}: no rationale"
    return None


def _export_problems(obj: dict, tool: dict, mode: str, verified: dict, by_id: dict, *, phase: int, splits,
                     versions: dict, blind_notes: set, systems_freeze: dict | None, reveal_at: str | None) -> list[str]:
    """Why one export cannot be gold input (empty = fine): firewall (C-03), label-free origin (C-01), blind-check
    rules (C-05)."""
    out = []
    note_of = lambda sid: by_id[sid]["note_id"]  # noqa: E731
    known = [sid for sid in verified if sid in by_id]
    if phase == 1:
        if tool.get("test_notes_locked") is not True:
            out.append("not made with the real_test notes locked (phase 1 never opens them)")
        test = [sid for sid in known if by_id[sid].get("split") == "real_test"]
        if test:
            out.append(f"{len(test)} verified real_test labels in phase 1, e.g. {test[:3]}")
    if mode == "blind":
        if phase != 1:
            out.append("a blind-check export: blind-check labels are phase-1 input")
        other = sorted({note_of(s) for s in known if note_of(s) not in blind_notes})
        if other:
            out.append(f"Blind-mode labels on {len(other)} notes outside the blind-check subset (e.g. {other[:3]}): only "
                       "the blind-check notes take gold labels from Blind mode")
        if obj.get("revealed"):
            out.append("the silver comparison was revealed in the session that made this export")
        if reveal_at and not _before(obj.get("exported_at"), reveal_at):
            out.append(f"exported at {obj.get('exported_at')}, not before the first silver reveal ({reveal_at}): blind-"
                       "check labels are gold input only if exported before it")
        return out
    on_blind = sorted({note_of(s) for s in known if note_of(s) in blind_notes})
    if on_blind:
        out.append(f"Gold (blind) labels on blind-check notes (e.g. {on_blind[:3]}): their gold comes from the blind check")
    for sp in splits:
        have = (tool.get("gold_set_versions") or {}).get(sp)
        if have != versions.get(sp):
            out.append(f"built on {sp} gold set {have!r}, the current one is {versions.get(sp)!r} (silver, the systems or "
                       "the rules changed since that build: rebuild the tool, import the export, label the new gold-set "
                       "statements, export again)")
    if phase == 2:
        if not systems_freeze:
            out.append("phase 2 needs the systems-freeze manifest (--systems-freeze)")
        else:
            if tool.get("systems_freeze_sha256") != systems_freeze["sha256"]:
                out.append(f"made with a tool that carries systems-freeze {str(tool.get('systems_freeze_sha256'))[:12]!r}, "
                           f"not the manifest's {systems_freeze['sha256'][:12]!r}")
            if not _before(systems_freeze.get("created_at"), tool.get("built_at")):
                out.append(f"tool built at {tool.get('built_at')}, not after the systems freeze "
                           f"({systems_freeze.get('created_at')})")
    return out


def merge_gold_blind(exports: list[dict], stmts: list[dict], silver: dict[str, dict], gold: dict[str, str],
                     double_notes, splits, adjudications: list[dict] | None = None, *, blind_notes=(), phase: int = 1,
                     versions: dict | None = None, systems_freeze: dict | None = None,
                     reveal_at: str | None = None) -> dict:
    """Merge label-free exports into gold labels for the statements of `splits`.

    exports: [{"path", "sha256", "obj"}] (read_export_file): Gold (blind) exports and, in phase 1, blind-check exports
    (Blind mode, label-free file) for the blind-check notes; stmts: statement rows (file order, with split); silver: {id:
    silver row}; gold: {id: rule letters} (gold_set); double_notes: note ids labelled by both members; adjudications:
    {statement_id, label, subtype, adjudicator, rationale}; blind_notes: the blind-check notes; versions: per-split gold
    -set versions (default: from gold); systems_freeze: {"sha256", "created_at"} (phase 2); reveal_at: the first silver
    reveal of the blind check (human_agreement), which blind-check exports must predate. A rater's a1_only flag counts
    only on a CRITICAL label; a row is a1_only when its final label is CRITICAL and at least one rater flagged it.
    Returns {"rows", "stats", "warnings", "exports", "adjudication"}; raises GoldRefused listing every problem."""
    splits, double_notes, blind_notes = set(splits), set(double_notes), set(blind_notes)
    by_id = {s["statement_id"]: s for s in stmts}
    versions = versions or gold_set_versions(gold, {s["statement_id"]: s.get("split") for s in stmts})
    errors, warnings, no_subtype, bulk = [], [], [], []
    per_annot: dict[tuple, list[dict]] = collections.defaultdict(list)
    ignored = collections.Counter()
    export_info = []
    for e in exports:
        obj, name = e["obj"], e["path"]
        if not isinstance(obj, dict) or not isinstance(obj.get("labels"), dict):
            errors.append(f"{name}: not an export of the annotation tool (no \"labels\")")
            continue
        mode, tool = obj.get("mode"), obj.get("tool") if isinstance(obj.get("tool"), dict) else {}
        if mode not in ("gold_blind", "blind"):
            why = {"review": "Review mode is anchored on silver (legacy path: --gold-export)"}
            errors.append(f"{name}: mode {mode!r}, expected 'gold_blind' or a blind-check export — "
                          + why.get(mode, "not gold input"))
            continue
        if tool.get("label_free") is not True:
            errors.append(f"{name}: made with a file that embeds the silver/A/B labels (the maintainer file); gold input "
                          "comes only from the label-free rater files (ConsultTrace_gold_tool.html, "
                          "ConsultTrace_blind_check.html)")
            continue
        seg = tool.get("segmenter")
        if seg and "v3" not in str(seg):
            errors.append(f"{name}: made on segmentation {seg!r}, expected the current seg_v3")
            continue
        annot = str(obj.get("annotator") or "").strip()
        if not annot:
            errors.append(f"{name}: no annotator name")
            continue
        verified = {sid: x for sid, x in obj["labels"].items() if isinstance(x, dict) and x.get("verified")}
        problems = _export_problems(obj, tool, mode, verified, by_id, phase=phase, splits=splits, versions=versions,
                                    blind_notes=blind_notes, systems_freeze=systems_freeze, reveal_at=reveal_at)
        if problems:
            errors += [f"{name}: {p}" for p in problems]
            continue
        origin = "blind_check" if mode == "blind" else "gold"
        labels = {}
        for sid, x in verified.items():
            if sid not in by_id:
                ignored["unknown statement id"] += 1
            elif sid not in gold:
                ignored["outside the gold set"] += 1
            elif by_id[sid].get("split") not in splits:
                ignored[f"note in {by_id[sid].get('split')} (not finalized in this phase)"] += 1
            elif x.get("label") not in LABELS:
                errors.append(f"{name}: {sid} has the invalid label {x.get('label')!r}")
            elif x["label"] == "CRITICAL" and x.get("subtype") not in SUBTYPES:
                no_subtype.append(f"{sid} ({annot})")
            elif x.get("bulk") is True:
                bulk.append(f"{sid} ({annot})")
            else:
                labels[sid] = Human(x["label"], x.get("subtype") if x["label"] == "CRITICAL" else None,
                                    bool(x.get("uncertain")), x["label"] == "CRITICAL" and x.get("a1_only") is True, origin)
        per_annot[(_slug(annot), origin)].append({"annotator": annot, "exported_at": str(obj.get("exported_at") or ""),
                                                  "labels": labels})
        export_info.append({"path": name, "sha256": e["sha256"], "annotator": annot, "mode": mode,
                            "exported_at": obj.get("exported_at"), "n_labels_used": len(labels),
                            "tool": {k: tool.get(k) for k in ("version", "build", "built_at", "label_free",
                                                              "gold_set_versions", "segmenter", "test_notes_locked",
                                                              "systems_freeze_sha256")}})
    if no_subtype:
        errors.append(f"{len(no_subtype)} CRITICAL labels without a subtype (every gold CRITICAL needs one): "
                      f"{no_subtype[:8]}")
    if bulk:
        errors.append(f"{len(bulk)} bulk-applied labels (gold labels are set one by one): {bulk[:8]}")
    for why, n in sorted(ignored.items()):
        warnings.append(f"{n} verified labels ignored: {why}")
    # one label per annotator and statement: the later export wins
    human: dict[str, dict[str, Human]] = collections.defaultdict(dict)
    names = {}
    for (key, _), es in per_annot.items():
        es.sort(key=lambda e: e["exported_at"])
        names[key] = es[-1]["annotator"]
        for e in es:
            for sid, lab in e["labels"].items():
                human[sid][key] = lab
    if len(names) > 2:
        warnings.append(f"{len(names)} annotators: {sorted(names.values())} (two spellings of one name count as two "
                        "people)")
    adj, adj_errors = {}, []
    for e in adjudications or []:
        problem = _check_adjudication(e)
        if problem:
            adj_errors.append(problem)
        elif e["statement_id"] in adj:
            adj_errors.append(f"{e['statement_id']}: two adjudication entries")
        else:
            adj[e["statement_id"]] = e
    errors += [f"adjudication file: {p}" for p in adj_errors]

    rows, missing, half_double, todo = [], [], [], []
    used_adj, self_adj = set(), 0
    dstat, a1stat = collections.Counter(), collections.Counter()

    def row(sid: str, label: str, subtype, uncertain: bool, source: str, in_gold: bool, sv: dict, a1: bool = False,
            **extra) -> dict:
        return {"statement_id": sid, "label": label, "subtype": subtype if label == "CRITICAL" else None,
                "uncertain": bool(uncertain), "a1_only": bool(a1) and label == "CRITICAL", "source": source,
                "gold_set": in_gold, "gold_rules": gold.get(sid, ""), "silver_label": sv["label"],
                "silver_subtype": sv.get("subtype"), "silver_source": sv.get("source"), **extra}

    for s in stmts:
        sid = s["statement_id"]
        if s.get("split") not in splits:
            continue
        sv = silver[sid]
        if sid not in gold:
            rows.append(row(sid, sv["label"], sv.get("subtype"), sv.get("uncertain"), OUTSIDE_SOURCE, False, sv))
            continue
        h = human.get(sid, {})
        in_double = s["note_id"] in double_notes
        if not h:
            missing.append(sid)
            continue
        if in_double:
            dstat["gold_set_statements"] += 1
            if len(h) < 2:
                half_double.append(sid)
        blind = next(iter(h.values())).origin == "blind_check"
        if len(h) == 1:
            (key, x), = h.items()
            rows.append(row(sid, x.label, x.subtype, x.uncertain,
                            f"{'human_blind_check' if blind else 'human'}:{names[key]}", True, sv, x.a1))
            continue
        dstat["both_labelled"] += in_double
        shown = {names[k]: _show(x.label, x.subtype) for k, x in sorted(h.items())}
        # A1-only survives only on a final CRITICAL label that at least one rater flagged; every rater's flag is kept
        flags = {names[k]: x.a1 for k, x in sorted(h.items())}
        if in_double and all(x.label == "CRITICAL" for x in h.values()):
            n_flag = sum(flags.values())
            a1stat["both_critical"] += 1
            a1stat["all_flagged" if n_flag == len(h) else "none_flagged" if not n_flag else "some_flagged"] += 1
        kinds = {(x.label, x.subtype if x.label == "CRITICAL" else None) for x in h.values()}
        if len(kinds) == 1:
            lab, sub = kinds.pop()
            who = "+".join(names[k] for k in sorted(h))
            rows.append(row(sid, lab, sub, any(x.uncertain for x in h.values()),
                            f"{'human_blind_check' if blind else 'human_agreed'}:{who}", True, sv, any(flags.values()),
                            human_labels=shown, human_a1_only=flags))
            dstat["agreed"] += 1
            continue
        same_label = len({x.label for x in h.values()}) == 1
        dstat["subtype_disagreements" if same_label else "label_disagreements"] += 1
        e = adj.get(sid)
        if not e:
            todo.append({"statement_id": sid, "label": None, "subtype": None, "adjudicator": "", "rationale": "",
                         "humans": shown, "note_id": s["note_id"], "split": s.get("split"),
                         "section": s.get("section") or "", "text": s.get("text", "")})
            continue
        used_adj.add(sid)
        if _slug(e["adjudicator"]) in h:
            self_adj += 1
        who = str(e["adjudicator"]).strip()
        rows.append(row(sid, e["label"], e.get("subtype"), e.get("uncertain"),
                        f"{'human_blind_check_adjudicated' if blind else 'human_adjudicated'}:{who}", True, sv,
                        any(flags.values()), human_labels=shown, human_a1_only=flags, adjudicator=who,
                        adjudication_rationale=str(e["rationale"]).strip()))
        dstat["adjudicated"] += 1
    if missing:
        per_note = collections.Counter(by_id[i]["note_id"] for i in missing)
        errors.append(f"{len(missing)} gold-set statements have no human label, in {len(per_note)} notes: "
                      + ", ".join(f"{n} ({k})" for n, k in sorted(per_note.items())) + f"; e.g. {missing[:5]}")
    if half_double:
        per_note = collections.Counter(by_id[i]["note_id"] for i in half_double)
        errors.append(f"{len(half_double)} gold-set statements of the double-labelled sample have only one human label "
                      "(both members label these notes): " + ", ".join(f"{n} ({k})" for n, k in sorted(per_note.items())))
    if todo:
        errors.append(f"{len(todo)} human-human disagreement(s) on the double-labelled sample without an adjudication entry "
                      "(add one line per statement to the --adjudication file; the template lines are printed below)")
    unused = sorted(set(adj) - used_adj)
    if unused:
        warnings.append(f"{len(unused)} adjudication entries not used (not a disagreement in this phase): {unused[:5]}")
    if self_adj:
        warnings.append(f"{self_adj} disagreements were adjudicated by one of the two annotators of that statement")
    if errors:
        raise GoldRefused("refusing to finalize gold:\n  - " + "\n  - ".join(errors)
                          + ("\n\nadjudication template (fill label, subtype, adjudicator, rationale):\n"
                             + "\n".join(json.dumps(t, ensure_ascii=False) for t in todo) if todo else ""))
    stats = {"double_sample": {"notes": sorted(n for n in double_notes if any(s["note_id"] == n and s.get("split") in splits
                                                                               for s in stmts)),
                               **{k: dstat[k] for k in ("gold_set_statements", "both_labelled", "agreed",
                                                        "label_disagreements", "subtype_disagreements", "adjudicated")},
                               "self_adjudicated": self_adj,
                               "a1_flags_where_all_raters_said_critical": {
                                   k: a1stat[k] for k in ("both_critical", "all_flagged", "some_flagged", "none_flagged")}},
             "annotators": sorted(names.values())}
    adj_info = {"n_entries": len(adj), "n_used": len(used_adj),
                "adjudicators": sorted({str(adj[i]["adjudicator"]).strip() for i in used_adj})}
    return {"rows": rows, "stats": stats, "warnings": warnings, "exports": export_info, "adjudication": adj_info}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """Wilson score interval for k successes in n."""
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def split_stats(rows: list[dict], split_of: dict[str, str]) -> dict:
    """Per split: statements, gold set (and what each rule adds), label sources, labels changed vs silver, CRITICAL in
    and outside the gold set, A1-only, the statements two humans labelled, and the random outside sample (rule f):
    the share humans label CRITICAL there estimates silver's miss rate outside the gold set (Wilson 95%)."""
    out = {}
    for sp in sorted({split_of[r["statement_id"]] for r in rows}):
        rs = [r for r in rows if split_of[r["statement_id"]] == sp]
        g = [r for r in rs if r.get("gold_set")]
        multi = [r for r in g if r.get("human_labels")]
        src = collections.Counter(r["source"].split(":")[0] for r in rs)
        rules = [r.get("gold_rules") or "" for r in g]
        first = collections.Counter(next((k for k in "abcdef" if k in x), "?") for x in rules)
        f_rows = [r for r in g if "f" in (r.get("gold_rules") or "")]
        f_crit = sum(r["label"] == "CRITICAL" for r in f_rows)
        out[sp] = {"n_statements": len(rs), "gold_set": len(g), "sources": dict(sorted(src.items())),
                   "rule_hits": {k: sum(k in x for x in rules) for k in "abcdef"},
                   "rule_adds": {k: first[k] for k in "abcdef"},
                   "changed_vs_silver": sum(r["label"] != r["silver_label"] for r in g),
                   "changed_binary": sum((r["label"] == "CRITICAL") != (r["silver_label"] == "CRITICAL") for r in g),
                   "silver_critical_in_gold_set": sum(r["silver_label"] == "CRITICAL" for r in g),
                   "silver_critical_outside": sum(r["label"] == "CRITICAL" for r in rs if not r.get("gold_set")),
                   "gold_critical": sum(r["label"] == "CRITICAL" for r in rs),
                   "gold_labels": dict(collections.Counter(r["label"] for r in rs)),
                   "gold_critical_a1_only": sum(r["label"] == "CRITICAL" and bool(r.get("a1_only")) for r in rs),
                   "labelled_by_two_humans": {"n": len(multi),
                                              "agreed": sum(not r.get("adjudicator") for r in multi),
                                              "adjudicated": sum(bool(r.get("adjudicator")) for r in multi)},
                   "outside_sample": {"n": len(f_rows), "human_critical": f_crit,
                                      "rate": f_crit / len(f_rows) if f_rows else None, "wilson95": wilson(f_crit, len(f_rows)),
                                      "outside_statements": sum(1 for r in rs if not r.get("gold_set")) + len(f_rows)}}
    return out


def gold_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def gold_name(phase: int) -> str:
    return "real80_gold_real_dev" if phase == 1 else "real80_gold"


def build_manifest(data: bytes, gold_path: Path, *, phase: int, splits, merged: dict, rows: list[dict],
                   split_of: dict[str, str], protocol: dict, inputs: dict, adjudication_file: dict | None,
                   phase1: dict | None = None, replaces: dict | None = None, frozen_at: str | None = None,
                   systems_freeze: dict | None = None) -> dict:
    """The freeze record of one gold file: its SHA-256, the exports, adjudications and inputs used, and the time."""
    return {"what": f"ConsultTrace real-note gold labels, gold-blind protocol, phase {phase} ({', '.join(splits)})",
            "gold_file": _rel(gold_path), "gold_sha256": hashlib.sha256(data).hexdigest(), "n_statements": len(rows),
            "frozen_at": frozen_at or datetime.now().astimezone().isoformat(timespec="seconds"),
            "phase": phase, "splits": list(splits), "provenance": PROVENANCE, "protocol": protocol,
            "systems_freeze": ({k: systems_freeze.get(k) for k in ("path", "sha256", "created_at")}
                               if systems_freeze else None),
            "exports": merged["exports"],
            "adjudication": dict(merged["adjudication"], **(adjudication_file or {"path": None, "sha256": None})),
            "inputs": inputs, "phase1": phase1, "stats": {"by_split": split_stats(rows, split_of), **merged["stats"]},
            "warnings": merged["warnings"], "replaces": replaces}


def _systems_record(flags: dict | None) -> dict | None:
    return {k: flags[k] for k in ("split", "found", "missing", "files")} | {"n_flagged": len(flags["flagged"])} if flags else None


def finalize_gold_blind(export_paths: list[Path], phase: int, adjudication: Path | None = None,
                        out_dir: Path = OUT, refreeze: bool = False, dev_systems=DEV_SYSTEMS,
                        systems_freeze: Path | None = None, reveal_log: Path = REVEAL_LOG) -> dict:
    """Merge label-free exports for one phase and freeze the result (gold JSONL + manifest). Returns the manifest."""
    if phase == 2 and not systems_freeze:
        raise GoldRefused("phase 2 needs the systems-freeze manifest (--systems-freeze results/final_freeze_manifest.json): "
                          "the real_test notes are labelled only after every final system is frozen")
    freeze = sfz.load(systems_freeze) if systems_freeze else None
    P = load_protocol(dev_systems, freeze)
    stmts, gold, split_of = P["stmts"], P["gold"], P["split_of"]
    reveal_at = first_reveal(reveal_log, "real_dev")
    adj_rows = read_adjudications(adjudication) if adjudication else []
    merged = merge_gold_blind([read_export_file(p) for p in export_paths], stmts, P["silver"], gold, P["double"],
                              PHASES[phase], adj_rows, blind_notes=P["blind"], phase=phase, versions=P["versions"],
                              systems_freeze=freeze, reveal_at=reveal_at)
    out_dir = Path(out_dir)
    gold_path = out_dir / f"{gold_name(phase)}.jsonl"
    man_path = out_dir / f"{gold_name(phase)}.manifest.json"
    replaces = None
    if gold_path.exists() or man_path.exists():
        if not refreeze:
            raise GoldRefused(f"{_rel(gold_path)} is frozen already; pass --refreeze to replace it (the new manifest "
                              "records the replaced one)")
        old = json.loads(man_path.read_text()) if man_path.exists() else {}
        replaces = {"gold_sha256": old.get("gold_sha256") or (_sha256(gold_path) if gold_path.exists() else None),
                    "frozen_at": old.get("frozen_at")}
        if phase == 1 and (out_dir / f"{gold_name(2)}.jsonl").exists():
            merged["warnings"].append(f"{gold_name(2)}.jsonl (phase 2) contains the replaced real_dev labels: "
                                      "refreeze phase 2 too")
    rows, phase1 = merged["rows"], None
    if phase == 2:
        p1, m1 = out_dir / f"{gold_name(1)}.jsonl", out_dir / f"{gold_name(1)}.manifest.json"
        if not p1.exists() or not m1.exists():
            raise GoldRefused(f"phase 2 needs the frozen phase-1 gold ({_rel(p1)} + manifest): run --phase 1 first")
        man1 = json.loads(m1.read_text())
        if _sha256(p1) != man1.get("gold_sha256"):
            raise GoldRefused(f"{_rel(p1)} does not match the SHA-256 in its manifest: the frozen dev gold was edited")
        dev_rows = _read_jsonl(p1)
        dev_ids = [s["statement_id"] for s in stmts if s["split"] == "real_dev"]
        if sorted(r["statement_id"] for r in dev_rows) != sorted(dev_ids):
            raise GoldRefused(f"{_rel(p1)} does not cover exactly the real_dev statements of the current segmentation")
        if (man1.get("protocol") or {}).get("gold_set_versions", {}).get("real_dev") != P["versions"].get("real_dev"):
            merged["warnings"].append("the real_dev gold set changed since phase 1 (phase-1 rows are kept as frozen)")
        by_id = {r["statement_id"]: r for r in dev_rows + rows}
        rows = [by_id[s["statement_id"]] for s in stmts if s["statement_id"] in by_id]
        phase1 = {"file": _rel(p1), "sha256": man1["gold_sha256"], "frozen_at": man1.get("frozen_at")}
    protocol = {"gold_set_rules": GOLD_SET_RULES, "defined_splits": P["defined_splits"],
                "gold_set_versions": P["versions"], "contributions": rule_contributions(gold, split_of),
                "gold_rules": dict(sorted(gold.items())),
                "outside_sample": {"seed": OUTSIDE_SAMPLE_SEED, "one_in": OUTSIDE_SAMPLE_ONE_IN,
                                   "ids": sorted(s for s, r in gold.items() if r == "f")},
                "systems": {"real_dev": _systems_record(P["dev_systems"]), "real_test": _systems_record(P["test_systems"])},
                "double_sample": {sp: [n for n in P["double"] if split_of_note(P["notes"], n) == sp] for sp in SPLITS},
                "blind_subset": P["blind"], "first_silver_reveal": reveal_at, "reveal_log": _rel(_abs(reveal_log))}
    inputs = {_rel(p): _sha256(p) for p in (NOTES_FILE, STMT_FILE, SILVER_FILE)}
    adj_file = {"path": _rel(adjudication), "sha256": _sha256(adjudication)} if adjudication else None
    data = gold_bytes(rows)
    manifest = build_manifest(data, gold_path, phase=phase, splits=sorted({split_of[r["statement_id"]] for r in rows}),
                              merged=merged, rows=rows, split_of=split_of, protocol=protocol, inputs=inputs,
                              adjudication_file=adj_file, phase1=phase1, replaces=replaces, systems_freeze=freeze)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_path.write_bytes(data)
    man_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def split_of_note(notes: list[dict], note_id: str) -> str | None:
    return next((n.get("split") for n in notes if n["id"] == note_id), None)


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------
def _legacy_review_merge(paths: list[str], lab: dict) -> None:
    if (OUT / "real80_gold.manifest.json").exists():
        raise SystemExit(f"{_rel(OUT / 'real80_gold.jsonl')} is a frozen gold-blind file (manifest present); the "
                         "Review-mode path would overwrite it")
    print("NOTE: --gold-export merges Review-mode labels, which start from the silver label (anchored). The gold "
          "standard uses --gold-blind.")
    gold = {k: dict(v) for k, v in lab.items()}
    changed, verified, unknown = 0, 0, 0
    for p in paths:
        exp = json.loads(Path(p).read_text())
        if exp.get("mode") in ("blind", "gold_blind"):
            print(f"warning: {p} is a {exp.get('mode')} export (Blind: agreement data; Gold (blind): use --gold-blind)")
        seg = exp.get("segmentation") or exp.get("segmentation_version") or (exp.get("tool") or {}).get("segmenter")
        if seg and "v3" not in str(seg):
            raise SystemExit(f"{p}: export made on segmentation {seg!r}, expected the current seg_v3")
        for sid, v in exp.get("labels", {}).items():
            if not v.get("verified"):
                continue
            if sid not in gold:
                unknown += 1
                continue
            verified += 1
            if v["label"] != gold[sid]["label"]:
                changed += 1
            gold[sid].update({"label": v["label"], "subtype": v.get("subtype") if v["label"] == "CRITICAL" else None,
                              "source": f"human:{exp.get('annotator', '?')}", "silver_label": lab[sid]["label"]})
    with open(OUT / "real80_gold.jsonl", "w") as fh:
        for r in gold.values():
            fh.write(json.dumps(r) + "\n")
    print(f"gold: {verified} statements verified by humans, {changed} labels changed vs silver, {unknown} unknown ids skipped "
          f"-> {OUT / 'real80_gold.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold-blind", nargs="+", type=Path, metavar="EXPORT",
                    help="label-free exports: Gold (blind) exports of ConsultTrace_gold_tool.html and, in phase 1, the "
                         "blind-check exports of ConsultTrace_blind_check.html (both members, every session)")
    ap.add_argument("--phase", type=int, choices=sorted(PHASES),
                    help="1 = freeze the real_dev notes (week 10); 2 = add the real_test notes to the frozen dev labels "
                         "(only after every system is frozen; needs --systems-freeze)")
    ap.add_argument("--adjudication", type=Path, metavar="FILE",
                    help="JSONL, one {statement_id, label, subtype, adjudicator, rationale} per human-human disagreement "
                         "on the double-labelled sample")
    ap.add_argument("--dev-systems", nargs="+", default=list(DEV_SYSTEMS), metavar="DIR",
                    help="prediction folders whose real_dev flags join the gold set (rule e); must equal the tool build's "
                         "(default: every v1 seed of the registered systems, DEV_SYSTEMS; a missing folder stops the run)")
    ap.add_argument("--systems-freeze", type=Path, metavar="MANIFEST",
                    help="systems-freeze manifest (consulttrace.real.systems_freeze); required for phase 2")
    ap.add_argument("--reveal-log", type=Path, default=REVEAL_LOG,
                    help="silver reveals written by human_agreement (default: %(default)s)")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="where the gold file and its manifest go (default: %(default)s)")
    ap.add_argument("--refreeze", action="store_true", help="replace an existing frozen gold file (recorded in the manifest)")
    ap.add_argument("--gold-export", nargs="*", default=[],
                    help="LEGACY, ANCHORED: Review-mode exports (pre-filled with silver), merged over silver into "
                         "real80_gold.jsonl. Not the gold standard; use --gold-blind")
    ap.add_argument("--rebuild-segv1-silver", action="store_true", help="recompute the legacy seg_v1 silver labels from A/B + adjudication")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.rebuild_segv1_silver:
        lab1 = silver()
        with open(OUT / "real80_silver_segv1.jsonl", "w") as fh:
            for r in lab1.values():
                fh.write(json.dumps(r) + "\n")
        print(f"segv1 silver: {len(lab1)} statements; {dict(collections.Counter(r['label'] for r in lab1.values()))}")
    lab = {r["statement_id"]: r for r in _read_jsonl(SILVER_FILE)}
    cur = {r["statement_id"] for r in _read_jsonl(STMT_FILE)}
    assert set(lab) == cur, "real80_silver.jsonl does not match the current segmentation (real80_statements.jsonl)"
    print(f"silver (current segmentation): {len(lab)} statements; {dict(collections.Counter(r['label'] for r in lab.values()))}")
    if a.gold_blind:
        if a.gold_export:
            raise SystemExit("use either --gold-blind or --gold-export, not both")
        if a.phase is None:
            raise SystemExit("--gold-blind needs --phase 1 (real_dev) or --phase 2 (real_test, after every system is frozen)")
        man = finalize_gold_blind(a.gold_blind, a.phase, a.adjudication, a.out_dir, a.refreeze, a.dev_systems,
                                  a.systems_freeze, a.reveal_log)
        for sp, st in man["stats"]["by_split"].items():
            o = st["outside_sample"]
            print(f"{sp}: {st['n_statements']} statements, gold set {st['gold_set']} (adds {st['rule_adds']}; "
                  f"{st['sources']}); {st['changed_vs_silver']} gold-set labels differ from silver "
                  f"({st['changed_binary']} cross CRITICAL); gold CRITICAL {st['gold_critical']} "
                  f"({st['gold_critical_a1_only']} flagged A1-only); outside sample {o['human_critical']}/{o['n']} CRITICAL")
        ds = man["stats"]["double_sample"]
        print(f"double-labelled sample: {len(ds['notes'])} notes, {ds['both_labelled']} statements labelled by both, "
              f"{ds['agreed']} agreed, {ds['label_disagreements']} label + {ds['subtype_disagreements']} subtype "
              f"disagreements, {ds['adjudicated']} adjudicated by {man['adjudication']['adjudicators'] or '-'}")
        for w in man["warnings"]:
            print("WARNING", w)
        print(f"frozen {man['gold_file']} (sha256 {man['gold_sha256'][:16]}…) + manifest, {man['frozen_at']}")
        return
    if a.gold_export:
        _legacy_review_merge(a.gold_export, lab)


if __name__ == "__main__":
    main()
