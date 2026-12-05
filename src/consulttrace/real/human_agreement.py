"""Human check of the real-note labels: annotation-tool exports vs the silver labels and vs each other.

Input : 1..N exports of the annotation tools (scripts/build_annotation_tool.py): the label-free rater files
        ConsultTrace_blind_check.html (Blind mode) and ConsultTrace_gold_tool.html (Gold (blind) mode), or the maintainer
        file (Review mode): {"annotator", "mode", "exported_at", "revealed", "tool": {..., "build", "label_free"},
        "labels": {statement_id: {"label", "subtype", "uncertain", "verified", "changed_from_silver", "gold_set",
        ["a1_only"], ["bulk"]}}}. Only statements with "verified": true count.
Output: data/real/annotation/human_check/agreement.json + agreement.md
  * every rater (= annotator + mode) vs silver, on the statements that rater verified
  * every pair of raters (human vs human), on the statements both verified
  each for all notes, real_dev and real_test: n, raw agreement, Cohen's kappa (6 labels; CRITICAL vs not),
  CRITICAL positive agreement 2*both/(a+b), subtype agreement where both say CRITICAL, the confusion table, per-label
  counts and every disagreement with its statement text; per rater also the share of bulk-applied labels.
  * Gold protocol (consulttrace.real.finalize_labels): one gold rater per member = the Gold (blind) labels plus the
    label-free blind-check labels on the blind-check notes; human-human agreement on the double-labelled sample, the
    A1-only flags, and — per split, only once that split's gold is frozen — each member vs silver on the gold
    set and silver's miss rate outside the gold set (share of the random outside sample, rule f, labelled CRITICAL,
    Wilson 95%). --show-silver overrides the withholding; the output records it.
  * Review exports: how many labels Review mode changed vs silver.
Every comparison of Blind or Gold (blind) labels with silver is a reveal: it is appended to the reveal log
(data/real/annotation/human_check/silver_reveals.jsonl), and finalize_labels accepts blind-check exports as gold
labels only if they were exported before the first reveal.

Exports of the same annotator and mode are merged (the later export wins per statement). Review mode starts from the
silver label (anchoring), so only Blind and Gold (blind) exports measure human-vs-silver agreement without bias.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.real.human_agreement EXPORT.json [EXPORT.json ...]
      [--out-dir data/real/annotation/human_check] [--show-silver] [--reveal-log PATH] [--max-md-rows 200]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import re
from datetime import datetime
from pathlib import Path

from consulttrace.real import finalize_labels as fl
from consulttrace.real import systems_freeze as sfz

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "data" / "real"
STMT_FILE = REAL / "real80_statements.jsonl"
NOTES_FILE = REAL / "real80.jsonl"
SILVER_FILE = REAL / "labels" / "real80_silver.jsonl"
OUT_DIR = REAL / "annotation" / "human_check"
LABELS = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]
SUBTYPES = ["MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION"]
SUBSETS = ["all", "real_dev", "real_test"]


# ------------------------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------------------------
def kappa(a: list[str], b: list[str], cats: list[str]) -> float | None:
    """Cohen's kappa; None when undefined (no items, or both raters used one and the same category throughout)."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def _ratio(k: int, n: int) -> float | None:
    return k / n if n else None


def show(label: str | None, subtype: str | None = None) -> str:
    return f"{label}/{subtype}" if label == "CRITICAL" and subtype else str(label)


def compare(ids: list[str], la: dict, lb: dict, stmts: dict, names: tuple[str, str], with_lists: bool = True) -> dict:
    """Agreement of labels la vs lb ({statement_id: (label, subtype)}) on ids; la gives the rows of the confusion table."""
    a = [la[i][0] for i in ids]
    b = [lb[i][0] for i in ids]
    ab = ["CRITICAL" if x == "CRITICAL" else "NOT" for x in a]
    bb = ["CRITICAL" if x == "CRITICAL" else "NOT" for x in b]
    n_a, n_b = ab.count("CRITICAL"), bb.count("CRITICAL")
    both = [i for i in ids if la[i][0] == lb[i][0] == "CRITICAL"]
    same_sub = sum(1 for i in both if la[i][1] == lb[i][1])
    pos = {lab: k for k, lab in enumerate(LABELS)}
    mx = [[0] * len(LABELS) for _ in LABELS]
    for x, y in zip(a, b):
        mx[pos[x]][pos[y]] += 1
    out = {
        "n": len(ids), "n_notes": len({stmts[i]["note_id"] for i in ids}),
        "raw_agreement": _ratio(sum(x == y for x, y in zip(a, b)), len(ids)),
        "kappa_6way": kappa(a, b, LABELS),
        "kappa_binary": kappa(ab, bb, ["CRITICAL", "NOT"]),
        f"critical_{names[0]}": n_a, f"critical_{names[1]}": n_b, "critical_both": len(both),
        "critical_positive_agreement": _ratio(2 * len(both), n_a + n_b),
        "subtype_agreement_both_critical": {"n": len(both), "same": same_sub, "rate": _ratio(same_sub, len(both))},
        "per_label": {lab: {names[0]: a.count(lab), names[1]: b.count(lab), "both": mx[pos[lab]][pos[lab]]}
                      for lab in LABELS},
        "confusion": {"rows": names[0], "cols": names[1], "labels": LABELS, "matrix": mx},
        "n_disagreements": sum(x != y for x, y in zip(a, b)),
        "n_binary_disagreements": sum(x != y for x, y in zip(ab, bb)),
    }
    if with_lists:
        def row(i: str) -> dict:
            s = stmts[i]
            return {"statement_id": i, "note_id": s["note_id"], "split": s.get("split"), "section": s.get("section") or "",
                    names[0]: show(*la[i]), names[1]: show(*lb[i]),
                    "binary": (la[i][0] == "CRITICAL") != (lb[i][0] == "CRITICAL"), "text": s["text"]}
        out["disagreements"] = [row(i) for i in ids if la[i][0] != lb[i][0]]
        out["subtype_disagreements"] = [row(i) for i in both if la[i][1] != lb[i][1]]
    return out


def compare_subsets(ids: list[str], la: dict, lb: dict, stmts: dict, names: tuple[str, str]) -> dict:
    res = {}
    for sub in SUBSETS:
        part = ids if sub == "all" else [i for i in ids if stmts[i].get("split") == sub]
        res[sub] = compare(part, la, lb, stmts, names, with_lists=sub == "all")
    return res


# ------------------------------------------------------------------------------------------------------------------
# inputs
# ------------------------------------------------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_statements(path: Path = STMT_FILE, notes_path: Path = NOTES_FILE) -> dict[str, dict]:
    """{statement_id: {note_id, split, section, text, segmenter}} in file order (note, position)."""
    rows = _read_jsonl(path)
    if any(not r.get("split") for r in rows) and notes_path.exists():
        split = {n["id"]: n.get("split") for n in _read_jsonl(notes_path)}
        for r in rows:
            r["split"] = r.get("split") or split.get(r["note_id"])
    return {r["statement_id"]: r for r in rows}


def load_silver(path: Path = SILVER_FILE) -> dict[str, tuple[str, str | None]]:
    return {r["statement_id"]: (r["label"], r.get("subtype") if r["label"] == "CRITICAL" else None)
            for r in _read_jsonl(path)}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-") or "anonymous"


def read_export(obj: dict, stmts: dict, source: str = "<dict>") -> dict:
    """Validate one tool export; keep its verified, valid labels on known statements."""
    if not isinstance(obj, dict) or not isinstance(obj.get("labels"), dict):
        raise ValueError(f"{source}: no \"labels\" object - not an export of the annotation tool")
    mode = str(obj.get("mode") or "unknown")
    if mode == "synthetic_read":
        raise ValueError(f"{source}: a synthetic-read export - use consulttrace.eval.synthetic_human_read")
    labels, unknown, invalid, unc = {}, [], [], 0
    for sid, x in obj["labels"].items():
        if not isinstance(x, dict) or not x.get("verified"):
            continue
        if sid not in stmts:
            unknown.append(sid)
        elif x.get("label") not in LABELS:
            invalid.append(sid)
        else:
            sub = x.get("subtype") if x["label"] == "CRITICAL" and x.get("subtype") in SUBTYPES else None
            labels[sid] = (x["label"], sub)
            unc += bool(x.get("uncertain"))
    tool = obj.get("tool") if isinstance(obj.get("tool"), dict) else {}
    gold_flags = {sid for sid, x in obj["labels"].items() if isinstance(x, dict) and x.get("gold_set") and sid in stmts}
    a1 = {sid for sid, (lab, _) in labels.items() if lab == "CRITICAL" and obj["labels"][sid].get("a1_only") is True}
    bulk = {sid for sid in labels if obj["labels"][sid].get("bulk") is True}
    return {"annotator": str(obj.get("annotator") or "anonymous").strip(), "mode": mode, "source": source,
            "exported_at": str(obj.get("exported_at") or ""), "tool": tool, "labels": labels,
            "n_uncertain": unc, "unknown_ids": unknown, "invalid_ids": invalid, "gold_flags": gold_flags, "a1": a1,
            "bulk": bulk, "label_free": tool.get("label_free") is True, "revealed": bool(obj.get("revealed")),
            "double_sample": [str(n) for n in obj.get("double_sample") or []]}


def merge_raters(exports: list[dict], segmenter: str | None = None) -> list[dict]:
    """One rater per (annotator, mode); several exports of one rater are merged, the later export winning."""
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for e in exports:
        groups[(slug(e["annotator"]), e["mode"])].append(e)
    raters = []
    for (_, mode), es in groups.items():
        es.sort(key=lambda e: e["exported_at"])
        labels: dict = {}
        a1: set[str] = set()
        bulk: set[str] = set()
        for e in es:
            labels.update(e["labels"])
            a1 = (a1 - set(e["labels"])) | e.get("a1", set())
            bulk = (bulk - set(e["labels"])) | e.get("bulk", set())
        warnings = []
        unknown = sorted({i for e in es for i in e["unknown_ids"]})
        if unknown:
            warnings.append(f"{len(unknown)} verified statement ids are not in the current segmentation (export of an "
                            f"older tool build?) and were skipped, e.g. {unknown[:3]}")
        invalid = sorted({i for e in es for i in e["invalid_ids"]})
        if invalid:
            warnings.append(f"{len(invalid)} verified statements without a valid label were skipped")
        segs = sorted({e["tool"].get("segmenter") for e in es if e["tool"].get("segmenter")})
        if segmenter and segs and segs != [segmenter]:
            warnings.append(f"exported from a tool built on segmentation {segs}, current is {segmenter}")
        if len(es) > 1:
            warnings.append(f"{len(es)} exports merged (later export wins per statement)")
        name = es[-1]["annotator"]
        raters.append({"rater": f"{name} ({mode})", "annotator": name, "mode": mode,
                       "files": [e["source"] for e in es], "exported_at": es[-1]["exported_at"],
                       "tool": es[-1]["tool"], "labels": labels, "n_uncertain": sum(e["n_uncertain"] for e in es),
                       "warnings": warnings, "gold_flags": es[-1]["gold_flags"], "a1": a1, "bulk": bulk,
                       "label_free": all(e.get("label_free") for e in es), "revealed": any(e.get("revealed") for e in es),
                       "double_sample": es[-1]["double_sample"]})
    raters.sort(key=lambda r: (r["mode"] != "blind", r["annotator"].lower()))
    return raters


# ------------------------------------------------------------------------------------------------------------------
# analysis
# ------------------------------------------------------------------------------------------------------------------
def _by_split(ids, stmts: dict) -> dict:
    return {sp: sum(1 for i in ids if sp == "all" or stmts[i].get("split") == sp) for sp in SUBSETS}


def review_changes(subs: dict) -> dict:
    """How many labels a Review-mode rater changed vs silver (Review starts from silver), per split."""
    return {sp: {"n_verified": m["n"], "n_changed": m["n_disagreements"],
                 "n_changed_binary": m["n_binary_disagreements"],
                 "n_subtype_only": m["subtype_agreement_both_critical"]["n"] - m["subtype_agreement_both_critical"]["same"]}
            for sp, m in subs.items()}


def _a1_pair(ids: list[str], fa: set, fb: set, stmts: dict) -> dict:
    """Agreement of two raters' A1-only flags on statements both labelled CRITICAL, per split."""
    out = {}
    for sp in SUBSETS:
        part = [i for i in ids if sp == "all" or stmts[i].get("split") == sp]
        a = ["A1" if i in fa else "NOT" for i in part]
        b = ["A1" if i in fb else "NOT" for i in part]
        both, na, nb = sum(x == y == "A1" for x, y in zip(a, b)), a.count("A1"), b.count("A1")
        out[sp] = {"n_both_critical": len(part), "both_flagged": both, "a_only": na - both, "b_only": nb - both,
                   "neither": len(part) - na - nb + both,
                   "raw_agreement": _ratio(sum(x == y for x, y in zip(a, b)), len(part)),
                   "kappa": kappa(a, b, ["A1", "NOT"]), "positive_agreement": _ratio(2 * both, na + nb)}
    return out


def a1_counts(raters: list[dict], gold: set, stmts: dict, gold_rows: list[dict] | None = None) -> dict:
    """How many gold CRITICAL statements are A1-only (CRITICAL only because of rule A1/A2), per split: from the frozen
    gold rows when given, and pooled from the exports (a statement every rater who labelled it called CRITICAL is
    A1-only when at least one flagged it, as in finalize_labels; statements the raters split on CRITICAL vs not are
    unresolved until adjudication); plus each rater's own counts."""
    pooled = {}
    for i in gold:
        labs = [(r["labels"][i][0] == "CRITICAL", i in r["a1"]) for r in raters if i in r["labels"]]
        if labs and all(c for c, _ in labs):
            pooled[i] = "a1" if any(f for _, f in labs) else "critical"
        elif any(c for c, _ in labs):
            pooled[i] = "unresolved"

    def split_of(i: str) -> str:
        return stmts[i].get("split") if i in stmts else None

    def per_split(pick) -> dict:
        return {sp: pick(lambda i: sp == "all" or split_of(i) == sp) for sp in SUBSETS}

    out = {"pooled_from_exports": per_split(lambda ok: {
               "critical": sum(1 for i, k in pooled.items() if k != "unresolved" and ok(i)),
               "a1_only": sum(1 for i, k in pooled.items() if k == "a1" and ok(i)),
               "unresolved_critical": sum(1 for i, k in pooled.items() if k == "unresolved" and ok(i))}),
           "raters": {r["rater"]: per_split(lambda ok, r=r: {
               "critical": sum(1 for i, (lab, _) in r["labels"].items() if i in gold and lab == "CRITICAL" and ok(i)),
               "a1_only": sum(1 for i in r["a1"] if i in gold and ok(i))}) for r in raters}}
    if gold_rows:
        crit = [r for r in gold_rows if r.get("label") == "CRITICAL" and r.get("statement_id") in stmts]
        out["frozen_gold"] = per_split(lambda ok: {
            "critical": sum(1 for r in crit if ok(r["statement_id"])),
            "a1_only": sum(1 for r in crit if r.get("a1_only") is True and ok(r["statement_id"]))})
    return out


def gold_raters(raters: list[dict], stmts: dict, blind_notes=frozenset()) -> list[dict]:
    """One gold rater per annotator: the Gold (blind) labels plus, on the blind-check notes, the labels of the
    label-free blind-check exports (their gold source, C-05)."""
    by: dict[str, dict] = {}
    for r in raters:
        if r["mode"] == "gold_blind":
            take = dict(r["labels"])
        elif r["mode"] == "blind" and r.get("label_free") and blind_notes:
            take = {i: v for i, v in r["labels"].items() if stmts[i]["note_id"] in blind_notes}
        else:
            continue
        if not take:
            continue
        g = by.setdefault(slug(r["annotator"]), {"rater": f"{r['annotator']} (gold)", "annotator": r["annotator"],
                                                 "mode": "gold", "labels": {}, "a1": set(), "gold_flags": set(),
                                                 "double_sample": [], "tool": r["tool"], "from": []})
        g["labels"].update(take)
        g["a1"] |= r["a1"] & set(take)
        g["gold_flags"] |= r["gold_flags"]
        g["double_sample"] = g["double_sample"] or r["double_sample"]
        g["from"].append(r["rater"])
    return sorted(by.values(), key=lambda g: g["annotator"].lower())


def outside_sample_check(raters: list[dict], f_ids, stmts: dict, allowed, gold_rows: list[dict] | None = None) -> dict:
    """Rule (f) sample: the share humans label CRITICAL estimates silver's miss rate outside the gold set (silver says
    OTHER/HISTORY for all of them), per split, with a Wilson 95% interval. From the frozen gold rows when given, else
    pooled from the exports (statements the raters split on CRITICAL vs not are left out as unresolved)."""
    f_ids = set(f_ids)
    if gold_rows:
        crit = {r["statement_id"]: r.get("label") == "CRITICAL" for r in gold_rows if r.get("statement_id") in f_ids}
        source, unresolved = "frozen gold", set()
    else:
        crit, unresolved = {}, set()
        for i in f_ids:
            labs = {r["labels"][i][0] == "CRITICAL" for r in raters if i in r["labels"]}
            if len(labs) == 1:
                crit[i] = labs.pop()
            elif labs:
                unresolved.add(i)
        source = "pooled from the exports"
    out = {"source": source}
    for sp in SUBSETS:
        ok = lambda i: i in stmts and (sp == "all" or stmts[i].get("split") == sp)  # noqa: E731
        if sp != "all" and sp not in allowed or sp == "all" and not allowed:
            out[sp] = {"withheld": True}
            continue
        part = [i for i in crit if ok(i) and (sp != "all" or stmts[i].get("split") in allowed)]
        k = sum(crit[i] for i in part)
        out[sp] = {"n_sample": sum(1 for i in f_ids if ok(i)), "n_labelled": len(part), "human_critical": k,
                   "rate": _ratio(k, len(part)), "wilson95": fl.wilson(k, len(part)),
                   "unresolved": sum(1 for i in unresolved if ok(i))}
    return out


def gold_blind_report(raters: list[dict], stmts: dict, silver: dict, order: dict, double_notes=None,
                      gold_rows: list[dict] | None = None, protocol: dict | None = None, allowed=frozenset()) -> dict:
    """Gold raters (gold_raters): the gold set and its coverage, human vs human on the gold-set statements of the
    double-labelled sample, A1-only counts, and — only for splits whose gold is frozen (`allowed`), C-19 — each human
    vs silver on the gold set and the outside-sample miss rate, per split."""
    warnings = []
    flags = [r["gold_flags"] for r in raters if r["gold_flags"]]
    gold = set(protocol["gold"]) if protocol else (set().union(*flags) if flags else set())
    if not protocol and any(f != flags[0] for f in flags):
        warnings.append("the exports come from tool builds with different gold sets (their union is used)")
    if protocol and flags and any(f - gold for f in flags):
        warnings.append("some exports flag statements outside the current gold set (made with an older build?)")
    versions = sorted({str(r["tool"].get("gold_set_version")) for r in raters})
    if len(versions) > 1:
        warnings.append(f"the exports carry different gold_set_version values: {versions}")
    header = {n for r in raters for n in r["double_sample"]}
    if double_notes is None:
        double_notes = header
    else:
        double_notes = set(double_notes)
        if header and header != double_notes:
            warnings.append("the exports' double-labelled sample differs from the current one (the current one is used)")
    if not double_notes:
        warnings.append("no double-labelled sample known: human-human agreement is empty")
    in_double = lambda i: stmts[i]["note_id"] in double_notes  # noqa: E731
    gold_double = [i for i in gold if in_double(i)]
    shown = lambda i: stmts[i].get("split") in allowed  # noqa: E731
    out = {"gold_set": {"n": _by_split(gold, stmts), "versions": versions},
           "double_sample": {"notes": {sp: sorted({stmts[i]["note_id"] for i in stmts if in_double(i)
                                                   and stmts[i].get("split") == sp}) for sp in SUBSETS[1:]},
                             "gold_set_statements": _by_split(gold_double, stmts)},
           "raters": {}, "pairs": [], "warnings": warnings}
    labelled_any: set[str] = set()
    for r in raters:
        ids = sorted((i for i in r["labels"] if i in gold and i in silver), key=order.get)
        labelled_any |= set(ids)
        out["raters"][r["rater"]] = {
            "from": r.get("from", [r["rater"]]),
            "labelled_gold_set": _by_split(ids, stmts), "labels_outside_gold_set": sum(1 for i in r["labels"] if i not in gold),
            "double_sample_labelled": _by_split([i for i in ids if in_double(i)], stmts),
            "vs_silver": compare_subsets([i for i in ids if shown(i)], silver, r["labels"], stmts, ("silver", "human"))}
    out["coverage"] = {"gold_set": _by_split(gold, stmts), "labelled_by_anyone": _by_split(labelled_any, stmts)}
    out["a1"] = a1_counts(raters, gold, stmts, gold_rows)
    out["silver_shown_for"] = sorted(allowed)
    if protocol:
        f_ids = [i for i, r in protocol["gold"].items() if "f" in r]
        out["outside_sample"] = outside_sample_check(raters, f_ids, stmts, allowed, gold_rows)
    for r1, r2 in itertools.combinations(raters, 2):
        shared = set(r1["labels"]) & set(r2["labels"]) & gold
        ids = sorted((i for i in shared if in_double(i)), key=order.get)
        out["pairs"].append({"a": r1["rater"], "b": r2["rater"],
                             "same_annotator": slug(r1["annotator"]) == slug(r2["annotator"]),
                             "n_shared_outside_double_sample": len(shared) - len(ids),
                             "a1_flag": _a1_pair([i for i in ids if r1["labels"][i][0] == r2["labels"][i][0] == "CRITICAL"],
                                                 r1["a1"], r2["a1"], stmts),
                             "subsets": compare_subsets(ids, r1["labels"], r2["labels"], stmts, ("a", "b"))})
    return out


def run(exports: list[dict], stmts: dict, silver: dict, sources: list[str] | None = None,
        double_notes=None, gold_rows: list[dict] | None = None, *, protocol: dict | None = None,
        silver_splits=None, show_silver: bool = False) -> dict:
    """exports: parsed export dicts (as written by the tool); stmts / silver as from load_statements / load_silver;
    double_notes: note ids of the double-labelled sample (default: the list in the Gold (blind) exports); gold_rows: a
    frozen gold file (finalize_labels --gold-blind); protocol: {"gold": {id: rule letters}, "double", "blind"}
    (finalize_labels.load_protocol); silver_splits: the splits whose gold is frozen. Gold (blind) raters are compared
    with silver only on those splits (C-19: seeing silver would anchor the notes still to label) unless show_silver,
    which the output records."""
    allowed = set(SUBSETS[1:]) if show_silver else set(silver_splits or ())
    sources = sources or [f"export {k + 1}" for k in range(len(exports))]
    segs = sorted({str(s.get("segmenter")) for s in stmts.values() if s.get("segmenter")})
    segmenter = "+".join(segs) or None
    raters = merge_raters([read_export(e, stmts, src) for e, src in zip(exports, sources)], segmenter)
    order = {sid: k for k, sid in enumerate(stmts)}
    per_note = collections.Counter(s["note_id"] for s in stmts.values())
    out_raters, vs_silver, pairs = [], {}, []
    for r in raters:
        ids = sorted((i for i in r["labels"] if i in silver), key=order.get)
        verified_per_note = collections.Counter(stmts[i]["note_id"] for i in r["labels"])
        complete = sorted(n for n, k in verified_per_note.items() if k == per_note[n])
        out_raters.append({k: r[k] for k in ("rater", "annotator", "mode", "files", "exported_at", "tool",
                                             "n_uncertain", "warnings")}
                          | {"n_verified": len(r["labels"]), "n_notes_touched": len(verified_per_note),
                             "n_notes_complete": len(complete), "notes_complete": complete,
                             "by_split": {sp: sum(1 for i in r["labels"] if stmts[i].get("split") == sp)
                                          for sp in SUBSETS[1:]}})
        if r["mode"] == "gold_blind":
            ids = [i for i in ids if stmts[i].get("split") in allowed]
        vs_silver[r["rater"]] = compare_subsets(ids, silver, r["labels"], stmts, ("silver", "human"))
        out_raters[-1] |= {"n_bulk": len(r["bulk"]), "bulk_share": _ratio(len(r["bulk"]), len(r["labels"])),
                           "label_free": r["label_free"], "revealed_in_tool": r["revealed"]}
    for r1, r2 in itertools.combinations(raters, 2):
        ids = sorted(set(r1["labels"]) & set(r2["labels"]), key=order.get)
        pairs.append({"a": r1["rater"], "b": r2["rater"],
                      "same_annotator": slug(r1["annotator"]) == slug(r2["annotator"]),
                      "subsets": compare_subsets(ids, r1["labels"], r2["labels"], stmts, ("a", "b"))})
    res = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "segmenter": segmenter, "n_statements": len(stmts), "labels": LABELS,
           "reference": "silver = LLM annotators A/B (same model) + LLM adjudicator; not a human gold standard",
           "raters": out_raters, "vs_silver": vs_silver, "pairwise": pairs}
    changes = {r["rater"]: review_changes(vs_silver[r["rater"]]) for r in raters if r["mode"] == "review"}
    if changes:
        res["review_changes"] = changes
    withheld = {r["rater"]: sorted(set(SUBSETS[1:]) - allowed) for r in raters if r["mode"] == "gold_blind"
                and set(SUBSETS[1:]) - allowed}
    res["silver_policy"] = {"frozen_splits": sorted(silver_splits or ()), "show_silver_override": bool(show_silver),
                            "withheld": withheld,
                            "note": "Gold (blind) raters are compared with silver only on splits whose gold is frozen"
                                    + (" — OVERRIDDEN with --show-silver" if show_silver else "")}
    blind = set((protocol or {}).get("blind") or ())
    golds = gold_raters(raters, stmts, blind)
    if golds:
        if protocol and double_notes is None:
            double_notes = set(protocol.get("double") or ())
        res["gold_blind"] = gold_blind_report(golds, stmts, silver, order, double_notes, gold_rows, protocol, allowed)
    return res


# ------------------------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------------------------
def _f(x, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _when(iso: str) -> str:
    return iso[:16].replace("T", " ") + (" UTC" if iso.endswith("Z") else "")


def _cell(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def _summary_row(name: str, sub: str, m: dict, a: str, b: str) -> str:
    return (f"| {_cell(name)} | {sub} | {m['n']} | {m['n_notes']} | {_f(m['raw_agreement'])} | {_f(m['kappa_6way'])} | "
            f"{_f(m['kappa_binary'])} | {m['critical_' + a]} / {m['critical_' + b]} / {m['critical_both']} | "
            f"{_f(m['critical_positive_agreement'])} | {m['n_disagreements']} ({m['n_binary_disagreements']} binary) |")


def _confusion_md(m: dict) -> list[str]:
    c = m["confusion"]
    out = [f"| {c['rows']} ↓ / {c['cols']} → | " + " | ".join(c["labels"]) + " | total |",
           "|---|" + "---:|" * (len(c["labels"]) + 1)]
    for lab, row in zip(c["labels"], c["matrix"]):
        out.append(f"| {lab} | " + " | ".join(f"**{x}**" if x and lab != c["labels"][k] else str(x)
                                              for k, x in enumerate(row)) + f" | {sum(row)} |")
    return out


def _disagreements_md(m: dict, a: str, b: str, max_rows: int) -> list[str]:
    rows = m["disagreements"]
    if not rows:
        return ["No label disagreements."]
    out = [f"| statement | split | section | {a} | {b} | text |", "|---|---|---|---|---|---|"]
    for d in rows[:max_rows]:
        flag = " ⚑" if d["binary"] else ""
        out.append(f"| {d['statement_id']}{flag} | {d['split']} | {_cell(d['section'])} | {d[a]} | {d[b]} | "
                   f"{_cell(d['text'])} |")
    if len(rows) > max_rows:
        out.append(f"\n… and {len(rows) - max_rows} more (see agreement.json).")
    return out


def to_markdown(res: dict, max_rows: int = 200) -> str:
    L = ["# Human label check — real notes", "",
         f"Generated {res['generated_at']} by `python -m consulttrace.real.human_agreement` · segmentation "
         f"{res['segmenter']} ({res['n_statements']:,} statements) · reference: {res['reference']}.", "",
         "Statements count only when the rater verified them. Review-mode labels start from the silver label "
         "(anchoring), so only **Blind** and **Gold (blind)** rows are an independent check of silver. κ = Cohen's kappa; PA = CRITICAL "
         "positive agreement 2·both/(a+b); ⚑ = the disagreement crosses CRITICAL vs not.", "",
         _policy_md(res), "",
         "## Raters", "",
         "| rater | mode | verified (dev / test) | notes complete / touched | uncertain | bulk-applied | label-free file "
         "| exported | files |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in res["raters"]:
        L.append(f"| {_cell(r['rater'])} | {r['mode']} | {r['n_verified']} ({r['by_split']['real_dev']} / "
                 f"{r['by_split']['real_test']}) | {r['n_notes_complete']} / {r['n_notes_touched']} | {r['n_uncertain']} | "
                 f"{r.get('n_bulk', 0)} ({_f(r.get('bulk_share'), 2)}) | {'yes' if r.get('label_free') else 'no'} | "
                 f"{_when(r['exported_at'])} | {_cell(', '.join(Path(f).name for f in r['files']))} |")
    for r in res["raters"]:
        for w in r["warnings"]:
            L.append(f"\n> ⚠ {_cell(r['rater'])}: {w}")
    head = ["| comparison | subset | n | notes | raw agr. | κ 6-way | κ binary | CRITICAL {} / {} / both | PA | "
            "disagreements |", "|---|---|---:|---:|---:|---:|---:|---|---:|---|"]
    withheld = (res.get("silver_policy") or {}).get("withheld") or {}
    shown = {name: [sp for sp in SUBSETS[1:] if sp not in withheld.get(name, ())] for name in res["vs_silver"]}
    L += ["", "## Human vs silver", "", head[0].format("silver", "human"), head[1]]
    for name, subs in res["vs_silver"].items():
        for sub in SUBSETS:
            if sub in withheld.get(name, ()) or sub == "all" and not shown[name]:
                L.append(f"| {_cell(name)} | {sub} | withheld until that phase's gold is frozen |" + " |" * 7)
            else:
                L.append(_summary_row(name, sub, subs[sub], "silver", "human"))
    pairs = [p for p in res["pairwise"] if p["subsets"]["all"]["n"]]
    no_overlap = [f"{p['a']} / {p['b']}" for p in res["pairwise"] if not p["subsets"]["all"]["n"]]
    if pairs:
        L += ["", "## Human vs human", "", head[0].format("a", "b"), head[1]]
        for p in pairs:
            name = f"{p['a']} vs {p['b']}" + (" (same person)" if p["same_annotator"] else "")
            for sub in SUBSETS:
                L.append(_summary_row(name, sub, p["subsets"][sub], "a", "b"))
    else:
        L += ["", "## Human vs human", "", "Only one rater - pass two exports for human-vs-human agreement."
              if not res["pairwise"] else "No two raters verified a statement in common."]
    if no_overlap:
        L += ["", "Pairs with no statement in common (not shown): " + "; ".join(_cell(x) for x in no_overlap) + "."]
    for name, subs in res["vs_silver"].items():
        if not shown[name]:
            continue
        m = subs["all"]
        st = m["subtype_agreement_both_critical"]
        scope = "all notes" if len(shown[name]) == len(SUBSETS) - 1 else ", ".join(shown[name]) + " (frozen)"
        L += ["", f"### {name} vs silver — {scope}", "",
              f"Subtype agreement where both say CRITICAL: {st['same']} / {st['n']}.", ""]
        L += _confusion_md(m) + ["", f"Disagreements ({m['n_disagreements']}):", ""]
        L += _disagreements_md(m, "silver", "human", max_rows)
    for p in pairs:
        m = p["subsets"]["all"]
        st = m["subtype_agreement_both_critical"]
        L += ["", f"### {p['a']} (a) vs {p['b']} (b) — all notes", "",
              f"Subtype agreement where both say CRITICAL: {st['same']} / {st['n']}.", ""]
        L += _confusion_md(m) + ["", f"Disagreements ({m['n_disagreements']}):", ""]
        L += _disagreements_md(m, "a", "b", max_rows)
    if res.get("gold_blind"):
        L += _gold_blind_md(res["gold_blind"], head, max_rows)
    if res.get("review_changes"):
        L += ["", "## Review mode: labels changed vs silver", "",
              "Review mode pre-fills the silver label, so these counts are anchored (a lower bound on silver errors).", "",
              "| rater | subset | verified | changed | cross CRITICAL vs not | subtype only |", "|---|---|---:|---:|---:|---:|"]
        for name, subs in res["review_changes"].items():
            for sub in SUBSETS:
                c = subs[sub]
                L.append(f"| {_cell(name)} | {sub} | {c['n_verified']} | {c['n_changed']} | {c['n_changed_binary']} | "
                         f"{c['n_subtype_only']} |")
    return "\n".join(L) + "\n"


def _policy_md(res: dict) -> str:
    pol = res.get("silver_policy") or {}
    if pol.get("show_silver_override"):
        return ("> ⚠ **--show-silver was used**: Gold (blind) raters are compared with silver before their gold is frozen "
                "(recorded in the reveal log).")
    if pol.get("withheld"):
        return ("Gold (blind) raters are compared with silver only on frozen splits ("
                + (", ".join(pol.get("frozen_splits") or []) or "none yet") + "); withheld: "
                + "; ".join(f"{_cell(k)} {', '.join(v)}" for k, v in pol["withheld"].items()) + ".")
    return ""


def _gold_blind_md(g: dict, head: list[str], max_rows: int) -> list[str]:
    n, cov = g["gold_set"]["n"], g["coverage"]["labelled_by_anyone"]
    ds = g["double_sample"]
    L = ["", "## Gold (blind) protocol", "",
         "Gold raters pool each member's Gold (blind) labels and, on the blind-check notes, the label-free blind-check "
         "labels (their gold source).", "",
         f"Gold set: {n['all']} statements (real_dev {n['real_dev']}, real_test "
         f"{n['real_test']}); labelled by at least one human: {cov['all']} (real_dev {cov['real_dev']}, real_test "
         f"{cov['real_test']}). Double-labelled sample: real_dev {', '.join(ds['notes']['real_dev']) or '-'}; real_test "
         f"{', '.join(ds['notes']['real_test']) or '-'} ({ds['gold_set_statements']['all']} gold-set statements).", "",
         "| rater | from | gold set labelled (dev / test) | double sample labelled | labels outside the gold set |",
         "|---|---|---|---:|---:|"]
    for name, r in g["raters"].items():
        lab = r["labelled_gold_set"]
        L.append(f"| {_cell(name)} | {_cell(', '.join(r.get('from', [])))} | {lab['all']} ({lab['real_dev']} / "
                 f"{lab['real_test']}) | {r['double_sample_labelled']['all']} | {r['labels_outside_gold_set']} |")
    for w in g["warnings"]:
        L.append(f"\n> ⚠ {w}")
    L += ["", "### Human vs human on the double-labelled sample (gold-set statements both labelled)", "",
          head[0].format("a", "b"), head[1]]
    for p in g["pairs"]:
        for sub in SUBSETS:
            L.append(_summary_row(f"{p['a']} vs {p['b']}", sub, p["subsets"][sub], "a", "b"))
    if not g["pairs"]:
        L.append("| (one Gold (blind) rater only) | | | | | | | | | |")
    for p in g["pairs"]:
        for sub in SUBSETS:
            m = p["subsets"][sub]
            L += ["", f"#### {p['a']} (a) vs {p['b']} (b) — double sample, {sub}", ""] + _confusion_md(m)
        L += ["", f"Disagreements ({p['subsets']['all']['n_disagreements']}):", ""]
        L += _disagreements_md(p["subsets"]["all"], "a", "b", max_rows)
    allowed = g.get("silver_shown_for") or []
    L += ["", "### Each human vs silver on the gold set", ""]
    if not allowed:
        L.append("Withheld until the gold of a phase is frozen (seeing silver would anchor the notes still to label).")
    else:
        L += [f"Splits shown: {', '.join(allowed)}.", "", head[0].format("silver", "human"), head[1]]
        for name, r in g["raters"].items():
            for sub in SUBSETS:
                L.append(_summary_row(name, sub, r["vs_silver"][sub], "silver", "human"))
        for name, r in g["raters"].items():
            for sub in [x for x in SUBSETS if x == "all" or x in allowed]:
                L += ["", f"#### {name} vs silver — gold set, {sub}", ""] + _confusion_md(r["vs_silver"][sub])
    o = g.get("outside_sample")
    if o:
        L += ["", "### Silver's miss rate outside the gold set (random outside sample, rule f)", "",
              f"Share of the sample that the humans label CRITICAL (silver says OTHER/HISTORY for all of them); source: "
              f"{o['source']}.", "", "| subset | sample | labelled | human CRITICAL | rate | Wilson 95% | unresolved |",
              "|---|---:|---:|---:|---:|---|---:|"]
        for sub in SUBSETS:
            c = o[sub]
            if c.get("withheld"):
                L.append(f"| {sub} | withheld until frozen | | | | | |")
                continue
            ci = c["wilson95"]
            L.append(f"| {sub} | {c['n_sample']} | {c['n_labelled']} | {c['human_critical']} | {_f(c['rate'])} | "
                     f"{'[' + _f(ci[0]) + ', ' + _f(ci[1]) + ']' if ci else 'n/a'} | {c['unresolved']} |")
    L += _a1_md(g)
    return L


def _a1_md(g: dict) -> list[str]:
    a1 = g["a1"]
    frozen = a1.get("frozen_gold")
    src = frozen or a1["pooled_from_exports"]
    L = ["", "### A1-only flags (CRITICAL only because of rule A1/A2: a medication-list or narrative line)", "",
         ("Gold CRITICAL statements from the frozen gold file." if frozen else
          "Gold CRITICAL statements pooled from the exports (CRITICAL by every rater who labelled the statement; A1-only "
          "when at least one flagged it); 'unresolved' = the raters split on CRITICAL vs not, decided by adjudication."), "",
         "| subset | gold CRITICAL | A1-only | share | unresolved |", "|---|---:|---:|---:|---:|"]
    for sub in SUBSETS:
        c = src[sub]
        unres = "-" if frozen else a1["pooled_from_exports"][sub]["unresolved_critical"]
        L.append(f"| {sub} | {c['critical']} | {c['a1_only']} | {_f(_ratio(c['a1_only'], c['critical']))} | {unres} |")
    L += ["", "| rater | subset | CRITICAL labels | flagged A1-only |", "|---|---|---:|---:|"]
    for name, per in a1["raters"].items():
        for sub in SUBSETS:
            L.append(f"| {_cell(name)} | {sub} | {per[sub]['critical']} | {per[sub]['a1_only']} |")
    L += ["", "Flag agreement on the double-labelled sample, on the statements both raters labelled CRITICAL:", "",
          "| pair | subset | n | both | a only | b only | neither | raw agr. | κ | PA |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in g["pairs"]:
        for sub in SUBSETS:
            f = p["a1_flag"][sub]
            L.append(f"| {_cell(p['a'])} vs {_cell(p['b'])} | {sub} | {f['n_both_critical']} | {f['both_flagged']} | "
                     f"{f['a_only']} | {f['b_only']} | {f['neither']} | {_f(f['raw_agreement'])} | {_f(f['kappa'])} | "
                     f"{_f(f['positive_agreement'])} |")
    return L


def load_frozen_gold(labels_dir: Path = REAL / "labels") -> tuple[list[dict] | None, Path | None]:
    """The latest gold-blind freeze (a gold file with its manifest): real80_gold.jsonl, else the phase-1 dev file."""
    for name in ("real80_gold", "real80_gold_real_dev"):
        f = labels_dir / f"{name}.jsonl"
        if f.exists() and (labels_dir / f"{name}.manifest.json").exists():
            return _read_jsonl(f), f
    return None, None


def frozen_splits(labels_dir: Path = REAL / "labels") -> set[str]:
    """Splits whose gold is frozen (a gold-blind manifest exists)."""
    out = set()
    if (labels_dir / "real80_gold_real_dev.manifest.json").exists():
        out.add("real_dev")
    if (labels_dir / "real80_gold.manifest.json").exists():
        out |= {"real_dev", "real_test"}
    return out


def reveals(res: dict) -> list[str]:
    """Splits on which this report compares Blind or Gold (blind) raters with silver (n > 0)."""
    out = set()
    for r in res["raters"]:
        if r["mode"] in ("blind", "gold_blind"):
            out |= {sp for sp in SUBSETS[1:] if res["vs_silver"][r["rater"]][sp]["n"]}
    for r in (res.get("gold_blind") or {}).get("raters", {}).values():
        out |= {sp for sp in SUBSETS[1:] if r["vs_silver"][sp]["n"]}
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+", type=Path,
                    help="JSON exports of the annotation tool (Gold (blind), Blind or Review mode)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="default: %(default)s")
    ap.add_argument("--statements", type=Path, default=STMT_FILE, help="default: %(default)s")
    ap.add_argument("--silver", type=Path, default=SILVER_FILE, help="default: %(default)s")
    ap.add_argument("--max-md-rows", type=int, default=200, help="disagreements listed per comparison in agreement.md")
    ap.add_argument("--gold", type=Path, help="frozen gold file for the A1-only counts and the outside-sample miss rate "
                                              "(default: the latest gold-blind freeze in --labels-dir, if any)")
    ap.add_argument("--labels-dir", type=Path, default=REAL / "labels",
                    help="where the frozen gold files and manifests are (default: %(default)s)")
    ap.add_argument("--show-silver", action="store_true",
                    help="compare Gold (blind) raters with silver before their gold is frozen (recorded in the output "
                         "and the reveal log)")
    ap.add_argument("--dev-systems", nargs="+", default=list(fl.DEV_SYSTEMS), metavar="DIR",
                    help="rule (e) systems for real_dev (as in the tool build and finalize_labels; default: "
                         "finalize_labels.DEV_SYSTEMS; a missing folder stops the run)")
    ap.add_argument("--systems-freeze", type=Path, metavar="MANIFEST",
                    help="systems-freeze manifest for the real_test gold set (default: results/final_freeze_manifest.json "
                         "if it exists)")
    ap.add_argument("--reveal-log", type=Path, default=fl.REVEAL_LOG,
                    help="where silver reveals are recorded; finalize_labels refuses blind-check exports made after the "
                         "first one (default: %(default)s)")
    a = ap.parse_args()
    stmts, silver = load_statements(a.statements), load_silver(a.silver)
    raw = {p: p.read_bytes() for p in a.exports}
    exports = [json.loads(b.decode("utf-8")) for b in raw.values()]
    freeze_path = a.systems_freeze or (sfz.DEFAULT_OUT if sfz.DEFAULT_OUT.exists() else None)
    P = fl.load_protocol(a.dev_systems, sfz.load(freeze_path) if freeze_path else None)
    protocol = {"gold": P["gold"], "double": set(P["double"]), "blind": set(P["blind"])}
    gold_rows, gold_path = (_read_jsonl(a.gold), a.gold) if a.gold else load_frozen_gold(a.labels_dir)
    res = run(exports, stmts, silver, [str(p) for p in a.exports], double_notes=set(P["double"]), gold_rows=gold_rows,
              protocol=protocol, silver_splits=frozen_splits(a.labels_dir), show_silver=a.show_silver)
    shown = reveals(res)
    if shown:
        entry = {"revealed_at": datetime.now().astimezone().isoformat(timespec="seconds"), "splits": shown,
                 "show_silver_override": a.show_silver, "out_dir": str(a.out_dir),
                 "exports": [{"path": str(p), "sha256": hashlib.sha256(b).hexdigest(), "annotator": e.get("annotator"),
                              "mode": e.get("mode"), "exported_at": e.get("exported_at")}
                             for (p, b), e in zip(raw.items(), exports)]}
        a.reveal_log.parent.mkdir(parents=True, exist_ok=True)
        with open(a.reveal_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        res["silver_reveal_logged"] = {"log": str(a.reveal_log), **{k: entry[k] for k in ("revealed_at", "splits")}}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "agreement.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.out_dir / "agreement.md").write_text(to_markdown(res, a.max_md_rows), encoding="utf-8")
    withheld = res["silver_policy"]["withheld"]
    for r in res["raters"]:
        m = res["vs_silver"][r["rater"]]["all"]
        vs = ("vs silver withheld (gold not frozen)" if set(withheld.get(r["rater"], ())) >= set(SUBSETS[1:]) else
              f"vs silver kappa 6-way {_f(m['kappa_6way'])}, binary {_f(m['kappa_binary'])}, CRITICAL PA "
              f"{_f(m['critical_positive_agreement'])}, {m['n_disagreements']} disagreements")
        print(f"{r['rater']}: {r['n_verified']} verified | {vs}")
        for w in r["warnings"]:
            print("  WARNING", w)
    for p in res["pairwise"]:
        m = p["subsets"]["all"]
        if m["n"]:
            print(f"{p['a']} vs {p['b']}: n {m['n']} | kappa 6-way {_f(m['kappa_6way'])}, "
                  f"binary {_f(m['kappa_binary'])}, CRITICAL PA {_f(m['critical_positive_agreement'])}")
    for name, c in res.get("review_changes", {}).items():
        print(f"{name}: Review mode changed {c['all']['n_changed']} of {c['all']['n_verified']} verified labels "
              f"({c['all']['n_changed_binary']} cross CRITICAL vs not)")
    g = res.get("gold_blind")
    if g:
        n, cov = g["gold_set"]["n"], g["coverage"]["labelled_by_anyone"]
        print(f"gold (blind): gold set {n['all']} (dev {n['real_dev']}, test {n['real_test']}), labelled {cov['all']} "
              f"(dev {cov['real_dev']}, test {cov['real_test']})")
        for p in g["pairs"]:
            for sub in SUBSETS:
                m, f = p["subsets"][sub], p["a1_flag"][sub]
                print(f"  double sample {sub}: {p['a']} vs {p['b']}: n {m['n']} | kappa 6-way {_f(m['kappa_6way'])}, "
                      f"binary {_f(m['kappa_binary'])} | A1 flag on {f['n_both_critical']} shared CRITICAL: "
                      f"kappa {_f(f['kappa'])}")
        src = g["a1"].get("frozen_gold") or g["a1"]["pooled_from_exports"]
        print(f"  A1-only ({'frozen gold ' + str(gold_path) if g['a1'].get('frozen_gold') else 'pooled from the exports'}): "
              + ", ".join(f"{sub} {src[sub]['a1_only']} of {src[sub]['critical']} CRITICAL" for sub in SUBSETS))
        o = g.get("outside_sample")
        if o:
            print("  outside sample (silver's miss rate): " + ", ".join(
                f"{sub} withheld" if o[sub].get("withheld") else
                f"{sub} {o[sub]['human_critical']}/{o[sub]['n_labelled']} CRITICAL" for sub in SUBSETS))
        for w in g["warnings"]:
            print("  WARNING", w)
    if res.get("silver_policy", {}).get("withheld"):
        print(f"silver comparison withheld for Gold (blind) raters on unfrozen splits: {res['silver_policy']['withheld']}")
    if shown:
        print(f"silver revealed for {shown}: recorded in {a.reveal_log} (blind-check exports made after this are not "
              "gold input)")
    print(f"wrote {a.out_dir / 'agreement.json'} and agreement.md")


if __name__ == "__main__":
    main()
