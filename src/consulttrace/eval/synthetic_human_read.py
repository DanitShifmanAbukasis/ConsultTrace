"""Human read of the synthetic QA sample: the team's exports vs the dataset labels, and vs the LLM QA agent.

Input
  1..N exports of annotation_tool/ConsultTrace_synthetic_read_v2.html (scripts/build_synthetic_read_tool.py):
    {"annotator", "mode": "synthetic_read", "exported_at", "share",
     "labels": {"<note_id>#<idx>": {"label", "verified", "changed_from_dataset", "uncertain", "dataset_label"}},
     "notes": {note_id: {"realism": 1-5 | null, "comment", "clinical_error": true | false | null,
                         "contradiction": true | false | null}}}
    (the two per-note flags exist from tool v2 on; older exports simply have none)
  the dataset: data/synthetic/v1/notes_final.jsonl (+ scenarios.jsonl for the split)
  optional, the QA-DATA testing agent (LLM): reviews/testing_agents/qa_synthetic_review.jsonl = one adjudicated row per
    disagreement between its blind labels and the dataset, read as
      statement_id (or note_id + idx),
      a verdict (verdict | who_is_right | decision | adjudication | outcome | resolution): "dataset_error" /
        "reviewer_error" (= dataset label right) / "ambiguous"; or a boolean dataset_label_error,
      the right label when the dataset is wrong (adjudicated_label | correct_label | final_label | gold_label, or
        adjudicated_binary + adjudicated_type; else the agent's own reviewer_label / blind_label), optional cause;
    statements of the sampled notes without a row count as "agent agrees with the dataset". Its realism ratings come
    from qa_synthetic_blind_notes.jsonl (note_id, realism) when present.
Output
  reviews/human_read/synthetic_read_summary.json + .md
  * dataset label error rate per checked statement (6 labels; CRITICAL vs not) with Wilson 95% CIs, and per finished
    note (every statement checked by that reader: share of notes with >=1 error), by generator, split, label
    provenance and dataset label; error direction; dataset CRITICAL precision / recall against the human labels
  * realism 1-5 (mean, distribution, by generator) and the free comments
  * per-note flags (tool v2): clinical error / implausible management, and internal contradiction - share of notes flagged
    per reader and pooled (Wilson 95% CI), reader-vs-reader agreement and kappa on the notes both answered, and agreement
    with the QA agent's own per-note flags (qa_synthetic_blind_notes.jsonl: clinical_error, contradiction)
  * with the agent review: human vs agent-adjudicated labels (kappa 6 labels / binary) and agreement on WHICH
    statements carry a dataset label error (2x2, kappa, positive agreement), every difference listed; realism
    human vs agent
Pooled numbers count reader x statement judgements; the two shares do not overlap (any overlap is reported).

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.synthetic_human_read EXPORT.json [EXPORT.json ...]
      [--notes PATH] [--scenarios PATH] [--qa-review PATH] [--qa-notes PATH] [--out-dir reviews/human_read]
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import re
from datetime import datetime
from pathlib import Path

from consulttrace.eda.util import wilson
from consulttrace.real.human_agreement import kappa, slug

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "data" / "synthetic" / "v1"
NOTES_FILE = V1 / "notes_final.jsonl"
SCEN_FILE = V1 / "scenarios.jsonl"
QA_DIR = ROOT / "reviews" / "testing_agents"
QA_REVIEW = QA_DIR / "qa_synthetic_review.jsonl"
QA_NOTES = QA_DIR / "qa_synthetic_blind_notes.jsonl"
OUT_DIR = ROOT / "reviews" / "human_read"
LABELS = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]
SUBTYPES = {"MED_START", "MED_CHANGE", "FOLLOW_UP_TEST", "FOLLOW_UP_VISIT", "MONITORING", "RESTRICTION"}
ALIASES = {"DONE": "DONE_INPATIENT", "INPATIENT": "INPATIENT_PLAN", "PLAN": "INPATIENT_PLAN", "RULEDOUT": "RULED_OUT",
           "RULED": "RULED_OUT", "HX": "HISTORY", "NOT_CRITICAL": None, "NONCRITICAL": None}


# ------------------------------------------------------------------------------------------------------------------
# small statistics
# ------------------------------------------------------------------------------------------------------------------
def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None,
            "ci95": [lo, hi] if n and not math.isnan(lo) else None}


def norm_label(x) -> str | None:
    """'critical / med_start', 'Done inpatient', 'MED_START' ... -> one of LABELS (None if not a label)."""
    if not isinstance(x, str) or not x.strip():
        return None
    t = re.sub(r"[\s\-]+", "_", x.strip().upper())
    t = re.split(r"[/:(|,]", t)[0].strip("_")
    if t in SUBTYPES or t.startswith("CRITICAL"):
        return "CRITICAL"
    t = ALIASES.get(t, t)
    return t if t in LABELS else None


# ------------------------------------------------------------------------------------------------------------------
# inputs
# ------------------------------------------------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def load_dataset(notes_path: Path, scen_path: Path | None, note_ids: set[str] | None = None):
    """-> ({statement_id: statement info + dataset label}, {note_id: {generator, split, n}})."""
    scen = {}
    if scen_path and scen_path.exists():
        for r in _read_jsonl(scen_path):
            if note_ids is None or r["scenario_id"] in note_ids:
                scen[r["scenario_id"]] = r
    stmts, notes = {}, {}
    with open(notes_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n = json.loads(line)
            nid = n["note_id"]
            if note_ids is not None and nid not in note_ids:
                continue
            items = {it["item_id"]: it for it in n.get("items", [])}
            notes[nid] = {"generator": n.get("generator") or "?", "split": scen.get(nid, {}).get("split") or n.get("split") or "?",
                          "n": len(n["statements"]), "final_status": n.get("final_status")}
            for s in n["statements"]:
                lab = "CRITICAL" if s.get("binary") else s.get("type")
                it = items.get(s.get("item_id")) or {}
                stmts[f"{nid}#{s['idx']}"] = {
                    "note_id": nid, "idx": s["idx"], "text": s["text"], "section": s.get("section") or "",
                    "label": lab, "subtype": it.get("type") if lab == "CRITICAL" and it.get("type") in SUBTYPES else None,
                    "src": s.get("label_source") or "default", "item_id": s.get("item_id")}
    return stmts, notes


def read_exports(exports: list[dict], sources: list[str], stmts: dict) -> tuple[list[dict], list[str]]:
    """One reader per annotator (several exports merged, the later export winning per statement / note)."""
    warnings: list[str] = []
    groups: dict[str, list[tuple[dict, str]]] = collections.defaultdict(list)
    for e, src in zip(exports, sources):
        if not isinstance(e, dict) or not isinstance(e.get("labels"), dict):
            raise ValueError(f"{src}: no \"labels\" object - not an export of the synthetic read tool")
        if e.get("mode") not in (None, "synthetic_read"):
            raise ValueError(f"{src}: mode {e.get('mode')!r} - real-note exports go to consulttrace.real.human_agreement")
        groups[slug(e.get("annotator") or "anonymous")].append((e, src))
    readers = []
    for _, es in groups.items():
        es.sort(key=lambda x: str(x[0].get("exported_at") or ""))
        labels, unc, ratings, unknown, drift = {}, set(), {}, set(), set()
        for e, _src in es:
            for sid, x in e["labels"].items():
                if not isinstance(x, dict) or not x.get("verified"):
                    continue
                if sid not in stmts:
                    unknown.add(sid)
                    continue
                lab = norm_label(x.get("label"))
                if lab is None:
                    continue
                labels[sid] = lab
                (unc.add if x.get("uncertain") else unc.discard)(sid)
                if x.get("dataset_label") and x["dataset_label"] != stmts[sid]["label"]:
                    drift.add(sid)
            for nid, x in (e.get("notes") or {}).items():
                if not isinstance(x, dict):
                    continue
                flags = {f: _flag(x.get(f)) for f in NOTE_FLAGS}
                if x.get("realism") or str(x.get("comment") or "").strip() or any(v is not None for v in flags.values()):
                    r = x.get("realism")
                    ratings[nid] = {"realism": int(r) if isinstance(r, (int, float)) and 1 <= r <= 5 else None,
                                    "comment": str(x.get("comment") or "").strip(), **flags}
        name = str(es[-1][0].get("annotator") or "anonymous").strip()
        w = []
        if unknown:
            w.append(f"{len(unknown)} checked statements are not in the notes file (other sample?) - skipped")
        if drift:
            w.append(f"{len(drift)} dataset labels changed since the tool was built - compared with the current labels")
        if len(es) > 1:
            w.append(f"{len(es)} exports merged (later export wins)")
        warnings += [f"{name}: {x}" for x in w]
        readers.append({"reader": name, "files": [s for _, s in es], "exported_at": str(es[-1][0].get("exported_at") or ""),
                        "share": es[-1][0].get("share"), "labels": labels, "uncertain": unc, "ratings": ratings,
                        "warnings": w})
    readers.sort(key=lambda r: r["reader"].lower())
    return readers, warnings


def _verdict(row: dict) -> str | None:
    for k in ("dataset_label_error", "dataset_error", "is_dataset_error"):
        if isinstance(row.get(k), bool):
            return "dataset_error" if row[k] else "dataset_correct"
    for k in ("verdict", "who_is_right", "who_right", "decision", "adjudication", "outcome", "resolution", "judgement",
              "judgment", "winner"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            t = v.strip().lower()
            if "ambig" in t:
                return "ambiguous"
            if "dataset" in t and re.search(r"error|wrong|incorrect|mislabel", t):
                return "dataset_error"
            if re.search(r"review|agent|annotator", t) and re.search(r"error|wrong|incorrect", t):
                return "dataset_correct"
            if "dataset" in t and re.search(r"right|correct|ok|stands", t):
                return "dataset_correct"
            if re.search(r"review|agent", t) and re.search(r"right|correct", t):
                return "dataset_error"
    return None


def _label_of(row: dict, prefixes: tuple[str, ...]) -> str | None:
    for p in prefixes:
        for k in (f"{p}_label", p):
            lab = norm_label(row.get(k)) if isinstance(row.get(k), str) else None
            if lab:
                return lab
        b, t = row.get(f"{p}_binary"), row.get(f"{p}_type")
        if b is not None and b is not False and str(b).lower() not in ("0", "false", "no", ""):
            return "CRITICAL"
        if t is not None:
            lab = norm_label(t)
            if lab:
                return lab
    return None


def load_agent(path: Path, stmts: dict) -> dict:
    return parse_agent_rows(_read_jsonl(path), stmts)


def parse_agent_rows(rows: list[dict], stmts: dict) -> dict:
    """{"rows": {statement_id: {"verdict", "label", "cause"}}, "unparsed": [...]} from the QA agent's adjudications."""
    out, unparsed = {}, []
    for row in rows:
        sid = row.get("statement_id") or row.get("id")
        if not sid and row.get("note_id") is not None and row.get("idx") is not None:
            sid = f"{row['note_id']}#{row['idx']}"
        verdict = _verdict(row)
        if sid not in stmts or verdict is None:
            unparsed.append(sid or "?")
            continue
        lab = None
        if verdict == "dataset_error":
            lab = _label_of(row, ("adjudicated", "correct", "final", "gold", "resolved")) or \
                _label_of(row, ("reviewer", "blind", "agent", "qa"))
            if lab == stmts[sid]["label"]:
                lab = None
        elif verdict == "dataset_correct":
            lab = stmts[sid]["label"]
        out[sid] = {"verdict": verdict, "label": lab,
                    "cause": str(row.get("cause") or row.get("error_cause") or row.get("reason") or "").strip()}
    return {"rows": out, "unparsed": unparsed}


NOTE_FLAGS = ("clinical_error", "contradiction")
FLAG_NAMES = {"clinical_error": "clinical error or implausible management", "contradiction": "internal contradiction"}


def _flag(v) -> bool | None:
    """A per-note yes/no answer: true / false (also "yes" / "no"); anything else = not answered."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("yes", "no", "true", "false"):
        return v.strip().lower() in ("yes", "true")
    return None


def load_agent_flags(path: Path) -> dict[str, dict]:
    """The QA agent's per-note flags (qa_synthetic_blind_notes.jsonl: clinical_error, contradiction)."""
    out = {}
    for row in _read_jsonl(path):
        if row.get("note_id"):
            fl = {f: _flag(row.get(f)) for f in NOTE_FLAGS}
            if any(v is not None for v in fl.values()):
                out[row["note_id"]] = fl
    return out


def load_agent_realism(path: Path) -> dict[str, int]:
    out = {}
    for row in _read_jsonl(path):
        r = next((row[k] for k in ("realism", "realism_1_5", "realism_score") if isinstance(row.get(k), (int, float))), None)
        if row.get("note_id") and r is not None and 1 <= r <= 5:
            out[row["note_id"]] = int(round(r))
    return out


# ------------------------------------------------------------------------------------------------------------------
# analysis
# ------------------------------------------------------------------------------------------------------------------
def judgements(readers: list[dict], stmts: dict, notes: dict) -> list[dict]:
    rows = []
    for r in readers:
        for sid, lab in r["labels"].items():
            s = stmts[sid]
            rows.append({"reader": r["reader"], "sid": sid, "note_id": s["note_id"], "human": lab, "dataset": s["label"],
                         "generator": notes[s["note_id"]]["generator"], "split": notes[s["note_id"]]["split"],
                         "src": s["src"], "uncertain": sid in r["uncertain"]})
    return rows


def _stmt_block(rows: list[dict]) -> dict:
    e6 = sum(r["human"] != r["dataset"] for r in rows)
    e2 = sum((r["human"] == "CRITICAL") != (r["dataset"] == "CRITICAL") for r in rows)
    return {"n": len(rows), "errors_6way": rate(e6, len(rows)), "errors_binary": rate(e2, len(rows)),
            "uncertain": sum(r["uncertain"] for r in rows)}


def _note_block(rows: list[dict], notes: dict) -> dict:
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["reader"], r["note_id"])].append(r)
    fin = [v for (_, nid), v in by.items() if len(v) == notes[nid]["n"]]
    e6 = sum(any(r["human"] != r["dataset"] for r in v) for v in fin)
    e2 = sum(any((r["human"] == "CRITICAL") != (r["dataset"] == "CRITICAL") for r in v) for v in fin)
    return {"n_finished": len(fin), "n_partial": len(by) - len(fin), "with_error_6way": rate(e6, len(fin)),
            "with_error_binary": rate(e2, len(fin))}


def error_block(rows: list[dict], notes: dict) -> dict:
    out = {"statements": _stmt_block(rows), "notes": _note_block(rows, notes)}
    for key in ("generator", "split"):
        out[f"by_{key}"] = {v: {"statements": _stmt_block(g), "notes": _note_block(g, notes)}
                            for v, g in _group(rows, key).items()}
    out["by_provenance"] = {v: _stmt_block(g) for v, g in _group(rows, "src").items()}
    out["by_dataset_label"] = {v: _stmt_block(g) for v, g in _group(rows, "dataset").items()}
    dc = [r for r in rows if r["dataset"] == "CRITICAL"]
    hc = [r for r in rows if r["human"] == "CRITICAL"]
    both = sum(r["human"] == "CRITICAL" for r in dc)
    out["critical"] = {"dataset": len(dc), "human": len(hc), "both": both,
                       "dataset_precision": rate(both, len(dc)), "dataset_recall": rate(both, len(hc))}
    out["direction"] = {"dataset_critical_human_not": len(dc) - both, "dataset_not_human_critical": len(hc) - both,
                        "other_type_changes": sum(r["human"] != r["dataset"] and "CRITICAL" not in (r["human"], r["dataset"])
                                                  for r in rows)}
    pos = {lab: k for k, lab in enumerate(LABELS)}
    mx = [[0] * len(LABELS) for _ in LABELS]
    for r in rows:
        mx[pos[r["dataset"]]][pos[r["human"]]] += 1
    out["confusion"] = {"rows": "dataset", "cols": "human", "labels": LABELS, "matrix": mx}
    return out


def _group(rows: list[dict], key: str) -> dict[str, list[dict]]:
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return dict(sorted(g.items()))


def realism_block(readers: list[dict], notes: dict) -> dict:
    vals = [(r["reader"], nid, x["realism"]) for r in readers for nid, x in r["ratings"].items()
            if x["realism"] and nid in notes]

    def summ(v: list[int]) -> dict:
        return {"n": len(v), "mean": sum(v) / len(v) if v else None,
                "distribution": {str(k): v.count(k) for k in range(1, 6)}}
    by_gen = collections.defaultdict(list)
    for _, nid, x in vals:
        by_gen[notes[nid]["generator"]].append(x)
    return {"pooled": summ([x for *_, x in vals]),
            "per_reader": {r["reader"]: summ([x for rr, _, x in vals if rr == r["reader"]]) for r in readers},
            "by_generator": {g: summ(v) for g, v in sorted(by_gen.items())}}


def flags_block(readers: list[dict], notes: dict, agent_flags: dict | None = None) -> dict:
    """Per-note flags: shares (Wilson 95%), reader-vs-reader agreement on notes both answered, and agreement with the agent."""
    out: dict = {"flags": list(NOTE_FLAGS), "pooled": {}, "per_reader": {}, "pairwise": [], "vs_agent": {}}
    for f in NOTE_FLAGS:
        vals = [(r["reader"], nid, x.get(f)) for r in readers for nid, x in r["ratings"].items()
                if nid in notes and x.get(f) is not None]
        out["pooled"][f] = rate(sum(bool(v) for *_, v in vals), len(vals))
        for r in readers:
            mine = [v for rr, _, v in vals if rr == r["reader"]]
            out["per_reader"].setdefault(r["reader"], {})[f] = rate(sum(bool(v) for v in mine), len(mine))
        if agent_flags:
            pairs = [(v, agent_flags[nid][f]) for _, nid, v in vals if nid in agent_flags and agent_flags[nid].get(f) is not None]
            out["vs_agent"][f] = _agree2(pairs)
    for a, b in itertools.combinations(readers, 2):
        row = {"a": a["reader"], "b": b["reader"]}
        for f in NOTE_FLAGS:
            shared = sorted(nid for nid in set(a["ratings"]) & set(b["ratings"])
                            if nid in notes and a["ratings"][nid].get(f) is not None and b["ratings"][nid].get(f) is not None)
            row[f] = _agree2([(a["ratings"][nid][f], b["ratings"][nid][f]) for nid in shared])
        out["pairwise"].append(row)
    return out


def _agree2(pairs: list[tuple[bool, bool]]) -> dict:
    """2x2 agreement of two yes/no raters: counts, raw agreement, Cohen's kappa (None when undefined)."""
    n = len(pairs)
    both = sum(1 for x, y in pairs if x and y)
    a_only = sum(1 for x, y in pairs if x and not y)
    b_only = sum(1 for x, y in pairs if y and not x)
    neither = n - both - a_only - b_only
    k = kappa([bool(x) for x, _ in pairs], [bool(y) for _, y in pairs], [True, False]) if n else None
    return {"n": n, "both_yes": both, "a_only": a_only, "b_only": b_only, "both_no": neither,
            "raw_agreement": (both + neither) / n if n else None, "kappa": k}


def overlap_block(readers: list[dict], stmts: dict) -> list[dict]:
    out = []
    for a, b in itertools.combinations(readers, 2):
        ids = sorted(set(a["labels"]) & set(b["labels"]))
        if not ids:
            continue
        la, lb = [a["labels"][i] for i in ids], [b["labels"][i] for i in ids]
        ca, cb = sum(x == "CRITICAL" for x in la), sum(x == "CRITICAL" for x in lb)
        both = sum(x == y == "CRITICAL" for x, y in zip(la, lb))
        out.append({"a": a["reader"], "b": b["reader"], "n": len(ids),
                    "n_notes": len({stmts[i]["note_id"] for i in ids}),
                    "raw_agreement": sum(x == y for x, y in zip(la, lb)) / len(ids),
                    "kappa_6way": kappa(la, lb, LABELS),
                    "kappa_binary": kappa([x == "CRITICAL" for x in la], [x == "CRITICAL" for x in lb], [True, False]),
                    "critical_positive_agreement": 2 * both / (ca + cb) if ca + cb else None})
    return out


def agent_block(rows: list[dict], agent: dict, stmts: dict, notes: dict, readers: list[dict],
                agent_realism: dict[str, int] | None) -> dict:
    """Human judgements vs the QA agent's adjudicated labels (agent = dataset label unless its review says otherwise)."""
    comp, diffs, ambiguous = [], [], 0
    for r in rows:
        a = agent["rows"].get(r["sid"])
        if a and a["verdict"] == "ambiguous":
            ambiguous += 1
            continue
        a_lab = a["label"] if a else r["dataset"]
        a_err = bool(a and a["verdict"] == "dataset_error")
        h_err = r["human"] != r["dataset"]
        comp.append((r, a_lab, a_err, h_err))
        if a_err != h_err or (a_lab is not None and a_lab != r["human"]):
            s = stmts[r["sid"]]
            diffs.append({"reader": r["reader"], "statement_id": r["sid"], "generator": r["generator"], "split": r["split"],
                          "section": s["section"], "dataset": r["dataset"], "human": r["human"],
                          "agent": a_lab or "(dataset wrong, label not given)", "agent_verdict": a["verdict"] if a else "agrees",
                          "cause": a["cause"] if a else "", "text": s["text"]})
    known = [(r["human"], al) for r, al, _, _ in comp if al is not None]
    h_flags = [h_err for *_, h_err in comp]
    a_flags = [a_err for _, _, a_err, _ in comp]
    tab = collections.Counter(zip(h_flags, a_flags))
    both, h_only, a_only = tab[(True, True)], tab[(True, False)], tab[(False, True)]
    out = {"n_compared": len(comp), "n_ambiguous_skipped": ambiguous,
           "n_agent_rows": len(agent["rows"]), "n_agent_rows_unparsed": len(agent["unparsed"]),
           "unparsed_examples": agent["unparsed"][:5],
           "label_kappa_6way": kappa([h for h, _ in known], [a for _, a in known], LABELS),
           "label_kappa_binary": kappa([h == "CRITICAL" for h, _ in known], [a == "CRITICAL" for _, a in known], [True, False]),
           "label_raw_agreement": sum(h == a for h, a in known) / len(known) if known else None,
           "n_label_known": len(known),
           "error_flags": {"both": both, "human_only": h_only, "agent_only": a_only, "neither": tab[(False, False)],
                           "raw_agreement": (both + tab[(False, False)]) / len(comp) if comp else None,
                           "kappa": kappa(h_flags, a_flags, [True, False]),
                           "positive_agreement": 2 * both / (2 * both + h_only + a_only) if both + h_only + a_only else None},
           "differences": diffs}
    if agent_realism:
        pairs = [(x["realism"], agent_realism[nid]) for r in readers for nid, x in r["ratings"].items()
                 if x["realism"] and nid in agent_realism and nid in notes]
        out["realism"] = {"n": len(pairs),
                          "human_mean": sum(h for h, _ in pairs) / len(pairs) if pairs else None,
                          "agent_mean": sum(a for _, a in pairs) / len(pairs) if pairs else None,
                          "mean_abs_diff": sum(abs(h - a) for h, a in pairs) / len(pairs) if pairs else None,
                          "exact": sum(h == a for h, a in pairs), "within_1": sum(abs(h - a) <= 1 for h, a in pairs)}
    return out


def run(exports: list[dict], stmts: dict, notes: dict, sources: list[str] | None = None, agent: dict | None = None,
        agent_realism: dict[str, int] | None = None, agent_flags: dict | None = None) -> dict:
    sources = sources or [f"export {k + 1}" for k in range(len(exports))]
    readers, warnings = read_exports(exports, sources, stmts)
    rows = judgements(readers, stmts, notes)
    res = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "labels": LABELS,
           "warnings": warnings, "readers": [], "pooled": error_block(rows, notes), "per_reader": {},
           "realism": realism_block(readers, notes), "overlap": overlap_block(readers, stmts),
           "agent": agent_block(rows, agent, stmts, notes, readers, agent_realism) if agent else None,
           "note_flags": flags_block(readers, notes, agent_flags)}
    for r in readers:
        mine = [x for x in rows if x["reader"] == r["reader"]]
        nb = _note_block(mine, notes)
        res["readers"].append({"reader": r["reader"], "files": r["files"], "exported_at": r["exported_at"],
                               "share": r["share"], "n_checked": len(mine), "n_uncertain": len(r["uncertain"]),
                               "n_notes_finished": nb["n_finished"], "n_notes_partial": nb["n_partial"],
                               "n_rated": sum(1 for x in r["ratings"].values() if x["realism"]), "warnings": r["warnings"]})
        res["per_reader"][r["reader"]] = error_block(mine, notes)
    res["disagreements"] = [{"reader": x["reader"], "statement_id": x["sid"], "generator": x["generator"],
                             "split": x["split"], "section": stmts[x["sid"]]["section"], "provenance": x["src"],
                             "dataset": x["dataset"], "human": x["human"],
                             "binary": (x["human"] == "CRITICAL") != (x["dataset"] == "CRITICAL"),
                             "uncertain": x["uncertain"], "text": stmts[x["sid"]]["text"]}
                            for x in rows if x["human"] != x["dataset"]]
    res["comments"] = [{"reader": r["reader"], "note_id": nid, "generator": notes[nid]["generator"],
                        "split": notes[nid]["split"], "realism": x["realism"], "comment": x["comment"]}
                       for r in readers for nid, x in sorted(r["ratings"].items()) if nid in notes and x["comment"]]
    return res


# ------------------------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------------------------
def _p(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _r(d: dict) -> str:
    if not d["n"]:
        return "n/a"
    lo, hi = d["ci95"]
    return f"{d['k']}/{d['n']} = {_p(d['rate'])} [{_p(lo)}, {_p(hi)}]"


def _f(x, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _cell(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def _rows_table(title: str, groups: dict) -> list[str]:
    L = [f"| {title} | statements | error 6-way [95% CI] | error CRITICAL vs not [95% CI] | finished notes | notes with an "
         f"error (6-way) [95% CI] |", "|---|---:|---|---|---:|---|"]
    for k, g in groups.items():
        s, n = g["statements"], g["notes"]
        L.append(f"| {_cell(k)} | {s['n']} | {_r(s['errors_6way'])} | {_r(s['errors_binary'])} | {n['n_finished']} | "
                 f"{_r(n['with_error_6way'])} |")
    return L


def to_markdown(res: dict, meta: dict, max_rows: int = 200) -> str:
    P = res["pooled"]
    L = ["# Human read of the synthetic QA sample", "",
         f"Generated {res['generated_at']} by `python -m consulttrace.eval.synthetic_human_read` · dataset "
         f"`{meta['notes_file']}` · agent review `{meta['qa_review'] or 'not available'}`.", "",
         "Error = the reader's label differs from the dataset label. Rates per checked statement and per finished note "
         "(every statement checked), Wilson 95% CIs; pooled over reader × statement judgements.", "",
         "## Readers", "", "| reader | share | statements checked | uncertain | notes finished / partial | realism ratings | files |",
         "|---|---|---:|---:|---|---:|---|"]
    for r in res["readers"]:
        L.append(f"| {_cell(r['reader'])} | {r['share']} | {r['n_checked']} | {r['n_uncertain']} | {r['n_notes_finished']} / "
                 f"{r['n_notes_partial']} | {r['n_rated']} | {_cell(', '.join(Path(f).name for f in r['files']))} |")
    for w in res["warnings"]:
        L.append(f"\n> ⚠ {_cell(w)}")
    groups = {"**pooled**": P, **res["per_reader"]}
    L += ["", "## Dataset label error rate", ""] + _rows_table("reader", groups)
    c = P["critical"]
    d = P["direction"]
    L += ["", f"Dataset CRITICAL vs the human labels (pooled): precision {_r(c['dataset_precision'])}, recall "
              f"{_r(c['dataset_recall'])}. Direction: {d['dataset_critical_human_not']} dataset-CRITICAL statements the "
              f"readers call not critical, {d['dataset_not_human_critical']} non-critical statements the readers call "
              f"CRITICAL, {d['other_type_changes']} changes between non-critical types."]
    L += ["", "### By generator", ""] + _rows_table("generator", P["by_generator"])
    L += ["", "### By split", ""] + _rows_table("split", P["by_split"])
    L += ["", "### By label provenance and dataset label", "",
          "| group | statements | error 6-way [95% CI] | error CRITICAL vs not [95% CI] |", "|---|---:|---|---|"]
    for name, grp in (("provenance", P["by_provenance"]), ("dataset label", P["by_dataset_label"])):
        for k, s in grp.items():
            L.append(f"| {name}: {_cell(k)} | {s['n']} | {_r(s['errors_6way'])} | {_r(s['errors_binary'])} |")
    cf = P["confusion"]
    L += ["", "### Dataset label (rows) vs the readers' label (columns)", "",
          "| dataset ↓ / human → | " + " | ".join(cf["labels"]) + " | total |", "|---|" + "---:|" * (len(cf["labels"]) + 1)]
    for lab, row in zip(cf["labels"], cf["matrix"]):
        L.append(f"| {lab} | " + " | ".join(f"**{x}**" if x and lab != cf["labels"][k] else str(x)
                                             for k, x in enumerate(row)) + f" | {sum(row)} |")
    rz = res["realism"]
    L += ["", "## Realism (1 = clearly artificial … 5 = could be a real note)", "",
          "| group | rated notes | mean | 1 | 2 | 3 | 4 | 5 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, b in [("**pooled**", rz["pooled"])] + list(rz["per_reader"].items()) + \
                   [(f"generator {g}", b) for g, b in rz["by_generator"].items()]:
        L.append(f"| {_cell(name)} | {b['n']} | {_f(b['mean'], 2)} | " + " | ".join(str(b["distribution"][str(k)])
                                                                             for k in range(1, 6)) + " |")
    for o in res["overlap"]:
        L += ["", f"Overlap {o['a']} vs {o['b']}: {o['n']} statements in {o['n_notes']} notes, κ 6-way "
                  f"{_f(o['kappa_6way'])}, κ binary {_f(o['kappa_binary'])}, CRITICAL PA {_f(o['critical_positive_agreement'])}."]
    nf = res.get("note_flags") or {}
    if nf and any(b["n"] for b in nf.get("pooled", {}).values()):
        L += ["", "## Note-level checks (tool v2): clinical error and internal contradiction", "",
              "Share of the notes a reader answered on which the reader said yes (Wilson 95% CI). These are separate from the "
              "label checks and from realism; the readers are not clinical experts unless stated, so 'clinical error' records "
              "a lay-reader judgement under the protocol, not a clinical validation.", "",
              "| group | " + " | ".join(FLAG_NAMES[f] for f in nf["flags"]) + " |", "|---|" + "---|" * len(nf["flags"])]
        L.append("| **pooled** | " + " | ".join(_r(nf["pooled"][f]) for f in nf["flags"]) + " |")
        for who, d in nf["per_reader"].items():
            L.append(f"| {_cell(who)} | " + " | ".join(_r(d[f]) for f in nf["flags"]) + " |")
        for pw in nf["pairwise"]:
            for f in nf["flags"]:
                g = pw[f]
                if g["n"]:
                    L.append(f"\n{_cell(pw['a'])} vs {_cell(pw['b'])}, {FLAG_NAMES[f]}: {g['n']} notes both answered; both yes "
                             f"{g['both_yes']}, only {_cell(pw['a'])} {g['a_only']}, only {_cell(pw['b'])} {g['b_only']}, both no "
                             f"{g['both_no']} → raw agreement {_p(g['raw_agreement'])}, κ {_f(g['kappa'])}.")
        for f, g in (nf.get("vs_agent") or {}).items():
            if g["n"]:
                L.append(f"\nReaders vs the LLM QA agent, {FLAG_NAMES[f]}: {g['n']} reader × note pairs; both yes {g['both_yes']}, "
                         f"reader only {g['a_only']}, agent only {g['b_only']}, both no {g['both_no']} → raw agreement "
                         f"{_p(g['raw_agreement'])}, κ {_f(g['kappa'])}.")
    A = res["agent"]
    L += ["", "## Readers vs the LLM QA agent (QA-DATA)", ""]
    if not A:
        L.append("Not available yet: `reviews/testing_agents/qa_synthetic_review.jsonl` does not exist. Re-run this "
                 "script after the QA-DATA agent's stage 2.")
    else:
        ef = A["error_flags"]
        L += [f"Compared {A['n_compared']} checked statements ({A['n_ambiguous_skipped']} that the agent called ambiguous "
              f"skipped; {A['n_agent_rows']} agent rows, {A['n_agent_rows_unparsed']} unparsed). The agent's label is the "
              f"dataset label unless its review marks a dataset error.", "",
              f"* Labels, human vs agent-adjudicated ({A['n_label_known']} with a known agent label): raw agreement "
              f"{_p(A['label_raw_agreement'])}, κ 6-way {_f(A['label_kappa_6way'])}, κ binary {_f(A['label_kappa_binary'])}.",
              f"* Which statements carry a dataset label error: both {ef['both']}, readers only {ef['human_only']}, agent "
              f"only {ef['agent_only']}, neither {ef['neither']} → raw agreement {_p(ef['raw_agreement'])}, κ "
              f"{_f(ef['kappa'])}, positive agreement {_f(ef['positive_agreement'])}."]
        if A.get("realism"):
            z = A["realism"]
            L.append(f"* Realism on {z['n']} notes rated by both: readers {_f(z['human_mean'], 2)}, agent "
                     f"{_f(z['agent_mean'], 2)}, mean |difference| {_f(z['mean_abs_diff'], 2)}, exact {z['exact']}, "
                     f"within 1 point {z['within_1']}.")
        if A["differences"]:
            L += ["", f"Differences ({len(A['differences'])}):", "",
                  "| reader | statement | dataset | reader | agent | agent verdict | cause | text |", "|---|---|---|---|---|---|---|---|"]
            for x in A["differences"][:max_rows]:
                L.append(f"| {_cell(x['reader'])} | {x['statement_id']} | {x['dataset']} | {x['human']} | {_cell(x['agent'])} | "
                         f"{x['agent_verdict']} | {_cell(x['cause'])} | {_cell(x['text'])} |")
    dis = res["disagreements"]
    L += ["", f"## Statements the readers changed ({len(dis)})", ""]
    if dis:
        L += ["| reader | statement | generator · split | provenance | dataset | reader | text |", "|---|---|---|---|---|---|---|"]
        for x in dis[:max_rows]:
            L.append(f"| {_cell(x['reader'])} | {x['statement_id']}{' ⚑' if x['binary'] else ''}{' (uncertain)' if x['uncertain'] else ''} | "
                     f"{x['generator']} · {x['split']} | {x['provenance']} | {x['dataset']} | {x['human']} | {_cell(x['text'])} |")
        if len(dis) > max_rows:
            L.append(f"\n… and {len(dis) - max_rows} more (see the JSON).")
    else:
        L.append("None.")
    L += ["", f"## Comments ({len(res['comments'])})", ""]
    L += [f"* **{x['note_id']}** ({x['generator']} · {x['split']}, realism {x['realism'] or '–'}, {_cell(x['reader'])}): "
          f"{_cell(x['comment'])}" for x in res["comments"]] or ["None."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+", type=Path, help="JSON exports of the synthetic read tool")
    ap.add_argument("--notes", type=Path, default=NOTES_FILE, help="default: %(default)s")
    ap.add_argument("--scenarios", type=Path, default=SCEN_FILE, help="default: %(default)s")
    ap.add_argument("--qa-review", type=Path, default=QA_REVIEW, help="QA agent adjudications (used if it exists)")
    ap.add_argument("--qa-notes", type=Path, default=QA_NOTES, help="QA agent realism ratings (used if it exists)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="default: %(default)s")
    ap.add_argument("--max-md-rows", type=int, default=200)
    a = ap.parse_args()
    if not a.notes.exists():
        ap.error(f"{a.notes} not found - the final synthetic notes; pass --notes for another file")
    exports = [json.loads(p.read_text(encoding="utf-8")) for p in a.exports]
    ids = {sid.split("#")[0] for e in exports for sid in (e.get("labels") or {})} | \
          {nid for e in exports for nid in (e.get("notes") or {})}
    stmts, notes = load_dataset(a.notes, a.scenarios, ids)
    agent = load_agent(a.qa_review, stmts) if a.qa_review.exists() else None
    agent_realism = load_agent_realism(a.qa_notes) if agent and a.qa_notes.exists() else None
    agent_flags = load_agent_flags(a.qa_notes) if a.qa_notes.exists() else None
    res = run(exports, stmts, notes, [str(p) for p in a.exports], agent, agent_realism, agent_flags)
    meta = {"notes_file": _rel(a.notes), "qa_review": _rel(a.qa_review) if agent else None}
    res["inputs"] = {"exports": [_rel(p) for p in a.exports], **meta,
                     "qa_notes": _rel(a.qa_notes) if agent_realism is not None else None}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "synthetic_read_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (a.out_dir / "synthetic_read_summary.md").write_text(to_markdown(res, meta, a.max_md_rows), encoding="utf-8")
    P = res["pooled"]
    print(f"readers {len(res['readers'])} | statements checked {P['statements']['n']} | dataset label error 6-way "
          f"{_r(P['statements']['errors_6way'])} | binary {_r(P['statements']['errors_binary'])} | finished notes with an "
          f"error {_r(P['notes']['with_error_6way'])} | realism mean {_f(res['realism']['pooled']['mean'], 2)}")
    if res["agent"]:
        ef = res["agent"]["error_flags"]
        print(f"vs QA agent: label kappa 6-way {_f(res['agent']['label_kappa_6way'])}, error-flag kappa {_f(ef['kappa'])} "
              f"(both {ef['both']}, readers only {ef['human_only']}, agent only {ef['agent_only']})")
    for w in res["warnings"]:
        print("WARNING", w)
    print(f"wrote {a.out_dir / 'synthetic_read_summary.json'} and .md")


if __name__ == "__main__":
    main()
