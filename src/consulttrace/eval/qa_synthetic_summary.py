"""Summary statistics of the QA-DATA blind review of the final synthetic notes (deterministic; no LLM arithmetic).

Stage 1: the reviewer agents label every statement of the 60-note sample blind
    reviews/testing_agents/qa_synthetic_blind_labels[.partN].jsonl   {statement_id, note_id, binary, type, uncertain, note}
    reviews/testing_agents/qa_synthetic_blind_notes[.partN].jsonl    {note_id, realism, contradiction, clinical_error, ...}
Stage 2: after seeing the key they adjudicate every disagreement
    reviews/testing_agents/qa_synthetic_review[.partN].jsonl         {statement_id, verdict: dataset_error|reviewer_error|ambiguous,
                                                                      adjudicated_binary, adjudicated_type, cause, why}
This module merges the parts, joins the dataset labels (data/synthetic/v1/notes_final.jsonl) and writes
    reviews/testing_agents/qa_synthetic_review_summary.json   (read by the deck: label_error_rate, label_error_rate_ci95, ...)

Definitions
* dataset binary label error = a statement whose dataset label is CRITICAL-vs-not wrong after adjudication
  (verdict == dataset_error and adjudicated_binary != dataset binary); "ambiguous" keeps the dataset label.
* rates carry Wilson 95% intervals; kappa = Cohen's kappa between the blind labels and the dataset labels (before
  adjudication), binary and 6-way.

Usage: PYTHONPATH=src .venv/bin/python -m consulttrace.eval.qa_synthetic_summary
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QA = ROOT / "reviews" / "testing_agents"
NOTES = ROOT / "data" / "synthetic" / "v1" / "notes_final.jsonl"
SCEN = ROOT / "data" / "synthetic" / "v1" / "scenarios.jsonl"
TYPES = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


def kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _rows(stem: str) -> list[dict]:
    """Merged rows of <stem>.jsonl, or of its .part1/.part2 files."""
    whole = QA / f"{stem}.jsonl"
    files = [whole] if whole.exists() else sorted(QA.glob(f"{stem}.part*.jsonl"))
    out = []
    for f in files:
        out += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    return out


def summarise() -> dict:
    ids = json.loads((QA / "qa_synthetic_sample.json").read_text())
    scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(SCEN)}
    notes = {}
    for l in open(NOTES):
        n = json.loads(l)
        if n["note_id"] in ids:
            notes[n["note_id"]] = n
    ds = {}
    for nid in ids:
        n = notes[nid]
        flips = {f["idx"] for f in n.get("audit_item_flips") or []}
        for st in n["statements"]:
            ds[f"{nid}#{st['idx']}"] = {"note_id": nid, "binary": int(st["binary"]), "type": "CRITICAL" if st["binary"] else st["type"],
                                        "source": st.get("label_source") or "default", "planted": bool(st.get("item_id")),
                                        "audit_flag": st["idx"] in flips, "generator": n["generator"],
                                        "split": scen[nid]["split"]}
    blind = {r["statement_id"]: r for r in _rows("qa_synthetic_blind_labels")}
    adj = {r["statement_id"]: r for r in _rows("qa_synthetic_review")}
    nrows = {r["note_id"]: r for r in _rows("qa_synthetic_blind_notes")}
    missing = sorted(set(ds) - set(blind))
    extra = sorted(set(blind) - set(ds))
    common = [sid for sid in ds if sid in blind]

    b_blind = [int(blind[s]["binary"]) for s in common]
    b_ds = [ds[s]["binary"] for s in common]
    t_blind = ["CRITICAL" if int(blind[s]["binary"]) else blind[s]["type"] for s in common]
    t_ds = [ds[s]["type"] for s in common]
    disagree_bin = [s for s in common if int(blind[s]["binary"]) != ds[s]["binary"]]
    disagree_type = [s for s in common if (("CRITICAL" if int(blind[s]["binary"]) else blind[s]["type"]) != ds[s]["type"])]
    not_adjudicated = sorted(s for s in disagree_type if s not in adj)

    def final_binary(s):
        r = adj.get(s)
        if r and r.get("verdict") == "dataset_error" and r.get("adjudicated_binary") is not None:
            return int(r["adjudicated_binary"])
        return ds[s]["binary"]

    def final_type(s):
        r = adj.get(s)
        if r and r.get("verdict") == "dataset_error" and r.get("adjudicated_type"):
            return "CRITICAL" if int(r.get("adjudicated_binary", 0)) else r["adjudicated_type"]
        return ds[s]["type"]

    bin_err = [s for s in common if final_binary(s) != ds[s]["binary"]]
    type_err = [s for s in common if final_type(s) != ds[s]["type"]]
    notes_err = sorted({ds[s]["note_id"] for s in bin_err})
    gold = [final_binary(s) for s in common]
    tp = sum(1 for s, g in zip(common, gold) if g and ds[s]["binary"])
    fp = sum(1 for s, g in zip(common, gold) if not g and ds[s]["binary"])
    fn = sum(1 for s, g in zip(common, gold) if g and not ds[s]["binary"])
    planted = [s for s in common if ds[s]["planted"]]
    planted_err = [s for s in bin_err if ds[s]["planted"]]
    crit_ds = [s for s in common if ds[s]["binary"]]
    crit_err = [s for s in bin_err if ds[s]["binary"]]
    flagged = [s for s in common if ds[s]["audit_flag"]]

    def by(key):
        c = collections.Counter(ds[s][key] for s in bin_err)
        n = collections.Counter(ds[s][key] for s in common)
        return {k: {"errors": c.get(k, 0), "n": n[k], "rate": c.get(k, 0) / n[k]} for k in sorted(n)}

    verdicts = collections.Counter(adj[s].get("verdict") for s in disagree_type if s in adj)
    realism = [r["realism"] for r in nrows.values() if isinstance(r.get("realism"), (int, float))]
    gens = collections.defaultdict(list)
    for nid, r in nrows.items():
        if isinstance(r.get("realism"), (int, float)) and nid in notes:
            gens[notes[nid]["generator"]].append(r["realism"])
    out = {
        "n_notes": len(ids), "n_statements": len(ds), "n_statements_blind": len(common),
        "missing_blind_labels": len(missing), "extra_blind_labels": len(extra),
        "binary_agreement": sum(a == b for a, b in zip(b_blind, b_ds)) / max(1, len(common)),
        "binary_kappa": kappa(b_blind, b_ds), "type_agreement": sum(a == b for a, b in zip(t_blind, t_ds)) / max(1, len(common)),
        "type_kappa": kappa(t_blind, t_ds),
        "disagreements_binary": len(disagree_bin), "disagreements_type": len(disagree_type),
        "disagreements_not_adjudicated": len(not_adjudicated), "verdicts": dict(verdicts),
        "dataset_label_errors": len(bin_err), "label_error_rate": len(bin_err) / max(1, len(common)),
        "label_error_rate_ci95": wilson(len(bin_err), len(common)),
        "type_label_errors": len(type_err), "type_error_rate": len(type_err) / max(1, len(common)),
        "type_error_rate_ci95": wilson(len(type_err), len(common)),
        "notes_with_label_error": len(notes_err), "notes_with_label_error_rate": len(notes_err) / max(1, len(ids)),
        "notes_with_label_error_ci95": wilson(len(notes_err), len(ids)),
        "planted_items": len(planted), "planted_item_errors": len(planted_err),
        "planted_item_error_rate": len(planted_err) / max(1, len(planted)), "planted_item_error_rate_ci95": wilson(len(planted_err), len(planted)),
        "critical_labels": len(crit_ds), "critical_label_errors": len(crit_err),
        "critical_precision": tp / max(1, tp + fp), "critical_recall": tp / max(1, tp + fn),
        "unplanted_critical_found": sum(1 for s in bin_err if not ds[s]["planted"] and final_binary(s) == 1),
        "audit_flagged_statements": len(flagged),
        "audit_flagged_dataset_errors": sum(1 for s in flagged if s in set(bin_err)),
        "errors_by_cause": dict(collections.Counter((adj.get(s) or {}).get("cause", "?") for s in bin_err)),
        "errors_by_generator": by("generator"), "errors_by_split": by("split"), "errors_by_source": by("source"),
        "errors_by_dataset_type": by("type"),
        "realism_mean": sum(realism) / len(realism) if realism else None,
        "realism_by_generator": {g: sum(v) / len(v) for g, v in sorted(gens.items())},
        "contradiction_notes": sum(bool(r.get("contradiction")) for r in nrows.values()),
        "clinical_error_notes": sum(bool(r.get("clinical_error")) for r in nrows.values()),
        "segmentation_problem_notes": sum(bool(r.get("segmentation_problems")) for r in nrows.values()),
        "reviewer": "two blind LLM-agent reviewers (claude-opus-5.5), 30 notes each; adjudication by the same agents after the key",
    }
    return out


def _p(x, nd=1):
    return "—" if x is None else f"{100 * x:.{nd}f}%"


def write_md(s: dict) -> Path:
    """reviews/testing_agents/qa_synthetic_review.md: the numbers above (generated) + the reviewers' own narratives."""
    ci = lambda v: f"[{_p(v[0])}, {_p(v[1])}]" if v and v[0] is not None else ""  # noqa: E731
    L = ["# QA-DATA — blind review of the final synthetic notes (60-note stratified sample)", "",
         "Generated by `python -m consulttrace.eval.qa_synthetic_summary` from the reviewers' files; do not edit by hand.", "",
         "**Protocol.** Two LLM-agent reviewers (claude-opus-5.5, max reasoning), 30 notes each, labelled every statement "
         "BLIND under `docs/annotation_guidelines.md` v1.2 (stage 1), rated realism / contradictions / clinical errors / "
         "segmentation per note, and only then saw the answer key (`scripts/sample_for_review.py --key`) and adjudicated "
         "every disagreement as dataset_error / reviewer_error / ambiguous (stage 2; 'ambiguous' keeps the dataset label). "
         "The sample is fixed and stratified over splits and generators (`scripts/sample_for_review.py`). The reviewers are "
         "LLM agents, not clinicians: this is an estimate of label quality, not a gold standard.", "",
         "## Headline numbers", "", "| Measure | Value |", "|---|---|",
         f"| Notes / statements | {s['n_notes']} / {s['n_statements_blind']:,} |",
         f"| Blind reviewer vs dataset, CRITICAL vs not | agreement {_p(s['binary_agreement'])}, Cohen's κ {s['binary_kappa']:.3f} |",
         f"| Blind reviewer vs dataset, 6 labels | agreement {_p(s['type_agreement'])}, κ {s['type_kappa']:.3f} |",
         f"| Disagreements adjudicated (binary / any label) | {s['disagreements_binary']} / {s['disagreements_type']} "
         f"(verdicts: {', '.join(f'{k} {v}' for k, v in sorted(s['verdicts'].items()))}) |",
         f"| **Dataset binary label errors** (CRITICAL vs not) | **{s['dataset_label_errors']} = {_p(s['label_error_rate'], 2)}** "
         f"{ci(s['label_error_rate_ci95'])} |",
         f"| Planted items with a wrong label | {s['planted_item_errors']} / {s['planted_items']} {ci(s['planted_item_error_rate_ci95'])} |",
         f"| CRITICAL labels of the dataset vs adjudicated | precision {s['critical_precision']:.3f}, recall {s['critical_recall']:.3f} |",
         f"| Missed CRITICAL statements (unplanted or audit-relabelled) | {s['unplanted_critical_found']} |",
         f"| Notes with ≥ 1 binary label error | {s['notes_with_label_error']} / {s['n_notes']} {ci(s['notes_with_label_error_ci95'])} |",
         f"| Type-label errors (any of the 6 labels) | {s['type_label_errors']} = {_p(s['type_error_rate'])} {ci(s['type_error_rate_ci95'])} |",
         f"| Statements the cross-family audit disputed (kept, flagged; D23) | {s['audit_flagged_statements']}, of which dataset errors: "
         f"{s['audit_flagged_dataset_errors']} |",
         f"| Realism 1–5 (mean) | {s['realism_mean']:.2f} — " + ", ".join(f"{g} {v:.2f}" for g, v in s["realism_by_generator"].items()) + " |",
         f"| Notes with contradictions / clinical errors / segmentation problems | {s['contradiction_notes']} / {s['clinical_error_notes']} / "
         f"{s['segmentation_problem_notes']} (of {s['n_notes']}) |", "",
         "## Binary label errors by provenance, generator and split", "", "| Group | Errors / statements | Rate |", "|---|---|---|"]
    for key, name in (("errors_by_source", "provenance"), ("errors_by_generator", "generator"), ("errors_by_split", "split")):
        for g, v in s[key].items():
            L.append(f"| {name}: {g} | {v['errors']} / {v['n']} | {_p(v['rate'], 2)} |")
    L += ["", "Causes of the binary errors: " + ", ".join(f"{k} {v}" for k, v in sorted(s["errors_by_cause"].items(), key=lambda x: -x[1])) + ".", ""]
    out = QA / "qa_synthetic_review.md"
    parts = sorted(QA.glob("qa_synthetic_review.part*.md"))
    for part in parts:
        L += [f"## Reviewer narrative — {part.stem.split('.')[-1]}", "", part.read_text(encoding="utf-8").strip(), ""]
    if not parts and out.exists():  # the per-reviewer files are not kept in the repository: carry their narratives over
        old = out.read_text(encoding="utf-8")
        if (i := old.find("## Reviewer narrative")) >= 0:
            L += [old[i:].rstrip(), ""]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main() -> None:
    s = summarise()
    (QA / "qa_synthetic_review_summary.json").write_text(json.dumps(s, indent=1))
    write_md(s)
    keys = ("n_notes", "n_statements_blind", "binary_kappa", "dataset_label_errors", "label_error_rate", "label_error_rate_ci95",
            "planted_item_error_rate", "critical_precision", "critical_recall", "disagreements_not_adjudicated", "realism_mean")
    print(json.dumps({k: s[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main()
