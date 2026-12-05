"""Blind-check sensitivity analysis (midterm revision v2): human-human agreement with and without the blind-check statements
that the midterm slides already showed together with their silver label or a model output.

Why: the 10 blind-check notes are real_dev notes, and two of them (mts-1790, mts-3198) appear on the v1/v2 midterm decks;
9 of their 589 statements are shown with a label (annotation_tool/blind_check_exposed_statements.json, found by matching
every blind-check statement against the text of the four decks on 2026-12-01). Both raters have seen the decks, so these
statements are not blind. The primary analysis stays `python -m consulttrace.real.human_agreement`; this module adds the
same core numbers on all common statements and without the exposed ones, so the exposure can be reported.

Usage (after BOTH raters exported; reveals nothing about silver):
    PYTHONPATH=src python -m consulttrace.real.blind_exposure EXPORT_DANIT.json EXPORT_DAVID.json
        [--exposed annotation_tool/blind_check_exposed_statements.json] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from consulttrace.real.human_agreement import LABELS, kappa

ROOT = Path(__file__).resolve().parents[3]
EXPOSED_FILE = ROOT / "annotation_tool" / "blind_check_exposed_statements.json"


def verified_labels(export: dict) -> dict[str, str]:
    """statement_id -> label for the statements the rater verified (as in human_agreement: only verified ones count)."""
    labs = export.get("labels")
    if not isinstance(labs, dict):
        raise ValueError("not an export of the annotation tool (no 'labels' object)")
    return {sid: x["label"] for sid, x in labs.items()
            if isinstance(x, dict) and x.get("verified") and x.get("label") in LABELS}


def agreement(a: dict[str, str], b: dict[str, str], ids: list[str]) -> dict:
    """Core agreement numbers on the given statements: counts per class, raw agreement and Cohen's kappa (6 labels and
    CRITICAL vs not), CRITICAL positive agreement and the number of disagreements."""
    la, lb = [a[i] for i in ids], [b[i] for i in ids]
    ba, bb = [x == "CRITICAL" for x in la], [x == "CRITICAL" for x in lb]
    n = len(ids)
    ca, cb = sum(ba), sum(bb)
    both = sum(x and y for x, y in zip(ba, bb))
    return {"n": n,
            "class_counts_a": {c: la.count(c) for c in LABELS}, "class_counts_b": {c: lb.count(c) for c in LABELS},
            "raw_agreement_6way": sum(x == y for x, y in zip(la, lb)) / n if n else None,
            "kappa_6way": kappa(la, lb, LABELS),
            "raw_agreement_binary": sum(x == y for x, y in zip(ba, bb)) / n if n else None,
            "kappa_binary": kappa(ba, bb, [True, False]),
            "critical_a": ca, "critical_b": cb, "critical_both": both,
            "critical_positive_agreement": 2 * both / (ca + cb) if ca + cb else None,
            "disagreements_6way": sum(x != y for x, y in zip(la, lb)),
            "disagreements_binary": sum(x != y for x, y in zip(ba, bb))}


def run(export_a: dict, export_b: dict, exposed: set[str]) -> dict:
    a, b = verified_labels(export_a), verified_labels(export_b)
    common = sorted(set(a) & set(b))
    kept = [i for i in common if i not in exposed]
    return {"rater_a": export_a.get("annotator"), "rater_b": export_b.get("annotator"),
            "n_common": len(common), "n_exposed_in_common": len(common) - len(kept),
            "all": agreement(a, b, common), "without_exposed": agreement(a, b, kept)}


def _f(x, d: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs=2, type=Path, help="the two raters' blind-check exports (JSON)")
    ap.add_argument("--exposed", type=Path, default=EXPOSED_FILE, help="default: %(default)s")
    ap.add_argument("--json", type=Path, help="also write the result as JSON")
    a = ap.parse_args()
    ex = json.loads(a.exposed.read_text(encoding="utf-8"))
    exposed = {x["statement_id"] for x in ex["statements"]}
    ea, eb = (json.loads(p.read_text(encoding="utf-8")) for p in a.exports)
    if ea.get("mode") != "blind" or eb.get("mode") != "blind":
        raise SystemExit("both files must be exports of ConsultTrace_blind_check.html (mode 'blind')")
    res = run(ea, eb, exposed)
    print(f"{res['rater_a']} vs {res['rater_b']}: {res['n_common']} statements both verified "
          f"({res['n_exposed_in_common']} of them shown on the midterm slides)")
    for key, name in (("all", "all common statements"), ("without_exposed", "without the slide-exposed statements")):
        g = res[key]
        print(f"  {name}: n {g['n']} | raw agreement 6-way {_f(g['raw_agreement_6way'])}, binary {_f(g['raw_agreement_binary'])} | "
              f"kappa 6-way {_f(g['kappa_6way'])}, binary {_f(g['kappa_binary'])} | CRITICAL {g['critical_a']} vs "
              f"{g['critical_b']}, both {g['critical_both']}, positive agreement {_f(g['critical_positive_agreement'])} | "
              f"disagreements 6-way {g['disagreements_6way']}, binary {g['disagreements_binary']}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
