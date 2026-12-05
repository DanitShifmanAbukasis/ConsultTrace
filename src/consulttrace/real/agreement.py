"""Inter-annotator agreement (A vs B) and the adjudication worklist.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.real.agreement
Outputs: data/real/annotation/agreement.json, data/real/annotation/adjudication_worklist.jsonl
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[3]
ANN = ROOT / "data" / "real" / "annotation"
LABELS = ["CRITICAL", "HISTORY", "RULED_OUT", "DONE_INPATIENT", "INPATIENT_PLAN", "OTHER"]


def load(who: str) -> dict:
    out = {}
    for p in sorted((ANN / who).glob("batch_*.jsonl")):
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                out[r["statement_id"]] = r
    return out


def main() -> None:
    A, B = load("A"), load("B")
    stm = {json.loads(l)["statement_id"]: json.loads(l) for l in open(ROOT / "data" / "real" / "real80_statements.jsonl")}
    common = [s for s in stm if s in A and s in B]
    a = [A[s]["label"] for s in common]
    b = [B[s]["label"] for s in common]
    ab = [int(x == "CRITICAL") for x in a]
    bb = [int(x == "CRITICAL") for x in b]
    cm = confusion_matrix(a, b, labels=LABELS)
    res = {
        "n_statements_both": len(common), "n_statements_total": len(stm),
        "raw_agreement_6way": sum(x == y for x, y in zip(a, b)) / max(1, len(common)),
        "kappa_6way": cohen_kappa_score(a, b, labels=LABELS),
        "kappa_binary_critical": cohen_kappa_score(ab, bb),
        "critical_A": sum(ab), "critical_B": sum(bb), "critical_both": sum(x and y for x, y in zip(ab, bb)),
        "confusion_A_rows_B_cols": {"labels": LABELS, "matrix": cm.tolist()},
        "uncertain_A": sum(bool(A[s].get("uncertain")) for s in common),
        "uncertain_B": sum(bool(B[s].get("uncertain")) for s in common),
    }
    # positive-specific agreement for CRITICAL (Dice)
    res["critical_positive_agreement"] = 2 * res["critical_both"] / max(1, res["critical_A"] + res["critical_B"])
    per_label = {}
    for lab in LABELS:
        na = sum(x == lab for x in a); nb = sum(y == lab for y in b); both = sum(x == lab and y == lab for x, y in zip(a, b))
        per_label[lab] = {"A": na, "B": nb, "both": both, "positive_agreement": 2 * both / max(1, na + nb)}
    res["per_label"] = per_label
    work = []
    for s in common:
        ra, rb = A[s], B[s]
        if ra["label"] != rb["label"] or ra.get("uncertain") or rb.get("uncertain") or \
                (ra["label"] == "CRITICAL" and ra.get("subtype") != rb.get("subtype")):
            st = stm[s]
            work.append({"statement_id": s, "note_id": st["note_id"], "section": st["section"], "text": st["text"],
                         "A": {k: ra.get(k) for k in ("label", "subtype", "uncertain", "comment")},
                         "B": {k: rb.get(k) for k in ("label", "subtype", "uncertain", "comment")}})
    res["n_worklist"] = len(work)
    res["n_label_disagreements"] = sum(A[s]["label"] != B[s]["label"] for s in common)
    res["n_binary_disagreements"] = sum(x != y for x, y in zip(ab, bb))
    (ANN / "agreement.json").write_text(json.dumps(res, indent=2))
    with open(ANN / "adjudication_worklist.jsonl", "w") as fh:
        for w in work:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("confusion_A_rows_B_cols", "per_label")}, indent=1))
    print(collections.Counter((w["A"]["label"], w["B"]["label"]) for w in work).most_common(12))


if __name__ == "__main__":
    main()
