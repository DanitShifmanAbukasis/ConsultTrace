"""Agreement statistics of the AI judge panel for one finalized phase.

Inputs (text-free): <phase dir>/final/labels.jsonl, labels_r0maj.jsonl and votes.jsonl (consulttrace.panel.aggregate),
and the reference labels: for syn the dataset labels (labels by construction, data/processed/synthetic_statements.jsonl),
for dev / test the silver labels (data/real/labels/real80_silver.jsonl, the earlier LLM annotation).
Outputs: <phase dir>/final/stats.json and stats.md. Both are text-free (statement ids and labels, never note text), so
they can be published for the real phases too.

Reported
  round 0        Fleiss' kappa (6 labels; CRITICAL vs not) over the five judges; share of unanimous statements;
                 pairwise Cohen's kappa of the ten judge pairs; label and confidence counts per judge
  vs final       each judge's round-0 label vs the panel's final label (agreement, Cohen's kappa)
  resolution     statements resolved per round, by source; fallback counts (majority, tie-break, precedence used)
  deliberation   label changes per judge and round (from -> to; changes to the final label); statements whose final
                 label is not the round-0 majority label ("changed by deliberation"), split into the round-0 minority
                 view winning and a label no judge gave in round 0
  vs reference   final labels, round-0 majority labels and every judge's round-0 labels vs the reference: CRITICAL
                 recall / precision / F1 / F2 (reference = truth), Cohen's kappa (6 labels; binary), accuracy, the
                 confusion matrix (rows reference, columns panel) and subtype agreement; for syn also per selection
                 group of the sample (share-1 core vs stratified extra) and for unanimous vs deliberated statements

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.panel.stats --phase syn|dev|test
"""
from __future__ import annotations

import argparse
import collections
import itertools
import sys

from consulttrace.panel.common import (JUDGES, LABELS, MAX_ROUNDS, PROTOCOL_VERSION, ROOT, SRC_TIEBREAK, Phase,
                                       PanelError, check_freeze_unchanged, decide, iter_jsonl, json_bytes,
                                       now, parse_show, read_json, read_jsonl, read_key, sha256_file)

BIN = ("CRITICAL", "NOT")


# ----------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------
def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa of two raters; None if undefined (no items, or chance agreement 1)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def fleiss_kappa(items: list[list[str]]) -> float | None:
    """Fleiss' kappa: every item rated by the same number (>= 2) of raters; None if undefined."""
    if not items:
        return None
    m = len(items[0])
    if m < 2 or any(len(x) != m for x in items):
        raise ValueError("Fleiss' kappa needs the same number (>= 2) of ratings per item")
    n_items = len(items)
    cats = collections.Counter(c for x in items for c in x)
    p_bar = sum(sum(k * (k - 1) for k in collections.Counter(x).values()) / (m * (m - 1)) for x in items) / n_items
    pe = sum((v / (n_items * m)) ** 2 for v in cats.values())
    return None if pe >= 1 else (p_bar - pe) / (1 - pe)


def binary(label: str) -> str:
    return "CRITICAL" if label == "CRITICAL" else "NOT"


def _ratio(k: int, n: int) -> float | None:
    return k / n if n else None


def prf(ref: list[str], pred: list[str]) -> dict:
    """CRITICAL vs not, `ref` taken as the truth."""
    tp = sum(r == p == "CRITICAL" for r, p in zip(ref, pred))
    fp = sum(r != "CRITICAL" and p == "CRITICAL" for r, p in zip(ref, pred))
    fn = sum(r == "CRITICAL" and p != "CRITICAL" for r, p in zip(ref, pred))
    prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)

    def f(beta: float) -> float | None:
        if prec is None or rec is None:
            return None
        return (1 + beta * beta) * prec * rec / (beta * beta * prec + rec) if prec + rec else 0.0
    return {"reference_critical": tp + fn, "panel_critical": tp + fp, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f(1), "f2": f(2)}


def compare(ref: dict[str, tuple], pred: dict[str, tuple], ids: list[str]) -> dict:
    """Panel (`pred`) vs reference (`ref`) labels on `ids`; labels are (label, subtype)."""
    a = [ref[i][0] for i in ids]
    b = [pred[i][0] for i in ids]
    ab, bb = [binary(x) for x in a], [binary(x) for x in b]
    pos = {lab: k for k, lab in enumerate(LABELS)}
    mx = [[0] * len(LABELS) for _ in LABELS]
    for x, y in zip(a, b):
        mx[pos[x]][pos[y]] += 1
    both = [i for i in ids if ref[i][0] == pred[i][0] == "CRITICAL"]
    same = sum(ref[i][1] == pred[i][1] for i in both)
    return {"n": len(ids), "accuracy_6way": _ratio(sum(x == y for x, y in zip(a, b)), len(ids)),
            "kappa_6way": cohen_kappa(a, b), "accuracy_binary": _ratio(sum(x == y for x, y in zip(ab, bb)), len(ids)),
            "kappa_binary": cohen_kappa(ab, bb), "critical": prf(a, b),
            "subtype_agreement_both_critical": {"n": len(both), "same": same, "rate": _ratio(same, len(both))},
            "confusion": {"rows": "reference", "cols": "panel", "labels": list(LABELS), "matrix": mx}}


# ----------------------------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------------------------
def load_reference(phase: Phase, ids: set[str]) -> tuple[str, dict[str, tuple]]:
    """('dataset' | 'silver', {statement id: (label, subtype)}) for the given ids."""
    ref = {}
    if phase.name == "syn":
        name = "dataset"
        for r in iter_jsonl(phase.path("syn_statements")):
            if r["statement_id"] in ids:
                ref[r["statement_id"]] = ("CRITICAL", r.get("subtype")) if r["binary"] else (r["type"], None)
    else:
        name = "silver"
        for r in iter_jsonl(phase.path("silver")):
            if r["statement_id"] in ids:
                ref[r["statement_id"]] = (r["label"], r.get("subtype") if r["label"] == "CRITICAL" else None)
    missing = ids - set(ref)
    if missing:
        raise PanelError(f"{len(missing)} statements have no {name} label, e.g. {sorted(missing)[:3]}")
    return name, ref


def load_final(phase: Phase) -> tuple[list[dict], list[dict], list[dict]]:
    fd = phase.final_dir
    files = [fd / "labels.jsonl", fd / "labels_r0maj.jsonl", fd / "votes.jsonl"]
    if not all(f.exists() for f in files):
        raise PanelError(f"{phase.rel(fd)}: no final labels yet (python -m consulttrace.panel.aggregate --phase "
                         f"{phase.name} --round R)")
    return tuple(read_jsonl(f) for f in files)


# ----------------------------------------------------------------------------------------------------------------
# panel statistics
# ----------------------------------------------------------------------------------------------------------------
def compute(phase: Phase) -> dict:
    key = read_key(phase)
    check_freeze_unchanged(phase, key)
    rows, r0rows, vrows = load_final(phase)
    order = [r["statement_id"] for r in rows]
    final = {r["statement_id"]: (r["label"], r["subtype"]) for r in rows}
    r0maj = {r["statement_id"]: (r["label"], r["subtype"]) for r in r0rows}
    votes: dict[int, dict[str, dict[str, dict]]] = collections.defaultdict(lambda: collections.defaultdict(dict))
    for v in vrows:
        votes[v["round"]][v["statement_id"]][v["judge"]] = v
    n = len(order)
    v0 = votes[0]

    # round 0
    items6 = [[v0[sid][j]["label"] for j in JUDGES] for sid in order]
    items2 = [[binary(x) for x in it] for it in items6]
    unan6 = sum(len(set(it)) == 1 for it in items6)
    unan2 = sum(len(set(it)) == 1 for it in items2)
    round0 = {"n": n, "fleiss_kappa_6way": fleiss_kappa(items6), "fleiss_kappa_binary": fleiss_kappa(items2),
              "unanimous_6way": {"n": unan6, "rate": _ratio(unan6, n)},
              "unanimous_binary": {"n": unan2, "rate": _ratio(unan2, n)},
              "binary_disputes": n - unan2,
              "label_counts": {j: {lab: sum(v0[s][j]["label"] == lab for s in order) for lab in LABELS} for j in JUDGES},
              "confidence_counts": {j: dict(sorted(collections.Counter(v0[s][j]["confidence"] for s in order).items()))
                                    for j in JUDGES}}
    lab0 = {j: [v0[s][j]["label"] for s in order] for j in JUDGES}
    pairs = []
    for a, b in itertools.combinations(JUDGES, 2):
        pairs.append({"a": a, "b": b, "agreement_6way": _ratio(sum(x == y for x, y in zip(lab0[a], lab0[b])), n),
                      "kappa_6way": cohen_kappa(lab0[a], lab0[b]),
                      "kappa_binary": cohen_kappa([binary(x) for x in lab0[a]], [binary(x) for x in lab0[b]])})
    vals = lambda k: [p[k] for p in pairs if p[k] is not None]  # noqa: E731
    pairwise = {"pairs": pairs, "mean_kappa_6way": _ratio(sum(vals("kappa_6way")), len(vals("kappa_6way"))),
                "mean_kappa_binary": _ratio(sum(vals("kappa_binary")), len(vals("kappa_binary")))}
    fin = [final[s][0] for s in order]
    vs_final = {j: {"agreement_6way": _ratio(sum(x == y for x, y in zip(lab0[j], fin)), n),
                    "kappa_6way": cohen_kappa(lab0[j], fin),
                    "agreement_binary": _ratio(sum(binary(x) == binary(y) for x, y in zip(lab0[j], fin)), n),
                    "kappa_binary": cohen_kappa([binary(x) for x in lab0[j]], [binary(x) for x in fin])}
                for j in JUDGES}

    # resolution and fallback
    by_source = dict(sorted(collections.Counter(r["source"] for r in rows).items()))
    per_round = {str(r): sum(1 for x in rows if x["rounds"] == r and not x["source"].startswith(("panel:majority",)))
                 for r in range(MAX_ROUNDS + 1)}
    tiebreak = [r for r in rows if r["source"] == SRC_TIEBREAK]
    prec_used = sum(decide([parse_show(r["votes_final"][j]) for j in JUDGES]).precedence_used for r in tiebreak)
    resolution = {"by_source": by_source, "resolved_by_consensus_per_round": per_round,
                  "fallback": {"majority": by_source.get("panel:majority", 0), "majority_tiebreak": len(tiebreak),
                               "tiebreak_precedence_used": prec_used},
                  "rounds_run": max(votes) if votes else 0,
                  "disputed_after_round0": n - unan6}

    # label changes per judge
    per_judge = {}
    per_round_changes = {}
    for j in JUDGES:
        trans, answers, changes, sub_only, to_final = collections.Counter(), 0, 0, 0, 0
        for r in sorted(k for k in votes if k > 0):
            for sid, by_j in votes[r].items():
                cur, prev = by_j[j], votes[r - 1][sid][j]
                answers += 1
                if cur["label"] != prev["label"]:
                    changes += 1
                    trans[f"{prev['label']} -> {cur['label']}"] += 1
                    to_final += cur["label"] == final[sid][0]
                elif cur["subtype"] != prev["subtype"]:
                    sub_only += 1
        per_judge[j] = {"deliberation_answers": answers, "label_changes": changes, "subtype_only_changes": sub_only,
                        "changes_to_final_label": to_final, "transitions": dict(trans.most_common())}
    for r in sorted(k for k in votes if k > 0):
        ans = [(by_j[j], votes[r - 1][sid][j]) for sid, by_j in votes[r].items() for j in JUDGES]
        per_round_changes[str(r)] = {"statements": len(votes[r]), "answers": len(ans),
                                     "label_changes": sum(c["label"] != p["label"] for c, p in ans)}
    changed = [r for r in rows if r["changed_by_deliberation"]]
    effect = []
    for r in changed:
        c0 = collections.Counter(parse_show(x)[0] for x in r["votes_r0"].values())
        effect.append({"statement_id": r["statement_id"], "r0_votes": dict(c0.most_common()),
                       "r0_majority": r0maj[r["statement_id"]][0], "final": r["label"], "source": r["source"],
                       "rounds": r["rounds"], "final_label_r0_votes": c0.get(r["label"], 0),
                       "binary_changed": binary(r["label"]) != binary(r0maj[r["statement_id"]][0])})
    deliberation = {"per_judge": per_judge, "per_round": per_round_changes,
                    "changed_by_deliberation": len(changed),
                    "minority_view_won": sum(e["final_label_r0_votes"] > 0 for e in effect),
                    "label_absent_in_round0": sum(e["final_label_r0_votes"] == 0 for e in effect),
                    "binary_changed": sum(e["binary_changed"] for e in effect), "statements": effect}

    # reference labels
    ref_name, ref = load_reference(phase, set(order))
    judge_r0 = {j: {s: (v0[s][j]["label"], v0[s][j]["subtype"]) for s in order} for j in JUDGES}
    unanimous_ids = [r["statement_id"] for r in rows if r["unanimous_r0"]]
    deliberated_ids = [r["statement_id"] for r in rows if not r["unanimous_r0"]]
    reference = {"name": ref_name,
                 "note": ("dataset labels = labels by construction of the synthetic notes" if ref_name == "dataset" else
                          "silver = the earlier LLM annotation (two runs of one model + adjudication); not a gold standard"),
                 "final": compare(ref, final, order), "r0_majority": compare(ref, r0maj, order),
                 "judges_round0": {j: compare(ref, judge_r0[j], order) for j in JUDGES},
                 "final_on_unanimous_r0": compare(ref, final, unanimous_ids),
                 "final_on_deliberated": compare(ref, final, deliberated_ids),
                 "r0_majority_on_deliberated": compare(ref, r0maj, deliberated_ids)}
    if phase.name == "syn" and phase.path("syn_sample").exists():
        sample = read_json(phase.path("syn_sample"))
        group = {x["note_id"]: x["chosen_by"] for x in sample.get("notes", []) if "chosen_by" in x}
        if group:
            reference["final_by_selection"] = {g: compare(ref, final, [s for s in order if group.get(s.rpartition("#")[0]) == g])
                                               for g in sorted(set(group.values()))}
    return {"what": f"ConsultTrace AI judge panel: agreement statistics of phase {phase.name} (text-free)",
            "protocol": PROTOCOL_VERSION, "phase": phase.name, "created_at": now(),
            "inputs": {phase.rel(f): sha256_file(f) for f in (phase.final_dir / "labels.jsonl",
                                                               phase.final_dir / "labels_r0maj.jsonl",
                                                               phase.final_dir / "votes.jsonl",
                                                               phase.path("syn_statements" if phase.name == "syn"
                                                                          else "silver"))},
            "n_statements": n, "n_notes": len({s.rpartition("#")[0] for s in order}),
            "round0": round0, "pairwise_round0": pairwise, "judges_vs_final": vs_final, "resolution": resolution,
            "deliberation": deliberation, "reference": reference}


# ----------------------------------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------------------------------
def f3(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def _cmp_row(name: str, c: dict) -> list:
    k = c["critical"]
    return [name, c["n"], f3(k["recall"]), f3(k["precision"]), f3(k["f1"]), f3(k["f2"]), f3(c["kappa_binary"]),
            f3(c["kappa_6way"]), pct(c["accuracy_6way"]), f"{k['reference_critical']} / {k['panel_critical']}"]


CMP_HEAD = ["labels", "n", "CRITICAL recall", "precision", "F1", "F2", "κ binary", "κ 6-way", "accuracy 6-way",
            "CRITICAL ref / panel"]


def render_md(s: dict) -> str:
    r0, res, dl, ref = s["round0"], s["resolution"], s["deliberation"], s["reference"]
    L = [f"# AI judge panel — statistics of phase `{s['phase']}`", "",
         f"{s['n_statements']:,} statements of {s['n_notes']} notes; protocol `{s['protocol']}`; built {s['created_at']} by "
         "`python -m consulttrace.panel.stats`. Text-free: statement ids and labels only. Definitions: "
         "docs/panel_protocol.md.", "", "## Round 0 (independent, blind)", "",
         f"* Fleiss' κ over the five judges: **{f3(r0['fleiss_kappa_6way'])}** (6 labels), "
         f"**{f3(r0['fleiss_kappa_binary'])}** (CRITICAL vs not).",
         f"* Unanimous: {r0['unanimous_6way']['n']:,} statements ({pct(r0['unanimous_6way']['rate'])}) on the 6-way "
         f"label, {r0['unanimous_binary']['n']:,} ({pct(r0['unanimous_binary']['rate'])}) on CRITICAL vs not; "
         f"{r0['binary_disputes']} binary disputes.",
         f"* Mean pairwise Cohen's κ: {f3(s['pairwise_round0']['mean_kappa_6way'])} (6-way), "
         f"{f3(s['pairwise_round0']['mean_kappa_binary'])} (binary).", ""]
    L += _table(["judge"] + list(LABELS) + ["confidence high / medium / low"],
                [[j] + [r0["label_counts"][j][lab] for lab in LABELS] +
                 [" / ".join(str(r0["confidence_counts"][j].get(c, 0)) for c in ("high", "medium", "low"))] for j in JUDGES])
    L += ["", "Pairwise Cohen's κ in round 0:", ""]
    L += _table(["judge A", "judge B", "agreement 6-way", "κ 6-way", "κ binary"],
                [[p["a"], p["b"], pct(p["agreement_6way"]), f3(p["kappa_6way"]), f3(p["kappa_binary"])]
                 for p in s["pairwise_round0"]["pairs"]])
    L += ["", "Each judge's round-0 label vs the panel's final label:", ""]
    L += _table(["judge", "agreement 6-way", "κ 6-way", "agreement binary", "κ binary"],
                [[j, pct(v["agreement_6way"]), f3(v["kappa_6way"]), pct(v["agreement_binary"]), f3(v["kappa_binary"])]
                 for j, v in s["judges_vs_final"].items()])
    L += ["", "## Resolution", "", f"Disputed after round 0: {res['disputed_after_round0']:,}; deliberation rounds run: "
          f"{res['rounds_run']}.", ""]
    L += _table(["source", "statements"], [[k, v] for k, v in res["by_source"].items()])
    fb = res["fallback"]
    L += ["", f"Fallback after round {MAX_ROUNDS}: majority {fb['majority']}, majority with tie-break {fb['majority_tiebreak']} "
          f"(the precedence had to choose between equally frequent labels in {fb['tiebreak_precedence_used']}).", "",
          "## Deliberation", ""]
    L += _table(["round", "disputed statements", "answers", "label changes"],
                [[r, v["statements"], v["answers"], v["label_changes"]] for r, v in dl["per_round"].items()])
    L += ["", "Label changes per judge (all deliberation rounds):", ""]
    L += _table(["judge", "answers", "label changes", "to the final label", "subtype-only changes", "from -> to"],
                [[j, v["deliberation_answers"], v["label_changes"], v["changes_to_final_label"], v["subtype_only_changes"],
                  "; ".join(f"{k} ({n})" for k, n in v["transitions"].items()) or "–"] for j, v in dl["per_judge"].items()])
    L += ["", f"Final label differs from the round-0 majority label: **{dl['changed_by_deliberation']}** statements "
          f"(round-0 minority view won: {dl['minority_view_won']}; a label no judge gave in round 0: "
          f"{dl['label_absent_in_round0']}; binary class changed: {dl['binary_changed']}).", ""]
    if dl["statements"]:
        L += _table(["statement", "round-0 votes", "round-0 majority", "final", "source", "binary changed"],
                    [[e["statement_id"], ", ".join(f"{k} {v}" for k, v in e["r0_votes"].items()), e["r0_majority"],
                      e["final"], e["source"], "yes" if e["binary_changed"] else "no"] for e in dl["statements"]])
        L.append("")
    L += [f"## Agreement with the {ref['name']} labels", "", f"Reference = {ref['note']}; CRITICAL recall and precision "
          "take the reference as the truth.", ""]
    rows = [_cmp_row("panel final", ref["final"]), _cmp_row("round-0 majority", ref["r0_majority"])]
    rows += [_cmp_row(f"judge {j} (round 0)", c) for j, c in ref["judges_round0"].items()]
    rows += [_cmp_row("final, unanimous in round 0", ref["final_on_unanimous_r0"]),
             _cmp_row("final, deliberated", ref["final_on_deliberated"]),
             _cmp_row("round-0 majority, deliberated", ref["r0_majority_on_deliberated"])]
    rows += [_cmp_row(f"final, {g}", c) for g, c in ref.get("final_by_selection", {}).items()]
    L += _table(CMP_HEAD, rows)
    for name in ("final", "r0_majority"):
        c = ref[name]["confusion"]
        L += ["", f"Confusion matrix, {'panel final' if name == 'final' else 'round-0 majority'} (rows: {ref['name']}, "
              "columns: panel):", ""]
        L += _table([f"{ref['name']} \\ panel"] + c["labels"], [[lab] + row for lab, row in zip(c["labels"], c["matrix"])])
        sa = ref[name]["subtype_agreement_both_critical"]
        L += ["", f"Subtype agreement where both say CRITICAL: {sa['same']} of {sa['n']} ({pct(sa['rate'])})."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["syn", "dev", "test"])
    ap.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        phase = Phase(a.phase, a.root)
        s = compute(phase)
    except PanelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    fd = phase.final_dir
    (fd / "stats.json").write_bytes(json_bytes(s))
    (fd / "stats.md").write_text(render_md(s), encoding="utf-8")
    r0, ref = s["round0"], s["reference"]
    print(f"phase {phase.name}: {s['n_statements']:,} statements; round 0 Fleiss κ {f3(r0['fleiss_kappa_6way'])} (6-way), "
          f"{f3(r0['fleiss_kappa_binary'])} (binary); unanimous {pct(r0['unanimous_6way']['rate'])}; changed by "
          f"deliberation {s['deliberation']['changed_by_deliberation']}")
    c = ref["final"]
    print(f"final vs {ref['name']}: CRITICAL recall {f3(c['critical']['recall'])}, precision "
          f"{f3(c['critical']['precision'])}, F1 {f3(c['critical']['f1'])}; κ binary {f3(c['kappa_binary'])}, κ 6-way "
          f"{f3(c['kappa_6way'])}")
    print(f"wrote {phase.rel(fd / 'stats.json')} and {phase.rel(fd / 'stats.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
