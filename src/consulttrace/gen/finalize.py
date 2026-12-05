"""Merge deterministic validation and the cross-family audit into the final synthetic dataset.

Decision rules (recorded per note in `final_status` / `exclude_reasons`):
  * not passing deterministic validation (after <=3 attempts)              -> excluded ("validation")
  * audit B: an UNPLANTED statement contains a post-discharge recommendation -> REPAIRED by deleting that sentence
             from the note (<=2 per note, then re-validated with the same item sentences); more than 2 -> excluded
             ("unplanted_critical"). Deleting a sentence cannot create a wrong label, unlike relabelling it.
  * audit A: the auditor judges a planted item as the opposite binary class -> KEPT, flagged "audit_binary_disagreement"
             (decision D23: the auditor is stricter than guidelines A1/A3 and rejects implicit-timing recommendations;
             excluding these notes would delete exactly the hard positives - D11 - and amplify the cue shortcut; the
             disagreement rate is reported as a label-quality statistic and QA-DATA estimates the real error rate)
  * audit A: a planted distractor expresses another non-critical type        -> kept, type mismatch recorded
  * audit C: unplanted in-hospital orders                                     -> kept, type relabelled INPATIENT_PLAN
             (label_source = "audit"; the binary label is unchanged)
  * audit reply unparseable                                                  -> kept, flagged "audit_unparseable" (counted)
  * NO audit record for a note that should have been audited                 -> finalize aborts (--allow-missing-audit
                                                                                 keeps it, flagged "no_audit_record")
  * KB label corrections (gen/kb_corrections.py, configs/kb/corrections_v1.jsonl) are applied first, so the audit
    comparison uses the guideline-corrected labels; a correction can also exclude a note ("kb_correction:<rule>")

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.finalize --version v1
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from consulttrace.gen import kb_corrections
from consulttrace.gen.parse_validate import validate_one

ROOT = Path(__file__).resolve().parents[3]


def repair(n: dict, bad: list[dict], scenario: dict) -> dict | None:
    """Delete the flagged statements from the note text and re-validate with the original item sentences."""
    note = n["note"]
    for st in sorted(bad, key=lambda x: -x["start"]):
        s0, e0 = st["start"], st["end"]
        # also drop a list marker / leading whitespace on the same line and the trailing newline if the line is empty
        ls = note.rfind("\n", 0, s0) + 1
        prefix = note[ls:s0]
        if re.fullmatch(r"\s*(?:\d+[.)]|[-*\u2022])?\s*", prefix):
            s0 = ls
        le = note.find("\n", e0)
        le = len(note) if le < 0 else le
        if not note[e0:le].strip():
            e0 = le + 1 if le < len(note) else le
        else:
            while e0 < len(note) and note[e0] == " ":
                e0 += 1
        note = note[:s0] + note[e0:]
    items_block = "\n".join(f"{it['item_id']} | {it['item_sentence']}" for it in n["items"])
    raw = {"output": f"<items>\n{items_block}\n</items>\n<note>\n{note}\n</note>", "generator": n["generator"],
           "model_repo": n["model_repo"], "prompt_version": n["prompt_version"]}
    v = validate_one(scenario, raw)
    if v["status"] != "pass":
        return None
    v.update({k: n[k] for k in ("attempt", "n_attempts", "attempt_fail_reasons") if k in n})
    v["repaired_deleted_sentences"] = [st["text"] for st in bad]
    return v


def remap(parsed: dict, old_idx2text: dict, n: dict) -> dict:
    text2new = {}
    for s in n["statements"]:
        text2new.setdefault(s["text"], s["idx"])
    conv = lambda i: text2new.get(old_idx2text.get(i, None))  # noqa: E731
    return {"A": {str(conv(int(k))): v for k, v in parsed["A"].items() if str(k).isdigit() and conv(int(k)) is not None},
            "B": [], "C": [conv(i) for i in parsed["C"] if conv(i) is not None]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--allow-missing-audit", action="store_true", help="keep passing notes without an audit record (flagged)")
    a = ap.parse_args()
    d = ROOT / "data" / "synthetic" / a.version
    notes = [json.loads(l) for l in open(d / "notes_validated.jsonl")]
    audits = {}
    for p in sorted((d / "audit").glob("*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            audits[r["note_id"]] = r
    scen = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(d / "scenarios.jsonl")}
    for n in notes:
        if n["note_id"] in audits:
            audits[n["note_id"]]["_old_idx2text"] = {s["idx"]: s["text"] for s in n["statements"]}
    corr = kb_corrections.load()
    stats = collections.Counter()
    missing_audit: list[str] = []
    out = []
    for n in notes:
        n = dict(n)
        reasons, flags = [], []
        excl = None
        if n["status"] == "pass":
            excl, k = kb_corrections.apply(n, scen[n["note_id"]]["archetype_id"], corr)
            stats["kb_relabelled_statements"] += k
            stats["kb_relabelled_notes"] += bool(k)
        if n["status"] != "pass":
            reasons.append("validation")
        elif excl:
            reasons.append(excl)
        else:
            au = audits.get(n["note_id"])
            parsed = au and au.get("parsed")
            if au is None:
                missing_audit.append(n["note_id"])
                flags.append("no_audit_record")
            elif not parsed:
                flags.append("audit_unparseable")
                stats[f"audit_unparseable:{au.get('auditor', '?')}"] += 1
            else:
                idx2st = {s["idx"]: s for s in n["statements"]}
                planted = {s["idx"] for s in n["statements"] if s.get("item_id")}
                unpl_crit = [i for i in parsed["B"] if i in idx2st and i not in planted]
                if len(unpl_crit) > 2:
                    reasons.append("unplanted_critical")
                    n["audit_unplanted_critical"] = unpl_crit
                elif unpl_crit:
                    repaired = repair(n, [idx2st[i] for i in unpl_crit], scen[n["note_id"]])
                    if repaired is None:
                        reasons.append("repair_failed")
                    else:
                        n = repaired
                        kb_corrections.apply(n, scen[n["note_id"]]["archetype_id"], corr)
                        idx2st = {s["idx"]: s for s in n["statements"]}
                        stats["repaired_notes"] += 1
                        stats["deleted_sentences"] += len(unpl_crit)
                        # map audit indices of the remaining statements by text (indices shift after deletion)
                        parsed = remap(parsed, au["_old_idx2text"], n)
                for k, v in parsed["A"].items():
                    try:
                        i = int(k)
                    except ValueError:
                        continue
                    st = idx2st.get(i)
                    if st is None or not st.get("item_id"):
                        continue
                    stats["audit_planted_items_judged"] += 1
                    stats[f"audit_planted_items_judged:{'critical' if st['binary'] else 'noncritical'}"] += 1
                    if v.strip().lower() == "ok":
                        continue
                    judged = v.strip().upper().replace(" ", "_")
                    judged_crit = judged.startswith("CRITICAL")
                    if judged_crit != bool(st["binary"]):
                        flags.append("audit_binary_disagreement")
                        stats["audit_binary_disagreement_items"] += 1
                        stats[f"audit_binary_disagreement_items:{'critical' if st['binary'] else 'noncritical'}"] += 1
                        n.setdefault("audit_item_flips", []).append({"idx": i, "intended": st["type"], "judged": judged,
                                                                     "kb_correction": st.get("label_source") == "kb_correction_v1"})
                    else:
                        flags.append("distractor_type_mismatch")
                        n.setdefault("audit_type_mismatch", []).append({"idx": i, "intended": st["type"], "judged": judged})
                for i in parsed["C"]:
                    st = idx2st.get(i)
                    if st is not None and not st.get("item_id") and not st["binary"]:
                        st["type"] = "INPATIENT_PLAN"
                        st["label_source"] = "audit"
                        stats["relabelled_inpatient_plan"] += 1
        n["exclude_reasons"] = sorted(set(reasons))
        n["flags"] = sorted(set(flags))
        n["final_status"] = "keep" if not reasons else "exclude"
        stats[n["final_status"]] += 1
        for r in set(reasons):
            stats[f"excluded:{r}"] += 1
        for f in set(flags):
            stats[f"flag:{f}"] += 1
        out.append(n)
    if missing_audit and not a.allow_missing_audit:
        raise SystemExit(f"{len(missing_audit)} passing notes have no audit record (e.g. {missing_audit[:5]}); "
                         "re-run the audit or pass --allow-missing-audit")
    stats["no_audit_record"] = len(missing_audit)
    with open(d / "notes_final.jsonl", "w", encoding="utf-8") as fh:
        for n in out:
            fh.write(json.dumps(n, ensure_ascii=False) + "\n")
    by = collections.defaultdict(collections.Counter)
    for n in out:
        by[n["generator"]][n["final_status"]] += 1
    summary = {"overall": dict(stats), "by_generator": {g: dict(c) for g, c in by.items()}}
    (d / "finalize_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
