"""Concrete examples of the final deck: one synthetic note through the final systems, and failure cases of the final
systems on real_dev notes (paraphrased). Writes two small committed files that the deck reads (final_deck.s_examples and
the backup s_bk_examples):

  results/final/examples/syn_example.json  one synthetic dev note (public synthetic text): every planted statement with
                                           the scenario item it was written from, its planted label and the score and
                                           decision of the final BERT and LoRA systems; `main` marks the statements of
                                           the main slide (c4, d1, d4, as in README §6.11)
  results/final/examples/dev_cases.json    failure cases of the final systems on real_dev notes: ids, section, AI-panel
                                           label, scores, ranks, the authors' paraphrase and the likely cause; no
                                           MTSamples text (publication rule D35/D36: no span of six or more words of the
                                           note; credit MTSamples.com) and never a real_test statement or id

Final systems = the registered final variant of each trained model (results/final/variant_choice.json: bert_best ->
bert_T1, lora_best -> lora), scored exactly as the final analysis scores them (consulttrace.eval.final_analysis: the
per-statement mean of the three seeds' scores; one max-F2 threshold on the real_dev statements with the dev reference
labels, configs/final_analysis.yaml labels.dev). Only synthetic dev and real_dev prediction files are opened (the
analysis' PredStore refuses real_test). The real_dev statement text (data/processed/real_statements_panel_dev.jsonl,
git-ignored) is read only to check that no paraphrase shares six consecutive words with its note.

Usage:
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_examples           # -> results/final/examples/
  PYTHONPATH=src .venv/bin/python -m consulttrace.report.final_examples --check   # recompute and compare, write nothing
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path("results/final/examples")
SYN_FILE, DEV_FILE = "syn_example.json", "dev_cases.json"
VARIANT_RECORD = Path("results/final/variant_choice.json")
SYN_STATEMENTS = Path("data/processed/synthetic_statements.jsonl")
SCENARIOS = Path("data/synthetic/v1/scenarios.jsonl")
DEV_TEXT = Path("data/processed/real_statements_panel_dev.jsonl")   # MTSamples text: git-ignored, read for the check only
FINAL = ("bert_best", "lora_best")
SYN_NOTE = "syn-neurology-00252"
SYN_MAIN = ("syn-neurology-00252#54", "syn-neurology-00252#59", "syn-neurology-00252#55")   # c4, d1, d4 (README §6.11)
MAX_SHARED = 5   # a paraphrase may share at most five consecutive words with its note
CREDIT = ("Real notes: MTSamples.com (https://www.mtsamples.com), shared for educational purposes; the statements are "
          "paraphrased by the authors, no span of six or more words of the note")
# The authors' cases, chosen among the errors that BOTH final systems make on real_dev notes outside the former blind-check
# notes: the top-ranked false alarm (an in-hospital plan, the dominant false-alarm type), a missed CRITICAL statement and a
# false alarm of the second type (OTHER). `error` is checked against the scores; `contrast`: a statement of the same note
# whose scores support the cause.
DEV_CASES = [
    {"statement_id": "mts-3859#79", "error": "false_alarm", "main": True,
     "paraphrase": "Head of bed up; start a chlorhexidine mouth rinse against ventilator pneumonia.",
     "cause": "An untimed drug start; only the ventilator context marks it in-hospital.",
     "cause_full": "An untimed 'we will start' order with a drug name, like the planted post-discharge drug starts of the "
                   "synthetic notes; only clinical knowledge (pneumonia prevention in a ventilated patient) places it in "
                   "the stay."},
    {"statement_id": "mts-3182#19", "error": "miss", "main": True,
     "paraphrase": "The tumour's microsatellite-instability result is still outstanding.",
     "cause": "A pending result in the history, not an order in the plan.",
     "cause_full": "A result still pending, stated as a fact in the history of present illness without an action verb; the "
                   "synthetic notes plant follow-up tests as orders in the plan. Where the plan restates the same test, "
                   "LoRA flags it (contrast).",
     "contrast": "mts-3182#94", "training_evidence": {"subtype": "FOLLOW_UP_TEST", "word": "pending"}},
    {"statement_id": "mts-3182#88", "error": "false_alarm", "main": False,
     "paraphrase": "Citing an online risk model: about 13% risk of relapse in five years, lowered to about 8% by "
                   "chemotherapy.",
     "cause": "Counselling that names a treatment reads like an order.",
     "cause_full": "Prognosis counselling that names a therapy and a future effect; the models react to the treatment "
                   "words, not to what the sentence does (an estimate, no order)."},
]


# ------------------------------------------------------------------------------------------------------- text checks
def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def longest_shared_span(a: str, b: str) -> int:
    """The longest run of consecutive words (lower case, punctuation ignored) that two texts share."""
    x, y = tokens(a), tokens(b)
    best, prev = 0, [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        cur = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            if x[i - 1] == y[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def paraphrase_problems(case: dict, note_texts: list[str]) -> list[str]:
    """A paraphrase or cause that repeats six or more consecutive words of any statement of its note."""
    out = []
    for field in ("paraphrase", "cause", "cause_full"):
        k = max((longest_shared_span(case.get(field, ""), t) for t in note_texts), default=0)
        if k > MAX_SHARED:
            out.append(f"{case['statement_id']}: its {field} repeats {k} consecutive words of the note")
    return out


# ------------------------------------------------------------------------------------------------------------ scoring
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def final_systems(root: Path) -> dict[str, str]:
    """{bert_best: <system>, lora_best: <system>}: the registered final variants (variant record, else the final analysis)."""
    rec = root / VARIANT_RECORD
    choice = (json.loads(rec.read_text(encoding="utf-8")).get("choices") or {}) if rec.exists() else {}
    if not choice:
        fa = root / "results" / "final" / "final_analysis.json"
        vc = (json.loads(fa.read_text(encoding="utf-8")).get("variant_choice") or {}) if fa.exists() else {}
        choice = {k: v.get("chosen") for k, v in vc.items() if v.get("chosen")}
    missing = [k for k in FINAL if not choice.get(k)]
    if missing:
        raise SystemExit(f"no registered final variant for {missing} ({VARIANT_RECORD}: final_analysis --choose-variants)")
    return {k: choice[k] for k in FINAL}


def _r(x: float) -> float:
    return round(float(x), 6)


def score(root: Path) -> dict:
    """Scores (real_dev and synthetic dev), thresholds and ranks of the final systems, read like the final analysis."""
    from consulttrace.eval import final_analysis as FA
    cfg, specs = FA.load_config(root / FA.CONFIG)
    store = FA.PredStore(root, {FA.SYN_DEV, FA.DEV})          # the test firewall: no real_test file can be opened
    labels = cfg["labels"]["dev"]
    refs, info = FA.load_reference(labels, [FA.DEV], root)
    syn = FA.SynLabels(root)
    out = {"labels": {"set": labels, "path": info["path"], "sha256": info["sha256"]}, "systems": {}}
    for role, name in final_systems(root).items():
        spec = specs[name]
        b = FA.build_system(spec, store, refs, [FA.DEV], syn, root)
        if not b.available:
            raise SystemExit(f"{name}: {b.reason}")
        srcs = [store.synthetic_source(f) for f in spec.folders]
        if None in srcs:
            raise SystemExit(f"{name}: no synthetic dev predictions")
        sc_syn = FA.mean_scores([store.rows(s, FA.SYN_DEV) for s in srcs], srcs, FA.SYN_DEV)
        sc_dev = b.scores[FA.DEV]
        order = sorted(sc_dev, key=lambda s: (-sc_dev[s], s))
        out["systems"][role] = {"system": name, "members": list(spec.folders), "thr": b.thresholds["real_dev"],
                                "threshold_real_dev": _r(b.thresholds["real_dev"]),
                                "threshold_synthetic_dev": (_r(b.thresholds["synthetic_dev"])
                                                            if b.thresholds.get("synthetic_dev") is not None else None),
                                "syn": sc_syn, "dev": sc_dev, "rank": {s: i + 1 for i, s in enumerate(order)}}
    out["ref"] = refs[FA.DEV]
    out["files"] = dict(sorted(store.files.items()))
    return out


PLAN_SECTION = re.compile(r"PLAN|RECOMMEND|IMPRESSION|ASSESSMENT")
LOOKALIKES = ("INPATIENT_PLAN", "DONE_INPATIENT", "HISTORY", "RULED_OUT")


def in_plan(section) -> bool:
    return bool(PLAN_SECTION.search(str(section or "").upper()))


def training_evidence(rows: list[dict], subtype: str, word: str) -> dict:
    """Where the synthetic training notes put a CRITICAL subtype: how many such train statements sit in a plan-type section
    (PLAN, RECOMMENDATIONS, IMPRESSION, ASSESSMENT) and how many contain `word`."""
    xs = [r for r in rows if r["split"] == "train" and r["type"] == "CRITICAL" and r.get("subtype") == subtype]
    n_plan = sum(in_plan(r["section"]) for r in xs)
    n_word = sum(word in tokens(r["text"]) for r in xs)
    return {"what": f"synthetic train CRITICAL/{subtype} statements ({SYN_STATEMENTS})", "n": len(xs),
            "in_plan_sections": n_plan, "share_in_plan_sections": _r(n_plan / len(xs)) if xs else None,
            "word": word, "with_word": n_word}


def section_evidence(rows: list[dict], sc: dict, sec: dict) -> dict:
    """Is the section a shortcut? Where the synthetic training notes put CRITICAL statements and look-alikes, and where the
    final systems' real_dev errors fall: false alarms inside plan-type sections, missed CRITICAL statements outside them."""
    train = [r for r in rows if r["split"] == "train"]
    crit = [r for r in train if r["type"] == "CRITICAL"]
    look = [r for r in train if r["type"] in LOOKALIKES]
    dev = {}
    for role, s in sc["systems"].items():
        flags = {sid: s["dev"][sid] >= s["thr"] for sid in sc["ref"]}
        c_out = [sid for sid, g in sc["ref"].items() if g["binary"] and not in_plan(sec.get(sid))]
        fp = [sid for sid, g in sc["ref"].items() if not g["binary"] and flags[sid]]
        fn = [sid for sid, g in sc["ref"].items() if g["binary"] and not flags[sid]]
        dev[role] = {"fp": len(fp), "fp_in_plan": sum(in_plan(sec.get(x)) for x in fp), "fn": len(fn),
                     "fn_outside_plan": sum(not in_plan(sec.get(x)) for x in fn),
                     "critical": sum(g["binary"] for g in sc["ref"].values()), "critical_outside_plan": len(c_out),
                     "critical_outside_plan_missed": sum(not flags[x] for x in c_out)}
    return {"plan_sections": "section name contains PLAN, RECOMMEND, IMPRESSION or ASSESSMENT",
            "train": {"critical": {"n": len(crit), "in_plan": sum(in_plan(r["section"]) for r in crit)},
                      "lookalikes": {"types": list(LOOKALIKES), "n": len(look),
                                     "in_plan": sum(in_plan(r["section"]) for r in look)}},
            "real_dev": dev}


def _decision(sysrec: dict, sid: str, split: str, truth: int) -> dict:
    v = sysrec[split][sid]
    flagged = v >= sysrec["thr"]   # the exact threshold, as in the final analysis (the files keep it rounded)
    return {"score": _r(v), "flagged": bool(flagged), "correct": bool(flagged) == bool(truth)}


# ----------------------------------------------------------------------------------------------------------- examples
def syn_example(root: Path, sc: dict, all_rows: list[dict]) -> dict:
    rows = [r for r in all_rows if r["note_id"] == SYN_NOTE]
    if not rows:
        raise SystemExit(f"{SYN_NOTE} not in {SYN_STATEMENTS}")
    scen = next((json.loads(x) for x in (root / SCENARIOS).read_text(encoding="utf-8").splitlines()
                 if SYN_NOTE in x and json.loads(x).get("scenario_id") == SYN_NOTE), {})
    items = {it["item_id"]: it for it in scen.get("items") or []}
    stmts, summary = [], {}
    for r in rows:
        if r["split"] != "dev":
            raise SystemExit(f"{r['statement_id']} is not a synthetic dev statement")
        sid, truth = r["statement_id"], int(r["binary"])
        dec = {role: _decision(s, sid, "syn", truth) for role, s in sc["systems"].items()}
        for role, x in dec.items():
            sm = summary.setdefault(role, {"n_statements": 0, "n_critical": 0, "tp": 0, "fp": 0, "fn": 0, "false_alarms": []})
            sm["n_statements"] += 1
            sm["n_critical"] += truth
            sm["tp"] += truth and x["flagged"]
            sm["fn"] += truth and not x["flagged"]
            if x["flagged"] and not truth:
                sm["fp"] += 1
                sm["false_alarms"].append({"statement_id": sid, "label": r["type"], "item_id": r.get("item_id")})
        if not (r.get("item_id") or sid in SYN_MAIN):
            continue   # the table lists the planted statements; the summary counts every statement of the note
        it = items.get(r.get("item_id")) or {}
        stmts.append({"statement_id": sid, "item_id": r.get("item_id"), "section": r["section"], "text": r["text"],
                      "label": r["type"], "subtype": r.get("subtype"), "matched_entity": r.get("matched_entity"),
                      "scenario_content": it.get("content"), "phrasing": it.get("phrasing"),
                      "main": sid in SYN_MAIN, "decisions": dec})
    stmts.sort(key=lambda x: (SYN_MAIN.index(x["statement_id"]) if x["main"] else len(SYN_MAIN),
                              str(x["item_id"]), int(x["statement_id"].split("#")[1])))
    return {"schema_version": 1,
            "what": "Model input -> output on one synthetic dev note (public synthetic text): every planted statement, the "
                    "scenario item it was written from, its planted label and the final systems' score (mean P(CRITICAL) of "
                    "the three seeds) and decision at the system's real-dev threshold",
            "generated_by": "python -m consulttrace.report.final_examples",
            "note": {"note_id": SYN_NOTE, "split": "dev", "specialty": rows[0].get("specialty"),
                     "archetype_title": scen.get("archetype_title"), "generator": rows[0].get("generator"),
                     "n_statements": len(rows)},
            "systems": {role: {k: s[k] for k in ("system", "members", "threshold_real_dev", "threshold_synthetic_dev")}
                        for role, s in sc["systems"].items()},
            "statements": stmts, "note_summary": summary,
            "sources": {"statements": str(SYN_STATEMENTS), "scenarios": str(SCENARIOS),
                        "predictions": {k: v for k, v in sc["files"].items() if k.endswith("/dev.jsonl")},
                        "thresholds": "max F2 on the real_dev statements, " + sc["labels"]["path"]}}


def dev_cases(root: Path, sc: dict, syn_rows: list[dict]) -> dict:
    from consulttrace.eval import final_analysis as FA
    meta = FA.statement_meta(root)
    ref = sc["ref"]
    text_path = root / DEV_TEXT
    texts = {}
    if text_path.exists():
        for r in _jsonl(text_path):
            texts.setdefault(r["note_id"], {})[r["statement_id"]] = r["text"]
    sec = sections(root)
    problems, cases = [], []
    for case in DEV_CASES:
        sid = case["statement_id"]
        if (meta.get(sid) or {}).get("split") != FA.DEV or sid not in ref:
            raise SystemExit(f"{sid}: not a real_dev statement (D35: never a real_test statement or id)")
        g = ref[sid]
        dec = {role: {**_decision(s, sid, "dev", g["binary"]), "rank": s["rank"][sid]} for role, s in sc["systems"].items()}
        want = case["error"]
        if want == "false_alarm" and not (g["binary"] == 0 and all(x["flagged"] for x in dec.values())):
            problems.append(f"{sid}: not a false alarm of both final systems")
        if want == "miss" and not (g["binary"] == 1 and not any(x["flagged"] for x in dec.values())):
            problems.append(f"{sid}: not missed by both final systems")
        if texts:
            problems += paraphrase_problems(case, list((texts.get(g["note_id"]) or {}).values()))
        rec = {"statement_id": sid, "note_id": g["note_id"], "section": sec.get(sid),
               "phase": FA.DEV, "error": want, "main": bool(case.get("main")), "panel_label": g["type"],
               "panel_subtype": g.get("subtype"), "panel_source": g["label_source"].split(":", 1)[-1],
               "decisions": dec, "paraphrase": case["paraphrase"], "cause": case["cause"], "cause_full": case["cause_full"]}
        if case.get("contrast"):
            c = case["contrast"]
            if (meta.get(c) or {}).get("split") != FA.DEV or c not in ref:
                raise SystemExit(f"{c}: not a real_dev statement")
            rec["contrast"] = {"statement_id": c, "section": sec.get(c),
                               "panel_label": ref[c]["type"], "panel_subtype": ref[c].get("subtype"),
                               "decisions": {role: {**_decision(s, c, "dev", ref[c]["binary"]), "rank": s["rank"][c]}
                                             for role, s in sc["systems"].items()}}
        if case.get("training_evidence"):
            rec["training_evidence"] = training_evidence(syn_rows, **case["training_evidence"])
        cases.append(rec)
    if problems:
        raise SystemExit("dev cases: " + "; ".join(problems))
    totals = {}
    for role, s in sc["systems"].items():
        t = {"n_statements": len(ref), "n_critical": 0, "tp": 0, "fp": 0, "fn": 0, "fp_by_type": {}}
        for sid, g in ref.items():
            f = s["dev"][sid] >= s["thr"]
            t["n_critical"] += g["binary"]
            t["tp"] += g["binary"] and f
            t["fn"] += g["binary"] and not f
            if f and not g["binary"]:
                t["fp"] += 1
                t["fp_by_type"][g["type"]] = t["fp_by_type"].get(g["type"], 0) + 1
        totals[role] = t
    return {"schema_version": 1,
            "what": "Failure cases of the final systems on real_dev notes: AI-panel label, scores (mean P(CRITICAL) of the "
                    "three seeds), rank among the real_dev statements, decision at the real-dev threshold, the authors' "
                    "paraphrase and the likely cause (a hypothesis from reading the dev note, not a tested cause)",
            "generated_by": "python -m consulttrace.report.final_examples",
            "phase": FA.DEV, "credit": CREDIT,
            "verbatim_check": (f"passed: no paraphrase or cause shares more than {MAX_SHARED} consecutive words with its note"
                               if texts else "not run here: the real_dev text file is not available"),
            "labels": sc["labels"],
            "systems": {role: {k: s[k] for k in ("system", "members", "threshold_real_dev")} for role, s in sc["systems"].items()},
            "dev_totals": totals, "section_evidence": section_evidence(syn_rows, sc, sec), "cases": cases,
            "sources": {"predictions": {k: v for k, v in sc["files"].items() if k.endswith("/real_dev.jsonl")}}}


def sections(root: Path) -> dict[str, str]:
    """{statement_id: section} of the real statements, from the text-free silver copy (or the git-ignored statement file)."""
    out = {}
    for p in (root / "data" / "processed" / "real_statements_silver_notext.jsonl", root / DEV_TEXT):
        if p.exists():
            for r in _jsonl(p):
                if r.get("section") is not None:
                    out.setdefault(r["statement_id"], r["section"])
    return out


# --------------------------------------------------------------------------------------------------------------- main
def build(root=None) -> dict[str, dict]:
    root = Path(root or ROOT).resolve()
    sc = score(root)
    rows = _jsonl(root / SYN_STATEMENTS)
    return {SYN_FILE: syn_example(root, sc, rows), DEV_FILE: dev_cases(root, sc, rows)}


def _stamp(obj: dict) -> dict:
    now = _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=2))).replace(microsecond=0)
    return {"schema_version": obj["schema_version"], "what": obj["what"], "created": now.isoformat(),
            **{k: v for k, v in obj.items() if k not in ("schema_version", "what")}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT), help="repository root (default: this repository)")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the files; write nothing")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    out = build(root)
    bad = []
    for name, obj in out.items():
        p = root / OUT_DIR / name
        if a.check:
            old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            old.pop("created", None)
            if old != json.loads(json.dumps(obj)):
                bad.append(name)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_stamp(obj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(p)
    if a.check:
        print("examples up to date" if not bad else f"out of date: {bad}")
        if bad:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
