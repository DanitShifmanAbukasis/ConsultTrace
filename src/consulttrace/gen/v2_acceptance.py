"""Pre-specified acceptance check of synthetic data v2 (research protocol v2.1 §8.4; configs/primary_comparisons.yaml,
final_analysis_amendment_2.data_v2). The same code computes every number for v1 and for v2.

Data
  synthetic   kept notes (notes_final.jsonl, final_status "keep") of the core train + dev splits (--splits), with the
              statements and labels the models train on (KB corrections and audit retypes applied).
  real        real_dev notes and the unlabelled MTSamples consult pool (consult-like notes outside the 80 annotated
              ones, the EDA's "real pool"). real_test is never read: the 80 ids come from the text-free metadata file
              and a line of real80*.jsonl or of the label file is JSON-parsed only when its note id is a real_dev id.

Criteria (all must pass; thresholds registered 2026-12-17 ≈ 10:59, amendment 2)
  C1 explicit post-discharge cue on CRITICAL <= 15%        share of CRITICAL statements (binary 1) whose text matches
                                                           eda.textfeat.cue_flags "after discharge" or "outpatient"
  C2 in-hospital cue on INPATIENT_PLAN <= 20%              share of INPATIENT_PLAN statements (planted or retyped by the
                                                           audit) matching "while inpatient", "prior to discharge" or
                                                           "tomorrow / tonight" (the EDA's cue families, EDA 6)
  C3 planted INPATIENT_PLAN per CRITICAL >= 1.2            planted INPATIENT_PLAN statements / CRITICAL statements
  C4 median note length >= 450 words                       words = whitespace tokens of the note (as in the EDA)
  C5 plan-section C2ST AUC lower than v1's by >= 0.02      statements in a plan section (eda.textfeat.is_plan_section, the
                                                           EDA's plan statements); real = real_dev + pool plan statements;
                                                           TF-IDF (1-2 grams) + logistic regression (eda.realism._tfidf_lr);
                                                           balanced classes with the same counts for v1 and v2 (equal notes
                                                           per version, then n = min(real, v1, v2) statements per class);
                                                           5-fold StratifiedGroupKFold by note; pooled out-of-fold AUC;
                                                           mean over 5 seeded repetitions (c2st_compare)
  C6 audit disagreement on planted CRITICAL <= 7.7%        planted statements with label CRITICAL (KB-corrected included)
                                                           that the cross-family auditor judged non-critical, over those it
                                                           judged; notes that passed validation and were not excluded by a
                                                           KB rule, audit indices of repaired notes re-mapped by text
                                                           (exactly the EDA recount / gen/finalize.py rule)
Descriptive extras (never part of the decision): the same values on all splits (EDA definitions, for the sanity check
against the midterm EDA), planted-only cue rates, note-level C2ST, real_dev silver-label values, and for v2 the share of
notes that copy >= 8 / 12 consecutive words from their own style exemplars.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.v2_acceptance                      # v1 vs v2 -> data/synthetic/v2/
    PYTHONPATH=src .venv/bin/python -m consulttrace.gen.v2_acceptance --label pilot        # -> acceptance_pilot.json/.md
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import statistics
from pathlib import Path

import numpy as np

from consulttrace.eda import textfeat as tf
from consulttrace.gen import prompts

ROOT = Path(__file__).resolve().parents[3]
SYN = ROOT / "data" / "synthetic"
REAL_STATEMENTS = ROOT / "data" / "real" / "real80_statements.jsonl"
SILVER = ROOT / "data" / "real" / "labels" / "real80_silver.jsonl"
POST_CUES = ("after discharge", "outpatient")
INPATIENT_CUES = ("while inpatient", "prior to discharge", "tomorrow / tonight")
THRESHOLDS = {"C1": 0.15, "C2": 0.20, "C3": 1.2, "C4": 450, "C5": 0.02, "C6": 0.077}
CRITERIA = {
    "C1": "explicit post-discharge cue rate on CRITICAL <= 15%",
    "C2": "in-hospital cue rate on INPATIENT_PLAN <= 20%",
    "C3": "planted INPATIENT_PLAN per CRITICAL >= 1.2",
    "C4": "median note length >= 450 words",
    "C5": "plan-section C2ST AUC lower for v2 than for v1 by >= 0.02",
    "C6": "cross-family audit disagreement on planted CRITICAL <= 7.7%",
}
DEFINITIONS = [
    "Synthetic notes: kept notes (notes_final.jsonl, final_status keep) of the splits listed above, with their final labels "
    "(KB corrections and audit retypes applied); v1 and v2 through the same functions.",
    "C1: CRITICAL statements (binary 1) whose text matches eda.textfeat.cue_flags 'after discharge' or 'outpatient'.",
    "C2: INPATIENT_PLAN statements (planted or retyped by the audit) matching 'while inpatient', 'prior to discharge' or "
    "'tomorrow / tonight'.",
    "C3: planted INPATIENT_PLAN statements / CRITICAL statements (the real reference column shows all INPATIENT_PLAN per "
    "CRITICAL on real_dev, silver labels).",
    "C4: median number of whitespace-separated words per note (real: real_dev and the unlabelled pool).",
    "C5: statements in a plan section (eda.textfeat.is_plan_section); real = real_dev + unlabelled-pool plan statements; "
    "per repetition (seeds 0-4) both versions use the same number of notes (the smaller version's) and the same number "
    "of statements per class n = min(real, v1, v2); TF-IDF (1-2 grams) + logistic regression (eda.realism._tfidf_lr); "
    "5-fold StratifiedGroupKFold by note; pooled out-of-fold AUC; mean of the 5 repetitions. At full size n = all real "
    "plan statements, so a pilot (fewer v2 notes) compares v1 and v2 at the pilot's size.",
    "C6: planted statements labelled CRITICAL (KB-corrected included) that the cross-family auditor judged non-critical, "
    "over those it judged, in notes that passed validation and were not excluded by a KB rule (EDA recount = "
    "gen/finalize.py rule; audit indices of repaired notes re-mapped by text). Threshold 7.7% = v1, all splits.",
    "Real reference: real_dev notes (ids from data/processed/real80_notes_meta.jsonl; other lines skipped by id before "
    "parsing) and the unlabelled pool (consult-like MTSamples notes outside the 80 annotated ones); never real_test.",
]
_STMT_NOTE = re.compile(r'^\{"statement_id": "([^"#]+)#')


def _read(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def _sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


# ---- statement-level metrics (identical for synthetic and real statements) ------------------------------------------
def post_cue(text: str) -> bool:
    f = tf.cue_flags(text)
    return any(f[k] for k in POST_CUES)


def inpatient_cue(text: str) -> bool:
    f = tf.cue_flags(text)
    return any(f[k] for k in INPATIENT_CUES)


def _rate(flags: list[bool]) -> dict:
    return {"rate": (sum(flags) / len(flags)) if flags else None, "k": int(sum(flags)), "n": len(flags)}


def label_metrics(statements: list[dict]) -> dict:
    """C1-C3 on statement dicts with text, binary, type and (synthetic) item_id."""
    crit = [s for s in statements if int(s["binary"]) == 1]
    ip = [s for s in statements if s["type"] == "INPATIENT_PLAN"]
    planted_ip = [s for s in ip if s.get("item_id")]
    return {
        "post_discharge_cue_on_critical": _rate([post_cue(s["text"]) for s in crit]),
        "inpatient_cue_on_inpatient_plan": _rate([inpatient_cue(s["text"]) for s in ip]),
        "planted_inpatient_plan_per_critical": {"value": len(planted_ip) / len(crit) if crit else None,
                                                "planted_inpatient_plan": len(planted_ip), "critical": len(crit)},
        "inpatient_plan_per_critical_all": {"value": len(ip) / len(crit) if crit else None, "inpatient_plan": len(ip),
                                            "critical": len(crit)},
        "inpatient_cue_on_planted_inpatient_plan": _rate([inpatient_cue(s["text"]) for s in planted_ip]),
        "post_discharge_cue_on_planted_critical": _rate([post_cue(s["text"]) for s in crit if s.get("item_id")]),
        "n_statements": len(statements),
        "critical_share": len(crit) / len(statements) if statements else None,
    }


def length_stats(words: list[int]) -> dict:
    if not words:
        return {"median": None, "n": 0}
    return {"median": float(statistics.median(words)), "q1": float(np.percentile(words, 25)),
            "q3": float(np.percentile(words, 75)), "n": len(words)}


# ---- C2ST ---------------------------------------------------------------------------------------------------------
def c2st_compare(real: list[tuple[str, str]], versions: dict[str, list[tuple[str, str]]], repeats: int = 5,
                 model_fn=None) -> dict[str, dict]:
    """The same C2ST for every version. real / versions[v]: (note id, text). Per repetition r: every version contributes
    the same number of notes (the smallest version's; larger ones subsampled by note, seed (r, 7)) and the same number
    of statements per class n_r = min(real, every version's statements); real and synthetic statements are then drawn
    with seed r (the real draw first, so all versions see the same real statements); grouped 5-fold CV (seed r); pooled
    out-of-fold AUC; mean over repetitions. With one version and enough notes this is the plain balanced C2ST."""
    from consulttrace.eda.realism import _tfidf_lr, c2st

    model_fn = model_fn or _tfidf_lr
    groups = {v: sorted({g for g, _ in s}) for v, s in versions.items()}
    n_notes = min((len(g) for g in groups.values()), default=0)
    res = {v: {"aucs": [], "n_per_class": []} for v in versions}
    for r in range(repeats):
        pools = {}
        for v, s in versions.items():
            if len(groups[v]) > n_notes:
                keep = set(np.random.default_rng([r, 7]).choice(groups[v], n_notes, replace=False).tolist())
                s = [x for x in s if x[0] in keep]
            pools[v] = s
        n = min([len(real)] + [len(s) for s in pools.values()])
        if n < 10:
            return {v: {"auc": None, "skipped": f"too few statements (real {len(real)}, synthetic {len(pools[v])})"} for v in versions}
        for v, s in pools.items():
            rng = np.random.default_rng(r)
            rs = [real[i] for i in sorted(rng.choice(len(real), n, replace=False))] if len(real) > n else list(real)
            ss = [s[i] for i in sorted(rng.choice(len(s), n, replace=False))] if len(s) > n else list(s)
            out = c2st([t for _, t in rs] + [t for _, t in ss], np.r_[np.zeros(len(rs)), np.ones(len(ss))],
                       groups=np.array([g for g, _ in rs] + [g for g, _ in ss]), model_fn=model_fn, seed=r)
            res[v]["aucs"].append(out["auc"])
            res[v]["n_per_class"].append(n)
    return {v: {"auc": float(np.mean(x["aucs"])), "auc_sd": float(np.std(x["aucs"])), "aucs": [round(a, 5) for a in x["aucs"]],
                "n_per_class": int(min(x["n_per_class"])), "notes_per_version": n_notes, "n_real_available": len(real),
                "n_syn_available": len(versions[v]), "repeats": repeats} for v, x in res.items()}


def c2st_balanced(real: list[tuple[str, str]], syn: list[tuple[str, str]], repeats: int = 5, model_fn=None) -> dict:
    return c2st_compare(real, {"syn": syn}, repeats, model_fn)["syn"]


# ---- audit disagreement (the EDA recount = gen/finalize.py rule) ---------------------------------------------------
def audit_verdicts(d: Path) -> list[dict]:
    final = {n["note_id"]: n for n in _read(d / "notes_final.jsonl")}
    validated = {n["note_id"]: n for n in _read(d / "notes_validated.jsonl")} if (d / "notes_validated.jsonl").exists() else {}
    scen = {s["scenario_id"]: s for s in _read(d / "scenarios.jsonl")}
    audits: dict[str, dict] = {}
    for p in sorted((d / "audit").glob("*.jsonl")):
        for r in _read(p):
            audits[r["note_id"]] = r
    rows = []
    for nid, r in audits.items():
        f, parsed = final.get(nid), r.get("parsed")
        if parsed is None or f is None or not f.get("statements"):
            continue
        if f.get("status") != "pass" or any(str(x).startswith("kb_correction") for x in f.get("exclude_reasons") or []):
            continue  # finalize never consults the audit for these notes
        A = parsed.get("A") or {}
        st = f["statements"]
        if f.get("repaired_deleted_sentences"):
            old = validated.get(nid)
            if old is None:
                continue
            o2t = {s["idx"]: s["text"] for s in old.get("statements", [])}
            t2n: dict = {}
            for s in st:
                t2n.setdefault(s["text"], s["idx"])
            A = {t2n[o2t[int(k)]]: v for k, v in A.items() if str(k).isdigit() and o2t.get(int(k)) in t2n}
        idx2st = {s["idx"]: s for s in st}
        items = {it["item_id"]: it for it in f.get("items", [])}
        sc_items = {it["item_id"]: it for it in scen.get(nid, {}).get("items", [])}
        for k, v in A.items():
            try:
                i = int(k)
            except (TypeError, ValueError):
                continue
            s = idx2st.get(i)
            if s is None or not s.get("item_id"):
                continue
            v = str(v).strip()
            ok = v.lower() == "ok"
            judged = v.upper().replace(" ", "_")
            rows.append({"note_id": nid, "split": scen.get(nid, {}).get("split"), "generator": f["generator"],
                         "auditor": r.get("auditor"), "binary": int(s["binary"]),
                         "kb_corrected": bool(items.get(s["item_id"], {}).get("kb_correction")),
                         "explicit_cue": bool(sc_items.get(s["item_id"], {}).get("explicit_post_discharge_cue")),
                         "binary_disagree": (not ok) and judged.startswith("CRITICAL") != bool(s["binary"]),
                         "kept": f.get("final_status") == "keep"})
    return rows


def audit_metrics(rows: list[dict], splits: set[str] | None) -> dict:
    rows = [r for r in rows if splits is None or r["split"] in splits]
    crit = [r for r in rows if r["binary"] == 1]

    def rate(x: list[dict]) -> dict:
        k = sum(r["binary_disagree"] for r in x)
        return {"rate": k / len(x) if x else None, "k": int(k), "n": len(x)}

    return {"critical": rate(crit), "noncritical": rate([r for r in rows if r["binary"] == 0]),
            "critical_kept_notes": rate([r for r in crit if r["kept"]]),
            "critical_original": rate([r for r in crit if not r["kb_corrected"]]),
            "critical_kb_corrected": rate([r for r in crit if r["kb_corrected"]]),
            "critical_original_explicit_cue": rate([r for r in crit if not r["kb_corrected"] and r["explicit_cue"]]),
            "critical_original_no_explicit_cue": rate([r for r in crit if not r["kb_corrected"] and not r["explicit_cue"]]),
            "critical_by_generator": {g: rate([r for r in crit if r["generator"] == g]) for g in sorted({r["generator"] for r in crit})}}


# ---- data loading ---------------------------------------------------------------------------------------------------
def load_synthetic(d: Path, splits: set[str] | None) -> dict | None:
    """Kept notes of `splits` (None = all). Without notes_final.jsonl (generation not finalized yet) the passing notes of
    notes_validated.jsonl are used and the result is marked provisional (no audit, no KB correction)."""
    if not (d / "scenarios.jsonl").exists():
        return None
    scen = {s["scenario_id"]: s for s in _read(d / "scenarios.jsonl")}
    if (d / "notes_final.jsonl").exists():
        src, notes = "notes_final.jsonl", [n for n in _read(d / "notes_final.jsonl") if n.get("final_status") == "keep"]
    elif (d / "notes_validated.jsonl").exists():
        src, notes = "notes_validated.jsonl (provisional)", [n for n in _read(d / "notes_validated.jsonl") if n["status"] == "pass"]
    else:
        return None
    notes = [n for n in notes if splits is None or scen[n["note_id"]]["split"] in splits]
    d = d.resolve()
    return {"path": d, "dir": str(d.relative_to(ROOT) if d.is_relative_to(ROOT) else d), "source": src, "notes": notes,
            "scenarios": scen, "sha256_16": {f: _sha(d / f) for f in ("scenarios.jsonl", "notes_validated.jsonl", "notes_final.jsonl")}}


def real_reference() -> dict:
    """real_dev notes, their statements with silver labels, and the unlabelled pool (never real_test)."""
    dev_notes = prompts.load_real_dev_notes()
    dev_ids = {n["id"] for n in dev_notes}
    stm = []
    for line in open(REAL_STATEMENTS, encoding="utf-8"):
        m = _STMT_NOTE.match(line)
        if m and m.group(1) in dev_ids:
            s = json.loads(line)
            assert s["split"] == "real_dev", s["statement_id"]
            stm.append(s)
    labels = {}
    for line in open(SILVER, encoding="utf-8"):
        m = _STMT_NOTE.match(line)
        if m and m.group(1) in dev_ids:
            r = json.loads(line)
            labels[r["statement_id"]] = r
    for s in stm:
        lab = labels[s["statement_id"]]
        s["binary"], s["type"], s["item_id"] = int(lab["label"] == "CRITICAL"), lab["label"], None
    from consulttrace.segment import segment_note

    pool = prompts.unlabelled_pool()
    pool_plan = []
    for r in pool:
        pool_plan += [(r["id"], s.text) for s in segment_note(r["text"]) if not s.is_header and tf.is_plan_section(s.section)]
    return {"dev_notes": dev_notes, "dev_statements": stm, "pool": pool,
            "plan_statements": [(s["note_id"], s["text"]) for s in stm if tf.is_plan_section(s["section"])] + pool_plan,
            "n_dev_plan": sum(tf.is_plan_section(s["section"]) for s in stm), "n_pool_plan": len(pool_plan)}


def _statements(notes: list[dict]) -> list[dict]:
    return [s for n in notes for s in n["statements"]]


def copy_from_exemplars(notes: list[dict], scen: dict, ns: tuple[int, ...] = (8, 12)) -> dict:
    """Share of notes sharing >= n consecutive words with their own style exemplars (v2 only; descriptive)."""
    out = {}
    have = [n for n in notes if scen[n["note_id"]].get("style_exemplars")]
    for k in ns:
        hits = 0
        for n in have:
            w = re.findall(r"[a-z0-9]+", n["note"].lower())
            grams = {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}
            ex = set()
            for e in scen[n["note_id"]]["style_exemplars"]:
                ew = re.findall(r"[a-z0-9]+", e["text"].lower())
                ex |= {" ".join(ew[i:i + k]) for i in range(len(ew) - k + 1)}
            hits += bool(grams & ex)
        out[f">={k}_words"] = {"rate": hits / len(have) if have else None, "k": hits, "n": len(have)}
    return out


def plan_statements(notes: list[dict]) -> list[tuple[str, str]]:
    return [(n["note_id"], s["text"]) for n in notes for s in n["statements"] if tf.is_plan_section(s["section"])]


def completeness(d: Path, splits: set[str] | None) -> dict:
    """Is the v2 folder a complete, finalized generation? (planned notes of `splits` with a validation record; passing
    validated notes missing from notes_final.jsonl, e.g. a pilot finalize followed by more generation)"""
    scen = {s["scenario_id"]: s for s in _read(d / "scenarios.jsonl")}
    planned = {i for i, s in scen.items() if splits is None or s["split"] in splits}
    val = _read(d / "notes_validated.jsonl") if (d / "notes_validated.jsonl").exists() else []
    final = {n["note_id"] for n in _read(d / "notes_final.jsonl")} if (d / "notes_final.jsonl").exists() else set()
    generated = {n["note_id"] for n in val} & planned
    stale = {n["note_id"] for n in val if n["status"] == "pass" and n["note_id"] in planned} - final if final else set()
    return {"planned": len(planned), "generated": len(generated), "complete": generated == planned,
            "stale_final": bool(stale), "passing_not_in_final": len(stale)}


def version_values(data: dict, splits: set[str] | None) -> dict:
    notes = data["notes"]
    sts = _statements(notes)
    out = {"n_notes": len(notes), "source": data["source"],
           "notes_by_split": dict(collections.Counter(data["scenarios"][n["note_id"]]["split"] for n in notes)),
           "notes_by_generator": dict(collections.Counter(n["generator"] for n in notes)),
           "labels": label_metrics(sts), "length": length_stats([len(n["note"].split()) for n in notes])}
    d = data["path"]
    if data["source"] == "notes_final.jsonl" and (d / "audit").exists():
        out["audit"] = audit_metrics(audit_verdicts(d), splits)
    else:
        out["audit"] = None
    if any(s.get("style_exemplars") for s in data["scenarios"].values()):
        out["exemplar_copy"] = copy_from_exemplars(notes, data["scenarios"])
    return out


def _get(v: dict | None, cid: str):
    if not v:
        return None
    return {"C1": lambda: v["labels"]["post_discharge_cue_on_critical"]["rate"],
            "C2": lambda: v["labels"]["inpatient_cue_on_inpatient_plan"]["rate"],
            "C3": lambda: v["labels"]["planted_inpatient_plan_per_critical"]["value"],
            "C4": lambda: v["length"]["median"],
            "C5": lambda: (v.get("c2st_plan_statements") or {}).get("auc"),
            "C6": lambda: ((v.get("audit") or {}).get("critical") or {}).get("rate")}[cid]()


def decide(v1: dict, v2: dict | None) -> list[dict]:
    out = []
    for cid, name in CRITERIA.items():
        a, b = _get(v1, cid), _get(v2, cid)
        thr = THRESHOLDS[cid]
        if cid == "C5":
            ok = None if a is None or b is None else (a - b) >= thr
            ref_ok = None
        elif cid in ("C3", "C4"):
            ok = None if b is None else b >= thr
            ref_ok = None if a is None else a >= thr
        else:
            ok = None if b is None else b <= thr
            ref_ok = None if a is None else a <= thr
        out.append({"id": cid, "criterion": name, "threshold": thr, "v1": a, "v2": b,
                    "v1_minus_v2": (a - b) if cid == "C5" and a is not None and b is not None else None,
                    "pass": ok, "v1_would_pass": ref_ok})
    return out


def real_values(ref: dict) -> dict:
    dev_words = [len(n["text"].split()) for n in ref["dev_notes"]]
    pool_words = [len(r["text"].split()) for r in ref["pool"]]
    return {"real_dev_silver_labels": label_metrics(ref["dev_statements"]),
            "length_real_dev": length_stats(dev_words), "length_pool": length_stats(pool_words),
            "length_real_dev_plus_pool": length_stats(dev_words + pool_words),
            "n_dev_notes": len(ref["dev_notes"]), "n_pool_notes": len(ref["pool"]),
            "plan_statements": {"real_dev": ref["n_dev_plan"], "pool": ref["n_pool_plan"]}}


def _pct(x, d: int = 1) -> str:
    return "—" if x is None else f"{100 * x:.{d}f}%"


def _num(x, d: int = 3) -> str:
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def to_markdown(res: dict) -> str:
    v1, v2, rv = res["values"]["v1"], res["values"]["v2"], res["values"]["real"]
    fmt = {"C1": _pct, "C2": _pct, "C3": lambda x: _num(x, 2), "C4": lambda x: _num(x, 0), "C5": lambda x: _num(x, 3),
           "C6": _pct}
    real = {"C1": rv["real_dev_silver_labels"]["post_discharge_cue_on_critical"]["rate"],
            "C2": rv["real_dev_silver_labels"]["inpatient_cue_on_inpatient_plan"]["rate"],
            "C3": rv["real_dev_silver_labels"]["inpatient_plan_per_critical_all"]["value"],
            "C4": rv["length_real_dev_plus_pool"]["median"], "C5": None, "C6": None}
    real_note = {"C1": "real_dev, silver labels", "C2": "real_dev, silver labels",
                 "C3": "real_dev: all INPATIENT_PLAN per CRITICAL (silver)",
                 "C4": f"real_dev {_num(rv['length_real_dev']['median'], 0)} · pool {_num(rv['length_pool']['median'], 0)}",
                 "C5": "—", "C6": "—"}
    L = [f"# Data v2 acceptance check{' — ' + res['label'].upper() if res.get('label') else ''}", "",
         f"Generated {res['generated_at']} by `python -m consulttrace.gen.v2_acceptance` "
         f"(splits: {', '.join(res['splits'])}; real reference: real_dev + unlabelled MTSamples pool, never real_test).", "",
         f"**Overall: {res['overall']}**", "",
         "| # | Criterion (registered, amendment 2) | v1 | v2 | real reference | v2 result |", "|---|---|---|---|---|---|"]
    for c in res["criteria"]:
        f = fmt[c["id"]]
        v2s = f(c["v2"]) if c["v2"] is not None else "pending"
        extra = f" (Δ {c['v1_minus_v2']:+.3f})" if c.get("v1_minus_v2") is not None else ""
        r = f(real[c["id"]]) if real[c["id"]] is not None else ""
        res_s = {True: "PASS", False: "FAIL", None: "pending"}[c["pass"]]
        L.append(f"| {c['id']} | {c['criterion']} | {f(c['v1'])} | {v2s}{extra} | {r} {('(' + real_note[c['id']] + ')') if real_note[c['id']] != '—' else ''} | {res_s} |")
    L += ["", "## Details", ""]
    for name, v in (("v1", v1), ("v2", v2)):
        if not v:
            L.append(f"* **{name}**: no data yet.")
            continue
        lab, a = v["labels"], v.get("audit") or {}
        L.append(f"* **{name}** ({v['source']}): {v['n_notes']} kept notes {v['notes_by_split']}, {lab['n_statements']:,} statements, "
                 f"CRITICAL share {_pct(lab['critical_share'])}; cue on CRITICAL {lab['post_discharge_cue_on_critical']['k']}/"
                 f"{lab['post_discharge_cue_on_critical']['n']}; cue on INPATIENT_PLAN {lab['inpatient_cue_on_inpatient_plan']['k']}/"
                 f"{lab['inpatient_cue_on_inpatient_plan']['n']} (planted only {_pct(lab['inpatient_cue_on_planted_inpatient_plan']['rate'])}); "
                 f"planted INPATIENT_PLAN {lab['planted_inpatient_plan_per_critical']['planted_inpatient_plan']} / CRITICAL "
                 f"{lab['planted_inpatient_plan_per_critical']['critical']} (all INPATIENT_PLAN incl. audit retypes "
                 f"{_num(lab['inpatient_plan_per_critical_all']['value'], 2)}); length median {_num(v['length']['median'], 0)} "
                 f"[IQR {_num(v['length'].get('q1'), 0)}–{_num(v['length'].get('q3'), 0)}].")
        if v.get("c2st_plan_statements", {}).get("auc") is not None:
            c = v["c2st_plan_statements"]
            L.append(f"  * plan-section C2ST AUC {c['auc']:.4f} ± {c['auc_sd']:.4f} over {c['repeats']} repeats ({c['n_per_class']:,} "
                     f"statements per class from {c['notes_per_version']:,} notes per version; real available {c['n_real_available']:,}, "
                     f"synthetic {c['n_syn_available']:,}); note-level C2ST (descriptive) {_num(v['c2st_notes'].get('auc'), 4)}.")
        if a:
            L.append(f"  * audit: CRITICAL judged non-critical {a['critical']['k']}/{a['critical']['n']} = {_pct(a['critical']['rate'])} "
                     f"(original items {_pct(a['critical_original']['rate'])} of {a['critical_original']['n']}, KB-corrected "
                     f"{_pct(a['critical_kb_corrected']['rate'])} of {a['critical_kb_corrected']['n']}; original with explicit cue "
                     f"{_pct(a['critical_original_explicit_cue']['rate'])}, without {_pct(a['critical_original_no_explicit_cue']['rate'])}; "
                     f"kept notes only {_pct(a['critical_kept_notes']['rate'])}); look-alikes judged CRITICAL {_pct(a['noncritical']['rate'], 2)}.")
        if v.get("exemplar_copy"):
            e = v["exemplar_copy"]
            L.append(f"  * notes sharing ≥ 8 / ≥ 12 consecutive words with their own style exemplars: {_pct(e['>=8_words']['rate'])} / "
                     f"{_pct(e['>=12_words']['rate'])} (descriptive).")
    s = res.get("sanity") or {}
    if s:
        L += ["", "## Sanity check against the midterm EDA (v1, all splits, EDA definitions)", "",
              "| Quantity | EDA (reports/eda/eda_stats.json) | recomputed here |", "|---|---|---|"]
        for k, (eda, mine, kind) in s["rows"].items():
            f = _pct if kind == "pct" else (lambda x: _num(x, 3))
            L.append(f"| {k} | {f(eda)} | {f(mine)} |")
        L += ["", s["note"]]
    L += ["", "## Definitions", ""] + [f"* {line}" for line in res["definitions"]]
    return "\n".join(L) + "\n"


def sanity_v1(v1_dir: Path) -> dict:
    """v1 on all splits with the EDA's definitions, next to the EDA's numbers."""
    data = load_synthetic(v1_dir, None)
    if data is None:
        return {}
    sts = _statements(data["notes"])
    lab = label_metrics(sts)
    au = audit_metrics(audit_verdicts(v1_dir), None)
    eda_p = ROOT / "reports" / "eda" / "eda_stats.json"
    eda = json.loads(eda_p.read_text()) if eda_p.exists() else {}
    cu = (eda.get("leakage") or {}).get("cue_words") or {}
    ipr = ((eda.get("bias_balance") or {}).get("inpatient_plan_per_critical") or {})
    lr = (eda.get("label_quality") or {}).get("audit", {}).get("summary", {})
    ln = ((eda.get("realism") or {}).get("length") or {}).get("synthetic", {})
    pc = ((eda.get("realism") or {}).get("c2st") or {}).get("plan_statements_tfidf_vs_real80", {})
    rows = {
        "post-discharge cue on CRITICAL": (cu.get("synthetic", {}).get("post_discharge_cue_share_of_critical"),
                                           lab["post_discharge_cue_on_critical"]["rate"], "pct"),
        "in-hospital cue on INPATIENT_PLAN": (cu.get("synthetic", {}).get("inpatient_cue_share_of_inpatient_plan"),
                                              lab["inpatient_cue_on_inpatient_plan"]["rate"], "pct"),
        "INPATIENT_PLAN per CRITICAL (all, incl. audit retypes)": (ipr.get("synthetic"), lab["inpatient_plan_per_critical_all"]["value"], "num"),
        "median note length (words)": (ln.get("median"), length_stats([len(n["note"].split()) for n in data["notes"]])["median"], "num"),
        "audit disagreement on planted CRITICAL": (lr.get("binary_disagreement_rate_critical"), au["critical"]["rate"], "pct"),
        "real_dev: post-discharge cue on CRITICAL": (cu.get("real_dev", {}).get("post_discharge_cue_share_of_critical"), None, "pct"),
        "real_dev: in-hospital cue on INPATIENT_PLAN": (cu.get("real_dev", {}).get("inpatient_cue_share_of_inpatient_plan"), None, "pct"),
        "real_dev: INPATIENT_PLAN per CRITICAL": (ipr.get("real_dev"), None, "num"),
        "plan-section C2ST AUC (EDA: vs all 80 real notes, class-weighted, no subsampling)": (pc.get("auc"), None, "num"),
    }
    return {"rows": rows, "note": (
        "The EDA computed these on every kept v1 note (all five synthetic splits) and its C2ST used all 80 real notes "
        "(real_test included) with class weights instead of subsampling; the acceptance check restricts synthetic notes to "
        "train + dev and the real reference to real_dev + the unlabelled pool, so its v1 values differ by definition. The "
        "real_dev rows are filled in by the real reference column of the table above.")}


def run(v1_dir: Path, v2_dir: Path, splits: set[str], repeats: int = 5, label: str = "", with_c2st: bool = True) -> dict:
    ref = real_reference()
    v1 = load_synthetic(v1_dir, splits)
    if v1 is None:
        raise SystemExit(f"{v1_dir}: no v1 data")
    v2 = load_synthetic(v2_dir, splits)
    if v2 is not None and not v2["notes"]:
        v2 = None
    values = {"v1": version_values(v1, splits), "v2": version_values(v2, splits) if v2 else None, "real": real_values(ref)}
    if with_c2st:  # one call per measure, so v1 and v2 get identical note and statement counts in every repetition
        have = {k: d for k, d in (("v1", v1), ("v2", v2)) if d}
        pc = c2st_compare(ref["plan_statements"], {k: plan_statements(d["notes"]) for k, d in have.items()}, repeats)
        real_notes = [(n["id"], n["text"]) for n in ref["dev_notes"]] + [(r["id"], r["text"]) for r in ref["pool"]]
        nc = c2st_compare(real_notes, {k: [(n["note_id"], n["note"]) for n in d["notes"]] for k, d in have.items()}, repeats)
        for k in have:
            values[k]["c2st_plan_statements"], values[k]["c2st_notes"] = pc[k], nc[k]
    crit = decide(values["v1"], values["v2"])
    status = completeness(v2_dir, splits) if v2 else None
    final = bool(v2) and v2["source"] == "notes_final.jsonl" and status["complete"] and not status["stale_final"]
    why = "" if final or not v2 else ("v2 not finalized" if v2["source"] != "notes_final.jsonl" else
                                      "notes_final.jsonl is older than notes_validated.jsonl" if status["stale_final"] else
                                      f"generation incomplete: {status['generated']}/{status['planned']} planned notes")
    if values["v2"] is None:
        overall = "PENDING (no v2 notes yet)"
    elif any(c["pass"] is False for c in crit):
        overall = "FAIL" if final else f"FAIL (provisional: {why})"
    elif all(c["pass"] for c in crit):
        overall = "PASS" if final else f"PASS (provisional: {why})"
    else:
        overall = "PENDING (some criteria not computable yet)"
    if label:
        overall += f" — {label} only, not the registered decision"
    sanity = sanity_v1(v1_dir)
    for k in ("real_dev: post-discharge cue on CRITICAL", "real_dev: in-hospital cue on INPATIENT_PLAN", "real_dev: INPATIENT_PLAN per CRITICAL"):
        lab = values["real"]["real_dev_silver_labels"]
        mine = {"real_dev: post-discharge cue on CRITICAL": lab["post_discharge_cue_on_critical"]["rate"],
                "real_dev: in-hospital cue on INPATIENT_PLAN": lab["inpatient_cue_on_inpatient_plan"]["rate"],
                "real_dev: INPATIENT_PLAN per CRITICAL": lab["inpatient_plan_per_critical_all"]["value"]}[k]
        if sanity:
            eda, _, kind = sanity["rows"][k]
            sanity["rows"][k] = (eda, mine, kind)
    return {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"), "label": label, "splits": sorted(splits),
        "registered": "configs/primary_comparisons.yaml final_analysis_amendment_2.data_v2; docs/research_protocol_v2_1.md §8.4",
        "thresholds": THRESHOLDS, "criteria": crit, "overall": overall, "v2_status": status, "values": values, "sanity": sanity,
        "inputs": {"v1": {k: v1[k] for k in ("dir", "source", "sha256_16")}, "v2": {k: v2[k] for k in ("dir", "source", "sha256_16")} if v2 else None,
                   "real": {"real_dev_notes": len(ref["dev_notes"]), "pool_notes": len(ref["pool"]),
                            "real80_statements_sha256_16": _sha(REAL_STATEMENTS), "silver_sha256_16": _sha(SILVER)}},
        "definitions": DEFINITIONS,
    }


def record_pilot_rejection(pilots: list[Path], out_dir: Path, rule: str, notes: str = "") -> dict:
    """Final acceptance record of a v2 rejected on its pilot (amendment 3 pilot rule): the LAST pilot's post-audit
    acceptance with overall "FAIL" and the decision, plus the history of every pilot. The previous acceptance.json (v1 at
    full size, written before any v2 note) is kept as acceptance_v1_baseline.json/.md."""
    runs = [json.loads(Path(p).read_text()) for p in pilots]
    last = runs[-1]
    failed = [c["id"] for c in last["criteria"] if not c.get("pass")]
    if not failed:
        raise SystemExit(f"{pilots[-1]}: every criterion passed - the pilot rule does not reject v2")
    if any(c.get("pass") is None for c in last["criteria"]):
        raise SystemExit(f"{pilots[-1]}: a criterion is still pending (audit not finished?)")
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("json", "md"):
        cur, keep = out_dir / f"acceptance.{ext}", out_dir / f"acceptance_v1_baseline.{ext}"
        if cur.exists() and not keep.exists():
            cur.rename(keep)
    hist = [{"pilot": k, "file": str(Path(p)), "label": r.get("label"), "generated_at": r.get("generated_at"),
             "criteria": {c["id"]: {"v1": c.get("v1"), "v2": c.get("v2"), "pass": c.get("pass")} for c in r["criteria"]}}
            for k, (p, r) in enumerate(zip(pilots, runs), 1)]
    rec = {**last, "overall": "FAIL", "v2_status": f"rejected on its pilot {len(pilots)} (criteria failed: {', '.join(failed)})",
           "decision": {"result": "REJECTED", "failed": failed, "met": sum(bool(c.get("pass")) for c in last["criteria"]),
                        "of": len(last["criteria"]), "decided_on": str(Path(pilots[-1])), "rule": rule, "notes": notes,
                        "consequence": "generation stopped; v1 enters the systems freeze; v2 is reported as a tested, "
                                       "rejected improvement cycle"},
           "pilot_history": hist}
    (out_dir / "acceptance.json").write_text(json.dumps(rec, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    md = [f"# Data v2 acceptance — final decision: REJECTED on its pilot {len(pilots)}", "",
          f"**{rec['decision']['met']} of {rec['decision']['of']} registered criteria met; failed: {', '.join(failed)}.** "
          f"Rule: {rule}", "", f"Consequence: {rec['decision']['consequence']}.", ""]
    if notes:
        md += [notes, ""]
    md += ["## Pilot history", "", "| Criterion | v1 | " + " | ".join(f"pilot {h['pilot']}" for h in hist) + " |",
           "|---|---|" + "---|" * len(hist)]
    for c in last["criteria"]:
        cells = []
        for h in hist:
            x = h["criteria"].get(c["id"], {})
            v = x.get("v2")
            cells.append(("—" if v is None else (f"{v:.1%}" if c["id"] in ("C1", "C2", "C6") else f"{v:.3f}" if c["id"] in ("C3", "C5")
                                                 else f"{v:.0f}")) + (" ✓" if x.get("pass") else " ✗"))
        v1 = c.get("v1")
        v1s = "—" if v1 is None else (f"{v1:.1%}" if c["id"] in ("C1", "C2", "C6") else f"{v1:.3f}" if c["id"] in ("C3", "C5") else f"{v1:.0f}")
        md.append(f"| {c['id']} {c['criterion']} | {v1s} | " + " | ".join(cells) + " |")
    md += ["", "C5 compares v1 and v2 at the pilot's size (the v1 value is recomputed for each pilot). The last pilot's full "
           "acceptance table follows.", "", to_markdown(last)]
    (out_dir / "acceptance.md").write_text("\n".join(md) + "\n")
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v1", default=str(SYN / "v1"))
    ap.add_argument("--v2", default=str(SYN / "v2"))
    ap.add_argument("--out-dir", default=str(SYN / "v2"))
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--label", default="", help="e.g. 'pilot': writes acceptance_<label>.json/.md")
    ap.add_argument("--no-c2st", action="store_true", help="skip the C2ST (quick look; C5 then pending)")
    ap.add_argument("--record-pilot-rejection", nargs="+", metavar="PILOT_JSON",
                    help="write the final record of a v2 rejected on its pilot from the pilots' acceptance files (last = "
                         "deciding pilot); needs --rule")
    ap.add_argument("--rule", default="", help="the registered rule that decided (with --record-pilot-rejection)")
    ap.add_argument("--notes", default="", help="free-text notes for the record (with --record-pilot-rejection)")
    a = ap.parse_args(argv)
    if a.record_pilot_rejection:
        if not a.rule:
            raise SystemExit("--record-pilot-rejection needs --rule")
        rec = record_pilot_rejection([Path(p) for p in a.record_pilot_rejection], Path(a.out_dir), a.rule, a.notes)
        print((Path(a.out_dir) / "acceptance.md").read_text()[:1500])
        print(f"-> {Path(a.out_dir) / 'acceptance.json'}: {rec['overall']}, {rec['v2_status']}")
        return
    res = run(Path(a.v1), Path(a.v2), set(a.splits.split(",")), a.repeats, a.label, not a.no_c2st)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"acceptance_{a.label}" if a.label else "acceptance"
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (out / f"{stem}.md").write_text(to_markdown(res))
    print(to_markdown(res))
    print(f"-> {out / (stem + '.json')}, {out / (stem + '.md')}")


if __name__ == "__main__":
    main()
