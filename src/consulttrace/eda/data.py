"""Load every EDA input from files, with explicit fallbacks for data that does not exist yet.

Synthetic data (in order of preference):
  * kept notes      notes_final.jsonl (final_status == "keep")  ->  else deterministic validation (status == "pass")
  * statements      data/processed/synthetic_statements.jsonl   ->  else rebuilt from the kept notes with the same
                                                                     row builder as consulttrace.data.build
  * validation      always recomputed in-process from raw/*.jsonl with consulttrace.gen.parse_validate.validate_one
                    (deterministic, ~1 ms/note), so per-attempt results are available and nothing is written to
                    data/synthetic/v1 (owned by the generation driver)
Real data: data/processed/real_statements_<gold|silver>.jsonl (gold preferred when it exists).

Every loader records which file it used in `EDAData.provenance`, which is written to eda_stats.json.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from consulttrace.data.build import _rows_for_note
from consulttrace.gen.parse_validate import validate_one

ROOT = Path(__file__).resolve().parents[3]
HARD_CHECKS = ["parse_ok", "found", "aligned", "no_collision", "no_label_leak", "length_ok"]
SOFT_CHECKS = ["facts_kept", "length_in_target"]
SPLIT_ORDER = ["train", "dev", "test_id", "test_ood_generator", "test_ood_specialty"]
REAL_SPLITS = ["real_dev", "real_test"]
TEST_SPLITS = {"test_id", "test_ood_generator", "test_ood_specialty", "real_test"}


@dataclass
class Paths:
    root: Path = ROOT
    syn_dir: Path = ROOT / "data" / "synthetic" / "v1"
    pilot_dir: Path = ROOT / "data" / "synthetic" / "pilot_v3"
    real_dir: Path = ROOT / "data" / "real"
    processed_dir: Path = ROOT / "data" / "processed"
    pred_dir: Path = ROOT / "results" / "predictions"
    raw_csv: Path = ROOT / "data" / "raw" / "mtsamples" / "mtsamples.csv"
    gen_cfg: Path = ROOT / "configs" / "generation_v1.yaml"
    models_cfg: Path = ROOT / "configs" / "models.yaml"
    out_dir: Path = ROOT / "reports" / "eda"

    @property
    def fig_dir(self) -> Path:
        return self.out_dir / "figures"

    @property
    def cache_dir(self) -> Path:
        return self.out_dir / "cache"


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def read_jsonl(path: Path, skipped: collections.Counter | None = None) -> list[dict]:
    """Read JSONL; an incomplete trailing line (file still being appended to) is skipped and counted."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if skipped is not None:
                    skipped[rel(path)] += 1
    return out


def file_info(p: Path) -> dict:
    st = p.stat()
    return {"path": rel(p), "bytes": st.st_size, "modified": dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


@dataclass
class EDAData:
    paths: Paths
    gen_cfg: dict
    models_cfg: dict
    scen: pd.DataFrame                  # one row per planned scenario
    scen_items: pd.DataFrame            # one row per planned item
    scen_by_id: dict
    raw: pd.DataFrame                   # one row per raw generation (no text)
    attempts: pd.DataFrame              # one row per validated generation attempt
    notes: pd.DataFrame                 # one row per generated scenario (best attempt), with kept/audited flags
    records: dict                       # note_id -> best validated record (or final record when it exists)
    items: pd.DataFrame                 # one row per planted item of the best attempt (validation details)
    syn_st: pd.DataFrame                # statement rows of kept notes (data.build schema + item attributes)
    final: dict | None
    audit: pd.DataFrame | None
    driver_validated: pd.DataFrame | None
    real_notes: pd.DataFrame
    real_st: pd.DataFrame
    real_label_set: str
    real_v1: pd.DataFrame               # statements of the segmentation the A/B annotators saw (text lookup for annotations)
    reseg: dict                         # re-segmentation status of the real labels (segmenter v2), if any
    ann: dict                           # {"A": {...}, "B": {...}} statement_id -> annotation
    adjudications: pd.DataFrame
    worklist: pd.DataFrame
    agreement: dict
    mts_stats: dict
    mts_pool: pd.DataFrame              # all 2,357 unique MTSamples transcriptions
    screening: pd.DataFrame
    csv_recount: dict
    pilot: dict
    validated: dict = field(default_factory=dict)       # note_id -> best record of the in-process re-validation (pre-audit)
    finalize: dict | None = None                        # data/synthetic/<v>/finalize_summary.json when it exists
    provenance: dict = field(default_factory=dict)

    @property
    def kept_ids(self) -> set:
        return set(self.notes.loc[self.notes["kept"], "note_id"])

    def splits_present(self) -> list[str]:
        have = set(self.notes.loc[self.notes["kept"], "split"])
        return [s for s in SPLIT_ORDER if s in have]


# ------------------------------------------------------------------------------------------------------------------
def _load_scenarios(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    scens = read_jsonl(path)
    by_id = {s["scenario_id"]: s for s in scens}
    rows, irows = [], []
    for s in scens:
        st = s["style"]
        crit = [it for it in s["items"] if it["label"] == "CRITICAL"]
        dist = [it for it in s["items"] if it["label"] != "CRITICAL"]
        rows.append({
            "scenario_id": s["scenario_id"], "split": s["split"], "generator": s["generator"], "specialty": s["specialty"],
            "archetype_id": s["archetype_id"], "age": s["age"], "sex": s["sex"], "hospital_day": s["hospital_day"],
            "format": st["format"], "length": st["length"], "length_lo": st["length_words"][0], "length_hi": st["length_words"][1],
            "abbreviation": st["abbreviation"], "author": st["author"], "plan_section": st["plan_section"],
            "assessment_section": st["assessment_section"], "n_items": len(s["items"]), "n_critical": len(crit),
            "n_distractors": len(dist), "n_matched": sum(bool(it.get("matched_entity")) for it in dist),
            "priority": s.get("priority"), "order": s.get("order"), "scenario_hash": s.get("scenario_hash"),
        })
        for it in s["items"]:
            irows.append({
                "scenario_id": s["scenario_id"], "split": s["split"], "generator": s["generator"], "specialty": s["specialty"],
                "archetype_id": s["archetype_id"], "format": st["format"], "item_id": it["item_id"], "label": it["label"],
                "type": it["type"], "entity": it["entity"], "content": it["content"], "intended_section": it["section"],
                "phrasing": it["phrasing"], "explicit_post_discharge_cue": it.get("explicit_post_discharge_cue"),
                "explicit_inpatient_cue": it.get("explicit_inpatient_cue"), "matched_entity": it.get("matched_entity"),
                "placed_in_plan": it.get("placed_in_plan") if it["label"] != "CRITICAL" else it["section"] == st["plan_section"],
                "in_separate_assessment": (it["label"] == "CRITICAL" and it["section"] == st["assessment_section"]
                                           and st["assessment_section"] != st["plan_section"]),
            })
    return pd.DataFrame(rows), pd.DataFrame(irows), by_id


def _validate(scen_by_id: dict, raws: list[dict], max_tokens: dict) -> tuple[pd.DataFrame, dict]:
    """Re-run the deterministic validation for every attempt; pick the best attempt exactly like parse_validate.main."""
    per_sid = collections.defaultdict(list)
    for r in raws:
        if r["scenario_id"] in scen_by_id:
            per_sid[r["scenario_id"]].append(r)
    att_rows, best = [], {}
    for sid, rs in per_sid.items():
        rs.sort(key=lambda r: r.get("attempt", 1))
        vals = [validate_one(scen_by_id[sid], r) for r in rs]
        for v, r in zip(vals, rs):
            v["attempt"] = r.get("attempt", 1)
            mt = (r.get("params") or {}).get("max_tokens") or max_tokens.get(r["generator"])
            n_out = r.get("n_output_tokens")
            att_rows.append({
                "note_id": sid, "generator": r["generator"], "split": scen_by_id[sid]["split"],
                "specialty": scen_by_id[sid]["specialty"], "attempt": v["attempt"], "status": v["status"],
                "fail_reasons": list(v.get("fail_reasons", [])), **{f"chk_{k}": bool(v["checks"].get(k, False)) for k in HARD_CHECKS + SOFT_CHECKS},
                "n_words": v.get("n_words", 0), "n_output_tokens": n_out, "max_tokens": mt,
                "hit_max_tokens": bool(n_out is not None and mt is not None and n_out >= mt),
                "note_closed": "</note>" in (r.get("output") or "").lower(), "prompt_version": r.get("prompt_version"),
            })
        passing = [v for v in vals if v["status"] == "pass"]
        b = passing[0] if passing else vals[-1]
        b["n_attempts"] = len(vals)
        b["attempt_fail_reasons"] = [v.get("fail_reasons", []) for v in vals]
        b["split"] = scen_by_id[sid]["split"]
        best[sid] = b
    return pd.DataFrame(att_rows), best


def _syn_statement_rows(records: dict, kept: set, scen_by_id: dict) -> list[dict]:
    """Same rows as consulttrace.data.build.build_synthetic, built from validated (or final) records."""
    rows = []
    for nid in sorted(kept):
        n = records[nid]
        s = scen_by_id[nid]
        items = {it["item_id"]: it for it in n.get("items", [])}
        stmts = []
        for st in n.get("statements", []):
            st = dict(st)
            it = items.get(st.get("item_id")) if st.get("item_id") else None
            if it:
                st["subtype"] = it["type"] if it["label"] == "CRITICAL" else None
                st["matched_entity"] = it.get("matched_entity")
                st["placed_in_plan"] = it.get("placed_in_plan")
            stmts.append(st)
        meta = {"source": "synthetic", "split": s["split"], "specialty": s["specialty"], "generator": n["generator"],
                "archetype_id": s["archetype_id"], "note_format": s["style"]["format"]}
        rows += _rows_for_note(nid, stmts, meta)
    return rows


def _pilot(pilot_dir: Path) -> dict:
    out = {"available": pilot_dir.exists(), "generators": {}}
    if not pilot_dir.exists():
        return out
    for p in sorted(pilot_dir.glob("notes_*.jsonl")):
        recs = read_jsonl(p)
        if not recs:
            continue
        g = recs[0]["generator"]
        raw_p = pilot_dir / "raw" / f"{g}.jsonl"
        raw = read_jsonl(raw_p) if raw_p.exists() else []
        items = [it for r in recs for it in r.get("items", [])]
        parsed = [r for r in recs if (r.get("checks") or {}).get("parse_ok")]
        out["generators"][g] = {
            "notes": len(recs), "parsed": len(parsed), "pass": sum(r["status"] == "pass" for r in recs),
            "items": len(items), "items_exact_or_normalized": sum(it.get("match") in ("exact", "normalized") for it in items),
            "items_near_verbatim": sum(it.get("match") == "near_verbatim" for it in items),
            "median_words": float(pd.Series([r.get("n_words", len(r.get("note", "").split())) for r in parsed], dtype=float).median()),
            "mean_output_tokens": float(pd.Series([r.get("n_output_tokens") for r in raw if r.get("n_output_tokens")] or [0]).mean()),
            "fail_reasons": dict(collections.Counter(x for r in recs for x in r.get("fail_reasons", []))),
        }
    return out


def _csv_recount(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {"available": False}
    df = pd.read_csv(csv_path)
    has = df.dropna(subset=["transcription"])
    norm = has["transcription"].map(lambda t: re.sub(r"\s+", " ", str(t).lower()).strip())
    return {"available": True, "csv_rows": int(len(df)), "missing_transcription": int(len(df) - len(has)),
            "rows_with_text": int(len(has)), "unique_transcriptions": int(norm.nunique()),
            "duplicate_rows": int(len(has) - norm.nunique()),
            "categories": int(df["medical_specialty"].str.strip().nunique()),
            "rows_in_multiple_categories": int(has.assign(n=norm).groupby("n")["medical_specialty"].transform("nunique").gt(1).sum())}


def load(paths: Paths | None = None) -> EDAData:
    paths = paths or Paths()
    prov: dict = {"loaded_at": dt.datetime.now().isoformat(timespec="seconds"), "files": [], "notes": []}
    skipped: collections.Counter = collections.Counter()

    def used(p: Path) -> Path:
        prov["files"].append(file_info(p))
        return p

    gen_cfg = yaml.safe_load(open(used(paths.gen_cfg))) if paths.gen_cfg.exists() else {}
    models_cfg = yaml.safe_load(open(used(paths.models_cfg))) if paths.models_cfg.exists() else {"generators": {}}
    max_tokens = {g: c.get("max_tokens") for g, c in models_cfg.get("generators", {}).items()}

    # ---- synthetic -----------------------------------------------------------------------------------------------
    scen, scen_items, scen_by_id = _load_scenarios(used(paths.syn_dir / "scenarios.jsonl"))
    raws = []
    for p in sorted((paths.syn_dir / "raw").glob("*.jsonl")):
        raws += read_jsonl(used(p), skipped)
    raw_df = pd.DataFrame([{k: r.get(k) for k in ("scenario_id", "generator", "model_repo", "prompt_version", "attempt",
                                                   "seed", "n_prompt_tokens", "n_output_tokens", "batch_seconds",
                                                   "batch_size", "timestamp")} | {"output_chars": len(r.get("output") or "")}
                           for r in raws]) if raws else pd.DataFrame(columns=["scenario_id", "generator", "attempt"])
    attempts, best = _validate(scen_by_id, raws, max_tokens)
    del raws

    final = None
    fp = paths.syn_dir / "notes_final.jsonl"
    if fp.exists():
        final = {r["note_id"]: r for r in read_jsonl(used(fp), skipped)}
    audit = None
    ap = sorted((paths.syn_dir / "audit").glob("*.jsonl")) if (paths.syn_dir / "audit").exists() else []
    if ap:
        arows = []
        for p in ap:
            for r in read_jsonl(used(p), skipped):
                arows.append({"note_id": r.get("note_id"), "auditor": r.get("auditor"), "audit_version": r.get("audit_version"),
                              "parsed": r.get("parsed"), "parse_ok": r.get("parsed") is not None, "file": p.name})
        audit = pd.DataFrame(arows)
    driver_validated = None
    dvp = paths.syn_dir / "notes_validated.jsonl"
    if dvp.exists():
        driver_validated = pd.DataFrame([{"note_id": r["note_id"], "status": r["status"], "generator": r["generator"],
                                          "n_attempts": r.get("n_attempts"), "attempt": r.get("attempt")}
                                         for r in read_jsonl(used(dvp), skipped)])

    records = dict(best)
    if final is not None:
        for nid, r in final.items():
            if nid in scen_by_id:
                records[nid] = {**best.get(nid, {}), **r}
        kept = {nid for nid, r in final.items() if r.get("final_status") == "keep" and nid in scen_by_id}
        prov["kept_rule"] = "notes_final.jsonl: final_status == 'keep' (after validation, KB corrections and the cross-family audit)"
        prov["stage_status_source"] = "notes_final.jsonl (the generation driver's validation status and attempts)"
    else:
        kept = {nid for nid, r in best.items() if r["status"] == "pass"}
        prov["kept_rule"] = "deterministic validation passed (notes_final.jsonl not present yet; audit pending)"
        prov["stage_status_source"] = "in-process re-validation of raw/*.jsonl"
    audited = set(audit["note_id"]) if audit is not None else set()
    if final is not None:   # an audit record only counts where finalize consulted it (validated, not excluded by a KB rule)
        audited = {n for n in audited if n in final and final[n].get("status") == "pass"
                   and not any(str(x).startswith("kb_correction") for x in final[n].get("exclude_reasons") or [])}
    finalize = None
    fsp = paths.syn_dir / "finalize_summary.json"
    if fsp.exists():
        finalize = json.loads(used(fsp).read_text())

    nrows = []
    for nid, b in best.items():
        s = scen_by_id[nid]
        rec = records[nid]
        afr = rec.get("attempt_fail_reasons", b["attempt_fail_reasons"])
        nrows.append({
            "note_id": nid, "split": s["split"], "generator": b["generator"], "specialty": s["specialty"],
            "archetype_id": s["archetype_id"], "status": rec.get("status", b["status"]),
            "fail_reasons": list(rec.get("fail_reasons", b.get("fail_reasons", [])) or []),
            "status_eda": b["status"], "n_attempts": rec.get("n_attempts", b["n_attempts"]), "best_attempt": rec.get("attempt", b["attempt"]),
            "parsed_any": any("parse_ok" not in fr for fr in afr),
            "n_words": rec.get("n_words", len((rec.get("note") or "").split())), "n_statements": len(rec.get("statements", [])),
            "n_unplanted_candidates": len(rec.get("unplanted_candidates", []) or []),
            "facts_kept": bool((rec.get("checks") or b["checks"]).get("facts_kept", False)),
            "length_in_target": bool((rec.get("checks") or b["checks"]).get("length_in_target", False)),
            "kept": nid in kept, "audited": nid in audited, "final_status": (final or {}).get(nid, {}).get("final_status"),
            "exclude_reasons": list((final or {}).get(nid, {}).get("exclude_reasons", []) or []),
            "flags": list((final or {}).get(nid, {}).get("flags", []) or []),
            "format": s["style"]["format"], "length": s["style"]["length"], "abbreviation": s["style"]["abbreviation"],
        })
    notes = pd.DataFrame(nrows, columns=["note_id", "split", "generator", "specialty", "archetype_id", "status", "fail_reasons",
                                         "status_eda", "n_attempts", "best_attempt", "parsed_any", "n_words", "n_statements",
                                         "n_unplanted_candidates", "facts_kept", "length_in_target", "kept", "audited",
                                         "final_status", "exclude_reasons", "flags", "format", "length", "abbreviation"])

    irows = []
    for nid, rec in records.items():
        if nid not in best:
            continue
        for it in rec.get("items", []):
            irows.append({"note_id": nid, "generator": rec["generator"], "split": scen_by_id[nid]["split"],
                          "specialty": scen_by_id[nid]["specialty"], "item_id": it["item_id"], "label": it["label"],
                          "type": it["type"], "entity": it.get("entity"), "content": it.get("content"),
                          "item_sentence": it.get("item_sentence"), "match": it.get("match", "none"),
                          "similarity": it.get("similarity"), "n_occurrences": it.get("n_occurrences"),
                          "missing_numbers": it.get("missing_numbers") or [], "statement_idx": it.get("statement_idx"),
                          "text": it.get("text"), "kept": nid in kept})
    items = pd.DataFrame(irows)

    sp = paths.processed_dir / "synthetic_statements.jsonl"
    syn_st = None
    if sp.exists():
        syn_st = pd.DataFrame(read_jsonl(used(sp), skipped))
        proc_ids = set(syn_st["note_id"]) if len(syn_st) else set()
        if proc_ids != kept:
            prov["notes"].append(f"{rel(sp)} covers {len(proc_ids):,} notes but {len(kept):,} notes are kept "
                                 f"({len(proc_ids - kept)} extra, {len(kept - proc_ids)} missing) → rebuilt in-process from the kept notes")
            syn_st = None
        else:
            prov["synthetic_statements"] = rel(sp)
    if syn_st is None:
        syn_st = pd.DataFrame(_syn_statement_rows(records, kept, scen_by_id))
        prov["synthetic_statements"] = ("rebuilt in-process from kept notes" + ("" if sp.exists() else
                                        " (data/processed/synthetic_statements.jsonl not present yet)"))
    if len(syn_st):
        syn_st["idx"] = syn_st["statement_id"].str.split("#").str[-1].astype(int)
        keys = ["note_id", "item_id"]
        attrs = scen_items.rename(columns={"scenario_id": "note_id"})[
            keys + ["phrasing", "explicit_post_discharge_cue", "explicit_inpatient_cue", "intended_section",
                    "in_separate_assessment", "entity", "content"]]
        attrs = attrs[keys + [c for c in attrs.columns if c not in syn_st.columns]]
        syn_st = syn_st.merge(attrs, on=keys, how="left")
        if len(items):
            it = items[keys + [c for c in ("match", "similarity") if c not in syn_st.columns]]
            syn_st = syn_st.merge(it, on=keys, how="left")

    # ---- real ----------------------------------------------------------------------------------------------------
    rd = paths.real_dir
    real_notes = pd.DataFrame(read_jsonl(used(rd / "real80.jsonl")))
    label_set = "gold" if (rd / "labels" / "real80_gold.jsonl").exists() else "silver"
    cur_stm = read_jsonl(used(rd / "real80_statements.jsonl"))
    labs = pd.DataFrame(read_jsonl(used(rd / "labels" / f"real80_{label_set}.jsonl")))
    rp = paths.processed_dir / f"real_statements_{label_set}.jsonl"
    real_st = pd.DataFrame(read_jsonl(rp)) if rp.exists() else pd.DataFrame(columns=["statement_id"])
    cur_ids = {s["statement_id"] for s in cur_stm}
    lab_map = dict(zip(labs["statement_id"], labs["label"]))
    stale = (set(real_st["statement_id"]) != cur_ids or set(lab_map) != cur_ids or
             any(lab_map.get(s) != t for s, t in zip(real_st.get("statement_id", []), real_st.get("type", []))))
    if stale:
        from consulttrace.data.build import build_real
        try:
            real_st = pd.DataFrame(build_real(label_set))
        except KeyError as e:  # labels file mid-update: keep only labelled statements
            lab_ok = set(lab_map)
            prov["notes"].append(f"label file incomplete while rebuilding real statements ({e}); unlabelled statements skipped")
            keep = [s for s in cur_stm if s["statement_id"] in lab_ok]
            from consulttrace.data.build import _rows_for_note as _rfn
            ln = labs.set_index("statement_id")
            rows = []
            for nid, grp in pd.DataFrame(keep).groupby("note_id"):
                r = real_notes.set_index("id").loc[nid]
                stmts = [{"idx": s.idx, "text": s.text, "section": s.section, "is_list_item": s.is_list_item,
                          "binary": int(ln.loc[s.statement_id, "label"] == "CRITICAL"), "type": ln.loc[s.statement_id, "label"],
                          "subtype": ln.loc[s.statement_id].get("subtype"), "label_source": f"{label_set}:{ln.loc[s.statement_id].get('source', '')}"}
                         for s in grp.sort_values("idx").itertuples()]
                rows += _rfn(nid, stmts, {"source": "real", "split": r["split"], "specialty": r["specialty"], "generator": "human (MTSamples)",
                                         "archetype_id": None, "note_format": "mtsamples", "specialty_group": r["specialty_group"]})
            real_st = pd.DataFrame(rows)
        prov["notes"].append(f"{rel(rp)} is missing or out of date with data/real/real80_statements.jsonl + labels "
                             f"({len(cur_ids):,} current statements) → real statements rebuilt in-process with consulttrace.data.build.build_real")
        prov["real_statements"] = "rebuilt in-process (processed file stale or missing)"
    else:
        used(rp)
        prov["real_statements"] = rel(rp)
    real_st = real_st.merge(labs[["statement_id", "uncertain", "source"] + (["rule"] if "rule" in labs else [])]
                            .rename(columns={"source": "label_origin"}), on="statement_id", how="left")
    real_st["uncertain"] = real_st["uncertain"].fillna(False).astype(bool)
    real_st["idx"] = real_st["statement_id"].str.split("#").str[-1].astype(int)
    v1p = rd / "real80_statements_segv1.jsonl"
    v1_stm = read_jsonl(used(v1p)) if v1p.exists() else cur_stm
    real_v1 = pd.DataFrame(v1_stm)[["statement_id", "note_id", "text", "section", "split"]]
    reseg = {}
    rmp = rd / "annotation" / "resegment_map.json"
    if rmp.exists():
        m = json.loads(used(rmp).read_text())
        reseg = {"segmenter": m.get("segmenter"), "stats": m.get("stats", {}),
                 "pending_worklist": len(read_jsonl(rd / "annotation" / "resegment_worklist.jsonl")) if (rd / "annotation" / "resegment_worklist.jsonl").exists() else 0,
                 "label_sources": labs["source"].value_counts().to_dict() if "source" in labs else {}}
        l1 = rd / "labels" / f"real80_{label_set}_segv1.jsonl"
        if l1.exists():
            v1l = pd.DataFrame(read_jsonl(used(l1)))
            reseg["v1_statements"] = int(len(v1l))
            reseg["v1_label_counts"] = v1l["label"].value_counts().to_dict()
            reseg["v1_uncertain"] = int(v1l["uncertain"].fillna(False).astype(bool).sum()) if "uncertain" in v1l else None

    ann = {}
    for who in ("A", "B"):
        d = {}
        for p in sorted((rd / "annotation" / who).glob("batch_*.jsonl")):
            for r in read_jsonl(used(p)):
                d[r["statement_id"]] = r
        ann[who] = d
    adj_p = rd / "annotation" / "adjudicated" / "adjudications.jsonl"
    adjudications = pd.DataFrame(read_jsonl(used(adj_p))) if adj_p.exists() else pd.DataFrame()
    wl_p = rd / "annotation" / "adjudication_worklist.jsonl"
    worklist = pd.DataFrame(read_jsonl(used(wl_p))) if wl_p.exists() else pd.DataFrame()
    ag_p = rd / "annotation" / "agreement.json"
    agreement = json.loads(used(ag_p).read_text()) if ag_p.exists() else {}
    mts_stats = json.loads(used(rd / "mtsamples_stats.json").read_text())
    pool = pd.DataFrame(read_jsonl(used(rd / "mtsamples_unique.jsonl")))
    cand_ids = {r["id"] for r in read_jsonl(used(rd / "candidates.jsonl"))}
    pool["is_candidate"] = pool["id"].isin(cand_ids)
    pool["in_real80"] = pool["id"].isin(set(real_notes["id"]))
    screening = pd.DataFrame(read_jsonl(used(rd / "screening" / "screen_all.jsonl")))

    csv_recount = _csv_recount(paths.raw_csv)
    if csv_recount.get("available"):
        used(paths.raw_csv)
    pilot = _pilot(paths.pilot_dir)

    prov["real_label_set"] = label_set
    prov["skipped_partial_lines"] = dict(skipped)
    from consulttrace import segment as _seg
    prov["segmenter_version"] = getattr(_seg, "SEGMENTER_VERSION", "seg_v1")
    prov["validator"] = {"module": "consulttrace.gen.parse_validate.validate_one",
                         "source_sha1": hashlib.sha1(Path(validate_one.__code__.co_filename).read_bytes()).hexdigest()[:12]}
    return EDAData(paths=paths, gen_cfg=gen_cfg, models_cfg=models_cfg, scen=scen, scen_items=scen_items,
                   scen_by_id=scen_by_id, raw=raw_df, attempts=attempts, notes=notes, records=records, items=items,
                   syn_st=syn_st, final=final, audit=audit, driver_validated=driver_validated, real_notes=real_notes,
                   real_st=real_st, real_label_set=label_set, real_v1=real_v1, reseg=reseg, ann=ann, adjudications=adjudications,
                   worklist=worklist, agreement=agreement, mts_stats=mts_stats, mts_pool=pool, screening=screening,
                   csv_recount=csv_recount, pilot=pilot, validated=best, finalize=finalize, provenance=prov)
