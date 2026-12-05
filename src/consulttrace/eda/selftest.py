"""Self-test of the code paths that depend on later pipeline files (notes_final + finalize_summary, audit, processed
statements, model predictions). Builds mock versions of those files from the raw generations under
reports/eda/_selftest/ (mock audit -> the REAL gen/finalize.py run on the mock folder), runs the full pipeline against
them (no embeddings), checks invariants (deck keys, dev-only predictions, slide sizes/fonts/names), and deletes the folder.

    PYTHONPATH=src .venv/bin/python -m consulttrace.eda.selftest [--keep]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import shutil
import sys

from consulttrace.data.build import build_real, build_synthetic
from consulttrace.eda import data
from consulttrace.eda.util import missing_deck_keys as data_keys_missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep reports/eda/_selftest for inspection")
    ap.add_argument("--scale-train", type=int, default=0,
                    help="also fake a train split by copying every generated dev/test_id note K times (tests the train-dependent "
                         "code paths and the runtime at full scale; archetype-overlap warnings are expected in this mode)")
    a = ap.parse_args()
    paths = data.Paths()
    T = paths.out_dir / "_selftest"
    shutil.rmtree(T, ignore_errors=True)
    for sub in ("syn/audit", "syn/raw", "preds/mock_model", "processed", "out/cache"):
        (T / sub).mkdir(parents=True, exist_ok=True)
    scen_lines = (paths.syn_dir / "scenarios.jsonl").read_text().splitlines()
    raw_files = {p.name: p.read_text().splitlines() for p in sorted((paths.syn_dir / "raw").glob("*.jsonl"))}
    if a.scale_train:
        have = {json.loads(l)["scenario_id"] for lines in raw_files.values() for l in lines if l.strip().endswith("}")}
        extra = []
        for l in scen_lines:
            s = json.loads(l)
            if s["scenario_id"] in have and s["split"] in ("dev", "test_id"):
                for k in range(a.scale_train):
                    extra.append(json.dumps({**s, "scenario_id": f"{s['scenario_id']}-t{k}", "split": "train", "priority": 4}))
        scen_lines += extra
        for name, lines in raw_files.items():
            add = []
            for l in lines:
                if not l.strip().endswith("}"):
                    continue
                r = json.loads(l)
                add += [json.dumps({**r, "scenario_id": f"{r['scenario_id']}-t{k}"}) for k in range(a.scale_train)]
            raw_files[name] = lines + add
        cache = paths.cache_dir / "emb_all-mpnet-base-v2.npz"
        if cache.exists():
            shutil.copy(cache, T / "out" / "cache" / cache.name)
    (T / "syn" / "scenarios.jsonl").write_text("\n".join(scen_lines) + "\n")
    for name, lines in raw_files.items():
        (T / "syn" / "raw" / name).write_text("\n".join(lines) + "\n")
    paths.syn_dir = T / "syn"
    d = data.load(paths)
    rnd = random.Random(0)
    # mock the generation driver's validated file and the audit, then run the REAL finalize on the mock folder
    validated, audit = [], []
    for nid, r in sorted(d.records.items()):
        validated.append(r)
        if r["status"] != "pass":
            continue
        planted = [s["idx"] for s in r["statements"] if s.get("item_id")]
        unpl = r.get("unplanted_candidates") or []
        nb = rnd.choice([0, 0, 0, 1, 3])
        audit.append({"note_id": nid, "auditor": "gpt-oss-120b" if r["generator"] != "gpt-oss-120b" else "gemma-4-26b-a4b",
                      "audit_version": "audit_v1", "raw": "{}",
                      "parsed": None if rnd.random() < 0.01 else
                      {"A": {str(k): "ok" if rnd.random() > 0.05 else "INPATIENT_PLAN" for k in planted}, "B": unpl[:nb], "C": unpl[nb:nb + 2]}})
    (T / "syn" / "notes_validated.jsonl").write_text("".join(json.dumps(r) + "\n" for r in validated))
    (T / "syn" / "audit" / "mock.jsonl").write_text("".join(json.dumps(r) + "\n" for r in audit))
    from consulttrace.gen import finalize
    rel_version = os.path.relpath(T / "syn", finalize.ROOT / "data" / "synthetic")
    assert (finalize.ROOT / "data" / "synthetic" / rel_version).resolve() == (T / "syn").resolve()
    argv, sys.argv = sys.argv, ["finalize", "--version", rel_version]
    with contextlib.redirect_stdout(io.StringIO()):
        finalize.main()
    sys.argv = argv
    final = [json.loads(l) for l in (T / "syn" / "notes_final.jsonl").read_text().splitlines() if l.strip()]
    rows = build_synthetic(T / "syn")
    (T / "processed" / "synthetic_statements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    real = build_real(d.real_label_set)
    for split, src in (("dev", rows), ("real_dev", real), ("test_id", rows), ("real_test", real)):
        lines = []
        for r in src:
            if r["split"] == split:
                sc = min(1.0, max(0.0, rnd.gauss(0.75 if r["binary"] else 0.25, 0.2)))
                lines.append(json.dumps({"statement_id": r["statement_id"], "note_id": r["note_id"], "score": sc, "pred": int(sc > 0.5)}) + "\n")
        (T / "preds" / "mock_model" / f"{split}.jsonl").write_text("".join(lines))
    from consulttrace.eda.slides import SLIDE_MODEL_SPLIT, SLIDE_MODELS
    for k, m in enumerate(SLIDE_MODELS):
        (T / "preds" / m).mkdir(parents=True, exist_ok=True)
        for split in (SLIDE_MODEL_SPLIT, "real_test"):
            lines = [json.dumps({"statement_id": r["statement_id"], "note_id": r["note_id"], "score": None,
                                 "pred": int(rnd.random() < (0.8 if r["binary"] else 0.3 / (k + 1)))}) + "\n"
                     for r in real if r["split"] == split]
            (T / "preds" / m / f"{split}.jsonl").write_text("".join(lines))
    from consulttrace.eda import run_all
    rc = run_all.main(["--syn-dir", str(T / "syn"), "--pred-dir", str(T / "preds"), "--processed-dir", str(T / "processed"),
                       "--out-dir", str(T / "out")] + ([] if a.scale_train else ["--no-embeddings"]))
    s = json.loads((T / "out" / "eda_stats.json").read_text())
    au = s["label_quality"]["audit"]
    checks = {
        "pipeline exit code 0": rc == 0,
        "kept notes come from notes_final": s["provenance"]["kept_rule"].startswith("notes_final"),
        "kept == final keep": s["snapshot"]["kept_notes"] == sum(r["final_status"] == "keep" for r in final),
        "processed synthetic statements used": s["provenance"]["synthetic_statements"].endswith("synthetic_statements.jsonl"),
        "audit + KB subsection read from finalize_summary.json": bool(au.get("summary")),
        "notes_final cross-check matches finalize_summary": bool(au.get("notes_final_matches_summary")) and all(au["notes_final_matches_summary"].values()),
        "audit-A recount matches finalize_summary": bool(au.get("recount")) and all(au["recount"]["matches_summary"].values()),
        "mock model evaluated on dev and real dev": {("mock_model", "synthetic dev"), ("mock_model", "real dev")} <=
        {(o["model"], o["eval_set"]) for o in s["difficulty"]["overall"]},
        "test-split predictions never read": all(o["split"] in ("dev", "real_dev") for o in s["difficulty"]["overall"])
        and s["difficulty"]["prediction_files_not_read"] >= 2,
        "R1 rule predictions used as the reference rule": s["difficulty"]["reference_rule"] == "rules_section",
        "deck keys present": not data_keys_missing(s, embeddings=bool(a.scale_train)),
        "HTML written": (T / "out" / "EDA_report.html").stat().st_size > 100_000,
    }
    from PIL import Image
    expected = {"s_funnel": (5.6, 4.6), "s_balance": (5.8, 2.6), "s_note_length": (8.2, 3.2), "s_note_length_half": (6.0, 2.5),
                "s_label_mix": (12.0, 3.6), "s_cue_words": (8.2, 3.2), "s_shortcut_probes": (6.0, 3.6), "s_agreement": (5.0, 4.4),
                "s_difficulty_fp": (8.2, 3.6)}
    if a.scale_train:
        expected["s_embedding"] = (5.5, 4.4)
    sl = {r["name"]: r for r in s.get("slides", [])}
    checks["all slide figures written at exact pixel size (200 dpi)"] = all(
        n in sl and Image.open(T / "out" / sl[n]["file"]).size == (round(w * 200), round(h * 200)) for n, (w, h) in expected.items())
    checks["slide fonts >= 14 pt"] = all(r["font_ok"] for r in sl.values())
    checks["no forbidden names in slide figures"] = not any(r.get("forbidden_terms") for r in sl.values())
    checks["slide FP figure shows 4 models from real-dev prediction files"] = all(
        name in sl.get("s_difficulty_fp", {}).get("caption", "") for name in ("R1", "TF-IDF", "Bio_ClinicalBERT", "Llama-70B"))
    if a.scale_train:
        checks["train split detected"] = s["snapshot"]["train_available"] is True
        checks["probes trained on train (not provisional)"] = s["leakage"]["shortcut_probes"].get("provisional") is False
        checks["train -> test overlap computed"] = any(k.startswith("train->") for k in s["leakage"]["shared_statements"])
        checks["copied archetypes flagged as overlap"] = s["leakage"]["split_overlaps"]["archetype_overlaps"]["train|dev"] > 0
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    if not a.keep:
        shutil.rmtree(T, ignore_errors=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
