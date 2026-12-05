"""Dev-only counterfactual test of the timing-word explanation.

Question: do the trained models recognise an in-hospital plan by its explicit timing words? Real in-hospital plans rarely
carry such words (EDA), so a model that relies on them would flag real in-hospital plans as critical.

Synthetic DEV statements with gold INPATIENT_PLAN that contain an in-hospital timing cue (the in-hospital families of
`eda.textfeat.CUES`: while inpatient, prior to discharge, tomorrow / tonight) are scored three ways:
  original   - as written;
  no_cue     - every in-hospital cue phrase deleted from the statement (neighbours unchanged);
  control    - the same number of words deleted elsewhere in the statement (seeded random span not touching a cue),
               to separate "the timing words matter" from "any deletion changes the score".
Flag = score at or above the model's synthetic-dev threshold (its own operating point on synthetic data). The flag-rate
differences are paired (same statements); 95% intervals by a note-level bootstrap. In-hospital plans written without a
cue are reported as an observational baseline. Statements whose deletion leaves fewer than three words are skipped.

The unmodified statements are re-scored and must match the saved dev predictions (a check that the scoring path is the
one used for the reported results). CPU only (MLX on its CPU device for the Qwen models); never reads a test split.

Usage:  PYTHONPATH=src .venv/bin/python -m consulttrace.eval.shortcut_test [--models bert lora zero] [--n-boot 2000]
Writes: results/error_analysis/shortcut_test_dev.json (+ shortcut_test_dev_statements.jsonl, one row per statement)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from consulttrace.eda.textfeat import CUES

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "error_analysis"
IN_HOSPITAL = ("while inpatient", "prior to discharge", "tomorrow / tonight")
MODELS = {  # key -> (prediction folder with config.json + dev.jsonl, display name)
    "bert": ("bioclinicalbert", "Bio_ClinicalBERT"),
    "lora": ("qwen2.5-1.5b_lora", "Qwen2.5-1.5B + LoRA"),
    "zero": ("qwen2.5-1.5b_yesno_zero", "Qwen2.5-1.5B zero-shot (untrained reference)"),
}


TAIL = re.compile(r"\s+(?:morning|evening|night|afternoon|AM|a\.m\.)\b", re.I)  # "tomorrow morning": delete the whole phrase


def cue_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for k in IN_HOSPITAL:
        for m in CUES[k].finditer(text or ""):
            t = TAIL.match(text, m.end())
            spans.append((m.start(), t.end() if t else m.end()))
    spans.sort()
    merged: list[list[int]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def tidy(t: str) -> str:
    """Repair the sentence after a deletion: spaces, orphan commas/connectives, capital first letter."""
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\b(?:and|or|until|by|for|from|starting|beginning)\s*([.;,]|$)", r"\1", t)  # "... for ." left by a cue
    t = re.sub(r"\s+([,.;:)])", r"\1", t)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"([,;:])\s*(?=[,.;:])", "", t)
    t = re.sub(r"^[\s,;:.-]+", "", t).strip()
    return t[:1].upper() + t[1:] if t else t


def delete_spans(text: str, spans: list[tuple[int, int]]) -> str:
    out, last = [], 0
    for a, b in spans:
        out.append(text[last:a])
        last = b
    out.append(text[last:])
    return tidy(" ".join(out))


def control_text(text: str, spans: list[tuple[int, int]], rng: random.Random) -> str | None:
    """Delete a random run of as many words as the cue phrases had, not overlapping a cue (None if impossible)."""
    n_del = sum(len(text[a:b].split()) for a, b in spans)
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    free = [i for i, (a, b) in enumerate(words) if not any(a < y and b > x for x, y in spans)]
    starts = [i for i in free if all((i + k) in free for k in range(n_del))]
    if not starts:
        return None
    i = rng.choice(starts)
    return tidy(text[:words[i][0]] + " " + text[words[i + n_del - 1][1]:])


def load_rows() -> list[dict]:
    rows = []
    for line in open(ROOT / "data" / "processed" / "synthetic_statements.jsonl"):
        r = json.loads(line)
        if r["split"] == "dev" and r["type"] == "INPATIENT_PLAN":
            rows.append(r)
    return rows


def score_bert(rows: list[dict], folder: str) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from consulttrace.models.bert_classifier import predict
    cfg = json.loads((ROOT / "results" / "predictions" / folder / "config.json").read_text())
    ckpt = ROOT / "results" / "checkpoints" / folder
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to("cpu")
    torch.set_num_threads(max(1, (torch.get_num_threads() or 2) // 2))  # leave CPU for the other jobs
    return predict(model, tok, rows, torch.device("cpu"), int(cfg.get("max_len") or 160), bs=64)


MLX_DEVICE = {"name": "gpu"}


def score_qwen(rows: list[dict], folder: str) -> np.ndarray:
    import mlx.core as mx
    from mlx_lm import load

    from consulttrace.models.lora_qwen import score
    if MLX_DEVICE["name"] == "cpu":  # very slow (one core); use only when the GPU must stay free
        mx.set_default_device(mx.cpu)
    cfg = json.loads((ROOT / "results" / "predictions" / folder / "config.json").read_text())
    adapter = ROOT / "results" / "checkpoints" / folder / "adapter"
    model, tok = load(cfg["base"]) if cfg.get("no_adapter") else load(cfg["base"], adapter_path=str(adapter))
    model.eval()
    return score(model, tok, rows, bs=8)


def boot_ci(by_note: dict, n_boot: int, seed: int = 0) -> list[float]:
    """95% interval of a paired flag-rate difference, resampling notes."""
    notes = list(by_note)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(notes), len(notes))
        num = sum(by_note[notes[i]][0] for i in pick)
        den = sum(by_note[notes[i]][1] for i in pick)
        vals.append(num / den if den else 0.0)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def contrasts(n_boot: int = 2000, seed: int = 0) -> dict:
    """Effect of deleting the timing words beyond deleting other words (flag(no_cue) - flag(control), same statements), per
    model, and the difference of that effect between each trained model and the untrained Qwen (difference-in-differences),
    with note-level bootstrap 95% intervals. Reads the per-statement scores written by a full run."""
    sp = OUT / "shortcut_test_dev_statements.jsonl"
    res = json.loads((OUT / "shortcut_test_dev.json").read_text())
    rows = [json.loads(l) for l in open(sp)]
    thr = {k: v["threshold_synthetic_dev"] for k, v in res["models"].items()}
    have = [k for k in MODELS if k in thr and all(k in r for r in rows)]
    eff = {k: {} for k in have}  # model -> note -> list of per-statement effects
    for r in rows:
        for k in have:
            s = r[k]
            eff[k].setdefault(r["note_id"], []).append(int(s["no_cue"] >= thr[k]) - int(s["control"] >= thr[k]))
    notes = sorted({r["note_id"] for r in rows})
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(notes), len(notes)) for _ in range(n_boot)]

    def stat(fn):
        val = fn(range(len(notes)))
        bs = [fn(d) for d in draws]
        return {"value": float(val), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}

    def mean_eff(k, idx):
        xs = [x for i in idx for x in eff[k][notes[i]]]
        return sum(xs) / len(xs) if xs else 0.0
    out = {"note": "flag-rate effect of deleting the timing words minus the effect of deleting as many other words; "
                   "DiD = trained model's effect minus the untrained Qwen's effect", "effect_vs_control": {}, "did_vs_untrained": {}}
    for k in have:
        out["effect_vs_control"][k] = stat(lambda idx, k=k: mean_eff(k, idx))
    if "zero" in have:
        for k in [k for k in have if k != "zero"]:
            out["did_vs_untrained"][k] = stat(lambda idx, k=k: mean_eff(k, idx) - mean_eff("zero", idx))
    res["contrasts"] = out
    (OUT / "shortcut_test_dev.json").write_text(json.dumps(res, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bert", "lora", "zero"], choices=list(MODELS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mlx-device", choices=["gpu", "cpu"], default="gpu",
                    help="device for the Qwen models (a 1.5B scorer is small; never run it next to a 70B model)")
    ap.add_argument("--contrasts-only", action="store_true",
                    help="no scoring: recompute the effect-vs-control and difference-in-differences intervals from the saved scores")
    a = ap.parse_args()
    if a.contrasts_only:
        print(json.dumps(contrasts(a.n_boot, a.seed), indent=1))
        return
    MLX_DEVICE["name"] = a.mlx_device

    rows = load_rows()
    with_cue, without_cue = [], []
    rng = random.Random(a.seed)
    for r in rows:
        sp = cue_spans(r["text"])
        if not sp:
            without_cue.append(r)
            continue
        no_cue = delete_spans(r["text"], sp)
        ctrl = control_text(r["text"], sp, rng)
        if len(no_cue.split()) < 3 or ctrl is None or len(ctrl.split()) < 3:
            continue
        with_cue.append({"r": r, "no_cue": no_cue, "control": ctrl,
                         "cue": " | ".join(r["text"][x:y] for x, y in sp)})
    variants = {"original": [x["r"] for x in with_cue],
                "no_cue": [{**x["r"], "text": x["no_cue"]} for x in with_cue],
                "control": [{**x["r"], "text": x["control"]} for x in with_cue],
                "without_cue_observed": without_cue}
    out_p = OUT / "shortcut_test_dev.json"
    old = json.loads(out_p.read_text()) if out_p.exists() else {}
    res = {"policy": "synthetic DEV only (gold INPATIENT_PLAN statements); no test split is read",
           "cue_families": list(IN_HOSPITAL), "n_inpatient_plans_dev": len(rows), "n_with_cue_used": len(with_cue),
           "n_without_cue": len(without_cue),
           "models": {k: v for k, v in (old.get("models") or {}).items() if old.get("n_with_cue_used") == len(with_cue)}}
    per_stmt = {x["r"]["statement_id"]: {"note_id": x["r"]["note_id"], "original": x["r"]["text"], "no_cue": x["no_cue"],
                                         "control": x["control"], "cue": x["cue"]} for x in with_cue}
    for key in a.models:
        folder, name = MODELS[key]
        cfg = json.loads((ROOT / "results" / "predictions" / folder / "config.json").read_text())
        thr = cfg["threshold_synthetic_dev"]
        t0 = time.time()
        fn = score_bert if key == "bert" else score_qwen
        sc = {v: fn(rs, folder) for v, rs in variants.items()}
        saved = {json.loads(l)["statement_id"]: json.loads(l)["score"] for l in open(ROOT / "results" / "predictions" / folder / "dev.jsonl")}
        orig_ids = [r["statement_id"] for r in variants["original"]] + [r["statement_id"] for r in without_cue]
        orig_sc = np.concatenate([sc["original"], sc["without_cue_observed"]])
        diff = [abs(float(s) - saved[i]) for i, s in zip(orig_ids, orig_sc) if i in saved]
        flags = {v: (s >= thr) for v, s in sc.items()}
        m = {"name": name, "threshold_synthetic_dev": thr, "minutes": round((time.time() - t0) / 60, 1),
             "reproduces_saved_dev_scores": {"n": len(diff), "max_abs_diff": max(diff) if diff else None}}
        for v in variants:
            f = flags[v]
            m[v] = {"k": int(f.sum()), "n": int(len(f)), "flag_rate": float(f.mean()) if len(f) else None,
                    "median_score": float(np.median(sc[v])) if len(sc[v]) else None}
        for v in ("no_cue", "control"):
            by_note: dict = defaultdict(lambda: [0, 0])
            for x, f0, f1 in zip(with_cue, flags["original"], flags[v]):
                by_note[x["r"]["note_id"]][0] += int(f1) - int(f0)
                by_note[x["r"]["note_id"]][1] += 1
            m[f"delta_{v}"] = {"value": float(flags[v].mean() - flags["original"].mean()), "ci95": boot_ci(by_note, a.n_boot)}
        res["models"][key] = m
        for x, s0, s1, s2 in zip(with_cue, sc["original"], sc["no_cue"], sc["control"]):
            per_stmt[x["r"]["statement_id"]][key] = {"original": float(s0), "no_cue": float(s1), "control": float(s2)}
        print(f"{name}: flag rate original {m['original']['flag_rate']:.3f} -> no cue {m['no_cue']['flag_rate']:.3f} "
              f"(control {m['control']['flag_rate']:.3f}); without a cue (observed) {m['without_cue_observed']['flag_rate']:.3f}; "
              f"max |score - saved| {m['reproduces_saved_dev_scores']['max_abs_diff']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1))  # models scored earlier on the same statements are kept
    sp = OUT / "shortcut_test_dev_statements.jsonl"
    prev = {json.loads(l)["statement_id"]: json.loads(l) for l in open(sp)} if sp.exists() else {}
    with open(sp, "w") as fh:
        for sid, d in per_stmt.items():
            keep = {k: v for k, v in prev.get(sid, {}).items() if k in MODELS and k not in d}
            fh.write(json.dumps({"statement_id": sid, **d, **keep}) + "\n")
    print(f"wrote {OUT / 'shortcut_test_dev.json'}")
    if {"bert", "lora", "zero"} <= set(res["models"]):
        contrasts(a.n_boot, a.seed)


if __name__ == "__main__":
    main()
