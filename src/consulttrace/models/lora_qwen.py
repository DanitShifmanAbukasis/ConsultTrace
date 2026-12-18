"""Qwen2.5-1.5B-Instruct + LoRA statement classifier (the proposal's second trained model; preliminary midterm run).

Same information as Bio_ClinicalBERT (section, statement, previous/next statement), asked as a yes/no question in the
model's chat template. Score = P("yes") / (P("yes") + P("no")) from the next-token logits after the assistant prompt.
This is the cleanest test of the research question: the SAME small LLM is also evaluated prompted zero/few-shot
(`llm_qwen2.5-1.5b_*`), so the only difference is training on our synthetic notes.

Training: mlx_lm LoRA (prompt masked; rank 8, scale 20, dropout 0 passed explicitly via a config file; top 16 layers;
lr 1e-4; batch 16; 1 epoch) on synthetic TRAIN only. Training set = every CRITICAL
statement, every planted look-alike, and a seeded 25% sample of the remaining statements (the boundary carries the
information; the dev threshold absorbs the changed prior). Validation loss on a seeded synthetic-dev sample.
Thresholds: max-F2 on synthetic DEV and on REAL DEV ("@realdev"), never on test data.

Matched zero-shot baseline (`--no-adapter`): the same model, prompt and scoring without any training
("qwen2.5-1.5b_yesno_zero"); thresholds are chosen on dev exactly like for the trained models.

Scoring precision (protocol v2.1 §12). The v1 runs scored the model as loaded (bf16 weights) in right-padded,
length-sorted batches of 16: a statement's score then depends on its batch. `--score-dtype float32` (the default for every
new run) upcasts every floating-point parameter (base weights and LoRA) to float32 before scoring AND sets
MLX_ENABLE_TF32=0 for the scoring process: on this machine's GPU (Apple M5 Max, neural accelerators) MLX otherwise runs
float32 GEMMs as TF32 (relative error ~1e-3), which keeps a batch dependence. `--score-dtype bfloat16
--score-batch-size 16` reproduces the v1 scoring. `--invariance-check N` measures one configuration per process
(MLX fixes the TF32 setting at its first matmul).

Final-milestone options (training-set logic in consulttrace.data.ablation; the defaults reproduce v1 training):
  --adapter-from NAME     score results/checkpoints/NAME/adapter under a new --name (no training; NAME's folders are read
                          only; provenance with SHA-256 in <out-root>/checkpoints/<name>/adapter_source.json)
  --no-adapter            the matched zero-shot twin under any --name (no training, no training data written)
  --synthetic-data PATH   another synthetic statements file (data v2); synthetic test splits it lacks are scored from v1
  --train-filter L_without|L_with|R1|R2 [--match-seed 2026]
                          look-alike ablation matched on the realized examples / relabelling ablation
  --add-real-fold {1,2} --real-train-labels panel_dev
                          S cross-fit: that fold's real_dev notes go through the builder (all positives, all non-OTHER
                          look-alike types, other_frac of OTHER); the @realdev threshold uses the other fold only
  --add-pool-labels NAME  D, LLM distillation (amendment 5): the teacher-labelled pool rows
                          (data/processed/pool_statements_<NAME>.jsonl; a .jsonl path is used as is) go through the builder
                          like the S rows (teacher labels are CRITICAL/OTHER only: all positives, other_frac of the rest);
                          thresholds as for v1 (@realdev: all 20 real_dev notes); excludes --add-real-fold
  --score-splits dev,real_dev,real_test
                          score and write only these splits (default: all six; dev and real_dev are mandatory); amendment 5
                          lora_scoring_scope for tuning, S, D and v2-seed runs; recorded as `scored_splits` in the log
                          and the prediction config
  --oversample-types INPATIENT_PLAN,DONE_INPATIENT --oversample-factor 3
                          each planted look-alike of those types appears 3 times in the realized training set
  --smoke --out-root DIR  ~300 train statements, <= 64 rows per evaluation split (real_test is never scored), <= 5
                          iterations; every output under DIR

Usage:
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora --epochs 1 --seed 13 \\
        --score-dtype bfloat16                                            # = the v1 run
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_yesno_zero_fp32 --no-adapter
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora_fp32_s13 \\
        --adapter-from qwen2.5-1.5b_lora --seed 13
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name lora_Lwith_v1_s13 --seed 13 --train-filter L_with
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name lora_D_s13 --seed 13 --add-pool-labels llama70b \\
        --score-splits dev,real_dev,real_test
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from consulttrace.baselines.run_classic import REAL_SPLITS, SYN_SPLITS, best_f2_threshold, write_preds
from consulttrace.data.ablation import (HARD_TYPES, MATCH_SEED, RESULTS, SMOKE_EVAL, SMOKE_LORA_ITERS, SMOKE_TRAIN,
                                        SYNTHETIC_DEFAULT, TRAIN_FILTERS, file_sha256, fold_record, heldout_index,
                                        ids_sha256, load_data, load_pool_rows, load_real_fold, lora_iters, lora_realized,
                                        out_root, parse_types, pool_record, rel, smoke_eval, smoke_sample, v1_selection)

ROOT = Path(__file__).resolve().parents[3]
QUESTION = ("Question: is the STATEMENT a recommendation that the primary-care physician must act on after discharge "
            "(new or changed long-term medication, outpatient test, follow-up visit or referral, post-discharge monitoring, "
            "restriction or warning)? Answer yes or no.")


def prompt(r: dict) -> str:
    def cut(t: str, n: int) -> str:
        t = (t or "").strip()
        return t if len(t) <= n else t[:n] + " …"
    return (f"Hospital consultation note - one statement with its context.\n"
            f"Section: {(r.get('section') or 'none').strip()}\n"
            f"Previous statement: {cut(r.get('prev_text', ''), 300) or '-'}\n"
            f"STATEMENT: {cut(r['text'], 700)}\n"
            f"Next statement: {cut(r.get('next_text', ''), 300) or '-'}\n\n{QUESTION}")


def to_example(r: dict) -> dict:
    return {"prompt": prompt(r), "completion": "yes" if r["binary"] else "no"}


SCORE_SPLITS = tuple(SYN_SPLITS + REAL_SPLITS)   # every split a LoRA / twin run can score (the default)
REQUIRED_SCORE_SPLITS = ("dev", "real_dev")      # validation sample and both thresholds come from these


def parse_score_splits(spec: str) -> list[str]:
    """--score-splits: comma list from SCORE_SPLITS, returned in that order; dev and real_dev are mandatory (amendment 5
    lora_scoring_scope: tuning, S, D and v2-seed runs score dev, real_dev and real_test only)."""
    want = [s.strip() for s in (spec or "").split(",") if s.strip()]
    bad = sorted(set(want) - set(SCORE_SPLITS))
    if bad:
        raise SystemExit(f"--score-splits: unknown split(s) {bad}; choose from {', '.join(SCORE_SPLITS)}")
    missing = [s for s in REQUIRED_SCORE_SPLITS if s not in want]
    if missing:
        raise SystemExit(f"--score-splits must include {' and '.join(REQUIRED_SCORE_SPLITS)} (missing: {', '.join(missing)})")
    return [s for s in SCORE_SPLITS if s in want]


def build_training_set(train: list[dict], dev: list[dict], seed: int, other_frac: float, n_valid: int) -> tuple[list, list]:
    """The v1 training and validation examples (ablation.v1_selection: unchanged algorithm, same random sequence)."""
    keep, valid = v1_selection(train, dev, seed, other_frac, n_valid)
    return [to_example(r) for r in keep], [to_example(r) for r in valid]


YES = ("yes", "Yes", " yes", " Yes", "YES")
NO = ("no", "No", " no", " No", "NO")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _report_line(line: str) -> str | None:
    """An mlx_lm progress row worth keeping (iteration: train or val loss; adapter save; warning or error), ANSI-free."""
    s = _ANSI.sub("", line).strip()
    keep = re.match(r"^\d+\s+(val\s+)?\d", s) or s.startswith("save") or "error" in s.lower() or "warning" in s.lower()
    return s if keep else None


def _first_ids(tok, words) -> list[int]:
    return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})


def score(model, tok, rows: list[dict], bs: int = 16, mass: list | None = None) -> np.ndarray:
    """P(yes) = sigmoid(logsumexp(yes variants) - logsumexp(no variants)) at the first answer position.

    Variants (yes/Yes/ yes/...) are pooled for BOTH the trained and the zero-shot model, so the untrained model is not
    penalised for answering "Yes" instead of "yes". If `mass` is a list, the probability mass on all variants is appended
    (a check that the model really answers yes/no at that position)."""
    import mlx.core as mx
    # Length-sorted batches create a new array shape almost every batch; MLX keeps freed buffers in its cache (default
    # limit = the memory limit), so a float32 scoring of ~60k statements grew to ~100 GB. Capping the cache and clearing
    # it periodically bounds memory without changing any computed value.
    mx.set_cache_limit(int(float(os.environ.get("CT_MLX_CACHE_GB", "4")) * 1024 ** 3))
    yes, no = mx.array(_first_ids(tok, YES)), mx.array(_first_ids(tok, NO))
    enc = [tok.apply_chat_template([{"role": "user", "content": prompt(r)}], add_generation_prompt=True, return_dict=False)
           for r in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = np.argsort([len(e) for e in enc])
    out = np.zeros(len(enc), dtype=np.float64)
    for b in range(0, len(order), bs):
        if b and b % (50 * bs) == 0:
            mx.clear_cache()
        idx = order[b:b + bs]
        lens = [len(enc[i]) for i in idx]
        arr = np.full((len(idx), max(lens)), pad, dtype=np.int32)
        for j, i in enumerate(idx):
            arr[j, :lens[j]] = enc[i]  # right padding: causal attention keeps real positions unaffected
        h = model.model(mx.array(arr))
        H = h.shape[-1]
        last = mx.take_along_axis(h, mx.broadcast_to((mx.array(lens) - 1)[:, None, None], (len(idx), 1, H)), axis=1)[:, 0, :]
        logits = (model.model.embed_tokens.as_linear(last) if model.args.tie_word_embeddings else model.lm_head(last)).astype(mx.float32)
        ly = mx.logsumexp(mx.take(logits, yes, axis=1), axis=-1)
        ln = mx.logsumexp(mx.take(logits, no, axis=1), axis=-1)
        p = mx.sigmoid(ly - ln)
        if mass is not None:
            lse = mx.logsumexp(logits, axis=-1)
            m = mx.exp(mx.logaddexp(ly, ln) - lse)
            mx.eval(m)
            mass.extend(np.array(m).tolist())
        mx.eval(p)
        out[idx] = np.array(p)
    return out


def configure_precision(score_dtype: str) -> dict:
    """Call before MLX's first matmul in this process (MLX reads MLX_ENABLE_TF32 once, default 1). float32: true float32
    GEMMs (MLX_ENABLE_TF32=0): on Apple GPUs with neural accelerators (here an M5 Max) MLX otherwise runs float32 GEMMs
    as TF32 (relative error ~1e-3), which brings the batch dependence back. An explicit MLX_ENABLE_TF32 in the environment
    wins (diagnostics). bfloat16: environment untouched (the v1 scoring)."""
    user = os.environ.get("MLX_ENABLE_TF32")
    if score_dtype == "float32" and user is None:
        os.environ["MLX_ENABLE_TF32"] = "0"
    if score_dtype == "float32" and os.environ["MLX_ENABLE_TF32"] != "0":
        print("warning: float32 scoring with TF32 GEMMs (MLX_ENABLE_TF32 set by the user): not batch-invariant", flush=True)
    return {"MLX_ENABLE_TF32": os.environ.get("MLX_ENABLE_TF32", "unset (MLX default 1 = TF32 on)"), "set_by_user": user is not None}


def set_score_dtype(model, score_dtype: str) -> dict:
    """float32: upcast every floating-point parameter (base weights and LoRA) to float32, so the whole forward runs in
    float32 and a statement's score no longer depends on its batch (with configure_precision: no TF32 GEMMs).
    bfloat16: the model exactly as loaded (bf16 base weights, float32 LoRA; the v1 scoring). Returns the parameter dtype
    counts at scoring time."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    if score_dtype == "float32":
        model.set_dtype(mx.float32)
    elif score_dtype != "bfloat16":
        raise ValueError(f"unknown score dtype {score_dtype!r}")
    return dict(sorted(Counter(str(v.dtype).replace("mlx.core.", "") for _, v in tree_flatten(model.parameters())).items()))


def invariance_check(model, tok, rows: list[dict], bs: int = 16, warmup: int = 16) -> tuple[dict, dict]:
    """Scores `rows` at batch size `bs` and at 1 with the model as configured: |Δp| between the two and seconds per 100
    statements (after a warm-up pass per batch size)."""
    p, sec = {}, {}
    for b in (bs, 1):
        score(model, tok, rows[:warmup], bs=b)
        t = time.perf_counter()
        p[b] = score(model, tok, rows, bs=b)
        sec[b] = time.perf_counter() - t
    d = np.abs(p[bs] - p[1])
    return {f"batch_{bs}_vs_1": {"max_abs_dp": float(d.max()), "mean_abs_dp": float(d.mean()),
                                 "p99_abs_dp": float(np.quantile(d, 0.99)), "n_identical": int((d == 0).sum())},
            "seconds_per_100_statements": {f"batch_{b}": round(100 * sec[b] / len(rows), 3) for b in (bs, 1)}}, p


def _adapter_provenance(name: str) -> dict:
    src = RESULTS / "checkpoints" / name / "adapter"
    files = ("adapters.safetensors", "adapter_config.json")
    missing = [f for f in files if not (src / f).exists()]
    if missing:
        raise SystemExit(f"--adapter-from {name}: {rel(src)} lacks {missing}")
    cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    prov = {"adapter_from": name, "adapter_dir": rel(src), "sha256": {f: file_sha256(src / f) for f in files},
            "adapter_training": {k: cfg.get(k) for k in ("model", "iters", "batch_size", "learning_rate", "num_layers",
                                                         "lora_parameters", "seed", "mask_prompt", "max_seq_length")}}
    src_log = RESULTS / "experiment_logs" / f"{name}.json"
    if src_log.exists():
        prov["source_run_config"] = json.loads(src_log.read_text(encoding="utf-8")).get("config")
    return prov


def _invariance(a, out: Path, repo: str, by_split: dict, data_info: dict) -> None:
    """--invariance-check N: N seeded real_dev statements (dev only) scored at --score-batch-size and at 1 with the
    configuration of --score-dtype (one per process: MLX fixes its TF32 setting at the first matmul), and compared with
    the stored v1 real_dev scores of --adapter-from. Writes one log (with the scores), no predictions."""
    if not (a.adapter_from or a.no_adapter):
        raise SystemExit("--invariance-check needs --adapter-from NAME or --no-adapter")
    rd = by_split["real_dev"]
    rows = [rd[i] for i in sorted(random.Random(a.seed).sample(range(len(rd)), min(a.invariance_check, len(rd))))]
    prov = _adapter_provenance(a.adapter_from) if a.adapter_from else None
    precision = configure_precision(a.score_dtype)
    from mlx_lm import load
    model, tok = load(repo) if a.no_adapter else load(repo, adapter_path=str(RESULTS / "checkpoints" / a.adapter_from / "adapter"))
    model.eval()
    dtypes = set_score_dtype(model, a.score_dtype)
    res, p = invariance_check(model, tok, rows, a.score_batch_size)
    stored = RESULTS / "predictions" / (a.adapter_from or "") / "real_dev.jsonl"
    if a.adapter_from and stored.exists():
        v1 = {}
        for line in open(stored, encoding="utf-8"):
            r = json.loads(line)
            v1[r["statement_id"]] = r["score"]
        s = np.array([v1[r["statement_id"]] for r in rows])
        res["stored_v1_real_dev_scores"] = {
            "file": rel(stored), "note": "v1: bf16, length-sorted batches of 16 over all real_dev statements",
            **{f"max_abs_dp_vs_batch_{b}": float(np.abs(s - p[b]).max()) for b in p}}
    log = {"what": "batch-invariance check of LoRA/Qwen scoring (protocol v2.1 §12)", "config": vars(a), "repo": repo,
           "data": data_info, "adapter_source": prov, "score_dtype": a.score_dtype, "precision": precision,
           "param_dtypes_at_scoring": dtypes,
           "statements": {"split": "real_dev", "n": len(rows), "notes": len({r["note_id"] for r in rows}),
                          "sample": f"random.Random({a.seed}).sample of the real_dev rows, file order",
                          "ids_sha256": ids_sha256(rows)}, **res,
           "scores": {"statement_ids": [r["statement_id"] for r in rows], **{f"batch_{b}": p[b].tolist() for b in p}}}
    (out / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (out / "experiment_logs" / f"{a.name}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k not in ("config", "adapter_source", "scores")}, indent=1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="qwen2.5-1.5b_lora")
    ap.add_argument("--model", default="qwen2.5-1.5b", help="key in configs/models.yaml")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--other-frac", type=float, default=0.25)
    ap.add_argument("--n-valid", type=int, default=800)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--real-labels", default="silver")
    ap.add_argument("--train-filter", default="", choices=TRAIN_FILTERS,
                    help="'' = v1; 'no_distractors' = legacy unmatched ablation; L_without / L_with = look-alike ablation "
                         "matched on the realized training examples; R1 / R2 = relabelling ablation")
    ap.add_argument("--skip-train", action="store_true", help="score with the existing adapter of --name")
    ap.add_argument("--no-adapter", action="store_true", help="matched zero-shot baseline: score the base model, no training")
    g = ap.add_argument_group("final milestone (defaults reproduce the v1 training)")
    g.add_argument("--synthetic-data", default=SYNTHETIC_DEFAULT, help="synthetic statements file (data v2: ..._v2.jsonl)")
    g.add_argument("--match-seed", type=int, default=MATCH_SEED, help="seed of the L_with fill and of the R2 draw")
    g.add_argument("--add-real-fold", type=int, choices=(1, 2), help="S: add the real_dev notes of this fold to training")
    g.add_argument("--real-train-labels", default="panel_dev", help="labels of the added rows: real_statements_<X>.jsonl")
    g.add_argument("--add-pool-labels", metavar="NAME_OR_PATH",
                   help="D: add every pool statement with its teacher label (data/processed/pool_statements_<NAME>.jsonl, or "
                        "a .jsonl path) through the builder like S rows; real-dev threshold as for v1; excludes --add-real-fold")
    g.add_argument("--oversample-types", default=HARD_TYPES, help="planted look-alike types for --oversample-factor")
    g.add_argument("--oversample-factor", type=int, default=1, help="> 1: those planted look-alikes appear this many times")
    g.add_argument("--score-dtype", choices=("float32", "bfloat16"), default="float32",
                   help="float32 = parameters upcast before scoring (batch-invariant); bfloat16 = as loaded (the v1 scoring)")
    g.add_argument("--score-batch-size", type=int, default=16)
    g.add_argument("--score-splits", default=",".join(SCORE_SPLITS),
                   help="comma list of the splits to score and write (dev and real_dev mandatory; default: all = %(default)s)")
    g.add_argument("--adapter-from", metavar="NAME", help="score results/checkpoints/NAME/adapter under --name (no training)")
    g.add_argument("--invariance-check", type=int, default=0, metavar="N",
                   help="with --adapter-from/--no-adapter: batch-invariance check on N real_dev statements, then exit")
    g.add_argument("--smoke", action="store_true", help="tiny run for plumbing checks (needs --out-root outside results/)")
    g.add_argument("--out-root", help="root of checkpoints/, predictions/, experiment_logs/ (default: results/)")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    scored = parse_score_splits(a.score_splits)
    if a.add_pool_labels and a.add_real_fold:
        raise SystemExit("--add-pool-labels (D) and --add-real-fold (S) exclude each other")
    out = out_root(a.out_root, a.smoke)
    if a.adapter_from and a.no_adapter:
        raise SystemExit("--adapter-from and --no-adapter exclude each other")
    if a.adapter_from == a.name:
        raise SystemExit("--adapter-from needs a NEW --name: the source run's folders are never written")
    if (a.adapter_from or a.no_adapter) and (a.train_filter or a.add_real_fold or a.add_pool_labels or a.oversample_factor != 1
                                             or a.skip_train):
        raise SystemExit("--adapter-from / --no-adapter train nothing: drop the training options")
    oversample_types = parse_types(a.oversample_types)
    random.seed(a.seed); np.random.seed(a.seed)
    repo = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["generators"][a.model]["repo"]
    syn, by_split, data_info = load_data(a.synthetic_data, a.real_labels, [s for s in SYN_SPLITS if s in scored],
                                         [s for s in REAL_SPLITS if s in scored])
    if a.invariance_check:
        return _invariance(a, out, repo, by_split, data_info)
    train = [r for r in syn if r["split"] == "train"]
    real_add, fold = load_real_fold(a.add_real_fold, a.real_train_labels) if a.add_real_fold else ([], None)
    pool = None
    if a.add_pool_labels:  # D: the teacher-labelled pool rows take the place of the S rows (no fold: v1 thresholds)
        real_add, pool = load_pool_rows(a.add_pool_labels)
    if a.smoke:
        train = smoke_sample(train, SMOKE_TRAIN, a.seed)
        real_add = smoke_sample(real_add, SMOKE_EVAL, a.seed)
        by_split = smoke_eval(by_split, a.seed)
        if fold:
            fold["n_rows_after_smoke_sampling"] = len(real_add)
        if pool:
            pool["n_rows_after_smoke_sampling"] = len(real_add)
    work = out / "checkpoints" / a.name
    log = {"config": vars(a), "repo": repo, "data": data_info, "scored_splits": list(by_split)}
    t0 = time.time()
    prov = None
    if a.no_adapter:
        adapter = None
        log["mode"] = "zero-shot yes/no scoring (no adapter)"
    elif a.adapter_from:
        prov = _adapter_provenance(a.adapter_from)
        adapter = RESULTS / "checkpoints" / a.adapter_from / "adapter"
        work.mkdir(parents=True, exist_ok=True)
        (work / "adapter_source.json").write_text(json.dumps(prov, indent=1))
        log.update({"mode": f"scoring the adapter of {a.adapter_from} (no training)", "adapter_source": prov})
    else:
        data_dir, adapter = work / "data", work / "adapter"
        data_dir.mkdir(parents=True, exist_ok=True)
        tr_rows, va_rows, tinfo = lora_realized(train, by_split["dev"], seed=a.seed, other_frac=a.other_frac,
                                                n_valid=a.n_valid, train_filter=a.train_filter, match_seed=a.match_seed,
                                                oversample_types=oversample_types, oversample_factor=a.oversample_factor,
                                                real_rows=real_add)
        tr, va = [to_example(r) for r in tr_rows], [to_example(r) for r in va_rows]
        for fn, rows in (("train.jsonl", tr), ("valid.jsonl", va)):
            with open(data_dir / fn, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (work / "realized_ids.json").write_text(json.dumps({"train": [r["statement_id"] for r in tr_rows],
                                                            "valid": [r["statement_id"] for r in va_rows]}))
        iters = lora_iters(len(tr), a.epochs, a.batch_size)
        if a.smoke:
            iters = min(iters, SMOKE_LORA_ITERS)
        # one intermediate adapter per pass over the data when epochs > 1 (mlx_lm drops the last partial batch of a pass);
        # the adapter scored is always the final one, as in v1
        save_every = max(100, iters // 2) if a.epochs <= 1 else max(1, len(tr) // a.batch_size)
        log.update({"n_train_examples": len(tr), "n_pos": sum(r["completion"] == "yes" for r in tr), "n_valid": len(va),
                    "iters": iters, "save_every": save_every, "train_set": tinfo, "real_fold": fold, **pool_record(pool)})
        if not a.skip_train:
            lora_cfg = work / "lora_config.yaml"
            lora_cfg.write_text(yaml.safe_dump({"lora_parameters": {"rank": a.rank, "scale": a.scale, "dropout": a.dropout}}))
            cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(lora_cfg), "--model", repo, "--train", "--data",
                   str(data_dir), "--adapter-path", str(adapter), "--iters", str(iters), "--batch-size", str(a.batch_size),
                   "--learning-rate", str(a.lr), "--num-layers", str(a.num_layers), "--mask-prompt", "--max-seq-length", "512",
                   "--seed", str(a.seed), "--steps-per-report", "50", "--steps-per-eval", str(max(100, iters // 5)),
                   "--val-batches", "25", "--save-every", str(save_every)]
            print("+", " ".join(cmd), flush=True)
            with open(work / "train.log", "w") as fh:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    fh.write(line); fh.flush()
                    if _report_line(line):
                        print(_report_line(line), flush=True)
                if proc.wait() != 0:
                    raise SystemExit(f"LoRA training failed (see {work / 'train.log'})")
            log["train_minutes"] = (time.time() - t0) / 60
            log["train_log"] = [s for s in map(_report_line, open(work / "train.log", errors="replace")) if s]
            log["adapter_files"] = sorted(f.name for f in adapter.glob("*.safetensors"))
        log["scored_adapter"] = {"file": rel(adapter / "adapters.safetensors"), "note": "final weights (as in v1)",
                                 "sha256": file_sha256(adapter / "adapters.safetensors")}
    log["precision"] = configure_precision(a.score_dtype)  # after training: the mlx_lm subprocess keeps the v1 environment
    from mlx_lm import load
    model, tok = load(repo) if adapter is None else load(repo, adapter_path=str(adapter))
    model.eval()
    log.update({"score_dtype": a.score_dtype, "score_batch_size": a.score_batch_size,
                "param_dtypes_at_scoring": set_score_dtype(model, a.score_dtype)})
    t1 = time.time()
    scores, masses = {}, {}
    for sp, rows in by_split.items():
        ms: list = []
        scores[sp] = score(model, tok, rows, bs=a.score_batch_size, mass=ms)
        masses[sp] = float(np.mean(ms)) if ms else None
    log["score_minutes"] = (time.time() - t1) / 60
    log["yes_no_probability_mass"] = masses  # share of next-token probability on the yes/no variants (diagnostic)
    gold_dev = np.array([r["binary"] for r in by_split["dev"]])
    thr = best_f2_threshold(scores["dev"], gold_dev)
    thr_r, extra = None, {**fold_record(fold), **pool_record(pool)}
    if "real_dev" in scores:  # S runs: max-F2 on the held-out fold only (the training fold's scores are in-sample)
        rd = by_split["real_dev"]
        idx = heldout_index(rd, fold)
        thr_r = best_f2_threshold(scores["real_dev"][idx], np.array([rd[i]["binary"] for i in idx]))
    from sklearn.metrics import average_precision_score
    log.update({"threshold": thr, "threshold_realdev": thr_r, "dev_pr_auc": float(average_precision_score(gold_dev, scores["dev"])),
                **extra})
    write_preds(a.name, by_split, scores, thr, thr_r, {"model": a.name, "base": repo, **vars(a), **extra,
                                                        "scored_splits": list(by_split),
                                                        **({"adapter_source": prov} if prov else {})},
                pred_root=out / "predictions")
    (out / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (out / "experiment_logs" / f"{a.name}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k not in ("config", "train_log", "adapter_source")}, indent=1))


if __name__ == "__main__":
    main()
