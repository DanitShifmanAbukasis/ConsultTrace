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

Batched bf16 inference with right padding: logits are within ~0.13 of single-sequence inference (rank correlation
0.99 on real-dev statements); batch size 1 reproduces the single-sequence forward exactly.

Usage:
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_lora --epochs 1 --seed 13
    PYTHONPATH=src .venv/bin/python -u -m consulttrace.models.lora_qwen --name qwen2.5-1.5b_yesno_zero --no-adapter
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from consulttrace.baselines.run_classic import REAL_SPLITS, SYN_SPLITS, best_f2_threshold, write_preds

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


def build_training_set(train: list[dict], dev: list[dict], seed: int, other_frac: float, n_valid: int) -> tuple[list, list]:
    rng = random.Random(seed)
    keep = [r for r in train if r["binary"] or r["planted"] or rng.random() < other_frac]
    rng.shuffle(keep)
    valid = rng.sample(dev, min(n_valid, len(dev)))
    to = lambda r: {"prompt": prompt(r), "completion": "yes" if r["binary"] else "no"}  # noqa: E731
    return [to(r) for r in keep], [to(r) for r in valid]


YES = ("yes", "Yes", " yes", " Yes", "YES")
NO = ("no", "No", " no", " No", "NO")


def _first_ids(tok, words) -> list[int]:
    return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})


def score(model, tok, rows: list[dict], bs: int = 16, mass: list | None = None) -> np.ndarray:
    """P(yes) = sigmoid(logsumexp(yes variants) - logsumexp(no variants)) at the first answer position.

    Variants (yes/Yes/ yes/...) are pooled for BOTH the trained and the zero-shot model, so the untrained model is not
    penalised for answering "Yes" instead of "yes". If `mass` is a list, the probability mass on all variants is appended
    (a check that the model really answers yes/no at that position)."""
    import mlx.core as mx
    yes, no = mx.array(_first_ids(tok, YES)), mx.array(_first_ids(tok, NO))
    enc = [tok.apply_chat_template([{"role": "user", "content": prompt(r)}], add_generation_prompt=True, return_dict=False)
           for r in rows]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = np.argsort([len(e) for e in enc])
    out = np.zeros(len(enc), dtype=np.float64)
    for b in range(0, len(order), bs):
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


def main() -> None:
    ap = argparse.ArgumentParser()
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
    ap.add_argument("--train-filter", default="", help="'no_distractors' = drop planted distractor statements from train (ablation)")
    ap.add_argument("--skip-train", action="store_true", help="score with an existing adapter")
    ap.add_argument("--no-adapter", action="store_true", help="matched zero-shot baseline: score the base model, no training")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed)
    repo = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["generators"][a.model]["repo"]
    syn = [json.loads(l) for l in open(ROOT / "data" / "processed" / "synthetic_statements.jsonl")]
    real = [json.loads(l) for l in open(ROOT / "data" / "processed" / f"real_statements_{a.real_labels}.jsonl")]
    train = [r for r in syn if r["split"] == "train"]
    if a.train_filter == "no_distractors":
        train = [r for r in train if not (r["planted"] and not r["binary"])]
    by_split = {sp: [r for r in syn if r["split"] == sp] for sp in SYN_SPLITS}
    by_split.update({sp: [r for r in real if r["split"] == sp] for sp in REAL_SPLITS})
    by_split = {k: v for k, v in by_split.items() if v}
    work = ROOT / "results" / "checkpoints" / a.name
    data_dir, adapter = work / "data", work / "adapter"
    data_dir.mkdir(parents=True, exist_ok=True)
    tr, va = build_training_set(train, by_split["dev"], a.seed, a.other_frac, a.n_valid)
    for fn, rows in (("train.jsonl", tr), ("valid.jsonl", va)):
        with open(data_dir / fn, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    iters = max(1, math.ceil(a.epochs * len(tr) / a.batch_size))
    log = {"config": vars(a), "repo": repo, "n_train_examples": len(tr), "n_pos": sum(r["completion"] == "yes" for r in tr),
           "n_valid": len(va), "iters": iters}
    t0 = time.time()
    if a.no_adapter:
        log["mode"] = "zero-shot yes/no scoring (no adapter)"
    elif not a.skip_train:
        lora_cfg = work / "lora_config.yaml"
        lora_cfg.write_text(yaml.safe_dump({"lora_parameters": {"rank": a.rank, "scale": a.scale, "dropout": a.dropout}}))
        cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(lora_cfg), "--model", repo, "--train", "--data", str(data_dir),
               "--adapter-path", str(adapter), "--iters", str(iters), "--batch-size", str(a.batch_size),
               "--learning-rate", str(a.lr), "--num-layers", str(a.num_layers), "--mask-prompt", "--max-seq-length", "512",
               "--seed", str(a.seed), "--steps-per-report", "50", "--steps-per-eval", str(max(100, iters // 5)),
               "--val-batches", "25", "--save-every", str(max(100, iters // 2))]
        print("+", " ".join(cmd), flush=True)
        with open(work / "train.log", "w") as fh:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                fh.write(line); fh.flush()
                if "loss" in line.lower() or "error" in line.lower():
                    print(line.rstrip(), flush=True)
            if proc.wait() != 0:
                raise SystemExit(f"LoRA training failed (see {work / 'train.log'})")
        log["train_minutes"] = (time.time() - t0) / 60
        log["train_log"] = [l.strip() for l in open(work / "train.log") if "loss" in l.lower()]
    from mlx_lm import load
    model, tok = load(repo) if a.no_adapter else load(repo, adapter_path=str(adapter))
    model.eval()
    t1 = time.time()
    scores, masses = {}, {}
    for sp, rows in by_split.items():
        ms: list = []
        scores[sp] = score(model, tok, rows, mass=ms)
        masses[sp] = float(np.mean(ms)) if ms else None
    log["score_minutes"] = (time.time() - t1) / 60
    log["yes_no_probability_mass"] = masses  # share of next-token probability on the yes/no variants (diagnostic)
    gold_dev = np.array([r["binary"] for r in by_split["dev"]])
    thr = best_f2_threshold(scores["dev"], gold_dev)
    thr_r = best_f2_threshold(scores["real_dev"], np.array([r["binary"] for r in by_split["real_dev"]])) if "real_dev" in scores else None
    from sklearn.metrics import average_precision_score
    log.update({"threshold": thr, "threshold_realdev": thr_r, "dev_pr_auc": float(average_precision_score(gold_dev, scores["dev"]))})
    write_preds(a.name, by_split, scores, thr, thr_r, {"model": a.name, "base": repo, **{k: v for k, v in vars(a).items()}})
    (ROOT / "results" / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "experiment_logs" / f"{a.name}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k not in ("config", "train_log")}, indent=1))


if __name__ == "__main__":
    main()
