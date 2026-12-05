"""Bio_ClinicalBERT statement classifier (the course-required trained model; preliminary run for the midterm).

Input per statement:  [CLS] <section> | <statement> [SEP] <previous statement> ... <next statement> [SEP]
Loss: class-weighted cross-entropy (positives are ~5-8% of statements). Trained on synthetic TRAIN only.
Model selection: best epoch by PR-AUC on synthetic DEV. Thresholds: max-F2 on synthetic DEV (and on REAL DEV
for the "@realdev" variant), never on test data.

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.models.bert_classifier --name bioclinicalbert --epochs 3 --seed 13
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from consulttrace.baselines.run_classic import REAL_SPLITS, SYN_SPLITS, best_f2_threshold, write_preds

ROOT = Path(__file__).resolve().parents[3]


class StmtDS(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        a = f"{(r.get('section') or 'NONE').lower()} | {r['text']}"
        b = f"{r.get('prev_text', '')} [...] {r.get('next_text', '')}"
        return {"a": a, "b": b, "y": int(r["binary"])}


def collate(tok, max_len: int):
    def fn(batch: list[dict]) -> dict:
        a, b = [x["a"] for x in batch], [x["b"] for x in batch]
        try:  # normal case: keep the whole statement, cut the neighbour context
            enc = tok(a, b, truncation="only_second", max_length=max_len, padding=True, return_tensors="pt")
        except Exception:  # a statement alone exceeds max_len (rare, long real statements): cut the longer side first.
            # Not identical to only_second in general (longest_first starts cutting the statement once it is the longer
            # side); for the one batch where this ran (real_test, mts-4569#9) every other item matched.
            enc = tok(a, b, truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([x["y"] for x in batch])
        return enc
    return fn


@torch.no_grad()
def predict(model, tok, rows: list[dict], device, max_len: int, bs: int = 128) -> np.ndarray:
    model.eval()
    dl = DataLoader(StmtDS(rows), batch_size=bs, shuffle=False, collate_fn=collate(tok, max_len))
    out = []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        logits = model(**b).logits.float()
        out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _predict_only(a, ckpt: Path, tok, by_split: dict, device, n_train: int, n_pos: int) -> None:
    if not (ckpt / "config.json").exists():
        raise SystemExit(f"--predict-only: no checkpoint in {ckpt}")
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    scores = {sp: predict(model, tok, rows, device, a.max_len) for sp, rows in by_split.items()}
    gold_dev = np.array([r["binary"] for r in by_split["dev"]])
    thr = best_f2_threshold(scores["dev"], gold_dev)
    thr_r = best_f2_threshold(scores["real_dev"], np.array([r["binary"] for r in by_split["real_dev"]])) if "real_dev" in scores else None
    pr = float(average_precision_score(gold_dev, scores["dev"]))
    write_preds(a.name, by_split, scores, thr, thr_r, {"model": a.name, "base": a.base, "best_epoch": None, "dev_pr_auc": pr,
                                                        "recovered_by_predict_only": True, **{k: v for k, v in vars(a).items()}})
    log = {"config": vars(a), "device": str(device), "n_train": n_train, "n_pos": n_pos, "predict_only": True,
           "checkpoint": str(ckpt.relative_to(ROOT)), "dev_pr_auc_of_checkpoint": pr, "threshold": thr, "threshold_realdev": thr_r,
           "note": "training ran in run_midterm_experiments.sh (epoch log in logs/experiments_laneA.log); its prediction step "
                   "crashed on a statement longer than max_len and the saved best-epoch checkpoint was scored with --predict-only"}
    (ROOT / "results" / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "experiment_logs" / f"{a.name}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "config"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="bioclinicalbert")
    ap.add_argument("--base", default="emilyalsentzer/Bio_ClinicalBERT")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--real-labels", default="silver")
    ap.add_argument("--train-filter", default="", help="'no_distractors' = drop planted distractor statements from train (ablation)")
    ap.add_argument("--device", default="auto", help="auto (MPS if available) | cpu | mps")
    ap.add_argument("--predict-only", action="store_true",
                    help="skip training: score every split with the saved checkpoint results/checkpoints/<name> (recovery after a "
                         "crash in the prediction step; the training log stays in logs/)")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(("mps" if torch.backends.mps.is_available() else "cpu") if a.device == "auto" else a.device)
    syn = [json.loads(l) for l in open(ROOT / "data" / "processed" / "synthetic_statements.jsonl")]
    real = [json.loads(l) for l in open(ROOT / "data" / "processed" / f"real_statements_{a.real_labels}.jsonl")]
    train = [r for r in syn if r["split"] == "train"]
    if a.train_filter == "no_distractors":
        train = [r for r in train if not (r["planted"] and not r["binary"])]
    by_split = {sp: [r for r in syn if r["split"] == sp] for sp in SYN_SPLITS}
    by_split.update({sp: [r for r in real if r["split"] == sp] for sp in REAL_SPLITS})
    by_split = {k: v for k, v in by_split.items() if v}
    tok = AutoTokenizer.from_pretrained(a.base)
    n_pos = sum(r["binary"] for r in train)
    ckpt = ROOT / "results" / "checkpoints" / a.name
    if a.predict_only:
        return _predict_only(a, ckpt, tok, by_split, device, len(train), n_pos)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=2).to(device)
    w_pos = min(10.0, (len(train) - n_pos) / max(1, n_pos))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], device=device))
    dl = DataLoader(StmtDS(train), batch_size=a.batch_size, shuffle=True, collate_fn=collate(tok, a.max_len),
                    generator=torch.Generator().manual_seed(a.seed))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    gold_dev = np.array([r["binary"] for r in by_split["dev"]])
    best = {"pr_auc": -1}
    ckpt.mkdir(parents=True, exist_ok=True)
    log = {"config": vars(a), "device": str(device), "n_train": len(train), "n_pos": n_pos, "w_pos": w_pos, "epochs": []}
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        run = 0.0
        for i, b in enumerate(dl, 1):
            b = {k: v.to(device) for k, v in b.items()}
            y = b.pop("labels")
            loss = loss_fn(model(**b).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run += loss.item()
            if i % 200 == 0:
                print(f"ep{ep} step {i}/{len(dl)} loss {run / i:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        dev_scores = predict(model, tok, by_split["dev"], device, a.max_len)
        pr = float(average_precision_score(gold_dev, dev_scores))
        log["epochs"].append({"epoch": ep, "train_loss": run / len(dl), "dev_pr_auc": pr, "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep}: train loss {run / len(dl):.4f}  dev PR-AUC {pr:.4f}", flush=True)
        if pr > best["pr_auc"]:
            best = {"pr_auc": pr, "epoch": ep}
            model.save_pretrained(ckpt); tok.save_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    scores = {sp: predict(model, tok, rows, device, a.max_len) for sp, rows in by_split.items()}
    thr = best_f2_threshold(scores["dev"], gold_dev)
    thr_r = best_f2_threshold(scores["real_dev"], np.array([r["binary"] for r in by_split["real_dev"]])) if "real_dev" in scores else None
    write_preds(a.name, by_split, scores, thr, thr_r, {"model": a.name, "base": a.base, "best_epoch": best["epoch"],
                                                        "dev_pr_auc": best["pr_auc"], **{k: v for k, v in vars(a).items()}})
    log.update({"best": best, "threshold": thr, "threshold_realdev": thr_r, "minutes": (time.time() - t0) / 60})
    (ROOT / "results" / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "experiment_logs" / f"{a.name}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "config"}, indent=1))
    _ = math


if __name__ == "__main__":
    main()
