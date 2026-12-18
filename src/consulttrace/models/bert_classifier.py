"""Bio_ClinicalBERT statement classifier (the course-required trained model; preliminary run for the midterm).

Input per statement:  [CLS] <section> | <statement> [SEP] <previous statement> ... <next statement> [SEP]
Loss: class-weighted cross-entropy (positives are ~5-8% of statements). Trained on synthetic TRAIN only.
Model selection: best epoch by PR-AUC on synthetic DEV. Thresholds: max-F2 on synthetic DEV (and on REAL DEV
for the "@realdev" variant), never on test data.

Final-milestone options (training-set logic in consulttrace.data.ablation; the defaults reproduce the v1 runs):
  --synthetic-data PATH   another synthetic statements file (data v2); synthetic test splits it lacks are scored from v1
  --train-filter L_without|L_with|R1|R2 [--match-seed 2026]
                          look-alike ablation (both arms 32,276 statements on v1) / relabelling ablation
  --add-real-fold {1,2} --real-train-labels panel_dev
                          S cross-fit: that fold's real_dev rows appended to train (class weight recomputed); the
                          @realdev threshold uses the other fold only
  --add-pool-labels NAME  D, LLM distillation (amendment 5): every statement of the unlabelled MTSamples pool with its
                          teacher label (data/processed/pool_statements_<NAME>.jsonl from consulttrace.distill.labels; a
                          .jsonl path is used as is) appended to train like the S rows (class weight recomputed);
                          thresholds as for v1 (@realdev: all 20 real_dev notes); excludes --add-real-fold
  --label-smoothing F     label smoothing of the cross-entropy (default 0 = v1)
  --hard-neg-weight W --hard-neg-types INPATIENT_PLAN,DONE_INPATIENT
                          per-example loss weight W on planted look-alikes of those types (default 1 = v1)
  --smoke --out-root DIR  ~300 train statements, <= 64 rows per evaluation split (real_test is never scored), 1 epoch;
                          every output under DIR

Usage:
    PYTHONPATH=src .venv/bin/python -m consulttrace.models.bert_classifier --name bioclinicalbert --epochs 3 --seed 13
    PYTHONPATH=src .venv/bin/python -m consulttrace.models.bert_classifier --name bert_Lwith_v1_s13 --seed 13 --train-filter L_with
    PYTHONPATH=src .venv/bin/python -m consulttrace.models.bert_classifier --name bert_D_s13 --seed 13 --add-pool-labels llama70b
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
from consulttrace.data.ablation import (HARD_TYPES, MATCH_SEED, SMOKE_EVAL, SMOKE_TRAIN, SYNTHETIC_DEFAULT, TRAIN_FILTERS,
                                        bert_train_rows, example_weights, fold_record, heldout_index, load_data,
                                        load_pool_rows, load_real_fold, out_root, parse_types, pool_record, rel, smoke_eval,
                                        smoke_sample)

ROOT = Path(__file__).resolve().parents[3]


class StmtDS(Dataset):
    def __init__(self, rows: list[dict], weights: list[float] | None = None):
        self.rows, self.weights = rows, weights

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        a = f"{(r.get('section') or 'NONE').lower()} | {r['text']}"
        b = f"{r.get('prev_text', '')} [...] {r.get('next_text', '')}"
        item = {"a": a, "b": b, "y": int(r["binary"])}
        if self.weights is not None:
            item["w"] = self.weights[i]
        return item


def collate(tok, max_len: int):
    def fn(batch: list[dict]) -> dict:
        a, b = [x["a"] for x in batch], [x["b"] for x in batch]
        try:  # normal case: keep the whole statement, cut the neighbour context
            enc = tok(a, b, truncation="only_second", max_length=max_len, padding=True, return_tensors="pt")
        except Exception:  # a statement alone exceeds max_len (rare, long real statements): cut the longer side first.
            # Not identical to only_second in general (longest_first starts cutting the statement once it is the longer
            # side); for the one batch where this ran (one real_test statement, id withheld) every other item matched.
            enc = tok(a, b, truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([x["y"] for x in batch])
        if "w" in batch[0]:
            enc["weights"] = torch.tensor([x["w"] for x in batch], dtype=torch.float32)
        return enc
    return fn


def weighted_ce(logits: torch.Tensor, y: torch.Tensor, class_w: torch.Tensor, ex_w: torch.Tensor | None = None,
                label_smoothing: float = 0.0) -> torch.Tensor:
    """Class-weighted cross-entropy with per-example weights h, normalised like PyTorch's 'mean' reduction with class
    weights: sum_i h_i * loss_i / sum_i h_i * class_w[y_i] (loss_i from reduction='none' already carries class_w[y_i]).
    h = 1 gives CrossEntropyLoss(weight=class_w, label_smoothing=...)(logits, y)."""
    per = torch.nn.functional.cross_entropy(logits, y, weight=class_w, reduction="none", label_smoothing=label_smoothing)
    h = torch.ones_like(per) if ex_w is None else ex_w.to(per.dtype)
    return (h * per).sum() / (h * class_w[y]).sum()


@torch.no_grad()
def predict(model, tok, rows: list[dict], device, max_len: int, bs: int = 128) -> np.ndarray:
    model.eval()
    dl = DataLoader(StmtDS(rows), batch_size=bs, shuffle=False, collate_fn=collate(tok, max_len))
    out = []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items() if k not in ("labels", "weights")}
        logits = model(**b).logits.float()
        out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _thresholds(scores: dict, by_split: dict, fold: dict | None) -> tuple[float, float | None]:
    """max-F2 on synthetic dev and on real_dev (S runs: on the held-out fold of real_dev only)."""
    thr = best_f2_threshold(scores["dev"], np.array([r["binary"] for r in by_split["dev"]]))
    if "real_dev" not in scores:
        return thr, None
    idx = heldout_index(by_split["real_dev"], fold)
    return thr, best_f2_threshold(scores["real_dev"][idx], np.array([by_split["real_dev"][i]["binary"] for i in idx]))


def _predict_only(a, ckpt: Path, tok, by_split: dict, device, out: Path, info: dict) -> None:
    if not (ckpt / "config.json").exists():
        raise SystemExit(f"--predict-only: no checkpoint in {ckpt}")
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    scores = {sp: predict(model, tok, rows, device, a.max_len) for sp, rows in by_split.items()}
    gold_dev = np.array([r["binary"] for r in by_split["dev"]])
    thr, thr_r = _thresholds(scores, by_split, info.get("real_fold"))
    extra = {**fold_record(info.get("real_fold")), **pool_record(info.get("pool_labels"))}
    pr = float(average_precision_score(gold_dev, scores["dev"]))
    write_preds(a.name, by_split, scores, thr, thr_r, {"model": a.name, "base": a.base, "best_epoch": None, "dev_pr_auc": pr,
                                                        "recovered_by_predict_only": True, **{k: v for k, v in vars(a).items()},
                                                        **extra}, pred_root=out / "predictions")
    log = {"config": vars(a), "device": str(device), **info, "predict_only": True,
           "checkpoint": rel(ckpt), "dev_pr_auc_of_checkpoint": pr, "threshold": thr, "threshold_realdev": thr_r, **extra,
           "note": "training ran in run_midterm_experiments.sh (epoch log in logs/experiments_laneA.log); its prediction step "
                   "crashed on a statement longer than max_len and the saved best-epoch checkpoint was scored with --predict-only"}
    (out / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (out / "experiment_logs" / f"{a.name}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "config"}, indent=1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="bioclinicalbert")
    ap.add_argument("--base", default="emilyalsentzer/Bio_ClinicalBERT")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--real-labels", default="silver")
    ap.add_argument("--train-filter", default="", choices=TRAIN_FILTERS,
                    help="'' = v1; 'no_distractors' = drop planted distractor statements (midterm ablation, = L_without); "
                         "L_without / L_with = size- and prior-matched look-alike ablation; R1 / R2 = relabelling ablation")
    ap.add_argument("--device", default="auto", help="auto (MPS if available) | cpu | mps")
    ap.add_argument("--predict-only", action="store_true",
                    help="skip training: score every split with the saved checkpoint results/checkpoints/<name> (recovery after a "
                         "crash in the prediction step; the training log stays in logs/)")
    g = ap.add_argument_group("final milestone (defaults reproduce v1)")
    g.add_argument("--synthetic-data", default=SYNTHETIC_DEFAULT, help="synthetic statements file (data v2: ..._v2.jsonl)")
    g.add_argument("--match-seed", type=int, default=MATCH_SEED, help="seed of the L_with drop and of the R2 draw")
    g.add_argument("--add-real-fold", type=int, choices=(1, 2), help="S: add the real_dev notes of this fold to training")
    g.add_argument("--real-train-labels", default="panel_dev", help="labels of the added rows: real_statements_<X>.jsonl")
    g.add_argument("--add-pool-labels", metavar="NAME_OR_PATH",
                   help="D: add every pool statement with its teacher label: data/processed/pool_statements_<NAME>.jsonl "
                        "(or a .jsonl path); real-dev threshold as for v1; excludes --add-real-fold")
    g.add_argument("--label-smoothing", type=float, default=0.0)
    g.add_argument("--hard-neg-weight", type=float, default=1.0, help="loss weight of planted look-alikes of --hard-neg-types")
    g.add_argument("--hard-neg-types", default=HARD_TYPES)
    g.add_argument("--smoke", action="store_true", help="tiny run for plumbing checks (needs --out-root outside results/)")
    g.add_argument("--out-root", help="root of checkpoints/, predictions/, experiment_logs/ (default: results/)")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    if a.add_pool_labels and a.add_real_fold:
        raise SystemExit("--add-pool-labels (D) and --add-real-fold (S) exclude each other")
    out = out_root(a.out_root, a.smoke)
    hard_types = parse_types(a.hard_neg_types)
    if a.smoke:
        a.epochs = 1
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(("mps" if torch.backends.mps.is_available() else "cpu") if a.device == "auto" else a.device)
    syn, by_split, data_info = load_data(a.synthetic_data, a.real_labels, SYN_SPLITS, REAL_SPLITS)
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
    train, tinfo = bert_train_rows(train, train_filter=a.train_filter, match_seed=a.match_seed, real_rows=real_add)
    weights = example_weights(train, hard_types, a.hard_neg_weight) if a.hard_neg_weight != 1.0 else None
    tok = AutoTokenizer.from_pretrained(a.base)
    n_pos = sum(r["binary"] for r in train)
    info = {"data": data_info, "n_train": len(train), "n_pos": n_pos, "train_set": tinfo, "real_fold": fold,
            **pool_record(pool)}
    ckpt = out / "checkpoints" / a.name
    if a.predict_only:
        return _predict_only(a, ckpt, tok, by_split, device, out, info)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=2).to(device)
    w_pos = min(10.0, (len(train) - n_pos) / max(1, n_pos))
    class_w = torch.tensor([1.0, w_pos], device=device)
    if weights is None:  # the v1 loss when label_smoothing == 0
        ce = torch.nn.CrossEntropyLoss(weight=class_w, label_smoothing=a.label_smoothing)

        def loss_of(logits, y, w):
            return ce(logits, y)
    else:
        def loss_of(logits, y, w):
            return weighted_ce(logits, y, class_w, w, a.label_smoothing)
    dl = DataLoader(StmtDS(train, weights), batch_size=a.batch_size, shuffle=True, collate_fn=collate(tok, a.max_len),
                    generator=torch.Generator().manual_seed(a.seed))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    gold_dev = np.array([r["binary"] for r in by_split["dev"]])
    best = {"pr_auc": -1}
    ckpt.mkdir(parents=True, exist_ok=True)
    log = {"config": vars(a), "device": str(device), **info, "w_pos": w_pos,
           "loss": {"label_smoothing": a.label_smoothing, "hard_neg_weight": a.hard_neg_weight,
                    "hard_neg_types": list(hard_types) if weights is not None else [],
                    "n_hard_neg_weighted": sum(w != 1.0 for w in weights) if weights is not None else 0},
           "epochs": []}
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        run = 0.0
        for i, b in enumerate(dl, 1):
            b = {k: v.to(device) for k, v in b.items()}
            y = b.pop("labels")
            w = b.pop("weights", None)
            loss = loss_of(model(**b).logits.float(), y, w)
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
    thr, thr_r = _thresholds(scores, by_split, fold)
    extra = {**fold_record(fold), **pool_record(pool)}
    write_preds(a.name, by_split, scores, thr, thr_r, {"model": a.name, "base": a.base, "best_epoch": best["epoch"],
                                                        "dev_pr_auc": best["pr_auc"], **{k: v for k, v in vars(a).items()},
                                                        **extra}, pred_root=out / "predictions")
    log.update({"best": best, "threshold": thr, "threshold_realdev": thr_r, **extra, "minutes": (time.time() - t0) / 60})
    (out / "experiment_logs").mkdir(parents=True, exist_ok=True)
    (out / "experiment_logs" / f"{a.name}.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "config"}, indent=1))
    _ = math


if __name__ == "__main__":
    main()
