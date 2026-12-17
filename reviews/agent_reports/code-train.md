# code-train — trainer options for the final milestone (fp32 scoring, L / R / S ablations, tuning, data v2, smoke mode)

Agent report, 2026-12-17. Scope: `src/consulttrace/models/bert_classifier.py`, `src/consulttrace/models/lora_qwen.py`,
`src/consulttrace/baselines/run_classic.py` (`write_preds(..., pred_root=None)` only), new `src/consulttrace/data/ablation.py`,
new `configs/real_dev_folds.json`, new `tests/test_train_options.py`. No full training or full scoring run was made, no git
commit. Nothing under `results/` was written or modified (checked by mtime after every GPU run); existing adapters were only
read.

**Test firewall.** No real_test prediction, label, metric or count was read or computed. Smoke runs never score real_test
(`--smoke` drops the split). The only real labels used were real_dev silver labels (fold sizes below, smoke thresholds) and
the stored v1 **real_dev** scores of `qwen2.5-1.5b_lora` (invariance check).

**Smoke output folder.** The brief asked for `/tmp/ct_smoke`; this agent's environment forbids writing to `/tmp`, so every
smoke output went to `<session>/ct_smoke` (`/Users/davidlevin/.copilot/chats/2026-11-28/i-would-like-your-help-with-the-followin-e39d023f/ct_smoke`,
outside the repository). The commands below take any `--out-root`; `/tmp/ct_smoke` works the same way.

## 1. Backward compatibility (defaults = v1)

* **LoRA training**: the default path writes **byte-identical** `train.jsonl` and `valid.jsonl` to the v1 runs — checked
  against `results/checkpoints/qwen2.5-1.5b_lora{,_s14,_s15}/data/` (seeds 13/14/15: 16,014 / 15,991 / 15,992 examples,
  1,001 / 1,000 / 1,000 iterations, as in the v1 experiment logs). Same mlx_lm command (save-every unchanged for 1 epoch).
* **LoRA scoring**: the default is now `--score-dtype float32` (the brief: default for any new run). The v1 scoring is
  reproduced with `--score-dtype bfloat16 --score-batch-size 16` (the bf16 run below matches the stored v1 real_dev scores
  to 3.7e-4 on 200 statements, the residual being batch composition).
* **BERT**: default statement set, DataLoader order, class weight and loss are the v1 ones (`CrossEntropyLoss(weight=…,
  label_smoothing=0.0)` ≡ v1; the per-example-weight path is only taken when `--hard-neg-weight ≠ 1`). `no_distractors` kept;
  it is the same statement set, same order, as `L_without`.
* All tests pass: `.venv/bin/python -m pytest -q` → 110 passed (51 pre-existing + 10 new + other agents' new files).

## 2. Flags

Both trainers (defaults reproduce v1):

| Flag | Default | Meaning |
|---|---|---|
| `--synthetic-data PATH` | `data/processed/synthetic_statements.jsonl` | train/dev (and test splits) from this file; synthetic test splits it lacks (data v2 = train + dev) are scored from v1 and listed in the log (`data.synthetic_splits_scored_from_v1`). Path + SHA-256 of every data file are logged. |
| `--train-filter` | `""` | `""` v1 · `no_distractors` (midterm, unmatched) · `L_without` · `L_with` · `R1` · `R2` |
| `--match-seed` | 2026 | seed of the L_with draw (BERT drop / LoRA fill) and of the R2 draw |
| `--add-real-fold {1,2}` | – | S: add the real_dev notes **of that fold** (configs/real_dev_folds.json) to training |
| `--real-train-labels` | `panel_dev` | labels of the added rows: `data/processed/real_statements_<X>.jsonl` (refuses any non-real_dev row) |
| `--smoke` / `--out-root DIR` | off / `results/` | ~300 train statements (stratified seeded sample), ≤ 64 rows per eval split, no real_test; BERT 1 epoch, LoRA ≤ 5 iterations; all outputs under DIR; `--smoke` refuses an out-root inside `results/` |

BERT only: `--label-smoothing F` (0) · `--hard-neg-weight W` (1) `--hard-neg-types INPATIENT_PLAN,DONE_INPATIENT`: weight W on
**planted** look-alikes of those types (not on the 476 audit INPATIENT_PLAN rows, not on real rows); loss =
Σ hᵢ·ℓᵢ / Σ hᵢ·w[yᵢ] with ℓᵢ from `cross_entropy(…, weight=class_w, reduction='none', label_smoothing=…)` — PyTorch's own
'mean' normalisation, so h ≡ 1 equals the v1 loss (unit-tested with and without smoothing). S: rows appended, class weight
recomputed.

LoRA only: `--score-dtype {float32,bfloat16}` (float32) · `--score-batch-size` (16) · `--adapter-from NAME` (score
`results/checkpoints/NAME/adapter` under a new `--name`; implies no training; refuses `--name NAME` and training options;
writes only `<out-root>/checkpoints/<name>/adapter_source.json` = source path, SHA-256 of `adapters.safetensors` and
`adapter_config.json`, the adapter's training config and the source run's config — so the systems-freeze manifest hashes the
provenance) · `--no-adapter` under any name (no training data written any more) · `--oversample-types INPATIENT_PLAN,DONE_INPATIENT
--oversample-factor N` (each planted look-alike of those types appears N times; seeded shuffle) · `--epochs` (iters =
ceil(epochs·n/16) as in v1; for epochs > 1, save-every = one pass, so an adapter is kept at each epoch end; the final adapter
is scored, as in v1) · `--invariance-check N` (diagnostic, §3).

Logs (`<out-root>/experiment_logs/<name>.json`) now carry: data paths + SHA-256, the realized training set (counts by
component, prior, SHA-256 of the ordered statement ids of train and validation), iterations, save-every, the real fold
record, score dtype / batch size / parameter dtypes / TF32 setting, and a working loss curve: the old `train_log` filter
(`"loss" in line`) only caught the table header with this mlx_lm version (the v1 logs too); it now keeps the iteration,
validation and save rows. `<out-root>/checkpoints/<name>/realized_ids.json` lists the training/validation statement ids.

## 3. Task 1 — batch-invariant LoRA scoring

**Finding.** Upcasting the parameters alone is *not* enough on this machine (Apple **M5 Max**): MLX runs float32 GEMMs with
M > 1 as **TF32** by default (`MLX_ENABLE_TF32`, read once per process at the first matmul, default 1). Measured: float32
GEMM relative error vs float64 = 8.1e-4 with TF32, 1.8e-6 with `MLX_ENABLE_TF32=0`, 3.5e-7 for the M = 1 (GEMV) path.
`--score-dtype float32` therefore upcasts every floating-point parameter (base and LoRA: 562 float32 tensors) **and** sets
`MLX_ENABLE_TF32=0` in the scoring process (after training, so the mlx_lm training subprocess keeps the v1 environment). An
explicit `MLX_ENABLE_TF32` in the environment wins (diagnostics) and triggers a warning; the effective value is logged.

**Measurement** (`--invariance-check 200`: 200 real_dev statements from all 20 notes, `random.Random(13)`, adapter
`qwen2.5-1.5b_lora`; one configuration per process; idle GPU for the timings):

| Configuration | max \|Δp\| batch 16 vs 1 | mean \|Δp\| | p99 | max \|Δlogit\| | s / 100 statements, batch 16 | batch 1 |
|---|---|---|---|---|---|---|
| bf16 as loaded (= v1 scoring) | **3.10e-2** | 7.8e-4 | 2.4e-2 | 0.25 | **1.21** | 2.57 |
| float32 upcast, TF32 GEMMs (MLX default here) | 1.03e-3 | 2.2e-5 | 4.4e-4 | 1.5e-2 | 1.41 | 3.38 |
| **float32 upcast, `MLX_ENABLE_TF32=0` (new default)** | **5.0e-6** | 1.2e-7 | 2.9e-6 | 8.2e-5 | **3.96** | 5.87 |
| same, batch 64 vs 1 | 5.2e-6 | 1.1e-7 | 2.3e-6 | – | 3.76 (b64) | 5.51 |

Also: float32 batch-1 scores are bitwise identical across processes; float32 vs bf16 (both batch 1) differ by up to 2.3e-2
(mean 5.1e-4); the stored v1 real_dev scores differ from the float32 scores by up to 2.0e-2 on these statements. On this
sample the bf16 batch effect is 0.031 in P(yes) (0.25 in logit). **Cost:** float32 scoring ≈ 3.3× bf16 (compute-bound;
batch 64 does not help): ≈ 4 s per 100 statements → ≈ 17–20 min for a full scoring (26,238 statements) on an idle GPU
(v1 bf16 scoring logged 15 min under contention, so up to ~50 min when the GPU is shared).

## 4. Ablation operationalisation (`consulttrace.data.ablation`)

* **L (primary 3).** BERT: `L_without` drops every planted look-alike (planted ∧ not CRITICAL); `L_with` drops as many
  non-planted negatives, `random.Random(2026).sample` (pool = OTHER + section-rule HISTORY + audit INPATIENT_PLAN).
  LoRA, matched on realized examples: without-arm = the v1 builder on the statements without look-alikes (all positives +
  the seeded 25% of the non-planted negatives — exactly v1's sampled negatives, since only those draw random numbers);
  with-arm = all positives + all planted look-alikes + `Random(2026).sample` of **the without-arm's sampled negatives** of
  size |sampled| − |look-alikes| (nested: the with-arm is the without-arm with that many sampled negatives swapped for the
  look-alikes, mirroring the BERT design). Equal examples, positives, iterations; validation = the v1 validation sample of
  the seed in both arms (and in R, S, T). Infeasible (|sampled| < |look-alikes|) → error suggesting a larger `--other-frac`.
* **R.** `R1` drops `label_source == kb_correction_v1` (**288 verified**: MED_START 252, FOLLOW_UP_TEST 14, MED_CHANGE 11,
  FOLLOW_UP_VISIT 7, RESTRICTION 4; originally DONE_INPATIENT 163, INPATIENT_PLAN 121, RULED_OUT 4). `R2` drops 288 other
  positives, per subtype a `Random(2026)` sample of the same size (all subtypes had enough on v1, so the subtype mix is
  identical); a short subtype would be taken whole and the shortfall drawn from the remaining other positives. LoRA: the
  same statement filter, then the v1 builder → R1/R2 = v1 realized set minus the dropped positives.
* **S.** `configs/real_dev_folds.json`: from `data/processed/real80_notes_meta.jsonl` (note id + specialty_group only, no
  label); per group (sorted) ids sorted then shuffled with one `Random(2026)`, dealt round-robin across groups. Fold 1:
  mts-1777, 1786, 1896, 2214, 2944, 3133, 3198, 3232, 3336, 3425 (core 5 / heldout 3 / other 2; 603 statements, 17 silver
  CRITICAL). Fold 2: mts-1790, 1791, 2766, 2956, 2983, 3182, 3426, 3859, 4182, 4439 (5/2/3; 653 statements, 19 silver
  CRITICAL). `python -m consulttrace.data.ablation folds --check` verifies it. `--add-real-fold k` = trained **on** fold k;
  its `@realdev` threshold uses only the other fold; `config.json` and the log list `real_dev_in_training_notes` and
  `threshold_realdev_notes`. LoRA adds the fold rows through the builder (all positives, all HISTORY / RULED_OUT /
  DONE_INPATIENT / INPATIENT_PLAN, seeded 25% of OTHER) on top of the exact v1 synthetic realized set.

## 5. Realized counts on v1 (CPU, `python -m consulttrace.data.ablation counts`)

BERT statement sets: v1 37,409 (3,746 positive, 10.0%) · L_without = L_with **32,276 (3,746, 11.6%)** — L_without drops 5,133
look-alikes (HISTORY 1,526, RULED_OUT 1,341, DONE_INPATIENT 1,144, INPATIENT_PLAN 1,122), L_with drops 5,133 non-planted
negatives (OTHER 4,280, HISTORY 770, INPATIENT_PLAN 83) · R1 = R2 **37,121 (3,458, 9.3%)**.

LoRA realized examples (1 epoch, batch 16; validation 800 dev statements, identical across arms within a seed):

| Seed | v1 | L_without = L_with (fill) | R1 = R2 | T2os (3×) | T1ep2 iters | validation ids |
|---|---|---|---|---|---|---|
| 13 | 16,014 · 1,001 it | **10,881 · 681 it** (2,002) | 15,726 · 983 it | 20,546 · 1,285 it | 2,002 | sha256 feafd2af86ca… |
| 14 | 15,991 · 1,000 it | **10,858 · 679 it** (1,979) | 15,703 · 982 it | 20,523 · 1,283 it | 1,999 | 3e07b21c9ba2… |
| 15 | 15,992 · 1,000 it | **10,859 · 679 it** (1,980) | 15,704 · 982 it | 20,524 · 1,283 it | 1,999 | 89b7c2055143… |

Positives: 3,746 in v1 / L / T arms, 3,458 in R arms; L prior 34.4% in both arms; T2os adds 4,532 copies (2,266 planted
INPATIENT_PLAN + DONE_INPATIENT × 2).

## 6. Commands for every registered run (one line per run; none was run)

```bash
cd /Users/davidlevin/ConsultTrace_final
PY="env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=/opt/homebrew/bin:$PATH .venv/bin/python -u -m"
B="$PY consulttrace.models.bert_classifier"; Q="$PY consulttrace.models.lora_qwen"
V2="--synthetic-data data/processed/synthetic_statements_v2.jsonl"
# --- bug fix 1: v1 adapters and the twin re-scored in float32 (new folders; v1 folders untouched)
$Q --name qwen2.5-1.5b_lora_fp32_s13 --adapter-from qwen2.5-1.5b_lora --seed 13
$Q --name qwen2.5-1.5b_lora_fp32_s14 --adapter-from qwen2.5-1.5b_lora_s14 --seed 14
$Q --name qwen2.5-1.5b_lora_fp32_s15 --adapter-from qwen2.5-1.5b_lora_s15 --seed 15
$Q --name qwen2.5-1.5b_yesno_zero_fp32 --no-adapter
# --- L, data v1
$B --name bert_Lwith_v1_s13 --seed 13 --train-filter L_with
$B --name bert_Lwith_v1_s14 --seed 14 --train-filter L_with
$B --name bert_Lwith_v1_s15 --seed 15 --train-filter L_with
$B --name bert_Lwithout_v1_s13 --seed 13 --train-filter L_without
$B --name bert_Lwithout_v1_s14 --seed 14 --train-filter L_without
$B --name bert_Lwithout_v1_s15 --seed 15 --train-filter L_without
$Q --name lora_Lwith_v1_s13 --seed 13 --train-filter L_with
$Q --name lora_Lwith_v1_s14 --seed 14 --train-filter L_with
$Q --name lora_Lwith_v1_s15 --seed 15 --train-filter L_with
$Q --name lora_Lwithout_v1_s13 --seed 13 --train-filter L_without
$Q --name lora_Lwithout_v1_s14 --seed 14 --train-filter L_without
$Q --name lora_Lwithout_v1_s15 --seed 15 --train-filter L_without
# --- L, data v2 (only if v2 is accepted; first check LoRA feasibility: python -m consulttrace.data.ablation counts $V2)
$B --name bert_Lwith_v2_s13 --seed 13 --train-filter L_with $V2
$B --name bert_Lwith_v2_s14 --seed 14 --train-filter L_with $V2
$B --name bert_Lwith_v2_s15 --seed 15 --train-filter L_with $V2
$B --name bert_Lwithout_v2_s13 --seed 13 --train-filter L_without $V2
$B --name bert_Lwithout_v2_s14 --seed 14 --train-filter L_without $V2
$B --name bert_Lwithout_v2_s15 --seed 15 --train-filter L_without $V2
$Q --name lora_Lwith_v2_s13 --seed 13 --train-filter L_with $V2
$Q --name lora_Lwith_v2_s14 --seed 14 --train-filter L_with $V2
$Q --name lora_Lwith_v2_s15 --seed 15 --train-filter L_with $V2
$Q --name lora_Lwithout_v2_s13 --seed 13 --train-filter L_without $V2
$Q --name lora_Lwithout_v2_s14 --seed 14 --train-filter L_without $V2
$Q --name lora_Lwithout_v2_s15 --seed 15 --train-filter L_without $V2
# --- R (R0 = bioclinicalbert{,_s14,_s15} and qwen2.5-1.5b_lora_fp32_s13/_s14/_s15)
$B --name bert_R1_s13 --seed 13 --train-filter R1
$B --name bert_R1_s14 --seed 14 --train-filter R1
$B --name bert_R1_s15 --seed 15 --train-filter R1
$B --name bert_R2_s13 --seed 13 --train-filter R2
$B --name bert_R2_s14 --seed 14 --train-filter R2
$B --name bert_R2_s15 --seed 15 --train-filter R2
$Q --name lora_R1_s13 --seed 13 --train-filter R1
$Q --name lora_R1_s14 --seed 14 --train-filter R1
$Q --name lora_R1_s15 --seed 15 --train-filter R1
$Q --name lora_R2_s13 --seed 13 --train-filter R2
$Q --name lora_R2_s14 --seed 14 --train-filter R2
$Q --name lora_R2_s15 --seed 15 --train-filter R2
# --- tuning grid, data v1
$B --name bert_T1ls_v1_s13 --seed 13 --label-smoothing 0.1
$B --name bert_T1ls_v1_s14 --seed 14 --label-smoothing 0.1
$B --name bert_T1ls_v1_s15 --seed 15 --label-smoothing 0.1
$B --name bert_T2hn_v1_s13 --seed 13 --hard-neg-weight 3 --hard-neg-types INPATIENT_PLAN,DONE_INPATIENT
$B --name bert_T2hn_v1_s14 --seed 14 --hard-neg-weight 3 --hard-neg-types INPATIENT_PLAN,DONE_INPATIENT
$B --name bert_T2hn_v1_s15 --seed 15 --hard-neg-weight 3 --hard-neg-types INPATIENT_PLAN,DONE_INPATIENT
$Q --name lora_T1ep2_v1_s13 --seed 13 --epochs 2
$Q --name lora_T1ep2_v1_s14 --seed 14 --epochs 2
$Q --name lora_T1ep2_v1_s15 --seed 15 --epochs 2
$Q --name lora_T2os_v1_s13 --seed 13 --oversample-types INPATIENT_PLAN,DONE_INPATIENT --oversample-factor 3
$Q --name lora_T2os_v1_s14 --seed 14 --oversample-types INPATIENT_PLAN,DONE_INPATIENT --oversample-factor 3
$Q --name lora_T2os_v1_s15 --seed 15 --oversample-types INPATIENT_PLAN,DONE_INPATIENT --oversample-factor 3
# --- data v2 with the v1 configuration (only if v2 is accepted)
$B --name bert_v2_s13 --seed 13 $V2
$B --name bert_v2_s14 --seed 14 $V2
$B --name bert_v2_s15 --seed 15 $V2
$Q --name lora_v2_s13 --seed 13 $V2
$Q --name lora_v2_s14 --seed 14 $V2
$Q --name lora_v2_s15 --seed 15 $V2
# --- S cross-fit (needs data/processed/real_statements_panel_dev.jsonl); _f<k> = trained ON fold k, held out: the other fold
$B --name bert_S_f1_s13 --seed 13 --add-real-fold 1 --real-train-labels panel_dev
$B --name bert_S_f1_s14 --seed 14 --add-real-fold 1 --real-train-labels panel_dev
$B --name bert_S_f1_s15 --seed 15 --add-real-fold 1 --real-train-labels panel_dev
$B --name bert_S_f2_s13 --seed 13 --add-real-fold 2 --real-train-labels panel_dev
$B --name bert_S_f2_s14 --seed 14 --add-real-fold 2 --real-train-labels panel_dev
$B --name bert_S_f2_s15 --seed 15 --add-real-fold 2 --real-train-labels panel_dev
$Q --name lora_S_f1_s13 --seed 13 --add-real-fold 1 --real-train-labels panel_dev
$Q --name lora_S_f1_s14 --seed 14 --add-real-fold 1 --real-train-labels panel_dev
$Q --name lora_S_f1_s15 --seed 15 --add-real-fold 1 --real-train-labels panel_dev
$Q --name lora_S_f2_s13 --seed 13 --add-real-fold 2 --real-train-labels panel_dev
$Q --name lora_S_f2_s14 --seed 14 --add-real-fold 2 --real-train-labels panel_dev
$Q --name lora_S_f2_s15 --seed 15 --add-real-fold 2 --real-train-labels panel_dev
```

Every LoRA line scores in float32 (default). Rough budget per run (from the v1 logs; GPU shared): BERT ≈ 55–65 min; LoRA
training ≈ 1.8 s/iteration (L ≈ 20 min, v1/R/S ≈ 30, T2os ≈ 38, T1ep2 ≈ 60) + float32 scoring ≈ 17–50 min; fp32 re-score
≈ 17–50 min each.

## 7. Smoke tests (all ≤ 1 min wall; outputs only under `<session>/ct_smoke`)

| Run | Command (after `$B`/`$Q`, plus `--smoke --out-root <session>/ct_smoke`) | Result |
|---|---|---|
| BERT | `--name smoke_bert_R2_hn3_ls01_f1 --seed 13 --train-filter R2 --hard-neg-weight 3 --label-smoothing 0.1 --add-real-fold 1 --real-train-labels silver` | 15 s, MPS. 300-row sample → R2 dropped 2 positives (= the 2 kb rows' subtypes) → 298 + 64 fold-1 rows = 362 (36 pos), w_pos 9.06 recomputed, 12 hard-negative-weighted rows, 1 epoch, best-epoch checkpoint saved/reloaded, @realdev threshold on the 10 fold-2 notes |
| LoRA | `--name smoke_lora_Lwith_f2 --seed 13 --train-filter L_with --add-real-fold 2 --real-train-labels silver` | 30 s. 130 examples = 30 positives + 31 look-alikes + 34 fill (65 sampled − 31) + 35 real rows (8 pos); 5 iterations, val loss 9.27 → 0.20; float32 scoring; @realdev threshold on fold 1 |
| LoRA | `--name smoke_lora_R2_os3_ep2 --seed 14 --train-filter R2 --oversample-factor 3 --epochs 2` | 50 s. 164 examples incl. 36 oversampled copies, save-every 10 (= one pass), 5 iterations, scoring with `MLX_ENABLE_TF32=0` |
| LoRA | `--name smoke_qwen2.5-1.5b_lora_fp32_s13 --adapter-from qwen2.5-1.5b_lora --seed 13` / `--name smoke_qwen2.5-1.5b_yesno_zero_fp32 --no-adapter` | 20 s each; 562 / 338 float32 tensors; adapter_source.json with SHA-256 (adapters.safetensors 92eacb77…) |
| Invariance | `--name smoke_inv_<dtype> --adapter-from qwen2.5-1.5b_lora --invariance-check 200 --seed 13 --score-dtype <dtype>` (+ `MLX_ENABLE_TF32=1` for the TF32 row) | §3 table, ≈ 40 s each |

Unit tests (`tests/test_train_options.py`, CPU, toy data, no files written): BERT L arms equal size/positives; LoRA L arms
equal realized examples/positives/iterations, identical validation, nested swap, infeasibility error; R1/R2 sizes and subtype
stratification incl. the shortfall rule; LoRA R arms differ only by the dropped positives; S fold rows, firewall refusal,
real-row builder, held-out index; oversampling counts; hard-negative weights and the weighted loss (= PyTorch with h ≡ 1);
fold file = deterministic output of its rule; default LoRA path = the midterm builder; smoke never writes into results/.

## 8. Open issues / notes for the other agents

1. **S fold semantics vs `configs/final_analysis.yaml`.** Its crossfit default is `fold_notes_are: held_out` (fold k's members
   were trained *without* fold k). Here `_f<k>` = trained **on** fold k. Either list `*_S_f1_*` under fold key 2 (and
   `*_S_f2_*` under 1), or set `fold_notes_are: training`. Each S prediction folder's `config.json` lists
   `real_dev_in_training_notes` and `threshold_realdev_notes`; their real_dev files contain all 20 notes (10 in-sample).
2. **Trainer thresholds use `--real-labels` (silver).** Amendment 2 sets thresholds on real_dev panel labels; the final
   analysis should recompute every threshold from the scores (the S `@realdev` threshold here is silver, held-out fold only).
3. **`real_statements_panel_dev.jsonl` does not exist yet** (data/build.py agent); the S runs need it. Smoke runs used silver.
4. **Data v2:** check LoRA L feasibility (`counts $V2`: the fill must be ≥ 0; v2 plants more INPATIENT_PLAN); if v2 lacks
   test splits they are scored from v1 automatically (logged).
5. **TF32:** any other code scoring Qwen in float32 on this machine (latency benchmark, prompted baselines) needs
   `MLX_ENABLE_TF32=0` in the process before MLX's first matmul to be batch-invariant. LoRA training itself still runs with
   the MLX default (as v1).
6. For LoRA comparisons with v1 (R0, T vs v1, v2 vs v1, L vs v1) use the `qwen2.5-1.5b_lora_fp32_s*` re-scores, so every
   LoRA score compared is float32. `bert_Lwithout_v1_s13` uses the same statements and seed as the midterm
   `bioclinicalbert_no_distractors` (MPS training is not bitwise deterministic).
7. float32 scoring costs ≈ 3.3× bf16 (§3); plan GPU time accordingly.
