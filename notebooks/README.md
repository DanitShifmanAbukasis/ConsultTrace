# Notebooks

Executed Jupyter notebooks that walk through the data, the first models and the final experiments of ConsultTrace. They
run top to bottom from a fresh clone on a laptop CPU: no model, LLM or GPU is run — every system's predictions are read from
`results/predictions/`, and the final results from the output of the registered final analysis (`results/final/`). They
read only committed, text-free files (ids, labels, scores and summaries), so the git-ignored MTSamples note text is neither
needed nor shown. Loaders and metric glue live in
[`src/consulttrace/report/nb_helpers.py`](../src/consulttrace/report/nb_helpers.py), which reuses the project's evaluation
code (`consulttrace.eval.final_analysis`, `consulttrace.eval.evaluate`) and the final deck's loaders
(`consulttrace.report.final_figures`) rather than re-implementing them.

| Notebook | What it shows | Runtime |
|---|---|---|
| [`01_data_exploration.ipynb`](01_data_exploration.ipynb) | the synthetic corpus v1, the quality checks of its labels, the 80 real notes (text-free), the reference labels, the real-vs-synthetic gap and the data-v2 acceptance criteria | ≈ 10 s |
| [`02_baseline.ipynb`](02_baseline.ipynb) | baselines and the first trained models on the synthetic test splits (midterm, stored) and on the 20 real_dev notes with the AI-panel labels | ≈ 10 s |
| [`03_experiments.ipynb`](03_experiments.ipynb) | the final experiments and results: every system on the evaluation split, the three registered primary comparisons with their sensitivity analyses, the secondary comparisons, the error profile, robustness and cost, and the improvement cycles — from the registered final analysis on real_test, or its dev dry run until that exists | ≈ 5 s |

**`01_data_exploration.ipynb` — data exploration.** Describes how the synthetic notes were made (labels planted before an
LLM writes the text) and what the corpus contains: notes per split, specialty and generator; statements per label type and
CRITICAL subtype, planted look-alikes vs rule-labelled statements; note lengths; one example note rendered statement by
statement. It then shows the quality checks of the synthetic labels (deterministic validation, the cross-family audit, the
AI judge panel checked on 30 synthetic notes with known labels — a check, no acceptance threshold was registered), the 80
real MTSamples notes as text-free metadata
(selection funnel, split, specialty group, setting), the two real label sets (AI-panel labels of real_dev, frozen; silver
labels of all 80, the midterm reference) with the panel's agreement statistics and its confusion with silver, and the
real-vs-synthetic comparison: class imbalance and look-alike mix, the EDA realism numbers (C2ST, timing cues, shortcut probe)
and the data-v2 acceptance criteria (v1 baseline and the second pilot; v2 rejected on C5, decision D43). Inputs: `data/synthetic/v1/`,
`data/processed/synthetic_statements.jsonl`, `data/processed/dataset_summary.json`, `data/synthetic/panel_validation/final/`,
`data/processed/real80_notes_meta.jsonl`, `data/processed/real_statements_silver_notext.jsonl`, `data/real/labels/`,
`data/real/panel/dev/final/stats.json`, `data/real/mtsamples_stats.json`, `reports/eda/eda_stats.json`,
`data/synthetic/v2/acceptance.json`.

**`02_baseline.ipynb` — baselines and first models.** Compares the majority class, two section rules, TF-IDF + logistic
regression, prompted LLMs (Qwen2.5-1.5B, Llama-3.3-70B, gpt-oss-120B), the zero-shot yes/no scorer (the untrained twin of
the LoRA model), Bio_ClinicalBERT (3 seeds) and Qwen2.5-1.5B + LoRA (float32 re-scores, 3 seeds; seed ensembles included).
Synthetic test splits: the midterm metrics stored in `results/metrics/` (recomputed with the same code only for the float32
LoRA re-scores, which have no stored file). Real dev (20 notes, AI-panel labels): recall, precision, F2 (primary metric) with
note-level bootstrap intervals, PR-AUC, false alarms per note and false positives by look-alike type, at each system's own
synthetic-dev threshold and at the max-F2 threshold fitted on real_dev (in-sample, hence optimistic; a leave-one-note-out
check estimates the optimism), followed by the synthetic-to-real gap and a short "what we learn on real_dev" (dev findings;
the registered decisions on real_test are in notebook 03). Inputs:
`results/predictions/<system>/{config.json,dev.jsonl,real_dev.jsonl}`, `results/metrics/<system>.json`,
`data/real/labels/real80_panel_dev.jsonl`, `data/real/labels/real80_silver.jsonl`,
`data/processed/real_statements_silver_notext.jsonl`, `data/processed/synthetic_statements.jsonl`.

**`03_experiments.ipynb` — experiments and final results.** Reads the output of the registered final analysis
(`python -m consulttrace.eval.final_analysis`): `results/final/final_analysis.json` when it exists, otherwise its **dev dry
run** `results/final/dev_dry_run/final_analysis.json` (same code and schema on the 20 real_dev notes, every threshold fitted on
the notes it is scored on). A dry run is flagged by a red "DEV DRY RUN — in-sample on 20 real_dev notes, not the final result"
banner in the first cells and above every figure; once the final analysis has been written, re-executing the notebook
switches to it without any edit. Sections: (1) the data source — file hash, creation time, the inputs and hashes the run
recorded (configuration, label files, freeze manifest, test lock) — and the registered settings (F2 with β = 2, one max-F2
threshold per scored system on real_dev, note-level paired bootstrap with 2,000 resamples, 98.33% Bonferroni intervals for the
three primaries, 95% for everything else); (2) every system on the evaluation split: F2 with its 95% interval, recall,
precision, false alarms per note and PR-AUC, with the highest F2, our main trained system (as in the main README: the highest
F2 among the headline systems trained on our synthetic notes) and the baseline marked; (3) the three registered primary
comparisons (LoRA vs its untrained twin, BERT vs Llama-3.3-70B zero-shot, with vs without look-alikes) with their decisions,
next to the registered sensitivity analyses (silver labels, first-round panel majority, unanimous first-round statements, D25
subsets; counted, as in the main README, over the analyses that decide on F2), and P3 read in context (training-set
composition, operating point, the two arms ranked to the same number of flags on real_dev, robustness, the training runs
behind the arms, threshold uncertainty);
(4) the exploratory secondary comparisons: final variants of the tuning grid, trained ensembles vs prompted LLMs, the
real-dev-shot Llama, S (+ real_dev notes, cross-fitted), D (distillation) and R (relabelling), with the variant choice, the
distillation teacher and the agreement of the panel with the silver labels; (5) the error profile (exploratory): false alarms
by look-alike type (with P1's pair compared at the same number of flags on real_dev), recall by CRITICAL subtype and the
confusion of the key systems; (6) robustness and cost (exploratory): seed variation, threshold transfer (synthetic-dev vs
real-dev threshold, over every scored system once per set of prediction folders: the untrained twin and the single seeds
included), the in-sample real_dev vs real_test gap of every distinct system (the prompted LLMs included) and latency;
(7) the improvement cycles in numbers: the AI panel (the check on synthetic notes with known labels, real_dev, real_test,
deliberation in counts, and the optional open-weight check of round 0 on real_dev), the
two data-v2 pilots and the rejection, the scoring bug fix and Stage 2; (8) a summary generated from the data. Every number and
every sentence about a result is generated from the files; the static text only explains what is shown. Inputs:
`results/final/{final_analysis.json, variant_choice.json, ablation_model_choice.json, latency.json}` (or
`results/final/dev_dry_run/final_analysis.json`), the post-hoc real_dev checks `results/final/posthoc_dev_checks.json`
(`python -m consulttrace.eval.posthoc_dev`; no real_test file read), the open-weight panel check
`results/final/panel_open_weight_check.json` (`python -m consulttrace.panel.open_weight_check`; real_dev only),
`data/real/distill/{teacher_summary.json, pool_manifest.json}`,
`data/synthetic/panel_validation/final/stats.json`, `data/real/panel/{dev,test}/final/stats.json`,
`data/synthetic/v2/acceptance.json` (and the pilot files it names), `results/experiment_logs/invariance_{bf16,fp32}.json`,
the training logs behind P3 (`results/experiment_logs/{lora_Lwith_v1_s13, lora_Lwithout_v1_s13, qwen2.5-1.5b_lora}.json`),
`results/stage2/stage2_results.json`.

**Test lock.** Notebooks 01 and 02 compute no metric on `real_test` and open no real_test prediction or label file for that
purpose: the helper's loaders refuse that split, and the registered protocol (`docs/research_protocol_v2_1.md` §13, enforced
by `src/consulttrace/eval/test_lock.py`) allows real_test metrics only in the final analysis, after the systems freeze and the
frozen AI-panel test labels. Notebook 01 shows the real_test notes only as aggregate counts (no note or statement id).
Notebook 03 opens no real_test prediction or label file either: its real_test numbers are read
from `results/final/final_analysis.json`, which the final runner writes under the test lock.

## How to run

Set up the environment as in the main README (§7: Python 3.12, `requirements.txt` or `requirements.lock`, which include
`jupyter` and `nbconvert`). Then, from the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
PYTHONPATH=src .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline.ipynb
PYTHONPATH=src .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_experiments.ipynb
```

or open them interactively (`.venv/bin/python -m jupyter lab`) and run all cells. Each notebook finds the repository root
itself (the folder that holds `README.md` and `src/`), changes into it and puts `src/` on the import path, so it can be
started from `notebooks/` or from the root. Optional systems whose prediction folders are not present yet (e.g. a float32
re-score still running) are listed as "not included" and left out; the notebooks print which ones.

Figures are drawn inline: the first cell runs `%matplotlib inline`, and `nb_helpers` selects the inline backend again in a
Jupyter kernel whenever a backend that cannot show figures is active — `MPLBACKEND=Agg` in the environment (which ipykernel
keeps), or the Agg backend that `consulttrace.report.final_figures` selects on import so that the deck builder stays headless.
Warnings are printed with repository-relative file names, so no machine-specific path ends up in a committed output.
