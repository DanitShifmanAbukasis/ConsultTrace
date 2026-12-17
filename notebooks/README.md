# Notebooks

Executed Jupyter notebooks that walk through the data and the first models of ConsultTrace. They run top to bottom from a
fresh clone on a laptop CPU: no model, LLM or GPU is run — every system's predictions are read from
`results/predictions/`. They read only committed, text-free files (ids, labels, scores and summaries), so the git-ignored
MTSamples note text is neither needed nor shown. Loaders and metric glue live in
[`src/consulttrace/report/nb_helpers.py`](../src/consulttrace/report/nb_helpers.py), which reuses the project's evaluation
code (`consulttrace.eval.final_analysis`, `consulttrace.eval.evaluate`) rather than re-implementing the metrics.

| Notebook | What it shows | Runtime |
|---|---|---|
| [`01_data_exploration.ipynb`](01_data_exploration.ipynb) | the synthetic corpus v1, the quality checks of its labels, the 80 real notes (text-free), the reference labels, the real-vs-synthetic gap and the data-v2 acceptance criteria | ≈ 10 s |
| [`02_baseline.ipynb`](02_baseline.ipynb) | baselines and the first trained models on the synthetic test splits (midterm, stored) and on the 20 real_dev notes with the AI-panel labels | ≈ 10 s |
| `03_experiments.ipynb` | not yet: the final experiments and the real_test results, written after the registered final analysis | — |

**`01_data_exploration.ipynb` — data exploration.** Describes how the synthetic notes were made (labels planted before an
LLM writes the text) and what the corpus contains: notes per split, specialty and generator; statements per label type and
CRITICAL subtype, planted look-alikes vs rule-labelled statements; note lengths; one example note rendered statement by
statement. It then shows the quality checks of the synthetic labels (deterministic validation, the cross-family audit, the
AI judge panel validated on 30 synthetic notes with known labels), the 80 real MTSamples notes as text-free metadata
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
check estimates the optimism), followed by the synthetic-to-real gap and a short "what we learn". Inputs:
`results/predictions/<system>/{config.json,dev.jsonl,real_dev.jsonl}`, `results/metrics/<system>.json`,
`data/real/labels/real80_panel_dev.jsonl`, `data/real/labels/real80_silver.jsonl`,
`data/processed/real_statements_silver_notext.jsonl`, `data/processed/synthetic_statements.jsonl`.

**Test lock.** Neither notebook computes a metric on `real_test` or opens a real_test prediction or label file for that purpose:
the helper's loaders refuse that split, and the registered protocol (`docs/research_protocol_v2_1.md` §13, enforced by
`src/consulttrace/eval/test_lock.py`) allows real_test metrics only in the final analysis, after the systems freeze and the
frozen AI-panel test labels. The final test results will be in `03_experiments.ipynb` and `results/final/`.

## How to run

Set up the environment as in the main README (§7: Python 3.12, `requirements.txt` or `requirements.lock`, which include
`jupyter` and `nbconvert`). Then, from the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
PYTHONPATH=src .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline.ipynb
```

or open them interactively (`.venv/bin/python -m jupyter lab`) and run all cells. Each notebook finds the repository root
itself (the folder that holds `README.md` and `src/`), changes into it and puts `src/` on the import path, so it can be
started from `notebooks/` or from the root. Optional systems whose prediction folders are not present yet (e.g. a float32
re-score still running) are listed as "not included" and left out; the notebooks print which ones.
