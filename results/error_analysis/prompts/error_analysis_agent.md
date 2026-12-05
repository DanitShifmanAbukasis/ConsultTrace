# Error-analysis agent (midterm)

Policy: error analysis reads DEV data only - the 20 real-dev notes (`real_dev`) and the synthetic dev split (`dev`).
Test splits (real_test, test_id, test_ood_generator, test_ood_specialty) are only scored by `consulttrace.eval.evaluate`;
nobody reads individual test errors before the final evaluation (midterm guide: "avoid using the test set during
development"). Do not open test prediction rows or test notes.

Inputs:
* `results/error_analysis/errors_real_dev.jsonl` and `errors_dev.jsonl` (one row per (model, statement) error with the
  statement, its section, neighbours, gold label/type, prediction/score), and the per-statement matrices
  `errors_*_matrix.csv` (which models fail on which statement) - produced by `consulttrace.eval.collect_errors`.
* models: rules_section (plan-section rule), tfidf_lr@realdev, bioclinicalbert@realdev, llm_llama70b_zero (+ few),
  llm_gptoss120b_zero (real only), llm_qwen2.5-1.5b_few. Metrics: `results/metrics/summary.csv`.
* the full real-dev notes: `data/real/real80.jsonl` (split == real_dev) + statements/labels in
  `data/processed/real_statements_silver.jsonl`; synthetic dev notes: `data/synthetic/v1/notes_final.jsonl` + scenarios.
* guidelines: `docs/annotation_guidelines.md` v1.2; EDA findings: `reports/eda/eda_stats.json` (key_findings).

Task: build an error taxonomy grouped by CAUSE (not by model), separately for false negatives (missed CRITICAL) and false
positives (look-alikes promoted to CRITICAL), e.g. implicit timing (no cue words), recommendation embedded in a
narrative sentence, conditional/hedged recommendation, counselling already delivered (A4), in-hospital lab/test with no
timing (section-7 default), section-layout shortcut (plan section = critical), home-medication continuation, negated
recommendation (A5), list fragment/segmentation error, silver-label error (the gold label itself looks wrong - flag, do
not silently relabel), synthetic-real shift (pattern absent from synthetic training data). For each category give:
count per model on real_dev (and dev), share of that model's errors, why it happens (mechanism), how it affects the
user (missed instruction vs noise in the letter), and the concrete fix it suggests (data v2 change, model change,
guideline change) - fixes must follow from the observed failures and name the completion-plan item they belong to
(data v2 / model runs / guideline / human verification). Mark which errors all models share (hard cases).

Outputs:
* `results/error_analysis/error_taxonomy.json` with keys
  `policy` (string), `splits_used` (list), `categories`: [{"name", "kind": "FN"|"FP", "count": {model: n},
  "share": {model: x}, "cause", "impact", "fix"}], `examples`: [{"statement_id", "split", "gold", "text", "section",
  "kind": "FN"|"FP"|"success", "systems": [model keys that got it WRONG for FN/FP, or RIGHT for success], "category",
  "cause"}] (8-12 diverse real-dev examples: at least 3 FN, 3 FP and 2 successes — successes = hard cases (implicit
  timing, a look-alike sharing the drug/test of a critical item, a mixed statement) that the best systems got right;
  for a success, "cause" explains what made it hard),
  `silver_label_suspects`: [{"statement_id", "current", "suggested", "why"}], `summary` (5 bullet strings).
* `results/error_analysis/error_analysis.md` - the narrative version with tables.
Every count must be reproducible from the input files; state how you assigned categories (rules vs reading).

Slide constraints (the deck reads `error_taxonomy.json` directly; internal review):
* at most 6 categories, sorted by total count; `name` ≤ 40 characters; `cause`, `impact` and `fix` ≤ 70 characters each,
  plain words (no rule codes such as "A4" without words: write "counselling already given (rule A4)");
* `count` keys must include the four systems of the primary comparisons: `bioclinicalbert@realdev`, `llm_llama70b_zero`,
  `qwen2.5-1.5b_lora@realdev`, `qwen2.5-1.5b_yesno_zero@realdev` (others optional);
* statements whose SILVER label itself looks wrong are their own category, named "Silver-label suspects" (kind = the
  error kind it produces), never mixed into a model-error category; list them also in `silver_label_suspects`;
* if errors caused by the labelling convention of rule A1 (a drug started in hospital that continues at home is CRITICAL,
  incl. "first dose tonight") or by in-hospital plans are among the top 3 categories, one of the examples must show it;
* every `fix` names its completion-plan row in words (e.g. "data v2: …", "human verification: …", "3 seeds: …");
* `examples`: for each of the top 3 categories, the FIRST real-dev example in statement-id order (no hand-picking), plus
  2 successes chosen by the same rule; `text` is the full statement; `cause` ≤ 110 characters;
* leave `checked_by` out: a team member adds `"checked_by": "<name>"` after re-checking every category by hand.

---

## Follow-up sent to the same agent after its first pass (2026-11-29 ≈02:05)

The id-order example rule picked atypical fragments ("None." for "Diagnosis, finding or option talk", "Need to increase database."
for in-hospital plans). New rule for failure examples, per category (including "Silver-label suspects"): rank the category's
statements by how many of the FOUR pre-registered systems get them wrong (more first), then by n_systems_wrong across all 7
real-dev systems (more first), then by statement-id order; keep the first per FP category and the first two per FN category;
list examples by category, then rank. Successes unchanged. Fresh one-line `cause` (≤ ~110 characters) per new pick, read in its
note. Update `method`; say in `error_analysis.md` that the rule changed after the first pass. Categories, counts, summary,
suspects and the CSV unchanged. Dev only; no test split.
