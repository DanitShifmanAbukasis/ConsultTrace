# code-eval — test lock, label-set plumbing and the final-analysis runner (final milestone)

Agent report, 2026-12-17. Scope (owned): `src/consulttrace/eval/{evaluate,compare}.py`, new
`src/consulttrace/eval/{test_lock,final_analysis}.py`, `src/consulttrace/data/build.py`, `src/consulttrace/real/text_free.py`,
new `configs/final_analysis.yaml`, new `tests/test_final_analysis.py`, new `results/midterm_test_manifest.json`, this report.
No GPU work, no git commit, `consulttrace.eval.reproduce` not run.

**Test firewall.** No metric was computed or printed on real_test. No `results/predictions/*/real_test.jsonl` was opened
except to hash it (midterm manifest, lock checks). Checks on real data used real_dev only: a dry run with silver as the
dev labels written to a scratch folder (deleted), and in-process re-evaluations of non-test splits. Two reads touched all 80
notes without computing any metric: the silver rebuild was compared byte for byte with the shipped processed file
(nothing printed), and the dry run rebuilt the silver provenance (`sensitivity.build_provenance`) for the D25 subsets but
used only its real_dev rows. Every test uses toy data in temporary folders.

## 1. What was built

| Path | Content |
|---|---|
| `results/midterm_test_manifest.json` | written **10:56:15 IST**, before any final-phase prediction existed: SHA-256 of the 30 `results/predictions/*/real_test.jsonl`, all git-tracked and unmodified at HEAD `d70e207` (checked: `git status` clean for `results/predictions`) |
| `eval/test_lock.py` | the lock (rules a/b below), `logs/test_label_reads.jsonl` logging, `--status` and `--write-midterm-manifest` (refuses to overwrite) |
| `eval/evaluate.py` | `--splits`; the lock for each model on real_test (by default real_test is skipped with a note when the lock refuses; `--splits real_test` makes a refusal an error); any label set; `--synthetic-statements`; `--out-dir`; `excluded_note_ids` honoured |
| `eval/compare.py` | the lock when `--split real_test` (refusal = error, one log line); any label set; `_load` checks the lock and drops excluded notes |
| `data/build.py` | label files validated (`check_labels`): full sets must label every statement; `panel_dev*` sets keep only whole real_dev notes (a partly labelled note or a non-dev note is an error); extra panel fields dropped except `label_source`; `--synthetic-out` |
| `real/text_free.py` | also writes `_notext` copies of `real_statements_{panel_dev,panel_dev_r0maj,panel,panel_r0maj}.jsonl` when they exist (no change otherwise; `--check` passes) |
| `configs/final_analysis.yaml` | documented template following amendment 2. LoRA and the Qwen twin use the `*_fp32` re-scores (bug fix 1). Llama and gpt-oss stay as they are (the p2 parser changed none of their predictions). It names `llm_llama70b_realdevshot`, T1 / T2 / v2 candidates with `best_of` final variants, S (`<model>_S_f<k>_s<seed>`) and R (R0 = v1). The look-alike arms remain TODO (the v1 / v2 decision) |
| `eval/final_analysis.py` | the runner: `--dev-dry-run`, `--choose-ablation-model`, `--choose-variants`, final mode |
| `tests/test_final_analysis.py` | 16 tests (toy data) |

**Lock rule** (`test_lock.check`): a real_test metric is allowed only if (a) labels = `silver` and every prediction file read
matches `results/midterm_test_manifest.json`, or (b) labels ∈ {`panel`, `panel_r0maj`}, `results/final_freeze_manifest.json`
exists **and none of its prediction files changed**, and `data/real/labels/real80_panel.manifest.json` exists, matches
`real80_panel.jsonl` (SHA-256, row count, every file in its `files`) **and postdates the freeze**. The bold parts are
integrity checks I added. Log line: `{time_ist, tool, models, label_set, purpose}`.

## 2. Decisions where the brief left room

**Amendment 2** (`configs/primary_comparisons.yaml`, registered 10:59, i.e. after this brief started) operationalises the
final analysis, and the runner and configuration follow it:
* panel labels, with `real_dev` panel labels for every threshold and choice;
* the primary-3 rule;
* cross-fitted S;
* D25 subsets scored against the panel labels;
* the (a)–(c) sensitivity analyses;
* the test lock;
* bug fix 1: the P1 systems are the `*_fp32` LoRA and twin folders;
* 'tuning': `best_of` + `--choose-variants`, with candidates listed simplest first, so a tie goes to v1, then to the
  simpler variant (order v1, T1, T2, v2).

1. **Per-model lock in evaluate.** Under silver, the hash check is per file, so the default run skips real_test only for the
   refused models. That keeps `reproduce` working after new systems have appeared: it re-derives every midterm system, and
   new systems' real_test is skipped in both runs.
2. **Reproduce scratch copies.** `reproduce` symlinks `results/predictions` into a temporary root that has no
   `results/midterm_test_manifest.json` and no `logs/`. The lock therefore looks up the manifests in the project the symlink
   points into and logs there, with the purpose tagged "[run from a scratch copy of the project]". Expect two log lines per
   `reproduce` run (evaluate + compare). Simulated: all 30 midterm systems and all 16 real_test compare pairs are allowed.
3. **Outputs that `reproduce` must not see.** Metrics with another label set or synthetic file go to
   `results/metrics/<labels>[+<stem>]/`, and comparisons to `results/metrics/<labels>/`. compare marks the midterm primaries as
   primary only with silver labels. The silver outputs keep exactly the same keys.
4. **Fail loudly.** `load_gold` stops if the label set's statement file is missing. It used to skip silently, which meant no
   real metrics. `data.build --real-labels X` stops if X's label file is missing (except the default, silver).
5. **Excluded notes (late requirement).** `config.json` `"excluded_note_ids": {split: [...]}` is handled as follows:
   * evaluate does not require those notes (no exit code 2). It reports `excluded_notes` and `n_excluded_statements` in
     `coverage`, plus `n_excluded_predictions_dropped` when predictions for them exist, which are dropped. These keys appear
     only for such runs.
   * compare drops them.
   * The runner uses them as the default `exclude_notes_dev`. An explicit YAML value wins, and a difference is reported in
     the system's `checks`.
6. **Reference labels in the runner** come from the raw `data/real/labels/real80_<set>.jsonl`, checked with
   `build.check_labels`, plus the text-free silver metadata. It works without MTSamples text and without
   `real_statements_panel*.jsonl`. In the final mode, thresholds use `labels.dev` (`panel_dev`, the labels the systems are
   frozen with). The real_dev rows of `real80_panel.jsonl` are compared in `dev_label_consistency`, with a warning if any
   differ.
7. **Final mode** requires the lock (b) **and** every prediction folder it reads to be in the freeze manifest, with
   unchanged real_dev and real_test files. An unavailable P1 or P2 system stops the run. An unavailable P3 is reported, and
   Bonferroni stays at 3.
8. **One authorised read.** The registered sensitivity analyses use silver, r0maj and unanimous labels and the D25 subsets.
   They run inside the final run and are logged once, with the label sets named in `purpose`.
9. **Primary-3 choice.** The PR-AUCs are compared at 12 decimals, and a tie goes to LoRA. The rule is strict: if the chosen
   model has no "without" arm, P3 is not available; it does not fall back to the other model.
   `--choose-ablation-model` records the choice in `results/final/ablation_model_choice.json`, and the final run stops if
   the rule then gives another model.
10. **Cross-fitting** follows the repository convention: `configs/real_dev_folds.json` and the training agent's
    `<model>_S_f<k>_s<seed>` runs (`--add-real-fold k`). Fold k's
    members are trained on fold k's notes and score and threshold the other fold. `fold_notes_are: held_out` declares the
    opposite. The convention is checked against `real_dev_in_training_notes` and `threshold_realdev_notes`, which
    `data.ablation.fold_record` writes into `config.json`. The S real_dev files hold all 20 notes; only each fold
    ensemble's out-of-fold notes are used. Every threshold of every system is recomputed from the scores with
    `labels.dev`; the trainers' stored thresholds (chosen on silver) are never used.
11. **Sensitivity.** For (a) silver and (b) r0maj there are two variants: thresholds re-chosen on that label set's dev
    labels (`thresholds_rechosen`), and the main thresholds kept (`thresholds_fixed`). (c) unanimous first-round votes and
    the D25 subsets use the main thresholds. Each row shows 95% and 98.33% intervals and the decision rule at 98.33%. The
    positive-only D25 subsets are decided on recall. The P3 model stays the main choice.
12. **Registered settings are constants**: 2,000 resamples, seed 0, α 0.05, 3 primaries. The final mode refuses any other
    resample count, seed or dev label set.
13. **Final variants** (amendment 2 'tuning'): `best_of: [v1, T1, T2, v2]` takes the candidate seed ensemble with the
    highest real_dev PR-AUC, compared at 12 decimals, with ties to the earlier candidate. `--choose-variants` records the
    choice in `results/final/variant_choice.json`, and the final run stops on a difference. "Final variant vs its v1
    version" is reported as not applicable when v1 itself is chosen. `best_of` systems may not be used in a primary.
14. **Extra registered secondary.** Agreement of the reference labels with silver for each split (the
    "human–silver agreement" item, with the panel as the reference).

## 3. `results/final[/dev_dry_run]/final_analysis.json` (schema_version 1; full schema in the module docstring)

`schema_version, what, mode, created, registered, evaluation_split, in_sample, notes, settings, inputs {config, git_head,
labels, prediction_files (SHA-256 of every file read), synthetic_files, fold_files, freeze_manifest, test_lock}, systems
{name: label, kind, prediction_dirs, available, reason, excluded_dev_notes(+_source), thresholds {real_dev,
real_dev_by_fold, real_test_applied, synthetic_dev, synthetic_dev_config}, checks, metrics {split: in_sample_threshold,
pr_auc, operating_points {real_dev_threshold | synthetic_dev_threshold | answers: metrics.compute + f3, recall_by_subtype,
confusion, note counts, bootstrap}}}, primary_3_model_choice, variant_choice, primary [... result {a, b, delta {m: value, ci95,
ci_primary}}, decision, decision_text, reported_next_to_it {synthetic_dev_threshold, pr_auc}], secondary [...],
sensitivity {label_sets, unanimous_r0, d25_subsets}, label_agreement, dev_label_consistency, warnings`.
Tables in `tables/`: `systems, thresholds, fp_by_type, recall_by_subtype, confusion, primary, secondary, sensitivity,
label_agreement` (.csv). Also `summary.md`.

## 4. How to run (repository root; `PYTHONPATH=src .venv/bin/python -m ...`)

```bash
consulttrace.data.build --real-only --real-labels panel_dev        # when real80_panel_dev.jsonl exists (also: panel_dev_r0maj)
consulttrace.eval.final_analysis --dev-dry-run                     # real_dev only, in-sample -> results/final/dev_dry_run/
consulttrace.eval.final_analysis --choose-ablation-model           # primary-3 model (real_dev) -> results/final/ablation_model_choice.json
consulttrace.eval.final_analysis --choose-variants                 # final variant per model (real_dev) -> results/final/variant_choice.json
consulttrace.eval.test_lock --status --labels panel                # before the final run: prints ALLOWED / REFUSED, computes nothing
consulttrace.eval.final_analysis                                   # final mode (lock b) -> results/final/
consulttrace.eval.evaluate --models <m> --real-labels panel_dev --splits real_dev   # -> results/metrics/panel_dev/
```

## 5. Verification

* `pytest -q`: 136 passed and 1 failed. The failure is `test_no_machine_paths_staged_for_commit`, caused by
  `reviews/agent_reports/code-train.md` (another agent's file, committed in 33a4319), which contains a home path. None of
  my files contains one. The suite had 51 tests before; 16 are mine and the rest came from other agents.
* The silver rebuild through the new `build_real` is byte-identical to `data/processed/real_statements_silver.jsonl`.
* Six midterm systems re-evaluated in-process on every split except real_test: 0 differences from the shipped
  `results/metrics/*.json`; no coverage problems.
* Dry run on real_dev with silver as the dev labels:
  * the matched twin's threshold equals its midterm `threshold_real`;
  * the synthetic-dev threshold equals `threshold_synthetic_dev`;
  * the LoRA and BERT ensemble thresholds equal `sensitivity.seed_ensemble`'s;
  * real_dev metrics of the twin, Llama and gpt-oss equal the shipped real_dev entries;
  * no real_test file was read;
  * about 5 s with 2,000 resamples.
* The fold file parses into 10 + 10 notes covering all 20 real_dev notes.

## 6. Open points for the orchestrator

1. **Registration.** Amendment 2 is now committed (e1cc2c2). It registers the panel labels, the real_dev panel labels for
   thresholds and choices, the S cross-fit, the fp32 rule and the tuning rule, all as implemented here. One operational
   detail is not in it: ties in the tuning rule follow the order v1, T1, T2, v2 ("then simpler"); that order is set in the
   YAML and documented there.
2. **`.gitignore`.** `data/processed/real_statements_panel*.jsonl` without `_notext` hold MTSamples text. Add them next to
   `real_statements_silver.jsonl`, then run `python -m consulttrace.real.text_free` to write the text-free copies.
3. `eval/sensitivity.py` and `eval/calibration.py` (not my files) compute real_test silver metrics during `reproduce`
   without a log line. sensitivity now passes the lock through `compare._load`; calibration has no check. I suggest that
   their owners add `test_lock.require(...)`.
4. **Freezing thresholds.** The ensemble and cross-fit thresholds are computed by the runner, not stored in a
   `config.json`. Run `--dev-dry-run`, `--choose-ablation-model` and `--choose-variants` just before `systems_freeze`, and
   hash or commit `results/final/dev_dry_run/final_analysis.json` and the two choice records. The final run recomputes them
   from the same frozen files.
5. The freeze manifest must list **every** prediction folder the YAML names: seed members (`*_fp32` for LoRA and the
   twin), fold members, the look-alike arms, every `best_of` candidate, the real-dev-shot run, Llama and gpt-oss.
   The YAML uses the `@realdev` folders; the folders without `@realdev` have the same scores and would work equally.
6. None of the newly named folders is in this working copy yet: `*_fp32`, `llm_llama70b_realdevshot`, T1 / T2 / v2,
   S and R. A dry run now reports P1 as unavailable until the fp32 re-scores exist; P2 runs.
7. TODOs left in the YAML: the P3 arms (v1 or v2), and removing the `*_v2` candidates from `best_of` unless data v2 is
   accepted by the freeze.
8. The final mode is tested only on toy data, as required. Run the dry run with `panel_dev` as soon as those labels exist.
9. Fix `reviews/agent_reports/code-train.md` (its home path makes `test_no_machine_paths_staged_for_commit` fail).
