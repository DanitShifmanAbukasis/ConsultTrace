# Publication notes

What this public repository leaves out or shortens, and why (decisions D34–D36; final-milestone additions: the AI judge
panel, data v2 and experiment D, below). Nothing here changes a reported number: every metric can be recomputed from the
published files (README §7).

## 1. MTSamples text

The real notes come from MTSamples ([`../data/real/PROVENANCE.md`](../data/real/PROVENANCE.md)). Its terms let users
"print, share, or link to these sample reports for educational purposes", with credit and a link to
https://www.mtsamples.com; republishing them in a public repository is not addressed. So:

* **Not published:** the files that hold the text of the 80 notes or their statements (the MTSamples block of
  [`../.gitignore`](../.gitignore); SHA-256 in [`../data/real/SHA256SUMS_excluded`](../data/real/SHA256SUMS_excluded)).
  They can be rebuilt from the MTSamples CSV (README §7).
* **Published as public versions:** reports that quote the real notes at length. They are written by
  `python -m consulttrace.real.public_versions` from the originals, which the team keeps (git-ignored; SHA-256 in
  [`../data/real/SHA256SUMS_withheld`](../data/real/SHA256SUMS_withheld)). Every span of six or more words found in a
  real note, every quotation found in a real note and every table cell equal to a real statement is replaced by
  "[MTSamples text withheld]"; §2 explains the withheld ids. Counts, categories and conclusions are unchanged.

  | Public version | Original (not published) |
  |---|---|
  | [`../reports/eda/EDA_report_public.html`](../reports/eda/EDA_report_public.html) | `reports/eda/EDA_report.html` |
  | [`../results/error_analysis/error_analysis_public.md`](../results/error_analysis/error_analysis_public.md) | `results/error_analysis/error_analysis.md` |
  | [`../results/error_analysis/error_taxonomy_public.json`](../results/error_analysis/error_taxonomy_public.json) | `results/error_analysis/error_taxonomy.json` (read by the deck builders) |
  | [`../data/real/annotation/adjudicated/adjudication_report_public.md`](../data/real/annotation/adjudicated/adjudication_report_public.md) | `data/real/annotation/adjudicated/adjudication_report.md` |
  | [`../data/real/annotation/guideline_issues_public.md`](../data/real/annotation/guideline_issues_public.md) | `data/real/annotation/{A,B}/batch_{1..4}_guideline_issues.md` |

  *Known hash mismatch.* `SHA256SUMS_withheld` lists `results/error_analysis/error_analysis.md` with the SHA-256 of the
  copy Danit edited for the midterm v3 package (2026-12-02/03: review identifiers and wording; [`run_log.md`](run_log.md)),
  from which the committed public version was written (its notice quotes the same hash). The build machine kept the
  earlier copy of 2026-11-29, so there `shasum -a 256 -c data/real/SHA256SUMS_withheld` fails for this one file (the
  other eleven match) and `python -m consulttrace.real.public_versions --check` reports this public version and the hash
  list as out of date. Both files are left as they are; only `public_versions` reads this original (no metric depends on it).

* **Published unchanged, as short illustrations (midterm only):** a few statements of four real dev notes on slides 7, 10
  and 16 of the midterm talk, with a source line and link on each of those slides (the talk as presented; kept as a
  record). Since the final milestone, real_dev text appears only paraphrased or cut to fewer than six words: the README
  figures `visuals/example_real_note_before_after.png` (statements cut to five words) and
  `visuals/example_input_output.png` (a paraphrase), the README examples, the final talk and the paper, each credited to
  MTSamples. Generic phrases such as "no known drug allergies" also occur in the synthetic notes.
* **Text-free copies for the metrics:** `data/processed/real_statements_silver_notext.jsonl` and
  `data/processed/real80_notes_meta.jsonl` (`python -m consulttrace.real.text_free`) hold every id, split, label and
  metadata field of the git-ignored files, without their text.

**Final milestone: the same rule for the new data** (`.gitignore`, MTSamples block):

* **AI judge panel on the real notes** ([`panel_protocol.md`](panel_protocol.md) §11). The packets, every round's answers
  (the judges' reasons and arguments quote the notes), the deliberation packets and the transcripts of the real phases
  (`data/real/panel/<phase>/`) contain MTSamples text and stay local. Public: each phase's `final/` folder — labels,
  round-0 majority labels, votes, statistics and manifest, ids and labels only — and the label files
  `data/real/labels/real80_panel*.jsonl` (later with `real80_panel.manifest.json`). The statement files built from the
  panel labels (`data/processed/real_statements_panel*.jsonl`) repeat the statement text and stay local. The synthetic
  validation (`data/synthetic/panel_validation/`) is public in full (synthetic text). The deliberation showcase
  `results/final/showcase/panel_deliberation_showcase.json`, made for the final talk's deliberation slide (which carries
  the MTSamples source line), quotes one real_dev statement and condenses the judges' arguments; it is a short
  illustration in the sense of the bullet above, from a real_dev note only. Real_test statements and their ids are never
  quoted.
* **Data v2.** The scenario plan stores the MTSamples style-exemplar excerpts given to the generators
  (`style_exemplars[].text`) and the raw generation records store the rendered prompts that contain them; both stay local
  (`data/synthetic/v2*/scenarios.jsonl`, `raw/`). `python -m consulttrace.gen.public_v2` writes the public, text-free
  copies — `scenarios_public.jsonl` (each exemplar kept as source note id, section, length and SHA-1) and `raw_public/`
  (each exemplar block replaced by a placeholder naming it) — and `public_check.json`, a word 6-gram check that the public
  files and the generated notes do not carry exemplar text beyond stock clinical phrases. The generated notes are published
  like v1 (synthetic text).
* **Experiment D.** The unlabelled pool notes and statements, the teacher-labelled statement files and the teacher's raw
  replies hold MTSamples text and stay local. Public: `data/real/distill/pool_manifest.json` (filters, counts, note ids,
  near-duplicate checks), `teacher_summary.json` and the teacher's text-free prediction file and configuration
  (`teacher/llama70b_zero_pool/pool.jsonl`, `config.json`).

Whether the team may publish more of the MTSamples text is an open decision; until it is made, the rule above applies.

## 2. The pending human labels

> **Status (final milestone, 2026-12-17): superseded.** The human checks described below were replaced by a five-judge
> AI panel that labels every real statement (decision D37, registered as amendment 2; approved by the course instructor,
> D41; [`panel_protocol.md`](panel_protocol.md)); the real_test notes were labelled by the panel after the systems
> freeze (packets built 2026-12-18 09:14:56, labels frozen 10:52:36, `logs/registration/test_panel_labels.sha256`). The public versions of §1 stay as they are: they keep withholding the ids of the 60 test notes and of the 10
> former blind-check notes. The rest of this section is the record of the midterm plan.

Two human checks are still to come (`annotation_tool/human_annotation_quickstart.md`): the blind check of 10 real dev
notes, and the gold labels of the 60 real test notes after every final system is frozen (decision D30).

* In the public versions of §1, the ids of statements and notes from these 70 notes are replaced by "[id withheld]"
  and table rows about them are emptied, so that a report cannot be read against the rater tools. The ids can be
  restored once the corresponding human labels are exported (blind check: the 10 dev notes; gold pass: the test notes).
* The machine-readable labels and predictions of every real statement stay published (`data/real/labels/`,
  `data/real/annotation/`, `results/predictions/`), because the reported metrics are recomputed from them. The raters,
  the two team members, hold the full data locally in any case; the protocol relies on them not opening these files
  before they export their labels (`annotation_tool/human_annotation_quickstart.md`, §0).
* The rater tools are built locally and are not published; `tests/test_gold_protocol.py` checks that the rater pages
  carry no labels (it needs the real notes). The synthetic-note read tool shows the dataset labels by design: it is a
  review of synthetic labels, not a blind task.
* Nine statements of the blind-check notes were shown with labels on slides before the check
  (`annotation_tool/blind_check_exposed_statements.json`); the agreement will be reported with and without them.

## 3. Historical records that keep internal review identifiers

Some records written during the midterm work (2026-11-29) cite findings of internal review rounds run by LLM agents,
by identifier (`L2-…`, `L3-…`, `L3R-…`, `L3F-…`, `QA-REPRO C-…`). The review reports are not part of this repository.
These records stay unchanged: the registered file is hashed in `logs/preregistration.log`, and the result file is
compared value by value by `consulttrace.eval.reproduce`, so editing them would break the registration record or the
reproduction. The text next to each identifier states the issue:

| Identifier | Where | What it refers to |
|---|---|---|
| "L2 reviewer's concern" | `configs/primary_comparisons.yaml` (sensitivity analyses) | that primary #2 may reflect the labelling convention (rule A1) rather than synthetic training, and that only the trained systems get a real-dev threshold |
| L3-04 | `configs/primary_comparisons.yaml` (final analysis), `logs/preregistration.log` | the registered final analysis (decision D30) |
| L3-09 | the same two files | adding the prompted Llama-70B with two real-dev notes as examples to the final systems |
| L3-12 | `logs/preregistration.log` | the check that the first commit holds the registered block unchanged |
| L3R-03, L3R-06, L3R-08, QA-REPRO C-13 | `configs/primary_comparisons.yaml` (amendment 1), `logs/preregistration.log` | the points fixed in amendment 1: seed ensembles as primary systems, the look-alike model choice, the real-dev-shot notes, the freeze date, the test-use ledger and the gold-set rules |
| QA-REPRO C-17 | `logs/preregistration.log` | the clarification of "before any result" |
| L3F-03 | `logs/preregistration.log` | a rewrite of the local git history before its first push |
| L2-32, L3-02, L3-07, L3F-02 | `results/metrics/sensitivity_real_test.json` (`note` fields) and the code that writes them, `src/consulttrace/eval/sensitivity.py` | the exploratory analyses added after the results: threshold resampling, the look-alike ablation lenses, the subset without the positives in medication lists, HPI and ROS sections, and the seed ensembles |
| L2-27 | `results/error_analysis/error_taxonomy.json` (not published; its public version says "an internal review") | the renaming of the error categories after their first pass |

## 4. Development history

The project was developed in the team's local git repository; its tag `midterm-v1` and the commits named in
`logs/preregistration.log` are there, not in this public repository, which starts from the approved proposal and a
snapshot of the submission. Files described as being "in the git history" are kept by the team. The SHA-256 values in
`logs/preregistration.log` let anyone check that `configs/primary_comparisons.yaml` is the registered version.

## 5. Prompts and agent instructions

Every prompt and LLM-agent instruction behind data, labels and results is indexed in
[`../prompts/README.md`](../prompts/README.md), including the AI judge panel's prompts (`prompts/panel/`, frozen in
amendment 4). Two instructions of the same agent session are not included because they
are not part of the method: the literature search (its result is `docs/literature_review.md`, drafted by an LLM research
agent) and the build of the annotation tool.
