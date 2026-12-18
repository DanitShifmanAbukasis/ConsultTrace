# AI judge panel — protocol (`panel_v1`)

The reference labels of the final milestone come from a panel of five LLM judges instead of human annotators (human
annotation of all statements is not feasible for the team; the instructor's approval has been requested). This document
fixes the protocol before any judge runs: roles, blindness, rounds, decision rules, outputs, the validation on synthetic
notes, the commands, and the limitations. Code: `src/consulttrace/panel/` (one command-line tool per step, §10); judge
prompts: `prompts/panel/`; tests: `tests/test_panel.py`.

The panel labels exactly what the earlier annotators labelled: every statement (sentence-level unit of
`consulttrace.segment`) of a consultation note gets one of `CRITICAL` (with a subtype), `HISTORY`, `RULED_OUT`,
`DONE_INPATIENT`, `INPATIENT_PLAN`, `OTHER`, under [`annotation_guidelines.md`](annotation_guidelines.md) v1.2.1 — all
sections: §2 decision question, §3 labels, §4 ordered edge-case rules, §7 real-note table, §8 adjudication rules A1–A10.
The guidelines are not changed for the panel.

## 1. Judges

Five independent judges with distinct, relevant expertise. All five apply the same guidelines with the same label
definitions; the role only shapes how a judge reads a note (what it notices, how it weighs timing, intent and who has
to act). The role paragraphs are in [`../prompts/panel/roles.md`](../prompts/panel/roles.md).

| Judge id | Role | Lens |
|---|---|---|
| `hospitalist` | Hospitalist who writes discharge summaries | what carries past the hospital door vs what belongs to this admission |
| `pcp` | Primary-care physician who receives the discharge summary and must act on it | the §2 decision question itself: what would be missed after discharge |
| `consultant` | Senior consulting specialist who writes consult notes | intent, addressee and timing of a recommendation; hedged and conditional advice |
| `pharmacist` | Clinical pharmacist, transitions-of-care medication reconciliation | new vs home vs inpatient-only medications, dose changes, stops, durations |
| `toc_nurse` | Transitions-of-care nurse / discharge planner | follow-ups, outpatient tests, pending results, monitoring, patient instructions |

Each judge is a separate LLM sub-agent run by the orchestrator: one sub-agent per judge × packet × round, started with
a fresh context and the launch message stored in the round's key (`tasks[].launch`). All judges use the same base model
(see §12).

**Prompts.** [`../prompts/panel/core.md`](../prompts/panel/core.md) is the shared prompt (task, blindness rules,
output format, final message) with three placeholders; `python -m consulttrace.panel.prompts` fills in the role
paragraph and the full guidelines text (verbatim) and writes `judge_<id>.md` for the five judges, which therefore differ
only in the role paragraph (checked on every build and by the tests). [`deliberation.md`](../prompts/panel/deliberation.md)
holds the instructions of the deliberation rounds. `prompts/panel/SHA256SUMS` lists the SHA-256 of every prompt file and
of the guidelines; every key and the final manifest record the hashes of `prompts/panel/` at the time.

## 2. Blindness and independence

* **Packets show note text only.** A round-0 packet renders each note as its statements in order, under their section
  headings, each with its statement id (`- [note_id#idx] text`; `•` marks a list item). The notes pass through
  `consulttrace.panel.common.label_free()`, which keeps only id, section, text and the list-item flag: a packet never
  shows a label (dataset, silver, annotator A/B, adjudicated or gold), a system prediction, the split, the generator, the
  specialty field, provenance, or anything another judge wrote. Real notes are read from
  `data/real/real80_statements.jsonl`, a file without any label field. The tests check that toy labels and metadata
  never reach a packet.
* **Judges work alone.** The prompt forbids opening, listing or searching any file other than the prompt and the packet
  (label files, predictions and other judges' answers exist in the repository) and any web access, and forbids using
  code or keyword/section heuristics to assign labels (code may only write and validate the output file).
* **Deliberation packets** show the other judges' previous answers attributed by **role**, never by model or run; the
  judge's own answer is marked "(you)". They show no vote tally, no confidence and no reference label.
* **Fixed order.** Notes are ordered by `sha1("consulttrace-panel-v1:" + note_id)`, independent of split, generator or
  file order; all five judges get identical round-0 packets.
* **Test firewall.** Phase `test` (the 60 `real_test` notes) is refused unless the systems-freeze manifest
  `results/final_freeze_manifest.json` exists and its recorded prediction files are unchanged
  (`consulttrace.real.systems_freeze.load`); its SHA-256 is stored in the test key and every later step of phase `test`
  refuses to run if the manifest is missing or different.
* **Integrity.** Packets, keys and outputs are deterministic and are never silently replaced: a rebuild with the same
  inputs is a no-op; a change is refused unless `--force`, and packets are never replaced once answers to them exist.
  The round-0 key stores the SHA-256 of every packet and of every note's statements, each deliberation key those of its
  packets and of every earlier answer file. Every aggregation re-checks the packet and answer hashes, and every new
  rendering of a note (deliberation packets, transcripts) its statements, so a packet, an answer or a statement file
  changed after the fact is detected and refused.

What a judge can still infer: statement ids contain the note id, which shows whether a note is synthetic (`syn-…`) or
real (`mts-…`) and, for synthetic notes, the specialty (§12).

## 3. Round 0 — independent labelling

Each judge labels **every** statement of every note in its packet (default 10 notes per packet). Output, one JSON object
per line, one line per statement id:

```json
{"statement_id": "syn-x-00001#12", "label": "CRITICAL", "subtype": "MONITORING", "confidence": "medium", "reason": "≤ 20 words"}
```

`subtype` is required for `CRITICAL` and `null` otherwise; `confidence` is `high | medium | low`. The panel has no
`uncertain` flag: where the guidelines say to flag a statement uncertain (§4 rule 11, §6, §7, A6), the judge gives the
prescribed label with confidence `low`. `python -m consulttrace.panel.validate` checks every file (§10).

**Consensus.** A statement on which all five judges give the same label (6-way; subtypes may differ) is final:
source `panel:unanimous_r0`. Every other statement is **disputed**.

## 4. Deliberation rounds r = 1, 2, 3

Each judge gets a deliberation packet: per note with disputes, the full numbered note once (disputed ids in bold),
then each disputed statement with the five answers of round r−1 (label, subtype, and the reason of round 0 or the
argument of the previous deliberation round), attributed by role. The instruction: reconsider honestly in light of the
strongest opposing argument, test it against the guidelines, keep or change the label; the number of judges on each
side is not an argument. Output, one line per disputed statement:

```json
{"statement_id": "...", "label": "...", "subtype": null, "changed": false, "argument": "≤ 50 words, addressing the opposing view"}
```

`changed` must be true exactly when the label or the subtype differs from the judge's own previous answer (checked by
the validator). After each round, a statement on which all five judges now agree is final: source
`panel:consensus_r{r}`. Statements still split go to round r+1.

## 5. Fallback after round 3

For a statement still split after round 3, using the round-3 votes:

1. a label with **≥ 3 of 5** votes wins: source `panel:majority`;
2. otherwise the **binary majority** (CRITICAL vs not; never tied with five votes) picks the side, and the most
   frequent label of that side wins; ties are broken by the fixed precedence below: source `panel:majority_tiebreak`.

**Tie-break precedence:** `CRITICAL` > `INPATIENT_PLAN` > `HISTORY` > `OTHER` > `DONE_INPATIENT` > `RULED_OUT`.
Derivation: the edge-case rules of guidelines §4 "apply in order", so a label assigned by an earlier rule takes
precedence over a label assigned by a later one. The first rule that assigns each label:

| Label | First §4 rule assigning it |
|---|---|
| `CRITICAL` | rule 1 (mixed statement), also 2, 3, 5, 7 |
| `INPATIENT_PLAN` | rule 4 ("prior to discharge", "tonight" …), also 6, 9 |
| `HISTORY` | rule 7 (unchanged home medication) |
| `OTHER` | rule 8 (diagnoses and impressions) |
| `DONE_INPATIENT` | rule 10 (education already delivered) |
| `RULED_OUT` | no §4 rule (defined in §3 and §7 only): last |

With five judges the tie-break path always ends on the non-critical side (a `CRITICAL` label with ≥ 3 votes is already
a majority under step 1, and a label with ≥ 3 votes is unique), so in practice the precedence orders the five
non-critical labels; `CRITICAL` heads the list only to make the order total. The number of tie-breaks in which the
precedence actually had to choose between equally frequent labels is reported (`stats`).

**Subtype** of a final `CRITICAL` label: the plurality among the judges who voted `CRITICAL` in the deciding round (round
0 for `unanimous_r0`, round r for `consensus_r{r}`, round 3 for the fallback); ties in the fixed order `MED_START`,
`MED_CHANGE`, `FOLLOW_UP_TEST`, `FOLLOW_UP_VISIT`, `MONITORING`, `RESTRICTION`.

## 6. Round-0 majority labels (sensitivity analysis)

A second label set without deliberation: the rules of §5 (including the subtype rule) applied to the round-0 votes of
every statement. Sources `panel_r0maj:unanimous`, `panel_r0maj:majority`, `panel_r0maj:majority_tiebreak`. Both label
sets carry `unanimous_r0`; the final set also carries `changed_by_deliberation` = the final label differs from the
round-0 majority label.

## 7. Phases

| Phase | Notes | Folder | When |
|---|---|---|---|
| `syn` | the 30-note synthetic validation sample (§9) | `data/synthetic/panel_validation/` | first; validates the panel |
| `dev` | the 20 `real_dev` notes (1,256 statements) | `data/real/panel/dev/` | after the protocol is registered |
| `test` | the 60 `real_test` notes | `data/real/panel/test/` | only after the systems freeze (§2); merges dev + test |

## 8. Outputs

Layout of a phase folder:

| Path | Content |
|---|---|
| `packets/batch_NN.md`, `packets/key.json` | round-0 packets; the key lists the statement ids per packet, the hashes of the packets, inputs and prompts, the freeze manifest (test), and the tasks (judge × packet: prompt, packet, output, validation command, launch message) |
| `round0/<judge>/batch_NN.jsonl` | one judge's round-0 answers to one packet |
| `deliberation_packets/round{r}/<judge>/batch_NN.md`, `…/key.json` | round-r packets per judge; the key holds the statement ids per packet, the previous-round votes (labels only), the hashes of every earlier answer file and the tasks |
| `round{r}/<judge>/batch_NN.jsonl` | deliberation answers (r = 1..3) |
| `final/labels.jsonl` | the panel labels: `statement_id, label, subtype, uncertain (false), source, votes_r0, votes_final, rounds, unanimous_r0, changed_by_deliberation`; votes are `{judge: "LABEL" or "CRITICAL/SUBTYPE"}`, `rounds` = deliberation rounds taken (0–3) |
| `final/labels_r0maj.jsonl` | the round-0 majority labels (§6): `statement_id, label, subtype, uncertain, source, votes_r0, unanimous_r0` |
| `final/votes.jsonl` | every vote of every round: `statement_id, round, judge, label, subtype`, plus `confidence` (round 0) or `changed` — no reasons, no text |
| `final/manifest.json` | rules, counts, and the SHA-256 of every packet, key, answer file, merge log, prompt file (at packet time and now) and output |
| `final/stats.json`, `final/stats.md` | statistics (§9, `panel.stats`); text-free |
| `transcripts/` | readable deliberation transcripts and showcase candidates (`panel.transcripts`); they quote the notes |

The real phases also write the label files the pipeline reads (`consulttrace.data.build --real-labels …`):
phase `dev` → `data/real/labels/real80_panel_dev.jsonl` and `real80_panel_dev_r0maj.jsonl` (same rows as `final/`);
phase `test` → the merge of the final dev and test labels in the order of `real80_statements.jsonl`,
`data/real/labels/real80_panel.jsonl` and `real80_panel_r0maj.jsonl`, plus `real80_panel.manifest.json`
(`created`, `sha256` of `real80_panel.jsonl`, `n_statements`, `files` = the SHA-256 of both label files by name, the
sources and the freeze manifest), which the test lock (`consulttrace.eval.test_lock`) checks before any metric on
real_test.

## 9. Validation on synthetic notes and statistics

**Sample** (`python -m consulttrace.panel.sample_syn` → `data/synthetic/panel_validation/sample.json`, which the judges
never see): 30 final synthetic notes, 952 statements.

* 15 = the "Share 1 core" notes of the team's synthetic-read tool, computed with the functions of
  `scripts/build_synthetic_read_tool.py` (`stratified_core`, per member 15) and checked against the notes embedded in
  `annotation_tool/ConsultTrace_synthetic_read_v2.html`, so the panel and the human read cover the same notes;
* 15 more from all other final synthetic notes, stratified with seed 20261217: specialty quotas by water-filling over
  the 30-note sample (all eight specialties, including the two held-out ones), then per slot the least-filled
  split × generator stratum available for that specialty, then a seeded draw.

Result: 3–5 notes per specialty (infectious disease 3, psychiatry 4); every split × generator stratum 3–4 notes (Qwen,
the held-out generator, 4); split dev 6, test_id 7, test_ood_generator 4, test_ood_specialty 7, train 6.

**Statistics** (`python -m consulttrace.panel.stats --phase P`):

* round 0: Fleiss' κ over the five judges (6-way and binary), share unanimous, pairwise Cohen's κ of the ten judge
  pairs, label and confidence counts per judge;
* each judge's round-0 label vs the final label;
* statements resolved per round and by source; fallback counts and how often the precedence decided;
* label changes per judge and round (from → to; how many moved to the final label); statements whose final label
  differs from the round-0 majority (the round-0 minority view won, or a label no judge gave in round 0);
* vs reference — for `syn` the dataset labels (labels by construction), for `dev`/`test` the silver labels: CRITICAL
  recall, precision, F1, F2 (reference = truth), Cohen's κ (6-way, binary), accuracy, confusion matrix, subtype
  agreement — for the final labels, the round-0 majority labels and each judge alone; for unanimous vs deliberated
  statements; for `syn` also per selection group (share-1 core vs stratified extra).

Reading the synthetic validation: agreement with the dataset labels shows whether the panel reproduces the labelling
convention on notes whose labels are known by construction; the round-0 majority and single-judge rows show what
deliberation and pooling add. The dataset labels are themselves imperfect (the QA-DATA review found disagreements
concentrated on the `CRITICAL` vs `INPATIENT_PLAN` timing boundary, decision D24), so not every panel–dataset
disagreement is a panel error; the metrics nevertheless count every disagreement (nothing is re-adjudicated after the
fact), and the confusion matrix shows where they fall. Any acceptance threshold belongs to the registration of the
final analysis, not to this document. On the 15 share-1 core notes the panel can also be compared with the team's own
synthetic read once it is exported.

**Transcripts** (`python -m consulttrace.panel.transcripts --phase P`): per disputed statement the statement in context
(previous and next statement), the votes and reasons/arguments of every round by role, and the outcome;
`transcripts/index.md`; `showcase_candidates.md` ranks the disputed statements by a fixed score: binary dispute in round
0 (+3), the round-0 minority view convinced the majority (+3), ≥ 2 rounds (+2), consensus rather than fallback (+1),
most arguments cite a guideline rule (+1), every argument within 50 words (+1).

## 10. Commands

From the repository root, after `export PYTHONPATH=src; PY=.venv/bin/python`:

| Step | Command |
|---|---|
| Check the prompts (regenerate without `--check` after editing `core.md` / `roles.md`) | `$PY -m consulttrace.panel.prompts --check` |
| Synthetic sample (once) | `$PY -m consulttrace.panel.sample_syn` |
| Round-0 packets | `$PY -m consulttrace.panel.packets --phase syn` (`dev`; `test` only after the freeze) |
| Run the judges | one sub-agent per entry of `tasks` in `packets/key.json`, started with its `launch` message |
| Validate (a judge runs it on its own file; the orchestrator on the whole round; `--todo` prints the launch message of every task that is missing or invalid, with the ids to fix) | `$PY -m consulttrace.panel.validate <file>` / `$PY -m consulttrace.panel.validate --phase syn --round 0 --todo` |
| Re-run only the failed ids of a file | give the judge the `RERUN` ids, then `$PY -m consulttrace.panel.validate <file> --merge <fix.jsonl>` (takes only answers to those ids; keeps the original as `<file>.premergeK`, logs to `merge_log.jsonl`) |
| Aggregate round r (r = 0..3) | `$PY -m consulttrace.panel.aggregate --phase syn --round r` → the round r+1 packets (`deliberation_packets/round{r+1}/key.json` has the tasks) or the final labels |
| Statistics, transcripts | `$PY -m consulttrace.panel.stats --phase syn`; `$PY -m consulttrace.panel.transcripts --phase syn` |

The loop is: packets → run and validate round 0 → `aggregate --round 0` → run and validate round 1 → `aggregate --round 1`
→ … until `aggregate` reports FINAL (at the latest after round 3). The same commands serve `--phase dev` and, after the
freeze and the final dev labels, `--phase test`. **Re-running a step** with the same inputs changes nothing; a step whose
outputs would change is refused unless `--force`, and packets that already have answers are never replaced (move the
answers away first). Never edit packets or keys by hand; fix an answer file only through the judge or `--merge`.

## 11. Publication

Synthetic-phase files can be public. For the real phases the packets, deliberation packets, judge answers (reasons and
arguments quote the notes) and transcripts contain MTSamples text, which this repository does not publish
([`publication_notes.md`](publication_notes.md) §1); only the text-free `final/` folder (labels, votes, statistics,
manifest) and the label files in `data/real/labels/` are public. `.gitignore` lines for this (MTSamples block):

```gitignore
data/real/panel/*/*
!data/real/panel/*/final/
```

## 12. Limitations

* **One base model.** All five judges are the same LLM with different role prompts: their errors are correlated, so
  agreement overstates reliability, unanimity is not correctness, and κ measures self-consistency across personas more
  than independent agreement. If the judges run on the model that produced the silver labels (Claude Opus 5.5,
  [`../prompts/README.md`](../prompts/README.md)), panel–silver agreement is not independent validation either.
* **No human ground truth.** The only labels known independently of the panel are the synthetic dataset labels, which
  are construction labels with known noise on the timing boundary; synthetic notes are cleaner and more explicit about
  timing than real notes, so the synthetic validation can overstate the panel's accuracy on real notes. The panel's
  real-note labels remain machine labels.
* **Deliberation dynamics.** LLM judges may defer to a majority or to confident wording (conformity) rather than to the
  better argument. Mitigations: instructions that votes are not arguments, role-only attribution, no tallies, a
  validated `changed` flag, and the round-0 majority label set as a sensitivity analysis; the statistics report who
  moved and when the round-0 minority prevailed.
* **Personas may be shallow**: a role paragraph may change the judges' reasoning less than intended; the round-0 label
  counts and pairwise κ per judge show how much the roles differ.
* **Self-reported reasons**: reasons and arguments are the judges' own accounts and may be post-hoc rationalisations.
* **Partial blindness**: statement ids reveal synthetic vs real notes and the specialty of synthetic notes; judges may
  label synthetic notes differently because of it. Compliance with "open no other file" is instructed and recorded in
  the sub-agent sessions but cannot be enforced by this tooling; running the judges with access to the packet and
  prompts only would be stronger.
* **Fixed, arbitrary choices**: the tie-break precedence, the three-round limit, the batch size and the word limits are
  fixed in advance; long packets (≈ 600 statements for 10 real notes) may strain attention, which the per-packet
  validation and re-runs only partly address.
