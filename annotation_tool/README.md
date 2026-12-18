# ConsultTrace annotation tools — human checks of the labels

> **Status (final milestone, 2026-12-17): superseded, kept as the record of the midterm plan.** The human labelling
> planned at the midterm — the blind check of 10 real_dev notes, the gold labels of the real notes and the human read of
> the synthetic notes — was replaced by a five-judge **AI panel** that labels every statement of the 80 real notes: about
> 4,150 human labels were not feasible for the two-person team (decision D37, registered as amendment 2 in
> `configs/primary_comparisons.yaml`; approved by the course instructor, D41; protocol: `docs/panel_protocol.md`). The
> tools and this guide are unchanged; the final analysis uses no output of them. Where this guide says "gold", read the
> history of the plan, not the current reference labels (README §4.4).

> **Start here for the pre-midterm exercise: [`human_annotation_quickstart.md`](human_annotation_quickstart.md)** (revision
> v2, 2026-12-01: both raters read the *same* 15 synthetic notes in the v2 synthetic tool, which adds two per-note checks;
> 9 blind-check statements were already shown on the slides — see `blind_check_exposed_statements.json`).

Offline, single-file tools (open by double-clicking; Chrome or Safari; nothing is sent anywhere):

| File | For | Contains | Purpose |
|---|---|---|---|
| `ConsultTrace_blind_check.html` | **raters** | the 10 blind-check notes (real_dev), no label of any kind | Blind check before the midterm talk: human agreement, and the gold labels of these 10 notes |
| `ConsultTrace_gold_tool.html` | **raters** | the notes to gold-label, gold-set flags, no label of any kind | Gold labels (Gold (blind) mode): phase 1 the other 10 real_dev notes, phase 2 + the 60 real_test notes |
| `ConsultTrace_maintainer_NOT_FOR_RATERS.html` (built on demand, not committed) | maintainers only | silver, A and B labels, adjudicator rationales | Review mode (silver pre-filled, anchored). Never open it while labelling; exports from it are refused as gold input |
| `ConsultTrace_synthetic_read_v2.html` | **raters** | the 60-note QA sample of the final synthetic data, with the dataset labels | Human read of the synthetic labels + realism; tool 2.0 adds, per note, *clinical error* and *internal contradiction* yes/no (the earlier v1 tool held the same data without them and is no longer published); built with `scripts/build_synthetic_read_tool.py` |

The two rater files are **label-free**: no silver, A or B label, no adjudication text and nothing derived from them
(no silver counts, no A≠B counts, no gold-set rule letters), no silver reveal, and no bulk labelling. The build proves it
(`scripts/build_annotation_tool.py` self-check: allow-listed keys only, and no label marker, adjudicator rationale or A/B
comment in the page), and so does `tests/test_gold_protocol.py`. Compare the exports with
`python -m consulttrace.real.human_agreement`; freeze gold with `python -m consulttrace.real.finalize_labels --gold-blind`.
All commands run from the repo root with `PYTHONPATH=src` and `.venv/bin/python`; CPU only.

## Test-set firewall

The 60 real_test notes are the only real test set. They are opened **only for gold labelling, and only after every
final system is frozen** and the final-analysis plan is registered (phase 2, ≈ week 12). Until then every built file
leaves them out completely (no text, no statement, no id). `scripts/build_annotation_tool.py --unlock-test-notes` puts
them in only together with `--systems-freeze MANIFEST`, the systems-freeze manifest:
```
PYTHONPATH=src .venv/bin/python -m consulttrace.real.systems_freeze --out results/final_freeze_manifest.json \
    results/predictions/<final system> [results/predictions/<final system> ...]
```
It records, per final system, the SHA-256 of every prediction file, the thresholds of its `config.json`, every
checkpoint/adapter file (`results/checkpoints/<name>`), the base model's pinned revision, and the time; it refuses to
overwrite an existing manifest. Its SHA-256 goes into the tool's META and so into every phase-2 export;
`finalize_labels --phase 2` checks that the manifest exists, that it predates the tool build of every export, and that
the exports carry its hash. Phase 1 refuses any export not made with the test notes locked, or carrying a real_test
label. **Do not write the manifest before every final system is frozen.**

## Before the midterm talk (≈ 2–2.5 h each)

So far every label has been checked only by LLMs (two LLM annotators of the same model + an LLM adjudicator on the
real notes; LLM testing agents on the synthetic data). This first human check makes it measurable:

**(a) Real notes, blind check, both of you (≈ 1–1.5 h).** Open `ConsultTrace_blind_check.html` → your name → Start
(Blind is the only mode). It holds the 10 blind-check notes (10 real_dev notes, 589 statements, 19 silver CRITICAL;
drawn deterministically from real_dev only, stratified by specialty group; no test note). Label **every** statement one by
one (there is no "label the rest" shortcut; a CRITICAL label needs its subtype before you can export), then **Export**.
These labels count twice: they measure human agreement, and they are the **gold labels** of these 10 notes (both of you
label them, so they are the real_dev part of the double-labelled sample). Then, only once **both** of you have exported:
```
PYTHONPATH=src .venv/bin/python -m consulttrace.real.human_agreement \
    consulttrace_blind_danit*.json consulttrace_blind_david*.json
```
→ `data/real/annotation/human_check/agreement.{json,md}`: human–human κ (6 labels and CRITICAL vs not), CRITICAL
positive agreement, and each of you vs silver (all 10 notes are real_dev). This comparison reveals silver: it is written to
the reveal log (`data/real/annotation/human_check/silver_reveals.jsonl`), and a blind-check export made **after** the first
reveal is refused as gold input. Do not run it on partial exports.

**(b) Synthetic notes (≈ 1 h). v2: both of you choose Share 1 and read the same 15 core notes in
`ConsultTrace_synthetic_read_v2.html`, so human–human agreement can be measured (see the quickstart); the text below
describes the v1 split into one share each.** Once the synthetic data are final, `sample_for_review.py --blind` has
written the QA sample and the tool is built (see *Synthetic notes* below). Open `ConsultTrace_synthetic_read_v2.html` → your
name (Danit = share 1, odd #; David = share 2, even #) → read the **15 core notes** of your share: **Enter** agrees with
the dataset label, **1–6** corrects it; rate realism **1–5** and comment; **Export**. Then:
```
PYTHONPATH=src .venv/bin/python -m consulttrace.eval.synthetic_human_read \
    consulttrace_synthread_danit*.json consulttrace_synthread_david*.json
```
→ `reviews/human_read/synthetic_read_summary.{json,md}`: dataset label error rate with Wilson 95% CIs (per statement
and per note, 6 labels and binary, by generator and split), mean realism, and — once
`reviews/testing_agents/qa_synthetic_review.jsonl` exists — agreement with the LLM QA agent's verdicts.

Report both on the slides as **human** checks, next to the LLM ones.

**(c) After the talk: gold labels** in `ConsultTrace_gold_tool.html` — phase 1 (week 10) the 10 other real_dev notes,
phase 2 (≈ week 12, after every system is frozen) the 60 real_test notes; see *Gold labels* below.

## Real notes

Every file embeds the notes it holds, the statements of the current segmentation (`seg_v3`) and the guidelines (v1.2
rules). Progress autosaves in the browser per file kind, annotator and mode, so the rater files and the maintainer file
never share saved progress (move work between them with Export / Import only).

### Gold labels
**The gold set** of a note is computed when the files are built (`consulttrace.real.finalize_labels.gold_set`, the same
code `finalize_labels` and `human_agreement` use):

| Rule | Selects | real_dev | real_test (projection) |
|---|---|---:|---:|
| (a) | statements in plan / impression / recommendation / assessment sections (also discussion, formulation, disposition, outpatient, follow-up) | 263 | 603 |
| (b) | statements in medication sections (current / home / inpatient / discharge; "On admission:" under "MEDICATIONS:" counts, an allergy list does not) | +53 | +163 |
| (c) | every statement whose silver, A or B label is not OTHER/HISTORY | +32 | +110 |
| (d) | every statement where A ≠ B, or that silver, A or B flagged uncertain | +12 | +31 |
| (e) | every statement a frozen final system flags CRITICAL (pooling bias, internal review): real_dev — every v1 seed of the registered systems (`finalize_labels.DEV_SYSTEMS`: BERT and LoRA seeds 13/14/15 @realdev, Qwen zero-shot @realdev, Llama-70B zero-shot, gpt-oss zero-shot); real_test — the systems of the systems-freeze manifest. Read from prediction files only; a listed system without predictions stops the build, `finalize_labels` and `human_agreement` | +53 | +169 |
| (f) | a seeded random sample of the remaining statements of each note: one in ten, rounded up, and at least as many as the note's c/d-only statements. Doubles as decoys (C-04: an HPI line in the gold set may be a random one) and estimates silver's miss rate outside the gold set | +101 | +283 |
| | **gold set** | **514 of 1,256** | **1,359 of 3,336** |

Counts are "added by the rule, in the order a→f". Every silver CRITICAL is inside (36 real_dev, 115 real_test). The
real_test column uses the real_test predictions of the nine dev systems as a stand-in; the real one is fixed by the
systems-freeze manifest. Gold-set versions: real_dev `5b2a933b3f` (exports carry `tool.gold_set_versions`;
`finalize_labels` refuses others). The files embed membership as a bare flag; the rule letters exist only in the gold
manifest (`protocol.gold_rules`).
Statements outside the gold set keep their silver label in gold (`source: silver_outside_gold_set`).

**Who labels what, and how much** (gold-set statements per person):

| When | File | Notes | Danit | David |
|---|---|---|---:|---:|
| before the midterm talk | `ConsultTrace_blind_check.html` | the 10 blind-check notes, every statement, both of you | 589 | 589 |
| week 10, phase 1 | `ConsultTrace_gold_tool.html` | the other 10 real_dev notes; Danit odd #, David even # | 134 | 137 |
| ≈ week 12, phase 2 | `ConsultTrace_gold_tool.html`, rebuilt with the systems freeze | the 60 real_test notes; odd / even, plus the 15 double-labelled test notes for both | ≈ 864 | ≈ 846 |

The **double-labelled sample** (25 notes) = the 10 blind-check notes + 15 real_test notes (deterministic, stratified by
specialty group, `finalize_labels.double_sample`; tagged `double`; in both shares of the gold tool). Note numbers (#)
are the notes' positions among all 80 notes, in every file.

**For each note (gold tool):** read the whole note (the dimmed context matters: was the drug started during this
admission?), then label each gold-set statement — `1`–`6`, subtype keys, `U` uncertain, **Enter** for the next one.
Every label is set one by one: the gold tool has no "label the rest" button and no section labelling (internal review). **A1
flag** (internal review): when you label a statement CRITICAL *only because of rule A1/A2* — a drug started or changed in
hospital that continues at home, written as a medication-list or narrative line rather than as the consultant's own
advice — also press **A** (or the dock toggle *A1: med-list / narrative only*; the row shows `A1 only`). It is optional,
enabled only on a CRITICAL label, never pre-filled, and cleared when the label stops being CRITICAL. A CRITICAL label
needs its subtype before you can export. The Summary tab shows your own progress and labels, never a comparison with
silver.

**Adjudication.** Disagreements between your two labels on the double-labelled sample (label, or subtype when both say
CRITICAL) — in phase 1 the blind-check notes — go to a named adjudicator. `finalize_labels` refuses to freeze while any is
open and prints one template line per disagreement (both labels, section, text). The adjudicator answers each with one
JSON line in an adjudication file (JSONL), e.g.
```
{"statement_id": "<id from the template line>", "label": "CRITICAL", "subtype": "FOLLOW_UP_TEST", "adjudicator": "<name>", "rationale": "rule A6: outpatient test, no timing"}
```
Every entry names its adjudicator — there is no default. Prefer someone who did not label the statement; an entry
whose adjudicator also labelled it is counted as self-adjudicated in the manifest. The adjudicator works from the
template lines (they carry no silver label), not from `agreement.md`, which shows silver for the blind-check notes.
One file can collect the entries of both phases (entries not needed in a phase are reported, not used).

**Freeze — before any re-scoring on gold.**
```
PYTHONPATH=src .venv/bin/python -m consulttrace.real.finalize_labels --phase 1 \
    --gold-blind consulttrace_blind_danit*.json consulttrace_blind_david*.json \
                 consulttrace_gold_blind_danit*.json consulttrace_gold_blind_david*.json \
    --adjudication data/real/annotation/human_check/gold_adjudication.jsonl
PYTHONPATH=src .venv/bin/python -m consulttrace.real.finalize_labels --phase 2 \
    --gold-blind <phase-2 Gold (blind) exports> --systems-freeze results/final_freeze_manifest.json \
    --adjudication data/real/annotation/human_check/gold_adjudication.jsonl
```
Phase 1 → `data/real/labels/real80_gold_real_dev.jsonl` + `real80_gold_real_dev.manifest.json`. Phase 2 reuses the
frozen dev file as is (its SHA-256 is checked) → `data/real/labels/real80_gold.jsonl` + `real80_gold.manifest.json` for
all 80 notes (the pipeline switches from silver to gold when this file exists). If you pass `--dev-systems` to the build,
pass the same list here. It refuses — listing what is missing — when:
* a gold-set statement has no human label, or a double-sample statement lacks its second label;
* a disagreement has no adjudication entry, or an entry no adjudicator / rationale;
* a CRITICAL label has no subtype, or a label was set by a bulk action;
* an export is not from a label-free rater file (Review mode, or any export of the maintainer file);
* a Gold (blind) export was built on another gold set (`gold_set_versions`) or segmentation, or labels a blind-check note;
* a blind-check export labels a note outside the blind check, was exported after the first silver reveal, or comes in phase 2;
* phase 1: an export was not made with the test notes locked, or carries a real_test label;
* phase 2: no systems-freeze manifest, an export without its hash, or a tool built before it;
* the file is frozen already (`--refreeze` replaces it and records the replaced hash).

Each gold row has `label`, `subtype`, `uncertain` (the human's), `a1_only`, `source` (`human:<name>`,
`human_agreed:<a>+<b>`, `human_adjudicated:<adjudicator>`, `human_blind_check:<a>+<b>`,
`human_blind_check_adjudicated:<adjudicator>` or `silver_outside_gold_set`), `gold_set`, `gold_rules`, the silver label,
subtype and source, and on double-labelled statements both human labels and both A1 flags (`human_labels`,
`human_a1_only`; plus adjudicator and rationale). The manifest records the SHA-256 of the gold file, every export and the
adjudication file used (with their SHA-256), the input files' hashes, the protocol (rule texts, per-statement rule letters,
gold-set versions, rule contributions, the outside-sample seed and ids, the systems and prediction-file hashes behind
rule e, double sample, blind subset, first silver reveal), the systems freeze (phase 2), per-split counts (labels changed
vs silver, CRITICAL inside / outside, A1-only, agreed / adjudicated, the outside sample's human CRITICAL share with a
Wilson 95% interval) and the freeze time.

### Review mode (maintainer file; anchored, not for gold)
Built on demand (`.venv/bin/python scripts/build_annotation_tool.py --build maintainer`) and git-ignored: it embeds
the silver, A and B labels. `ConsultTrace_maintainer_NOT_FOR_RATERS.html` keeps Review (silver pre-filled: **Enter** accepts, the number and letter
keys fix; **F** shows decision-relevant statements; *Verify remaining OTHER/HISTORY* and ⇧+1–6 bulk-label), a Blind mode
with a silver reveal, and a Gold (blind) mode without bulk actions. Every label a bulk action sets is exported with
`bulk: true` (Enter on it confirms it one by one and clears the mark), and `human_agreement` reports the share. Badges in
Review mode: `uncertain`; `A≠B`; `adj A6` / `adj §4.10` (silver came from adjudication — hover for rule and rationale);
`was Other` (your change); `silver updated`. Press **G** for the guidelines (sections 1–8). Its exports are refused as gold
input.

### Keys
| Key | Action | Key | Action |
|---|---|---|---|
| `1`–`6` | CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN, OTHER | `Enter` | verify & next |
| `S` `C` `T` `V` `M` `R` | CRITICAL + MED_START, MED_CHANGE, FOLLOW_UP_TEST, FOLLOW_UP_VISIT, MONITORING, RESTRICTION | `U` | uncertain on/off |
| `↑` `↓` (`K` `J`) | previous / next statement | `←` `→` | previous / next note |
| `N` | next unverified statement | `Shift`+`1`–`6` | section labelling — maintainer Review / Blind only |
| `Backspace` | reset to the pre-label (unverified) | `⌘Z` / `Ctrl+Z` | undo |
| `F` / `G` / `?` | filter (gold tool: context on/off) / guidelines / all shortcuts | `A` | gold tool, CRITICAL only: A1 flag on/off |

Changing a label, subtype or the uncertain flag also marks the statement verified.

### Saving, export, import
* Progress autosaves in this browser (per file kind, annotator and mode). It does not travel between browsers or
  computers — **Export** is the real save: `consulttrace_<mode>_<name>_<date>.json` (mode `blind`, `gold_blind` or
  `review`) = `{"annotator", "mode", "exported_at", "revealed", "tool": {"version", "build", "label_free", "built_at",
  "data_version", "silver_source", "segmenter", "gold_set_version", "gold_set_versions", "test_notes_locked",
  "systems_freeze_sha256"}, "n_statements", "n_verified", ["gold_set_size", "double_sample"], "labels": {statement_id:
  {"label", "subtype", "uncertain", "verified", "changed_from_silver", "gold_set", ["a1_only"], ["bulk"]}}}` for every
  statement of the file (only `verified: true` ones count; `changed_from_silver` is `null` in the rater files, which hold
  no silver). Export is refused while a CRITICAL label has no subtype.
* **Import** restores an export into this browser (it replaces that annotator + mode's saved progress); a file offers
  only its own modes.

### Human agreement
```
PYTHONPATH=src .venv/bin/python -m consulttrace.real.human_agreement EXPORT.json [EXPORT.json ...] \
    [--out-dir data/real/annotation/human_check] [--show-silver]
```
For every rater (annotator + mode) vs silver, and every pair of raters on the statements both verified: Cohen's κ
(6 labels; CRITICAL vs not), CRITICAL positive agreement 2·both/(a+b), subtype agreement, confusion table, counts and
every disagreement with its text — for all notes, real_dev and real_test; per rater also the share of bulk-applied
labels. The *Gold (blind) protocol* section pools each member's gold labels (Gold (blind) exports + the blind-check
labels on the blind-check notes): human–human κ on the gold-set statements of the double-labelled sample, A1-only counts
and flag agreement, and — **only for splits whose gold is frozen** — each of you vs silver on the gold set and
silver's miss rate outside the gold set (the share of the rule-(f) sample the humans label CRITICAL, Wilson 95%).
Before the freeze these parts are withheld for Gold (blind) exports; `--show-silver` overrides that, and the output says
so. Every comparison of Blind or Gold (blind) labels with silver is appended to the reveal log. Review-mode labels start
from silver, so their agreement with silver is anchored; Review exports add how many labels Review mode changed.

### Merge into gold
Use `--gold-blind` (above). The older path
```
PYTHONPATH=src .venv/bin/python -m consulttrace.real.finalize_labels --gold-export <export1.json> <export2.json>
```
(Review-mode exports: silver + every verified label, `source: human:<annotator>`, the later file wins) still works but
is **anchored** on silver and refuses to overwrite a frozen gold-blind `real80_gold.jsonl`.

### Rebuild
`.venv/bin/python scripts/build_annotation_tool.py` (from the repo root) writes all three files (`--build blind-check |
gold | maintainer` for one; `--dev-systems DIR ...` to change the rule-(e) systems — pass the same list to
`finalize_labels`, which refuses exports built on another gold set; `--unlock-test-notes --systems-freeze results/final_freeze_manifest.json` for phase 2 only). It prints
the systems found for rule (e), the gold set per split with each rule's contribution, the blind check and the double
sample. Re-run it whenever the segmentation, the silver labels, the rule-(e) systems or the guidelines change: the gold
set and its version can then change, and `finalize_labels` refuses older Gold (blind) exports — import them into the new
file, label the new gold-set statements, export again. Saved progress survives a rebuild (labels are keyed by statement
id). The build checks the embedded data and removes the old `ConsultTrace_annotation_tool.html` (labels under a rater-facing
name).

## Synthetic notes: `ConsultTrace_synthetic_read_v2.html`

### Build (once the synthetic data are final)
```
PYTHONPATH=src .venv/bin/python scripts/sample_for_review.py --blind     # writes reviews/testing_agents/qa_synthetic_sample.json
.venv/bin/python scripts/build_synthetic_read_tool.py                    # -> annotation_tool/ConsultTrace_synthetic_read_v2.html
```
Options: `--sample` (default `reviews/testing_agents/qa_synthetic_sample.json`), `--notes` (default
`data/synthetic/v1/notes_final.jsonl`), `--scenarios`, `--out`, `--per-member 15`. Notes are numbered in sample order;
odd # = share 1, even # = share 2. In each share, 15 **core** notes are picked deterministically, proportional to the
split × generator strata — read those first, the other 15 if time allows. Generator and split are not shown in the
tool, so realism is rated blind to the generator.

### Reading
Each statement shows the dataset label (dashed flag; CRITICAL also shows the subtype of its planted item). **Enter**
agrees, **1–6** corrects (CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN, OTHER), **U** flags it
uncertain, **Backspace** resets. The dock shows the provenance (planted item, default unplanted sentence, section rule,
audit relabel, KB correction); `KB fix` / `audit` badges mark labels changed after generation. **F** = decision-relevant
only (dataset label not OTHER/HISTORY, or a plan / recommendation / impression section). *Agree with remaining
OTHER/HISTORY* skips plan-section and uncertain statements — read the note first; unplanted recommendations hide in
plan sections. Under the last statement: realism **1–5** (also **⇧1–⇧5**: clearly artificial … could be a real note)
and a free comment. A note is finished when every statement is checked and it has a rating. Other keys as in the real
tool (`↑↓`, `←→`, `N`, `G`, `?`, `⌘Z`).

### Export
`consulttrace_synthread_<name>_<date>.json` =
`{"annotator", "mode": "synthetic_read", "share", "exported_at", "tool": {...}, "n_notes", "n_statements", "n_verified",
"notes": {note_id: {"realism", "comment", "n_verified", "n_statements", "share", "core"}},
"labels": {"<note_id>#<idx>": {"label", "verified", "changed_from_dataset", "uncertain", "dataset_label"}}}`.
Import restores it (same browser rules as the real tool).

### Compare
```
PYTHONPATH=src .venv/bin/python -m consulttrace.eval.synthetic_human_read EXPORT.json [EXPORT.json ...] \
    [--notes PATH] [--scenarios PATH] [--qa-review PATH] [--qa-notes PATH] [--out-dir reviews/human_read]
```
Error = your label ≠ the dataset label. Writes `synthetic_read_summary.{json,md}`: error rate per statement and per
finished note (6 labels and CRITICAL vs not, Wilson 95% CI), by generator, split, provenance and dataset label; error
direction; dataset CRITICAL precision/recall vs your labels; realism; comments. If
`reviews/testing_agents/qa_synthetic_review.jsonl` (QA-DATA stage 2) exists, it is read as one adjudicated row per
disagreement — `statement_id`, a verdict (`dataset_error` / `reviewer_error` / `ambiguous`) and the right label
(`adjudicated_label`) — and the summary adds human vs agent agreement on the labels and on *which* statements carry a
dataset error (κ, 2×2 table, every difference). The agent's realism ratings come from `qa_synthetic_blind_notes.jsonl`.
