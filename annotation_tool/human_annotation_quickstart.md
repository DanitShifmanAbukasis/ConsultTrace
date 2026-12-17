# Human annotation quickstart — the pre-midterm exercise

> **Status (final milestone, 2026-12-17): superseded, kept as the record of the midterm plan.** This exercise — the blind
> check of 10 real_dev notes and the human read of 15 synthetic notes — was not carried out: the human labelling planned
> at the midterm was replaced by a five-judge **AI panel** that labels every statement of the 80 real notes (decision D37,
> registered as amendment 2 in `configs/primary_comparisons.yaml`; approved by the course instructor, D41; protocol:
> `docs/panel_protocol.md`). No human label and no human agreement number exist, and the rule below ("Independent human
> annotation is pending") no longer applies: the README and the final talk describe the AI-panel labels (README §4.4).

**Status (2026-12-01): pending. No human has labelled anything yet, and no human agreement number exists.** Until the
two exports below exist, every slide, README line and report must say *"Independent human annotation is pending."*

What this exercise measures: **agreement between two independent human raters under the ConsultTrace annotation
protocol** (`docs/annotation_guidelines.md`), and how often they disagree with the LLM silver labels and with the
synthetic dataset labels. The raters are the two team members (graduate students, not clinicians). It is **not** a
clinical validation of the labels or of the notes.

| Part | File | Notes | Who | Time |
|---|---|---|---|---|
| A — real notes, blind | `ConsultTrace_blind_check.html` | the same 10 **real dev** notes (589 statements; no test note) | both, independently | ≈ 1–1.5 h each |
| B — synthetic notes, review | `ConsultTrace_synthetic_read_v2.html` | the same **15 synthetic notes** (Share 1, core) | both, independently | ≈ 1 h each |

The full protocol, the gold-label phases and every check the scripts make are in [`README.md`](README.md); this page is
the short version for the exercise before the midterm talk.

## 0. Before you start (both raters)

1. **Work alone, on your own computer** (or at least your own browser profile). Progress is saved in that browser only.
2. **Do not open**, until both of you have exported: `ConsultTrace_maintainer_NOT_FOR_RATERS.html`, `data/real/labels/`,
   `data/real/annotation/`, `data/processed/real_statements_*.jsonl`, `results/` (predictions and error analysis),
   the full EDA report `reports/eda/EDA_report.html` (local only; it shows labelled statements of blind-check notes),
   `reviews/`, and each other's exports. Do not discuss the notes.
3. **Exposure you already have.** Two of the 10 blind-check notes are on the midterm slides with labels: 9 of the 589
   statements (listed in [`blind_check_exposed_statements.json`](blind_check_exposed_statements.json): mts-1790 #93–94,
   mts-3198 #70–74, mts-3426 #80 and #85). Label them like every other statement; the analysis reports agreement with and
   without them (step A6). Also write down whether you have read `results/error_analysis/` (it lists more real-dev labels).
4. **Timing.** The plan assumes the talk is in week 9 (Dec 20–24); the lecturer's guide lists the midterm in week 8.
   Check Moodle: if the talk is in week 8, this exercise must be finished a week earlier.

## Part A — real notes, blind (both raters, the same 10 notes)

A1. Double-click `annotation_tool/ConsultTrace_blind_check.html` (Chrome, Edge or Safari; nothing is sent anywhere).
A2. Choose **your own name** → **Start**. Blind is the only mode; the file contains no label of any kind.
A3. Label **every** statement, one by one: keys `1`–`6` = CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN,
    OTHER; a CRITICAL label needs its subtype (`S` `C` `T` `V` `M` `R`); `U` marks a statement you are unsure about;
    `G` opens the guidelines. There is no "label the rest" shortcut.
A4. Click **Export** → `consulttrace_blind_<name>_<date>.json`. Keep it in your own folder; **do not send it** until both
    of you have exported (the export is your saved work: autosave lives only in this browser).
A5. When **both** files exist, one person runs (from the repository root):

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m consulttrace.real.human_agreement consulttrace_blind_danit*.json consulttrace_blind_david*.json
# Windows PowerShell
$env:PYTHONPATH = "src"; python -m consulttrace.real.human_agreement (Get-Item consulttrace_blind_danit*.json) (Get-Item consulttrace_blind_david*.json)
```
    → `data/real/annotation/human_check/agreement.json` and `agreement.md`: for the two of you, Cohen's κ (6 labels; and
    **binary**, CRITICAL vs not), raw agreement, CRITICAL positive agreement, subtype agreement, the confusion table, the
    class counts and every disagreement with its text; and each of you vs the silver labels. **This run reveals silver**
    (it is logged in `silver_reveals.jsonl`); an export made after the first reveal is refused as gold input, so never run
    it on partial exports.
A6. Exposure sensitivity (prints the same core numbers on all common statements and without the 9 exposed ones; reveals
    nothing about silver):

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.real.blind_exposure consulttrace_blind_danit_<date>.json consulttrace_blind_david_<date>.json --json data/real/annotation/human_check/exposure_sensitivity.json
```
A7. **Disagreements are resolved only now**, after both independent exports and step A5: run
    `python -m consulttrace.real.finalize_labels --phase 1 --gold-blind <both blind-check exports> …` (see
    [`README.md`](README.md) → *Adjudication*); it prints one template line per disagreement. A named adjudicator answers
    each line in `data/real/annotation/human_check/gold_adjudication.jsonl` (`statement_id`, `label`, `subtype`,
    `adjudicator`, `rationale`). Prefer someone who did not label the statement; self-adjudication is recorded as such.

**What to report for Part A** (always all of these, because about 97% of real statements are not CRITICAL, so a high raw
agreement can hide poor agreement on the class that matters):
* n statements both verified; each rater's class counts (at least the number of CRITICAL);
* raw agreement and Cohen's κ for CRITICAL vs not (primary) and for the 6 labels;
* CRITICAL positive agreement = 2·both / (CRITICAL by A + CRITICAL by B), and the number of disagreements (binary, 6-way);
* each rater vs silver: κ (binary, 6-way) and the disagreements;
* the same core numbers without the 9 slide-exposed statements (step A6).

## Part B — synthetic notes, review (both raters, the same 15 notes)

B1. Double-click `annotation_tool/ConsultTrace_synthetic_read_v2.html` (tool v2; the v1 file lacks the two per-note checks).
B2. Choose your name and **Share 1 — odd #** (**both raters choose Share 1**, so you read the same notes; this replaces the
    earlier "one share each"). In the note list, choose *My share · core notes*: these are the **15 core notes** (stratified
    by split and generator; generator and split are hidden).
B3. For every statement: **Enter** agrees with the dataset label, `1`–`6` corrects it, `U` = unsure. Read the whole note
    first; unplanted recommendations hide in plan sections.
B4. For every note: **realism** 1–5 (⇧1–⇧5), then the two separate yes/no checks — **clinical error or implausible
    management?** and **internal contradiction (two statements that cannot both be true)?** — and an optional comment.
B5. **Export** → `consulttrace_synthread_<name>_<date>.json`; again, do not share it until both have exported. Then:

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.eval.synthetic_human_read consulttrace_synthread_danit*.json consulttrace_synthread_david*.json
```
    → `reviews/human_read/synthetic_read_summary.{json,md}`.

**What Part B measures, and what it does not:**

| Dimension | Measured by | Reported as |
|---|---|---|
| Label correctness, 6 categories (and CRITICAL vs not, derived) | per-statement agree / correct | dataset label error rate per statement and per note, Wilson 95% CIs; human–human κ (6-way, binary) and CRITICAL positive agreement on the shared statements; agreement with the LLM QA agent |
| Realism | 1–5 per note | mean, distribution, by generator; vs the LLM QA agent |
| Clinical plausibility | yes/no "clinical error" per note | share of notes flagged; human–human agreement and κ; vs the LLM QA agent's flag (34/60 notes) |
| Internal consistency | yes/no "contradiction" per note | the same; vs the LLM QA agent's flag (15/60 notes) |
| Consistency with the planned scenario | **not** by the readers (the tool does not show the plan) | the code check `facts_kept` (93 of 1,779 kept notes lose ≥ 1 planned number) |

Caveat: the synthetic tool **shows the dataset label** (it is a review, not a blind annotation), so agreement with the
dataset labels is expected to be inflated by anchoring; report it as such. Error = your label differs from the dataset label.

## Where the genuine results go (only after both exports exist)

| Place | What to insert | How |
|---|---|---|
| Midterm talk (`slides/midterm/`), slide 6 (*Quality checks*) and slide 18 (status line) | one line: human–human κ (binary) and agreement with silver; synthetic error rate | edit the slide text in a new version of the talk builder (`build_short_deck_v4.py` builds on v3, which reuses the v2 slides), rebuild, re-export |
| `README.md` §4.1 table (row *Human verification*) and §4.2 (*No human has checked these labels yet*) | the numbers of `agreement.md`, `exposure_sensitivity.json` and `synthetic_read_summary.md` | by hand, with n and CIs |

Template sentence (fill in from the output files only; never estimate): *"Two team members independently labelled the
same 10 real dev notes (n = … statements). Agreement on CRITICAL vs not: raw … , Cohen's κ … ; CRITICAL positive agreement
… (CRITICAL: … vs …). Each rater vs the LLM silver labels: κ … and … . Without the 9 statements shown on our slides: κ … .
On the same 15 synthetic notes, the dataset label differed from the readers' label in …% of statements (6 categories) and
…% (CRITICAL vs not); realism … / 5."*
