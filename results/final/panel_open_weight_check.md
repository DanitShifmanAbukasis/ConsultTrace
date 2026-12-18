# AI judge panel — open-weight check of round 0 (Mistral-Small-3.2-24B), real_dev

**Exploratory, post-hoc, real_dev only; changes no registered decision.** Registered as optional (configs/primary_comparisons.yaml, final_analysis_amendment_2.other: "optional exploratory open-weight panel check (Mistral-Small-3.2-24B, same prompts, real_dev only)"); run on 2026-12-18 after the panel labels were frozen. Text-free: counts, labels and statement ids only. Built by `python -m consulttrace.panel.open_weight_check`; raw replies in `build/panel_open_weight/` (git-ignored).

## What was run

* Model: `mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit` at revision `2a1d5eabfc504747bdc24178394821a1efc0edde` (Mistral (Mistral AI), dense 24B, instruction-tuned, 4-bit MLX quantization (group size 64)), the Stage-2 LLM judge; loaded by `consulttrace.gen.llm.LocalLLM` on Apple M5 Max, 128 GiB (MLX 0.32.4, mlx-lm 0.32.2).
* Decoding: greedy (temperature 0.0), seed 0, max tokens 100 per expected answer line + 400, continuous batching (up to 16 sequences, prefill 4), no prefix cache; 1 retry per call.
* Same as the Claude panel's round 0: the five judge prompts `prompts/panel/judge_<role>.md` (verbatim, system message), the real_dev round-0 packets, the answer format and validator, the round-0 decision rule (`consulttrace.panel.common.decide`). No deliberation.
* Differences:
  * chat model without tools: the launch message is adapted (templates in 'Messages'); the judge cannot open files or run the validator itself
  * one note per call (a five-note packet needs one 264-353-line answer, ~15-20k output tokens, in a single greedy pass): one-note packets rendered by consulttrace.panel.packets.render_packet with the packet's batch number
  * one retry with the validator's report for missing / invalid / duplicate ids; ids still missing are unanswered (never imputed); statements without five answers get no open-weight panel label and are left out of every comparison
  * 4-bit quantized open-weight model, greedy decoding, continuous batching (outputs can depend on the batch composition; the job order is fixed)
* Pilot: before the run, a one-note technical pilot (the first note of packet b01, five calls; outputs in build/panel_open_weight/pilot/, not used) checked the reply format: all 125 answers were valid and nothing (prompt, messages, parsing or decoding) was changed after it.
* Runtime: **90.7 min** (5443.6 s, model load included) for 100 calls and 1 retry call; 691,696 prompt tokens, 297,816 generated tokens.

## Completeness

1,256 statements of 20 notes × 5 judges = 6,280 answers expected; **0 unanswered** after the retry. 1,256 statements have all five answers and an open-weight panel label; 0 have none and are left out of every comparison.

| judge | answered | unanswered | first reply: missing / invalid / duplicate / unknown / unreadable | replies cut at max tokens | retried calls | recovered by retry | reason > 20 words (warnings) |
|---|---|---|---|---|---|---|---|
| hospitalist | 1256 | 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | 0 |
| pcp | 1256 | 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | 0 |
| consultant | 1256 | 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | 0 |
| pharmacist | 1256 | 0 | 0 / 1 / 0 / 0 / 0 | 0 | 1 | 1 | 0 |
| toc_nurse | 1256 | 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | 0 |

Round-0 rule on the open-weight votes: unanimous 1085, majority 166, majority with tie-break 5 (precedence used 4).

## Open-weight panel vs the Claude panel (frozen final labels)

Reference = the Claude panel's final real_dev labels (CRITICAL precision and recall take them as the truth); n = 1,256. 95% intervals: note-level bootstrap (2000 resamples of the 20 notes).

| metric | value | 95% interval |
|---|---|---|
| agreement, 6-way | 72.0% | [62.2%, 79.6%] |
| Cohen's κ, 6-way | 0.536 | [0.405, 0.643] |
| agreement, binary (CRITICAL vs not) | 98.1% | [97.2%, 98.9%] |
| Cohen's κ, binary | 0.674 | [0.401, 0.820] |
| CRITICAL precision | 0.703 | [0.455, 0.875] |
| CRITICAL recall | 0.667 | [0.364, 0.870] |
| CRITICAL F1 | 0.684 | [0.413, 0.826] |
| CRITICAL: Claude / open-weight / both | 39 / 37 / 26 |  |
| subtype agreement where both say CRITICAL | 23 of 26 |  |

Confusion matrix (rows: Claude panel final; columns: open-weight panel):

| Claude \ open-weight | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER | total |
|---|---|---|---|---|---|---|---|
| CRITICAL | 26 | 4 | 0 | 2 | 7 | 0 | 39 |
| HISTORY | 0 | 232 | 0 | 0 | 1 | 3 | 236 |
| RULED_OUT | 0 | 3 | 2 | 1 | 1 | 5 | 12 |
| DONE_INPATIENT | 0 | 21 | 0 | 13 | 6 | 13 | 53 |
| INPATIENT_PLAN | 11 | 0 | 0 | 0 | 64 | 4 | 79 |
| OTHER | 0 | 250 | 2 | 10 | 8 | 567 | 837 |
| total | 37 | 510 | 4 | 26 | 87 | 592 | 1256 |

Like for like (both without deliberation), open-weight round-0 majority vs the Claude round-0 majority: κ binary 0.694, κ 6-way 0.536, CRITICAL precision 0.703, recall 0.703.

## Round-0 agreement within each panel (same statements)

| panel | n | Fleiss' κ 6-way | Fleiss' κ binary | unanimous 6-way | unanimous binary | mean pairwise κ 6-way | mean pairwise κ binary |
|---|---|---|---|---|---|---|---|
| open-weight (Mistral) judges | 1256 | 0.892 | 0.864 | 86.4% | 98.3% | 0.892 | 0.864 |
| Claude judges | 1256 | 0.979 | 0.981 | 97.9% | 99.8% | 0.979 | 0.981 |

## Per role (round 0)

Each open-weight judge's round-0 labels vs the Claude panel's final labels, vs the Claude judge with the same role (round 0), and vs silver; last columns: the Claude judge of that role vs the Claude final labels (not independent of them: it is one of the five votes).

| role | n | vs Claude final: agreement 6-way | κ 6-way | κ binary | CRITICAL precision | CRITICAL recall | vs Claude same role: κ 6-way | κ binary | vs silver: κ binary | Claude same role vs Claude final: κ 6-way | κ binary |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hospitalist | 1256 | 70.0% | 0.516 | 0.696 | 0.781 | 0.641 | 0.514 | 0.706 | 0.698 | 0.989 | 0.987 |
| pcp | 1256 | 71.4% | 0.522 | 0.707 | 0.690 | 0.744 | 0.518 | 0.707 | 0.709 | 0.988 | 1.000 |
| consultant | 1256 | 75.2% | 0.583 | 0.676 | 0.735 | 0.641 | 0.585 | 0.677 | 0.677 | 0.978 | 0.959 |
| pharmacist | 1256 | 70.5% | 0.511 | 0.671 | 0.630 | 0.744 | 0.511 | 0.689 | 0.672 | 0.988 | 0.973 |
| toc_nurse | 1256 | 72.2% | 0.533 | 0.682 | 0.692 | 0.692 | 0.539 | 0.702 | 0.684 | 0.981 | 0.973 |

Round-0 label counts of the open-weight judges:

| judge | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER | confidence high / medium / low |
|---|---|---|---|---|---|---|---|
| hospitalist | 32 | 531 | 3 | 47 | 91 | 552 | 1256 / 0 / 0 |
| pcp | 42 | 504 | 3 | 27 | 76 | 604 | 1256 / 0 / 0 |
| consultant | 34 | 473 | 4 | 34 | 90 | 621 | 1256 / 0 / 0 |
| pharmacist | 46 | 536 | 3 | 11 | 75 | 585 | 1256 / 0 / 0 |
| toc_nurse | 39 | 506 | 3 | 14 | 85 | 609 | 1256 / 0 / 0 |

## Agreement with the silver labels (real_dev rows only)

Silver = the earlier LLM annotation (Claude Opus 5.5: two annotators and an adjudicator), so it is not independent of the Claude panel; reference = silver (CRITICAL recall and precision take it as the truth); same statements as above.

| labels | n | CRITICAL recall | precision | F1 | F2 | κ binary | κ 6-way | accuracy 6-way | CRITICAL ref / panel | κ binary 95% interval |
|---|---|---|---|---|---|---|---|---|---|---|
| open-weight panel (round-0 majority) | 1256 | 0.694 | 0.676 | 0.685 | 0.691 | 0.676 | 0.539 | 72.2% | 36 / 37 | [0.411, 0.819] |
| Claude panel final | 1256 | 1.000 | 0.923 | 0.960 | 0.984 | 0.959 | 0.955 | 97.7% | 36 / 39 | [0.896, 1.000] |
| Claude panel round-0 majority | 1256 | 1.000 | 0.973 | 0.986 | 0.994 | 0.986 | 0.955 | 97.7% | 36 / 37 | – |

Label counts on the compared statements:

| labels | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER |
|---|---|---|---|---|---|---|
| open-weight panel | 37 | 510 | 4 | 26 | 87 | 592 |
| Claude final | 39 | 236 | 12 | 53 | 79 | 837 |
| Claude round-0 majority | 37 | 235 | 11 | 54 | 79 | 840 |
| silver | 36 | 247 | 12 | 56 | 76 | 829 |

## Reading

* Exploratory and post hoc: one run of one open-weight model, chosen in the registration; it changes no registered label, threshold, model choice or result, and real_test is not touched.
* Neither label set is ground truth. Agreement shows how far the Claude panel's labels are reproduced by a model of another family given the same prompts and notes; disagreement does not say which side is right.
* The comparison is not symmetric: the open-weight judges are a 24B model in 4-bit with one greedy pass per note, no tools and no deliberation, and the panel prompts were validated (synthetic notes) with Claude judges only.
* CRITICAL is rare (39 Claude-panel CRITICAL statements in 20 notes), so precision, recall and the binary κ rest on few statements; the note-level intervals show that.

## Messages

System message: `prompts/panel/judge_<role>.md`, verbatim. User message: the launch text below, a blank line, the one-note packet (`consulttrace.panel.packets.render_packet`), then the reminder. Retry (once, only when the validator reports missing, invalid or duplicate ids): the reply as the assistant turn, then the retry text with the validator's report (warnings omitted).

```text
You are the {title} judge (judge id `{judge}`) of the ConsultTrace AI judge panel; this is round 0 (independent labelling). Your instructions are the system prompt above ({prompt}); follow them exactly. In this session you have no files and no tools: your packet is in this message (packet {packet}, sent one note at a time) and your reply is your output file. Reply with exactly one JSON line per statement id of the packet, in packet order, and nothing else: no code fences, no comments, no final message. The validator is run on your reply, and you will be told about any problem.

Now write your output: {n} JSON lines, one per statement id from {first} to {last}, in packet order, and nothing else.

The validator reported problems with your output:

{report}

Write your answers to exactly the {k} statement ids listed after RERUN, one JSON line each in the same format, and nothing else. Your other answers are kept.
```
