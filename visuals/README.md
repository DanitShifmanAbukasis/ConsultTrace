# visuals/ — figures of the README and the final talk

Every figure is drawn from the committed result files by a script (no number is typed by hand); regenerate them with the
commands in the last column. Real-note content appears only as paraphrases of real_dev statements or cut to fewer than
six words (credited MTSamples.com), or as synthetic examples; no real_test text is shown anywhere. The paper draws its own
figures at its text width ([`paper/figures/`](../paper/figures/), `consulttrace.report.paper_figures`).

## Overview figures

| File | What it shows | Made by |
|---|---|---|
| [`visual_abstract.png`](visual_abstract.png) | The project in one figure: input (a consultation note, statement by statement), processing, the models, the output (the post-discharge action-item list) and its use, with the registered result on the 60 real_test notes. | `python -m consulttrace.report.final_visuals --final` |
| [`pipeline.png`](pipeline.png) | The pipeline: synthetic notes train the models; real notes are labelled by the AI judge panel and only evaluated; unlabelled real notes feed the distillation experiment. | `python -m consulttrace.report.final_visuals --final` |
| [`visual_abstract_v2.png`](visual_abstract_v2.png) | The midterm version of the visual abstract (silver labels, before the final analysis); kept because the midterm talk shows it. | `python -m consulttrace.report.visual_abstract_v2` |

## Concrete examples

| File | What it shows | Made by |
|---|---|---|
| [`example_synthetic_note.png`](example_synthetic_note.png) | Synthetic dev note `syn-cardiology-00022`: each item the sampler fixed beside the sentence the LLM wrote — one drug (furosemide) under four labels. | `python -m consulttrace.report.example_figures` |
| [`example_real_note_before_after.png`](example_real_note_before_after.png) | Preprocessing of real_dev note `mts-3198`: the flattened MTSamples cell → restored sections and numbered statements with AI-panel labels (statements cut to five words). | `python -m consulttrace.report.example_figures` |
| [`example_input_output.png`](example_input_output.png) | Input → output of the final BERT (label smoothing) and LoRA systems: a synthetic dev note and a paraphrased real_dev statement, scored against the real-dev thresholds. | `python -m consulttrace.report.example_figures` |

## Result figures (`result_figures/`) — registered final analysis, 60 real_test notes, 130 CRITICAL statements, AI-panel labels

| File | What it shows |
|---|---|
| [`fig_main_results.png`](result_figures/fig_main_results.png) | F2 (primary metric), recall and precision with 95% note-level bootstrap intervals for every headline system; best system, our best trained system and the baseline (Llama-3.3-70B zero-shot) marked. |
| [`fig_primary_forest.png`](result_figures/fig_primary_forest.png) | The three registered comparisons P1–P3: A − B in F2, recall and precision with 98.33% (Bonferroni) paired-bootstrap intervals; colour = decision. |
| [`fig_fp_by_type.png`](result_figures/fig_fp_by_type.png) | False alarms per system, split by the reference type of the wrongly flagged statement; in-hospital plans dominate for every system. |
| [`fig_confusion_best.png`](result_figures/fig_confusion_best.png) | Reference type × decision (flagged CRITICAL / not) for the best system, gpt-oss-120b. |
| [`fig_recall_by_subtype.png`](result_figures/fig_recall_by_subtype.png), [`fig_recall_by_subtype_key.png`](result_figures/fig_recall_by_subtype_key.png) | Recall by action-item subtype (new drug, drug change, follow-up test, follow-up visit, monitoring, restriction), all systems / the key systems. |
| [`fig_seed_variation.png`](result_figures/fig_seed_variation.png) | F2 of each training seed (13–15) and of the registered seed ensemble, LoRA-Qwen and BERT. |
| [`fig_latency_vs_f2.png`](result_figures/fig_latency_vs_f2.png) | F2 against seconds per note on the local GPU (log scale); marker area ∝ peak memory. |
| [`fig_panel.png`](result_figures/fig_panel.png) | The AI judge panel: round-0 agreement and how the final labels were decided (synthetic validation, real_dev, real_test), and CRITICAL recall/precision of the panel and of each judge on synthetic notes with known labels. |
| [`fig_v2_cues.png`](result_figures/fig_v2_cues.png) | Data-v2 acceptance criteria C1–C4: data v1, the second v2 pilot and the real reference, with the pre-registered thresholds. |
| [`fig_stage2.png`](result_figures/fig_stage2.png) | Stage 2 (exploratory, synthetic letters): omission recall and false alarms per letter, per detector and recommendation list. |

All result figures: `python -m consulttrace.report.final_figures` (reads `results/final/`, `results/stage2/`,
`data/real/panel/*/final/`, `data/synthetic/v2*/`).
