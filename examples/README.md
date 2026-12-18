# Inference example: the frozen final systems on one consultation note

[`demo_consult_note.txt`](demo_consult_note.txt) is a short cardiology consultation note (20 statements in six sections)
**written by hand for this demo**. It is not an MTSamples note, not a synthetic note, and not part of any evaluation: no
reported number uses it. It is built around the example statements of the project proposal, used verbatim (two action
items: "Start Eliquis 5 mg twice daily.", "Repeat echocardiogram in 3 months."; three look-alikes: history, ruled out,
done in hospital), plus an in-hospital-only plan ("Continue telemetry while inpatient.", the look-alike type behind most
false alarms on the real notes) and two more post-discharge follow-ups.

## Run it

```bash
PYTHONPATH=src .venv/bin/python -m consulttrace.predict examples/demo_consult_note.txt --system all
```

[`consulttrace.predict`](../src/consulttrace/predict.py) runs the frozen final systems of
`results/final/final_analysis.json` on any note, each a seed ensemble (seeds 13–15): `bert` (Bio_ClinicalBERT v1, the
registered system of primary comparison P2), `bert_T1` (label smoothing 0.1; `bert_best`, the final BERT variant chosen on
real_dev) and `lora` (Qwen2.5-1.5B + LoRA v1, scored in float32; P1 and `lora_best`). It splits the note with the
project's segmenter, gives every statement its section and neighbouring statements as in training (`data.build`), scores
it with each seed's checkpoint through the training code (`bert_classifier.predict`, `lora_qwen.score`), averages the
seeds with the final analysis's own function (`final_analysis.mean_scores`) and flags a statement `CRITICAL` when that
mean reaches the system's frozen threshold (`systems.<name>.thresholds.real_test_applied`: max F2 on the 20 real_dev
notes, read from the file). Options: `--system bert|bert_T1|lora|all` (or a comma list), `--threshold <number>` (replaces
the frozen threshold), `--json OUT.json` (every per-seed score, ensemble score and flag), `-` to read the note from stdin,
`--statements FILE.jsonl` (pre-segmented statements in the project's statement format), `--no-text` (ids and numbers
only), `--device cpu` (BERT); `--help` for details.

It needs the trained checkpoints, which are git-ignored: `results/checkpoints/bioclinicalbert`, `…_s14`, `…_s15`,
`results/checkpoints/bert_T1ls_v1_s13`, `…_s14`, `…_s15`, and the LoRA adapters
`results/checkpoints/qwen2.5-1.5b_lora{,_s14,_s15}/adapter` with the base model `mlx-community/Qwen2.5-1.5B-Instruct-bf16`
(MLX, Apple silicon). A missing checkpoint stops the run with the training command that rebuilds it (26–60 min per BERT
seed, about 30 min of training per LoRA seed, on the machine below).

## Expected output

stdout of the command above, run on 2026-12-18 on an Apple M5 Max (128 GB unified memory, macOS 27.2.1; PyTorch 2.15 on
MPS for BERT, MLX 0.32.4 for LoRA); progress and timings go to stderr. BERT scores differ by up to about 2e-5 between CPU and MPS — enough to flip a statement that lies that close to a threshold (see the check below); on a machine without MPS the
device line reads `cpu`.

```text
ConsultTrace inference: the frozen final systems on examples/demo_consult_note.txt
20 statements; statements per section, in note order: REASON FOR CONSULTATION 1, HISTORY OF PRESENT ILLNESS 4, PAST MEDICAL HISTORY 3, DIAGNOSTIC DATA 3, IMPRESSION 3, RECOMMENDATIONS 6

Systems (members and frozen thresholds: results/final/final_analysis.json; seeds combined by the per-statement mean)
  bert     Bio_ClinicalBERT (v1), seed ensemble 13-15 [primary comparison P2]
           checkpoints: bioclinicalbert, bioclinicalbert_s14, bioclinicalbert_s15
           device: mps, float32
           threshold: 0.000129195 = systems.bert.thresholds.real_test_applied (max F2 on real_dev, frozen)
  bert_T1  BERT-T1 (label smoothing 0.1), seed ensemble [final variant bert_best, chosen on real_dev]
           checkpoints: bert_T1ls_v1_s13, bert_T1ls_v1_s14, bert_T1ls_v1_s15
           device: mps, float32
           threshold: 0.338143 = systems.bert_T1.thresholds.real_test_applied (max F2 on real_dev, frozen)
  lora     Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 [primary comparison P1; final variant lora_best, chosen on real_dev]
           checkpoints: qwen2.5-1.5b_lora, qwen2.5-1.5b_lora_s14, qwen2.5-1.5b_lora_s15 (LoRA adapters)
           device: MLX, base mlx-community/Qwen2.5-1.5B-Instruct-bf16, float32 (MLX_ENABLE_TF32=0), batch 16
           threshold: 0.0589103 = systems.lora.thresholds.real_test_applied (max F2 on real_dev, frozen)

Action items: the statements flagged CRITICAL (seed-ensemble score >= threshold), in note order
  bert: 4 of 20
     15  Start Eliquis 5 mg twice daily.
     17  Repeat echocardiogram in 3 months.
     18  Check a basic metabolic panel 1 week after discharge.
     19  Follow up in cardiology clinic in 2 weeks.
  bert_T1: 4 of 20
     15  Start Eliquis 5 mg twice daily.
     17  Repeat echocardiogram in 3 months.
     18  Check a basic metabolic panel 1 week after discharge.
     19  Follow up in cardiology clinic in 2 weeks.
  lora: 4 of 20
     15  Start Eliquis 5 mg twice daily.
     17  Repeat echocardiogram in 3 months.
     18  Check a basic metabolic panel 1 week after discharge.
     19  Follow up in cardiology clinic in 2 weeks.

Per-statement scores (seed-ensemble mean; Y = flagged CRITICAL)
    #  section                     bert          bert_T1       lora          statement (first 70 characters)
    1  REASON FOR CONSULTATION     2.41e-05  -   3.14e-01  -   7.43e-05  -   New atrial fibrillation and shortness of breath.
    2  HISTORY OF PRESENT ILLNESS  2.12e-05  -   3.22e-01  -   5.93e-05  -   The patient is a 72-year-old woman admitted yesterday with two days o…
    3  HISTORY OF PRESENT ILLNESS  2.51e-05  -   3.24e-01  -   1.66e-05  -   On arrival she was in atrial fibrillation with a ventricular rate of …
    4  HISTORY OF PRESENT ILLNESS  2.30e-05  -   3.28e-01  -   6.45e-04  -   Received intravenous furosemide upon admission.
    5  HISTORY OF PRESENT ILLNESS  2.20e-05  -   3.26e-01  -   1.18e-04  -   Her breathing has improved, and the ventricular rate is now 80 to 90 …
    6  PAST MEDICAL HISTORY        2.35e-05  -   3.20e-01  -   1.53e-05  -   Known hypertension, treated with amlodipine.
    7  PAST MEDICAL HISTORY        1.66e-05  -   3.19e-01  -   2.32e-05  -   Type 2 diabetes mellitus, diet controlled.
    8  PAST MEDICAL HISTORY        1.70e-05  -   3.26e-01  -   9.38e-06  -   No prior stroke or bleeding.
    9  DIAGNOSTIC DATA             2.50e-05  -   3.17e-01  -   1.28e-06  -   Transthoracic echocardiogram shows a left ventricular ejection fracti…
   10  DIAGNOSTIC DATA             1.45e-05  -   3.23e-01  -   2.07e-06  -   Potassium is 3.9 and creatinine is 1.0.
   11  DIAGNOSTIC DATA             1.98e-05  -   3.22e-01  -   2.09e-05  -   Pulmonary embolism ruled out via CT.
   12  IMPRESSION                  2.08e-05  -   3.27e-01  -   4.81e-04  -   New-onset atrial fibrillation with rapid ventricular response, now ra…
   13  IMPRESSION                  2.44e-05  -   3.17e-01  -   2.66e-04  -   Her CHA2DS2-VASc score is 5.
   14  IMPRESSION                  2.82e-05  -   3.24e-01  -   1.17e-04  -   Mild heart failure with mildly reduced ejection fraction, improving a…
   15  RECOMMENDATIONS             1.00e+00  Y   9.95e-01  Y   9.87e-01  Y   Start Eliquis 5 mg twice daily.
   16  RECOMMENDATIONS             5.26e-05  -   3.27e-01  -   1.16e-04  -   Continue telemetry while inpatient.
   17  RECOMMENDATIONS             1.00e+00  Y   9.95e-01  Y   9.33e-01  Y   Repeat echocardiogram in 3 months.
   18  RECOMMENDATIONS             1.00e+00  Y   9.95e-01  Y   9.99e-01  Y   Check a basic metabolic panel 1 week after discharge.
   19  RECOMMENDATIONS             1.00e+00  Y   9.96e-01  Y   9.99e-01  Y   Follow up in cardiology clinic in 2 weeks.
   20  RECOMMENDATIONS             6.04e-05  -   3.10e-01  -   3.89e-03  -   Thank you for this consultation.
```

The command took 18 s of wall time; loading and scoring the three seeds took 1.4 s for `bert`, 1.0 s for `bert_T1` and
8.3 s for `lora` (which loads the 1.5B base model once per seed); the rest is Python and PyTorch start-up.

## Reference labels intended by the note's author

| # | Statement | Intended label | Action item |
|---|---|---|---|
| 1 | New atrial fibrillation and shortness of breath. | `OTHER` | no |
| 2 | The patient is a 72-year-old woman admitted yesterday with two days of palpitations and … | `OTHER` | no |
| 3 | On arrival she was in atrial fibrillation with a ventricular rate of 130 … | `OTHER` | no |
| 4 | Received intravenous furosemide upon admission. *(proposal)* | `DONE_INPATIENT` | no |
| 5 | Her breathing has improved, and the ventricular rate is now 80 to 90 beats per minute. | `OTHER` | no |
| 6 | Known hypertension, treated with amlodipine. *(proposal)* | `HISTORY` | no |
| 7 | Type 2 diabetes mellitus, diet controlled. | `HISTORY` | no |
| 8 | No prior stroke or bleeding. | `HISTORY` | no |
| 9 | Transthoracic echocardiogram shows a left ventricular ejection fraction of 45% … | `OTHER` | no |
| 10 | Potassium is 3.9 and creatinine is 1.0. | `OTHER` | no |
| 11 | Pulmonary embolism ruled out via CT. *(proposal)* | `RULED_OUT` | no |
| 12 | New-onset atrial fibrillation with rapid ventricular response, now rate controlled. | `OTHER` | no |
| 13 | Her CHA2DS2-VASc score is 5. | `OTHER` | no |
| 14 | Mild heart failure with mildly reduced ejection fraction, improving after diuresis. | `OTHER` | no |
| 15 | Start Eliquis 5 mg twice daily. *(proposal)* | `CRITICAL` (`MED_START`) | **yes** |
| 16 | Continue telemetry while inpatient. | `INPATIENT_PLAN` | no |
| 17 | Repeat echocardiogram in 3 months. *(proposal)* | `CRITICAL` (`FOLLOW_UP_TEST`) | **yes** |
| 18 | Check a basic metabolic panel 1 week after discharge. | `CRITICAL` (`MONITORING`) | **yes** |
| 19 | Follow up in cardiology clinic in 2 weeks. | `CRITICAL` (`FOLLOW_UP_VISIT`) | **yes** |
| 20 | Thank you for this consultation. | `OTHER` | no |

Labels follow [`docs/annotation_guidelines.md`](../docs/annotation_guidelines.md); *(proposal)* marks the proposal's
example statements.

**Result.** All three systems flag exactly the four intended action items (15, 17, 18, 19) and none of the six look-alikes
or the other ten statements. This short, plainly worded note is easier than the real notes: on the 60 real_test notes,
in-hospital plans remain the main false-alarm type of every trained system (README §6.4). The margins differ: the
in-hospital plan (16) scores 2.5 times below the `bert` threshold and 500 times below the `lora` one, but only 0.011 below
the `bert_T1` one (0.327 vs 0.338), whose label-smoothed scores of all 16 non-critical statements lie between 0.31 and 0.33.

## Check: the command reproduces the frozen systems

The command was run with `--statements` on every real_dev statement (1,256 statements of the 20 real_dev notes: their rows
of `data/processed/real_statements_silver.jsonl`, with `--no-text`; no real_test row), and each per-seed and ensemble score
was compared with the stored scores of the final systems (the `real_dev.jsonl` files of the systems' `@realdev` prediction
folders; ensemble = `final_analysis.mean_scores` of those). Summary:
[`predict_check_real_dev.json`](predict_check_real_dev.json). Largest absolute difference over the 1,256 statements
(0 = bit-identical for all):

| System, device | Seed 13 | Seed 14 | Seed 15 | Ensemble | Flags (score ≥ frozen threshold) |
|---|---|---|---|---|---|
| `lora`, MLX (float32) | 0 | 0 | 0 | 0 | 91 = registered 91 |
| `bert`, CPU | 0 | 7.7e-6 | 1.9e-5 | 6.3e-6 | 86 = registered 86 |
| `bert`, MPS | 1.4e-5 | 0 | 0 | 4.5e-6 | 85 (1 statement differs) |
| `bert_T1`, MPS | 0 | 0 | 0 | 0 | 83 = registered 83 |
| `bert_T1`, CPU | 6.4e-6 | 1.8e-6 | 4.5e-6 | 4.3e-6 | 82 (1 statement differs) |

Every seed is reproduced bit for bit on the device its stored scores were computed on (`bert` seed 13 on CPU after a
crash, every other BERT seed on MPS; [`docs/run_log.md`](../docs/run_log.md)); LoRA reproduces exactly. On the other
device a BERT seed differs by up to about 2e-5 — about 15% of the `bert` threshold (1.29e-4) — which flipped one of the
1,256 statements for each BERT system, a statement lying that close to its threshold. The command's note mode
(`predict.note_rows`), applied to the raw text of two of these notes (mts-1790 and mts-3133, `data/real/real80.jsonl`),
gives exactly the 195 statements, sections and neighbours that the systems were scored on.
