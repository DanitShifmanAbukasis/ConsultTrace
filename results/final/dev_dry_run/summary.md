# ConsultTrace final analysis — DEV DRY RUN (in-sample, real_dev only)

> **DEV DRY RUN — not the final analysis.** Thresholds, the primary-3 model choice and every number below use the same 20 real_dev notes (in-sample: optimistic for every thresholded system). No real_test file or label was read.

Created 2026-12-17T18:44:59+02:00 · evaluation split **real_dev** · reference labels: dev = `panel_dev` · config `configs/final_analysis.yaml` (sha256 76939aec8a13…) · git 56a0c4a360

## Primary comparisons (registered; decided on F2 with the 98.33% Bonferroni interval)

| | A − B | F2 A | F2 B | ΔF2 [98.33%] | Δrecall [98.33%] | Δprecision [98.33%] | Decision |
|---|---|---|---|---|---|---|---|
| P1 | Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Qwen2.5-1.5B zero-shot yes/no (matched twin) | 0.628 | 0.442 | +0.185 [+0.017, +0.345] | +0.128 [-0.157, +0.433] | +0.152 [+0.057, +0.273] | **a better** |
| P2 | Bio_ClinicalBERT (v1), seed ensemble 13-15 − Llama-3.3-70B zero-shot | 0.640 | 0.721 | -0.081 [-0.231, +0.065] | +0.026 [-0.168, +0.236] | -0.216 [-0.377, -0.067] | **no significant difference** |
| P3 | bert_lookalikes_with − bert_lookalikes_without | | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |

Reported next to it (95%, not the decision): ΔF2 with synthetic-dev thresholds; ΔPR-AUC (threshold-free).

* P1: synthetic-dev thresholds ΔF2 +0.170 [-0.039, +0.348]; ΔPR-AUC +0.262 [+0.061, +0.409] (0.543 vs 0.281)
* P2: synthetic-dev thresholds ΔF2 -0.179 [-0.339, -0.026]; ΔPR-AUC —

Primary-3 model choice (the trained model whose with-look-alikes arm ensemble has the higher real_dev PR-AUC (reference labels; out-of-fold when cross-fitted); tie: lora; labels `panel_dev`): lora —, bert 0.4204 → **bert**
Final variant `bert_best` (highest real_dev PR-AUC of the seed ensemble (reference labels); ties: the earlier candidate (v1, then simpler)): bert 0.4300, bert_T1 0.4441, bert_T2 0.4257 → **bert_T1**
Final variant `lora_best` (highest real_dev PR-AUC of the seed ensemble (reference labels); ties: the earlier candidate (v1, then simpler)): lora 0.5431, lora_T1 —, lora_T2 — → **lora**

## Systems on real_dev (thresholds chosen on these notes: in-sample)

| System | Operating point | Threshold | Recall [95%] | Precision [95%] | F1 | F2 [95%] | F3 | PR-AUC | Complete capture | FP / note |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | real dev threshold | 0.05891 | 0.795 [0.674, 0.889] | 0.341 [0.189, 0.494] | 0.477 | 0.628 [0.463, 0.730] | 0.701 | 0.543 | 0.462 | 3.00 |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | synthetic dev threshold | 0.3778 | 0.538 [0.304, 0.722] | 0.488 [0.231, 0.743] | 0.512 | 0.528 [0.294, 0.686] | 0.533 | 0.543 | 0.231 | 1.10 |
| Qwen2.5-1.5B zero-shot yes/no (matched twin) | real dev threshold | 0.2823 | 0.667 [0.425, 0.865] | 0.188 [0.078, 0.331] | 0.294 | 0.442 [0.231, 0.615] | 0.532 | 0.281 | 0.385 | 5.60 |
| Qwen2.5-1.5B zero-shot yes/no (matched twin) | synthetic dev threshold | 0.3918 | 0.462 [0.212, 0.686] | 0.188 [0.071, 0.345] | 0.267 | 0.357 [0.163, 0.530] | 0.403 | 0.281 | 0.231 | 3.90 |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 | real dev threshold | 0.0001292 | 0.795 [0.667, 0.912] | 0.360 [0.194, 0.537] | 0.496 | 0.640 [0.474, 0.754] | 0.709 | 0.430 | 0.538 | 2.75 |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 | synthetic dev threshold | 0.002756 | 0.564 [0.294, 0.750] | 0.468 [0.205, 0.672] | 0.512 | 0.542 [0.278, 0.710] | 0.553 | 0.430 | 0.308 | 1.25 |
| Llama-3.3-70B zero-shot | answers | — | 0.769 [0.552, 0.909] | 0.577 [0.359, 0.763] | 0.659 | 0.721 [0.514, 0.842] | 0.744 | — | 0.538 | 1.10 |
| gpt-oss-120B zero-shot | answers | — | 0.667 [0.410, 0.833] | 0.634 [0.357, 0.837] | 0.650 | 0.660 [0.409, 0.808] | 0.663 | — | 0.385 | 0.75 |
| Llama-3.3-70B, 2 real_dev notes as worked examples | answers | — | 0.742 [0.536, 0.913] | 0.253 [0.126, 0.409] | 0.377 | 0.535 [0.347, 0.688] | 0.622 | — | 0.545 | 3.78 |
| BERT, with look-alikes (matched arm), seed ensemble | real dev threshold | 0.001969 | 0.718 [0.500, 0.875] | 0.452 [0.233, 0.631] | 0.554 | 0.642 [0.414, 0.779] | 0.678 | 0.420 | 0.538 | 1.70 |
| BERT, with look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.004271 | 0.564 [0.294, 0.750] | 0.415 [0.175, 0.607] | 0.478 | 0.526 [0.267, 0.692] | 0.545 | 0.420 | 0.308 | 1.55 |
| BERT-T1 (label smoothing 0.1), seed ensemble | real dev threshold | 0.3381 | 0.744 [0.500, 0.909] | 0.349 [0.157, 0.550] | 0.475 | 0.607 [0.366, 0.764] | 0.668 | 0.444 | 0.538 | 2.70 |
| BERT-T1 (label smoothing 0.1), seed ensemble | synthetic dev threshold | 0.3666 | 0.564 [0.294, 0.750] | 0.440 [0.187, 0.625] | 0.494 | 0.534 [0.269, 0.702] | 0.549 | 0.444 | 0.308 | 1.40 |
| BERT-T2 (loss weight 3 on in-hospital look-alikes), seed ensemble | real dev threshold | 0.000352 | 0.744 [0.543, 0.894] | 0.439 [0.237, 0.608] | 0.552 | 0.653 [0.444, 0.781] | 0.695 | 0.426 | 0.538 | 1.85 |
| BERT-T2 (loss weight 3 on in-hospital look-alikes), seed ensemble | synthetic dev threshold | 0.0008674 | 0.590 [0.324, 0.815] | 0.442 [0.212, 0.629] | 0.505 | 0.553 [0.298, 0.732] | 0.571 | 0.426 | 0.462 | 1.45 |
| BERT R0 (full training set = v1 seeds) | real dev threshold | 0.0001292 | 0.795 [0.667, 0.912] | 0.360 [0.194, 0.537] | 0.496 | 0.640 [0.474, 0.754] | 0.709 | 0.430 | 0.538 | 2.75 |
| BERT R0 (full training set = v1 seeds) | synthetic dev threshold | 0.002756 | 0.564 [0.294, 0.750] | 0.468 [0.205, 0.672] | 0.512 | 0.542 [0.278, 0.710] | 0.553 | 0.430 | 0.308 | 1.25 |
| LoRA R0 (full training set = v1 adapters, float32 scores) | real dev threshold | 0.05891 | 0.795 [0.674, 0.889] | 0.341 [0.189, 0.494] | 0.477 | 0.628 [0.463, 0.730] | 0.701 | 0.543 | 0.462 | 3.00 |
| LoRA R0 (full training set = v1 adapters, float32 scores) | synthetic dev threshold | 0.3778 | 0.538 [0.304, 0.722] | 0.488 [0.231, 0.743] | 0.512 | 0.528 [0.294, 0.686] | 0.533 | 0.543 | 0.231 | 1.10 |
| BERT v1, seed 13 | real dev threshold | 0.0001208 | 0.795 [0.611, 0.933] | 0.323 [0.175, 0.463] | 0.459 | 0.615 [0.429, 0.737] | 0.694 | 0.396 | 0.615 | 3.25 |
| BERT v1, seed 13 | synthetic dev threshold | 0.0005509 | 0.590 [0.342, 0.790] | 0.397 [0.167, 0.605] | 0.474 | 0.537 [0.294, 0.717] | 0.562 | 0.396 | 0.385 | 1.75 |
| BERT v1, seed 14 | real dev threshold | 6.225e-05 | 0.795 [0.667, 0.895] | 0.330 [0.176, 0.500] | 0.466 | 0.620 [0.446, 0.736] | 0.697 | 0.426 | 0.462 | 3.15 |
| BERT v1, seed 14 | synthetic dev threshold | 0.0006456 | 0.564 [0.342, 0.739] | 0.458 [0.212, 0.657] | 0.506 | 0.539 [0.317, 0.689] | 0.551 | 0.426 | 0.308 | 1.30 |
| BERT v1, seed 15 | real dev threshold | 9.589e-05 | 0.821 [0.690, 0.939] | 0.400 [0.225, 0.577] | 0.538 | 0.678 [0.523, 0.785] | 0.742 | 0.426 | 0.615 | 2.40 |
| BERT v1, seed 15 | synthetic dev threshold | 0.0006788 | 0.590 [0.314, 0.773] | 0.479 [0.220, 0.675] | 0.529 | 0.564 [0.303, 0.719] | 0.576 | 0.426 | 0.308 | 1.25 |
| LoRA v1, seed 13 (float32 scores) | real dev threshold | 0.02533 | 0.872 [0.763, 0.964] | 0.324 [0.175, 0.486] | 0.472 | 0.651 [0.481, 0.758] | 0.746 | 0.456 | 0.692 | 3.55 |
| LoRA v1, seed 13 (float32 scores) | synthetic dev threshold | 0.7308 | 0.538 [0.303, 0.744] | 0.477 [0.237, 0.694] | 0.506 | 0.525 [0.297, 0.694] | 0.532 | 0.456 | 0.308 | 1.15 |
| LoRA v1, seed 14 (float32 scores) | real dev threshold | 0.02566 | 0.846 [0.722, 0.943] | 0.311 [0.183, 0.443] | 0.455 | 0.630 [0.472, 0.731] | 0.722 | 0.462 | 0.615 | 3.65 |
| LoRA v1, seed 14 (float32 scores) | synthetic dev threshold | 0.5403 | 0.436 [0.200, 0.632] | 0.459 [0.208, 0.667] | 0.447 | 0.440 [0.205, 0.607] | 0.438 | 0.462 | 0.231 | 1.00 |
| LoRA v1, seed 15 (float32 scores) | real dev threshold | 0.006207 | 0.744 [0.615, 0.844] | 0.341 [0.186, 0.506] | 0.468 | 0.602 [0.435, 0.714] | 0.665 | 0.529 | 0.385 | 2.80 |
| LoRA v1, seed 15 (float32 scores) | synthetic dev threshold | 0.08739 | 0.462 [0.216, 0.639] | 0.486 [0.184, 0.786] | 0.474 | 0.466 [0.208, 0.636] | 0.464 | 0.529 | 0.154 | 0.95 |
| BERT, final variant (= bert_T1) | real dev threshold | 0.3381 | 0.744 [0.500, 0.909] | 0.349 [0.157, 0.550] | 0.475 | 0.607 [0.366, 0.764] | 0.668 | 0.444 | 0.538 | 2.70 |
| BERT, final variant (= bert_T1) | synthetic dev threshold | 0.3666 | 0.564 [0.294, 0.750] | 0.440 [0.187, 0.625] | 0.494 | 0.534 [0.269, 0.702] | 0.549 | 0.444 | 0.308 | 1.40 |
| LoRA, final variant (= lora) | real dev threshold | 0.05891 | 0.795 [0.674, 0.889] | 0.341 [0.189, 0.494] | 0.477 | 0.628 [0.463, 0.730] | 0.701 | 0.543 | 0.462 | 3.00 |
| LoRA, final variant (= lora) | synthetic dev threshold | 0.3778 | 0.538 [0.304, 0.722] | 0.488 [0.231, 0.743] | 0.512 | 0.528 [0.294, 0.686] | 0.533 | 0.543 | 0.231 | 1.10 |

## Secondary comparisons (95%, exploratory)

| A − B | F2 A | F2 B | ΔF2 [95%] | ΔPR-AUC [95%] | Direction |
|---|---|---|---|---|---|
| lora_best − lora | | | | | not available |
| LoRA, final variant (= lora) − Llama-3.3-70B zero-shot | 0.628 | 0.721 | -0.094 [-0.219, +0.029] | — | no significant difference |
| BERT, final variant (= bert_T1) − Bio_ClinicalBERT (v1), seed ensemble 13-15 | 0.607 | 0.640 | -0.034 [-0.146, +0.039] | +0.014 [-0.066, +0.073] | no significant difference |
| BERT, final variant (= bert_T1) − Llama-3.3-70B zero-shot | 0.607 | 0.721 | -0.114 [-0.252, +0.002] | — | no significant difference |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 − gpt-oss-120B zero-shot | 0.640 | 0.660 | -0.019 [-0.169, +0.155] | — | no significant difference |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − gpt-oss-120B zero-shot | 0.628 | 0.660 | -0.032 [-0.181, +0.137] | — | no significant difference |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Llama-3.3-70B zero-shot | 0.628 | 0.721 | -0.094 [-0.219, +0.029] | — | no significant difference |
| Llama-3.3-70B, 2 real_dev notes as worked examples − Llama-3.3-70B zero-shot | 0.535 | 0.675 | -0.140 [-0.248, -0.053] | — | b better |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 − Llama-3.3-70B, 2 real_dev notes as worked examples | 0.618 | 0.535 | +0.083 [-0.035, +0.224] | — | no significant difference |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Llama-3.3-70B, 2 real_dev notes as worked examples | 0.625 | 0.535 | +0.090 [-0.029, +0.211] | — | no significant difference |
| bert_S − bert | | | | | not available |
| lora_S − lora | | | | | not available |
| bert_S − llama | | | | | not available |
| lora_S − llama | | | | | not available |
| bert_R1 − bert_R2 | | | | | not available |
| bert_R1 − bert_R0 | | | | | not available |
| lora_R1 − lora_R2 | | | | | not available |
| lora_R1 − lora_R0 | | | | | not available |
| bert_D − bert | | | | | not available |
| bert_D − llama | | | | | not available |
| bert_D − bert_S | | | | | not available |
| lora_D − lora | | | | | not available |
| lora_D − llama | | | | | not available |

## Sensitivity analyses of the primaries (never change the primary decision)

| Analysis | Variant | Primary | n (critical) | Δ (metric) | 95% | 98.33% | Decision at 98.33% |
|---|---|---|---|---|---|---|---|
| labels:silver | thresholds_rechosen | P1 | 1256 (36) | +0.211 (f2) | [+0.086, +0.339] | [+0.061, +0.363] | a better |
| labels:silver | thresholds_rechosen | P2 | 1256 (36) | -0.062 (f2) | [-0.169, +0.066] | [-0.194, +0.100] | no significant difference |
| labels:silver | thresholds_rechosen | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| labels:silver | thresholds_fixed | P1 | 1256 (36) | +0.213 (f2) | [+0.090, +0.339] | [+0.065, +0.363] | a better |
| labels:silver | thresholds_fixed | P2 | 1256 (36) | -0.062 (f2) | [-0.169, +0.066] | [-0.194, +0.100] | no significant difference |
| labels:silver | thresholds_fixed | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| labels:panel_r0maj | thresholds_rechosen | P1 | 1256 (37) | +0.210 (f2) | [+0.086, +0.335] | [+0.061, +0.358] | a better |
| labels:panel_r0maj | thresholds_rechosen | P2 | 1256 (37) | -0.063 (f2) | [-0.168, +0.062] | [-0.195, +0.098] | no significant difference |
| labels:panel_r0maj | thresholds_rechosen | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| labels:panel_r0maj | thresholds_fixed | P1 | 1256 (37) | +0.211 (f2) | [+0.090, +0.335] | [+0.066, +0.358] | a better |
| labels:panel_r0maj | thresholds_fixed | P2 | 1256 (37) | -0.063 (f2) | [-0.168, +0.062] | [-0.195, +0.098] | no significant difference |
| labels:panel_r0maj | thresholds_fixed | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| unanimous_r0 | main_thresholds | P1 | 1229 (36) | +0.213 (f2) | [+0.087, +0.343] | [+0.060, +0.372] | a better |
| unanimous_r0 | main_thresholds | P2 | 1229 (36) | -0.058 (f2) | [-0.169, +0.069] | [-0.191, +0.103] | no significant difference |
| unanimous_r0 | main_thresholds | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| d25:without_a1_decided | main_thresholds | P1 | 1251 (35) | +0.235 (f2) | [+0.119, +0.339] | [+0.091, +0.360] | a better |
| d25:without_a1_decided | main_thresholds | P2 | 1251 (35) | -0.112 (f2) | [-0.222, +0.003] | [-0.261, +0.032] | no significant difference |
| d25:without_a1_decided | main_thresholds | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| d25:both_annotators_critical | main_thresholds | P1 | 28 (28) | +0.250 (recall) | [+0.034, +0.524] | [+0.000, +0.571] | no significant difference |
| d25:both_annotators_critical | main_thresholds | P2 | 28 (28) | +0.000 (recall) | [-0.122, +0.182] | [-0.148, +0.250] | no significant difference |
| d25:both_annotators_critical | main_thresholds | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| d25:adjudication_decided_positives | main_thresholds | P1 | 11 (11) | -0.182 (recall) | [-0.500, +0.200] | [-0.571, +0.273] | no significant difference |
| d25:adjudication_decided_positives | main_thresholds | P2 | 11 (11) | +0.091 (recall) | [-0.250, +0.308] | [-0.375, +0.333] | no significant difference |
| d25:adjudication_decided_positives | main_thresholds | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| d25:screened_yes_notes | main_thresholds | P1 | 1008 (35) | +0.192 (f2) | [+0.035, +0.347] | [-0.003, +0.369] | no significant difference |
| d25:screened_yes_notes | main_thresholds | P2 | 1008 (35) | -0.074 (f2) | [-0.181, +0.033] | [-0.211, +0.066] | no significant difference |
| d25:screened_yes_notes | main_thresholds | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |
| d25:without_uncertain | main_thresholds | P1 | 1252 (38) | +0.192 (f2) | [+0.046, +0.335] | [+0.019, +0.359] | a better |
| d25:without_uncertain | main_thresholds | P2 | 1252 (38) | -0.107 (f2) | [-0.210, -0.002] | [-0.233, +0.018] | no significant difference |
| d25:without_uncertain | main_thresholds | P3 | | | | | not available: bert_lookalikes_without: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev'] |

## Reference labels vs silver

| Split | n | binary agreement | κ binary | six-way agreement | κ six-way | CRITICAL ref / silver |
|---|---|---|---|---|---|---|
| real_dev | 1256 | 0.998 | 0.959 | 0.977 | 0.955 | 39 / 36 |

## Notes

* DEV DRY RUN, NOT THE FINAL ANALYSIS: thresholds, the primary-3 model choice and every metric and comparison use the same 20 real_dev notes (panel_dev labels): in-sample, optimistic for every thresholded system. No real_test file or label was read.
* Primary decisions use the 98.33% (Bonferroni, 3 primaries) note-level paired bootstrap interval of the F2 difference; an interval that includes 0 means no significant difference was detected, not equivalence. Everything else is exploratory (95%).

## Warnings

* system lora_lookalikes_with unavailable: prediction folder(s) not found: ['lora_Lwith_v1_s13@realdev', 'lora_Lwith_v1_s14@realdev', 'lora_Lwith_v1_s15@realdev']
* system lora_lookalikes_without unavailable: prediction folder(s) not found: ['lora_Lwithout_v1_s13@realdev', 'lora_Lwithout_v1_s14@realdev', 'lora_Lwithout_v1_s15@realdev']
* system bert_lookalikes_without unavailable: prediction folder(s) not found: ['bert_Lwithout_v1_s13@realdev', 'bert_Lwithout_v1_s14@realdev', 'bert_Lwithout_v1_s15@realdev']
* system lora_T1 unavailable: prediction folder(s) not found: ['lora_T1ep2_v1_s13@realdev', 'lora_T1ep2_v1_s14@realdev', 'lora_T1ep2_v1_s15@realdev']
* system lora_T2 unavailable: prediction folder(s) not found: ['lora_T2os_v1_s13@realdev', 'lora_T2os_v1_s14@realdev', 'lora_T2os_v1_s15@realdev']
* system bert_S unavailable: prediction folder(s) not found: ['bert_S_f1_s13@realdev', 'bert_S_f1_s14@realdev', 'bert_S_f1_s15@realdev', 'bert_S_f2_s13@realdev', 'bert_S_f2_s14@realdev', 'bert_S_f2_s15@realdev']
* system lora_S unavailable: prediction folder(s) not found: ['lora_S_f1_s13@realdev', 'lora_S_f1_s14@realdev', 'lora_S_f1_s15@realdev', 'lora_S_f2_s13@realdev', 'lora_S_f2_s14@realdev', 'lora_S_f2_s15@realdev']
* system bert_R1 unavailable: prediction folder(s) not found: ['bert_R1_s13@realdev', 'bert_R1_s14@realdev', 'bert_R1_s15@realdev']
* system bert_R2 unavailable: prediction folder(s) not found: ['bert_R2_s13@realdev', 'bert_R2_s14@realdev', 'bert_R2_s15@realdev']
* system lora_R1 unavailable: prediction folder(s) not found: ['lora_R1_s13@realdev', 'lora_R1_s14@realdev', 'lora_R1_s15@realdev']
* system lora_R2 unavailable: prediction folder(s) not found: ['lora_R2_s13@realdev', 'lora_R2_s14@realdev', 'lora_R2_s15@realdev']
* system bert_D unavailable: prediction folder(s) not found: ['bert_D_s13@realdev', 'bert_D_s14@realdev', 'bert_D_s15@realdev']
* system lora_D unavailable: prediction folder(s) not found: ['lora_D_s13@realdev', 'lora_D_s14@realdev', 'lora_D_s15@realdev']
