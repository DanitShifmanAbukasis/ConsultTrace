# ConsultTrace final analysis

Created 2026-12-18T10:53:23+02:00 · evaluation split **real_test** · reference labels: dev = `panel_dev`, test = `panel` · config `configs/final_analysis.yaml` (sha256 928836cb85d8…) · git 1b4c557362

## Primary comparisons (registered; decided on F2 with the 98.33% Bonferroni interval)

| | A − B | F2 A | F2 B | ΔF2 [98.33%] | Δrecall [98.33%] | Δprecision [98.33%] | Decision |
|---|---|---|---|---|---|---|---|
| P1 | Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Qwen2.5-1.5B zero-shot yes/no (matched twin) | 0.576 | 0.508 | +0.069 [-0.015, +0.161] | -0.015 [-0.126, +0.104] | +0.099 [+0.041, +0.174] | **no significant difference** |
| P2 | Bio_ClinicalBERT (v1), seed ensemble 13-15 − Llama-3.3-70B zero-shot | 0.520 | 0.569 | -0.048 [-0.168, +0.065] | +0.092 [-0.047, +0.235] | -0.344 [-0.460, -0.235] | **no significant difference** |
| P3 | LoRA, with look-alikes (matched arm), seed ensemble − LoRA, without look-alikes (matched arm), seed ensemble | 0.474 | 0.580 | -0.105 [-0.205, -0.017] | -0.254 [-0.375, -0.144] | +0.173 [+0.078, +0.277] | **b better** |

Reported next to it (95%, not the decision): ΔF2 with synthetic-dev thresholds; ΔPR-AUC (threshold-free).

* P1: synthetic-dev thresholds ΔF2 -0.025 [-0.128, +0.079]; ΔPR-AUC +0.165 [+0.059, +0.266] (0.528 vs 0.363)
* P2: synthetic-dev thresholds ΔF2 -0.086 [-0.179, +0.005]; ΔPR-AUC —
* P3: synthetic-dev thresholds ΔF2 +0.062 [-0.008, +0.128]; ΔPR-AUC +0.041 [-0.029, +0.112] (0.455 vs 0.415)

Primary-3 model choice (the trained model whose with-look-alikes arm ensemble has the higher real_dev PR-AUC (reference labels; out-of-fold when cross-fitted); tie: lora; labels `panel_dev`): lora 0.4285, bert 0.4204 → **lora** (recorded choice: lora, matches: True)
Final variant `bert_best` (highest real_dev PR-AUC of the seed ensemble (reference labels); ties: the earlier candidate (v1, then simpler)): bert 0.4300, bert_T1 0.4441, bert_T2 0.4257 → **bert_T1**
Final variant `lora_best` (highest real_dev PR-AUC of the seed ensemble (reference labels); ties: the earlier candidate (v1, then simpler)): lora 0.5431, lora_T1 0.4991, lora_T2 0.4699 → **lora**

## Systems on real_test

| System | Operating point | Threshold | Recall [95%] | Precision [95%] | F1 | F2 [95%] | F3 | PR-AUC | Complete capture | FP / note |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | real dev threshold | 0.05891 | 0.708 [0.609, 0.802] | 0.331 [0.242, 0.430] | 0.451 | 0.576 [0.480, 0.662] | 0.635 | 0.528 | 0.452 | 3.10 |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | synthetic dev threshold | 0.3778 | 0.454 [0.338, 0.562] | 0.504 [0.368, 0.637] | 0.478 | 0.463 [0.354, 0.560] | 0.458 | 0.528 | 0.190 | 0.97 |
| Qwen2.5-1.5B zero-shot yes/no (matched twin) | real dev threshold | 0.2823 | 0.723 [0.623, 0.816] | 0.232 [0.169, 0.300] | 0.351 | 0.508 [0.419, 0.591] | 0.596 | 0.363 | 0.476 | 5.20 |
| Qwen2.5-1.5B zero-shot yes/no (matched twin) | synthetic dev threshold | 0.3918 | 0.608 [0.496, 0.711] | 0.272 [0.201, 0.348] | 0.376 | 0.488 [0.398, 0.571] | 0.541 | 0.363 | 0.310 | 3.52 |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 | real dev threshold | 0.0001292 | 0.646 [0.534, 0.754] | 0.293 [0.207, 0.386] | 0.403 | 0.520 [0.424, 0.609] | 0.577 | 0.420 | 0.429 | 3.38 |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 | synthetic dev threshold | 0.002756 | 0.492 [0.376, 0.607] | 0.448 [0.309, 0.586] | 0.469 | 0.483 [0.372, 0.584] | 0.487 | 0.420 | 0.238 | 1.32 |
| Llama-3.3-70B zero-shot | answers | — | 0.554 [0.436, 0.671] | 0.637 [0.505, 0.754] | 0.593 | 0.569 [0.456, 0.670] | 0.561 | — | 0.310 | 0.68 |
| gpt-oss-120B zero-shot | answers | — | 0.638 [0.533, 0.736] | 0.675 [0.561, 0.774] | 0.656 | 0.645 [0.546, 0.730] | 0.642 | — | 0.333 | 0.67 |
| Llama-3.3-70B, 2 real_dev notes as worked examples | answers | — | 0.646 [0.520, 0.769] | 0.316 [0.229, 0.411] | 0.424 | 0.534 [0.433, 0.627] | 0.585 | — | 0.429 | 3.03 |
| LoRA, with look-alikes (matched arm), seed ensemble | real dev threshold | 0.315 | 0.469 [0.357, 0.583] | 0.496 [0.351, 0.634] | 0.482 | 0.474 [0.363, 0.577] | 0.472 | 0.455 | 0.167 | 1.03 |
| LoRA, with look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.3125 | 0.469 [0.357, 0.583] | 0.484 [0.342, 0.619] | 0.477 | 0.472 [0.361, 0.574] | 0.471 | 0.455 | 0.167 | 1.08 |
| LoRA, without look-alikes (matched arm), seed ensemble | real dev threshold | 0.2342 | 0.723 [0.603, 0.843] | 0.323 [0.244, 0.410] | 0.447 | 0.580 [0.485, 0.667] | 0.643 | 0.415 | 0.595 | 3.28 |
| LoRA, without look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.5858 | 0.392 [0.276, 0.515] | 0.505 [0.374, 0.633] | 0.442 | 0.411 [0.296, 0.521] | 0.401 | 0.415 | 0.214 | 0.83 |
| BERT, with look-alikes (matched arm), seed ensemble | real dev threshold | 0.001969 | 0.531 [0.414, 0.643] | 0.354 [0.237, 0.489] | 0.425 | 0.483 [0.369, 0.583] | 0.505 | 0.419 | 0.262 | 2.10 |
| BERT, with look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.004271 | 0.508 [0.402, 0.615] | 0.369 [0.250, 0.503] | 0.427 | 0.472 [0.370, 0.566] | 0.489 | 0.419 | 0.238 | 1.88 |
| BERT, without look-alikes (matched arm), seed ensemble | real dev threshold | 0.0002869 | 0.654 [0.543, 0.758] | 0.276 [0.193, 0.374] | 0.388 | 0.513 [0.412, 0.601] | 0.575 | 0.347 | 0.405 | 3.72 |
| BERT, without look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.9913 | 0.262 [0.164, 0.368] | 0.447 [0.293, 0.605] | 0.330 | 0.285 [0.183, 0.391] | 0.273 | 0.347 | 0.119 | 0.70 |
| BERT-T1 (label smoothing 0.1), seed ensemble | real dev threshold | 0.3381 | 0.600 [0.472, 0.728] | 0.315 [0.221, 0.415] | 0.413 | 0.508 [0.397, 0.605] | 0.550 | 0.422 | 0.405 | 2.83 |
| BERT-T1 (label smoothing 0.1), seed ensemble | synthetic dev threshold | 0.3666 | 0.508 [0.377, 0.633] | 0.426 [0.289, 0.563] | 0.463 | 0.489 [0.367, 0.599] | 0.498 | 0.422 | 0.286 | 1.48 |
| BERT-T2 (loss weight 3 on in-hospital look-alikes), seed ensemble | real dev threshold | 0.000352 | 0.562 [0.444, 0.681] | 0.354 [0.247, 0.476] | 0.435 | 0.503 [0.396, 0.600] | 0.531 | 0.414 | 0.310 | 2.22 |
| BERT-T2 (loss weight 3 on in-hospital look-alikes), seed ensemble | synthetic dev threshold | 0.0008674 | 0.508 [0.396, 0.619] | 0.386 [0.263, 0.522] | 0.439 | 0.478 [0.370, 0.576] | 0.492 | 0.414 | 0.238 | 1.75 |
| LoRA-T1 (2 epochs), seed ensemble | real dev threshold | 0.3544 | 0.523 [0.396, 0.640] | 0.466 [0.337, 0.593] | 0.493 | 0.511 [0.390, 0.614] | 0.517 | 0.488 | 0.262 | 1.30 |
| LoRA-T1 (2 epochs), seed ensemble | synthetic dev threshold | 0.5132 | 0.362 [0.235, 0.482] | 0.547 [0.376, 0.702] | 0.435 | 0.388 [0.260, 0.498] | 0.374 | 0.488 | 0.143 | 0.65 |
| LoRA-T2 (3x oversampled in-hospital look-alikes), seed ensemble | real dev threshold | 0.05381 | 0.769 [0.661, 0.866] | 0.287 [0.210, 0.376] | 0.418 | 0.576 [0.480, 0.665] | 0.659 | 0.481 | 0.619 | 4.13 |
| LoRA-T2 (3x oversampled in-hospital look-alikes), seed ensemble | synthetic dev threshold | 0.5727 | 0.354 [0.240, 0.468] | 0.484 [0.333, 0.628] | 0.409 | 0.374 [0.257, 0.479] | 0.364 | 0.481 | 0.190 | 0.82 |
| BERT + real_dev notes (S), 2-fold cross-fit | real dev threshold | folds 0.000131, 0.000585 | 0.708 [0.592, 0.816] | 0.285 [0.205, 0.377] | 0.406 | 0.546 [0.441, 0.635] | 0.616 | 0.453 | 0.524 | 3.85 |
| BERT + real_dev notes (S), 2-fold cross-fit | synthetic dev threshold | 0.01159 | 0.538 [0.415, 0.660] | 0.398 [0.271, 0.542] | 0.458 | 0.503 [0.385, 0.609] | 0.520 | 0.453 | 0.286 | 1.77 |
| LoRA + real_dev notes (S), 2-fold cross-fit | real dev threshold | folds 0.314, 0.27 | 0.638 [0.517, 0.748] | 0.409 [0.292, 0.532] | 0.498 | 0.574 [0.455, 0.673] | 0.605 | 0.524 | 0.381 | 2.00 |
| LoRA + real_dev notes (S), 2-fold cross-fit | synthetic dev threshold | 0.4678 | 0.346 [0.238, 0.453] | 0.652 [0.507, 0.783] | 0.452 | 0.382 [0.268, 0.487] | 0.363 | 0.524 | 0.143 | 0.40 |
| BERT R0 (full training set = v1 seeds) | real dev threshold | 0.0001292 | 0.646 [0.534, 0.754] | 0.293 [0.207, 0.386] | 0.403 | 0.520 [0.424, 0.609] | 0.577 | 0.420 | 0.429 | 3.38 |
| BERT R0 (full training set = v1 seeds) | synthetic dev threshold | 0.002756 | 0.492 [0.376, 0.607] | 0.448 [0.309, 0.586] | 0.469 | 0.483 [0.372, 0.584] | 0.487 | 0.420 | 0.238 | 1.32 |
| BERT R1 (without the A1-relabelled positives) | real dev threshold | 0.007767 | 0.569 [0.443, 0.694] | 0.387 [0.267, 0.522] | 0.461 | 0.520 [0.406, 0.626] | 0.544 | 0.418 | 0.381 | 1.95 |
| BERT R1 (without the A1-relabelled positives) | synthetic dev threshold | 0.003761 | 0.585 [0.450, 0.720] | 0.355 [0.237, 0.489] | 0.442 | 0.518 [0.394, 0.629] | 0.549 | 0.418 | 0.429 | 2.30 |
| BERT R2 (without random positives) | real dev threshold | 0.0002236 | 0.592 [0.467, 0.715] | 0.333 [0.234, 0.445] | 0.427 | 0.513 [0.402, 0.612] | 0.550 | 0.416 | 0.381 | 2.57 |
| BERT R2 (without random positives) | synthetic dev threshold | 0.0006674 | 0.546 [0.432, 0.662] | 0.401 [0.280, 0.528] | 0.463 | 0.509 [0.405, 0.610] | 0.527 | 0.416 | 0.286 | 1.77 |
| LoRA R0 (full training set = v1 adapters, float32 scores) | real dev threshold | 0.05891 | 0.708 [0.609, 0.802] | 0.331 [0.242, 0.430] | 0.451 | 0.576 [0.480, 0.662] | 0.635 | 0.528 | 0.452 | 3.10 |
| LoRA R0 (full training set = v1 adapters, float32 scores) | synthetic dev threshold | 0.3778 | 0.454 [0.338, 0.562] | 0.504 [0.368, 0.637] | 0.478 | 0.463 [0.354, 0.560] | 0.458 | 0.528 | 0.190 | 0.97 |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble | real dev threshold | 0.0007314 | 0.669 [0.556, 0.786] | 0.325 [0.232, 0.425] | 0.437 | 0.552 [0.451, 0.639] | 0.605 | 0.427 | 0.476 | 3.02 |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble | synthetic dev threshold | 0.002722 | 0.546 [0.422, 0.677] | 0.420 [0.300, 0.547] | 0.475 | 0.515 [0.402, 0.619] | 0.530 | 0.427 | 0.381 | 1.63 |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble | real dev threshold | 0.2742 | 0.500 [0.362, 0.629] | 0.485 [0.346, 0.611] | 0.492 | 0.497 [0.370, 0.607] | 0.498 | 0.525 | 0.238 | 1.15 |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble | synthetic dev threshold | 0.3711 | 0.400 [0.270, 0.525] | 0.578 [0.412, 0.732] | 0.473 | 0.426 [0.295, 0.542] | 0.413 | 0.525 | 0.143 | 0.63 |
| BERT v1, seed 13 | real dev threshold | 0.0001208 | 0.638 [0.524, 0.752] | 0.251 [0.177, 0.332] | 0.360 | 0.488 [0.391, 0.571] | 0.553 | 0.422 | 0.429 | 4.13 |
| BERT v1, seed 13 | synthetic dev threshold | 0.0005509 | 0.538 [0.420, 0.651] | 0.368 [0.258, 0.488] | 0.438 | 0.493 [0.382, 0.589] | 0.515 | 0.422 | 0.286 | 2.00 |
| BERT v1, seed 14 | real dev threshold | 6.225e-05 | 0.615 [0.493, 0.730] | 0.285 [0.201, 0.376] | 0.389 | 0.499 [0.395, 0.591] | 0.551 | 0.396 | 0.357 | 3.35 |
| BERT v1, seed 14 | synthetic dev threshold | 0.0006456 | 0.515 [0.403, 0.628] | 0.438 [0.314, 0.565] | 0.473 | 0.498 [0.390, 0.599] | 0.506 | 0.396 | 0.262 | 1.43 |
| BERT v1, seed 15 | real dev threshold | 9.589e-05 | 0.692 [0.581, 0.793] | 0.332 [0.239, 0.434] | 0.449 | 0.569 [0.467, 0.655] | 0.625 | 0.395 | 0.452 | 3.02 |
| BERT v1, seed 15 | synthetic dev threshold | 0.0006788 | 0.500 [0.389, 0.606] | 0.414 [0.287, 0.547] | 0.453 | 0.480 [0.376, 0.573] | 0.490 | 0.395 | 0.190 | 1.53 |
| LoRA v1, seed 13 (float32 scores) | real dev threshold | 0.02533 | 0.815 [0.725, 0.897] | 0.343 [0.256, 0.438] | 0.483 | 0.639 [0.550, 0.713] | 0.717 | 0.494 | 0.643 | 3.38 |
| LoRA v1, seed 13 (float32 scores) | synthetic dev threshold | 0.7308 | 0.400 [0.299, 0.507] | 0.553 [0.412, 0.686] | 0.464 | 0.423 [0.324, 0.526] | 0.411 | 0.494 | 0.190 | 0.70 |
| LoRA v1, seed 14 (float32 scores) | real dev threshold | 0.02566 | 0.762 [0.669, 0.845] | 0.277 [0.198, 0.368] | 0.407 | 0.564 [0.469, 0.652] | 0.648 | 0.474 | 0.500 | 4.30 |
| LoRA v1, seed 14 (float32 scores) | synthetic dev threshold | 0.5403 | 0.431 [0.317, 0.548] | 0.479 [0.355, 0.602] | 0.453 | 0.440 [0.332, 0.540] | 0.435 | 0.474 | 0.143 | 1.02 |
| LoRA v1, seed 15 (float32 scores) | real dev threshold | 0.006207 | 0.654 [0.528, 0.777] | 0.322 [0.238, 0.411] | 0.431 | 0.542 [0.438, 0.635] | 0.593 | 0.484 | 0.452 | 2.98 |
| LoRA v1, seed 15 (float32 scores) | synthetic dev threshold | 0.08739 | 0.385 [0.264, 0.505] | 0.562 [0.416, 0.695] | 0.457 | 0.411 [0.289, 0.522] | 0.397 | 0.484 | 0.190 | 0.65 |
| BERT, final variant (= bert_T1) | real dev threshold | 0.3381 | 0.600 [0.472, 0.728] | 0.315 [0.221, 0.415] | 0.413 | 0.508 [0.397, 0.605] | 0.550 | 0.422 | 0.405 | 2.83 |
| BERT, final variant (= bert_T1) | synthetic dev threshold | 0.3666 | 0.508 [0.377, 0.633] | 0.426 [0.289, 0.563] | 0.463 | 0.489 [0.367, 0.599] | 0.498 | 0.422 | 0.286 | 1.48 |
| LoRA, final variant (= lora) | real dev threshold | 0.05891 | 0.708 [0.609, 0.802] | 0.331 [0.242, 0.430] | 0.451 | 0.576 [0.480, 0.662] | 0.635 | 0.528 | 0.452 | 3.10 |
| LoRA, final variant (= lora) | synthetic dev threshold | 0.3778 | 0.454 [0.338, 0.562] | 0.504 [0.368, 0.637] | 0.478 | 0.463 [0.354, 0.560] | 0.458 | 0.528 | 0.190 | 0.97 |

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
| LoRA, with look-alikes (matched arm), seed ensemble | real dev threshold | 0.315 | 0.615 [0.368, 0.793] | 0.471 [0.206, 0.746] | 0.533 | 0.580 [0.336, 0.760] | 0.597 | 0.429 | 0.308 | 1.35 |
| LoRA, with look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.3125 | 0.615 [0.368, 0.793] | 0.471 [0.206, 0.746] | 0.533 | 0.580 [0.336, 0.760] | 0.597 | 0.429 | 0.308 | 1.35 |
| LoRA, without look-alikes (matched arm), seed ensemble | real dev threshold | 0.2342 | 0.795 [0.650, 0.900] | 0.295 [0.147, 0.468] | 0.431 | 0.594 [0.407, 0.719] | 0.680 | 0.504 | 0.462 | 3.70 |
| LoRA, without look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.5858 | 0.462 [0.143, 0.680] | 0.474 [0.143, 0.750] | 0.468 | 0.464 [0.146, 0.663] | 0.463 | 0.504 | 0.154 | 1.00 |
| BERT, with look-alikes (matched arm), seed ensemble | real dev threshold | 0.001969 | 0.718 [0.500, 0.875] | 0.452 [0.233, 0.631] | 0.554 | 0.642 [0.414, 0.779] | 0.678 | 0.420 | 0.538 | 1.70 |
| BERT, with look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.004271 | 0.564 [0.294, 0.750] | 0.415 [0.175, 0.607] | 0.478 | 0.526 [0.267, 0.692] | 0.545 | 0.420 | 0.308 | 1.55 |
| BERT, without look-alikes (matched arm), seed ensemble | real dev threshold | 0.0002869 | 0.795 [0.643, 0.929] | 0.304 [0.153, 0.475] | 0.440 | 0.601 [0.412, 0.741] | 0.684 | 0.370 | 0.615 | 3.55 |
| BERT, without look-alikes (matched arm), seed ensemble | synthetic dev threshold | 0.9913 | 0.333 [0.182, 0.469] | 0.500 [0.231, 0.810] | 0.400 | 0.357 [0.200, 0.478] | 0.345 | 0.370 | 0.154 | 0.65 |
| BERT-T1 (label smoothing 0.1), seed ensemble | real dev threshold | 0.3381 | 0.744 [0.500, 0.909] | 0.349 [0.157, 0.550] | 0.475 | 0.607 [0.366, 0.764] | 0.668 | 0.444 | 0.538 | 2.70 |
| BERT-T1 (label smoothing 0.1), seed ensemble | synthetic dev threshold | 0.3666 | 0.564 [0.294, 0.750] | 0.440 [0.187, 0.625] | 0.494 | 0.534 [0.269, 0.702] | 0.549 | 0.444 | 0.308 | 1.40 |
| BERT-T2 (loss weight 3 on in-hospital look-alikes), seed ensemble | real dev threshold | 0.000352 | 0.744 [0.543, 0.894] | 0.439 [0.237, 0.608] | 0.552 | 0.653 [0.444, 0.781] | 0.695 | 0.426 | 0.538 | 1.85 |
| BERT-T2 (loss weight 3 on in-hospital look-alikes), seed ensemble | synthetic dev threshold | 0.0008674 | 0.590 [0.324, 0.815] | 0.442 [0.212, 0.629] | 0.505 | 0.553 [0.298, 0.732] | 0.571 | 0.426 | 0.462 | 1.45 |
| LoRA-T1 (2 epochs), seed ensemble | real dev threshold | 0.3544 | 0.667 [0.421, 0.830] | 0.456 [0.222, 0.736] | 0.542 | 0.610 [0.376, 0.762] | 0.637 | 0.499 | 0.385 | 1.55 |
| LoRA-T1 (2 epochs), seed ensemble | synthetic dev threshold | 0.5132 | 0.436 [0.214, 0.600] | 0.459 [0.169, 0.808] | 0.447 | 0.440 [0.208, 0.606] | 0.438 | 0.499 | 0.231 | 1.00 |
| LoRA-T2 (3x oversampled in-hospital look-alikes), seed ensemble | real dev threshold | 0.05381 | 0.897 [0.780, 0.972] | 0.292 [0.154, 0.436] | 0.440 | 0.634 [0.440, 0.754] | 0.743 | 0.470 | 0.692 | 4.25 |
| LoRA-T2 (3x oversampled in-hospital look-alikes), seed ensemble | synthetic dev threshold | 0.5727 | 0.436 [0.217, 0.613] | 0.531 [0.207, 0.852] | 0.479 | 0.452 [0.224, 0.628] | 0.444 | 0.470 | 0.154 | 0.75 |
| BERT + real_dev notes (S), 2-fold cross-fit | real dev threshold | folds 0.000131, 0.000585 | 0.846 [0.667, 0.944] | 0.344 [0.172, 0.518] | 0.489 | 0.655 [0.430, 0.785] | 0.738 | 0.465 | 0.538 | 3.15 |
| BERT + real_dev notes (S), 2-fold cross-fit | synthetic dev threshold | 0.01159 | 0.564 [0.348, 0.714] | 0.449 [0.211, 0.638] | 0.500 | 0.537 [0.312, 0.683] | 0.550 | 0.465 | 0.308 | 1.35 |
| LoRA + real_dev notes (S), 2-fold cross-fit | real dev threshold | folds 0.314, 0.27 | 0.769 [0.567, 0.896] | 0.469 [0.236, 0.675] | 0.583 | 0.682 [0.455, 0.818] | 0.723 | 0.576 | 0.462 | 1.70 |
| LoRA + real_dev notes (S), 2-fold cross-fit | synthetic dev threshold | 0.4678 | 0.462 [0.255, 0.619] | 0.643 [0.296, 0.929] | 0.537 | 0.489 [0.269, 0.645] | 0.475 | 0.576 | 0.231 | 0.50 |
| BERT R0 (full training set = v1 seeds) | real dev threshold | 0.0001292 | 0.795 [0.667, 0.912] | 0.360 [0.194, 0.537] | 0.496 | 0.640 [0.474, 0.754] | 0.709 | 0.430 | 0.538 | 2.75 |
| BERT R0 (full training set = v1 seeds) | synthetic dev threshold | 0.002756 | 0.564 [0.294, 0.750] | 0.468 [0.205, 0.672] | 0.512 | 0.542 [0.278, 0.710] | 0.553 | 0.430 | 0.308 | 1.25 |
| BERT R1 (without the A1-relabelled positives) | real dev threshold | 0.007767 | 0.744 [0.553, 0.895] | 0.492 [0.274, 0.681] | 0.592 | 0.674 [0.486, 0.802] | 0.707 | 0.438 | 0.538 | 1.50 |
| BERT R1 (without the A1-relabelled positives) | synthetic dev threshold | 0.003761 | 0.744 [0.553, 0.895] | 0.453 [0.256, 0.633] | 0.563 | 0.659 [0.470, 0.779] | 0.699 | 0.438 | 0.538 | 1.75 |
| BERT R2 (without random positives) | real dev threshold | 0.0002236 | 0.744 [0.517, 0.889] | 0.446 [0.228, 0.611] | 0.558 | 0.656 [0.424, 0.785] | 0.697 | 0.433 | 0.462 | 1.80 |
| BERT R2 (without random positives) | synthetic dev threshold | 0.0006674 | 0.641 [0.396, 0.808] | 0.439 [0.211, 0.617] | 0.521 | 0.587 [0.348, 0.731] | 0.613 | 0.433 | 0.385 | 1.60 |
| LoRA R0 (full training set = v1 adapters, float32 scores) | real dev threshold | 0.05891 | 0.795 [0.674, 0.889] | 0.341 [0.189, 0.494] | 0.477 | 0.628 [0.463, 0.730] | 0.701 | 0.543 | 0.462 | 3.00 |
| LoRA R0 (full training set = v1 adapters, float32 scores) | synthetic dev threshold | 0.3778 | 0.538 [0.304, 0.722] | 0.488 [0.231, 0.743] | 0.512 | 0.528 [0.294, 0.686] | 0.533 | 0.543 | 0.231 | 1.10 |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble | real dev threshold | 0.0007314 | 0.846 [0.744, 0.947] | 0.393 [0.236, 0.538] | 0.537 | 0.688 [0.543, 0.782] | 0.759 | 0.527 | 0.615 | 2.55 |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble | synthetic dev threshold | 0.002722 | 0.615 [0.375, 0.771] | 0.511 [0.237, 0.722] | 0.558 | 0.591 [0.354, 0.730] | 0.603 | 0.527 | 0.308 | 1.15 |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble | real dev threshold | 0.2742 | 0.692 [0.461, 0.850] | 0.500 [0.261, 0.700] | 0.581 | 0.643 [0.419, 0.783] | 0.667 | 0.567 | 0.385 | 1.35 |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble | synthetic dev threshold | 0.3711 | 0.641 [0.391, 0.808] | 0.610 [0.296, 0.881] | 0.625 | 0.635 [0.387, 0.797] | 0.638 | 0.567 | 0.308 | 0.80 |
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
| LoRA, final variant (= lora) − Llama-3.3-70B zero-shot | 0.576 | 0.569 | +0.008 [-0.092, +0.108] | — | no significant difference |
| BERT, final variant (= bert_T1) − Bio_ClinicalBERT (v1), seed ensemble 13-15 | 0.508 | 0.520 | -0.013 [-0.056, +0.027] | +0.002 [-0.031, +0.030] | no significant difference |
| BERT, final variant (= bert_T1) − Llama-3.3-70B zero-shot | 0.508 | 0.569 | -0.061 [-0.160, +0.034] | — | no significant difference |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 − gpt-oss-120B zero-shot | 0.520 | 0.645 | -0.125 [-0.208, -0.039] | — | b better |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − gpt-oss-120B zero-shot | 0.576 | 0.645 | -0.069 [-0.158, +0.022] | — | no significant difference |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Llama-3.3-70B zero-shot | 0.576 | 0.569 | +0.008 [-0.092, +0.108] | — | no significant difference |
| Llama-3.3-70B, 2 real_dev notes as worked examples − Llama-3.3-70B zero-shot | 0.534 | 0.569 | -0.034 [-0.122, +0.055] | — | no significant difference |
| Bio_ClinicalBERT (v1), seed ensemble 13-15 − Llama-3.3-70B, 2 real_dev notes as worked examples | 0.520 | 0.534 | -0.014 [-0.102, +0.075] | — | no significant difference |
| Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 − Llama-3.3-70B, 2 real_dev notes as worked examples | 0.576 | 0.534 | +0.042 [-0.035, +0.125] | — | no significant difference |
| BERT + real_dev notes (S), 2-fold cross-fit − Bio_ClinicalBERT (v1), seed ensemble 13-15 | 0.546 | 0.520 | +0.025 [-0.019, +0.079] | +0.033 [-0.007, +0.078] | no significant difference |
| LoRA + real_dev notes (S), 2-fold cross-fit − Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | 0.574 | 0.576 | -0.002 [-0.066, +0.059] | -0.003 [-0.061, +0.053] | no significant difference |
| BERT + real_dev notes (S), 2-fold cross-fit − Llama-3.3-70B zero-shot | 0.546 | 0.569 | -0.023 [-0.132, +0.078] | — | no significant difference |
| LoRA + real_dev notes (S), 2-fold cross-fit − Llama-3.3-70B zero-shot | 0.574 | 0.569 | +0.005 [-0.087, +0.091] | — | no significant difference |
| BERT R1 (without the A1-relabelled positives) − BERT R2 (without random positives) | 0.520 | 0.513 | +0.008 [-0.032, +0.050] | +0.003 [-0.034, +0.048] | no significant difference |
| BERT R1 (without the A1-relabelled positives) − BERT R0 (full training set = v1 seeds) | 0.520 | 0.520 | -0.000 [-0.054, +0.052] | -0.002 [-0.047, +0.052] | no significant difference |
| lora_R1 − lora_R2 | | | | | not available |
| lora_R1 − lora_R0 | | | | | not available |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble − Bio_ClinicalBERT (v1), seed ensemble 13-15 | 0.552 | 0.520 | +0.032 [-0.012, +0.076] | +0.007 [-0.051, +0.067] | no significant difference |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble − Llama-3.3-70B zero-shot | 0.552 | 0.569 | -0.017 [-0.114, +0.074] | — | no significant difference |
| BERT + Llama-labelled unlabelled real consults (D), seed ensemble − BERT + real_dev notes (S), 2-fold cross-fit | 0.552 | 0.546 | +0.006 [-0.042, +0.057] | -0.026 [-0.071, +0.023] | no significant difference |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble − Qwen2.5-1.5B + LoRA (v1), seed ensemble 13-15 | 0.497 | 0.576 | -0.079 [-0.165, -0.000] | -0.002 [-0.058, +0.055] | b better |
| LoRA + Llama-labelled unlabelled real consults (D), seed ensemble − Llama-3.3-70B zero-shot | 0.497 | 0.569 | -0.072 [-0.171, +0.024] | — | no significant difference |

## Sensitivity analyses of the primaries (never change the primary decision)

| Analysis | Variant | Primary | n (critical) | Δ (metric) | 95% | 98.33% | Decision at 98.33% |
|---|---|---|---|---|---|---|---|
| labels:silver | thresholds_rechosen | P1 | 3336 (115) | +0.085 (f2) | [+0.017, +0.157] | [+0.005, +0.175] | a better |
| labels:silver | thresholds_rechosen | P2 | 3336 (115) | -0.116 (f2) | [-0.202, -0.036] | [-0.230, -0.020] | b better |
| labels:silver | thresholds_rechosen | P3 | 3336 (115) | -0.075 (f2) | [-0.154, +0.002] | [-0.168, +0.015] | no significant difference |
| labels:silver | thresholds_fixed | P1 | 3336 (115) | +0.081 (f2) | [+0.013, +0.152] | [-0.005, +0.170] | no significant difference |
| labels:silver | thresholds_fixed | P2 | 3336 (115) | -0.116 (f2) | [-0.202, -0.036] | [-0.230, -0.020] | b better |
| labels:silver | thresholds_fixed | P3 | 3336 (115) | -0.075 (f2) | [-0.154, +0.002] | [-0.168, +0.015] | no significant difference |
| labels:panel_r0maj | thresholds_rechosen | P1 | 3336 (129) | +0.067 (f2) | [-0.000, +0.140] | [-0.014, +0.159] | no significant difference |
| labels:panel_r0maj | thresholds_rechosen | P2 | 3336 (129) | -0.062 (f2) | [-0.154, +0.027] | [-0.174, +0.045] | no significant difference |
| labels:panel_r0maj | thresholds_rechosen | P3 | 3336 (129) | -0.108 (f2) | [-0.188, -0.034] | [-0.207, -0.019] | b better |
| labels:panel_r0maj | thresholds_fixed | P1 | 3336 (129) | +0.063 (f2) | [-0.003, +0.137] | [-0.017, +0.159] | no significant difference |
| labels:panel_r0maj | thresholds_fixed | P2 | 3336 (129) | -0.062 (f2) | [-0.154, +0.027] | [-0.174, +0.045] | no significant difference |
| labels:panel_r0maj | thresholds_fixed | P3 | 3336 (129) | -0.108 (f2) | [-0.188, -0.034] | [-0.207, -0.019] | b better |
| unanimous_r0 | main_thresholds | P1 | 3187 (120) | +0.056 (f2) | [-0.014, +0.129] | [-0.027, +0.145] | no significant difference |
| unanimous_r0 | main_thresholds | P2 | 3187 (120) | -0.083 (f2) | [-0.174, +0.000] | [-0.190, +0.012] | no significant difference |
| unanimous_r0 | main_thresholds | P3 | 3187 (120) | -0.101 (f2) | [-0.188, -0.021] | [-0.204, -0.007] | b better |
| d25:without_a1_decided | main_thresholds | P1 | 3317 (115) | +0.092 (f2) | [+0.033, +0.153] | [+0.023, +0.167] | a better |
| d25:without_a1_decided | main_thresholds | P2 | 3317 (115) | -0.093 (f2) | [-0.193, +0.010] | [-0.212, +0.029] | no significant difference |
| d25:without_a1_decided | main_thresholds | P3 | 3317 (115) | -0.082 (f2) | [-0.165, -0.001] | [-0.185, +0.015] | no significant difference |
| d25:both_annotators_critical | main_thresholds | P1 | 92 (92) | +0.011 (recall) | [-0.087, +0.118] | [-0.103, +0.139] | no significant difference |
| d25:both_annotators_critical | main_thresholds | P2 | 92 (92) | +0.011 (recall) | [-0.108, +0.132] | [-0.135, +0.159] | no significant difference |
| d25:both_annotators_critical | main_thresholds | P3 | 92 (92) | -0.261 (recall) | [-0.361, -0.165] | [-0.391, -0.144] | b better |
| d25:adjudication_decided_positives | main_thresholds | P1 | 38 (38) | -0.079 (recall) | [-0.255, +0.103] | [-0.293, +0.140] | no significant difference |
| d25:adjudication_decided_positives | main_thresholds | P2 | 38 (38) | +0.289 (recall) | [+0.128, +0.471] | [+0.094, +0.518] | a better |
| d25:adjudication_decided_positives | main_thresholds | P3 | 38 (38) | -0.237 (recall) | [-0.438, -0.062] | [-0.483, -0.024] | b better |
| d25:screened_yes_notes | main_thresholds | P1 | 2325 (90) | +0.045 (f2) | [-0.032, +0.123] | [-0.049, +0.138] | no significant difference |
| d25:screened_yes_notes | main_thresholds | P2 | 2325 (90) | -0.075 (f2) | [-0.199, +0.036] | [-0.222, +0.058] | no significant difference |
| d25:screened_yes_notes | main_thresholds | P3 | 2325 (90) | -0.058 (f2) | [-0.150, +0.030] | [-0.170, +0.044] | no significant difference |
| d25:without_uncertain | main_thresholds | P1 | 3319 (115) | +0.069 (f2) | [+0.001, +0.143] | [-0.013, +0.160] | no significant difference |
| d25:without_uncertain | main_thresholds | P2 | 3319 (115) | -0.058 (f2) | [-0.159, +0.041] | [-0.179, +0.062] | no significant difference |
| d25:without_uncertain | main_thresholds | P3 | 3319 (115) | -0.072 (f2) | [-0.156, +0.004] | [-0.174, +0.018] | no significant difference |

## Reference labels vs silver

| Split | n | binary agreement | κ binary | six-way agreement | κ six-way | CRITICAL ref / silver |
|---|---|---|---|---|---|---|
| real_dev | 1256 | 0.998 | 0.959 | 0.977 | 0.955 | 39 / 36 |
| real_test | 3336 | 0.994 | 0.920 | 0.975 | 0.955 | 130 / 115 |

## Notes

* The registered final analysis: thresholds and the primary-3 model choice on the real_dev reference labels (panel_dev), every comparison on the 60 real_test notes with the panel labels (5-judge AI panel).
* real_dev metrics of thresholded systems are in-sample (their thresholds were chosen on those notes).
* This is the second, disclosed use of the 60 real_test notes (final_analysis_amendment_1.test_set).
* Primary decisions use the 98.33% (Bonferroni, 3 primaries) note-level paired bootstrap interval of the F2 difference; an interval that includes 0 means no significant difference was detected, not equivalence. Everything else is exploratory (95%).

## Warnings

* system lora_R1 unavailable: prediction folder(s) not found: ['lora_R1_s13@realdev', 'lora_R1_s14@realdev', 'lora_R1_s15@realdev']
* system lora_R2 unavailable: prediction folder(s) not found: ['lora_R2_s13@realdev', 'lora_R2_s14@realdev', 'lora_R2_s15@realdev']
