# Results tables (generated)

| System | Split | Recall | 95% CI | Precision | F1 | Notes fully captured | FP / note |
|---|---|---|---|---|---|---|---|
| Rule R1: plan section | test_id | 0.864 | 0.84–0.90 | 0.402 | 0.549 | 0.68 | 4.24 |
| Rule R1: plan section | test_ood_generator | 0.845 | 0.80–0.89 | 0.332 | 0.477 | 0.63 | 5.86 |
| Rule R1: plan section | test_ood_specialty | 0.861 | 0.82–0.90 | 0.440 | 0.583 | 0.65 | 3.73 |
| Rule R1: plan section | real_test | 0.817 | 0.71–0.92 | 0.209 | 0.333 | 0.74 | 5.93 |
| Rule R2: section + cues | real_test | 0.661 | 0.55–0.78 | 0.214 | 0.323 | 0.50 | 4.65 |
| TF-IDF + LR (synthetic train) | real_test | 0.609 | 0.50–0.72 | 0.264 | 0.368 | 0.37 | 3.25 |
| TF-IDF + LR, no look-alikes | real_test | 0.661 | 0.56–0.77 | 0.258 | 0.371 | 0.47 | 3.65 |
| Bio_ClinicalBERT (synthetic train) | real_test | 0.635 | 0.51–0.76 | 0.221 | 0.327 | 0.39 | 4.30 |
| Bio_ClinicalBERT, no look-alikes | real_test | 0.704 | 0.59–0.82 | 0.291 | 0.412 | 0.50 | 3.28 |
| Llama-3.3-70B zero-shot | test_id | 0.881 | 0.85–0.91 | 0.939 | 0.909 | 0.62 | 0.18 |
| Llama-3.3-70B zero-shot | test_ood_generator | 0.866 | 0.83–0.90 | 0.933 | 0.898 | 0.55 | 0.22 |
| Llama-3.3-70B zero-shot | test_ood_specialty | 0.816 | 0.77–0.86 | 0.945 | 0.876 | 0.50 | 0.17 |
| Llama-3.3-70B zero-shot | real_test | 0.609 | 0.49–0.73 | 0.619 | 0.614 | 0.37 | 0.72 |
| Llama-3.3-70B few-shot | test_id | 0.855 | 0.82–0.89 | 0.907 | 0.880 | 0.58 | 0.28 |
| Llama-3.3-70B few-shot | test_ood_generator | 0.847 | 0.80–0.89 | 0.941 | 0.892 | 0.57 | 0.18 |
| Llama-3.3-70B few-shot | test_ood_specialty | 0.769 | 0.71–0.82 | 0.926 | 0.840 | 0.43 | 0.22 |
| Llama-3.3-70B few-shot | real_test | 0.670 | 0.55–0.78 | 0.487 | 0.564 | 0.50 | 1.35 |
| gpt-oss-120B zero-shot | real_test | 0.678 | 0.57–0.78 | 0.634 | 0.655 | 0.39 | 0.75 |
| Llama-3.3-70B zero-shot + labelling rules | real_test | 0.583 | 0.46–0.70 | 0.615 | 0.598 | 0.37 | 0.70 |
| Qwen2.5-1.5B zero-shot (JSON prompt) | test_id | 0.686 | 0.65–0.72 | 0.415 | 0.517 | 0.34 | 3.19 |
| Qwen2.5-1.5B zero-shot (JSON prompt) | test_ood_generator | 0.718 | 0.66–0.77 | 0.409 | 0.521 | 0.44 | 3.58 |
| Qwen2.5-1.5B zero-shot (JSON prompt) | test_ood_specialty | 0.715 | 0.67–0.76 | 0.476 | 0.572 | 0.38 | 2.68 |
| Qwen2.5-1.5B zero-shot (JSON prompt) | real_test | 0.530 | 0.38–0.70 | 0.103 | 0.173 | 0.47 | 8.85 |
| Qwen2.5-1.5B few-shot (JSON prompt) | test_id | 0.347 | 0.29–0.40 | 0.473 | 0.400 | 0.18 | 1.27 |
| Qwen2.5-1.5B few-shot (JSON prompt) | test_ood_generator | 0.361 | 0.29–0.43 | 0.418 | 0.387 | 0.15 | 1.74 |
| Qwen2.5-1.5B few-shot (JSON prompt) | test_ood_specialty | 0.451 | 0.39–0.51 | 0.493 | 0.471 | 0.17 | 1.58 |
| Qwen2.5-1.5B few-shot (JSON prompt) | real_test | 0.139 | 0.06–0.25 | 0.099 | 0.116 | 0.11 | 2.43 |
| Qwen2.5-1.5B zero-shot (yes/no) | real_test | 0.774 | 0.66–0.88 | 0.218 | 0.340 | 0.58 | 5.33 |
| Qwen2.5-1.5B + LoRA (synthetic train) | real_test | 0.852 | 0.77–0.93 | 0.320 | 0.466 | 0.68 | 3.47 |
