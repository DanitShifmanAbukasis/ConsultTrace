# AI judge panel — statistics of phase `syn`

952 statements of 30 notes; protocol `panel_v1`; built 2026-12-17T12:16:03+02:00 by `python -m consulttrace.panel.stats`. Text-free: statement ids and labels only. Definitions: docs/panel_protocol.md.

## Round 0 (independent, blind)

* Fleiss' κ over the five judges: **0.987** (6 labels), **0.998** (CRITICAL vs not).
* Unanimous: 937 statements (98.4%) on the 6-way label, 951 (99.9%) on CRITICAL vs not; 1 binary disputes.
* Mean pairwise Cohen's κ: 0.987 (6-way), 0.998 (binary).

| judge | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER | confidence high / medium / low |
|---|---|---|---|---|---|---|---|
| hospitalist | 105 | 153 | 29 | 42 | 34 | 589 | 827 / 121 / 4 |
| pcp | 106 | 153 | 29 | 38 | 36 | 590 | 831 / 116 / 5 |
| consultant | 106 | 156 | 29 | 41 | 34 | 586 | 824 / 118 / 10 |
| pharmacist | 106 | 155 | 28 | 40 | 36 | 587 | 825 / 122 / 5 |
| toc_nurse | 106 | 154 | 29 | 42 | 36 | 585 | 833 / 114 / 5 |

Pairwise Cohen's κ in round 0:

| judge A | judge B | agreement 6-way | κ 6-way | κ binary |
|---|---|---|---|---|
| hospitalist | pcp | 99.5% | 0.991 | 0.995 |
| hospitalist | consultant | 99.1% | 0.984 | 0.995 |
| hospitalist | pharmacist | 99.2% | 0.985 | 0.995 |
| hospitalist | toc_nurse | 99.2% | 0.985 | 0.995 |
| pcp | consultant | 99.2% | 0.985 | 1.000 |
| pcp | pharmacist | 99.5% | 0.991 | 1.000 |
| pcp | toc_nurse | 99.5% | 0.991 | 1.000 |
| consultant | pharmacist | 99.1% | 0.984 | 1.000 |
| consultant | toc_nurse | 98.8% | 0.980 | 1.000 |
| pharmacist | toc_nurse | 99.4% | 0.989 | 1.000 |

Each judge's round-0 label vs the panel's final label:

| judge | agreement 6-way | κ 6-way | agreement binary | κ binary |
|---|---|---|---|---|
| hospitalist | 99.3% | 0.987 | 99.9% | 0.995 |
| pcp | 99.6% | 0.993 | 100.0% | 1.000 |
| consultant | 99.2% | 0.985 | 100.0% | 1.000 |
| pharmacist | 99.7% | 0.995 | 100.0% | 1.000 |
| toc_nurse | 99.7% | 0.995 | 100.0% | 1.000 |

## Resolution

Disputed after round 0: 15; deliberation rounds run: 3.

| source | statements |
|---|---|
| panel:consensus_r1 | 13 |
| panel:consensus_r2 | 1 |
| panel:consensus_r3 | 1 |
| panel:unanimous_r0 | 937 |

Fallback after round 3: majority 0, majority with tie-break 0 (the precedence had to choose between equally frequent labels in 0).

## Deliberation

| round | disputed statements | answers | label changes |
|---|---|---|---|
| 1 | 15 | 75 | 24 |
| 2 | 2 | 10 | 4 |
| 3 | 1 | 5 | 1 |

Label changes per judge (all deliberation rounds):

| judge | answers | label changes | to the final label | subtype-only changes | from -> to |
|---|---|---|---|---|---|
| hospitalist | 18 | 7 | 7 | 0 | OTHER -> DONE_INPATIENT (2); DONE_INPATIENT -> CRITICAL (1); OTHER -> INPATIENT_PLAN (1); DONE_INPATIENT -> OTHER (1); DONE_INPATIENT -> INPATIENT_PLAN (1); OTHER -> HISTORY (1) |
| pcp | 18 | 4 | 4 | 0 | OTHER -> DONE_INPATIENT (3); OTHER -> HISTORY (1) |
| consultant | 18 | 10 | 9 | 0 | OTHER -> DONE_INPATIENT (3); HISTORY -> OTHER (3); DONE_INPATIENT -> HISTORY (1); OTHER -> INPATIENT_PLAN (1); DONE_INPATIENT -> INPATIENT_PLAN (1); DONE_INPATIENT -> OTHER (1) |
| pharmacist | 18 | 3 | 3 | 0 | OTHER -> DONE_INPATIENT (1); OTHER -> RULED_OUT (1); HISTORY -> OTHER (1) |
| toc_nurse | 18 | 5 | 4 | 0 | DONE_INPATIENT -> OTHER (2); HISTORY -> OTHER (1); OTHER -> HISTORY (1); OTHER -> DONE_INPATIENT (1) |

Final label differs from the round-0 majority label: **3** statements (round-0 minority view won: 3; a label no judge gave in round 0: 0; binary class changed: 0).

| statement | round-0 votes | round-0 majority | final | source | binary changed |
|---|---|---|---|---|---|
| syn-pulmonology-00081#36 | OTHER 3, DONE_INPATIENT 2 | OTHER | DONE_INPATIENT | panel:consensus_r1 | no |
| syn-hematology_oncology-00024#7 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |
| syn-pulmonology-00073#4 | OTHER 3, DONE_INPATIENT 2 | OTHER | DONE_INPATIENT | panel:consensus_r1 | no |

## Agreement with the dataset labels

Reference = dataset labels = labels by construction of the synthetic notes; CRITICAL recall and precision take the reference as the truth.

| labels | n | CRITICAL recall | precision | F1 | F2 | κ binary | κ 6-way | accuracy 6-way | CRITICAL ref / panel |
|---|---|---|---|---|---|---|---|---|---|
| panel final | 952 | 0.990 | 0.915 | 0.951 | 0.974 | 0.945 | 0.849 | 91.6% | 98 / 106 |
| round-0 majority | 952 | 0.990 | 0.915 | 0.951 | 0.974 | 0.945 | 0.851 | 91.7% | 98 / 106 |
| judge hospitalist (round 0) | 952 | 0.980 | 0.914 | 0.946 | 0.966 | 0.939 | 0.851 | 91.7% | 98 / 105 |
| judge pcp (round 0) | 952 | 0.990 | 0.915 | 0.951 | 0.974 | 0.945 | 0.849 | 91.6% | 98 / 106 |
| judge consultant (round 0) | 952 | 0.990 | 0.915 | 0.951 | 0.974 | 0.945 | 0.855 | 91.9% | 98 / 106 |
| judge pharmacist (round 0) | 952 | 0.990 | 0.915 | 0.951 | 0.974 | 0.945 | 0.844 | 91.3% | 98 / 106 |
| judge toc_nurse (round 0) | 952 | 0.990 | 0.915 | 0.951 | 0.974 | 0.945 | 0.855 | 91.9% | 98 / 106 |
| final, unanimous in round 0 | 937 | 0.990 | 0.914 | 0.950 | 0.974 | 0.945 | 0.863 | 92.4% | 97 / 105 |
| final, deliberated | 15 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.201 | 40.0% | 1 / 1 |
| round-0 majority, deliberated | 15 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.259 | 46.7% | 1 / 1 |
| final, share1_core | 476 | 0.980 | 0.875 | 0.925 | 0.957 | 0.915 | 0.845 | 91.2% | 50 / 56 |
| final, stratified_extra | 476 | 1.000 | 0.960 | 0.980 | 0.992 | 0.977 | 0.854 | 92.0% | 48 / 50 |

Confusion matrix, panel final (rows: dataset, columns: panel):

| dataset \ panel | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER |
|---|---|---|---|---|---|---|
| CRITICAL | 97 | 0 | 0 | 0 | 1 | 0 |
| HISTORY | 0 | 129 | 0 | 2 | 0 | 5 |
| RULED_OUT | 0 | 1 | 19 | 0 | 0 | 10 |
| DONE_INPATIENT | 0 | 0 | 1 | 27 | 3 | 1 |
| INPATIENT_PLAN | 2 | 0 | 0 | 0 | 30 | 0 |
| OTHER | 7 | 24 | 9 | 12 | 2 | 570 |

Subtype agreement where both say CRITICAL: 94 of 97 (96.9%).

Confusion matrix, round-0 majority (rows: dataset, columns: panel):

| dataset \ panel | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER |
|---|---|---|---|---|---|---|
| CRITICAL | 97 | 0 | 0 | 0 | 1 | 0 |
| HISTORY | 0 | 129 | 0 | 2 | 0 | 5 |
| RULED_OUT | 0 | 1 | 19 | 0 | 0 | 10 |
| DONE_INPATIENT | 0 | 0 | 1 | 26 | 3 | 2 |
| INPATIENT_PLAN | 2 | 0 | 0 | 0 | 30 | 0 |
| OTHER | 7 | 23 | 9 | 11 | 2 | 572 |

Subtype agreement where both say CRITICAL: 94 of 97 (96.9%).
