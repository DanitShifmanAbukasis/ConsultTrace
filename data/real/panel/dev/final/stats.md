# AI judge panel — statistics of phase `dev`

1,256 statements of 20 notes; protocol `panel_v1`; built 2026-12-17T13:12:19+02:00 by `python -m consulttrace.panel.stats`. Text-free: statement ids and labels only. Definitions: docs/panel_protocol.md.

## Round 0 (independent, blind)

* Fleiss' κ over the five judges: **0.979** (6 labels), **0.981** (CRITICAL vs not).
* Unanimous: 1,229 statements (97.9%) on the 6-way label, 1,253 (99.8%) on CRITICAL vs not; 3 binary disputes.
* Mean pairwise Cohen's κ: 0.979 (6-way), 0.981 (binary).

| judge | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER | confidence high / medium / low |
|---|---|---|---|---|---|---|---|
| hospitalist | 38 | 233 | 12 | 53 | 79 | 841 | 1035 / 201 / 20 |
| pcp | 39 | 234 | 12 | 54 | 74 | 843 | 1024 / 213 / 19 |
| consultant | 36 | 243 | 12 | 55 | 79 | 831 | 1033 / 204 / 19 |
| pharmacist | 37 | 236 | 9 | 55 | 77 | 842 | 1037 / 202 / 17 |
| toc_nurse | 37 | 238 | 11 | 55 | 79 | 836 | 1018 / 218 / 20 |

Pairwise Cohen's κ in round 0:

| judge A | judge B | agreement 6-way | κ 6-way | κ binary |
|---|---|---|---|---|
| hospitalist | pcp | 99.3% | 0.986 | 0.987 |
| hospitalist | consultant | 98.6% | 0.974 | 0.972 |
| hospitalist | pharmacist | 99.1% | 0.983 | 0.986 |
| hospitalist | toc_nurse | 99.1% | 0.983 | 0.986 |
| pcp | consultant | 98.6% | 0.972 | 0.959 |
| pcp | pharmacist | 99.2% | 0.984 | 0.973 |
| pcp | toc_nurse | 98.7% | 0.975 | 0.973 |
| consultant | pharmacist | 98.6% | 0.972 | 0.986 |
| consultant | toc_nurse | 98.8% | 0.977 | 0.986 |
| pharmacist | toc_nurse | 99.0% | 0.981 | 1.000 |

Each judge's round-0 label vs the panel's final label:

| judge | agreement 6-way | κ 6-way | agreement binary | κ binary |
|---|---|---|---|---|
| hospitalist | 99.4% | 0.989 | 99.9% | 0.987 |
| pcp | 99.4% | 0.988 | 100.0% | 1.000 |
| consultant | 98.9% | 0.978 | 99.8% | 0.959 |
| pharmacist | 99.4% | 0.988 | 99.8% | 0.973 |
| toc_nurse | 99.0% | 0.981 | 99.8% | 0.973 |

## Resolution

Disputed after round 0: 27; deliberation rounds run: 3.

| source | statements |
|---|---|
| panel:consensus_r1 | 19 |
| panel:consensus_r2 | 7 |
| panel:consensus_r3 | 1 |
| panel:unanimous_r0 | 1229 |

Fallback after round 3: majority 0, majority with tie-break 0 (the precedence had to choose between equally frequent labels in 0).

## Deliberation

| round | disputed statements | answers | label changes |
|---|---|---|---|
| 1 | 27 | 135 | 42 |
| 2 | 8 | 40 | 11 |
| 3 | 1 | 5 | 2 |

Label changes per judge (all deliberation rounds):

| judge | answers | label changes | to the final label | subtype-only changes | from -> to |
|---|---|---|---|---|---|
| hospitalist | 36 | 9 | 8 | 0 | OTHER -> HISTORY (4); OTHER -> DONE_INPATIENT (1); DONE_INPATIENT -> CRITICAL (1); RULED_OUT -> OTHER (1); HISTORY -> OTHER (1); OTHER -> RULED_OUT (1) |
| pcp | 36 | 10 | 9 | 0 | OTHER -> INPATIENT_PLAN (3); DONE_INPATIENT -> INPATIENT_PLAN (2); OTHER -> HISTORY (2); CRITICAL -> INPATIENT_PLAN (1); OTHER -> DONE_INPATIENT (1); INPATIENT_PLAN -> CRITICAL (1) |
| consultant | 36 | 16 | 15 | 0 | HISTORY -> OTHER (8); DONE_INPATIENT -> INPATIENT_PLAN (2); INPATIENT_PLAN -> CRITICAL (2); DONE_INPATIENT -> CRITICAL (1); INPATIENT_PLAN -> DONE_INPATIENT (1); OTHER -> INPATIENT_PLAN (1); OTHER -> HISTORY (1) |
| pharmacist | 36 | 8 | 8 | 0 | OTHER -> RULED_OUT (3); OTHER -> INPATIENT_PLAN (2); DONE_INPATIENT -> INPATIENT_PLAN (1); DONE_INPATIENT -> CRITICAL (1); INPATIENT_PLAN -> CRITICAL (1) |
| toc_nurse | 36 | 12 | 12 | 0 | HISTORY -> OTHER (4); OTHER -> HISTORY (2); INPATIENT_PLAN -> CRITICAL (1); DONE_INPATIENT -> INPATIENT_PLAN (1); DONE_INPATIENT -> OTHER (1); OTHER -> RULED_OUT (1); OTHER -> DONE_INPATIENT (1); DONE_INPATIENT -> CRITICAL (1) |

Final label differs from the round-0 majority label: **6** statements (round-0 minority view won: 6; a label no judge gave in round 0: 0; binary class changed: 2).

| statement | round-0 votes | round-0 majority | final | source | binary changed |
|---|---|---|---|---|---|
| mts-3859#71 | OTHER 3, DONE_INPATIENT 2 | OTHER | DONE_INPATIENT | panel:consensus_r2 | no |
| mts-1786#28 | DONE_INPATIENT 4, CRITICAL 1 | DONE_INPATIENT | CRITICAL | panel:consensus_r2 | yes |
| mts-4182#79 | INPATIENT_PLAN 3, CRITICAL 2 | INPATIENT_PLAN | CRITICAL | panel:consensus_r3 | yes |
| mts-3425#93 | DONE_INPATIENT 3, INPATIENT_PLAN 2 | DONE_INPATIENT | INPATIENT_PLAN | panel:consensus_r2 | no |
| mts-3182#21 | OTHER 3, RULED_OUT 2 | OTHER | RULED_OUT | panel:consensus_r2 | no |
| mts-3182#30 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |

## Agreement with the silver labels

Reference = silver = the earlier LLM annotation (two runs of one model + adjudication); not a gold standard; CRITICAL recall and precision take the reference as the truth.

| labels | n | CRITICAL recall | precision | F1 | F2 | κ binary | κ 6-way | accuracy 6-way | CRITICAL ref / panel |
|---|---|---|---|---|---|---|---|---|---|
| panel final | 1256 | 1.000 | 0.923 | 0.960 | 0.984 | 0.959 | 0.955 | 97.7% | 36 / 39 |
| round-0 majority | 1256 | 1.000 | 0.973 | 0.986 | 0.994 | 0.986 | 0.955 | 97.7% | 36 / 37 |
| judge hospitalist (round 0) | 1256 | 1.000 | 0.947 | 0.973 | 0.989 | 0.972 | 0.951 | 97.5% | 36 / 38 |
| judge pcp (round 0) | 1256 | 1.000 | 0.923 | 0.960 | 0.984 | 0.959 | 0.952 | 97.5% | 36 / 39 |
| judge consultant (round 0) | 1256 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.960 | 97.9% | 36 / 36 |
| judge pharmacist (round 0) | 1256 | 1.000 | 0.973 | 0.986 | 0.994 | 0.986 | 0.958 | 97.9% | 36 / 37 |
| judge toc_nurse (round 0) | 1256 | 1.000 | 0.973 | 0.986 | 0.994 | 0.986 | 0.958 | 97.9% | 36 / 37 |
| final, unanimous in round 0 | 1229 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.976 | 98.8% | 36 / 36 |
| final, deliberated | 27 | – | 0.000 | – | – | 0.000 | 0.335 | 48.1% | 0 / 3 |
| round-0 majority, deliberated | 27 | – | 0.000 | – | – | 0.000 | 0.318 | 48.1% | 0 / 1 |

Confusion matrix, panel final (rows: silver, columns: panel):

| silver \ panel | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER |
|---|---|---|---|---|---|---|
| CRITICAL | 36 | 0 | 0 | 0 | 0 | 0 |
| HISTORY | 0 | 234 | 0 | 0 | 0 | 13 |
| RULED_OUT | 0 | 0 | 11 | 0 | 0 | 1 |
| DONE_INPATIENT | 1 | 0 | 0 | 52 | 0 | 3 |
| INPATIENT_PLAN | 2 | 0 | 0 | 0 | 74 | 0 |
| OTHER | 0 | 2 | 1 | 1 | 5 | 820 |

Subtype agreement where both say CRITICAL: 34 of 36 (94.4%).

Confusion matrix, round-0 majority (rows: silver, columns: panel):

| silver \ panel | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER |
|---|---|---|---|---|---|---|
| CRITICAL | 36 | 0 | 0 | 0 | 0 | 0 |
| HISTORY | 0 | 233 | 0 | 0 | 0 | 14 |
| RULED_OUT | 0 | 0 | 10 | 0 | 0 | 2 |
| DONE_INPATIENT | 0 | 0 | 0 | 53 | 0 | 3 |
| INPATIENT_PLAN | 1 | 0 | 0 | 1 | 74 | 0 |
| OTHER | 0 | 2 | 1 | 0 | 5 | 821 |

Subtype agreement where both say CRITICAL: 34 of 36 (94.4%).
