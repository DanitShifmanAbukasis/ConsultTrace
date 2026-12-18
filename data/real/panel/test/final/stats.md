# AI judge panel — statistics of phase `test`

3,336 statements of 60 notes; protocol `panel_v1`; built 2026-12-18T10:52:22+02:00 by `python -m consulttrace.panel.stats`. Text-free: statement ids and labels only. Definitions: docs/panel_protocol.md.

## Round 0 (independent, blind)

* Fleiss' κ over the five judges: **0.960** (6 labels), **0.956** (CRITICAL vs not).
* Unanimous: 3,187 statements (95.5%) on the 6-way label, 3,314 (99.3%) on CRITICAL vs not; 22 binary disputes.
* Mean pairwise Cohen's κ: 0.960 (6-way), 0.956 (binary).

| judge | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER | confidence high / medium / low |
|---|---|---|---|---|---|---|---|
| hospitalist | 126 | 767 | 39 | 143 | 174 | 2087 | 2627 / 656 / 53 |
| pcp | 133 | 756 | 32 | 155 | 166 | 2094 | 2629 / 654 / 53 |
| consultant | 130 | 752 | 36 | 152 | 173 | 2093 | 2638 / 650 / 48 |
| pharmacist | 126 | 763 | 39 | 155 | 168 | 2085 | 2615 / 676 / 45 |
| toc_nurse | 133 | 741 | 37 | 158 | 167 | 2100 | 2614 / 666 / 56 |

Pairwise Cohen's κ in round 0:

| judge A | judge B | agreement 6-way | κ 6-way | κ binary |
|---|---|---|---|---|
| hospitalist | pcp | 97.2% | 0.950 | 0.948 |
| hospitalist | consultant | 97.5% | 0.955 | 0.959 |
| hospitalist | pharmacist | 97.8% | 0.961 | 0.984 |
| hospitalist | toc_nurse | 97.7% | 0.957 | 0.948 |
| pcp | consultant | 98.4% | 0.971 | 0.956 |
| pcp | pharmacist | 98.1% | 0.965 | 0.956 |
| pcp | toc_nurse | 98.0% | 0.963 | 0.953 |
| consultant | pharmacist | 97.7% | 0.959 | 0.959 |
| consultant | toc_nurse | 97.6% | 0.957 | 0.941 |
| pharmacist | toc_nurse | 97.7% | 0.958 | 0.956 |

Each judge's round-0 label vs the panel's final label:

| judge | agreement 6-way | κ 6-way | agreement binary | κ binary |
|---|---|---|---|---|
| hospitalist | 98.3% | 0.969 | 99.8% | 0.968 |
| pcp | 98.6% | 0.974 | 99.7% | 0.964 |
| consultant | 98.9% | 0.980 | 99.8% | 0.976 |
| pharmacist | 98.7% | 0.977 | 99.8% | 0.976 |
| toc_nurse | 98.2% | 0.967 | 99.7% | 0.956 |

## Resolution

Disputed after round 0: 149; deliberation rounds run: 3.

| source | statements |
|---|---|
| panel:consensus_r1 | 129 |
| panel:consensus_r2 | 15 |
| panel:consensus_r3 | 5 |
| panel:unanimous_r0 | 3187 |

Fallback after round 3: majority 0, majority with tie-break 0 (the precedence had to choose between equally frequent labels in 0).

## Deliberation

| round | disputed statements | answers | label changes |
|---|---|---|---|
| 1 | 149 | 745 | 237 |
| 2 | 20 | 100 | 31 |
| 3 | 5 | 25 | 7 |

Label changes per judge (all deliberation rounds):

| judge | answers | label changes | to the final label | subtype-only changes | from -> to |
|---|---|---|---|---|---|
| hospitalist | 174 | 67 | 62 | 0 | OTHER -> HISTORY (25); HISTORY -> OTHER (10); HISTORY -> DONE_INPATIENT (10); OTHER -> DONE_INPATIENT (6); INPATIENT_PLAN -> OTHER (5); HISTORY -> CRITICAL (3); CRITICAL -> INPATIENT_PLAN (2); OTHER -> CRITICAL (1); INPATIENT_PLAN -> CRITICAL (1); HISTORY -> INPATIENT_PLAN (1); RULED_OUT -> OTHER (1); OTHER -> INPATIENT_PLAN (1); DONE_INPATIENT -> CRITICAL (1) |
| pcp | 174 | 50 | 49 | 0 | OTHER -> HISTORY (18); HISTORY -> OTHER (7); OTHER -> RULED_OUT (5); OTHER -> DONE_INPATIENT (5); OTHER -> INPATIENT_PLAN (4); CRITICAL -> INPATIENT_PLAN (3); DONE_INPATIENT -> CRITICAL (2); HISTORY -> RULED_OUT (1); CRITICAL -> OTHER (1); CRITICAL -> HISTORY (1); CRITICAL -> DONE_INPATIENT (1); INPATIENT_PLAN -> CRITICAL (1); DONE_INPATIENT -> HISTORY (1) |
| consultant | 174 | 45 | 41 | 0 | OTHER -> HISTORY (23); HISTORY -> OTHER (7); OTHER -> DONE_INPATIENT (5); OTHER -> RULED_OUT (2); INPATIENT_PLAN -> CRITICAL (2); INPATIENT_PLAN -> DONE_INPATIENT (1); CRITICAL -> DONE_INPATIENT (1); CRITICAL -> OTHER (1); OTHER -> INPATIENT_PLAN (1); CRITICAL -> INPATIENT_PLAN (1); DONE_INPATIENT -> CRITICAL (1) |
| pharmacist | 174 | 47 | 45 | 0 | OTHER -> HISTORY (17); HISTORY -> OTHER (6); OTHER -> INPATIENT_PLAN (5); HISTORY -> DONE_INPATIENT (4); HISTORY -> CRITICAL (3); INPATIENT_PLAN -> CRITICAL (2); DONE_INPATIENT -> OTHER (2); OTHER -> DONE_INPATIENT (2); RULED_OUT -> OTHER (1); DONE_INPATIENT -> INPATIENT_PLAN (1); CRITICAL -> HISTORY (1); INPATIENT_PLAN -> DONE_INPATIENT (1); CRITICAL -> INPATIENT_PLAN (1); DONE_INPATIENT -> CRITICAL (1) |
| toc_nurse | 174 | 66 | 63 | 0 | OTHER -> HISTORY (33); HISTORY -> OTHER (8); CRITICAL -> INPATIENT_PLAN (5); OTHER -> DONE_INPATIENT (4); DONE_INPATIENT -> CRITICAL (3); OTHER -> INPATIENT_PLAN (2); DONE_INPATIENT -> HISTORY (2); INPATIENT_PLAN -> HISTORY (1); RULED_OUT -> OTHER (1); OTHER -> RULED_OUT (1); HISTORY -> RULED_OUT (1); CRITICAL -> HISTORY (1); INPATIENT_PLAN -> CRITICAL (1); CRITICAL -> OTHER (1); HISTORY -> CRITICAL (1); CRITICAL -> DONE_INPATIENT (1) |

Final label differs from the round-0 majority label: **19** statements (round-0 minority view won: 19; a label no judge gave in round 0: 0; binary class changed: 5).

| statement | round-0 votes | round-0 majority | final | source | binary changed |
|---|---|---|---|---|---|
| mts-1773#1 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r1 | no |
| mts-4510#93 | OTHER 3, INPATIENT_PLAN 2 | OTHER | INPATIENT_PLAN | panel:consensus_r1 | no |
| mts-3162#70 | CRITICAL 3, INPATIENT_PLAN 2 | CRITICAL | INPATIENT_PLAN | panel:consensus_r3 | yes |
| mts-1841#55 | OTHER 4, INPATIENT_PLAN 1 | OTHER | INPATIENT_PLAN | panel:consensus_r3 | no |
| mts-3152#26 | CRITICAL 3, HISTORY 2 | CRITICAL | HISTORY | panel:consensus_r1 | yes |
| mts-3152#66 | INPATIENT_PLAN 3, CRITICAL 2 | INPATIENT_PLAN | CRITICAL | panel:consensus_r1 | yes |
| mts-2987#14 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r1 | no |
| mts-3871#81 | HISTORY 3, CRITICAL 2 | HISTORY | CRITICAL | panel:consensus_r1 | yes |
| mts-4451#6 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |
| mts-4451#12 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |
| mts-4451#13 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |
| mts-3330#12 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |
| mts-3330#42 | OTHER 3, DONE_INPATIENT 2 | OTHER | DONE_INPATIENT | panel:consensus_r1 | no |
| mts-3383#14 | OTHER 4, HISTORY 1 | OTHER | HISTORY | panel:consensus_r3 | no |
| mts-4538#11 | DONE_INPATIENT 3, HISTORY 1, CRITICAL 1 | DONE_INPATIENT | CRITICAL | panel:consensus_r3 | yes |
| mts-3161#8 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |
| mts-1780#24 | OTHER 3, HISTORY 2 | OTHER | HISTORY | panel:consensus_r2 | no |
| mts-1780#69 | OTHER 4, HISTORY 1 | OTHER | HISTORY | panel:consensus_r2 | no |
| mts-2548#82 | OTHER 3, DONE_INPATIENT 2 | OTHER | DONE_INPATIENT | panel:consensus_r1 | no |

## Agreement with the silver labels

Reference = silver = the earlier LLM annotation (two runs of one model + adjudication); not a gold standard; CRITICAL recall and precision take the reference as the truth.

| labels | n | CRITICAL recall | precision | F1 | F2 | κ binary | κ 6-way | accuracy 6-way | CRITICAL ref / panel |
|---|---|---|---|---|---|---|---|---|---|
| panel final | 3336 | 0.983 | 0.869 | 0.922 | 0.958 | 0.920 | 0.955 | 97.5% | 115 / 130 |
| round-0 majority | 3336 | 0.983 | 0.876 | 0.926 | 0.959 | 0.923 | 0.955 | 97.5% | 115 / 129 |
| judge hospitalist (round 0) | 3336 | 0.991 | 0.905 | 0.946 | 0.973 | 0.944 | 0.941 | 96.8% | 115 / 126 |
| judge pcp (round 0) | 3336 | 0.974 | 0.842 | 0.903 | 0.944 | 0.900 | 0.954 | 97.5% | 115 / 133 |
| judge consultant (round 0) | 3336 | 0.983 | 0.869 | 0.922 | 0.958 | 0.920 | 0.946 | 97.0% | 115 / 130 |
| judge pharmacist (round 0) | 3336 | 0.983 | 0.897 | 0.938 | 0.964 | 0.935 | 0.948 | 97.1% | 115 / 126 |
| judge toc_nurse (round 0) | 3336 | 0.991 | 0.857 | 0.919 | 0.961 | 0.916 | 0.942 | 96.8% | 115 / 133 |
| final, unanimous in round 0 | 3187 | 1.000 | 0.933 | 0.966 | 0.986 | 0.964 | 0.978 | 98.8% | 112 / 120 |
| final, deliberated | 149 | 0.333 | 0.100 | 0.154 | 0.227 | 0.127 | 0.586 | 69.8% | 3 / 10 |
| round-0 majority, deliberated | 149 | 0.333 | 0.111 | 0.167 | 0.238 | 0.141 | 0.588 | 69.8% | 3 / 9 |

Confusion matrix, panel final (rows: silver, columns: panel):

| silver \ panel | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER |
|---|---|---|---|---|---|---|
| CRITICAL | 113 | 0 | 0 | 0 | 2 | 0 |
| HISTORY | 4 | 753 | 1 | 1 | 0 | 15 |
| RULED_OUT | 0 | 0 | 31 | 0 | 0 | 7 |
| DONE_INPATIENT | 4 | 1 | 0 | 151 | 1 | 5 |
| INPATIENT_PLAN | 6 | 2 | 0 | 0 | 162 | 0 |
| OTHER | 3 | 12 | 6 | 6 | 7 | 2043 |

Subtype agreement where both say CRITICAL: 109 of 113 (96.5%).

Confusion matrix, round-0 majority (rows: silver, columns: panel):

| silver \ panel | CRITICAL | HISTORY | RULED_OUT | DONE_INPATIENT | INPATIENT_PLAN | OTHER |
|---|---|---|---|---|---|---|
| CRITICAL | 113 | 0 | 0 | 0 | 2 | 0 |
| HISTORY | 4 | 746 | 1 | 1 | 0 | 22 |
| RULED_OUT | 0 | 0 | 31 | 0 | 0 | 7 |
| DONE_INPATIENT | 3 | 1 | 0 | 151 | 1 | 6 |
| INPATIENT_PLAN | 5 | 2 | 0 | 0 | 163 | 0 |
| OTHER | 4 | 9 | 6 | 5 | 4 | 2049 |

Subtype agreement where both say CRITICAL: 109 of 113 (96.5%).
