> Public version, written by `python -m consulttrace.real.public_versions` from `data/real/annotation/adjudicated/adjudication_report.md` (SHA-256 `40e445a4547db150…`). Quotations of the real MTSamples notes are replaced by "[MTSamples text withheld]"; ids of statements from the real test notes and from the notes of the pending blind human check are replaced by "[id withheld]" (table rows about them are emptied). Counts, categories and conclusions are unchanged. The original is kept by the team and is not in this repository; see docs/publication_notes.md.

# ConsultTrace real-note adjudication: report (v1.2 rules)

Adjudicator: an LLM agent (Claude Opus 5.5, max reasoning) prompted to act as a senior hospitalist — not a human. Input: `adjudication_worklist.jsonl` (214 statements, 71 notes). Output: `adjudications.jsonl`, validated:
214 unique ids matching the worklist, valid label and subtype enums, and a subtype if and only if the label is CRITICAL. I read the full note for every item.

## 1. Summary

| | n |
|---|---:|
| Worklist statements | 214 |
| Label disagreements between A and B | 87 |
| Same label, different CRITICAL subtype | 4 |
| Same label and subtype, but flagged `uncertain` | 123 |
| **Sided with A** (A and B differed) | **43** |
| **Sided with B** (A and B differed) | **47** |
| **Sided with neither**: A and B differed (1); A and B agreed but v1.2 overrode them (16) | **17** |
| Agreed label confirmed | 107 |
| Final CRITICAL among worklist items (A had 55, B had 56) | **64** |
| Still `uncertain` after v1.2 (15 CRITICAL, 3 INPATIENT_PLAN) | **18** |

Effect on the binary label: 10 items that both annotators had as non-critical became CRITICAL. These were A1 medication-list starts or stops (5), A7 hand-offs (2), A5 restrictions (3, including the deferred DMARD). Five items that both had as CRITICAL became non-critical: A1 PRN (1), A9 order set (2), A10 family screening (2). On the 11 binary disagreements, I sided with A 5 times, with B 5 times and with neither once.
Final CRITICAL subtypes: MED_START 25, FOLLOW_UP_VISIT 12, FOLLOW_UP_TEST 11, RESTRICTION 9, MED_CHANGE 6, MONITORING 1.

## 2. Decisions by (A label, B label) → final label

| A label | B label | n | CRIT | HIS | RO | DI | IP | OTH |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| IP | IP | 52 | 2 | · | · | · | 50 | · |
| CRIT | CRIT | 50 | 45 | · | · | · | 3 | 2 |
| HIS | OTH | 25 | · | 19 | · | · | · | 6 |
| OTH | HIS | 19 | · | 19 | · | · | · | · |
| DI | DI | 12 | 5 | · | · | 7 | · | · |
| OTH | DI | 9 | · | · | · | 7 | · | 2 |
| OTH | OTH | 6 | 2 | · | · | · | · | 4 |
| HIS | HIS | 5 | 1 | 4 | · | · | · | · |
| IP | CRIT | 5 | 5 | · | · | · | · | · |
| IP | OTH | 5 | · | · | · | · | 3 | 2 |
| RO | OTH | 5 | · | · | 3 | · | · | 2 |
| OTH | IP | 4 | · | · | · | · | 1 | 3 |
| CRIT | IP | 3 | 3 | · | · | · | · | · |
| DI | OTH | 3 | · | · | · | 2 | · | 1 |
| DI | HIS | 2 | · | 1 | · | 1 | · | · |
| OTH | RO | 2 | · | · | 1 | · | · | 1 |
| RO | RO | 2 | · | · | 2 | · | · | · |
| CRIT | DI | 1 | 1 | · | · | · | · | · |
| CRIT | HIS | 1 | · | · | · | · | 1 | · |
| HIS | DI | 1 | · | · | · | 1 | · | · |
| IP | DI | 1 | · | · | · | · | 1 | · |
| OTH | CRIT | 1 | · | · | · | · | · | 1 |
| **total** | | **214** | **64** | **43** | **6** | **18** | **59** | **24** |

Rules cited: sec3.2 (65), sec7 (40), A1 (15), A7 (13), A8 (11), A4 (7), sec4.10 (6), A5 (6), sec4.1 (6), sec4.3 (5), sec4.11 (5), A2 (5), sec4.8 (5), sec4.4 (4), A9 (4), sec4.6 (4), sec4.2 (3), A6 (2), sec2 (2), A3 (2), sec4.9 (2), A10 (2).
Most `sec3.2`, `sec7` and `sec4.10` citations settle the non-critical type (mainly HISTORY vs OTHER; 44 of the 87 label disagreements were HIS/OTH).

## 3. Conventions applied where v1.2 is silent (proposed for v1.3)

1. **`uncertain`**: I set this only when the label rests on a timing default and outpatient execution is plausible, or when the case stays a coin-flip. Coin-flips take the label a careful PCP would need (4.11, i.e. CRITICAL). Untimed tests that are clearly in-house from context (acute work-up, echo in a heart-failure admission, "[MTSamples text withheld]") are *not* flagged. This answers B's batch-1 question.
2. **A2 subtype**: restarting or continuing a drug that was not being taken before admission is MED_START; a changed dose is MED_CHANGE. Applied to the lapsed Mirapex (`[id withheld]`) for consistency with agreed `[id withheld]` and `mts-1777#57`.
3. **Fragments** take the parent segment's label and subtype (`[id withheld]`, `[id withheld]`).
4. **Mixed non-critical content**: the main assertion decides. For coordinate clauses the precedence is IP > DI > RO > HIS > OTH (`[id withheld]`, `[id withheld]` vs `#11`).
5. **HISTORY vs OTHER**:
   - HISTORY: pre-admission treatments, evaluations, lifestyle and medication-adherence facts, even when they appear in the HPI. This follows agreed precedent such as `[id withheld]`.
   - HISTORY: diagnosed conditions listed under ROS, and content-free entries in history sections ("Unknown.", "[MTSamples text withheld]").
   - OTHER: symptoms, including chronic symptoms that are now under evaluation.
6. **Consent and understanding statements** are DONE_INPATIENT, following agreed precedent (`[id withheld]`, `[id withheld]`).
7. **RULED_OUT**: negative cultures or screens, and judgement-based exclusions stated as the main point. Nonspecific normal imaging ("no acute abnormality") and impressions whose main point is an alternative diagnosis are OTHER.
8. **Negative recommendations**:
   - A5 (RESTRICTION) applies when a *specific* therapy that could be started or continued after discharge is advised against. This includes deferrals ("hold off on a DMARD") and implicit cases (`[id withheld]`: aspirin chosen over warfarin because of fall risk).
   - Generic "no further work-up / intervention / transfusion / dialysis now" statements are OTHER, matching agreed precedent (`mts-4439#77`).

## 4. Eight instructive cases

| id | text | annotators | decision | rule |
|---|---|---|---|---|
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | | |

Why each case is instructive:
- `[id withheld]`: A1 applies wherever the drug appears: a new chronic oral antihypertensive in the *current-medication* list is CRITICAL, not DONE_INPATIENT.
- `[id withheld]`: A1's PRN carve-out: a PRN trial for anxiety tied to hospital confinement is INPATIENT_PLAN even though it is a new oral drug.
- `[id withheld]`: A9: a psych-unit admission order set that resumes held home drugs with order-set dose differences is INPATIENT_PLAN; the discharge regimen is set later.
- `[id withheld]`: A5 extends to deferrals of a specific therapy: "I will hold off on [a DMARD]" because of surgery/infection, with discharge the next day.
- `[id withheld]`: A7: coordinating a decision with the PCP or rehab physician is an outpatient hand-off (CRITICAL/FOLLOW_UP_VISIT), not an inpatient discussion.
- `[id withheld]`: A10: cascade screening of relatives is OTHER even though it is concrete and post-discharge.
- `[id withheld]`: Rule 4.1 (mixed) beats 4.6 when an in-house action (PICC) is stated together with its post-discharge duration (6-week IV course).
- `[id withheld]`: Unresolved "for now" hold: anticoagulation for DVT held during acute coagulopathy. Kept CRITICAL via 4.11 and flagged uncertain.

## 5. Remaining guideline gaps

1. **v1.2 was applied only to the worklist, so some agreed (non-worklist) labels now conflict with it.**
   - A1 makes new drugs in current-medication lists CRITICAL. Agreed DONE_INPATIENT entries such as Lexapro/Pamelor (`[id withheld]`, `#31`), Lexapro (`[id withheld]`, `#25`) and colchicine (`mts-3336#19`) may need to change.
   - A5 conflicts with the agreed OTHER label on "[MTSamples text withheld]" (`[id withheld]`), compared with my A5 decision on `[id withheld]`.
   - Recommendation: run a targeted re-pass of the agreed statements under A1, A5, A7 and A10 before the gold standard is frozen.
2. **Holds "for now"** (`[id withheld]`, `[id withheld]`, `mts-1791#78`). I decided these by whether the reason for the hold outlasts discharge. A rule is needed.
3. **Inter-facility transfer and LTAC stays.** I treated leaving this facility as discharge (`[id withheld]`: biopsy at Ochsner after transfer; flagged uncertain). The LTAC notes (`[id withheld]`, `[id withheld]`) need an explicit episode boundary.
4. **Flag semantics.** Section 7 says untimed labs are always `uncertain`. The adjudication brief says to flag only genuinely undecidable cases. Pick one definition, because it changes the "hard boundary" subset in section 6.
5. **Duplicate recommendations.** The same start can appear in the medication list, the impression and the plan (`[id withheld]/22` and `#79`; `[id withheld]/71/74`). Recall scoring should match recommendations semantically or deduplicate them. Otherwise restatements are counted as separate misses.
6. **No fitting subtype** for vaccines (`[id withheld]`, coded MED_START), nutritional supplements (`[id withheld]`), or specialist-run decision steps such as tumour boards (`[id withheld]`, coded FOLLOW_UP_VISIT).
7. **Implicit or embedded restrictions.** An unchanged home drug can encode a decision *not* to start another drug (`[id withheld]`). A5 should say whether the implication alone is enough.


## 6. Consistency sweep (v1.2 applied to agreed, non-worklist statements)

**Scope.** All 4,345 statements that were *not* on the worklist; A and B agreed on label and subtype, and neither flagged them uncertain. The 9 notes with no worklist items (`[id withheld]`, `-3161`, `-3225`, `-3232`, `-3273`, `-3339`, `-3425`, `-4439`, `-4442`) were read in full. For the others, each candidate was read with its note's medication lists and plan in view.

**Prefilters.** Python regexes ran over `real80_statements.jsonl` joined with the A/B labels. Exam, vitals and lab sections were excluded unless a pattern needed them. Candidates per rule overlap:

| Rule | Prefilter (summary) | Labels scanned | Candidates |
|---|---|---|---:|
| A1 | dose/route/frequency (`\d+ [MTSamples text withheld].`, `daily`…), a lexicon of ~200 drug names, or start/stop verbs (`started`, `initiated`, `placed on`, `discontinued`…); every DI/IP/OTH entry in a medication or hospital-course section | DI, IP, OTH (+ HIS with start verbs) | 254 |
| A2 | `continu*`, `restart*`, `resum*`, `back on`, `maintain*`, `remain/stay on` | non-CRITICAL | 52 |
| A3 | `pending`, `await*`, `outstanding`, `to follow`, `sent for`, `results of`, `follow up on (the) results/cultures/pathology` | non-CRITICAL | 32 |
| A4 | `counsel*`, `advis*`, `encourag*`, `instruct*`, `educat*`, `told`, `explained`, `discussed`, `informed`, `urged` | DI, IP, OTH | 36 |
| A5 | `not … recommend/candidate/indicated/necessary/needed/warranted`, `no need/indication`, `avoid*`, `contraindicat*`, `hold off`, `reluctant`, `keep … off`, `declin*`, `intoleran*`, `do/should/would not`, `cannot` | non-CRITICAL, outside history sections | 61 |
| A6 | procedure lexicon (colonoscopy, EGD, cystoscopy, sleep study, biopsy, stress test, Holter/event monitor, PFT, MRI/CT/PET, echo/TEE, cath, Doppler, EEG/EMG, work-up…) **and** a future/modal cue | IP, OTH | 37 |
| A7 | `follow(-)up`, `refer*`, `clinic`, `office`, `outpatient`, `PCP`/`primary (care) physician`, `local/usual/own physician`, `see … again`, `hospice`, `rehab*`, `nursing home`, `home health`, `case manag*`, `social work*`, `coordinat*`, `discuss with`, `appointment`, `AA`, `counseling`, `psychiatrist` | non-CRITICAL | 64 |
| A8 | `chemotherap*`, `radiation`, `cycle(s)`, `course`, `regimen`, `staged`, `after/upon/at discharge`, `as an outpatient`, `long-term`, `lifelong`, `transplant`, `dialysis`, `TPN`, `wound care`, `PT/OT`, `for N days/weeks/months` **and** a future/modal cue | non-CRITICAL | 34 |
| A9 | every CRITICAL or IP statement in psychiatry notes | CRIT, IP | 30 |
| A10 | `sibling(s)`, `brother/sister`, `children`, `son(s)/daughter(s)`, `family member(s)/screening`, `relatives`, `first-degree`, `genetic`, `hereditary`, `cascade` **and** a future cue or CRITICAL label | all | 3 |
| reverse | **every** agreed CRITICAL, checked against A1 exclusions, A2 (unchanged home drug), generic A4, A7 inpatient hand-off, the A8 in-hospital part, A9 and A10 | CRIT | 72 |

The union was **560 candidates in 79 notes**, and all of them were read in context.

Leakage checks:
- I printed every DI/IP statement the prefilter missed (130) and every longer OTH/HIS/RO statement in plan or impression sections it missed (181). None needed a v1.2 change.
- These checks exposed two prefilter bugs, both fixed before the final read:
  - The section filter matched "ENT" inside "pres**ENT**" and "curr**ENT**", which hid HPI and current-medication lists.
  - Start verbs filed under ROS (`mts-3336#19`) and "cannot" (for A5) were not matched.

**How A1 was applied to medication lists and hospital course.** An entry became CRITICAL/MED_START only if both conditions held:
1. The note shows the drug is new this admission. It is absent from a documented home list, explicitly "started", or the patient had "never taken" that drug class.
2. There is evidence it is meant to continue: the plan endorses it, or the indication is inherently long-term (for example treatment-dose LMWH for VTE).

The A1 exclusions stayed non-critical: PRNs, IV-only drugs, one-off doses, sliding-scale insulin, prophylaxis doses and acute antibiotic courses. Entries whose continuation can't be known from the note also stayed DONE_INPATIENT (sec. 7 default). Fragments inherit their parent segment's label.

**Results.** **13 statements changed** (A1 9, A3 2, A4 1, A5 1); 3 of them are flagged uncertain.
- All 13 moved from non-critical to CRITICAL (10 DONE_INPATIENT → MED_START, 2 OTHER → FOLLOW_UP_TEST, 1 OTHER → RESTRICTION).
- None of the 72 agreed CRITICAL statements needed downgrading.
- No changes came from A2, A6, A7, A8, A9 or A10. In the agreed data, unchanged home-drug "continue" statements are already HISTORY, outpatient-type procedures and hand-offs are already CRITICAL, and in-house ones are already INPATIENT_PLAN.

| id | text | change | rule |
|---|---|---|---|
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| `mts-3133#124` | [MTSamples text withheld] | DONE_INPATIENT → **CRITICAL/MED_START** | A4 |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |
| `mts-3182#16` | "[MTSamples text withheld] instabilit…" | OTHER → **CRITICAL/FOLLOW_UP_TEST** | A3 |
| `mts-3336#19` | "[MTSamples text withheld] i…" | DONE_INPATIENT → **CRITICAL/MED_START** | A1 |
| [row withheld: a statement of a real test note or of the pending blind check] | | | |

**Examples read and kept unchanged** (these show where the boundaries sit):
- `[id withheld]`: hydralazine is new in the current list, but BP is 114/55 and there is no plan mention.
- `[id withheld]`: Norvasc 5 → 10 mg in the current list, with no endorsement.
- `[id withheld]`: Klonopin is new, but the plan addresses only the antidepressants.
- `[id withheld]`: Lasix matches the plan's "diuretics", but there is no home list to show it is new.
- `[id withheld]`: revascularization is "not indicated" only because of the *acute* stroke; `#89` re-assesses later.
- `[id withheld]`: TEE "not recommended". A5 covers treatments, not tests.
- `[id withheld]`: "no need for [tetanus] booster" is immunisation status.
- `[id withheld]`: Temodar is held "today", with a restart decision "tomorrow".
- `[id withheld]`: hazard education is generic A4 counselling.

**Effect.** This resolves gap 1 in section 5. The examples there (`[id withheld]/#31`, `[id withheld]/#25`, `mts-3336#19`, `[id withheld]`) were all changed.

Across all 4,559 statements after both passes the gold standard has **149 CRITICAL** (A alone had 127, B 128), 246 INPATIENT_PLAN, 216 DONE_INPATIENT, 1,011 HISTORY, 50 RULED_OUT and 2,887 OTHER.

Remaining residue: current-medication lists in notes with no home list (for example `[id withheld]`, `[id withheld]`, `[id withheld]`). A1 cannot be applied there without guessing; they stay DONE_INPATIENT.
