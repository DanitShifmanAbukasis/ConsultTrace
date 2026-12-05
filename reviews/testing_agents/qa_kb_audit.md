# QA-KB audit of the ConsultTrace clinical knowledge base

*Testing agent QA-KB (an LLM agent, Claude Opus 5.5, given an internist + clinical-pharmacist persona — not a human or independent review; header clarified 2026-11-29 after an internal review), 2026-11-28. Item-level data:
`reviews/testing_agents/qa_kb_audit.jsonl` (one record per audited item). No project file other than these two outputs
was modified.*

## 1. Scope and method

* **KB audited:** `configs/kb/*.yaml` (8 specialties). The files contain **116 archetypes**
  (6 x 16 core + 2 x 10 held-out), not the 112 quoted in the task brief.
* **Fixed sample:** positions 1, 6 and 11 in the 16-archetype files and 1, 5 and 9 in the 10-archetype files ->
  **24 archetypes, 551 items** (206 critical, 345 distractors). Every item was audited, along with each
  archetype's key_findings and admission_contexts.
* **`item_index`** is the 0-based position within the archetype's `critical` or `distractors` list (`kind` says which).
  In this report `#c3` and `#d11` mean critical index 3 and distractor index 11.
* **References:** `docs/annotation_guidelines.md` v1.2 (sections 3-4, 7, 8), the schema in
  `configs/kb/_example_schema.yaml`, and how the items are actually used. That means the sampler
  (`src/consulttrace/gen/scenario.py`), the generator prompt (`gen/prompts.py`) and `configs/generation_v1.yaml`. These
  facts matter for the judgments:
  - only **35 %** of CRITICAL items get explicit post-discharge wording and only **45 %** of INPATIENT_PLAN items get
    explicit in-hospital wording. Otherwise the timing has to come from the content itself.
  - **35 %** of HISTORY/RULED_OUT/DONE_INPATIENT items are placed inside the plan section.
  - a HISTORY item is assigned the phrasing *"continue home <drug> unchanged"* with probability 1/3 (the generator
    applies it to home medications) unless its **entity string** equals that of a critical item **sampled in the same note**.
  - `requires` is the only mechanism that ties an item to another item.
* **Flag definitions**
  - `label_correct = false`: the KB type contradicts an explicit guideline rule for the content as written (e.g. A1, rule 1).
  - `binary_flip_risk = true`: a faithful one-sentence rendering, without the optional explicit cue, could reasonably get
    the opposite binary label (CRITICAL vs not).
  - `clinically_correct = false`: a real dosing, timing or test-choice error, or unsafe advice. Reasonable practice
    variation was not flagged.
  - `any_subset_ok = false`: some sampler-permitted combination yields contradictory or unsafe content, or `requires` is missing.
  - `severity = major`: likely to cause a label error or a binary flip, or to produce clinically dangerous text.
    `minor`: any other flagged issue.
* **Statistics:** 95 % Wilson intervals on item-level proportions. Items are clustered in 24 archetypes, so these
  intervals are somewhat too narrow; archetype-level rates are also reported.

## 2. Headline rates

| Metric | k/n | % | 95 % Wilson CI |
|---|---|---|---|
| Items audited | 551 (critical 206, distractor 345) | | |
| Label incorrect | 5/551 | 0.9% | 0.4-2.1% |
| Binary-flip risk | 27/551 | 4.9% | 3.4-7.0% |
| Clinically incorrect | 1/551 | 0.2% | 0.0-1.0% |
| Subset conflict (`any_subset_ok = false`) | 25/551 | 4.5% | 3.1-6.6% |
| Any flag (minor or major) | 51/551 | 9.3% | 7.1-12.0% |
| Major severity | 8/551 | 1.5% | 0.7-2.8% |
| Binary-flip risk among critical items | 6/206 | 2.9% | 1.3-6.2% |
| Binary-flip risk among distractors | 21/345 | 6.1% | 4.0-9.1% |
| Archetypes with >= 1 label-incorrect item | 4/24 | 16.7% | 6.7-35.9% |
| Archetypes with >= 1 major item | 7/24 | 29.2% | 14.9-49.2% |
| Archetypes with any flag | 22/24 | 91.7% | 74.2-97.7% |

**Note-level exposure.** I ran the project's own `sample_scenario()` 4000 times per audited archetype with the
`generation_v1` knobs. A subset conflict was counted only when it actually occurs: a HISTORY item rendered with the
"continue" phrasing, a missing-`requires` item sampled without its partner, or an interacting pair sampled together.
Averaged over the 24 archetypes, a generated note contains:
* at least one **label-incorrect** statement: **8.8 %** of notes
* at least one **binary-flip-risk** statement: **31.5 %**
* at least one **realised subset conflict**: **7.2 %**
* at least one **major-severity** item: **10.0 %**
* any flagged issue: **38.3 %**

## 3. Per-specialty results

| Specialty | Positions | Items | Label-incorrect | Flip risk | Clin. incorrect | Subset conflict | Any flag | Major |
|---|---|---|---|---|---|---|---|---|
| cardiology | 1, 6, 11 | 72 | 0 | 4 | 1 | 2 | 6 (8%) | 1 |
| pulmonology | 1, 6, 11 | 70 | 2 | 6 | 0 | 3 | 8 (11%) | 2 |
| neurology | 1, 6, 11 | 67 | 0 | 0 | 0 | 3 | 3 (4%) | 0 |
| gastroenterology | 1, 6, 11 | 69 | 1 | 3 | 0 | 5 | 8 (12%) | 3 |
| nephrology | 1, 6, 11 | 68 | 1 | 3 | 0 | 5 | 8 (12%) | 1 |
| hematology_oncology | 1, 6, 11 | 67 | 0 | 4 | 0 | 2 | 6 (9%) | 0 |
| infectious_disease | 1, 5, 9 | 65 | 1 | 4 | 0 | 3 | 7 (11%) | 1 |
| psychiatry | 1, 5, 9 | 73 | 0 | 3 | 0 | 2 | 5 (7%) | 0 |

## 4. Per-archetype results

Codes: L = label, F = flip risk, C = clinical, S = subset. The two exposure columns give the share of simulated notes
from that archetype containing at least one major item and at least one flagged item.

| Archetype | Crit/Distr | Flagged | Major | Codes | Notes w/ major | Notes w/ any flag | key_findings / admission_contexts |
|---|---|---|---|---|---|---|---|
| `cardiology.af_rvr_new` | 9/15 | 2 | 0 | FS | 0% | 16% | Consistent: EF 45%, TSH, CHA2DS2-VASc and snoring support the items. Design note: the anticoagulation decision (#c0) appears in only about 1 in 3 notes, so most AF notes will lack an OAC plan. |
| `cardiology.chest_pain_acs_excluded` | 10/16 | 1 | 0 | CS | 0% | 34% | Consistent: normal troponins, LDL 162 and BP 148/88 support the items. The title says 'ACS excluded' but strictly only MI is excluded - harmless. |
| `cardiology.endocarditis_native_mitral` | 8/14 | 3 | 1 | F | 21% | 79% | Consistent: penicillin MIC 0.06 supports ceftriaxone monotherapy; no abscess; cultures cleared on day 3. |
| `pulmonology.copd_exacerbation` | 9/17 | 3 | 2 | LF | 66% | 75% | Consistent; procalcitonin 0.08 vs antibiotics is only a mild tension (GOLD indication met). |
| `pulmonology.suspected_osa` | 8/13 | 2 | 0 | FS | 0% | 41% | Consistent: ODI 38, PaCO2 44 and ESS 14 support the items. |
| `pulmonology.post_pneumonia_hypoxemia_home_oxygen` | 9/14 | 3 | 0 | FS | 0% | 32% | Consistent: PaO2 52 qualifies for oxygen; CT and echo findings match the distractors. |
| `neurology.minor_ischemic_stroke` | 9/14 | 0 | 0 | - | 0% | 0% | Consistent: NIHSS 2 supports 21-day DAPT; LDL 118 on atorvastatin 20 mg supports the statin increase. |
| `neurology.convulsive_syncope` | 8/13 | 2 | 0 | S | 0% | 12% | Consistent: orthostatic vitals and normal ECG support the diagnosis. |
| `neurology.status_migrainosus` | 8/15 | 1 | 0 | S | 0% | 4% | Consistent: overuse on about 18 days/month; snoring supports PSG. |
| `gastroenterology.peptic_ulcer_bleed` | 9/14 | 2 | 1 | S | 6% | 8% | Consistent: Hb 6.8 + 2 units -> 8.4-8.6; H. pylori positive; penicillin allergy supports BQT. |
| `gastroenterology.drug_induced_liver_injury` | 9/14 | 2 | 1 | S | 3% | 6% | Consistent: R ratio about 20, RUCAM 7, latency 6 weeks matches 2 months of use. |
| `gastroenterology.hepatic_encephalopathy` | 9/14 | 4 | 1 | LFS | 30% | 86% | Consistent: constipation precipitant, West Haven 2 resolved, MELD-Na 19. |
| `nephrology.prerenal_aki_high_output_ileostomy` | 9/14 | 2 | 0 | S | 0% | 33% | Consistent: FENa 0.2%, orthostasis, Mg 1.2 and bicarbonate 18 fit stoma losses. |
| `nephrology.hypernatremia_tube_fed_elderly` | 8/14 | 4 | 1 | LFS | 53% | 61% | Mostly consistent; 'free-water deficit about 4 L' slightly overestimates for a 54-kg older patient (0.45-0.5 x 54 x (158/140 - 1) = 3.1-3.5 L) - minor. |
| `nephrology.resistant_hypertension` | 9/14 | 2 | 0 | FS | 0% | 27% | Consistent; ARR drawn on an ACE inhibitor/thiazide with K 3.3 needs an interpretation caveat. |
| `hematology_oncology.acute_pe_unprovoked` | 8/14 | 2 | 0 | FS | 0% | 46% | Consistent: sPESI 0, RV/LV 0.9, no provoking factors. Design note: if #c0 (apixaban) is not sampled the note contains no anticoagulant prescription. |
| `hematology_oncology.febrile_neutropenia` | 8/15 | 2 | 0 | F | 0% | 52% | Consistent: MASCC 19 = high risk -> inpatient IV therapy; lumpectomy/port/cycle timeline plausible. |
| `hematology_oncology.polycythemia_vera_new` | 8/14 | 2 | 0 | FS | 0% | 24% | Consistent with WHO PV criteria (Hb 19.6, JAK2 V617F, low EPO). |
| `infectious_disease.mrsa_bacteremia_opat` | 8/13 | 2 | 1 | LFS | 64% | 73% | Consistent: left cephalic septic thrombophlebitis, right PICC, cultures cleared after 3 days. |
| `infectious_disease.prosthetic_knee_infection_dair` | 8/14 | 4 | 0 | FS | 0% | 74% | Consistent: early PJI with well-fixed implant -> DAIR; INR 2.4 on warfarin. |
| `infectious_disease.latent_tb_before_anti_tnf` | 8/14 | 1 | 0 | F | 0% | 41% | Consistent: positive IGRA, clear CXR, normal baseline labs, BCG scar. |
| `psychiatry.depression_passive_si_medical_inpatient` | 9/16 | 3 | 0 | FS | 0% | 59% | Consistent: PHQ-9 19, passive SI without plan supports outpatient-level safety measures. |
| `psychiatry.capacity_discharge_neurocognitive` | 9/15 | 0 | 0 | - | 0% | 0% | Mostly consistent (B12 168 + high MMA supports the B12 items). Context 3 ('hypoglycemia after taking extra glipizide tablets') implies an obvious PCP action (sulfonylurea deprescribing) absent from the KB, which invites generator-added unplanted recommendations. |
| `psychiatry.catatonia_with_depression` | 9/15 | 2 | 0 | FS | 0% | 38% | Consistent: BFCRS 18 -> 7 after lorazepam; normal vitals vs NMS. |

## 5. Most important problems, with concrete fixes (ranked by expected label damage)

### P1 - DONE_INPATIENT mentions of drugs that continue after discharge contradict guideline A1 (label errors; major)
Rule A1 says a new oral or injectable drug started this admission and *meant to continue* is CRITICAL
"wherever it appears". The guideline even states that the KB already does this. The KB nevertheless labels the
hospital-course mention DONE_INPATIENT:
* `pulmonology.copd_exacerbation` #d8 DONE_INPATIENT: "prednisone 40 mg daily since admission, today is day 3". The course continues after discharge per #c1, and there is no `requires`.
* `pulmonology.copd_exacerbation` #d9 DONE_INPATIENT: "doxycycline 100 mg twice daily started on admission". Same conflict, via #c2.
* `gastroenterology.hepatic_encephalopathy` #d9 DONE_INPATIENT: "rifaximin 550 mg twice daily added on hospital day 2". A long-term drug; `requires: rifaximin` makes the conflicting pair appear in **every** note that uses it.
* `infectious_disease.mrsa_bacteremia_opat` #d6 DONE_INPATIENT: "vancomycin changed to daptomycin 8 mg/kg IV yesterday to allow once-daily home dosing". The text itself states the post-discharge purpose.
* Milder variants (flip risk only): `hematology_oncology.polycythemia_vera_new` #d8 DONE_INPATIENT: "first aspirin 81 mg dose this morning";
  IV antibiotics that continue as OPAT (`cardiology.endocarditis_native_mitral` #d7 DONE_INPATIENT: "IV ceftriaxone 2 g daily since day 2";
  `infectious_disease.prosthetic_knee_infection_dair` #d7 DONE_INPATIENT: "cefazolin 2 g IV every 8 hours since the tissue cultures grew MSSA"). For these, section 7 ("current
  inpatient IV drug -> DONE_INPATIENT") and A1 point in opposite directions.

*Why it matters:* this is not random noise. Real-note gold, adjudicated with A1, labels exactly these statements
CRITICAL, while the synthetic data teaches the model to label them non-critical. It therefore biases the synthetic-to-real
transfer that the research question measures. **KB-wide** (outside the sample, reproducible regex):
**31 of 385 DONE_INPATIENT distractors (8.1 %)** describe an oral, SC,
inhaled or transdermal drug started or first-dosed this admission. 18 use "started/since admission"
wording (13 of them have no `requires`); 13 are "first dose given" items.
*Fix (choose one and apply everywhere):*
* **Option (a):** amend A1. A statement that only reports that a drug was started or first given is DONE_INPATIENT,
  **provided** the note also contains the post-discharge instruction. Then add `requires:` to every such item.
* **Option (b):** rewrite these items as genuinely inpatient-only facts, e.g. "IV methylprednisolone 40 mg on day 1" or
  "one dose of IV ceftriaxone in the ED".

### P2 - INPATIENT_PLAN item that contains the post-discharge regimen (label error; major)
`nephrology.hypernatremia_tube_fed_elderly` #d12 INPATIENT_PLAN: "start 250 mL free-water flushes via PEG every 6 hours today and taper IV dextrose as enteral water is tolerated". The flush regimen is the same one the facility
continues (#c0: "free-water flushes 250 mL via PEG every 6 hours"). Under rule 1 (mixed statement) it is CRITICAL;
only the word "today" separates it from #c0, and #c0 itself has no post-discharge anchor.
*Fix:* make #d12 "taper IV D5W as enteral free water is tolerated over the next 24 h", and add "at the facility after
discharge" to #c0.

### P3 - The same action gets opposite labels in different archetypes (flip; major)
`cardiology.endocarditis_native_mitral` #d11 INPATIENT_PLAN: "repeat blood cultures if fever recurs" has no in-hospital anchor, and rule 2 treats a conditional
instruction as CRITICAL. The KB itself labels the same action CRITICAL in
`infectious_disease.mrsa_bacteremia_opat` #c7 FOLLOW_UP_TEST: "two sets of blood cultures before any antibiotic if a fever of 38.0 C or higher recurs at home, with a same-day call to ID". *Fix:* "if fever recurs before discharge". Also add a
validator check that flags near-duplicate contents carrying opposite binary labels across archetypes.

### P4 - "Continue home <drug> unchanged" HISTORY rendering contradicts the archetype's own stop/hold/avoid items (subset; clinically unsafe text)
The phrasing guard in `_distractor_phrasing` compares only **exact entity strings** against the **critical items
sampled in that note**. So when the "stop X" item is not sampled, or a restriction uses a different entity key
(`nsaids` vs `ibuprofen`, `opioids` vs `butalbital`, `alcohol and sedatives` vs `zolpidem`), the HISTORY item can be
written as an instruction to continue the very drug the archetype stops. **17 sampled HISTORY items** are exposed. The
worst:
* `gastroenterology.peptic_ulcer_bleed` #d0 HISTORY: "ibuprofen 600 mg three times daily for knee osteoarthritis for 3 months". This can become "continue ibuprofen 600 mg TID" after an ulcer bleed.
* `gastroenterology.drug_induced_liver_injury` #d0 HISTORY: "green tea extract and ashwagandha capsules daily for 2 months for weight loss and stress". This can become "continue the causative supplements".
* `infectious_disease.prosthetic_knee_infection_dair` #d0 HISTORY: "atrial fibrillation on warfarin 5 mg daily, INR goal 2-3". Unchanged warfarin alongside a new rifampin start.

*Observed in generated data* (dev split only; no test notes were read). In 205 passing dev notes,
**35/259 HISTORY items (13.5 %)** were rendered as continuation.
**9** of them continue a drug that the archetype's own critical list stops or holds, for example:
* "Apixaban 5 mg twice daily for atrial fibrillation since 2021 is continued unchanged." in an
  *anticoagulated subdural hematoma* note (`syn-neurology-00259`)
* "Continue home aspirin 81 mg daily for primary prevention unchanged." next to newly started apixaban (`syn-pulmonology-00080`)
* "Continue home ferrous sulfate 325 mg daily ... unchanged" next to deferasirox for transfusional iron overload (`syn-hematology_oncology-00290`)

Rule 7 keeps these labels formally correct (HISTORY), but the notes become clinically dangerous and internally
contradictory. The model also learns that plan-section "Continue X" lines are never critical, even when the KB elsewhere
says to stop X.
*Fix (sampler):*
* compute `matched` against **all** critical entities of the archetype, not just the sampled ones, and
* add an alias map or a per-item `no_continue: true` for drugs any critical item stops, holds, tapers or restricts.

### P5 - Look-alike pairs separated only by a weak or missing timing anchor (flip risk; minor, but systematic)
Because explicit wording is used for only 35 % of CRITICAL and 45 % of INPATIENT_PLAN items, the content itself must
carry the timing.
* **INPATIENT_PLAN items without an anchor:**
  - `cardiology.af_rvr_new` #d11 INPATIENT_PLAN: "keep potassium above 4.0 and magnesium above 2.0 with repletion as needed"
  - `pulmonology.suspected_osa` #d12 INPATIENT_PLAN: "head of bed elevated 30 degrees overnight", a near-twin of #c5 "sleep on the side with the head of the bed elevated until CPAP is started"
  - `pulmonology.post_pneumonia_hypoxemia_home_oxygen` #d12 INPATIENT_PLAN: "early mobilization with physical therapy and incentive spirometry". In dev notes this was written verbatim with no anchor in 2/2 uses.
* **CRITICAL items without a post-discharge anchor that read like inpatient orders:**
  - `gastroenterology.hepatic_encephalopathy` #c0 MED_CHANGE: "lactulose 30 mL two to three times daily, titrated to 2-3 soft bowel movements per day", which duplicates the inpatient #d13 target
  - `hematology_oncology.febrile_neutropenia` #c7 RESTRICTION: "no rectal thermometers, suppositories or enemas while neutropenic"
  - `cardiology.endocarditis_native_mitral` #c0 MED_CHANGE: "IV ceftriaxone 2 g every 24 hours via PICC to complete 4 weeks from the first negative blood culture"
  - `infectious_disease.prosthetic_knee_infection_dair` #c0 MED_CHANGE: "cefazolin 2 g IV every 8 hours via PICC to complete 4 weeks from the DAIR date"
* **KB-wide lexical scan:** 46 of 451 INPATIENT_PLAN contents (10 %) contain no
  in-hospital anchor word. About half of these are inpatient by nature (e.g. "TLS labs every 6-8 hours"); the rest are
  ambiguous. The wording "keep potassium above 4.0 and magnesium above 2.0" alone occurs 3 times.
* **Dev notes:** 19 of 121 INPATIENT_PLAN sentences written without the explicit cue
  (16 %) contained no in-hospital anchor, e.g. "Ambulate as tolerated; bed
  rest not needed." and "Monitor standing weight every morning with strict intake and output."

*Fix:*
* give every INPATIENT_PLAN content an intrinsic anchor (on the ward / until discharge / tomorrow / IV).
* give every CRITICAL content that has an inpatient twin an intrinsic post-discharge anchor (at home / at the facility /
  as OPAT / after discharge).
* add both checks to `kb.validate`.

### P6 - Items that trigger the A4/A5 adjudication rules (flip risk; minor)
* Recommendation-against wording inside non-critical items:
  - `pulmonology.copd_exacerbation` #d7 RULED_OUT: "ambulatory oximetry without desaturation below 88%; home oxygen not required". "Home oxygen not required" is an A5 recommendation against a treatment.
  - `infectious_disease.latent_tb_before_anti_tnf` #d13 INPATIENT_PLAN: "no infliximab dosing before discharge"
  - `psychiatry.catatonia_with_depression` #d13 INPATIENT_PLAN: "no haloperidol or other antipsychotic PRNs for agitation on the ward"
* Delivered counselling that may spell out post-discharge actions (A4):
  - `hematology_oncology.acute_pe_unprovoked` #d9 DONE_INPATIENT: "apixaban teaching on dosing and bleeding signs completed with the pharmacist"
  - `psychiatry.depression_passive_si_medical_inpatient` #d8 DONE_INPATIENT: "collaborative safety plan written with the patient and daughter today"
* A CRITICAL item phrased like a hospital-course event: `psychiatry.depression_passive_si_medical_inpatient` #c1 MED_CHANGE: "tramadol stopped permanently because of serotonin syndrome and seizure risk with duloxetine"

*Fix:* remove the trailing conclusion ("home oxygen not required"), keep counselling items content-free ("teach-back
completed"), and write CRITICAL contents as imperatives.

### P7 - Missing `requires` for items that presuppose another critical item (subset; minor)
These items should declare `requires`:
* `pulmonology.post_pneumonia_hypoxemia_home_oxygen` #d13 INPATIENT_PLAN: "case management to arrange home oxygen delivery before discharge". This one also carries flip risk: it was
  generated without the home-oxygen prescription in a dev note.
* post-pneumonia #d11
* prerenal AKI #c8 ("decide on restarting losartan")
* MRSA #c5 ("final daptomycin dose")
* PJI #c7 ("last IV cefazolin dose")
* catatonia #c4 ("weekly while on lorazepam")

Interacting pairs need either a co-requirement or a caveat:
* PUD #c6 (ferrous sulfate) with #c1 (tetracycline-containing bismuth quadruple therapy): iron chelates tetracycline.
* PJI rifampin #c1 should co-require INR monitoring #c3.

### P8 - Clinical content (the only clinically incorrect item)
`cardiology.chest_pain_acs_excluded` #c9 RESTRICTION: "avoid strenuous exertion that provokes chest pressure until the coronary evaluation is complete; call 911 for chest pain at rest lasting over 15 minutes". The 15-minute threshold is unsafe relative to AHA guidance
(activate EMS after about 5 minutes or if pain is not relieved by one nitroglycerin). It also contradicts #c2 in the
same archetype. *Fix:* use 5 minutes.

### P9 - Design observations (not counted in item rates)
* **Core recommendation often missing.** Only 2-4 of 8-10 critical items are sampled, so the archetype-defining
  recommendation (the anticoagulant in AF/PE, the OPAT regimen) is absent from most notes. Such notes are clinically
  incomplete and tempt generators to add unplanted recommendations, which the pilot already observed (label
  contamination). Consider an `anchor: true` flag that is always sampled.
* **Untreated cue in a context.** `psychiatry.capacity_discharge_neurocognitive` context 3 (glipizide overdose) implies
  an unaddressed PCP action.
* **Minor findings arithmetic.** `nephrology.hypernatremia_tube_fed_elderly` overstates the free-water deficit (3.1-3.5 L, not about 4 L).

## 6. Overall verdict

* **Clinical quality: high.** Only 1/551 items (0.2 %) are clinically incorrect. Doses, durations,
  monitoring intervals and test choices are guideline-concordant, often to pharmacist level: apixaban dose-reduction
  criteria, the rifampin-warfarin induction plan, daptomycin CK thresholds, St Mark's solution, ARR drawn before the
  MRA. Key findings and admission contexts contradict no item in any of the 24 archetypes. Minor remarks apply to
  4 of them: free-water deficit arithmetic, the glipizide context, an ARR interpretation caveat, and procalcitonin vs
  antibiotics.
* **Label fidelity: good but not clean.**
  - 5 items (0.9 %) are label-incorrect and 27 (4.9 %) carry binary-flip risk.
  - The errors concentrate on the boundary the project studies: DONE_INPATIENT/INPATIENT_PLAN vs CRITICAL for drugs
    started in hospital.
  - About 9 % of notes from the audited archetypes would contain a label-incorrect statement,
    and about 31 % a flip-risk statement.
* **Fit for generating training labels?** **Yes, conditionally.** The KB can be used once the P1-P3 items are fixed
  (about 10 edits in the sample; about 31 DONE items KB-wide under P1) and the P4 sampler guard is changed. Until then,
  expect *systematic* label noise rather than random noise:
  1. **A1 conflict (P1/P2).** Synthetic DONE_INPATIENT/INPATIENT_PLAN vs real-gold CRITICAL for "started X" statements.
     This depresses real-note recall and is invisible in synthetic-only evaluation.
  2. **Cross-archetype contradictions (P3).** The same sentence is labelled CRITICAL in one archetype and not in another.
  3. **Anchor dependence (P5/P6).** Several hard look-alike pairs hinge on a single time word that the generator must
     preserve: "overnight" vs home nitroglycerin, "overnight" vs home head-of-bed elevation, "today" vs facility
     free-water flushes. The cross-family audit and blind re-extraction (R4) should be told to check
     exactly these pairs.
  4. **Formally correct but clinically contradictory notes (P4).** These are not label errors, but they teach the model
     to ignore stop/continue semantics and they undermine realism claims.

## 7. Reproducibility

* Item judgments are in `qa_kb_audit.jsonl`. The KB-wide scans are regex-based and the dev-split counts come from
  `data/synthetic/v1/notes_validated.jsonl`, filtered by `plan_summary.json` `archetype_split == "dev"`.
* The exposure simulation calls `consulttrace.gen.scenario.sample_scenario` (4000 draws per archetype, seed 20261128).
* Test-split notes were deliberately not read.
