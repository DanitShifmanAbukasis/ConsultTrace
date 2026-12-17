# Showcase candidates — phase `syn`

The 10 highest-scoring of 15 disputed statements. Score: binary dispute in round 0 +3; the round-0 minority view convinced the majority +3; two or more rounds +2; consensus rather than the fallback +1; most arguments cite a guideline rule +1; every argument within 50 words +1. Ties: more rounds first, then packet order. [Index](index.md)

## 1. Score 8: round-0 minority view (HISTORY, 2 of 5) convinced the majority (+3); 2 rounds (+2); consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-hematology-oncology-00024-7"></a>

### [syn-hematology_oncology-00024#7] → HISTORY

Note `syn-hematology_oncology-00024` · section: HISTORY OF PRESENT ILLNESS · outcome **HISTORY** (`panel:consensus_r2`, 2 deliberation rounds) · round-0 majority: OTHER · dataset: OTHER

Context:

> Her home medications include aspirin 81 mg daily for primary prevention, self-started 5 years ago. `[syn-hematology_oncology-00024#6]`
>
> **She reported no prior episodes of thromboembolism.** `[syn-hematology_oncology-00024#7]`
>
> Hypertension, hyperlipidemia. `[syn-hematology_oncology-00024#9]`

**Round 0** — OTHER 3 · HISTORY 2

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | OTHER | medium | Pertinent negative in HPI narrative; HISTORY defensible. |
| Primary-care physician | OTHER | medium | HPI negative history statement; no condition or action. |
| Consulting specialist | HISTORY | medium | Negative past history of thromboembolism; background only. |
| Clinical pharmacist | HISTORY | medium | Negative past history of thromboembolism. |
| Transitions-of-care nurse | OTHER | medium | HPI pertinent negative, no recommendation. |

**Round 1** — HISTORY 4 · OTHER 1

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | OTHER | no | Counter (HISTORY): negative past history of thromboembolism. Not moved: it records no pre-existing condition, drug or procedure (§3.2 HISTORY); it is an HPI pertinent negative for classifying this first VTE, like the preceding risk-factor negatives; HPI narrative is OTHER, and §7's HISTORY row covers history-section entries. |
| Primary-care physician | HISTORY | yes | Changed from OTHER (HPI pertinent negative). The content is past medical history, no prior VTE, like negative PMH entries such as no prior malignancies (§7, HISTORY); §7's negative-ROS row concerns current symptoms, and HPI placement does not decide. It also marks a first VTE event. |
| Consulting specialist | HISTORY | no | Strongest counter: an HPI pertinent negative is narrative, not a pre-existing condition (OTHER). Not moved: its content is past medical history, absence of prior VTE, the same content as negative PMH entries labelled HISTORY (§7); §7's negative-ROS row covers current symptoms. Content, not HPI placement, decides. |
| Clinical pharmacist | HISTORY | no | Strongest counter: an HPI pertinent negative is narrative (OTHER). But the content is past medical history, a negative entry like 'no prior malignancies' (§7 row 1, HISTORY); §7's negative-ROS row concerns current symptoms, and HPI placement does not change content (home drugs in HPI stay HISTORY). |
| Transitions-of-care nurse | HISTORY | yes | My OTHER treated it as an HPI pertinent negative. But its content is past medical history (no prior VTE), like the negative PMH entries that §7 makes HISTORY (§3.2); content, not section, decides. Unlike negative ROS items (§7 OTHER), it concerns pre-existing conditions, not current symptoms. |

**Round 2** — HISTORY 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | HISTORY | yes | Changed from OTHER. My case was an HPI pertinent negative, not a pre-existing condition. But negative past-history entries ('no prior malignancies') are HISTORY under §7 row 1, and content, not HPI placement, decides, as with home drugs in HPI; §7's negative-ROS row concerns current symptoms, not prior VTE. |
| Primary-care physician | HISTORY | no | Strongest counter (hospitalist): an HPI pertinent negative records no pre-existing condition, so it is narrative (OTHER). Not moved: its content is past medical history, absent prior VTE, like negative PMH entries labelled HISTORY (§7 row 1). Content, not HPI placement, decides, as for home drugs in HPI. |
| Consulting specialist | HISTORY | no | Strongest counter: it asserts no pre-existing condition, and §7's HISTORY row covers history-section entries, so as an HPI pertinent negative it is OTHER. Not moved: history includes negatives (non-smoker, NKDA); 'no prior VTE' is past-medical-history content (§3.2, §7), not a current symptom (negative-ROS row). |
| Clinical pharmacist | HISTORY | no | Strongest counter: an HPI pertinent negative is narrative, not a pre-existing condition (§3.2). Not moved: its content is past medical history, a negative entry like 'no prior malignancies' (§7 row 1, HISTORY); placement doesn't decide (home aspirin in HPI stays HISTORY), and §7's negative-ROS row concerns current symptoms. |
| Transitions-of-care nurse | HISTORY | no | Strongest counter (hospitalist): an HPI pertinent negative records no pre-existing condition, so OTHER. Not moved: its content is past medical history (no prior VTE), like negative PMH entries such as 'no prior malignancies' (§7, HISTORY); negative-ROS items concern current symptoms, and HPI placement does not decide (§3.2). |

**Outcome:** HISTORY — all five judges agree; differs from the round-0 majority label.

## 2. Score 6: round-0 minority view (DONE_INPATIENT, 2 of 5) convinced the majority (+3); consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-pulmonology-00081-36"></a>

### [syn-pulmonology-00081#36] → DONE_INPATIENT

Note `syn-pulmonology-00081` · section: CTPA · outcome **DONE_INPATIENT** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: OTHER · dataset: DONE_INPATIENT

Context:

> • Labs: creatinine 0.8 mg/dL, hemoglobin 13.8 g/dL, platelets 245 ×109/L. `[syn-pulmonology-00081#35]`
>
> **• Weight 82 kg. bilateral lower-extremity venous duplex on day 1.** `[syn-pulmonology-00081#36]`
>
> • Acute PE with low-risk hemodynamic profile, confirmed by imaging, and normal right-heart strain markers. normal RV size and function on echocardiography with normal troponin and BNP. `[syn-pulmonology-00081#38]`

**Round 0** — OTHER 3 · DONE_INPATIENT 2

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | OTHER | medium | Weight and duplex data, no decision (§7). |
| Primary-care physician | OTHER | medium | Weight and test mention, data only. |
| Consulting specialist | DONE_INPATIENT | medium | Duplex performed day 1 this admission; weight is data. |
| Clinical pharmacist | OTHER | medium | Weight and test date, data without decision. |
| Transitions-of-care nurse | DONE_INPATIENT | medium | Weight plus duplex performed on day 1 of this admission. |

**Round 1** — DONE_INPATIENT 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | DONE_INPATIENT | yes | Counter (OTHER, my round 0): a data line without a decision (§7). Changed: §7 fits only the weight; the duplex part reports no finding, just a test performed on hospital day 1, which §3.2 defines as DONE_INPATIENT, and the specific label beats residual OTHER. |
| Primary-care physician | DONE_INPATIENT | yes | Changed from OTHER, whose best case is a data line without a decision (§7). But the duplex clause gives no result; it records a test performed on day 1 of this admission, matching DONE_INPATIENT (§3.2). The weight is redundant data, not the substance. |
| Consulting specialist | DONE_INPATIENT | no | Strongest counter: weight and a dated test are data without a decision (§7 OTHER). Not moved: the fragment reports no finding, only that a venous duplex was performed on day 1 of this admission, the §3.2 DONE_INPATIENT definition; the weight is residual data, so the specific label wins. |
| Clinical pharmacist | DONE_INPATIENT | yes | Changed. My 'data without decision' reading (§7) fits the weight, but the duplex fragment reports no finding: it only records a test performed on hospital day 1 of this admission, which §3.2 defines as DONE_INPATIENT. That specific content outweighs the incidental weight; OTHER is residual. |
| Transitions-of-care nurse | DONE_INPATIENT | no | Opposing view: weight and test date are data without decision (§7 OTHER). Not moved: §7's OTHER row covers values and findings; the duplex clause reports no finding, only that the test was performed on day 1 of this admission, which is §3.2 DONE_INPATIENT. The weight adds nothing actionable. |

**Outcome:** DONE_INPATIENT — all five judges agree; differs from the round-0 majority label.

## 3. Score 6: binary dispute in round 0 (+3); consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-infectious-disease-00038-19"></a>

### [syn-infectious_disease-00038#19] → CRITICAL/MED_START

Note `syn-infectious_disease-00038` · section: ASSESSMENT · outcome **CRITICAL/MED_START** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: CRITICAL/MED_START · dataset: CRITICAL/MED_START

Context:

> No crystals on polarized microscopy of the synovial fluid. `[syn-infectious_disease-00038#18]`
>
> **Cefazolin 2 g IV every 8 hours since the tissue cultures grew MSSA.** `[syn-infectious_disease-00038#19]`
>
> • MSSA prosthetic joint infection of the right knee. `[syn-infectious_disease-00038#21]`

**Round 0** — CRITICAL 4 · DONE_INPATIENT 1

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | DONE_INPATIENT | medium | Current inpatient IV therapy (§7); post-discharge course stated separately. |
| Primary-care physician | CRITICAL/MED_START | low | A1: cefazolin started this admission continues via PICC; IV-only exception arguable. |
| Consulting specialist | CRITICAL/MED_START | low | A1: new cefazolin continues via PICC after discharge; DONE_INPATIENT defensible. |
| Clinical pharmacist | CRITICAL/MED_START | low | A1: injectable started this admission, continues via PICC; §7 inpatient-list reading conflicts. |
| Transitions-of-care nurse | CRITICAL/MED_START | low | A1: new cefazolin continues via PICC after discharge; worded as current therapy. |

**Round 1** — CRITICAL 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | CRITICAL/MED_START | yes | Counter (my round 0): current inpatient IV therapy (§7), A1's IV-only exception, PICC course stated separately. Changed: cefazolin is new this admission and continues via PICC after discharge, so it does not end in hospital (v1.2.1 note); A1 applies wherever it appears, including current-medication lists. |
| Primary-care physician | CRITICAL/MED_START | no | Strongest counter: current inpatient IV therapy (§7), post-discharge course stated separately, A1's IV-only exception. But A1 covers injectables started this admission wherever they appear, including current-medication lists; cefazolin continues via PICC after discharge, so it is not hospital-only IV therapy (§4 rule 6). Kept. |
| Consulting specialist | CRITICAL/MED_START | no | Strongest counter: current inpatient IV therapy (§7), A1's IV-only exception, and the PICC course is stated separately. Not moved: A1 applies wherever a new drug meant to continue appears, including current-medication mentions; the IV-only exception covers therapy ending in hospital, whereas this cefazolin continues via PICC after discharge. |
| Clinical pharmacist | CRITICAL/MED_START | no | Strongest counter (hospitalist): worded as current inpatient IV therapy (§7), discharge course stated separately, and A1 exempts IV-only therapy. But A1 applies wherever a new continuing drug appears, current-medication lists included; this cefazolin continues via PICC after discharge, so the exemption for IV therapy ending in hospital fails. |
| Transitions-of-care nurse | CRITICAL/MED_START | no | Strongest counter (hospitalist): current inpatient IV therapy, §7 inpatient-list row and A1's IV-only exception. Not moved: A1 applies wherever the drug appears, including current-medication mentions; cefazolin is new this admission and continues via PICC after discharge (#24), so it is not IV therapy confined to hospital. |

**Outcome:** CRITICAL/MED_START — all five judges agree.

## 4. Score 6: round-0 minority view (DONE_INPATIENT, 2 of 5) convinced the majority (+3); consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-pulmonology-00073-4"></a>

### [syn-pulmonology-00073#4] → DONE_INPATIENT

Note `syn-pulmonology-00073` · section: HPI · outcome **DONE_INPATIENT** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: OTHER · dataset: OTHER

Context:

> Acute pulmonary embolism diagnosed post-operatively; need anticoagulation plan and follow-up. `[syn-pulmonology-00073#2]`
>
> **The patient is a 49-year-old woman postoperative day 4 from laparoscopic sigmoid colectomy.** `[syn-pulmonology-00073#4]`
>
> She developed dyspnea and tachypnea; CT pulmonary angiography demonstrated bilateral segmental and subsegmental emboli with RV/LV ratio 0.9. `[syn-pulmonology-00073#5]`

**Round 0** — OTHER 3 · DONE_INPATIENT 2

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | OTHER | medium | HPI opener; surgery this admission makes DONE_INPATIENT defensible. |
| Primary-care physician | OTHER | medium | HPI context line; surgery mentioned as background, no action. |
| Consulting specialist | OTHER | medium | HPI context: postoperative status this admission. |
| Clinical pharmacist | DONE_INPATIENT | medium | Colectomy performed this admission; HPI context. |
| Transitions-of-care nurse | DONE_INPATIENT | medium | Colectomy performed this admission; HPI context, OTHER defensible. |

**Round 1** — DONE_INPATIENT 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | DONE_INPATIENT | yes | Counter (OTHER, my round 0): an HPI opener whose surgery is mere context. Changed: beyond age and sex, its content is a procedure performed during this admission (POD 4 colectomy), which §3.2 defines as DONE_INPATIENT; OTHER is the residual 'everything else' and should yield to the specific label. |
| Primary-care physician | DONE_INPATIENT | yes | Changed from OTHER (HPI context line). Its substance is a procedure performed this admission, colectomy on postoperative day 4, which §3.2 defines as DONE_INPATIENT; HPI placement does not make it OTHER, as with other in-admission treatments narrated in an HPI. |
| Consulting specialist | DONE_INPATIENT | yes | Strongest counter (my round 0): an HPI opener giving clinical context is narrative (OTHER). Moved: it states a procedure performed during this admission (colectomy, now postoperative day 4), the §3.2 DONE_INPATIENT definition; HPI narrative of in-admission treatment is DONE_INPATIENT, as the guideline's furosemide example shows. OTHER is residual. |
| Clinical pharmacist | DONE_INPATIENT | no | Strongest counter: an HPI opener giving context is OTHER. But its only clinical event is the colectomy performed during this admission (postoperative day 4), which §3.2 defines as DONE_INPATIENT; HPI placement does not turn a completed in-hospital procedure into narrative, just as home drugs in HPI stay HISTORY. |
| Transitions-of-care nurse | DONE_INPATIENT | no | Opposing view: an HPI opener giving context, OTHER. Not moved: beyond age and sex, its only content is a procedure performed during this admission (colectomy four days ago), which matches §3.2 DONE_INPATIENT; OTHER is the residual category. No post-discharge action under either label. |

**Outcome:** DONE_INPATIENT — all five judges agree; differs from the round-0 majority label.

## 5. Score 5: 3 rounds (+2); consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-neurology-00293-4"></a>

### [syn-neurology-00293#4] → DONE_INPATIENT

Note `syn-neurology-00293` · section: CONSULTATION - NEUROLOGY SERVICE · outcome **DONE_INPATIENT** (`panel:consensus_r3`, 3 deliberation rounds) · round-0 majority: DONE_INPATIENT · dataset: DONE_INPATIENT

Context:

> Her daughter reports a 2-3 year history of progressive short-term memory loss and instances of getting lost while driving. `[syn-neurology-00293#3]`
>
> **Bedside MoCA performed on hospital day 3 status-post found wandering yielded a score of 16/30, demonstrating impaired delayed recall and orientation with preserved attention.** `[syn-neurology-00293#4]`
>
> Past Medical History: Hypertension, hyperlipidemia. `[syn-neurology-00293#5]`

**Round 0** — DONE_INPATIENT 3 · OTHER 2

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | DONE_INPATIENT | medium | Cognitive test performed on hospital day 3; result only. |
| Primary-care physician | OTHER | high | Test result without decision (§7). |
| Consulting specialist | OTHER | medium | Cognitive test result without a decision (§7). |
| Clinical pharmacist | DONE_INPATIENT | medium | Cognitive test performed on hospital day 3; result statement also defensible as OTHER. |
| Transitions-of-care nurse | DONE_INPATIENT | medium | Cognitive test already performed on hospital day 3; result only. |

**Round 1** — DONE_INPATIENT 3 · OTHER 2

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | DONE_INPATIENT | no | Strongest counter: §7 maps results without a decision to OTHER. Not moved: the statement explicitly frames the MoCA as a test performed on hospital day 3, which §3.2 defines as DONE_INPATIENT; the score is attached but nothing continues after discharge (outpatient neuropsychological testing is separate). |
| Primary-care physician | OTHER | no | Strongest counter: the test was performed on hospital day 3, fitting DONE_INPATIENT (§3.2). But the main clause reports the result (score, domain profile), a finding without a decision; §7 puts in-hospital results in OTHER, else every inpatient result would be DONE_INPATIENT. Kept. |
| Consulting specialist | DONE_INPATIENT | yes | Strongest counter (my round 0): a test result without a decision is OTHER (§7). Moved: the statement explicitly reports a test performed on hospital day 3, the §3.2 DONE_INPATIENT definition; §7's OTHER row fits bare result lines. A completed in-hospital screen, unlike the outpatient neuropsychological testing. |
| Clinical pharmacist | DONE_INPATIENT | no | Strongest counter: §7 treats test values without a decision as OTHER. But the statement explicitly reports a test performed on hospital day 3 of this admission, which §3.2 defines as DONE_INPATIENT; the score details that completed in-hospital test, and OTHER is only the residual category. |
| Transitions-of-care nurse | OTHER | yes | Strongest case for my old DONE_INPATIENT: a test performed on hospital day 3 (§3.2). But the main clause reports a score and its interpretation; §7 makes test results without a decision OTHER, and dating a result to this admission does not change that, as with in-house labs. |

**Round 2** — DONE_INPATIENT 4 · OTHER 1

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | DONE_INPATIENT | no | Strongest counter: §7 makes results without a decision OTHER, or every in-house result becomes DONE_INPATIENT. Not moved: this statement explicitly asserts a test performed on hospital day 3, the §3.2 DONE_INPATIENT definition; OTHER is the residual label, and §7's row fits bare data lines, not narrated completed tests. |
| Primary-care physician | DONE_INPATIENT | yes | Strongest counter (my round-1 view): §7 makes results without a decision OTHER. Moved: the statement explicitly reports a test performed on hospital day 3, the §3.2 DONE_INPATIENT definition; OTHER is residual. §7's row fits bare lab, vital or imaging lines, not a dated, completed bedside screen. |
| Consulting specialist | OTHER | yes | Strongest counter: §3.2 makes tests performed this admission DONE_INPATIENT, as stated here. Moved back: the main clause reports a score and its interpretation, a result without decision (§3.2, §7: OTHER); in-house results are labelled by content (cf. RULED_OUT's CT-angiography example), not by dating. |
| Clinical pharmacist | DONE_INPATIENT | no | Strongest counter: §7 makes results without a decision OTHER, however dated. Not moved: §7's rows and examples are bare result lines; this statement explicitly reports a test performed on hospital day 3, the literal §3.2 DONE_INPATIENT definition, and the score details that completed test; OTHER is residual. |
| Transitions-of-care nurse | DONE_INPATIENT | yes | Strongest counter (my round 1): §7 makes results without a decision OTHER. Moved back: it reports a bedside test performed on hospital day 3, the §3.2 DONE_INPATIENT definition; OTHER is residual, and §7's row covers lab, vital and imaging data, not an administered test explicitly dated to this stay. |

**Round 3** — DONE_INPATIENT 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | DONE_INPATIENT | no | Strongest counter: §3.2 and §7 make results without a decision OTHER, and in-house tests are labelled by content (CTA-excluded PE is RULED_OUT). Not moved: RULED_OUT is a specific label; OTHER is residual. This statement explicitly reports a test performed on hospital day 3, matching §3.2 DONE_INPATIENT nearly verbatim. |
| Primary-care physician | DONE_INPATIENT | no | Strongest counter (specialist): the main clause is a result, and in-house results are labelled by content, as RULED_OUT shows. Not moved: RULED_OUT is a specific label, OTHER residual; §7's row names lab, vital, imaging lines. A bedside test explicitly performed on hospital day 3 fits §3.2 DONE_INPATIENT. |
| Consulting specialist | DONE_INPATIENT | yes | Strongest counter (my round-2 view): §3.2/§7 make results without a decision OTHER. Moved: this reports a test explicitly performed on hospital day 3, the literal §3.2 DONE_INPATIENT definition, which names tests; §7's row covers lab, vital and imaging data lines; residual OTHER yields to a fitting specific label. |
| Clinical pharmacist | DONE_INPATIENT | no | Strongest counter: results without a decision are OTHER by content, not dating (§7; cf. RULED_OUT's CT-angiography example). Not moved: RULED_OUT is a specific label, OTHER residual. This statement explicitly asserts a test performed on hospital day 3, literally §3.2 DONE_INPATIENT; §7's row fits bare data lines. |
| Transitions-of-care nurse | DONE_INPATIENT | no | Strongest counter (specialist): a score is a result without decision (§7: OTHER); RULED_OUT's example labels in-house tests by content. Not moved: that shows a specific label prevailing, not residual OTHER; §7 fits bare data lines (#19); this explicitly reports a test performed on hospital day 3, §3.2 DONE_INPATIENT. |

**Outcome:** DONE_INPATIENT — all five judges agree.

## 6. Score 3: consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-infectious-disease-00014-8"></a>

### [syn-infectious_disease-00014#8] → OTHER

Note `syn-infectious_disease-00014` · section: HISTORY OF PRESENT ILLNESS · outcome **OTHER** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: OTHER · dataset: DONE_INPATIENT

Context:

> She has received ceftriaxone 2 g IV every 24 hours since admission. `[syn-infectious_disease-00014#7]`
>
> **Neurosurgery evaluation this week favored nonoperative management.** `[syn-infectious_disease-00014#8]`
>
> Clinical workup has focused on the spinal pathology and the source of bacteremia. `[syn-infectious_disease-00014#9]`

**Round 0** — OTHER 4 · DONE_INPATIENT 1

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | OTHER | medium | Narrative of inpatient neurosurgery opinion; no post-discharge action. |
| Primary-care physician | OTHER | medium | Narrative of another team's inpatient assessment; no post-discharge action. |
| Consulting specialist | OTHER | medium | Narrative of inpatient surgical opinion; no post-discharge action. |
| Clinical pharmacist | OTHER | medium | Narrative of inpatient consult opinion, no action for PCP. |
| Transitions-of-care nurse | DONE_INPATIENT | medium | Inpatient neurosurgery evaluation already completed; no post-discharge action. |

**Round 1** — OTHER 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | OTHER | no | Counter (DONE_INPATIENT): the neurosurgery evaluation was completed this admission. Not moved: a consult opinion is not a treatment, procedure or test (§3.2); the content is another team's management impression (§4 rule 8), with no post-discharge action (§2); the neurosurgery clinic follow-up is a separate statement. |
| Primary-care physician | OTHER | no | Strongest counter: the neurosurgery evaluation was completed this admission (DONE_INPATIENT). But a consult evaluation is not a treatment, procedure or test; its content is another team's management opinion, an impression (§4 rule 8), with no post-discharge action for the PCP (§2). Kept. |
| Consulting specialist | OTHER | no | Strongest counter: the neurosurgery evaluation was completed in hospital (DONE_INPATIENT). Not moved: a consultative opinion is not a treatment, procedure or test (§3.2); its content is an assessment (§4 rule 8). A5 does not apply: no post-discharge avoidance; outpatient reassessment is the neurosurgery clinic item. |
| Clinical pharmacist | OTHER | no | Strongest counter (nurse): the evaluation was completed in hospital, so DONE_INPATIENT. But a consult opinion is not a treatment, procedure or test (§3.2); its content, favouring nonoperative management, is another team's impression in HPI narrative (§4 rule 8). No post-discharge action follows from it. |
| Transitions-of-care nurse | OTHER | yes | My DONE_INPATIENT rested on the evaluation being completed this admission. But a consult opinion is not a treatment, procedure or test (§3.2); its content is another team's management impression, OTHER under §4 rule 8. Not A5: it reports an inpatient opinion, not a recommendation against a post-discharge treatment. |

**Outcome:** OTHER — all five judges agree.

## 7. Score 3: consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-psychiatry-00059-11"></a>

### [syn-psychiatry-00059#11] → OTHER

Note `syn-psychiatry-00059` · section: HPI · outcome **OTHER** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: OTHER · dataset: HISTORY

Context:

> Past Psychiatric History: Schizophrenia, stable on ziprasidone prior to admission. `[syn-psychiatry-00059#10]`
>
> **ECG 2 years ago showed a QTc of 445 ms.** `[syn-psychiatry-00059#11]`
>
> Past Medical History: Obesity (BMI 31), dyslipidemia (LDL 118 mg/dL), pre-diabetes (HbA1c 5.6%). `[syn-psychiatry-00059#12]`

**Round 0** — OTHER 4 · HISTORY 1

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | OTHER | medium | Prior ECG result, data without decision (§7). |
| Primary-care physician | OTHER | medium | Prior ECG result, baseline data (§7). |
| Consulting specialist | OTHER | medium | Prior ECG result; data without decision (§7). |
| Clinical pharmacist | OTHER | medium | Prior ECG result, data without decision (§7). |
| Transitions-of-care nurse | HISTORY | medium | Baseline ECG from years before admission, within past history. |

**Round 1** — OTHER 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | OTHER | no | Counter (HISTORY): a pre-admission baseline sitting in the past-history paragraph. Not moved: HISTORY covers pre-existing conditions, drugs, procedures, allergies, social/family history; this is an old ECG measurement, and §3.2/§7 put test values without a decision under OTHER whatever their date. |
| Primary-care physician | OTHER | no | Strongest counter: a pre-admission baseline ECG belongs to past history (HISTORY). But HISTORY covers conditions, medications, procedures, allergies and social/family history; a prior test value is data without a decision (§7), like the other ECG values. Not moved. |
| Consulting specialist | OTHER | no | Strongest counter: a pre-admission baseline in the past-history block is HISTORY. Not moved: HISTORY covers conditions, medications, procedures, allergies, social/family history; an old ECG value is a test result without a decision, which §7 labels OTHER whatever its date. It sets a baseline, not a pre-existing diagnosis. |
| Clinical pharmacist | OTHER | no | Strongest counter (nurse): a baseline ECG from two years before admission is past history. But HISTORY covers conditions, medications, procedures, allergies and social/family history; a prior test value without a decision is data (§7) whatever its date, and the baseline-risk inference belongs to the impression. |
| Transitions-of-care nurse | OTHER | yes | I chose HISTORY because the ECG predates admission and sits beside past history. But HISTORY covers conditions, medications, procedures, allergies and social/family history; a prior test value is a result without decision, OTHER by §3.2 and §7. The baseline is comparison data, not a pre-existing diagnosis. |

**Outcome:** OTHER — all five judges agree.

## 8. Score 3: consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-psychiatry-00059-14"></a>

### [syn-psychiatry-00059#14] → HISTORY

Note `syn-psychiatry-00059` · section: HPI · outcome **HISTORY** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: HISTORY · dataset: OTHER

Context:

> No prior cardiac disease. `[syn-psychiatry-00059#13]`
>
> **Medications on Admission: Ziprasidone 80 mg PO BID, ondansetron PRN, intravenous fluids.** `[syn-psychiatry-00059#14]`
>
> Allergies: No known drug allergies. `[syn-psychiatry-00059#15]`

**Round 0** — HISTORY 4 · DONE_INPATIENT 1

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | HISTORY | medium | Admission medication list, chiefly home ziprasidone; no new drug. |
| Primary-care physician | HISTORY | medium | Admission list led by home ziprasidone; inpatient PRN and fluids mixed in. |
| Consulting specialist | DONE_INPATIENT | low | Admission list mixes home ziprasidone with inpatient PRN and IV fluids (§7). |
| Clinical pharmacist | HISTORY | medium | Admission medication list led by home ziprasidone; includes inpatient items. |
| Transitions-of-care nurse | HISTORY | medium | Admission medication list, mainly home ziprasidone (§7). |

**Round 1** — HISTORY 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | HISTORY | no | Counter (DONE_INPATIENT): PRN ondansetron and IV fluids are inpatient items (§7 current inpatient list). Not moved: 'Medications on Admission' is the pre-admission list, and its key entry is the unchanged home ziprasidone (§7 home list, A2, §4 rule 7); the inpatient extras are incidental and end in hospital. |
| Primary-care physician | HISTORY | no | Strongest counter: IV fluids and PRN ondansetron make this an inpatient list (§7, DONE_INPATIENT). But it is the admission list whose substantive entry is home ziprasidone, a pre-admission drug (§3.2, §7 home list); the inpatient items are incidental. Kept; DONE_INPATIENT defensible. |
| Consulting specialist | HISTORY | yes | Strongest counter (my round 0): PRN ondansetron and IV fluids make it an inpatient list (§7 DONE_INPATIENT). Moved: it is the admission list, not a current inpatient list, and its principal entry is unchanged home ziprasidone (§7 home list, rule 7, A2); the supportive items are incidental. |
| Clinical pharmacist | HISTORY | no | Strongest counter (consultant): ondansetron PRN and IV fluids make this an inpatient list, so DONE_INPATIENT (§7). But 'Medications on Admission' denotes the pre-admission list, and its principal entry is the long-standing home ziprasidone (§7 home list, HISTORY); no rule gives the incidental inpatient items precedence. |
| Transitions-of-care nurse | HISTORY | no | Strongest counter: ondansetron PRN and IV fluids are inpatient items, pointing to §7's current-inpatient-list row (DONE_INPATIENT). Not moved: 'medications on admission' is the pre-admission list, led by home ziprasidone taken before admission (§7 HISTORY); rule 1 settles only critical mixes, so the dominant home drug decides. |

**Outcome:** HISTORY — all five judges agree.

## 9. Score 3: consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-cardiology-00276-14"></a>

### [syn-cardiology-00276#14] → OTHER

Note `syn-cardiology-00276` · section: PAST MEDICAL HISTORY · outcome **OTHER** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: OTHER · dataset: HISTORY

Context:

> • Depression `[syn-cardiology-00276#13]`
>
> **• Hypokalemia (current)** `[syn-cardiology-00276#14]`
>
> • Hypomagnesemia (current) `[syn-cardiology-00276#15]`

**Round 0** — OTHER 4 · HISTORY 1

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | OTHER | medium | Current acute diagnosis, not pre-existing (rule 8). |
| Primary-care physician | OTHER | medium | Current acute problem, not pre-existing (§4 rule 8). |
| Consulting specialist | HISTORY | low | PMH entry (§7) but marked current; OTHER defensible. |
| Clinical pharmacist | OTHER | medium | Current electrolyte diagnosis despite PMH list placement. |
| Transitions-of-care nurse | OTHER | medium | Marked current: acute diagnosis, not pre-existing (rule 8). |

**Round 1** — OTHER 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | OTHER | no | Counter (HISTORY): it is an entry of the PMH list (§7). Not moved: tagged '(current)' and attributed in the assessment to this admission's GI losses, it is an acute diagnosis, not a pre-existing condition (§3.2 HISTORY); acute diagnoses are OTHER (§4 rule 8). |
| Primary-care physician | OTHER | no | Strongest counter: it is an entry of the past medical history list (§7, HISTORY). But HISTORY means pre-existing; this item is marked current and is the acute GI-loss derangement of this admission, a current diagnosis (§4 rule 8). List placement does not make it pre-existing. |
| Consulting specialist | OTHER | yes | Strongest counter (my round 0): an entry in the past medical history list is HISTORY (§7). Moved: HISTORY means pre-existing; '(current)' and the note's acute GI losses make this an active diagnosis of this admission, which is OTHER (§4 rule 8). Placement does not override content. |
| Clinical pharmacist | OTHER | no | Strongest counter (consultant): a PMH-list entry is HISTORY under §7. But the note marks it '(current)': acute hypokalaemia from this admission's GI losses, not the pre-existing condition §3.2 HISTORY requires. A current diagnosis is OTHER (§4 rule 8); here content outweighs list placement. |
| Transitions-of-care nurse | OTHER | no | Opposing view (consultant): a PMH-list entry, HISTORY by §7. Not moved: HISTORY means a pre-existing condition (§3.2), and the note marks this hypokalemia as current, caused by this admission's GI losses; a current diagnosis is OTHER under §4 rule 8, whatever list it sits in. |

**Outcome:** OTHER — all five judges agree.

## 10. Score 3: consensus reached (+1); most arguments cite a guideline rule (+1); every argument within the word limit (+1)

<a id="s-syn-cardiology-00276-15"></a>

### [syn-cardiology-00276#15] → OTHER

Note `syn-cardiology-00276` · section: PAST MEDICAL HISTORY · outcome **OTHER** (`panel:consensus_r1`, 1 deliberation round) · round-0 majority: OTHER · dataset: HISTORY

Context:

> • Hypokalemia (current) `[syn-cardiology-00276#14]`
>
> **• Hypomagnesemia (current)** `[syn-cardiology-00276#15]`
>
> • Citalopram 40 mg daily (currently held) `[syn-cardiology-00276#17]`

**Round 0** — OTHER 4 · HISTORY 1

| judge | label | confidence | reason |
|---|---|---|---|
| Hospitalist | OTHER | medium | Current acute diagnosis, not pre-existing (rule 8). |
| Primary-care physician | OTHER | medium | Current acute problem, not pre-existing (§4 rule 8). |
| Consulting specialist | HISTORY | low | PMH entry (§7) but marked current; OTHER defensible. |
| Clinical pharmacist | OTHER | medium | Current electrolyte diagnosis despite PMH list placement. |
| Transitions-of-care nurse | OTHER | medium | Marked current: acute diagnosis, not pre-existing (rule 8). |

**Round 1** — OTHER 5

| judge | label | changed | argument |
|---|---|---|---|
| Hospitalist | OTHER | no | Counter (HISTORY): listed under PMH (§7). Not moved: marked '(current)' and explained in the assessment as acute GI loss this admission, so it is a current diagnosis, not a pre-existing condition as §3.2 requires for HISTORY; diagnoses are OTHER (§4 rule 8). |
| Primary-care physician | OTHER | no | Strongest counter: it is an entry of the past medical history list (§7, HISTORY). But HISTORY means pre-existing; this item is marked current and is the acute GI-loss derangement of this admission, a current diagnosis (§4 rule 8). List placement does not make it pre-existing. |
| Consulting specialist | OTHER | yes | Strongest counter (my round 0): a past medical history entry is HISTORY (§7). Moved: HISTORY requires a pre-existing condition; '(current)' and the acute GI losses in the assessment make hypomagnesemia an active diagnosis of this admission, OTHER under §4 rule 8. Section placement does not override content. |
| Clinical pharmacist | OTHER | no | Strongest counter (consultant): a PMH-list entry is HISTORY under §7. But the note marks it '(current)': acute hypomagnesaemia from this admission's GI losses, not the pre-existing condition §3.2 HISTORY requires. A current diagnosis is OTHER (§4 rule 8); here content outweighs list placement. |
| Transitions-of-care nurse | OTHER | no | Opposing view (consultant): a PMH-list entry, HISTORY by §7. Not moved: HISTORY means a pre-existing condition (§3.2), and the note marks this hypomagnesemia as current, caused by this admission's GI losses; a current diagnosis is OTHER under §4 rule 8, whatever list it sits in. |

**Outcome:** OTHER — all five judges agree.

