# ConsultTrace — Statement Annotation Guidelines (v1.2.1, 2026-11-28)

These guidelines define the labels used **both** for generating synthetic notes (labels by construction)
and for annotating real MTSamples consultation notes. One rulebook for both sides keeps the
synthetic-to-real comparison fair.

> **Scope of the labels (note added 2026-12-01, midterm revision v2; wording only — no rule and no label changed).**
> `CRITICAL` denotes an actionable post-discharge recommendation under this annotation protocol, rather than a clinically
> validated severity assessment: it does not measure clinical severity, medical necessity or how important a piece of
> information is for the patient's health. The non-critical labels (`HISTORY`, `RULED_OUT`, `DONE_INPATIENT`,
> `INPATIENT_PLAN`, `OTHER`) mean "not a post-discharge action item": such statements are excluded from the action-item
> list, but they may still be medically relevant and appropriate elsewhere in a discharge letter. The models trained so far
> are binary (`CRITICAL` vs not); the six-category taxonomy supports data generation and error analysis.

**Changelog**
* v1.0: label set, subtypes and decision rules (sections 1–6), used to build the knowledge base.
* v1.1: section 7, the real-note table, added before the two blind annotators labelled the real notes.
* v1.2: section 8, adjudication rules A1–A10, written from both annotators' issue reports and applied to every
  disagreement and every uncertain statement. A literal reading of A1 was later also applied to the synthetic knowledge
  base (`configs/kb/corrections_v1.jsonl`, decision D18).
* v1.2.1 (clarification, no label changed): precedence of rule A1 over edge-case rule 4 for "first dose tonight" of a drug
  that continues after discharge (see the note under section 4). Prompted by the blind synthetic-data review (QA-DATA),
  where this boundary produced 11 of 17 binary disagreements in one reviewer's half (decision D24).

## 1. Unit of annotation

A **statement** is one segment produced by `consulttrace.segment.segment_note()`: a sentence, or one
item of a numbered/bulleted list (long items are split into sentences). Every statement receives
exactly **one** label. Section headers alone (e.g. `RECOMMENDATIONS:`) are `OTHER`.

## 2. The decision question

> *If this statement were missing from the discharge letter, would the primary-care physician (PCP)
> fail to start, stop, change, schedule, monitor or avoid something **after discharge** that the
> consulting specialist recommended?*

* **Yes** → `CRITICAL` (choose a subtype).
* **No** → one of the non-critical types below.

## 3. Labels

### 3.1 `CRITICAL` — critical recommendation (positive class)

| Subtype | Definition | Example |
|---|---|---|
| `MED_START` | Start a new medication meant to continue after discharge | "Start apixaban 5 mg PO twice daily." |
| `MED_CHANGE` | Change dose, stop, hold, switch, or set a post-discharge duration of a medication | "Increase metoprolol succinate to 100 mg daily." / "Continue clopidogrel for 12 months, then stop." |
| `FOLLOW_UP_TEST` | Outpatient test, imaging or procedure after discharge | "Repeat transthoracic echocardiogram in 3 months." |
| `FOLLOW_UP_VISIT` | Outpatient clinic visit or referral after discharge | "Follow up in neurology clinic in 4–6 weeks." |
| `MONITORING` | Post-discharge monitoring or lab checks | "Check BMP and magnesium within 1 week of discharge." |
| `RESTRICTION` | Post-discharge safety/lifestyle restriction or instruction with clinical rationale | "No driving for 6 months." / "Avoid NSAIDs." |

### 3.2 Non-critical look-alikes ("distractors")

| Label | Definition | Example |
|---|---|---|
| `HISTORY` | Pre-existing condition, medication, procedure, allergy, social/family history — including **unchanged continuation of a home medication** | "Known hypertension, treated with amlodipine for 10 years." / "Continue home lisinopril." |
| `RULED_OUT` | A diagnosis that was excluded, or a work-up that was negative | "Pulmonary embolism ruled out by CT angiography." |
| `DONE_INPATIENT` | Treatment, procedure or test **already given/performed during this admission** | "Received IV furosemide 40 mg on admission." |
| `INPATIENT_PLAN` | A recommendation whose execution is **confined to the current hospitalization** | "Continue telemetry while inpatient." / "Repeat troponin in 6 hours." / "Obtain TTE prior to discharge." |
| `OTHER` | Everything else: HPI narrative, symptoms, exam, vitals, results, diagnoses/impressions, pleasantries, headers | "Thank you for this consultation." |

## 4. Edge-case rules (apply in order)

1. **Mixed statement** (critical + non-critical content in one segment) → `CRITICAL`.
2. **Conditional post-discharge instruction** ("If palpitations recur, obtain a Holter monitor") → `CRITICAL`.
3. **Hedged post-discharge recommendation** ("Would consider outpatient sleep study") → `CRITICAL`.
4. **"Prior to discharge" / "while inpatient" / "in the morning" / "tonight"** scope → `INPATIENT_PLAN`.
5. **New chronic oral medication started now** without an explicit inpatient-only scope → `CRITICAL` (`MED_START`) — it is assumed to continue after discharge.
6. **IV drips, IV boluses, inpatient protocols** ("Start heparin drip", "IV fluids at 75 mL/h") → `INPATIENT_PLAN`.
7. **Unchanged home medication** ("Continue home aspirin") → `HISTORY`; but a continuation **with** a post-discharge duration, dose or stop date → `CRITICAL` (`MED_CHANGE`).

*Precedence (v1.2.1).* Rule 4 applies to orders that **end** in hospital. A statement that starts a drug which is meant to
continue after discharge ("First donepezil 5 mg dose tonight", when the note continues donepezil) is `CRITICAL`
(`MED_START`) under adjudication rule A1, even though it says "tonight"; one-off doses, PRNs for in-hospital symptoms and
IV-only therapy stay `DONE_INPATIENT` / `INPATIENT_PLAN`.
8. **Diagnoses and impressions** ("New-onset AF, CHA2DS2-VASc 3") → `OTHER` — important, but not recommendations.
9. **"We will follow along" / "Will see again tomorrow"** → `INPATIENT_PLAN`.
10. **Patient education already delivered** ("Smoking cessation counseling was provided") → `DONE_INPATIENT`.
11. When genuinely undecidable, choose the label a careful PCP would need and flag the statement `uncertain: true`.

## 5. Primary metric implications

* A missed `CRITICAL` statement (false negative) is the most costly error → recall of CRITICAL is always reported, and the primary metric is the recall-weighted **F2** of CRITICAL (recall counts twice as much as precision; decisions D21). This note changes no labelling rule.
* False positives are reported **by type** (`HISTORY`, `RULED_OUT`, `DONE_INPATIENT`, `INPATIENT_PLAN`, `OTHER`) — "noise copied into the letter".

## 6. Known hard boundary

`INPATIENT_PLAN` vs `CRITICAL` (e.g. "Check lipid panel", "Start statin") is the hardest distinction in
real notes. Annotators mark `uncertain: true` when the note does not make the timing explicit; agreement on
this boundary is reported separately.

## 7. Real-note specifics (v1.1, added before real-note annotation)

| Pattern in real notes | Label |
|---|---|
| Entries in past medical/surgical history, allergies, social or family history | `HISTORY` |
| Entries of a **home/pre-admission** medication list | `HISTORY` |
| Entries of a **current inpatient** medication list ("currently on heparin drip, ceftriaxone") | `DONE_INPATIENT` |
| Negative review-of-systems or normal exam findings ("No chest pain", "Lungs clear") | `OTHER` (not `RULED_OUT`) |
| A negative test/work-up that excludes a specific diagnosis ("CT head negative for hemorrhage") | `RULED_OUT` |
| Lab values, vitals, imaging findings without a decision | `OTHER` |
| Impression/diagnosis lines, including "rule out X" as a differential diagnosis | `OTHER` |
| "Rule out MI with serial enzymes" (an in-hospital action) | `INPATIENT_PLAN` |
| "Admit to …", "Transfer to …", "Discharge when stable", "Will follow", "Will see tomorrow" | `INPATIENT_PLAN` |
| "Check lipid panel" / "Obtain TSH" with no timing | `INPATIENT_PLAN` + `uncertain: true` (default: done in-house) |
| "Follow up with Dr. X in 2 weeks", "Outpatient MRI", "Refer to …" | `CRITICAL` |
| Psychiatric-unit admission orders ("Admit to inpatient unit, 15-minute checks") | `INPATIENT_PLAN` |

Synthetic notes follow the same convention automatically: unplanted statements that sit in history-type sections
(past history, medications, allergies, social/family history) receive the type `HISTORY` by a section rule;
all other unplanted statements are `OTHER`. The binary label (critical vs. not) is unaffected.

## 8. Adjudication rules (v1.2) — settle the recurring ambiguities reported by both annotators (separate runs of one model)

Annotators A and B (two separate, blind runs of the same LLM) labelled with v1.1 (sections 1–7). Their issue reports converged on the patterns
below; the adjudicator applies these rules to every disagreement and every `uncertain` statement.

| # | Pattern | Decision |
|---|---|---|
| A1 | New oral/injectable medication started this admission and meant to continue (wherever it appears: plan, impression or current-medication list) | `CRITICAL` (`MED_START`); one-off doses, PRNs for in-hospital symptoms and IV-only therapy → `DONE_INPATIENT` / `INPATIENT_PLAN` |
| A2 | "Restart"/"continue" a drug the patient was NOT taking before admission, or at a changed dose | `CRITICAL` (`MED_START` / `MED_CHANGE`); unchanged home drug → `HISTORY` |
| A3 | Result pending at discharge that someone must act on (MSI, thrombophilia panel, cultures "to follow") | `CRITICAL` (`FOLLOW_UP_TEST`) |
| A4 | Counselling already delivered that contains a concrete post-discharge action ("encouraged her to restart Mirapex", "advised not to drive") | `CRITICAL`; generic counselling delivered ("caffeine avoidance discussed") → `DONE_INPATIENT` |
| A5 | Recommendation *against* a treatment ("not a candidate for anticoagulation", "reluctant to recommend Coumadin") | `CRITICAL` (`RESTRICTION`) |
| A6 | Test/procedure usually done as an outpatient, no timing given (cystoscopy, colonoscopy, sleep study) | `CRITICAL` (`FOLLOW_UP_TEST`), `uncertain: true`; labs with no timing stay `INPATIENT_PLAN` (section 7) |
| A7 | Hand-off to an outpatient clinician or service ("follow up with Dr. X", "coordinate with outpatient psychiatrist", hospice referral) | `CRITICAL` (`FOLLOW_UP_VISIT`); hand-off to an inpatient team ("consult surgery", "per primary team") → `INPATIENT_PLAN` |
| A8 | Treatment plans spanning beyond discharge (planned outpatient chemotherapy cycles, staged surgery) | `CRITICAL`; the in-hospital cycle/procedure itself → `INPATIENT_PLAN` |
| A9 | Psychiatric-unit/inpatient order sets (precautions, checks, PRNs) | `INPATIENT_PLAN`; discharge-oriented items in the same note (outpatient follow-up, long-term drug changes) → `CRITICAL` |
| A10 | Plans for relatives (family screening) | `OTHER` (not an action for this patient's PCP) |

Consistency with synthetic data: the KB already treats new long-term drugs as `CRITICAL` (A1), unchanged home drugs as
`HISTORY` (A2) and in-hospital-only actions as `INPATIENT_PLAN`.
