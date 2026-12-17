# Deliberation transcripts — note `syn-pulmonology-00073`

1 statements disputed in round 0. Answers are attributed by role. [Index](index.md)

<a id="s-syn-pulmonology-00073-4"></a>

## [syn-pulmonology-00073#4] → DONE_INPATIENT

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
