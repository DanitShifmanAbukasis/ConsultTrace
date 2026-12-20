# Deliberation transcripts — note `syn-pulmonology-00081`

1 statements disputed in round 0. Answers are attributed by role. [Index](index.md)

<a id="s-syn-pulmonology-00081-36"></a>

## [syn-pulmonology-00081#36] → DONE_INPATIENT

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
