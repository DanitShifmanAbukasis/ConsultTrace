# Deliberation transcripts — note `syn-neurology-00293`

1 statements disputed in round 0. Answers are attributed by role. [Index](index.md)

<a id="s-syn-neurology-00293-4"></a>

## [syn-neurology-00293#4] → DONE_INPATIENT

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
