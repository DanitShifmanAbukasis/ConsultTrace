# Knowledge-base authoring: cardiology and pulmonology

*Launch instruction of one LLM agent: Claude Opus 5.5 (`claude-opus-5.5`), started on 2026-11-28 at 08:01 UTC from the GitHub Copilot app. The text below the line is verbatim from the session log, except that absolute machine paths were replaced by `<PROJECT_ROOT>` or `~`. Follow-up messages to the agent, if any, are not included. Index, provenance and the working files the instruction names: [`prompts/README.md`](../README.md).*

---

You are a senior hospital physician + clinical NLP data designer. Author the clinical knowledge base (KB) for two specialties of the ConsultTrace project: **cardiology** and **pulmonology**.

## Context (read these files first)
- <PROJECT_ROOT>/docs/00_project_brief.md — project brief (what ConsultTrace is).
- <PROJECT_ROOT>/docs/annotation_guidelines.md — the label definitions (CRITICAL subtypes vs. HISTORY / RULED_OUT / DONE_INPATIENT / INPATIENT_PLAN / OTHER). Your KB must follow them exactly.
- <PROJECT_ROOT>/configs/kb/_example_schema.yaml — the schema with one worked cardiology archetype and field semantics. Follow it exactly.
- <PROJECT_ROOT>/src/consulttrace/kb.py — the validator (requirements are enforced there).

The KB is the controlled attribute space for synthetic data: a scenario sampler picks one archetype (a specialist consult scenario), then randomly picks 2–4 critical recommendations and 3–6 distractors from that archetype, plus demographics and style; an LLM then writes a realistic consultation note expressing each chosen item as one sentence. Labels are attached to your structured items, so the KB's clinical correctness and label-correctness are critical.

## Deliverables (write ONLY these files)
1. <PROJECT_ROOT>/configs/kb/cardiology.yaml — exactly 16 archetypes (you may reuse/extend the example archetype `cardiology.af_rvr_new`).
2. <PROJECT_ROOT>/configs/kb/pulmonology.yaml — exactly 16 archetypes.
Each must pass: `cd <PROJECT_ROOT> && PYTHONPATH=src .venv/bin/python -m consulttrace.kb validate configs/kb/cardiology.yaml configs/kb/pulmonology.yaml` with 0 errors, and ideally 0 warnings. Run it and fix until clean.

## Requirements
1. **Coverage and diversity:** 16 genuinely distinct inpatient consult scenarios per specialty that a hospital specialist is commonly asked to see (e.g. for cardiology: AF/flutter, HFrEF exacerbation, NSTEMI managed medically, post-PCI, syncope, hypertensive urgency, pericarditis, perioperative risk, bradycardia/heart block, endocarditis-cardiology aspects, aortic stenosis, LV thrombus, hyperlipidemia after ACS, QT prolongation, cardiomyopathy, etc.; for pulmonology: COPD exacerbation, asthma exacerbation, new pulmonary nodule, pleural effusion, PE, OSA suspicion, ILD, pneumonia complications, hemoptysis, sarcoidosis, hypoxemia needing home O2, chronic cough, pneumothorax, lung mass work-up, bronchiectasis, smoking cessation, etc.). Vary admission contexts (the admitting team is usually NOT the consultant's specialty), age ranges, and include some sex-specific scenarios only if clinically justified (otherwise do not constrain sex).
2. **Clinical correctness:** guideline-concordant drugs, doses, routes, frequencies, durations, tests, and timeframes. No contradictions within an archetype.
3. **Any-subset compatibility (very important):** the sampler may pick ANY 2–4 critical items together with ANY 3–6 distractors from the same archetype. Therefore every combination must be clinically coherent: do not list mutually exclusive alternatives (e.g. "start apixaban" AND "start warfarin"; "increase lisinopril" AND "stop lisinopril"); a distractor must not contradict any critical item (e.g. a RULED_OUT that excludes the condition a critical item treats).
4. **Label correctness by construction:** every `critical` item must be an action/awareness the PCP needs AFTER discharge (per the guidelines: new long-term meds, dose changes/stops/durations, outpatient tests, clinic visits/referrals, post-discharge monitoring, post-discharge restrictions). Every distractor must clearly be its type: HISTORY (pre-existing condition/med/procedure, incl. unchanged home meds), RULED_OUT (excluded diagnosis / negative work-up), DONE_INPATIENT (already given/performed this admission), INPATIENT_PLAN (action confined to the stay: in-hospital labs/imaging/IV therapy/monitoring, "prior to discharge", "tomorrow morning", "will follow along"). Distractors must NOT smuggle in a post-discharge instruction.
5. **Look-alike pairs (the point of the project):** each archetype needs ≥3 (aim 4–6) distractors whose `entity` exactly equals a critical item's `entity` (same drug/test/clinic), e.g. HISTORY "on metoprolol tartrate 25 mg BID at home" vs. MED_CHANGE "switch to metoprolol succinate 100 mg daily"; DONE_INPATIENT "IV furosemide 40 mg twice daily this admission" vs. MED_START "furosemide 40 mg PO daily"; INPATIENT_PLAN "repeat BMP tomorrow" vs. MONITORING "BMP 1 week after discharge". Use the exact same entity string (lowercase) on both sides.
6. **No lexical shortcuts:** `content` is neutral shorthand of the FACT; do not put label cue words into the content of most items of a type (the validator warns if >60% of a distractor type contains "history of/known", "ruled out/excluded/negative", "received/was given/underwent", "while inpatient/inpatient"). Express the type through the fact itself (e.g. "CT pulmonary angiography without pulmonary embolism"; "two units of packed red cells transfused on day 2"; "trend troponin every 6 hours until peak").
7. Per archetype: ≥7 critical candidates (aim 8–9) covering ≥4 subtypes (use RESTRICTION and MONITORING where natural); ≥10 distractors (aim 12–14) with ≥2 (aim 3) of EACH distractor type; ≥4 key_findings (exam/labs/imaging/ECG values consistent with all items; key findings are narrative facts, never recommendations); ≥2 admission_contexts; age_range.
8. Top-level fields: specialty (exact key: `cardiology` / `pulmonology`), display_name, consultant_service, note_titles (3–4 variants), typical_sections (realistic headers incl. IMPRESSION / ASSESSMENT / RECOMMENDATIONS / PLAN variants), abbreviations (15–25 common in that specialty).
9. Archetype ids: `<specialty>.<snake_case>` (e.g. `pulmonology.copd_exacerbation`). Write valid YAML (quote strings containing colons).

## Finish
After the validator passes, re-read both files once as a critical attending would (any-subset compatibility, dose sanity, label correctness of every item, look-alike pairs) and fix problems. Final message: a short summary (archetype list per specialty, counts, any clinical judgment calls you want reviewed).
