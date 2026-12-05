# Knowledge-base authoring: infectious disease and psychiatry (held-out specialties)

*Launch instruction of one LLM agent: Claude Opus 5.5 (`claude-opus-5.5`), started on 2026-11-28 at 08:01 UTC from the GitHub Copilot app. The text below the line is verbatim from the session log, except that absolute machine paths were replaced by `<PROJECT_ROOT>` or `~`. Follow-up messages to the agent, if any, are not included. Index, provenance and the working files the instruction names: [`prompts/README.md`](../README.md).*

---

You are a senior hospital physician + clinical NLP data designer. Author the clinical knowledge base (KB) for two HELD-OUT (test-only) specialties of the ConsultTrace project: **infectious_disease** and **psychiatry**. These specialties are never used for training; they test generalization to unseen specialties, so they must be realistic and distinct in vocabulary from the training specialties.

## Context (read these files first)
- <PROJECT_ROOT>/docs/00_project_brief.md — project brief (what ConsultTrace is).
- <PROJECT_ROOT>/docs/annotation_guidelines.md — the label definitions (CRITICAL subtypes vs. HISTORY / RULED_OUT / DONE_INPATIENT / INPATIENT_PLAN / OTHER). Your KB must follow them exactly.
- <PROJECT_ROOT>/configs/kb/_example_schema.yaml — the schema with one worked (cardiology) archetype and field semantics. Follow it exactly.
- <PROJECT_ROOT>/src/consulttrace/kb.py — the validator (requirements are enforced there).

The KB is the controlled attribute space for synthetic data: a scenario sampler picks one archetype (a specialist consult scenario), then randomly picks 2–4 critical recommendations and 3–6 distractors from that archetype, plus demographics and style; an LLM then writes a realistic consultation note expressing each chosen item as one sentence. Labels are attached to your structured items, so the KB's clinical correctness and label-correctness are critical.

## Deliverables (write ONLY these files)
1. <PROJECT_ROOT>/configs/kb/infectious_disease.yaml — exactly 10 archetypes.
2. <PROJECT_ROOT>/configs/kb/psychiatry.yaml — exactly 10 archetypes.
Each must pass: `cd <PROJECT_ROOT> && PYTHONPATH=src .venv/bin/python -m consulttrace.kb validate configs/kb/infectious_disease.yaml configs/kb/psychiatry.yaml` with 0 errors, and ideally 0 warnings. Run it and fix until clean.

## Requirements
1. **Coverage and diversity:** 10 genuinely distinct inpatient consult scenarios per specialty (e.g. infectious_disease: MSSA/MRSA bacteremia with OPAT, vertebral osteomyelitis, diabetic foot osteomyelitis, cellulitis failing therapy, prosthetic joint infection, endocarditis, C. difficile recurrence, new HIV diagnosis, latent TB found pre-biologic, pyelonephritis with ESBL organism; psychiatry: depression with passive SI in a medical inpatient, delirium vs. depression, alcohol use disorder/withdrawal, opioid use disorder (buprenorphine induction), capacity evaluation, anxiety/panic, bipolar on lithium with toxicity, antipsychotic-induced issues (QTc), catatonia, postpartum depression). Vary admission contexts (admitting team is NOT the consultant's specialty), age ranges; constrain sex only when clinically justified (e.g. postpartum).
2. **Clinical correctness:** guideline-concordant drugs, doses, routes, frequencies, durations, tests, timeframes (e.g. OPAT antibiotic courses with weekly CBC/CMP/ESR/CRP, end dates; SSRI starting doses; buprenorphine-naloxone dosing and bridge prescriptions; lithium level monitoring). No contradictions within an archetype.
3. **Any-subset compatibility (very important):** the sampler may pick ANY 2–4 critical items together with ANY 3–6 distractors from the same archetype. Every combination must be clinically coherent: do not list mutually exclusive alternatives (e.g. "start cefazolin" AND "start nafcillin" as the OPAT agent; "start sertraline" AND "start escitalopram"); a distractor must not contradict any critical item.
4. **Label correctness by construction:** every `critical` item must be an action/awareness the PCP needs AFTER discharge (new long-term meds, dose changes/stops/durations, outpatient tests, clinic visits/referrals, post-discharge monitoring, post-discharge restrictions — e.g. firearm/means restriction, no driving). Every distractor must clearly be its type: HISTORY (pre-existing condition/med/procedure, incl. unchanged home meds), RULED_OUT (excluded diagnosis / negative work-up), DONE_INPATIENT (already given/performed this admission), INPATIENT_PLAN (action confined to the stay: 1:1 sitter, CIWA protocol, in-hospital labs/imaging/IV therapy, "prior to discharge", "will follow along"). Distractors must NOT smuggle in a post-discharge instruction.
5. **Look-alike pairs (the point of the project):** each archetype needs ≥3 (aim 4–6) distractors whose `entity` exactly equals a critical item's `entity` (same drug/test/clinic), e.g. DONE_INPATIENT "vancomycin IV started in the ED" vs. MED_START "IV cefazolin 2 g every 8 hours through <end date> via PICC"; HISTORY "on sertraline 50 mg for 2 years" vs. MED_CHANGE "increase sertraline to 100 mg daily"; INPATIENT_PLAN "repeat blood cultures today" vs. MONITORING "weekly CBC, CMP, ESR and CRP faxed to ID clinic". Use the exact same entity string (lowercase) on both sides.
6. **No lexical shortcuts:** `content` is neutral shorthand of the FACT; do not put label cue words into the content of most items of a type (the validator warns if >60% of a distractor type contains "history of/known", "ruled out/excluded/negative", "received/was given/underwent", "while inpatient/inpatient"). Express the type through the fact itself.
7. Per archetype: ≥7 critical candidates (aim 8–9) covering ≥4 subtypes; ≥10 distractors (aim 12–14) with ≥2 (aim 3) of EACH distractor type; ≥4 key_findings (exam/labs/imaging/culture/mental-status values consistent with all items; key findings are narrative facts, never recommendations); ≥2 admission_contexts; age_range.
8. Top-level fields: specialty (exact key: `infectious_disease` / `psychiatry`), display_name, consultant_service, note_titles (3–4 variants), typical_sections (realistic headers incl. IMPRESSION / ASSESSMENT / RECOMMENDATIONS / PLAN variants; for psychiatry include MENTAL STATUS EXAMINATION, RISK ASSESSMENT), abbreviations (15–25 common in that specialty).
9. Archetype ids: `<specialty>.<snake_case>`. Write valid YAML (quote strings containing colons).

## Finish
After the validator passes, re-read both files once as a critical attending would (any-subset compatibility, dose sanity, label correctness of every item, look-alike pairs) and fix problems. Final message: a short summary (archetype list per specialty, counts, any clinical judgment calls you want reviewed).
