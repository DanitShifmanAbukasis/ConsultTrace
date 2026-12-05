# Screening of candidate MTSamples notes for the real evaluation set, part 1

*Launch instruction of one LLM agent: Claude Opus 5.5 (`claude-opus-5.5`), started on 2026-11-28 at 08:04 UTC from the GitHub Copilot app. The text below the line is verbatim from the session log, except that absolute machine paths were replaced by `<PROJECT_ROOT>` or `~`. Follow-up messages to the agent, if any, are not included. Index, provenance and the working files the instruction names: [`prompts/README.md`](../README.md).*

---

You are a hospital physician screening real clinical notes for a research test set (ConsultTrace project; read <PROJECT_ROOT>/docs/00_project_brief.md and <PROJECT_ROOT>/docs/annotation_guidelines.md first).

## Task
Screen the 99 MTSamples candidate notes in <PROJECT_ROOT>/data/real/screening_view_part1.md (each entry shows id, categories, description, the opening ~700 chars and the plan/recommendation statements). If an entry is unclear, read the full note: it is the record with the same "id" in <PROJECT_ROOT>/data/real/candidates.jsonl (field "text"; use a short python/jq command to print it).

We need ~80 real notes that resemble the synthetic task: an **inpatient specialist consultation note** (a consultant from a specialty service seeing a hospitalized patient at another team's request, or an inpatient specialist consult/H&P with a specialist's assessment and plan) that contains **specialist recommendations** — ideally a mix of post-discharge recommendations and in-hospital plans/history (both are useful). Outpatient office consultations, operative notes, pure H&Ps by the admitting team without consultant recommendations, ED notes, and procedure notes are poor fits.

For EACH of the 99 notes output one JSON object (one per line) with exactly these fields:
- "id": note id (e.g. "mts-1234")
- "setting": "inpatient" | "outpatient" | "ed" | "unclear"
- "note_kind": "specialist_consult" | "admission_hp" | "office_consult" | "procedure_or_operative" | "other"
- "consulting_specialty": one of "cardiology","pulmonology","neurology","gastroenterology","nephrology","hematology_oncology","infectious_disease","psychiatry", or "other:<specialty>" (e.g. "other:orthopedics", "other:urology", "other:general_surgery", "other:endocrinology", "other:internal_medicine") — the specialty of the AUTHOR (consultant), not of the patient's disease alone.
- "has_recommendations": true/false (does the note contain explicit plan/recommendation statements by the author?)
- "est_post_discharge_recs": integer estimate of statements that would be CRITICAL under the guidelines (post-discharge actions)
- "est_inpatient_plan_recs": integer estimate of INPATIENT_PLAN statements
- "include": "yes" | "maybe" | "no" — yes = inpatient (or clearly hospital-based) specialist consult with recommendations; maybe = usable but imperfect (e.g. setting unclear, or admission H&P with a specialist plan); no = poor fit
- "issues": short string (e.g. "outpatient office visit", "transcription garbled", "no plan section", "duplicate-looking of mts-xxx")
- "rationale": ≤20 words

## Output
Write the 99 lines to <PROJECT_ROOT>/data/real/screening/screen_part1.jsonl (valid JSONL, exactly 99 lines, ids matching part 1). Do not write anything else. Validate with python that the file parses, has 99 unique ids that match the "## <id>" headings of part 1, and all enums are valid. Final message: counts of include yes/maybe/no and the yes-count per consulting_specialty.
