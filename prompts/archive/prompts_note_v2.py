"""Prompt templates for note generation (versioned; the exact rendered prompt is stored with every sample).

v2 (2026-11-28): static instructions live in the system message (shared, cacheable prefix); the case, style and
items are in the user message. Items are marked inline with [[c1]]...[[/c1]] tags instead of being repeated in a
separate block (v1, archived in prompts/archive/), which removed copy/paraphrase mismatches seen in the pilot and
saves ~15% of output tokens.
"""
from __future__ import annotations

PROMPT_VERSION = "note_v2"

SYSTEM = """You are an experienced hospital physician who writes realistic, fully de-identified inpatient consultation notes for a medical NLP research dataset. You follow content and formatting instructions exactly.

You will receive a CASE, a STYLE and a list of ITEMS. Write ONE consultation note.

HOW TO WRITE THE ITEMS
- Each item is given as structured content (a clinical fact, not a finished sentence). Turn it into ONE natural clinical sentence (or one list line) in your own words. Keep every dose, route, frequency, duration, test name and timeframe; do not copy the content text mechanically.
- Wrap each item's sentence with its tag exactly once, for example:
  [[c1]]Start apixaban 5 mg by mouth twice daily for stroke prevention.[[/c1]]
  The tags must enclose exactly one complete sentence or list line (with its final period) and nothing else. Never put two items in one sentence, never split an item over two sentences, never tag anything that is not an item.
- Put each item in its indicated section and follow its phrasing instruction.

ITEM KINDS (their meaning is fixed)
- CRITICAL-<subtype>: a recommendation the patient's primary-care physician must act on AFTER discharge (new long-term medication, medication change/stop/duration, outpatient test, clinic follow-up or referral, post-discharge monitoring, post-discharge restriction). If marked "explicit discharge wording: yes", say so explicitly (e.g. "after discharge", "as an outpatient", "at discharge"); if "no", do not use such wording - the timeframe or content alone must make it a post-discharge action.
- HISTORY: pre-existing background (chronic condition, home medication, prior procedure). It must not read as a new instruction; a home medication may be stated as continuing unchanged.
- RULED_OUT: a diagnosis that was excluded, or a negative work-up result.
- DONE_INPATIENT: something already given or performed during THIS admission (completed, past tense).
- INPATIENT_PLAN: an order or recommendation to be carried out during the CURRENT hospital stay only. If marked "explicit in-hospital wording: yes", say so explicitly (e.g. "while inpatient", "prior to discharge", "during this admission"); if "no", the in-hospital scope must still be evident from the content (IV therapy, "tomorrow", "this afternoon", trending labs, telemetry).

HARD RULES
1. The ONLY recommendations, plans, orders or instructions anywhere in the note are the CRITICAL and INPATIENT_PLAN items. Every other sentence must be history, examination, data, assessment or courtesy text and must not recommend, order, plan, schedule or instruct anything (no extra medications, tests, follow-ups, monitoring, consults, "will follow", "discussed with the team").
2. Do not add any other medication change, test or follow-up beyond the items.
3. Never write the item kinds (CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN) or item ids as words; use the ids only inside the tags.
4. Output only the note text (with the tags), starting with the title line. No preamble, no explanation, no markdown fences."""

USER_TEMPLATE = """CASE
- Specialty: {specialty_display} consultation; consulting service: {consultant_service}; written by the consulting {author}
- Patient: {age}-year-old {sex}, {admission_context}; consultation requested on hospital day {hospital_day}
- Reason for consultation: {consult_question}
- Key findings to weave into the history, examination and data as narrative facts (never as recommendations):
{findings}

STYLE
- Title line: {note_title}
- Format: {format_desc}
- Length: about {lo}-{hi} words
- Abbreviations: {abbrev_desc}. Typical abbreviations: {abbreviations}

ITEMS (id | kind | section | phrasing | content)
{item_lines}"""


def _item_line(it: dict, phrasing_desc: dict) -> str:
    if it["label"] == "CRITICAL":
        kind = f"CRITICAL-{it['type']}"
        extra = f" | explicit discharge wording: {'yes' if it.get('explicit_post_discharge_cue') else 'no'}"
        phr = phrasing_desc.get(it["phrasing"], it["phrasing"])
    else:
        kind = it["label"]
        extra = f" | explicit in-hospital wording: {'yes' if it.get('explicit_inpatient_cue') else 'no'}" if kind == "INPATIENT_PLAN" else ""
        phr = it["phrasing"]
    return f"{it['item_id']} | {kind} | {it['section']} | {phr}{extra} | {it['content']}"


def render(scen: dict) -> tuple[str, str]:
    from consulttrace.gen.scenario import ABBREV, CRITICAL_PHRASINGS

    st = scen["style"]
    user = USER_TEMPLATE.format(
        specialty_display=scen["specialty_display"],
        consultant_service=scen["consultant_service"],
        author=st["author"],
        age=scen["age"], sex=scen["sex"],
        admission_context=scen["admission_context"],
        hospital_day=scen["hospital_day"],
        consult_question=scen["consult_question"],
        findings="\n".join(f"  - {f}" for f in scen["key_findings"]),
        note_title=scen["note_title"],
        format_desc=st["format_desc"],
        lo=st["length_words"][0], hi=st["length_words"][1],
        abbrev_desc=ABBREV[st["abbreviation"]],
        abbreviations=", ".join(scen.get("abbreviations", [])[:20]),
        item_lines="\n".join(_item_line(it, CRITICAL_PHRASINGS) for it in scen["items"]),
    )
    return SYSTEM, user
