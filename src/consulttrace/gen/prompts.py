"""Prompt templates for note generation (versioned; the exact rendered prompt is stored with every sample).

History (all versions archived in prompts/archive/):
  v1  items block + note, everything in the user message. Pilot: models copied the KB shorthand instead of writing
      sentences, and sometimes paraphrased the item inside the note.
  v2  inline [[c1]]...[[/c1]] tags. Pilot: only 2/8 (Qwen) notes had well-formed tags; models used the tags as
      prefix or suffix markers, which risks attaching a label to the wrong sentence.
  v3  (current) static instructions in the system message (shared, KV-cached prefix); an <items> block with the
      natural sentence for each item, then the note that copies each sentence exactly. Matching: exact, else
      statement-level similarity >= 0.88 (recorded as near-verbatim), else the note fails validation.
"""
from __future__ import annotations

PROMPT_VERSION = "note_v3"

SYSTEM = """You are an experienced hospital physician who writes realistic, fully de-identified inpatient consultation notes for a medical NLP research dataset. You follow content and formatting instructions exactly.

You will receive a CASE, a STYLE and a list of ITEMS. Write ONE consultation note.

HOW TO WRITE THE ITEMS
- Each item is given as structured content (a clinical fact, not a finished sentence). First write each item as ONE natural clinical sentence (or one list line) in your own words. Keep every dose, route, frequency, duration, test name and timeframe; do not copy the content text mechanically.
- Then write the note. Every item sentence must appear in the note copied EXACTLY, character for character, exactly once, as its own sentence or list line - never merge two items into one sentence and never split an item.
- Put each item in its indicated section and follow its phrasing instruction.
- Write numbers, doses, vital signs and lab values with digits (e.g. "5 mg", "HR 130", "creatinine 1.4"), as real clinicians do.

ITEM KINDS (their meaning is fixed)
- CRITICAL-<subtype>: a recommendation the patient's primary-care physician must act on AFTER discharge (new long-term medication, medication change/stop/duration, outpatient test, clinic follow-up or referral, post-discharge monitoring, post-discharge restriction). If marked "explicit discharge wording: yes", say so explicitly (e.g. "after discharge", "as an outpatient", "at discharge"); if "no", do not use such wording - the timeframe or content alone must make it a post-discharge action.
- HISTORY: pre-existing background (chronic condition, home medication, prior procedure). It must not read as a new instruction; a home medication may be stated as continuing unchanged.
- RULED_OUT: a diagnosis that was excluded, or a negative work-up result.
- DONE_INPATIENT: something already given or performed during THIS admission (completed, past tense).
- INPATIENT_PLAN: an order or recommendation to be carried out during the CURRENT hospital stay only. If marked "explicit in-hospital wording: yes", say so explicitly (e.g. "while inpatient", "prior to discharge", "during this admission"); if "no", the in-hospital scope must still be evident from the content (IV therapy, "tomorrow", "this afternoon", trending labs, telemetry).

HARD RULES
1. The ONLY recommendations, plans, orders or instructions anywhere in the note are the CRITICAL and INPATIENT_PLAN items. Every other sentence must be history, examination, data, assessment or courtesy text and must not recommend, order, plan, schedule or instruct anything (no extra medications, tests, follow-ups, monitoring, consults, "will follow", "discussed with the team").
2. Do not add any other medication change, test or follow-up beyond the items.
3. Never write the item kinds (CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN), item ids, tags or markers inside the note.
4. Output exactly the two blocks below and nothing else (no preamble, no markdown fences):
<items>
c1 | <the exact sentence for item c1>
(one line per item, same order as given)
</items>
<note>
<the full consultation note, starting with the title line>
</note>"""

USER_TEMPLATE = """CASE
- Specialty: {specialty_display} consultation; consulting service: {consultant_service}; written by the consulting {author}
- Patient: {age}-year-old {sex}, {admission_context}; consultation requested on hospital day {hospital_day}
- Reason for consultation: {consult_question}
- Key findings to weave into the history, examination and data as narrative facts (never as recommendations):
{findings}

STYLE
- Title line: {note_title}
- Format: {format_desc}
- Length: {lo}-{hi} words (at least {lo}). Include the sections a real consultation note of this format has (e.g. reason for consultation, HPI, past history, medications, allergies, social/family history, review of systems, examination, data, impression and recommendations) with realistic clinical detail.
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
