"""Prompt templates for note generation (versioned; the exact rendered prompt is stored with every sample)."""
from __future__ import annotations

PROMPT_VERSION = "note_v1"

SYSTEM = (
    "You are an experienced hospital physician who writes realistic, fully de-identified inpatient consultation "
    "notes for a medical NLP research dataset. You follow content and formatting instructions exactly."
)

USER_TEMPLATE = """Write one realistic {specialty_display} consultation note.

## Case
- Consulting service: {consultant_service}; note written by the consulting {author}
- Patient: {age}-year-old {sex}, {admission_context}; consultation requested on hospital day {hospital_day}
- Reason for consultation: {consult_question}
- Key findings to weave into the history, examination and data sections as narrative facts (never as recommendations):
{findings}

## Style
- First line (title): {note_title}
- Format: {format_desc}
- Length: about {lo}-{hi} words in total
- Abbreviations: {abbrev_desc}. Typical abbreviations in this specialty: {abbreviations}
- Realistic, varied clinical prose. De-identified: no real names, dates or institutions (use "Dr. X", "ABC Hospital" if needed).

## Items — their meaning is fixed; express each exactly as specified
Write each item as ONE standalone sentence (or ONE list line). Each item must keep all of its doses, frequencies,
durations and timeframes, carry the meaning of its kind, sit in the indicated section, follow the indicated
phrasing, and appear in the note VERBATIM and EXACTLY ONCE as its own sentence or list line (never merge two items
into one sentence, never split an item into two sentences).

{item_lines}

Kinds:
- CRITICAL-<subtype>: a recommendation the patient's primary-care physician must act on AFTER discharge (new long-term medication, medication change/stop/duration, outpatient test, clinic follow-up or referral, post-discharge monitoring, or post-discharge restriction). When marked "explicit discharge wording: yes", say so explicitly (e.g. "after discharge", "as an outpatient", "at discharge"); when "no", do not use such wording — the timeframe/content alone must make it a post-discharge action.
- HISTORY: pre-existing background (chronic condition, home medication, prior procedure). It must not read as a new instruction; a home medication may be stated as continuing unchanged.
- RULED_OUT: a diagnosis that was excluded, or a negative work-up result.
- DONE_INPATIENT: something already given or performed during THIS admission (completed, past tense).
- INPATIENT_PLAN: an order/recommendation to be carried out during the CURRENT hospital stay only. When marked "explicit in-hospital wording: yes", say so explicitly (e.g. "while inpatient", "prior to discharge", "during this admission"); when "no", the in-hospital scope must still be evident from the content (IV therapy, "tomorrow", "this afternoon", trending labs, telemetry).

## Hard rules
1. The ONLY recommendations, plans, orders or instructions anywhere in the note are the CRITICAL and INPATIENT_PLAN items above. Every other sentence must be history, examination, data, assessment or courtesy text and must not recommend, order, plan, schedule or instruct anything (no extra medications, tests, follow-ups, monitoring, consults, "will follow", "discussed with the team", etc.).
2. Never write the words CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN or the item ids inside the note.
3. Output exactly the two blocks below and nothing else.

<items>
c1 | <the exact sentence used for item c1 in the note>
(one line per item, in the order given above)
</items>
<note>
<the full consultation note in plain text with line breaks>
</note>"""


def _item_line(it: dict, phrasing_desc: dict) -> str:
    if it["label"] == "CRITICAL":
        kind = f"CRITICAL-{it['type']}"
        extra = f"; explicit discharge wording: {'yes' if it.get('explicit_post_discharge_cue') else 'no'}"
        phr = phrasing_desc.get(it["phrasing"], it["phrasing"])
    else:
        kind = it["label"]
        extra = f"; explicit in-hospital wording: {'yes' if it.get('explicit_inpatient_cue') else 'no'}" if kind == "INPATIENT_PLAN" else ""
        phr = it["phrasing"]
    return f"{it['item_id']} | {kind} | section: {it['section']} | phrasing: {phr}{extra} | content: {it['content']}"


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
