"""Prompt templates for note generation (versioned; the exact rendered prompt is stored with every sample).

History (all versions archived in prompts/archive/):
  v1  items block + note, everything in the user message. Pilot: models copied the KB shorthand instead of writing
      sentences, and sometimes paraphrased the item inside the note.
  v2  inline [[c1]]...[[/c1]] tags. Pilot: only 2/8 (Qwen) notes had well-formed tags; models used the tags as
      prefix or suffix markers, which risks attaching a label to the wrong sentence.
  v3  static instructions in the system message (shared, KV-cached prefix); an <items> block with the
      natural sentence for each item, then the note that copies each sentence exactly. Matching: exact, else
      statement-level similarity >= 0.88 (recorded as near-verbatim), else the note fails validation. (data v1)
  v4  (data v2) v3 + timing words only where an item's cue flag asks for them: for an item whose flag is off the
      generator sees a cue-free rendering of the KB content (cue_free_content: "repeat CBC tomorrow morning" ->
      "repeat CBC", "BMP 1 week after discharge" -> "BMP in 1 week"; the scenario keeps the KB text), because Gemma copied
      content timing words even when told not to (smoke test); a stronger length target; and 1-2 STYLE EXAMPLES per
      note: plan/assessment excerpts (<= 120 words) of unlabelled MTSamples consults, never one of the 80 annotated
      notes (build_exemplar_pool). The output contract (<items> + <note>, items copied verbatim) is unchanged.
A scenario names its template in `prompt_version` (absent = note_v3, i.e. every v1 scenario).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROMPT_VERSION = "note_v3"  # default for scenarios without a `prompt_version` (data v1)
PROMPT_VERSIONS = ("note_v3", "note_v4", "note_v5")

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


def version_of(scen: dict) -> str:
    return scen.get("prompt_version") or PROMPT_VERSION


def render(scen: dict) -> tuple[str, str]:
    v = version_of(scen)
    if v == "note_v4":
        return render_v4(scen)
    if v == "note_v5":
        return render_v5(scen)
    if v != "note_v3":
        raise ValueError(f"unknown prompt version {v!r} (known: {PROMPT_VERSIONS})")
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


# ---- note_v4 (data v2) ----------------------------------------------------------------------------------------------
SYSTEM_V4 = """You are an experienced hospital physician who writes realistic, fully de-identified inpatient consultation notes for a medical NLP research dataset. You follow content and formatting instructions exactly.

You will receive a CASE, a STYLE, STYLE EXAMPLES and a list of ITEMS. Write ONE consultation note.

HOW TO WRITE THE ITEMS
- Each item is given as structured content (a clinical fact, not a finished sentence). First write each item as ONE natural clinical sentence (or one list line) in your own words. Keep every drug, dose, route, frequency, duration, test name and number; do not copy the content text mechanically.
- Then write the note. Every item sentence must appear in the note copied EXACTLY, character for character, exactly once, as its own sentence or list line - never merge two items into one sentence and never split an item.
- Put each item in its indicated section and follow its phrasing instruction.
- Write numbers, doses, vital signs and lab values with digits (e.g. "5 mg", "HR 130", "creatinine 1.4"), as real clinicians do.

ITEM KINDS (their meaning is fixed)
- CRITICAL-<subtype>: a recommendation the patient's primary-care physician must act on AFTER discharge (new long-term medication, medication change/stop/duration, outpatient test, clinic follow-up or referral, post-discharge monitoring, post-discharge restriction).
- HISTORY: pre-existing background (chronic condition, home medication, prior procedure). It must not read as a new instruction; a home medication may be stated as continuing unchanged.
- RULED_OUT: a diagnosis that was excluded, or a negative work-up result.
- DONE_INPATIENT: something already given or performed during THIS admission (completed, past tense).
- INPATIENT_PLAN: an order or recommendation to be carried out during the CURRENT hospital stay only.

TIMING WORDS - real consultants rarely spell out when an order applies; the reader infers it from the order itself
- Use an explicit timing phrase only in an item marked "yes" for it, and do not add timing phrases to any other sentence.
- CRITICAL item, "explicit discharge wording: yes": say it explicitly (e.g. "after discharge", "as an outpatient", "at discharge"). "no": do not add any discharge wording ("after discharge", "at discharge", "post-discharge", "once discharged", "as an outpatient"); the action itself shows that it continues after the stay: its timeframe (weeks, months), the clinic or physician who will do it, a test done at home, a long-term drug or a lasting restriction.
- INPATIENT_PLAN item, "explicit in-hospital wording: yes": say it explicitly (e.g. "while inpatient", "prior to discharge", "during this admission"). "no": write it as a plain ward order without any timing phrase - none of "while inpatient", "inpatient", "in-house", "during this admission" or "stay", "before" or "prior to discharge", "tomorrow", "tonight", "this morning", "this afternoon", "this evening", "in the morning", "overnight", "AM labs". The order itself shows that it belongs to this stay (an IV drug, telemetry, serial or repeat labs, a bedside procedure, a therapy evaluation, a nursing order) - or it simply stands in the plan, as most ward orders in real notes do.
- When an item line says "write it without ...", leave exactly those words out of that item's sentence (rephrase around them if needed) and keep everything else: every drug, dose, route, test, number and timeframe.

STYLE EXAMPLES
- They are excerpts of real consultation notes about OTHER patients (an assessment or plan portion). Imitate only their style: sentence length, terse dictated phrasing, how the impression and the plan are laid out and numbered, abbreviations.
- Never copy their wording, facts, diagnoses, drugs, doses, tests, recommendations or plans. All clinical content of your note comes from the CASE and the ITEMS only.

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

USER_TEMPLATE_V4 = """CASE
- Specialty: {specialty_display} consultation; consulting service: {consultant_service}; written by the consulting {author}
- Patient: {age}-year-old {sex}, {admission_context}; consultation requested on hospital day {hospital_day}
- Reason for consultation: {consult_question}
- Key findings to weave into the history, examination and data as narrative facts (never as recommendations):
{findings}

STYLE
- Title line: {note_title}
- Format: {format_desc}
- Length: {lo}-{hi} words - at least {lo} words; a shorter note is not usable. Real consultation notes are long: write the reason for consultation, an HPI with the hospital course so far, past medical and surgical history, home medications, allergies, social and family history, review of systems, a complete examination, laboratory and imaging data with values, the impression and the plan. Spend the length on history, examination and data - never on extra recommendations.
- Abbreviations: {abbrev_desc}. Typical abbreviations: {abbreviations}

STYLE EXAMPLES (other patients - imitate the style only, never the content)
{exemplars}

ITEMS (id | kind | section | phrasing | content)
{item_lines}"""

CRITICAL_PHRASINGS_V4 = {  # same keys as scenario.CRITICAL_PHRASINGS; no wording that suggests a timing phrase
    "imperative": "a direct imperative order (e.g. 'Start ...', 'Repeat ...', 'Follow up ...')",
    "recommend": "a 'Recommend ...' / 'We recommend ...' sentence",
    "we_will": "a first-person plan ('We will ...', 'I will ...'), e.g. a test or visit the consultant will arrange",
    "patient_should": "a sentence about what the patient should do ('The patient should ...', 'She will need ...')",
    "telegraphic": "a terse telegraphic fragment typical of dictated notes (no subject, abbreviations allowed)",
    "hedged": "a softly hedged recommendation ('Would consider ...', 'Suggest ...') that is still clearly intended",
}


def _exemplar_block(exemplars: list[dict]) -> str:
    return "\n\n".join(f"[Example {k}]\n{e['text'].strip()}\n[End of example {k}]" for k, e in enumerate(exemplars, 1))


# Timing phrases inside the KB content of an item whose cue flag is off (EDA cue families, eda.textfeat.CUES). Gemma
# copies them from the content even when told not to (smoke test, 5 of 6 hinted items), so note_v4 shows the generator a
# cue-free rendering of the content (cue_free_content; the scenario keeps the KB text). Kept on purpose: "outpatient" in
# CRITICAL items (it often carries the meaning: "outpatient PT 3x weekly" is not an in-hospital order) and "overnight" in
# a test name (overnight oximetry). Anything a rewrite misses is named in the item line ("write it without ...").
_NUM = r"(?:\d+(?:\.\d+)?(?:\s*-\s*\d+)?|one|two|three|four|five|six|a few|a)"
_CUE_REWRITES = {
    "CRITICAL": [
        (re.compile(rf"\b((?:within|in) {_NUM}[\s-]*(?:days?|weeks?|months?)) (?:of|after|from) discharge\b", re.I), r"\1"),
        (re.compile(rf"\b({_NUM}[\s-]*(?:days?|weeks?|months?)) (?:after|following|post) discharge\b", re.I), r"in \1"),
        (re.compile(r"\s*\b(?:after|upon|on|at|following|post)[- ](?:hospital |the time of )?discharge\b", re.I), ""),
        (re.compile(r"\bpost-?discharge\s+", re.I), ""),
        (re.compile(r"\s*\b(?:once|after) (?:he |she |the patient )?(?:is |has been )?discharged\b", re.I), ""),
    ],
    "INPATIENT_PLAN": [
        (re.compile(r"\bno overnight (vital signs|vitals)\b", re.I), r"no \1 during sleep"),
        (re.compile(r"\btomorrow (morning|evening|afternoon|night)'s\b", re.I), r"the next \1"),
        (re.compile(r"\btomorrow's\b", re.I), "the next"),
        (re.compile(r"\s*\b(?:on |by )?tomorrow(?: (?:morning|evening|afternoon|night))?\b", re.I), ""),
        (re.compile(r"\s*\b(?:prior to|before|pre-?) ?discharge\b", re.I), ""),
        (re.compile(r"\s*\bbefore (?:he|she|the patient) (?:goes home|leaves|is discharged)\b", re.I), ""),
        (re.compile(r"\s*\b(?:tonight|this (?:evening|afternoon|morning)|in the morning)\b", re.I), ""),
        (re.compile(r"\s*\bovernight\b(?! (?:pulse )?(?:oximetry|polysomnograph|eeg|sleep study))", re.I), ""),
        (re.compile(r"\s*\bwhile (?:an )?in-?patient\b|\s*\bwhile (?:in (?:the )?hospital|admitted|hospitali[sz]ed|here)\b", re.I), ""),
        (re.compile(r"\s*\bduring (?:this|the|his|her) (?:admission|hospitali[sz]ation|hospital stay|stay)\b", re.I), ""),
        (re.compile(r"\s*\bin-house\b", re.I), ""),
        (re.compile(r"\bin-?patient\s+", re.I), ""),
        (re.compile(r"\bAM (labs?)\b"), r"\1"),
    ],
}


def cue_free_content(it: dict) -> str:
    """The item content as shown to the generator: timing phrases removed when the item's cue flag is off."""
    text = it["content"]
    flag = it.get("explicit_post_discharge_cue") if it["label"] == "CRITICAL" else it.get("explicit_inpatient_cue")
    if it["label"] not in _CUE_REWRITES or flag:
        return text
    for rx, rep in _CUE_REWRITES[it["label"]]:
        text = rx.sub(rep, text)
    text = re.sub(r"\s+([,;:.)])", r"\1", re.sub(r"\(\s*\)", "", re.sub(r"\s{2,}", " ", text)))
    text = re.sub(r"([,;])\s*([,;])", r"\1", text)
    return re.sub(r"^[\s,;]+|[\s,;]+$", "", text) or it["content"]


def timing_phrases_to_drop(it: dict) -> list[str]:
    """Timing phrases (EDA cue families) still present in what the generator sees for an item whose cue flag is off."""
    from consulttrace.eda.textfeat import CUES

    text, out = cue_free_content(it), []
    if it["label"] == "CRITICAL" and not it.get("explicit_post_discharge_cue"):
        for m in CUES["after discharge"].finditer(text):
            out.append(m.group(0))
    elif it["label"] == "INPATIENT_PLAN" and not it.get("explicit_inpatient_cue"):
        for k in ("while inpatient", "prior to discharge", "tomorrow / tonight"):
            for m in CUES[k].finditer(text):
                if not (m.group(0).lower() == "overnight" and _OVERNIGHT_TEST.match(text, m.start())):
                    out.append(m.group(0))
    return list(dict.fromkeys(out))


_OVERNIGHT_TEST = re.compile(r"\bovernight (?:pulse )?(?:oximetry|polysomnograph|eeg|sleep study)", re.I)


def _item_line_v4(it: dict) -> str:
    line = _item_line({**it, "content": cue_free_content(it)}, CRITICAL_PHRASINGS_V4)
    drop = timing_phrases_to_drop(it)
    if not drop:
        return line
    head, content = line.rsplit(" | ", 1)
    return f"{head} - write it without " + " and ".join(f'"{p}"' for p in drop) + f" | {content}"


def render_v4(scen: dict) -> tuple[str, str]:
    from consulttrace.gen.scenario import ABBREV

    st = scen["style"]
    if not scen.get("style_exemplars"):
        raise ValueError(f"{scen.get('scenario_id')}: note_v4 needs style_exemplars")
    user = USER_TEMPLATE_V4.format(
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
        exemplars=_exemplar_block(scen["style_exemplars"]),
        item_lines="\n".join(_item_line_v4(it) for it in scen["items"]),
    )
    return SYSTEM_V4, user


# ---- note_v5 (data v2, revision 1 after the first pilot; amendment 6) ------------------------------------------------
# The first v2 pilot failed acceptance criterion C5 (plan-section C2ST AUC 0.947 vs v1 0.945). Its most real-like
# features were the dictated voice of real plans (I, we, she, he, his, her, this, would, have, discussed, encouraged; 38%
# of real plan statements start with I/we/she/he, about 1% of v2's start with I), its most synthetic-like ones terse
# orders (daily, until, bmp, mg, hours, fall precautions, pt/ot); real plan statements are longer (median 13 vs 9 words)
# and almost always full sentences (99% end with a period vs 86%). note_v4 itself asked for "terse dictated phrasing" and
# allowed items as "list lines". note_v5 = note_v4 with exactly these changes: items are complete sentences in the
# consultant's dictated voice; the style examples are imitated for that voice; a few non-actionable dictated sentences
# (discussion with the patient or family, reasoning, thanks) may stand in the plan; the telegraphic phrasings become short
# dictated sentences. Items, labels, cue flags, timing rules and hard rules are unchanged.
_V5_EDITS = [
    ("- Each item is given as structured content (a clinical fact, not a finished sentence). First write each item as ONE "
     "natural clinical sentence (or one list line) in your own words.",
     "- Each item is given as structured content (a clinical fact, not a finished sentence). First write each item as ONE "
     "complete sentence in the consultant's dictated voice (see VOICE below), ending with a period, in your own words."),
    ("- Then write the note. Every item sentence must appear in the note copied EXACTLY, character for character, exactly "
     "once, as its own sentence or list line - never merge two items into one sentence and never split an item.",
     "- Then write the note. Every item sentence must appear in the note copied EXACTLY, character for character, exactly "
     "once, as its own sentence (a numbered plan may put it after its number) - never merge two items into one sentence "
     "and never split an item."),
    ("STYLE EXAMPLES\n- They are excerpts of real consultation notes about OTHER patients (an assessment or plan portion). "
     "Imitate only their style: sentence length, terse dictated phrasing, how the impression and the plan are laid out and "
     "numbered, abbreviations.",
     "VOICE OF THE IMPRESSION AND PLAN (real consultation notes are dictated)\n"
     "- Write the impression and the plan as a consultant dictates them: complete sentences, mostly in the first person "
     "(\"I\", \"we\") and about the patient by pronoun (\"she\", \"he\", \"the patient\"), as in the style examples - for "
     "example \"I would start her on ...\", \"She will need ...\", \"We would recommend ...\", \"He should ...\". Short "
     "dictated orders are fine, but every item is a complete sentence that ends with a period - never a list fragment or a "
     "heading-like phrase.\n"
     "- The plan may also contain a few non-actionable dictated sentences, as real plans do: what was discussed with the "
     "patient or the family and their understanding (past tense), your reasoning about the impression, thanks for the "
     "consultation. They must not recommend, order, plan, schedule or instruct anything, and the TIMING WORDS rules apply "
     "to them too.\n\n"
     "STYLE EXAMPLES\n- They are excerpts of real consultation notes about OTHER patients (an assessment or plan portion). "
     "Imitate only their style: the dictated voice (first person, pronouns, complete sentences), sentence length, how the "
     "impression and the plan are laid out and numbered, abbreviations."),
]
SYSTEM_V5 = SYSTEM_V4
for _old, _new in _V5_EDITS:
    if _old not in SYSTEM_V5:
        raise RuntimeError("note_v5: a note_v4 passage to edit was not found")
    SYSTEM_V5 = SYSTEM_V5.replace(_old, _new, 1)
CRITICAL_PHRASINGS_V5 = {**CRITICAL_PHRASINGS_V4,
                         "telegraphic": "a short dictated sentence with few words (abbreviations allowed), still a complete "
                                        "sentence ending with a period"}
_DISTRACTOR_PHRASING_V5 = {"terse telegraphic order": "short dictated order sentence (abbreviations allowed)"}


def _item_line_v5(it: dict) -> str:
    it = {**it, "phrasing": _DISTRACTOR_PHRASING_V5.get(it["phrasing"], it["phrasing"])} if it["label"] != "CRITICAL" else it
    line = _item_line({**it, "content": cue_free_content(it)}, CRITICAL_PHRASINGS_V5)
    drop = timing_phrases_to_drop(it)
    if not drop:
        return line
    head, content = line.rsplit(" | ", 1)
    return f"{head} - write it without " + " and ".join(f'"{p}"' for p in drop) + f" | {content}"


def render_v5(scen: dict) -> tuple[str, str]:
    """note_v4's user prompt with the note_v5 item lines, and the note_v5 system prompt."""
    if not scen.get("style_exemplars"):
        raise ValueError(f"{scen.get('scenario_id')}: note_v5 needs style_exemplars")
    _, user_v4 = render_v4(scen)
    head, _ = user_v4.split("ITEMS (id | kind | section | phrasing | content)\n", 1)
    user = head + "ITEMS (id | kind | section | phrasing | content)\n" + "\n".join(_item_line_v5(it) for it in scen["items"])
    return SYSTEM_V5, user


# ---- real-note firewall and the style-exemplar pool ----------------------------------------------------------------
# The 80 annotated MTSamples notes (20 real_dev + 60 real_test) never become exemplars. Their ids come from the text-free
# metadata file; data/real/real80.jsonl is read line by line and a line is JSON-parsed only when its id (taken from the
# line prefix) is a real_dev id, so no real_test note text is ever parsed or used (D30 firewall).
REAL80_META = ROOT / "data" / "processed" / "real80_notes_meta.jsonl"
REAL80_NOTES = ROOT / "data" / "real" / "real80.jsonl"
MTS_POOL = ROOT / "data" / "real" / "mtsamples_unique.jsonl"
SCREENING = ROOT / "data" / "real" / "screening" / "screen_all.jsonl"
EXEMPLAR_SECTIONS = ("plan / recommendations", "impression / assessment")  # eda.textfeat.section_category names
_ID_PREFIX = re.compile(r'^\{"(?:id|note_id)": "([^"]+)"')


def real80_splits(meta_path: Path | str = REAL80_META, notes_path: Path | str | None = REAL80_NOTES) -> dict[str, str]:
    """id -> split for the 80 annotated notes, from the metadata file (no text). The ids at the start of the lines of
    real80.jsonl are added as a cross-check (split 'real80'); those lines are never parsed."""
    out = {}
    for line in open(meta_path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r["split"]
    if notes_path and Path(notes_path).exists():
        for line in open(notes_path, encoding="utf-8"):
            if line.strip():
                m = _ID_PREFIX.match(line)
                if not m:
                    raise ValueError(f"{notes_path}: a line does not start with its id; refusing to parse it (test firewall)")
                out.setdefault(m.group(1), "real80")
    return out


def load_real_dev_notes(meta_path: Path | str = REAL80_META, notes_path: Path | str = REAL80_NOTES) -> list[dict]:
    """The real_dev notes (with text). Every other line is skipped by the id in its prefix BEFORE any JSON parsing."""
    dev = {i for i, sp in real80_splits(meta_path, None).items() if sp == "real_dev"}
    out = []
    for line in open(notes_path, encoding="utf-8"):
        m = _ID_PREFIX.match(line)
        if not m or m.group(1) not in dev:
            continue
        r = json.loads(line)
        if r.get("split") != "real_dev":
            raise ValueError(f"{r.get('id')}: listed as real_dev in {meta_path} but not in {notes_path}")
        out.append(r)
    if len(out) != len(dev):
        raise ValueError(f"found {len(out)} of {len(dev)} real_dev notes in {notes_path}")
    return out


def unlabelled_pool(pool_path: Path | str = MTS_POOL, excluded_ids: set[str] | None = None) -> list[dict]:
    """The unlabelled MTSamples consult pool: consult-like notes that are not among the 80 annotated notes
    (same definition as the EDA's 'real pool (unlabelled consults)')."""
    excluded = set(real80_splits()) if excluded_ids is None else set(excluded_ids)
    out = []
    for line in open(pool_path, encoding="utf-8"):
        m = _ID_PREFIX.match(line)
        if m and m.group(1) in excluded:
            continue
        r = json.loads(line)
        if r.get("consult_like") and r["id"] not in excluded:
            out.append(r)
    return out


def _shingles(text: str, n: int = 5) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def _excerpts(note_id: str, text: str, spec: dict) -> list[dict]:
    """Plan/assessment excerpts of one note. A run = consecutive statements (headers included) of plan or
    impression/assessment sections; it is cut at statement boundaries into chunks of <= max_words words (a chunk that
    starts inside a section is prefixed with that section's header line); at most max_per_note excerpts per note."""
    from consulttrace.eda.textfeat import cue_flags, section_category
    from consulttrace.segment import segment_note

    cats = set(spec.get("sections", EXEMPLAR_SECTIONS))
    max_w, min_w, cap = spec.get("max_words", 120), spec.get("min_words", 30), spec.get("max_per_note", 2)
    sts = segment_note(text)
    out, i = [], 0
    while i < len(sts) and len(out) < cap:
        if section_category(sts[i].section) not in cats:
            i += 1
            continue
        j = i
        while j < len(sts) and section_category(sts[j].section) in cats:
            j += 1
        run, i, k = sts[i:j], j, 0
        while k < len(run) and len(out) < cap:
            k0 = k
            hdr = None if run[k].is_header else next((s for s in reversed(run[:k]) if s.is_header), None)
            lead = (hdr.text.strip() + "\n") if hdr else ""
            m, end = k, None
            while m < len(run) and len(lead.split()) + len(text[run[k].start:run[m].end].split()) <= max_w:
                end, m = run[m].end, m + 1
            if end is None:  # one statement longer than max_words: skip it
                k += 1
                continue
            ex = re.sub(r"\n{3,}", "\n\n", lead + text[run[k].start:end]).strip()
            has_body = any(not s.is_header for s in run[k:m])
            k = m
            if not has_body or len(ex.split()) < min_w:
                continue
            if spec.get("exclude_timing_cues", True) and any(cue_flags(ex).values()):
                continue  # timing words are controlled per item; an exemplar must not prime them
            out.append({"exemplar_id": f"{note_id}:x{len(out) + 1}", "source_id": note_id, "section": run[k0].section,
                        "n_words": len(ex.split()), "sha1": hashlib.sha1(ex.encode()).hexdigest()[:12], "text": ex})
    return out


def build_exemplar_pool(spec: dict | None = None, pool_path: Path | str | None = None,
                        meta_path: Path | str = REAL80_META, notes_path: Path | str = REAL80_NOTES,
                        screening_path: Path | str = SCREENING) -> tuple[list[dict], dict]:
    """Style-exemplar pool from the unlabelled MTSamples consult pool. Never contains one of the 80 annotated notes (ids
    excluded, checked again at the end), nor a pool note that near-duplicates a real_dev note (word 5-gram Jaccard >=
    dev_near_duplicate). Optional filters: office notes by the corpus flag (exclude_outpatient), candidates whose
    screening setting is listed in exclude_screened_settings (data/real/screening/screen_all.jsonl), note categories
    (exclude_categories), excerpts with timing words (exclude_timing_cues). Returns (excerpts, info)."""
    spec = dict(spec or {})
    excluded = set(real80_splits(meta_path, notes_path))
    notes = unlabelled_pool(pool_path or spec.get("pool_path") or MTS_POOL, excluded)
    info = {"pool_consult_like_not_real80": len(notes), "excluded_real80_ids": len(excluded)}
    if spec.get("exclude_outpatient", True):
        notes = [r for r in notes if not r.get("outpatient_cue")]
    bad_settings = set(spec.get("exclude_screened_settings") or [])
    if bad_settings:
        setting = {}
        for line in open(screening_path, encoding="utf-8"):
            m = _ID_PREFIX.match(line)
            if m and m.group(1) not in excluded:
                r = json.loads(line)
                setting[r["id"]] = r.get("setting")
        notes = [r for r in notes if setting.get(r["id"]) not in bad_settings]
    bad_cats = set(spec.get("exclude_categories") or [])
    notes = [r for r in notes if not (set(r.get("categories") or []) & bad_cats)]
    info["after_setting_and_category_filters"] = len(notes)
    dev_sh = [_shingles(r["text"]) for r in load_real_dev_notes(meta_path, notes_path)]
    thr = spec.get("dev_near_duplicate", 0.5)
    kept, max_j = [], 0.0
    for r in notes:
        sh = _shingles(r["text"])
        j = max((len(sh & d) / max(1, len(sh | d)) for d in dev_sh), default=0.0)
        max_j = max(max_j, j)
        if j < thr:
            kept.append(r)
    pool = [e for r in sorted(kept, key=lambda r: r["id"]) for e in _excerpts(r["id"], r["text"], spec)]
    leak = {e["source_id"] for e in pool} & excluded
    if leak:
        raise AssertionError(f"exemplar pool contains annotated real notes: {sorted(leak)[:5]}")
    info.update({"dev_near_duplicates_dropped": len(notes) - len(kept),
                 "max_jaccard_to_real_dev": round(max_j, 4), "source_notes": len({e["source_id"] for e in pool}),
                 "excerpts": len(pool), "median_words": sorted(e["n_words"] for e in pool)[len(pool) // 2] if pool else None,
                 "pool_sha1": hashlib.sha1("".join(e["sha1"] for e in pool).encode()).hexdigest()[:12]})
    return pool, info
