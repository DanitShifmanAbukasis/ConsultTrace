"""Text features shared by all EDA objectives (identical code for synthetic and real notes)."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from consulttrace.gen.parse_validate import PLAN_SEC  # the plan/recommendation-section regex used to build the data
from consulttrace.segment import segment_note

# ---- sections --------------------------------------------------------------------------------------------------
SECTION_CATEGORIES = [
    ("plan / recommendations", re.compile(r"RECOMMEND|\bPLANS?\b|A/P\b|DISPOSITION|FOLLOW[- ]?UP AND", re.I)),
    ("impression / assessment", re.compile(r"IMPRESSION|ASSESSMENT|DIAGNOS[EI]S|DISCUSSION|SUMMARY|OPINION|AXIS|FORMULATION|MAJOR FINDINGS", re.I)),
    ("HPI / reason / course", re.compile(r"PRESENT(ING)? ILLNESS|PRESENT COMPLAINT|\bHPI\b|CHIEF COMPLAINT|REASON FOR|BRIEF HISTORY|HOSPITAL COURSE|SUBJECTIVE|INDICATION|IDENTIFYING|^HISTORY$", re.I)),
    ("medications / allergies", re.compile(r"MEDICATION|\bMEDS\b|\bDRUGS?\b|ALLERG", re.I)),
    ("past / social / family history", re.compile(r"PAST|\bPMH\b|\bPSH\b|SOCIAL|FAMILY|PERSONAL HISTORY|DEVELOPMENTAL|HABITS|SUBSTANCE|HISTORY", re.I)),
    ("ROS / exam", re.compile(r"REVIEW OF SYSTEMS|SYSTEMS REVIEW|\bROS\b|EXAM|VITAL|\bVS\b|GENERAL|HEENT|HEAD|NECK|CHEST|LUNG|HEART|CARDIO|\bCV\b|ABDOMEN|EXTREMIT|NEURO|SKIN|MUSCULO|OBJECTIVE|MENTAL STATUS|RESPIRATORY|GASTROINTESTINAL|GENITOURINARY|PSYCHIATR|EPS/TD|LYMPH|BACK|RECTAL|PELVIC|BREAST|CONSTITUTIONAL", re.I)),
    ("labs / imaging / data", re.compile(r"LAB|DATA|IMAGING|RADIOLOG|STUDIES|RESULTS|\bECG\b|\bEKG\b|ECHO|\bTTE\b|\bTEE\b|\bCT\b|\bMRI\b|X-RAY|PATHOLOG|\bLDL\b|\bBMP\b|\bCBC\b|\bCRP\b|\bBMI\b|UPCR|CULTURE|\bABG\b", re.I)),
]
SECTION_ORDER = [c for c, _ in SECTION_CATEGORIES] + ["no section header", "other section"]


def section_category(section: str | None) -> str:
    s = (section or "").strip()
    if not s:
        return "no section header"
    for name, rx in SECTION_CATEGORIES:
        if rx.search(s):
            return name
    return "other section"


def is_plan_section(section: str | None) -> bool:
    return bool(PLAN_SEC.search(section or ""))


# ---- explicit timing cues ----------------------------------------------------------------------------------------
CUES = {
    "after discharge": re.compile(r"\b(?:after|upon|on|at|following|post)[- ](?:hospital |the time of )?discharge\b|\bpost-?discharge\b|\bonce (?:he |she |the patient )?(?:is )?discharged\b|\bafter (?:he |she |the patient )?(?:is|has been) discharged\b|\b(?:within|in) (?:\d+|one|two|three|four|a)[\s-]*(?:-\s*\d+\s*)?(?:days?|weeks?|months?) (?:of|after|from) discharge\b", re.I),
    "outpatient": re.compile(r"\bout-?patient\b", re.I),
    "while inpatient": re.compile(r"\bwhile (?:an )?in-?patient\b|\bwhile (?:in (?:the )?hospital|admitted|hospitali[sz]ed|here)\b|\bduring (?:this|the|his|her) (?:admission|hospitali[sz]ation|hospital stay|stay)\b|\bin-house\b|\bin-?patient\b", re.I),
    "prior to discharge": re.compile(r"\b(?:prior to|before|pre-?) ?discharge\b|\bbefore (?:he|she|the patient) (?:goes home|leaves|is discharged)\b", re.I),
    "tomorrow / tonight": re.compile(r"\btomorrow\b|\btonight\b|\bthis (?:evening|afternoon)\b|\bin the morning\b|\bovernight\b|\bAM labs?\b", re.I),
}


def cue_flags(text: str) -> dict:
    return {k: bool(rx.search(text or "")) for k, rx in CUES.items()}


# ---- tokens, abbreviations, digits -------------------------------------------------------------------------------
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['/.\-][A-Za-z0-9]+)*\.?|[A-Za-z]/")
_CAPS = re.compile(r"^[A-Z][A-Z0-9]{1,6}s?$")
_DOTTED = re.compile(r"^(?:[A-Za-z]\.){2,}[A-Za-z]?\.?$")
_SLASHED = re.compile(r"^[A-Za-z]{1,2}/[A-Za-z]{0,2}$")
_LOWER_ABBR = {"pt", "pts", "hx", "dx", "tx", "sx", "rx", "fx", "prn", "bid", "tid", "qid", "qd", "qhs", "qam", "qpm", "po",
               "iv", "im", "sq", "subq", "subcu", "sc", "yo", "nkda", "sob", "abx", "approx", "neg", "nl", "wnl", "nad",
               "rrr", "ctab", "ntnd", "perrla", "eomi", "hpi", "pmh", "psh", "ros", "f/u", "w/", "w/o", "h/o", "s/p",
               "c/o", "n/v", "b/l", "r/o", "d/c", "y/o", "q4h", "q6h", "q8h", "q12h", "q24h", "prn."}
_NOT_ABBR = {"ABC", "ABCD", "XYZ", "XX", "XXX", "XXXX", "I", "II", "III", "IV", "V", "A", "AM", "PM", "OK", "NO", "MR", "DR",
             "AND", "THE", "OF", "TO", "IN", "WITH", "FOR", "ON", "AT", "IS", "OR"}


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text or "")


def is_abbrev(tok: str) -> bool:
    t = tok.rstrip(".") if not _DOTTED.match(tok) else tok
    if t.upper() in _NOT_ABBR and t.isupper():
        return False
    if _CAPS.match(t) and sum(ch.isalpha() for ch in t) >= 2:
        return True
    if _DOTTED.match(tok) or _SLASHED.match(tok):
        return True
    return t.lower() in _LOWER_ABBR


def abbrev_digit_rates(texts: list[str]) -> tuple[float, float, int]:
    toks = [t for x in texts for t in tokens(x)]
    if not toks:
        return float("nan"), float("nan"), 0
    ab = sum(is_abbrev(t) for t in toks)
    dg = sum(any(c.isdigit() for c in t) for t in toks)
    return ab / len(toks), dg / len(toks), len(toks)


# ---- note-level structure ------------------------------------------------------------------------------------------
_CAPS_LINE = re.compile(r"^[ \t]*(?:\*\*|#+\s*)?([A-Z][A-Z0-9 /&,'()\-]{2,60})(?:\*\*)?[ \t]*$")
_MD_HEADER = re.compile(r"^[ \t]*(?:\*\*[^*\n]{2,60}:?\*\*:?|#{1,4} [^\n]{2,60})", re.M)


def unrecognized_header_lines(note: str, sts: list | None = None) -> int:
    """Stand-alone header-like lines (ALL-CAPS without a colon, or markdown headings) that the shared segmenter did NOT
    turn into a section header (measured against the current segmenter, so it stays correct across segmenter versions)."""
    note = note or ""
    sts = segment_note(note) if sts is None else sts
    header_lines = {note.count("\n", 0, s.start) for s in sts if s.is_header}
    n = 0
    for i, line in enumerate(note.split("\n")):
        s = line.strip()
        if not s or s.endswith(":") or i in header_lines:
            continue
        if (_CAPS_LINE.match(s) and len(s.split()) <= 6) or _MD_HEADER.match(s):
            n += 1
    return n


def note_features(text: str) -> dict:
    sts = segment_note(text or "")
    body = [s for s in sts if not s.is_header]
    heads = [s.section for s in sts if s.is_header]
    ab, dg, ntok = abbrev_digit_rates([s.text for s in body])
    return {
        "n_words": len((text or "").split()), "n_statements": len(body),
        "statement_words_mean": float(np.mean([len(s.text.split()) for s in body])) if body else float("nan"),
        "n_headers": len(heads), "headers": heads,
        "list_item_share": float(np.mean([s.is_list_item for s in body])) if body else float("nan"),
        "no_section_share": float(np.mean([not s.section for s in body])) if body else float("nan"),
        "abbrev_rate": ab, "digit_rate": dg, "n_tokens": ntok,
        "markdown": bool(re.search(r"\*\*|^#{1,4} ", text or "", re.M)),
        "unrecognized_headers": unrecognized_header_lines(text, sts),
        "first_person_plan_rate": (sum(bool(re.match(r"^\W*(we|i)\s+(will|would|recommend|suggest|plan)\b", s.text, re.I)) for s in body) / len(body)) if body else float("nan"),
    }


def normalize_statement(t: str) -> str:
    t = (t or "").lower().replace("**", "")
    t = re.sub(r"^\W*(?:\d+[.)]\s*)?", "", t)
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"[\s.;:,]+$", "", t).strip()


# ---- diversity -------------------------------------------------------------------------------------------------------
def word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:['/.\-][a-z0-9]+)*", (text or "").lower())


def distinct_n(texts: list[str], budget: int, n_values=(1, 2, 3), reps: int = 20, seed: int = 0) -> dict:
    """distinct-n on an equal token budget (pooled random notes), averaged over `reps` random draws."""
    toks = [word_tokens(t) for t in texts]
    toks = [t for t in toks if t]
    out = {n: [] for n in n_values}
    if not toks or budget <= 0:
        return {n: (float("nan"), float("nan")) for n in n_values}
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        order = rng.permutation(len(toks))
        grams = {n: Counter() for n in n_values}
        used = 0
        for i in order:
            t = toks[i][: max(0, budget - used)]
            for n in n_values:
                grams[n].update(zip(*[t[k:] for k in range(n)]))
            used += len(t)
            if used >= budget:
                break
        for n in n_values:
            tot = sum(grams[n].values())
            out[n].append(len(grams[n]) / tot if tot else float("nan"))
    return {n: (float(np.nanmean(v)), float(np.nanstd(v))) for n, v in out.items()}


# ---- demographics (real notes) ---------------------------------------------------------------------------------------
_AGE = re.compile(r"\b(\d{1,3})[- ](?:year|yr)s?[- ]old\b|\b(\d{1,3})-?y/?o\b", re.I)
_MALE = re.compile(r"\b(male|man|gentleman|boy|he|his|him)\b", re.I)
_FEMALE = re.compile(r"\b(female|woman|lady|girl|she|her|hers)\b", re.I)


def age_sex(text: str) -> tuple[int | None, str | None]:
    m = _AGE.search(text or "")
    age = int(m.group(1) or m.group(2)) if m else None
    if age is not None and not 0 < age < 110:
        age = None
    head = (text or "")[:1500]
    nm, nf = len(_MALE.findall(head)), len(_FEMALE.findall(head))
    sex = "male" if nm > nf else ("female" if nf > nm else None)
    return age, sex
