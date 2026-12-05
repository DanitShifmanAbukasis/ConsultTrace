"""Statement segmentation shared by synthetic and real notes.

A *statement* is the unit we classify: one sentence, or one item of a numbered/bulleted list (long items are
split into sentences). Every statement is an exact character span of the note, so planted synthetic items
can be aligned to statements and real-note annotations can be stored as offsets.

The same function is used for synthetic notes and for real MTSamples notes, so the model sees identical
segmentation at train and test time.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

# Headers: "RECOMMENDATIONS:" / "Assessment and Plan:" / "IMPRESSION AND PLAN: text..."
_HEADER_CAPS = re.compile(r"^[ \t]*(?P<h>[A-Z][A-Z0-9 /&,'()\-]{1,60}?)\s*:[ \t]*(?P<rest>.*)$")
_HEADER_TITLE = re.compile(r"^[ \t]*(?P<h>[A-Z][A-Za-z /&'()\-]{1,45}?)\s*:[ \t]*$")
# v3: headers written without a colon — an ALL-CAPS line, or a known section name on its own line
_HEADER_BARE_CAPS = re.compile(r"^[ \t]*(?P<h>[A-Z][A-Z0-9 /&,'()\-]{2,60}?)[ \t]*$")
_KNOWN_SECTIONS = re.compile(
    r"^[ \t]*(?P<h>(?:reason for (?:consult(?:ation)?|admission)|chief complaint|history of present illness|hpi|"
    r"past (?:medical|surgical|psychiatric) history|medications?|home medications|current medications|allergies|"
    r"social history|family history|review of systems|physical exam(?:ination)?|exam(?:ination)?|vital signs|"
    r"laboratory (?:data|studies|results)|labs|imaging|diagnostic (?:data|studies)|data|hospital course|"
    r"assessment(?: and plan)?|impression(?: and plan)?|assessment/plan|impression/plan|a/p|plan|recommendations?|"
    r"subjective|objective|mental status exam(?:ination)?|risk assessment))[ \t]*:?[ \t]*$", re.I)
_LIST_MARKER = re.compile(r"^[ \t]*(?:\(?\d{1,2}[.)]|#\d{1,2}[.):]?|[-\u2022*\u25cf\u25aa]|[a-z][.)])[ \t]+")
# Inline numbered lists ("... 1.  Start aspirin.  2.  Follow up ...") -> split before each marker.
_INLINE_NUM = re.compile(r"(?:(?<=[.:;!?])|(?<=[.:;!?][\"')]))\s+(?=\d{1,2}[.)]\s+[A-Z(])")

SEGMENTER_VERSION = "seg_v3"  # v2: units ("mg/dL.") end sentences; v3: colon-less ALL-CAPS / known section headers
# Abbreviations whose final period must not end a sentence (lower-cased, without the final period).
# Measurement units are deliberately NOT listed: "creatinine 1.4 mg/dL." ends a sentence.
_ABBREV = {
    "dr", "mr", "mrs", "ms", "st", "vs", "e.g", "i.e", "approx", "fig", "pt", "pts", "sr", "jr", "etc.al",
    "b.i.d", "t.i.d", "q.i.d", "q.d", "q.o.d", "p.o", "p.r.n", "q.h.s", "h.s", "a.m", "p.m", "i.v", "i.m",
    "s.c", "s.q", "q.h", "q.4h", "q.6h", "q.8h", "q.12h", "q.a.m", "q.p.m", "o.d", "o.s", "o.u", "a.c", "p.c",
    "inc", "co", "ltd", "dept", "univ", "ext", "y.o", "u.s", "e.r", "m.d", "d.o", "r.n", "ph.d", "n.p", "p.a",
}
_SENT_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_MIN_STATEMENT_CHARS = 3


@dataclass
class Statement:
    idx: int
    start: int
    end: int
    text: str
    section: str
    is_list_item: bool
    is_header: bool

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_section(h: str) -> str:
    h = re.sub(r"\s+", " ", h.strip().upper())
    return h.rstrip(":").strip()


def _sentence_spans(text: str, base: int) -> list[tuple[int, int]]:
    """Split text (starting at absolute offset `base`) into sentence spans."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENT_BOUNDARY.finditer(text):
        cut = m.start() + 1  # position just after the punctuation mark
        # extend over closing quotes/brackets
        while cut < len(text) and text[cut] in "\"')]":
            cut += 1
        before = text[start:m.start() + 1]
        token = re.search(r"(?:^|[\s(])([A-Za-z][A-Za-z.]*)\.$", before)
        if token:
            tok = token.group(1).lower()
            nxt = text[m.end():m.end() + 1]
            if tok in _ABBREV or (tok == "no" and nxt.isdigit()):
                continue  # abbreviation, not a boundary
        piece = text[start:cut]
        if piece.strip():
            spans.append((base + start, base + cut))
        start = m.end()
    if text[start:].strip():
        spans.append((base + start, base + len(text)))
    return spans


def _strip_span(note: str, s: int, e: int) -> tuple[int, int]:
    while s < e and note[s].isspace():
        s += 1
    while e > s and note[e - 1].isspace():
        e -= 1
    return s, e


def segment_note(note: str) -> list[Statement]:
    """Segment a note into statements (exact character spans)."""
    out: list[Statement] = []
    section = ""
    pos = 0
    n_nonempty = 0
    lines = note.split("\n")
    for line in lines:
        line_start = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        n_nonempty += 1
        first_line = n_nonempty == 1
        body_start, body = line_start, line
        is_header_line = False
        m = _HEADER_CAPS.match(line)
        if m and len(m.group("h").split()) <= 8 and not re.search(r"\d+[.)]\s", m.group("h")):
            section = normalize_section(m.group("h"))
            hs, he = _strip_span(note, line_start + m.start("h"), line_start + m.end("h"))
            out.append(Statement(len(out), hs, he + 1 if note[he:he + 1] == ":" else he, note[hs:he + 1 if note[he:he + 1] == ":" else he], section, False, True))
            rest = m.group("rest")
            if not rest.strip():
                continue
            body_start = line_start + m.start("rest")
            body = rest
            is_header_line = True
        elif (mb := _KNOWN_SECTIONS.match(line)) or (first_line and (mb := _HEADER_BARE_CAPS.match(line))
                                                     and len(mb.group("h").split()) <= 8):
            # colon-less header: a known section name on its own line, or an ALL-CAPS title as the first line
            section = normalize_section(mb.group("h"))
            hs, he = _strip_span(note, line_start + mb.start("h"), line_start + mb.end("h"))
            out.append(Statement(len(out), hs, he, note[hs:he], section, False, True))
            continue
        else:
            m2 = _HEADER_TITLE.match(line)
            if m2 and len(m2.group("h").split()) <= 6:
                section = normalize_section(m2.group("h"))
                hs, he = _strip_span(note, line_start + m2.start("h"), line_start + m2.end("h"))
                out.append(Statement(len(out), hs, he + 1 if note[he:he + 1] == ":" else he, note[hs:he + 1 if note[he:he + 1] == ":" else he], section, False, True))
                continue
        # split body into list items (line-initial marker or inline numbered list)
        chunks: list[tuple[int, str, bool]] = []
        pieces = []
        last = 0
        for mm in _INLINE_NUM.finditer(body):
            pieces.append((last, body[last:mm.start()]))
            last = mm.end()
        pieces.append((last, body[last:]))
        for off, piece in pieces:
            lm = _LIST_MARKER.match(piece)
            if lm:
                chunks.append((body_start + off + lm.end(), piece[lm.end():], True))
            else:
                chunks.append((body_start + off, piece, len(pieces) > 1 and off > 0))
        for cstart, ctext, is_item in chunks:
            for s, e in _sentence_spans(ctext, cstart):
                s, e = _strip_span(note, s, e)
                if e - s < _MIN_STATEMENT_CHARS:
                    continue
                out.append(Statement(len(out), s, e, note[s:e], section, is_item, False))
        _ = is_header_line
    return out


# ----------------------------------------------------------------------------------------------
# MTSamples structure restoration (the Kaggle/HF CSV flattened newlines into commas)
# ----------------------------------------------------------------------------------------------
_MTS_HEADER = re.compile(r"(^|[.,]\s*,?\s*)([A-Z][A-Z0-9 /&'()\-]{2,60}?)\s*:\s*,\s*")
_MTS_LIST = re.compile(r"([.:])\s*,\s*(?=\d{1,2}\.\s)")
_MTS_LINEBREAK = re.compile(r"\.\s*,(?=\s*\S)")


def restore_mtsamples_structure(text: str) -> str:
    """Turn 'HEADER:,  text.,NEXT HEADER:,  1.  item.,2.  item.' into headed, line-broken text."""
    t = text.replace("\r", " ").strip()
    t = re.sub(r"\s*,\s*,\s*", ", ", t)
    # header markers -> newline + header + colon + newline
    t = _MTS_HEADER.sub(lambda m: (m.group(1).rstrip(" ,") + "\n\n" if m.group(1).strip() else "") + m.group(2).strip() + ":\n", t)
    # list items after a period/colon-comma -> new line
    t = _MTS_LIST.sub(lambda m: m.group(1) + "\n", t)
    # remaining '.,' sequences are flattened line breaks
    t = _MTS_LINEBREAK.sub(".\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def align_span(note: str, statements: list[Statement], start: int, end: int) -> dict:
    """Return how a character span (e.g. a planted item) maps onto statements."""
    hits = []
    for st in statements:
        if st.is_header:
            continue
        ov = max(0, min(end, st.end) - max(start, st.start))
        if ov > 0:
            hits.append((st, ov))
    span_len = max(1, end - start)
    if not hits:
        return {"n_statements": 0, "statement_idx": None, "item_coverage": 0.0, "statement_coverage": 0.0}
    best, ov = max(hits, key=lambda x: x[1])
    core = re.sub(r"[\s.;:,]+$", "", best.text)
    return {
        "n_statements": len(hits),
        "statement_idx": best.idx,
        "item_coverage": ov / span_len,
        "statement_coverage": min(1.0, ov / max(1, len(core))),
    }
